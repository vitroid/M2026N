#!/usr/bin/env python3
"""Generate quantitative summary JSON and 5 publication-grade figures for CHF3 + CH3CF3.

Outputs:
  - results/ch3cf3_chf3_summary.json
  - figures/fig1_pressure_and_liquefaction.{png,pdf}
  - figures/fig2_atlas_50bar_2d.{png,pdf}
  - figures/fig3_atlas_50bar_3d.{png,pdf}
  - figures/fig4_vle_regimes_10bar_15bar.{png,pdf}
  - figures/fig5_water_ratio_ts1_transition.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.optimize import brentq

from vdwp import eos, reference
from vdwp.equilibrium import tieline_curve_z2r

from ts1_phase import (
    BinaryTS1Model,
    PRIMARY_STRUCTS,
    ThreeStructRidgeResult,
    ThreeStructSlice,
    build_ch3cf3_chf3_model,
    build_pair_model,
    compute_fluid_curve_vle,
    compute_lever_rule_water_fractions,
    compute_three_struct_ridge,
    extract_three_struct_slice,
    pr_eos_psat,
    solve_triple_hydrate_point,
    trace_triple_point_locus,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# Consistent publication palette across all 5 figures
COLORS = {
    "CS1": "#1f77b4",
    "TS1": "#d62728",
    "CS2": "#ff7f0e",
}
DARK_COLORS = {
    "CS1": "#0b3d91",
    "TS1": "#8b0000",
    "CS2": "#b84500",
}
LABELS = {
    "CS1": "CS-I",
    "TS1": "TS-I",
    "CS2": "CS-II",
}
BAND_COLOR = "#9e9e9e"
TRIANGLE_FC = "#ffd700"
TRIANGLE_EC = "#4a3500"
VLE_COLOR = "#8b008b"
ICE_COLOR = "darkcyan"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.0,
})


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{stem}.{ext}"
        dpi = 200 if ext == "png" else None
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"Saved {out}")


def _plot_ridge_curves(
    ax: plt.Axes,
    rg: ThreeStructRidgeResult,
    *,
    show_metastable: bool = True,
    show_legend: bool = False,
    show_quads: bool = True,
    show_vle: bool = True,
    show_tice: bool = True,
    ideal_rg: ThreeStructRidgeResult | None = None,
) -> None:
    y = rg.y2_grid
    if show_metastable:
        for s in PRIMARY_STRUCTS:
            ax.plot(y, rg.T_diss[s], color=COLORS[s], ls="--", lw=1.0, alpha=0.45)

    for s in PRIMARY_STRUCTS:
        mask = np.array([w == s for w in rg.winners], dtype=bool)
        if np.any(mask):
            ax.plot(
                y,
                np.where(mask, rg.T_best, np.nan),
                color=COLORS[s],
                lw=2.5,
                label=f"{LABELS[s]} stable",
            )

    if ideal_rg is not None:
        ax.plot(
            ideal_rg.y2_grid,
            ideal_rg.T_best,
            color="black",
            ls=":",
            lw=1.35,
            alpha=0.82,
            label="Ideal gas (no VLE)",
        )

    if show_quads:
        for q in rg.quads:
            ax.plot(q.y2_gas, q.T, "ko", ms=4.8, zorder=7)

    if show_vle and rg.vle_plateau is not None:
        vp = rg.vle_plateau
        ax.plot(
            [vp.y2_vapor, vp.y2_liquid],
            [vp.T, vp.T],
            color=VLE_COLOR,
            lw=3.2,
            marker="D",
            ms=4.3,
            zorder=8,
            label="4-phase VLE ($W+H+V+L$)",
        )

    if show_tice:
        ax.axhline(
            rg.T_ice,
            color=ICE_COLOR,
            ls="-.",
            lw=1.0,
            alpha=0.8,
            label=rf"$T_{{\mathrm{{ice}}}}={rg.T_ice:.2f}$ K",
        )

    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.28)
    if show_legend:
        ax.legend(loc="best", fontsize=7.0, framealpha=0.92)


def _plot_f_slice(
    ax: plt.Axes,
    sl: ThreeStructSlice,
    *,
    show_legend: bool = True,
    title: str | None = None,
    clip_factor: float = 1.15,
) -> None:
    fc = sl.fluid_curve
    ax.plot(fc.f1 / 1e6, fc.f2 / 1e6, "k-", lw=2.0, label=r"Fluid $\mathcal{C}_F$ ($H+F$)")

    th = sl.thetas
    s_cap = 1.35 * float(np.max(sl.s_F))
    s_w_plot = np.where(sl.s_W <= s_cap, sl.s_W, np.nan)
    w_lbl = r"$I_h+H$" if sl.water_phase == "ice" else r"$L_w+H$"
    ax.plot(
        s_w_plot * np.cos(th) / 1e6,
        s_w_plot * np.sin(th) / 1e6,
        color="tab:green",
        lw=1.7,
        ls="--",
        label=f"Water ({w_lbl})",
    )

    for s in PRIMARY_STRUCTS:
        for idx, lf in enumerate(sl.loops_f[s]):
            ax.fill(
                lf[:, 0] / 1e6,
                lf[:, 1] / 1e6,
                facecolor=COLORS[s],
                edgecolor=COLORS[s],
                lw=0.8,
                alpha=0.34,
                label=LABELS[s] if idx == 0 else None,
            )

    for idx, band in enumerate(sl.coexistence_bands):
        ax.plot(
            band.f_points[:, 0] / 1e6,
            band.f_points[:, 1] / 1e6,
            "k--",
            lw=1.35,
            label="2-phase boundary" if idx == 0 else None,
        )

    if sl.triple is not None and sl.triple.inside:
        ax.plot(
            sl.triple.f1_Pa / 1e6,
            sl.triple.f2_Pa / 1e6,
            marker="*",
            color=TRIANGLE_FC,
            markeredgecolor=TRIANGLE_EC,
            ms=11.5,
            zorder=9,
            label="CS-I+TS-I+CS-II",
        )

    if sl.vle_pinch is not None:
        ax.plot(
            sl.vle_pinch.f1_Pa / 1e6,
            sl.vle_pinch.f2_Pa / 1e6,
            "D",
            color=VLE_COLOR,
            ms=6.5,
            zorder=10,
            label="VLE pinch",
        )

    ax.set_xlim(0.0, clip_factor * float(np.max(fc.f1)) / 1e6)
    ax.set_ylim(0.0, clip_factor * float(np.max(fc.f2)) / 1e6)
    ax.set_xlabel(r"Effective $\mathrm{CHF_3}$ fugacity $f_1$ [MPa]")
    ax.set_ylabel(r"Effective $\mathrm{CH_3CF_3}$ fugacity $f_2$ [MPa]")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.28)
    if show_legend:
        ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)


def _plot_r_slice(
    ax: plt.Axes,
    sl: ThreeStructSlice,
    *,
    alpha_fill: float = 0.42,
    ls_edge: str = "-",
    lw_edge: float = 1.4,
    label_suffix: str = "",
    show_stoich: bool = True,
    show_tielines: bool = True,
    show_triangle: bool = True,
    show_vle_crease: bool = True,
) -> None:
    if show_stoich:
        r_l = np.linspace(0.0, 8.0 / 46.0, 40)
        ax.plot(r_l, 8.0 / 46.0 - r_l, color=COLORS["CS1"], ls=":", lw=0.85, alpha=0.5)
        r_l2 = np.linspace(0.0, 24.0 / 136.0, 40)
        ax.plot(r_l2, 24.0 / 136.0 - r_l2, color=COLORS["CS2"], ls=":", lw=0.85, alpha=0.5)
        ax.axhline(8.0 / 136.0, color=COLORS["CS2"], ls="-.", lw=0.75, alpha=0.45)

    for idx_b, band in enumerate(sl.coexistence_bands):
        poly = band.polygon_r
        ax.fill(
            poly[:, 0],
            poly[:, 1],
            color=BAND_COLOR,
            alpha=0.28 * (alpha_fill / 0.42),
            label=(f"2-phase bands{label_suffix}" if idx_b == 0 else None),
        )
        if show_tielines:
            step = max(1, len(band.r_first) // 10)
            for p1, p2 in zip(band.r_first[::step], band.r_second[::step]):
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="dimgray", lw=0.65, alpha=0.55)

    if show_triangle and sl.triple is not None and sl.triple.inside:
        tri = sl.triple.triangle_polygon_r()
        ax.fill(
            tri[:, 0],
            tri[:, 1],
            facecolor=TRIANGLE_FC,
            edgecolor=TRIANGLE_EC,
            lw=1.3,
            alpha=0.55 * (alpha_fill / 0.42),
            zorder=5,
            label=f"CS-I+TS-I+CS-II{label_suffix}",
        )

    for s in PRIMARY_STRUCTS:
        for idx_lp, lp in enumerate(sl.loops_r[s]):
            ax.fill(
                lp[:, 0],
                lp[:, 1],
                facecolor=COLORS[s],
                alpha=alpha_fill,
                label=(f"{LABELS[s]}{label_suffix}" if idx_lp == 0 else None),
            )
            ax.plot(lp[:, 0], lp[:, 1], color=COLORS[s], lw=lw_edge, ls=ls_edge)

    if show_vle_crease and sl.vle_crease is not None:
        vc = sl.vle_crease
        ax.plot(
            vc.r[0],
            vc.r[1],
            "D",
            color=VLE_COLOR,
            ms=6.5,
            zorder=9,
            label=f"VLE crease ({LABELS[vc.structure]})",
        )


def make_fig1(model: BinaryTS1Model) -> dict:
    """Fig 1: 8-panel pressure & liquefaction overview (5-350 bar) + closed-arch P-T regime map."""
    pressures = [5, 10, 15, 20, 50, 200, 350]
    summary_pressures = [5, 10, 15, 20, 35, 50, 100, 200, 300, 350]
    ridges_eos = {p: compute_three_struct_ridge(p * 1e5, model, use_eos=True, n_y=121) for p in summary_pressures}
    ridges_id = {p: compute_three_struct_ridge(p * 1e5, model, use_eos=False, n_y=81) for p in summary_pressures}

    # Exact pure CH3CF3 CS-II -> TS-I transition pressures (at 273.15 K and on the ridge)
    def _diff_pure_273(p_bar: float) -> float:
        p_pa = p_bar * 1e5
        sy = model.make_system(273.15, p_pa, water_phase="auto")
        fug, _, _ = eos.pr_eos_pure(273.15, p_pa, model.guests[1])
        return float(sy.phi_w("TS1", [0.0, fug]) - sy.phi_w("CS2", [0.0, fug]))

    pure_ts1_P_273 = float(brentq(_diff_pure_273, 150.0, 320.0, xtol=1e-3))

    def _pure_tdiss(p_bar: float, sname: str) -> float:
        p_pa = p_bar * 1e5
        def _res(T: float) -> float:
            fug, _, _ = eos.pr_eos_pure(T, p_pa, model.guests[1])
            return float(model.make_system(T, p_pa, water_phase="auto").phi_w(sname, [0.0, fug]))
        return float(brentq(_res, 255.0, 295.0, xtol=1e-5))

    pure_ts1_P_ridge = float(brentq(lambda p: _pure_tdiss(p, "CS2") - _pure_tdiss(p, "TS1"), 250.0, 400.0, xtol=1e-3))
    pure_ts1_T_50bar = float(
        brentq(
            lambda T: float(
                model.make_system(T, 50e5, water_phase="auto").phi_w("TS1", [0.0, eos.pr_eos_pure(T, 50e5, model.guests[1])[0]])
                - model.make_system(T, 50e5, water_phase="auto").phi_w("CS2", [0.0, eos.pr_eos_pure(T, 50e5, model.guests[1])[0]])
            ),
            240.0,
            280.0,
            xtol=1e-4,
        )
    )

    # Closed triple-point arch apex on T_ice(P)
    def _phi_at_tice(p_bar: float) -> float:
        p_pa = p_bar * 1e5
        ti = float(reference.ice_melting_temperature(p_pa, model.structures[0]))
        tp = solve_triple_hydrate_point(ti, p_pa, model, use_eos=True)
        assert tp is not None
        return tp.phi_kj

    arch_apex_P = float(brentq(_phi_at_tice, 80.0, 260.0, xtol=1e-3))
    arch_apex_T = float(reference.ice_melting_temperature(arch_apex_P * 1e5, model.structures[0]))

    p_locus_grid = np.unique(np.concatenate([
        np.linspace(3.0, 5.2, 8),
        np.linspace(5.4, 20.0, 12),
        np.linspace(25.0, 120.0, 14),
        np.linspace(125.0, arch_apex_P - 1.5, 10),
        np.array([arch_apex_P - 0.5, arch_apex_P - 0.1]),
    ]))
    locus = trace_triple_point_locus(p_locus_grid, model, use_eos=True, T_min=245.0, T_max=294.0)

    def _phi_at_250(p_bar: float) -> float:
        tp = solve_triple_hydrate_point(250.0, p_bar * 1e5, model, use_eos=True)
        assert tp is not None
        return tp.phi_kj

    # Below ~5 bar the lower ice branch is around 251 K; find where it hits 250 K or starts at 3 bar
    f_lo_3 = _phi_at_250(3.0)
    f_lo_5 = _phi_at_250(5.0)
    p_lo_start = 3.0 if f_lo_3 * f_lo_5 > 0 else float(brentq(_phi_at_250, 3.0, 5.0, xtol=1e-3))

    assert locus.quintuple_P_bar is not None and locus.quintuple_T_K is not None
    qP = float(locus.quintuple_P_bar)
    qT = float(locus.quintuple_T_K)

    # Upper stability envelopes: max T_diss (all hydrates) and upper TS-I limit on the ridge
    p_env = np.unique(np.array([
        3.0, 5.0, qP, 7.5, 10.0, 15.0, 20.0, 35.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, pure_ts1_P_ridge, 350.0, 400.0, 450.0,
    ]))
    t_diss_max = np.empty_like(p_env)
    t_ts1_max = np.full_like(p_env, np.nan)
    for i_p, p_val in enumerate(p_env):
        p_int = int(round(p_val))
        if abs(p_val - p_int) < 1e-6 and p_int in ridges_eos:
            rg_e = ridges_eos[p_int]
        else:
            rg_e = compute_three_struct_ridge(float(p_val) * 1e5, model, use_eos=True, n_y=81)
        t_max_here = float(np.nanmax(rg_e.T_best))
        t_diss_max[i_p] = t_max_here
        if p_val > qP + 1e-3:
            ts1_ts = [float(t) for t, w in zip(rg_e.T_best, rg_e.winners) if w == "TS1"]
            if ts1_ts:
                t_ts1_max[i_p] = max(ts1_ts)
        elif abs(p_val - qP) <= 1e-3:
            t_ts1_max[i_p] = qT

    fig = plt.figure(figsize=(16.0, 9.2))
    gs = fig.add_gridspec(2, 4, hspace=0.33, wspace=0.28)
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]

    for idx, p in enumerate(pressures):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        rg = ridges_eos[p]
        rid = ridges_id[p]
        _plot_ridge_curves(
            ax,
            rg,
            show_metastable=True,
            show_legend=(idx == 0),
            show_quads=True,
            show_vle=True,
            show_tice=False,
            ideal_rg=rid,
        )
        t_lo = min(float(np.nanmin(rg.T_best)), 275.0 if p <= 5 else 279.5) - 0.8
        t_hi = max(float(np.nanmax(rg.T_best)), float(np.nanmax(rid.T_best))) + 1.2
        if p >= 50:
            t_lo = 281.0 if p < 300 else 282.0
            t_hi = 295.4 if p == 50 else 297.2 if p == 200 else 299.2
            ax.text(
                0.04, 0.94, f"Ideal gas max: {np.nanmax(rid.T_best):.1f} K",
                transform=ax.transAxes, fontsize=7.0, color="#333333", va="top", ha="left",
            )
        ax.set_ylim(t_lo, t_hi)
        vle_tag = " + VLE" if rg.vle_plateau is not None else ""
        if p == 15:
            vle_tag = " + TS-I VLE"
        seq_str = "→".join(LABELS[s] for s in dict.fromkeys(w for w in rg.winners if w))
        ax.set_title(f"{panel_labels[idx]} $P={p}$ bar ({seq_str}{vle_tag})", fontsize=9.2)
        if idx // 4 == 1:
            ax.set_xlabel(r"Fluid $\mathrm{CH_3CF_3}$ fraction $y_2$")
        if idx % 4 == 0:
            ax.set_ylabel(r"$T_{\mathrm{diss}}$ [K]")

    # Panel (h) (bottom-right): shaded, non-piercing P-T topology map (3-450 bar)
    ax_pt = fig.add_subplot(gs[1, 3])
    T_sat = np.linspace(245.0, 298.5, 160)
    ps_chf3 = [pr_eos_psat(float(t), model.guests[0]) for t in T_sat]
    ps_hfc = [pr_eos_psat(float(t), model.guests[1]) for t in T_sat]

    p_ice = np.geomspace(3.0, 450.0, 100)
    t_ice = [reference.ice_melting_temperature(float(p * 1e5), model.structures[0]) for p in p_ice]

    # Stable red arch: T_w_lo -> arch apex -> T_w_hi (P > qP) -> (qT, qP)
    m_lo = np.isfinite(locus.T_water_lo) & (locus.T_water_lo >= 250.0) & (locus.P_bar >= 3.0)
    m_hi_stab = np.isfinite(locus.T_water_hi) & (locus.P_bar > qP)
    arch_T = np.concatenate([
        locus.T_water_lo[m_lo],
        [arch_apex_T],
        locus.T_water_hi[m_hi_stab][::-1],
        [qT],
    ])
    arch_P = np.concatenate([
        locus.P_bar[m_lo],
        [arch_apex_P],
        locus.P_bar[m_hi_stab][::-1],
        [qP],
    ])

    # Stable green boundary: P <= qP only (terminates cleanly at quintuple star)
    m_f_stab = np.isfinite(locus.T_fluid) & (locus.P_bar < qP)
    green_T = np.concatenate([locus.T_fluid[m_f_stab], [qT]])
    green_P = np.concatenate([locus.P_bar[m_f_stab], [qP]])

    # Upper TS-I limit curve for P >= qP
    m_ts1 = np.isfinite(t_ts1_max)
    ts1_lim_T = t_ts1_max[m_ts1]
    ts1_lim_P = p_env[m_ts1]

    # Shaded 4-regime polygons (behind grid/lines)
    poly_3h_T = np.concatenate([[arch_T[0]], arch_T, green_T[::-1], [green_T[0]]])
    poly_3h_P = np.concatenate([[3.0], arch_P, green_P[::-1], [3.0]])
    ax_pt.fill(poly_3h_T, poly_3h_P, facecolor=TRIANGLE_FC, alpha=0.28, edgecolor="none", zorder=1)

    poly_br_T = np.concatenate([[248.0, 248.0], [ts1_lim_T[-1]], ts1_lim_T[::-1], arch_T[::-1]])
    poly_br_P = np.concatenate([[arch_P[0], 450.0], [450.0], ts1_lim_P[::-1], arch_P[::-1]])
    ax_pt.fill(poly_br_T, poly_br_P, facecolor=COLORS["TS1"], alpha=0.09, edgecolor="none", zorder=1)

    ax_pt.fill_betweenx(p_env, t_diss_max, 300.0, facecolor="#d8d8d8", alpha=0.55, edgecolor="none", zorder=1)

    ax_pt.semilogy(T_sat, [p / 1e5 if p else np.nan for p in ps_chf3], color=COLORS["CS1"], ls="--", lw=1.15, alpha=0.85, label=r"$P_{\mathrm{sat}}(\mathrm{CHF_3})$", zorder=3)
    ax_pt.semilogy(T_sat, [p / 1e5 if p else np.nan for p in ps_hfc], color=COLORS["CS2"], ls="--", lw=1.15, alpha=0.85, label=r"$P_{\mathrm{sat}}(\mathrm{CH_3CF_3})$", zorder=3)
    ax_pt.semilogy(t_ice, p_ice, color=ICE_COLOR, ls="-.", lw=1.15, alpha=0.85, label=r"$T_{\mathrm{ice}}(P)$", zorder=3)

    ax_pt.semilogy(arch_T, arch_P, color=COLORS["TS1"], lw=2.2, label=r"$W+\mathrm{CS\text{-}I}+\mathrm{TS\text{-}I}+\mathrm{CS\text{-}II}$", zorder=6)
    ax_pt.semilogy(green_T, green_P, color="#2ca02c", lw=2.2, label=r"$\mathrm{CS\text{-}I}+\mathrm{TS\text{-}I}+\mathrm{CS\text{-}II}+F$", zorder=6)
    ax_pt.semilogy(ts1_lim_T, ts1_lim_P, color=DARK_COLORS["TS1"], ls="--", lw=1.4, label=r"Upper TS-I limit", zorder=5)
    ax_pt.semilogy(t_diss_max, p_env, color="#555555", lw=1.3, label=r"Max $T_{\mathrm{diss}}$", zorder=5)

    ax_pt.plot(arch_apex_T, arch_apex_P, "o", color=COLORS["TS1"], markeredgecolor="k", ms=5.5, zorder=9)
    ax_pt.annotate(
        f"Arch apex\n({arch_apex_T:.1f} K, {arch_apex_P:.0f} bar)",
        xy=(arch_apex_T, arch_apex_P),
        xytext=(249.5, 225.0),
        fontsize=6.3,
        color=DARK_COLORS["TS1"],
        arrowprops=dict(arrowstyle="->", color=DARK_COLORS["TS1"], lw=0.75),
        zorder=10,
    )

    ax_pt.plot(
        qT,
        qP,
        marker="*",
        color=TRIANGLE_FC,
        markeredgecolor=TRIANGLE_EC,
        ms=11.5,
        zorder=10,
        label="5-phase quintuple",
    )
    ax_pt.annotate(
        f"5-phase\n({qT:.1f} K, {qP:.1f} bar)",
        xy=(qT, qP),
        xytext=(252.5, 6.2),
        fontsize=6.0,
        arrowprops=dict(arrowstyle="->", lw=0.75),
        zorder=10,
    )

    ax_pt.text(
        264.5, 45.0,
        "3-hydrate\ntriangle\n(CS-I+TS-I+CS-II)",
        fontsize=6.0,
        color="#6b4500",
        ha="center",
        va="center",
        weight="bold",
        zorder=8,
    )
    ax_pt.text(
        250.5, 360.0,
        "TS-I bridges W–F\n(no 3H triangle)",
        fontsize=6.0,
        color=DARK_COLORS["TS1"],
        ha="left",
        va="center",
        zorder=8,
    )
    ax_pt.text(
        294.5, 42.0,
        "W + F only",
        fontsize=6.2,
        color="#444444",
        ha="center",
        va="center",
        rotation=90,
        zorder=8,
    )

    for p_mk in (5, 10, 15, 20, 50, 200, 350):
        ax_pt.axhline(p_mk, color="lightgray", ls=":", lw=0.65, zorder=2)

    ax_pt.set_xlim(248.0, 299.0)
    ax_pt.set_ylim(3.0, 450.0)
    ax_pt.set_xlabel("Temperature $T$ [K]")
    ax_pt.set_ylabel("Pressure $P$ [bar]")
    ax_pt.set_title(r"(h) $P$–$T$ Topology Map (TS-I & 3H Regimes)", fontsize=9.2)
    ax_pt.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.01),
        fontsize=4.6,
        labelspacing=0.16,
        handlelength=1.1,
        handletextpad=0.35,
        borderpad=0.22,
        framealpha=0.92,
    )
    ax_pt.grid(True, which="both", alpha=0.20, zorder=2)

    fig.suptitle(
        r"$\mathrm{CHF_3} + \mathrm{CH_3CF_3}$: Gas-Liquefaction (PR-EOS + VLE) vs. Ideal-Gas Dissociation Ridges (5–350 bar) & $P$–$T$ Regime Map",
        fontsize=12.6,
    )
    _save_fig(fig, "fig1_pressure_and_liquefaction")
    plt.close(fig)

    summary_ridges = {}
    for p in summary_pressures:
        rg = ridges_eos[p]
        rid = ridges_id[p]
        summary_ridges[f"{p}bar"] = {
            "T_ice_K": float(rg.T_ice),
            "eos_seq": list(dict.fromkeys(w for w in rg.winners if w)),
            "ideal_seq": list(dict.fromkeys(w for w in rid.winners if w)),
            "eos_T_min_K": float(np.nanmin(rg.T_best)),
            "eos_T_max_K": float(np.nanmax(rg.T_best)),
            "ideal_T_max_K": float(np.nanmax(rid.T_best)),
            "quads": [
                {
                    "label": q.label,
                    "structures": list(q.structures),
                    "y2_gas": float(q.y2_gas),
                    "T_K": float(q.T),
                }
                for q in rg.quads
            ],
            "vle_plateau": (
                {
                    "structure": rg.vle_plateau.structure,
                    "T_K": float(rg.vle_plateau.T),
                    "y2_vapor": float(rg.vle_plateau.y2_vapor),
                    "y2_liquid": float(rg.vle_plateau.y2_liquid),
                }
                if rg.vle_plateau is not None
                else None
            ),
        }

    locus_summary = {
        "quintuple_P_bar": locus.quintuple_P_bar,
        "quintuple_T_K": locus.quintuple_T_K,
        "triple_arch_apex_P_bar": arch_apex_P,
        "triple_arch_apex_T_K": arch_apex_T,
        "pure_ch3cf3_ts1_P_273K_bar": pure_ts1_P_273,
        "pure_ch3cf3_ts1_P_ridge_bar": pure_ts1_P_ridge,
        "pure_ch3cf3_ts1_T_50bar_K": pure_ts1_T_50bar,
        "points": [
            {
                "P_bar": float(p),
                "T_water_lo_K": (None if not np.isfinite(tl) else float(tl)),
                "T_water_hi_K": (None if not np.isfinite(th) else float(th)),
                "T_fluid_K": (None if not np.isfinite(tf) else float(tf)),
            }
            for p, tl, th, tf in zip(locus.P_bar, locus.T_water_lo, locus.T_water_hi, locus.T_fluid)
        ],
    }
    return {"pressure_scan": summary_ridges, "triple_point_locus": locus_summary}


def make_fig2(model: BinaryTS1Model) -> tuple[ThreeStructRidgeResult, dict[float, ThreeStructSlice], dict]:
    """Fig 2: 2D overview at P = 50 bar (5.0 MPa)."""
    P_bar = 50.0
    P_Pa = P_bar * 1e5
    rg = compute_three_struct_ridge(P_Pa, model, use_eos=True, n_y=141)

    T_tri = 273.15
    T_mid = 282.00
    T_pinch = 283.00
    slices = {
        T_tri: extract_three_struct_slice(T_tri, P_Pa, model, use_eos=True, n_theta=320, n_s=10),
        T_mid: extract_three_struct_slice(T_mid, P_Pa, model, use_eos=True, n_theta=320, n_s=10),
        T_pinch: extract_three_struct_slice(T_pinch, P_Pa, model, use_eos=True, n_theta=320, n_s=10),
    }

    loc50 = trace_triple_point_locus(np.array([50.0]), model, use_eos=True, T_min=245.0, T_max=286.0)
    T_4ph = float(loc50.T_water_hi[0])
    T_4ph_lo = float(loc50.T_water_lo[0])

    fig = plt.figure(figsize=(13.4, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.24)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    subgs = gs[1, 1].subgridspec(2, 1, hspace=0.40)
    ax_d1 = fig.add_subplot(subgs[0, 0])
    ax_d2 = fig.add_subplot(subgs[1, 0])

    # (a) 3-phase dissociation curve (peritectic step: Q1 > Q2)
    _plot_ridge_curves(ax_a, rg, show_metastable=True, show_legend=False, show_quads=True, show_vle=True, show_tice=True)
    ax_a.axhline(T_4ph, color=TRIANGLE_EC, ls="--", lw=1.15, alpha=0.85, label=rf"$T_{{\mathrm{{4ph,hi}}}}={T_4ph:.2f}$ K")
    for Ts, ls_t in [(T_tri, ":"), (T_mid, ":"), (T_pinch, ":")]:
        ax_a.axhline(Ts, color="gray", ls=ls_t, lw=0.95, alpha=0.8)
    ax_a.text(0.02, T_tri + 0.35, "273.15 K", fontsize=7.8, color="dimgray")
    ax_a.text(0.02, T_mid - 1.10, "282.00 K", fontsize=7.8, color="dimgray")
    ax_a.text(0.02, T_pinch + 0.30, "283.00 K", fontsize=7.8, color="dimgray")

    for idx_q, q in enumerate(rg.quads):
        dx, dy = (6, 20) if idx_q == 0 else (-20, -34)
        ax_a.annotate(
            f"$Q_{idx_q+1}$: $y_2={q.y2_gas:.3f}$\n$T={q.T:.2f}$ K",
            xy=(q.y2_gas, q.T),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            arrowprops=dict(arrowstyle="->", lw=0.8),
        )
    ax_a.set_ylim(271.5, 293.8)
    ax_a.set_xlabel(r"Fluid-phase $\mathrm{CH_3CF_3}$ mole fraction $y_2$")
    ax_a.set_ylabel("Temperature $T$ [K]")
    ax_a.set_title(r"(a) 3-phase dissociation curve (CS-I $\rightarrow$ TS-I $\rightarrow$ CS-II)")
    ax_a.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # (b) (f1, f2) at 273.15 K
    _plot_f_slice(
        ax_b,
        slices[T_tri],
        title=f"(b) Stability map in $(f_1, f_2)$ space at $T = {T_tri:.2f}$ K",
    )

    # (c) (r1, r2) at 273.15 K showing 3-hydrate triangle + zoom boxes for (d1) and (d2)
    _plot_r_slice(ax_c, slices[T_tri])
    d1_x0, d1_x1, d1_y0, d1_y1 = 0.043, 0.072, 0.045, 0.073
    d2_x0, d2_x1, d2_y0, d2_y1 = -0.0002, 0.0034, 0.0578, 0.0591
    ax_c.add_patch(
        Rectangle(
            (d1_x0, d1_y0),
            d1_x1 - d1_x0,
            d1_y1 - d1_y0,
            fill=False,
            edgecolor=DARK_COLORS["TS1"],
            ls="--",
            lw=1.15,
            zorder=8,
        )
    )
    ax_c.text(0.0735, 0.068, "d1", fontsize=8.0, color=DARK_COLORS["TS1"], weight="bold", va="center")
    ax_c.add_patch(
        Rectangle(
            (d2_x0, d2_y0),
            d2_x1 - d2_x0,
            d2_y1 - d2_y0,
            fill=False,
            edgecolor=DARK_COLORS["CS2"],
            ls="--",
            lw=1.15,
            zorder=8,
        )
    )
    ax_c.text(0.0018, 0.0622, "d2", fontsize=8.0, color=DARK_COLORS["CS2"], weight="bold", va="center", ha="center")
    ax_c.set_xlim(-0.004, 0.145)
    ax_c.set_ylim(-0.004, 0.095)
    ax_c.set_xlabel(r"$\mathrm{CHF_3}$ / water ratio $r_1$")
    ax_c.set_ylabel(r"$\mathrm{CH_3CF_3}$ / water ratio $r_2$")
    ax_c.set_title(f"(c) Composition slice at $T = {T_tri:.2f}$ K (interior 3-hydrate triangle)")
    ax_c.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    ax_c.grid(True, alpha=0.28)

    # (d1) Top zoom: red TS-I region (282.00 K connected to CS-II vs 283.00 K above Q2)
    _plot_r_slice(
        ax_d1,
        slices[T_mid],
        alpha_fill=0.22,
        ls_edge="--",
        lw_edge=1.3,
        show_stoich=False,
        show_tielines=False,
    )
    _plot_r_slice(
        ax_d1,
        slices[T_pinch],
        alpha_fill=0.68,
        ls_edge="-",
        lw_edge=2.0,
        show_stoich=False,
        show_tielines=True,
    )
    ax_d1.annotate(
        "282.00 K TS-I\n(dashed, below $Q_2$)",
        xy=(0.049, 0.066),
        xytext=(0.044, 0.049),
        fontsize=7.0,
        color="#7a2626",
        arrowprops=dict(arrowstyle="->", color="#7a2626", lw=0.75, ls="--"),
    )
    ax_d1.annotate(
        "283.00 K TS-I\n(solid, above $Q_2$)",
        xy=(0.059, 0.058),
        xytext=(0.060, 0.067),
        fontsize=7.0,
        color=DARK_COLORS["TS1"],
        arrowprops=dict(arrowstyle="->", color=DARK_COLORS["TS1"], lw=0.8),
    )
    d1_handles = [
        Line2D([0], [0], color=COLORS["TS1"], ls="--", lw=1.4, label=f"TS-I ({T_mid:.2f} K)"),
        Line2D([0], [0], color=COLORS["TS1"], ls="-", lw=2.0, label=f"TS-I ({T_pinch:.2f} K)"),
        Patch(facecolor=BAND_COLOR, alpha=0.45, label="2-phase band"),
    ]
    ax_d1.legend(handles=d1_handles, loc="lower right", fontsize=6.7, framealpha=0.92)
    ax_d1.set_xlim(d1_x0, d1_x1)
    ax_d1.set_ylim(d1_y0, d1_y1)
    ax_d1.set_xlabel(r"$\mathrm{CHF_3}$ / water ratio $r_1$")
    ax_d1.set_ylabel(r"$r_2$")
    ax_d1.set_title(f"(d1) Zoom on TS-I: {T_mid:.2f} K vs. {T_pinch:.2f} K (above $Q_2=282.50$ K)", fontsize=9.4)
    ax_d1.grid(True, alpha=0.28)

    # (d2) Bottom zoom: orange CS-II region (282.00 K connected vs 283.00 K pinched-off island)
    _plot_r_slice(
        ax_d2,
        slices[T_mid],
        alpha_fill=0.22,
        ls_edge="--",
        lw_edge=1.3,
        show_stoich=False,
        show_tielines=False,
    )
    _plot_r_slice(
        ax_d2,
        slices[T_pinch],
        alpha_fill=0.68,
        ls_edge="-",
        lw_edge=2.0,
        show_stoich=False,
        show_tielines=True,
    )
    ax_d2.annotate(
        "282.00 K CS-II\n(TS-I+CS-II band)",
        xy=(0.0020, 0.05842),
        xytext=(0.00215, 0.05790),
        fontsize=6.8,
        color=DARK_COLORS["CS2"],
        arrowprops=dict(arrowstyle="->", color=DARK_COLORS["CS2"], lw=0.75, ls="--"),
    )
    ax_d2.annotate(
        "283.00 K CS-II\n(retracted, solid)",
        xy=(0.0008, 0.0587),
        xytext=(0.0013, 0.05885),
        fontsize=6.9,
        color=DARK_COLORS["CS2"],
        arrowprops=dict(arrowstyle="->", color=DARK_COLORS["CS2"], lw=0.8),
    )
    d2_handles = [
        Line2D([0], [0], color=COLORS["CS2"], ls="--", lw=1.4, label=f"CS-II ({T_mid:.2f} K)"),
        Line2D([0], [0], color=COLORS["CS2"], ls="-", lw=2.0, label=f"CS-II ({T_pinch:.2f} K)"),
        Patch(facecolor=BAND_COLOR, alpha=0.45, label="2-phase band"),
    ]
    ax_d2.legend(handles=d2_handles, loc="lower left", fontsize=6.7, framealpha=0.92)
    ax_d2.set_xlim(d2_x0, d2_x1)
    ax_d2.set_ylim(d2_y0, d2_y1)
    ax_d2.set_xlabel(r"$\mathrm{CHF_3}$ / water ratio $r_1$")
    ax_d2.set_ylabel(r"$r_2$")
    ax_d2.set_title(f"(d2) Zoom on CS-II: connected ({T_mid:.2f} K) vs. retracted ({T_pinch:.2f} K)", fontsize=9.4)
    ax_d2.grid(True, alpha=0.28)

    fig.suptitle(
        r"$\mathrm{CHF_3} + \mathrm{CH_3CF_3}$ Mixed Hydrate Phase Behavior at $P = 50$ bar (5.0 MPa, PR-EOS + 9-Cage Wyckoff)",
        fontsize=12.8,
    )
    fig.subplots_adjust(top=0.92, bottom=0.065, left=0.065, right=0.98)
    _save_fig(fig, "fig2_atlas_50bar_2d")
    plt.close(fig)

    sl_tri = slices[T_tri]
    tp = sl_tri.triple
    assert tp is not None and tp.inside
    tp_hs1 = solve_triple_hydrate_point(T_tri, P_Pa, model, use_eos=True, include_hs1=True)
    summary = {
        "P_bar": P_bar,
        "T_ice_K": float(rg.T_ice),
        "T_4ph_water_hi_K": T_4ph,
        "T_4ph_water_lo_K": T_4ph_lo,
        "triple_273K": {
            "f1_MPa": float(tp.f1_Pa / 1e6),
            "f2_MPa": float(tp.f2_Pa / 1e6),
            "phi_kj": float(tp.phi_kj),
            "hs1_margin_kj": (float(tp_hs1.hs1_margin_kj) if tp_hs1 and tp_hs1.hs1_margin_kj is not None else None),
            "r_vertices": {k: list(v) for k, v in tp.r_vertices.items()},
            "z2r_vertices": {k: list(v) for k, v in tp.z2r_vertices.items()},
        },
        "quads": [
            {"label": q.label, "structures": list(q.structures), "y2_gas": float(q.y2_gas), "T_K": float(q.T)}
            for q in rg.quads
        ],
    }
    return rg, slices, summary


def make_fig3(model: BinaryTS1Model, rg50: ThreeStructRidgeResult) -> None:
    """Fig 3: Dual 3D stability & coexistence volumes at P = 50 bar showing the CLOSED 3H prism."""
    P_Pa = 50.0e5
    T_min = 254.0
    T_max = float(np.nanmax(rg50.T_best))
    T_ice = rg50.T_ice

    loc50 = trace_triple_point_locus(np.array([50.0]), model, use_eos=True, T_min=245.0, T_max=286.0)
    T_4ph_hi = float(loc50.T_water_hi[0])
    T_4ph_lo = float(loc50.T_water_lo[0])

    T_levels = np.unique(
        np.concatenate([
            np.array([254.0, 255.0, 256.0, T_4ph_lo + 0.15]),
            np.linspace(T_4ph_lo + 0.5, T_ice, 10),
            np.linspace(T_ice, T_4ph_hi, 5),
            np.linspace(T_4ph_hi + 0.4, T_max - 0.1, 14),
        ])
    )
    slices = [
        extract_three_struct_slice(float(T), P_Pa, model, use_eos=True, n_theta=180, n_s=6)
        for T in T_levels
    ]

    fig = plt.figure(figsize=(14.4, 6.6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    for sl in slices:
        is_ice = abs(sl.T - T_ice) < 1e-3
        for s in PRIMARY_STRUCTS:
            col = COLORS[s]
            for lp in sl.loops_r[s]:
                r1, r2 = lp[:, 0], lp[:, 1]
                rt = r1 + r2
                z2 = np.where(rt > 0.0, r2 / rt, 0.0)
                t_arr = np.full_like(r1, sl.T)
                ec = ICE_COLOR if is_ice else col
                lw = 1.4 if is_ice else 0.55
                alp = 0.28 if is_ice else 0.20
                ax1.add_collection3d(
                    Poly3DCollection([list(zip(z2, rt, t_arr))], facecolor=col, edgecolor=ec, alpha=alp, linewidths=lw)
                )
                ax2.add_collection3d(
                    Poly3DCollection([list(zip(r1, r2, t_arr))], facecolor=col, edgecolor=ec, alpha=alp, linewidths=lw)
                )
        for band in sl.coexistence_bands:
            poly_r = band.polygon_r
            poly_z = band.polygon_z2r(n_cap=6)
            ax1.add_collection3d(
                Poly3DCollection(
                    [list(zip(poly_z[:, 0], poly_z[:, 1], np.full(len(poly_z), sl.T)))],
                    facecolor=BAND_COLOR, edgecolor="#666666", alpha=0.14, linewidths=0.35,
                )
            )
            ax2.add_collection3d(
                Poly3DCollection(
                    [list(zip(poly_r[:, 0], poly_r[:, 1], np.full(len(poly_r), sl.T)))],
                    facecolor=BAND_COLOR, edgecolor="#666666", alpha=0.14, linewidths=0.35,
                )
            )
        if sl.triple is not None and sl.triple.inside:
            tri_z = sl.triple.triangle_polygon_z2r(n_edge=8)
            tri_r = sl.triple.triangle_polygon_r()
            ax1.add_collection3d(
                Poly3DCollection(
                    [list(zip(tri_z[:, 0], tri_z[:, 1], np.full(len(tri_z), sl.T)))],
                    facecolor=TRIANGLE_FC, edgecolor=TRIANGLE_EC, alpha=0.32, linewidths=0.75,
                )
            )
            ax2.add_collection3d(
                Poly3DCollection(
                    [list(zip(tri_r[:, 0], tri_r[:, 1], np.full(len(tri_r), sl.T)))],
                    facecolor=TRIANGLE_FC, edgecolor=TRIANGLE_EC, alpha=0.32, linewidths=0.75,
                )
            )

    for s in PRIMARY_STRUCTS:
        mask = np.array([w == s for w in rg50.winners], dtype=bool)
        r1 = rg50.r1[s]
        r2 = rg50.r2[s]
        rt = r1 + r2
        z2 = np.where(rt > 0.0, r2 / rt, np.nan)
        Td = rg50.T_diss[s]
        ax1.plot(np.where(mask, z2, np.nan), np.where(mask, rt, np.nan), np.where(mask, Td, np.nan), color=DARK_COLORS[s], lw=2.6, label=f"{LABELS[s]} ridge")
        ax2.plot(np.where(mask, r1, np.nan), np.where(mask, r2, np.nan), np.where(mask, Td, np.nan), color=DARK_COLORS[s], lw=2.6, label=f"{LABELS[s]} ridge")

    for idx_q, q in enumerate(rg50.quads):
        z_q, r_q = tieline_curve_z2r(q.r_first, q.r_second, 12)
        lbl_q = "4-phase tie-line ($Q_1, Q_2$)" if idx_q == 0 else None
        ax1.plot(z_q, r_q, np.full_like(z_q, q.T), "k-o", lw=1.8, ms=3.8, markevery=[0, len(z_q) - 1], label=lbl_q)
        ax2.plot([q.r_first[0], q.r_second[0]], [q.r_first[1], q.r_second[1]], [q.T, q.T], "k-o", lw=1.8, ms=3.8, label=lbl_q)

    legend_handles = [
        Patch(facecolor=COLORS["CS1"], alpha=0.5, label="CS-I single phase"),
        Patch(facecolor=COLORS["TS1"], alpha=0.5, label="TS-I single phase"),
        Patch(facecolor=COLORS["CS2"], alpha=0.5, label="CS-II single phase"),
        Patch(facecolor=BAND_COLOR, alpha=0.4, label="2-phase coexistence"),
        Patch(facecolor=TRIANGLE_FC, edgecolor=TRIANGLE_EC, alpha=0.5, label=rf"Closed 3H prism ({T_4ph_lo:.1f}–{T_4ph_hi:.1f} K)"),
    ]
    for ax in (ax1, ax2):
        ax.plot([], [], [], color=ICE_COLOR, lw=1.6, label=rf"$T_{{\mathrm{{ice}}}}={T_ice:.2f}$ K contour")
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=legend_handles + h[-1:], loc="upper left", fontsize=7.0, framealpha=0.9)

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.055, 0.145)
    ax1.set_zlim(T_min, T_max + 0.8)
    ax1.set_xlabel(r"Hydrate $\mathrm{CH_3CF_3}$ fraction $z_2$", labelpad=8)
    ax1.set_ylabel(r"Total guest/water $r$", labelpad=8)
    ax1.set_zlabel(r"Temperature $T$ [K]", labelpad=6)
    ax1.set_title("(a) 3D stability volumes in $(z_2, r, T)$")
    ax1.view_init(elev=24, azim=-122)

    ax2.set_xlim(0.0, 0.145)
    ax2.set_ylim(0.0, 0.125)
    ax2.set_zlim(T_min, T_max + 0.8)
    ax2.set_xlabel(r"$\mathrm{CHF_3}$ / water $r_1$", labelpad=8)
    ax2.set_ylabel(r"$\mathrm{CH_3CF_3}$ / water $r_2$", labelpad=8)
    ax2.set_zlabel(r"Temperature $T$ [K]", labelpad=6)
    ax2.set_title("(b) 3D stability volumes in $(r_1, r_2, T)$")
    ax2.view_init(elev=23, azim=34)

    fig.suptitle(
        r"3D Hydrate Stability Volumes & Closed CS-I+TS-I+CS-II Prism: $\mathrm{CHF_3}+\mathrm{CH_3CF_3}$ at $P = 50$ bar",
        fontsize=12.6,
    )
    fig.tight_layout()
    _save_fig(fig, "fig3_atlas_50bar_3d")
    plt.close(fig)


def make_fig4(model: BinaryTS1Model) -> dict:
    """Fig 4: VLE liquefaction showcase — 10 bar (CS-II plateau + crease) & 15 bar (TS-I VLE plateau!)."""
    rg10 = compute_three_struct_ridge(10.0e5, model, use_eos=True, n_y=141)
    rg15 = compute_three_struct_ridge(15.0e5, model, use_eos=True, n_y=141)
    sl10 = extract_three_struct_slice(273.15, 10.0e5, model, use_eos=True, n_theta=280, n_s=10)
    sl15 = extract_three_struct_slice(283.00, 15.0e5, model, use_eos=True, n_theta=300, n_s=10)

    fig = plt.figure(figsize=(15.4, 9.8))
    ax_a = fig.add_subplot(2, 3, 1)
    ax_b = fig.add_subplot(2, 3, 2)
    ax_c = fig.add_subplot(2, 3, 3)
    ax_d = fig.add_subplot(2, 3, 4)
    ax_e = fig.add_subplot(2, 3, 5)
    ax_f = fig.add_subplot(2, 3, 6, projection="3d")

    # Top row: P = 10 bar
    _plot_ridge_curves(ax_a, rg10, show_metastable=True, show_legend=True, show_quads=True, show_vle=True, show_tice=True)
    ax_a.axhline(273.15, color="gray", ls=":", lw=1.0)
    ax_a.text(0.98, 273.45, "273.15 K", ha="right", fontsize=7.8, color="dimgray")
    if rg10.vle_plateau is not None:
        vp = rg10.vle_plateau
        ax_a.annotate(
            f"CS-II VLE plateau\n$T={vp.T:.2f}$ K",
            xy=(0.5 * (vp.y2_vapor + vp.y2_liquid), vp.T),
            xytext=(0.56, 277.8),
            ha="center",
            fontsize=7.4,
            color=VLE_COLOR,
            arrowprops=dict(arrowstyle="->", color=VLE_COLOR, lw=0.8),
        )
    ax_a.set_ylim(271.5, 284.5)
    ax_a.set_xlabel(r"Fluid $\mathrm{CH_3CF_3}$ mole fraction $y_2$")
    ax_a.set_ylabel("Temperature $T$ [K]")
    ax_a.set_title("(a) $P=10$ bar: CS-II VLE + TS-I eutectic valley")

    _plot_f_slice(
        ax_b,
        sl10,
        title="(b) $P=10$ bar, $T=273.15$ K: VLE pinch on TS-I",
    )

    _plot_r_slice(ax_c, sl10)
    ax_c.set_xlim(-0.004, 0.145)
    ax_c.set_ylim(-0.004, 0.095)
    ax_c.set_xlabel(r"$\mathrm{CHF_3}$ / water $r_1$")
    ax_c.set_ylabel(r"$\mathrm{CH_3CF_3}$ / water $r_2$")
    ax_c.set_title("(c) $P=10$ bar, $T=273.15$ K: crease on TS-I & triangle")
    ax_c.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax_c.grid(True, alpha=0.28)

    # Bottom row: P = 15 bar (TS-I 4-phase VLE plateau!) + 3D 10 bar crease volume
    _plot_ridge_curves(ax_d, rg15, show_metastable=True, show_legend=False, show_quads=True, show_vle=True, show_tice=False)
    ax_d.axhline(283.00, color="gray", ls=":", lw=1.0)
    ax_d.text(0.98, 283.08, "283.00 K", ha="right", fontsize=7.6, color="dimgray")
    if rg15.vle_plateau is not None:
        vp15 = rg15.vle_plateau
        ax_d.annotate(
            f"TS-I VLE plateau\n$T={vp15.T:.2f}$ K\n$y_2\\in[{vp15.y2_vapor:.2f},{vp15.y2_liquid:.2f}]$",
            xy=(0.5 * (vp15.y2_vapor + vp15.y2_liquid), vp15.T),
            xytext=(0.55, 285.05),
            ha="center",
            fontsize=7.5,
            color=VLE_COLOR,
            arrowprops=dict(arrowstyle="->", color=VLE_COLOR, lw=0.8),
        )
    ax_d.set_ylim(281.5, 286.6)
    ax_d.set_xlabel(r"Fluid $\mathrm{CH_3CF_3}$ mole fraction $y_2$")
    ax_d.set_ylabel("Temperature $T$ [K]")
    ax_d.set_title("(d) $P=15$ bar: 4-phase $W$+TS-I+$V$+$L$ plateau")

    _plot_f_slice(
        ax_e,
        sl15,
        title="(e) $P=15$ bar, $T=283.00$ K: VLE pinch on TS-I",
        clip_factor=1.10,
    )

    # (f) 3D (z2, r, T) at P = 10 bar with bold VLE crease sweeping CS-I -> TS-I -> CS-II
    T_levels = np.unique(
        np.concatenate([
            np.linspace(255.0, rg10.T_ice, 10),
            np.linspace(rg10.T_ice, 282.85, 14),
        ])
    )
    for Tv in T_levels:
        sl3 = extract_three_struct_slice(float(Tv), 10.0e5, model, use_eos=True, n_theta=160, n_s=6)
        is_ice = abs(sl3.T - rg10.T_ice) < 1e-3
        for s in PRIMARY_STRUCTS:
            col = COLORS[s]
            for lp in sl3.loops_r[s]:
                r1, r2 = lp[:, 0], lp[:, 1]
                rt = r1 + r2
                z2 = np.where(rt > 0.0, r2 / rt, 0.0)
                t_arr = np.full_like(r1, sl3.T)
                ax_f.add_collection3d(
                    Poly3DCollection(
                        [list(zip(z2, rt, t_arr))],
                        facecolor=col,
                        edgecolor=(ICE_COLOR if is_ice else col),
                        alpha=(0.28 if is_ice else 0.18),
                        linewidths=(1.2 if is_ice else 0.5),
                    )
                )

    T_crease = np.linspace(255.0, 282.90, 42)
    cz_list, cr_list, ct_list, cs_list = [], [], [], []
    for Tv in T_crease:
        slc = extract_three_struct_slice(float(Tv), 10.0e5, model, use_eos=True, n_theta=120, n_s=4)
        if slc.vle_crease is not None:
            vc = slc.vle_crease
            rt = vc.r[0] + vc.r[1]
            cz_list.append(vc.r[1] / rt)
            cr_list.append(rt)
            ct_list.append(float(Tv))
            cs_list.append(vc.structure)
    ax_f.plot(cz_list, cr_list, ct_list, color=VLE_COLOR, lw=3.0, zorder=12, label=r"VLE crease ($H+V+L$)")
    if rg10.vle_plateau is not None:
        vp = rg10.vle_plateau
        rt_p = vp.r[0] + vp.r[1]
        ax_f.scatter([vp.r[1] / rt_p], [rt_p], [vp.T], color=VLE_COLOR, marker="D", s=42, zorder=14, label="4-phase summit")

    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.055, 0.145)
    ax_f.set_zlim(255.0, 284.0)
    ax_f.set_xlabel(r"$z_2$", labelpad=6)
    ax_f.set_ylabel(r"$r$", labelpad=6)
    ax_f.set_zlabel(r"$T$ [K]", labelpad=5)
    ax_f.set_title("(f) 3D $(z_2, r, T)$ at 10 bar: crease sweeps all 3 phases")
    ax_f.view_init(elev=22, azim=-120)
    ax_f.legend(loc="upper left", fontsize=7.0, framealpha=0.9)

    fig.suptitle(
        r"$\mathrm{CHF_3} + \mathrm{CH_3CF_3}$ Gas-Liquefaction Regimes: 3-Phase VLE Crease (10 bar) & Direct TS-I VLE Plateau (15 bar)",
        fontsize=12.4,
    )
    fig.tight_layout()
    _save_fig(fig, "fig4_vle_regimes_10bar_15bar")
    plt.close(fig)

    crease_seq = list(dict.fromkeys(cs_list))
    rg20 = compute_three_struct_ridge(20.0e5, model, use_eos=True, n_y=121)
    return {
        "10bar_vle_crease_sequence": crease_seq,
        "10bar_273K_crease": (
            {
                "structure": sl10.vle_crease.structure,
                "r": list(sl10.vle_crease.r),
                "y2_vapor": float(sl10.vle_crease.y2_vapor),
                "y2_liquid": float(sl10.vle_crease.y2_liquid),
            }
            if sl10.vle_crease is not None
            else None
        ),
        "10bar_vle_plateau": (
            {
                "structure": rg10.vle_plateau.structure,
                "T_K": float(rg10.vle_plateau.T),
                "y2_vapor": float(rg10.vle_plateau.y2_vapor),
                "y2_liquid": float(rg10.vle_plateau.y2_liquid),
            }
            if rg10.vle_plateau is not None
            else None
        ),
        "15bar_vle_plateau": (
            {
                "structure": rg15.vle_plateau.structure,
                "T_K": float(rg15.vle_plateau.T),
                "y2_vapor": float(rg15.vle_plateau.y2_vapor),
                "y2_liquid": float(rg15.vle_plateau.y2_liquid),
            }
            if rg15.vle_plateau is not None
            else None
        ),
        "15bar_283K_crease": (
            {
                "structure": sl15.vle_crease.structure,
                "r": list(sl15.vle_crease.r),
                "y2_vapor": float(sl15.vle_crease.y2_vapor),
                "y2_liquid": float(sl15.vle_crease.y2_liquid),
            }
            if sl15.vle_crease is not None
            else None
        ),
        "20bar_vle_plateau": (
            {
                "structure": rg20.vle_plateau.structure,
                "T_K": float(rg20.vle_plateau.T),
                "y2_vapor": float(rg20.vle_plateau.y2_vapor),
                "y2_liquid": float(rg20.vle_plateau.y2_liquid),
            }
            if rg20.vle_plateau is not None
            else None
        ),
    }


def make_fig5(model: BinaryTS1Model, sl50_273: ThreeStructSlice) -> dict:
    """Fig 5: Option B — water-ratio (r)-driven TS-I formation at P = 50 bar (5.0 MPa)."""
    P_Pa = 50.0e5
    T_ice = float(reference.ice_melting_temperature(P_Pa, model.structures[0]))
    loc50 = trace_triple_point_locus(np.array([50.0]), model, use_eos=True, T_min=245.0, T_max=286.0)
    T_4ph_hi = float(loc50.T_water_hi[0])
    T_4ph_lo = float(loc50.T_water_lo[0])

    # Collect fluid-rich (H+F) and water-rich (W+H) (z2, T) boundaries across 255.0..284.0 K
    T_grid = np.unique(
        np.concatenate([
            np.array([255.0, 255.10, 255.20, 255.6, 256.2, T_4ph_lo - 0.10]),
            np.array([T_4ph_lo + 0.10]),
            np.linspace(258.5, T_ice, 8),
            np.linspace(T_ice, T_4ph_hi - 0.08, 4),
            np.linspace(T_4ph_hi + 0.08, 282.40, 8),
            np.linspace(282.60, 284.00, 5),
        ])
    )
    n_t = len(T_grid)
    zf_cs1_hi = np.full(n_t, np.nan)
    zf_ts1_lo = np.full(n_t, np.nan)
    zf_ts1_hi = np.full(n_t, 1.0)
    zf_cs2_lo = np.full(n_t, 1.0)
    pair_pts_w: dict[tuple[str, str], list[tuple[float, float, float]]] = {}

    for i, Tv in enumerate(T_grid):
        sl = extract_three_struct_slice(float(Tv), P_Pa, model, use_eos=True, n_theta=240, n_s=6)
        for v in sl.fluid_vertices:
            z1 = v.r_first[1] / (v.r_first[0] + v.r_first[1])
            z2 = v.r_second[1] / (v.r_second[0] + v.r_second[1])
            if v.pair == ("CS1", "TS1"):
                zf_cs1_hi[i], zf_ts1_lo[i] = z1, z2
            elif v.pair == ("TS1", "CS2"):
                zf_ts1_hi[i], zf_cs2_lo[i] = z1, z2
        for v in sl.water_vertices:
            z1 = v.r_first[1] / (v.r_first[0] + v.r_first[1])
            z2 = v.r_second[1] / (v.r_second[0] + v.r_second[1])
            pair_pts_w.setdefault(v.pair, []).append((float(Tv), z1, z2))

    # Build clean water-rich arrays for the 3 regimes: T <= T_4ph_lo, T_4ph_lo..T_4ph_hi, T >= T_4ph_hi
    w_mid_arr = np.array(sorted(pair_pts_w[("CS1", "CS2")], key=lambda x: x[0]))
    w_12_all = sorted(pair_pts_w.get(("CS1", "TS1"), []), key=lambda x: x[0])
    w_23_all = sorted(pair_pts_w.get(("TS1", "CS2"), []), key=lambda x: x[0])
    w_12_lo = np.array([p for p in w_12_all if p[0] < T_4ph_lo])
    w_23_lo = np.array([p for p in w_23_all if p[0] < T_4ph_lo])
    w_12_hi = np.array([p for p in w_12_all if p[0] > T_4ph_hi])
    w_23_hi = np.array([p for p in w_23_all if p[0] > T_4ph_hi])

    # Constant-z2 path at T = 273.15 K
    z2_path = 0.50
    r_grid = np.linspace(0.050, 0.130, 321)
    fracs = compute_lever_rule_water_fractions(sl50_273, z2_path, r_grid)

    fig = plt.figure(figsize=(15.8, 5.8))
    gs = fig.add_gridspec(1, 3, wspace=0.26)
    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.38)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[1, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # (a1) Fluid-rich limit (high r, H + F)
    ax_a1.fill_betweenx(T_grid, 0.0, zf_cs1_hi, color=COLORS["CS1"], alpha=0.45, zorder=1)
    ax_a1.fill_betweenx(T_grid, zf_cs1_hi, zf_ts1_lo, color=BAND_COLOR, alpha=0.38, zorder=1)
    ax_a1.fill_betweenx(T_grid, zf_ts1_lo, zf_ts1_hi, color=COLORS["TS1"], alpha=0.45, zorder=1)
    ax_a1.fill_betweenx(T_grid, zf_ts1_hi, zf_cs2_lo, color=BAND_COLOR, alpha=0.38, zorder=1)
    ax_a1.fill_betweenx(T_grid, zf_cs2_lo, 1.0, color=COLORS["CS2"], alpha=0.45, zorder=1)
    for arr in (zf_cs1_hi, zf_ts1_lo, zf_ts1_hi, zf_cs2_lo):
        m = (arr > 0.0) & (arr < 1.0)
        ax_a1.plot(arr[m], T_grid[m], color="dimgray", lw=0.85, zorder=2)

    ax_a1.axhline(T_4ph_hi, color=TRIANGLE_EC, ls="-", lw=1.0, alpha=0.85, zorder=3)
    ax_a1.axhline(T_4ph_lo, color=TRIANGLE_EC, ls="-", lw=1.0, alpha=0.85, zorder=3)
    ax_a1.axhline(T_ice, color=ICE_COLOR, ls="-.", lw=1.0, alpha=0.85, zorder=3)
    ax_a1.axhline(273.15, color="gray", ls=":", lw=0.85, alpha=0.8, zorder=3)
    ax_a1.axvline(z2_path, color="k", ls=":", lw=1.25, zorder=4)
    ax_a1.plot([z2_path], [273.15], marker="o", color=DARK_COLORS["TS1"], markeredgecolor="k", ms=5.8, zorder=6)

    ax_a1.text(0.08, 266.0, "CS-I", color=DARK_COLORS["CS1"], weight="bold", fontsize=8.0, ha="center", va="center")
    ax_a1.text(0.54, 266.0, "TS-I", color=DARK_COLORS["TS1"], weight="bold", fontsize=8.0, ha="center", va="center")
    ax_a1.text(0.93, 266.0, "CS-II", color=DARK_COLORS["CS2"], weight="bold", fontsize=7.5, ha="center", va="center")
    ax_a1.text(0.28, 263.5, "2-phase\ngap", color="#4d4d4d", fontsize=5.8, ha="center", va="center")
    ax_a1.text(0.985, T_4ph_hi + 0.5, r"$T_{\mathrm{4ph,hi}}$", color=TRIANGLE_EC, fontsize=5.6, ha="right", va="bottom")
    ax_a1.text(0.985, T_4ph_lo + 0.5, r"$T_{\mathrm{4ph,lo}}$", color=TRIANGLE_EC, fontsize=5.6, ha="right", va="bottom")
    ax_a1.text(0.985, T_ice - 0.6, r"$T_{\mathrm{ice}}$", color=ICE_COLOR, fontsize=5.6, ha="right", va="top")

    ax_a1.set_xlim(0.0, 1.0)
    ax_a1.set_ylim(255.0, 282.2)
    ax_a1.set_xticklabels([])
    ax_a1.set_ylabel("Temperature $T$ [K]")
    ax_a1.set_title(r"(a1) Fluid-rich limit (high $r$, $H+F$)", fontsize=10.0)
    ax_a1.grid(True, alpha=0.25)

    # (a2) Water-rich limit (low r, W + H) — showing BOTH T_4ph_lo and T_4ph_hi!
    for w12, w23 in ((w_12_lo, w_23_lo), (w_12_hi, w_23_hi)):
        if len(w12) >= 2 and len(w23) >= 2:
            Tw = w12[:, 0]
            z_cs1_hi = w12[:, 1]
            z_ts1_lo = w12[:, 2]
            z_ts1_hi = np.interp(Tw, w23[:, 0], w23[:, 1])
            z_cs2_lo = np.interp(Tw, w23[:, 0], w23[:, 2])
            ax_a2.fill_betweenx(Tw, 0.0, z_cs1_hi, color=COLORS["CS1"], alpha=0.45, zorder=1)
            ax_a2.fill_betweenx(Tw, z_cs1_hi, z_ts1_lo, color=BAND_COLOR, alpha=0.38, zorder=1)
            ax_a2.fill_betweenx(Tw, z_ts1_lo, z_ts1_hi, color=COLORS["TS1"], alpha=0.45, zorder=1)
            ax_a2.fill_betweenx(Tw, z_ts1_hi, z_cs2_lo, color=BAND_COLOR, alpha=0.38, zorder=1)
            ax_a2.fill_betweenx(Tw, z_cs2_lo, 1.0, color=COLORS["CS2"], alpha=0.45, zorder=1)
            for xs in (z_cs1_hi, z_ts1_lo, z_ts1_hi, z_cs2_lo):
                ax_a2.plot(xs, Tw, color="dimgray", lw=0.85, zorder=2)

    T_wm = np.concatenate([[T_4ph_lo], w_mid_arr[:, 0], [T_4ph_hi]])
    zm_a = np.concatenate([
        [float(np.interp(T_4ph_lo, w_mid_arr[:2, 0], w_mid_arr[:2, 1]))],
        w_mid_arr[:, 1],
        [float(np.interp(T_4ph_hi, w_mid_arr[-2:, 0], w_mid_arr[-2:, 1]))],
    ])
    zm_b = np.concatenate([
        [float(np.interp(T_4ph_lo, w_mid_arr[:2, 0], w_mid_arr[:2, 2]))],
        w_mid_arr[:, 2],
        [float(np.interp(T_4ph_hi, w_mid_arr[-2:, 0], w_mid_arr[-2:, 2]))],
    ])
    ax_a2.fill_betweenx(T_wm, 0.0, zm_a, color=COLORS["CS1"], alpha=0.45, zorder=1)
    ax_a2.fill_betweenx(T_wm, zm_a, zm_b, color=BAND_COLOR, alpha=0.38, zorder=1)
    ax_a2.fill_betweenx(T_wm, zm_b, 1.0, color=COLORS["CS2"], alpha=0.45, zorder=1)
    ax_a2.plot(zm_a, T_wm, color="dimgray", lw=0.85, zorder=2)
    ax_a2.plot(zm_b, T_wm, color="dimgray", lw=0.85, zorder=2)

    ax_a2.axhline(T_4ph_hi, color=TRIANGLE_EC, ls="-", lw=1.0, alpha=0.85, zorder=3)
    ax_a2.axhline(T_4ph_lo, color=TRIANGLE_EC, ls="-", lw=1.0, alpha=0.85, zorder=3)
    ax_a2.axhline(T_ice, color=ICE_COLOR, ls="-.", lw=1.0, alpha=0.85, zorder=3)
    ax_a2.axhline(273.15, color="gray", ls=":", lw=0.85, alpha=0.8, zorder=3)
    ax_a2.axvline(z2_path, color="k", ls=":", lw=1.25, zorder=4)
    ax_a2.plot([z2_path], [273.15], marker="o", color="#777777", markeredgecolor="k", ms=5.8, zorder=6)

    ax_a2.text(0.08, 266.0, "CS-I", color=DARK_COLORS["CS1"], weight="bold", fontsize=7.6, ha="center", va="center")
    ax_a2.text(0.57, 265.0, "CS-I + CS-II\n(2-phase gap)", color="#444444", fontsize=7.0, ha="center", va="center")
    ax_a2.text(0.972, 266.0, "CS-II", color=DARK_COLORS["CS2"], weight="bold", fontsize=6.4, ha="center", va="center", rotation=90)
    ax_a2.text(0.985, T_4ph_hi + 0.5, r"$T_{\mathrm{4ph,hi}}$", color=TRIANGLE_EC, fontsize=5.6, ha="right", va="bottom")
    ax_a2.text(0.985, T_4ph_lo + 0.5, r"$T_{\mathrm{4ph,lo}}$", color=TRIANGLE_EC, fontsize=5.6, ha="right", va="bottom")
    ax_a2.text(0.985, T_ice - 0.6, r"$T_{\mathrm{ice}}$", color=ICE_COLOR, fontsize=5.6, ha="right", va="top")

    ax_a2.set_xlim(0.0, 1.0)
    ax_a2.set_ylim(255.0, 282.2)
    ax_a2.set_xlabel(r"Hydrate $\mathrm{CH_3CF_3}$ fraction $z_2$")
    ax_a2.set_ylabel("Temperature $T$ [K]")
    ax_a2.set_title(r"(a2) Water-rich limit (low $r$, $W+H$)", fontsize=10.0)
    ax_a2.grid(True, alpha=0.25)

    # (b) Isothermal (z2, r) slice at 273.15 K, 50 bar
    for band in sl50_273.coexistence_bands:
        pz = band.polygon_z2r(n_cap=10)
        ax2.fill(pz[:, 0], pz[:, 1], color=BAND_COLOR, alpha=0.28)
        ax2.plot(pz[:, 0], pz[:, 1], color="dimgray", lw=0.7)
    if sl50_273.triple is not None and sl50_273.triple.inside:
        tz = sl50_273.triple.triangle_polygon_z2r(n_edge=12)
        ax2.fill(tz[:, 0], tz[:, 1], facecolor=TRIANGLE_FC, edgecolor=TRIANGLE_EC, lw=1.4, alpha=0.58, label="CS-I+TS-I+CS-II")
    for s in PRIMARY_STRUCTS:
        for idx_lp, lp in enumerate(sl50_273.loops_r[s]):
            rt = lp[:, 0] + lp[:, 1]
            z2 = np.where(rt > 0.0, lp[:, 1] / rt, 0.0)
            ax2.fill(z2, rt, facecolor=COLORS[s], alpha=0.45, label=(LABELS[s] if idx_lp == 0 else None))
            ax2.plot(z2, rt, color=COLORS[s], lw=1.3)

    ax2.plot([z2_path, z2_path], [float(r_grid[0]), float(r_grid[-1])], "k--", lw=1.8, label=rf"$z_2={z2_path:.2f}$ path")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.050, 0.140)
    ax2.set_xlabel(r"Hydrate $\mathrm{CH_3CF_3}$ fraction $z_2$")
    ax2.set_ylabel(r"Total guest/water ratio $r$")
    ax2.set_title("(b) $(z_2, r)$ slice at $T = 273.15$ K, $P = 50$ bar")
    ax2.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    ax2.grid(True, alpha=0.28)

    seq_r = []
    for i, rv in enumerate(r_grid):
        active = "+".join(k for k in ("W", "CS1", "TS1", "CS2", "F") if fracs[k][i] > 2e-3)
        if not seq_r or seq_r[-1][0] != active:
            seq_r.append((active, round(float(rv), 4)))

    # (c) Discrete stacked vertical bar chart of water-mole fraction along constant z2
    stack_order = ["W", "CS1", "TS1", "CS2"]
    stack_colors = ["#b3cde3", COLORS["CS1"], COLORS["TS1"], COLORS["CS2"]]
    stack_labels = [r"Liquid water $L_w$", "CS-I", "TS-I", "CS-II"]
    r_bars = np.arange(0.050, 0.130 + 1e-9, 0.004)
    bar_fracs = compute_lever_rule_water_fractions(sl50_273, z2_path, r_bars)
    bottom = np.zeros_like(r_bars)
    bar_w = 0.0030
    for key, col, lbl in zip(stack_order, stack_colors, stack_labels):
        vals = bar_fracs[key]
        ax3.bar(
            r_bars,
            vals,
            width=bar_w,
            bottom=bottom,
            color=col,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.90,
            label=lbl,
        )
        bottom = bottom + vals

    for _, r_bnd in seq_r[1:]:
        ax3.plot([r_bnd, r_bnd], [0.0, 1.07], color="#444444", ls="--", lw=0.85, alpha=0.75, zorder=5)

    ax3.text(0.068, 1.065, r"$L_w$+CS-I+CS-II", fontsize=6.5, color="#333333", ha="center", va="center")
    ax3.text(0.094, 1.065, "3H", fontsize=6.5, color="#333333", ha="center", va="center")
    ax3.text(0.108, 1.065, "TS-I+\nCS-II", fontsize=5.8, color="#333333", ha="center", va="center")
    ax3.text(0.124, 1.065, "TS-I", fontsize=6.5, color=DARK_COLORS["TS1"], ha="center", va="center", weight="bold")

    ax3.set_xlim(0.0465, 0.1335)
    ax3.set_ylim(0.0, 1.13)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_xlabel(r"Overall guest/water ratio $r = (N_1 + N_2) / N_w$")
    ax3.set_ylabel("Stacked water-mole fraction (sum = 1)")
    ax3.set_title(rf"(c) $r$-driven TS-I formation ($z_2 = {z2_path:.2f}$)")
    ax3.legend(loc="upper left", bbox_to_anchor=(0.01, 0.885), fontsize=7.6, framealpha=0.92)
    ax3.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        r"Guest-to-Water-Ratio ($r$)-Driven Conversion into Single-Phase TS-I at $P = 50$ bar",
        fontsize=12.8,
    )
    fig.subplots_adjust(top=0.875, bottom=0.11, left=0.055, right=0.985)
    _save_fig(fig, "fig5_water_ratio_ts1_transition")
    plt.close(fig)

    return {
        "z2_path": z2_path,
        "T_K": 273.15,
        "P_bar": 50.0,
        "phase_sequence_vs_r": [{"phases": p, "r_start": r} for p, r in seq_r],
        "max_ts1_water_fraction": float(np.max(fracs["TS1"])),
        "r_enter_pure_ts1": next((r for p, r in seq_r if p == "TS1"), None),
    }


def compute_partner_comparison(raw_data: dict) -> dict:
    """Compute consistent 4-pair comparison (CHF3, C2H6, N2O, CO2 + CH3CF3)."""
    out = {}
    rob = raw_data["m2026d_robustness"]
    for partner in ("CHF3", "C2H6", "N2O", "CO2"):
        pm = build_pair_model(partner)
        p_grid = np.unique(np.concatenate([np.linspace(3.0, 60.0, 26), np.linspace(65.0, 340.0, 18)]))
        loc = trace_triple_point_locus(p_grid, pm, use_eos=True, T_min=235.0, T_max=294.0)

        def _phi_tice(p_bar: float) -> float:
            p_pa = p_bar * 1e5
            ti = float(reference.ice_melting_temperature(p_pa, pm.structures[0]))
            tp = solve_triple_hydrate_point(ti, p_pa, pm, use_eos=True)
            return tp.phi_kj if tp is not None else 1.0

        p_apex = float(brentq(_phi_tice, 80.0, 520.0, xtol=1e-3))
        t_apex = float(reference.ice_melting_temperature(p_apex * 1e5, pm.structures[0]))

        # Check whether any pressure in 5..50 bar exhibits a 4-phase W + TS-I + V + L VLE plateau
        ts1_vle = None
        for p_chk in (10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0):
            rg_c = compute_three_struct_ridge(p_chk * 1e5, pm, use_eos=True, n_y=81)
            if rg_c.vle_plateau is not None and rg_c.vle_plateau.structure == "TS1":
                ts1_vle = {
                    "P_bar": p_chk,
                    "T_K": float(rg_c.vle_plateau.T),
                    "y2_vapor": float(rg_c.vle_plateau.y2_vapor),
                    "y2_liquid": float(rg_c.vle_plateau.y2_liquid),
                }
                break

        out[partner] = {
            "quintuple_P_bar": float(loc.quintuple_P_bar) if loc.quintuple_P_bar is not None else None,
            "quintuple_T_K": float(loc.quintuple_T_K) if loc.quintuple_T_K is not None else None,
            "arch_apex_P_bar": p_apex,
            "arch_apex_T_K": t_apex,
            "ts1_vle_plateau": ts1_vle,
            "gaff_exp1pct_200bar_width_pct": rob[partner]["gaff_exp1pct_200bar_width_pct"],
            "gaff_exp1pct_min_ts1_P_bar": rob[partner]["gaff_exp1pct_min_ts1_P_bar"],
            "mc_p_pos": rob[partner]["mc_p_pos"],
        }
    return out


def main() -> None:
    model = build_ch3cf3_chf3_model()

    print("=== Generating Figure 1: Pressure & Liquefaction Overview ===")
    s1 = make_fig1(model)

    print("=== Generating Figure 2: 50 bar 2D Atlas ===")
    rg50, sl50_map, s2 = make_fig2(model)

    print("=== Generating Figure 3: 50 bar 3D Atlas ===")
    make_fig3(model, rg50)

    print("=== Generating Figure 4: VLE Regimes (10 bar & 15 bar) ===")
    s4 = make_fig4(model)

    print("=== Generating Figure 5: Water-Ratio Driven TS-I Transition ===")
    s5 = make_fig5(model, sl50_map[273.15])

    print("=== Computing 4-Partner Comparison Summary ===")
    partner_cmp = compute_partner_comparison(model.raw_data)

    # Global HS1 metastability check across (P, T, y2)
    min_margin = float("inf")
    min_state = None
    for P_bar in (5, 10, 15, 20, 35, 50, 100, 150, 200, 300, 350):
        P_Pa = P_bar * 1e5
        for T in (255.0, 265.0, 273.15, 280.0, 285.0, 290.0):
            sy = model.make_system(T, P_Pa, include_hs1=True, water_phase="auto")
            fc, _ = compute_fluid_curve_vle(T, P_Pa, model.guests, use_eos=True, n_pts=80)
            for y in np.linspace(0.0, 1.0, 41):
                f1, f2 = fc.fugacity_at_y2(float(y))
                p_hs1 = float(sy.phi_w("HS1", [f1, f2]))
                p_best = min(float(sy.phi_w(s, [f1, f2])) for s in PRIMARY_STRUCTS)
                m = p_hs1 - p_best
                if m < min_margin:
                    min_margin = m
                    min_state = {"P_bar": P_bar, "T_K": T, "y2": round(float(y), 3)}

    summary = {
        "system": "CHF3 (HFC-23) + CH3CF3 (HFC-143a)",
        "source_model": "M2026D high-precision 9-cage Wyckoff TIP4P/Ice + OPLS-AA (OPLS_base, single-point Q2 anchors)",
        "hs1_min_margin_kj": min_margin,
        "hs1_min_margin_state": min_state,
        **s1,
        "atlas_50bar": s2,
        "vle_regimes": s4,
        "water_ratio_transition": s5,
        "partner_comparison": partner_cmp,
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "ch3cf3_chf3_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
