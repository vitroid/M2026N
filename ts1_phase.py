#!/usr/bin/env python3
"""Grand-potential 3-structure (CS-I / TS-I / CS-II) + binary VLE solver for TS-I-forming mixtures.

Built on the ``vdwp`` thermodynamic library and M2026D's high-precision 9-cage
Wyckoff-resolved TIP4P/Ice + OPLS-AA configurational free energies (with single-point
experimental Q2/P_diss anchors and zero mixture-fitted parameters). Default primary
pair: CHF3 (HFC-23) + CH3CF3 (HFC-143a).

Key features:
  - Exact algebraic mapping to M2026D's TIP4P/Ice empty-hydrate scale (P0 = 5.0 MPa)
    with automatic ice Ih / liquid water switching at T_ice(P) via ``water_phase="auto"``.
  - Accurate narrow-lens Peng--Robinson EOS + lower-convex-hull binary VLE detection
    (ported from M2026D, avoiding ``FluidCurve.vle_pinch``'s dy >= 0.02 cutoff).
  - 3-structure dissociation ridges T_diss(y2), 4-phase quadruple points, and
    4-phase VLE plateaus (W + H + V + L_fluid).
  - Exact CS-I + TS-I + CS-II triple-hydrate point solver and locus tracing across
    (T, P), including re-entrant ice-region roots and the 5-phase quintuple point.
  - 3-structure isothermal domain, 2-phase coexistence band, 3-hydrate tie-triangle,
    and VLE crease extractor in (f1, f2), (r1, r2), and (z2, r) coordinates.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

from vdwp import crystals, eos, physconst as pc, reference
from vdwp.equilibrium import CoexistenceBand, HydrateSystem, tieline_curve_z2r
from vdwp.eos import FluidCurve, VLEPinch, _lower_convex_hull_indices, _pr_eos_binary_batch
from vdwp.models import GuestParams, SI_PP72, StructureParams

Float64Array = NDArray[np.float64]

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "m2026d_ch3cf3_chf3_cages.json"

P0_TIP4PICE_PA = 5.0e6  # 5.0 MPa reference pressure of TIP4P/Ice data in vdwp.crystals
VM_EMPTY_CM3: dict[str, float] = {
    s: float(raw.split()[2]) for s, raw in crystals.tip4pice_data.items()
}

PRIMARY_STRUCTS: tuple[str, str, str] = ("CS1", "TS1", "CS2")
STRUCT_PAIRS: tuple[tuple[str, str], ...] = (
    ("CS1", "TS1"),
    ("TS1", "CS2"),
    ("CS1", "CS2"),
)


@dataclass(frozen=True)
class BinaryTS1Model:
    """Self-contained M2026D 9-cage Wyckoff thermodynamic model for binary TS-I mixtures."""

    guests: tuple[GuestParams, GuestParams]  # (partner, CH3CF3)
    structures: tuple[StructureParams, StructureParams, StructureParams]  # (CS1, TS1, CS2)
    hs1_structure: StructureParams
    cage_free_energies: dict[str, Any]
    hs1_cage_free_energies: dict[str, Any]
    anchors: dict[str, dict[str, Any]]
    raw_data: dict[str, Any]

    @property
    def pair_label(self) -> str:
        return f"{self.guests[0].name} + {self.guests[1].name}"

    def make_system(
        self,
        T: float,
        P_Pa: float,
        *,
        include_hs1: bool = False,
        water_activity: float = 1.0,
        water_phase: Literal["auto", "liquid", "ice"] = "auto",
    ) -> HydrateSystem:
        if include_hs1:
            structs: tuple[StructureParams, ...] = (*self.structures, self.hs1_structure)
            cfe = {**self.cage_free_energies, **self.hs1_cage_free_energies}
        else:
            structs = self.structures
            cfe = self.cage_free_energies
        return HydrateSystem(
            T,
            P_Pa,
            self.guests,
            structs,
            water_activity=water_activity,
            water_phase=water_phase,
            cage_free_energies=cfe,
        )


def _make_tip4pice_structure(
    name: str, nw: float, cage_counts: dict[str, float]
) -> StructureParams:
    """Map TIP4P/Ice empty-hydrate mu_e(P0) + V_m*(P - P0) exactly onto StructureParams."""
    gap_0 = (crystals.mu_e[name] - crystals.mu_e["CS1"]) - (
        VM_EMPTY_CM3[name] - VM_EMPTY_CM3["CS1"]
    ) * P0_TIP4PICE_PA * 1e-9
    dV_shift = VM_EMPTY_CM3[name] - VM_EMPTY_CM3["CS1"]
    return StructureParams(
        name=name,
        nw=nw,
        cage_counts=cage_counts,
        radii={c: 4.0 for c in cage_counts},
        nmemb={c: 20 for c in cage_counts},
        dmu0=SI_PP72.dmu0 + gap_0,
        dh0_ice=SI_PP72.dh0_ice + gap_0,
        dh_fus=SI_PP72.dh_fus,
        dV_beta_L=SI_PP72.dV_beta_L + dV_shift,
        dV_beta_ice=SI_PP72.dV_beta_ice + dV_shift,
        a_cp=SI_PP72.a_cp,
        b_cp=SI_PP72.b_cp,
        vdwp_key=name,
    )


def build_pair_model(
    partner: str = "CHF3",
    data_path: Path | str = DEFAULT_DATA_PATH,
    host_guest: str = "CH3CF3",
) -> BinaryTS1Model:
    """Load M2026D 9-cage data and build CubicSpline cage free-energy interpolators."""
    path = Path(data_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    temps = np.array(raw["temps_K"], dtype=np.float64)
    anchors = raw["anchors"]
    eos_cc = raw["eos_critical_constants"]

    g1 = GuestParams(
        name=partner,
        a=0.0,
        sigma=3.5,
        eps_k=150.0,
        Tc=float(eos_cc[partner]["Tc_K"]),
        Pc=float(eos_cc[partner]["Pc_Pa"]),
        omega=float(eos_cc[partner]["omega"]),
    )
    g2 = GuestParams(
        name=host_guest,
        a=0.0,
        sigma=3.5,
        eps_k=150.0,
        Tc=float(eos_cc[host_guest]["Tc_K"]),
        Pc=float(eos_cc[host_guest]["Pc_Pa"]),
        omega=float(eos_cc[host_guest]["omega"]),
    )

    cs1 = _make_tip4pice_structure("CS1", 46.0, {"CS1_12": 2.0, "CS1_14": 6.0})
    ts1 = _make_tip4pice_structure(
        "TS1",
        172.0,
        {"TS1_12a": 8.0, "TS1_12b": 2.0, "TS1_14i": 8.0, "TS1_14j": 8.0, "TS1_15": 4.0},
    )
    cs2 = _make_tip4pice_structure("CS2", 136.0, {"CS2_12": 16.0, "CS2_16": 8.0})
    hs1 = _make_tip4pice_structure(
        "HS1", 80.0, {"CS1_12": 6.0, "CS1_14": 4.0, "TS1_15": 4.0}
    )

    splines: dict[str, dict[str, CubicSpline]] = {partner: {}, host_guest: {}}
    for mol in (partner, host_guest):
        df = float(anchors[mol]["delta_f_kj"])
        for ck in raw["cages"]:
            vals = np.array(
                [raw["molecules"][mol]["f_by_T"][f"{t:.2f}"][ck] + df for t in temps],
                dtype=np.float64,
            )
            splines[mol][ck] = CubicSpline(temps, vals, extrapolate=True)

    def _build_cfe_for(struct: StructureParams) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ck in struct.cage_counts:
            cs_g1 = splines[partner][ck]
            cs_g2 = splines[host_guest][ck]
            out[ck] = {
                partner: (lambda T, cs=cs_g1: float(cs(T))),
                host_guest: (lambda T, cs=cs_g2: float(cs(T))),
            }
        return out

    cfe = {s.name: _build_cfe_for(s) for s in (cs1, ts1, cs2)}
    hs1_cfe = {hs1.name: _build_cfe_for(hs1)}

    return BinaryTS1Model(
        guests=(g1, g2),
        structures=(cs1, ts1, cs2),
        hs1_structure=hs1,
        cage_free_energies=cfe,
        hs1_cage_free_energies=hs1_cfe,
        anchors=anchors,
        raw_data=raw,
    )


def build_ch3cf3_chf3_model(data_path: Path | str = DEFAULT_DATA_PATH) -> BinaryTS1Model:
    """Build the default CHF3 (HFC-23) + CH3CF3 (HFC-143a) 9-cage Wyckoff model."""
    return build_pair_model("CHF3", data_path=data_path)


# ---------------------------------------------------------------------------
# Accurate Peng--Robinson EOS + narrow-lens binary VLE convex hull
# ---------------------------------------------------------------------------


def pr_eos_psat(temperature: float, guest: GuestParams) -> float | None:
    """Pure-component PR-EOS saturation vapor pressure [Pa], or ``None`` if ``T >= Tc``."""
    if temperature >= guest.Tc:
        return None
    kappa = 0.37464 + 1.54226 * guest.omega - 0.26992 * guest.omega**2
    alpha = (1.0 + kappa * (1.0 - math.sqrt(temperature / guest.Tc))) ** 2
    a = 0.45724 * (pc.R_J * guest.Tc) ** 2 / guest.Pc * alpha
    b = 0.07780 * pc.R_J * guest.Tc / guest.Pc
    sqrt2 = math.sqrt(2.0)

    def _ln_phi_diff(p_pa: float) -> float | None:
        A = a * p_pa / (pc.R_J * temperature) ** 2
        B = b * p_pa / (pc.R_J * temperature)
        roots = np.roots(
            [1.0, -(1.0 - B), A - 3.0 * B**2 - 2.0 * B, -(A * B - B**2 - B**3)]
        )
        real_roots = sorted(
            [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > B]
        )
        if len(real_roots) < 2:
            return None
        z_l, z_v = real_roots[0], real_roots[-1]

        def _ln_phi(z: float) -> float:
            return (
                (z - 1.0)
                - math.log(z - B)
                - (A / (2.0 * sqrt2 * B))
                * math.log((z + (1.0 + sqrt2) * B) / (z + (1.0 - sqrt2) * B))
            )

        return _ln_phi(z_l) - _ln_phi(z_v)

    p = float(
        guest.Pc
        * 10.0 ** ((7.0 / 3.0) * (1.0 + guest.omega) * (1.0 - guest.Tc / temperature))
    )
    p = min(max(p, 1.0), 0.999 * guest.Pc)
    for _ in range(120):
        diff = _ln_phi_diff(p)
        if diff is None:
            break
        if abs(diff) < 1e-11:
            return p
        p_next = p * math.exp(float(np.clip(diff, -2.0, 2.0)))
        if p_next <= 0.0 or p_next >= guest.Pc:
            break
        p = p_next

    ps = np.geomspace(max(1.0, 1e-6 * guest.Pc), 0.9999 * guest.Pc, 400)
    prev_p: float | None = None
    prev_d: float | None = None
    for pcand in ps:
        d = _ln_phi_diff(float(pcand))
        if d is None:
            continue
        if prev_d is not None and prev_p is not None and prev_d * d <= 0.0:
            return float(
                brentq(lambda x: _ln_phi_diff(x) or 0.0, prev_p, float(pcand), xtol=1e-6)
            )
        prev_p, prev_d = float(pcand), d
    return None


def compute_fluid_curve_vle(
    temperature: float,
    pressure_pa: float,
    guests: tuple[GuestParams, GuestParams],
    *,
    use_eos: bool = True,
    kij: NDArray[np.float64] | None = None,
    n_pts: int = 240,
    refine: bool = True,
) -> tuple[FluidCurve, VLEPinch | None]:
    """Compute binary equilibrium fluid curve with accurate narrow-lens VLE detection.

    Returns ``(FluidCurve, VLEPinch | None)`` directly from the convex-hull gap
    (detecting lenses down to ``dy >= 1e-4`` and excess Gibbs energy ``> 1e-7``).
    """
    if not use_eos:
        y2 = np.unique(
            np.concatenate([
                np.array([0.0]),
                np.geomspace(1e-5, 0.05, 30),
                np.linspace(0.0, 1.0, n_pts),
                1.0 - np.geomspace(1e-5, 0.05, 30),
                np.array([1.0]),
            ])
        )
        f1 = (1.0 - y2) * pressure_pa
        f2 = y2 * pressure_pa
        theta = np.arctan2(f2, f1)
        radius = np.hypot(f1, f2)
        order = np.argsort(theta)
        return (
            FluidCurve(
                y2=y2[order],
                f1=f1[order],
                f2=f2[order],
                theta=theta[order],
                radius=radius[order],
                has_vle=False,
            ),
            None,
        )

    def _eval_grid(
        y2_grid: Float64Array,
    ) -> tuple[Float64Array, Float64Array, Float64Array, list[int]]:
        f1, f2 = _pr_eos_binary_batch(temperature, pressure_pa, y2_grid, guests, kij=kij)
        y1 = 1.0 - y2_grid
        g_m = np.zeros_like(y2_grid)
        m1 = y1 > 0.0
        m2 = y2_grid > 0.0
        g_m[m1] += y1[m1] * np.log(f1[m1])
        g_m[m2] += y2_grid[m2] * np.log(f2[m2])
        hull_idx = _lower_convex_hull_indices(y2_grid, g_m)
        return f1, f2, g_m, hull_idx

    def _find_vle_gap(
        y2_grid: Float64Array, g_m: Float64Array, hull_idx: list[int]
    ) -> tuple[int, int] | None:
        best_gap: tuple[int, int] | None = None
        best_width = 0.0
        for j in range(len(hull_idx) - 1):
            i_l, i_r = hull_idx[j], hull_idx[j + 1]
            if i_r - i_l <= 1:
                continue
            width = float(y2_grid[i_r] - y2_grid[i_l])
            if width < 1e-4:
                continue
            y_l, y_r = float(y2_grid[i_l]), float(y2_grid[i_r])
            g_l, g_r = float(g_m[i_l]), float(g_m[i_r])
            xs_in = y2_grid[i_l + 1 : i_r]
            gs_in = g_m[i_l + 1 : i_r]
            g_chord = g_l + (g_r - g_l) * (xs_in - y_l) / (y_r - y_l)
            max_excess = float(np.max(gs_in - g_chord))
            if max_excess > 1e-7 and width > best_width:
                best_width = width
                best_gap = (i_l, i_r)
        return best_gap

    y2_grid = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-5, 0.05, 35),
            np.linspace(0.0, 1.0, n_pts),
            1.0 - np.geomspace(1e-5, 0.05, 35),
            np.array([1.0]),
        ])
    )
    f1, f2, g_m, hull_idx = _eval_grid(y2_grid)
    gap = _find_vle_gap(y2_grid, g_m, hull_idx)

    if refine and gap is not None:
        i_l, i_r = gap
        lo_a = float(y2_grid[max(0, i_l - 2)])
        lo_b = float(y2_grid[min(len(y2_grid) - 1, i_l + 2)])
        hi_a = float(y2_grid[max(0, i_r - 2)])
        hi_b = float(y2_grid[min(len(y2_grid) - 1, i_r + 2)])
        extra = np.concatenate([
            np.linspace(lo_a, lo_b, 35),
            np.linspace(hi_a, hi_b, 35),
        ])
        y2_grid = np.unique(np.concatenate([y2_grid, extra]))
        f1, f2, g_m, hull_idx = _eval_grid(y2_grid)
        gap = _find_vle_gap(y2_grid, g_m, hull_idx)

    vle_pinch: VLEPinch | None = None
    if gap is not None:
        i_l, i_r = gap
        vle_pinch = VLEPinch(
            f1_Pa=0.5 * float(f1[i_l] + f1[i_r]),
            f2_Pa=0.5 * float(f2[i_l] + f2[i_r]),
            y2_vapor=float(y2_grid[i_l]),
            y2_liquid=float(y2_grid[i_r]),
        )

    y2_s = y2_grid[hull_idx]
    f1_s = f1[hull_idx]
    f2_s = f2[hull_idx]
    theta = np.arctan2(f2_s, f1_s)
    radius = np.hypot(f1_s, f2_s)
    order = np.argsort(theta)

    curve = FluidCurve(
        y2=np.asarray(y2_s[order], dtype=np.float64),
        f1=np.asarray(f1_s[order], dtype=np.float64),
        f2=np.asarray(f2_s[order], dtype=np.float64),
        theta=np.asarray(theta[order], dtype=np.float64),
        radius=np.asarray(radius[order], dtype=np.float64),
        has_vle=(vle_pinch is not None),
    )
    return curve, vle_pinch


# ---------------------------------------------------------------------------
# 3-structure dissociation ridge & quadruple points
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThreeStructQuadPoint:
    """4-phase invariant point (W + H_alpha + H_beta + F) at fixed P."""

    label: str
    structures: tuple[str, str]
    y2_gas: float
    T: float
    f1_Pa: float
    f2_Pa: float
    r_first: tuple[float, float]
    r_second: tuple[float, float]


@dataclass(frozen=True)
class VLEPlateau:
    """4-phase VLE plateau (W + H + V + L_fluid) along an isobaric dissociation ridge."""

    structure: str
    T: float
    y2_vapor: float
    y2_liquid: float
    f1_Pa: float
    f2_Pa: float
    r: tuple[float, float]


@dataclass(frozen=True)
class ThreeStructRidgeResult:
    """Isobaric 3-phase dissociation ridges for CS1, TS1, CS2."""

    P_Pa: float
    use_eos: bool
    T_ice: float
    y2_grid: Float64Array
    T_diss: dict[str, Float64Array]
    r1: dict[str, Float64Array]
    r2: dict[str, Float64Array]
    winners: list[str]
    T_best: Float64Array
    quads: list[ThreeStructQuadPoint]
    vle_plateau: VLEPlateau | None
    vle_mask: NDArray[np.bool_]


def compute_three_struct_ridge(
    P_Pa: float,
    model: BinaryTS1Model,
    *,
    use_eos: bool = True,
    n_y: int = 140,
    T_min: float = 200.0,
    T_max: float = 330.0,
) -> ThreeStructRidgeResult:
    """Compute isobaric 3-phase dissociation temperatures for CS1, TS1, and CS2."""
    T_ice = float(reference.ice_melting_temperature(P_Pa, model.structures[0]))
    y2_grid = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-4, 0.05, 25),
            np.linspace(0.05, 0.95, n_y),
            1.0 - np.geomspace(1e-4, 0.05, 25),
            np.array([1.0]),
        ])
    )

    sys_cache: dict[float, HydrateSystem] = {}
    fc_cache: dict[float, tuple[FluidCurve, VLEPinch | None]] = {}

    def get_sys(T: float) -> HydrateSystem:
        key = round(T, 5)
        if key not in sys_cache:
            sys_cache[key] = model.make_system(T, P_Pa, water_phase="auto")
        return sys_cache[key]

    def get_fc(T: float) -> tuple[FluidCurve, VLEPinch | None]:
        key = round(T, 5)
        if key not in fc_cache:
            fc_cache[key] = compute_fluid_curve_vle(
                T, P_Pa, model.guests, use_eos=use_eos, n_pts=200
            )
        return fc_cache[key]

    def get_f(T: float, y2: float) -> tuple[float, float]:
        if not use_eos:
            return (1.0 - y2) * P_Pa, y2 * P_Pa
        fc, _ = get_fc(T)
        return fc.fugacity_at_y2(y2)

    # Coarse temperature pre-scan to bracket every root tightly
    t_scan = np.linspace(T_min, T_max, 36, dtype=np.float64)
    if T_min < T_ice < T_max:
        t_scan = np.sort(np.unique(np.append(t_scan, [T_ice - 1e-3, T_ice + 1e-3])))

    phi_scan: dict[str, Float64Array] = {
        s: np.empty((len(t_scan), len(y2_grid)), dtype=np.float64) for s in PRIMARY_STRUCTS
    }
    for k, tk in enumerate(t_scan):
        sys_k = get_sys(float(tk))
        if not use_eos:
            f1_v = (1.0 - y2_grid) * P_Pa
            f2_v = y2_grid * P_Pa
        else:
            fc_k, _ = get_fc(float(tk))
            order = np.argsort(fc_k.y2)
            ys_s = fc_k.y2[order]
            f1_v = np.interp(y2_grid, ys_s, fc_k.f1[order])
            f2_v = np.interp(y2_grid, ys_s, fc_k.f2[order])
        for s in PRIMARY_STRUCTS:
            phi_scan[s][k, :] = np.asarray(sys_k.phi_w(s, [f1_v, f2_v]), dtype=np.float64)

    T_diss: dict[str, Float64Array] = {
        s: np.full(len(y2_grid), np.nan, dtype=np.float64) for s in PRIMARY_STRUCTS
    }
    r1_map: dict[str, Float64Array] = {
        s: np.full(len(y2_grid), np.nan, dtype=np.float64) for s in PRIMARY_STRUCTS
    }
    r2_map: dict[str, Float64Array] = {
        s: np.full(len(y2_grid), np.nan, dtype=np.float64) for s in PRIMARY_STRUCTS
    }

    def solve_one(sname: str, y2: float, bracket: tuple[float, float] | None = None) -> float:
        def res(T: float) -> float:
            f1, f2 = get_f(T, y2)
            return float(get_sys(T).phi_w(sname, [f1, f2]))

        if bracket is None:
            r_lo, r_hi = res(T_min), res(T_max)
            if r_lo * r_hi > 0.0:
                return float("nan")
            bracket = (T_min, T_max)
        return float(brentq(res, bracket[0], bracket[1], xtol=1e-6, rtol=1e-8))

    for i, y2 in enumerate(y2_grid):
        y_f = float(y2)
        for s in PRIMARY_STRUCTS:
            col = phi_scan[s][:, i]
            brk: tuple[float, float] | None = None
            for k in range(len(t_scan) - 1):
                if col[k] * col[k + 1] <= 0.0:
                    brk = (float(t_scan[k]), float(t_scan[k + 1]))
                    break
            if brk is None:
                continue
            Td = solve_one(s, y_f, brk)
            T_diss[s][i] = Td
            f1, f2 = get_f(Td, y_f)
            r1_v, r2_v = get_sys(Td).composition(s, [f1, f2])
            r1_map[s][i] = float(r1_v)
            r2_map[s][i] = float(r2_v)

    winners: list[str] = []
    T_best = np.full(len(y2_grid), np.nan, dtype=np.float64)
    vle_mask = np.zeros(len(y2_grid), dtype=bool)
    for i, y2 in enumerate(y2_grid):
        best_s = ""
        best_t = -np.inf
        for s in PRIMARY_STRUCTS:
            tv = float(T_diss[s][i])
            if np.isfinite(tv) and tv > best_t:
                best_t = tv
                best_s = s
        winners.append(best_s)
        if np.isfinite(best_t):
            T_best[i] = best_t
            if use_eos:
                _, vp = get_fc(best_t)
                if vp is not None and vp.y2_vapor <= float(y2) <= vp.y2_liquid:
                    vle_mask[i] = True

    # Locate exact 4-phase quadruple points where the winning structure changes
    quads: list[ThreeStructQuadPoint] = []
    for i in range(len(y2_grid) - 1):
        sa, sb = winners[i], winners[i + 1]
        if not sa or not sb or sa == sb:
            continue
        t_lo_b = max(T_min, min(float(T_best[i]), float(T_best[i + 1])) - 2.0)
        t_hi_b = min(T_max, max(float(T_best[i]), float(T_best[i + 1])) + 2.0)

        def _diff_t(y_val: float, a: str = sa, b: str = sb, lo: float = t_lo_b, hi: float = t_hi_b) -> float:
            ta = solve_one(a, y_val, (lo, hi))
            tb = solve_one(b, y_val, (lo, hi))
            return tb - ta

        try:
            d0, d1 = _diff_t(float(y2_grid[i])), _diff_t(float(y2_grid[i + 1]))
            if np.isfinite(d0) and np.isfinite(d1) and d0 * d1 <= 0.0:
                y_q = float(brentq(_diff_t, float(y2_grid[i]), float(y2_grid[i + 1]), xtol=1e-8))
                T_q = solve_one(sa, y_q, (t_lo_b, t_hi_b))
                f1_q, f2_q = get_f(T_q, y_q)
                sys_q = get_sys(T_q)
                ra = sys_q.composition(sa, [f1_q, f2_q])
                rb = sys_q.composition(sb, [f1_q, f2_q])
                quads.append(
                    ThreeStructQuadPoint(
                        label=f"Q_{len(quads)+1} ({sa}->{sb})",
                        structures=(sa, sb),
                        y2_gas=y_q,
                        T=T_q,
                        f1_Pa=float(f1_q),
                        f2_Pa=float(f2_q),
                        r_first=(float(ra[0]), float(ra[1])),
                        r_second=(float(rb[0]), float(rb[1])),
                    )
                )
        except ValueError:
            pass

    # Extract primary 4-phase VLE plateau if present
    vle_plateau: VLEPlateau | None = None
    if use_eos and np.any(vle_mask):
        idxs = np.flatnonzero(vle_mask)
        # Find the widest contiguous VLE segment along the ridge
        best_seg = (int(idxs[0]), int(idxs[0]))
        cur_start = int(idxs[0])
        for prev_i, cur_i in zip(idxs[:-1], idxs[1:]):
            if int(cur_i) != int(prev_i) + 1:
                if int(prev_i) - cur_start > best_seg[1] - best_seg[0]:
                    best_seg = (cur_start, int(prev_i))
                cur_start = int(cur_i)
        if int(idxs[-1]) - cur_start > best_seg[1] - best_seg[0]:
            best_seg = (cur_start, int(idxs[-1]))
        mid_i = (best_seg[0] + best_seg[1]) // 2
        T_p = float(T_best[mid_i])
        s_p = winners[mid_i]
        _, vp = get_fc(T_p)
        if vp is not None:
            r_p = get_sys(T_p).composition(s_p, [vp.f1_Pa, vp.f2_Pa])
            vle_plateau = VLEPlateau(
                structure=s_p,
                T=T_p,
                y2_vapor=vp.y2_vapor,
                y2_liquid=vp.y2_liquid,
                f1_Pa=vp.f1_Pa,
                f2_Pa=vp.f2_Pa,
                r=(float(r_p[0]), float(r_p[1])),
            )

    return ThreeStructRidgeResult(
        P_Pa=P_Pa,
        use_eos=use_eos,
        T_ice=T_ice,
        y2_grid=y2_grid,
        T_diss=T_diss,
        r1=r1_map,
        r2=r2_map,
        winners=winners,
        T_best=T_best,
        quads=quads,
        vle_plateau=vle_plateau,
        vle_mask=vle_mask,
    )


# ---------------------------------------------------------------------------
# Exact CS-I + TS-I + CS-II triple-hydrate point & locus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TripleHydratePoint:
    """Exact 3-hydrate coexistence point (Phi_CS1 == Phi_TS1 == Phi_CS2)."""

    T: float
    P_Pa: float
    f1_Pa: float
    f2_Pa: float
    theta: float
    s_Pa: float
    s_F_Pa: float
    phi_kj: float
    hs1_margin_kj: float | None
    inside: bool
    r_vertices: dict[str, tuple[float, float]]

    @property
    def z2r_vertices(self) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for s, (r1, r2) in self.r_vertices.items():
            rt = r1 + r2
            out[s] = (r2 / rt if rt > 0.0 else 0.0, rt)
        return out

    def triangle_polygon_r(self) -> Float64Array:
        pts = [self.r_vertices[s] for s in PRIMARY_STRUCTS]
        pts.append(pts[0])
        return np.asarray(pts, dtype=np.float64)

    def triangle_polygon_z2r(self, n_edge: int = 12) -> Float64Array:
        zs: list[Float64Array] = []
        rs: list[Float64Array] = []
        for s_a, s_b in (("CS1", "TS1"), ("TS1", "CS2"), ("CS2", "CS1")):
            ze, re = tieline_curve_z2r(self.r_vertices[s_a], self.r_vertices[s_b], n_pts=n_edge)
            zs.append(ze[:-1])
            rs.append(re[:-1])
        z_all = np.concatenate([*zs, [zs[0][0]]])
        r_all = np.concatenate([*rs, [rs[0][0]]])
        return np.column_stack([z_all, r_all])


def solve_triple_hydrate_point(
    T: float,
    P_Pa: float,
    model: BinaryTS1Model,
    *,
    use_eos: bool = True,
    fc: FluidCurve | None = None,
    sys: HydrateSystem | None = None,
    include_hs1: bool = False,
) -> TripleHydratePoint | None:
    """Solve Phi_CS1(f1, f2) == Phi_TS1(f1, f2) == Phi_CS2(f1, f2) via multi-start root."""
    if sys is None:
        sys = model.make_system(T, P_Pa, include_hs1=include_hs1, water_phase="auto")
    if fc is None:
        fc, _ = compute_fluid_curve_vle(T, P_Pa, model.guests, use_eos=use_eos, n_pts=200)

    def _eq(x: NDArray[np.float64]) -> list[float]:
        f1 = math.exp(float(np.clip(x[0], -20.0, 40.0)))
        f2 = math.exp(float(np.clip(x[1], -20.0, 40.0)))
        p1 = float(sys.phi_w("CS1", [f1, f2]))
        pt = float(sys.phi_w("TS1", [f1, f2]))
        p2 = float(sys.phi_w("CS2", [f1, f2]))
        return [p1 - pt, pt - p2]

    guesses = [(1.4e6, 1.5e5), (0.8e6, 0.6e5), (2.0e6, 2.5e5), (0.5e6, 0.4e5), (1.0e6, 1.0e5)]
    for g1, g2 in guesses:
        sol = root(_eq, [math.log(g1), math.log(g2)], method="hybr", tol=1e-13)
        res = np.max(np.abs(_eq(sol.x)))
        if res < 1e-8:
            f1 = math.exp(float(sol.x[0]))
            f2 = math.exp(float(sol.x[1]))
            phi_val = float(sys.phi_w("TS1", [f1, f2]))
            th = math.atan2(f2, f1)
            s_val = math.hypot(f1, f2)
            s_F = float(fc.s_max(th))
            hs1_margin = (
                float(sys.phi_w("HS1", [f1, f2]) - phi_val)
                if "HS1" in sys.structures
                else None
            )
            r_verts = {
                s: tuple(float(v) for v in sys.composition(s, [f1, f2]))
                for s in PRIMARY_STRUCTS
            }
            inside = (phi_val <= 1e-12) and (s_val <= s_F * (1.0 + 1e-12))
            return TripleHydratePoint(
                T=float(T),
                P_Pa=float(P_Pa),
                f1_Pa=f1,
                f2_Pa=f2,
                theta=th,
                s_Pa=s_val,
                s_F_Pa=s_F,
                phi_kj=phi_val,
                hs1_margin_kj=hs1_margin,
                inside=inside,
                r_vertices=r_verts,  # type: ignore[arg-type]
            )
    return None


@dataclass(frozen=True)
class TriplePointLocus:
    """Loci of 4-phase triple-point crossings in (P, T) space."""

    P_bar: Float64Array
    T_water_lo: Float64Array   # Low-T root of Phi* == 0 (ice re-entrance when present)
    T_water_hi: Float64Array   # High-T root of Phi* == 0 (liquid region)
    T_fluid: Float64Array      # Root of s* == s_F(theta*) (CS1+TS1+CS2+F)
    quintuple_P_bar: float | None
    quintuple_T_K: float | None


def trace_triple_point_locus(
    P_bar_grid: NDArray[np.float64],
    model: BinaryTS1Model,
    *,
    use_eos: bool = True,
    T_min: float = 240.0,
    T_max: float = 288.0,
) -> TriplePointLocus:
    """Trace W+CS1+TS1+CS2 (both ice & liquid roots) and CS1+TS1+CS2+F across pressure."""
    t_scan = np.linspace(T_min, T_max, 49)
    n_p = len(P_bar_grid)
    T_w_lo = np.full(n_p, np.nan, dtype=np.float64)
    T_w_hi = np.full(n_p, np.nan, dtype=np.float64)
    T_f = np.full(n_p, np.nan, dtype=np.float64)

    for ip, P_bar in enumerate(P_bar_grid):
        P_Pa = float(P_bar) * 1e5
        phis = np.full_like(t_scan, np.nan)
        ds = np.full_like(t_scan, np.nan)
        for it, Tv in enumerate(t_scan):
            tp = solve_triple_hydrate_point(float(Tv), P_Pa, model, use_eos=use_eos)
            if tp is not None:
                phis[it] = tp.phi_kj
                ds[it] = tp.s_Pa - tp.s_F_Pa

        w_roots: list[float] = []
        for it in range(len(t_scan) - 1):
            if np.isfinite(phis[it]) and np.isfinite(phis[it + 1]) and phis[it] * phis[it + 1] <= 0.0:
                def _phi_fn(T: float, p: float = P_Pa) -> float:
                    tp = solve_triple_hydrate_point(T, p, model, use_eos=use_eos)
                    return tp.phi_kj if tp is not None else float("nan")

                try:
                    w_roots.append(float(brentq(_phi_fn, float(t_scan[it]), float(t_scan[it + 1]), xtol=1e-4)))
                except ValueError:
                    pass
        if len(w_roots) == 1:
            T_w_hi[ip] = w_roots[0]
        elif len(w_roots) >= 2:
            T_w_lo[ip] = w_roots[0]
            T_w_hi[ip] = w_roots[-1]

        for it in range(len(t_scan) - 1):
            if np.isfinite(ds[it]) and np.isfinite(ds[it + 1]) and ds[it] * ds[it + 1] <= 0.0:
                def _ds_fn(T: float, p: float = P_Pa) -> float:
                    tp = solve_triple_hydrate_point(T, p, model, use_eos=use_eos)
                    return (tp.s_Pa - tp.s_F_Pa) if tp is not None else float("nan")

                try:
                    T_f[ip] = float(brentq(_ds_fn, float(t_scan[it]), float(t_scan[it + 1]), xtol=1e-4))
                    break
                except ValueError:
                    pass

    # Locate 5-phase quintuple point (W + CS1 + TS1 + CS2 + F) where T_w_hi == T_f
    q_P: float | None = None
    q_T: float | None = None
    diff = T_w_hi - T_f
    for ip in range(n_p - 1):
        if np.isfinite(diff[ip]) and np.isfinite(diff[ip + 1]) and diff[ip] * diff[ip + 1] <= 0.0:
            def _q_fn(p_bar: float) -> float:
                p_pa = p_bar * 1e5
                # Local bracket around current T_w_hi / T_f
                t_est = 0.5 * (float(T_w_hi[ip]) + float(T_f[ip]))
                tw = brentq(
                    lambda T: solve_triple_hydrate_point(T, p_pa, model, use_eos=use_eos).phi_kj,  # type: ignore[union-attr]
                    t_est - 6.0,
                    t_est + 6.0,
                    xtol=1e-4,
                )
                tp = solve_triple_hydrate_point(tw, p_pa, model, use_eos=use_eos)
                return (tp.s_Pa - tp.s_F_Pa) if tp is not None else float("nan")

            try:
                q_P = float(brentq(_q_fn, float(P_bar_grid[ip]), float(P_bar_grid[ip + 1]), xtol=1e-3))
                q_T = float(
                    brentq(
                        lambda T: solve_triple_hydrate_point(T, q_P * 1e5, model, use_eos=use_eos).phi_kj,  # type: ignore[union-attr]
                        float(T_w_hi[ip]) - 3.0,
                        float(T_w_hi[ip]) + 3.0,
                        xtol=1e-4,
                    )
                )
                break
            except ValueError:
                pass

    return TriplePointLocus(
        P_bar=P_bar_grid,
        T_water_lo=T_w_lo,
        T_water_hi=T_w_hi,
        T_fluid=T_f,
        quintuple_P_bar=q_P,
        quintuple_T_K=q_T,
    )


# ---------------------------------------------------------------------------
# 3-structure isothermal domain, coexistence bands & VLE crease extractor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundaryVertex:
    """3-phase transition vertex on W+H (water_rich) or H+F (fluid_rich) boundary."""

    kind: Literal["water_rich", "fluid_rich"]
    pair: tuple[str, str]
    f1_Pa: float
    f2_Pa: float
    theta: float
    r_first: tuple[float, float]
    r_second: tuple[float, float]


@dataclass(frozen=True)
class VLECreaseVertex:
    """VLE pinch / 3-phase hydrate+vapor+liquid crease vertex at (T, P)."""

    structure: str
    f1_Pa: float
    f2_Pa: float
    y2_vapor: float
    y2_liquid: float
    r: tuple[float, float]


@dataclass(frozen=True)
class ThreeStructSlice:
    """Complete isothermal cross-section of CS-I / TS-I / CS-II at (T, P)."""

    T: float
    P_Pa: float
    water_phase: Literal["liquid", "ice"]
    fluid_curve: FluidCurve
    vle_pinch: VLEPinch | None
    vle_crease: VLECreaseVertex | None
    thetas: Float64Array
    s_F: Float64Array
    s_W: Float64Array
    s_W_by_structure: dict[str, Float64Array]
    loops_f: dict[str, list[Float64Array]]
    loops_r: dict[str, list[Float64Array]]
    water_vertices: tuple[BoundaryVertex, ...]
    fluid_vertices: tuple[BoundaryVertex, ...]
    triple: TripleHydratePoint | None
    coexistence_bands: tuple[CoexistenceBand, ...]
    multi_segment_rays: int = 0


def extract_three_struct_slice(
    T: float,
    P_Pa: float,
    model: BinaryTS1Model,
    *,
    use_eos: bool = True,
    n_theta: int = 320,
    n_s: int = 10,
) -> ThreeStructSlice:
    """Extract 3-structure stability domains, 2-phase bands, 3-hydrate triangle, and VLE crease."""
    sys = model.make_system(T, P_Pa, water_phase="auto")
    fc, vle_pinch = compute_fluid_curve_vle(T, P_Pa, model.guests, use_eos=use_eos, n_pts=240)
    triple = solve_triple_hydrate_point(T, P_Pa, model, use_eos=use_eos, fc=fc, sys=sys)

    # Check if VLE pinch sits inside the stable hydrate domain
    vle_crease: VLECreaseVertex | None = None
    extra_thetas: list[float] = []
    if vle_pinch is not None:
        th_vle = math.atan2(vle_pinch.f2_Pa, vle_pinch.f1_Pa)
        extra_thetas.extend([max(0.0, th_vle - 1e-6), th_vle, min(0.5 * math.pi, th_vle + 1e-6)])
        phis_vle = {s: float(sys.phi_w(s, [vle_pinch.f1_Pa, vle_pinch.f2_Pa])) for s in PRIMARY_STRUCTS}
        best_s = min(phis_vle, key=phis_vle.get)  # type: ignore[arg-type]
        if phis_vle[best_s] <= 1e-5:
            rv = sys.composition(best_s, [vle_pinch.f1_Pa, vle_pinch.f2_Pa])
            vle_crease = VLECreaseVertex(
                structure=best_s,
                f1_Pa=vle_pinch.f1_Pa,
                f2_Pa=vle_pinch.f2_Pa,
                y2_vapor=vle_pinch.y2_vapor,
                y2_liquid=vle_pinch.y2_liquid,
                r=(float(rv[0]), float(rv[1])),
            )

    if triple is not None and triple.inside:
        th_t = triple.theta
        extra_thetas.extend([max(0.0, th_t - 1e-6), th_t, min(0.5 * math.pi, th_t + 1e-6)])

    base_thetas = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-5, 0.08, 70),
            np.linspace(0.08, 0.5 * np.pi - 0.08, n_theta),
            0.5 * np.pi - np.geomspace(1e-5, 0.08, 35),
            np.array([0.5 * np.pi]),
            np.array(extra_thetas, dtype=np.float64),
        ])
    )

    sW_base: dict[str, Float64Array] = {
        s: np.array(
            [sys.solve_s_water_rich(s, [float(np.cos(t)), float(np.sin(t))]) for t in base_thetas],
            dtype=np.float64,
        )
        for s in PRIMARY_STRUCTS
    }
    sF_base = fc.s_max(base_thetas)
    phiF_base: dict[str, Float64Array] = {
        s: np.asarray(
            sys.phi_w(s, [sF_base * np.cos(base_thetas), sF_base * np.sin(base_thetas)]),
            dtype=np.float64,
        )
        for s in PRIMARY_STRUCTS
    }
    phi_min_F = np.minimum.reduce([phiF_base[s] for s in PRIMARY_STRUCTS])

    def _third(sa: str, sb: str) -> str:
        return next(s for s in PRIMARY_STRUCTS if s not in (sa, sb))

    water_verts: list[BoundaryVertex] = []
    fluid_verts: list[BoundaryVertex] = []
    pinch_thetas: list[float] = []
    refined_thetas: list[float] = []

    for i in range(len(base_thetas) - 1):
        th0, th1 = float(base_thetas[i]), float(base_thetas[i + 1])

        # Water-rich pairwise transitions (where tying pair beats the 3rd structure)
        for sa, sb in STRUCT_PAIRS:
            sc = _third(sa, sb)
            d0 = float(sW_base[sb][i] - sW_base[sa][i])
            d1 = float(sW_base[sb][i + 1] - sW_base[sa][i + 1])
            if np.isfinite(d0) and np.isfinite(d1) and d0 * d1 <= 0.0 and d0 != d1:
                def _dw(th: float, a: str = sa, b: str = sb) -> float:
                    ct, st = math.cos(th), math.sin(th)
                    return sys.solve_s_water_rich(b, [ct, st]) - sys.solve_s_water_rich(a, [ct, st])

                th_w = float(brentq(_dw, th0, th1, xtol=1e-11))
                ct, st = math.cos(th_w), math.sin(th_w)
                sw_a = sys.solve_s_water_rich(sa, [ct, st])
                sw_c = sys.solve_s_water_rich(sc, [ct, st])
                sf_w = float(fc.s_max(th_w))
                if sw_a <= sw_c + 1e-6 * max(sw_a, 1.0) and sw_a <= sf_w * (1.0 + 1e-9):
                    f1, f2 = sw_a * ct, sw_a * st
                    ra = sys.composition(sa, [f1, f2])
                    rb = sys.composition(sb, [f1, f2])
                    water_verts.append(
                        BoundaryVertex(
                            kind="water_rich",
                            pair=(sa, sb),
                            f1_Pa=f1,
                            f2_Pa=f2,
                            theta=th_w,
                            r_first=(float(ra[0]), float(ra[1])),
                            r_second=(float(rb[0]), float(rb[1])),
                        )
                    )
                    refined_thetas.extend([max(0.0, th_w - 1e-6), th_w, min(0.5 * math.pi, th_w + 1e-6)])

        # Fluid-rich pairwise transitions (where tying pair beats the 3rd structure and phi <= 0)
        for sa, sb in STRUCT_PAIRS:
            sc = _third(sa, sb)
            d0 = float(phiF_base[sb][i] - phiF_base[sa][i])
            d1 = float(phiF_base[sb][i + 1] - phiF_base[sa][i + 1])
            if np.isfinite(d0) and np.isfinite(d1) and d0 * d1 <= 0.0 and d0 != d1:
                def _df(th: float, a: str = sa, b: str = sb) -> float:
                    sf = float(fc.s_max(th))
                    ct, st = math.cos(th), math.sin(th)
                    return float(sys.phi_w(b, [sf * ct, sf * st])) - float(sys.phi_w(a, [sf * ct, sf * st]))

                th_f = float(brentq(_df, th0, th1, xtol=1e-11))
                sf = float(fc.s_max(th_f))
                f1, f2 = sf * math.cos(th_f), sf * math.sin(th_f)
                pa = float(sys.phi_w(sa, [f1, f2]))
                pc_v = float(sys.phi_w(sc, [f1, f2]))
                if pa <= pc_v + 1e-9 and pa <= 1e-7:
                    ra = sys.composition(sa, [f1, f2])
                    rb = sys.composition(sb, [f1, f2])
                    fluid_verts.append(
                        BoundaryVertex(
                            kind="fluid_rich",
                            pair=(sa, sb),
                            f1_Pa=f1,
                            f2_Pa=f2,
                            theta=th_f,
                            r_first=(float(ra[0]), float(ra[1])),
                            r_second=(float(rb[0]), float(rb[1])),
                        )
                    )
                    refined_thetas.extend([max(0.0, th_f - 1e-6), th_f, min(0.5 * math.pi, th_f + 1e-6)])

        # Pinch-off angles where min_S phi_S(s_F) == 0
        if np.isfinite(phi_min_F[i]) and np.isfinite(phi_min_F[i + 1]):
            if phi_min_F[i] * phi_min_F[i + 1] <= 0.0 and phi_min_F[i] != phi_min_F[i + 1]:
                def _pmin(th: float) -> float:
                    sf = float(fc.s_max(th))
                    ct, st = math.cos(th), math.sin(th)
                    return min(float(sys.phi_w(s, [sf * ct, sf * st])) for s in PRIMARY_STRUCTS)

                th_p = float(brentq(_pmin, th0, th1, xtol=1e-11))
                pinch_thetas.append(th_p)
                refined_thetas.extend([max(0.0, th_p - 1e-6), th_p, min(0.5 * math.pi, th_p + 1e-6)])

    # Densify narrow floating islands and narrow wedges around critical angles
    crit_angles = sorted(
        set(
            pinch_thetas
            + [v.theta for v in water_verts]
            + [v.theta for v in fluid_verts]
            + ([triple.theta] if triple is not None and triple.inside else [])
        )
    )
    for ta, tb in zip(crit_angles[:-1], crit_angles[1:]):
        if 1e-5 < (tb - ta) < 0.25:
            refined_thetas.extend(np.linspace(ta, tb, 24).tolist())

    thetas = np.unique(np.concatenate([base_thetas, np.array(refined_thetas, dtype=np.float64)]))
    s_F = fc.s_max(thetas)
    s_W_map: dict[str, Float64Array] = {
        s: np.array(
            [sys.solve_s_water_rich(s, [float(np.cos(th)), float(np.sin(th))]) for th in thetas],
            dtype=np.float64,
        )
        for s in PRIMARY_STRUCTS
    }
    s_W = np.minimum.reduce([s_W_map[s] for s in PRIMARY_STRUCTS])

    # Determine radial winner interval(s) on each ray
    intervals: dict[str, list[tuple[float, float] | None]] = {s: [] for s in PRIMARY_STRUCTS}
    multi_seg = 0

    for j, th in enumerate(thetas):
        if s_W[j] >= s_F[j]:
            for s in PRIMARY_STRUCTS:
                intervals[s].append(None)
            continue

        ct, st = float(np.cos(th)), float(np.sin(th))
        s_lo, s_hi = float(s_W[j]), float(s_F[j])
        s_probe = np.linspace(s_lo, s_hi, 32)
        phi_probe = {
            s: np.asarray(sys.phi_w(s, [s_probe * ct, s_probe * st]), dtype=np.float64)
            for s in PRIMARY_STRUCTS
        }

        crossings: list[float] = []
        for sa, sb in STRUCT_PAIRS:
            diff_p = phi_probe[sb] - phi_probe[sa]
            for k in range(len(s_probe) - 1):
                if diff_p[k] * diff_p[k + 1] <= 0.0 and diff_p[k] != diff_p[k + 1]:
                    def _ds(s_val: float, a: str = sa, b: str = sb) -> float:
                        return float(sys.phi_w(b, [s_val * ct, s_val * st])) - float(
                            sys.phi_w(a, [s_val * ct, s_val * st])
                        )

                    sc_val = float(brentq(_ds, float(s_probe[k]), float(s_probe[k + 1]), xtol=1e-6))
                    crossings.append(sc_val)

        edges = [s_lo] + sorted(crossings) + [s_hi]
        raw_segs: list[tuple[str, float, float]] = []
        for a_e, b_e in zip(edges[:-1], edges[1:]):
            if b_e - a_e < 1e-8:
                continue
            mid = 0.5 * (a_e + b_e)
            phis_mid = {s: float(sys.phi_w(s, [mid * ct, mid * st])) for s in PRIMARY_STRUCTS}
            winner = min(phis_mid, key=phis_mid.get)  # type: ignore[arg-type]
            if raw_segs and raw_segs[-1][0] == winner:
                raw_segs[-1] = (winner, raw_segs[-1][1], b_e)
            else:
                raw_segs.append((winner, a_e, b_e))

        seg_for: dict[str, tuple[float, float] | None] = {s: None for s in PRIMARY_STRUCTS}
        seen: set[str] = set()
        for w, a_e, b_e in raw_segs:
            if w in seen:
                multi_seg += 1
            seen.add(w)
            seg_for[w] = (a_e, b_e)
        for s in PRIMARY_STRUCTS:
            intervals[s].append(seg_for[s])

    # Build closed polygon loops in (f1, f2) and (r1, r2)
    loops_f: dict[str, list[Float64Array]] = {s: [] for s in PRIMARY_STRUCTS}
    loops_r: dict[str, list[Float64Array]] = {s: [] for s in PRIMARY_STRUCTS}
    for s in PRIMARY_STRUCTS:
        segs = intervals[s]
        j = 0
        while j < len(thetas):
            if segs[j] is None:
                j += 1
                continue
            j_start = j
            while j < len(thetas) and segs[j] is not None:
                j += 1
            j_end = j
            if j_end - j_start < 2:
                continue
            lo_f1, lo_f2, hi_f1, hi_f2 = [], [], [], []
            for k in range(j_start, j_end):
                seg = segs[k]
                assert seg is not None
                a_e, b_e = seg
                ct, st = float(np.cos(thetas[k])), float(np.sin(thetas[k]))
                lo_f1.append(a_e * ct)
                lo_f2.append(a_e * st)
                hi_f1.append(b_e * ct)
                hi_f2.append(b_e * st)
            lf1 = np.concatenate([lo_f1, hi_f1[::-1], [lo_f1[0]]])
            lf2 = np.concatenate([lo_f2, hi_f2[::-1], [lo_f2[0]]])
            loops_f[s].append(np.column_stack([lf1, lf2]))
            lr1, lr2 = sys.composition(s, [lf1, lf2])
            loops_r[s].append(np.column_stack([lr1, lr2]))

    # Trace 2-phase coexistence bands via chord-normal continuation
    def _trace_pair_band(
        sa: str,
        sb: str,
        ep1: tuple[float, float],
        ep2: tuple[float, float],
        n_pts: int = 28,
    ) -> CoexistenceBand | None:
        sc = _third(sa, sb)
        f1_a, f2_a = ep1
        f1_b, f2_b = ep2
        df1, df2 = f1_b - f1_a, f2_b - f2_a
        chord_len = math.hypot(df1, df2)
        if chord_len < 1e-6:
            return None
        n1, n2 = -df2 / chord_len, df1 / chord_len
        band_f: list[tuple[float, float]] = []
        band_rA: list[tuple[float, float]] = []
        band_rB: list[tuple[float, float]] = []

        def _rec(f1c: float, f2c: float) -> None:
            ra = sys.composition(sa, [f1c, f2c])
            rb = sys.composition(sb, [f1c, f2c])
            band_f.append((f1c, f2c))
            band_rA.append((float(ra[0]), float(ra[1])))
            band_rB.append((float(rb[0]), float(rb[1])))

        _rec(f1_a, f2_a)
        tau_prev = 0.0
        for u in np.linspace(0.0, 1.0, n_pts)[1:-1]:
            b1 = f1_a + float(u) * df1
            b2 = f2_a + float(u) * df2

            def _dt(tau: float) -> float:
                x, y = b1 + tau * n1, b2 + tau * n2
                if x < 0.0 or y < 0.0:
                    return float("nan")
                return float(sys.phi_w(sb, [x, y])) - float(sys.phi_w(sa, [x, y]))

            tau_min_q, tau_max_q = -float("inf"), float("inf")
            for bc, nc in ((b1, n1), (b2, n2)):
                if nc > 1e-15:
                    tau_min_q = max(tau_min_q, -bc / nc)
                elif nc < -1e-15:
                    tau_max_q = min(tau_max_q, -bc / nc)

            found: float | None = None
            for scale in (0.02, 0.06, 0.18, 0.50, 1.50):
                hw = max(scale * chord_len, 200.0)
                lo = max(tau_min_q, tau_prev - hw)
                hi = min(tau_max_q, tau_prev + hw)
                if hi <= lo:
                    continue
                v_lo, v_hi = _dt(lo), _dt(hi)
                if np.isfinite(v_lo) and np.isfinite(v_hi) and v_lo * v_hi <= 0.0 and v_lo != v_hi:
                    found = float(brentq(_dt, lo, hi, xtol=1e-6, rtol=1e-10))
                    break

            if found is not None:
                f1c, f2c = b1 + found * n1, b2 + found * n2
                th_c = math.atan2(f2c, f1c)
                s_c = math.hypot(f1c, f2c)
                pa = float(sys.phi_w(sa, [f1c, f2c]))
                pc_v = float(sys.phi_w(sc, [f1c, f2c]))
                if (
                    s_c <= float(fc.s_max(th_c)) * (1.0 + 1e-5)
                    and pa <= 1e-4
                    and pa <= pc_v + 1e-5
                ):
                    tau_prev = found
                    _rec(f1c, f2c)
        _rec(f1_b, f2_b)
        if len(band_f) < 2:
            return None
        # Verify midpoint actually belongs to pair (sa, sb) rather than being occluded by sc
        if len(band_f) >= 3:
            mf1, mf2 = band_f[len(band_f) // 2]
            if float(sys.phi_w(sa, [mf1, mf2])) > float(sys.phi_w(sc, [mf1, mf2])) + 1e-4:
                return None
        return CoexistenceBand(
            structures=(sa, sb),
            f_points=np.asarray(band_f, dtype=np.float64),
            r_first=np.asarray(band_rA, dtype=np.float64),
            r_second=np.asarray(band_rB, dtype=np.float64),
        )

    bands: list[CoexistenceBand] = []
    for sa, sb in STRUCT_PAIRS:
        eps: list[tuple[float, float]] = []
        for v in water_verts:
            if v.pair == (sa, sb):
                eps.append((v.f1_Pa, v.f2_Pa))
        for v in fluid_verts:
            if v.pair == (sa, sb):
                eps.append((v.f1_Pa, v.f2_Pa))
        if triple is not None and triple.inside:
            eps.append((triple.f1_Pa, triple.f2_Pa))
        # Deduplicate close endpoints
        uniq_eps: list[tuple[float, float]] = []
        for p in eps:
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 50.0 for q in uniq_eps):
                uniq_eps.append(p)
        if len(uniq_eps) == 2:
            # Order from smaller s to larger s
            uniq_eps.sort(key=lambda p: math.hypot(p[0], p[1]))
            b = _trace_pair_band(sa, sb, uniq_eps[0], uniq_eps[1])
            if b is not None:
                bands.append(b)
        elif len(uniq_eps) > 2:
            # If triple point is inside and multiple boundary vertices exist, connect each boundary vertex to P*
            if triple is not None and triple.inside:
                pt_t = (triple.f1_Pa, triple.f2_Pa)
                for p in uniq_eps:
                    if math.hypot(p[0] - pt_t[0], p[1] - pt_t[1]) > 50.0:
                        pair_pts = sorted([p, pt_t], key=lambda q: math.hypot(q[0], q[1]))
                        b = _trace_pair_band(sa, sb, pair_pts[0], pair_pts[1])
                        if b is not None:
                            bands.append(b)
            else:
                uniq_eps.sort(key=lambda p: math.atan2(p[1], p[0]))
                for p1, p2 in zip(uniq_eps[:-1], uniq_eps[1:]):
                    b = _trace_pair_band(sa, sb, p1, p2)
                    if b is not None:
                        bands.append(b)

    return ThreeStructSlice(
        T=float(T),
        P_Pa=float(P_Pa),
        water_phase=sys.active_water_phase,
        fluid_curve=fc,
        vle_pinch=vle_pinch,
        vle_crease=vle_crease,
        thetas=thetas,
        s_F=s_F,
        s_W=s_W,
        s_W_by_structure=s_W_map,
        loops_f=loops_f,
        loops_r=loops_r,
        water_vertices=tuple(water_verts),
        fluid_vertices=tuple(fluid_verts),
        triple=triple,
        coexistence_bands=tuple(bands),
        multi_segment_rays=multi_seg,
    )


# ---------------------------------------------------------------------------
# Exact lever-rule water-fraction calculator along constant-z2 path
# ---------------------------------------------------------------------------


def _point_in_polygon(x: float, y: float, poly: NDArray[np.float64]) -> bool:
    """Ray-casting point-in-polygon check."""
    inside = False
    n = len(poly)
    for i in range(n - 1):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[i + 1, 0]), float(poly[i + 1, 1])
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def _barycentric_3(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> tuple[float, float, float] | None:
    """Solve p = w_a*a + w_b*b + w_c*c with w_a + w_b + w_c = 1."""
    mat = np.array(
        [[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]], dtype=np.float64
    )
    det = float(np.linalg.det(mat))
    if abs(det) < 1e-18:
        return None
    rhs = np.array([p[0] - c[0], p[1] - c[1]], dtype=np.float64)
    wa, wb = np.linalg.solve(mat, rhs)
    wc = 1.0 - float(wa) - float(wb)
    return float(wa), float(wb), wc


def compute_lever_rule_water_fractions(
    sl: ThreeStructSlice,
    z2_target: float,
    r_grid: NDArray[np.float64],
) -> dict[str, Float64Array]:
    """Compute exact water-mole fractions of (W, CS1, TS1, CS2, F) along constant z2.

    Every point ``(r1, r2) = (r*(1-z2), r*z2)`` lies in one of:
      - Water + hydrate(s) region (below W+H boundary; tie-lines to W=(0,0)),
      - Single-phase hydrate (CS1, TS1, or CS2),
      - 2-phase hydrate coexistence band (e.g. CS1+TS1, TS1+CS2, CS1+CS2),
      - 3-phase hydrate tie-triangle (CS1+TS1+CS2),
      - Hydrate + fluid (F) region (above H+F boundary).
    """
    names = ("W", "CS1", "TS1", "CS2", "F")
    fracs: dict[str, Float64Array] = {k: np.zeros(len(r_grid), dtype=np.float64) for k in names}
    tol = -1e-9

    # Precompute boundary segments for W+H+H and H+H+F tie-triangles
    w_tris: list[tuple[str, str, tuple[float, float], tuple[float, float]]] = [
        (v.pair[0], v.pair[1], v.r_first, v.r_second) for v in sl.water_vertices
    ]
    f_tris: list[tuple[str, str, tuple[float, float], tuple[float, float]]] = [
        (v.pair[0], v.pair[1], v.r_first, v.r_second) for v in sl.fluid_vertices
    ]

    # Precompute band quads for fast 2-phase lever rule
    band_quads: list[tuple[str, str, CoexistenceBand, Float64Array]] = [
        (b.structures[0], b.structures[1], b, b.polygon_r) for b in sl.coexistence_bands
    ]

    for idx, r_val in enumerate(r_grid):
        r = float(r_val)
        p = (r * (1.0 - z2_target), r * z2_target)

        # 1. Single-phase hydrate polygons
        matched = False
        for s in PRIMARY_STRUCTS:
            for lp in sl.loops_r[s]:
                if _point_in_polygon(p[0], p[1], lp):
                    fracs[s][idx] = 1.0
                    matched = True
                    break
            if matched:
                break
        if matched:
            continue

        # 2. 3-hydrate tie-triangle CS1 + TS1 + CS2
        if sl.triple is not None and sl.triple.inside:
            rv = sl.triple.r_vertices
            w = _barycentric_3(p, rv["CS1"], rv["TS1"], rv["CS2"])
            if w is not None and min(w) >= tol:
                ws = np.clip(w, 0.0, 1.0)
                ws = ws / ws.sum()
                fracs["CS1"][idx], fracs["TS1"][idx], fracs["CS2"][idx] = ws
                continue

        # 3. 2-phase hydrate coexistence bands (exact tie-line interpolation across quad)
        for sa, sb, band, poly in band_quads:
            if _point_in_polygon(p[0], p[1], poly):
                n_tl = len(band.r_first)
                best_res = (1e9, 0.5)
                for k in range(n_tl - 1):
                    a0 = (float(band.r_first[k, 0]), float(band.r_first[k, 1]))
                    b0 = (float(band.r_second[k, 0]), float(band.r_second[k, 1]))
                    a1 = (float(band.r_first[k + 1, 0]), float(band.r_first[k + 1, 1]))
                    b1 = (float(band.r_second[k + 1, 0]), float(band.r_second[k + 1, 1]))
                    for t1, t2, t3, is_a_pair in (
                        (a0, b0, a1, True),
                        (b0, b1, a1, False),
                    ):
                        bw = _barycentric_3(p, t1, t2, t3)
                        if bw is not None and min(bw) >= -1e-6:
                            if is_a_pair:
                                wa = float(np.clip(bw[0] + bw[2], 0.0, 1.0))
                            else:
                                wa = float(np.clip(bw[2], 0.0, 1.0))
                            best_res = (0.0, wa)
                            break
                    if best_res[0] == 0.0:
                        break
                fracs[sa][idx] = best_res[1]
                fracs[sb][idx] = 1.0 - best_res[1]
                matched = True
                break
        if matched:
            continue

        # 4. Water-rich 3-phase triangles W + H_a + H_b (W at origin (0, 0))
        for sa, sb, ra, rb in w_tris:
            # Solve p = w_a * ra + w_b * rb  => w_W = 1 - w_a - w_b
            w = _barycentric_3(p, ra, rb, (0.0, 0.0))
            if w is not None and min(w) >= tol:
                ws = np.clip(w, 0.0, 1.0)
                ws = ws / ws.sum()
                fracs[sa][idx], fracs[sb][idx], fracs["W"][idx] = ws
                matched = True
                break
        if matched:
            continue

        # 5. Water-rich 2-phase region W + H_s (ray from (0,0) through p intersects W+H boundary)
        best_r_w = float("inf")
        best_s_w = ""
        for s in PRIMARY_STRUCTS:
            for lp in sl.loops_r[s]:
                for k in range(len(lp) - 1):
                    x1, y1 = float(lp[k, 0]), float(lp[k, 1])
                    x2, y2 = float(lp[k + 1, 0]), float(lp[k + 1, 1])
                    # Intersect ray r*(1-z2, z2) with segment (x1,y1)-(x2,y2)
                    dx, dy = x2 - x1, y2 - y1
                    ux, uy = 1.0 - z2_target, z2_target
                    det = ux * (-dy) - uy * (-dx)
                    if abs(det) < 1e-18:
                        continue
                    r_int = (x1 * (-dy) - y1 * (-dx)) / det
                    u_int = (ux * y1 - uy * x1) / det
                    if -1e-9 <= u_int <= 1.0 + 1e-9 and r_int > r and r_int < best_r_w:
                        best_r_w = r_int
                        best_s_w = s
        if best_s_w and np.isfinite(best_r_w):
            # Check if we are on the water side (closest intersection from origin is at best_r_w)
            fh = float(np.clip(r / best_r_w, 0.0, 1.0))
            fracs[best_s_w][idx] = fh
            fracs["W"][idx] = 1.0 - fh
            continue

        # 6. Fluid-rich region (above H+F boundary): assign remaining to F
        # Estimate hydrate fraction along constant-z2 vs fluid-rich boundary
        best_r_f = -1.0
        best_s_f = ""
        for s in PRIMARY_STRUCTS:
            for lp in sl.loops_r[s]:
                for k in range(len(lp) - 1):
                    x1, y1 = float(lp[k, 0]), float(lp[k, 1])
                    x2, y2 = float(lp[k + 1, 0]), float(lp[k + 1, 1])
                    dx, dy = x2 - x1, y2 - y1
                    ux, uy = 1.0 - z2_target, z2_target
                    det = ux * (-dy) - uy * (-dx)
                    if abs(det) < 1e-18:
                        continue
                    r_int = (x1 * (-dy) - y1 * (-dx)) / det
                    u_int = (ux * y1 - uy * x1) / det
                    if -1e-9 <= u_int <= 1.0 + 1e-9 and 0.0 < r_int <= r and r_int > best_r_f:
                        best_r_f = r_int
                        best_s_f = s
        if best_s_f and best_r_f > 0.0:
            # In fluid-rich excess (pure fluid has no water): all water remains in hydrate
            fracs[best_s_f][idx] = 1.0
            fracs["F"][idx] = 0.0
        elif f_tris:
            # Check if between fluid-rich tie-line endpoints (assign water split proportionally)
            best_pair = f_tris[0]
            fracs[best_pair[0]][idx] = 0.5
            fracs[best_pair[1]][idx] = 0.5

    return fracs
