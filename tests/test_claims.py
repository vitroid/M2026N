#!/usr/bin/env python3
"""Automated verification suite for Agent-Native claims (C1-C6) and metadata sync."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from vdwp import chempot, crystals, eos, reference
from vdwp.models import SI_PP72

from ts1_phase import (
    PRIMARY_STRUCTS,
    VM_EMPTY_CM3,
    P0_TIP4PICE_PA,
    build_ch3cf3_co2_model,
    compute_fluid_curve_vle,
    extract_three_struct_slice,
    solve_triple_hydrate_point,
)

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "results" / "ch3cf3_co2_summary.json"
FIGURES = (
    "fig1_pressure_and_liquefaction",
    "fig2_atlas_100bar_2d",
    "fig3_atlas_100bar_3d",
    "fig4_vle_regimes_20bar_40bar",
    "fig5_water_ratio_ts1_transition",
)


class TestTS1Claims(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = build_ch3cf3_co2_model()
        cls.summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    def test_metadata_and_artifacts(self) -> None:
        # Check UTF-8, required keys, and zero leftover {{PLACEHOLDER}} tokens
        for rel in ("AGENTS.md", "llms.txt", "claims.yaml", "EXPLORATION.md", "CITATION.cff", "codemeta.json", "README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertTrue(text.strip(), f"{rel} is empty")
            self.assertEqual(re.findall(r"\{\{[A-Z0-9_]+\}\}", text), [], f"Unfilled placeholder in {rel}")

        cm = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
        self.assertEqual(cm["@type"], "SoftwareSourceCode")
        self.assertIn("agent-native-paper", cm["keywords"])

        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{cm["version"]}"', cff)

        for stem in FIGURES:
            for ext in ("png", "pdf"):
                fp = ROOT / "figures" / f"{stem}.{ext}"
                self.assertTrue(fp.exists() and fp.stat().st_size > 10_000, f"Missing or tiny figure: {fp}")

    def test_C1_m2026d_exact_reproduction(self) -> None:
        # 1. Exact algebraic equality of empty-hydrate chemical potential difference vs M2026D
        max_err = 0.0
        for P_bar in (15.0, 40.0, 100.0, 200.0):
            P_Pa = P_bar * 1e5
            dp = P_Pa - P0_TIP4PICE_PA
            for T in (255.0, 265.0, 272.0, 273.15, 280.0, 285.0):
                sy = self.model.make_system(T, P_Pa, include_hs1=True, water_phase="auto")
                dmu_cs1 = reference.delta_mu_beta_water(T, P_Pa, SI_PP72, water_phase="auto")
                mu_e_cs1 = crystals.mu_e["CS1"] + VM_EMPTY_CM3["CS1"] * dp * 1e-9
                mu_w_ref = mu_e_cs1 - dmu_cs1
                for s in (*PRIMARY_STRUCTS, "HS1"):
                    mu_e_s = crystals.mu_e[s] + VM_EMPTY_CM3[s] * dp * 1e-9
                    expected = mu_e_s - mu_w_ref
                    err = abs(sy.dmu_bW[s] - expected)
                    max_err = max(max_err, err)
        self.assertLess(max_err, 1e-10)

        # 2. Pure-component 273.15 K P_diss reproduction
        T0 = 273.15
        for guest_idx, expected_bar, expected_phase, tol in (
            (0, 12.56, "CS1", 0.05),
            (1, 0.841, "CS2", 0.01),
        ):
            guest = self.model.guests[guest_idx]

            def _phi_min(p_bar: float) -> float:
                p_pa = p_bar * 1e5
                fug, _, _ = eos.pr_eos_pure(T0, p_pa, guest)
                sy = self.model.make_system(T0, p_pa, water_phase="auto")
                fvec = [fug, 0.0] if guest_idx == 0 else [0.0, fug]
                return min(float(sy.phi_w(s, fvec)) for s in PRIMARY_STRUCTS)

            p_calc = float(brentq(_phi_min, 0.2, 30.0, xtol=1e-6))
            self.assertAlmostEqual(p_calc, expected_bar, delta=tol)
            fug, _, _ = eos.pr_eos_pure(T0, p_calc * 1e5, guest)
            sy = self.model.make_system(T0, p_calc * 1e5, water_phase="auto")
            fvec = [fug, 0.0] if guest_idx == 0 else [0.0, fug]
            winner = min(PRIMARY_STRUCTS, key=lambda s: float(sy.phi_w(s, fvec)))
            self.assertEqual(winner, expected_phase)

        # 3. M2026D 100 bar, 273.15 K binary transitions: CS1 -> TS1 (~0.312) -> CS2 (~0.543)
        sy100 = self.model.make_system(273.15, 100e5, water_phase="auto")
        fc100, _ = compute_fluid_curve_vle(273.15, 100e5, self.model.guests, use_eos=True)
        ys = np.linspace(0.0, 1.0, 200)
        seq: list[tuple[float, str]] = []
        for y in ys:
            f1, f2 = fc100.fugacity_at_y2(float(y))
            w = min(PRIMARY_STRUCTS, key=lambda s: float(sy100.phi_w(s, [f1, f2])))
            if not seq or seq[-1][1] != w:
                seq.append((float(y), w))
        self.assertEqual([w for _, w in seq], ["CS1", "TS1", "CS2"])
        self.assertAlmostEqual(seq[1][0], 0.3116, delta=0.01)
        self.assertAlmostEqual(seq[2][0], 0.5427, delta=0.01)

    def test_C2_liquefaction_eutectic_conversion(self) -> None:
        ps = self.summary["pressure_scan"]
        for p in ("40bar", "50bar", "100bar", "200bar", "300bar"):
            self.assertEqual(ps[p]["ideal_seq"], ["CS1", "TS1"])
            self.assertEqual(ps[p]["eos_seq"], ["CS1", "TS1", "CS2"])
        self.assertEqual(ps["350bar"]["eos_seq"], ["CS1", "TS1"])
        loc = self.summary["triple_point_locus"]
        self.assertAlmostEqual(loc["pure_ch3cf3_ts1_P_273K_bar"], 212.21, delta=0.5)
        self.assertAlmostEqual(loc["pure_ch3cf3_ts1_P_ridge_bar"], 309.26, delta=0.5)
        q1, q2 = self.summary["atlas_100bar"]["quads"]
        self.assertAlmostEqual(q1["y2_gas"], 0.3198, delta=0.005)
        self.assertAlmostEqual(q1["T_K"], 280.86, delta=0.05)
        self.assertAlmostEqual(q2["y2_gas"], 0.4076, delta=0.005)
        self.assertAlmostEqual(q2["T_K"], 281.06, delta=0.05)

    def test_C3_triple_and_quintuple_points(self) -> None:
        tp = solve_triple_hydrate_point(273.15, 100e5, self.model, use_eos=True, include_hs1=True)
        self.assertIsNotNone(tp)
        assert tp is not None
        self.assertTrue(tp.inside)
        sy = self.model.make_system(273.15, 100e5, include_hs1=True, water_phase="auto")
        phis = [float(sy.phi_w(s, [tp.f1_Pa, tp.f2_Pa])) for s in PRIMARY_STRUCTS]
        self.assertLess(max(phis) - min(phis), 1e-9)
        self.assertGreater(tp.hs1_margin_kj, 0.15)  # type: ignore[arg-type]

        loc = self.summary["triple_point_locus"]
        self.assertAlmostEqual(loc["quintuple_P_bar"], 25.99, delta=0.15)
        self.assertAlmostEqual(loc["quintuple_T_K"], 279.39, delta=0.10)
        self.assertAlmostEqual(self.summary["atlas_100bar"]["T_4ph_water_hi_K"], 277.37, delta=0.10)

    def test_C4_vle_regimes_20bar_40bar(self) -> None:
        vle = self.summary["vle_regimes"]
        self.assertEqual(vle["20bar_vle_crease_sequence"], ["CS1", "TS1", "CS2"])
        self.assertEqual(vle["20bar_270K_crease"]["structure"], "TS1")
        self.assertEqual(vle["40bar_vle_plateau"]["structure"], "CS1")
        self.assertEqual(vle["40bar_280_16K_ts1_loops"], 1)

        # Verify VLE pinch fugacity equality at 20 bar, 270 K and 40 bar, 280.16 K
        for P_bar, T in ((20.0, 270.0), (40.0, 280.16)):
            fc, vp = compute_fluid_curve_vle(T, P_bar * 1e5, self.model.guests, use_eos=True)
            self.assertIsNotNone(vp)
            assert vp is not None
            fv, _, _ = eos.pr_eos_mixture(T, P_bar * 1e5, [1.0 - vp.y2_vapor, vp.y2_vapor], self.model.guests)
            fl, _, _ = eos.pr_eos_mixture(T, P_bar * 1e5, [1.0 - vp.y2_liquid, vp.y2_liquid], self.model.guests)
            self.assertLess(abs(float(fv[0] - fl[0])) / max(float(fv[0]), 1.0), 0.02)
            self.assertLess(abs(float(fv[1] - fl[1])) / max(float(fv[1]), 1.0), 0.02)

    def test_C5_water_ratio_ts1_conversion(self) -> None:
        wr = self.summary["water_ratio_transition"]
        self.assertAlmostEqual(wr["max_ts1_water_fraction"], 1.0, delta=1e-6)
        self.assertAlmostEqual(wr["r_enter_pure_ts1"], 0.1253, delta=0.002)
        phases = [row["phases"] for row in wr["phase_sequence_vs_r"]]
        self.assertEqual(phases, ["W+CS1+CS2", "CS1+CS2", "CS1+TS1+CS2", "TS1+CS2", "TS1"])

    def test_C6_reentrance_and_hs1_metastability(self) -> None:
        self.assertGreater(self.summary["hs1_min_margin_kj"], 0.14)
        loc = self.summary["triple_point_locus"]
        self.assertAlmostEqual(loc["triple_arch_apex_P_bar"], 338.16, delta=0.5)
        self.assertAlmostEqual(loc["triple_arch_apex_T_K"], 270.67, delta=0.15)
        pts = sorted(loc["points"], key=lambda p: abs(p["P_bar"] - 200.0))
        self.assertAlmostEqual(pts[0]["T_water_lo_K"], 255.06, delta=1.5)

        # Ensure zero multi-segment rays on key isothermal slices
        for P_bar, T in ((100.0, 273.15), (100.0, 279.50), (100.0, 280.95), (20.0, 270.0), (40.0, 280.16)):
            sl = extract_three_struct_slice(T, P_bar * 1e5, self.model, use_eos=True, n_theta=200, n_s=6)
            self.assertEqual(sl.multi_segment_rays, 0)

    def test_code_vs_latex_sync(self) -> None:
        required_manuscripts = (
            "paper/M2026N.tex",
            "paper/M2026N-ja.tex",
            "paper/M2026N-ja.md",
            "paper/M2026N.pdf",
            "paper/M2026N-ja.pdf",
        )
        for rel in required_manuscripts:
            fp = ROOT / rel
            self.assertTrue(fp.exists(), f"Missing manuscript file: {fp}")
            if rel.endswith(".pdf"):
                self.assertGreater(fp.stat().st_size, 100_000, f"PDF too small: {fp}")
            else:
                self.assertGreater(fp.stat().st_size, 5_000, f"Manuscript too small: {fp}")

        # Ensure zero stale repo URLs or superseded HS-I margin values
        check_files = (
            "AGENTS.md",
            "llms.txt",
            "README.md",
            "CITATION.cff",
            "codemeta.json",
            "claims.yaml",
            "EXPLORATION.md",
            "paper/M2026N.tex",
            "paper/M2026N-ja.tex",
        )
        for rel in check_files:
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("vitroid/ts1", txt, f"Stale repo URL in {rel}")
            self.assertNotIn("0.1548", txt, f"Stale HS-I margin in {rel}")

        # Check key quantitative invariants across both English and Japanese TeX
        loc = self.summary["triple_point_locus"]
        a100 = self.summary["atlas_100bar"]
        q1, q2 = a100["quads"]
        expected_tokens = (
            f"{loc['quintuple_P_bar']:.2f}",
            f"{loc['quintuple_T_K']:.2f}",
            f"{a100['T_4ph_water_hi_K']:.2f}",
            f"{q1['y2_gas']:.3f}",
            f"{q1['T_K']:.2f}",
            f"{q2['y2_gas']:.3f}",
            f"{q2['T_K']:.2f}",
            f"{self.summary['water_ratio_transition']['r_enter_pure_ts1']:.4f}",
            f"{loc['triple_arch_apex_P_bar']:.2f}",
            f"{loc['triple_arch_apex_T_K']:.2f}",
            f"{loc['pure_ch3cf3_ts1_P_273K_bar']:.2f}",
            f"{loc['pure_ch3cf3_ts1_P_ridge_bar']:.2f}",
            f"{self.summary['pressure_scan']['20bar']['vle_plateau']['T_K']:.2f}",
            f"{self.summary['vle_regimes']['40bar_vle_plateau']['T_K']:.2f}",
            f"{self.summary['hs1_min_margin_kj']:.4f}",
            "261.49",
        )
        for rel in ("paper/M2026N.tex", "paper/M2026N-ja.tex"):
            tex = (ROOT / rel).read_text(encoding="utf-8")
            for tok in expected_tokens:
                self.assertIn(tok, tex, f"Invariant token '{tok}' missing in {rel}")


if __name__ == "__main__":
    unittest.main()
