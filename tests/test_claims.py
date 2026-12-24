#!/usr/bin/env python3
"""Automated verification suite for Agent-Native claims (C1-C6) and metadata sync (CHF3 + CH3CF3)."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np

from vdwp import crystals, eos, reference
from vdwp.models import SI_PP72

from ts1_phase import (
    PRIMARY_STRUCTS,
    VM_EMPTY_CM3,
    P0_TIP4PICE_PA,
    build_ch3cf3_chf3_model,
    compute_fluid_curve_vle,
    extract_three_struct_slice,
    solve_triple_hydrate_point,
)

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "results" / "ch3cf3_chf3_summary.json"
FIGURES = (
    "fig1_pressure_and_liquefaction",
    "fig2_atlas_50bar_2d",
    "fig3_atlas_50bar_3d",
    "fig4_vle_regimes_10bar_15bar",
    "fig5_water_ratio_ts1_transition",
)


class TestTS1Claims(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = build_ch3cf3_chf3_model()
        cls.summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    def test_metadata_and_artifacts(self) -> None:
        for rel in ("AGENTS.md", "llms.txt", "claims.yaml", "EXPLORATION.md", "CITATION.cff", "codemeta.json", "README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertTrue(text.strip(), f"{rel} is empty")
            self.assertEqual(re.findall(r"\{\{[A-Z0-9_]+\}\}", text), [], f"Unfilled placeholder in {rel}")

        cm = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
        self.assertEqual(cm["@type"], "SoftwareSourceCode")
        self.assertIn("agent-native-paper", cm["keywords"])
        self.assertIn("CHF3", cm["keywords"])

        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{cm["version"]}"', cff)

        for stem in FIGURES:
            for ext in ("png", "pdf"):
                fp = ROOT / "figures" / f"{stem}.{ext}"
                self.assertTrue(fp.exists() and fp.stat().st_size > 10_000, f"Missing or tiny figure: {fp}")

    def test_C1_m2026d_exact_reproduction(self) -> None:
        max_err = 0.0
        for P_bar in (5.0, 20.0, 50.0, 100.0, 200.0):
            P_Pa = P_bar * 1e5
            dp = P_Pa - P0_TIP4PICE_PA
            for T in (265.0, 273.15, 280.0, 285.0, 293.16):
                sy = self.model.make_system(T, P_Pa, include_hs1=True, water_phase="auto")
                dmu_cs1 = reference.delta_mu_beta_water(T, P_Pa, SI_PP72, water_phase="auto")
                mu_e_cs1 = crystals.mu_e["CS1"] + VM_EMPTY_CM3["CS1"] * dp * 1e-9
                mu_w_ref = mu_e_cs1 - dmu_cs1
                for s in (*PRIMARY_STRUCTS, "HS1"):
                    mu_e_s = crystals.mu_e[s] + VM_EMPTY_CM3[s] * dp * 1e-9
                    expected = mu_e_s - mu_w_ref
                    max_err = max(max_err, abs(sy.dmu_bW[s] - expected))
        self.assertLess(max_err, 1e-10)

        # Pure-component Q2 experimental anchor reproduction
        for guest_idx, T_anc, P_anc_bar, expected_phase in (
            (0, 292.25, 40.70, "CS1"),
            (1, 283.33, 8.38, "CS2"),
        ):
            guest = self.model.guests[guest_idx]
            fug, _, _ = eos.pr_eos_pure(T_anc, P_anc_bar * 1e5, guest)
            sy = self.model.make_system(T_anc, P_anc_bar * 1e5, water_phase="auto")
            fvec = [fug, 0.0] if guest_idx == 0 else [0.0, fug]
            phis = {s: float(sy.phi_w(s, fvec)) for s in PRIMARY_STRUCTS}
            winner = min(PRIMARY_STRUCTS, key=lambda s: phis[s])
            self.assertEqual(winner, expected_phase)
            self.assertLess(abs(phis[winner]), 0.01)

    def test_C2_liquefaction_preservation(self) -> None:
        ps = self.summary["pressure_scan"]
        for p in ("35bar", "50bar", "100bar", "200bar", "300bar"):
            self.assertEqual(ps[p]["ideal_seq"], ["CS1", "TS1"])
            self.assertEqual(ps[p]["eos_seq"], ["CS1", "TS1", "CS2"])
        self.assertEqual(ps["350bar"]["eos_seq"], ["CS1", "TS1"])
        loc = self.summary["triple_point_locus"]
        self.assertAlmostEqual(loc["pure_ch3cf3_ts1_P_273K_bar"], 223.86, delta=0.5)
        self.assertAlmostEqual(loc["pure_ch3cf3_ts1_P_ridge_bar"], 320.79, delta=0.5)

    def test_C3_triple_and_quintuple_points(self) -> None:
        tp = solve_triple_hydrate_point(273.15, 50e5, self.model, use_eos=True, include_hs1=True)
        self.assertIsNotNone(tp)
        assert tp is not None
        self.assertTrue(tp.inside)
        sy = self.model.make_system(273.15, 50e5, include_hs1=True, water_phase="auto")
        phis = [float(sy.phi_w(s, [tp.f1_Pa, tp.f2_Pa])) for s in PRIMARY_STRUCTS]
        self.assertLess(max(phis) - min(phis), 1e-9)
        self.assertGreater(tp.hs1_margin_kj, 0.15)  # type: ignore[arg-type]

        loc = self.summary["triple_point_locus"]
        self.assertAlmostEqual(loc["quintuple_P_bar"], 5.22, delta=0.10)
        self.assertAlmostEqual(loc["quintuple_T_K"], 276.18, delta=0.10)
        self.assertAlmostEqual(loc["triple_arch_apex_P_bar"], 164.73, delta=0.5)
        self.assertAlmostEqual(loc["triple_arch_apex_T_K"], 271.95, delta=0.15)
        a50 = self.summary["atlas_50bar"]
        self.assertAlmostEqual(a50["T_4ph_water_hi_K"], 275.00, delta=0.10)
        self.assertAlmostEqual(a50["T_4ph_water_lo_K"], 256.88, delta=0.15)

    def test_C4_vle_plateau_traversal(self) -> None:
        vle = self.summary["vle_regimes"]
        self.assertEqual(vle["10bar_vle_crease_sequence"], ["CS1", "TS1", "CS2"])
        self.assertEqual(vle["10bar_273K_crease"]["structure"], "TS1")
        self.assertEqual(vle["10bar_vle_plateau"]["structure"], "CS2")
        self.assertEqual(vle["15bar_vle_plateau"]["structure"], "TS1")
        self.assertAlmostEqual(vle["15bar_vle_plateau"]["T_K"], 283.46, delta=0.10)
        self.assertEqual(vle["20bar_vle_plateau"]["structure"], "CS1")

        # Verify VLE pinch fugacity equality at 10 bar, 273.15 K and 15 bar, 283.00 K
        for P_bar, T in ((10.0, 273.15), (15.0, 283.00)):
            _, vp = compute_fluid_curve_vle(T, P_bar * 1e5, self.model.guests, use_eos=True)
            self.assertIsNotNone(vp)
            assert vp is not None
            fv, _, _ = eos.pr_eos_mixture(T, P_bar * 1e5, [1.0 - vp.y2_vapor, vp.y2_vapor], self.model.guests)
            fl, _, _ = eos.pr_eos_mixture(T, P_bar * 1e5, [1.0 - vp.y2_liquid, vp.y2_liquid], self.model.guests)
            self.assertLess(abs(float(fv[0] - fl[0])) / max(float(fv[0]), 1.0), 0.02)
            self.assertLess(abs(float(fv[1] - fl[1])) / max(float(fv[1]), 1.0), 0.02)

    def test_C5_water_ratio_ts1_conversion(self) -> None:
        wr = self.summary["water_ratio_transition"]
        self.assertAlmostEqual(wr["max_ts1_water_fraction"], 1.0, delta=1e-6)
        self.assertAlmostEqual(wr["r_enter_pure_ts1"], 0.1163, delta=0.002)
        phases = [row["phases"] for row in wr["phase_sequence_vs_r"]]
        self.assertEqual(phases, ["W+CS1+CS2", "CS1+CS2", "CS1+TS1+CS2", "TS1+CS2", "TS1"])

    def test_C6_hs1_and_partner_comparison(self) -> None:
        self.assertGreater(self.summary["hs1_min_margin_kj"], 0.13)
        pc = self.summary["partner_comparison"]
        self.assertLess(pc["CHF3"]["quintuple_P_bar"], pc["C2H6"]["quintuple_P_bar"])
        self.assertLess(pc["C2H6"]["quintuple_P_bar"], pc["N2O"]["quintuple_P_bar"])
        self.assertLess(pc["N2O"]["quintuple_P_bar"], pc["CO2"]["quintuple_P_bar"])
        self.assertEqual(pc["CO2"]["gaff_exp1pct_200bar_width_pct"], 0.0)
        self.assertAlmostEqual(pc["CHF3"]["mc_p_pos"], 1.0, delta=1e-6)
        self.assertIsNotNone(pc["CHF3"]["ts1_vle_plateau"])
        self.assertIsNone(pc["CO2"]["ts1_vle_plateau"])

        for P_bar, T in ((50.0, 273.15), (50.0, 282.00), (50.0, 283.00), (10.0, 273.15), (15.0, 283.00)):
            sl = extract_three_struct_slice(T, P_bar * 1e5, self.model, use_eos=True, n_theta=200, n_s=6)
            self.assertEqual(sl.multi_segment_rays, 0)

    def test_code_vs_latex_sync(self) -> None:
        for rel in (
            "paper/M2026N.tex",
            "paper/M2026N-ja.tex",
            "paper/M2026N-ja.md",
            "paper/M2026N.pdf",
            "paper/M2026N-ja.pdf",
        ):
            fp = ROOT / rel
            self.assertTrue(fp.exists(), f"Missing manuscript file: {fp}")
            self.assertGreater(fp.stat().st_size, 100_000 if rel.endswith(".pdf") else 5_000)

        loc = self.summary["triple_point_locus"]
        a50 = self.summary["atlas_50bar"]
        q1, q2 = a50["quads"]
        pc = self.summary["partner_comparison"]
        expected_tokens = (
            f"{loc['quintuple_P_bar']:.2f}",
            f"{loc['quintuple_T_K']:.2f}",
            f"{loc['triple_arch_apex_P_bar']:.2f}",
            f"{loc['triple_arch_apex_T_K']:.2f}",
            f"{loc['pure_ch3cf3_ts1_P_273K_bar']:.2f}",
            f"{loc['pure_ch3cf3_ts1_P_ridge_bar']:.2f}",
            f"{a50['T_4ph_water_hi_K']:.2f}",
            f"{a50['T_4ph_water_lo_K']:.2f}",
            f"{q1['y2_gas']:.3f}",
            f"{q1['T_K']:.2f}",
            f"{q2['y2_gas']:.3f}",
            f"{q2['T_K']:.2f}",
            f"{self.summary['vle_regimes']['15bar_vle_plateau']['T_K']:.2f}",
            f"{self.summary['water_ratio_transition']['r_enter_pure_ts1']:.4f}",
            f"{self.summary['hs1_min_margin_kj']:.4f}",
            f"{pc['CO2']['quintuple_P_bar']:.2f}",
            f"{pc['C2H6']['quintuple_P_bar']:.2f}",
            f"{pc['N2O']['quintuple_P_bar']:.2f}",
        )
        for rel in ("paper/M2026N.tex", "paper/M2026N-ja.tex"):
            tex = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("vitroid/ts1", tex)
            for tok in expected_tokens:
                self.assertIn(tok, tex, f"Invariant token '{tok}' missing in {rel}")


if __name__ == "__main__":
    unittest.main()
