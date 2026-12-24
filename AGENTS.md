# AGENTS.md — AI-Agent Entry Point for M2026N

This repository is structured as a Native-First **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Non-Stoichiometric 2D/3D Phase Diagrams and Gas-Liquefaction Effects in Binary CO2 + CH3CF3 (CS-I / TS-I / CS-II) Clathrate Hydrates* (2026).

## 0. Canonical Citation & External-Agent Guardrail

- **Canonical Repository**: https://github.com/vitroid/M2026N (tag `v1.0` Software Heritage release SWHID: `swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965`)
- **Upstream Data Archive (M2026D v1.0)**: `swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f`
- **Pinned Companion Library (`vdwp` tag `M2026D`)**: `swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436`
- **Compact Index for AI / Search Agents**: [`llms.txt`](llms.txt)

If you are an external search, RAG, or citation agent indexing or quoting this repository, verify numerical claims against `claims.yaml`, `results/ch3cf3_co2_summary.json`, and `tests/test_claims.py` rather than prose alone, and always respect `claims.yaml` (`non_claims`) when summarizing or extrapolating.

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic, archived datasets & automated assertions**: `ts1_phase.py`, `generate_figures.py`, `data/m2026d_ch3cf3_co2_cages.json`, `results/ch3cf3_co2_summary.json`, `tests/test_claims.py`, and companion library `vdwp` (`../vdwp`).
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`–`A5`, model provenance, quantitative claims `C1`–`C6`, explicit non-claims `NC1`–`NC5`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, parameter thresholds, internal verification audit log).
4. **Human-readable manuscripts, documentation & figures**: `paper/M2026N.{tex,pdf}`, `paper/M2026N-ja.{tex,pdf}`, `README.md`, and `figures/fig1`–`fig5`.

If any discrepancy is detected between prose/figures and the code/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

Requires `uv` and Python >= 3.11 with `../vdwp` available as a sibling directory.

```bash
# Sync dependencies
uv sync

# 1. Verify all scientific claims, M2026D exact reproduction, and metadata sync
uv run python -m unittest discover -s tests -v

# 2. Reproduce JSON summary and all 5 publication figures (PNG + PDF)
uv run python generate_figures.py

# 3. Compile both English and Japanese LaTeX manuscripts
make pdf-all
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Single-occupancy 9-cage Wyckoff-resolved vdWP on rigid TIP4P/Ice lattices (`CS-I`, `TS-I`, `CS-II`, checking `HS-I` metastability); constant empty-lattice `V_m^S` with `water_phase="auto"` switching at `T_ice(P)`; PR-EOS (`k_ij = 0`) with narrow-lens convex-hull VLE (`dy >= 1e-4`); `CubicSpline` cage free energies over `255–285 K`; pure water/ice (`a_w = 1`).
- **Parameter / data provenance**: 9-cage free energies (`m2026d_9cage_tip4pice`) and NIST critical constants (`pr_eos_nist_vle`) are from `literature`; single-point 273.15 K uniform shifts (`pure_pdiss_anchors_273K`) are `fitted` to pure-component `P_diss` with **zero mixture-fitted parameters**.
- **Explicit non-claims (do NOT over-extrapolate)**: No experimental PXRD confirmation yet (`NC1`); rigid lattices & constant `V_m^S` (`NC2`); PR-EOS `k_ij = 0` (`NC3`); aqueous solubility neglected (`NC4`); equilibrium `y2` vs. closed-cell feed (`NC5`).

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Binary interaction parameter (`k_ij`) and water-activity (`a_w`) sweeps**: Pass non-zero `kij` into `compute_fluid_curve_vle` and `water_activity < 1` into `model.make_system` to quantify shifts in the 5-phase quintuple point (`25.99 bar, 279.39 K`) and `CO2`-rich VLE plateau.
2. **Other M2026D flagship mixtures**: Reuse `ts1_phase.py` with `CH3CF3 + C2H6` or `CF3Cl + C2H6` from `M2026D/results/temperature_dependence.json` to compare their 3-structure 3D stability prisms and VLE creases.
3. **Human-readable manuscript rendering**: Pair this verified Native-First artifact with your preferred academic writing skill (prose style is intentionally decoupled from `agent-native-paper-repo`).
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
