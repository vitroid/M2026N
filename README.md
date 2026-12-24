# M2026N: Three-Structure Coexistence and Gas-Liquefaction Effects in Binary $\mathrm{CO_2} + \mathrm{CH_3CF_3}$ Clathrate Hydrates

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965/)](https://archive.softwareheritage.org/swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965;origin=https://github.com/vitroid/M2026N;visit=swh:1:snp:825404a0d437a509e213a176ca9feacf8e40ab4e)
*Upstream data & library archives:*
[![M2026D SWH](https://archive.softwareheritage.org/badge/swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f/)](https://archive.softwareheritage.org/swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f)
[![vdwp SWH](https://archive.softwareheritage.org/badge/swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436/)](https://archive.softwareheritage.org/swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436)

> M2026/M2026B-style grand-potential 2D/3D phase diagrams for the three-structure (`CS-I / TS-I / CS-II`) binary $\mathrm{CO_2} + \mathrm{CH_3CF_3}$ (HFC-143a) clathrate hydrate system from `M2026D`, incorporating Peng–Robinson EOS and narrow-lens convex-hull binary VLE gas liquefaction effects.

- **Authors**: Masakazu Matsumoto (2026)
- **Artifact Status**: Native-First Agent-Native Research Artifact `v1.0.0` (ISO/IEC 18670 SWHID: `swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965`)
- **Machine-Readable Index (for AI / Search Agents)**: [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`claims.yaml`](claims.yaml)

## At a Glance

- **Research Question**: How do non-stoichiometric 2D/3D stability domains, three-hydrate coexistence (`CS-I + TS-I + CS-II`), water-ratio (`r`)-driven structural conversion, and gas liquefaction (PR-EOS + binary VLE) shape the phase behavior of the flagship `TS-I`-forming mixture $\mathrm{CO_2} + \mathrm{CH_3CF_3}$ from `M2026D`?
- **Core Findings**:
  - **Gas liquefaction flips the ridge topology (`C2`)**: At $P \ge 40\,\mathrm{bar}$, ideal-gas mixtures yield a monotonic `CS-I -> TS-I` ridge, whereas PR-EOS + VLE restores `CS-II` and creates a eutectic-valley `CS-I -> TS-I -> CS-II` ridge (`100 bar`: $Q_1$ at $y_2 = 0.320, T = 280.86\,\mathrm{K}$; $Q_2$ at $y_2 = 0.408, T = 281.06\,\mathrm{K}$).
  - **Interior 3-hydrate prism & 5-phase quintuple point (`C3`)**: Below $T_{\mathrm{4ph}} = 277.37\,\mathrm{K}$ at `100 bar`, an interior `CS-I + TS-I + CS-II` triple point and tie-triangle appear. The `W + CS-I + TS-I + CS-II` and `CS-I + TS-I + CS-II + F` boundaries intersect at a 5-phase quintuple point ($P \approx 25.99\,\mathrm{bar}, T \approx 279.39\,\mathrm{K}$).
  - **VLE crease sweeps all three crystal structures (`C4`)**: At `20 bar`, `TS-I` is submerged beneath a wide 4-phase VLE plateau ($T = 282.10\,\mathrm{K}, y_2 \in [0.323, 0.607]$), while the 3-phase `H + V + L` crease sweeps continuously through `CS-I -> TS-I (270 K) -> CS-II`. At `40 bar`, a `CO2`-side VLE plateau (`281.88 K`) coexists with the `TS-I` eutectic valley (`280.14–280.20 K`).
  - **Water-ratio (`r`)-driven conversion to pure `TS-I` (`C5`)**: At `100 bar, 273.15 K, z_2 = 0.42`, lowering water content drives `W+CS-I+CS-II -> CS-I+CS-II -> CS-I+TS-I+CS-II -> TS-I+CS-II -> TS-I` (100% single-phase `TS-I` at $r \ge 0.1253$).
  - **Re-entrant ice-region closure & `HS-I` metastability (`C6`)**: High pressure closes the 3-hydrate triple-point window inside ice Ih (`T_w_lo = 243.94 K` at `100 bar`, `255.06 K` at `200 bar`), forming a closed arch peaking on `T_ice` at `P ≈ 338.16 bar, T ≈ 270.67 K`; `HS-I` remains metastable by $\ge +0.1510\,\mathrm{kJ/mol}$ across `15–350 bar`.
- **Explicit Non-Claims / Scope Limits**: See `claims.yaml` (`NC1`–`NC5`): no experimental PXRD confirmation yet, rigid TIP4P/Ice lattices with constant $V_m^S$, PR-EOS baseline $k_{ij} = 0$, pure water/ice ($a_w = 1$), and equilibrium fluid composition $y_2$ rather than closed-cell feed.

## Figures

| Figure | Description |
| :--- | :--- |
| [`figures/fig1_pressure_and_liquefaction.png`](figures/fig1_pressure_and_liquefaction.png) | 8-panel `(a)`–`(h)` PR-EOS + VLE vs. ideal-gas $T_{\mathrm{diss}}(y_2)$ (`20–350 bar`) and shaded, non-piercing 4-regime $P$–$T$ topology map (`10–450 bar`) with quintuple point & closed arch |
| [`figures/fig2_atlas_100bar_2d.png`](figures/fig2_atlas_100bar_2d.png) | M2026-style 2D overview at `100 bar`: eutectic ridge, $(f_1, f_2)$ & $(r_1, r_2)$ slices at `273.15 K`, and stacked zoom panels `(d1)` (`TS-I`) and `(d2)` (`CS-I` tip) comparing `279.50 K` vs. `280.95 K` |
| [`figures/fig3_atlas_100bar_3d.png`](figures/fig3_atlas_100bar_3d.png) | Dual 3D views in $(z_2, r, T)$ and $(r_1, r_2, T)$ at `100 bar`, showing the `CS-I+TS-I+CS-II` prism, $T_{\mathrm{ice}}$ contour, and low-$T$ pure-`CH3CF3` `TS-I` wing |
| [`figures/fig4_vle_regimes_20bar_40bar.png`](figures/fig4_vle_regimes_20bar_40bar.png) | Gas-liquefaction showcase: `20 bar` submerged `TS-I` + VLE crease sweeping all three phases, and `40 bar` simultaneous `CO2`-side VLE + `TS-I` valley |
| [`figures/fig5_water_ratio_ts1_transition.png`](figures/fig5_water_ratio_ts1_transition.png) | Stacked `(z2, T)` fluid-rich `(a1)` and water-rich `(a2)` maps, isothermal $(z_2, r)$ slice `(b)`, and discrete stacked vertical bar chart `(c)` showing $r$-driven conversion into pure `TS-I` |

## Artifact Map (For Humans & AI Agents)

| File | Role | Authority |
| :--- | :--- | :--- |
| [`tests/test_claims.py`](tests/test_claims.py), [`ts1_phase.py`](ts1_phase.py), [`generate_figures.py`](generate_figures.py), [`data/`](data/), [`results/`](results/) | Executable solver, archived data, and quantitative claim verification | 1 (Primary source of truth) |
| [`claims.yaml`](claims.yaml) | Machine-readable assumptions, model provenance, claims (`C1`–`C6`), and `non_claims` (`NC1`–`NC5`) | 2 |
| [`EXPLORATION.md`](EXPLORATION.md) | Dead ends, numerical pitfalls, parameter boundaries, and review audit log | 3 |
| [`paper/M2026N.tex`](paper/M2026N.tex), [`paper/M2026N.pdf`](paper/M2026N.pdf), [`paper/M2026N-ja.tex`](paper/M2026N-ja.tex), [`paper/M2026N-ja.pdf`](paper/M2026N-ja.pdf), `README.md` & `figures/` | Synchronized English/Japanese manuscripts, human-readable summary, and publication figures | 4 |
| [`llms.txt`](llms.txt) / [`AGENTS.md`](AGENTS.md) | Compact AI & search-agent entry points and crawl guardrails | Index |
| [`CITATION.cff`](CITATION.cff) / [`codemeta.json`](codemeta.json) | Scholarly citation metadata (CFF 1.2.0, CodeMeta 3.0) | Metadata |

## Quick Verification & Reproduction

Requires `uv`, Python `>= 3.11`, and the sibling `../vdwp` repository.

```bash
uv sync

# Verify all quantitative claims, M2026D reproduction, and metadata sync
uv run python -m unittest discover -s tests -v

# Regenerate results/ch3cf3_co2_summary.json and all 5 figures (PNG + PDF)
uv run python generate_figures.py

# Compile both English and Japanese manuscripts (PDF)
make pdf-all
```

## Open Peer Review & Forking

Human and AI reviewers are invited to submit structured verification reports, counterexamples, or critiques via [GitHub Issues (Peer Review Template)](.github/ISSUE_TEMPLATE/peer-review.yml). For concrete extension ideas, see [`AGENTS.md`](AGENTS.md).

## Citation

See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json). Permanent Software Heritage archives: `M2026N v1.0` (`swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965`), upstream `M2026D` (`swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f`), and `vdwp` tag `M2026D` (`swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436`).

## License

Dual-licensed: **MIT** for code, data, results, tests, and structured metadata; **CC-BY-4.0** for manuscripts, figures, and prose documentation. See [`LICENSE`](LICENSE).
