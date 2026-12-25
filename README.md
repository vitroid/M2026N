# M2026N: Three-Structure Coexistence and Gas-Liquefaction Effects in Binary $\mathrm{CHF_3} + \mathrm{CH_3CF_3}$ Clathrate Hydrates

[![SWH v2.0](https://archive.softwareheritage.org/badge/swh:1:rel:40ee4a7946fd3866ba2f0f2494240ec3ec8652fe/)](https://archive.softwareheritage.org/swh:1:rel:40ee4a7946fd3866ba2f0f2494240ec3ec8652fe;origin=https://github.com/vitroid/M2026N;visit=swh:1:snp:e70d5893b0cc614d98535f5aff3248e952e0c4bb)
[![SWH v1.0 baseline](https://archive.softwareheritage.org/badge/swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965/)](https://archive.softwareheritage.org/swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965;origin=https://github.com/vitroid/M2026N;visit=swh:1:snp:825404a0d437a509e213a176ca9feacf8e40ab4e)
*Upstream data & library archives:*
[![M2026D SWH](https://archive.softwareheritage.org/badge/swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f/)](https://archive.softwareheritage.org/swh:1:rel:0eb2b96d641238bc0f205ffdf8aab5956cc0750f)
[![vdwp SWH](https://archive.softwareheritage.org/badge/swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436/)](https://archive.softwareheritage.org/swh:1:rel:7c0686e448188c7dcd251e6137a70cd145f37436)

> Grand-potential 2D/3D phase diagrams for the optimal low-pressure three-structure (`CS-I / TS-I / CS-II`) binary $\mathrm{CHF_3} + \mathrm{CH_3CF_3}$ (HFC-23 + HFC-143a) clathrate hydrate system, benchmarked against $\mathrm{C_2H_6}$, $\mathrm{N_2O}$, and $\mathrm{CO_2}$ pairs using high-precision 9-cage Wyckoff data from `M2026D` and narrow-lens Peng–Robinson EOS + binary VLE gas liquefaction effects.

- **Authors**: Masakazu Matsumoto (2026)
- **Artifact Status**: `v2.0` (`CHF3 + CH3CF3`) permanently archived on Software Heritage (`swh:1:rel:40ee4a7946fd3866ba2f0f2494240ec3ec8652fe`); prior `v1.0` (`CO2 + CH3CF3` baseline: `swh:1:rel:4c630d0e66a29d096b39c189d864171da875d965`)
- **Machine-Readable Index (for AI / Search Agents)**: [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`claims.yaml`](claims.yaml)

## At a Glance

- **Research Question**: Which binary mixture paired with $\mathrm{CH_3CF_3}$ enables low-pressure, robust experimental observation of simultaneous `CS-I`, `TS-I`, and `CS-II` coexistence, and how do gas liquefaction and guest-to-water ratio shape its phase transitions?
- **Core Findings**:
  - **Ultra-low-pressure 5-phase quintuple point & closed arch (`C3`, `C6`)**: In $\mathrm{CHF_3} + \mathrm{CH_3CF_3}$, the 3-hydrate tie-triangle opens at `P ≈ 5.22 bar, T ≈ 276.18 K` and closes inside ice Ih on `T_ice` at `P ≈ 164.73 bar, T ≈ 271.95 K` (less than half of `CO2`'s `409.57 bar`).
  - **Gas liquefaction sustains three-structure coexistence (`C2`)**: Above `35 bar`, ideal-gas mixtures give monotonic `CS-I -> TS-I`, whereas PR-EOS liquefaction caps `CH3CF3` fugacity and prevents `CS-II -> TS-I` conversion up to `320.79 bar` on the ridge (`223.86 bar` at `273.15 K`).
  - **Direct `TS-I` VLE plateau & 3-phase crease traversal (`C4`)**: Increasing pressure from `10 -> 15 -> 20 bar` sweeps the 4-phase `W + H + V + L` plateau sequentially across `CS-II` (`282.95 K`), **`TS-I` (`283.46 K, y2 ∈ [0.448, 0.678]`)**, and `CS-I` (`286.21 K`). At `10 bar`, the 3D VLE crease traverses `CS-I -> TS-I (273.15 K) -> CS-II`.
  - **Water-ratio (`r`)-driven conversion to pure `TS-I` (`C5`)**: At `50 bar, 273.15 K, z2 = 0.50`, lowering water content drives `L_w+CS-I+CS-II -> CS-I+CS-II -> CS-I+TS-I+CS-II -> TS-I+CS-II -> 100% TS-I` (`r >= 0.1163`).
  - **Optimal among 4 partners (`C6` + 4-pair benchmark)**: `CHF3` combines lowest `P_quint` (`5.22 bar` vs. `C2H6` `9.52`, `N2O` `17.72`, `CO2` `52.11`), direct `TS-I` VLE plateau, `GAFF + 1%` survival (`19.3%` vs. `CO2` `0.0%`), MC `p+ = 1.000`, non-flammability, and low water solubility. `HS-I` stays metastable by `>= +0.1413 kJ/mol`.
- **Explicit Non-Claims / Scope Limits**: See `claims.yaml` (`NC1`–`NC5`): no experimental PXRD confirmation yet, rigid TIP4P/Ice lattices with constant $V_m^S$, PR-EOS baseline $k_{ij} = 0$, pure water/ice ($a_w = 1$), and equilibrium fluid composition $y_2$ rather than closed-cell feed.

## Figures

| Figure | Description |
| :--- | :--- |
| [`figures/fig1_pressure_and_liquefaction.png`](figures/fig1_pressure_and_liquefaction.png) | 8-panel `(a)`–`(h)` PR-EOS + VLE vs. ideal-gas $T_{\mathrm{diss}}(y_2)$ (`5–350 bar`) and 4-regime $P$–$T$ topology map (`3–450 bar`, quintuple star `5.2 bar`, closed arch apex `165 bar`) |
| [`figures/fig2_atlas_50bar_2d.png`](figures/fig2_atlas_50bar_2d.png) | 2D overview at `50 bar`: dissociation curve, $(f_1, f_2)$ & $(r_1, r_2)$ slices at `273.15 K`, and stacked zoom panels `(d1)` (`TS-I`) & `(d2)` (`CS-II`) comparing `282.00 K` vs. `283.00 K` |
| [`figures/fig3_atlas_50bar_3d.png`](figures/fig3_atlas_50bar_3d.png) | Dual 3D views in $(z_2, r, T)$ and $(r_1, r_2, T)$ at `50 bar`, capturing the **entire closed 3-hydrate prism** (`256.88–275.00 K`) |
| [`figures/fig4_vle_regimes_10bar_15bar.png`](figures/fig4_vle_regimes_10bar_15bar.png) | Low-pressure VLE showcase: `10 bar` VLE crease traversing all three phases and `15 bar` direct **4-phase `W + TS-I + V + L` VLE plateau (`283.46 K`)** |
| [`figures/fig5_water_ratio_ts1_transition.png`](figures/fig5_water_ratio_ts1_transition.png) | Stacked `(z2, T)` fluid-rich `(a1)` and water-rich `(a2)` limits, isothermal $(z_2, r)$ slice `(b)`, and discrete stacked bar chart `(c)` showing conversion to pure `TS-I` at `50 bar` |

## Quick Verification & Reproduction

Requires `uv`, Python `>= 3.11`, and the sibling `../vdwp` repository.

```bash
uv sync

# Verify all quantitative claims, M2026D reproduction, and metadata sync
uv run python -m unittest discover -s tests -v

# Regenerate results/ch3cf3_chf3_summary.json and all 5 figures (PNG + PDF)
uv run python generate_figures.py

# Compile both English and Japanese manuscripts (PDF)
make pdf-all
```

## License

Dual-licensed: **MIT** for code, data, results, tests, and structured metadata; **CC-BY-4.0** for manuscripts, figures, and prose documentation. See [`LICENSE`](LICENSE).
