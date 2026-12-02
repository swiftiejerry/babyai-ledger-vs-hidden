# Provenance: output → source data → script

Every artifact in `figures/` and every headline number traces to a checked-in file. The chain is
one-directional: raw traces → derived CSVs → figures/tables. No figure was edited by hand after
export; the vector (`.pdf`) and raster (`.png`) exports come from the same script run.

## 1. Figures

| Output | Content | Source data | Script |
|---|---|---|---|
| `Fig1` | Controlled isolation and the seven-arm contract | `configs/execution_lock.json` (`arm_masks`), `configs/decision_rules.json` | `scripts/build_fig1.py` |
| `Fig2` | McNemar 2×2 composition and native `grid` forest plot for L/H/S | `data/derived/figure_inputs/plot_data/F2_*/plot_values.csv`; `data/receipts/C{1,3,4}/RECALCULATED_SUMMARY.json` | `figures/plot_fig2.R` |
| `Fig3` | Kaplan–Meier survival and risk table for all seven arms, 21,000 episodes | `data/derived/all_21k_episodes.csv` | `figures/plot_fig3.R` |
| `Fig4` | Terminal composition, success-episode cloud/rain, dual-success paired trajectories | `data/derived/all_21k_episodes.csv` | `figures/plot_fig4.R` |
| `Fig5` | Opportunity-timing strata, `H`-discordant anatomy, observed action sequences | `data/derived/opportunity_diagnostics_3k.csv`, `data/derived/case_study_*.json` | `figures/plot_fig5.R` |
| `Fig6` | Five-controller score heat table with budget/throughput stop lines | `data/receipts/C{1,3,4}/RECALCULATED_SUMMARY.json`; `data/receipts/C2/stop_completion.json` | `figures/plot_fig6.R` |
| `Fig7` | Natural-Toggle multi-level Sankey, three-controller heterogeneity, second-carrier admission matrix | `data/derived/figure_inputs/diagnostics/P1/NATURAL_EVENT_OBSERVABILITY.json`, `.../P3/AGENT_STATE_MAPPING_MATRIX_REVISED.csv` | `figures/plot_fig7.R` |
| `FigS1` | All 120 permutations heat map, `H`/`S` lollipop panels | `data/derived/mission_120_summary.csv`, `data/derived/opportunity_diagnostics_3k.csv` | `figures/plot_figs1.R` |

## 2. Tables

| Output | Content | Source data | Script |
|---|---|---|---|
| `Table1` | Five-controller cohort summary (C2/C0 as `NA`, never zero) | `data/receipts/C*/RUN_METADATA.json`, `RECALCULATED_SUMMARY.json`, `FINAL_RECEIPT.json` | `scripts/build_tables.py` |
| `TableS1` | Seven-arm marginal success counts and gate details | `data/receipts/C{1,3,4}/RECALCULATED_SUMMARY.json` | `scripts/build_tables.py` |
| `TableS2` | Controller architecture, hyperparameters, cohort seeds and budgets | `configs/protocol_spec.json`, `data/receipts/C*/RUN_METADATA.json` | `scripts/build_tables.py` |
| `TableS3` | Contract comparison across ten related studies | Static contract comparison definitions | `scripts/build_tables.py` |

## 3. Derived CSVs

`scripts/extract_metrics.py` scans
`<results-root>/{C1,C3,C4}/V4_FORMAL_*/opportunities/` and asserts zero deviation against the three
`RECALCULATED_SUMMARY.json` files before writing:

- 21 seven-arm marginal success counts;
- 36 McNemar `a/b/c/d` paired cells;
- 21,000 episode rows;
- 3,000 opportunity-diagnostic rows;
- 498 mission/permutation rows;
- two frozen case slices.

That assertion is the reason the derived tables can be trusted as a summary of the raw archive.

## 4. Headline claims → evidence

| Claim | Evidence file | Field |
|---|---|---|
| Ledger repair is positive in all three controllers | `data/receipts/C{1,3,4}/RECALCULATED_SUMMARY.json` | `contrasts.L.estimate`, `.interval`, `.category` |
| Hidden restoration is null or negative | same | `contrasts.H.*` |
| Hidden reset without a fault is null in C1/C3 and positive in C4 | same | `contrasts.S.*` |
| `11 = R` holds per opportunity | same | `gates.joint_reference.mismatches = 0` |
| 21,000 formal episodes | `data/derived/all_21k_episodes.csv`; `FINAL_RECEIPT.json` | row count; `episodes` |
| C2 is incomplete, not zero | `data/receipts/C2/RUN_METADATA.json`, `stop_completion.json`, `SCAN_NO_OPPORTUNITY_REASONS.json` | 428 opportunities, no final receipt |
| C0 produced no eligible opportunity | `data/receipts/C0/RUN_METADATA.json`, `BUDGET_LEDGER.jsonl` | 0 eligible, effect `UNKNOWN` |

## 5. Independent recalculation

`scripts/verify_contrasts.py` re-derives gates, contrasts, categories and branch decisions from raw
opportunity groups **without importing the replication implementation**. It reproduces the published
values and the `11 = R` identity. Keep this script independent: do not refactor shared code into it.

## 6. Integrity

`CHECKSUMS.sha256` covers every checked-in file in this release except itself.
`data/RAW_TRACE_MANIFEST.csv` covers the 5.7 GB external raw archive tier.
