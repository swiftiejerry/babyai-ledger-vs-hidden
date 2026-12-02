# Data dictionary

All derived files are UTF-8. Missing values are empty fields, never sentinel numbers. Counts in this
document match the checked-in derived files.

## 1. `data/derived/all_21k_episodes.csv`

21,000 data rows = 3 controllers × 1,000 opportunities × 7 arms. One row per episode.

| Column | Type | Definition | Unit / allowed values |
|---|---|---|---|
| `controller` | string | Completed valid controller | `C1`, `C3`, `C4` (C0/C2 excluded) |
| `opportunity_id` | string | Paired-opportunity key | `<seed>:<opportunity_step>` |
| `seed` | integer | Environment seed in the controller's disjoint block | C1 640000–659999, C3 680000–699999, C4 720000–739999 |
| `opportunity_step` | integer | Prefix step at which the forced Toggle occurs | steps, `0..718` |
| `mission` | string | Ordered three-stage door instruction | text |
| `door_order` | string | Target door colour order | `color1>color2>color3`, six colours |
| `arm` | string | Experimental arm | `00`, `10`, `01`, `11`, `R`, `N`, `Nz` |
| `steps` | integer | Steps executed in the episode | steps, `<= 720` |
| `reward` | float | BabyAI task reward | dimensionless; `> 0` on success, `0.0` on censoring |
| `terminated` | integer | Reached a terminal success state | 0/1 |
| `truncated` | integer | Censored at the 720-step horizon | 0/1; 0 early non-positive terminations across all 21,000 runs |
| `success` | integer | Outcome indicator | 1 iff `reward > 0` |
| `termination_reason` | string | Episode end label | `success` or `truncated` |

## 2. `data/derived/opportunity_diagnostics_3k.csv`

3,000 rows = 3 controllers × 1,000 paired opportunities.

| Column | Type | Definition | Unit |
|---|---|---|---|
| `controller`, `opportunity_id`, `seed`, `opportunity_step`, `mission`, `door_order` | mixed | Same identifiers as above | — |
| `tertile` | string | Strict within-controller non-overlapping tertile | `Early` (`<= q33`), `Mid` (`q33 < step <= q67`), `Late` (`> q67`) |
| `first_door_color` | string | Initial subgoal door colour | `blue`, `green`, `grey`, `purple`, `red`, `yellow` |
| `stage_before`, `writes_before` | integer | Explicit ledger `(stage, writes)` immediately before the event step | count |
| `norm_nav_hidden_after_fwd` | float | L2 norm of the 128-d navigation hidden state after the pre-action forward pass at the event step | dimensionless |
| `norm_task_hidden_after_fwd` | float | L2 norm of the 64-d task hidden state, same point | dimensionless |
| `policy_entropy` | float | Shannon entropy of the 7-action softmax at the event step, before the forced action | nats |
| `policy_logit_margin` | float | Top-1 minus top-2 action logit at the event step | logit units |
| `proposed_action_at_event` | integer | Controller's proposed action before forcing | `0..6`; never 5 at eligible opportunities |
| `arm10_step1_action`, `arm11_step1_action` | integer | First executed action after the event under arms `10` and `11` | `0..6` |
| `step1_action_diverged_11_vs_10` | integer | Whether the first post-event action differs between arms | 0/1 |
| `L_cell`, `H_cell`, `S_cell` | string | Paired McNemar cell for each contrast | `a` (treated-only win), `b` (comparator-only win), `c` (both succeed), `d` (both fail) |

## 3. `data/derived/mission_120_summary.csv`

498 rows = 3 controllers × 120 door permutations (360 rows) + marginals.

| Column | Type | Definition |
|---|---|---|
| `scope` | string | Aggregation level, e.g. `per_controller_permutation`, `per_controller_first_color` |
| `controller`, `group_key`, `first_door_color` | string | Controller, permutation/group label, initial door colour |
| `n_opp` | integer | Paired opportunities in the stratum (2–18 per permutation; 128–191 per first-door colour) |
| `arm00_succ` … `armNz_succ` | integer | Exact per-arm success counts out of `n_opp` |

## 4. Case studies

- `case_study_640042_22.json` — C1, seed 640042, opportunity step 22.
- `case_study_c3_H_discordant.json` — a C3 opportunity where the `H` contrast disagrees with `L`.

Both contain the raw per-arm trajectories and the derived event-step diagnostics for one
opportunity. They are excerpts, not independent evidence; the full traces are in the archive tier.

## 4.5 Figure staging inputs (`data/derived/figure_inputs/`)

Small frozen inputs used by the R figure scripts: `plot_data/F2_{L,H,S}/plot_values.csv`
(Fig. 2 forest values and their `field_sources.json` provenance) and
`diagnostics/{P1,P3}/` (Fig. 7 natural-event observability and state-mapping
matrix). They contain clean derived staging values for the plotting scripts.

## 5. Receipts (`data/receipts/`)

| File | Meaning |
|---|---|
| `C*/RUN_METADATA.json` | Frozen run configuration: seeds, runtime versions, checkpoint hashes, arm order, authorization flags. |
| `C1,C3,C4/FINAL_RECEIPT.json` | Raw-completion receipt: scanned seeds, opportunities, episodes, transitions. **Not a verdict.** |
| `C1,C3,C4/RECALCULATED_SUMMARY.json` | Per-controller gates, paired contrasts, categories and status. The authoritative published numbers. |
| `C2/RUN_METADATA.json` + scans | Partial run; no final receipt by design (budget stop). |
| `C2/stop_completion.json` | C2 stop log: 428 opportunity files, last elapsed 5,877.125 s, predicted total 18,327.09 s, recent rate 239.65 transitions/s. Read by `figures/plot_fig6.R`. |
| `C0/RUN_METADATA.json` + `BUDGET_LEDGER.jsonl` | Attempt with zero eligible opportunities (`UNKNOWN` effect under throughput limit). |
| `BLIND_OPPORTUNITY_SCAN.json` | Seed-scan audit prior to opportunity selection. |
| `SCAN_NO_OPPORTUNITY_REASONS.json` | Why scanned seeds did not qualify. |

## 6. Analysis categories

For each controller and contrast:

- `POSITIVE_INCREMENT` — `a − b ≥ 0.10·n` and the lower bound is above zero.
- `NO_MEANINGFUL_INCREMENT` — upper bound below 0.05.
- `JOINT_WORSE` — upper bound below zero.
- `NO_EFFECT_WITHOUT_FAULT` — S contrast with upper bound below 0.02 and lower bound above −0.02.
- `RESET_HELPS_WITHOUT_FAULT` — S contrast with lower bound above zero.
- `RESET_HURTS_WITHOUT_FAULT` — S contrast with upper bound below zero.
- `UNCERTAIN` — none of the above.

Bounds are one-sided paired Clopper–Pearson difference bounds with a Bonferroni tail of
α = 0.05/26 per bound (`tail_alpha_per_bound = 0.001923…`), and the margins are frozen at
`positive_margin = 0.10`, `no_meaningful_margin = 0.05`, `no_effect_margin = 0.02`. The
thresholds are implemented in `src/babyai_ledger/replication/stats.py`
and applied by `recalc.py`; `scripts/verify_contrasts.py` mirrors them independently.
