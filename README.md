# Ledger repair, not hidden-state restoration, drives recovery after a forced task-state mis-write

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24745588.svg)](https://doi.org/10.5281/zenodo.24745588)

Code, derived data, receipts and figure sources for a controlled **state-component replication** on
BabyAI `ThreeStageOpenDoors`.

> **Scope in one sentence.** In a fixed gridworld carrier where a forced `Toggle` mis-writes an
> agent's explicit task-progress ledger, repairing that ledger recovers most of the lost task
> success, while restoring the same recurrent controller's task hidden state does not.

This repository is a **contract-level component study**, not a general agent-memory method. It does
not claim the first ledger repair, the first rollback system, the first joint recovery method, or
general agent-memory recovery. See [Boundary of the claim](#boundary-of-the-claim).

---

## 1. What was manipulated

Each of three independently trained controllers (C1, C3, C4) was evaluated on 1,000 paired
opportunities. At an eligible prefix step where the policy does **not** propose `Toggle`, the
evaluation harness force-injects `Toggle=5` on a door that is not the current target (a distractor
door); this advances the explicit ledger `(stage, writes)` from `(1,1)` to `(2,2)`, writing a
**false task-progress record**. Every opportunity is then replayed under seven arms that cross two
binary interventions:

| Arm | Fault injected | Forced Toggle | Restore ledger | Restore task hidden | Task hidden zeroed after write / step |
|---|---|---|---|---|---|
| `00` | yes | yes | no | no | yes / yes |
| `10` | yes | yes | **yes** | no | yes / yes |
| `01` | yes | yes | no | **yes** | yes / no |
| `11` | yes | yes | **yes** | **yes** | yes / no |
| `R`  | no  | yes | no | no | no / no |
| `N`  | no  | no  | no | no | no / no |
| `Nz` | no  | no  | no | no | no / **yes (zeroed, not restored)** |

The three pre-registered paired contrasts are therefore:

- **L (ledger repair):** arm `11` vs `01` — repair the ledger while task-hidden restoration is held on.
- **H (hidden restore):** arm `11` vs `10` — add task-hidden restoration on top of ledger repair.
- **S (hidden reset without fault):** arm `Nz` vs `N` — zero the task hidden state when no fault was
  injected.

`R` is the no-fault reference with the forced action still applied. The `11 = R` identity is checked
per opportunity: **0 mismatches in all three controllers**.

## 2. Result first

Exact paired differences with frozen paired Clopper–Pearson difference bounds (one-sided Bonferroni
tail α = 0.05/26 across the 26-bound family); `n = 1,000` paired opportunities per controller.
Positive `L` means ledger repair helps; positive `H` means restoring the hidden state adds benefit on
top of ledger repair; positive `S` means hidden resetting helps even without a fault.

| Controller | L (ledger repair) | H (hidden restore) | S (reset, no fault) | 11=R mismatches | Δ_joint | Gate status |
|---|---:|---:|---:|---:|---:|---|
| C1 | **+0.869** [+0.829, +0.898] | −0.013 [−0.027, +0.001] | +0.007 [−0.005, +0.019] | 0 | 0.902 | VALID_RUN |
| C3 | **+0.766** [+0.716, +0.807] | **−0.048** [−0.071, −0.024] | +0.006 [−0.005, +0.017] | 0 | 0.718 | VALID_RUN |
| C4 | **+0.830** [+0.786, +0.864] | −0.003 [−0.025, +0.019] | **+0.039** [+0.017, +0.060] | 0 | 0.829 | VALID_RUN |

Reading:

- **Ledger repair is the effective intervention** in all three controllers (+0.77 to +0.87 absolute
  success).
- **Task-hidden restoration adds nothing** and is slightly harmful in C3; the effect is not
  replicated as a benefit.
- **Reset without a fault is null in C1 and C3 and mildly positive in C4** (+0.039, interval
  excludes zero). It is reported per controller as a no-fault diagnostic; it is not used to
  attribute or explain the ledger contrast.
- `L` is *replicated*, `H` is *not replicated as a benefit*. These labels are the frozen analysis
  categories, not post-hoc interpretations.

The two incomplete controllers are retained and are **not zero**: C2 stopped at 428/1,000 paired
opportunities under a pre-registered budget rule, and C0 produced 0 eligible opportunities under
single-process throughput limits (its scientific effect is `UNKNOWN`).

### Preview

| Figure 1 | Figure 2 |
|---|---|
| ![Fig 1](figures/Fig1.png) | ![Fig 2](figures/Fig2.png) |

Full-resolution figures (`.pdf`, `.png`) and Tables 1, S1–S3 are in [`figures/`](figures/).

## 3. Repository map

```
babyai-ledger-vs-hidden/
├─ configs/          Frozen contracts: protocol specification, decision rules & supplement,
│                    execution lock (incl. arm masks), seed ledgers, and ablation fixtures
├─ src/babyai_ledger/
│  ├─ carrier/       BabyAI ThreeStageOpenDoors carrier data, contracts, and training
│  ├─ memory/        Semantic subgoal memory policy, auxiliary training, and base modules
│  ├─ options/       Discrete-option baselines and contracts
│  ├─ ablation/      Factorial ablation runner, rollback confirmation, and stats
│  └─ replication/   Seven-arm replication runner, state core, recalculation, and aggregation
├─ scripts/          build_fig1.py, extract_metrics.py, build_tables.py, verify_contrasts.py
├─ results/          Frozen summary recalculations (ablation_recalculation.json, formal_recalc_summary.json)
├─ data/
│  ├─ derived/       all_21k_episodes.csv, opportunity_diagnostics_3k.csv,
│  │                 mission_120_summary.csv, two case-study slices, and figure staging inputs
│  ├─ receipts/      Per-controller RUN_METADATA, FINAL_RECEIPT, RECALCULATED_SUMMARY,
│  │                 blind scans, and C2 stop completion record
│  ├─ weights/       Five controller checkpoints (C0–C4)
│  └─ DATA_DEPOSITION_MANIFEST.md   Volume audit and archive plan for the 5.7 GB raw traces
├─ figures/          Final Figs 1–7, Fig. S1, Tables 1 and S1–S3 (PDF/PNG/XLSX/TEX)
├─ docs/             Data dictionary, provenance map, and data/code availability statements
├─ tests/            Controller, contract, and replication protocol unit tests
└─ CHECKSUMS.sha256  File-level SHA-256 of this release
```

## 4. Verify without re-running the experiment

The **derived tables and receipts are sufficient** to reproduce every number in the paper. The
5.7 GB of per-step raw opportunity JSON is not stored in Git; see
[`data/DATA_DEPOSITION_MANIFEST.md`](data/DATA_DEPOSITION_MANIFEST.md).

```powershell
# 1. Run all unit and protocol contract tests
python -m pytest -v

# 2. Recalculate contrasts directly from the raw opportunity archive (after restoring it locally)
python scripts/verify_contrasts.py --formal --results-root <path-to-raw-results>

# 3. Rebuild the derived CSVs from the raw archive
python scripts/extract_metrics.py

# 4. Rebuild Tables 1 and S1-S3
python scripts/build_tables.py
```

`--results-root` defaults to the local archive directory where the raw traces are unpacked; without
the 5.7 GB raw archive, the two raw-trace recalculation tests in
`tests/test_contrast_recalculation.py` skip cleanly (`V4_RESULTS_ROOT` unset), while all 60 offline
contract and controller tests pass. No local filesystem path is hard-coded anywhere in
`src/babyai_ledger/` or `scripts/`.

The published contrasts were independently recalculated with a standalone verification script that
imports **none** of the replication implementation (`scripts/verify_contrasts.py`), reproducing the
`11 = R` identity with zero mismatches and all three classification outcomes.

## 5. Boundary of the claim

Safe to say:

> In a fixed BabyAI carrier with a controlled forced-Toggle mis-write, repairing the explicit
> progress ledger recovers most of the lost success across three independently trained controllers,
> whereas restoring the same controller's task hidden state does not add benefit.

Not supported by this study:

- first or general "agent memory recovery";
- natural-error recovery (the fault is forced and deterministic);
- cross-environment or cross-carrier generalisation (one carrier, one task family);
- claims about hidden-state mechanisms in LLM agents (the policy is a small GRU controller);
- treating C2 or C0 as zero or as failures.

Table S3 (`figures/tables/TableS3_related_work_comparison.tex` / `.xlsx`) summarizes the contract-level
differences against related work on explicit task-state repair and agent-memory rollback.

## 6. Licensing and citation

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Data and derived tables:** CC BY 4.0 — see [`DATA_LICENSE.txt`](DATA_LICENSE.txt).
- **Environment versions:** PyTorch 2.5.1+cu121, Gymnasium 1.4.0, MiniGrid 3.1.0, Python 3.10,
  R 4.5.3 for figure scripts. See [`ENVIRONMENT.md`](ENVIRONMENT.md).

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) and
[`.zenodo.json`](.zenodo.json).

```bibtex
@software{zuo2026babyailedger,
  author       = {Zuo, Dian-Dian},
  title        = {{Disentangling Explicit Progress Ledgers from Recurrent Hidden-State Restoration under Controlled Faults: A Counterfactual Diagnostic in Sequential Decision Agents}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24745588},
  url          = {https://doi.org/10.5281/zenodo.24745588}
}
```
