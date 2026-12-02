# Data Availability, Code Availability & Statements Package

**Release repository:** `https://github.com/swiftiejerry/babyai-ledger-vs-hidden`
**Policy basis:** FAIR and DataCite Core Standards

---

## 1. Statements

### Data Availability

> The derived datasets underlying all figures and summary tables in this study — including episode
> outcomes across all 21,000 formal evaluations (`all_21k_episodes.csv`), opportunity-level state
> diagnostics (`opportunity_diagnostics_3k.csv`), first-door colour and permutation summaries
> (`mission_120_summary.csv`), frozen case-study slices, pre-registered stopping logs for incomplete
> controllers (`C2` and `C0`), and independent recalculation receipts — are included in this release
> repository (`https://github.com/swiftiejerry/babyai-ledger-vs-hidden`) and archived on Zenodo
> under CC BY 4.0. All quantitative summary tables and figure specifications are also provided in
> `figures/`. The benchmark environments (`MiniGrid` 3.1.0 and `Gymnasium` 1.4.0) are publicly
> available third-party software packages and were instantiated deterministically from recorded seeds
> without external data collection. See `data/DATA_DEPOSITION_MANIFEST.md` for details on the
> 5.73 GB per-step raw trace archive.

### Code Availability

> The custom controller architecture (`semantic_bound`), two-stage training pipeline, seven-arm
> counterfactual intervention harness, independent read-only recalculation script
> (`scripts/verify_contrasts.py`), and scripts reproducing `Figs. 1–7`, `Fig. S1`, `Table 1`, and
> `Tables S1–S3` are publicly available at
> `https://github.com/swiftiejerry/babyai-ledger-vs-hidden` (and archived via Zenodo) under the MIT
> License. Frozen package versions (`PyTorch 2.5.1+cu121`, `Gymnasium 1.4.0`, `MiniGrid 3.1.0`,
> `R 4.5.3`) and offline verification tests are documented in `requirements.txt` and
> `ENVIRONMENT.md`.

### Statements and Declarations

> **Funding** The author received no external funding for the preparation of this work.
>
> **Competing Interests** The author declares no competing financial or non-financial interests.
>
> **Author Contributions** Dian-Dian Zuo (ORCID: 0009-0008-7240-5791) conceived the study,
> implemented the experimental protocol and verification harness, performed the formal analysis, and
> prepared the manuscript and release artifacts.
>
> **Ethics Approval and Consent to Participate** Not applicable. This study uses deterministic
> simulated gridworld environments (`BabyAI`/`MiniGrid`) and does not involve human participants,
> personal data, or animal experiments.
>
> **Consent for Publication** Not applicable.
>
> **Data and Code Availability** See the two statements above.

---

## 2. Artifact inventory and routing

| Artifact family | Scope | Size | Route |
|---|---|---|---|
| Raw opportunity and episode receipts (C1/C3/C4 formal; C2 partial; C0 attempt) | 3,428 formal opportunity JSONs + 80 smoke/dev files | 5.73 GB | Archive tier (raw traces), indexed by `data/RAW_TRACE_MANIFEST.csv` |
| Derived analysis tables and case slices | 21,000 episode rows; 3,000 diagnostics; 498 permutation rows; 2 case JSONs | ~8 MB | This repository (`data/derived/`) |
| Verification and stopping receipts | `RUN_METADATA`, `FINAL_RECEIPT`, `RECALCULATED_SUMMARY`, blind scans, `C2/stop_completion.json` | ~8 MB | This repository (`data/receipts/`) |
| Reused environment stack | MiniGrid 3.1.0, Gymnasium 1.4.0, PyTorch 2.5.1+cu121 | PyPI packages | Pinned in `requirements.txt` |
| Custom code and weights | Policy, training, runner, recalculator, plotting | ~0.5 MB code + 7.2 MB weights | This repository (`src/babyai_ledger/`, `scripts/`, `data/weights/`) |

---

## 3. FAIR summary

- **Findable:** descriptive filenames, `DATA_DICTIONARY.md`, `PROVENANCE.md`, `CITATION.cff`, and Zenodo archival metadata.
- **Accessible:** processed CSVs, receipts, checkpoints, and source code in public repository; no "available upon request" phrasing.
- **Interoperable:** UTF-8 CSV/JSON, pinned PyTorch/Gymnasium/MiniGrid/R versions, documented units.
- **Reusable:** separate code (MIT) and data (CC BY 4.0) licences; incomplete runs (C0, C2) retained explicitly without zero-filling.
