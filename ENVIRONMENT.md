# Environment and reproduction notes

## 1. Runtime actually recorded for the formal runs

Taken verbatim from `data/receipts/C*/RUN_METADATA.json`:

| Item | Recorded value |
|---|---|
| Interpreter | Python 3.10.19 |
| PyTorch | `2.5.1+cu121` |
| Gymnasium | `1.4.0` |
| MiniGrid | `3.1.0` |
| Device | CUDA |
| `BABYAI_DONE_ACTIONS_set` | `false` |
| `cudnn.deterministic` | `false` |
| `cudnn.benchmark` | `false` |

Package versions are recorded in `data/receipts/` as provenance metadata.

## 2. Reproducing the analysis (no GPU required)

The published contrasts and protocol contracts can be verified offline with Python:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m compileall -q src scripts tests
python -m pytest -v
```

Without the 5.7 GB external raw opportunity archive (`V4_RESULTS_ROOT` unset), the two raw-archive
tests in `tests/test_contrast_recalculation.py` skip cleanly while the offline contract and
controller suite passes. After unpacking the raw archive, run:

```powershell
python scripts/verify_contrasts.py --formal --results-root <path-to-raw-results>
```

`scripts/verify_contrasts.py` imports **none** of the replication implementation and recomputes
gates and paired contrasts directly from the raw opportunity groups.

## 3. Reproducing training or new rollouts (GPU required)

Training and rollout code is included under `src/babyai_ledger/carrier/` and
`src/babyai_ledger/replication/`, though re-running training is not required to verify the paper:

- Use a CUDA-capable PyTorch 2.5.x build.
- Two-stage training takes roughly 290 s per controller on desktop CUDA hardware.
- Formal rollout of one controller writes one JSON per paired opportunity under the external
  raw results directory; see `data/DATA_DEPOSITION_MANIFEST.md`.

## 4. Figures and tables

- **Python:** `scripts/build_fig1.py` and `scripts/build_tables.py`.
- **R:** `figures/plot_fig2.R` … `plot_fig7.R`, `plot_figs1.R` use base `grid` for layout,
  `jsonlite` for frozen JSON inputs, and `ragg` for PNG output (`cairo` provides `cairo_pdf`).
- **R 4.5.3** was used to generate the figure files. Run from the repository root, e.g.:
  `Rscript figures/plot_fig5.R`.
- Both high-resolution raster (`.png`) and vector (`.pdf`) figures are checked into `figures/`,
  alongside `.tex` and `.xlsx` tables in `figures/tables/`.

## 5. Determinism

- Evaluation seed blocks are disjoint per controller (C1 640000–659999, C2 660000–679999,
  C3 680000–699999, C4 720000–739999).
- The environment is instantiated from recorded seeds; no external data collection is involved.
- CuDNN determinism flags were left at their defaults and recorded as such. The reported contrasts
  are paired within opportunity, so they do not depend on bitwise determinism across processes.

## 6. Known notes

- `data/receipts/**` preserves raw provenance fields recorded at execution time.
- `scripts/build_tables.py` requires `openpyxl` when regenerating the `.xlsx` workbooks in
  `figures/tables/`.
