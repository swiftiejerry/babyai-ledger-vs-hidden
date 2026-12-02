# Data deposition manifest and volume audit

Measured from the frozen source tree
`results/babyai_v4_state_component_replication_2026_11_12/`.
Every file below is listed with size and SHA-256 in `data/RAW_TRACE_MANIFEST.csv`
(3,573 rows). Nothing in the source tree was modified to produce this audit.

## 1. What was measured

| Component | Files | Bytes | Size |
|---|---:|---:|---:|
| Per-step opportunity JSON (C1 formal) | 1,000 | 1,600,430,117 | 1.60 GB |
| Per-step opportunity JSON (C2 formal, partial) | 428 | 707,757,968 | 0.71 GB |
| Per-step opportunity JSON (C3 formal) | 1,000 | 1,530,065,703 | 1.53 GB |
| Per-step opportunity JSON (C4 formal) | 1,000 | 1,657,003,060 | 1.66 GB |
| **Formal opportunity JSON subtotal** | **3,428** | **5,495,256,848** | **5.50 GB** |
| Opportunity JSON in smoke/development runs | 80 | 107,465,608 | 0.11 GB |
| Budget ledgers (`BUDGET_LEDGER.jsonl`, all runs) | 11 | 111,110,437 | 111 MB |
| Blind scans + no-opportunity reasons + receipts | 50 | 8,046,676 | 8 MB |
| Controller weights (`.pt` in this tree; a 5th lives in the V5 tree) | 4 | 5,905,800 | 5.9 MB |
| **Whole result tree** | **3,573** | **5,727,842,853** | **5.73 GB** |

The five controller weights shipped in `data/weights/` total 7.2 MB including the C0 baseline from
`results/semantic_subgoal_memory_v5/checkpoints/semantic_bound/`.

Exact per-file hashes are in `RAW_TRACE_MANIFEST.csv`. Tier labels in that file:
`trace`, `budget_ledger`, `weight`, `receipt`.

A useful sanity check from the frozen receipts: C1/C3/C4 each wrote 1,000 opportunity files and
7,000 episodes; C2 wrote 428 and 2,996 episodes; C0 wrote 0. The counts here match.

## 2. Deposition decision

**Git repository (this package, ~35 MB):** all code, configs, derived CSVs, receipts (except the
large budget ledgers), five controller weights, final figures and tables, tests, and documentation.

**Archive tier (Zenodo or equivalent, ~5.6 GB uncompressed):**

1. `opportunities/` for C1, C2, C3, C4 — the per-step paired traces. This is the only artifact that
   is too large for a comfortable Git repository.
2. `BUDGET_LEDGER.jsonl` for C1–C4 (about 108 MB). They are append-only throughput ledgers, useful
   for the C2 stopping analysis but not needed to recompute the published contrasts.
3. Smoke and development-regression directories are small (about 25 MB total) and may stay with the
   archive for completeness.

**Rationale.** GitHub rejects files over 100 MB and discourages repositories above 1 GB. No single
opportunity JSON is large (about 1.6 MB), but 3,428 of them plus 108 MB of ledgers make the tree
unsuitable for Git. The five `.pt` weights are only 7.2 MB in total and are therefore versioned in
Git rather than pushed to the archive; this is a deliberate deviation from the usual "ignore `*.pt`"
rule and is documented in `.gitignore`.

## 3. Recommended archive layout

Preserve the run directory names exactly. Do **not** rename any `V4_FORMAL_*` directory or any
`seed_token.json`:

```
babyai-v4-state-component-replication-raw/
├─ C0/V4_FORMAL_C0_2026_11_12/
├─ C1/V4_FORMAL_C1_2026_11_12/
├─ C2/V4_FORMAL_C2_2026_11_12/
├─ C3/V4_FORMAL_C3_2026_11_12/
├─ C4/V4_FORMAL_C4_2026_11_12/
├─ controllers/seed_270001..270031/
├─ RAW_TRACE_MANIFEST.csv
└─ SHA256SUMS.txt          # generated from the manifest
```

Two acceptable deposition shapes:

- **Single record:** one `.tar.gz` of the tree above (expected to compress well; JSON typically
  shrinks by roughly an order of magnitude, but the exact ratio must be measured on the archive
  you actually upload).
- **Split record:** volumes of at most 2 GB each, with a volume manifest listing the member paths
  and the SHA-256 of each volume. Produce the volumes and checksums with standard `tar`/`split`
  tooling, then verify every restored file against `data/RAW_TRACE_MANIFEST.csv`.

Either way, cite the archive DOI in the Data Availability statement and in
`docs/STATEMENTS_AND_DECLARATIONS.md`.

## 4. Verification after download

```powershell
# Compare every restored file against the manifest
python - <<'PY'
import csv, hashlib
from pathlib import Path
root = Path("<restored-archive-root>")
bad = 0
for row in csv.DictReader(open("data/RAW_TRACE_MANIFEST.csv", encoding="utf-8")):
    p = root / row["relative_path"]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != row["sha256"] or p.stat().st_size != int(row["bytes"]):
        bad += 1
        print("MISMATCH", row["relative_path"])
print("mismatches:", bad)
PY
```

Then recompute the paper's contrasts directly from the restored raw tree:

```powershell
python scripts/verify_contrasts.py --formal --results-root <restored-archive-root>
```

## 5. What is *not* in the archive

- Rendered videos, logs, or any interactive sessions: none were produced.
- `paper/` sources and internal review notes: out of scope for the data release.
- Any file from older research routes (`g15`, `MiniHack`, `T-Maze`, `HCSD`): deliberately excluded.
