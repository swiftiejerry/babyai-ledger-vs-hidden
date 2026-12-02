# Controller weights

Five independently trained controllers. All are 365,944-parameter `semantic_bound` policies with the
same architecture (navigation GRU 128-d, task GRU 64-d).

| Path | Controller | Training seed | Role |
|---|---|---:|---|
| `controllers/seed_270001/controller.pt` | C1 | 270001 | Valid formal run, 1,000 paired opportunities |
| `controllers/seed_270011/controller.pt` | C2 | 270011 | Stopped at 428/1,000 (budget estimate) |
| `controllers/seed_270021/controller.pt` | C3 | 270021 | Valid formal run, 1,000 paired opportunities |
| `controllers/seed_270031/controller.pt` | C4 | 270031 | Valid formal run, 1,000 paired opportunities |
| `c0_baseline_seed_260716/controller.pt` | C0 | 260716 | Independently trained baseline, 0 eligible opportunities |

The C0 weight is the frozen V5 `semantic_bound` checkpoint. Its provenance is confirmed by exact
agreement with the C0 receipt on `protocol_sha256`, `initial_state_sha256`, `parameter_count` and
`training_seconds`; `c0_baseline_seed_260716/summary.json` is copied alongside it.

All five are ~1.4 MB each (7.1 MB total) and are versioned in Git rather than pushed to the archive
tier. `CHECKSUMS.sha256` records their hashes.
