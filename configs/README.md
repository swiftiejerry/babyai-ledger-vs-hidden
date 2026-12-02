# Frozen contracts

These are the pre-registered experimental contract documents and execution specifications:

| File | Role |
|---|---|
| `protocol_spec.json` | Admitted candidate architecture and protocol specification |
| `decision_rules.json` | Frozen primary decision rules and contrast categories |
| `decision_supplement.json` | Protocol supplement (controller bindings, arm order, seed policy) |
| `execution_lock.json` | Execution lock, including the seven arm masks and formal gates |
| `seed_ledger.json` | Pre-audited seed ledger |
| `seed_ledger_addendum.json` | Seed-ledger addendum |
| `ablation_fixtures/` | Upstream factorial ablation contracts referenced by protocol unit tests |

All paths in `src/babyai_ledger/replication/state_core.py` resolve canonically from `configs/`.
`CHECKSUMS.sha256` covers every file in this directory.
