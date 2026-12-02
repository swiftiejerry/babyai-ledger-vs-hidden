"""Formal training and evaluation for explicit target-binding transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from babyai_ledger.options.train import set_determinism
from babyai_ledger.memory.base.pipeline import installed_sources
from babyai_ledger.memory.base.training import build_shared_vocab
from babyai_ledger.memory.data import load_trajectories
from babyai_ledger.memory.contracts import (
    BindingConfig,
    CHECKPOINT_POLICIES,
    CONTRACT,
    ENGINEERING_ROOT,
    EXPERT_DEMONSTRATIONS,
    OUTPUT_ROOT,
    POLICIES,
    PROTOCOL,
    RECOVERY_ROOT,
    SHARD_COUNT,
    SOURCE_ROOT,
    SOURCE_TASK,
    SOURCE_VALIDATION_SEEDS,
    TARGET_CONFIRMATION_SEEDS,
    TARGET_DEVELOPMENT_SEEDS,
    TARGET_TASK,
    TRAIN_SEEDS,
    assert_output_is_new,
    assert_seed_ledger,
    contract_dict,
    sha256,
    write_json,
)
from babyai_ledger.memory.engineering import (
    causal_binding_audit,
    controller_config,
    fairness,
    run_episode,
)
from babyai_ledger.memory.model import (
    build_model,
    load_checkpoint,
    save_checkpoint,
)
from babyai_ledger.memory.statistics import (
    source_gate_summary,
    transfer_gate_summary,
)
from babyai_ledger.memory.training import (
    train_epoch,
    train_recovery_epoch,
)
from babyai_ledger.carrier.babyai_data import load_demonstrations


CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"
TEST_SOURCE = PROJECT_ROOT / "tests" / "test_memory_controller.py"
ENGINEERING_SUMMARY = ENGINEERING_ROOT / "summary.json"
ENGINEERING_CAUSAL = ENGINEERING_ROOT / "causal_binding_audit.json"


def current_git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def source_hashes() -> dict:
    sources = {
        "contract": CONTRACT,
        "contracts": SOURCE_ROOT / "contracts.py",
        "model": SOURCE_ROOT / "model.py",
        "training": SOURCE_ROOT / "training.py",
        "statistics": SOURCE_ROOT / "statistics.py",
        "engineering": SOURCE_ROOT / "engineering.py",
        "pipeline": Path(__file__),
        "tests": TEST_SOURCE,
        "engineering_summary": ENGINEERING_SUMMARY,
        "engineering_causal_audit": ENGINEERING_CAUSAL,
        "expert_demonstrations": EXPERT_DEMONSTRATIONS,
        "recovery_round_1": RECOVERY_ROOT / "dagger" / "round_01" / "trajectories.npz",
        "recovery_round_2": RECOVERY_ROOT / "dagger" / "round_02" / "trajectories.npz",
        "recovery_data_schema": SOURCE_ROOT / "data.py",
        **installed_sources(),
    }
    return {name: sha256(path) for name, path in sources.items()}


def freeze() -> None:
    import gymnasium
    import minigrid

    assert_output_is_new(OUTPUT_ROOT)
    engineering = json.loads(ENGINEERING_SUMMARY.read_text(encoding="utf-8"))
    if (
        engineering["verdict"] != "GO_EXPLICIT_TARGET_BINDING_FORMAL_PROTOCOL"
        or not engineering["engineering_gate_pass"]
    ):
        raise RuntimeError("v5 engineering gate did not authorize formal protocol")
    if not all(engineering["gates"].values()):
        raise RuntimeError("v5 engineering subgate mismatch")
    demonstrations = load_demonstrations(EXPERT_DEMONSTRATIONS)
    if len(demonstrations) != len(TRAIN_SEEDS):
        raise RuntimeError("expert demonstration budget mismatch")
    if [item.seed for item in demonstrations] != list(TRAIN_SEEDS):
        raise RuntimeError("expert demonstration seed mismatch")
    OUTPUT_ROOT.mkdir(parents=True)
    protocol = {
        "schema": "explicit_target_binding_protocol_v5",
        "frozen_at_git_commit": current_git_commit(),
        "contract": contract_dict(),
        "source_hashes": source_hashes(),
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "minigrid": minigrid.__version__,
        },
        "engineering_verdict": engineering["verdict"],
        "paper_edit_authorized": False,
        "target_development_authorized": False,
        "target_confirmation_authorized": False,
        "formal_seed_ranges_accessed": [],
    }
    write_json(PROTOCOL, protocol)
    print(json.dumps(protocol, indent=2))


def verify_protocol() -> dict:
    if not PROTOCOL.exists():
        raise RuntimeError("v5 protocol must be frozen before formal execution")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["source_hashes"] != source_hashes():
        raise RuntimeError("frozen v5 sources changed")
    return protocol


def _state_sha256(state_dict) -> str:
    digest = hashlib.sha256()
    for name, value in state_dict.items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def recovery_trajectories() -> tuple[list, dict]:
    trajectories = []
    hashes = {}
    for round_index in (1, 2):
        path = (
            RECOVERY_ROOT
            / "dagger"
            / f"round_{round_index:02d}"
            / "trajectories.npz"
        )
        trajectories.extend(load_trajectories(path))
        hashes[f"round_{round_index:02d}"] = sha256(path)
    return trajectories, hashes


def train(policy: str) -> None:
    if policy not in CHECKPOINT_POLICIES:
        raise ValueError(f"unsupported formal checkpoint policy: {policy}")
    protocol = verify_protocol()
    out = CHECKPOINT_ROOT / policy
    assert_output_is_new(out)
    out.mkdir(parents=True)
    demonstrations = load_demonstrations(EXPERT_DEMONSTRATIONS)
    trajectories, recovery_hashes = recovery_trajectories()
    vocab = build_shared_vocab(demonstrations)
    config = BindingConfig()
    set_determinism(config.train_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(vocab.tokens), controller_config(config), config).to(device)
    initial_hash = _state_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    expert_rng = random.Random(config.train_seed)
    expert_history = []
    started = time.time()
    for epoch in range(config.expert_epochs):
        expert_history.append(
            {
                "epoch": epoch + 1,
                **train_epoch(
                    model,
                    demonstrations,
                    vocab,
                    policy,
                    optimizer,
                    config,
                    device,
                    expert_rng,
                ),
            }
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.recovery_learning_rate,
        weight_decay=config.weight_decay,
    )
    expert_rng = random.Random(config.train_seed + 1)
    recovery_rng = random.Random(config.train_seed + 2)
    anchored_history = []
    for epoch in range(config.recovery_epochs):
        expert = train_epoch(
            model,
            demonstrations,
            vocab,
            policy,
            optimizer,
            config,
            device,
            expert_rng,
        )
        recovery = train_recovery_epoch(
            model,
            trajectories,
            vocab,
            policy,
            optimizer,
            config,
            device,
            recovery_rng,
        )
        anchored_history.append(
            {"epoch": epoch + 1, "expert": expert, "recovery": recovery}
        )
    checkpoint = out / "controller.pt"
    metadata = {
        "schema": "explicit_target_binding_checkpoint_v5",
        "policy": policy,
        "config": contract_dict()["config"],
        "source_hashes": protocol["source_hashes"],
        "protocol_sha256": sha256(PROTOCOL),
        "initial_state_sha256": initial_hash,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "expert_demonstration_sha256": sha256(EXPERT_DEMONSTRATIONS),
        "expert_trajectory_count": len(demonstrations),
        "recovery_trajectory_hashes": recovery_hashes,
        "recovery_trajectory_count": len(trajectories),
        "training_seconds": time.time() - started,
    }
    save_checkpoint(checkpoint, model, vocab, metadata)
    write_json(out / "expert_history.json", expert_history)
    write_json(out / "anchored_history.json", anchored_history)
    summary = {
        **metadata,
        "expert_final": expert_history[-1],
        "anchored_final": anchored_history[-1],
        "binding_scale": float(model.binding_scale.detach().cpu()),
        "checkpoint_sha256": sha256(checkpoint),
        "paper_edit_authorized": False,
        "new_environment_seeds_accessed": False,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def checkpoint_path(policy: str) -> Path:
    return CHECKPOINT_ROOT / policy / "controller.pt"


def checkpoint_summaries(protocol: dict) -> dict:
    summaries = {}
    for policy in CHECKPOINT_POLICIES:
        checkpoint = checkpoint_path(policy)
        summary = json.loads(
            checkpoint.with_name("summary.json").read_text(encoding="utf-8")
        )
        if summary["source_hashes"] != protocol["source_hashes"]:
            raise RuntimeError(f"formal checkpoint source mismatch: {policy}")
        if summary["checkpoint_sha256"] != sha256(checkpoint):
            raise RuntimeError(f"formal checkpoint hash mismatch: {policy}")
        summaries[policy] = summary
    return summaries


def training_fairness(summaries: dict) -> dict:
    left = summaries["full_mission"]
    right = summaries["semantic_bound"]
    keys = (
        "initial_state_sha256",
        "parameter_count",
        "config",
        "source_hashes",
        "expert_demonstration_sha256",
        "expert_trajectory_count",
        "recovery_trajectory_hashes",
        "recovery_trajectory_count",
    )
    result = {f"same_{key}": left[key] == right[key] for key in keys}
    result.update(
        {
            "same_expert_labels": (
                left["expert_final"]["steps"] == right["expert_final"]["steps"]
            ),
            "same_expert_updates": (
                left["expert_final"]["optimizer_updates"]
                == right["expert_final"]["optimizer_updates"]
            ),
            "same_anchored_expert_labels": (
                left["anchored_final"]["expert"]["steps"]
                == right["anchored_final"]["expert"]["steps"]
            ),
            "same_anchored_expert_updates": (
                left["anchored_final"]["expert"]["optimizer_updates"]
                == right["anchored_final"]["expert"]["optimizer_updates"]
            ),
            "same_recovery_labels": (
                left["anchored_final"]["recovery"]["steps"]
                == right["anchored_final"]["recovery"]["steps"]
            ),
            "same_recovery_updates": (
                left["anchored_final"]["recovery"]["optimizer_updates"]
                == right["anchored_final"]["recovery"]["optimizer_updates"]
            ),
        }
    )
    result["all_pass"] = bool(all(result.values()))
    return result


def integrity_audit(protocol: dict) -> dict:
    summaries = checkpoint_summaries(protocol)
    fair = training_fairness(summaries)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bound_model, bound_vocab, _metadata = load_checkpoint(
        checkpoint_path("semantic_bound"), device
    )
    demonstrations = load_demonstrations(EXPERT_DEMONSTRATIONS)
    causal = causal_binding_audit(
        bound_model, bound_vocab, demonstrations, device
    )
    gates = {
        "fairness": fair["all_pass"],
        "positive_binding_scale": summaries["semantic_bound"]["binding_scale"] > 0,
        "causal_margin_rate": causal["margin_ge_2_rate"] >= 0.95,
        "causal_mean_margin": causal["mean_margin"] >= 4.0,
        "causal_state_count": causal["states"] >= 1_000,
    }
    return {
        "schema": "explicit_target_binding_integrity_audit_v5",
        "checkpoint_summaries": summaries,
        "fairness": fair,
        "causal_binding": causal,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
    }


def phase_seeds(phase: str) -> tuple[int, ...]:
    if phase == "source":
        return SOURCE_VALIDATION_SEEDS
    if phase == "development":
        return TARGET_DEVELOPMENT_SEEDS
    if phase == "confirmation":
        return TARGET_CONFIRMATION_SEEDS
    raise ValueError(f"unsupported phase: {phase}")


def phase_task(phase: str) -> str:
    return SOURCE_TASK if phase == "source" else TARGET_TASK


def phase_root(phase: str) -> Path:
    return OUTPUT_ROOT / f"{phase}_evaluation"


def authorization_summary(phase: str) -> dict | None:
    if phase == "source":
        return None
    if phase == "development":
        path = phase_root("source") / "merged" / "summary.json"
        required = "GO_EXPLICIT_BINDING_TARGET_DEVELOPMENT"
    elif phase == "confirmation":
        path = phase_root("development") / "merged" / "summary.json"
        required = "GO_EXPLICIT_BINDING_CONFIRMATION"
    else:
        raise ValueError(f"unsupported phase: {phase}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["verdict"] != required or not summary["all_gates_pass"]:
        raise PermissionError(f"{phase} evaluation is not authorized")
    return summary


def evaluation_hashes() -> dict:
    return {
        **source_hashes(),
        "protocol": sha256(PROTOCOL),
        "checkpoint_full_mission": sha256(checkpoint_path("full_mission")),
        "checkpoint_semantic_bound": sha256(checkpoint_path("semantic_bound")),
    }


def prepare(phase: str) -> None:
    protocol = verify_protocol()
    authorization = authorization_summary(phase)
    audit = integrity_audit(protocol)
    if not audit["all_gates_pass"]:
        raise RuntimeError("explicit-binding integrity gate failed")
    out = phase_root(phase)
    assert_output_is_new(out)
    prepared = out / "prepared"
    prepared.mkdir(parents=True)
    causal_rows = audit["causal_binding"].pop("rows")
    write_json(prepared / "causal_binding_rows.json", causal_rows)
    write_json(prepared / "integrity_audit.json", audit)
    manifest = {
        "schema": "explicit_target_binding_evaluation_manifest_v5",
        "phase": phase,
        "task": phase_task(phase),
        "seeds": list(phase_seeds(phase)),
        "policies": list(POLICIES),
        "shard_count": SHARD_COUNT,
        "hashes": evaluation_hashes(),
        "integrity_audit_sha256": sha256(prepared / "integrity_audit.json"),
        "authorization_verdict": (
            authorization["verdict"] if authorization else "FROZEN_V5_PROTOCOL"
        ),
        "paper_edit_authorized": False,
    }
    write_json(prepared / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def shard_seeds(phase: str, index: int) -> tuple[int, ...]:
    if not 0 <= index < SHARD_COUNT:
        raise ValueError(f"shard index must be 0..{SHARD_COUNT - 1}")
    return phase_seeds(phase)[index::SHARD_COUNT]


def load_models(device: str):
    models = {}
    vocabs = {}
    for policy in CHECKPOINT_POLICIES:
        model, vocab, _metadata = load_checkpoint(checkpoint_path(policy), device)
        models[policy] = model
        vocabs[policy] = vocab
    if models["full_mission"].state_dict().keys() != models["semantic_bound"].state_dict().keys():
        raise RuntimeError("formal checkpoint architectures differ")
    if vocabs["full_mission"].tokens != vocabs["semantic_bound"].tokens:
        raise RuntimeError("formal checkpoint vocabularies differ")
    return models, vocabs["full_mission"]


def run_shard(phase: str, index: int) -> None:
    manifest = json.loads(
        (phase_root(phase) / "prepared" / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["hashes"] != evaluation_hashes():
        raise RuntimeError("v5 evaluation inputs changed after prepare")
    out = phase_root(phase) / "shards" / f"shard_{index:02d}"
    assert_output_is_new(out)
    out.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, vocab = load_models(device)
    seeds = shard_seeds(phase, index)
    started = time.time()
    for policy in POLICIES:
        rows = [
            run_episode(policy, models, vocab, phase_task(phase), seed, device)
            for seed in seeds
        ]
        write_json(out / f"episodes_{policy}.json", rows)
    write_json(
        out / "manifest.json",
        {
            "schema": "explicit_target_binding_evaluation_shard_v5",
            "phase": phase,
            "index": index,
            "seeds": list(seeds),
            "policies": list(POLICIES),
            "hashes": manifest["hashes"],
            "elapsed_seconds": time.time() - started,
        },
    )


def merge(phase: str) -> None:
    root = phase_root(phase)
    manifest = json.loads(
        (root / "prepared" / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["hashes"] != evaluation_hashes():
        raise RuntimeError("v5 evaluation inputs changed before merge")
    merged = root / "merged"
    assert_output_is_new(merged)
    by_policy = {policy: [] for policy in POLICIES}
    observed = set()
    for index in range(SHARD_COUNT):
        shard = root / "shards" / f"shard_{index:02d}"
        shard_manifest = json.loads(
            (shard / "manifest.json").read_text(encoding="utf-8")
        )
        expected = set(shard_seeds(phase, index))
        if shard_manifest["hashes"] != manifest["hashes"]:
            raise RuntimeError(f"v5 shard hash mismatch: {index}")
        if set(shard_manifest["seeds"]) != expected or observed & expected:
            raise RuntimeError(f"v5 shard seed mismatch: {index}")
        observed |= expected
        for policy in POLICIES:
            rows = json.loads(
                (shard / f"episodes_{policy}.json").read_text(encoding="utf-8")
            )
            if {int(row["seed"]) for row in rows} != expected:
                raise RuntimeError(f"v5 episode seed mismatch: {policy}/{index}")
            by_policy[policy].extend(rows)
    if observed != set(phase_seeds(phase)):
        raise RuntimeError("v5 evaluation seeds incomplete")
    merged.mkdir(parents=True)
    for policy in POLICIES:
        by_policy[policy].sort(key=lambda row: int(row["seed"]))
        write_json(merged / f"episodes_{policy}.json", by_policy[policy])
    summary = (
        source_gate_summary(by_policy)
        if phase == "source"
        else transfer_gate_summary(by_policy, phase)
    )
    summary.update(
        {
            "task": phase_task(phase),
            "seed_count": len(observed),
            "seeds_complete": True,
            "hashes": manifest["hashes"],
            "paper_edit_authorized": False,
        }
    )
    write_json(merged / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--policy", choices=CHECKPOINT_POLICIES, required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument(
        "--phase", choices=("source", "development", "confirmation"), required=True
    )
    shard_parser = sub.add_parser("shard")
    shard_parser.add_argument(
        "--phase", choices=("source", "development", "confirmation"), required=True
    )
    shard_parser.add_argument("--index", type=int, required=True)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument(
        "--phase", choices=("source", "development", "confirmation"), required=True
    )
    args = parser.parse_args()
    assert_seed_ledger()
    if args.command == "freeze":
        freeze()
    elif args.command == "train":
        train(args.policy)
    elif args.command == "prepare":
        prepare(args.phase)
    elif args.command == "shard":
        run_shard(args.phase, args.index)
    else:
        merge(args.phase)


if __name__ == "__main__":
    main()
