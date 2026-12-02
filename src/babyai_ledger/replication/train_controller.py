"""Train one preregistered V5 semantic-bound controller for V4."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from babyai_ledger.replication.runner import (
    RunnerStop,
    latest_round_verdict_is,
    admission_stem,
)
from babyai_ledger.replication.state_core import (
    DOCS_DIR,
    PROJECT_ROOT as ROOT,
    load_frozen_contract,
    load_frozen_supplement,
    load_execution_lock,
    load_strict_json,
    lock_frozen_mismatches,
)


def verified_v5_protocol(pipeline):
    """Fail closed before training data is opened unless the frozen V5 protocol matches."""
    try:
        return pipeline.verify_protocol()
    except Exception as exc:
        raise RunnerStop(f"V5 protocol verification failed: {exc}", "STOP_V5_PROTOCOL_MISMATCH") from exc


def assert_seed_only_config(config: dict, c0_config: dict, train_seed: int) -> None:
    expected = dict(c0_config)
    expected["train_seed"] = train_seed
    if config != expected:
        raise RunnerStop("new controller config differs from C0 beyond train_seed", "STOP_CONFIG_MISMATCH")


def build_checkpoint_metadata(
    *, pipeline, config, protocol, initial_state, parameter_count,
    expert_count, recovery_hashes, recovery_count, training_seconds,
):
    """Match the metadata schema used by the original V5 training pipeline."""
    source_hashes = pipeline.source_hashes()
    if source_hashes != protocol["source_hashes"]:
        raise RunnerStop("V5 sources changed after protocol verification", "STOP_V5_PROTOCOL_MISMATCH")
    return {
        "schema": "explicit_target_binding_checkpoint_v5",
        "policy": "semantic_bound",
        "config": config,
        "source_hashes": source_hashes,
        "protocol_sha256": pipeline.sha256(pipeline.PROTOCOL),
        "initial_state_sha256": initial_state,
        "parameter_count": parameter_count,
        "expert_demonstration_sha256": pipeline.sha256(pipeline.EXPERT_DEMONSTRATIONS),
        "expert_trajectory_count": expert_count,
        "recovery_trajectory_hashes": recovery_hashes,
        "recovery_trajectory_count": recovery_count,
        "training_seconds": training_seconds,
    }


def build_summary(metadata, *, expert_final, anchored_final, binding_scale, checkpoint_sha256):
    """Keep V5's top-level summary layout; unlike legacy C0, metadata is not nested."""
    return {
        **metadata,
        "expert_final": expert_final,
        "anchored_final": anchored_final,
        "binding_scale": binding_scale,
        "checkpoint_sha256": checkpoint_sha256,
        "paper_edit_authorized": False,
        "new_environment_seeds_accessed": False,
    }


def preflight(train_seed: int) -> dict:
    lock = load_execution_lock()
    frozen = load_frozen_contract()
    supplement = load_frozen_supplement()
    candidate = load_strict_json(PROJECT_ROOT / lock["candidate_file"])
    mismatches = lock_frozen_mismatches(lock, frozen, candidate=candidate, supplement=supplement)
    if mismatches:
        raise RunnerStop("execution lock differs from merged frozen values: " + "; ".join(mismatches), "BLOCKED_LOCK_MISMATCH")
    controller_id = next((key for key in ("C1", "C2", "C3", "C4") if lock["controllers"][key]["train_seed"] == train_seed), None)
    allowed = tuple(lock["controllers"][key]["train_seed"] for key in ("C1", "C2", "C3", "C4"))
    if type(train_seed) is not int or train_seed not in allowed:
        raise RunnerStop(f"train_seed must be one of {allowed}", "BLOCKED_TRAIN_SEED")
    review_pattern = lock["modes"]["dev"]["admission_review_glob"]
    if not latest_round_verdict_is(DOCS_DIR, admission_stem(review_pattern), "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"):
        raise RunnerStop("latest admission review round is not exactly ADMISSION_VERDICT: PASS", "BLOCKED_ADMISSION_REVIEW")
    target = PROJECT_ROOT / lock["results_root"] / "controllers" / f"seed_{train_seed}"
    if target.exists():
        raise RunnerStop(f"controller output directory already exists; refusing overwrite: {target}", "STOP_OUTPUT_EXISTS")
    prior_training_seconds = 0.0
    controllers_root = PROJECT_ROOT / lock["results_root"] / "controllers"
    if controllers_root.is_dir():
        for ledger in controllers_root.glob("seed_*/TRAINING_BUDGET_LEDGER.jsonl"):
            ledger_seconds = 0.0
            for line in ledger.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ledger_seconds = max(ledger_seconds, float(json.loads(line)["elapsed_seconds"]))
            prior_training_seconds += ledger_seconds
    if prior_training_seconds >= lock["budget"]["training_wall_clock_cap_seconds"]:
        raise RunnerStop("cumulative training wall-clock cap is already used", "STOP_BUDGET")
    return {
        "lock": lock,
        "train_seed": train_seed,
        "controller_id": controller_id,
        "output_dir": target,
        "prior_training_seconds": prior_training_seconds,
        "training_wall_clock_cap_seconds": lock["budget"]["training_wall_clock_cap_seconds"],
    }


def train_controller(train_seed: int) -> dict:
    plan = preflight(train_seed)
    import torch

    if not torch.cuda.is_available():
        raise RunnerStop("CUDA is unavailable; CPU fallback is forbidden", "STOP_CUDA_UNAVAILABLE")

    from babyai_ledger.options.train import set_determinism
    from babyai_ledger.memory.base.training import build_shared_vocab
    from babyai_ledger.memory.contracts import (
        BindingConfig,
        EXPERT_DEMONSTRATIONS,
        contract_dict,
        write_json,
    )
    from babyai_ledger.memory.engineering import controller_config
    from babyai_ledger.memory.model import build_model, save_checkpoint
    from babyai_ledger.memory import pipeline
    protocol = verified_v5_protocol(pipeline)
    c0_controller = plan["lock"]["controllers"]["C0"]
    c0_summary = load_strict_json(ROOT / c0_controller["identity_reference_file"])
    c0_metadata = c0_summary.get("checkpoint_metadata")
    if type(c0_metadata) is not dict or type(c0_metadata.get("config")) is not dict:
        raise RunnerStop("C0 identity summary has no checkpoint config", "STOP_CONFIG_MISMATCH")
    c0_config = c0_metadata["config"]
    from babyai_ledger.memory.pipeline import _state_sha256
    from babyai_ledger.memory.training import train_epoch, train_recovery_epoch
    from babyai_ledger.carrier.babyai_data import load_demonstrations

    out = plan["output_dir"]
    out.mkdir(parents=True, exist_ok=False)
    budget_path = out / "TRAINING_BUDGET_LEDGER.jsonl"
    training_started = time.monotonic()

    def record_budget(event, **fields):
        row = {"event": event, "elapsed_seconds": time.monotonic() - training_started, **fields}
        with budget_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    record_budget("training_start", train_seed=train_seed, controller_id=plan["controller_id"])
    demonstrations = load_demonstrations(EXPERT_DEMONSTRATIONS)
    trajectories, recovery_hashes = pipeline.recovery_trajectories()
    vocab = build_shared_vocab(demonstrations)
    config = replace(BindingConfig(), train_seed=train_seed)
    config_dict = contract_dict()["config"] | {"train_seed": train_seed}
    set_determinism(config.train_seed)
    device = "cuda"
    model = build_model(len(vocab.tokens), controller_config(config), config).to(device)
    initial_state = _state_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    expert_rng = random.Random(config.train_seed)
    expert_history = []
    started = time.time()
    for epoch in range(config.expert_epochs):
        if plan["prior_training_seconds"] + time.monotonic() - training_started >= plan["training_wall_clock_cap_seconds"]:
            record_budget("training_stop_budget", phase="expert", epoch=epoch + 1)
            raise RunnerStop("training wall-clock cap reached", "STOP_BUDGET")
        expert_history.append({
            "epoch": epoch + 1,
            **train_epoch(model, demonstrations, vocab, "semantic_bound", optimizer, config, device, expert_rng),
        })
        record_budget("expert_epoch_complete", epoch=epoch + 1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.recovery_learning_rate, weight_decay=config.weight_decay
    )
    expert_rng = random.Random(config.train_seed + 1)
    recovery_rng = random.Random(config.train_seed + 2)
    anchored_history = []
    for epoch in range(config.recovery_epochs):
        if plan["prior_training_seconds"] + time.monotonic() - training_started >= plan["training_wall_clock_cap_seconds"]:
            record_budget("training_stop_budget", phase="recovery", epoch=epoch + 1)
            raise RunnerStop("training wall-clock cap reached", "STOP_BUDGET")
        expert = train_epoch(model, demonstrations, vocab, "semantic_bound", optimizer, config, device, expert_rng)
        recovery = train_recovery_epoch(model, trajectories, vocab, "semantic_bound", optimizer, config, device, recovery_rng)
        anchored_history.append({"epoch": epoch + 1, "expert": expert, "recovery": recovery})
        record_budget("recovery_epoch_complete", epoch=epoch + 1)

    assert_seed_only_config(config_dict, c0_config, train_seed)
    metadata = build_checkpoint_metadata(
        pipeline=pipeline,
        config=config_dict,
        protocol=protocol,
        initial_state=initial_state,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        expert_count=len(demonstrations),
        recovery_hashes=recovery_hashes,
        recovery_count=len(trajectories),
        training_seconds=time.time() - started,
    )
    checkpoint = out / "controller.pt"
    save_checkpoint(checkpoint, model, vocab, metadata)
    write_json(out / "expert_history.json", expert_history)
    write_json(out / "anchored_history.json", anchored_history)
    summary = build_summary(
        metadata,
        expert_final=expert_history[-1],
        anchored_final=anchored_history[-1],
        binding_scale=float(model.binding_scale.detach().cpu()),
        checkpoint_sha256=pipeline.sha256(checkpoint),
    )
    write_json(out / "summary.json", summary)
    record_budget("training_complete", output_bytes=sum(path.stat().st_size for path in out.rglob("*") if path.is_file()))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seed", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = preflight(args.train_seed) if args.preflight_only else train_controller(args.train_seed)
    except RunnerStop as exc:
        print(json.dumps({"status": exc.status, "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    if args.preflight_only:
        result = {key: value for key, value in result.items() if key != "lock"}
    print(json.dumps({"status": "PREFLIGHT_PASSED" if args.preflight_only else "TRAINING_COMPLETE", **result}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
