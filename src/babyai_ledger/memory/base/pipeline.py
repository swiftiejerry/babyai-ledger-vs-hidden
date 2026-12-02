"""Freeze, train, and evaluate semantic subgoal fact-memory transfer."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from babyai_ledger.options.train import set_determinism
from babyai_ledger.memory.base.contracts import (
    CONTRACT,
    OUTPUT_ROOT,
    POLICIES,
    PROTOCOL,
    SHARD_COUNT,
    SOURCE_TASK,
    SOURCE_VALIDATION_SEEDS,
    TARGET_CONFIRMATION_SEEDS,
    TARGET_DEVELOPMENT_SEEDS,
    TARGET_TASK,
    TRAIN_SEEDS,
    TrainingConfig,
    assert_output_is_new,
    assert_seed_ledger,
    contract_dict,
    sha256,
    write_json,
)
from babyai_ledger.memory.base.model import (
    build_model,
    load_checkpoint,
    save_checkpoint,
)
from babyai_ledger.memory.base.statistics import (
    source_gate_summary,
    transfer_gate_summary,
)
from babyai_ledger.memory.base.subgoals import (
    FactTracker,
    instruction_mode,
    parse_subgoals,
    visible_target_toggle,
)
from babyai_ledger.memory.base.training import (
    build_shared_vocab,
    relabel_audit,
    train_epoch,
)
from babyai_ledger.carrier.babyai_data import (
    START_ACTION,
    Demonstration,
    load_demonstrations,
    save_demonstrations,
)
from babyai_ledger.carrier.contracts import (
    ControllerConfig,
    assert_policy_fields,
)
from babyai_ledger.carrier.train_controller import mission_tensors


SOURCE_ROOT = Path(__file__).parent
SOURCE_DEMONSTRATIONS = OUTPUT_ROOT / "source_demonstrations" / "demonstrations.npz"
CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"
TEST_SOURCE = PROJECT_ROOT / "tests" / "test_semantic_subgoal_memory.py"
PAIRED_STATISTICS_SOURCE = (
    PROJECT_ROOT
    / "experiments"
    / "blocked_unlock_skill_preflight"
    / "closed_loop_statistics.py"
)
DATA_SOURCE = (
    PROJECT_ROOT
    / "experiments"
    / "skill_retrieval_preflight"
    / "babyai_data.py"
)
CONFIG_SOURCE = (
    PROJECT_ROOT
    / "experiments"
    / "skill_retrieval_preflight"
    / "contracts.py"
)


def current_git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def installed_sources() -> dict[str, Path]:
    import minigrid

    root = Path(minigrid.__file__).parent
    return {
        "minigrid_open_task": root / "envs" / "babyai" / "open.py",
        "minigrid_verifier": root / "envs" / "babyai" / "core" / "verifier.py",
        "minigrid_constants": root / "core" / "constants.py",
    }


def source_hashes() -> dict:
    sources = {
        "contract": CONTRACT,
        "contracts": SOURCE_ROOT / "contracts.py",
        "subgoals": SOURCE_ROOT / "subgoals.py",
        "model": SOURCE_ROOT / "model.py",
        "training": SOURCE_ROOT / "training.py",
        "statistics": SOURCE_ROOT / "statistics.py",
        "pipeline": Path(__file__),
        "tests": TEST_SOURCE,
        "paired_statistics": PAIRED_STATISTICS_SOURCE,
        "demonstration_io": DATA_SOURCE,
        "policy_field_contract": CONFIG_SOURCE,
        **installed_sources(),
    }
    return {name: sha256(path) for name, path in sources.items()}


def freeze() -> None:
    import gymnasium
    import minigrid
    import torch

    assert_output_is_new(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)
    protocol = {
        "schema": "semantic_subgoal_memory_protocol_v1",
        "frozen_at_git_commit": current_git_commit(),
        "contract": contract_dict(),
        "source_hashes": source_hashes(),
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "minigrid": minigrid.__version__,
        },
        "paper_edit_authorized": False,
        "target_development_authorized": False,
        "target_confirmation_authorized": False,
        "formal_seed_ranges_accessed": [],
    }
    write_json(PROTOCOL, protocol)
    print(json.dumps(protocol, indent=2))


def verify_protocol() -> dict:
    if not PROTOCOL.exists():
        raise RuntimeError("protocol must be frozen before formal execution")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["source_hashes"] != source_hashes():
        raise RuntimeError("frozen semantic-subgoal sources changed")
    return protocol


def make_env(task_id: str, seed: int):
    import gymnasium as gym
    import minigrid  # noqa: F401

    env = gym.make(task_id)
    observation, info = env.reset(seed=int(seed))
    assert_policy_fields(observation)
    return env, observation, info


def bot_demonstration(seed: int) -> Demonstration:
    from minigrid.utils.baby_ai_bot import BabyAIBot

    env, observation, _info = make_env(SOURCE_TASK, seed)
    bot = BabyAIBot(env)
    mission = str(observation["mission"])
    images = []
    directions = []
    previous_actions = []
    actions = []
    rewards = []
    previous_action = START_ACTION
    try:
        for _step in range(env.unwrapped.max_steps):
            action = int(bot.replan())
            images.append(np.asarray(observation["image"], dtype=np.uint8).copy())
            directions.append(int(observation["direction"]))
            previous_actions.append(previous_action)
            actions.append(action)
            observation, reward, terminated, truncated, _info = env.step(action)
            rewards.append(float(reward))
            previous_action = action
            if terminated or truncated:
                if not (terminated and reward > 0):
                    raise RuntimeError(f"official bot failed: {SOURCE_TASK}/{seed}")
                break
        else:
            raise RuntimeError(f"official bot exceeded horizon: {SOURCE_TASK}/{seed}")
        return Demonstration(
            seed=int(seed),
            mission=mission,
            images=np.stack(images),
            directions=np.asarray(directions, dtype=np.int64),
            previous_actions=np.asarray(previous_actions, dtype=np.int64),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
        )
    finally:
        env.close()


def generate_source() -> None:
    protocol = verify_protocol()
    out = SOURCE_DEMONSTRATIONS.parent
    assert_output_is_new(out)
    out.mkdir(parents=True)
    started = time.time()
    demonstrations = [bot_demonstration(seed) for seed in TRAIN_SEEDS]
    audit = relabel_audit(demonstrations)
    save_demonstrations(SOURCE_DEMONSTRATIONS, demonstrations)
    mode_counts = {
        mode: sum(instruction_mode(item.mission) == mode for item in demonstrations)
        for mode in ("single", "before", "after")
    }
    summary = {
        "schema": "semantic_subgoal_source_demonstrations_v1",
        "task": SOURCE_TASK,
        "seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
        "episodes": len(demonstrations),
        "all_success": True,
        "mean_steps": float(np.mean([len(item.actions) for item in demonstrations])),
        "min_steps": min(len(item.actions) for item in demonstrations),
        "max_steps": max(len(item.actions) for item in demonstrations),
        "mode_counts": mode_counts,
        "relabel_audit": audit,
        "source_hashes": protocol["source_hashes"],
        "demonstration_sha256": sha256(SOURCE_DEMONSTRATIONS),
        "elapsed_seconds": time.time() - started,
        "bot_fields_exported": [],
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def controller_config() -> ControllerConfig:
    config = TrainingConfig()
    return ControllerConfig(
        recurrent_dim=config.hidden_dim,
        batch_size=config.batch_size,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        gradient_clip=config.gradient_clip,
        train_seed=config.train_seed,
    )


def verify_demonstrations(protocol: dict) -> list[Demonstration]:
    summary_path = SOURCE_DEMONSTRATIONS.with_name("summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["source_hashes"] != protocol["source_hashes"]:
        raise RuntimeError("source demonstration source mismatch")
    if summary["demonstration_sha256"] != sha256(SOURCE_DEMONSTRATIONS):
        raise RuntimeError("source demonstration hash mismatch")
    demonstrations = load_demonstrations(SOURCE_DEMONSTRATIONS)
    if len(demonstrations) != TrainingConfig().demonstration_budget:
        raise RuntimeError("source demonstration budget mismatch")
    return demonstrations


def train(policy: str) -> None:
    import torch

    if policy not in {"full_mission", "semantic_fact"}:
        raise ValueError(f"unsupported checkpoint policy: {policy}")
    protocol = verify_protocol()
    demonstrations = verify_demonstrations(protocol)
    out = CHECKPOINT_ROOT / policy
    assert_output_is_new(out)
    out.mkdir(parents=True)
    config = TrainingConfig()
    torch_config = controller_config()
    set_determinism(config.train_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = build_shared_vocab(demonstrations)
    model = build_model(len(vocab.tokens), torch_config).to(device)
    initial_state_sha256 = _state_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    rng = random.Random(config.train_seed)
    history = []
    started = time.time()
    for epoch in range(config.epochs):
        metrics = train_epoch(
            model,
            demonstrations,
            vocab,
            policy,
            optimizer,
            config,
            device,
            rng,
        )
        history.append({"epoch": epoch + 1, **metrics})
    checkpoint = out / "controller.pt"
    metadata = {
        "schema": "semantic_subgoal_checkpoint_v1",
        "policy": policy,
        "task": SOURCE_TASK,
        "device": device,
        "config": asdict(config),
        "source_hashes": protocol["source_hashes"],
        "protocol_sha256": sha256(PROTOCOL),
        "demonstration_sha256": sha256(SOURCE_DEMONSTRATIONS),
        "initial_state_sha256": initial_state_sha256,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": time.time() - started,
    }
    save_checkpoint(checkpoint, model, vocab, metadata)
    write_json(out / "training_history.json", history)
    summary = {
        **metadata,
        "epochs": config.epochs,
        "final": history[-1],
        "checkpoint_sha256": sha256(checkpoint),
        "new_environment_seeds_accessed": False,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def _state_sha256(state_dict) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in state_dict.items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_hashes() -> dict:
    return {
        policy: sha256(CHECKPOINT_ROOT / policy / "controller.pt")
        for policy in ("full_mission", "semantic_fact")
    }


def verify_checkpoints(protocol: dict) -> None:
    summaries = {}
    for policy in ("full_mission", "semantic_fact"):
        checkpoint = CHECKPOINT_ROOT / policy / "controller.pt"
        summary = json.loads(checkpoint.with_name("summary.json").read_text(encoding="utf-8"))
        if summary["source_hashes"] != protocol["source_hashes"]:
            raise RuntimeError(f"checkpoint source mismatch: {policy}")
        if summary["checkpoint_sha256"] != sha256(checkpoint):
            raise RuntimeError(f"checkpoint hash mismatch: {policy}")
        summaries[policy] = summary
    if summaries["full_mission"]["parameter_count"] != summaries["semantic_fact"]["parameter_count"]:
        raise RuntimeError("controller parameter counts differ")
    if summaries["full_mission"]["initial_state_sha256"] != summaries["semantic_fact"]["initial_state_sha256"]:
        raise RuntimeError("controller initializations differ")
    if summaries["full_mission"]["config"] != summaries["semantic_fact"]["config"]:
        raise RuntimeError("controller training configurations differ")


def phase_seeds(phase: str) -> tuple[int, ...]:
    if phase == "source":
        return SOURCE_VALIDATION_SEEDS
    if phase == "development":
        return TARGET_DEVELOPMENT_SEEDS
    if phase == "confirmation":
        return TARGET_CONFIRMATION_SEEDS
    raise ValueError(f"unsupported evaluation phase: {phase}")


def phase_task(phase: str) -> str:
    return SOURCE_TASK if phase == "source" else TARGET_TASK


def phase_root(phase: str) -> Path:
    return OUTPUT_ROOT / f"{phase}_evaluation"


def authorization_summary(phase: str) -> dict | None:
    if phase == "source":
        return None
    if phase == "development":
        path = phase_root("source") / "merged" / "summary.json"
        required = "GO_SEMANTIC_SUBGOAL_TARGET_DEVELOPMENT"
    elif phase == "confirmation":
        path = phase_root("development") / "merged" / "summary.json"
        required = "GO_SEMANTIC_SUBGOAL_MEMORY_CONFIRMATION"
    else:
        raise ValueError(f"unsupported evaluation phase: {phase}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["verdict"] != required or not summary["all_gates_pass"]:
        raise PermissionError(f"{phase} evaluation is not authorized")
    return summary


def evaluation_hashes() -> dict:
    return {
        **source_hashes(),
        "protocol": sha256(PROTOCOL),
        "demonstrations": sha256(SOURCE_DEMONSTRATIONS),
        **{f"checkpoint_{name}": value for name, value in checkpoint_hashes().items()},
    }


def prepare(phase: str) -> None:
    protocol = verify_protocol()
    verify_checkpoints(protocol)
    authorization = authorization_summary(phase)
    out = phase_root(phase)
    assert_output_is_new(out)
    prepared = out / "prepared"
    prepared.mkdir(parents=True)
    manifest = {
        "schema": "semantic_subgoal_evaluation_manifest_v1",
        "phase": phase,
        "task": phase_task(phase),
        "seeds": list(phase_seeds(phase)),
        "policies": list(POLICIES),
        "shard_count": SHARD_COUNT,
        "hashes": evaluation_hashes(),
        "authorization_verdict": authorization["verdict"] if authorization else "FROZEN_PROTOCOL",
        "paper_edit_authorized": False,
        "target_confirmation_authorized": False,
    }
    write_json(prepared / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def shard_seeds(phase: str, index: int) -> tuple[int, ...]:
    if not 0 <= index < SHARD_COUNT:
        raise ValueError(f"shard index must be 0..{SHARD_COUNT - 1}")
    return phase_seeds(phase)[index::SHARD_COUNT]


def run_episode(policy: str, models: dict, vocabs: dict, task: str, seed: int, device: str) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"unsupported policy: {policy}")
    env, observation, _info = make_env(task, seed)
    mission = str(observation["mission"])
    mode = instruction_mode(mission)
    model_key = "full_mission" if policy == "full_mission" else "semantic_fact"
    model = models[model_key]
    vocab = vocabs[model_key]
    tracker_mode = {
        "semantic_fact": "fact",
        "toggle_counter": "toggle",
        "static_first": "static",
    }.get(policy)
    tracker = FactTracker(parse_subgoals(mission), tracker_mode) if tracker_mode else None
    hidden = None
    previous_action = START_ACTION
    total_reward = 0.0
    write_events = []
    try:
        for step in range(env.unwrapped.max_steps):
            current_mission = mission if tracker is None else tracker.current_mission
            tokens, mask = mission_tensors(vocab, current_mission, device)
            action, hidden = model.act(
                observation, previous_action, hidden, tokens, mask
            )
            if tracker is not None:
                stage_before = tracker.stage
                target_color = tracker.current_color
                visible_valid = visible_target_toggle(
                    observation, action, target_color
                )
                advanced = tracker.observe_action(observation, action)
                if advanced:
                    write_events.append(
                        {
                            "step": step,
                            "stage_before": stage_before,
                            "stage_after": tracker.stage,
                            "target_color": target_color,
                            "front_cell": [
                                int(value)
                                for value in np.asarray(observation["image"])[3, 5]
                            ],
                            "visible_fact_valid": bool(visible_valid),
                        }
                    )
            observation, reward, terminated, truncated, _info = env.step(action)
            total_reward += float(reward)
            previous_action = action
            if terminated or truncated:
                invalid = sum(
                    not event["visible_fact_valid"] for event in write_events
                )
                return {
                    "seed": int(seed),
                    "policy": policy,
                    "task": task,
                    "mission": mission,
                    "instruction_mode": mode,
                    "success": bool(terminated and reward > 0),
                    "reward": total_reward,
                    "steps": step + 1,
                    "tracker_writes": len(write_events),
                    "invalid_fact_writes": int(invalid),
                    "write_events": write_events,
                    "termination_reason": (
                        "success"
                        if terminated and reward > 0
                        else "terminated"
                        if terminated
                        else "truncated"
                    ),
                }
        raise RuntimeError(f"environment exceeded horizon: {policy}/{seed}")
    finally:
        env.close()


def run_shard(phase: str, index: int) -> None:
    import torch

    manifest_path = phase_root(phase) / "prepared" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["hashes"] != evaluation_hashes():
        raise RuntimeError("evaluation inputs changed after prepare")
    out = phase_root(phase) / "shards" / f"shard_{index:02d}"
    assert_output_is_new(out)
    out.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    vocabs = {}
    for model_key in ("full_mission", "semantic_fact"):
        model, vocab, _metadata = load_checkpoint(
            CHECKPOINT_ROOT / model_key / "controller.pt", device
        )
        models[model_key] = model
        vocabs[model_key] = vocab
    seeds = shard_seeds(phase, index)
    started = time.time()
    for policy in POLICIES:
        rows = [
            run_episode(policy, models, vocabs, phase_task(phase), seed, device)
            for seed in seeds
        ]
        write_json(out / f"episodes_{policy}.json", rows)
    shard_manifest = {
        "schema": "semantic_subgoal_evaluation_shard_v1",
        "phase": phase,
        "index": index,
        "seeds": list(seeds),
        "policies": list(POLICIES),
        "hashes": manifest["hashes"],
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / "manifest.json", shard_manifest)
    print(json.dumps(shard_manifest, indent=2))


def merge(phase: str) -> None:
    root = phase_root(phase)
    manifest = json.loads(
        (root / "prepared" / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["hashes"] != evaluation_hashes():
        raise RuntimeError("evaluation inputs changed before merge")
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
            raise RuntimeError(f"shard hash mismatch: {index}")
        if set(shard_manifest["seeds"]) != expected or observed & expected:
            raise RuntimeError(f"shard seed mismatch: {index}")
        observed |= expected
        for policy in POLICIES:
            rows = json.loads(
                (shard / f"episodes_{policy}.json").read_text(encoding="utf-8")
            )
            if {int(row["seed"]) for row in rows} != expected:
                raise RuntimeError(f"episode seed mismatch: {policy}/{index}")
            by_policy[policy].extend(rows)
    if observed != set(phase_seeds(phase)):
        raise RuntimeError("evaluation seeds incomplete")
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
    sub.add_parser("generate-source")
    train_parser = sub.add_parser("train")
    train_parser.add_argument(
        "--policy", choices=("full_mission", "semantic_fact"), required=True
    )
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
    elif args.command == "generate-source":
        generate_source()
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
