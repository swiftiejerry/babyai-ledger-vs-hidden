"""Engineering gate for explicit visual target binding."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from babyai_ledger.options.train import set_determinism
from babyai_ledger.memory.base.pipeline import make_env
from babyai_ledger.memory.base.subgoals import (
    COLOR_TO_INDEX,
    COLORS,
    FactTracker,
    instruction_mode,
    parse_subgoals,
    visible_target_toggle,
)
from babyai_ledger.memory.base.training import build_shared_vocab
from babyai_ledger.memory.data import load_trajectories
from babyai_ledger.memory.contracts import (
    BindingConfig,
    CONTRACT,
    ENGINEERING_ROOT,
    ENGINEERING_SEEDS,
    EXPERT_DEMONSTRATIONS,
    NO_TARGET,
    POLICIES,
    RECOVERY_ROOT,
    SOURCE_ROOT,
    SOURCE_TASK,
    TARGET_TASK,
    assert_output_is_new,
    contract_dict,
    sha256,
    write_json,
)
from babyai_ledger.memory.model import (
    build_model,
    save_checkpoint,
)
from babyai_ledger.memory.training import (
    train_epoch,
    train_recovery_epoch,
)
from babyai_ledger.carrier.babyai_data import (
    START_ACTION,
    load_demonstrations,
)
from babyai_ledger.carrier.contracts import ControllerConfig
from babyai_ledger.carrier.train_controller import mission_tensors


def _state_sha256(state_dict) -> str:
    digest = hashlib.sha256()
    for name, value in state_dict.items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def source_hashes() -> dict:
    sources = {
        "contract": CONTRACT,
        "contracts": SOURCE_ROOT / "contracts.py",
        "model": SOURCE_ROOT / "model.py",
        "training": SOURCE_ROOT / "training.py",
        "engineering": Path(__file__),
        "tests": PROJECT_ROOT / "tests" / "test_memory_controller.py",
        "expert_demonstrations": EXPERT_DEMONSTRATIONS,
        "recovery_round_1": RECOVERY_ROOT / "dagger" / "round_01" / "trajectories.npz",
        "recovery_round_2": RECOVERY_ROOT / "dagger" / "round_02" / "trajectories.npz",
    }
    return {name: sha256(path) for name, path in sources.items()}


def controller_config(config: BindingConfig) -> ControllerConfig:
    return ControllerConfig(
        recurrent_dim=config.navigation_dim,
        batch_size=config.batch_size,
        epochs=config.expert_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        gradient_clip=config.gradient_clip,
        train_seed=config.train_seed,
    )


def train_policy(policy: str, demonstrations, trajectories, vocab, device: str):
    config = BindingConfig()
    set_determinism(config.train_seed)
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
    checkpoint = ENGINEERING_ROOT / f"controller_{policy}.pt"
    metadata = {
        "schema": "target_binding_engineering_checkpoint_v5",
        "policy": policy,
        "config": contract_dict()["config"],
        "source_hashes": source_hashes(),
        "initial_state_sha256": initial_hash,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "expert_trajectory_count": len(demonstrations),
        "recovery_trajectory_count": len(trajectories),
        "training_seconds": time.time() - started,
    }
    save_checkpoint(checkpoint, model, vocab, metadata)
    write_json(ENGINEERING_ROOT / f"expert_history_{policy}.json", expert_history)
    write_json(
        ENGINEERING_ROOT / f"anchored_history_{policy}.json", anchored_history
    )
    summary = {
        **metadata,
        "expert_final": expert_history[-1],
        "anchored_final": anchored_history[-1],
        "binding_scale": float(model.binding_scale.detach().cpu()),
        "checkpoint_sha256": sha256(checkpoint),
    }
    write_json(ENGINEERING_ROOT / f"training_summary_{policy}.json", summary)
    return model, summary


def policy_contract(policy: str, mission: str):
    if policy == "full_mission":
        return None, NO_TARGET, False
    tracker_mode = {
        "semantic_bound": "fact",
        "semantic_unbound": "fact",
        "toggle_counter": "toggle",
        "static_first": "static",
    }[policy]
    return FactTracker(parse_subgoals(mission), tracker_mode), None, policy != "semantic_unbound"


def run_episode(policy, models, vocab, task: str, seed: int, device: str) -> dict:
    env, observation, _info = make_env(task, seed)
    mission = str(observation["mission"])
    full = policy == "full_mission"
    model = models["full_mission" if full else "semantic_bound"]
    tracker, target_color, binding_enabled = policy_contract(policy, mission)
    hidden = None
    previous_action = START_ACTION
    reset_task = True
    total_reward = 0.0
    write_events = []
    try:
        for step in range(env.unwrapped.max_steps):
            current_mission = mission if tracker is None else tracker.current_mission
            current_target = (
                NO_TARGET if tracker is None else COLOR_TO_INDEX[tracker.current_color]
            )
            tokens, mask = mission_tensors(vocab, current_mission, device)
            action, next_hidden, _logits = model.act(
                observation,
                previous_action,
                hidden,
                tokens,
                mask,
                current_target,
                binding_enabled,
                reset_task=reset_task,
            )
            advanced = False
            if tracker is not None:
                stage_before = tracker.stage
                target_name = tracker.current_color
                visible_valid = visible_target_toggle(
                    observation, action, target_name
                )
                advanced = tracker.observe_action(observation, action)
                if advanced:
                    write_events.append(
                        {
                            "step": step,
                            "stage_before": stage_before,
                            "stage_after": tracker.stage,
                            "target_color": target_name,
                            "front_cell": [
                                int(value)
                                for value in np.asarray(observation["image"])[3, 5]
                            ],
                            "visible_fact_valid": bool(visible_valid),
                        }
                    )
            observation, reward, terminated, truncated, _info = env.step(action)
            total_reward += float(reward)
            hidden = next_hidden
            if advanced:
                hidden = (hidden[0], torch.zeros_like(hidden[1]))
            reset_task = False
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
                    "instruction_mode": instruction_mode(mission),
                    "success": bool(terminated and reward > 0),
                    "reward": total_reward,
                    "steps": step + 1,
                    "tracker_writes": len(write_events),
                    "invalid_fact_writes": int(invalid),
                    "write_events": write_events,
                }
        raise RuntimeError(f"environment exceeded horizon: {policy}/{seed}")
    finally:
        env.close()


def causal_binding_audit(model, vocab, demonstrations, device: str) -> dict:
    margins = []
    rows = []
    for item in demonstrations:
        atomic_targets = []
        from babyai_ledger.memory.base.subgoals import step_missions

        labels = step_missions(item.mission, item.images, item.actions)
        for step, (image, action, mission) in enumerate(
            zip(item.images, item.actions, labels)
        ):
            front = image[3, 5]
            if int(action) != 5 or int(front[0]) != 4 or int(front[2]) != 1:
                continue
            correct = _atomic_color(mission)
            wrong = next(color for color in COLORS if color != correct)
            observation = {
                "image": image,
                "direction": int(item.directions[step]),
            }
            correct_tokens, correct_mask = mission_tensors(
                vocab, f"open the {correct} door", device
            )
            wrong_tokens, wrong_mask = mission_tensors(
                vocab, f"open the {wrong} door", device
            )
            _action, _hidden, correct_logits = model.act(
                observation,
                START_ACTION,
                None,
                correct_tokens,
                correct_mask,
                COLOR_TO_INDEX[correct],
                True,
                reset_task=True,
            )
            _action, _hidden, wrong_logits = model.act(
                observation,
                START_ACTION,
                None,
                wrong_tokens,
                wrong_mask,
                COLOR_TO_INDEX[wrong],
                True,
                reset_task=True,
            )
            margin = float(
                correct_logits[5].detach().cpu() - wrong_logits[5].detach().cpu()
            )
            margins.append(margin)
            rows.append(
                {
                    "seed": int(item.seed),
                    "step": step,
                    "correct_target": correct,
                    "wrong_target": wrong,
                    "toggle_logit_margin": margin,
                }
            )
    passing = sum(margin >= 2.0 for margin in margins)
    return {
        "states": len(margins),
        "margin_ge_2_count": passing,
        "margin_ge_2_rate": passing / len(margins),
        "mean_margin": float(np.mean(margins)),
        "minimum_margin": float(np.min(margins)),
        "rows": rows,
    }


def _atomic_color(mission: str) -> str:
    colors = parse_subgoals(mission)
    if len(colors) != 1:
        raise ValueError("causal audit mission must be atomic")
    return colors[0]


def summarize(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "mean_reward": sum(row["reward"] for row in rows) / len(rows),
        "mean_steps": sum(row["steps"] for row in rows) / len(rows),
        "tracker_writes": sum(row["tracker_writes"] for row in rows),
        "invalid_fact_writes": sum(row["invalid_fact_writes"] for row in rows),
    }


def fairness(left: dict, right: dict) -> dict:
    keys = (
        "initial_state_sha256",
        "parameter_count",
        "expert_trajectory_count",
        "recovery_trajectory_count",
        "config",
        "source_hashes",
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


def main() -> None:
    assert_output_is_new(ENGINEERING_ROOT)
    ENGINEERING_ROOT.mkdir(parents=True)
    demonstrations = load_demonstrations(EXPERT_DEMONSTRATIONS)
    trajectories = []
    for round_index in (1, 2):
        trajectories.extend(
            load_trajectories(
                RECOVERY_ROOT
                / "dagger"
                / f"round_{round_index:02d}"
                / "trajectories.npz"
            )
        )
    vocab = build_shared_vocab(demonstrations)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    training = {}
    for policy in ("full_mission", "semantic_bound"):
        model, summary = train_policy(
            policy, demonstrations, trajectories, vocab, device
        )
        models[policy] = model
        training[policy] = summary
    fair = fairness(training["full_mission"], training["semantic_bound"])
    causal = causal_binding_audit(
        models["semantic_bound"], vocab, demonstrations, device
    )
    write_json(ENGINEERING_ROOT / "causal_binding_audit.json", causal)
    by_task = {}
    for task_name, task in (("source", SOURCE_TASK), ("target", TARGET_TASK)):
        by_policy = {}
        for policy in POLICIES:
            rows = [
                run_episode(policy, models, vocab, task, seed, device)
                for seed in ENGINEERING_SEEDS
            ]
            by_policy[policy] = rows
            write_json(
                ENGINEERING_ROOT / f"episodes_{task_name}_{policy}.json", rows
            )
        by_task[task_name] = {
            policy: summarize(rows) for policy, rows in by_policy.items()
        }
    source = by_task["source"]
    target = by_task["target"]
    gates = {
        "fairness": fair["all_pass"],
        "causal_margin_rate": causal["margin_ge_2_rate"] >= 0.95,
        "causal_mean_margin": causal["mean_margin"] >= 4.0,
        "source_bound_success": source["semantic_bound"]["success_rate"] >= 0.70,
        "source_bound_vs_full": (
            source["semantic_bound"]["success_rate"]
            - source["full_mission"]["success_rate"]
            >= -0.10
        ),
        "source_bound_vs_unbound": (
            source["semantic_bound"]["success_rate"]
            - source["semantic_unbound"]["success_rate"]
            >= 0.10
        ),
        "target_bound_success": target["semantic_bound"]["success_rate"] >= 0.40,
        "target_bound_vs_unbound": (
            target["semantic_bound"]["success_rate"]
            - target["semantic_unbound"]["success_rate"]
            >= 0.20
        ),
        "target_bound_vs_static": (
            target["semantic_bound"]["success_rate"]
            - target["static_first"]["success_rate"]
            >= 0.20
        ),
        "target_bound_vs_full": (
            target["semantic_bound"]["success_rate"]
            - target["full_mission"]["success_rate"]
            >= -0.10
        ),
        "zero_invalid_fact_writes": (
            source["semantic_bound"]["invalid_fact_writes"] == 0
            and target["semantic_bound"]["invalid_fact_writes"] == 0
        ),
    }
    passed = bool(all(gates.values()))
    summary = {
        "schema": "explicit_target_binding_engineering_gate_v5",
        "verdict": (
            "GO_EXPLICIT_TARGET_BINDING_FORMAL_PROTOCOL"
            if passed
            else "KILL_EXPLICIT_TARGET_BINDING_ENGINEERING_GATE"
        ),
        "engineering_gate_pass": passed,
        "formal_evidence": False,
        "seeds": [ENGINEERING_SEEDS[0], ENGINEERING_SEEDS[-1]],
        "source_hashes": source_hashes(),
        "training": training,
        "fairness": fair,
        "causal_binding": {
            key: value for key, value in causal.items() if key != "rows"
        },
        "source_metrics": source,
        "target_metrics": target,
        "gates": gates,
    }
    write_json(ENGINEERING_ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
