import random
import json

import numpy as np
import torch

from babyai_ledger.memory.base.training import build_shared_vocab
from babyai_ledger.memory.data import RecoveryTrajectory
from babyai_ledger.memory.contracts import (
    BindingConfig,
    SOURCE_VALIDATION_SEEDS,
    TARGET_CONFIRMATION_SEEDS,
    TARGET_DEVELOPMENT_SEEDS,
    NO_TARGET,
)
from babyai_ledger.memory.model import build_model
from babyai_ledger.memory.training import (
    collate,
    collate_recovery,
    train_epoch,
    train_recovery_epoch,
)
from babyai_ledger.memory.pipeline import (
    authorization_summary,
    shard_seeds,
    training_fairness,
)
from babyai_ledger.memory.statistics import (
    source_gate_summary,
    transfer_gate_summary,
)
from babyai_ledger.carrier.babyai_data import START_ACTION, Demonstration
from babyai_ledger.carrier.contracts import ControllerConfig


def _image(color=0, state=1, object_index=4):
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    image[3, 5] = (object_index, color, state)
    return image


def _demonstration(seed=1):
    return Demonstration(
        seed=seed,
        mission="open the red door, then open the blue door",
        images=np.stack(
            [
                _image(object_index=1),
                _image(color=0),
                _image(object_index=1),
                _image(color=2),
            ]
        ),
        directions=np.zeros(4, dtype=np.int64),
        previous_actions=np.asarray([START_ACTION, 2, 5, 2], dtype=np.int64),
        actions=np.asarray([2, 5, 2, 5], dtype=np.int64),
        rewards=np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )


def _trajectory(seed=1):
    item = _demonstration(seed)
    return RecoveryTrajectory(
        seed=seed,
        rollout_policy="semantic_fact",
        mission=item.mission,
        images=item.images,
        directions=item.directions,
        previous_actions=item.previous_actions,
        teacher_actions=item.actions,
        executed_actions=np.asarray([1, 5, 0, 5], dtype=np.int64),
        atomic_missions=(
            "open the red door",
            "open the red door",
            "open the blue door",
            "open the blue door",
        ),
        teacher_steps=2,
        learner_steps=2,
        success=True,
        terminated=True,
    )


def test_binding_bias_is_positive_for_target_negative_for_wrong_and_disableable():
    model = build_model(vocab_size=20)
    images = torch.as_tensor(_image(color=0))[None, None]
    red = torch.tensor([[0]])
    blue = torch.tensor([[2]])
    enabled = torch.tensor([[True]])
    disabled = torch.tensor([[False]])
    red_bias = model.binding_bias(images, red, enabled)
    blue_bias = model.binding_bias(images, blue, enabled)
    off_bias = model.binding_bias(images, red, disabled)
    no_target_bias = model.binding_bias(
        images, torch.tensor([[NO_TARGET]]), enabled
    )
    assert float(red_bias) > 3.9
    assert float(blue_bias) < -3.9
    assert float(off_bias) == 0.0
    assert float(no_target_bias) == 0.0
    assert float(red_bias - blue_bias) > 7.9


def test_target_channels_mark_only_matching_closed_door():
    model = build_model(vocab_size=20)
    images = torch.as_tensor(_image(color=0))[None, None]
    channels = model.target_channels(
        images, torch.tensor([[0]]), torch.tensor([[True]])
    )
    assert channels.shape == (1, 1, 7, 7, 2)
    assert channels[0, 0, 3, 5].tolist() == [1.0, 1.0]
    wrong = model.target_channels(
        images, torch.tensor([[2]]), torch.tensor([[True]])
    )
    assert wrong[0, 0, 3, 5].tolist() == [0.0, 0.0]
    disabled = model.target_channels(
        images, torch.tensor([[0]]), torch.tensor([[False]])
    )
    assert not disabled.any()


def test_binding_controller_shapes_gradients_and_scale():
    model = build_model(vocab_size=20)
    logits, hidden = model(
        torch.zeros((2, 4, 7, 7, 3), dtype=torch.long),
        torch.zeros((2, 4), dtype=torch.long),
        torch.zeros((2, 4), dtype=torch.long),
        torch.tensor(
            [
                [[2, 3, 4], [2, 3, 4], [2, 3, 5], [2, 3, 5]],
                [[2, 3, 5], [2, 3, 5], [2, 3, 4], [2, 3, 4]],
            ]
        ),
        torch.ones((2, 4, 3), dtype=torch.bool),
        torch.tensor([[0, 0, 2, 2], [2, 2, 0, 0]]),
        torch.ones((2, 4), dtype=torch.bool),
        torch.tensor(
            [[True, False, True, False], [True, False, True, False]]
        ),
    )
    assert logits.shape == (2, 4, 7)
    assert hidden[0].shape == (2, model.binding_config.navigation_dim)
    assert hidden[1].shape == (2, model.binding_config.task_dim)
    logits.sum().backward()
    assert model.navigation_recurrent.weight_ih.grad is not None
    assert model.task_recurrent.weight_ih.grad is not None
    assert model.binding_scale_raw.grad is not None
    assert torch.isfinite(model.binding_scale_raw.grad)


def test_expert_binding_batches_share_observations_and_labels():
    item = _demonstration()
    vocab = build_shared_vocab([item])
    full = collate([item], vocab, "full_mission", "cpu")
    bound = collate([item], vocab, "semantic_bound", "cpu")
    assert torch.equal(full.images, bound.images)
    assert torch.equal(full.actions, bound.actions)
    assert torch.equal(full.previous_actions, bound.previous_actions)
    assert full.target_colors.tolist() == [[NO_TARGET] * 4]
    assert bound.target_colors.tolist() == [[0, 0, 2, 2]]
    assert not full.binding_enabled.any()
    assert bound.binding_enabled.all()


def test_recovery_binding_batches_share_observations_and_labels():
    item = _trajectory()
    vocab = build_shared_vocab([_demonstration()])
    full = collate_recovery([item], vocab, "full_mission", "cpu")
    bound = collate_recovery([item], vocab, "semantic_bound", "cpu")
    assert torch.equal(full.images, bound.images)
    assert torch.equal(full.actions, bound.actions)
    assert torch.equal(full.previous_actions, bound.previous_actions)
    assert full.target_colors.tolist() == [[NO_TARGET] * 4]
    assert bound.target_colors.tolist() == [[0, 0, 2, 2]]


def test_full_and_bound_training_have_equal_labels_and_updates():
    demonstrations = [_demonstration(seed) for seed in range(4)]
    trajectories = [_trajectory(seed) for seed in range(4)]
    vocab = build_shared_vocab(demonstrations)
    controller = ControllerConfig(batch_size=2, epochs=1, train_seed=3)
    binding = BindingConfig(batch_size=2)
    expert_metrics = {}
    recovery_metrics = {}
    for policy in ("full_mission", "semantic_bound"):
        torch.manual_seed(3)
        model = build_model(len(vocab.tokens), controller, binding)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        expert_metrics[policy] = train_epoch(
            model,
            demonstrations,
            vocab,
            policy,
            optimizer,
            binding,
            "cpu",
            random.Random(3),
        )
        recovery_metrics[policy] = train_recovery_epoch(
            model,
            trajectories,
            vocab,
            policy,
            optimizer,
            binding,
            "cpu",
            random.Random(4),
        )
    assert expert_metrics["full_mission"]["steps"] == 16
    assert expert_metrics["semantic_bound"]["steps"] == 16
    assert expert_metrics["full_mission"]["optimizer_updates"] == 2
    assert expert_metrics["semantic_bound"]["optimizer_updates"] == 2
    assert recovery_metrics["full_mission"]["steps"] == 16
    assert recovery_metrics["semantic_bound"]["steps"] == 16
    assert recovery_metrics["full_mission"]["optimizer_updates"] == 2
    assert recovery_metrics["semantic_bound"]["optimizer_updates"] == 2


def test_formal_seed_shards_are_complete_and_disjoint():
    splits = [
        set(SOURCE_VALIDATION_SEEDS),
        set(TARGET_DEVELOPMENT_SEEDS),
        set(TARGET_CONFIRMATION_SEEDS),
    ]
    for index, split in enumerate(splits):
        assert all(not split.intersection(other) for other in splits[index + 1 :])
    for phase, expected in (
        ("source", SOURCE_VALIDATION_SEEDS),
        ("development", TARGET_DEVELOPMENT_SEEDS),
        ("confirmation", TARGET_CONFIRMATION_SEEDS),
    ):
        shards = [set(shard_seeds(phase, index)) for index in range(8)]
        assert set().union(*shards) == set(expected)
        assert sum(map(len, shards)) == len(expected)


def test_development_and_confirmation_authorization_refuse_failed_gates(
    tmp_path, monkeypatch
):
    import babyai_ledger.memory.pipeline as pipeline

    for phase, prior in (("development", "source"), ("confirmation", "development")):
        prior_root = tmp_path / prior
        merged = prior_root / "merged"
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "summary.json").write_text(
            json.dumps({"verdict": "KILL", "all_gates_pass": False}),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            pipeline,
            "phase_root",
            lambda requested, prior=prior, prior_root=prior_root: (
                prior_root if requested == prior else tmp_path / requested
            ),
        )
        try:
            authorization_summary(phase)
        except PermissionError:
            pass
        else:
            raise AssertionError(f"{phase} should remain sealed")


def _row(seed, policy, mode, success, reward, writes=0):
    return {
        "seed": seed,
        "policy": policy,
        "task": "task",
        "mission": f"{mode} mission {seed}",
        "instruction_mode": mode,
        "success": success,
        "reward": reward,
        "steps": 10 if success else 720,
        "tracker_writes": writes,
        "invalid_fact_writes": 0,
        "write_events": (
            [{"visible_fact_valid": True}] * writes
            if policy == "semantic_bound"
            else []
        ),
    }


def _statistics_fixture(bound_rate=0.95, toggle_rate=0.88):
    policies = (
        "full_mission",
        "semantic_bound",
        "semantic_unbound",
        "toggle_counter",
        "static_first",
    )
    rates = {
        "semantic_bound": bound_rate,
        "full_mission": 0.75,
        "semantic_unbound": 0.60,
        "toggle_counter": toggle_rate,
        "static_first": 0.55,
    }
    rewards = {
        "semantic_bound": 0.95,
        "full_mission": 0.75,
        "semantic_unbound": 0.60,
        "toggle_counter": 0.88,
        "static_first": 0.55,
    }
    rows = {policy: [] for policy in policies}
    for seed in range(300):
        mode = ("single", "before", "after")[seed % 3]
        for policy in policies:
            rate = 0.98 if mode == "single" else rates[policy]
            reward = 0.98 if mode == "single" else rewards[policy]
            rows[policy].append(
                _row(
                    seed,
                    policy,
                    mode,
                    seed % 100 < int(rate * 100),
                    reward,
                    writes=int(policy == "semantic_bound" and mode != "single"),
                )
            )
    return rows


def test_formal_statistics_have_go_and_kill_paths(monkeypatch):
    import babyai_ledger.memory.statistics as statistics

    monkeypatch.setattr(
        statistics,
        "simultaneous_bootstrap_lower_bounds",
        lambda values, seed: {name: 0.01 for name in values},
    )
    monkeypatch.setattr(
        statistics,
        "sign_flip_pvalues",
        lambda values, seed: {name: 0.001 for name in values},
    )
    monkeypatch.setattr(statistics, "exact_mcnemar_greater", lambda left, right: 0.001)
    source = source_gate_summary(_statistics_fixture())
    assert source["verdict"] == "GO_EXPLICIT_BINDING_TARGET_DEVELOPMENT"
    assert source["all_gates_pass"]
    development = transfer_gate_summary(_statistics_fixture(), "development")
    assert development["verdict"] == "GO_EXPLICIT_BINDING_CONFIRMATION"
    assert development["all_gates_pass"]
    killed = source_gate_summary(_statistics_fixture(bound_rate=0.70, toggle_rate=0.88))
    assert killed["verdict"] == "KILL_EXPLICIT_BINDING_SOURCE_GATE"
    assert not killed["all_gates_pass"]


def test_training_fairness_requires_every_lineage_field():
    common = {
        "initial_state_sha256": "initial",
        "parameter_count": 100,
        "config": {"epochs": 1},
        "source_hashes": {"source": "hash"},
        "expert_demonstration_sha256": "expert",
        "expert_trajectory_count": 800,
        "recovery_trajectory_hashes": {"round": "recovery"},
        "recovery_trajectory_count": 40,
        "expert_final": {"steps": 100, "optimizer_updates": 10},
        "anchored_final": {
            "expert": {"steps": 100, "optimizer_updates": 10},
            "recovery": {"steps": 50, "optimizer_updates": 5},
        },
    }
    passed = training_fairness(
        {"full_mission": dict(common), "semantic_bound": dict(common)}
    )
    assert passed["all_pass"]
    changed = json.loads(json.dumps(common))
    changed["anchored_final"]["recovery"]["steps"] = 49
    failed = training_fairness(
        {"full_mission": dict(common), "semantic_bound": changed}
    )
    assert not failed["all_pass"]
