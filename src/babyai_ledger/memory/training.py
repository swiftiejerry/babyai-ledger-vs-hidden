"""Training batches for explicit visual target binding."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from babyai_ledger.memory.base.subgoals import parse_subgoals
from babyai_ledger.memory.aux_training import (
    collate as dual_collate,
    collate_recovery as dual_collate_recovery,
)
from babyai_ledger.memory.contracts import NO_TARGET


@dataclass
class BindingBatch:
    images: object
    directions: object
    previous_actions: object
    actions: object
    lengths: object
    mission_tokens: object
    mission_mask: object
    target_colors: object
    binding_enabled: object
    task_reset_mask: object


def _target_index(mission: str) -> int:
    from babyai_ledger.memory.base.subgoals import COLOR_TO_INDEX

    colors = parse_subgoals(mission)
    if len(colors) != 1:
        raise ValueError(f"target mission must be atomic: {mission!r}")
    return COLOR_TO_INDEX[colors[0]]


def collate(demonstrations, vocab, policy: str, device: str) -> BindingBatch:
    if policy not in {"full_mission", "semantic_bound"}:
        raise ValueError(f"unsupported binding policy: {policy}")
    dual_policy = "full_mission" if policy == "full_mission" else "semantic_fact"
    base = dual_collate(demonstrations, vocab, dual_policy, device)
    target_colors = torch.full_like(base.directions, NO_TARGET)
    enabled = torch.zeros_like(base.directions, dtype=torch.bool)
    if policy == "semantic_bound":
        for batch_index, item in enumerate(demonstrations):
            labels = []
            from babyai_ledger.memory.base.subgoals import step_missions

            labels = step_missions(item.mission, item.images, item.actions)
            for step, mission in enumerate(labels):
                target_colors[batch_index, step] = _target_index(mission)
                enabled[batch_index, step] = True
    return BindingBatch(
        images=base.images,
        directions=base.directions,
        previous_actions=base.previous_actions,
        actions=base.actions,
        lengths=base.lengths,
        mission_tokens=base.mission_tokens,
        mission_mask=base.mission_mask,
        target_colors=target_colors,
        binding_enabled=enabled,
        task_reset_mask=base.task_reset_mask,
    )


def collate_recovery(trajectories, vocab, policy: str, device: str) -> BindingBatch:
    if policy not in {"full_mission", "semantic_bound"}:
        raise ValueError(f"unsupported recovery binding policy: {policy}")
    dual_policy = "full_mission" if policy == "full_mission" else "semantic_fact"
    base = dual_collate_recovery(trajectories, vocab, dual_policy, device)
    target_colors = torch.full_like(base.directions, NO_TARGET)
    enabled = torch.zeros_like(base.directions, dtype=torch.bool)
    if policy == "semantic_bound":
        for batch_index, item in enumerate(trajectories):
            for step, mission in enumerate(item.atomic_missions):
                target_colors[batch_index, step] = _target_index(mission)
                enabled[batch_index, step] = True
    return BindingBatch(
        images=base.images,
        directions=base.directions,
        previous_actions=base.previous_actions,
        actions=base.actions,
        lengths=base.lengths,
        mission_tokens=base.mission_tokens,
        mission_mask=base.mission_mask,
        target_colors=target_colors,
        binding_enabled=enabled,
        task_reset_mask=base.task_reset_mask,
    )


def _train_batches(model, batches, optimizer, config, device: str) -> dict:
    from torch.nn import functional as F

    total_loss = 0.0
    total_correct = 0
    total_steps = 0
    optimizer_updates = 0
    for batch in batches:
        logits, _hidden = model(
            batch.images,
            batch.directions,
            batch.previous_actions,
            batch.mission_tokens,
            batch.mission_mask,
            batch.target_colors,
            batch.binding_enabled,
            batch.task_reset_mask,
        )
        steps = logits.shape[1]
        valid = torch.arange(steps, device=device)[None] < batch.lengths[:, None]
        loss = F.cross_entropy(logits[valid], batch.actions[valid])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        count = int(valid.sum().item())
        total_loss += float(loss.item()) * count
        total_correct += int(
            (torch.argmax(logits[valid], dim=-1) == batch.actions[valid]).sum().item()
        )
        total_steps += count
        optimizer_updates += 1
    return {
        "loss": total_loss / total_steps,
        "action_accuracy": total_correct / total_steps,
        "steps": total_steps,
        "optimizer_updates": optimizer_updates,
    }


def train_epoch(
    model,
    demonstrations,
    vocab,
    policy: str,
    optimizer,
    config,
    device: str,
    rng,
) -> dict:
    model.train()
    order = list(range(len(demonstrations)))
    rng.shuffle(order)
    batches = (
        collate(
            [
                demonstrations[index]
                for index in order[start : start + config.batch_size]
            ],
            vocab,
            policy,
            device,
        )
        for start in range(0, len(order), config.batch_size)
    )
    return _train_batches(model, batches, optimizer, config, device)


def train_recovery_epoch(
    model,
    trajectories,
    vocab,
    policy: str,
    optimizer,
    config,
    device: str,
    rng,
) -> dict:
    model.train()
    order = list(range(len(trajectories)))
    rng.shuffle(order)
    batches = (
        collate_recovery(
            [
                trajectories[index]
                for index in order[start : start + config.batch_size]
            ],
            vocab,
            policy,
            device,
        )
        for start in range(0, len(order), config.batch_size)
    )
    return _train_batches(model, batches, optimizer, config, device)
