"""Training batches for dual-state full-mission and semantic-fact control."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from babyai_ledger.memory.base.training import collate as base_collate
from babyai_ledger.memory.base.subgoals import step_missions


@dataclass
class DualBatch:
    images: object
    directions: object
    previous_actions: object
    actions: object
    lengths: object
    mission_tokens: object
    mission_mask: object
    task_reset_mask: object


def _recovery_missions(item, policy: str) -> list[str]:
    if policy == "full_mission":
        return [item.mission] * len(item.teacher_actions)
    if policy == "semantic_fact":
        return list(item.atomic_missions)
    raise ValueError(f"unsupported recovery policy: {policy}")


def collate(demonstrations, vocab, policy: str, device: str) -> DualBatch:
    if policy not in {"full_mission", "semantic_fact"}:
        raise ValueError(f"unsupported training policy: {policy}")
    base = base_collate(
        demonstrations,
        vocab,
        "full_mission" if policy == "full_mission" else "semantic_fact",
        device,
    )
    reset = torch.zeros_like(base.directions, dtype=torch.bool)
    reset[:, 0] = True
    if policy == "semantic_fact":
        for batch_index, item in enumerate(demonstrations):
            labels = step_missions(item.mission, item.images, item.actions)
            for step in range(1, len(labels)):
                if labels[step] != labels[step - 1]:
                    reset[batch_index, step] = True
    return DualBatch(
        images=base.images,
        directions=base.directions,
        previous_actions=base.previous_actions,
        actions=base.actions,
        lengths=base.lengths,
        mission_tokens=base.mission_tokens,
        mission_mask=base.mission_mask,
        task_reset_mask=reset,
    )


def collate_recovery(trajectories, vocab, policy: str, device: str) -> DualBatch:
    batch_size = len(trajectories)
    max_steps = max(len(item.teacher_actions) for item in trajectories)
    missions = [_recovery_missions(item, policy) for item in trajectories]
    encoded = [
        [vocab.encode(mission) for mission in sequence] for sequence in missions
    ]
    max_width = max(len(tokens) for sequence in encoded for tokens in sequence)
    images = torch.zeros((batch_size, max_steps, 7, 7, 3), dtype=torch.long)
    directions = torch.zeros((batch_size, max_steps), dtype=torch.long)
    previous_actions = torch.zeros((batch_size, max_steps), dtype=torch.long)
    actions = torch.zeros((batch_size, max_steps), dtype=torch.long)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    mission_tokens = torch.zeros(
        (batch_size, max_steps, max_width), dtype=torch.long
    )
    mission_mask = torch.zeros(
        (batch_size, max_steps, max_width), dtype=torch.bool
    )
    task_reset_mask = torch.zeros((batch_size, max_steps), dtype=torch.bool)
    for batch_index, item in enumerate(trajectories):
        steps = len(item.teacher_actions)
        if len(missions[batch_index]) != steps:
            raise RuntimeError("recovery mission/action length mismatch")
        lengths[batch_index] = steps
        images[batch_index, :steps] = torch.as_tensor(item.images, dtype=torch.long)
        directions[batch_index, :steps] = torch.as_tensor(
            item.directions, dtype=torch.long
        )
        previous_actions[batch_index, :steps] = torch.as_tensor(
            item.previous_actions, dtype=torch.long
        )
        actions[batch_index, :steps] = torch.as_tensor(
            item.teacher_actions, dtype=torch.long
        )
        task_reset_mask[batch_index, 0] = True
        for step, ids in enumerate(encoded[batch_index]):
            mission_tokens[batch_index, step, : len(ids)] = torch.as_tensor(
                ids, dtype=torch.long
            )
            mission_mask[batch_index, step, : len(ids)] = True
            if step > 0 and missions[batch_index][step] != missions[batch_index][step - 1]:
                task_reset_mask[batch_index, step] = True
    return DualBatch(
        images=images.to(device),
        directions=directions.to(device),
        previous_actions=previous_actions.to(device),
        actions=actions.to(device),
        lengths=lengths.to(device),
        mission_tokens=mission_tokens.to(device),
        mission_mask=mission_mask.to(device),
        task_reset_mask=task_reset_mask.to(device),
    )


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
    from torch.nn import functional as F

    model.train()
    order = list(range(len(demonstrations)))
    rng.shuffle(order)
    total_loss = 0.0
    total_correct = 0
    total_steps = 0
    optimizer_updates = 0
    for start in range(0, len(order), config.batch_size):
        selected = [
            demonstrations[index]
            for index in order[start : start + config.batch_size]
        ]
        batch = collate(selected, vocab, policy, device)
        logits, _hidden = model(
            batch.images,
            batch.directions,
            batch.previous_actions,
            batch.mission_tokens,
            batch.mission_mask,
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
    from torch.nn import functional as F

    model.train()
    order = list(range(len(trajectories)))
    rng.shuffle(order)
    total_loss = 0.0
    total_correct = 0
    total_steps = 0
    optimizer_updates = 0
    for start in range(0, len(order), config.batch_size):
        selected = [
            trajectories[index]
            for index in order[start : start + config.batch_size]
        ]
        batch = collate_recovery(selected, vocab, policy, device)
        logits, _hidden = model(
            batch.images,
            batch.directions,
            batch.previous_actions,
            batch.mission_tokens,
            batch.mission_mask,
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
