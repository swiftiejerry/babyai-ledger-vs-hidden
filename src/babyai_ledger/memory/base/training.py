"""Fair behavior-cloning utilities for per-step semantic missions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from babyai_ledger.memory.base.subgoals import (
    COLORS,
    atomic_mission,
    step_missions,
)
from babyai_ledger.carrier.controller import MissionVocab


@dataclass
class Batch:
    images: object
    directions: object
    previous_actions: object
    actions: object
    lengths: object
    mission_tokens: object
    mission_mask: object


def build_shared_vocab(demonstrations) -> MissionVocab:
    missions = [item.mission for item in demonstrations]
    missions.extend(atomic_mission(color) for color in COLORS)
    return MissionVocab(missions)


def mission_sequence(item, policy: str) -> list[str]:
    if policy == "full_mission":
        return [item.mission] * len(item.actions)
    if policy == "semantic_fact":
        return step_missions(item.mission, item.images, item.actions)
    raise ValueError(f"unsupported training policy: {policy}")


def collate(demonstrations, vocab, policy: str, device: str) -> Batch:
    import torch

    batch_size = len(demonstrations)
    max_steps = max(len(item.actions) for item in demonstrations)
    sequences = [mission_sequence(item, policy) for item in demonstrations]
    encoded = [
        [vocab.encode(mission) for mission in sequence] for sequence in sequences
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
    for batch_index, item in enumerate(demonstrations):
        steps = len(item.actions)
        lengths[batch_index] = steps
        images[batch_index, :steps] = torch.as_tensor(item.images, dtype=torch.long)
        directions[batch_index, :steps] = torch.as_tensor(
            item.directions, dtype=torch.long
        )
        previous_actions[batch_index, :steps] = torch.as_tensor(
            item.previous_actions, dtype=torch.long
        )
        actions[batch_index, :steps] = torch.as_tensor(
            item.actions, dtype=torch.long
        )
        for step, ids in enumerate(encoded[batch_index]):
            mission_tokens[batch_index, step, : len(ids)] = torch.as_tensor(
                ids, dtype=torch.long
            )
            mission_mask[batch_index, step, : len(ids)] = True
    return Batch(
        images=images.to(device),
        directions=directions.to(device),
        previous_actions=previous_actions.to(device),
        actions=actions.to(device),
        lengths=lengths.to(device),
        mission_tokens=mission_tokens.to(device),
        mission_mask=mission_mask.to(device),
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
    import torch
    from torch.nn import functional as F

    model.train()
    order = list(range(len(demonstrations)))
    rng.shuffle(order)
    total_loss = 0.0
    total_correct = 0
    total_steps = 0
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
    return {
        "loss": total_loss / total_steps,
        "action_accuracy": total_correct / total_steps,
        "steps": total_steps,
    }


def relabel_audit(demonstrations) -> dict:
    sequential = 0
    total_writes = 0
    label_steps = 0
    for item in demonstrations:
        labels = step_missions(item.mission, item.images, item.actions)
        label_steps += len(labels)
        writes = sum(left != right for left, right in zip(labels, labels[1:]))
        expected = 0 if len(set(labels)) == 1 else 1
        if writes != expected:
            raise RuntimeError(f"unexpected relabel transition count: {item.seed}")
        sequential += int(expected == 1)
        total_writes += writes
    return {
        "episodes": len(demonstrations),
        "sequential_episodes": sequential,
        "label_steps": label_steps,
        "observed_label_transitions": total_writes,
    }
