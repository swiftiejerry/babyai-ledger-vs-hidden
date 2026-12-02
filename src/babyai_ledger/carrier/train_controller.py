"""Train and validate preregistered BabyAI behavior-cloning controllers."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from babyai_ledger.carrier.babyai_data import (
    START_ACTION,
    Demonstration,
    load_demonstrations,
    make_env,
)
from babyai_ledger.carrier.contracts import (
    ControllerConfig,
    DEMO_BUDGETS,
    VALIDATION_SEEDS,
    assert_output_is_new,
    runtime_manifest,
    sha256,
    write_json,
)
from babyai_ledger.carrier.controller import (
    MissionVocab,
    build_model,
    save_checkpoint,
)


@dataclass
class Batch:
    images: object
    directions: object
    previous_actions: object
    actions: object
    lengths: object
    mission_tokens: object
    mission_mask: object


def collate(demonstrations: list[Demonstration], vocab: MissionVocab, device: str) -> Batch:
    import torch

    batch = len(demonstrations)
    max_steps = max(len(item.actions) for item in demonstrations)
    mission_ids = [vocab.encode(item.mission) for item in demonstrations]
    max_mission = max(len(tokens) for tokens in mission_ids)
    images = torch.zeros((batch, max_steps, 7, 7, 3), dtype=torch.long)
    directions = torch.zeros((batch, max_steps), dtype=torch.long)
    previous_actions = torch.zeros((batch, max_steps), dtype=torch.long)
    actions = torch.zeros((batch, max_steps), dtype=torch.long)
    lengths = torch.zeros(batch, dtype=torch.long)
    tokens = torch.zeros((batch, max_mission), dtype=torch.long)
    mask = torch.zeros((batch, max_mission), dtype=torch.bool)
    for index, item in enumerate(demonstrations):
        steps = len(item.actions)
        lengths[index] = steps
        images[index, :steps] = torch.as_tensor(item.images, dtype=torch.long)
        directions[index, :steps] = torch.as_tensor(item.directions, dtype=torch.long)
        previous_actions[index, :steps] = torch.as_tensor(
            item.previous_actions, dtype=torch.long
        )
        actions[index, :steps] = torch.as_tensor(item.actions, dtype=torch.long)
        ids = mission_ids[index]
        tokens[index, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        mask[index, : len(ids)] = True
    return Batch(
        images=images.to(device),
        directions=directions.to(device),
        previous_actions=previous_actions.to(device),
        actions=actions.to(device),
        lengths=lengths.to(device),
        mission_tokens=tokens.to(device),
        mission_mask=mask.to(device),
    )


def train_epoch(model, demonstrations, vocab, optimizer, config, device, rng) -> dict:
    import torch
    from torch.nn import functional as F

    model.train()
    order = list(range(len(demonstrations)))
    rng.shuffle(order)
    total_loss = 0.0
    total_correct = 0
    total_steps = 0
    for start in range(0, len(order), config.batch_size):
        selected = [demonstrations[index] for index in order[start : start + config.batch_size]]
        batch = collate(selected, vocab, device)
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
        total_correct += int((torch.argmax(logits[valid], dim=-1) == batch.actions[valid]).sum().item())
        total_steps += count
    return {
        "loss": total_loss / total_steps,
        "action_accuracy": total_correct / total_steps,
        "steps": total_steps,
    }


def mission_tensors(vocab: MissionVocab, mission: str, device: str):
    import torch

    ids = vocab.encode(mission)
    tokens = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    mask = torch.ones_like(tokens, dtype=torch.bool)
    return tokens, mask


def run_controller_episode(model, vocab, seed: int, device: str) -> dict:
    env, observation, _info = make_env(seed)
    tokens, mask = mission_tensors(vocab, str(observation["mission"]), device)
    hidden = None
    previous_action = START_ACTION
    total_reward = 0.0
    actions = []
    try:
        for step in range(env.unwrapped.max_steps):
            action, hidden = model.act(
                observation, previous_action, hidden, tokens, mask
            )
            actions.append(action)
            observation, reward, terminated, truncated, _info = env.step(action)
            total_reward += float(reward)
            previous_action = action
            if terminated or truncated:
                return {
                    "seed": seed,
                    "success": bool(terminated and reward > 0),
                    "reward": total_reward,
                    "steps": step + 1,
                    "mission": str(observation["mission"]),
                    "actions": actions,
                }
        raise RuntimeError(f"environment did not terminate for seed {seed}")
    finally:
        env.close()


def evaluate(model, vocab, seeds, device) -> tuple[dict, list[dict]]:
    rows = [run_controller_episode(model, vocab, seed, device) for seed in seeds]
    return (
        {
            "episodes": len(rows),
            "success_rate": sum(row["success"] for row in rows) / len(rows),
            "mean_reward": float(np.mean([row["reward"] for row in rows])),
            "mean_steps": float(np.mean([row["steps"] for row in rows])),
        },
        rows,
    )


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demonstrations", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.budget not in DEMO_BUDGETS:
        raise SystemExit(f"budget must be one of {DEMO_BUDGETS}")
    assert_output_is_new(args.out_dir)
    args.out_dir.mkdir(parents=True)

    config = ControllerConfig()
    random.seed(config.train_seed)
    np.random.seed(config.train_seed)
    torch.manual_seed(config.train_seed)
    torch.cuda.manual_seed_all(config.train_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    demonstrations = load_demonstrations(args.demonstrations, limit=args.budget)
    vocab = MissionVocab(item.mission for item in demonstrations)
    model = build_model(len(vocab.tokens), config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = random.Random(config.train_seed)
    history = []
    started = time.time()
    for epoch in range(config.epochs):
        metrics = train_epoch(
            model, demonstrations, vocab, optimizer, config, device, rng
        )
        history.append({"epoch": epoch + 1, **metrics})
    training_seconds = time.time() - started
    validation, rows = evaluate(model, vocab, VALIDATION_SEEDS, device)
    metadata = {
        "budget": args.budget,
        "config": asdict(config),
        "device": device,
        "training_seconds": training_seconds,
        "validation": validation,
        "demonstration_sha256": sha256(args.demonstrations),
    }
    checkpoint = args.out_dir / "controller.pt"
    save_checkpoint(checkpoint, model, vocab, metadata)
    manifest = runtime_manifest()
    manifest.update(metadata)
    manifest["checkpoint_sha256"] = sha256(checkpoint)
    write_json(args.out_dir / "training_history.json", history)
    write_json(args.out_dir / "validation_episodes.json", rows)
    write_json(args.out_dir / "summary.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
