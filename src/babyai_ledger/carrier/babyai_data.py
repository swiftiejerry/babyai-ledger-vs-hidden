"""Generate official BabyAI demonstrations without leaking bot state to policy data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from babyai_ledger.carrier.contracts import (
    TASK_ID,
    TRAIN_SEEDS,
    assert_output_is_new,
    assert_policy_fields,
    runtime_manifest,
    write_json,
)


START_ACTION = 7


@dataclass
class Demonstration:
    seed: int
    mission: str
    images: np.ndarray
    directions: np.ndarray
    previous_actions: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


def make_env(seed: int):
    import gymnasium as gym
    import minigrid  # noqa: F401 - importing registers BabyAI environments.

    env = gym.make(TASK_ID)
    observation, info = env.reset(seed=seed)
    assert_policy_fields(observation)
    return env, observation, info


def generate_bot_demonstration(seed: int) -> Demonstration:
    from minigrid.utils.baby_ai_bot import BabyAIBot

    env, observation, _info = make_env(seed)
    bot = BabyAIBot(env)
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
                    raise RuntimeError(f"official bot failed on seed {seed}")
                break
        else:
            raise RuntimeError(f"official bot exceeded max steps on seed {seed}")
        return Demonstration(
            seed=seed,
            mission=str(observation["mission"]),
            images=np.stack(images),
            directions=np.asarray(directions, dtype=np.int64),
            previous_actions=np.asarray(previous_actions, dtype=np.int64),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
        )
    finally:
        env.close()


def save_demonstrations(path: Path, demonstrations: Iterable[Demonstration]) -> None:
    demonstrations = list(demonstrations)
    payload: dict[str, Any] = {
        "seeds": np.asarray([item.seed for item in demonstrations], dtype=np.int64),
        "missions": np.asarray([item.mission for item in demonstrations], dtype=np.str_),
        "lengths": np.asarray([len(item.actions) for item in demonstrations], dtype=np.int64),
    }
    for index, item in enumerate(demonstrations):
        payload[f"images_{index}"] = item.images
        payload[f"directions_{index}"] = item.directions
        payload[f"previous_actions_{index}"] = item.previous_actions
        payload[f"actions_{index}"] = item.actions
        payload[f"rewards_{index}"] = item.rewards
    np.savez_compressed(path, **payload)


def load_demonstrations(path: Path, limit: int | None = None) -> list[Demonstration]:
    archive = np.load(path, allow_pickle=False)
    total = len(archive["seeds"])
    count = total if limit is None else min(limit, total)
    result = []
    for index in range(count):
        result.append(
            Demonstration(
                seed=int(archive["seeds"][index]),
                mission=str(archive["missions"][index]),
                images=archive[f"images_{index}"],
                directions=archive[f"directions_{index}"],
                previous_actions=archive[f"previous_actions_{index}"],
                actions=archive[f"actions_{index}"],
                rewards=archive[f"rewards_{index}"],
            )
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2_000)
    args = parser.parse_args()
    if args.episodes not in {200, 800, 2_000}:
        raise SystemExit("episodes must be one of the preregistered budgets: 200, 800, 2000")
    assert_output_is_new(args.out_dir)
    args.out_dir.mkdir(parents=True)
    manifest = runtime_manifest()
    manifest["demonstration_episodes"] = args.episodes
    manifest["demonstration_seeds"] = [TRAIN_SEEDS[0], TRAIN_SEEDS[args.episodes - 1]]
    write_json(args.out_dir / "runtime_manifest.json", manifest)
    demonstrations = [
        generate_bot_demonstration(seed) for seed in TRAIN_SEEDS[: args.episodes]
    ]
    save_demonstrations(args.out_dir / "demonstrations.npz", demonstrations)
    write_json(
        args.out_dir / "summary.json",
        {
            "episodes": len(demonstrations),
            "all_success": True,
            "mean_steps": float(np.mean([len(item.actions) for item in demonstrations])),
            "min_steps": int(min(len(item.actions) for item in demonstrations)),
            "max_steps": int(max(len(item.actions) for item in demonstrations)),
            "missions": sorted({item.mission for item in demonstrations}),
            "policy_fields": ["image", "direction", "mission"],
            "bot_fields_exported": [],
        },
    )


if __name__ == "__main__":
    main()
