"""DAgger trajectory schema and lossless storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from babyai_ledger.carrier.babyai_data import (
    START_ACTION,
    Demonstration,
)


@dataclass
class RecoveryTrajectory:
    seed: int
    rollout_policy: str
    mission: str
    images: np.ndarray
    directions: np.ndarray
    previous_actions: np.ndarray
    teacher_actions: np.ndarray
    executed_actions: np.ndarray
    atomic_missions: tuple[str, ...]
    teacher_steps: int
    learner_steps: int
    success: bool
    terminated: bool


def save_trajectories(path: Path, trajectories: Iterable[RecoveryTrajectory]) -> None:
    trajectories = list(trajectories)
    payload: dict[str, Any] = {
        "seeds": np.asarray([item.seed for item in trajectories], dtype=np.int64),
        "rollout_policies": np.asarray(
            [item.rollout_policy for item in trajectories], dtype=np.str_
        ),
        "missions": np.asarray([item.mission for item in trajectories], dtype=np.str_),
        "teacher_steps": np.asarray(
            [item.teacher_steps for item in trajectories], dtype=np.int64
        ),
        "learner_steps": np.asarray(
            [item.learner_steps for item in trajectories], dtype=np.int64
        ),
        "successes": np.asarray([item.success for item in trajectories], dtype=np.bool_),
        "terminated": np.asarray(
            [item.terminated for item in trajectories], dtype=np.bool_
        ),
    }
    for index, item in enumerate(trajectories):
        payload[f"images_{index}"] = item.images
        payload[f"directions_{index}"] = item.directions
        payload[f"previous_actions_{index}"] = item.previous_actions
        payload[f"teacher_actions_{index}"] = item.teacher_actions
        payload[f"executed_actions_{index}"] = item.executed_actions
        payload[f"atomic_missions_{index}"] = np.asarray(
            item.atomic_missions, dtype=np.str_
        )
    np.savez_compressed(path, **payload)


def load_trajectories(path: Path) -> list[RecoveryTrajectory]:
    archive = np.load(path, allow_pickle=False)
    result = []
    for index in range(len(archive["seeds"])):
        result.append(
            RecoveryTrajectory(
                seed=int(archive["seeds"][index]),
                rollout_policy=str(archive["rollout_policies"][index]),
                mission=str(archive["missions"][index]),
                images=archive[f"images_{index}"],
                directions=archive[f"directions_{index}"],
                previous_actions=archive[f"previous_actions_{index}"],
                teacher_actions=archive[f"teacher_actions_{index}"],
                executed_actions=archive[f"executed_actions_{index}"],
                atomic_missions=tuple(
                    str(value) for value in archive[f"atomic_missions_{index}"]
                ),
                teacher_steps=int(archive["teacher_steps"][index]),
                learner_steps=int(archive["learner_steps"][index]),
                success=bool(archive["successes"][index]),
                terminated=bool(archive["terminated"][index]),
            )
        )
    return result


def full_demonstration(item: RecoveryTrajectory) -> Demonstration:
    return Demonstration(
        seed=item.seed,
        mission=item.mission,
        images=item.images,
        directions=item.directions,
        previous_actions=item.previous_actions,
        actions=item.teacher_actions,
        rewards=np.zeros(len(item.teacher_actions), dtype=np.float32),
    )


def segmented_demonstrations(item: RecoveryTrajectory) -> list[Demonstration]:
    if len(item.atomic_missions) != len(item.teacher_actions):
        raise RuntimeError("atomic mission/action length mismatch")
    boundaries = [0]
    for index in range(1, len(item.atomic_missions)):
        if item.atomic_missions[index] != item.atomic_missions[index - 1]:
            boundaries.append(index)
    boundaries.append(len(item.teacher_actions))
    result = []
    for start, stop in zip(boundaries, boundaries[1:]):
        previous_actions = np.asarray(item.previous_actions[start:stop]).copy()
        previous_actions[0] = START_ACTION
        result.append(
            Demonstration(
                seed=item.seed,
                mission=item.atomic_missions[start],
                images=np.asarray(item.images[start:stop]).copy(),
                directions=np.asarray(item.directions[start:stop]).copy(),
                previous_actions=previous_actions,
                actions=np.asarray(item.teacher_actions[start:stop]).copy(),
                rewards=np.zeros(stop - start, dtype=np.float32),
            )
        )
    return result


def trajectory_audit(trajectories: list[RecoveryTrajectory]) -> dict:
    return {
        "trajectories": len(trajectories),
        "action_labels": sum(len(item.teacher_actions) for item in trajectories),
        "teacher_steps": sum(item.teacher_steps for item in trajectories),
        "learner_steps": sum(item.learner_steps for item in trajectories),
        "successful_rollouts": sum(item.success for item in trajectories),
        "truncated_by_cap": sum(not item.terminated for item in trajectories),
        "rollout_policy_counts": {
            policy: sum(item.rollout_policy == policy for item in trajectories)
            for policy in sorted({item.rollout_policy for item in trajectories})
        },
        "unique_seeds": len({item.seed for item in trajectories}),
    }
