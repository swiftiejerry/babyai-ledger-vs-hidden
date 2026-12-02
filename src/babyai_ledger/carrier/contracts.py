"""Frozen contracts and taint boundaries for the 48-hour preflight."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


TASK_ID = "BabyAI-UnlockPickup-v0"
DEMO_BUDGETS = (200, 800, 2_000)
TRAIN_SEEDS = tuple(range(0, 2_500))
VALIDATION_SEEDS = tuple(range(3_000, 3_200))
MEMORY_SEEDS = tuple(range(5_000, 6_000))
EVALUATION_SEEDS = tuple(range(8_000, 8_200))
FINAL_HELDOUT_SEEDS = tuple(range(10_000, 10_200))

EXPECTED_VERSIONS = {
    "minigrid": "3.1.0",
    "gymnasium": "1.3.0",
    "torch": "2.5.1+cu121",
}

FORBIDDEN_POLICY_FIELDS = frozenset(
    {
        "agent_pos",
        "full_grid",
        "grid",
        "env_seed",
        "seed",
        "episode_id",
        "global_step",
        "bot_action",
        "bot_stack",
        "subgoal",
        "shortest_path",
        "verifier",
        "instrs",
        "oracle_helpful",
        "counterfactual_return",
        "future_success",
    }
)

ALLOWED_OBSERVATION_FIELDS = frozenset({"image", "direction", "mission"})


@dataclass(frozen=True)
class ControllerConfig:
    image_embedding_dim: int = 8
    mission_embedding_dim: int = 16
    direction_embedding_dim: int = 4
    action_embedding_dim: int = 8
    conv_channels: int = 32
    recurrent_dim: int = 128
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    train_seed: int = 260711


@dataclass(frozen=True)
class RetrievalConfig:
    chunk_length: int = 8
    opportunity_stride: int = 4
    first_action_disagreement_required: bool = True
    advantage_threshold: float = 0.05
    mission_mismatch_penalty: float = 4.0
    image_weight: float = 1.0
    direction_weight: float = 0.25
    hidden_weight: float = 0.25


def assert_disjoint_seed_splits() -> None:
    splits = {
        "train": set(TRAIN_SEEDS),
        "validation": set(VALIDATION_SEEDS),
        "memory": set(MEMORY_SEEDS),
        "evaluation": set(EVALUATION_SEEDS),
        "final_heldout": set(FINAL_HELDOUT_SEEDS),
    }
    for name, values in splits.items():
        for other_name, other_values in splits.items():
            if name >= other_name:
                continue
            overlap = values & other_values
            if overlap:
                raise RuntimeError(
                    f"seed split overlap between {name} and {other_name}: {sorted(overlap)[:5]}"
                )


def assert_policy_fields(fields: Mapping[str, Any]) -> None:
    names = set(fields)
    forbidden = names & FORBIDDEN_POLICY_FIELDS
    if forbidden:
        raise ValueError(f"forbidden policy fields: {sorted(forbidden)}")
    unknown = names - ALLOWED_OBSERVATION_FIELDS
    if unknown:
        raise ValueError(f"unknown policy observation fields: {sorted(unknown)}")


def assert_output_is_new(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_manifest() -> dict[str, Any]:
    packages = {}
    for name in ("minigrid", "gymnasium", "torch", "numpy"):
        packages[name] = importlib.metadata.version(name)
    for name, expected in EXPECTED_VERSIONS.items():
        if packages[name] != expected:
            raise RuntimeError(
                f"version mismatch for {name}: expected {expected}, got {packages[name]}"
            )
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    except ImportError:
        cuda_available = False
        device_name = "torch-unavailable"
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "task_id": TASK_ID,
        "controller_config": asdict(ControllerConfig()),
        "retrieval_config": asdict(RetrievalConfig()),
        "seed_splits": {
            "train": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
            "validation": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]],
            "memory": [MEMORY_SEEDS[0], MEMORY_SEEDS[-1]],
            "evaluation": [EVALUATION_SEEDS[0], EVALUATION_SEEDS[-1]],
            "final_heldout": [FINAL_HELDOUT_SEEDS[0], FINAL_HELDOUT_SEEDS[-1]],
        },
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


assert_disjoint_seed_splits()
