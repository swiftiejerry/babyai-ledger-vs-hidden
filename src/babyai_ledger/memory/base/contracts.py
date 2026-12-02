"""Frozen contracts for semantic subgoal memory."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DOCUMENT_ROOT = PROJECT_ROOT / "docs" / "semantic_subgoal_memory"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "semantic_subgoal_memory"
SOURCE_ROOT = PROJECT_ROOT / "experiments" / "semantic_subgoal_memory"
CONTRACT = DOCUMENT_ROOT / "TRANSFER_GATE.md"
PROTOCOL = OUTPUT_ROOT / "protocol.json"
SOURCE_TASK = "BabyAI-OpenDoorsOrderN2-v0"
TARGET_TASK = "BabyAI-OpenDoorsOrderN4-v0"
ENGINEERING_SEEDS = tuple(range(97_000, 97_020))
TRAIN_SEEDS = tuple(range(104_000, 104_800))
SOURCE_VALIDATION_SEEDS = tuple(range(105_000, 105_200))
TARGET_DEVELOPMENT_SEEDS = tuple(range(106_000, 106_600))
TARGET_CONFIRMATION_SEEDS = tuple(range(108_000, 108_600))
POLICIES = ("full_mission", "semantic_fact", "toggle_counter", "static_first")
SHARD_COUNT = 8


@dataclass(frozen=True)
class TrainingConfig:
    demonstration_budget: int = 800
    epochs: int = 35
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    hidden_dim: int = 128
    train_seed: int = 260_712
    source_success_minimum: float = 0.75


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def assert_output_is_new(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")


def assert_seed_ledger() -> None:
    splits = {
        "engineering": set(ENGINEERING_SEEDS),
        "train": set(TRAIN_SEEDS),
        "source_validation": set(SOURCE_VALIDATION_SEEDS),
        "target_development": set(TARGET_DEVELOPMENT_SEEDS),
        "target_confirmation": set(TARGET_CONFIRMATION_SEEDS),
        "order_representation": set(range(96_000, 96_400)),
        "hierarchical_development": set(range(92_000, 92_400)),
        "hierarchical_confirmation": set(range(94_000, 94_400)),
    }
    names = tuple(splits)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            if splits[name] & splits[other]:
                raise RuntimeError(f"seed overlap: {name}/{other}")


def contract_dict() -> dict:
    return {
        "schema": "semantic_subgoal_memory_contract_v1",
        "source_task": SOURCE_TASK,
        "target_task": TARGET_TASK,
        "training": asdict(TrainingConfig()),
        "seeds": {
            "engineering": [ENGINEERING_SEEDS[0], ENGINEERING_SEEDS[-1]],
            "train": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
            "source_validation": [
                SOURCE_VALIDATION_SEEDS[0],
                SOURCE_VALIDATION_SEEDS[-1],
            ],
            "target_development": [
                TARGET_DEVELOPMENT_SEEDS[0],
                TARGET_DEVELOPMENT_SEEDS[-1],
            ],
            "target_confirmation": [
                TARGET_CONFIRMATION_SEEDS[0],
                TARGET_CONFIRMATION_SEEDS[-1],
            ],
        },
        "policies": list(POLICIES),
        "shard_count": SHARD_COUNT,
    }


assert_seed_ledger()
