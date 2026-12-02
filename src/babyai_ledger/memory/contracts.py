"""Engineering contract for explicit semantic target binding."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENT_ROOT = PROJECT_ROOT / "docs" / "semantic_subgoal_memory_v5"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "semantic_subgoal_memory_v5"
ENGINEERING_ROOT = PROJECT_ROOT / "results" / "semantic_subgoal_memory_v5_engineering"
SOURCE_ROOT = PROJECT_ROOT / "src" / "babyai_ledger" / "memory"
CONTRACT = DOCUMENT_ROOT / "FORMAL_TRANSFER_GATE.md"
PROTOCOL = OUTPUT_ROOT / "protocol.json"
EXPERT_DEMONSTRATIONS = (
    PROJECT_ROOT
    / "results"
    / "semantic_subgoal_memory"
    / "source_demonstrations"
    / "demonstrations.npz"
)
RECOVERY_ROOT = PROJECT_ROOT / "results" / "semantic_subgoal_memory_v3_engineering_retry"
SOURCE_TASK = "BabyAI-OpenDoorsOrderN2-v0"
TARGET_TASK = "BabyAI-OpenDoorsOrderN4-v0"
ENGINEERING_SEEDS = tuple(range(97_010, 97_020))
TRAIN_SEEDS = tuple(range(104_000, 104_800))
SOURCE_VALIDATION_SEEDS = tuple(range(112_000, 112_200))
TARGET_DEVELOPMENT_SEEDS = tuple(range(106_000, 106_600))
TARGET_CONFIRMATION_SEEDS = tuple(range(108_000, 108_600))
COLOR_COUNT = 6
NO_TARGET = COLOR_COUNT
POLICIES = (
    "full_mission",
    "semantic_bound",
    "semantic_unbound",
    "toggle_counter",
    "static_first",
)
CHECKPOINT_POLICIES = ("full_mission", "semantic_bound")
SHARD_COUNT = 8


@dataclass(frozen=True)
class BindingConfig:
    navigation_dim: int = 128
    task_dim: int = 64
    target_embedding_dim: int = 16
    batch_size: int = 16
    expert_epochs: int = 50
    recovery_epochs: int = 12
    learning_rate: float = 3e-4
    recovery_learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    initial_binding_scale: float = 4.0
    train_seed: int = 260_716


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
        "v1_source_validation": set(range(105_000, 105_200)),
        "v2_source_validation": set(range(109_000, 109_200)),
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
        "schema": "explicit_target_binding_formal_contract_v5",
        "source_task": SOURCE_TASK,
        "target_task": TARGET_TASK,
        "config": asdict(BindingConfig()),
        "engineering_seeds": [ENGINEERING_SEEDS[0], ENGINEERING_SEEDS[-1]],
        "expert_training_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
        "formal_source_validation": [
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
        "policies": list(POLICIES),
        "checkpoint_policies": list(CHECKPOINT_POLICIES),
        "shard_count": SHARD_COUNT,
        "no_target_index": NO_TARGET,
    }


assert_seed_ledger()
