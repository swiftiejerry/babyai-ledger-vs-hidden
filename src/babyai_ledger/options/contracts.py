"""Frozen contracts for the 72-hour closed-loop latent-option gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "latent_option_72h"
DOCUMENT_ROOT = PROJECT_ROOT / "docs" / "latent_option_72h"
DEMONSTRATIONS = (
    PROJECT_ROOT
    / "results"
    / "blocked_unlock_skill_preflight"
    / "bot_demos_2000"
    / "demonstrations.npz"
)
INITIAL_CONTROLLER = (
    PROJECT_ROOT
    / "results"
    / "blocked_unlock_skill_preflight"
    / "controller_budget_800"
    / "controller.pt"
)
EXPECTED_DEMONSTRATION_SHA256 = (
    "a47c4dcab95d4141eaa061027e7558a3c3df94ff47949abea81f2d16e89cc2af"
)
EXPECTED_CONTROLLER_SHA256 = (
    "bffabbf232108d07bf4ea74025937f422ec0249800e4f4409560aa165a13ffda"
)

ENGINEERING_SEEDS = tuple(range(81_000, 81_020))
DEVELOPMENT_SEEDS = tuple(range(82_000, 82_400))
RESERVED_TRANSFER_SEEDS = tuple(range(84_000, 84_400))
CONFIRMATION_SEEDS = tuple(range(86_000, 86_400))
RESERVED_REPLICATION_SEEDS = tuple(range(88_000, 88_400))

CONFIG_OPTIONS = {
    "flat_k1": 1,
    "latent_k4": 4,
    "latent_k6": 6,
    "latent_k8": 8,
}
CONFIG_ORDER = tuple(CONFIG_OPTIONS)
TRAIN_SEED = 260_712
MODEL_SELECTION_ORDER = ("success_difference", "reward_difference", "smaller_k")


@dataclass(frozen=True)
class TrainingConfig:
    demonstration_budget: int = 800
    hidden_dim: int = 128
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    usage_kl_weight: float = 0.01
    termination_rate_weight: float = 0.01
    diversity_weight: float = 0.001
    target_termination_rate: float = 0.125
    termination_minimum: float = 0.02
    termination_maximum: float = 0.98
    action_head_noise: float = 1e-3
    train_seed: int = TRAIN_SEED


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


def assert_frozen_inputs() -> None:
    if sha256(DEMONSTRATIONS) != EXPECTED_DEMONSTRATION_SHA256:
        raise RuntimeError("demonstration SHA-256 mismatch")
    if sha256(INITIAL_CONTROLLER) != EXPECTED_CONTROLLER_SHA256:
        raise RuntimeError("initial controller SHA-256 mismatch")


def assert_seed_ledger() -> None:
    splits = {
        "engineering": set(ENGINEERING_SEEDS),
        "development": set(DEVELOPMENT_SEEDS),
        "reserved_transfer": set(RESERVED_TRANSFER_SEEDS),
        "confirmation": set(CONFIRMATION_SEEDS),
        "reserved_replication": set(RESERVED_REPLICATION_SEEDS),
        "stateful_phase_a": set(range(59_000, 59_400)),
        "blocked_replication": set(range(70_000, 70_400)),
        "factual_logging": set(range(80_000, 80_800)),
        "blocked_final": set(range(30_000, 30_200)),
        "keycorridor_final": set(range(50_000, 50_200)),
        "keycorridor_task_local_final": set(range(54_000, 54_200)),
    }
    names = sorted(splits)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            overlap = splits[name] & splits[other]
            if overlap:
                raise RuntimeError(
                    f"seed overlap {name}/{other}: {sorted(overlap)[:5]}"
                )


def contract_dict() -> dict:
    return {
        "schema": "closed_loop_latent_option_contract_v1",
        "training": asdict(TrainingConfig()),
        "config_options": CONFIG_OPTIONS,
        "config_order": list(CONFIG_ORDER),
        "model_selection_order": list(MODEL_SELECTION_ORDER),
        "seeds": {
            "engineering": [ENGINEERING_SEEDS[0], ENGINEERING_SEEDS[-1]],
            "development": [DEVELOPMENT_SEEDS[0], DEVELOPMENT_SEEDS[-1]],
            "reserved_transfer": [
                RESERVED_TRANSFER_SEEDS[0],
                RESERVED_TRANSFER_SEEDS[-1],
            ],
            "confirmation": [CONFIRMATION_SEEDS[0], CONFIRMATION_SEEDS[-1]],
            "reserved_replication": [
                RESERVED_REPLICATION_SEEDS[0],
                RESERVED_REPLICATION_SEEDS[-1],
            ],
        },
        "hashes": {
            "demonstrations": EXPECTED_DEMONSTRATION_SHA256,
            "initial_controller": EXPECTED_CONTROLLER_SHA256,
        },
    }


assert_seed_ledger()

