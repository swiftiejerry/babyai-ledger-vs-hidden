"""Train one frozen closed-loop latent-option configuration."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from babyai_ledger.options.contracts import (
    CONFIG_OPTIONS,
    DEMONSTRATIONS,
    DOCUMENT_ROOT,
    INITIAL_CONTROLLER,
    OUTPUT_ROOT,
    TrainingConfig,
    assert_frozen_inputs,
    assert_output_is_new,
    contract_dict,
    sha256,
    write_json,
)
from babyai_ledger.options.model import (
    LatentOptionModel,
    batch_objective,
    load_controller_payload,
    save_checkpoint,
)
from babyai_ledger.carrier.babyai_data import load_demonstrations
from babyai_ledger.carrier.train_controller import collate


CONTRACT_PATH = DOCUMENT_ROOT / "SEVENTY_TWO_HOUR_GATE.md"
MODEL_PATH = Path(__file__).with_name("model.py")
CONTRACTS_PATH = Path(__file__).with_name("contracts.py")


def set_determinism(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_hashes() -> dict:
    return {
        "contract": sha256(CONTRACT_PATH),
        "contracts": sha256(CONTRACTS_PATH),
        "model": sha256(MODEL_PATH),
        "trainer": sha256(Path(__file__)),
        "demonstrations": sha256(DEMONSTRATIONS),
        "initial_controller": sha256(INITIAL_CONTROLLER),
    }


def train_epoch(model, demonstrations, vocab, optimizer, config, device, rng):
    import torch

    model.train()
    order = list(range(len(demonstrations)))
    rng.shuffle(order)
    totals = {
        "loss": 0.0,
        "negative_log_likelihood": 0.0,
        "usage_kl": 0.0,
        "termination_rate_loss": 0.0,
        "diversity": 0.0,
        "mean_termination": 0.0,
    }
    usage = np.zeros(model.option_count, dtype=np.float64)
    total_steps = 0
    batches = 0
    for start in range(0, len(order), config.batch_size):
        selected = [
            demonstrations[index]
            for index in order[start : start + config.batch_size]
        ]
        batch = collate(selected, vocab, device)
        action_logits, high_logits, termination, _hidden = model(
            batch.images,
            batch.directions,
            batch.previous_actions,
            batch.mission_tokens,
            batch.mission_mask,
        )
        metrics = batch_objective(
            model,
            action_logits,
            high_logits,
            termination,
            batch.actions,
            batch.lengths,
        )
        optimizer.zero_grad(set_to_none=True)
        metrics["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        steps = int(metrics["steps"].item())
        for name in totals:
            totals[name] += float(metrics[name].detach().item()) * steps
        usage += metrics["usage"].detach().cpu().numpy() * steps
        total_steps += steps
        batches += 1
    if not total_steps:
        raise RuntimeError("training epoch contained no steps")
    return {
        **{name: value / total_steps for name, value in totals.items()},
        "usage": (usage / usage.sum()).tolist(),
        "steps": total_steps,
        "batches": batches,
    }


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIG_OPTIONS), required=True)
    args = parser.parse_args()
    assert_frozen_inputs()
    config = TrainingConfig()
    out_dir = OUTPUT_ROOT / "training" / args.config
    assert_output_is_new(out_dir)
    out_dir.mkdir(parents=True)
    set_determinism(config.train_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    controller, vocab, controller_payload = load_controller_payload(
        INITIAL_CONTROLLER, device
    )
    model = LatentOptionModel.build(
        controller,
        CONFIG_OPTIONS[args.config],
        config,
    ).to(device)
    demonstrations = load_demonstrations(
        DEMONSTRATIONS, limit=config.demonstration_budget
    )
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
            model,
            demonstrations,
            vocab,
            optimizer,
            config,
            device,
            rng,
        )
        history.append({"epoch": epoch + 1, **metrics})
        print(json.dumps(history[-1]))
    elapsed = time.time() - started
    checkpoint = out_dir / "model.pt"
    metadata = {
        "config_name": args.config,
        "device": device,
        "training_seconds": elapsed,
        "source_hashes": source_hashes(),
        "initial_controller_metadata": controller_payload.get("metadata", {}),
    }
    save_checkpoint(checkpoint, model, vocab, metadata)
    write_json(out_dir / "training_history.json", history)
    summary = {
        "schema": "closed_loop_latent_option_training_summary_v1",
        "config_name": args.config,
        "option_count": model.option_count,
        "device": device,
        "training_seconds": elapsed,
        "epochs": config.epochs,
        "final": history[-1],
        "checkpoint_sha256": sha256(checkpoint),
        "source_hashes": source_hashes(),
        "frozen_contract": contract_dict(),
        "new_environment_seeds_accessed": False,
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
