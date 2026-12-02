"""Frozen CNN-GRU behavior-cloning controller for BabyAI observations."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from babyai_ledger.carrier.contracts import ControllerConfig


TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(mission: str) -> list[str]:
    return TOKEN_RE.findall(mission.lower())


class MissionVocab:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, missions: Iterable[str]):
        words = sorted({word for mission in missions for word in tokenize(mission)})
        self.tokens = [self.PAD, self.UNK, *words]
        self.lookup = {token: index for index, token in enumerate(self.tokens)}

    def encode(self, mission: str) -> list[int]:
        return [self.lookup.get(word, 1) for word in tokenize(mission)]

    def to_dict(self) -> dict:
        return {"tokens": self.tokens}

    @classmethod
    def from_dict(cls, value: dict) -> "MissionVocab":
        instance = cls([])
        instance.tokens = list(value["tokens"])
        instance.lookup = {token: index for index, token in enumerate(instance.tokens)}
        return instance


def build_model(vocab_size: int, config: ControllerConfig | None = None):
    import torch
    from torch import nn

    config = ControllerConfig() if config is None else config

    class BabyAIController(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.object_embedding = nn.Embedding(16, config.image_embedding_dim)
            self.color_embedding = nn.Embedding(8, config.image_embedding_dim // 2)
            self.state_embedding = nn.Embedding(4, config.image_embedding_dim // 2)
            cell_dim = config.image_embedding_dim * 2
            self.visual = nn.Sequential(
                nn.Conv2d(cell_dim, config.conv_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(config.conv_channels, config.conv_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(config.conv_channels * 7 * 7, 128),
                nn.ReLU(),
            )
            self.mission_embedding = nn.Embedding(
                vocab_size, config.mission_embedding_dim, padding_idx=0
            )
            self.direction_embedding = nn.Embedding(4, config.direction_embedding_dim)
            self.action_embedding = nn.Embedding(8, config.action_embedding_dim)
            feature_dim = (
                128
                + config.mission_embedding_dim
                + config.direction_embedding_dim
                + config.action_embedding_dim
            )
            self.recurrent = nn.GRU(feature_dim, config.recurrent_dim, batch_first=True)
            self.action_head = nn.Linear(config.recurrent_dim, 7)

        def encode_mission(self, mission_tokens, mission_mask):
            embedded = self.mission_embedding(mission_tokens)
            weights = mission_mask.unsqueeze(-1).to(embedded.dtype)
            return (embedded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        def encode_step(self, images, directions, previous_actions, mission_vector):
            objects = self.object_embedding(images[..., 0].long())
            colors = self.color_embedding(images[..., 1].long())
            states = self.state_embedding(images[..., 2].long())
            cells = torch.cat([objects, colors, states], dim=-1).permute(0, 3, 1, 2)
            visual = self.visual(cells)
            return torch.cat(
                [
                    visual,
                    mission_vector,
                    self.direction_embedding(directions.long()),
                    self.action_embedding(previous_actions.long()),
                ],
                dim=-1,
            )

        def forward(
            self,
            images,
            directions,
            previous_actions,
            mission_tokens,
            mission_mask,
            hidden=None,
        ):
            batch, steps = images.shape[:2]
            mission_vector = self.encode_mission(mission_tokens, mission_mask)
            mission_sequence = mission_vector[:, None, :].expand(batch, steps, -1)
            flat = self.encode_step(
                images.reshape(batch * steps, 7, 7, 3),
                directions.reshape(batch * steps),
                previous_actions.reshape(batch * steps),
                mission_sequence.reshape(batch * steps, -1),
            ).reshape(batch, steps, -1)
            output, hidden = self.recurrent(flat, hidden)
            return self.action_head(output), hidden

        def act(self, observation, previous_action, hidden, mission_tokens, mission_mask):
            self.eval()
            with torch.no_grad():
                image = torch.as_tensor(
                    np.asarray(observation["image"]), device=next(self.parameters()).device
                )[None, None]
                direction = torch.as_tensor(
                    [int(observation["direction"])], device=image.device
                )[None]
                previous = torch.as_tensor([previous_action], device=image.device)[None]
                logits, hidden = self.forward(
                    image,
                    direction,
                    previous,
                    mission_tokens,
                    mission_mask,
                    hidden,
                )
                return int(torch.argmax(logits[0, 0]).item()), hidden

        def update_hidden_for_executed_action(
            self, observation, previous_action, hidden, mission_tokens, mission_mask
        ):
            _action, next_hidden = self.act(
                observation,
                previous_action,
                hidden,
                mission_tokens,
                mission_mask,
            )
            return next_hidden

    return BabyAIController()


def save_checkpoint(path: Path, model, vocab: MissionVocab, metadata: dict) -> None:
    import torch

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "config": asdict(model.config),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path: Path, device: str):
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    vocab = MissionVocab.from_dict(payload["vocab"])
    config = ControllerConfig(**payload["config"])
    model = build_model(len(vocab.tokens), config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, vocab, payload["metadata"]
