"""Closed-loop CNN-GRU controller with per-step semantic missions."""

from __future__ import annotations

import numpy as np

from babyai_ledger.carrier.contracts import ControllerConfig
from babyai_ledger.carrier.controller import MissionVocab


def build_model(vocab_size: int, config: ControllerConfig | None = None):
    import torch
    from torch import nn

    config = ControllerConfig() if config is None else config

    class SemanticController(nn.Module):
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
            self.mission_recurrent = nn.GRU(
                config.mission_embedding_dim,
                config.mission_embedding_dim,
                batch_first=True,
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

        def encode_flat_missions(self, mission_tokens, mission_mask):
            lengths = mission_mask.sum(dim=1).long()
            empty = lengths < 1
            embedded = self.mission_embedding(mission_tokens)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded,
                lengths.clamp_min(1).detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _output, hidden = self.mission_recurrent(packed)
            vectors = hidden[-1]
            return vectors.masked_fill(empty[:, None], 0.0)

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
            if mission_tokens.shape[:2] != (batch, steps):
                raise ValueError("mission tensor must have batch and step dimensions")
            width = mission_tokens.shape[2]
            mission_vectors = self.encode_flat_missions(
                mission_tokens.reshape(batch * steps, width),
                mission_mask.reshape(batch * steps, width),
            ).reshape(batch, steps, -1)
            objects = self.object_embedding(images[..., 0].long())
            colors = self.color_embedding(images[..., 1].long())
            states = self.state_embedding(images[..., 2].long())
            cells = torch.cat([objects, colors, states], dim=-1).permute(0, 1, 4, 2, 3)
            visual = self.visual(cells.reshape(batch * steps, cells.shape[2], 7, 7))
            visual = visual.reshape(batch, steps, -1)
            features = torch.cat(
                [
                    visual,
                    mission_vectors,
                    self.direction_embedding(directions.long()),
                    self.action_embedding(previous_actions.long()),
                ],
                dim=-1,
            )
            output, hidden = self.recurrent(features, hidden)
            return self.action_head(output), hidden

        def act(self, observation, previous_action, hidden, mission_tokens, mission_mask):
            import torch

            self.eval()
            with torch.no_grad():
                image = torch.as_tensor(
                    np.asarray(observation["image"]),
                    device=next(self.parameters()).device,
                )[None, None]
                direction = torch.as_tensor(
                    [[int(observation["direction"])]], device=image.device
                )
                previous = torch.as_tensor(
                    [[int(previous_action)]], device=image.device
                )
                logits, hidden = self.forward(
                    image,
                    direction,
                    previous,
                    mission_tokens[:, None],
                    mission_mask[:, None],
                    hidden,
                )
                return int(logits[0, 0].argmax().item()), hidden

    return SemanticController()


def save_checkpoint(path, model, vocab: MissionVocab, metadata: dict) -> None:
    import torch
    from dataclasses import asdict

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "config": asdict(model.config),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path, device: str):
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    vocab = MissionVocab.from_dict(payload["vocab"])
    config = ControllerConfig(**payload["config"])
    model = build_model(len(vocab.tokens), config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, vocab, payload["metadata"]
