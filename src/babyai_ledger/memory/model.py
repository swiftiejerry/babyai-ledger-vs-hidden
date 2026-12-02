"""Dual-state controller with explicit target-color visual binding."""

from __future__ import annotations

import numpy as np

from babyai_ledger.memory.contracts import (
    BindingConfig,
    NO_TARGET,
)
from babyai_ledger.carrier.contracts import ControllerConfig
from babyai_ledger.carrier.controller import MissionVocab


DOOR_OBJECT_INDEX = 4
CLOSED_STATE = 1
TOGGLE_ACTION = 5
FRONT_CELL = (3, 5)


def build_model(
    vocab_size: int,
    controller_config: ControllerConfig | None = None,
    binding_config: BindingConfig | None = None,
):
    import torch
    from torch import nn
    from torch.nn import functional as F

    controller_config = (
        ControllerConfig() if controller_config is None else controller_config
    )
    binding_config = BindingConfig() if binding_config is None else binding_config

    class TargetBindingController(nn.Module):
        def __init__(self):
            super().__init__()
            self.controller_config = controller_config
            self.binding_config = binding_config
            self.object_embedding = nn.Embedding(
                16, controller_config.image_embedding_dim
            )
            self.color_embedding = nn.Embedding(
                8, controller_config.image_embedding_dim // 2
            )
            self.state_embedding = nn.Embedding(
                4, controller_config.image_embedding_dim // 2
            )
            cell_dim = controller_config.image_embedding_dim * 2 + 2
            self.visual = nn.Sequential(
                nn.Conv2d(
                    cell_dim,
                    controller_config.conv_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(),
                nn.Conv2d(
                    controller_config.conv_channels,
                    controller_config.conv_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(controller_config.conv_channels * 7 * 7, 128),
                nn.ReLU(),
            )
            self.mission_embedding = nn.Embedding(
                vocab_size,
                controller_config.mission_embedding_dim,
                padding_idx=0,
            )
            self.mission_recurrent = nn.GRU(
                controller_config.mission_embedding_dim,
                controller_config.mission_embedding_dim,
                batch_first=True,
            )
            self.target_embedding = nn.Embedding(
                NO_TARGET + 1,
                binding_config.target_embedding_dim,
                padding_idx=NO_TARGET,
            )
            self.direction_embedding = nn.Embedding(
                4, controller_config.direction_embedding_dim
            )
            self.action_embedding = nn.Embedding(
                8, controller_config.action_embedding_dim
            )
            navigation_input = (
                128
                + controller_config.direction_embedding_dim
                + controller_config.action_embedding_dim
            )
            self.navigation_recurrent = nn.GRUCell(
                navigation_input, binding_config.navigation_dim
            )
            self.task_recurrent = nn.GRUCell(
                binding_config.navigation_dim
                + controller_config.mission_embedding_dim
                + binding_config.target_embedding_dim,
                binding_config.task_dim,
            )
            self.action_head = nn.Linear(
                binding_config.navigation_dim + binding_config.task_dim, 7
            )
            initial_raw = np.log(np.exp(binding_config.initial_binding_scale) - 1.0)
            self.binding_scale_raw = nn.Parameter(
                torch.tensor(float(initial_raw), dtype=torch.float32)
            )

        @property
        def binding_scale(self):
            return F.softplus(self.binding_scale_raw)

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
            return hidden[-1].masked_fill(empty[:, None], 0.0)

        def target_channels(self, images, target_colors, binding_enabled):
            colors = images[..., 1].long()
            objects = images[..., 0].long()
            states = images[..., 2].long()
            active = (
                (target_colors != NO_TARGET) & binding_enabled.bool()
            )[:, :, None, None]
            match = (colors == target_colors[:, :, None, None]) & active
            closed_target = (
                match
                & (objects == DOOR_OBJECT_INDEX)
                & (states == CLOSED_STATE)
            )
            return torch.stack(
                [match.float(), closed_target.float()], dim=-1
            )

        def binding_bias(self, images, target_colors, binding_enabled):
            front = images[:, :, FRONT_CELL[0], FRONT_CELL[1]]
            is_closed_door = (
                (front[..., 0].long() == DOOR_OBJECT_INDEX)
                & (front[..., 2].long() == CLOSED_STATE)
            )
            active = (target_colors != NO_TARGET) & binding_enabled.bool()
            match = front[..., 1].long() == target_colors
            signed = torch.where(match, 1.0, -1.0)
            return signed * (is_closed_door & active).float() * self.binding_scale

        def forward(
            self,
            images,
            directions,
            previous_actions,
            mission_tokens,
            mission_mask,
            target_colors,
            binding_enabled,
            task_reset_mask,
            hidden=None,
        ):
            batch, steps = images.shape[:2]
            if target_colors.shape != (batch, steps):
                raise ValueError("target colors must have batch and step dimensions")
            width = mission_tokens.shape[2]
            mission_vectors = self.encode_flat_missions(
                mission_tokens.reshape(batch * steps, width),
                mission_mask.reshape(batch * steps, width),
            ).reshape(batch, steps, -1)
            objects = self.object_embedding(images[..., 0].long())
            colors = self.color_embedding(images[..., 1].long())
            states = self.state_embedding(images[..., 2].long())
            target_channels = self.target_channels(
                images, target_colors, binding_enabled
            )
            cells = torch.cat(
                [objects, colors, states, target_channels], dim=-1
            ).permute(0, 1, 4, 2, 3)
            visual = self.visual(
                cells.reshape(batch * steps, cells.shape[2], 7, 7)
            ).reshape(batch, steps, -1)
            target_vectors = self.target_embedding(target_colors.long())
            navigation_inputs = torch.cat(
                [
                    visual,
                    self.direction_embedding(directions.long()),
                    self.action_embedding(previous_actions.long()),
                ],
                dim=-1,
            )
            if hidden is None:
                navigation_hidden = visual.new_zeros(
                    (batch, self.binding_config.navigation_dim)
                )
                task_hidden = visual.new_zeros(
                    (batch, self.binding_config.task_dim)
                )
            else:
                navigation_hidden, task_hidden = hidden
            logits = []
            for step in range(steps):
                navigation_hidden = self.navigation_recurrent(
                    navigation_inputs[:, step], navigation_hidden
                )
                reset = task_reset_mask[:, step].bool()
                task_hidden = task_hidden.masked_fill(reset[:, None], 0.0)
                task_hidden = self.task_recurrent(
                    torch.cat(
                        [
                            navigation_hidden,
                            mission_vectors[:, step],
                            target_vectors[:, step],
                        ],
                        dim=-1,
                    ),
                    task_hidden,
                )
                step_logits = self.action_head(
                    torch.cat([navigation_hidden, task_hidden], dim=-1)
                )
                logits.append(step_logits)
            logits = torch.stack(logits, dim=1)
            logits[:, :, TOGGLE_ACTION] += self.binding_bias(
                images, target_colors, binding_enabled
            )
            return logits, (navigation_hidden, task_hidden)

        def act(
            self,
            observation,
            previous_action,
            hidden,
            mission_tokens,
            mission_mask,
            target_color,
            binding_enabled,
            reset_task=False,
        ):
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
                target = torch.as_tensor(
                    [[int(target_color)]], device=image.device
                )
                enabled = torch.as_tensor(
                    [[bool(binding_enabled)]], device=image.device
                )
                reset = torch.as_tensor(
                    [[bool(reset_task)]], device=image.device
                )
                logits, hidden = self.forward(
                    image,
                    direction,
                    previous,
                    mission_tokens[:, None],
                    mission_mask[:, None],
                    target,
                    enabled,
                    reset,
                    hidden,
                )
                return int(logits[0, 0].argmax().item()), hidden, logits[0, 0]

    return TargetBindingController()


def save_checkpoint(path, model, vocab: MissionVocab, metadata: dict) -> None:
    import torch
    from dataclasses import asdict

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "controller_config": asdict(model.controller_config),
            "binding_config": asdict(model.binding_config),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path, device: str):
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    vocab = MissionVocab.from_dict(payload["vocab"])
    controller_config = ControllerConfig(**payload["controller_config"])
    binding_config = BindingConfig(**payload["binding_config"])
    model = build_model(len(vocab.tokens), controller_config, binding_config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, vocab, payload["metadata"]
