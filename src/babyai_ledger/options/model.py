"""Differentiable observation-conditioned latent-option HMM."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from babyai_ledger.options.contracts import TrainingConfig
from babyai_ledger.carrier.contracts import ControllerConfig
from babyai_ledger.carrier.controller import MissionVocab, build_model


def _torch():
    import torch

    return torch


def load_controller_payload(path, device):
    torch = _torch()
    payload = torch.load(path, map_location=device, weights_only=False)
    vocab = MissionVocab.from_dict(payload["vocab"])
    controller_config = ControllerConfig(**payload["config"])
    controller = build_model(len(vocab.tokens), controller_config).to(device)
    controller.load_state_dict(payload["state_dict"])
    return controller, vocab, payload


class LatentOptionModel:
    """Factory wrapper returning a torch module without importing torch at module load."""

    @staticmethod
    def build(controller, option_count: int, training_config: TrainingConfig):
        torch = _torch()
        nn = torch.nn

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                if option_count < 1:
                    raise ValueError("option_count must be positive")
                self.option_count = int(option_count)
                self.training_config = training_config
                self.controller_config = controller.config
                self.object_embedding = controller.object_embedding
                self.color_embedding = controller.color_embedding
                self.state_embedding = controller.state_embedding
                self.visual = controller.visual
                self.mission_embedding = controller.mission_embedding
                self.direction_embedding = controller.direction_embedding
                self.action_embedding = controller.action_embedding
                self.recurrent = controller.recurrent
                recurrent_dim = int(controller.config.recurrent_dim)
                action_count = int(controller.action_head.out_features)
                generator = torch.Generator(device="cpu")
                generator.manual_seed(training_config.train_seed + option_count)
                base_weight = controller.action_head.weight.detach().cpu()
                base_bias = controller.action_head.bias.detach().cpu()
                noise = torch.randn(
                    (option_count, action_count, recurrent_dim), generator=generator
                ) * training_config.action_head_noise
                bias_noise = torch.randn(
                    (option_count, action_count), generator=generator
                ) * training_config.action_head_noise
                if option_count == 1:
                    noise.zero_()
                    bias_noise.zero_()
                self.option_action_weight = nn.Parameter(
                    base_weight.unsqueeze(0).repeat(option_count, 1, 1) + noise
                )
                self.option_action_bias = nn.Parameter(
                    base_bias.unsqueeze(0).repeat(option_count, 1) + bias_noise
                )
                self.high_level_head = nn.Linear(recurrent_dim, option_count)
                self.termination_head = nn.Linear(recurrent_dim, option_count)
                nn.init.zeros_(self.high_level_head.weight)
                nn.init.zeros_(self.high_level_head.bias)
                nn.init.zeros_(self.termination_head.weight)
                initial_termination = training_config.target_termination_rate
                termination_bias = math.log(
                    initial_termination / (1.0 - initial_termination)
                )
                nn.init.constant_(self.termination_head.bias, termination_bias)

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

            def encode_sequence(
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
                return output, hidden

            def heads(self, encoded):
                action_logits = torch.einsum(
                    "bth,kah->btka", encoded, self.option_action_weight
                ) + self.option_action_bias[None, None]
                high_logits = self.high_level_head(encoded)
                termination = torch.sigmoid(self.termination_head(encoded)).clamp(
                    self.training_config.termination_minimum,
                    self.training_config.termination_maximum,
                )
                return action_logits, high_logits, termination

            def forward(
                self,
                images,
                directions,
                previous_actions,
                mission_tokens,
                mission_mask,
                hidden=None,
            ):
                encoded, hidden = self.encode_sequence(
                    images,
                    directions,
                    previous_actions,
                    mission_tokens,
                    mission_mask,
                    hidden,
                )
                return (*self.heads(encoded), hidden)

            def encode_observation(
                self,
                observation,
                previous_action,
                hidden,
                mission_tokens,
                mission_mask,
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
                    encoded, hidden = self.encode_sequence(
                        image,
                        direction,
                        previous,
                        mission_tokens,
                        mission_mask,
                        hidden,
                    )
                    action, high, termination = self.heads(encoded)
                    return (
                        action[0, 0],
                        high[0, 0],
                        termination[0, 0],
                        hidden,
                    )

            def metadata(self):
                return {
                    "schema": "closed_loop_latent_option_model_v1",
                    "option_count": self.option_count,
                    "training_config": asdict(self.training_config),
                    "controller_config": asdict(self.controller_config),
                }

        return Module()


def forward_backward(action_logits, high_logits, termination, actions, length: int):
    """Return exact log likelihood and smoothed option posterior for one sequence."""
    torch = _torch()
    if length < 1:
        raise ValueError("sequence length must be positive")
    action_logits = action_logits[:length]
    high_logits = high_logits[:length]
    termination = termination[:length]
    actions = actions[:length]
    option_count = action_logits.shape[1]
    action_log_probs = torch.log_softmax(action_logits, dim=-1)
    high_log_probs = torch.log_softmax(high_logits, dim=-1)
    emissions = action_log_probs.gather(
        -1,
        actions[:, None, None].expand(length, option_count, 1),
    ).squeeze(-1)
    alphas = [high_log_probs[0] + emissions[0]]
    transitions = []
    identity = torch.eye(option_count, device=action_logits.device)
    for step in range(1, length):
        beta_previous = termination[step]
        high_probability = high_log_probs[step].exp()
        transition = (
            (1.0 - beta_previous)[:, None] * identity
            + beta_previous[:, None] * high_probability[None, :]
        ).clamp_min(1e-12)
        transitions.append(transition.log())
        alphas.append(
            torch.logsumexp(alphas[-1][:, None] + transitions[-1], dim=0)
            + emissions[step]
        )
    log_likelihood = torch.logsumexp(alphas[-1], dim=0)
    backwards = [None] * length
    backwards[-1] = torch.zeros_like(alphas[-1])
    for step in range(length - 2, -1, -1):
        backwards[step] = torch.logsumexp(
            transitions[step]
            + emissions[step + 1][None, :]
            + backwards[step + 1][None, :],
            dim=1,
        )
    posterior = torch.stack(
        [
            torch.softmax(alphas[step] + backwards[step], dim=-1)
            for step in range(length)
        ]
    )
    return log_likelihood, posterior


def batched_forward_backward(
    action_logits,
    high_logits,
    termination,
    actions,
    lengths,
):
    """Exact padded-batch forward-backward with per-sequence termination masks."""
    torch = _torch()
    batch, steps, option_count = high_logits.shape
    if action_logits.shape[:3] != (batch, steps, option_count):
        raise ValueError("action/high-level shape mismatch")
    if actions.shape != (batch, steps) or lengths.shape != (batch,):
        raise ValueError("action/length shape mismatch")
    if bool((lengths < 1).any()) or bool((lengths > steps).any()):
        raise ValueError("lengths must be within the padded sequence")
    action_log_probs = torch.log_softmax(action_logits, dim=-1)
    high_log_probs = torch.log_softmax(high_logits, dim=-1)
    emissions = action_log_probs.gather(
        -1,
        actions[:, :, None, None].expand(batch, steps, option_count, 1),
    ).squeeze(-1)
    identity = torch.eye(option_count, device=action_logits.device)[None]
    alpha = high_log_probs[:, 0] + emissions[:, 0]
    alphas = [alpha]
    transition_logs = []
    for step in range(1, steps):
        terminate = termination[:, step]
        high_probability = high_log_probs[:, step].exp()
        transition = (
            (1.0 - terminate)[:, :, None] * identity
            + terminate[:, :, None] * high_probability[:, None, :]
        ).clamp_min(1e-12)
        transition_log = transition.log()
        transition_logs.append(transition_log)
        candidate = (
            torch.logsumexp(alpha[:, :, None] + transition_log, dim=1)
            + emissions[:, step]
        )
        active = (lengths > step)[:, None]
        alpha = torch.where(active, candidate, alpha)
        alphas.append(alpha)
    log_likelihoods = torch.logsumexp(alpha, dim=-1)

    backward = torch.zeros_like(alpha)
    backwards_reversed = [backward]
    for step in range(steps - 2, -1, -1):
        candidate = torch.logsumexp(
            transition_logs[step]
            + emissions[:, step + 1][:, None, :]
            + backward[:, None, :],
            dim=2,
        )
        has_next = (lengths > step + 1)[:, None]
        backward = torch.where(has_next, candidate, torch.zeros_like(candidate))
        backwards_reversed.append(backward)
    backwards = list(reversed(backwards_reversed))
    posterior = torch.softmax(
        torch.stack(alphas, dim=1) + torch.stack(backwards, dim=1),
        dim=-1,
    )
    valid = torch.arange(steps, device=lengths.device)[None] < lengths[:, None]
    return log_likelihoods, posterior, valid


def option_diversity_penalty(weight):
    torch = _torch()
    option_count = weight.shape[0]
    if option_count == 1:
        return weight.new_zeros(())
    flattened = weight.reshape(option_count, -1)
    centered = flattened - flattened.mean(dim=0, keepdim=True)
    norms = centered.norm(dim=1, keepdim=True)
    normalized = centered / norms.clamp_min(1e-8)
    similarity = normalized @ normalized.T
    mask = ~torch.eye(option_count, dtype=torch.bool, device=weight.device)
    collapsed = (norms.squeeze(-1) < 1e-8).all()
    return torch.where(
        collapsed,
        weight.new_ones(()),
        similarity[mask].square().mean(),
    )


def batch_objective(
    model,
    action_logits,
    high_logits,
    termination,
    actions,
    lengths,
):
    torch = _torch()
    log_likelihoods, posterior, valid = batched_forward_backward(
        action_logits,
        high_logits,
        termination,
        actions,
        lengths,
    )
    total_steps = lengths.sum().to(action_logits.dtype)
    negative_log_likelihood = -log_likelihoods.sum() / total_steps
    if model.option_count == 1:
        usage_kl = negative_log_likelihood.new_zeros(())
        termination_rate_loss = negative_log_likelihood.new_zeros(())
        diversity = negative_log_likelihood.new_zeros(())
        mean_termination = negative_log_likelihood.new_tensor(1.0)
        usage = negative_log_likelihood.new_ones(1)
    else:
        usage_counts = (posterior * valid[:, :, None]).sum(dim=(0, 1))
        usage = usage_counts / usage_counts.sum().clamp_min(1e-8)
        usage_kl = (usage * (usage.clamp_min(1e-8).log() + math.log(model.option_count))).sum()
        transition_valid = valid[:, 1:]
        expected_termination = (
            posterior[:, :-1].detach() * termination[:, 1:]
        ).sum(dim=-1)
        mean_termination = expected_termination[transition_valid].mean()
        termination_rate_loss = (
            mean_termination - model.training_config.target_termination_rate
        ).square()
        diversity = option_diversity_penalty(model.option_action_weight)
    loss = (
        negative_log_likelihood
        + model.training_config.usage_kl_weight * usage_kl
        + model.training_config.termination_rate_weight * termination_rate_loss
        + model.training_config.diversity_weight * diversity
    )
    return {
        "loss": loss,
        "negative_log_likelihood": negative_log_likelihood,
        "usage_kl": usage_kl,
        "termination_rate_loss": termination_rate_loss,
        "diversity": diversity,
        "mean_termination": mean_termination,
        "usage": usage,
        "steps": total_steps,
    }


def save_checkpoint(path, model, vocab, metadata):
    torch = _torch()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "metadata": {**model.metadata(), **metadata},
        },
        path,
    )


def load_checkpoint(path, device):
    torch = _torch()
    payload = torch.load(path, map_location=device, weights_only=False)
    metadata = payload["metadata"]
    if metadata["schema"] != "closed_loop_latent_option_model_v1":
        raise ValueError("unsupported latent-option checkpoint schema")
    controller_config = ControllerConfig(**metadata["controller_config"])
    dummy_controller = build_model(
        len(payload["vocab"]["tokens"]), controller_config
    ).to(device)
    model = LatentOptionModel.build(
        dummy_controller,
        int(metadata["option_count"]),
        TrainingConfig(**metadata["training_config"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    vocab = MissionVocab.from_dict(payload["vocab"])
    model.eval()
    return model, vocab, metadata
