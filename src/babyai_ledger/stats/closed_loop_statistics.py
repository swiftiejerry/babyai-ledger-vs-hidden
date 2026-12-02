"""Frozen seed-paired statistics for the BlockedUnlock closed-loop duel."""

from __future__ import annotations

import math

import numpy as np


RANDOM_SEED = 260711
MONTE_CARLO_DRAWS = 100_000


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda name: (p_values[name], name))
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for rank, name in enumerate(ordered):
        value = min(1.0, (count - rank) * float(p_values[name]))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def sign_flip_pvalues(
    differences: dict[str, np.ndarray],
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    names = list(differences)
    if not names:
        return {}
    values = np.stack([np.asarray(differences[name], dtype=np.float64) for name in names])
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("paired differences must be nonempty one-dimensional arrays")
    observed = values.mean(axis=1)
    exceedances = np.zeros(len(names), dtype=np.int64)
    rng = np.random.default_rng(seed)
    remaining = draws
    while remaining:
        batch = min(5_000, remaining)
        signs = rng.choice((-1.0, 1.0), size=(batch, values.shape[1]))
        sampled = signs @ values.T / values.shape[1]
        exceedances += np.sum(sampled >= observed[None, :], axis=0)
        remaining -= batch
    return {
        name: float((exceedances[index] + 1) / (draws + 1))
        for index, name in enumerate(names)
    }


def simultaneous_bootstrap_lower_bounds(
    differences: dict[str, np.ndarray],
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = RANDOM_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    names = list(differences)
    if not names:
        return {}
    values = np.stack([np.asarray(differences[name], dtype=np.float64) for name in names])
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("paired differences must be nonempty one-dimensional arrays")
    observed = values.mean(axis=1)
    maxima = np.empty(draws, dtype=np.float64)
    rng = np.random.default_rng(seed)
    offset = 0
    while offset < draws:
        batch = min(5_000, draws - offset)
        indices = rng.integers(0, values.shape[1], size=(batch, values.shape[1]))
        sampled = values[:, indices].mean(axis=2).T
        maxima[offset : offset + batch] = np.max(
            observed[None, :] - sampled, axis=1
        )
        offset += batch
    critical = float(np.quantile(maxima, 1.0 - alpha))
    return {
        name: float(observed[index] - critical)
        for index, name in enumerate(names)
    }


def exact_mcnemar_greater(learned_only: int, baseline_only: int) -> float:
    discordant = learned_only + baseline_only
    if discordant == 0:
        return 1.0
    probability = 0.0
    for successes in range(learned_only, discordant + 1):
        probability += math.comb(discordant, successes) * (0.5**discordant)
    return float(min(1.0, probability))


def wilson_lower(successes: int, total: int, z: float = 1.959963984540054) -> float:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive total")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    adjustment = z * math.sqrt(
        proportion * (1.0 - proportion) / total
        + z * z / (4.0 * total * total)
    )
    return float((center - adjustment) / denominator)


def summarize_policy(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot summarize an empty policy")
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "eligible_trigger_episodes": sum(row["eligible_triggers"] > 0 for row in rows),
        "intervention_episodes": sum(row["interventions"] > 0 for row in rows),
        "interventions": sum(row["interventions"] for row in rows),
        "abstentions": sum(row["abstentions"] for row in rows),
        "memory_reads": sum(row["memory_reads"] for row in rows),
        "skill_actions": sum(row["skill_actions"] for row in rows),
        "multistep_execution_episodes": sum(
            row["multistep_execution"] for row in rows
        ),
        "full_skill_or_success_during_skill_episodes": sum(
            row["full_skill_or_success_during_skill"] for row in rows
        ),
    }


def paired_duel_summary(
    by_policy: dict[str, list[dict]],
    method: str,
    contrast_policies: tuple[str, ...],
    transparent_policies: tuple[str, ...],
    mode: str,
) -> dict:
    if mode not in {"development", "final"}:
        raise ValueError(f"unsupported duel mode: {mode}")
    method_rows = by_policy[method]
    seeds = [int(row["seed"]) for row in method_rows]
    if len(seeds) != len(set(seeds)):
        raise RuntimeError("duplicate method seeds")
    for policy, rows in by_policy.items():
        if [int(row["seed"]) for row in rows] != seeds:
            raise RuntimeError(f"seed alignment mismatch for {policy}")

    metrics = {policy: summarize_policy(rows) for policy, rows in by_policy.items()}
    reward_differences = {}
    success_differences = {}
    raw_mcnemar = {}
    comparisons = {}
    for policy in contrast_policies:
        baseline_rows = by_policy[policy]
        reward = np.asarray(
            [left["reward"] - right["reward"] for left, right in zip(method_rows, baseline_rows)],
            dtype=np.float64,
        )
        success = np.asarray(
            [float(left["success"]) - float(right["success"]) for left, right in zip(method_rows, baseline_rows)],
            dtype=np.float64,
        )
        learned_only = int(
            sum(left["success"] and not right["success"] for left, right in zip(method_rows, baseline_rows))
        )
        baseline_only = int(
            sum(right["success"] and not left["success"] for left, right in zip(method_rows, baseline_rows))
        )
        reward_differences[policy] = reward
        success_differences[policy] = success
        raw_mcnemar[policy] = exact_mcnemar_greater(learned_only, baseline_only)
        comparisons[policy] = {
            "reward_difference": float(reward.mean()),
            "success_rate_difference": float(success.mean()),
            "learned_only_successes": learned_only,
            "baseline_only_successes": baseline_only,
            "discordant_pairs": learned_only + baseline_only,
        }

    raw_reward_p = sign_flip_pvalues(reward_differences)
    adjusted_reward_p = holm_adjust(raw_reward_p)
    adjusted_mcnemar = holm_adjust(raw_mcnemar)
    reward_lower = simultaneous_bootstrap_lower_bounds(
        reward_differences, seed=RANDOM_SEED + 1
    )
    success_lower = simultaneous_bootstrap_lower_bounds(
        success_differences, seed=RANDOM_SEED + 2
    )
    for policy in contrast_policies:
        comparisons[policy].update(
            {
                "reward_sign_flip_p": raw_reward_p[policy],
                "reward_holm_p": adjusted_reward_p[policy],
                "reward_simultaneous_lower95": reward_lower[policy],
                "mcnemar_greater_p": raw_mcnemar[policy],
                "mcnemar_holm_p": adjusted_mcnemar[policy],
                "success_simultaneous_lower95": success_lower[policy],
            }
        )

    best_transparent = sorted(
        transparent_policies,
        key=lambda policy: (
            -metrics[policy]["success_rate"],
            -metrics[policy]["mean_reward"],
            metrics[policy]["mean_steps"],
            policy,
        ),
    )[0]
    method_metrics = metrics[method]
    trigger_minimum = 10 if mode == "development" else 20
    multistep_minimum = 10 if mode == "development" else 20
    full_skill_minimum = 5 if mode == "development" else 10
    trigger_wilson_lower = wilson_lower(
        method_metrics["eligible_trigger_episodes"], len(method_rows)
    )
    maximum_intervention_share = (
        max(row["interventions"] for row in method_rows)
        / method_metrics["interventions"]
        if method_metrics["interventions"]
        else 1.0
    )

    contrast_pass = {}
    for policy in contrast_policies:
        comparison = comparisons[policy]
        reward_minimum = 0.005 if policy in {
            "learned_skill_1",
            "nearest_skill_8",
        } else 0.010
        contrast_pass[policy] = bool(
            comparison["reward_difference"] >= reward_minimum
            and comparison["reward_holm_p"] < 0.05
            and comparison["reward_simultaneous_lower95"] > 0.0
            and comparison["success_rate_difference"] >= 0.0
            and comparison["success_simultaneous_lower95"] > -0.03
        )
        comparison["required_reward_difference"] = reward_minimum
        comparison["gate_pass"] = contrast_pass[policy]

    execution_gate = {
        "eligible_trigger_episode_count": method_metrics["eligible_trigger_episodes"],
        "eligible_trigger_minimum": trigger_minimum,
        "eligible_trigger_wilson_lower95": trigger_wilson_lower,
        "eligible_trigger_wilson_pass": trigger_wilson_lower > 0.05,
        "multistep_execution_episode_count": method_metrics[
            "multistep_execution_episodes"
        ],
        "multistep_execution_minimum": multistep_minimum,
        "full_skill_or_success_during_skill_episode_count": method_metrics[
            "full_skill_or_success_during_skill_episodes"
        ],
        "full_skill_or_success_during_skill_minimum": full_skill_minimum,
        "maximum_intervention_share": maximum_intervention_share,
        "maximum_intervention_share_limit": 0.20,
    }
    execution_pass = bool(
        execution_gate["eligible_trigger_episode_count"] >= trigger_minimum
        and execution_gate["eligible_trigger_wilson_pass"]
        and execution_gate["multistep_execution_episode_count"] >= multistep_minimum
        and execution_gate["full_skill_or_success_during_skill_episode_count"]
        >= full_skill_minimum
        and maximum_intervention_share <= 0.20
    )
    all_pass = bool(all(contrast_pass.values()) and execution_pass)
    if mode == "development":
        verdict = (
            "GO_BLOCKED_UNLOCK_FINAL_HELDOUT_DUEL"
            if all_pass
            else "KILL_BLOCKED_UNLOCK_LEARNED_SKILL_ROUTE"
        )
    else:
        verdict = (
            "CONFIRM_BLOCKED_UNLOCK_LEARNED_SKILL_ROUTE"
            if all_pass
            else "KILL_BLOCKED_UNLOCK_FINAL_HELDOUT"
        )
    return {
        "verdict": verdict,
        "mode": mode,
        "method": method,
        "best_transparent_policy": best_transparent,
        "metrics": metrics,
        "comparisons": comparisons,
        "contrast_gate_pass": contrast_pass,
        "execution_gate": execution_gate,
        "execution_gate_pass": execution_pass,
        "all_gates_pass": all_pass,
        "statistical_contract": {
            "independent_unit": "environment_seed",
            "monte_carlo_draws": MONTE_CARLO_DRAWS,
            "random_seed": RANDOM_SEED,
            "multiplicity": (
                "Holm plus paired maximum-deviation bootstrap lower bounds"
            ),
        },
    }
