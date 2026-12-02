"""Frozen paired statistics for explicit target-binding transfer."""

from __future__ import annotations

from collections import Counter

import numpy as np

from babyai_ledger.stats.closed_loop_statistics import (
    exact_mcnemar_greater,
    sign_flip_pvalues,
    simultaneous_bootstrap_lower_bounds,
)
from babyai_ledger.memory.contracts import POLICIES


MODES = ("single", "before", "after")
SOURCE_CONTRASTS = ("full_mission", "semantic_unbound", "static_first")
TARGET_CONTRASTS = (
    "full_mission",
    "semantic_unbound",
    "static_first",
    "toggle_counter",
)
SOURCE_SUCCESS_MINIMUMS = {
    "full_mission": 0.05,
    "semantic_unbound": 0.10,
    "static_first": 0.10,
}
SOURCE_REWARD_MINIMUMS = {
    "full_mission": 0.02,
    "semantic_unbound": 0.05,
    "static_first": 0.05,
}
TARGET_SUCCESS_MINIMUMS = {
    "full_mission": 0.05,
    "semantic_unbound": 0.10,
    "static_first": 0.10,
    "toggle_counter": 0.03,
}
TARGET_REWARD_MINIMUMS = {
    "full_mission": 0.02,
    "semantic_unbound": 0.05,
    "static_first": 0.05,
    "toggle_counter": 0.01,
}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot summarize empty rows")
    mode_counts = Counter(row["instruction_mode"] for row in rows)
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "tracker_writes": int(sum(row["tracker_writes"] for row in rows)),
        "tracker_write_episodes": int(
            sum(row["tracker_writes"] > 0 for row in rows)
        ),
        "invalid_fact_writes": int(
            sum(row["invalid_fact_writes"] for row in rows)
        ),
        "mode_counts": dict(sorted(mode_counts.items())),
        "per_mode": {
            mode: {
                "episodes": len(selected),
                "success_rate": float(np.mean([row["success"] for row in selected])),
                "mean_reward": float(np.mean([row["reward"] for row in selected])),
                "mean_steps": float(np.mean([row["steps"] for row in selected])),
            }
            for mode in MODES
            for selected in [[row for row in rows if row["instruction_mode"] == mode]]
            if selected
        },
    }


def _aligned(by_policy: dict[str, list[dict]]) -> None:
    if set(by_policy) != set(POLICIES):
        raise ValueError(f"unexpected policies: {sorted(by_policy)}")
    expected = None
    for policy, rows in by_policy.items():
        identity = [
            (int(row["seed"]), row["mission"], row["instruction_mode"])
            for row in rows
        ]
        if len(identity) != len(set(seed for seed, _mission, _mode in identity)):
            raise RuntimeError(f"duplicate seeds for {policy}")
        if expected is None:
            expected = identity
        elif identity != expected:
            raise RuntimeError(f"paired alignment mismatch for {policy}")


def _subset(rows: list[dict], modes: set[str]) -> list[dict]:
    return [row for row in rows if row["instruction_mode"] in modes]


def _arrays(method_rows: list[dict], baseline_rows: list[dict]):
    success = np.asarray(
        [
            float(method["success"]) - float(baseline["success"])
            for method, baseline in zip(method_rows, baseline_rows)
        ],
        dtype=np.float64,
    )
    reward = np.asarray(
        [
            float(method["reward"]) - float(baseline["reward"])
            for method, baseline in zip(method_rows, baseline_rows)
        ],
        dtype=np.float64,
    )
    method_only = int(
        sum(
            method["success"] and not baseline["success"]
            for method, baseline in zip(method_rows, baseline_rows)
        )
    )
    baseline_only = int(
        sum(
            baseline["success"] and not method["success"]
            for method, baseline in zip(method_rows, baseline_rows)
        )
    )
    return success, reward, method_only, baseline_only


def _comparisons(
    sequential: dict[str, list[dict]],
    contrasts: tuple[str, ...],
    success_minimums: dict[str, float],
    reward_minimums: dict[str, float],
    seed: int,
) -> tuple[dict, dict, dict]:
    method_rows = sequential["semantic_bound"]
    success_arrays = {}
    reward_arrays = {}
    discordant = {}
    for baseline in contrasts:
        success, reward, method_only, baseline_only = _arrays(
            method_rows, sequential[baseline]
        )
        success_arrays[baseline] = success
        reward_arrays[baseline] = reward
        discordant[baseline] = (method_only, baseline_only)
    success_lower = simultaneous_bootstrap_lower_bounds(
        success_arrays, seed=seed
    )
    reward_lower = simultaneous_bootstrap_lower_bounds(
        reward_arrays, seed=seed + 1
    )
    reward_p = sign_flip_pvalues(reward_arrays, seed=seed + 2)
    comparisons = {}
    standalone = {}
    for baseline in contrasts:
        method_only, baseline_only = discordant[baseline]
        row = {
            "episodes": len(method_rows),
            "success_difference": float(success_arrays[baseline].mean()),
            "required_success_difference": success_minimums[baseline],
            "success_simultaneous_lower95": success_lower[baseline],
            "method_only_successes": method_only,
            "baseline_only_successes": baseline_only,
            "mcnemar_greater_p": exact_mcnemar_greater(
                method_only, baseline_only
            ),
            "reward_difference": float(reward_arrays[baseline].mean()),
            "required_reward_difference": reward_minimums[baseline],
            "reward_simultaneous_lower95": reward_lower[baseline],
            "reward_sign_flip_p": reward_p[baseline],
        }
        passed = bool(
            row["success_difference"] >= success_minimums[baseline]
            and row["success_simultaneous_lower95"] > 0
            and row["mcnemar_greater_p"] < 0.05
            and row["reward_difference"] >= reward_minimums[baseline]
            and row["reward_simultaneous_lower95"] > 0
            and row["reward_sign_flip_p"] < 0.05
        )
        row["standalone_gate_pass"] = passed
        comparisons[baseline] = row
        standalone[baseline] = passed
    fixed_sequence = {}
    sequence_open = True
    for baseline in contrasts:
        effective = bool(sequence_open and standalone[baseline])
        fixed_sequence[baseline] = effective
        sequence_open = effective
    return comparisons, standalone, fixed_sequence


def _write_gate(rows: list[dict], minimum_episodes: int) -> tuple[dict, bool]:
    writes = int(sum(row["tracker_writes"] for row in rows))
    episodes = int(sum(row["tracker_writes"] > 0 for row in rows))
    maximum_share = (
        max(row["tracker_writes"] for row in rows) / writes if writes else 1.0
    )
    invalid = int(sum(row["invalid_fact_writes"] for row in rows))
    gate = {
        "writes": writes,
        "write_episodes": episodes,
        "minimum_write_episodes": minimum_episodes,
        "maximum_single_seed_share": maximum_share,
        "maximum_allowed_share": 0.02,
        "invalid_fact_writes": invalid,
    }
    passed = bool(
        writes >= minimum_episodes
        and episodes >= minimum_episodes
        and maximum_share <= 0.02
        and invalid == 0
    )
    gate["pass"] = passed
    return gate, passed


def source_gate_summary(by_policy: dict[str, list[dict]]) -> dict:
    _aligned(by_policy)
    metrics = {policy: summarize(rows) for policy, rows in by_policy.items()}
    sequential = {
        policy: _subset(rows, {"before", "after"})
        for policy, rows in by_policy.items()
    }
    _aligned(sequential)
    comparisons, standalone, fixed_sequence = _comparisons(
        sequential,
        SOURCE_CONTRASTS,
        SOURCE_SUCCESS_MINIMUMS,
        SOURCE_REWARD_MINIMUMS,
        seed=275_001,
    )
    toggle_success = (
        metrics["semantic_bound"]["success_rate"]
        - metrics["toggle_counter"]["success_rate"]
    )
    toggle_reward = (
        metrics["semantic_bound"]["mean_reward"]
        - metrics["toggle_counter"]["mean_reward"]
    )
    toggle_gate = bool(toggle_success >= -0.02 and toggle_reward >= -0.01)
    single_difference = (
        metrics["semantic_bound"]["per_mode"]["single"]["success_rate"]
        - metrics["full_mission"]["per_mode"]["single"]["success_rate"]
    )
    single_gate = bool(single_difference >= -0.02)
    write_gate, writes_pass = _write_gate(by_policy["semantic_bound"], 100)
    absolute_gate = metrics["semantic_bound"]["success_rate"] >= 0.80
    all_pass = bool(
        absolute_gate
        and all(fixed_sequence.values())
        and toggle_gate
        and single_gate
        and writes_pass
    )
    return {
        "schema": "explicit_target_binding_source_gate_v5",
        "verdict": (
            "GO_EXPLICIT_BINDING_TARGET_DEVELOPMENT"
            if all_pass
            else "KILL_EXPLICIT_BINDING_SOURCE_GATE"
        ),
        "metrics": metrics,
        "sequential_metrics": {
            policy: summarize(rows) for policy, rows in sequential.items()
        },
        "comparisons": comparisons,
        "standalone_comparison_pass": standalone,
        "fixed_sequence_gate_pass": fixed_sequence,
        "absolute_success_gate_pass": absolute_gate,
        "semantic_vs_toggle_all": {
            "success_difference": toggle_success,
            "reward_difference": toggle_reward,
            "gate_pass": toggle_gate,
        },
        "single_success_difference_vs_full": single_difference,
        "single_gate_pass": single_gate,
        "fact_write_gate": write_gate,
        "all_gates_pass": all_pass,
        "target_development_authorized": all_pass,
    }


def transfer_gate_summary(by_policy: dict[str, list[dict]], phase: str) -> dict:
    if phase not in {"development", "confirmation"}:
        raise ValueError(f"unsupported phase: {phase}")
    _aligned(by_policy)
    metrics = {policy: summarize(rows) for policy, rows in by_policy.items()}
    sequential = {
        policy: _subset(rows, {"before", "after"})
        for policy, rows in by_policy.items()
    }
    _aligned(sequential)
    comparisons, standalone, fixed_sequence = _comparisons(
        sequential,
        TARGET_CONTRASTS,
        TARGET_SUCCESS_MINIMUMS,
        TARGET_REWARD_MINIMUMS,
        seed=275_101 if phase == "development" else 275_201,
    )
    mode_differences = {}
    for mode in ("before", "after"):
        method = metrics["semantic_bound"]["per_mode"][mode]
        baseline = metrics["full_mission"]["per_mode"][mode]
        mode_differences[mode] = {
            "success_difference": method["success_rate"] - baseline["success_rate"],
            "reward_difference": method["mean_reward"] - baseline["mean_reward"],
        }
    mode_gate = bool(
        min(row["success_difference"] for row in mode_differences.values()) >= 0
        and max(row["success_difference"] for row in mode_differences.values()) >= 0.05
    )
    single_difference = (
        metrics["semantic_bound"]["per_mode"]["single"]["success_rate"]
        - metrics["full_mission"]["per_mode"]["single"]["success_rate"]
    )
    single_gate = bool(single_difference >= -0.02)
    write_gate, writes_pass = _write_gate(by_policy["semantic_bound"], 100)
    all_pass = bool(
        all(fixed_sequence.values()) and mode_gate and single_gate and writes_pass
    )
    if phase == "development":
        verdict = (
            "GO_EXPLICIT_BINDING_CONFIRMATION"
            if all_pass
            else "KILL_EXPLICIT_BINDING_TRANSFER_ROUTE"
        )
    else:
        verdict = (
            "GO_EXPLICIT_BINDING_MEMORY_MVP"
            if all_pass
            else "KILL_EXPLICIT_BINDING_CONFIRMATION"
        )
    return {
        "schema": f"explicit_target_binding_{phase}_gate_v5",
        "phase": phase,
        "verdict": verdict,
        "metrics": metrics,
        "sequential_metrics": {
            policy: summarize(rows) for policy, rows in sequential.items()
        },
        "comparisons": comparisons,
        "standalone_comparison_pass": standalone,
        "fixed_sequence_gate_pass": fixed_sequence,
        "mode_differences_vs_full": mode_differences,
        "mode_gate_pass": mode_gate,
        "single_success_difference_vs_full": single_difference,
        "single_gate_pass": single_gate,
        "fact_write_gate": write_gate,
        "all_gates_pass": all_pass,
        "confirmation_authorized": bool(phase == "development" and all_pass),
        "statistical_contract": {
            "independent_unit": "environment_seed",
            "primary_subset": "before_and_after_instructions",
            "hypothesis_order": list(TARGET_CONTRASTS),
            "multiplicity": "fixed-sequence tests plus simultaneous bootstrap lower bounds",
        },
    }
