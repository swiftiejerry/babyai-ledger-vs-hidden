"""Frozen paired statistics for semantic subgoal fact-memory transfer."""

from __future__ import annotations

from collections import Counter

import numpy as np

from babyai_ledger.stats.closed_loop_statistics import (
    exact_mcnemar_greater,
    sign_flip_pvalues,
    simultaneous_bootstrap_lower_bounds,
)
from babyai_ledger.memory.base.contracts import POLICIES


MODES = ("single", "before", "after")
COMPARISONS = ("full_mission", "toggle_counter", "static_first")
SUCCESS_MINIMUMS = {
    "full_mission": 0.05,
    "toggle_counter": 0.03,
    "static_first": 0.03,
}
REWARD_MINIMUMS = {
    "full_mission": 0.02,
    "toggle_counter": 0.01,
    "static_first": 0.01,
}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot summarize empty rows")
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
        "mode_counts": dict(sorted(Counter(row["instruction_mode"] for row in rows).items())),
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


def source_gate_summary(by_policy: dict[str, list[dict]]) -> dict:
    _aligned(by_policy)
    metrics = {policy: summarize(rows) for policy, rows in by_policy.items()}
    method = metrics["semantic_fact"]
    replay_invalid = sum(
        not event["visible_fact_valid"]
        for row in by_policy["semantic_fact"]
        for event in row["write_events"]
    )
    gates = {
        "full_mission_success": metrics["full_mission"]["success_rate"] >= 0.75,
        "semantic_fact_success": method["success_rate"] >= 0.75,
        "fact_write_count": method["tracker_writes"] >= 50,
        "fact_write_episode_count": method["tracker_write_episodes"] >= 40,
        "zero_invalid_fact_writes": (
            method["invalid_fact_writes"] == 0 and replay_invalid == 0
        ),
        "all_policies_same_episode_count": len(
            {metrics[policy]["episodes"] for policy in POLICIES}
        )
        == 1,
    }
    passed = bool(all(gates.values()))
    return {
        "schema": "semantic_subgoal_source_gate_v1",
        "verdict": (
            "GO_SEMANTIC_SUBGOAL_TARGET_DEVELOPMENT"
            if passed
            else "KILL_SEMANTIC_SUBGOAL_SOURCE_GATE"
        ),
        "metrics": metrics,
        "replay_invalid_fact_writes": int(replay_invalid),
        "gates": gates,
        "all_gates_pass": passed,
        "target_development_authorized": passed,
    }


def _comparison_arrays(
    method_rows: list[dict], baseline_rows: list[dict]
) -> tuple[np.ndarray, np.ndarray, int, int]:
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
    method_only = sum(
        method["success"] and not baseline["success"]
        for method, baseline in zip(method_rows, baseline_rows)
    )
    baseline_only = sum(
        baseline["success"] and not method["success"]
        for method, baseline in zip(method_rows, baseline_rows)
    )
    return success, reward, int(method_only), int(baseline_only)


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
    sequential_metrics = {
        policy: summarize(rows) for policy, rows in sequential.items()
    }
    method_rows = sequential["semantic_fact"]
    success_arrays = {}
    reward_arrays = {}
    discordant = {}
    for baseline in COMPARISONS:
        success, reward, method_only, baseline_only = _comparison_arrays(
            method_rows, sequential[baseline]
        )
        success_arrays[baseline] = success
        reward_arrays[baseline] = reward
        discordant[baseline] = (method_only, baseline_only)

    success_lower = simultaneous_bootstrap_lower_bounds(
        success_arrays, seed=271_201
    )
    reward_lower = simultaneous_bootstrap_lower_bounds(
        reward_arrays, seed=271_202
    )
    reward_p = sign_flip_pvalues(reward_arrays, seed=271_203)
    comparisons = {}
    standalone_pass = {}
    for baseline in COMPARISONS:
        method_only, baseline_only = discordant[baseline]
        comparison = {
            "episodes": len(method_rows),
            "success_difference": float(success_arrays[baseline].mean()),
            "required_success_difference": SUCCESS_MINIMUMS[baseline],
            "success_simultaneous_lower95": success_lower[baseline],
            "method_only_successes": method_only,
            "baseline_only_successes": baseline_only,
            "mcnemar_greater_p": exact_mcnemar_greater(
                method_only, baseline_only
            ),
            "reward_difference": float(reward_arrays[baseline].mean()),
            "required_reward_difference": REWARD_MINIMUMS[baseline],
            "reward_simultaneous_lower95": reward_lower[baseline],
            "reward_sign_flip_p": reward_p[baseline],
        }
        passed = bool(
            comparison["success_difference"] >= SUCCESS_MINIMUMS[baseline]
            and comparison["success_simultaneous_lower95"] > 0
            and comparison["mcnemar_greater_p"] < 0.05
            and comparison["reward_difference"] >= REWARD_MINIMUMS[baseline]
            and comparison["reward_simultaneous_lower95"] > 0
            and comparison["reward_sign_flip_p"] < 0.05
        )
        comparison["standalone_gate_pass"] = passed
        comparisons[baseline] = comparison
        standalone_pass[baseline] = passed

    fixed_sequence = {}
    sequence_open = True
    for baseline in COMPARISONS:
        effective = bool(sequence_open and standalone_pass[baseline])
        fixed_sequence[baseline] = effective
        sequence_open = effective

    mode_differences = {}
    for mode in ("before", "after"):
        method = metrics["semantic_fact"]["per_mode"][mode]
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
        metrics["semantic_fact"]["per_mode"]["single"]["success_rate"]
        - metrics["full_mission"]["per_mode"]["single"]["success_rate"]
    )
    single_gate = bool(single_difference >= -0.02)

    method_all = by_policy["semantic_fact"]
    writes = int(sum(row["tracker_writes"] for row in method_all))
    write_episodes = int(sum(row["tracker_writes"] > 0 for row in method_all))
    maximum_share = (
        max(row["tracker_writes"] for row in method_all) / writes if writes else 1.0
    )
    write_gate = bool(write_episodes >= 100 and maximum_share <= 0.02)
    invalid_writes = int(sum(row["invalid_fact_writes"] for row in method_all))
    integrity_gate = invalid_writes == 0
    all_pass = bool(
        all(fixed_sequence.values())
        and mode_gate
        and single_gate
        and write_gate
        and integrity_gate
    )
    if phase == "development":
        verdict = (
            "GO_SEMANTIC_SUBGOAL_MEMORY_CONFIRMATION"
            if all_pass
            else "KILL_SEMANTIC_SUBGOAL_MEMORY_ROUTE"
        )
    else:
        verdict = (
            "GO_SEMANTIC_SUBGOAL_MEMORY_MVP"
            if all_pass
            else "KILL_SEMANTIC_SUBGOAL_MEMORY_CONFIRMATION"
        )
    return {
        "schema": f"semantic_subgoal_{phase}_gate_v1",
        "phase": phase,
        "verdict": verdict,
        "metrics": metrics,
        "sequential_metrics": sequential_metrics,
        "comparisons": comparisons,
        "fixed_sequence_gate_pass": fixed_sequence,
        "mode_differences_vs_full_mission": mode_differences,
        "mode_gate_pass": mode_gate,
        "single_success_difference_vs_full_mission": single_difference,
        "single_gate_pass": single_gate,
        "fact_write_gate": {
            "writes": writes,
            "write_episodes": write_episodes,
            "minimum_write_episodes": 100,
            "maximum_single_seed_share": maximum_share,
            "maximum_allowed_share": 0.02,
            "pass": write_gate,
        },
        "invalid_fact_writes": invalid_writes,
        "integrity_gate_pass": integrity_gate,
        "all_gates_pass": all_pass,
        "confirmation_authorized": bool(phase == "development" and all_pass),
        "statistical_contract": {
            "independent_unit": "environment_seed",
            "primary_subset": "before_and_after_instructions",
            "hypothesis_order": list(COMPARISONS),
            "multiplicity": "fixed-sequence tests plus simultaneous bootstrap lower bounds",
        },
    }
