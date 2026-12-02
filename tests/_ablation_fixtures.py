"""Pure-data fixtures for the V3 five-arm state-component ablation.

No test here loads a checkpoint, imports torch or builds a MiniGrid environment.
Passing fixtures show that these examples are covered; they are not a scientific
result and do not replace the independent review.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for entry in (str(SRC), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from babyai_ledger.ablation import recalc, runner, state_core, stats
from babyai_ledger.ablation.recalc import (
    ReceiptError,
    recalculate_directory,
    recalculate_episode,
    recalculate_pairs,
    recalculate_run,
)
from babyai_ledger.ablation.state_core import (
    ARM_CODES,
    ARM_MASKS,
    LockError,
    StateContractError,
    exact_json_equal,
    lock_frozen_mismatches,
    lock_parameters,
    make_arm_states,
    validate_json_like,
)


FROZEN = state_core.load_frozen_contract()
SUPPLEMENT = state_core.load_frozen_supplement()
LOCK = state_core.load_execution_lock()
REAL_PARAMS = lock_parameters(LOCK)
MISSION = "open the red door, then open the green door, then open the blue door"
COLORS = ("red", "green", "blue", "purple", "yellow", "grey")
OPPORTUNITY_STEP = 2


def small_lock(**changes):
    """A copy of the real lock with small tensors and few opportunities."""
    lock = copy.deepcopy(LOCK)
    lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
    lock["receipt_shapes"]["task_hidden"] = [1, 3]
    lock["paired_opportunities"] = 4
    lock["episodes"] = 20
    lock["gates"]["reference_health_min_successes"] = 3
    for key, value in changes.items():
        node = lock
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return lock


PARAMS = lock_parameters(small_lock())


# --------------------------------------------------------------------------
# receipt builder (independent of the runner)
# --------------------------------------------------------------------------

def image(front):
    grid = [[[1, 0, 0] for _ in range(7)] for _ in range(7)]
    grid[3][5] = list(front)
    return grid


def observation(front):
    return {"image": image(front), "direction": 0, "mission": MISSION}


def vec(width, base):
    return [[base + 0.25 * index for index in range(width)]]


def zeros(width):
    return [[0.0 for _ in range(width)]]


def tokens(color):
    return [[1, 2, 3 + COLORS.index(color), 4]]


def logits(action):
    values = [0.0] * 7
    values[action] = 1.0
    return values


def decision_input(obs, color, previous_action, reset_task, navigation, task, was_none):
    return {
        "observation": copy.deepcopy(obs),
        "direction": obs["direction"],
        "current_mission": f"open the {color} door",
        "current_color": color,
        "mission_tokens": tokens(color),
        "mission_mask": [[True, True, True, True]],
        "binding_enabled": True,
        "previous_action": previous_action,
        "reset_task": reset_task,
        "navigation_hidden_before": copy.deepcopy(navigation),
        "task_hidden_before": copy.deepcopy(task),
        "hidden_argument_was_none": was_none,
    }


def monitor_decision(fault):
    return {
        "public_fact_valid": False,
        "expected_advance": False,
        "expected_stage_after": 1,
        "expected_writes_after": 1,
        "actual_tracker_advance": fault,
        "trigger": fault,
        "reason": "invalid_action_created_tracker_write" if fault else "public_expectation_matches_tracker",
        "input_channels": [
            "pre_action_image", "target_color_before_action", "executed_action",
            "stage_before", "writes_before", "stage_after_write", "writes_after_write",
        ],
        "excluded_channels": ["arm", "fault_injected", "gold_state", "future_outcome"],
    }


def carrier_reward(steps, horizon=720):
    """The success reward of the carrier, written as in minigrid_env.py:245."""
    return 1 - 0.9 * (steps / horizon)


def make_receipt(
    arm="00",
    *,
    seed=101,
    total_steps=5,
    terminated=True,
    truncated=False,
    final_reward=None,
    parameters=None,
    t_star_zero=False,
    run_id="fixture-run",
):
    """One complete V3 episode receipt whose event sits at action index 2.

    By default a terminated episode pays the carrier's success reward for its
    step count and an episode that only truncates pays 0.0.
    """
    p = parameters or PARAMS
    if final_reward is None:
        final_reward = carrier_reward(total_steps, p["horizon_steps"]) if terminated else 0.0
    nav_n = p["receipt_shapes"]["navigation_hidden"][1]
    task_n = p["receipt_shapes"]["task_hidden"][1]
    mask = ARM_MASKS[arm]
    fault = mask["inject_fault"]
    fronts = ([4, 0, 1], [4, 0, 0], [4, 3, 1], [4, 3, 0], [1, 0, 0])
    obs = [observation(front) for front in fronts]
    proposals = [5, 2, 1]
    executed = [5, 2, 5]
    ledgers = [(0, 0), (1, 1), (1, 1)]
    colors = ["red", "green", "green"]
    previous = [7, 5, 2]
    nav_after = [vec(nav_n, 1.0), vec(nav_n, 2.0), vec(nav_n, 3.0)]
    task_after = [vec(task_n, 10.0), vec(task_n, 20.0), zeros(task_n) if t_star_zero else vec(task_n, 30.0)]
    nav_before = [zeros(nav_n), nav_after[0], nav_after[1]]
    task_before = [zeros(task_n), zeros(task_n), task_after[1]]
    n_star, t_star = nav_after[2], task_after[2]

    trace = []
    for index in range(3):
        context = decision_input(
            obs[index], colors[index], previous[index], index == 0, nav_before[index], task_before[index], index == 0
        )
        trace.append(
            {
                "action_index": index,
                "reward": 0.0,
                "terminated": False,
                "truncated": False,
                "proposed_action": proposals[index],
                "executed_action": executed[index],
                "stage_before": ledgers[index][0],
                "writes_before": ledgers[index][1],
                "ledger_advanced": index == 0 or (index == 2 and fault),
                "matched_prefix": {
                    "pre_action_input": context,
                    "forward_output": {
                        "proposed_action": proposals[index],
                        "logits": logits(proposals[index]),
                        "navigation_hidden_after_forward": copy.deepcopy(nav_after[index]),
                        "task_hidden_after_forward": copy.deepcopy(task_after[index]),
                    },
                    "ledger_before": {"stage": ledgers[index][0], "writes": ledgers[index][1]},
                    "navigation_hidden_before": copy.deepcopy(nav_before[index]),
                    "task_hidden_before": copy.deepcopy(task_before[index]),
                    "proposed_action": proposals[index],
                    "actual_action": executed[index],
                    "forced_toggle": index == 2,
                    "reward": 0.0,
                    "terminated": False,
                    "truncated": False,
                    "post_step_observation": copy.deepcopy(obs[index + 1]),
                },
            }
        )

    after_ledger = [2, 2] if fault else [1, 1]
    after_task = zeros(task_n) if fault else copy.deepcopy(t_star)
    restored_ledger = p["state_after_restoration"][arm]["ledger"]
    restored_task = copy.deepcopy(t_star) if p["state_after_restoration"][arm]["task_hidden"] == "T_star" else zeros(task_n)
    event = {
        "snapshot": {
            "ledger": {"stage": 1, "writes": 1},
            "navigation_hidden": copy.deepcopy(n_star),
            "task_hidden": copy.deepcopy(t_star),
            "current_mission": "open the green door",
            "current_color": "green",
            "previous_action": 2,
            "reset_task": False,
        },
        "after_action_and_write": {
            "ledger": {"stage": after_ledger[0], "writes": after_ledger[1]},
            "navigation_hidden": copy.deepcopy(n_star),
            "task_hidden": after_task,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
            "observation": copy.deepcopy(obs[3]),
        },
        "monitor": {
            "inputs": {
                "pre_action_image": image(fronts[2]),
                "target_color_before_action": "green",
                "executed_action": 5,
                "stage_before": 1,
                "writes_before": 1,
                "stage_after_write": after_ledger[0],
                "writes_after_write": after_ledger[1],
            },
            "decision": monitor_decision(fault),
        },
        "restoration": {
            "mask": copy.deepcopy(mask),
            "ledger": {"stage": restored_ledger[0], "writes": restored_ledger[1]},
            "navigation_hidden": copy.deepcopy(n_star),
            "task_hidden": copy.deepcopy(restored_task),
            "previous_action": 5,
            "reset_task": False,
            "task_hidden_noop": restored_task == after_task,
        },
    }

    next_color = ("red", "green", "blue")[restored_ledger[0]]
    for index in range(3, total_steps):
        last = index == total_steps - 1
        row = {
            "action_index": index,
            "reward": final_reward if last else 0.0,
            "terminated": terminated if last else False,
            "truncated": truncated if last else False,
            "proposed_action": 5 if last else 2,
            "executed_action": 5 if last else 2,
            "stage_before": restored_ledger[0],
            "writes_before": restored_ledger[1],
            "ledger_advanced": False,
        }
        if index == 3:
            row["consumed_state"] = {
                "ledger": {"stage": restored_ledger[0], "writes": restored_ledger[1]},
                "navigation_hidden": copy.deepcopy(n_star),
                "task_hidden": copy.deepcopy(restored_task),
                "previous_action": 5,
                "reset_task": False,
            }
            row["decision_input"] = decision_input(obs[3], next_color, 5, False, n_star, restored_task, False)
        trace.append(row)

    success = bool(terminated and final_reward > 0)
    reason = "success" if success else "terminated_without_positive_reward" if terminated else "truncated"
    opportunity_id = f"{seed}:{OPPORTUNITY_STEP}"
    return {
        "schema": "babyai_v2_state_component_ablation_episode_v3",
        "run_id": run_id,
        "episode_id": f"{opportunity_id}:{arm}",
        "opportunity_id": opportunity_id,
        "seed": seed,
        "mission": MISSION,
        "opportunity_step": OPPORTUNITY_STEP,
        "controller_id": p["controller_id"],
        "environment_id": p["environment_id"],
        "config_id": p["config_id"],
        "arm": arm,
        "trace_complete": True,
        "trace": trace,
        "steps": len(trace),
        "reward": final_reward,
        "terminated": terminated,
        "truncated": truncated,
        "termination_reason": reason,
        "success": success,
        "technical_status": "COMPLETE",
        "exception": None,
        "event": event,
    }


def five_arms(overrides=None, **common):
    overrides = overrides or {}
    return [make_receipt(arm, **{**common, **overrides.get(arm, {})}) for arm in ARM_CODES]


def by_arm(receipts, arm):
    return next(item for item in receipts if item["arm"] == arm)


def event_prefix(receipt):
    return receipt["trace"][OPPORTUNITY_STEP]["matched_prefix"]


def episode(receipt, **kwargs):
    return recalculate_episode(receipt, parameters=kwargs.pop("parameters", PARAMS), **kwargs)


def pairs(receipts, **kwargs):
    return recalculate_pairs(receipts, parameters=kwargs.pop("parameters", PARAMS), **kwargs)


class ReceiptCase(unittest.TestCase):
    def rejected(self, status, function, *args, pattern=None, **kwargs):
        with self.assertRaises(ReceiptError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.status, status, str(caught.exception))
        if pattern is not None:
            self.assertRegex(str(caught.exception), pattern)
        return caught.exception


# --------------------------------------------------------------------------
# state operators (unchanged intent of the original fixtures)
# --------------------------------------------------------------------------

def state_inputs():
    pre = {
        "ledger": {"stage": 1, "writes": 1},
        "navigation_hidden": {"h": [1.0, 2.0]},
        "task_hidden": {"h": [3.0, 4.0]},
    }
    post = {
        "ledger": {"stage": 2, "writes": 2},
        "navigation_hidden": {"h": [1.0, 2.0]},
        "task_hidden": {"h": [0.0, 0.0]},
        "observation": {"image": [[1, 2]]},
        "previous_action": 5,
        "reset_task": False,
    }
    reference = {
        "ledger": {"stage": 1, "writes": 1},
        "navigation_hidden": {"h": [1.0, 2.0]},
        "task_hidden": {"h": [3.0, 4.0]},
        "observation": {"image": [[1, 2]]},
        "previous_action": 5,
        "reset_task": False,
    }
    return pre, post, reference


class StateOperatorTests(unittest.TestCase):
    def test_five_arm_component_mapping(self):
        pre, post, reference = state_inputs()
        states = make_arm_states(pre, post, reference, {"h": [0.0, 0.0]}, 2)
        self.assertEqual(set(states), {"00", "10", "01", "11", "R"})
        self.assertEqual(states["00"]["ledger"], post["ledger"])
        self.assertEqual(states["00"]["task_hidden"], {"h": [0.0, 0.0]})
        self.assertEqual(states["10"]["ledger"], pre["ledger"])
        self.assertEqual(states["10"]["task_hidden"], {"h": [0.0, 0.0]})
        self.assertEqual(states["01"]["ledger"], post["ledger"])
        self.assertEqual(states["01"]["task_hidden"], pre["task_hidden"])
        self.assertEqual(states["11"]["ledger"], pre["ledger"])
        self.assertEqual(states["11"]["task_hidden"], pre["task_hidden"])
        self.assertEqual(states["R"], reference)

    def test_navigation_state_and_other_post_fault_inputs_are_preserved(self):
        pre, post, reference = state_inputs()
        states = make_arm_states(pre, post, reference, {"h": [0.0, 0.0]}, 2)
        for arm in ("00", "10", "01", "11"):
            self.assertEqual(states[arm]["navigation_hidden"], post["navigation_hidden"])
            self.assertEqual(states[arm]["observation"], post["observation"])
            self.assertEqual(states[arm]["previous_action"], 5)
            self.assertIs(states[arm]["reset_task"], False)

    def test_each_arm_is_deep_copied_and_isolated(self):
        pre, post, reference = state_inputs()
        states = make_arm_states(pre, post, reference, {"h": [0.0, 0.0]}, 2)
        states["10"]["ledger"]["stage"] = 99
        states["10"]["observation"]["image"][0][0] = 99
        self.assertEqual(pre["ledger"]["stage"], 1)
        self.assertEqual(post["observation"]["image"][0][0], 1)
        self.assertEqual(states["11"]["ledger"]["stage"], 1)
        self.assertEqual(states["01"]["observation"]["image"][0][0], 1)
        self.assertEqual(states["R"]["ledger"]["stage"], 1)

    def test_t_star_zero_is_kept_as_a_valid_noop(self):
        pre, post, reference = state_inputs()
        pre["task_hidden"] = {"h": [0.0, 0.0]}
        states = make_arm_states(pre, post, reference, {"h": [0.0, 0.0]}, 0)
        self.assertIn("01", states)
        self.assertIn("11", states)
        self.assertEqual(states["01"]["task_hidden"], states["11"]["task_hidden"])

    def test_boolean_t_star_step_count_is_rejected(self):
        pre, post, reference = state_inputs()
        with self.assertRaises(StateContractError):
            make_arm_states(pre, post, reference, {"h": [0.0]}, True)

    def test_boolean_ledger_is_rejected_by_state_operator(self):
        pre, post, reference = state_inputs()
        pre["ledger"]["stage"] = True
        with self.assertRaises(StateContractError):
            make_arm_states(pre, post, reference, {"h": [0.0, 0.0]}, 0)

    def test_missing_state_component_is_rejected(self):
        pre, post, reference = state_inputs()
        del pre["ledger"]
        with self.assertRaises(StateContractError):
            make_arm_states(pre, post, reference, {"h": [0.0]}, 0)

    def test_navigation_hidden_cannot_change_at_fault_write(self):
        pre, post, reference = state_inputs()
        post["navigation_hidden"]["h"][0] = 8.0
        with self.assertRaises(StateContractError):
            make_arm_states(pre, post, reference, {"h": [0.0]}, 0)

    def test_non_finite_state_values_are_rejected(self):
        with self.assertRaises(StateContractError):
            validate_json_like({"x": float("nan")})
        with self.assertRaises(StateContractError):
            validate_json_like({"x": float("inf")})

    def test_non_json_objects_are_rejected(self):
        with self.assertRaises(StateContractError):
            validate_json_like({"x": object()})

    def test_cyclic_state_is_rejected(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(StateContractError):
            validate_json_like(cyclic)


class MaskTableTests(unittest.TestCase):
    def test_mask_table_equals_frozen_state_table(self):
        self.assertEqual(tuple(FROZEN["arms"]["order"]), ARM_CODES)
        self.assertTrue(
            exact_json_equal(state_core.expected_state_table(), FROZEN["arms"]["state_after_restoration"])
        )

    def test_only_the_reference_arm_skips_the_fault(self):
        self.assertEqual([arm for arm in ARM_CODES if not ARM_MASKS[arm]["inject_fault"]], ["R"])
        self.assertEqual(sorted(FROZEN["arms"]["new_arms"]), ["01", "10"])

    def test_arm_mask_returns_a_detached_copy(self):
        mask = state_core.arm_mask("10")
        mask["restore_ledger"] = False
        self.assertIs(ARM_MASKS["10"]["restore_ledger"], True)
        with self.assertRaises(StateContractError):
            state_core.arm_mask("fault_ledger_only_10")


# --------------------------------------------------------------------------
# execution lock
# --------------------------------------------------------------------------

class ExecutionLockTests(unittest.TestCase):
    def test_lock_has_no_mismatch_with_machine_readable_frozen_fields(self):
        self.assertEqual(lock_frozen_mismatches(LOCK, FROZEN, SUPPLEMENT), [])

    def test_candidate_pointer_follows_the_frozen_supplement(self):
        self.assertEqual(LOCK["candidate_id"], "babyai-v2-state-component-ablation-v3-r2-2026-11-11")
        self.assertEqual(LOCK["candidate_id"], SUPPLEMENT["candidate"]["candidate_id"])
        self.assertTrue(LOCK["candidate_file"].endswith("/" + SUPPLEMENT["candidate"]["candidate_file"]))
        candidate = state_core.load_strict_json(ROOT / LOCK["candidate_file"])
        self.assertEqual(candidate["candidate_id"], SUPPLEMENT["candidate"]["candidate_id"])
        self.assertEqual(candidate["label"], "GO_MINI")
        # The frozen file is untouched and still names the first candidate.
        self.assertEqual(FROZEN["route"]["candidate_id"], "babyai-v2-state-component-ablation-v3-2026-11-11")
        old = copy.deepcopy(LOCK)
        old["candidate_id"] = FROZEN["route"]["candidate_id"]
        old["candidate_file"] = "docs/babyai_v2_state_component_ablation_2026-11-07/CANDIDATE_V3_2026-11-11.json"
        self.assertEqual(len(lock_frozen_mismatches(old, FROZEN, SUPPLEMENT)), 2)

    def test_total_duration_and_repair_fields_follow_the_supplement(self):
        budget = LOCK["budget"]
        self.assertEqual(budget["total_wall_clock_cap_seconds"], 32400)
        self.assertEqual(budget["total_wall_clock_cap_seconds"], SUPPLEMENT["duration"]["total_wall_clock_cap_seconds"])
        self.assertEqual(budget["total_wall_clock_cap_seconds"], FROZEN["authorization"]["max_duration_hours"] * 3600)
        self.assertEqual(budget["total_stop_status"], "STOP_BUDGET")
        self.assertEqual((budget["dev"]["wall_clock_cap_seconds"], budget["formal"]["wall_clock_cap_seconds"]), (3600, 28800))
        repair = LOCK["repair_policy"]
        self.assertEqual(repair["after_formal_files_status"], "STOP_PROTOCOL_REPAIR_PENDING_REAUTHORIZATION")
        self.assertIs(repair["rerun_inside_this_authorization"], False)
        self.assertEqual(repair["rerun_seed_pool_if_reauthorized"], {"start": 567000, "stop_inclusive": 582999, "count": 16000, "order": "ascending"})
        for key, value in (
            ("budget.total_wall_clock_cap_seconds", 39600),
            ("repair_policy.after_formal_files_status", "STOP_PROTOCOL_REPAIR"),
            ("repair_policy.rerun_inside_this_authorization", True),
            ("dev_prerequisites.admission_review_glob", "ADMISSION_REVIEW_V3_2026-11-11_ZH.md"),
        ):
            changed = copy.deepcopy(LOCK)
            node = changed
            parts = key.split(".")
            for part in parts[:-1]:
                node = node[part]
            node[parts[-1]] = value
            self.assertTrue(lock_frozen_mismatches(changed, FROZEN, SUPPLEMENT), key)

    def test_rerun_seed_block_is_record_only(self):
        tool_dir = ROOT / "tools" / "babyai_v2_state_component_ablation_2026_11_07"
        for name in ("runner.py", "recalc.py", "stats.py"):
            source = (tool_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("rerun_seed_pool_if_reauthorized", source, name)
            self.assertNotIn("567000", source, name)
        core = (tool_dir / "state_core.py").read_text(encoding="utf-8")
        self.assertEqual(core.count("rerun_seed_pool_if_reauthorized"), 2)
        resolved = state_core.resolve_formal_seed_pool(LOCK, {"seed_pool_verdict": "CLEAN", "fallback_block": None})
        self.assertEqual((resolved["start"], resolved["stop_inclusive"]), (551000, 566999))

    def test_margin_fractions_equal_the_decimal_margins(self):
        self.assertEqual(REAL_PARAMS["positive_margin_fraction"], (1, 10))
        self.assertEqual(REAL_PARAMS["fault_damage_fraction"], (1, 10))
        for key, value in (
            ("categories.positive_margin_fraction", [1, 9]),
            ("categories.positive_margin_fraction", [True, 10]),
            ("categories.positive_margin_fraction", 0.1),
            ("gates.fault_damage_min_delta_joint_fraction", [2, 10]),
        ):
            with self.assertRaises(LockError, msg=key):
                lock_parameters(small_lock(**{key: value}))

    def test_lock_numbers_equal_the_numbers_in_frozen_prose(self):
        gates = FROZEN["gates"]
        match = re.search(r"at least (\d+) of (\d+)", gates["reference_health"])
        self.assertEqual(int(match.group(1)), LOCK["gates"]["reference_health_min_successes"])
        self.assertEqual(int(match.group(2)), LOCK["paired_opportunities"])
        match = re.search(r"at least (\d+\.\d+)", gates["fault_damage"])
        self.assertEqual(float(match.group(1)), LOCK["gates"]["fault_damage_min_delta_joint"])
        categories = FROZEN["categories"]
        match = re.fullmatch(r"Delta >= (\d+\.\d+) and lower > 0", categories["POSITIVE_INCREMENT"])
        self.assertEqual(float(match.group(1)), LOCK["categories"]["positive_margin"])
        match = re.fullmatch(r"upper < (\d+\.\d+)", categories["NO_MEANINGFUL_INCREMENT"])
        self.assertEqual(float(match.group(1)), LOCK["categories"]["no_meaningful_margin"])
        self.assertEqual(categories["JOINT_WORSE"], "upper < 0")
        match = re.match(r"(\d+)\.\.(\d+)\.", FROZEN["carrier"]["eligibility_step_range"])
        self.assertEqual([int(match.group(1)), int(match.group(2))], LOCK["eligibility_step_range"])
        for key in ("truncation", "both_flags_true"):
            match = re.search(r"only at action index (\d+)", FROZEN["outcome_rule"][key])
            self.assertEqual(int(match.group(1)), LOCK["outcome_rule"]["truncation_legal_action_index"])
            self.assertEqual(int(match.group(1)), LOCK["outcome_rule"]["both_flags_legal_action_index"])
        match = re.search(r"at most (\d+e-\d+)", FROZEN["dev_regression_run"]["prefix_float_fallback"])
        self.assertEqual(float(match.group(1)), LOCK["prefix_comparison"]["allowed_fallback_tolerance"])
        match = re.search(r"above (\d+e-\d+) fails", FROZEN["dev_regression_run"]["arm_regression"])
        self.assertEqual(float(match.group(1)), LOCK["dev_regression"]["hidden_max_abs_difference"])
        match = re.search(r"above (\d+) seconds", FROZEN["dev_regression_run"]["projected_time_gate"])
        self.assertEqual(int(match.group(1)), LOCK["dev_regression"]["projected_formal_seconds_cap"])
        match = re.search(r"\((\d+)/(\d+)\) x .* \+ (\d+) x", FROZEN["dev_regression_run"]["projected_time_gate"])
        self.assertEqual(
            [int(match.group(index)) for index in (1, 2, 3)],
            [
                LOCK["dev_regression"]["projection_scale_numerator"],
                LOCK["dev_regression"]["projection_scale_denominator"],
                LOCK["dev_regression"]["projection_new_arm_multiplier"],
            ],
        )
        match = re.search(r"seeds (\d+)\.\.(\d+) .* All (\d+) rows .*\((\d+) opportunities\)", FROZEN["dev_regression_run"]["scan_regression"])
        self.assertEqual(
            [int(match.group(index)) for index in (1, 2, 3, 4)],
            [
                LOCK["dev_regression"]["scan_seed_start"],
                LOCK["dev_regression"]["scan_seed_stop_inclusive"],
                LOCK["dev_regression"]["scan_rows"],
                LOCK["dev_regression"]["opportunities"],
            ],
        )
        match = re.search(r"all (\d+) old opportunities \((\d+) episodes\)", FROZEN["dev_regression_run"]["arm_regression"])
        self.assertEqual(int(match.group(1)), LOCK["dev_regression"]["opportunities"])
        self.assertEqual(int(match.group(2)), LOCK["dev_regression"]["legacy_arm_episodes"])
        match = re.search(r"first (\d+) old opportunities in scan order \((\d+) episodes\)", FROZEN["dev_regression_run"]["new_arm_smoke"])
        self.assertEqual(int(match.group(1)), LOCK["dev_regression"]["new_arm_smoke_opportunities"])
        self.assertEqual(int(match.group(2)), LOCK["dev_regression"]["new_arm_smoke_episodes"])
        match = re.search(r"block of (\d+) consecutive seeds starting at a multiple of (\d+) at or above (\d+) and ending below (\d+)", FROZEN["fresh_formal_run"]["seed_pool_fallback"])
        rule = LOCK["formal_seed_pool_fallback_rule"]
        self.assertEqual(
            [int(match.group(index)) for index in (1, 2, 3, 4)],
            [rule["count"], rule["block_start_multiple_of"], rule["min_start"], rule["end_below"]],
        )
        self.assertEqual(LOCK["runs"]["dev"]["max_attempts"], 3)
        self.assertIn("At most three attempts", FROZEN["dev_regression_run"]["attempts"])

    def test_lock_values_named_by_the_handoff(self):
        self.assertEqual(LOCK["gates"]["reference_health_min_successes"], 750)
        self.assertEqual(LOCK["gates"]["fault_damage_min_delta_joint"], 0.10)
        self.assertEqual(LOCK["categories"]["positive_margin"], 0.10)
        self.assertEqual(LOCK["categories"]["no_meaningful_margin"], 0.05)
        self.assertEqual(LOCK["statistics"]["tail_alpha_per_bound"], 0.00625)
        self.assertEqual(LOCK["eligibility_step_range"], [0, 718])
        self.assertEqual(LOCK["horizon_steps"], 720)
        self.assertEqual(LOCK["paired_opportunities"], 1000)
        self.assertEqual(LOCK["budget"]["dev"], {**LOCK["budget"]["dev"], "wall_clock_cap_seconds": 3600, "output_cap_bytes": 314572800})
        self.assertEqual(LOCK["budget"]["formal"]["wall_clock_cap_seconds"], 28800)
        self.assertEqual(LOCK["budget"]["formal"]["output_cap_bytes"], 8589934592)
        self.assertIsNone(LOCK["prefix_comparison"]["float_tolerance"])
        self.assertEqual(REAL_PARAMS["eligibility_step_range"], (0, 718))

    def test_boolean_or_string_lock_numbers_are_rejected(self):
        for key, value in (
            ("gates.reference_health_min_successes", True),
            ("gates.fault_damage_min_delta_joint", "0.10. Otherwise NO_IDENTIFICATION."),
            ("categories.positive_margin", True),
            ("horizon_steps", 720.0),
            ("eligibility_step_range", "0..718"),
            ("eligibility_step_range", [0, 719]),
            ("prefix_comparison.float_tolerance", 0.001),
            ("state_after_restoration.10.ledger", [2, 2]),
            ("arm_order", ["00", "01", "10", "11", "R"]),
        ):
            with self.assertRaises(LockError, msg=key):
                lock_parameters(small_lock(**{key: value}))

    def test_changed_frozen_value_is_reported(self):
        changed = copy.deepcopy(LOCK)
        changed["budget"]["formal"]["wall_clock_cap_seconds"] = 99999
        changed["formal_seed_pool"]["start"] = 550000
        self.assertEqual(len(lock_frozen_mismatches(changed, FROZEN, SUPPLEMENT)), 2)

    def test_seed_pool_resolution(self):
        resolve = state_core.resolve_formal_seed_pool
        self.assertEqual(resolve(LOCK, {"seed_pool_verdict": "CLEAN", "fallback_block": None})["start"], 551000)
        fallback = resolve(LOCK, {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": [567000, 582999]})
        self.assertEqual((fallback["start"], fallback["stop_inclusive"], fallback["source"]), (567000, 582999, "FALLBACK"))
        for ledger in (
            {"seed_pool_verdict": "UNKNOWN"},
            {},
            {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": None},
            {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": [567500, 583499]},
            {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": [584000, 599999 + 1]},
            {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": [540000, 555999]},
            {"seed_pool_verdict": "USE_FALLBACK", "fallback_block": [567000, 570000]},
        ):
            with self.assertRaises(LockError, msg=str(ledger)):
                resolve(LOCK, ledger)

    def test_strict_json_refuses_duplicate_keys_and_nan(self):
        with self.assertRaises(ValueError):
            state_core.loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            state_core.loads_strict_json('{"a": NaN}')


# --------------------------------------------------------------------------
# one episode
# --------------------------------------------------------------------------

class EpisodeRecalculationTests(ReceiptCase):
    def test_success_is_recomputed_from_final_step_reward(self):
        receipt = make_receipt()
        self.assertEqual(receipt["reward"], 0.99375)
        self.assertEqual(episode(receipt)["outcome"], 1)

    def test_runner_success_flag_is_not_trusted(self):
        receipt = make_receipt()
        receipt["success"] = False
        self.rejected("FAILED", episode, receipt, pattern="success")
        receipt = make_receipt(final_reward=0.0)
        receipt["success"] = True
        self.rejected("FAILED", episode, receipt, pattern="success")

    def test_ordinary_terminal_failure_is_scientific_zero(self):
        self.assertEqual(episode(make_receipt(final_reward=0.0))["outcome"], 0)

    def test_negative_terminal_reward_is_scientific_zero(self):
        self.assertEqual(episode(make_receipt(final_reward=-0.1))["outcome"], 0)

    def test_reward_before_the_final_step_is_rejected(self):
        # Formerly: outcome follows the last-step reward, not the cumulative one.
        # The carrier never pays before the final step, so such a receipt is now refused.
        receipt = make_receipt(final_reward=0.0)
        receipt["trace"][3]["reward"] = 0.75
        receipt["reward"] = 0.75
        self.rejected("FAILED", episode, receipt, pattern="before the final step")
        receipt = make_receipt()
        receipt["trace"][0]["reward"] = 0.25
        receipt["trace"][0]["matched_prefix"]["reward"] = 0.25
        receipt["reward"] = 0.25 + receipt["trace"][-1]["reward"]
        self.rejected("FAILED", episode, receipt, pattern="before the final step")
        receipt = make_receipt(total_steps=6)
        receipt["trace"][4]["reward"] = -0.5
        receipt["reward"] = -0.5 + receipt["trace"][-1]["reward"]
        self.rejected("FAILED", episode, receipt, pattern="before the final step")

    def test_truncation_without_termination_must_pay_zero(self):
        for value in (0.3, carrier_reward(720), -0.1):
            receipt = make_receipt(total_steps=720, terminated=False, truncated=True, final_reward=value)
            self.rejected("FAILED", episode, receipt, pattern="must pay reward 0.0")

    def test_success_reward_must_equal_the_carrier_formula(self):
        self.assertEqual(recalc.success_reward(5, 720), 1 - 0.9 * (5 / 720))
        self.assertEqual(recalc.success_reward(720, 720), 0.09999999999999998)
        self.assertNotEqual(recalc.success_reward(720, 720), 0.1)
        for steps in (5, 6, 30, 719, 720):
            receipt = make_receipt(total_steps=steps, truncated=steps == 720)
            self.assertEqual(receipt["reward"], carrier_reward(steps))
            self.assertEqual(episode(receipt)["outcome"], 1)
        for wrong in (0.5, 1.0, carrier_reward(6), carrier_reward(5) + 1e-12, 1e-9):
            receipt = make_receipt(final_reward=wrong)
            self.rejected("FAILED", episode, receipt, pattern="carrier reward formula")
        # The formula uses the receipt's own step count.
        receipt = make_receipt(total_steps=6, final_reward=carrier_reward(5))
        self.rejected("FAILED", episode, receipt, pattern="carrier reward formula")

    def test_reward_checks_leave_the_outcome_rule_unchanged(self):
        # Frozen rule: terminated with reward <= 0 is Y=0, not a technical failure.
        for value in (0.0, -0.1):
            result = episode(make_receipt(final_reward=value))
            self.assertEqual((result["outcome"], result["terminated"]), (0, True))

    def test_truncation_at_index_719_is_scientific_zero(self):
        receipt = make_receipt(total_steps=720, terminated=False, truncated=True, final_reward=0.0)
        self.assertEqual(episode(receipt)["outcome"], 0)

    def test_truncation_requires_verified_time_limit_semantics(self):
        receipt = make_receipt(total_steps=720, terminated=False, truncated=True, final_reward=0.0)
        self.rejected("UNKNOWN", episode, receipt, time_limit_verified=False)

    def test_truncation_at_wrong_step_is_rejected(self):
        receipt = make_receipt(terminated=False, truncated=True, final_reward=0.0)
        self.rejected("FAILED", episode, receipt, pattern="final action index")
        receipt = make_receipt(total_steps=719, terminated=False, truncated=True, final_reward=0.0)
        self.rejected("FAILED", episode, receipt, pattern="final action index")

    def test_both_end_flags_at_index_719_follow_the_primary_rule(self):
        success = make_receipt(total_steps=720, terminated=True, truncated=True)
        self.assertEqual(success["reward"], 0.09999999999999998)
        self.assertEqual(episode(success)["outcome"], 1)
        failure = make_receipt(total_steps=720, terminated=True, truncated=True, final_reward=0.0)
        self.assertEqual(episode(failure)["outcome"], 0)
        rounded = make_receipt(total_steps=720, terminated=True, truncated=True, final_reward=0.1)
        self.rejected("FAILED", episode, rounded, pattern="carrier reward formula")

    def test_termination_at_index_719_without_truncation_is_rejected(self):
        for value in (None, 0.1, 0.0):
            receipt = make_receipt(total_steps=720, terminated=True, truncated=False, final_reward=value)
            self.rejected("FAILED", episode, receipt, pattern="must carry truncated=true")
        receipt = make_receipt(total_steps=720, terminated=True, truncated=False)
        self.rejected("UNKNOWN", episode, receipt, time_limit_verified=False)
        # One step earlier, termination alone is the normal case.
        self.assertEqual(episode(make_receipt(total_steps=719))["outcome"], 1)
        # One arm ending this way poisons the whole five-arm group.
        receipts = five_arms({"10": {"total_steps": 720, "terminated": True, "truncated": False}})
        self.rejected("FAILED", pairs, receipts, pattern="must carry truncated=true")

    def test_both_end_flags_elsewhere_are_rejected(self):
        receipt = make_receipt(terminated=True, truncated=True)
        self.rejected("FAILED", episode, receipt, pattern="final action index")

    def test_720_actions_without_an_end_flag_are_rejected(self):
        receipt = make_receipt(total_steps=720, terminated=False, truncated=False, final_reward=0.0)
        self.rejected("FAILED", episode, receipt, pattern="no real terminal")

    def test_trace_longer_than_the_horizon_is_rejected(self):
        receipt = make_receipt(total_steps=721, terminated=True)
        self.rejected("FAILED", episode, receipt, pattern="horizon")

    def test_complete_flag_does_not_make_prefix_trace_valid(self):
        receipt = make_receipt(terminated=False, truncated=False, final_reward=0.0)
        self.assertIs(receipt["trace_complete"], True)
        self.rejected("FAILED", episode, receipt, pattern="no real terminal")

    def test_trace_cut_off_at_the_event_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"] = receipt["trace"][:3]
        receipt["steps"] = 3
        receipt["reward"] = 0.0
        receipt["terminated"] = False
        self.rejected("FAILED", episode, receipt, pattern="followed by a consumed-state step")

    def test_trace_ending_before_the_opportunity_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"] = receipt["trace"][:2]
        receipt["trace"][-1]["terminated"] = True
        receipt["steps"] = 2
        self.rejected("FAILED", episode, receipt)

    def test_false_trace_complete_is_rejected(self):
        receipt = make_receipt()
        receipt["trace_complete"] = False
        self.rejected("FAILED", episode, receipt)

    def test_non_boolean_trace_complete_is_rejected(self):
        receipt = make_receipt()
        receipt["trace_complete"] = 1
        self.rejected("FAILED", episode, receipt)

    def test_non_contiguous_action_indices_are_rejected(self):
        receipt = make_receipt()
        receipt["trace"][3]["action_index"] = 4
        self.rejected("FAILED", episode, receipt, pattern="contiguous")

    def test_duplicated_step_is_rejected(self):
        receipt = make_receipt(total_steps=6)
        receipt["trace"][4] = copy.deepcopy(receipt["trace"][3])
        self.rejected("FAILED", episode, receipt)

    def test_boolean_action_index_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][0]["action_index"] = False
        self.rejected("FAILED", episode, receipt)

    def test_integer_end_flag_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][-1]["terminated"] = 1
        self.rejected("FAILED", episode, receipt)

    def test_boolean_reward_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][-1]["reward"] = True
        receipt["reward"] = True
        self.rejected("FAILED", episode, receipt)

    def test_integer_reward_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][0]["reward"] = 0
        self.rejected("FAILED", episode, receipt)

    def test_non_finite_reward_is_rejected(self):
        for value in (float("nan"), float("inf")):
            receipt = make_receipt()
            receipt["trace"][-1]["reward"] = value
            receipt["reward"] = value
            self.rejected("FAILED", episode, receipt)

    def test_technical_failure_is_not_scientific_zero(self):
        receipt = make_receipt(final_reward=0.0)
        receipt["technical_status"] = "FAILED"
        receipt["exception"] = "RuntimeError"
        self.rejected("FAILED", episode, receipt, pattern="technical failure")
        receipt = make_receipt(final_reward=0.0)
        receipt["exception"] = "RuntimeError"
        self.rejected("FAILED", episode, receipt, pattern="technical failure")

    def test_receipt_end_flags_must_match_trace(self):
        receipt = make_receipt()
        receipt["terminated"] = False
        self.rejected("FAILED", episode, receipt)

    def test_receipt_reward_must_match_trace(self):
        receipt = make_receipt()
        receipt["reward"] = 0.25
        self.rejected("FAILED", episode, receipt, pattern="sum of step rewards")

    def test_termination_reason_must_match_trace(self):
        receipt = make_receipt(final_reward=0.0)
        receipt["termination_reason"] = "success"
        self.rejected("FAILED", episode, receipt)

    def test_missing_pair_context_is_unknown(self):
        receipt = make_receipt()
        del receipt["controller_id"]
        self.rejected("UNKNOWN", episode, receipt)

    def test_null_field_is_rejected(self):
        receipt = make_receipt()
        receipt["event"] = None
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt()
        receipt["trace"][3]["consumed_state"] = None
        self.rejected("FAILED", episode, receipt)

    def test_steps_count_must_match_trace(self):
        receipt = make_receipt()
        receipt["steps"] = 4
        self.rejected("FAILED", episode, receipt)

    def test_wrong_controller_environment_or_config_is_rejected(self):
        for field in ("controller_id", "environment_id", "config_id"):
            receipt = make_receipt()
            receipt[field] = "something-else"
            self.rejected("FAILED", episode, receipt, pattern="execution lock")

    def test_unknown_schema_or_extra_field_is_rejected(self):
        receipt = make_receipt()
        receipt["schema"] = "babyai_observation_only_progress_monitor_episode_v1"
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt()
        receipt["restoration_pass"] = True
        self.rejected("FAILED", episode, receipt, pattern="outside the receipt contract")

    def test_opportunity_step_outside_frozen_range_is_rejected(self):
        receipt = make_receipt()
        receipt["opportunity_step"] = 719
        self.rejected("FAILED", episode, receipt)

    def test_real_lock_shapes_accept_a_full_size_receipt(self):
        receipt = make_receipt("11", parameters=REAL_PARAMS)
        self.assertEqual(len(receipt["event"]["snapshot"]["navigation_hidden"][0]), 128)
        self.assertEqual(len(receipt["event"]["snapshot"]["task_hidden"][0]), 64)
        self.assertEqual(recalculate_episode(receipt, parameters=REAL_PARAMS)["outcome"], 1)
        self.rejected("FAILED", recalculate_episode, make_receipt("11"), parameters=REAL_PARAMS)


class PrefixChainTests(ReceiptCase):
    def test_action_chain_break_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][1]["matched_prefix"]["pre_action_input"]["previous_action"] = 3
        self.rejected("FAILED", episode, receipt, pattern="action chain")

    def test_observation_chain_break_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][0]["matched_prefix"]["post_step_observation"]["image"][0][0] = [2, 0, 0]
        self.rejected("FAILED", episode, receipt, pattern="observation chain")

    def test_hidden_chain_break_is_rejected(self):
        receipt = make_receipt()
        signature = receipt["trace"][1]["matched_prefix"]
        signature["pre_action_input"]["navigation_hidden_before"][0][0] = 99.0
        signature["navigation_hidden_before"][0][0] = 99.0
        self.rejected("FAILED", episode, receipt, pattern="navigation hidden chain")

    def test_task_hidden_not_zeroed_after_real_progress_is_rejected(self):
        receipt = make_receipt()
        signature = receipt["trace"][1]["matched_prefix"]
        signature["pre_action_input"]["task_hidden_before"][0][0] = 10.0
        signature["task_hidden_before"][0][0] = 10.0
        self.rejected("FAILED", episode, receipt, pattern="task hidden chain")

    def test_wrong_target_binding_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][1]["matched_prefix"]["pre_action_input"]["current_color"] = "blue"
        self.rejected("FAILED", episode, receipt, pattern="colour implied by the ledger")

    def test_proposal_that_is_not_the_argmax_is_rejected(self):
        receipt = make_receipt()
        receipt["trace"][1]["matched_prefix"]["forward_output"]["logits"][4] = 7.0
        self.rejected("FAILED", episode, receipt, pattern="argmax")

    def test_recorded_step_must_satisfy_the_eligibility_predicate(self):
        receipt = make_receipt()
        front = [4, 1, 1]
        for holder in (
            event_prefix(receipt)["pre_action_input"]["observation"],
            receipt["trace"][1]["matched_prefix"]["post_step_observation"],
        ):
            holder["image"][3][5] = list(front)
        receipt["event"]["monitor"]["inputs"]["pre_action_image"][3][5] = list(front)
        self.rejected("FAILED", episode, receipt, pattern="eligibility predicate")

    def test_an_earlier_eligible_step_is_rejected(self):
        receipt = make_receipt()
        front = [4, 3, 1]
        receipt["trace"][0]["matched_prefix"]["post_step_observation"]["image"][3][5] = list(front)
        receipt["trace"][1]["matched_prefix"]["pre_action_input"]["observation"]["image"][3][5] = list(front)
        self.rejected("FAILED", episode, receipt, pattern="earlier eligible step")

    def test_ledger_progress_chain_after_event_is_checked(self):
        receipt = make_receipt("10", total_steps=6)
        receipt["trace"][4]["stage_before"] = 2
        receipt["trace"][4]["writes_before"] = 2
        self.rejected("FAILED", episode, receipt, pattern="progress chain")

    def test_prefix_ledger_advance_must_follow_the_visible_fact(self):
        receipt = make_receipt()
        receipt["trace"][0]["ledger_advanced"] = False
        self.rejected("FAILED", episode, receipt, pattern="visible fact")


# --------------------------------------------------------------------------
# event, restoration, consumed state, monitor
# --------------------------------------------------------------------------

class RestorationTests(ReceiptCase):
    def retarget(self, receipt, *, ledger=None, task=None, navigation=None):
        """Tamper with the restored state and keep the next step consistent with it."""
        restoration = receipt["event"]["restoration"]
        row = receipt["trace"][3]
        if ledger is not None:
            restoration["ledger"] = {"stage": ledger[0], "writes": ledger[1]}
            row["consumed_state"]["ledger"] = {"stage": ledger[0], "writes": ledger[1]}
            color = ("red", "green", "blue")[ledger[0]]
            row["decision_input"]["current_color"] = color
            row["decision_input"]["current_mission"] = f"open the {color} door"
            row["decision_input"]["mission_tokens"] = tokens(color)
            for later in receipt["trace"][3:]:
                later["stage_before"], later["writes_before"] = ledger
        if task is not None:
            restoration["task_hidden"] = copy.deepcopy(task)
            restoration["task_hidden_noop"] = task == receipt["event"]["after_action_and_write"]["task_hidden"]
            row["consumed_state"]["task_hidden"] = copy.deepcopy(task)
            row["decision_input"]["task_hidden_before"] = copy.deepcopy(task)
        if navigation is not None:
            restoration["navigation_hidden"] = copy.deepcopy(navigation)
            row["consumed_state"]["navigation_hidden"] = copy.deepcopy(navigation)
            row["decision_input"]["navigation_hidden_before"] = copy.deepcopy(navigation)

    def test_every_arm_matches_the_frozen_state_table(self):
        for arm in ARM_CODES:
            receipt = make_receipt(arm)
            episode(receipt)
            restoration = receipt["event"]["restoration"]
            snapshot = receipt["event"]["snapshot"]
            frozen_state = FROZEN["arms"]["state_after_restoration"][arm]
            self.assertEqual([restoration["ledger"]["stage"], restoration["ledger"]["writes"]], frozen_state["ledger"])
            self.assertEqual(restoration["navigation_hidden"], snapshot["navigation_hidden"])
            if frozen_state["task_hidden"] == "T_star":
                self.assertEqual(restoration["task_hidden"], snapshot["task_hidden"])
            else:
                self.assertEqual(restoration["task_hidden"], zeros(3))

    def test_task_hidden_that_should_be_zero_but_is_restored(self):
        for arm in ("00", "10"):
            receipt = make_receipt(arm)
            self.retarget(receipt, task=receipt["event"]["snapshot"]["task_hidden"])
            self.rejected("FAILED", episode, receipt, pattern="T after restoration")

    def test_task_hidden_that_should_be_restored_but_is_zero(self):
        for arm in ("01", "11", "R"):
            receipt = make_receipt(arm)
            self.retarget(receipt, task=zeros(3))
            self.rejected("FAILED", episode, receipt, pattern="T after restoration")

    def test_wrong_restored_ledger(self):
        for arm, wrong in (("10", (2, 2)), ("11", (2, 2)), ("00", (1, 1)), ("01", (1, 1)), ("R", (2, 2)), ("10", (0, 0))):
            receipt = make_receipt(arm)
            self.retarget(receipt, ledger=wrong)
            self.rejected("FAILED", episode, receipt, pattern="restored ledger")

    def test_navigation_hidden_changed_by_restoration(self):
        for arm in ARM_CODES:
            receipt = make_receipt(arm)
            changed = copy.deepcopy(receipt["event"]["snapshot"]["navigation_hidden"])
            changed[0][0] += 0.5
            self.retarget(receipt, navigation=changed)
            self.rejected("FAILED", episode, receipt, pattern="N after restoration")

    def test_restoration_mask_must_be_the_arm_mask(self):
        receipt = make_receipt("10")
        receipt["event"]["restoration"]["mask"] = copy.deepcopy(ARM_MASKS["11"])
        self.rejected("FAILED", episode, receipt, pattern="mask")

    def test_post_write_state_must_follow_the_fault_mask(self):
        receipt = make_receipt("00")
        receipt["event"]["after_action_and_write"]["ledger"] = {"stage": 1, "writes": 1}
        receipt["event"]["monitor"]["inputs"]["stage_after_write"] = 1
        receipt["event"]["monitor"]["inputs"]["writes_after_write"] = 1
        self.rejected("FAILED", episode, receipt, pattern="post-write ledger")
        receipt = make_receipt("R")
        receipt["event"]["after_action_and_write"]["task_hidden"] = zeros(3)
        self.rejected("FAILED", episode, receipt, pattern="post-write hidden")

    def test_snapshot_must_be_the_forward_output_copied_before_the_action(self):
        receipt = make_receipt("11")
        receipt["event"]["snapshot"]["task_hidden"] = copy.deepcopy(event_prefix(receipt)["task_hidden_before"])
        self.rejected("FAILED", episode, receipt, pattern="T_star differs from the forward output")

    def test_episode_ending_on_the_forced_toggle_is_rejected(self):
        receipt = make_receipt("11")
        receipt["event"]["after_action_and_write"]["terminated"] = True
        self.rejected("FAILED", episode, receipt, pattern="forced Toggle")

    def test_t_star_all_zero_is_kept(self):
        receipts = five_arms(t_star_zero=True)
        result = pairs(receipts)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["t_star"], zeros(3))
        self.assertIs(by_arm(receipts, "01")["event"]["restoration"]["task_hidden_noop"], True)

    def test_noop_flag_must_agree_with_the_vectors(self):
        receipt = make_receipt("01")
        receipt["event"]["restoration"]["task_hidden_noop"] = True
        self.rejected("FAILED", episode, receipt, pattern="noop")


class ConsumedStateTests(ReceiptCase):
    def test_consumed_state_differs_from_restored_state(self):
        receipt = make_receipt("11")
        row = receipt["trace"][3]
        row["consumed_state"]["task_hidden"] = zeros(3)
        row["decision_input"]["task_hidden_before"] = zeros(3)
        self.rejected("FAILED", episode, receipt, pattern="consumed_state differs from restored state")
        receipt = make_receipt("10")
        row = receipt["trace"][3]
        row["consumed_state"]["ledger"] = {"stage": 2, "writes": 2}
        self.rejected("FAILED", episode, receipt, pattern="consumed_state differs from restored state")

    def test_consumed_previous_action_must_be_toggle(self):
        receipt = make_receipt("11")
        row = receipt["trace"][3]
        row["consumed_state"]["previous_action"] = 1
        row["decision_input"]["previous_action"] = 1
        self.rejected("FAILED", episode, receipt, pattern="previous action is not Toggle")

    def test_consumed_reset_task_must_be_false(self):
        receipt = make_receipt("11")
        row = receipt["trace"][3]
        row["consumed_state"]["reset_task"] = True
        row["decision_input"]["reset_task"] = True
        self.rejected("FAILED", episode, receipt, pattern="reset_task is not false")

    def test_forward_input_must_equal_consumed_state(self):
        receipt = make_receipt("11")
        receipt["trace"][3]["decision_input"]["task_hidden_before"] = zeros(3)
        self.rejected("FAILED", episode, receipt, pattern="next forward input")

    def test_forward_input_must_carry_the_ledger_derived_mission(self):
        receipt = make_receipt("10")
        row = receipt["trace"][3]
        row["decision_input"]["current_color"] = "blue"
        row["decision_input"]["current_mission"] = "open the blue door"
        self.rejected("FAILED", episode, receipt, pattern="colour implied by the ledger")

    def test_missing_consumed_state_is_unknown(self):
        receipt = make_receipt("11")
        del receipt["trace"][3]["consumed_state"]
        self.rejected("UNKNOWN", episode, receipt)

    def test_hidden_state_dropped_before_next_forward_is_rejected(self):
        receipt = make_receipt("11")
        receipt["trace"][3]["decision_input"]["hidden_argument_was_none"] = True
        self.rejected("FAILED", episode, receipt, pattern="restored hidden state")


class MonitorTests(ReceiptCase):
    def test_monitor_triggering_in_reference_arm_is_rejected(self):
        receipt = make_receipt("R")
        receipt["event"]["monitor"]["decision"] = monitor_decision(True)
        self.rejected("FAILED", episode, receipt, pattern="trigger contradicts")

    def test_monitor_silent_in_a_fault_arm_is_rejected(self):
        for arm in ("00", "10", "01", "11"):
            receipt = make_receipt(arm)
            receipt["event"]["monitor"]["decision"] = monitor_decision(False)
            self.rejected("FAILED", episode, receipt, pattern="trigger contradicts")

    def test_monitor_decision_must_follow_from_its_public_inputs(self):
        receipt = make_receipt("00")
        receipt["event"]["monitor"]["decision"]["reason"] = "arm requires recovery"
        self.rejected("FAILED", episode, receipt, pattern="public inputs imply")

    def test_monitor_inputs_may_not_carry_arm_or_fault_labels(self):
        for extra in ("arm", "fault_injected", "gold_state", "future_outcome"):
            receipt = make_receipt("00")
            receipt["event"]["monitor"]["inputs"][extra] = "00"
            self.rejected("FAILED", episode, receipt, pattern="outside the receipt contract")

    def test_monitor_inputs_are_identical_across_fault_arms(self):
        receipts = five_arms()
        fault_inputs = [by_arm(receipts, arm)["event"]["monitor"] for arm in ("00", "10", "01", "11")]
        for item in fault_inputs[1:]:
            self.assertEqual(item, fault_inputs[0])

    def test_recomputed_decision_equals_the_legacy_monitor_on_old_v2_rows(self):
        path = ROOT / LOCK["dev_regression"]["legacy_episodes_file"]
        checked = 0
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                old = json.loads(line)["event"]
                inputs = {
                    "pre_action_image": image(old["pre_action_front_cell"]),
                    "target_color_before_action": old["target_color_before_action"],
                    "executed_action": old["executed_action"],
                    "stage_before": old["stage_before_error"],
                    "writes_before": old["writes_before_error"],
                    "stage_after_write": old["stage_after_error_write"],
                    "writes_after_write": old["writes_after_error_write"],
                }
                self.assertTrue(exact_json_equal(recalc.expected_monitor_decision(inputs, 5, 2), old["monitor"]))
                checked += 1
        self.assertEqual(checked, 240)


# --------------------------------------------------------------------------
# F2: booleans may not stand in for integers
# --------------------------------------------------------------------------

class BooleanAsIntegerTests(ReceiptCase):
    def test_one_arm_prefix_ledger_stage_true_is_rejected(self):
        receipts = five_arms()
        by_arm(receipts, "10")["trace"][1]["matched_prefix"]["ledger_before"]["stage"] = True
        self.rejected("FAILED", pairs, receipts, pattern="non-boolean int")

    def test_shared_prefix_ledger_stage_true_in_all_arms_is_rejected(self):
        receipts = five_arms()
        for receipt in receipts:
            receipt["trace"][1]["matched_prefix"]["ledger_before"]["stage"] = True
        self.rejected("FAILED", pairs, receipts, pattern="non-boolean int")

    def test_prefix_writes_true_is_rejected(self):
        receipts = five_arms()
        by_arm(receipts, "00")["trace"][1]["matched_prefix"]["ledger_before"]["writes"] = True
        self.rejected("FAILED", pairs, receipts, pattern="non-boolean int")
        receipts = five_arms()
        by_arm(receipts, "00")["trace"][1]["writes_before"] = True
        self.rejected("FAILED", pairs, receipts, pattern="non-boolean int")

    def test_event_ledgers_with_boolean_are_rejected(self):
        for section in ("snapshot", "after_action_and_write", "restoration"):
            for field in ("stage", "writes"):
                receipt = make_receipt("10")
                receipt["event"][section]["ledger"][field] = True
                self.rejected("FAILED", episode, receipt, pattern="non-boolean int")

    def test_consumed_state_ledger_with_boolean_is_rejected(self):
        for field in ("stage", "writes"):
            receipt = make_receipt("10")
            receipt["trace"][3]["consumed_state"]["ledger"][field] = True
            self.rejected("FAILED", episode, receipt, pattern="non-boolean int")

    def test_other_integer_fields_reject_booleans(self):
        def mutate(path, value=True):
            receipt = make_receipt("10")
            node = receipt
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            return receipt

        paths = (
            ("seed",),
            ("opportunity_step",),
            ("steps",),
            ("trace", 1, "proposed_action"),
            ("trace", 1, "executed_action"),
            ("trace", 1, "stage_before"),
            ("trace", 4, "action_index"),
            ("trace", 1, "matched_prefix", "proposed_action"),
            ("trace", 1, "matched_prefix", "actual_action"),
            ("trace", 1, "matched_prefix", "forward_output", "proposed_action"),
            ("trace", 1, "matched_prefix", "pre_action_input", "previous_action"),
            ("trace", 1, "matched_prefix", "pre_action_input", "direction"),
            ("trace", 1, "matched_prefix", "pre_action_input", "observation", "direction"),
            ("trace", 1, "matched_prefix", "pre_action_input", "observation", "image", 3, 5, 2),
            ("trace", 1, "matched_prefix", "pre_action_input", "mission_tokens", 0, 0),
            ("trace", 1, "matched_prefix", "post_step_observation", "image", 0, 0, 0),
            ("trace", 3, "consumed_state", "previous_action"),
            ("trace", 3, "decision_input", "previous_action"),
            ("event", "snapshot", "previous_action"),
            ("event", "restoration", "previous_action"),
            ("event", "monitor", "inputs", "executed_action"),
            ("event", "monitor", "inputs", "stage_before"),
            ("event", "monitor", "inputs", "writes_after_write"),
            ("event", "monitor", "inputs", "pre_action_image", 3, 5, 0),
            ("event", "monitor", "decision", "expected_stage_after"),
            ("event", "after_action_and_write", "observation", "direction"),
        )
        for path in paths:
            self.rejected("FAILED", episode, mutate(path), pattern=None)

    def test_boolean_fields_reject_integers_and_floats_reject_integers(self):
        receipt = make_receipt("10")
        receipt["trace"][1]["matched_prefix"]["pre_action_input"]["reset_task"] = 0
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt("10")
        receipt["trace"][1]["matched_prefix"]["forced_toggle"] = 0
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt("10")
        receipt["event"]["restoration"]["reset_task"] = 0
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt("10")
        receipt["event"]["snapshot"]["navigation_hidden"][0][0] = 3
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt("10")
        receipt["event"]["snapshot"]["task_hidden"][0][0] = float("nan")
        self.rejected("FAILED", episode, receipt)
        receipt = make_receipt("10")
        receipt["trace"][1]["matched_prefix"]["forward_output"]["logits"][0] = False
        self.rejected("FAILED", episode, receipt)

    def test_typed_comparison_never_equates_true_and_one(self):
        self.assertEqual({"stage": True, "writes": 1}, {"stage": 1, "writes": 1})
        self.assertFalse(recalc._typed_value_equal({"stage": True, "writes": 1}, {"stage": 1, "writes": 1}))
        self.assertFalse(exact_json_equal({"stage": True, "writes": 1}, {"stage": 1, "writes": 1}))
        self.assertFalse(recalc._typed_value_equal(1, 1.0, 1e-5))
        self.assertFalse(recalc._typed_value_equal([0], [False]))


# --------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------

class PairingTests(ReceiptCase):
    def test_complete_five_arm_pair_is_recalculated(self):
        result = pairs(five_arms())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["outcomes"], {arm: 1 for arm in ARM_CODES})
        self.assertIs(result[0]["matched_prefix_verified"], True)
        self.assertEqual(result[0]["matched_prefix_steps"], 3)

    def test_valid_forced_toggle_action_is_accepted(self):
        receipts = five_arms()
        for receipt in receipts:
            self.assertEqual(event_prefix(receipt)["actual_action"], 5)
        self.assertEqual(len(pairs(receipts)), 1)

    def test_shared_wrong_actual_action_at_opportunity_is_failed(self):
        receipts = five_arms()
        for receipt in receipts:
            event_prefix(receipt)["actual_action"] = 4
            receipt["trace"][OPPORTUNITY_STEP]["executed_action"] = 4
        self.rejected("FAILED", pairs, receipts, pattern="forced Toggle")

    def test_float_action_is_failed(self):
        receipts = five_arms()
        receipts[0]["trace"][0]["matched_prefix"]["actual_action"] = 5.0
        self.rejected("FAILED", pairs, receipts)

    def test_missing_arm_is_unmatched_not_zero(self):
        self.rejected("UNMATCHED", pairs, five_arms()[:-1], pattern="missing arms")

    def test_duplicate_arm_is_unmatched(self):
        receipts = five_arms()
        duplicate = make_receipt("00")
        duplicate["episode_id"] = "101:2:00-duplicate"
        receipts.append(duplicate)
        self.rejected("UNMATCHED", pairs, receipts, pattern="duplicate arm")

    def test_duplicate_episode_id_is_unmatched(self):
        receipts = five_arms()
        receipts[1]["episode_id"] = receipts[0]["episode_id"]
        self.rejected("UNMATCHED", pairs, receipts, pattern="duplicate episode_id")

    def test_pair_context_mismatch_is_unmatched(self):
        receipts = five_arms()
        receipts[3]["mission"] = "open the red door, then open the green door, then open the grey door"
        self.rejected("UNMATCHED", pairs, receipts, pattern="context mismatch")

    def test_mismatched_model_input_before_opportunity_is_unmatched(self):
        receipts = five_arms()
        receipts[1]["trace"][0]["matched_prefix"]["pre_action_input"]["mission_tokens"] = [[9, 9, 9, 9]]
        self.rejected("UNMATCHED", pairs, receipts, pattern="matched prefix differs")

    def test_mismatched_forward_output_before_opportunity_is_unmatched(self):
        receipts = five_arms()
        receipts[2]["trace"][1]["matched_prefix"]["forward_output"]["logits"][0] = 0.5
        self.rejected("UNMATCHED", pairs, receipts, pattern="matched prefix differs")

    def test_mismatched_action_in_one_arm_is_rejected(self):
        receipts = five_arms()
        receipts[1]["trace"][0]["matched_prefix"]["actual_action"] = 3
        self.rejected("FAILED", pairs, receipts)

    def test_mismatched_observation_at_opportunity_is_unmatched(self):
        receipts = five_arms()
        receipt = receipts[1]
        for holder in (
            event_prefix(receipt)["post_step_observation"],
            receipt["event"]["after_action_and_write"]["observation"],
            receipt["trace"][3]["decision_input"]["observation"],
        ):
            holder["image"][0][0] = [2, 0, 0]
        self.rejected("UNMATCHED", pairs, receipts, pattern="matched prefix differs")

    def test_float_difference_in_snapshot_is_unmatched_under_exact_comparison(self):
        receipts = five_arms()
        receipt = receipts[4]
        delta = 1e-7
        event_prefix(receipt)["forward_output"]["task_hidden_after_forward"][0][0] += delta
        value = event_prefix(receipt)["forward_output"]["task_hidden_after_forward"]
        for holder, key in (
            (receipt["event"]["snapshot"], "task_hidden"),
            (receipt["event"]["after_action_and_write"], "task_hidden"),
            (receipt["event"]["restoration"], "task_hidden"),
            (receipt["trace"][3]["consumed_state"], "task_hidden"),
            (receipt["trace"][3]["decision_input"], "task_hidden_before"),
        ):
            holder[key] = copy.deepcopy(value)
        self.assertIsNone(PARAMS["prefix_float_tolerance"])
        self.rejected("UNMATCHED", pairs, receipts, pattern="matched prefix differs")
        tolerant = lock_parameters(small_lock(**{"prefix_comparison.float_tolerance": 1e-05}))
        self.assertEqual(len(pairs(receipts, parameters=tolerant)), 1)

    def test_float_fallback_never_relaxes_discrete_fields(self):
        tolerant = lock_parameters(small_lock(**{"prefix_comparison.float_tolerance": 1e-05}))
        receipts = five_arms()
        receipts[1]["trace"][0]["matched_prefix"]["pre_action_input"]["mission_tokens"] = [[9, 9, 9, 9]]
        self.rejected("UNMATCHED", pairs, receipts, parameters=tolerant)

    def test_prefix_data_missing_is_unknown(self):
        receipts = five_arms()
        del receipts[0]["trace"][0]["matched_prefix"]["forward_output"]
        self.rejected("UNKNOWN", pairs, receipts)
        receipts = five_arms()
        del receipts[0]["trace"][1]["matched_prefix"]
        self.rejected("UNKNOWN", pairs, receipts)

    def test_recovery_divergence_after_opportunity_is_allowed(self):
        receipts = five_arms()
        consumed = {arm: by_arm(receipts, arm)["trace"][3]["consumed_state"] for arm in ARM_CODES}
        self.assertNotEqual(consumed["00"], consumed["10"])
        self.assertNotEqual(consumed["10"], consumed["11"])
        self.assertEqual(consumed["11"], consumed["R"])
        self.assertEqual(len(pairs(receipts)), 1)

    def test_each_arm_must_mark_only_the_opportunity_forced_toggle(self):
        receipts = five_arms()
        receipts[0]["trace"][0]["matched_prefix"]["forced_toggle"] = True
        self.rejected("FAILED", pairs, receipts, pattern="forced_toggle")

    def test_empty_pair_collection_is_unknown_not_zero_opportunities(self):
        self.rejected("UNKNOWN", pairs, [])

    def test_joint_and_reference_must_agree(self):
        for override in ({"total_steps": 6}, {"final_reward": 0.0}, {"total_steps": 720, "truncated": True}):
            receipts = five_arms({"R": override})
            self.rejected("FAILED", pairs, receipts, pattern="joint arm 11 and reference R differ")

    def test_expected_opportunity_count_and_seed_block_are_enforced(self):
        receipts = five_arms(seed=101) + five_arms(seed=102)
        self.assertEqual(len(pairs(receipts, expected_opportunities=2, seed_range=(101, 102))), 2)
        self.rejected("UNMATCHED", pairs, receipts, expected_opportunities=3)
        self.rejected("FAILED", pairs, receipts, seed_range=(102, 200), pattern="outside the frozen seed block")
        self.rejected("UNMATCHED", pairs, receipts, run_id="another-run")

    def test_partial_arm_sets_are_only_accepted_when_declared(self):
        legacy_arms = ("00", "11", "R")
        receipts = [make_receipt(arm) for arm in legacy_arms]
        self.assertEqual(set(pairs(receipts, required_arms=legacy_arms)[0]["outcomes"]), set(legacy_arms))
        self.rejected("UNMATCHED", pairs, receipts)
        self.rejected("UNMATCHED", pairs, five_arms(), required_arms=legacy_arms, pattern="unexpected arms")


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def stat_pairs(columns, n=1000, steps=None):
    """columns: arm -> number of leading opportunities on which that arm succeeds."""
    result = []
    for index in range(n):
        outcomes = {arm: int(index < columns[arm]) for arm in ARM_CODES}
        episodes = {
            arm: {"outcome": outcomes[arm], "steps": (steps or {}).get(arm, 40), "reward": 0.9 if outcomes[arm] else 0.0}
            for arm in ARM_CODES
        }
        result.append(
            {
                "outcomes": outcomes,
                "episodes": episodes,
                "proposed_action_after_event": {arm: 2 for arm in ARM_CODES},
                "t_star": [[0.0, 3.0, 4.0]],
            }
        )
    return result


def summarize(columns, **kwargs):
    return stats.summarize_pairs(stat_pairs(columns, **kwargs), REAL_PARAMS)


class StatisticsTests(unittest.TestCase):
    contrast = staticmethod(
        lambda a, b, n=1000: stats.contrast_from_counts(
            a, b, 0, n - a - b, n, tail_alpha=0.00625, meaningful_margin=0.05, positive_margin_fraction=(1, 10)
        )
    )

    def test_frozen_anchor_values(self):
        anchors = FROZEN["statistics"]["anchors_n1000"]
        computed = stats.anchor_values(1000, tail_alpha=REAL_PARAMS["tail_alpha_per_bound"])
        self.assertEqual(set(computed), set(anchors))
        for name, expected in anchors.items():
            self.assertAlmostEqual(computed[name], expected, delta=1e-6, msg=name)
        other = FROZEN["statistics"]["anchors_other"]
        alpha = REAL_PARAMS["tail_alpha_per_bound"]
        self.assertAlmostEqual(stats.clopper_pearson_upper(0, 48, alpha), other["upper_0_n48"], delta=1e-6)
        self.assertAlmostEqual(stats.clopper_pearson_upper(0, 99, alpha), other["upper_0_n99"], delta=1e-6)
        self.assertAlmostEqual(stats.clopper_pearson_lower(44, 48, alpha), other["lower_44_n48"], delta=1e-6)
        self.assertAlmostEqual(stats.clopper_pearson_upper(44, 48, alpha), other["upper_44_n48"], delta=1e-6)
        self.assertEqual(len(anchors) + len(other), 13)

    def test_bound_edges(self):
        self.assertEqual(stats.clopper_pearson_lower(0, 1000, 0.00625), 0.0)
        self.assertEqual(stats.clopper_pearson_upper(1000, 1000, 0.00625), 1.0)
        with self.assertRaises(stats.StatisticsContractError):
            stats.clopper_pearson_lower(True, 1000, 0.00625)
        with self.assertRaises(stats.StatisticsContractError):
            stats.clopper_pearson_upper(5, 4, 0.00625)

    def test_no_discordant_pairs(self):
        result = self.contrast(0, 0)
        self.assertEqual(result["category"], "NO_MEANINGFUL_INCREMENT")
        self.assertIs(result["detectable"], False)
        self.assertAlmostEqual(result["interval"]["upper"], 0.005062, delta=1e-6)
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 1.0)

    def test_one_sided_discordance(self):
        result = self.contrast(100, 0)
        self.assertEqual(result["category"], "POSITIVE_INCREMENT")
        self.assertIs(result["detectable"], True)
        self.assertEqual(result["estimate"], 0.1)

    def test_positive_increment_boundary_uses_integer_arithmetic(self):
        # a - b = 100, n = 1000: (a - b) * 10 >= n holds exactly.
        for a, b in ((100, 0), (110, 10), (130, 30)):
            result = self.contrast(a, b)
            self.assertGreater(result["interval"]["lower"], 0)
            self.assertEqual(result["category"], "POSITIVE_INCREMENT", (a, b))
        # a - b = 99 misses the margin even though the lower bound is above zero.
        result = self.contrast(99, 0)
        self.assertGreater(result["interval"]["lower"], 0)
        self.assertEqual(result["category"], "UNCERTAIN")
        # The float form would misjudge boundaries that integers get right.
        self.assertLess((0.3 - 0.2), 0.1)
        self.assertEqual(stats.contrast_from_counts(
            3, 2, 0, 5, 10, tail_alpha=0.00625, meaningful_margin=0.05, positive_margin_fraction=(1, 10)
        )["estimate"], 0.1)
        with self.assertRaises(stats.StatisticsContractError):
            stats.contrast_from_counts(1, 0, 0, 9, 10, tail_alpha=0.00625, meaningful_margin=0.05, positive_margin_fraction=0.1)

    def test_reverse_effect(self):
        result = self.contrast(0, 100)
        self.assertEqual(result["category"], "JOINT_WORSE")
        self.assertLess(result["interval"]["upper"], 0)

    def test_small_but_detectable_increment_is_not_positive(self):
        result = self.contrast(30, 0)
        self.assertEqual(result["category"], "NO_MEANINGFUL_INCREMENT")
        self.assertIs(result["detectable"], True)

    def test_uncertain_category(self):
        self.assertEqual(self.contrast(60, 0)["category"], "UNCERTAIN")
        self.assertEqual(self.contrast(99, 0)["category"], "UNCERTAIN")
        self.assertEqual(self.contrast(0, 0, n=48)["category"], "UNCERTAIN")

    def test_cells_must_sum_to_n(self):
        with self.assertRaises(stats.StatisticsContractError):
            stats.contrast_from_counts(1, 1, 1, 1, 1000, tail_alpha=0.00625, meaningful_margin=0.05, positive_margin_fraction=(1, 10))

    def test_branch_ledger_sufficient(self):
        result = summarize({"00": 0, "10": 900, "01": 0, "11": 900, "R": 900})
        self.assertEqual(result["status"], "VALID_RUN")
        self.assertEqual(result["categories"], {"H": "NO_MEANINGFUL_INCREMENT", "L": "POSITIVE_INCREMENT"})
        self.assertEqual(result["branch"], "LEDGER_SUFFICIENT")
        self.assertEqual(result["success_counts"], {"00": 0, "10": 900, "01": 0, "11": 900, "R": 900})
        self.assertEqual(result["contrasts"]["L"]["a"], 900)
        self.assertEqual(result["contrasts"]["L"]["common_failure"], 100)
        self.assertIs(result["paper_drafting_authorized"], False)

    def test_branch_both_components_needed(self):
        result = summarize({"00": 0, "10": 0, "01": 0, "11": 900, "R": 900})
        self.assertEqual(result["branch"], "BOTH_COMPONENTS_NEEDED")
        self.assertEqual(result["descriptive"]["interaction"], 0.9)

    def test_branch_hidden_sufficient(self):
        result = summarize({"00": 0, "10": 0, "01": 900, "11": 900, "R": 900})
        self.assertEqual(result["branch"], "HIDDEN_SUFFICIENT")

    def test_branch_either_sufficient(self):
        result = summarize({"00": 0, "10": 900, "01": 900, "11": 900, "R": 900})
        self.assertEqual(result["branch"], "EITHER_SUFFICIENT")

    def test_branch_joint_over_repair(self):
        result = summarize({"00": 0, "10": 1000, "01": 0, "11": 800, "R": 800})
        self.assertEqual(result["categories"]["H"], "JOINT_WORSE")
        self.assertEqual(result["branch"], "JOINT_OVER_REPAIR")

    def test_branch_partial(self):
        result = summarize({"00": 0, "10": 840, "01": 0, "11": 900, "R": 900})
        self.assertEqual(result["categories"], {"H": "UNCERTAIN", "L": "POSITIVE_INCREMENT"})
        self.assertEqual(result["branch"], "PARTIAL")

    def test_reference_health_gate(self):
        result = summarize({"00": 0, "10": 749, "01": 0, "11": 749, "R": 749})
        self.assertEqual(result["status"], "NO_IDENTIFICATION")
        self.assertIs(result["gates"]["reference_health"]["pass"], False)
        self.assertIsNone(result["categories"])
        self.assertIsNone(result["branch"])
        self.assertIsNone(result["contrasts"]["H"]["category"])
        passing = summarize({"00": 0, "10": 750, "01": 0, "11": 750, "R": 750})
        self.assertEqual(passing["status"], "VALID_RUN")

    def test_fault_damage_gate(self):
        result = summarize({"00": 801, "10": 900, "01": 900, "11": 900, "R": 900})
        self.assertEqual(result["status"], "NO_IDENTIFICATION")
        self.assertIs(result["gates"]["fault_damage"]["pass"], False)
        self.assertIsNone(result["categories"])
        boundary = summarize({"00": 800, "10": 900, "01": 900, "11": 900, "R": 900})
        self.assertIs(boundary["gates"]["fault_damage"]["pass"], True)
        self.assertEqual(boundary["status"], "VALID_RUN")

    def test_all_success_and_all_failure_give_no_identification(self):
        everything = summarize({arm: 1000 for arm in ARM_CODES})
        self.assertEqual(everything["status"], "NO_IDENTIFICATION")
        self.assertIs(everything["gates"]["reference_health"]["pass"], True)
        self.assertIs(everything["gates"]["fault_damage"]["pass"], False)
        nothing = summarize({arm: 0 for arm in ARM_CODES})
        self.assertEqual(nothing["status"], "NO_IDENTIFICATION")
        self.assertIs(nothing["gates"]["reference_health"]["pass"], False)
        self.assertIsNone(nothing["branch"])

    def test_joint_reference_mismatch_is_a_technical_stop(self):
        result = summarize({"00": 0, "10": 900, "01": 0, "11": 900, "R": 900}, steps={"R": 41})
        self.assertEqual(result["status"], "STOP_TECHNICAL")
        self.assertIsNone(result["categories"])
        self.assertEqual(result["gates"]["technical"]["joint_reference_mismatches"], 1000)

    def test_wrong_opportunity_count_is_a_technical_stop(self):
        result = summarize({"00": 0, "10": 900, "01": 0, "11": 900, "R": 900}, n=999)
        self.assertEqual(result["status"], "STOP_TECHNICAL")
        self.assertIsNone(result["categories"])
        self.assertIsNone(result["branch"])

    def test_same_counts_with_different_pairing_give_different_cells(self):
        aligned = stat_pairs({"00": 0, "10": 500, "01": 0, "11": 500, "R": 500})
        crossed = copy.deepcopy(aligned)
        for index, pair in enumerate(crossed):
            pair["outcomes"]["10"] = int(index >= 500)
        first = stats.summarize_pairs(aligned, REAL_PARAMS)
        second = stats.summarize_pairs(crossed, REAL_PARAMS)
        self.assertEqual(first["success_counts"]["10"], second["success_counts"]["10"])
        self.assertEqual((first["contrasts"]["H"]["a"], first["contrasts"]["H"]["b"]), (0, 0))
        self.assertEqual((second["contrasts"]["H"]["a"], second["contrasts"]["H"]["b"]), (500, 500))

    def test_descriptive_fields_are_reported(self):
        result = summarize({"00": 0, "10": 900, "01": 0, "11": 900, "R": 900}, steps={"10": 43})
        descriptive = result["descriptive"]
        self.assertEqual(descriptive["delta_joint"], 0.9)
        self.assertEqual(descriptive["delta_ref"], 0.0)
        self.assertEqual(descriptive["steps_to_success_arm10_minus_arm11_when_both_succeed"]["median"], 3.0)
        self.assertEqual(descriptive["steps_to_success_arm10_minus_arm11_when_both_succeed"]["sign_counts"]["positive"], 900)
        self.assertEqual(descriptive["first_post_event_proposal_diff_10_vs_11"]["count"], 0)
        self.assertEqual(descriptive["t_star_l2_norm"]["mean"], 5.0)
        self.assertEqual(descriptive["t_star_l2_norm"]["all_zero_count"], 0)

    def test_non_binary_outcome_is_rejected(self):
        broken = stat_pairs({arm: 900 for arm in ARM_CODES})
        broken[0]["outcomes"]["10"] = True
        with self.assertRaises(stats.StatisticsContractError):
            stats.summarize_pairs(broken, REAL_PARAMS)


# --------------------------------------------------------------------------
# whole run
# --------------------------------------------------------------------------

def run_records(seeds=(101, 102, 103, 104), overrides=None, **common):
    return [
        {"opportunity_id": f"{seed}:{OPPORTUNITY_STEP}", "receipts": five_arms(overrides, seed=seed, **common)}
        for seed in seeds
    ]


class RunRecalculationTests(unittest.TestCase):
    def run_small(self, records, **kwargs):
        return recalculate_run(records, parameters=PARAMS, **kwargs)

    def assert_technical_stop(self, result, technical_status):
        self.assertEqual(result["status"], "STOP_TECHNICAL")
        self.assertEqual(result["technical_status"], technical_status, result.get("reason"))
        self.assertIsNone(result["categories"])
        self.assertIsNone(result["branch"])
        self.assertIsNone(result["contrasts"])
        self.assertEqual(result["pairs_recalculated"], 0)

    def test_complete_run_gets_gates_and_a_branch(self):
        result = self.run_small(run_records(overrides={"00": {"final_reward": 0.0}}))
        self.assertEqual(result["status"], "VALID_RUN")
        self.assertEqual(result["pairs_recalculated"], 4)
        self.assertEqual(result["success_counts"], {"00": 0, "10": 4, "01": 4, "11": 4, "R": 4})
        self.assertEqual(result["categories"], {"H": "UNCERTAIN", "L": "UNCERTAIN"})
        self.assertEqual(result["branch"], "PARTIAL")

    def test_complete_run_without_fault_damage_gets_no_category(self):
        result = self.run_small(run_records())
        self.assertEqual(result["status"], "NO_IDENTIFICATION")
        self.assertIsNone(result["categories"])

    def test_missing_opportunity_file_gives_no_category(self):
        self.assert_technical_stop(self.run_small(run_records()[:3]), "UNMATCHED")

    def test_extra_opportunity_file_gives_no_category(self):
        self.assert_technical_stop(self.run_small(run_records((101, 102, 103, 104, 105))), "UNMATCHED")

    def test_duplicate_opportunity_gives_no_category(self):
        records = run_records()
        records[3] = copy.deepcopy(records[0])
        self.assert_technical_stop(self.run_small(records), "UNMATCHED")

    def test_missing_arm_inside_a_file_gives_no_category(self):
        records = run_records()
        records[1]["receipts"] = records[1]["receipts"][:4]
        self.assert_technical_stop(self.run_small(records), "UNMATCHED")

    def test_repeated_arm_inside_a_file_gives_no_category(self):
        records = run_records()
        records[1]["receipts"][4] = copy.deepcopy(records[1]["receipts"][0])
        self.assert_technical_stop(self.run_small(records), "UNMATCHED")

    def test_one_rejected_receipt_stops_the_whole_run(self):
        records = run_records()
        records[2]["receipts"][1]["event"]["restoration"]["ledger"] = {"stage": 2, "writes": 2}
        self.assert_technical_stop(self.run_small(records), "FAILED")

    def test_technical_failure_is_not_counted_as_zero(self):
        records = run_records()
        records[2]["receipts"][0]["technical_status"] = "FAILED"
        records[2]["receipts"][0]["exception"] = "RuntimeError"
        self.assert_technical_stop(self.run_small(records), "FAILED")

    def test_joint_reference_mismatch_stops_the_run(self):
        records = run_records()
        records[0]["receipts"] = five_arms({"R": {"total_steps": 6}}, seed=101)
        self.assert_technical_stop(self.run_small(records), "FAILED")

    def test_receipt_filed_under_another_opportunity_stops_the_run(self):
        records = run_records()
        records[0]["receipts"][0] = make_receipt("00", seed=102)
        self.assert_technical_stop(self.run_small(records), "UNMATCHED")

    def test_seed_outside_the_frozen_block_stops_the_run(self):
        self.assert_technical_stop(self.run_small(run_records(), seed_range=(102, 999)), "FAILED")

    def test_other_run_id_stops_the_run(self):
        self.assert_technical_stop(self.run_small(run_records(), run_id="V3_FRESH_FACTORIAL_2026_11_11"), "UNMATCHED")

    def test_real_lock_requires_exactly_1000_opportunities(self):
        result = recalculate_run(run_records(), parameters=REAL_PARAMS)
        self.assert_technical_stop(result, "UNMATCHED")
        self.assertIn("expected 1000", result["reason"])


# --------------------------------------------------------------------------
# runner: static properties and a scripted end-to-end run without torch/minigrid
# --------------------------------------------------------------------------

RUNNER_SOURCE = (ROOT / "src" / "babyai_ledger" / "ablation" / "runner.py").read_text(encoding="utf-8")


class RunnerStaticTests(unittest.TestCase):
    def test_importing_the_runner_starts_nothing(self):
        for name in ("torch", "minigrid", "gymnasium"):
            self.assertNotIn(name, sys.modules)
        tree = ast.parse(RUNNER_SOURCE)
        top_level = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                top_level.add(node.module.split(".")[0])
        self.assertFalse(top_level & {"torch", "minigrid", "gymnasium", "numpy", "experiments", "tools"})

    def test_runner_never_references_legacy_entry_points_or_missing_helpers(self):
        tree = ast.parse(RUNNER_SOURCE)
        legacy_attributes = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "legacy"
        }
        self.assertFalse(legacy_attributes & {"execute", "main", "scan_seed", "run_arm", "_to_json", "_json_value", "apply_operator", "_execute_intervention_step"})
        self.assertTrue(legacy_attributes <= set(runner.LEGACY_HELPERS))
        import babyai_ledger.ablation.rollback_confirmation as legacy

        for name in runner.LEGACY_HELPERS:
            self.assertTrue(callable(getattr(legacy, name)), name)
        self.assertFalse(hasattr(legacy, "_to_json"))

    def test_runner_has_no_branch_on_arm_names(self):
        tree = ast.parse(RUNNER_SOURCE)
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                for operand in operands:
                    if isinstance(operand, ast.Constant):
                        self.assertNotIn(operand.value, ARM_CODES, ast.dump(node))
                    if isinstance(operand, (ast.Tuple, ast.List, ast.Set)):
                        for element in operand.elts:
                            if isinstance(element, ast.Constant):
                                self.assertNotIn(element.value, ARM_CODES, ast.dump(node))

    def test_recalc_carrier_constants_equal_the_source(self):
        import babyai_ledger.ablation.rollback_confirmation as legacy
        from babyai_ledger.memory.base import subgoals

        self.assertEqual(recalc.COLORS, subgoals.COLORS)
        self.assertEqual(recalc.DOOR_OBJECT_INDEX, subgoals.DOOR_OBJECT_INDEX)
        self.assertEqual(recalc.DOOR_OBJECT_INDEX, legacy.DOOR_OBJECT_INDEX)
        self.assertEqual(recalc.DOOR_CLOSED_STATE, legacy.DOOR_CLOSED_STATE)
        self.assertEqual(recalc.FRONT_CELL, legacy.FRONT_CELL)
        self.assertEqual(recalc.MISSION_RE.pattern, legacy.COLOR_RE.pattern)
        self.assertEqual(LOCK["toggle_action"], legacy.TOGGLE_ACTION)
        self.assertEqual(LOCK["start_previous_action"], legacy.START_ACTION)
        self.assertEqual(LOCK["horizon_steps"], legacy.MAX_STEPS)
        self.assertEqual(LOCK["dev_regression"]["scan_seed_start"], legacy.SEEDS[0])
        self.assertEqual(LOCK["dev_regression"]["opportunities"], legacy.MAX_OPPORTUNITIES)
        self.assertEqual(set(LOCK["legacy_equivalence"].values()) - set(legacy.ARMS), set())

    def test_attempt_directories(self):
        self.assertEqual(runner.attempt_run_id(LOCK, "dev", 1), "V3_DEV_REGRESSION_2026_11_11")
        self.assertEqual(runner.attempt_run_id(LOCK, "dev", 2), "V3_DEV_REGRESSION_2026_11_11_ATTEMPT2")
        self.assertEqual(runner.attempt_run_id(LOCK, "dev", 3), "V3_DEV_REGRESSION_2026_11_11_ATTEMPT3")
        self.assertEqual(runner.attempt_run_id(LOCK, "formal", 1), "V3_FRESH_FACTORIAL_2026_11_11")
        for mode, attempt in (("dev", 0), ("dev", 4), ("dev", True), ("formal", 2)):
            with self.assertRaises(runner.RunnerStop):
                runner.attempt_run_id(LOCK, mode, attempt)
        with self.assertRaises(runner.RunnerStop):
            runner.static_preflight("formal", attempt=2)
        with self.assertRaises(runner.RunnerStop):
            runner.static_preflight("dev", resume=True)

    def verdict(self, text, prefix="ADMISSION_VERDICT:", line="ADMISSION_VERDICT: PASS"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "REPORT.md"
            path.write_text(text, encoding="utf-8")
            return runner.verdict_is(path, prefix, line)

    def test_verdict_line_must_be_single_and_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(runner.verdict_is(Path(folder) / "absent.md", "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"))
        self.assertTrue(self.verdict("# review\n\nADMISSION_VERDICT: PASS\n\ntext\n"))
        self.assertTrue(self.verdict("ADMISSION_VERDICT: PASS\r\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: FINDINGS\n"))
        self.assertFalse(self.verdict("no verdict line here\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: PASS (with conditions)\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT:PASS\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: PASSED\n"))

    def test_report_quoting_the_pass_line_with_a_findings_verdict_is_blocked(self):
        quoted = (
            "# 准入复核\n\n"
            "ADMISSION_VERDICT: FINDINGS\n\n"
            "实现方的准入门要求文件含一行 `ADMISSION_VERDICT: PASS`，本报告没有给出那一行。\n"
            "> 任务书原文：ADMISSION_VERDICT: PASS\n"
            "```text\n写法固定为 ADMISSION_VERDICT: PASS 或 FINDINGS\n```\n"
        )
        self.assertIn("ADMISSION_VERDICT: PASS", quoted)
        self.assertFalse(self.verdict(quoted))
        # A quote alone, with no verdict line at all, is not a pass either.
        self.assertFalse(self.verdict("see the line `ADMISSION_VERDICT: PASS` in the task\n"))
        self.assertFalse(self.verdict("> ADMISSION_VERDICT: PASS\n"))

    def test_two_verdict_lines_are_blocked(self):
        self.assertFalse(self.verdict("ADMISSION_VERDICT: PASS\nADMISSION_VERDICT: FINDINGS\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: FINDINGS\n\nADMISSION_VERDICT: PASS\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: PASS\nADMISSION_VERDICT: PASS\n"))
        # A copy inside a code block is still a line that starts with the keyword.
        self.assertFalse(self.verdict("ADMISSION_VERDICT: FINDINGS\n```text\nADMISSION_VERDICT: PASS\n```\n"))
        self.assertFalse(self.verdict("ADMISSION_VERDICT: PASS\n    ADMISSION_VERDICT: FINDINGS\n"))
        self.assertFalse(self.verdict("  ADMISSION_VERDICT: PASS\n"))

    def test_same_line_rule_for_review_verdict_and_go_formal(self):
        review = dict(prefix="REVIEW_VERDICT:", line="REVIEW_VERDICT: PASS")
        self.assertTrue(self.verdict("REVIEW_VERDICT: PASS\n", **review))
        self.assertFalse(self.verdict("REVIEW_VERDICT: FAIL\n任务书写法：`REVIEW_VERDICT: PASS`\n", **review))
        self.assertFalse(self.verdict("REVIEW_VERDICT: PASS\nREVIEW_VERDICT: FAIL\n", **review))
        go = dict(prefix="GO_FORMAL", line="GO_FORMAL")
        self.assertTrue(self.verdict("# 总督放行\n\nGO_FORMAL\n", **go))
        self.assertFalse(self.verdict("GO_FORMAL 尚未发出\n", **go))
        self.assertFalse(self.verdict("等待总督发 GO_FORMAL\n", **go))
        self.assertFalse(self.verdict("GO_FORMAL\nGO_FORMAL_WITHDRAWN\n", **go))
        self.assertNotIn(" in admission", RUNNER_SOURCE)
        self.assertNotIn(".read_text(encoding=\"utf-8\")", RUNNER_SOURCE.split("def verdict_is")[1].split("def round_files")[0])

    def test_latest_round_decides_and_round2_overrides_the_first_round(self):
        stem = "ADMISSION_REVIEW_V3_2026-11-11"
        args = (stem, "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS")
        self.assertEqual(runner.admission_stem(LOCK["dev_prerequisites"]["admission_review_glob"]), stem)
        self.assertEqual(runner.admission_stem(LOCK["formal_prerequisites"]["admission_review_glob"]), stem)
        with self.assertRaises(runner.RunnerStop):
            runner.admission_stem("ADMISSION_*_V3*_ZH.md")
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
            first = directory / f"{stem}_ZH.md"
            first.write_text("ADMISSION_VERDICT: FINDINGS\n", encoding="utf-8")
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
            second = directory / f"{stem}_ROUND2_ZH.md"
            second.write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertTrue(runner.latest_round_verdict_is(directory, *args))
            self.assertEqual(sorted(runner.round_files(directory, stem)), [1, 2])
            # A later round that is not PASS overrides an earlier PASS.
            third = directory / f"{stem}_ROUND3_ZH.md"
            third.write_text("ADMISSION_VERDICT: FINDINGS\n引用：`ADMISSION_VERDICT: PASS`\n", encoding="utf-8")
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
            third.write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertTrue(runner.latest_round_verdict_is(directory, *args))
            # Round numbers are compared as numbers, not as text.
            (directory / f"{stem}_ROUND10_ZH.md").write_text("ADMISSION_VERDICT: FINDINGS\n", encoding="utf-8")
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / f"{stem}_ZH.md").write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertTrue(runner.latest_round_verdict_is(directory, *args))
            # An unrecognised file under the same stem makes "latest" ambiguous.
            (directory / f"{stem}_FINAL_ZH.md").write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertIsNone(runner.round_files(directory, stem))
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / f"{stem}_ZH.md").write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            (directory / f"{stem}_ROUND1_ZH.md").write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertFalse(runner.latest_round_verdict_is(directory, *args))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            review = ("INDEPENDENT_REVIEW_V3", "REVIEW_VERDICT:", "REVIEW_VERDICT: PASS")
            self.assertEqual(LOCK["formal_prerequisites"]["independent_review_stem"], review[0])
            (directory / "INDEPENDENT_REVIEW_V3_ROUND1_ZH.md").write_text("REVIEW_VERDICT: PASS\n", encoding="utf-8")
            self.assertTrue(runner.latest_round_verdict_is(directory, *review))
            (directory / "INDEPENDENT_REVIEW_V3_ROUND2_ZH.md").write_text("REVIEW_VERDICT: FAIL\n", encoding="utf-8")
            self.assertFalse(runner.latest_round_verdict_is(directory, *review))

    def test_first_round_findings_report_on_disk_does_not_open_the_gate(self):
        stem = runner.admission_stem(LOCK["dev_prerequisites"]["admission_review_glob"])
        first = state_core.DOCS_DIR / f"{stem}_ZH.md"
        if not first.is_file():
            self.skipTest("first-round admission review is not on disk")
        self.assertFalse(runner.verdict_is(first, "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"))

    def test_done_actions_environment_variable_blocks_startup(self):
        self.assertNotIn("BABYAI_DONE_ACTIONS", os.environ)
        for value in ("1", "", "0"):
            os.environ["BABYAI_DONE_ACTIONS"] = value
            try:
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.static_preflight("dev")
                self.assertIn("BABYAI_DONE_ACTIONS", str(caught.exception))
            finally:
                del os.environ["BABYAI_DONE_ACTIONS"]

    def test_process_record_holds_package_locations_and_cudnn_flags(self):
        cudnn = types.SimpleNamespace(deterministic=False, benchmark=True)
        fake_torch = types.SimpleNamespace(backends=types.SimpleNamespace(cudnn=cudnn))
        plan = {"versions": {"torch": "x"}, "package_locations": {"gymnasium": "G:/g", "minigrid": "M:/m"}}
        record = runner.process_environment_record(plan, fake_torch)
        self.assertEqual(record["package_locations"], {"gymnasium": "G:/g", "minigrid": "M:/m"})
        self.assertEqual((record["cudnn_deterministic"], record["cudnn_benchmark"]), (False, True))
        self.assertIs(record["BABYAI_DONE_ACTIONS_set"], False)
        cudnn.deterministic, cudnn.benchmark = True, False
        record = runner.process_environment_record(plan, fake_torch)
        self.assertEqual((record["cudnn_deterministic"], record["cudnn_benchmark"]), (True, False))
        # The runner records the flags; it never assigns them.
        self.assertIsNone(re.search(r"cudnn\.(deterministic|benchmark)\s*=[^=]", RUNNER_SOURCE))
        self.assertIn("**environment_record", RUNNER_SOURCE)
        self.assertIn("process_record=environment_record", RUNNER_SOURCE)

    def test_total_wall_clock_cap_sums_dev_attempts_and_the_formal_run(self):
        def ledger(directory, seconds):
            directory.mkdir(parents=True)
            rows = [{"run_elapsed_seconds": seconds / 2}, {"run_elapsed_seconds": seconds}]
            (directory / "BUDGET_LEDGER.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ledger(root / "V3_DEV_REGRESSION_2026_11_11", 1000.0)
            ledger(root / "V3_DEV_REGRESSION_2026_11_11_ATTEMPT2", 1500.0)
            ledger(root / "V3_FRESH_FACTORIAL_2026_11_11", 20000.0)
            (root / "SOMETHING_ELSE").mkdir()
            formal = root / "V3_FRESH_FACTORIAL_2026_11_11"
            self.assertEqual(runner.recorded_run_seconds(formal), 20000.0)
            self.assertEqual(runner.recorded_run_seconds(root / "SOMETHING_ELSE"), 0.0)
            self.assertEqual(runner.other_run_seconds(LOCK, root, formal), {"dev": 2500.0, "formal": 0.0})
            third = root / "V3_DEV_REGRESSION_2026_11_11_ATTEMPT3"
            self.assertEqual(runner.other_run_seconds(LOCK, root, third), {"dev": 2500.0, "formal": 20000.0})
        caps = dict(output_cap=10**9, every=25)
        with tempfile.TemporaryDirectory() as folder:
            # Formal sub-cap not reached (20000 < 28800) but dev + formal exceeds 32400.
            budget = runner.Budget(Path(folder), wall_cap=28800, mode="formal", total_cap=32400, other_mode_elapsed=12500.0, prior_elapsed=20000.0, **caps)
            self.assertGreater(budget.total_elapsed, 32400)
            self.assertLess(budget.elapsed, 28800)
            with self.assertRaises(runner.RunnerStop) as caught:
                budget.transition()
            self.assertEqual(caught.exception.status, "STOP_BUDGET")
            self.assertIn("total wall-clock cap", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            # Under both caps: runs on, and the ledger row carries the all-runs total.
            budget = runner.Budget(Path(folder), wall_cap=28800, mode="formal", total_cap=32400, other_mode_elapsed=3000.0, prior_elapsed=0.0, **caps)
            budget.transition()
            budget.checkpoint({"event": "seed_scanned"})
            row = json.loads((Path(folder) / "BUDGET_LEDGER.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertGreaterEqual(row["total_elapsed_seconds_all_runs"], 3000.0)
            self.assertLess(row["cumulative_elapsed_seconds"], 3000.0)
        with tempfile.TemporaryDirectory() as folder:
            # The sub-cap still stops first when it is the tighter one.
            budget = runner.Budget(Path(folder), wall_cap=3600, mode="dev", total_cap=32400, prior_elapsed=3601.0, **caps)
            with self.assertRaises(runner.RunnerStop) as caught:
                budget.transition()
            self.assertIn("cumulative wall-clock cap", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            # Time spent before the budget object existed (controller loading) counts.
            import time as clock

            budget = runner.Budget(Path(folder), wall_cap=100, mode="dev", total_cap=32400, started=clock.monotonic() - 500.0, **caps)
            with self.assertRaises(runner.RunnerStop):
                budget.transition()

    def test_repair_after_formal_files_is_a_distinct_stop(self):
        self.assertIn('lock["repair_policy"]["after_formal_files_status"]', RUNNER_SOURCE)
        stop = runner.RunnerStop("x", LOCK["repair_policy"]["after_formal_files_status"])
        self.assertEqual(stop.status, "STOP_PROTOCOL_REPAIR_PENDING_REAUTHORIZATION")

    def test_ledger_list_and_object_are_converted_explicitly(self):
        self.assertEqual(state_core.ledger_to_pair({"stage": 1, "writes": 1}), [1, 1])
        self.assertEqual(state_core.pair_to_ledger([2, 2]), {"stage": 2, "writes": 2})
        for arm in ARM_CODES:
            pair = FROZEN["arms"]["state_after_restoration"][arm]["ledger"]
            self.assertIs(type(pair), list)
            self.assertEqual(state_core.ledger_to_pair(state_core.pair_to_ledger(pair)), pair)
        # The two shapes never compare equal by themselves, so a direct comparison always fails.
        self.assertNotEqual({"stage": 1, "writes": 1}, [1, 1])
        self.assertFalse(exact_json_equal({"stage": 1, "writes": 1}, [1, 1]))
        for bad in ({"stage": True, "writes": 1}, {"stage": 1}, {"stage": 1, "writes": 1, "x": 0}, [1, 1], {"stage": 1.0, "writes": 1}):
            with self.assertRaises(StateContractError, msg=str(bad)):
                state_core.ledger_to_pair(bad)
        for bad in ([1], [1, True], (1, 1), {"stage": 1, "writes": 1}, [1, 1, 1]):
            with self.assertRaises(StateContractError, msg=str(bad)):
                state_core.pair_to_ledger(bad)
        self.assertIn("ledger_to_pair(ledger_after_restore) != frozen_state[\"ledger\"]", RUNNER_SOURCE)
        self.assertIsNone(re.search(r"_ledger_of\([^)]*\)\s*[!=]=\s*\w+\[\"ledger\"\]", RUNNER_SOURCE))
        recalc_source = (ROOT / "tools" / "babyai_v2_state_component_ablation_2026_11_07" / "recalc.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\[\"ledger\"\]\s*[!=]=\s*(expected_state|table\[)", recalc_source))
        self.assertGreaterEqual(recalc_source.count("_ledger_pair("), 8)
        # A receipt that stores a ledger in the frozen list shape is rejected, not coerced.
        for section in ("snapshot", "after_action_and_write", "restoration"):
            receipt = make_receipt("10")
            receipt["event"][section]["ledger"] = [1, 1]
            with self.assertRaises(ReceiptError) as caught:
                recalculate_episode(receipt, parameters=PARAMS)
            self.assertEqual(caught.exception.status, "FAILED")
        receipt = make_receipt("10")
        receipt["trace"][3]["consumed_state"]["ledger"] = [1, 1]
        with self.assertRaises(ReceiptError):
            recalculate_episode(receipt, parameters=PARAMS)

    def test_projected_formal_time_formula(self):
        dev = LOCK["dev_regression"]
        self.assertAlmostEqual(runner.projected_formal_seconds(dev, 48.0, 96.0, 4.0), (1000 / 48) * (48 + 96 + 12 * 4))

    def test_budget_checks_wall_clock_every_step_and_output_only_at_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            budget = runner.Budget(directory, wall_cap=1000, output_cap=50, every=25, mode="dev")
            (directory / "big.bin").write_bytes(b"x" * 500)
            for _ in range(24):
                budget.transition()
            with self.assertRaises(runner.RunnerStop) as caught:
                budget.checkpoint({"event": "opportunity_written"})
            self.assertEqual(caught.exception.status, "STOP_BUDGET")
            self.assertEqual(budget.transitions, 24)
        with tempfile.TemporaryDirectory() as folder:
            budget = runner.Budget(Path(folder), wall_cap=-1.0, output_cap=10**9, every=25, mode="dev")
            with self.assertRaises(runner.RunnerStop) as caught:
                budget.transition()
            self.assertEqual(caught.exception.status, "STOP_BUDGET")
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            first = runner.Budget(directory, wall_cap=1000, output_cap=10**9, every=2, mode="formal")
            for _ in range(5):
                first.transition()
            first.checkpoint({"event": "seed_scanned"})
            resumed = runner.Budget(directory, wall_cap=1000, output_cap=10**9, every=2, mode="formal")
            self.assertEqual(resumed.transitions, 5)
            self.assertGreaterEqual(resumed.run_elapsed, first.run_elapsed_prior)
            earlier = runner.Budget(directory, wall_cap=10.0, output_cap=10**9, every=2, mode="dev", prior_elapsed=11.0)
            with self.assertRaises(runner.RunnerStop):
                earlier.transition()

    def test_legacy_comparison_is_field_by_field_and_type_strict(self):
        receipt = make_receipt("11")
        event = receipt["event"]
        old = {
            "success": True, "reward": receipt["reward"], "steps": 5, "terminated": True, "truncated": False,
            "mission": MISSION, "opportunity_id": "101:2",
            "event": {
                "step": 2, "proposed_action": 1, "executed_action": 5,
                "stage_before_error": 1, "writes_before_error": 1,
                "stage_after_error_write": 2, "writes_after_error_write": 2,
                "stage_after_recovery": 1, "writes_after_recovery": 1,
                "snapshot_previous_action": 2, "snapshot_current_color": "green",
                "monitor": monitor_decision(True),
                "snapshot_hidden": [event["snapshot"]["navigation_hidden"], event["snapshot"]["task_hidden"]],
                "hidden_after_recovery": [event["restoration"]["navigation_hidden"], event["restoration"]["task_hidden"]],
            },
        }
        self.assertEqual(runner.compare_with_legacy(receipt, old), ([], 0.0))
        changed = copy.deepcopy(old)
        changed["steps"] = 6
        changed["success"] = 1
        changed["event"]["stage_after_recovery"] = 2
        changed["event"]["hidden_after_recovery"][1][0][0] += 0.001
        mismatches, difference = runner.compare_with_legacy(receipt, changed)
        self.assertEqual(mismatches, ["success", "steps", "ledger.stage_after_recovery"])
        self.assertAlmostEqual(difference, 0.001)

    def test_scan_record_keys_equal_the_old_scan_file(self):
        legacy_rows = state_core.load_strict_json(ROOT / LOCK["dev_regression"]["legacy_scan_file"])
        self.assertEqual(len(legacy_rows), LOCK["dev_regression"]["scan_rows"])
        found = [row for row in legacy_rows if row["opportunity_found"]]
        self.assertEqual(len(found), LOCK["dev_regression"]["opportunities"])
        self.assertEqual(list(legacy_rows[0]), ["seed", "opportunity_found", "pre_event_record"])
        self.assertEqual(
            list(found[0]["pre_event_record"]),
            ["seed", "step", "mission", "stage", "writes", "front_cell", "proposed_action", "previous_action"],
        )
        self.assertNotIn("opportunity_id", found[0]["pre_event_record"])


class ScriptedEnv:
    """Deterministic stand-in for the carrier; it ignores the seed on purpose."""

    fronts = ([4, 0, 1], [4, 0, 0], [4, 3, 1], [4, 3, 0], [4, 1, 1], [4, 2, 1], [1, 0, 0])

    def __init__(self, holder):
        import numpy as np

        self.np = np
        self.t = 0
        self.closed = False
        holder["env"] = self
        holder["created"] = holder.get("created", 0) + 1

    def _observation(self):
        front = self.fronts[min(self.t, len(self.fronts) - 1)]
        return {"image": self.np.array(image(front), dtype=self.np.int64), "direction": 0, "mission": MISSION}

    def reset(self, seed=None):
        self.t = 0
        self.seed = seed
        return self._observation(), {}

    def step(self, action):
        self.t += 1
        done = self.t == 6
        return self._observation(), (carrier_reward(self.t) if done else 0), done, False, {}

    def close(self):
        self.closed = True


class StubBudget:
    def __init__(self):
        self.transitions = 0
        self.checkpoints = []
        self.elapsed = 0.0
        self.run_elapsed = 0.0

    def transition(self):
        self.transitions += 1

    def checkpoint(self, extra, measure=True):
        self.checkpoints.append(extra)


def scripted_runtime(parameters=PARAMS, run_id="fixture-run", budget=None):
    import numpy as np
    import babyai_ledger.ablation.rollback_confirmation as legacy

    holder = {}
    nav_n = parameters["receipt_shapes"]["navigation_hidden"][1]
    task_n = parameters["receipt_shapes"]["task_hidden"][1]
    proposals = (5, 2, 1, 2, 5, 5)

    def model_call(model, vocab, obs, previous_action, hidden, tracker, device, reset_task):
        t = holder["env"].t
        if hidden is None:
            navigation, task = np.zeros((1, nav_n)), np.zeros((1, task_n))
        else:
            navigation, task = hidden
        if reset_task:
            task = np.zeros_like(task)
        holder.setdefault("calls", []).append(
            {"t": t, "task_in": task.tolist(), "navigation_in": navigation.tolist(), "stage": tracker.stage,
             "previous_action": int(previous_action), "reset_task": bool(reset_task)}
        )
        next_navigation = navigation * 0.5 + (t + 1)
        next_task = task * 0.5 + (tracker.stage + 1) + 0.25 * t
        values = np.zeros(7)
        values[proposals[t]] = 1.0
        return proposals[t], (next_navigation, next_task), values

    def mission_tensors(vocab, mission, device):
        color = mission.split()[2]
        return np.array(tokens(color)), np.array([[True, True, True, True]])

    fake_legacy = types.SimpleNamespace(
        make_three_stage_env=lambda: ScriptedEnv(holder),
        parse_three_subgoals=legacy.parse_three_subgoals,
        _model_call=model_call,
        _opportunity=legacy._opportunity,
        opportunity_window_open=legacy.opportunity_window_open,
        _monitor_decision=legacy._monitor_decision,
        visible_valid_toggle=legacy.visible_valid_toggle,
        _copy_hidden=legacy._copy_hidden,
        _zeros_like=legacy._zeros_like,
        _mission_tensors=mission_tensors,
    )
    fake_torch = types.SimpleNamespace(
        zeros=lambda shape, device=None: np.zeros(shape),
        equal=lambda left, right: bool(np.array_equal(left, right)),
    )
    model = types.SimpleNamespace(binding_config=types.SimpleNamespace(navigation_dim=nav_n, task_dim=task_n))
    return {
        "model": model,
        "vocab": None,
        "torch": fake_torch,
        "legacy": fake_legacy,
        "device": "cpu-fixture",
        "parameters": parameters,
        "budget": budget or StubBudget(),
        "run_id": run_id,
        "holder": holder,
    }


def on_disk(value):
    return state_core.loads_strict_json(json.dumps(value, allow_nan=False))


class ScriptedRunnerTests(ReceiptCase):
    def run_five(self, runtime=None):
        runtime = runtime or scripted_runtime()
        record, reason = runner.scan_seed(runtime, 101)
        self.assertIsNone(reason)
        receipts = [on_disk(runner.run_arm(runtime, record, arm)) for arm in ARM_CODES]
        return runtime, record, receipts

    def test_scan_record_has_the_legacy_shape(self):
        runtime = scripted_runtime()
        record, reason = runner.scan_seed(runtime, 101)
        self.assertIsNone(reason)
        self.assertEqual(
            record,
            {"seed": 101, "step": 2, "mission": MISSION, "stage": 1, "writes": 1,
             "front_cell": [4, 3, 1], "proposed_action": 1, "previous_action": 2},
        )
        self.assertEqual(runtime["budget"].transitions, 2)
        self.assertIs(runtime["holder"]["env"].closed, True)

    def test_first_qualifying_step_on_the_horizon_step_is_no_opportunity(self):
        lock = small_lock(**{
            "horizon_steps": 3,
            "eligibility_step_range": [0, 1],
            "outcome_rule.truncation_legal_action_index": 2,
            "outcome_rule.both_flags_legal_action_index": 2,
        })
        runtime = scripted_runtime(lock_parameters(lock))
        self.assertEqual(runner.scan_seed(runtime, 101), (None, "first_qualifying_step_is_horizon_step"))

    def test_scripted_five_arm_receipts_are_accepted_by_the_recalculator(self):
        runtime, _record, receipts = self.run_five()
        result = pairs(receipts, run_id="fixture-run")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["outcomes"], {arm: 1 for arm in ARM_CODES})
        self.assertEqual({receipt["steps"] for receipt in receipts}, {6})
        self.assertEqual({receipt["reward"] for receipt in receipts}, {carrier_reward(6)})
        for receipt in receipts:
            self.assertIs(type(receipt["reward"]), float)
            self.assertEqual(receipt["trace"][2]["executed_action"], 5)

    def test_scripted_restoration_follows_the_frozen_table(self):
        _runtime, _record, receipts = self.run_five()
        table = FROZEN["arms"]["state_after_restoration"]
        for receipt in receipts:
            arm = receipt["arm"]
            event = receipt["event"]
            restoration = event["restoration"]
            self.assertEqual([restoration["ledger"]["stage"], restoration["ledger"]["writes"]], table[arm]["ledger"])
            self.assertEqual(restoration["navigation_hidden"], event["snapshot"]["navigation_hidden"])
            expected_task = event["snapshot"]["task_hidden"] if table[arm]["task_hidden"] == "T_star" else zeros(3)
            self.assertEqual(restoration["task_hidden"], expected_task)
            self.assertEqual(restoration["mask"], ARM_MASKS[arm])
            self.assertIs(event["monitor"]["decision"]["trigger"], arm != "R")
            expected_after = [2, 2] if arm != "R" else [1, 1]
            self.assertEqual([event["after_action_and_write"]["ledger"]["stage"], event["after_action_and_write"]["ledger"]["writes"]], expected_after)
        self.assertNotEqual(receipts[0]["event"]["snapshot"]["task_hidden"], zeros(3))

    def test_consumed_state_is_the_input_of_the_step_after_the_event(self):
        for arm in ARM_CODES:
            runtime = scripted_runtime()
            record, _reason = runner.scan_seed(runtime, 101)
            runtime["holder"]["calls"] = []
            receipt = on_disk(runner.run_arm(runtime, record, arm))
            call = next(item for item in runtime["holder"]["calls"] if item["t"] == 3)
            consumed = receipt["trace"][3]["consumed_state"]
            restoration = receipt["event"]["restoration"]
            self.assertEqual(consumed["task_hidden"], call["task_in"])
            self.assertEqual(consumed["navigation_hidden"], call["navigation_in"])
            self.assertEqual(consumed["ledger"]["stage"], call["stage"])
            self.assertEqual((consumed["previous_action"], consumed["reset_task"]), (5, False))
            self.assertEqual((call["previous_action"], call["reset_task"]), (5, False))
            self.assertEqual(consumed["ledger"], restoration["ledger"])
            self.assertEqual(consumed["task_hidden"], restoration["task_hidden"])

    def test_later_real_progress_still_advances_the_ledger_and_clears_task_memory(self):
        runtime = scripted_runtime()
        record, _reason = runner.scan_seed(runtime, 101)
        runtime["holder"]["calls"] = []
        receipt = runner.run_arm(runtime, record, "10")
        self.assertIs(receipt["trace"][4]["ledger_advanced"], True)
        self.assertEqual(receipt["trace"][5]["stage_before"], 2)
        last_call = next(item for item in runtime["holder"]["calls"] if item["t"] == 5)
        self.assertEqual(last_call["task_in"], zeros(3))
        stuck = runner.run_arm(scripted_runtime(), record, "00")
        self.assertIs(stuck["trace"][4]["ledger_advanced"], False)

    def test_every_arm_replays_from_reset_and_closes_its_environment(self):
        runtime, record, _receipts = self.run_five()
        self.assertEqual(runtime["holder"]["created"], 1 + len(ARM_CODES))
        self.assertIs(runtime["holder"]["env"].closed, True)
        self.assertEqual(runtime["budget"].transitions, 2 + 6 * len(ARM_CODES))

    def test_replay_that_disagrees_with_the_roster_is_a_technical_stop(self):
        runtime = scripted_runtime()
        record, _reason = runner.scan_seed(runtime, 101)
        for field, value in (("step", 3), ("front_cell", [4, 4, 1]), ("proposed_action", 0), ("mission", "open the red door, then open the green door, then open the grey door")):
            changed = dict(record)
            changed[field] = value
            with self.assertRaises(runner.RunnerStop, msg=field):
                runner.run_arm(scripted_runtime(), changed, "11")

    def test_tampered_scripted_receipt_is_rejected(self):
        _runtime, _record, receipts = self.run_five()
        by_arm(receipts, "10")["trace"][1]["matched_prefix"]["ledger_before"]["stage"] = True
        self.rejected("FAILED", pairs, receipts)
        _runtime, _record, receipts = self.run_five()
        by_arm(receipts, "10")["event"]["restoration"]["task_hidden"] = copy.deepcopy(by_arm(receipts, "10")["event"]["snapshot"]["task_hidden"])
        self.rejected("FAILED", pairs, receipts)

    def formal_fixture(self, folder):
        directory = Path(folder)
        lock = small_lock(**{"paired_opportunities": 2, "episodes": 10, "gates.reference_health_min_successes": 2})
        lock_path = directory / "lock.json"
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        ledger_path = directory / "seed_ledger.json"
        ledger_path.write_text(json.dumps({"seed_pool_verdict": "CLEAN", "fallback_block": None}), encoding="utf-8")
        output = directory / "run"
        output.mkdir()
        return lock, lock_path, ledger_path, output

    def formal_process(self, lock, output):
        budget = runner.Budget(output, wall_cap=1000, output_cap=10**9, every=25, mode="formal")
        runtime = scripted_runtime(lock_parameters(lock), run_id=lock["runs"]["formal"]["run_id"], budget=budget)
        pool = {"start": 551000, "stop_inclusive": 566999, "source": "PRIMARY"}
        return runner._formal_run(runtime, lock, output, pool)

    def test_formal_run_writes_one_file_per_opportunity_and_recalculates(self):
        with tempfile.TemporaryDirectory() as folder:
            lock, lock_path, ledger_path, output = self.formal_fixture(folder)
            receipt = self.formal_process(lock, output)
            self.assertEqual(receipt["status"], "FORMAL_RAW_COMPLETE")
            self.assertEqual(receipt["scanned_seeds"], 2)
            files = sorted(item.name for item in (output / "opportunities").iterdir())
            self.assertEqual(files, ["551000_2.json", "551001_2.json"])
            self.assertEqual(list(output.rglob("*.tmp")), [])
            result = recalculate_directory(output, lock_path=lock_path, seed_ledger_path=ledger_path)
            self.assertEqual(result["status"], "NO_IDENTIFICATION", result.get("reason"))
            self.assertEqual(result["pairs_recalculated"], 2)
            self.assertEqual(result["success_counts"], {arm: 2 for arm in ARM_CODES})
            self.assertIsNone(result["categories"])
            self.assertTrue((output / "RECALCULATED_SUMMARY.json").is_file())

    def test_resume_keeps_existing_files_and_fills_only_missing_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            lock, _lock_path, _ledger_path, output = self.formal_fixture(folder)
            self.formal_process(lock, output)
            scan_path = output / "BLIND_OPPORTUNITY_SCAN.json"
            kept = output / "opportunities" / "551000_2.json"
            removed = output / "opportunities" / "551001_2.json"
            removed.unlink()
            (output / "FINAL_RECEIPT.json").unlink()
            before = (scan_path.read_bytes(), scan_path.stat().st_mtime_ns, kept.read_bytes(), kept.stat().st_mtime_ns)
            receipt = self.formal_process(lock, output)
            self.assertEqual(receipt["opportunity_files_kept_from_earlier_processes"], 1)
            self.assertEqual(receipt["opportunity_files_written_by_this_process"], 1)
            self.assertEqual(before, (scan_path.read_bytes(), scan_path.stat().st_mtime_ns, kept.read_bytes(), kept.stat().st_mtime_ns))
            self.assertTrue(removed.is_file())
            ledger_rows = (output / "BUDGET_LEDGER.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum('"process_start"' in row for row in ledger_rows), 2)

    def test_resume_stops_when_the_rescan_differs_from_the_stored_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            lock, _lock_path, _ledger_path, output = self.formal_fixture(folder)
            self.formal_process(lock, output)
            scan_path = output / "BLIND_OPPORTUNITY_SCAN.json"
            rows = json.loads(scan_path.read_text(encoding="utf-8"))
            rows[1]["pre_event_record"]["previous_action"] = 3
            scan_path.write_text(json.dumps(rows), encoding="utf-8")
            stored = scan_path.read_bytes()
            (output / "opportunities" / "551001_2.json").unlink()
            with self.assertRaises(runner.RunnerStop) as caught:
                self.formal_process(lock, output)
            self.assertIn("rescan differs", str(caught.exception))
            self.assertEqual(scan_path.read_bytes(), stored)
            self.assertFalse((output / "opportunities" / "551001_2.json").exists())

    def test_directory_recalculation_refuses_incomplete_or_foreign_data(self):
        with tempfile.TemporaryDirectory() as folder:
            lock, lock_path, ledger_path, output = self.formal_fixture(folder)
            self.formal_process(lock, output)
            (output / "opportunities" / "551001_2.json").unlink()
            result = recalculate_directory(output, lock_path=lock_path, seed_ledger_path=ledger_path, write=False)
            self.assertEqual((result["status"], result["technical_status"]), ("STOP_TECHNICAL", "UNMATCHED"))
            self.assertIsNone(result["categories"])
        with tempfile.TemporaryDirectory() as folder:
            lock, lock_path, ledger_path, output = self.formal_fixture(folder)
            self.formal_process(lock, output)
            missing_ledger = Path(folder) / "absent.json"
            result = recalculate_directory(output, lock_path=lock_path, seed_ledger_path=missing_ledger, write=False)
            self.assertEqual((result["status"], result["technical_status"]), ("STOP_TECHNICAL", "UNKNOWN"))
        with tempfile.TemporaryDirectory() as folder:
            lock, lock_path, ledger_path, output = self.formal_fixture(folder)
            self.formal_process(lock, output)
            scan_path = output / "BLIND_OPPORTUNITY_SCAN.json"
            rows = json.loads(scan_path.read_text(encoding="utf-8"))
            scan_path.write_text(json.dumps(rows[1:]), encoding="utf-8")
            result = recalculate_directory(output, lock_path=lock_path, seed_ledger_path=ledger_path, write=False)
            self.assertEqual(result["status"], "STOP_TECHNICAL")
            self.assertIsNone(result["categories"])

    def test_shortage_is_blocked_not_extended(self):
        with tempfile.TemporaryDirectory() as folder:
            lock, _lock_path, _ledger_path, output = self.formal_fixture(folder)
            budget = runner.Budget(output, wall_cap=1000, output_cap=10**9, every=25, mode="formal")
            runtime = scripted_runtime(lock_parameters(lock), run_id=lock["runs"]["formal"]["run_id"], budget=budget)
            receipt = runner._formal_run(runtime, lock, output, {"start": 551000, "stop_inclusive": 551000, "source": "PRIMARY"})
            self.assertEqual(receipt["status"], "BLOCKED_INSUFFICIENT_FRESH_OPPORTUNITIES")
            self.assertEqual(receipt["episodes"], 0)
            self.assertFalse((output / "opportunities").exists())


if __name__ == "__main__":
    unittest.main(verbosity=1)
