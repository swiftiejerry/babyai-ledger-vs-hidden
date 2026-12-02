"""Typed, fail-closed pure-data recalculation for V4 seven-arm receipts.

Nothing here imports torch, Gymnasium or MiniGrid.  The recalculator reads raw
receipt fields only and never trusts a pass/fail flag written by the runner.

Status words are kept apart on purpose:

* UNKNOWN   - evidence is missing (an absent field, an unverified rule);
* FAILED    - a present value breaks the typed contract or the frozen state table;
* UNMATCHED - receipts cannot be paired (missing/duplicate arm, context or prefix
              mismatch between arms).

None of them is a scientific outcome of zero.
"""

from __future__ import annotations

import json
import re
from math import isfinite
from pathlib import Path

from .state_core import (
    ARM_CODES,
    ARM_MASKS,
    DOCS_DIR,
    LockError,
    StateContractError,
    exact_json_equal,
    ledger_to_pair,
    load_execution_lock,
    load_frozen_contract,
    load_frozen_supplement,
    lock_frozen_mismatches,
    load_strict_json,
    lock_parameters,
    resolve_formal_seed_pool,
    validate_json_like,
)


SEED_LEDGER_PATH = DOCS_DIR / "seed_ledger.json"
SEED_LEDGER_ADDENDUM_PATH = DOCS_DIR / "seed_ledger_addendum.json"

# Carrier constants copied from experiments/semantic_subgoal_memory/subgoals.py and
# the legacy runner so this module stays free of numpy.  A fixture asserts that
# they still equal the source values.
COLORS = ("red", "green", "blue", "purple", "yellow", "grey")
DOOR_OBJECT_INDEX = 4
DOOR_CLOSED_STATE = 1
FRONT_CELL = (3, 5)
MISSION_RE = re.compile(
    r"^open the (\w+) door, then open the (\w+) door, then open the (\w+) door$"
)


def success_reward(steps, horizon_steps):
    """Reward the carrier pays on mission success at `steps` environment steps.

    Written with the same expression and operation order as minigrid 3.1.0
    minigrid_env.py:245, `1 - 0.9 * (self.step_count / self.max_steps)`, so the
    Python float is bit-for-bit the value the environment returns.
    """
    return 1 - 0.9 * (steps / horizon_steps)

EPISODE_FIELDS = (
    "schema",
    "run_id",
    "episode_id",
    "opportunity_id",
    "seed",
    "mission",
    "opportunity_step",
    "controller_id",
    "environment_id",
    "config_id",
    "arm",
    "trace_complete",
    "trace",
    "steps",
    "reward",
    "terminated",
    "truncated",
    "termination_reason",
    "success",
    "technical_status",
    "exception",
    "event",
)
EPISODE_SCHEMA = "babyai_v4_state_component_replication_episode_v4"
PAIR_CONTEXT_FIELDS = (
    "run_id",
    "opportunity_id",
    "seed",
    "mission",
    "opportunity_step",
    "controller_id",
    "environment_id",
    "config_id",
)
TRACE_FIELDS = (
    "action_index",
    "reward",
    "terminated",
    "truncated",
    "proposed_action",
    "executed_action",
    "stage_before",
    "writes_before",
    "ledger_advanced",
)
MATCHED_PREFIX_FIELDS = (
    "pre_action_input",
    "forward_output",
    "ledger_before",
    "navigation_hidden_before",
    "task_hidden_before",
    "proposed_action",
    "actual_action",
    "forced_toggle",
    "reward",
    "terminated",
    "truncated",
    "post_step_observation",
)
DECISION_INPUT_FIELDS = (
    "observation",
    "direction",
    "current_mission",
    "current_color",
    "mission_tokens",
    "mission_mask",
    "binding_enabled",
    "previous_action",
    "reset_task",
    "navigation_hidden_before",
    "task_hidden_before",
    "hidden_argument_was_none",
)
FORWARD_OUTPUT_FIELDS = (
    "proposed_action",
    "logits",
    "navigation_hidden_after_forward",
    "task_hidden_after_forward",
)
CONSUMED_STATE_FIELDS = (
    "ledger",
    "navigation_hidden",
    "task_hidden",
    "previous_action",
    "reset_task",
)
EVENT_FIELDS = ("snapshot", "after_action_and_write", "monitor", "restoration", "forced_action")
SNAPSHOT_FIELDS = (
    "ledger",
    "navigation_hidden",
    "task_hidden",
    "current_mission",
    "current_color",
    "previous_action",
    "reset_task",
)
AFTER_WRITE_FIELDS = (
    "ledger",
    "navigation_hidden",
    "task_hidden",
    "reward",
    "terminated",
    "truncated",
    "observation",
)
RESTORATION_FIELDS = (
    "mask",
    "ledger",
    "navigation_hidden",
    "task_hidden",
    "previous_action",
    "reset_task",
    "task_hidden_noop",
)
MONITOR_INPUT_FIELDS = (
    "pre_action_image",
    "target_color_before_action",
    "executed_action",
    "stage_before",
    "writes_before",
    "stage_after_write",
    "writes_after_write",
)
MONITOR_EXCLUDED_CHANNELS = ("arm", "fault_injected", "gold_state", "future_outcome")


class ReceiptError(ValueError):
    """Receipt rejection with a status distinct from scientific outcome zero."""

    def __init__(self, status: str, message: str):
        if status not in {"FAILED", "UNKNOWN", "UNMATCHED"}:
            raise ValueError(f"unsupported receipt status: {status}")
        super().__init__(message)
        self.status = status


def load_parameters(lock_path=None, *, frozen_path=None, supplement_path=None):
    """Read the typed numeric contract from the execution lock."""
    try:
        lock = load_execution_lock(lock_path) if lock_path is not None else load_execution_lock()
        frozen = load_frozen_contract() if frozen_path is None else load_frozen_contract(frozen_path)
        supplement = load_frozen_supplement() if supplement_path is None else load_frozen_supplement(supplement_path)
        if lock_frozen_mismatches(lock, frozen, supplement=supplement):
            raise LockError("execution lock differs from merged frozen decisions")
        return lock_parameters(lock)
    except LockError as exc:
        raise ReceiptError("UNKNOWN", f"execution lock is unusable: {exc}") from exc


# --------------------------------------------------------------------------
# typed primitives
# --------------------------------------------------------------------------

def _keys(record, required, label, optional=()):
    if type(record) is not dict:
        raise ReceiptError("FAILED", f"{label} must be an object")
    missing = [key for key in required if key not in record]
    if missing:
        raise ReceiptError("UNKNOWN", f"{label} missing fields: {', '.join(missing)}")
    unexpected = [key for key in record if key not in required and key not in optional]
    if unexpected:
        raise ReceiptError(
            "FAILED", f"{label} has fields outside the receipt contract: {', '.join(sorted(unexpected))}"
        )


def _string(value, label):
    if type(value) is not str or not value.strip():
        raise ReceiptError("FAILED", f"{label} must be a non-empty string")


def _int(value, label, minimum=None, maximum=None):
    if type(value) is not int:
        raise ReceiptError("FAILED", f"{label} must be a non-boolean int")
    if minimum is not None and value < minimum:
        raise ReceiptError("FAILED", f"{label} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ReceiptError("FAILED", f"{label} must be <= {maximum}")


def _bool(value, label):
    if type(value) is not bool:
        raise ReceiptError("FAILED", f"{label} must be a bool")


def _float(value, label):
    if type(value) is not float or not isfinite(value):
        raise ReceiptError("FAILED", f"{label} must be a finite float")


def _tensor(value, shape, kind, label):
    """Check a nested list against an exact shape and a strict leaf type."""
    if len(shape) == 1:
        if type(value) is not list or len(value) != shape[0]:
            raise ReceiptError("FAILED", f"{label} must be a list of length {shape[0]}")
        if kind == "float":
            for item in value:
                if type(item) is not float or not isfinite(item):
                    raise ReceiptError("FAILED", f"{label} must hold finite floats only")
        elif kind == "int":
            for item in value:
                if type(item) is not int or item < 0:
                    raise ReceiptError("FAILED", f"{label} must hold non-negative non-boolean ints only")
        else:
            for item in value:
                if type(item) is not bool:
                    raise ReceiptError("FAILED", f"{label} must hold bools only")
        return
    if type(value) is not list or len(value) != shape[0]:
        raise ReceiptError("FAILED", f"{label} must be a list of length {shape[0]}")
    for index, item in enumerate(value):
        _tensor(item, shape[1:], kind, f"{label}[{index}]")


def _ledger(value, label, max_stage):
    _keys(value, ("stage", "writes"), label)
    _int(value["stage"], f"{label}.stage", minimum=0, maximum=max_stage)
    _int(value["writes"], f"{label}.writes", minimum=0, maximum=max_stage)
    if value["stage"] != value["writes"]:
        raise ReceiptError("FAILED", f"{label} stage and writes diverge")


def _ledger_pair(value):
    """Receipt ledger object -> frozen [stage, writes] list, converted explicitly."""
    try:
        return ledger_to_pair(value)
    except StateContractError as exc:
        raise ReceiptError("FAILED", str(exc)) from exc


def _observation(value, label, shapes, mission):
    _keys(value, ("image", "direction", "mission"), label)
    _tensor(value["image"], shapes["image"], "int", f"{label}.image")
    _int(value["direction"], f"{label}.direction", minimum=0, maximum=3)
    _string(value["mission"], f"{label}.mission")
    if value["mission"] != mission:
        raise ReceiptError("FAILED", f"{label}.mission differs from the episode mission")


def _zero_like(value):
    if type(value) is list:
        return [_zero_like(item) for item in value]
    if type(value) is float:
        return 0.0
    raise ReceiptError("FAILED", f"hidden value is not a float tensor: {type(value).__name__}")


def _is_all_zero(value):
    if type(value) is list:
        return all(_is_all_zero(item) for item in value)
    return value == 0.0


def _typed_value_equal(left, right, float_tolerance=None):
    """Equality in which bool, int and float never stand in for one another."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _typed_value_equal(left[key], right[key], float_tolerance) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            _typed_value_equal(a, b, float_tolerance) for a, b in zip(left, right)
        )
    if type(left) is float and float_tolerance is not None:
        return abs(left - right) <= float_tolerance
    return left == right


def parse_subgoals(mission):
    if type(mission) is not str:
        raise ReceiptError("FAILED", "mission must be a string")
    match = MISSION_RE.fullmatch(mission.strip().lower())
    if match is None:
        raise ReceiptError("FAILED", f"mission is not a three-stage open-doors mission: {mission!r}")
    colors = (match.group(1), match.group(2), match.group(3))
    if any(color not in COLORS for color in colors):
        raise ReceiptError("FAILED", f"mission names an unsupported door colour: {mission!r}")
    return colors


def _front_cell(image):
    return image[FRONT_CELL[0]][FRONT_CELL[1]]


def _valid_target_toggle(image, action, target_color, toggle_action):
    front = _front_cell(image)
    return (
        action == toggle_action
        and front[0] == DOOR_OBJECT_INDEX
        and front[1] == COLORS.index(target_color)
        and front[2] == DOOR_CLOSED_STATE
    )


def _eligible(image, proposed, ledger, subgoals, parameters):
    """The frozen eligibility predicate, evaluated on receipt fields only."""
    if _ledger_pair(ledger) != parameters["state_after_restoration"]["R"]["ledger"]:
        return False
    if proposed in (parameters["toggle_action"], parameters["done_action"]):
        return False
    front = _front_cell(image)
    if front[0] != DOOR_OBJECT_INDEX or front[2] != DOOR_CLOSED_STATE:
        return False
    if not 0 <= front[1] < len(COLORS):
        return False
    return COLORS[front[1]] not in subgoals


def expected_monitor_decision(inputs, toggle_action, max_stage):
    """Recompute the legacy monitor decision from its recorded public inputs."""
    valid = _valid_target_toggle(
        inputs["pre_action_image"],
        inputs["executed_action"],
        inputs["target_color_before_action"],
        toggle_action,
    )
    stage_before = inputs["stage_before"]
    writes_before = inputs["writes_before"]
    expected_advance = bool(valid and stage_before < max_stage)
    actual_advance = bool(
        inputs["stage_after_write"] == stage_before + 1
        and inputs["writes_after_write"] == writes_before + 1
    )
    expected_stage_after = stage_before + 1 if expected_advance else stage_before
    expected_writes_after = writes_before + 1 if expected_advance else writes_before
    mismatch = bool(
        inputs["stage_after_write"] != expected_stage_after
        or inputs["writes_after_write"] != expected_writes_after
    )
    if mismatch and not expected_advance:
        reason = "invalid_action_created_tracker_write"
    elif mismatch:
        reason = "valid_action_progress_write_mismatch"
    else:
        reason = "public_expectation_matches_tracker"
    return {
        "public_fact_valid": bool(valid),
        "expected_advance": expected_advance,
        "expected_stage_after": expected_stage_after,
        "expected_writes_after": expected_writes_after,
        "actual_tracker_advance": actual_advance,
        "trigger": mismatch,
        "reason": reason,
        "input_channels": list(MONITOR_INPUT_FIELDS),
        "excluded_channels": list(MONITOR_EXCLUDED_CHANNELS),
    }


# --------------------------------------------------------------------------
# one episode
# --------------------------------------------------------------------------

def _decision_input(value, label, parameters, mission, subgoals, ledger):
    shapes = parameters["receipt_shapes"]
    _keys(value, DECISION_INPUT_FIELDS, label)
    _observation(value["observation"], f"{label}.observation", shapes, mission)
    _int(value["direction"], f"{label}.direction", minimum=0, maximum=3)
    if value["direction"] != value["observation"]["direction"]:
        raise ReceiptError("FAILED", f"{label}.direction differs from its observation")
    _string(value["current_mission"], f"{label}.current_mission")
    _string(value["current_color"], f"{label}.current_color")
    expected_color = subgoals[min(ledger["stage"], len(subgoals) - 1)]
    if value["current_color"] != expected_color:
        raise ReceiptError("FAILED", f"{label}.current_color is not the colour implied by the ledger")
    if value["current_mission"] != f"open the {expected_color} door":
        raise ReceiptError("FAILED", f"{label}.current_mission is not the atomic mission implied by the ledger")
    tokens = value["mission_tokens"]
    if type(tokens) is not list or len(tokens) != 1 or type(tokens[0]) is not list or not tokens[0]:
        raise ReceiptError("FAILED", f"{label}.mission_tokens must have shape [1, L]")
    _tensor(tokens, [1, len(tokens[0])], "int", f"{label}.mission_tokens")
    _tensor(value["mission_mask"], [1, len(tokens[0])], "bool", f"{label}.mission_mask")
    if not all(value["mission_mask"][0]):
        raise ReceiptError("FAILED", f"{label}.mission_mask must be all true")
    _bool(value["binding_enabled"], f"{label}.binding_enabled")
    if value["binding_enabled"] is not True:
        raise ReceiptError("FAILED", f"{label}.binding_enabled must be true")
    _int(value["previous_action"], f"{label}.previous_action", minimum=0, maximum=parameters["start_previous_action"])
    _bool(value["reset_task"], f"{label}.reset_task")
    _tensor(value["navigation_hidden_before"], shapes["navigation_hidden"], "float", f"{label}.navigation_hidden_before")
    _tensor(value["task_hidden_before"], shapes["task_hidden"], "float", f"{label}.task_hidden_before")
    _bool(value["hidden_argument_was_none"], f"{label}.hidden_argument_was_none")


def _prefix_signature(signature, label, parameters, mission, subgoals, row, index, opportunity_step, forced_action=True):
    shapes = parameters["receipt_shapes"]
    max_stage = len(subgoals) - 1
    max_action = parameters["done_action"]
    _keys(signature, MATCHED_PREFIX_FIELDS, label)
    _ledger(signature["ledger_before"], f"{label}.ledger_before", max_stage)
    _decision_input(
        signature["pre_action_input"], f"{label}.pre_action_input", parameters, mission, subgoals,
        signature["ledger_before"],
    )
    forward = signature["forward_output"]
    _keys(forward, FORWARD_OUTPUT_FIELDS, f"{label}.forward_output")
    _int(forward["proposed_action"], f"{label}.forward_output.proposed_action", minimum=0, maximum=max_action)
    _tensor(forward["logits"], shapes["logits"], "float", f"{label}.forward_output.logits")
    _tensor(forward["navigation_hidden_after_forward"], shapes["navigation_hidden"], "float", f"{label}.forward_output.navigation_hidden_after_forward")
    _tensor(forward["task_hidden_after_forward"], shapes["task_hidden"], "float", f"{label}.forward_output.task_hidden_after_forward")
    if forward["logits"][forward["proposed_action"]] != max(forward["logits"]):
        raise ReceiptError("FAILED", f"{label} proposed action is not an argmax of the logits")
    _tensor(signature["navigation_hidden_before"], shapes["navigation_hidden"], "float", f"{label}.navigation_hidden_before")
    _tensor(signature["task_hidden_before"], shapes["task_hidden"], "float", f"{label}.task_hidden_before")
    pre = signature["pre_action_input"]
    if not exact_json_equal(signature["navigation_hidden_before"], pre["navigation_hidden_before"]) or not exact_json_equal(
        signature["task_hidden_before"], pre["task_hidden_before"]
    ):
        raise ReceiptError("FAILED", f"{label} hidden-before copies disagree")
    _int(signature["proposed_action"], f"{label}.proposed_action", minimum=0, maximum=max_action)
    _int(signature["actual_action"], f"{label}.actual_action", minimum=0, maximum=max_action)
    _bool(signature["forced_toggle"], f"{label}.forced_toggle")
    should_force = index == opportunity_step and forced_action
    if signature["forced_toggle"] is not should_force:
        raise ReceiptError("FAILED", f"{label}.forced_toggle does not identify the event step")
    if signature["proposed_action"] != forward["proposed_action"]:
        raise ReceiptError("FAILED", f"{label} proposal differs from forward output")
    if signature["proposed_action"] != row["proposed_action"] or signature["actual_action"] != row["executed_action"]:
        raise ReceiptError("FAILED", f"{label} actions disagree with step row")
    if _ledger_pair(signature["ledger_before"]) != [row["stage_before"], row["writes_before"]]:
        raise ReceiptError("FAILED", f"{label} ledger disagrees with step row")
    _float(signature["reward"], f"{label}.reward")
    _bool(signature["terminated"], f"{label}.terminated")
    _bool(signature["truncated"], f"{label}.truncated")
    if signature["reward"] != row["reward"] or signature["terminated"] is not row["terminated"] or signature["truncated"] is not row["truncated"]:
        raise ReceiptError("FAILED", f"{label} outcome differs from step row")
    _observation(signature["post_step_observation"], f"{label}.post_step_observation", shapes, mission)


def _validate_event(receipt, parameters, subgoals, event_row, next_row):
    arm = receipt["arm"]
    label = f"{receipt['opportunity_id']}/{arm}"
    shapes = parameters["receipt_shapes"]
    toggle = parameters["toggle_action"]
    max_stage = len(subgoals) - 1
    table = parameters["state_after_restoration"]
    masks = ARM_MASKS[arm]
    prefix = event_row["matched_prefix"]
    pre = prefix["pre_action_input"]
    event = receipt["event"]
    _keys(event, EVENT_FIELDS, f"{label}.event")

    snapshot = event["snapshot"]
    _keys(snapshot, SNAPSHOT_FIELDS, f"{label}.event.snapshot")
    _ledger(snapshot["ledger"], f"{label}.event.snapshot.ledger", max_stage)
    _tensor(snapshot["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.snapshot.navigation_hidden")
    _tensor(snapshot["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.snapshot.task_hidden")
    _string(snapshot["current_mission"], f"{label}.event.snapshot.current_mission")
    _string(snapshot["current_color"], f"{label}.event.snapshot.current_color")
    _int(snapshot["previous_action"], f"{label}.event.snapshot.previous_action", minimum=0)
    _bool(snapshot["reset_task"], f"{label}.event.snapshot.reset_task")
    if not exact_json_equal(snapshot["ledger"], prefix["ledger_before"]):
        raise ReceiptError("FAILED", f"{label} snapshot ledger differs from the opportunity prefix")
    if _ledger_pair(snapshot["ledger"]) != table["R"]["ledger"]:
        raise ReceiptError("FAILED", f"{label} snapshot ledger is not the frozen pre-fault ledger")
    for field in ("current_mission", "current_color", "previous_action", "reset_task"):
        if not exact_json_equal(snapshot[field], pre[field]):
            raise ReceiptError("FAILED", f"{label} snapshot {field} differs from the opportunity prefix")
    if not exact_json_equal(snapshot["navigation_hidden"], prefix["forward_output"]["navigation_hidden_after_forward"]):
        raise ReceiptError("FAILED", f"{label} snapshot N_star differs from the forward output")
    if not exact_json_equal(snapshot["task_hidden"], prefix["forward_output"]["task_hidden_after_forward"]):
        raise ReceiptError("FAILED", f"{label} snapshot T_star differs from the forward output")

    after = event["after_action_and_write"]
    _keys(after, AFTER_WRITE_FIELDS, f"{label}.event.after_action_and_write")
    _ledger(after["ledger"], f"{label}.event.after_action_and_write.ledger", max_stage)
    _tensor(after["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.after_action_and_write.navigation_hidden")
    _tensor(after["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.after_action_and_write.task_hidden")
    _float(after["reward"], f"{label}.event.after_action_and_write.reward")
    _bool(after["terminated"], f"{label}.event.after_action_and_write.terminated")
    _bool(after["truncated"], f"{label}.event.after_action_and_write.truncated")
    _observation(after["observation"], f"{label}.event.after_action_and_write.observation", shapes, receipt["mission"])
    if after["terminated"] or after["truncated"]:
        raise ReceiptError("FAILED", f"{label} ended on the forced Toggle step")
    if not exact_json_equal(after["observation"], prefix["post_step_observation"]):
        raise ReceiptError("FAILED", f"{label} event observation disagrees with matched prefix")
    if after["reward"] != prefix["reward"] or after["terminated"] is not prefix["terminated"] or after["truncated"] is not prefix["truncated"]:
        raise ReceiptError("FAILED", f"{label} event outcome disagrees with matched prefix")
    expected_fault_ledger = table["00"]["ledger"] if masks["inject_fault"] else table["R"]["ledger"]
    if _ledger_pair(after["ledger"]) != expected_fault_ledger:
        raise ReceiptError("FAILED", f"{label} post-write ledger contradicts its fault mask")
    if event_row["ledger_advanced"] is not masks["inject_fault"]:
        raise ReceiptError("FAILED", f"{label} event-step ledger_advanced contradicts its fault mask")
    fault_task = _zero_like(snapshot["task_hidden"]) if masks["zero_task_hidden_after_write"] else snapshot["task_hidden"]
    if not exact_json_equal(after["navigation_hidden"], snapshot["navigation_hidden"]) or not exact_json_equal(after["task_hidden"], fault_task):
        raise ReceiptError("FAILED", f"{label} post-write hidden state contradicts its fault mask")

    monitor = event["monitor"]
    _keys(monitor, ("inputs", "decision"), f"{label}.event.monitor")
    inputs = monitor["inputs"]
    _keys(inputs, MONITOR_INPUT_FIELDS, f"{label}.event.monitor.inputs")
    _tensor(inputs["pre_action_image"], shapes["image"], "int", f"{label}.event.monitor.inputs.pre_action_image")
    _string(inputs["target_color_before_action"], f"{label}.event.monitor.inputs.target_color_before_action")
    _int(inputs["executed_action"], f"{label}.event.monitor.inputs.executed_action", minimum=0)
    for field in ("stage_before", "writes_before", "stage_after_write", "writes_after_write"):
        _int(inputs[field], f"{label}.event.monitor.inputs.{field}", minimum=0, maximum=max_stage)
    if inputs["executed_action"] != toggle:
        raise ReceiptError("FAILED", f"{label} monitor did not observe Toggle")
    if not exact_json_equal(inputs["pre_action_image"], pre["observation"]["image"]):
        raise ReceiptError("FAILED", f"{label} monitor image differs from opportunity observation")
    if inputs["target_color_before_action"] != snapshot["current_color"]:
        raise ReceiptError("FAILED", f"{label} monitor target differs from snapshot")
    if [inputs["stage_before"], inputs["writes_before"]] != _ledger_pair(snapshot["ledger"]):
        raise ReceiptError("FAILED", f"{label} monitor input differs from snapshot ledger")
    if [inputs["stage_after_write"], inputs["writes_after_write"]] != _ledger_pair(after["ledger"]):
        raise ReceiptError("FAILED", f"{label} monitor input differs from post-write ledger")
    decision = monitor["decision"]
    expected_decision = expected_monitor_decision(inputs, toggle, max_stage)
    _keys(decision, tuple(expected_decision), f"{label}.event.monitor.decision")
    for field in ("public_fact_valid", "expected_advance", "actual_tracker_advance", "trigger"):
        _bool(decision[field], f"{label}.event.monitor.decision.{field}")
    for field in ("expected_stage_after", "expected_writes_after"):
        _int(decision[field], f"{label}.event.monitor.decision.{field}", minimum=0)
    if decision["trigger"] is not masks["inject_fault"]:
        raise ReceiptError("FAILED", f"{label} monitor trigger contradicts frozen arm role")
    if not exact_json_equal(decision, expected_decision):
        raise ReceiptError("FAILED", f"{label} monitor decision is not what its public inputs imply")
    _bool(event["forced_action"], f"{label}.event.forced_action")
    if event["forced_action"] is not True:
        raise ReceiptError("FAILED", f"{label} forced_action must be true")

    restoration = event["restoration"]
    _keys(restoration, RESTORATION_FIELDS, f"{label}.event.restoration")
    if not exact_json_equal(restoration["mask"], masks):
        raise ReceiptError("FAILED", f"{label} restoration mask differs from state_core")
    _ledger(restoration["ledger"], f"{label}.event.restoration.ledger", max_stage)
    _tensor(restoration["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.restoration.navigation_hidden")
    _tensor(restoration["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.restoration.task_hidden")
    _int(restoration["previous_action"], f"{label}.event.restoration.previous_action", minimum=0)
    _bool(restoration["reset_task"], f"{label}.event.restoration.reset_task")
    _bool(restoration["task_hidden_noop"], f"{label}.event.restoration.task_hidden_noop")
    expected_state = table[arm]
    if _ledger_pair(restoration["ledger"]) != expected_state["ledger"]:
        raise ReceiptError("FAILED", f"{label} restored ledger differs from frozen state")
    if not exact_json_equal(restoration["navigation_hidden"], snapshot["navigation_hidden"]):
        raise ReceiptError("FAILED", f"{label} N after restoration differs from N_star")
    expected_task = snapshot["task_hidden"] if expected_state["task_hidden"] == "T_star" else _zero_like(snapshot["task_hidden"])
    if not exact_json_equal(restoration["task_hidden"], expected_task):
        raise ReceiptError("FAILED", f"{label} T after restoration differs from frozen state")
    if restoration["previous_action"] != toggle or restoration["reset_task"] is not False:
        raise ReceiptError("FAILED", f"{label} previous action/reset after restoration is invalid")
    if restoration["task_hidden_noop"] is not exact_json_equal(restoration["task_hidden"], after["task_hidden"]):
        raise ReceiptError("FAILED", f"{label} task_hidden_noop receipt contradicts vectors")

    next_label = f"{label} step after event"
    for field in ("consumed_state", "decision_input"):
        if field not in next_row:
            raise ReceiptError("UNKNOWN", f"{next_label} is missing {field}")
    consumed = next_row["consumed_state"]
    _keys(consumed, CONSUMED_STATE_FIELDS, f"{label}.consumed_state")
    _ledger(consumed["ledger"], f"{label}.consumed_state.ledger", max_stage)
    _tensor(consumed["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.consumed_state.navigation_hidden")
    _tensor(consumed["task_hidden"], shapes["task_hidden"], "float", f"{label}.consumed_state.task_hidden")
    _int(consumed["previous_action"], f"{label}.consumed_state.previous_action", minimum=0)
    _bool(consumed["reset_task"], f"{label}.consumed_state.reset_task")
    if consumed["previous_action"] != toggle:
        raise ReceiptError("FAILED", f"{label} consumed previous action is not Toggle")
    if consumed["reset_task"] is not False:
        raise ReceiptError("FAILED", f"{label} consumed reset_task is not false")
    expected_consumed = {
        "ledger": restoration["ledger"],
        "navigation_hidden": restoration["navigation_hidden"],
        "task_hidden": restoration["task_hidden"],
        "previous_action": toggle,
        "reset_task": False,
    }
    if not exact_json_equal(consumed, expected_consumed):
        raise ReceiptError("FAILED", f"{label} consumed_state differs from restored state")
    if [next_row["stage_before"], next_row["writes_before"]] != _ledger_pair(consumed["ledger"]):
        raise ReceiptError("FAILED", f"{label} step after event does not start from the consumed ledger")
    decision_input = next_row["decision_input"]
    _decision_input(decision_input, f"{label}.decision_input", parameters, receipt["mission"], subgoals, consumed["ledger"])
    if (
        not exact_json_equal(decision_input["navigation_hidden_before"], consumed["navigation_hidden"])
        or not exact_json_equal(decision_input["task_hidden_before"], consumed["task_hidden"])
        or not exact_json_equal(decision_input["previous_action"], consumed["previous_action"])
        or not exact_json_equal(decision_input["reset_task"], consumed["reset_task"])
    ):
        raise ReceiptError("FAILED", f"{label} consumed_state disagrees with next forward input")
    if decision_input["hidden_argument_was_none"] is not False:
        raise ReceiptError("FAILED", f"{label} next forward pass did not receive the restored hidden state")
    if not exact_json_equal(decision_input["observation"], after["observation"]):
        raise ReceiptError("FAILED", f"{label} next forward pass did not see the post-Toggle observation")


def _validate_no_fault_event(receipt, parameters, subgoals, event_row, next_row):
    arm = receipt["arm"]
    label = f"{receipt['opportunity_id']}/{arm}"
    shapes = parameters["receipt_shapes"]
    event = receipt["event"]
    _keys(event, EVENT_FIELDS, f"{label}.event")
    _bool(event["forced_action"], f"{label}.event.forced_action")
    if event["forced_action"] is not False or event["monitor"] is not None:
        raise ReceiptError("FAILED", f"{label} must record forced_action=false and no monitor")

    signature = event_row["matched_prefix"]
    pre = signature["pre_action_input"]
    forward = signature["forward_output"]
    snapshot = event["snapshot"]
    _keys(snapshot, SNAPSHOT_FIELDS, f"{label}.event.snapshot")
    _ledger(snapshot["ledger"], f"{label}.event.snapshot.ledger", len(subgoals) - 1)
    _tensor(snapshot["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.snapshot.navigation_hidden")
    _tensor(snapshot["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.snapshot.task_hidden")
    for field, expected in (
        ("ledger", signature["ledger_before"]),
        ("navigation_hidden", forward["navigation_hidden_after_forward"]),
        ("task_hidden", forward["task_hidden_after_forward"]),
        ("current_mission", pre["current_mission"]),
        ("current_color", pre["current_color"]),
        ("previous_action", pre["previous_action"]),
        ("reset_task", pre["reset_task"]),
    ):
        if not exact_json_equal(snapshot[field], expected):
            raise ReceiptError("FAILED", f"{label} no-fault snapshot {field} differs from its forward pass")

    after = event["after_action_and_write"]
    _keys(after, AFTER_WRITE_FIELDS, f"{label}.event.after_action_and_write")
    _ledger(after["ledger"], f"{label}.event.after_action_and_write.ledger", len(subgoals) - 1)
    _tensor(after["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.after_action_and_write.navigation_hidden")
    _tensor(after["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.after_action_and_write.task_hidden")
    _float(after["reward"], f"{label}.event.after_action_and_write.reward")
    _bool(after["terminated"], f"{label}.event.after_action_and_write.terminated")
    _bool(after["truncated"], f"{label}.event.after_action_and_write.truncated")
    _observation(after["observation"], f"{label}.event.after_action_and_write.observation", shapes, receipt["mission"])
    if after["terminated"] or after["truncated"]:
        raise ReceiptError("FAILED", f"{label} ended at the no-fault opportunity step")
    if not exact_json_equal(after["observation"], signature["post_step_observation"]):
        raise ReceiptError("FAILED", f"{label} post-step observation differs from the matched prefix")
    if not exact_json_equal(after["ledger"], snapshot["ledger"]):
        raise ReceiptError("FAILED", f"{label} ledger advanced on a non-Toggle opportunity proposal")
    if not exact_json_equal(after["navigation_hidden"], snapshot["navigation_hidden"]):
        raise ReceiptError("FAILED", f"{label} navigation state changed without intervention")
    if not exact_json_equal(after["task_hidden"], snapshot["task_hidden"]):
        raise ReceiptError("FAILED", f"{label} forward task state changed before restoration")

    restoration = event["restoration"]
    _keys(restoration, RESTORATION_FIELDS, f"{label}.event.restoration")
    if not exact_json_equal(restoration["mask"], ARM_MASKS[arm]):
        raise ReceiptError("FAILED", f"{label} restoration mask differs from state_core")
    _ledger(restoration["ledger"], f"{label}.event.restoration.ledger", len(subgoals) - 1)
    _tensor(restoration["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.event.restoration.navigation_hidden")
    _tensor(restoration["task_hidden"], shapes["task_hidden"], "float", f"{label}.event.restoration.task_hidden")
    _int(restoration["previous_action"], f"{label}.event.restoration.previous_action", minimum=0)
    _bool(restoration["reset_task"], f"{label}.event.restoration.reset_task")
    _bool(restoration["task_hidden_noop"], f"{label}.event.restoration.task_hidden_noop")
    if not exact_json_equal(restoration["ledger"], snapshot["ledger"]):
        raise ReceiptError("FAILED", f"{label} no-fault restored ledger differs from snapshot")
    if not exact_json_equal(restoration["navigation_hidden"], snapshot["navigation_hidden"]):
        raise ReceiptError("FAILED", f"{label} no-fault navigation state differs from snapshot")
    expected_task = _zero_like(snapshot["task_hidden"]) if ARM_MASKS[arm]["zero_task_hidden_after_step"] else snapshot["task_hidden"]
    if not exact_json_equal(restoration["task_hidden"], expected_task):
        raise ReceiptError("FAILED", f"{label} no-fault task state differs from its mask")
    row_action = event_row["executed_action"]
    if restoration["previous_action"] != row_action:
        raise ReceiptError("FAILED", f"{label} no-fault previous action differs from executed proposal")
    if restoration["reset_task"] is not False:
        raise ReceiptError("FAILED", f"{label} no-fault reset_task must be false")
    if restoration["task_hidden_noop"] is not exact_json_equal(restoration["task_hidden"], after["task_hidden"]):
        raise ReceiptError("FAILED", f"{label} no-fault noop flag contradicts hidden vectors")

    consumed = next_row.get("consumed_state")
    decision_input = next_row.get("decision_input")
    if consumed is None or decision_input is None:
        raise ReceiptError("UNKNOWN", f"{label} next step is missing consumed_state or decision_input")
    _keys(consumed, CONSUMED_STATE_FIELDS, f"{label}.consumed_state")
    _ledger(consumed["ledger"], f"{label}.consumed_state.ledger", len(subgoals) - 1)
    _tensor(consumed["navigation_hidden"], shapes["navigation_hidden"], "float", f"{label}.consumed_state.navigation_hidden")
    _tensor(consumed["task_hidden"], shapes["task_hidden"], "float", f"{label}.consumed_state.task_hidden")
    if arm == "N" and not exact_json_equal(consumed["task_hidden"], forward["task_hidden_after_forward"]):
        raise ReceiptError("FAILED", f"{label} N consumed T must equal forward output T*")
    if arm == "Nz" and not _is_all_zero(consumed["task_hidden"]):
        raise ReceiptError("FAILED", f"{label} Nz consumed T must be all zero")
    expected_consumed = {
        "ledger": restoration["ledger"],
        "navigation_hidden": restoration["navigation_hidden"],
        "task_hidden": restoration["task_hidden"],
        "previous_action": row_action,
        "reset_task": False,
    }
    if not exact_json_equal(consumed, expected_consumed):
        raise ReceiptError("FAILED", f"{label} consumed_state differs from no-fault restoration")
    _decision_input(decision_input, f"{label}.decision_input", parameters, receipt["mission"], subgoals, consumed["ledger"])
    if not exact_json_equal(decision_input["observation"], after["observation"]):
        raise ReceiptError("FAILED", f"{label} next input does not use post-step observation")
    for field, value in (("navigation_hidden_before", consumed["navigation_hidden"]), ("task_hidden_before", consumed["task_hidden"]), ("previous_action", consumed["previous_action"]), ("reset_task", False)):
        if not exact_json_equal(decision_input[field], value):
            raise ReceiptError("FAILED", f"{label} next input {field} differs from consumed state")
    if decision_input["hidden_argument_was_none"] is not False:
        raise ReceiptError("FAILED", f"{label} next input dropped hidden state")


def recalculate_episode(receipt, *, parameters=None, time_limit_verified=None):
    """Recompute one episode outcome and state contract from typed raw fields."""
    if parameters is None:
        parameters = load_parameters()
    if time_limit_verified is None:
        time_limit_verified = parameters["time_limit_semantics_verified"]
    if type(time_limit_verified) is not bool:
        raise ReceiptError("FAILED", "time_limit_verified must be a bool")
    if type(receipt) is not dict:
        raise ReceiptError("FAILED", "episode receipt must be an object")
    try:
        validate_json_like(receipt)
    except StateContractError as exc:
        raise ReceiptError("FAILED", str(exc)) from exc
    _keys(receipt, EPISODE_FIELDS, "episode")
    for field in ("schema", "run_id", "episode_id", "opportunity_id", "mission", "controller_id", "environment_id", "config_id", "arm", "termination_reason", "technical_status"):
        _string(receipt[field], field)
    if receipt["schema"] != EPISODE_SCHEMA:
        raise ReceiptError("FAILED", f"unsupported episode schema: {receipt['schema']!r}")
    if receipt["arm"] not in ARM_CODES:
        raise ReceiptError("FAILED", f"invalid arm: {receipt['arm']!r}")
    horizon = parameters["horizon_steps"]
    first_step, last_step = parameters["eligibility_step_range"]
    _int(receipt["seed"], "seed", minimum=0)
    _int(receipt["opportunity_step"], "opportunity_step", minimum=first_step, maximum=last_step)
    opportunity_step = receipt["opportunity_step"]
    label = f"{receipt['opportunity_id']}/{receipt['arm']}"
    if receipt["opportunity_id"] != f"{receipt['seed']}:{opportunity_step}":
        raise ReceiptError("FAILED", f"{label} opportunity_id is not seed:step")
    if receipt["episode_id"] != f"{receipt['opportunity_id']}:{receipt['arm']}":
        raise ReceiptError("FAILED", f"{label} episode_id is not opportunity_id:arm")
    for field in ("controller_id", "environment_id", "config_id"):
        if receipt[field] != parameters[field]:
            raise ReceiptError("FAILED", f"{label} {field} differs from the execution lock")
    _bool(receipt["trace_complete"], "trace_complete")
    if receipt["trace_complete"] is not True:
        raise ReceiptError("FAILED", "trace_complete must be true")
    if receipt["technical_status"] != "COMPLETE" or receipt["exception"] is not None:
        raise ReceiptError("FAILED", "technical failure cannot be converted to a scientific outcome")
    trace = receipt["trace"]
    if type(trace) is not list or not trace:
        raise ReceiptError("FAILED", "trace must be a non-empty list")
    _int(receipt["steps"], "steps", minimum=1)
    if receipt["steps"] != len(trace):
        raise ReceiptError("FAILED", "steps does not equal the number of trace rows")
    if receipt["steps"] > horizon:
        raise ReceiptError("FAILED", "trace exceeds the frozen horizon")
    if opportunity_step >= receipt["steps"] - 1:
        raise ReceiptError("FAILED", "the opportunity must be followed by a consumed-state step")
    _bool(receipt["terminated"], "receipt.terminated")
    _bool(receipt["truncated"], "receipt.truncated")
    _float(receipt["reward"], "receipt.reward")
    _bool(receipt["success"], "receipt.success")
    subgoals = parse_subgoals(receipt["mission"])
    max_stage = len(subgoals) - 1
    max_action = parameters["done_action"]
    toggle = parameters["toggle_action"]

    previous_end = False
    for index, row in enumerate(trace):
        row_label = f"{label} trace[{index}]"
        if index <= opportunity_step:
            optional = ("matched_prefix",)
        elif index == opportunity_step + 1:
            optional = ("consumed_state", "decision_input")
        else:
            optional = ()
        _keys(row, TRACE_FIELDS, row_label, optional=optional)
        _int(row["action_index"], f"{row_label}.action_index", minimum=0)
        if row["action_index"] != index:
            raise ReceiptError("FAILED", f"{row_label}.action_index is not contiguous")
        _float(row["reward"], f"{row_label}.reward")
        _bool(row["terminated"], f"{row_label}.terminated")
        _bool(row["truncated"], f"{row_label}.truncated")
        _int(row["proposed_action"], f"{row_label}.proposed_action", minimum=0, maximum=max_action)
        _int(row["executed_action"], f"{row_label}.executed_action", minimum=0, maximum=max_action)
        _int(row["stage_before"], f"{row_label}.stage_before", minimum=0, maximum=max_stage)
        _int(row["writes_before"], f"{row_label}.writes_before", minimum=0, maximum=max_stage)
        if row["stage_before"] != row["writes_before"]:
            raise ReceiptError("FAILED", f"{row_label} stage and writes diverge")
        _bool(row["ledger_advanced"], f"{row_label}.ledger_advanced")
        if previous_end:
            raise ReceiptError("FAILED", "trace contains steps after an end flag")
        previous_end = row["terminated"] or row["truncated"]
        forced_action = ARM_MASKS[receipt["arm"]]["forced_action"]
        if index == opportunity_step and forced_action:
            if row["executed_action"] != toggle:
                raise ReceiptError("FAILED", f"{row_label} executed action is not the forced Toggle")
        else:
            if row["executed_action"] != row["proposed_action"]:
                raise ReceiptError("FAILED", f"{row_label} executed action differs without intervention")
            if row["ledger_advanced"] and (row["executed_action"] != toggle or row["stage_before"] >= max_stage):
                raise ReceiptError("FAILED", f"{row_label} ledger advanced without a legal Toggle")
        if index <= opportunity_step:
            if "matched_prefix" not in row:
                raise ReceiptError("UNKNOWN", f"{row_label}.matched_prefix is missing")
            _prefix_signature(
                row["matched_prefix"], f"{row_label}.matched_prefix", parameters, receipt["mission"],
                subgoals, row, index, opportunity_step, ARM_MASKS[receipt["arm"]]["forced_action"],
            )

    if trace[0]["stage_before"] != 0:
        raise ReceiptError("FAILED", f"{label} episode does not start from an empty ledger")
    token_table = {}
    for index in range(opportunity_step + 1):
        row = trace[index]
        row_label = f"{label} trace[{index}]"
        signature = row["matched_prefix"]
        pre = signature["pre_action_input"]
        image = pre["observation"]["image"]
        first = index == 0
        expected_previous = parameters["start_previous_action"] if first else trace[index - 1]["executed_action"]
        if pre["previous_action"] != expected_previous:
            raise ReceiptError("FAILED", f"{row_label} previous action breaks the action chain")
        if pre["reset_task"] is not first or pre["hidden_argument_was_none"] is not first:
            raise ReceiptError("FAILED", f"{row_label} reset/hidden-none flags are wrong for this step")
        if first and not (_is_all_zero(pre["navigation_hidden_before"]) and _is_all_zero(pre["task_hidden_before"])):
            raise ReceiptError("FAILED", f"{row_label} first step does not start from zero hidden state")
        known_tokens = token_table.setdefault(pre["current_mission"], pre["mission_tokens"])
        if not exact_json_equal(known_tokens, pre["mission_tokens"]):
            raise ReceiptError("FAILED", f"{row_label} mission tokens change for the same mission text")
        eligible = _eligible(image, row["proposed_action"], signature["ledger_before"], subgoals, parameters)
        if index < opportunity_step:
            if eligible:
                raise ReceiptError("FAILED", f"{row_label} is an earlier eligible step than the recorded opportunity")
            expected_advance = bool(
                _valid_target_toggle(image, row["executed_action"], pre["current_color"], toggle)
                and row["stage_before"] < max_stage
            )
            if row["ledger_advanced"] is not expected_advance:
                raise ReceiptError("FAILED", f"{row_label} ledger_advanced contradicts the visible fact")
            following = trace[index + 1]["matched_prefix"]
            next_pre = following["pre_action_input"]
            if not exact_json_equal(next_pre["observation"], signature["post_step_observation"]):
                raise ReceiptError("FAILED", f"{row_label} observation chain is broken")
            if not exact_json_equal(next_pre["navigation_hidden_before"], signature["forward_output"]["navigation_hidden_after_forward"]):
                raise ReceiptError("FAILED", f"{row_label} navigation hidden chain is broken")
            carried_task = signature["forward_output"]["task_hidden_after_forward"]
            if row["ledger_advanced"]:
                carried_task = _zero_like(carried_task)
            if not exact_json_equal(next_pre["task_hidden_before"], carried_task):
                raise ReceiptError("FAILED", f"{row_label} task hidden chain is broken")
        elif not eligible:
            raise ReceiptError("FAILED", f"{row_label} does not satisfy the frozen eligibility predicate")

    if ARM_MASKS[receipt["arm"]]["forced_action"]:
        _validate_event(receipt, parameters, subgoals, trace[opportunity_step], trace[opportunity_step + 1])
    else:
        _validate_no_fault_event(receipt, parameters, subgoals, trace[opportunity_step], trace[opportunity_step + 1])
    restored_ledger = receipt["event"]["restoration"]["ledger"]
    for index in range(len(trace) - 1):
        row = trace[index]
        if index == opportunity_step:
            expected_next = restored_ledger["stage"]
        else:
            expected_next = row["stage_before"] + (1 if row["ledger_advanced"] else 0)
        if trace[index + 1]["stage_before"] != expected_next:
            raise ReceiptError("FAILED", f"{label} trace[{index + 1}] ledger breaks the progress chain")

    final = trace[-1]
    if receipt["terminated"] is not final["terminated"] or receipt["truncated"] is not final["truncated"]:
        raise ReceiptError("FAILED", "receipt end flags do not match final trace row")
    if not final["terminated"] and not final["truncated"]:
        raise ReceiptError("FAILED", "trace has no real terminal or truncation event")
    if final["truncated"]:
        if not time_limit_verified:
            raise ReceiptError("UNKNOWN", "truncation semantics have not been verified against the frozen source")
        if final["action_index"] != parameters["truncation_legal_action_index"]:
            raise ReceiptError("FAILED", "truncation (alone or with termination) is legal only at the frozen final action index")
    elif final["action_index"] == parameters["truncation_legal_action_index"]:
        # The reverse direction: the environment always sets truncated on the horizon step.
        if not time_limit_verified:
            raise ReceiptError("UNKNOWN", "truncation semantics have not been verified against the frozen source")
        raise ReceiptError("FAILED", "the frozen final action index must carry truncated=true")
    total_reward = 0.0
    for row in trace:
        total_reward += row["reward"]
    if total_reward != receipt["reward"]:
        raise ReceiptError("FAILED", "receipt.reward does not equal the sum of step rewards")
    # Reward integrity.  These are facts of the carrier, checked so that a reward
    # written wrongly by the runner cannot pass; they do not change the outcome rule.
    for row in trace[:-1]:
        if row["reward"] != 0.0:
            raise ReceiptError("FAILED", f"{label} trace[{row['action_index']}] pays a reward before the final step")
    if not final["terminated"] and final["reward"] != 0.0:
        raise ReceiptError("FAILED", f"{label} truncation without termination must pay reward 0.0")
    if final["terminated"] and final["reward"] > 0:
        if final["reward"] != success_reward(receipt["steps"], parameters["horizon_steps"]):
            raise ReceiptError("FAILED", f"{label} success reward differs from the carrier reward formula")
    outcome = int(final["terminated"] and final["reward"] > 0)
    if receipt["success"] is not bool(outcome):
        raise ReceiptError("FAILED", "receipt.success disagrees with the recalculated outcome")
    if outcome:
        reason = "success"
    elif final["terminated"]:
        reason = "terminated_without_positive_reward"
    else:
        reason = "truncated"
    if receipt["termination_reason"] != reason:
        raise ReceiptError("FAILED", "receipt.termination_reason disagrees with the final trace row")
    return {
        "episode_id": receipt["episode_id"],
        "opportunity_id": receipt["opportunity_id"],
        "arm": receipt["arm"],
        "outcome": outcome,
        "steps": receipt["steps"],
        "reward": receipt["reward"],
        "terminated": receipt["terminated"],
        "truncated": receipt["truncated"],
    }


# --------------------------------------------------------------------------
# pairing across arms
# --------------------------------------------------------------------------

def _prefix_view(receipt):
    """Everything through the event step that must be identical in every arm."""
    opportunity_step = receipt["opportunity_step"]
    view = []
    for index in range(opportunity_step + 1):
        row = receipt["trace"][index]
        shared = {key: row[key] for key in TRACE_FIELDS if key != "ledger_advanced"}
        if index < opportunity_step:
            shared["ledger_advanced"] = row["ledger_advanced"]
        else:
            for field in ("executed_action", "reward", "terminated", "truncated", "ledger_advanced"):
                shared.pop(field, None)
        signature = row["matched_prefix"]
        if index == opportunity_step:
            signature = {key: signature[key] for key in (
                "pre_action_input", "forward_output", "ledger_before", "navigation_hidden_before",
                "task_hidden_before", "proposed_action",
            )}
        shared["matched_prefix"] = signature
        view.append(shared)
    return view


def recalculate_pairs(
    receipts,
    *,
    parameters=None,
    time_limit_verified=None,
    expected_opportunities=None,
    required_arms=None,
    run_id=None,
    seed_range=None,
):
    """Validate complete arm groups and typed matched prefixes through the event."""
    if parameters is None:
        parameters = load_parameters()
    if required_arms is None:
        required_arms = tuple(parameters["controller"].get("formal_arms", ARM_CODES))
    required_arms = tuple(required_arms)
    if not required_arms or any(arm not in ARM_CODES for arm in required_arms) or len(set(required_arms)) != len(required_arms):
        raise ReceiptError("FAILED", "required_arms must be distinct known arm codes")
    if type(receipts) is not list or not receipts:
        raise ReceiptError("UNKNOWN", "receipts must be a non-empty list")
    float_tolerance = parameters["prefix_float_tolerance"]

    grouped = {}
    episode_ids = set()
    for receipt in receipts:
        if type(receipt) is not dict:
            raise ReceiptError("FAILED", "episode receipt must be an object")
        _keys(receipt, PAIR_CONTEXT_FIELDS + ("episode_id", "arm"), "episode", optional=EPISODE_FIELDS)
        for field in ("run_id", "opportunity_id", "mission", "controller_id", "environment_id", "config_id", "episode_id", "arm"):
            _string(receipt[field], field)
        _int(receipt["seed"], "seed", minimum=0)
        _int(receipt["opportunity_step"], "opportunity_step", minimum=0)
        if run_id is not None and receipt["run_id"] != run_id:
            raise ReceiptError("UNMATCHED", f"receipt belongs to run {receipt['run_id']!r}, expected {run_id!r}")
        if receipt["episode_id"] in episode_ids:
            raise ReceiptError("UNMATCHED", f"duplicate episode_id: {receipt['episode_id']}")
        episode_ids.add(receipt["episode_id"])
        opportunity_id = receipt["opportunity_id"]
        group = grouped.setdefault(opportunity_id, {"context": None, "arms": {}})
        context = [receipt[field] for field in PAIR_CONTEXT_FIELDS]
        if group["context"] is None:
            group["context"] = context
        elif not exact_json_equal(group["context"], context):
            raise ReceiptError("UNMATCHED", f"pair context mismatch: {opportunity_id}")
        arm = receipt["arm"]
        if arm in group["arms"]:
            raise ReceiptError("UNMATCHED", f"duplicate arm {arm}: {opportunity_id}")
        group["arms"][arm] = receipt

    if expected_opportunities is not None:
        _int(expected_opportunities, "expected_opportunities", minimum=1)
        if len(grouped) != expected_opportunities:
            raise ReceiptError("UNMATCHED", f"observed {len(grouped)} opportunities, expected {expected_opportunities}")
    seeds = {}
    for opportunity_id, group in grouped.items():
        seed = group["context"][PAIR_CONTEXT_FIELDS.index("seed")]
        if seed in seeds:
            raise ReceiptError("UNMATCHED", f"seed {seed} carries more than one opportunity")
        seeds[seed] = opportunity_id
        if seed_range is not None and not seed_range[0] <= seed <= seed_range[1]:
            raise ReceiptError("FAILED", f"seed {seed} lies outside the frozen seed block")
        missing = [arm for arm in required_arms if arm not in group["arms"]]
        if missing:
            raise ReceiptError("UNMATCHED", f"opportunity {opportunity_id} missing arms: {', '.join(missing)}")
        extra = [arm for arm in group["arms"] if arm not in required_arms]
        if extra:
            raise ReceiptError("UNMATCHED", f"opportunity {opportunity_id} has unexpected arms: {', '.join(extra)}")

    pairs = []
    for opportunity_id in sorted(grouped, key=lambda item: grouped[item]["context"][PAIR_CONTEXT_FIELDS.index("seed")]):
        group = grouped[opportunity_id]
        results = {}
        for arm in required_arms:
            results[arm] = recalculate_episode(
                group["arms"][arm], parameters=parameters, time_limit_verified=time_limit_verified
            )
        reference_view = None
        for arm in required_arms:
            view = _prefix_view(group["arms"][arm])
            if reference_view is None:
                reference_view = view
            elif not _typed_value_equal(view, reference_view, float_tolerance):
                raise ReceiptError("UNMATCHED", f"matched prefix differs through opportunity step: {opportunity_id}")
        if "11" in results and "R" in results:
            if not _typed_value_equal(
                [results["11"][field] for field in ("outcome", "reward", "steps")],
                [results["R"][field] for field in ("outcome", "reward", "steps")],
            ):
                raise ReceiptError("FAILED", f"joint arm 11 and reference R differ: {opportunity_id}")
        opportunity_step = group["context"][PAIR_CONTEXT_FIELDS.index("opportunity_step")]
        first_receipt = group["arms"][required_arms[0]]
        pairs.append(
            {
                "opportunity_id": opportunity_id,
                "context": dict(zip(PAIR_CONTEXT_FIELDS, group["context"])),
                "outcomes": {arm: results[arm]["outcome"] for arm in required_arms},
                "episodes": {
                    arm: {key: results[arm][key] for key in ("outcome", "steps", "reward", "terminated", "truncated")}
                    for arm in required_arms
                },
                "t_star": first_receipt["event"]["snapshot"]["task_hidden"],
                "proposed_action_after_event": {
                    arm: group["arms"][arm]["trace"][opportunity_step + 1]["proposed_action"]
                    for arm in required_arms
                },
                "matched_prefix_verified": True,
                "matched_prefix_steps": opportunity_step + 1,
            }
        )
    return pairs


# --------------------------------------------------------------------------
# whole run
# --------------------------------------------------------------------------

def _technical_stop(reason: str, status: str) -> dict:
    return {
        "status": "STOP_TECHNICAL",
        "technical_status": status,
        "reason": reason,
        "pairs_recalculated": 0,
        "success_counts": None,
        "contrasts": None,
        "gates": None,
        "categories": None,
        "branch": None,
        "paper_drafting_authorized": False,
        "paper_qualification": "NOT_READY",
    }


def recalculate_run(
    opportunity_records,
    *,
    parameters=None,
    time_limit_verified=None,
    run_id=None,
    seed_range=None,
    required_arms=None,
):
    """Recalculate a whole run; never emit a category for incomplete data."""
    from .stats import summarize_pairs

    if parameters is None:
        parameters = load_parameters()
    expected = parameters["paired_opportunities"]
    required_arms = tuple(required_arms or parameters["controller"].get("formal_arms", ARM_CODES))
    arm_count = len(required_arms)
    if type(opportunity_records) is not list:
        return _technical_stop("opportunity_records must be a list", "FAILED")
    if len(opportunity_records) != expected:
        return _technical_stop(
            f"observed {len(opportunity_records)} opportunity files, expected {expected}", "UNMATCHED"
        )
    seen_ids = set()
    receipts = []
    for record in opportunity_records:
        if type(record) is not dict:
            return _technical_stop("opportunity file record must be an object", "FAILED")
        if "opportunity_id" not in record or "receipts" not in record:
            return _technical_stop("opportunity file is missing id/receipts", "UNKNOWN")
        if set(record) != {"opportunity_id", "receipts"}:
            return _technical_stop("opportunity file has fields outside the contract", "FAILED")
        if type(record["opportunity_id"]) is not str or not record["opportunity_id"]:
            return _technical_stop("opportunity file id must be a non-empty string", "FAILED")
        if record["opportunity_id"] in seen_ids:
            return _technical_stop(f"duplicate opportunity file: {record['opportunity_id']}", "UNMATCHED")
        seen_ids.add(record["opportunity_id"])
        if type(record["receipts"]) is not list or len(record["receipts"]) != arm_count:
            return _technical_stop(
                f"opportunity {record['opportunity_id']} does not contain {arm_count} receipts", "UNMATCHED"
            )
        for receipt in record["receipts"]:
            if type(receipt) is not dict:
                return _technical_stop("episode receipt must be an object", "FAILED")
            if receipt.get("opportunity_id") != record["opportunity_id"]:
                return _technical_stop("receipt opportunity_id differs from its containing file", "UNMATCHED")
            receipts.append(receipt)
    try:
        pairs = recalculate_pairs(
            receipts,
            parameters=parameters,
            time_limit_verified=time_limit_verified,
            expected_opportunities=expected,
            required_arms=required_arms,
            run_id=run_id,
            seed_range=seed_range,
        )
    except ReceiptError as exc:
        return _technical_stop(str(exc), exc.status)
    summary = summarize_pairs(pairs, parameters)
    return {
        "technical_status": "COMPLETE",
        "pairs_recalculated": len(pairs),
        **summary,
    }


def check_roster_against_scan(opportunity_records, scan_rows, *, parameters, seed_range):
    """Check that the receipts are exactly the first N eligible seeds of the scan."""
    if type(scan_rows) is not list or not scan_rows:
        raise ReceiptError("UNKNOWN", "scan rows are missing")
    roster = []
    for offset, row in enumerate(scan_rows):
        _keys(row, ("seed", "opportunity_found", "pre_event_record"), f"scan[{offset}]")
        _int(row["seed"], f"scan[{offset}].seed", minimum=0)
        _bool(row["opportunity_found"], f"scan[{offset}].opportunity_found")
        if row["seed"] != seed_range[0] + offset:
            raise ReceiptError("FAILED", f"scan[{offset}] skips or reorders seeds")
        if row["seed"] > seed_range[1]:
            raise ReceiptError("FAILED", f"scan[{offset}] leaves the frozen seed block")
        record = row["pre_event_record"]
        if row["opportunity_found"]:
            _keys(record, ("seed", "step", "mission", "stage", "writes", "front_cell", "proposed_action", "previous_action"), f"scan[{offset}].pre_event_record")
            _int(record["seed"], f"scan[{offset}].pre_event_record.seed")
            _int(record["step"], f"scan[{offset}].pre_event_record.step", minimum=parameters["eligibility_step_range"][0], maximum=parameters["eligibility_step_range"][1])
            if record["seed"] != row["seed"]:
                raise ReceiptError("FAILED", f"scan[{offset}] record seed differs from its row")
            roster.append(record)
        elif record is not None:
            raise ReceiptError("FAILED", f"scan[{offset}] has a record without an opportunity")
    expected = parameters["paired_opportunities"]
    if len(roster) < expected:
        raise ReceiptError("UNMATCHED", f"scan holds {len(roster)} opportunities, expected at least {expected}")
    roster = roster[:expected]
    wanted = {f"{record['seed']}:{record['step']}": record for record in roster}
    observed = {}
    for record in opportunity_records:
        if type(record) is dict and type(record.get("opportunity_id")) is str:
            observed[record["opportunity_id"]] = record
    if set(observed) != set(wanted):
        raise ReceiptError("UNMATCHED", "opportunity files are not the first eligible seeds of the scan")
    for opportunity_id, record in observed.items():
        scan_record = wanted[opportunity_id]
        for receipt in record.get("receipts", []):
            if type(receipt) is not dict or receipt.get("mission") != scan_record["mission"]:
                raise ReceiptError("UNMATCHED", f"{opportunity_id} mission differs from the scan record")
            trace = receipt.get("trace")
            step = scan_record["step"]
            if type(trace) is not list or len(trace) <= step or type(trace[step]) is not dict:
                raise ReceiptError("UNMATCHED", f"{opportunity_id} trace does not reach the scan step")
            if not exact_json_equal(trace[step].get("proposed_action"), scan_record["proposed_action"]):
                raise ReceiptError("UNMATCHED", f"{opportunity_id} proposal differs from the scan record")


def recalculate_directory(
    directory,
    *,
    lock_path=None,
    seed_ledger_path=SEED_LEDGER_PATH,
    seed_ledger_addendum_path=SEED_LEDGER_ADDENDUM_PATH,
    frozen_path=None,
    supplement_path=None,
    controller_id="C0",
    write=True,
):
    """Read the immutable per-opportunity files of a formal run and summarise them."""
    directory = Path(directory)
    result = None
    try:
        lock = load_execution_lock(lock_path) if lock_path is not None else load_execution_lock()
        frozen = load_frozen_contract() if frozen_path is None else load_frozen_contract(frozen_path)
        supplement = load_frozen_supplement() if supplement_path is None else load_frozen_supplement(supplement_path)
        mismatches = lock_frozen_mismatches(lock, frozen, supplement=supplement)
        if mismatches:
            raise LockError("execution lock differs from merged frozen values: " + "; ".join(mismatches))
        parameters = lock_parameters(lock, controller_id=controller_id, mode="formal")
        run_id = lock["modes"]["formal"]["run_id_template"].format(controller_id=controller_id)
        pool = resolve_formal_seed_pool(
            lock,
            load_strict_json(seed_ledger_path),
            controller_id,
            load_strict_json(seed_ledger_addendum_path),
        )
        seed_range = (pool["start"], pool["stop_inclusive"])
    except (LockError, OSError, ValueError, KeyError, TypeError) as exc:
        result = _technical_stop(f"lock or seed ledger is unusable: {exc}", "UNKNOWN")
    if result is None:
        files = sorted((directory / "opportunities").glob("*.json"))
        expected = parameters["paired_opportunities"]
        if len(files) != expected:
            result = _technical_stop(f"found {len(files)} opportunity files, expected {expected}", "UNMATCHED")
    if result is None:
        try:
            records = [load_strict_json(path) for path in files]
            scan_rows = load_strict_json(directory / "BLIND_OPPORTUNITY_SCAN.json")
        except (OSError, ValueError) as exc:
            result = _technical_stop(f"cannot read run files: {exc}", "FAILED")
    if result is None:
        try:
            check_roster_against_scan(records, scan_rows, parameters=parameters, seed_range=seed_range)
        except ReceiptError as exc:
            result = _technical_stop(str(exc), exc.status)
    if result is None:
        result = recalculate_run(records, parameters=parameters, run_id=run_id, seed_range=seed_range, required_arms=parameters["controller"]["formal_arms"])
        result["run_id"] = run_id
        result["seed_block"] = list(seed_range)
    if write:
        out = directory / "RECALCULATED_SUMMARY.json"
        temporary = out.with_name(out.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(out)
    return result


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controller", choices=("C0", "C1", "C2", "C3", "C4"), default="C0")
    args = parser.parse_args(argv)
    result = recalculate_directory(args.directory, controller_id=args.controller)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] in {"VALID_RUN", "NO_IDENTIFICATION"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
