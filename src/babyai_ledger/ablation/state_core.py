"""Pure-data state operators and execution-lock access for the frozen V3 contract."""

from __future__ import annotations

import json
from copy import deepcopy
from math import isfinite
from pathlib import Path


ARM_CODES = ("00", "10", "01", "11", "R")
STATE_COMPONENTS = ("ledger", "navigation_hidden", "task_hidden")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCS_DIR = PROJECT_ROOT / "configs" / "ablation_fixtures"
FROZEN_PATH = DOCS_DIR / "decision_rules.json"
SUPPLEMENT_PATH = DOCS_DIR / "decision_supplement.json"
LOCK_PATH = DOCS_DIR / "execution_lock.json"
LOCK_SCHEMA = "babyai_v2_state_component_ablation_execution_lock_v3"
FROZEN_SCHEMA = "supervisor_frozen_decisions_v3"
SUPPLEMENT_SCHEMA = "supervisor_frozen_supplement_v3"

# This is the sole arm-to-operator table.  The runner reads these masks rather
# than branching on arm names.  Navigation hidden is intentionally untouched:
# the frozen fault never damages N_star.
ARM_MASKS = {
    "00": {"inject_fault": True, "restore_ledger": False, "restore_task_hidden": False},
    "10": {"inject_fault": True, "restore_ledger": True, "restore_task_hidden": False},
    "01": {"inject_fault": True, "restore_ledger": False, "restore_task_hidden": True},
    "11": {"inject_fault": True, "restore_ledger": True, "restore_task_hidden": True},
    "R": {"inject_fault": False, "restore_ledger": False, "restore_task_hidden": False},
}


class StateContractError(ValueError):
    """Raised when state inputs do not satisfy the JSON-like contract."""


class LockError(ValueError):
    """Raised when the execution lock lacks a usable machine-readable value."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant: {name}")


def loads_strict_json(text):
    """Parse JSON while refusing duplicate keys and NaN/Infinity literals."""
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def load_strict_json(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return loads_strict_json(stream.read())


def load_frozen_contract(path=FROZEN_PATH):
    try:
        contract = load_strict_json(path)
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read frozen contract {path}: {exc}") from exc
    if type(contract) is not dict or contract.get("schema") != FROZEN_SCHEMA:
        raise LockError("unsupported frozen contract schema")
    return contract


def load_frozen_supplement(path=SUPPLEMENT_PATH):
    try:
        supplement = load_strict_json(path)
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read frozen supplement {path}: {exc}") from exc
    if type(supplement) is not dict or supplement.get("schema") != SUPPLEMENT_SCHEMA:
        raise LockError("unsupported frozen supplement schema")
    return supplement


def ledger_to_pair(ledger):
    """Explicit conversion from a receipt ledger object to the frozen [stage, writes] list.

    The frozen state table writes ledgers as two-element lists; receipts and the
    tracker use {"stage", "writes"}.  The two shapes are never compared directly.
    """
    if type(ledger) is not dict or set(ledger) != {"stage", "writes"}:
        raise StateContractError("ledger must be an object with exactly stage and writes")
    if type(ledger["stage"]) is not int or type(ledger["writes"]) is not int:
        raise StateContractError("ledger stage and writes must be non-boolean ints")
    return [ledger["stage"], ledger["writes"]]


def pair_to_ledger(pair):
    """Explicit conversion from a frozen [stage, writes] list to a ledger object."""
    if type(pair) is not list or len(pair) != 2 or any(type(item) is not int for item in pair):
        raise StateContractError("ledger pair must be a list of two non-boolean ints")
    return {"stage": pair[0], "writes": pair[1]}


def _fraction(lock, path, value):
    """A margin stated as [numerator, denominator] so thresholds use integer arithmetic."""
    fraction = _lock_value(lock, path, "list")
    if len(fraction) != 2 or any(type(item) is not int or item < 1 for item in fraction):
        raise LockError(f"execution lock {'.'.join(path)} must be two positive ints")
    if fraction[0] / fraction[1] != value:
        raise LockError(f"execution lock {'.'.join(path)} does not equal its decimal margin")
    return (fraction[0], fraction[1])


def load_execution_lock(path=LOCK_PATH):
    try:
        lock = load_strict_json(path)
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read execution lock {path}: {exc}") from exc
    if type(lock) is not dict or lock.get("schema") != LOCK_SCHEMA:
        raise LockError("unsupported execution lock schema")
    return lock


def _lock_value(lock, path, kind):
    node = lock
    label = ".".join(path)
    for key in path:
        if type(node) is not dict or key not in node:
            raise LockError(f"execution lock is missing {label}")
        node = node[key]
    if kind == "int":
        if type(node) is not int:
            raise LockError(f"execution lock {label} must be a non-boolean int")
        return node
    if kind == "number":
        if type(node) not in (int, float) or not isfinite(node):
            raise LockError(f"execution lock {label} must be a finite number")
        return float(node)
    if kind == "str":
        if type(node) is not str or not node.strip():
            raise LockError(f"execution lock {label} must be a non-empty string")
        return node
    if kind == "list":
        if type(node) is not list:
            raise LockError(f"execution lock {label} must be a list")
        return node
    if kind == "dict":
        if type(node) is not dict:
            raise LockError(f"execution lock {label} must be an object")
        return node
    raise LockError(f"unsupported lock value kind: {kind}")


def expected_state_table():
    """Derive the post-restoration table implied by ARM_MASKS alone."""
    table = {}
    for arm in ARM_CODES:
        mask = ARM_MASKS[arm]
        ledger_clean = (not mask["inject_fault"]) or mask["restore_ledger"]
        task_clean = (not mask["inject_fault"]) or mask["restore_task_hidden"]
        restores = []
        if mask["restore_ledger"]:
            restores.append("ledger")
        if mask["restore_task_hidden"]:
            restores.append("hidden")
        table[arm] = {
            "ledger": [1, 1] if ledger_clean else [2, 2],
            "navigation_hidden": "N_star",
            "task_hidden": "T_star" if task_clean else "zero",
            "restores": restores,
        }
    return table


def lock_parameters(lock):
    """Return the typed numeric contract that code is allowed to consume.

    Every value comes from a machine-readable lock field.  Nothing here parses
    explanatory prose from the frozen decision file.
    """
    if type(lock) is not dict or lock.get("schema") != LOCK_SCHEMA:
        raise LockError("unsupported execution lock schema")
    arm_order = _lock_value(lock, ("arm_order",), "list")
    if not exact_json_equal(arm_order, list(ARM_CODES)):
        raise LockError("execution lock arm_order differs from state_core.ARM_CODES")
    horizon = _lock_value(lock, ("horizon_steps",), "int")
    step_range = _lock_value(lock, ("eligibility_step_range",), "list")
    if len(step_range) != 2 or any(type(item) is not int for item in step_range):
        raise LockError("execution lock eligibility_step_range must be two ints")
    if horizon < 2 or step_range != [0, horizon - 2]:
        raise LockError("execution lock eligibility_step_range must be [0, horizon_steps - 2]")
    paired = _lock_value(lock, ("paired_opportunities",), "int")
    arms_per = _lock_value(lock, ("arms_per_opportunity",), "int")
    episodes = _lock_value(lock, ("episodes",), "int")
    if paired < 1 or arms_per != len(ARM_CODES) or episodes != paired * arms_per:
        raise LockError("execution lock opportunity/arm/episode counts are inconsistent")
    toggle = _lock_value(lock, ("toggle_action",), "int")
    if _lock_value(lock, ("executed_action_at_event",), "int") != toggle:
        raise LockError("execution lock executed_action_at_event must equal toggle_action")
    for field in ("truncation_legal_action_index", "both_flags_legal_action_index"):
        if _lock_value(lock, ("outcome_rule", field), "int") != horizon - 1:
            raise LockError(f"execution lock outcome_rule.{field} must equal horizon_steps - 1")

    table = _lock_value(lock, ("state_after_restoration",), "dict")
    if not exact_json_equal(table, expected_state_table()):
        raise LockError("execution lock state_after_restoration disagrees with ARM_MASKS")

    reference_min = _lock_value(lock, ("gates", "reference_health_min_successes"), "int")
    if not 0 <= reference_min <= paired:
        raise LockError("execution lock reference-health floor is out of range")
    fault_min = _lock_value(lock, ("gates", "fault_damage_min_delta_joint"), "number")
    positive = _lock_value(lock, ("categories", "positive_margin"), "number")
    meaningful = _lock_value(lock, ("categories", "no_meaningful_margin"), "number")
    alpha = _lock_value(lock, ("statistics", "tail_alpha_per_bound"), "number")
    if not 0 < alpha < 1 or not 0 < meaningful <= positive < 1 or not 0 < fault_min < 1:
        raise LockError("execution lock statistical thresholds are out of range")
    fault_fraction = _fraction(lock, ("gates", "fault_damage_min_delta_joint_fraction"), fault_min)
    positive_fraction = _fraction(lock, ("categories", "positive_margin_fraction"), positive)

    comparison = _lock_value(lock, ("prefix_comparison",), "dict")
    for field in ("float_tolerance", "allowed_fallback_tolerance"):
        if field not in comparison:
            raise LockError(f"execution lock is missing prefix_comparison.{field}")
    allowed = comparison["allowed_fallback_tolerance"]
    if type(allowed) is not float or not 0 < allowed < 1:
        raise LockError("prefix_comparison.allowed_fallback_tolerance must be a small float")
    tolerance = comparison["float_tolerance"]
    if tolerance is not None and not (type(tolerance) is float and tolerance == allowed):
        raise LockError("prefix float tolerance must be null (exact) or the allowed fallback")

    verified = _lock_value(lock, ("outcome_rule",), "dict").get("time_limit_semantics_verified")
    if type(verified) is not bool:
        raise LockError("execution lock outcome_rule.time_limit_semantics_verified must be a bool")
    shapes = _lock_value(lock, ("receipt_shapes",), "dict")
    if set(shapes) != {"image", "navigation_hidden", "task_hidden", "logits"}:
        raise LockError("execution lock receipt_shapes must name image, navigation_hidden, task_hidden, logits")
    for name, shape in shapes.items():
        if type(shape) is not list or not shape or any(type(item) is not int or item < 1 for item in shape):
            raise LockError(f"execution lock receipt_shapes.{name} must be a list of positive ints")

    return {
        "config_id": _lock_value(lock, ("config_id",), "str"),
        "controller_id": _lock_value(lock, ("controller", "controller_id"), "str"),
        "environment_id": _lock_value(lock, ("environment_id",), "str"),
        "arm_order": tuple(arm_order),
        "horizon_steps": horizon,
        "eligibility_step_range": (step_range[0], step_range[1]),
        "paired_opportunities": paired,
        "arms_per_opportunity": arms_per,
        "episodes": episodes,
        "toggle_action": toggle,
        "done_action": _lock_value(lock, ("done_action",), "int"),
        "start_previous_action": _lock_value(lock, ("start_previous_action",), "int"),
        "state_after_restoration": deepcopy(table),
        "reference_health_min_successes": reference_min,
        "fault_damage_min_delta_joint": fault_min,
        "fault_damage_fraction": fault_fraction,
        "positive_margin": positive,
        "positive_margin_fraction": positive_fraction,
        "no_meaningful_margin": meaningful,
        "tail_alpha_per_bound": alpha,
        "prefix_float_tolerance": tolerance,
        "truncation_legal_action_index": horizon - 1,
        "time_limit_semantics_verified": verified,
        "receipt_shapes": deepcopy(shapes),
    }


# Lock fields that the frozen file already states as numbers, strings or arrays.
# Thresholds that the frozen file states in prose are checked by a fixture and
# are never parsed at runtime.
LOCK_TO_FROZEN_FIELDS = (
    (("config_id",), ("route", "config_id")),
    (("runs", "dev", "run_id"), ("route", "dev_run_id")),
    (("runs", "formal", "run_id"), ("route", "formal_run_id")),
    (("arm_order",), ("arms", "order")),
    (("executed_action_at_event",), ("arms", "executed_action_at_event")),
    (("state_after_restoration",), ("arms", "state_after_restoration")),
    (("legacy_equivalence",), ("arms", "legacy_equivalence")),
    (("horizon_steps",), ("carrier", "horizon_steps")),
    (("toggle_action",), ("carrier", "toggle_action")),
    (("done_action",), ("carrier", "done_action")),
    (("start_previous_action",), ("carrier", "start_previous_action")),
    (("environment_id",), ("carrier", "environment_id")),
    (("controller", "path"), ("controller", "path")),
    (("controller", "loader"), ("controller", "loader")),
    (("controller", "controller_id"), ("controller", "controller_id")),
    (("controller", "file_size_bytes"), ("controller", "file_size_bytes")),
    (("runtime_binding", "interpreter"), ("runtime_binding", "interpreter")),
    (("runtime_binding", "required_versions"), ("runtime_binding", "required_versions")),
    (("runtime_binding", "device"), ("runtime_binding", "device")),
    (("statistics", "tail_alpha_per_bound"), ("statistics", "tail_alpha_per_bound")),
    (("statistics", "bounds_in_family"), ("statistics", "bounds_in_family")),
    (("statistics", "familywise_alpha"), ("statistics", "familywise_alpha")),
    (("categories", "evaluation_order"), ("categories", "evaluation_order")),
    (("paired_opportunities",), ("fresh_formal_run", "paired_opportunities")),
    (("arms_per_opportunity",), ("fresh_formal_run", "arms_per_opportunity")),
    (("episodes",), ("fresh_formal_run", "episodes")),
    (("formal_seed_pool",), ("fresh_formal_run", "seed_pool")),
    (("budget", "dev", "wall_clock_cap_seconds"), ("dev_regression_run", "wall_clock_cap_seconds")),
    (("budget", "dev", "output_cap_bytes"), ("dev_regression_run", "output_cap_bytes")),
    (("budget", "formal", "wall_clock_cap_seconds"), ("fresh_formal_run", "wall_clock_cap_seconds_cumulative")),
    (("budget", "formal", "output_cap_bytes"), ("fresh_formal_run", "output_cap_bytes")),
    (("repair_policy", "max_repairs"), ("repair_policy", "max_repairs")),
    (("max_duration_hours",), ("authorization", "max_duration_hours")),
)


# Lock fields governed by the supervisor's frozen supplement, which wins over the
# frozen file where the two differ (candidate identity, total duration, repair).
LOCK_TO_SUPPLEMENT_FIELDS = (
    (("candidate_id",), ("candidate", "candidate_id")),
    (("budget", "total_wall_clock_cap_seconds"), ("duration", "total_wall_clock_cap_seconds")),
    (("budget", "total_stop_status"), None),
    (("repair_policy", "after_formal_files_status"), ("repair_after_formal_files", "status")),
    (("repair_policy", "rerun_seed_pool_if_reauthorized"), ("repair_after_formal_files", "rerun_seed_pool_if_reauthorized")),
    (("dev_prerequisites", "admission_review_glob"), ("admission_gate", "file_pattern")),
    (("formal_prerequisites", "admission_review_glob"), ("admission_gate", "file_pattern")),
)


def lock_frozen_mismatches(lock, frozen, supplement):
    """List machine-readable lock fields that differ from the frozen file or its supplement."""
    missing = object()

    def at(root, path):
        node = root
        for key in path:
            if type(node) is not dict or key not in node:
                return missing
            node = node[key]
        return node

    mismatches = []
    for lock_path, frozen_path in LOCK_TO_FROZEN_FIELDS:
        observed = at(lock, lock_path)
        expected = at(frozen, frozen_path)
        if observed is missing or expected is missing or not exact_json_equal(observed, expected):
            mismatches.append(f"{'.'.join(lock_path)} != frozen {'.'.join(frozen_path)}")
    for lock_path, supplement_path in LOCK_TO_SUPPLEMENT_FIELDS:
        if supplement_path is None:
            continue
        observed = at(lock, lock_path)
        expected = at(supplement, supplement_path)
        if observed is missing or expected is missing or not exact_json_equal(observed, expected):
            mismatches.append(f"{'.'.join(lock_path)} != supplement {'.'.join(supplement_path)}")
    candidate_file = at(lock, ("candidate_file",))
    expected_file = at(supplement, ("candidate", "candidate_file"))
    if type(candidate_file) is not str or type(expected_file) is not str or candidate_file.rsplit("/", 1)[-1] != expected_file:
        mismatches.append("candidate_file != supplement candidate.candidate_file")
    total = at(lock, ("budget", "total_wall_clock_cap_seconds"))
    hours = at(lock, ("max_duration_hours",))
    if type(total) is not int or type(hours) is not int or total != hours * 3600:
        mismatches.append("budget.total_wall_clock_cap_seconds != max_duration_hours * 3600")
    if at(lock, ("budget", "total_stop_status")) != "STOP_BUDGET":
        mismatches.append("budget.total_stop_status != STOP_BUDGET")
    if at(lock, ("repair_policy", "rerun_inside_this_authorization")) is not False:
        mismatches.append("repair_policy.rerun_inside_this_authorization must be false")
    return mismatches


def resolve_formal_seed_pool(lock, seed_ledger):
    """Pick the formal seed block from the lock and the reviewer's seed ledger."""
    pool = _lock_value(lock, ("formal_seed_pool",), "dict")
    rule = _lock_value(lock, ("formal_seed_pool_fallback_rule",), "dict")
    for name in ("start", "stop_inclusive", "count"):
        if type(pool.get(name)) is not int:
            raise LockError(f"execution lock formal_seed_pool.{name} must be an int")
    for name in ("block_start_multiple_of", "min_start", "end_below", "count"):
        if type(rule.get(name)) is not int:
            raise LockError(f"execution lock formal_seed_pool_fallback_rule.{name} must be an int")
    if pool["stop_inclusive"] - pool["start"] + 1 != pool["count"] or pool.get("order") != "ascending":
        raise LockError("execution lock formal_seed_pool is internally inconsistent")
    if type(seed_ledger) is not dict:
        raise LockError("seed ledger must be a JSON object")
    verdict = seed_ledger.get("seed_pool_verdict")
    if verdict == "CLEAN":
        return {"start": pool["start"], "stop_inclusive": pool["stop_inclusive"], "source": "PRIMARY"}
    if verdict != "USE_FALLBACK":
        raise LockError("seed ledger verdict must be CLEAN or USE_FALLBACK")
    block = seed_ledger.get("fallback_block")
    if type(block) is list and len(block) == 2:
        start, stop = block
    elif type(block) is dict:
        start, stop = block.get("start"), block.get("stop_inclusive")
    else:
        raise LockError("seed ledger fallback_block is missing or malformed")
    if type(start) is not int or type(stop) is not int:
        raise LockError("seed ledger fallback_block bounds must be non-boolean ints")
    if (
        stop - start + 1 != rule["count"]
        or rule["count"] != pool["count"]
        or start % rule["block_start_multiple_of"] != 0
        or start < rule["min_start"]
        or stop >= rule["end_below"]
    ):
        raise LockError("seed ledger fallback_block violates the frozen fallback rule")
    return {"start": start, "stop_inclusive": stop, "source": "FALLBACK"}


def validate_json_like(value, path="$", ancestors=None):
    """Reject non-JSON values, non-finite floats, and cyclic containers."""
    if ancestors is None:
        ancestors = set()

    value_type = type(value)
    if value is None or value_type in (bool, int, str):
        return
    if value_type is float:
        if not isfinite(value):
            raise StateContractError(f"{path} must be finite")
        return
    if value_type not in (list, dict):
        raise StateContractError(f"{path} is not JSON-like: {value_type.__name__}")

    identity = id(value)
    if identity in ancestors:
        raise StateContractError(f"{path} contains a cycle")
    ancestors.add(identity)
    try:
        if value_type is list:
            for index, item in enumerate(value):
                validate_json_like(item, f"{path}[{index}]", ancestors)
        else:
            for key, item in value.items():
                if type(key) is not str:
                    raise StateContractError(f"{path} has a non-string key")
                validate_json_like(item, f"{path}.{key}", ancestors)
    finally:
        ancestors.remove(identity)


def exact_json_equal(left, right):
    """Compare JSON values while keeping their primitive types significant."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            exact_json_equal(left[key], right[key]) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            exact_json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _require_state(name, value):
    if type(value) is not dict:
        raise StateContractError(f"{name} must be a dict")
    missing = [key for key in STATE_COMPONENTS if key not in value]
    if missing:
        raise StateContractError(f"{name} missing components: {', '.join(missing)}")
    validate_json_like(value, f"${name}")
    _require_ledger(f"{name}.ledger", value["ledger"])


def _require_ledger(name, value):
    if type(value) is not dict:
        raise StateContractError(f"{name} must be a dict")
    for key in ("stage", "writes"):
        if key not in value:
            raise StateContractError(f"{name}.{key} is missing")
        if type(value[key]) is not int or value[key] < 0:
            raise StateContractError(f"{name}.{key} must be a non-boolean int >= 0")


def _require_step_count(value):
    if type(value) is not int or value < 0:
        raise StateContractError("t_star_steps must be a non-negative non-boolean int")


def arm_mask(arm):
    """Return a detached mask for a known arm code."""
    if type(arm) is not str or arm not in ARM_MASKS:
        raise StateContractError(f"unsupported arm code: {arm!r}")
    return deepcopy(ARM_MASKS[arm])


def make_arm_states(
    pre_fault_state,
    post_fault_state,
    reference_state,
    task_hidden_zero,
    t_star_steps,
):
    """Apply the frozen five-arm mask table to JSON-like event states.

    Each state has `ledger`, `navigation_hidden`, and `task_hidden` keys. Other
    post-fault fields (such as observation, previous action, and reset flags) are
    passed through unchanged. Only ledger and task hidden vary across the four
    fault arms. `t_star_steps == 0` remains a valid snapshot, not an exclusion.
    """
    _require_state("pre_fault_state", pre_fault_state)
    _require_state("post_fault_state", post_fault_state)
    _require_state("reference_state", reference_state)
    validate_json_like(task_hidden_zero, "$task_hidden_zero")
    _require_step_count(t_star_steps)

    if not exact_json_equal(
        pre_fault_state["navigation_hidden"], post_fault_state["navigation_hidden"]
    ):
        raise StateContractError("navigation_hidden changed across the fault write")
    if not exact_json_equal(post_fault_state["task_hidden"], task_hidden_zero):
        raise StateContractError("post_fault_state.task_hidden must equal task_hidden_zero")

    results = {}
    for code in ARM_CODES:
        mask = ARM_MASKS[code]
        result = deepcopy(post_fault_state if mask["inject_fault"] else reference_state)
        if mask["restore_ledger"]:
            result["ledger"] = deepcopy(pre_fault_state["ledger"])
        if mask["restore_task_hidden"]:
            result["task_hidden"] = deepcopy(pre_fault_state["task_hidden"])
        validate_json_like(result, f"$arms.{code}")
        results[code] = result
    return results
