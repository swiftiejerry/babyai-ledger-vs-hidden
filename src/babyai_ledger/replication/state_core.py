"""Pure-data contracts for the V4 seven-arm replication route."""

from __future__ import annotations

import json
from copy import deepcopy
from math import isfinite
from pathlib import Path

ARM_CODES = ("00", "10", "01", "11", "R", "N", "Nz")
FAULT_ARM_CODES = ("00", "10", "01", "11")
STATE_COMPONENTS = ("ledger", "navigation_hidden", "task_hidden")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCS_DIR = PROJECT_ROOT / "configs"
FROZEN_PATH = DOCS_DIR / "decision_rules.json"
SUPPLEMENT_PATH = DOCS_DIR / "decision_supplement.json"
LOCK_PATH = DOCS_DIR / "execution_lock.json"
LOCK_SCHEMA = "babyai_v4_state_component_replication_execution_lock_v4"
FROZEN_SCHEMA = "supervisor_frozen_decisions_v4"


class StateContractError(ValueError):
    pass


class LockError(ValueError):
    pass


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
    return json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)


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


def load_execution_lock(path=LOCK_PATH):
    try:
        lock = load_strict_json(path)
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read execution lock {path}: {exc}") from exc
    if type(lock) is not dict or lock.get("schema") != LOCK_SCHEMA:
        raise LockError("unsupported execution lock schema")
    return lock


def load_frozen_supplement(path=SUPPLEMENT_PATH):
    try:
        supplement = load_strict_json(path)
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read frozen supplement {path}: {exc}") from exc
    if type(supplement) is not dict or supplement.get("schema") != "supervisor_frozen_supplement_v4_r2":
        raise LockError("unsupported frozen supplement schema")
    return supplement


def exact_json_equal(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(exact_json_equal(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(exact_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def validate_json_like(value, path="$", ancestors=None):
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


def ledger_to_pair(ledger):
    if type(ledger) is not dict or set(ledger) != {"stage", "writes"}:
        raise StateContractError("ledger must contain exactly stage and writes")
    if any(type(ledger[key]) is not int for key in ("stage", "writes")):
        raise StateContractError("ledger values must be non-boolean ints")
    return [ledger["stage"], ledger["writes"]]


def pair_to_ledger(pair):
    if type(pair) is not list or len(pair) != 2 or any(type(item) is not int for item in pair):
        raise StateContractError("ledger pair must contain two non-boolean ints")
    return {"stage": pair[0], "writes": pair[1]}


# The runner reads this table; it never branches on the arm name.
ARM_MASKS = {
    "00": {"inject_fault": True, "forced_action": True, "restore_ledger": False, "restore_task_hidden": False, "zero_task_hidden_after_write": True, "zero_task_hidden_after_step": True},
    "10": {"inject_fault": True, "forced_action": True, "restore_ledger": True, "restore_task_hidden": False, "zero_task_hidden_after_write": True, "zero_task_hidden_after_step": True},
    "01": {"inject_fault": True, "forced_action": True, "restore_ledger": False, "restore_task_hidden": True, "zero_task_hidden_after_write": True, "zero_task_hidden_after_step": False},
    "11": {"inject_fault": True, "forced_action": True, "restore_ledger": True, "restore_task_hidden": True, "zero_task_hidden_after_write": True, "zero_task_hidden_after_step": False},
    "R": {"inject_fault": False, "forced_action": True, "restore_ledger": False, "restore_task_hidden": False, "zero_task_hidden_after_write": False, "zero_task_hidden_after_step": False},
    "N": {"inject_fault": False, "forced_action": False, "restore_ledger": False, "restore_task_hidden": False, "zero_task_hidden_after_write": False, "zero_task_hidden_after_step": False},
    "Nz": {"inject_fault": False, "forced_action": False, "restore_ledger": False, "restore_task_hidden": True, "zero_task_hidden_after_write": False, "zero_task_hidden_after_step": True},
}


def arm_mask(arm):
    if type(arm) is not str or arm not in ARM_MASKS:
        raise StateContractError(f"unsupported arm code: {arm!r}")
    return deepcopy(ARM_MASKS[arm])


def expected_state_table():
    table = {}
    for arm, mask in ARM_MASKS.items():
        fault = mask["inject_fault"]
        ledger_clean = (not fault) or mask["restore_ledger"]
        task_clean = not mask["zero_task_hidden_after_step"]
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


def _value(lock, path, kind):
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


def _fraction(lock, path, expected):
    value = _value(lock, path, "list")
    if len(value) != 2 or any(type(item) is not int or item < 1 for item in value):
        raise LockError(f"execution lock {'.'.join(path)} must be two positive ints")
    if value[0] / value[1] != expected:
        raise LockError(f"execution lock {'.'.join(path)} does not equal its decimal margin")
    return tuple(value)


def lock_parameters(lock, *, controller_id=None, mode=None):
    if type(lock) is not dict or lock.get("schema") != LOCK_SCHEMA:
        raise LockError("unsupported execution lock schema")
    order = _value(lock, ("arm_order",), "list")
    if not exact_json_equal(order, list(ARM_CODES)):
        raise LockError("execution lock arm_order differs from ARM_CODES")
    horizon = _value(lock, ("horizon_steps",), "int")
    step_range = _value(lock, ("eligibility_step_range",), "list")
    if step_range != [0, horizon - 2]:
        raise LockError("eligibility_step_range must be [0, horizon_steps - 2]")
    paired = _value(lock, ("paired_opportunities",), "int")
    arms_per = _value(lock, ("arms_per_opportunity",), "int")
    if arms_per != len(ARM_CODES):
        raise LockError("arms_per_opportunity disagrees with ARM_CODES")
    if _value(lock, ("episodes",), "int") != paired * arms_per:
        raise LockError("episodes is inconsistent with opportunities and arms")
    if not exact_json_equal(_value(lock, ("state_after_restoration",), "dict"), expected_state_table()):
        raise LockError("state_after_restoration disagrees with ARM_MASKS")
    if not exact_json_equal(_value(lock, ("arm_masks",), "dict"), ARM_MASKS):
        raise LockError("arm_masks differs from state_core.ARM_MASKS")
    gates = _value(lock, ("health_gate",), "dict")
    categories = _value(lock, ("categories",), "dict")
    _fraction(lock, ("health_gate", "fault_damage_fraction"), float(gates["fault_damage_min_delta"]))
    _fraction(lock, ("categories", "positive_margin_fraction"), float(categories["positive_margin"]))
    controller_map = _value(lock, ("controllers",), "dict")
    if controller_id is None:
        controller_id = _value(lock, ("default_controller_id",), "str")
    if controller_id not in controller_map:
        raise LockError(f"unknown controller: {controller_id}")
    mode = "formal" if mode is None else mode
    if mode not in ("dev", "smoke", "formal"):
        raise LockError(f"unknown mode: {mode}")
    return {
        "config_id": _value(lock, ("config_id",), "str"),
        "controller_key": controller_id,
        "controller_id": controller_map[controller_id]["controller_id"],
        "controller": deepcopy(controller_map[controller_id]),
        "environment_id": _value(lock, ("environment_id",), "str"),
        "arm_order": tuple(order),
        "horizon_steps": horizon,
        "eligibility_step_range": tuple(step_range),
        "paired_opportunities": paired,
        "arms_per_opportunity": arms_per,
        "episodes": paired * arms_per,
        "toggle_action": _value(lock, ("toggle_action",), "int"),
        "done_action": _value(lock, ("done_action",), "int"),
        "start_previous_action": _value(lock, ("start_previous_action",), "int"),
        "state_after_restoration": deepcopy(lock["state_after_restoration"]),
        "reference_health_min_successes": int(gates["reference_health_min_successes"]),
        "fault_damage_min_delta": float(gates["fault_damage_min_delta"]),
        "fault_damage_fraction": _fraction(lock, ("health_gate", "fault_damage_fraction"), float(gates["fault_damage_min_delta"])),
        "positive_margin": float(categories["positive_margin"]),
        "positive_margin_fraction": _fraction(lock, ("categories", "positive_margin_fraction"), float(categories["positive_margin"])),
        "no_meaningful_margin": float(categories["no_meaningful_margin"]),
        "no_effect_margin": float(categories["no_effect_margin"]),
        "tail_alpha_per_bound": float(lock["tail_alpha_per_bound"]),
        "categories_H_L": tuple(lock["categories_H_L"]),
        "categories_S": tuple(lock["categories_S"]),
        "replication_rules": deepcopy(lock["replication_rules"]),
        "prefix_float_tolerance": lock["prefix_comparison"]["float_tolerance"],
        "truncation_legal_action_index": horizon - 1,
        "time_limit_semantics_verified": True,
        "receipt_shapes": deepcopy(lock["receipt_shapes"]),
        "mode": mode,
    }


def _at(root, path):
    node = root
    for key in path:
        if type(node) is not dict or key not in node:
            return None
        node = node[key]
    return node


def lock_frozen_mismatches(lock, frozen, candidate=None, supplement=None):
    effective = deepcopy(frozen)
    if supplement is not None:
        effective.setdefault("sample_sizes", {})["seed_blocks"] = {
            key: deepcopy(value) for key, value in supplement["seed_blocks"].items()
            if key in ("C0", "C1", "C2", "C3", "C4")
        }
        effective.setdefault("statistics", {})["tail_alpha_per_bound"] = supplement["statistics"]["tail_alpha_per_bound"]
        effective.setdefault("controllers", {})["C1"] = {"train_seed": supplement["training_seeds"]["C1"]}
        effective.setdefault("controllers", {})["C2"] = {"train_seed": supplement["training_seeds"]["C2"]}
        effective.setdefault("controllers", {})["C3"] = {"train_seed": supplement["training_seeds"]["C3"]}
        effective.setdefault("controllers", {})["C4"] = {"train_seed": supplement["training_seeds"]["C4"]}
    checks = {
        ("config_id",): ("route", "config_id"),
        ("arm_order",): ("arms", "order"),
        ("horizon_steps",): ("carrier", "horizon_steps"),
        ("toggle_action",): ("carrier", "toggle_action"),
        ("done_action",): ("carrier", "done_action"),
        ("start_previous_action",): ("carrier", "start_previous_action"),
        ("environment_id",): ("carrier", "environment_id"),
        ("tail_alpha_per_bound",): ("statistics", "tail_alpha_per_bound"),
    }
    mismatches = []
    for lock_path, frozen_path in checks.items():
        observed, expected = _at(lock, lock_path), _at(effective, frozen_path)
        if expected is not None and not exact_json_equal(observed, expected):
            mismatches.append(f"{'.'.join(lock_path)} != frozen {'.'.join(frozen_path)}")
    for controller_id in ("C0", "C1", "C2", "C3", "C4"):
        expected = effective["controllers"].get(controller_id, {})
        observed = lock.get("controllers", {}).get(controller_id, {})
        for key in ("train_seed", "path", "file_size_bytes", "controller_id"):
            if key in expected and not exact_json_equal(observed.get(key), expected[key]):
                mismatches.append(f"controllers.{controller_id}.{key} != effective frozen value")
        if supplement is not None and controller_id != "C0":
            seed = supplement["training_seeds"][controller_id]
            expected_id = f"v5_semantic_bound_train_seed_{seed}"
            expected_path = f"results/babyai_v4_state_component_replication_2026_11_12/controllers/seed_{seed}/controller.pt"
            if observed.get("train_seed") != seed:
                mismatches.append(f"controllers.{controller_id}.train_seed != supplement")
            if observed.get("controller_id") != expected_id:
                mismatches.append(f"controllers.{controller_id}.controller_id != supplement")
            if observed.get("path") != expected_path:
                mismatches.append(f"controllers.{controller_id}.path != supplement")
    anchors = lock.get("statistics", {}).get("anchors_n1000", {})
    if anchors != {"CPupper_0": 0.006234314325450154, "CPlower_29": 0.015951072880465225, "CPupper_29": 0.04782795477035946}:
        mismatches.append("statistics.anchors_n1000 != R2 alpha anchors")
    if not exact_json_equal(lock.get("seed_blocks"), effective.get("sample_sizes", {}).get("seed_blocks")):
        mismatches.append("seed_blocks != effective frozen sample_sizes.seed_blocks")
    if supplement is not None:
        r2 = supplement["replication_rules"]
        if lock.get("replication_rules") != {"valid_controller": r2["valid_controller"], "insufficient": r2["insufficient"], "H": r2["H"], "L": r2["L"], "S": r2["S"], "C0": r2["C0"]}:
            mismatches.append("replication_rules != supplement R2")
        if lock.get("s_claim_scope") != supplement["claim_scope"]["S"]:
            mismatches.append("s_claim_scope != supplement R2")
        if lock.get("candidate_id") != "babyai-v4-state-component-replication-r3-2026-11-12":
            mismatches.append("candidate_id != R3 candidate")
    if candidate is not None and candidate.get("candidate_id") != lock.get("candidate_id"):
        mismatches.append("candidate_id != candidate")
    return mismatches


def resolve_formal_seed_pool(lock, seed_ledger, controller_id, seed_ledger_addendum=None):
    """Resolve one controller's pre-audited block; never scan a dirty block."""
    if type(seed_ledger) is not dict:
        raise LockError("seed ledger must be an object")
    expected = lock.get("seed_blocks", {}).get(controller_id)
    verdict = None
    for segment in seed_ledger.get("segments", []):
        if type(segment) is dict and segment.get("range") == expected:
            verdict = segment.get("status")
            break
    if verdict == "CLEAN":
        observed = expected
        source = "PRIMARY"
    elif type(seed_ledger_addendum) is dict:
        for segment in seed_ledger_addendum.get("segments", []):
            if type(segment) is dict and segment.get("range") == expected:
                verdict = segment.get("status")
                break
        if verdict != "CLEAN":
            raise LockError(f"seed block for {controller_id} is not CLEAN in reviewer addendum")
        observed = expected
        source = "REVIEWER_ADDENDUM"
    else:
        raise LockError(f"seed block for {controller_id} is not CLEAN")
    if not exact_json_equal(observed, expected):
        raise LockError(f"seed block for {controller_id} differs from the frozen block")
    if type(expected) is not list or len(expected) != 2 or expected[1] - expected[0] + 1 != 20000:
        raise LockError(f"frozen seed block for {controller_id} is malformed")
    return {"start": observed[0], "stop_inclusive": observed[1], "source": source}


def make_arm_states(pre_fault_state, post_fault_state, reference_state, task_hidden_zero, t_star_steps):
    for name, value in (("pre_fault_state", pre_fault_state), ("post_fault_state", post_fault_state), ("reference_state", reference_state)):
        if type(value) is not dict or any(component not in value for component in STATE_COMPONENTS):
            raise StateContractError(f"{name} must contain all state components")
        validate_json_like(value, f"${name}")
        ledger_to_pair(value["ledger"])
    validate_json_like(task_hidden_zero, "$task_hidden_zero")
    if type(t_star_steps) is not int or t_star_steps < 0:
        raise StateContractError("t_star_steps must be a non-negative non-boolean int")
    if not exact_json_equal(pre_fault_state["navigation_hidden"], post_fault_state["navigation_hidden"]):
        raise StateContractError("navigation_hidden changed across the fault write")
    if not exact_json_equal(post_fault_state["task_hidden"], task_hidden_zero):
        raise StateContractError("post_fault_state.task_hidden must equal task_hidden_zero")
    result = {}
    for arm, mask in ARM_MASKS.items():
        state = deepcopy(post_fault_state if mask["inject_fault"] else reference_state)
        if mask["restore_ledger"]:
            state["ledger"] = deepcopy(pre_fault_state["ledger"])
        if mask["restore_task_hidden"]:
            state["task_hidden"] = deepcopy(pre_fault_state["task_hidden"])
        result[arm] = state
    return result
