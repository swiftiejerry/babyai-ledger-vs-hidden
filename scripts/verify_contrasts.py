"""Independent, read-only V4 raw-result recalculator.

No V4 implementation module is imported. Formal mode reads only the raw scan,
raw opportunity groups and frozen contract/supplement documents. The
development self-test mode checks known C0 and smoke fixtures but suppresses
cross-controller inference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
FROZEN_PATH = CONFIGS / "decision_rules.json"
SUPPLEMENT_PATH = CONFIGS / "decision_supplement.json"
DEFAULT_RESULTS = ROOT / "data" / "raw" / "babyai_v4_state_component_replication_2026_11_12"
ARM_ORDER = ("00", "10", "01", "11", "R", "N", "Nz")
FAULT_ARMS = ("00", "10", "01", "11", "R")
NO_FAULT_ARMS = ("N", "Nz")
TAIL_ALPHA = 0.05 / 26
DEV_SEED_START = 550000
DEV_SEED_STOP = 550482
DEV_OPPORTUNITIES = 48


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def cp_lower(k: int, n: int, alpha: float = TAIL_ALPHA) -> float:
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k: int, n: int, alpha: float = TAIL_ALPHA) -> float:
    if k == n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def paired_contrast(treated: list[int], comparator: list[int]) -> dict:
    if len(treated) != len(comparator) or not treated:
        raise ValueError("paired outcomes must have equal positive lengths")
    n = len(treated)
    a = sum(left == 1 and right == 0 for left, right in zip(treated, comparator))
    b = sum(left == 0 and right == 1 for left, right in zip(treated, comparator))
    lower = cp_lower(a, n) - cp_upper(b, n)
    upper = cp_upper(a, n) - cp_lower(b, n)
    return {"n": n, "a": a, "b": b, "delta": (a - b) / n, "lower": lower, "upper": upper}


def classify_hl(value: dict) -> str:
    if value["upper"] < 0:
        return "JOINT_WORSE"
    if (value["a"] - value["b"]) * 10 >= value["n"] and value["lower"] > 0:
        return "POSITIVE_INCREMENT"
    if value["upper"] < 0.05:
        return "NO_MEANINGFUL_INCREMENT"
    return "UNCERTAIN"


def classify_s(value: dict) -> str:
    if value["lower"] > 0:
        return "RESET_HELPS_WITHOUT_FAULT"
    if value["upper"] < 0:
        return "RESET_HURTS_WITHOUT_FAULT"
    if value["upper"] < 0.02 and value["lower"] > -0.02:
        return "NO_EFFECT_WITHOUT_FAULT"
    return "UNCERTAIN"


def _outcome(receipt: dict) -> tuple[int, bool]:
    trace = receipt.get("trace")
    if type(trace) is not list or not trace or type(trace[-1]) is not dict:
        raise ValueError(f"{receipt.get('episode_id')}: missing final trace row")
    if receipt.get("trace_complete") is not True or receipt.get("technical_status") != "COMPLETE":
        raise ValueError(f"{receipt.get('episode_id')}: raw episode not marked complete")
    if receipt.get("steps") != len(trace):
        raise ValueError(f"{receipt.get('episode_id')}: steps differs from trace length")
    if any(type(row) is not dict or row.get("action_index") != index for index, row in enumerate(trace)):
        raise ValueError(f"{receipt.get('episode_id')}: trace action indices are not contiguous")
    if len(trace) > 720:
        raise ValueError(f"{receipt.get('episode_id')}: trace exceeds frozen 720-step horizon")
    for row in trace:
        if type(row.get("terminated")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError(f"{receipt.get('episode_id')}: non-boolean end flag")
        reward_value = row.get("reward")
        if type(reward_value) not in (int, float) or type(reward_value) is bool or not math.isfinite(reward_value):
            raise ValueError(f"{receipt.get('episode_id')}: non-finite or non-numeric reward")
    if any(row.get("terminated") or row.get("truncated") for row in trace[:-1]):
        raise ValueError(f"{receipt.get('episode_id')}: trace continues after end flag")
    final = trace[-1]
    reward = final.get("reward")
    if type(reward) not in (int, float) or type(reward) is bool:
        raise ValueError(f"{receipt.get('episode_id')}: invalid final reward")
    if type(final.get("terminated")) is not bool or type(final.get("truncated")) is not bool:
        raise ValueError(f"{receipt.get('episode_id')}: invalid final flags")
    if not (final["terminated"] or final["truncated"]):
        raise ValueError(f"{receipt.get('episode_id')}: final trace has no end flag")
    if final["truncated"] and final["action_index"] != 719:
        raise ValueError(f"{receipt.get('episode_id')}: truncation is not at action 719")
    if final["action_index"] == 719 and final["truncated"] is not True:
        raise ValueError(f"{receipt.get('episode_id')}: action 719 lacks truncation flag")
    if final["truncated"] and not final["terminated"] and reward != 0.0:
        raise ValueError(f"{receipt.get('episode_id')}: truncation-only final reward is nonzero")
    success = final.get("terminated") is True and reward > 0
    if success and reward != 1.0 - 0.9 * (len(trace) / 720):
        raise ValueError(f"{receipt.get('episode_id')}: positive terminal reward differs from carrier formula")
    if receipt.get("success") is not success:
        raise ValueError(f"{receipt.get('episode_id')}: receipt success disagrees with final trace")
    if receipt.get("terminated") is not final.get("terminated") or receipt.get("truncated") is not final.get("truncated"):
        raise ValueError(f"{receipt.get('episode_id')}: end flags disagree with final trace")
    total_reward = sum(row.get("reward", 0.0) for row in trace)
    if receipt.get("reward") != total_reward:
        raise ValueError(f"{receipt.get('episode_id')}: total reward disagrees with trace")
    return int(success), success


def _scan_roster(scan: list[dict], n: int, expected_scan_start: int,
                 seed_range: tuple[int, int]) -> tuple[list[str], bool, str]:
    if type(scan) is not list or not scan:
        return [], False, "missing or malformed scan"
    for index, row in enumerate(scan):
        if type(row) is not dict or type(row.get("seed")) is not int:
            return [], False, "malformed scan row"
        if row["seed"] != expected_scan_start + index:
            return [], False, "scan is not contiguous ascending seeds"
        if type(row.get("opportunity_found")) is not bool:
            return [], False, "scan opportunity flag is not boolean"
        if row["opportunity_found"] and type(row.get("pre_event_record")) is not dict:
            return [], False, "eligible scan row has no pre-event record"
    eligible = [row for row in scan if row["opportunity_found"]]
    chosen = eligible[:n]
    if len(chosen) != n:
        return [], False, f"only {len(chosen)} eligible opportunities, expected {n}"
    ids = []
    for row in chosen:
        item = row["pre_event_record"]
        if item.get("seed") != row["seed"] or type(item.get("step")) is not int:
            return [], False, "scan pre-event record disagrees with its row"
        if not seed_range[0] <= row["seed"] <= seed_range[1]:
            return [], False, "eligible seed outside locked controller block"
        ids.append(f"{row['seed']}:{item['step']}")
    return ids, True, "accepted"


def recalc_raw_directory(directory: Path, *, controller_id: str, expected_arms_by_group,
                         n_expected: int, expected_scan_start: int,
                         seed_range: tuple[int, int], formal: bool) -> dict:
    """Recalculate raw opportunity files without reading summaries or implementation code."""
    scan_path = directory / "BLIND_OPPORTUNITY_SCAN.json"
    scan = load_json(scan_path) if scan_path.is_file() else None
    paths = sorted((directory / "opportunities").glob("*.json"))
    groups = [load_json(path) for path in paths]
    group_ids = [group.get("opportunity_id") if type(group) is dict else None for group in groups]
    if scan is not None:
        expected_ids, roster_ok, roster_reason = _scan_roster(scan, n_expected, expected_scan_start, seed_range)
    else:
        expected_ids, roster_ok, roster_reason = [], False, "BLIND_OPPORTUNITY_SCAN.json is absent"
    files_ok = len(groups) == n_expected and all(type(item) is str for item in group_ids)
    roster_ok = roster_ok and group_ids == expected_ids
    seen_ids: set[str] = set()
    all_arms_ok = files_ok
    outcomes_by_group: list[dict[str, int]] = []
    per_arm_successes: dict[str, int] = {}
    per_arm_counts: dict[str, int] = {}
    success_field_matches = True
    joint_equal = True
    opportunity_context_ok = True
    for group in groups:
        if type(group) is not dict or set(group) != {"opportunity_id", "receipts"}:
            all_arms_ok = False
            continue
        opportunity_id = group["opportunity_id"]
        if opportunity_id in seen_ids:
            all_arms_ok = False
        seen_ids.add(opportunity_id)
        receipts = group.get("receipts")
        if type(receipts) is not list:
            all_arms_ok = False
            continue
        observed_arms = [receipt.get("arm") for receipt in receipts if type(receipt) is dict]
        if len(observed_arms) != len(receipts):
            all_arms_ok = False
            continue
        if expected_arms_by_group is None:
            expected_arms = ARM_ORDER
        elif isinstance(expected_arms_by_group, dict):
            expected_arms = expected_arms_by_group.get(opportunity_id, ())
        else:
            expected_arms = expected_arms_by_group
        if tuple(observed_arms) != tuple(expected_arms):
            all_arms_ok = False
        per_arm: dict[str, int] = {}
        if len(observed_arms) != len(set(observed_arms)):
            all_arms_ok = False
        for receipt in receipts:
            arm = receipt.get("arm")
            expected_episode_id = f"{opportunity_id}:{arm}"
            if receipt.get("episode_id") != expected_episode_id:
                opportunity_context_ok = False
            if receipt.get("opportunity_id") != opportunity_id:
                opportunity_context_ok = False
            try:
                seed_text, step_text = opportunity_id.split(":", 1)
                seed, step = int(seed_text), int(step_text)
            except (AttributeError, ValueError):
                opportunity_context_ok = False
                seed, step = -1, -1
            if receipt.get("seed") != seed or receipt.get("opportunity_step") != step:
                opportunity_context_ok = False
            if not seed_range[0] <= seed <= seed_range[1]:
                opportunity_context_ok = False
            outcome, _success = _outcome(receipt)
            per_arm[arm] = outcome
            per_arm_successes[arm] = per_arm_successes.get(arm, 0) + outcome
            per_arm_counts[arm] = per_arm_counts.get(arm, 0) + 1
        outcomes_by_group.append(per_arm)
        if {"11", "R"} <= set(per_arm):
            pair = {receipt["arm"]: receipt for receipt in receipts}
            left, right = pair["11"], pair["R"]
            joint_equal = joint_equal and per_arm["11"] == per_arm["R"]
            joint_equal = joint_equal and all(left[key] == right[key] for key in ("reward", "steps"))

    expected_receipt_count = sum(len(tuple(v)) for v in expected_arms_by_group.values()) if isinstance(expected_arms_by_group, dict) else n_expected * len(tuple(expected_arms_by_group or ARM_ORDER))
    actual_receipt_count = sum(per_arm_counts.values())
    arms_complete = all_arms_ok and actual_receipt_count == expected_receipt_count
    technical = files_ok and arms_complete and opportunity_context_ok and joint_equal

    result: dict[str, Any] = {
        "controller_id": controller_id,
        "data_kind": "FORMAL_RAW" if formal else "DEVELOPMENT_ONLY",
        "n": len(groups),
        "expected_n": n_expected,
        "success_counts": per_arm_successes,
        "arm_opportunity_counts": per_arm_counts,
        "expected_episode_count": expected_receipt_count,
        "observed_episode_count": actual_receipt_count,
        "opportunity_files_gate": files_ok,
        "arm_completeness_gate": arms_complete,
        "success_receipt_vs_final_trace_gate": success_field_matches,
        "opportunity_context_gate": opportunity_context_ok,
        "roster_gate": roster_ok,
        "roster_reason": roster_reason,
        "seed_block": list(seed_range),
        "11_equals_R_outcome_reward_steps": joint_equal,
        "technical_gate": technical,
    }
    if {"R"} <= set(per_arm_counts) and formal:
        result["reference_health_gate"] = 4 * per_arm_successes["R"] >= 3 * n_expected
    else:
        result["reference_health_gate"] = None
    if {"00", "11"} <= set(per_arm_counts) and formal:
        result["fault_damage_gate"] = (per_arm_successes["11"] - per_arm_successes["00"]) * 10 >= n_expected
    else:
        result["fault_damage_gate"] = None

    for contrast, left, right, classifier in (
        ("H", "11", "10", classify_hl),
        ("L", "11", "01", classify_hl),
        ("S", "Nz", "N", classify_s),
    ):
        pairs = [(group[left], group[right]) for group in outcomes_by_group if left in group and right in group]
        if pairs:
            value = paired_contrast([pair[0] for pair in pairs], [pair[1] for pair in pairs])
            value["category"] = classifier(value)
            value["paired_opportunities"] = len(pairs)
            result[contrast] = value
    if formal:
        if controller_id == "C0":
            valid = n_expected == 1000 and result["n"] == 1000 and technical and roster_ok
        else:
            valid = (
                n_expected == 1000 and result["n"] == 1000 and technical and roster_ok
                and result.get("reference_health_gate") is True
                and result.get("fault_damage_gate") is True
            )
        result["formal_raw_valid_for_contrasts"] = valid
    return result


def aggregate_cross_controller(controller_results: dict[str, dict], *, training_attempts: dict[str, int],
                               smoke_validated: dict[str, bool], supplement: dict) -> dict:
    """Apply supplement rules; upstream training/smoke status must be separately established."""
    rules = supplement["replication_rules"]
    new_ids = ("C1", "C2", "C3", "C4")
    valid = [cid for cid in new_ids
             if controller_results.get(cid, {}).get("formal_raw_valid_for_contrasts") is True
             and training_attempts.get(cid) == 1
             and smoke_validated.get(cid) is True]
    result: dict[str, Any] = {"status": None, "valid_new_controllers": valid, "valid_count": len(valid),
                              "upstream_training_and_smoke_checked": True,
                              "not_counted": {cid: {
                                  "formal_raw_valid": controller_results.get(cid, {}).get("formal_raw_valid_for_contrasts") is True,
                                  "training_attempts": training_attempts.get(cid),
                                  "smoke_validated": smoke_validated.get(cid),
                              } for cid in new_ids if cid not in valid}}
    if len(valid) < 3:
        result.update({"status": "INSUFFICIENT_VALID_CONTROLLERS",
                       "H": "INSUFFICIENT_VALID_CONTROLLERS",
                       "L": "INSUFFICIENT_VALID_CONTROLLERS"})
        return result

    def decide(contrast: str, replicate: str, contradictions: set[str]) -> str:
        categories = [controller_results[cid][contrast]["category"] for cid in valid]
        if sum(category == replicate for category in categories) >= 3:
            return "REPLICATED"
        if sum(category in contradictions for category in categories) >= 2:
            return "NOT_REPLICATED"
        return "INCONCLUSIVE"

    result["status"] = "SUFFICIENT_VALID_CONTROLLERS"
    result["H"] = decide("H", "JOINT_WORSE", {"NO_MEANINGFUL_INCREMENT", "POSITIVE_INCREMENT"})
    result["L"] = decide("L", "POSITIVE_INCREMENT", {"JOINT_WORSE", "NO_MEANINGFUL_INCREMENT"})
    result["S_category_counts"] = {
        category: sum(controller_results.get(cid, {}).get("S", {}).get("category") == category
                      for cid in ("C0", *new_ids))
        for category in ("RESET_HELPS_WITHOUT_FAULT", "RESET_HURTS_WITHOUT_FAULT", "NO_EFFECT_WITHOUT_FAULT", "UNCERTAIN")
    }
    result["rules_source"] = "decision_supplement.json"
    result["frozen_rule_text"] = {key: rules[key] for key in ("insufficient", "H", "L", "S", "C0")}
    return result


def _synthetic_outcomes(a: int, b: int, n: int = 1000) -> tuple[list[int], list[int]]:
    if a + b > n:
        raise ValueError("synthetic discordances exceed n")
    return [1] * a + [0] * b + [1] * (n - a - b), [0] * a + [1] * b + [1] * (n - a - b)


def self_test(results_root: Path) -> dict:
    """Validate math and known development files; never produce inference from them."""
    expected_hl = {"JOINT_WORSE", "POSITIVE_INCREMENT", "NO_MEANINGFUL_INCREMENT", "UNCERTAIN"}
    hl_probes = {}
    for label, pair in {
        "JOINT_WORSE": (1, 29), "POSITIVE_INCREMENT": (150, 20),
        "NO_MEANINGFUL_INCREMENT": (0, 0), "UNCERTAIN": (100, 100),
    }.items():
        observed = paired_contrast(*_synthetic_outcomes(*pair))
        observed["category"] = classify_hl(observed)
        hl_probes[label] = observed
        if observed["category"] != label:
            raise AssertionError(f"H/L synthetic {label}: got {observed['category']}")

    expected_s = {"RESET_HELPS_WITHOUT_FAULT", "RESET_HURTS_WITHOUT_FAULT", "NO_EFFECT_WITHOUT_FAULT", "UNCERTAIN"}
    s_probes = {}
    for label, pair in {
        "RESET_HELPS_WITHOUT_FAULT": (20, 0), "RESET_HURTS_WITHOUT_FAULT": (0, 20),
        "NO_EFFECT_WITHOUT_FAULT": (0, 0), "UNCERTAIN": (100, 100),
    }.items():
        observed = paired_contrast(*_synthetic_outcomes(*pair))
        observed["category"] = classify_s(observed)
        s_probes[label] = observed
        if observed["category"] != label:
            raise AssertionError(f"S synthetic {label}: got {observed['category']}")

    frozen, supplement = load_json(FROZEN_PATH), load_json(SUPPLEMENT_PATH)
    anchors = {
        "CPupper_0": cp_upper(0, 1000),
        "CPlower_29": cp_lower(29, 1000),
        "CPupper_29": cp_upper(29, 1000),
    }
    expected_anchors = {
        "CPupper_0": 0.006234314325450154,
        "CPlower_29": 0.015951072880465225,
        "CPupper_29": 0.04782795477035946,
    }
    if not math.isclose(TAIL_ALPHA, 0.05 / 26, rel_tol=0, abs_tol=0):
        raise AssertionError("familywise tail denominator differs from frozen 26-bound family")
    if supplement["statistics"]["tail_alpha_per_bound"] != TAIL_ALPHA:
        raise AssertionError("supplement tail alpha differs")
    for key, value in expected_anchors.items():
        if not math.isclose(anchors[key], value, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"CP anchor {key}: got {anchors[key]}, expected {value}")

    # Formal data do not exist during this freeze. These directories are development
    # fixtures only and must never feed the cross-controller inference function.
    frozen, supplement = load_json(FROZEN_PATH), load_json(SUPPLEMENT_PATH)
    # Release adaptation: honour an explicit --results-root in self-test mode
    # so the check can run against a read-only source tree or restored archive.
    route_results = (
        Path(results_root)
        if results_root and Path(results_root).is_dir()
        else ROOT / frozen["route"]["slug_results"]
    )
    dev_dir = route_results / "C0" / "V4_DEV_REGRESSION_2026_11_12"
    dev_scan = load_json(dev_dir / "BLIND_OPPORTUNITY_SCAN.json")
    dev_roster = [f"{row['pre_event_record']['seed']}:{row['pre_event_record']['step']}"
                  for row in dev_scan if row.get("opportunity_found") is True][:DEV_OPPORTUNITIES]
    dev_arms = {opportunity_id: (ARM_ORDER if index < 4 else FAULT_ARMS)
                for index, opportunity_id in enumerate(dev_roster)}
    c0_dev = recalc_raw_directory(
        dev_dir, controller_id="C0", expected_arms_by_group=dev_arms,
        n_expected=DEV_OPPORTUNITIES, expected_scan_start=DEV_SEED_START,
        seed_range=(DEV_SEED_START, DEV_SEED_STOP), formal=False,
    )
    if not (c0_dev["technical_gate"] and c0_dev["roster_gate"] and c0_dev["success_receipt_vs_final_trace_gate"]):
        raise AssertionError(f"C0 development raw self-test failed: {c0_dev}")
    smoke_results = {}
    for cid in ("C1", "C2", "C3", "C4"):
        base = f"V4_SMOKE_{cid}_2026_11_12"
        smoke_dirs = sorted((route_results / cid).glob(base + "*"), key=lambda path: path.name)
        if not smoke_dirs:
            smoke_results[cid] = {"status": "NOT_RUN"}
            continue
        directory = smoke_dirs[-1]
        scan_path = directory / "BLIND_OPPORTUNITY_SCAN.json"
        scan = load_json(scan_path) if scan_path.is_file() else []
        opp_count = len(list((directory / "opportunities").glob("*.json")))
        smoke_results[cid] = recalc_raw_directory(
            directory, controller_id=cid, expected_arms_by_group=ARM_ORDER,
            n_expected=opp_count, expected_scan_start=DEV_SEED_START,
            seed_range=(DEV_SEED_START, DEV_SEED_STOP), formal=False,
        )
        smoke_results[cid]["status"] = "DEVELOPMENT_ONLY"
        smoke_results[cid]["scan_rows"] = len(scan)
        smoke_results[cid]["roster_source_available"] = bool(scan)
        if not (smoke_results[cid]["technical_gate"]
                and smoke_results[cid]["success_receipt_vs_final_trace_gate"]):
            raise AssertionError(f"{cid} smoke development raw self-test failed")

    # Exercise supplement cross-controller rules on synthetic classifications only.
    synthetic_results = {}
    for cid in ("C1", "C2", "C3", "C4"):
        synthetic_results[cid] = {
            "formal_raw_valid_for_contrasts": True,
            "H": {"category": "JOINT_WORSE"},
            "L": {"category": "POSITIVE_INCREMENT"},
            "S": {"category": "NO_EFFECT_WITHOUT_FAULT"},
        }
    synthetic_cross = aggregate_cross_controller(
        synthetic_results, training_attempts={cid: 1 for cid in synthetic_results},
        smoke_validated={cid: True for cid in synthetic_results}, supplement=supplement,
    )
    if synthetic_cross["H"] != "REPLICATED" or synthetic_cross["L"] != "REPLICATED":
        raise AssertionError("synthetic 4/4 replication rule self-test failed")
    insufficient = aggregate_cross_controller(
        synthetic_results, training_attempts={"C1": 1, "C2": 1, "C3": 1},
        smoke_validated={"C1": True, "C2": True, "C3": False}, supplement=supplement,
    )
    if insufficient["status"] != "INSUFFICIENT_VALID_CONTROLLERS":
        raise AssertionError("synthetic insufficient-controller rule self-test failed")
    branch_cases = {
        "REPLICATED": {"C1": "JOINT_WORSE", "C2": "JOINT_WORSE", "C3": "JOINT_WORSE", "C4": "UNCERTAIN"},
        "NOT_REPLICATED": {"C1": "POSITIVE_INCREMENT", "C2": "NO_MEANINGFUL_INCREMENT", "C3": "UNCERTAIN", "C4": "UNCERTAIN"},
        "INCONCLUSIVE": {"C1": "JOINT_WORSE", "C2": "POSITIVE_INCREMENT", "C3": "UNCERTAIN", "C4": "UNCERTAIN"},
    }
    branch_checks = {}
    for expected_status, h_categories in branch_cases.items():
        probes = {cid: dict(value) for cid, value in synthetic_results.items()}
        for cid, category in h_categories.items():
            probes[cid] = {**probes[cid], "H": {"category": category}}
        observed = aggregate_cross_controller(
            probes, training_attempts={cid: 1 for cid in probes},
            smoke_validated={cid: True for cid in probes}, supplement=supplement,
        )
        branch_checks[expected_status] = observed["H"]
        if observed["H"] != expected_status:
            raise AssertionError(f"synthetic H {expected_status} branch got {observed['H']}")
    l_probe = {cid: dict(value) for cid, value in synthetic_results.items()}
    for cid, category in {"C1": "JOINT_WORSE", "C2": "NO_MEANINGFUL_INCREMENT", "C3": "UNCERTAIN", "C4": "UNCERTAIN"}.items():
        l_probe[cid] = {**l_probe[cid], "L": {"category": category}}
    l_not_replicated = aggregate_cross_controller(
        l_probe, training_attempts={cid: 1 for cid in l_probe},
        smoke_validated={cid: True for cid in l_probe}, supplement=supplement,
    )["L"]
    if l_not_replicated != "NOT_REPLICATED":
        raise AssertionError(f"synthetic L NOT_REPLICATED branch got {l_not_replicated}")

    return {
        "status": "PASS",
        "evidence_type": "DEVELOPMENT_ONLY",
        "tail_alpha": TAIL_ALPHA,
        "anchors": anchors,
        "hl_class_probes": hl_probes,
        "s_class_probes": s_probes,
        "synthetic_cross_controller": synthetic_cross,
        "synthetic_insufficient": insufficient,
        "synthetic_H_branches": branch_checks,
        "synthetic_L_not_replicated": l_not_replicated,
        "c0_dev_validation": c0_dev,
        "smoke_development_validation": smoke_results,
        "development_data_used_for_inference": False,
        "expected_hl_classes": sorted(expected_hl),
        "expected_s_classes": sorted(expected_s),
    }


def _formal_run_dir(results_root: Path, cid: str) -> Path:
    return results_root / cid / f"V4_FORMAL_{cid}_2026_11_12"


def run_formal_recalculation(results_root: Path) -> dict:
    frozen, supplement = load_json(FROZEN_PATH), load_json(SUPPLEMENT_PATH)
    result: dict[str, Any] = {
        "evidence_type": "FORMAL_RAW_RECALCULATION",
        "code_independence": "Does not import V4 runner, recalc, stats, or state_core modules.",
        "controllers": {},
    }
    for cid in ("C0", "C1", "C2", "C3", "C4"):
        directory = _formal_run_dir(results_root, cid)
        if not directory.is_dir():
            result["controllers"][cid] = {"status": "NOT_RUN", "valid_for_replication": False,
                                          "reason": "formal raw directory is absent"}
            continue
        expected_block = supplement["seed_blocks"][cid]
        arms = NO_FAULT_ARMS if cid == "C0" else ARM_ORDER
        n = 1000
        scan_start, scan_stop = expected_block
        controller_result = recalc_raw_directory(
            directory, controller_id=cid, expected_arms_by_group=arms, n_expected=n,
            expected_scan_start=scan_start, seed_range=tuple(expected_block), formal=True,
        )
        if cid == "C0":
            # C0 formal roster is N/Nz only; it cannot produce H or L.
            controller_result["reference_health_gate"] = None
            controller_result["fault_damage_gate"] = None
        controller_result["status"] = "FORMAL_RAW_VALID" if controller_result["formal_raw_valid_for_contrasts"] else "FORMAL_RAW_INVALID"
        controller_result["valid_for_replication"] = False if cid == "C0" else controller_result["formal_raw_valid_for_contrasts"]
        result["controllers"][cid] = controller_result

    # Formal output can be independently recalculated without granting replication
    # eligibility: each new controller must also have exactly one training attempt
    # and a separately revalidated smoke directory. Those artifacts are outside the
    # raw-formal input set and are supplied to aggregate_cross_controller explicitly.
    result["cross_controller"] = {
        "status": "NOT_EVALUATED_UPSTREAM_GATES_REQUIRED",
        "reason": "Supply independent training_attempts==1 and smoke_validated results to aggregate_cross_controller; no development outcome is pooled here.",
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--formal", action="store_true", help="recalculate canonical formal raw directories if present")
    parser.add_argument("--self-test", action="store_true", help="run synthetic and development-only checks")
    args = parser.parse_args(argv)
    try:
        if args.formal:
            result = run_formal_recalculation(args.results_root)
        else:
            result = self_test(args.results_root)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if result.get("status") == "PASS" or args.formal else 0
    except Exception as exc:
        print(json.dumps({"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}"},
                         indent=2, ensure_ascii=False, allow_nan=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
