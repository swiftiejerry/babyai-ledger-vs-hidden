"""Aggregate V4 controller records without treating missing evidence as zero."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import recalc, runner, stats
from .state_core import (
    DOCS_DIR,
    FROZEN_PATH,
    LOCK_PATH,
    PROJECT_ROOT,
    LockError,
    load_execution_lock,
    load_frozen_contract,
    load_frozen_supplement,
    load_strict_json,
    lock_frozen_mismatches,
    lock_parameters,
)

V3_SUMMARY_PATH = PROJECT_ROOT / "results" / "ablation_recalculation.json"


def _read_training(project_root: Path, controller: str, record: dict) -> dict:
    if controller == "C0":
        return {"status": "NOT_APPLICABLE_EXISTING_CONTROLLER", "attempts": 0}

    seed = record["train_seed"]
    directory = project_root / "results" / "babyai_v4_state_component_replication_2026_11_12" / "controllers" / f"seed_{seed}"
    ledger = directory / "TRAINING_BUDGET_LEDGER.jsonl"
    if not directory.exists():
        return {"status": "NOT_RUN", "attempts": 0}
    if not ledger.is_file():
        return {"status": "INCOMPLETE", "attempts": 0, "reason": "training ledger is missing"}
    try:
        events = []
        for line_number, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = load_strict_json_line(line)
            if type(row) is not dict:
                raise ValueError(f"line {line_number} is not an object")
            events.append(row)
    except (OSError, UnicodeError, ValueError) as exc:
        return {"status": "BLOCKED_TRAINING_LEDGER_INVALID", "attempts": 0, "reason": str(exc)}

    starts = [row for row in events if row.get("event") == "training_start"]
    completes = [row for row in events if row.get("event") == "training_complete"]
    attempts = len(starts)
    if attempts > 1 or len(completes) > 1:
        return {"status": "INVALID_TRAINING_ATTEMPT_COUNT", "attempts": attempts}
    if attempts == 0:
        return {"status": "NOT_RUN" if not events else "INCOMPLETE", "attempts": 0}
    if len(completes) != 1:
        return {"status": "INCOMPLETE", "attempts": attempts, "reason": "training did not record one completion"}

    required_files = ("controller.pt", "summary.json", "expert_history.json", "anchored_history.json")
    missing = [name for name in required_files if not (directory / name).is_file()]
    if missing:
        return {"status": "INCOMPLETE", "attempts": attempts, "reason": "missing " + ", ".join(missing)}
    try:
        summary = load_strict_json(directory / "summary.json")
    except (OSError, ValueError) as exc:
        return {"status": "BLOCKED_TRAINING_SUMMARY_INVALID", "attempts": attempts, "reason": str(exc)}
    config = summary.get("config") if type(summary) is dict else None
    if type(summary) is not dict or type(config) is not dict or config.get("train_seed") != seed:
        return {"status": "BLOCKED_TRAINING_IDENTITY_MISMATCH", "attempts": attempts}
    if starts[0].get("train_seed") != seed or starts[0].get("controller_id") != controller:
        return {"status": "BLOCKED_TRAINING_IDENTITY_MISMATCH", "attempts": attempts}

    expected_identifier = record.get("controller_id")
    identifier_paths = []
    identifier_values = []

    def collect_identifiers(value, path="$", *, nested=False):
        if type(value) is dict:
            for key, item in value.items():
                child_path = f"{path}.{key}"
                if type(item) is str and item.startswith("v5_semantic_bound_train_seed_"):
                    identifier_paths.append(child_path)
                    identifier_values.append(item)
                if type(item) in (dict, list):
                    collect_identifiers(item, child_path, nested=True)
        elif type(value) is list:
            for index, item in enumerate(value):
                if type(item) in (dict, list):
                    collect_identifiers(item, f"{path}[{index}]", nested=True)

    # The V4 training summary mirrors the checkpoint metadata. Do not load the
    # binary checkpoint merely to manufacture an identity field that is absent.
    collect_identifiers(summary)
    long_identifier_values = identifier_values
    if long_identifier_values and any(value != expected_identifier for value in long_identifier_values):
        return {
            "status": "BLOCKED_TRAINING_IDENTITY_MISMATCH",
            "attempts": attempts,
            "identity_basis": {
                "controller_slot": controller,
                "ledger_controller_id": controller,
                "summary_identifier_paths": identifier_paths,
                "long_identifier_status": "MISMATCH",
            },
        }
    identity_basis = {
        "controller_slot": controller,
        "ledger_controller_id": controller,
        "ledger_train_seed": seed,
        "summary_config_train_seed": config.get("train_seed"),
        "summary_identifier_paths": identifier_paths,
        "long_identifier_status": "CHECKED" if long_identifier_values else "NOT_PRESENT",
        "long_identifier_values": long_identifier_values,
        "long_identifier_expected": expected_identifier,
        "checkpoint_metadata_basis": "summary mirrors build_checkpoint_metadata fields; V4 metadata builder does not emit a controller_id, and the binary checkpoint was not loaded",
        "basis_note": (
            "summary.json mirrors checkpoint metadata and contains the long identifier; it matched"
            if long_identifier_values
            else "summary.json/checkpoint-metadata mirror contains no long controller identifier; it was not checked"
        ),
    }
    return {"status": "PASS", "attempts": attempts, "train_seed": seed, "identity_basis": identity_basis}


def load_strict_json_line(line: str):
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(line, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_constant)


def _read_smoke(results_root: Path, lock: dict, controller: str) -> dict:
    selected = runner.latest_smoke_attempt_directory(lock, results_root, controller)
    if selected is None:
        return {"status": "NOT_RUN", "attempt": None}
    attempt, directory = selected
    try:
        runner.require_kept_attempts(results_root, lock, "smoke", controller, attempt)
    except runner.RunnerStop as exc:
        return {"status": "BLOCKED_SMOKE_INVALID", "attempt": attempt, "reason": str(exc)}
    valid, reason = runner.validate_smoke_attempt(lock, results_root, controller, attempt, directory)
    if not valid:
        return {"status": "BLOCKED_SMOKE_INVALID", "attempt": attempt, "reason": reason}
    return {"status": "DEV_REGRESSION_PASS", "attempt": attempt}


def _read_c0_development_gate(project_root: Path, results_root: Path, lock: dict) -> dict:
    directory = results_root / "C0" / runner.attempt_run_id(lock, "dev", "C0")
    if not directory.exists():
        return {"status": "NOT_RUN"}
    valid, reason = runner.validate_dev_regression(lock, results_root, directory)
    return {"status": "DEV_REGRESSION_PASS" if valid else "BLOCKED_DEV_REGRESSION_INVALID",
            **({} if valid else {"reason": reason})}


def _formal_status(
    project_root: Path,
    results_root: Path,
    lock: dict,
    controller: str,
    *,
    lock_path: Path,
    frozen_path: Path,
    supplement_path: Path,
    seed_ledger_path: Path,
    seed_ledger_addendum_path: Path,
) -> tuple[str, dict | None, str | None]:
    record = lock["controllers"][controller]
    run_id = lock["modes"]["formal"]["run_id_template"].format(controller_id=controller)
    directory = results_root / controller / run_id
    if not directory.exists():
        return "NOT_RUN", None, None
    final_path = directory / "FINAL_RECEIPT.json"
    if not final_path.is_file():
        return "INCOMPLETE", None, "formal run has no FINAL_RECEIPT.json"
    try:
        final = load_strict_json(final_path)
    except (OSError, ValueError) as exc:
        return "INCOMPLETE", None, f"formal receipt is unreadable: {exc}"
    if type(final) is not dict or final.get("run_id") != run_id:
        return "INCOMPLETE", None, "formal receipt identity differs from its directory"
    if final.get("status") == lock["formal_execution"]["shortage_status"]:
        return final["status"], None, None
    if final.get("status") != "FORMAL_RAW_COMPLETE":
        return "INCOMPLETE", None, f"formal receipt status is {final.get('status')!r}"

    expected = record["formal_opportunities"]
    arms = record["formal_arms"]
    opportunity_files = list((directory / "opportunities").glob("*.json"))
    expected_episodes = expected * len(arms)
    if (
        final.get("paired_opportunities") != expected
        or final.get("episodes") != expected_episodes
        or len(opportunity_files) != expected
        or not (directory / "BLIND_OPPORTUNITY_SCAN.json").is_file()
    ):
        return "INCOMPLETE", None, "formal raw file counts do not match the execution lock"

    summary_path = directory / "RECALCULATED_SUMMARY.json"
    if not summary_path.is_file():
        return "INCOMPLETE", None, "RECALCULATED_SUMMARY.json is missing"
    try:
        summary = load_strict_json(summary_path)
    except (OSError, ValueError) as exc:
        return "INCOMPLETE", None, f"recalculated summary is unreadable: {exc}"
    if type(summary) is not dict or summary.get("run_id") != run_id:
        return "INCOMPLETE", None, "recalculated summary is incomplete or bound to a different run"
    try:
        fresh = recalc.recalculate_directory(
            directory,
            lock_path=lock_path,
            frozen_path=frozen_path,
            supplement_path=supplement_path,
            seed_ledger_path=seed_ledger_path,
            seed_ledger_addendum_path=seed_ledger_addendum_path,
            controller_id=controller,
            write=False,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return "BLOCKED_RECALCULATION", None, str(exc)
    if fresh.get("technical_status") != "COMPLETE":
        return "BLOCKED_RECALCULATION", None, fresh.get("reason", fresh.get("technical_status"))
    for field in ("technical_status", "pairs_recalculated", "n", "status", "categories", "contrasts", "gates"):
        if summary.get(field) != fresh.get(field):
            return "BLOCKED_RECALCULATED_SUMMARY_MISMATCH", None, f"saved recalculation differs from raw receipts at {field}"
    status = fresh.get("status")
    if type(status) is not str or not status:
        return "INCOMPLETE", None, "recalculated summary has no status"
    if status == "STOP_TECHNICAL" and type(summary.get("technical_status")) is str:
        return status, fresh, None
    if (
        fresh.get("technical_status") != "COMPLETE"
        or fresh.get("pairs_recalculated") != expected
        or fresh.get("n") != expected
        or type(fresh.get("gates")) is not dict
    ):
        return "INCOMPLETE", None, "recalculated summary is incomplete or bound to a different run"
    return status, fresh, None


def _contrast_view(summary: dict | None, key: str) -> dict:
    if summary is None:
        return {"category": "NOT_COMPUTED"}
    category = (summary.get("categories") or {}).get(key)
    contrast = (summary.get("contrasts") or {}).get(key)
    if contrast is None:
        return {"category": "NOT_COMPUTED"}
    return {
        "category": category if category is not None else "NOT_COMPUTED",
        "estimate": contrast.get("estimate"),
        "interval": contrast.get("interval"),
        "a": contrast.get("a"),
        "b": contrast.get("b"),
        "n": contrast.get("n"),
    }


def _v3_hl(v3_record: dict | None) -> dict:
    if type(v3_record) is not dict or type(v3_record.get("summary")) is not dict:
        return {"status": "UNKNOWN_V3_SUMMARY_MISSING", "H": {"category": "UNKNOWN"}, "L": {"category": "UNKNOWN"}}
    summary = v3_record["summary"]
    return {
        "status": summary.get("status", "UNKNOWN"),
        "source": v3_record.get("run_id"),
        "branch": summary.get("branch"),
        "H": _contrast_view(summary, "H"),
        "L": _contrast_view(summary, "L"),
    }


def build_aggregate(*, project_root: Path = PROJECT_ROOT, lock=None, v3_record=None) -> dict:
    """Build a report from files on disk; absent runs remain NOT_RUN, never zero."""
    project_root = Path(project_root)
    lock = load_execution_lock(project_root / LOCK_PATH.relative_to(PROJECT_ROOT)) if lock is None else lock
    frozen = load_frozen_contract(project_root / FROZEN_PATH.relative_to(PROJECT_ROOT))
    supplement = load_frozen_supplement(project_root / DOCS_DIR.relative_to(PROJECT_ROOT) / "decision_supplement.json")
    mismatches = lock_frozen_mismatches(lock, frozen, supplement=supplement)
    if mismatches:
        raise LockError("execution lock differs from frozen contract: " + "; ".join(mismatches))

    if v3_record is None:
        try:
            v3_record = load_strict_json(project_root / V3_SUMMARY_PATH.relative_to(PROJECT_ROOT))
        except (OSError, ValueError):
            v3_record = None
    results_root = project_root / lock["results_root"]
    docs = project_root / DOCS_DIR.relative_to(PROJECT_ROOT)
    lock_path = docs / "execution_lock.json"
    frozen_path = project_root / FROZEN_PATH.relative_to(PROJECT_ROOT)
    supplement_path = docs / "decision_supplement.json"
    seed_ledger_path = docs / "seed_ledger.json"
    seed_ledger_addendum_path = docs / "seed_ledger_addendum.json"
    formal_summaries = {}
    controllers = {}
    for controller, record in lock["controllers"].items():
        training = _read_training(project_root, controller, record)
        if controller == "C0":
            smoke = {"status": "NOT_APPLICABLE_C0"}
            development = _read_c0_development_gate(project_root, results_root, lock)
        else:
            smoke = _read_smoke(results_root, lock, controller)
            development = None
        formal_status, formal_summary, formal_reason = _formal_status(
            project_root,
            results_root,
            lock,
            controller,
            lock_path=lock_path,
            frozen_path=frozen_path,
            supplement_path=supplement_path,
            seed_ledger_path=seed_ledger_path,
            seed_ledger_addendum_path=seed_ledger_addendum_path,
        )
        formal_summaries[controller] = {
            **(formal_summary or {}),
            "categories": (formal_summary or {}).get("categories") or {},
            "training_attempts": training["attempts"],
            "training_status": training["status"],
            "smoke_status": smoke["status"],
        }

        h_source = _contrast_view(formal_summary, "H")
        l_source = _contrast_view(formal_summary, "L")
        if controller == "C0":
            v3_hl = _v3_hl(v3_record)
            h_source = {**v3_hl["H"], "source": v3_hl["source"], "source_scope": "V3 historical result; not a C0 V4 contrast"}
            l_source = {**v3_hl["L"], "source": v3_hl["source"], "source_scope": "V3 historical result; not a C0 V4 contrast"}
        controllers[controller] = {
            "status": formal_status,
            "training": training,
            "smoke": smoke,
            "development_gate": development,
            "gates": None if formal_summary is None else formal_summary.get("gates"),
            "H": h_source,
            "L": l_source,
            "S": _contrast_view(formal_summary, "S"),
            "formal_reason": formal_reason,
            "run_id": lock["modes"]["formal"]["run_id_template"].format(controller_id=controller),
        }

    parameters = lock_parameters(lock, controller_id="C1", mode="formal")
    cross = stats.cross_controller_summary(formal_summaries, parameters)
    return {
        "schema": "babyai_v4_cross_controller_aggregate_v1",
        "status": "AGGREGATED_AVAILABLE_DISK_EVIDENCE",
        "controllers": controllers,
        "cross_controller": cross,
        "V3_H_L": _v3_hl(v3_record),
        "paper_drafting_authorized": False,
        "paper_qualification": "NOT_READY",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional new JSON output path; existing files are never overwritten")
    args = parser.parse_args(argv)
    result = build_aggregate()
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
