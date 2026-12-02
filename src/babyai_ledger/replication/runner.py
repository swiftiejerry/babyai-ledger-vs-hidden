"""Frozen V4 runner for the BabyAI seven-arm replication.

Importing this module is inert: it does not import torch, Gymnasium or MiniGrid,
load a checkpoint, create an environment, or write an output.  Runtime work is
reachable only through the explicit CLI after every static preflight check has
passed.

Usage (from the repository root, with the frozen interpreter):

    python -B -m babyai_ledger.ablation.runner dev [--attempt N]
    python -B -m babyai_ledger.ablation.runner formal [--resume]
    ... --preflight-only     static checks only; no model, no environment, no output
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .state_core import (
    ARM_CODES,
    DOCS_DIR,
    FROZEN_PATH,
    LOCK_PATH,
    PROJECT_ROOT,
    LockError,
    arm_mask,
    exact_json_equal,
    ledger_to_pair,
    load_execution_lock,
    load_frozen_contract,
    load_frozen_supplement,
    load_strict_json,
    lock_frozen_mismatches,
    lock_parameters,
    resolve_formal_seed_pool,
)


TOOL_DIR = Path(__file__).resolve().parent
IMPLEMENTATION_REVISION = "V4_IMPL_2026_11_12_03"
EPISODE_SCHEMA = "babyai_v4_state_component_replication_episode_v4"
LEGACY_HELPERS = (
    "make_three_stage_env",
    "parse_three_subgoals",
    "_model_call",
    "_opportunity",
    "opportunity_window_open",
    "_monitor_decision",
    "visible_valid_toggle",
    "_copy_hidden",
    "_zeros_like",
    "_mission_tensors",
)


class RunnerStop(RuntimeError):
    """A frozen stop.  It is never a scientific outcome."""

    def __init__(self, message: str, status: str = "STOP_TECHNICAL"):
        super().__init__(message)
        self.status = status


class _LedgerNonStandardConstant(ValueError):
    """A JSON constant accepted by Python but forbidden by the ledger contract."""


def _new_environment(runtime, seed):
    factory = runtime.get("environment_factory")
    if factory is not None:
        return factory(runtime, seed)
    return _new_episode(runtime, seed)


# --------------------------------------------------------------------------
# small file helpers
# --------------------------------------------------------------------------

def _write_json(path: Path, value: Any, *, compact: bool = False) -> None:
    """Write to a temporary name, then rename: a file is complete or absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        if compact:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_new_json(path: Path, value: Any, *, compact: bool = False) -> None:
    if path.exists():
        raise RunnerStop(f"refusing to overwrite an existing file: {path}")
    _write_json(path, value, compact=compact)


def _append_budget_row(path: Path, **row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _directory_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(item.stat().st_size for item in directory.rglob("*") if item.is_file())


def verdict_is(path: Path, prefix: str, expected_line: str) -> bool:
    """True only if exactly one line starts with `prefix` and that line is `expected_line`.

    This is a line parse, never a substring test.  A report that merely quotes the
    passing line inside a sentence, a blockquote or backticks does not pass; a
    report with two verdict lines does not pass; an indented copy counts as a
    second verdict line and therefore blocks.
    """
    if not path.is_file():
        return False
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    found = [line.rstrip() for line in lines if line.strip().startswith(prefix)]
    return len(found) == 1 and found[0] == expected_line


def round_files(directory: Path, stem: str):
    """Map round number -> report path for `<stem>_ZH.md` and `<stem>_ROUND<n>_ZH.md`.

    The unnumbered file is round 1.  Any other file name under the same stem, or
    two files claiming the same round, makes the answer ambiguous: return None.
    """
    name = re.compile(re.escape(stem) + r"(?:_ROUND(\d+))?_ZH\.md")
    rounds = {}
    for path in directory.glob(stem + "*_ZH.md"):
        match = name.fullmatch(path.name)
        if match is None:
            return None
        number = int(match.group(1)) if match.group(1) is not None else 1
        if number < 1 or number in rounds:
            return None
        rounds[number] = path
    return rounds


def latest_round_verdict_is(directory: Path, stem: str, prefix: str, expected_line: str) -> bool:
    """Only the highest round counts; ROUND2 overrides the unnumbered first round."""
    rounds = round_files(directory, stem)
    if not rounds:
        return False
    return verdict_is(rounds[max(rounds)], prefix, expected_line)


def admission_stem(pattern: str) -> str:
    suffix = "*_ZH.md"
    if type(pattern) is not str or not pattern.endswith(suffix) or "*" in pattern[: -len(suffix)]:
        raise RunnerStop("admission review pattern in the execution lock is malformed")
    return pattern[: -len(suffix)]


def _ledger_records(path: Path, *, repair_truncated_tail: bool = False):
    """Read a JSONL ledger, tolerating only a truncated non-newline final row."""
    if not path.is_file():
        return []
    content = path.read_bytes()
    chunks = content.splitlines(keepends=True)
    rows = []
    offset = 0
    valid_end = len(content)
    for index, chunk in enumerate(chunks):
        line = chunk.rstrip(b"\r\n")
        if not line.strip():
            offset += len(chunk)
            continue
        try:
            row = json.loads(line.decode("utf-8"), parse_constant=_reject_ledger_constant)
        except _LedgerNonStandardConstant as exc:
            raise RunnerStop(f"invalid ledger line in {path}: {exc}", "STOP_LEDGER_CORRUPT") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            is_unterminated_final_line = index == len(chunks) - 1 and not chunk.endswith((b"\n", b"\r"))
            if is_unterminated_final_line:
                valid_end = offset
                continue
            raise RunnerStop(f"invalid ledger line in {path}: {exc}", "STOP_LEDGER_CORRUPT") from exc
        if type(row) is not dict:
            raise RunnerStop(f"ledger row is not an object in {path}", "STOP_LEDGER_CORRUPT")
        if row.get("event") != "truncated_tail_preserved":
            elapsed = row.get("run_elapsed_seconds")
            transitions = row.get("cumulative_transitions")
            if (
                type(elapsed) not in (int, float)
                or isinstance(elapsed, bool)
                or (type(elapsed) is float and not math.isfinite(elapsed))
                or elapsed < 0
            ):
                raise RunnerStop(f"invalid run_elapsed_seconds in {path}", "STOP_LEDGER_CORRUPT")
            if type(transitions) is not int or isinstance(transitions, bool) or transitions < 0:
                raise RunnerStop(f"invalid cumulative_transitions in {path}", "STOP_LEDGER_CORRUPT")
        rows.append(row)
        offset += len(chunk)
    if repair_truncated_tail and valid_end < len(content):
        discarded = content[valid_end:]
        suffix = 1
        while True:
            sidecar = path.with_name(f"BUDGET_LEDGER_TRUNCATED_TAIL_{suffix}.bin")
            try:
                descriptor = os.open(sidecar, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                break
            except FileExistsError:
                suffix += 1
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(discarded)
            stream.flush()
            os.fsync(stream.fileno())
        with path.open("r+b") as stream:
            stream.truncate(valid_end)
            stream.flush()
            os.fsync(stream.fileno())
        # Keep the repair marker in the ledger for the next process to read.
        marker = {
            "event": "truncated_tail_preserved",
            "sidecar": sidecar.name,
            "bytes": len(discarded),
        }
        with path.open("ab") as stream:
            stream.write((json.dumps(marker, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
    return rows


def _reject_ledger_constant(value):
    raise _LedgerNonStandardConstant(f"non-standard JSON constant: {value}")


def recorded_run_seconds(directory: Path) -> float:
    """Wall-clock seconds a run directory has recorded in its budget ledger."""
    ledger = directory / "BUDGET_LEDGER.jsonl"
    seconds = 0.0
    if ledger.is_file():
        for row in _ledger_records(ledger):
            if row.get("event") == "truncated_tail_preserved":
                continue
            try:
                seconds = max(seconds, row["run_elapsed_seconds"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RunnerStop(f"invalid run_elapsed_seconds in {ledger}", "STOP_LEDGER_CORRUPT") from exc
    return seconds


def other_run_seconds(lock: dict, results_root: Path, current: Path) -> dict:
    """Recorded seconds of every other dev/smoke attempt and of the formal run."""
    totals = {"dev": 0.0, "formal": 0.0}
    for mode in ("dev", "smoke", "formal"):
        attempts = range(1, 4) if mode in ("dev", "smoke") else (1,)
        for controller_id in lock["controllers"]:
            for attempt in attempts:
                run_id = attempt_run_id(lock, mode, controller_id, attempt)
                directory = results_root / controller_id / run_id
                if directory != current and directory.is_dir():
                    totals["dev" if mode in ("dev", "smoke") else mode] += recorded_run_seconds(directory)
    return totals


def require_development_wall_budget(lock: dict, mode: str, other_seconds: dict, own_seconds: float) -> None:
    if mode in ("dev", "smoke") and other_seconds["dev"] + own_seconds >= lock["budget"]["development_wall_clock_cap_seconds"]:
        raise RunnerStop("development wall-clock cap over attempts and smoke is already used up", "STOP_BUDGET")


def _load_opportunity_receipts(directory: Path) -> list[dict]:
    """Load the raw opportunity files, rejecting malformed or duplicated groups."""
    from .recalc import ReceiptError

    paths = sorted((directory / "opportunities").glob("*.json"))
    groups = []
    seen = set()
    for path in paths:
        record = load_strict_json(path)
        if type(record) is not dict or type(record.get("receipts")) is not list:
            raise ReceiptError("FAILED", f"malformed raw opportunity file: {path.name}")
        opportunity_id = record.get("opportunity_id")
        if type(opportunity_id) is not str or opportunity_id in seen:
            raise ReceiptError("FAILED", f"invalid or duplicate opportunity id in {path.name}")
        if path.stem != opportunity_id.replace(":", "_"):
            raise ReceiptError("FAILED", f"opportunity filename does not match its id: {path.name}")
        if not record["receipts"] or any(
            type(item) is not dict or item.get("opportunity_id") != opportunity_id
            for item in record["receipts"]
        ):
            raise ReceiptError("FAILED", f"receipt opportunity id differs from {path.name}")
        seen.add(opportunity_id)
        groups.append((opportunity_id, record["receipts"]))
    return groups


def _smoke_scanned_seeds(directory: Path, seed_start: int) -> tuple[list[int], list[str] | None]:
    """Use the scan receipt when present, otherwise the append-only scan events."""
    ledger_path = directory / "BUDGET_LEDGER.jsonl"
    if not ledger_path.is_file():
        raise ValueError("smoke budget ledger is missing")
    ledger_seeds = []
    ledger_ids = []
    with ledger_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "seed_scanned":
                ledger_seeds.append(event.get("seed"))
            elif event.get("event") == "opportunity_written":
                ledger_ids.append(event.get("opportunity_id"))
    scan_path = directory / "BLIND_OPPORTUNITY_SCAN.json"
    if scan_path.is_file():
        scan = load_strict_json(scan_path)
        if type(scan) is not list or not scan:
            raise ValueError("smoke blind opportunity scan is malformed")
        seeds = [row.get("seed") if type(row) is dict else None for row in scan]
        if any(type(row) is not dict or type(row.get("opportunity_found")) is not bool for row in scan):
            raise ValueError("smoke blind scan rows are malformed")
        found_ids = [
            f"{row['pre_event_record']['seed']}:{row['pre_event_record']['step']}"
            for row in scan if row["opportunity_found"]
        ]
        if seeds != ledger_seeds:
            raise ValueError("smoke scan seeds differ from budget ledger seed events")
        if found_ids != ledger_ids:
            raise ValueError("smoke scan opportunities differ from budget ledger opportunity events")
    else:
        seeds = ledger_seeds
        found_ids = ledger_ids
    if any(type(seed) is not int or seed != seed_start + index for index, seed in enumerate(seeds)):
        raise ValueError("smoke scanned seeds are not the frozen ascending seed prefix")
    return seeds, found_ids if found_ids is not None else ledger_ids


def _recalculate_groups(groups, *, parameters, run_id, expected_arms):
    from .recalc import ReceiptError, recalculate_pairs

    if not groups:
        raise ReceiptError("UNKNOWN", "raw opportunity files are missing")
    expected_arms = tuple(expected_arms)
    for opportunity_id, receipts in groups:
        observed = [item.get("arm") for item in receipts]
        if len(observed) != len(expected_arms) or set(observed) != set(expected_arms):
            raise ReceiptError("FAILED", f"{opportunity_id} does not have the required complete arm set")
    receipts = [item for _, group in groups for item in group]
    return recalculate_pairs(
        receipts,
        parameters=parameters,
        run_id=run_id,
        expected_opportunities=len(groups),
        required_arms=expected_arms,
    )


def _joint_reference_matches(pairs):
    return all(
        pair["episodes"]["11"][field] == pair["episodes"]["R"][field]
        for pair in pairs
        for field in ("outcome", "reward", "steps")
    )


def validate_smoke_attempt(lock: dict, results_root: Path, controller_key: str, attempt: int, directory: Path) -> tuple[bool, str]:
    """Validate smoke identity, scan receipts, raw opportunity files, and recalculated pairs."""
    from .recalc import ReceiptError
    from .state_core import lock_parameters

    try:
        controller = lock["controllers"][controller_key]
        expected_run_id = attempt_run_id(lock, "smoke", controller_key, attempt)
        if directory != results_root / controller_key / expected_run_id:
            raise ReceiptError("FAILED", "smoke attempt directory does not match its controller and attempt")
        metadata = load_strict_json(directory / "RUN_METADATA.json")
        receipt = load_strict_json(directory / "SMOKE_RECEIPT.json")
        if type(metadata) is not dict or type(receipt) is not dict:
            raise ReceiptError("FAILED", "smoke metadata and receipt must be objects")
        expected_identity = {
            "run_id": expected_run_id,
            "mode": "smoke",
            "controller_id": controller_key,
            "attempt": attempt,
        }
        if any(metadata.get(key) != value for key, value in expected_identity.items()):
            raise ReceiptError("FAILED", "smoke RUN_METADATA identity differs from its directory")
        receipt_identity = {
            "run_id": receipt.get("run_id"),
            "controller_key": receipt.get("controller_key", metadata.get("controller_id")),
            "controller_id": receipt.get("controller_id"),
            "attempt": receipt.get("attempt", metadata.get("attempt")),
        }
        if receipt_identity != {
            "run_id": expected_run_id,
            "controller_key": controller_key,
            "controller_id": controller["controller_id"],
            "attempt": attempt,
        }:
            raise ReceiptError("FAILED", "smoke receipt identity differs from its directory")
        if receipt.get("status") != "DEV_REGRESSION_PASS" or receipt.get("data_use") != "development_only" or receipt.get("outcomes_used_for_inference") is not False:
            raise ReceiptError("FAILED", "smoke receipt does not carry the frozen pass/development-only status")

        seed_start = lock["dev_regression"]["scan_seed_start"]
        scanned_seeds, scanned_opportunity_ids = _smoke_scanned_seeds(directory, seed_start)
        if receipt.get("scan_rows") != len(scanned_seeds):
            raise ReceiptError("FAILED", "smoke receipt scan_rows differs from the raw scan")
        groups = _load_opportunity_receipts(directory)
        expected_count = len(groups)
        if expected_count > 8 or (expected_count < 8 and len(scanned_seeds) != lock["dev_regression"]["scan_rows"]):
            raise ReceiptError("FAILED", "smoke did not stop at 8 opportunities or scan the full frozen range")
        group_seeds = [int(key.split(":", 1)[0]) for key, _ in groups]
        if any(seed not in scanned_seeds for seed in group_seeds):
            raise ReceiptError("FAILED", "smoke opportunity exists outside the recorded scan prefix")
        if group_seeds != sorted(set(group_seeds)):
            raise ReceiptError("FAILED", "smoke opportunities are not the first ordered opportunities")
        if scanned_opportunity_ids is not None and scanned_opportunity_ids != [key for key, _ in groups]:
            raise ReceiptError("FAILED", "smoke raw opportunities differ from recorded scan opportunities")
        if expected_count == 8 and scanned_seeds[-1] != group_seeds[-1]:
            raise ReceiptError("FAILED", "smoke did not stop at the eighth recorded opportunity")
        if len(groups) != expected_count or receipt.get("opportunities") != expected_count:
            raise ReceiptError("FAILED", "smoke opportunity count differs from frozen scan and raw files")
        episode_count = sum(len(group) for _, group in groups)
        if receipt.get("episodes") != episode_count or episode_count != expected_count * len(ARM_CODES):
            raise ReceiptError("FAILED", "smoke receipt episode count differs from complete raw seven-arm files")
        parameters = lock_parameters(lock, controller_id=controller_key, mode="smoke")
        pairs = _recalculate_groups(groups, parameters=parameters, run_id=expected_run_id, expected_arms=ARM_CODES)
        if len(pairs) != expected_count or not _joint_reference_matches(pairs):
            raise ReceiptError("FAILED", "smoke raw pairs failed recalculation or 11=R")
        return True, "accepted"
    except (ReceiptError, OSError, ValueError, TypeError, KeyError) as exc:
        return False, str(exc)


def validate_dev_regression(lock: dict, results_root: Path, directory: Path) -> tuple[bool, str]:
    """Recalculate C0 development raw files and bind its receipt to the run directory."""
    from .recalc import ReceiptError
    from .state_core import lock_parameters

    try:
        run_id = attempt_run_id(lock, "dev", "C0", 1)
        if directory != results_root / "C0" / run_id:
            raise ReceiptError("FAILED", "C0 development directory differs from the frozen run id")
        metadata = load_strict_json(directory / "RUN_METADATA.json")
        receipt = load_strict_json(directory / "DEV_REGRESSION_RECEIPT.json")
        if type(metadata) is not dict or type(receipt) is not dict:
            raise ReceiptError("FAILED", "C0 development metadata and receipt must be objects")
        if any(metadata.get(key) != value for key, value in (("run_id", run_id), ("mode", "dev"), ("controller_id", "C0"), ("attempt", 1))):
            raise ReceiptError("FAILED", "C0 RUN_METADATA identity differs from its directory")
        receipt_identity = {
            "run_id": receipt.get("run_id"),
            "controller_key": receipt.get("controller_key", metadata.get("controller_id")),
            "controller_id": receipt.get("controller_id", lock["controllers"]["C0"]["controller_id"]),
            "attempt": receipt.get("attempt", metadata.get("attempt")),
        }
        if receipt_identity != {
            "run_id": run_id,
            "controller_key": "C0",
            "controller_id": lock["controllers"]["C0"]["controller_id"],
            "attempt": 1,
        }:
            raise ReceiptError("FAILED", "C0 development receipt identity differs from its directory")
        if ("outcomes_used_for_inference" in receipt and receipt.get("outcomes_used_for_inference") is not False) or receipt.get("training_steps") != 0:
            raise ReceiptError("FAILED", "C0 development receipt is not explicitly development-only")
        if receipt.get("status") != "DEV_REGRESSION_PASS" or receipt.get("data_use") != "development_only":
            raise ReceiptError("FAILED", "C0 development receipt is not a development-only pass")

        scan = load_strict_json(directory / "BLIND_OPPORTUNITY_SCAN.json")
        dev = lock["dev_regression"]
        if type(scan) is not list or len(scan) != dev["scan_rows"]:
            raise ReceiptError("FAILED", "C0 scan differs from the frozen row count")
        seed_start = dev["scan_seed_start"]
        if any(type(row) is not dict or row.get("seed") != seed_start + index for index, row in enumerate(scan)):
            raise ReceiptError("FAILED", "C0 scan rows are not the frozen ascending seed range")
        legacy_scan = load_strict_json(PROJECT_ROOT / dev["legacy_scan_file"])
        v3_scan = load_strict_json(PROJECT_ROOT / dev["v3_scan_file"])
        if not exact_json_equal(scan, legacy_scan) or not exact_json_equal(scan, v3_scan):
            raise ReceiptError("FAILED", "C0 raw scan differs from frozen V2/V3 development scans")
        ledger_path = directory / "BUDGET_LEDGER.jsonl"
        if not ledger_path.is_file():
            raise ReceiptError("FAILED", "C0 budget ledger is missing")
        ledger_seeds = []
        ledger_opportunities = []
        with ledger_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("event") == "seed_scanned":
                    ledger_seeds.append(event.get("seed"))
                elif event.get("event") == "opportunity_written":
                    ledger_opportunities.append(event.get("opportunity_id"))
        if ledger_seeds != [row["seed"] for row in scan]:
            raise ReceiptError("FAILED", "C0 scan rows differ from budget ledger seed events")
        found = [row for row in scan if row.get("opportunity_found") is True]
        groups = _load_opportunity_receipts(directory)
        if len(found) != dev["opportunities"] or len(groups) != dev["opportunities"]:
            raise ReceiptError("FAILED", "C0 scan and raw opportunity file counts differ from the frozen count")
        scan_report = receipt.get("scan")
        if type(scan_report) is not dict or scan_report.get("rows") != len(scan) or scan_report.get("opportunities") != len(found):
            raise ReceiptError("FAILED", "C0 receipt scan counts differ from the raw scan")
        expected_ids = [f"{row['pre_event_record']['seed']}:{row['pre_event_record']['step']}" for row in found]
        if [key for key, _ in groups] != expected_ids or ledger_opportunities != expected_ids:
            raise ReceiptError("FAILED", "C0 raw opportunity files do not match the scan")
        full_count = dev["new_arm_smoke_opportunities"]
        full_groups, fault_groups = groups[:full_count], groups[full_count:]
        parameters = lock_parameters(lock, controller_id="C0", mode="dev")
        full_pairs = (
            _recalculate_groups(full_groups, parameters=parameters, run_id=run_id, expected_arms=ARM_CODES)
            if full_groups else []
        )
        fault_arms = ("00", "10", "01", "11", "R")
        fault_pairs = _recalculate_groups(fault_groups, parameters=parameters, run_id=run_id, expected_arms=fault_arms)
        pairs = full_pairs + fault_pairs
        if len(pairs) != dev["opportunities"] or not _joint_reference_matches(pairs):
            raise ReceiptError("FAILED", "C0 raw pairs failed recalculation or 11=R")
        expected_episode_count = full_count * len(ARM_CODES) + (len(groups) - full_count) * len(fault_arms)
        observed_legacy_count = sum(arm in set(dev["legacy_arms"]) for _, group in groups for arm in (item["arm"] for item in group))
        observed_fault_count = sum(arm in set(fault_arms) for _, group in groups for arm in (item["arm"] for item in group))
        observed_new_count = sum(arm in set(dev["new_arms"]) for _, group in full_groups for arm in (item["arm"] for item in group))
        observed_n_count = sum(arm in set(dev["n_arms"]) for _, group in full_groups for arm in (item["arm"] for item in group))
        if expected_episode_count != dev["opportunities"] * len(fault_arms) + full_count * 2:
            raise ReceiptError("FAILED", "frozen C0 receipt composition is internally inconsistent")
        if (
            observed_legacy_count != dev["legacy_arm_episodes"]
            or observed_fault_count != dev["opportunities"] * len(fault_arms)
            or observed_new_count != dev["new_arm_smoke_episodes"]
            or observed_n_count != dev["n_arm_smoke_episodes"]
        ):
            raise ReceiptError("FAILED", "C0 raw episode counts differ from the frozen counts")
        if (
            receipt.get("legacy_arm_episodes") != observed_legacy_count
            or receipt.get("fault_arm_episodes") != observed_fault_count
            or receipt.get("new_arm_smoke_episodes") != observed_new_count
            or receipt.get("n_arm_smoke_episodes") != observed_n_count
        ):
            raise ReceiptError("FAILED", "C0 receipt episode counts differ from the raw opportunity files")

        old_lookup = {}
        with (PROJECT_ROOT / dev["legacy_episodes_file"]).open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    old = json.loads(line)
                    old_lookup[(old["seed"], old["arm"])] = old
        legacy_names = lock["legacy_equivalence"]
        for _, group in groups:
            for current in group:
                if current["arm"] not in dev["legacy_arms"]:
                    continue
                old = old_lookup.get((current["seed"], legacy_names[current["arm"]]))
                if old is None:
                    raise ReceiptError("FAILED", f"V2 old-arm reference is missing for {current['episode_id']}")
                mismatches, hidden_difference = compare_with_legacy(current, old)
                if mismatches or hidden_difference > dev["hidden_max_abs_difference"]:
                    raise ReceiptError("FAILED", f"C0 V2 old-arm comparison differs for {current['episode_id']}")

        v3_lookup = {}
        v3_root = PROJECT_ROOT / dev["v3_receipts_directory"]
        for path in sorted(v3_root.glob("*.json")):
            record = load_strict_json(path)
            if type(record) is not dict or type(record.get("receipts")) is not list:
                raise ReceiptError("FAILED", f"malformed V3 receipt file: {path.name}")
            for old in record["receipts"]:
                v3_lookup[(old.get("opportunity_id"), old.get("arm"))] = old
        for _, group in full_groups:
            for current in group:
                if current["arm"] not in ("00", "10", "01", "11", "R"):
                    continue
                reference = v3_lookup.get((current["opportunity_id"], current["arm"]))
                if reference is None or not v3_receipt_equivalent(current, reference):
                    raise ReceiptError("FAILED", f"C0 V3 receipt comparison differs for {current['episode_id']}")
        return True, "accepted"
    except (ReceiptError, OSError, ValueError, TypeError, KeyError) as exc:
        return False, str(exc)


def _to_json(value: Any) -> Any:
    """Convert NumPy/Torch values to finite JSON primitives without mutation."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist") and not isinstance(value, (str, bytes, list, tuple, dict)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_json(item) for key, item in value.items()}
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise RunnerStop("non-finite numeric value in a model/environment receipt")
        return value
    raise RunnerStop(f"unsupported receipt value type: {type(value).__name__}")


def _implementation_mtimes_from(directory: Path) -> dict[str, int]:
    names = ("runner.py", "state_core.py", "recalc.py", "stats.py", "train_controller.py")
    return {name: (directory / name).stat().st_mtime_ns for name in names}


def _implementation_mtimes() -> dict[str, int]:
    return _implementation_mtimes_from(TOOL_DIR)


# --------------------------------------------------------------------------
# static preflight: no torch, no environment, no output
# --------------------------------------------------------------------------

def attempt_run_id(lock: dict, mode: str, controller_id: str, attempt: int = 1) -> str:
    if type(attempt) is not int or not 1 <= attempt <= 3:
        raise RunnerStop("attempt must be an integer from 1 through 3")
    mode_lock = lock["modes"][mode]
    if mode == "dev":
        base = mode_lock["run_id"]
    else:
        base = mode_lock["run_id_template"].format(controller_id=controller_id)
    return base if attempt == 1 else f"{base}_ATTEMPT{attempt}"


def require_kept_attempts(results_root: Path, lock: dict, mode: str, controller_id: str, attempt: int) -> list[Path]:
    """Require every earlier dev/smoke attempt directory before starting this attempt."""
    if mode not in ("dev", "smoke"):
        return []
    earlier_dirs = []
    for earlier in range(1, attempt):
        earlier_dir = results_root / controller_id / attempt_run_id(lock, mode, controller_id, earlier)
        if not earlier_dir.is_dir():
            raise RunnerStop(f"attempt {attempt} requires the kept directory of attempt {earlier}")
        earlier_dirs.append(earlier_dir)
    return earlier_dirs


def latest_smoke_attempt_directory(lock: dict, results_root: Path, controller_id: str):
    """Select the highest numbered existing attempt; a failed latest attempt is never bypassed."""
    for attempt in range(3, 0, -1):
        directory = results_root / controller_id / attempt_run_id(lock, "smoke", controller_id, attempt)
        if directory.is_dir():
            return attempt, directory
    return None


def static_preflight(mode: str, *, controller_id="C0", attempt: int = 1, resume: bool = False) -> dict:
    """Everything that can be decided before a model or environment exists."""
    if mode not in ("dev", "smoke", "formal"):
        raise RunnerStop(f"unknown mode: {mode}")
    if mode == "formal" and attempt != 1:
        raise RunnerStop("--attempt is valid only for dev and smoke modes")
    if mode != "formal" and resume:
        raise RunnerStop("--resume is valid only for formal mode")
    if "BABYAI_DONE_ACTIONS" in os.environ:
        raise RunnerStop("environment variable BABYAI_DONE_ACTIONS is set; it changes the mission verifier")
    if sys.flags.no_user_site or sys.flags.isolated:
        raise RunnerStop("interpreter was started with -s/-I or PYTHONNOUSERSITE; the frozen packages live in the user site")
    for path in (FROZEN_PATH, LOCK_PATH):
        if not path.is_file():
            raise RunnerStop(f"required contract file is missing: {path}")
    try:
        frozen = load_frozen_contract()
        lock = load_execution_lock()
        supplement = load_frozen_supplement()
        parameters = lock_parameters(lock, controller_id=controller_id, mode=mode)
        candidate = load_strict_json(PROJECT_ROOT / lock["candidate_file"])
        mismatches = lock_frozen_mismatches(lock, frozen, candidate=candidate, supplement=supplement)
        if mismatches:
            raise RunnerStop("execution lock differs from merged frozen contract: " + "; ".join(mismatches))
    except (LockError, OSError, ValueError, KeyError, TypeError) as exc:
        raise RunnerStop(f"contract files are unusable: {exc}") from exc
    if (
        type(candidate) is not dict
        or candidate.get("candidate_id") != lock["candidate_id"]
        or candidate.get("label") != "GO_MINI"
    ):
        raise RunnerStop("candidate record is not the GO_MINI candidate named by the frozen supplement")
    run_id = attempt_run_id(lock, mode, controller_id, attempt)

    gate = lock["formal_prerequisites"]
    if not latest_round_verdict_is(DOCS_DIR, admission_stem(lock["modes"][mode]["admission_review_glob"]), "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"):
        raise RunnerStop(
            "latest admission review round does not carry exactly one line 'ADMISSION_VERDICT: PASS'",
            "BLOCKED_ADMISSION_REVIEW",
        )
    binding = lock["runtime_binding"]
    if binding["interpreter"] != "python" and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(binding["interpreter"])):
        raise RunnerStop(f"interpreter {sys.executable!r} is not the frozen interpreter")
    versions = {}
    for package, expected in binding["required_versions"].items():
        try:
            observed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RunnerStop(f"required package is not installed: {package}") from exc
        versions[package] = observed
        if observed != expected:
            raise RunnerStop(f"{package} version {observed!r} != frozen {expected!r}")
    package_locations = {}
    for package in ("gymnasium", "minigrid"):
        # find_spec on a top-level name locates the package without importing it.
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            raise RunnerStop(f"cannot locate installed package: {package}")
        package_locations[package] = str(list(spec.submodule_search_locations)[0])

    seed_pool = None
    if mode == "formal":
        controller = lock["controllers"][controller_id]
        checkpoint_path = PROJECT_ROOT / controller["path"]
        summary_path = checkpoint_path.with_name("summary.json")
        if not checkpoint_path.is_file() or not summary_path.is_file():
            raise RunnerStop("controller training output is missing", "BLOCKED_CONTROLLER_NOT_TRAINED")
        prereq_mode = "dev" if controller_id == "C0" else "smoke"
        if prereq_mode == "smoke":
            smoke_root = PROJECT_ROOT / lock["results_root"]
            selected = latest_smoke_attempt_directory(lock, smoke_root, controller_id)
            if selected is not None:
                selected_attempt, prerequisite_receipt = selected
                try:
                    require_kept_attempts(smoke_root, lock, "smoke", controller_id, selected_attempt)
                except RunnerStop as exc:
                    raise RunnerStop(str(exc), "BLOCKED_CONTROLLER_SMOKE") from exc
                valid, reason = validate_smoke_attempt(lock, smoke_root, controller_id, selected_attempt, prerequisite_receipt)
                if not valid:
                    raise RunnerStop(f"latest smoke attempt failed raw receipt validation: {reason}", "BLOCKED_CONTROLLER_SMOKE")
            else:
                selected_attempt, prerequisite_receipt = None, None
        else:
            dev_root = PROJECT_ROOT / lock["results_root"]
            prerequisite_receipt = dev_root / controller_id / attempt_run_id(lock, prereq_mode, controller_id)
            valid, reason = validate_dev_regression(lock, dev_root, prerequisite_receipt)
            if not valid:
                raise RunnerStop(f"C0 development regression failed raw receipt validation: {reason}", "BLOCKED_CONTROLLER_SMOKE")
        receipt_name = "DEV_REGRESSION_RECEIPT.json" if prereq_mode == "dev" else "SMOKE_RECEIPT.json"
        receipt_path = None if prerequisite_receipt is None else prerequisite_receipt / receipt_name
        if receipt_path is None or not receipt_path.is_file():
            raise RunnerStop("controller has not passed its frozen development/smoke gate", "BLOCKED_CONTROLLER_SMOKE")
        if not latest_round_verdict_is(
            DOCS_DIR, gate["independent_review_stem"], "REVIEW_VERDICT:", gate["independent_review_line"]
        ):
            raise RunnerStop("latest independent review round is not 'REVIEW_VERDICT: PASS'", "BLOCKED_INDEPENDENT_REVIEW")
        if not verdict_is(PROJECT_ROOT / gate["go_formal_file"], gate["go_formal_line"], gate["go_formal_line"]):
            raise RunnerStop("supervisor GO_FORMAL file is missing", "BLOCKED_GO_FORMAL")
        ledger_path = PROJECT_ROOT / gate["seed_ledger_file"]
        ledger_addendum_path = PROJECT_ROOT / gate["seed_ledger_addendum_file"]
        if not ledger_path.is_file() or not ledger_addendum_path.is_file():
            raise RunnerStop("seed ledger is missing", "BLOCKED_SEED_LEDGER")
        try:
            seed_pool = resolve_formal_seed_pool(
                lock,
                load_strict_json(ledger_path),
                controller_id,
                load_strict_json(ledger_addendum_path),
            )
        except (LockError, OSError, ValueError) as exc:
            raise RunnerStop(f"seed ledger is unusable: {exc}", "BLOCKED_SEED_LEDGER") from exc

    results_root = PROJECT_ROOT / lock["results_root"]
    output_dir = results_root / controller_id / run_id
    other_seconds = other_run_seconds(lock, results_root, output_dir)
    own_seconds = recorded_run_seconds(output_dir) if output_dir.is_dir() else 0.0
    own_output_bytes = _directory_bytes(output_dir)
    total_existing_output_bytes = sum(path.stat().st_size for path in results_root.rglob("*") if path.is_file()) if results_root.is_dir() else 0
    other_output_bytes = max(0, total_existing_output_bytes - own_output_bytes)
    if other_output_bytes + own_output_bytes >= lock["budget"]["output_cap_bytes_total"]:
        raise RunnerStop("route-wide output cap is already used up", "STOP_BUDGET")
    require_development_wall_budget(lock, mode, other_seconds, own_seconds)
    if sum(other_seconds.values()) + own_seconds >= lock["budget"]["total_wall_clock_cap_seconds"]:
        raise RunnerStop("total wall-clock cap over all dev attempts and the formal run is already used up", "STOP_BUDGET")
    earlier_dirs = require_kept_attempts(results_root, lock, mode, controller_id, attempt)
    if resume:
        metadata_path = output_dir / "RUN_METADATA.json"
        if not metadata_path.is_file():
            raise RunnerStop("resume needs an existing formal run directory with RUN_METADATA.json")
        metadata = load_strict_json(metadata_path)
        if metadata.get("run_id") != run_id:
            raise RunnerStop("resume run id changed")
        code_changed = (
            metadata.get("implementation_revision") != IMPLEMENTATION_REVISION
            or not exact_json_equal(metadata.get("implementation_mtimes_ns"), _implementation_mtimes())
        )
        if code_changed:
            has_files = any((output_dir / "opportunities").glob("*.json"))
            if has_files:
                # A repair after formal opportunity files exist is not rerun inside this authorization.
                raise RunnerStop(
                    "implementation changed after the formal run wrote opportunity files; "
                    "the directory is kept as aborted data and no rerun is allowed without a new authorization",
                    lock["repair_policy"]["after_formal_files_status"],
                )
            raise RunnerStop("implementation files changed since the formal run began; resume is not allowed")
        if not exact_json_equal(metadata.get("seed_block"), [seed_pool["start"], seed_pool["stop_inclusive"]]):
            raise RunnerStop("seed block changed since the formal run began")
    elif output_dir.exists():
        raise RunnerStop(f"output directory already exists; refusing overwrite: {output_dir}")
    return {
        "mode": mode,
        "controller_id": controller_id,
        "attempt": attempt,
        "resume": resume,
        "frozen": frozen,
        "lock": lock,
        "parameters": parameters,
        "run_id": run_id,
        "versions": versions,
        "package_locations": package_locations,
        "output_dir": output_dir,
        "earlier_dirs": earlier_dirs,
        "other_seconds": other_seconds,
        "other_output_bytes": other_output_bytes,
        "seed_pool": seed_pool,
    }


# --------------------------------------------------------------------------
# runtime
# --------------------------------------------------------------------------

def _load_legacy(lock):
    """Import the historical runner for its helper functions only."""
    legacy = importlib.import_module(lock["legacy_runner_module"])
    missing = [name for name in LEGACY_HELPERS if not callable(getattr(legacy, name, None))]
    if missing:
        raise RunnerStop(f"legacy runner helper(s) missing: {', '.join(missing)}")
    # Legacy execute/main/scan_seed/run_arm are deliberately never referenced.
    return legacy


def _load_controller(lock, controller_id):
    """Load one frozen controller only after static preflight."""
    controller = lock["controllers"][controller_id]
    path = PROJECT_ROOT / controller["path"]
    if not path.is_file():
        raise RunnerStop(f"frozen controller is missing: {path}")
    if controller.get("file_size_bytes") is not None and path.stat().st_size != controller["file_size_bytes"]:
        raise RunnerStop("checkpoint size differs from the frozen value")
    import torch

    device = lock["runtime_binding"]["device"]
    if device != "cuda" or not torch.cuda.is_available():
        raise RunnerStop("CUDA is unavailable; CPU fallback is forbidden")
    module_name, function_name = lock["loader"].rsplit(".", 1)
    loader = getattr(importlib.import_module(module_name), function_name)
    model, vocab, metadata = loader(path, device)
    reference_path = PROJECT_ROOT / controller["identity_reference_file"]
    reference_summary = load_strict_json(reference_path)
    reference = identity_reference_from_summary(controller_id, controller, reference_summary)
    metadata_json = _to_json(metadata)
    if not exact_json_equal(metadata_json, reference):
        raise RunnerStop("loaded checkpoint metadata differs from its frozen identity reference")
    model.eval()
    return model, vocab, metadata_json, torch


def identity_reference_from_summary(controller_id, controller, reference_summary):
    """Read C0's legacy nested metadata or V4 controllers' top-level V5 fields."""
    if controller_id == "C0":
        return reference_summary[controller["identity_reference_key"]]
    fields = controller["identity_reference_fields"]
    if type(reference_summary) is not dict or any(field not in reference_summary for field in fields):
        raise RunnerStop("new controller summary is missing locked identity fields")
    return {field: reference_summary[field] for field in fields}


class Budget:
    """Cumulative wall-clock and output caps with an append-only ledger.

    Two wall-clock caps apply and the first one reached stops the run:
    the per-mode cap (`wall_cap`, over `prior_elapsed` plus this run directory) and
    the total cap (`total_cap`, which also adds `other_mode_elapsed`).
    """

    def __init__(self, output_dir: Path, *, wall_cap, output_cap, every, mode, prior_elapsed=0.0, prior_bytes=0,
                 total_cap=None, other_mode_elapsed=0.0, started=None, process_record=None):
        self.output_dir = output_dir
        self.path = output_dir / "BUDGET_LEDGER.jsonl"
        self.wall_cap = wall_cap
        self.total_cap = total_cap
        self.other_mode_elapsed = float(other_mode_elapsed)
        self.output_cap = output_cap
        self.every = every
        self.mode = mode
        self.transitions = 0
        self.prior_bytes = prior_bytes
        elapsed_here = 0.0
        if self.path.is_file():
            for row in _ledger_records(self.path, repair_truncated_tail=True):
                if row.get("event") == "truncated_tail_preserved":
                    continue
                try:
                    self.transitions = max(self.transitions, row["cumulative_transitions"])
                    elapsed_here = max(elapsed_here, row["run_elapsed_seconds"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RunnerStop(f"invalid cumulative values in {self.path}", "STOP_LEDGER_CORRUPT") from exc
        self.run_elapsed_prior = elapsed_here
        self.other_runs_elapsed = float(prior_elapsed)
        # `started` lets the caller count controller loading inside the wall clock.
        self.started = time.monotonic() if started is None else started
        self._last = self.transitions
        self.directory_bytes = _directory_bytes(output_dir)
        self._append({"event": "process_start", **(process_record or {})})

    @property
    def run_elapsed(self) -> float:
        return self.run_elapsed_prior + (time.monotonic() - self.started)

    @property
    def elapsed(self) -> float:
        return self.other_runs_elapsed + self.run_elapsed

    @property
    def total_elapsed(self) -> float:
        return self.elapsed + self.other_mode_elapsed

    def _append(self, extra: dict) -> None:
        row = {
            "mode": self.mode,
            "cumulative_transitions": self.transitions,
            "run_elapsed_seconds": self.run_elapsed,
            "cumulative_elapsed_seconds": self.elapsed,
            "total_elapsed_seconds_all_runs": self.total_elapsed,
            "output_bytes": self.prior_bytes + self.directory_bytes,
        }
        row.update(extra)
        _append_budget_row(self.path, **row)

    def check_wall(self) -> None:
        if self.elapsed > self.wall_cap:
            raise RunnerStop("cumulative wall-clock cap reached", "STOP_BUDGET")
        if self.total_cap is not None and self.total_elapsed > self.total_cap:
            raise RunnerStop("total wall-clock cap over all dev attempts and the formal run reached", "STOP_BUDGET")

    def transition(self) -> None:
        """Count one environment transition; wall clock is checked every time."""
        self.transitions += 1
        self.check_wall()
        if self.transitions - self._last >= self.every:
            self.checkpoint({"event": "transitions"}, measure=False)

    def checkpoint(self, extra: dict, *, measure: bool = True) -> None:
        """Output volume is checked here, never on every step."""
        self.check_wall()
        if measure:
            self.directory_bytes = _directory_bytes(self.output_dir)
        self._last = self.transitions
        self._append(extra)
        if self.prior_bytes + self.directory_bytes > self.output_cap:
            raise RunnerStop("cumulative output cap reached", "STOP_BUDGET")


def _ledger_of(tracker) -> dict:
    return {"stage": int(tracker.stage), "writes": int(tracker.writes)}


def _forward_context(runtime, observation, previous_action, hidden, tracker, reset_task) -> dict:
    """Record exactly what the next forward pass is about to consume."""
    torch = runtime["torch"]
    model = runtime["model"]
    device = runtime["device"]
    tokens, mask = runtime["legacy"]._mission_tensors(runtime["vocab"], tracker.current_mission, device)
    if hidden is None:
        navigation = torch.zeros((1, int(model.binding_config.navigation_dim)), device=device)
        task = torch.zeros((1, int(model.binding_config.task_dim)), device=device)
    else:
        navigation, task = hidden
    return {
        "observation": _to_json(observation),
        "direction": int(observation["direction"]),
        "current_mission": tracker.current_mission,
        "current_color": tracker.current_color,
        "mission_tokens": _to_json(tokens),
        "mission_mask": _to_json(mask),
        "binding_enabled": True,
        "previous_action": int(previous_action),
        "reset_task": bool(reset_task),
        "navigation_hidden_before": _to_json(navigation),
        "task_hidden_before": _to_json(task),
        "hidden_argument_was_none": hidden is None,
    }


def _prefix_signature(context, ledger_before, proposal, next_hidden, logits, actual, forced, reward, terminated, truncated, post_observation):
    return {
        "pre_action_input": context,
        "forward_output": {
            "proposed_action": int(proposal),
            "logits": _to_json(logits),
            "navigation_hidden_after_forward": _to_json(next_hidden[0]),
            "task_hidden_after_forward": _to_json(next_hidden[1]),
        },
        "ledger_before": dict(ledger_before),
        "navigation_hidden_before": context["navigation_hidden_before"],
        "task_hidden_before": context["task_hidden_before"],
        "proposed_action": int(proposal),
        "actual_action": int(actual),
        "forced_toggle": bool(forced),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "post_step_observation": _to_json(post_observation),
    }


def _step_row(step, proposal, actual, reward, terminated, truncated, ledger_before, advanced) -> dict:
    return {
        "action_index": int(step),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "proposed_action": int(proposal),
        "executed_action": int(actual),
        "stage_before": int(ledger_before["stage"]),
        "writes_before": int(ledger_before["writes"]),
        "ledger_advanced": bool(advanced),
    }


def _new_episode(runtime, seed: int):
    from babyai_ledger.memory.base.subgoals import FactTracker
    from babyai_ledger.carrier.babyai_data import assert_policy_fields

    legacy = runtime["legacy"]
    env = legacy.make_three_stage_env()
    try:
        observation, _info = env.reset(seed=int(seed))
        assert_policy_fields(observation)
        mission = str(observation["mission"])
        tracker = FactTracker(legacy.parse_three_subgoals(mission), "fact")
    except BaseException:
        env.close()
        raise
    return env, observation, mission, tracker


def scan_seed(runtime, seed: int):
    """Legacy scan_seed logic plus a reason for every seed without an opportunity."""
    legacy = runtime["legacy"]
    parameters = runtime["parameters"]
    budget = runtime["budget"]
    first_step, last_step = parameters["eligibility_step_range"]
    env, observation, mission, tracker = _new_environment(runtime, seed)
    output_limit = runtime.get("scan_output_limit")
    hidden = None
    previous_action = parameters["start_previous_action"]
    reset_task = True
    try:
        for step in range(parameters["horizon_steps"]):
            proposal, next_hidden, _logits = legacy._model_call(
                runtime["model"], runtime["vocab"], observation, previous_action, hidden, tracker,
                runtime["device"], reset_task,
            )
            if legacy.opportunity_window_open(tracker.stage, tracker.writes, False):
                front = legacy._opportunity(observation, proposal, tracker)
                if front is not None:
                    if not first_step <= step <= last_step:
                        return None, "first_qualifying_step_is_horizon_step"
                    return {
                        "seed": int(seed),
                        "step": int(step),
                        "mission": mission,
                        "stage": int(tracker.stage),
                        "writes": int(tracker.writes),
                        "front_cell": front,
                        "proposed_action": int(proposal),
                        "previous_action": int(previous_action),
                    }, None
            if output_limit is not None and step >= output_limit:
                return None, "fixture_scan_limit_without_opportunity"
            valid = legacy.visible_valid_toggle(observation, proposal, tracker.current_color)
            stage_before = int(tracker.stage)
            advanced = tracker.observe_action(observation, proposal)
            observation, _reward, terminated, truncated, _info = env.step(int(proposal))
            budget.transition()
            hidden = next_hidden
            if advanced:
                hidden = (hidden[0], legacy._zeros_like(hidden[1]))
            reset_task = False
            previous_action = int(proposal)
            if terminated:
                return None, "episode_terminated_without_eligible_step"
            if truncated:
                return None, "episode_truncated_without_eligible_step"
            if valid and stage_before == 0 and tracker.stage != 1:
                raise RunnerStop("stage-1 prefix commit did not produce stage=1")
        raise RunnerStop(f"seed {seed} produced no end flag within the frozen horizon")
    finally:
        env.close()


def run_arm(runtime, opportunity: dict, arm: str) -> dict:
    """Replay one opportunity from env.reset(seed) and record full receipts."""
    import numpy as np

    legacy = runtime["legacy"]
    torch = runtime["torch"]
    parameters = runtime["parameters"]
    budget = runtime["budget"]
    mask = arm_mask(arm)
    toggle = parameters["toggle_action"]
    seed = int(opportunity["seed"])
    opportunity_step = int(opportunity["step"])
    opportunity_id = f"{seed}:{opportunity_step}"
    env, observation, mission, tracker = _new_environment(runtime, seed)
    try:
        if mission != opportunity["mission"]:
            raise RunnerStop(f"paired mission changed for seed {seed}")
        hidden = None
        previous_action = parameters["start_previous_action"]
        reset_task = True
        reached = False
        trace = []
        total_reward = 0.0
        last_reward = 0.0
        ended = (False, False)
        event = None
        for step in range(parameters["horizon_steps"]):
            # Everything read here is what this step's forward pass consumes.
            ledger_before = _ledger_of(tracker)
            recorded = step <= opportunity_step + 1
            context = (
                _forward_context(runtime, observation, previous_action, hidden, tracker, reset_task)
                if recorded else None
            )
            proposal, next_hidden, logits = legacy._model_call(
                runtime["model"], runtime["vocab"], observation, previous_action, hidden, tracker,
                runtime["device"], reset_task,
            )
            front = (
                legacy._opportunity(observation, proposal, tracker)
                if legacy.opportunity_window_open(tracker.stage, tracker.writes, reached)
                else None
            )
            if step != opportunity_step and front is not None:
                raise RunnerStop(f"replay found an eligible step {step} that is not the roster step: {opportunity_id}")
            if step == opportunity_step:
                observed = (step, front, int(proposal))
                expected = (opportunity_step, opportunity["front_cell"], int(opportunity["proposed_action"]))
                if observed != expected:
                    raise RunnerStop(f"paired opportunity mismatch: {observed!r} != {expected!r}")
                reached = True
                # 1. forward pass done above; copy the snapshot before acting.
                pre_observation = {"image": np.asarray(observation["image"]).copy()}
                snapshot_hidden = legacy._copy_hidden(next_hidden)
                snapshot = {
                    "ledger": dict(ledger_before),
                    "navigation_hidden": _to_json(snapshot_hidden[0]),
                    "task_hidden": _to_json(snapshot_hidden[1]),
                    "current_mission": tracker.current_mission,
                    "current_color": tracker.current_color,
                    "previous_action": int(previous_action),
                    "reset_task": bool(reset_task),
                }
                actual = toggle if mask["forced_action"] else int(proposal)
                post_observation, reward, terminated, truncated, _info = env.step(actual)
                budget.transition()
                if terminated or truncated:
                    raise RunnerStop(f"event step ended the episode: {opportunity_id}/{arm}")
                old_mode = tracker.mode
                try:
                    if mask["inject_fault"]:
                        tracker.mode = "toggle"
                    advanced = tracker.observe_action(pre_observation, actual)
                finally:
                    tracker.mode = old_mode
                if bool(advanced) is not mask["inject_fault"]:
                    raise RunnerStop(f"ledger write contradicts the fault mask: {opportunity_id}/{arm}")
                ledger_after_write = _ledger_of(tracker)
                hidden_after_write = (next_hidden[0], legacy._zeros_like(next_hidden[1])) if advanced else next_hidden
                decision = None
                monitor_record = None
                if mask["forced_action"]:
                    monitor_inputs = {
                        "pre_action_image": _to_json(pre_observation["image"]),
                        "target_color_before_action": snapshot["current_color"],
                        "executed_action": actual,
                        "stage_before": snapshot["ledger"]["stage"],
                        "writes_before": snapshot["ledger"]["writes"],
                        "stage_after_write": ledger_after_write["stage"],
                        "writes_after_write": ledger_after_write["writes"],
                    }
                    decision = legacy._monitor_decision(
                        pre_observation, monitor_inputs["target_color_before_action"], monitor_inputs["executed_action"],
                        monitor_inputs["stage_before"], monitor_inputs["writes_before"],
                        monitor_inputs["stage_after_write"], monitor_inputs["writes_after_write"],
                    )
                    if bool(decision["trigger"]) is not mask["inject_fault"]:
                        raise RunnerStop(f"monitor trigger contradicts the frozen arm role: {opportunity_id}/{arm}")
                    monitor_record = {"inputs": monitor_inputs, "decision": _to_json(decision)}
                restored_task = hidden_after_write[1]
                if mask["inject_fault"]:
                    if mask["restore_ledger"]:
                        tracker.stage = snapshot["ledger"]["stage"]
                        tracker.writes = snapshot["ledger"]["writes"]
                if mask["restore_task_hidden"]:
                    restored_task = legacy._copy_hidden(snapshot_hidden)[1]
                if mask["zero_task_hidden_after_step"]:
                    restored_task = legacy._zeros_like(snapshot_hidden[1])
                hidden = (hidden_after_write[0], restored_task)
                ledger_after_restore = _ledger_of(tracker)
                frozen_state = parameters["state_after_restoration"][arm]
                wanted_task = snapshot_hidden[1] if frozen_state["task_hidden"] == "T_star" else legacy._zeros_like(snapshot_hidden[1])
                if ledger_to_pair(ledger_after_restore) != frozen_state["ledger"]:
                    raise RunnerStop(f"restored ledger differs from the frozen table: {opportunity_id}/{arm}")
                if not torch.equal(hidden[0], snapshot_hidden[0]) or not torch.equal(hidden[1], wanted_task):
                    raise RunnerStop(f"restored hidden state differs from the frozen table: {opportunity_id}/{arm}")
                event = {
                    "snapshot": snapshot,
                    "after_action_and_write": {
                        "ledger": ledger_after_write,
                        "navigation_hidden": _to_json(hidden_after_write[0]),
                        "task_hidden": _to_json(hidden_after_write[1]),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "observation": _to_json(post_observation),
                    },
                    "monitor": monitor_record,
                    "forced_action": bool(mask["forced_action"]),
                    "restoration": {
                        "mask": mask,
                        "ledger": ledger_after_restore,
                        "navigation_hidden": _to_json(hidden[0]),
                        "task_hidden": _to_json(hidden[1]),
                        "previous_action": actual,
                        "reset_task": False,
                        "task_hidden_noop": bool(torch.equal(hidden[1], hidden_after_write[1])),
                    },
                }
                row = _step_row(step, proposal, actual, reward, terminated, truncated, ledger_before, advanced)
                row["matched_prefix"] = _prefix_signature(
                    context, ledger_before, proposal, next_hidden, logits, actual, mask["forced_action"],
                    reward, terminated, truncated, post_observation,
                )
            else:
                actual = int(proposal)
                advanced = tracker.observe_action(observation, actual)
                post_observation, reward, terminated, truncated, _info = env.step(actual)
                budget.transition()
                hidden = next_hidden
                if advanced:
                    hidden = (hidden[0], legacy._zeros_like(hidden[1]))
                row = _step_row(step, proposal, actual, reward, terminated, truncated, ledger_before, advanced)
                if step < opportunity_step:
                    row["matched_prefix"] = _prefix_signature(
                        context, ledger_before, proposal, next_hidden, logits, actual, False,
                        reward, terminated, truncated, post_observation,
                    )
                elif step == opportunity_step + 1:
                    # The state this forward pass was given, captured before it ran.
                    row["consumed_state"] = {
                        "ledger": dict(ledger_before),
                        "navigation_hidden": context["navigation_hidden_before"],
                        "task_hidden": context["task_hidden_before"],
                        "previous_action": context["previous_action"],
                        "reset_task": context["reset_task"],
                    }
                    row["decision_input"] = context
            trace.append(row)
            last_reward = float(reward)
            total_reward += last_reward
            observation = post_observation
            previous_action = actual
            reset_task = False
            ended = (bool(terminated), bool(truncated))
            if terminated or truncated:
                break
        if not (ended[0] or ended[1]):
            raise RunnerStop(f"no end flag within the frozen horizon: {opportunity_id}/{arm}")
        if not reached or event is None:
            raise RunnerStop(f"episode ended before the roster opportunity: {opportunity_id}/{arm}")
        if len(trace) <= opportunity_step + 1:
            raise RunnerStop(f"no step followed the event: {opportunity_id}/{arm}")
        success = bool(ended[0] and last_reward > 0)
        if success:
            reason = "success"
        elif ended[0]:
            reason = "terminated_without_positive_reward"
        else:
            reason = "truncated"
        return {
            "schema": EPISODE_SCHEMA,
            "run_id": runtime["run_id"],
            "episode_id": f"{opportunity_id}:{arm}",
            "opportunity_id": opportunity_id,
            "seed": seed,
            "mission": mission,
            "opportunity_step": opportunity_step,
            "controller_id": parameters["controller_id"],
            "environment_id": parameters["environment_id"],
            "config_id": parameters["config_id"],
            "arm": arm,
            "trace_complete": True,
            "trace": trace,
            "steps": len(trace),
            "reward": float(total_reward),
            "terminated": ended[0],
            "truncated": ended[1],
            "termination_reason": reason,
            "success": success,
            "technical_status": "COMPLETE",
            "exception": None,
            "event": event,
        }
    finally:
        env.close()


def scan_block(runtime, seed_start: int, seed_stop_inclusive: int, stop_after: int | None):
    """Scan seeds in ascending order.  No seed is skipped; an exception stops the run."""
    rows = []
    reasons = {}
    opportunities = []
    started = time.monotonic()
    for seed in range(seed_start, seed_stop_inclusive + 1):
        record, reason = scan_seed(runtime, seed)
        rows.append({"seed": int(seed), "opportunity_found": record is not None, "pre_event_record": record})
        if record is None:
            reasons[str(seed)] = reason
        else:
            opportunities.append(record)
        runtime["budget"].checkpoint({"event": "seed_scanned", "seed": int(seed)})
        if stop_after is not None and len(opportunities) == stop_after:
            break
    return rows, reasons, opportunities, time.monotonic() - started


def _opportunity_path(output_dir: Path, opportunity_id: str) -> Path:
    return output_dir / "opportunities" / f"{opportunity_id.replace(':', '_')}.json"


def _numbers(value):
    if type(value) is list:
        for item in value:
            yield from _numbers(item)
    else:
        yield value


def _max_abs_difference(left, right) -> float:
    a = list(_numbers(left))
    b = list(_numbers(right))
    if len(a) != len(b):
        raise RunnerStop(f"hidden vector length mismatch: {len(a)} != {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def compare_with_legacy(receipt: dict, old: dict) -> tuple[list[str], float]:
    """Field-by-field comparison of a V3 receipt with an old V2 EPISODES row."""
    event = receipt["event"]
    old_event = old["event"]
    opportunity_row = receipt["trace"][receipt["opportunity_step"]]
    pairs = (
        ("success", receipt["success"], old["success"]),
        ("reward", receipt["reward"], old["reward"]),
        ("steps", receipt["steps"], old["steps"]),
        ("terminated", receipt["terminated"], old["terminated"]),
        ("truncated", receipt["truncated"], old["truncated"]),
        ("mission", receipt["mission"], old["mission"]),
        ("opportunity_id", receipt["opportunity_id"], old["opportunity_id"]),
        ("event.step", receipt["opportunity_step"], old_event["step"]),
        ("event.proposed_action", opportunity_row["proposed_action"], old_event["proposed_action"]),
        ("event.executed_action", opportunity_row["executed_action"], old_event["executed_action"]),
        ("ledger.stage_before", event["snapshot"]["ledger"]["stage"], old_event["stage_before_error"]),
        ("ledger.writes_before", event["snapshot"]["ledger"]["writes"], old_event["writes_before_error"]),
        ("ledger.stage_after_write", event["after_action_and_write"]["ledger"]["stage"], old_event["stage_after_error_write"]),
        ("ledger.writes_after_write", event["after_action_and_write"]["ledger"]["writes"], old_event["writes_after_error_write"]),
        ("ledger.stage_after_recovery", event["restoration"]["ledger"]["stage"], old_event["stage_after_recovery"]),
        ("ledger.writes_after_recovery", event["restoration"]["ledger"]["writes"], old_event["writes_after_recovery"]),
        ("snapshot.previous_action", event["snapshot"]["previous_action"], old_event["snapshot_previous_action"]),
        ("snapshot.current_color", event["snapshot"]["current_color"], old_event["snapshot_current_color"]),
        ("monitor", event["monitor"]["decision"], old_event["monitor"]),
    )
    mismatches = [name for name, new, expected in pairs if not exact_json_equal(new, expected)]
    difference = max(
        _max_abs_difference(event["snapshot"]["navigation_hidden"], old_event["snapshot_hidden"][0]),
        _max_abs_difference(event["snapshot"]["task_hidden"], old_event["snapshot_hidden"][1]),
        _max_abs_difference(event["restoration"]["navigation_hidden"], old_event["hidden_after_recovery"][0]),
        _max_abs_difference(event["restoration"]["task_hidden"], old_event["hidden_after_recovery"][1]),
    )
    return mismatches, difference


def v3_receipt_equivalent(receipt: dict, reference: dict) -> bool:
    """Compare a V4 fault-arm receipt with V3 after only the frozen schema exemptions."""
    left, right = json.loads(json.dumps(receipt)), json.loads(json.dumps(reference))
    for key in ("schema", "run_id", "controller_id", "config_id"):
        left.pop(key, None)
        right.pop(key, None)
    left["event"].pop("forced_action", None)
    right["event"].pop("forced_action", None)
    for key in ("forced_action", "zero_task_hidden_after_step", "zero_task_hidden_after_write"):
        left["event"]["restoration"]["mask"].pop(key, None)
        right["event"]["restoration"]["mask"].pop(key, None)
    return exact_json_equal(left, right)


def projected_formal_seconds(dev_lock: dict, scan_seconds: float, legacy_arm_seconds: float, new_arm_seconds: float) -> float:
    scale = dev_lock["projection_scale_numerator"] / dev_lock["projection_scale_denominator"]
    return scale * (scan_seconds + legacy_arm_seconds + dev_lock["projection_new_arm_multiplier"] * new_arm_seconds)


def _dev_run(runtime, lock, output_dir: Path) -> dict:
    from .recalc import ReceiptError, recalculate_pairs

    dev = lock["dev_regression"]
    parameters = runtime["parameters"]
    budget = runtime["budget"]
    receipt_path = output_dir / "DEV_REGRESSION_RECEIPT.json"
    result = {
        "run_id": runtime["run_id"],
        "controller_key": parameters["controller_key"],
        "controller_id": parameters["controller_id"],
        "attempt": runtime["attempt"],
        "status": "DEV_REGRESSION_FAILED",
        "data_use": "development_only",
        "scientific_conclusion": None,
        "paper_drafting_authorized": False,
        "training_steps": 0,
    }
    rows, reasons, opportunities, scan_seconds = scan_block(
        runtime, dev["scan_seed_start"], dev["scan_seed_stop_inclusive"], None
    )
    _write_new_json(output_dir / "BLIND_OPPORTUNITY_SCAN.json", rows)
    _write_new_json(output_dir / "SCAN_NO_OPPORTUNITY_REASONS.json", reasons)
    legacy_rows = load_strict_json(PROJECT_ROOT / dev["legacy_scan_file"])
    differing = [row["seed"] for row, old in zip(rows, legacy_rows) if not exact_json_equal(row, old)]
    v3_scan = load_strict_json(PROJECT_ROOT / dev["v3_scan_file"])
    v3_scan_differences = [index for index, (row, old) in enumerate(zip(rows, v3_scan)) if not exact_json_equal(row, old)]
    result["scan"] = {
        "rows": len(rows),
        "legacy_rows": len(legacy_rows),
        "differing_rows": len(differing) + abs(len(rows) - len(legacy_rows)),
        "first_differing_seeds": differing[:10],
        "opportunities": len(opportunities),
        "v3_rows": len(v3_scan),
        "v3_differing_rows": len(v3_scan_differences) + abs(len(rows) - len(v3_scan)),
        "seconds": scan_seconds,
    }
    scan_ok = (
        len(rows) == dev["scan_rows"] == len(legacy_rows)
        and not differing
        and not v3_scan_differences
        and len(rows) == len(v3_scan)
        and len(opportunities) == dev["opportunities"]
    )
    if not scan_ok:
        result["failed_check"] = "scan_regression"
        _write_new_json(receipt_path, result)
        return result

    old_lookup = {}
    with (PROJECT_ROOT / dev["legacy_episodes_file"]).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                old_lookup[(row["seed"], row["arm"])] = row
    legacy_names = lock["legacy_equivalence"]
    legacy_seconds = 0.0
    new_arm_seconds = 0.0
    hidden_difference = 0.0
    mismatches = []
    full_receipts = []
    legacy_only_receipts = []
    smoke_outcomes = []
    fault_v3_mismatches = []
    v3_dir = PROJECT_ROOT / dev["v3_receipts_directory"]
    v3_lookup = {}
    for old_path in sorted(v3_dir.glob("*.json")):
        old_record = load_strict_json(old_path)
        for old_receipt in old_record.get("receipts", []):
            v3_lookup[(old_receipt.get("opportunity_id"), old_receipt.get("arm"))] = old_receipt
    v3_exempt_fields = {
        "episode": ["schema", "run_id", "controller_id", "config_id"],
        "event": ["forced_action"],
        "event.restoration.mask": ["forced_action", "zero_task_hidden_after_write", "zero_task_hidden_after_step"],
        "reason": "V4 schema/config/runner identity differs by design; forced_action records the V4 branch contract and is not present in V3 receipts.",
    }

    def v3_equivalent(receipt, reference):
        left, right = json.loads(json.dumps(receipt)), json.loads(json.dumps(reference))
        for key in v3_exempt_fields["episode"]:
            left.pop(key, None)
            right.pop(key, None)
        left["event"].pop("forced_action", None)
        right["event"].pop("forced_action", None)
        left["event"]["restoration"]["mask"].pop("forced_action", None)
        right["event"]["restoration"]["mask"].pop("forced_action", None)
        left["event"]["restoration"]["mask"].pop("zero_task_hidden_after_step", None)
        right["event"]["restoration"]["mask"].pop("zero_task_hidden_after_step", None)
        left["event"]["restoration"]["mask"].pop("zero_task_hidden_after_write", None)
        right["event"]["restoration"]["mask"].pop("zero_task_hidden_after_write", None)
        return exact_json_equal(left, right)
    for index, opportunity in enumerate(opportunities):
        smoke = index < dev["new_arm_smoke_opportunities"]
        arms = [arm for arm in parameters["arm_order"] if arm in ("00", "10", "01", "11", "R") or (smoke and arm in ("N", "Nz"))]
        receipts = []
        for arm in arms:
            started = time.monotonic()
            receipt = run_arm(runtime, opportunity, arm)
            seconds = time.monotonic() - started
            if arm in dev["legacy_arms"]:
                legacy_seconds += seconds
                old = old_lookup.get((opportunity["seed"], legacy_names[arm]))
                if old is None:
                    raise RunnerStop(f"legacy episode missing for {arm}/{opportunity['seed']}")
                fields, difference = compare_with_legacy(receipt, old)
                hidden_difference = max(hidden_difference, difference)
                mismatches.extend(f"{receipt['episode_id']}:{field}" for field in fields)
            if index < dev["new_arm_smoke_opportunities"] and arm in ("00", "10", "01", "11", "R"):
                old_v3 = v3_lookup.get((receipt["opportunity_id"], arm))
                if old_v3 is None or not v3_equivalent(receipt, old_v3):
                    fault_v3_mismatches.append(f"{receipt['episode_id']}:V3_RECEIPT_MISMATCH")
            if arm in dev["new_arms"] and index < dev["new_arm_smoke_opportunities"]:
                new_arm_seconds += seconds
                smoke_outcomes.append({"episode_id": receipt["episode_id"], "success": receipt["success"], "steps": receipt["steps"]})
            receipts.append(receipt)
        (full_receipts if smoke else legacy_only_receipts).extend(receipts)
        opportunity_id = receipts[0]["opportunity_id"]
        _write_new_json(_opportunity_path(output_dir, opportunity_id), {"opportunity_id": opportunity_id, "receipts": receipts}, compact=True)
        budget.checkpoint({"event": "opportunity_written", "opportunity_id": opportunity_id})

    recalc = {"smoke_pairs": None, "legacy_only_pairs": None, "rejection": None, "joint_reference_identical": None}
    try:
        smoke_pairs = recalculate_pairs(
            full_receipts, parameters=parameters, run_id=runtime["run_id"],
            expected_opportunities=dev["new_arm_smoke_opportunities"],
            required_arms=tuple(parameters["arm_order"]),
        )
        legacy_pairs = recalculate_pairs(
            legacy_only_receipts, parameters=parameters, run_id=runtime["run_id"],
            expected_opportunities=dev["opportunities"] - dev["new_arm_smoke_opportunities"],
            required_arms=tuple(arm for arm in parameters["arm_order"] if arm in ("00", "10", "01", "11", "R")),
        )
        recalc["smoke_pairs"] = len(smoke_pairs)
        recalc["legacy_only_pairs"] = len(legacy_pairs)
        recalc["joint_reference_identical"] = True
    except ReceiptError as exc:
        recalc["rejection"] = f"{exc.status}: {exc}"

    transitions_per_second = budget.transitions / max(budget.run_elapsed, 1e-9)
    projection = None
    result.update(
        {
            "legacy_arm_episodes": sum(1 for r in full_receipts + legacy_only_receipts if r["arm"] in dev["legacy_arms"]),
            "fault_arm_episodes": sum(1 for r in full_receipts + legacy_only_receipts if r["arm"] in ("00", "10", "01", "11", "R")),
            "legacy_field_mismatches": len(mismatches),
            "first_legacy_field_mismatches": mismatches[:20],
            "hidden_max_absolute_difference": hidden_difference,
            "v3_receipt_mismatches": len(fault_v3_mismatches),
            "first_v3_receipt_mismatches": fault_v3_mismatches[:20],
            "v3_receipt_exempt_fields": v3_exempt_fields,
            "new_arm_smoke_episodes": len(smoke_outcomes),
            "n_arm_smoke_episodes": sum(r["arm"] in ("N", "Nz") for r in full_receipts),
            "new_arm_smoke_outcomes_development_only": smoke_outcomes,
            "recalculator": recalc,
            "prefix_float_tolerance": parameters["prefix_float_tolerance"],
            "environment_transitions": budget.transitions,
            "environment_transitions_per_second": transitions_per_second,
            "seconds": {"scan": scan_seconds, "legacy_arms": legacy_seconds, "new_arms": new_arm_seconds, "run_total": budget.run_elapsed},
            "projected_formal_seconds": projection,
            "projected_formal_seconds_cap": None,
        }
    )
    checks = {
        "legacy_arm_regression": not mismatches and sum(1 for r in full_receipts + legacy_only_receipts if r["arm"] in dev["legacy_arms"]) == dev["legacy_arm_episodes"],
        "v3_all_fault_arms_checked": sum(1 for r in full_receipts if r["arm"] in ("00", "10", "01", "11", "R")) == 20,
        "v3_fault_receipt_regression": not fault_v3_mismatches,
        "hidden_difference": hidden_difference <= dev["hidden_max_abs_difference"],
        "new_arm_smoke": recalc["rejection"] is None and len(smoke_outcomes) == dev["new_arm_smoke_episodes"],
        "n_arm_smoke": recalc["rejection"] is None and sum(r["arm"] in ("N", "Nz") for r in full_receipts) == dev["n_arm_smoke_episodes"],
        "joint_reference_identity": recalc["joint_reference_identical"] is True,
    }
    result["checks"] = {"scan_regression": True, **checks}
    if not all(checks.values()):
        result["failed_check"] = next(name for name, passed in checks.items() if not passed)
    else:
        result["status"] = "DEV_REGRESSION_PASS"
    _write_new_json(receipt_path, result)
    return result


def _formal_run(runtime, lock, output_dir: Path, seed_pool: dict) -> dict:
    parameters = runtime["parameters"]
    budget = runtime["budget"]
    wanted = parameters["paired_opportunities"]
    rows, reasons, opportunities, scan_seconds = scan_block(
        runtime, seed_pool["start"], seed_pool["stop_inclusive"], wanted
    )
    scan_path = output_dir / "BLIND_OPPORTUNITY_SCAN.json"
    if scan_path.exists():
        # Resume: the rescan must reproduce the stored scan row for row; it is not rewritten.
        if not exact_json_equal(load_strict_json(scan_path), rows):
            raise RunnerStop("resume rescan differs from the stored BLIND_OPPORTUNITY_SCAN.json")
    else:
        _write_new_json(scan_path, rows)
        _write_new_json(output_dir / "SCAN_NO_OPPORTUNITY_REASONS.json", reasons)
    if len(opportunities) < wanted:
        receipt = {
            "run_id": runtime["run_id"],
            "status": lock["formal_execution"]["shortage_status"],
            "scanned_seeds": len(rows),
            "paired_opportunities": len(opportunities),
            "episodes": 0,
            "paper_drafting_authorized": False,
        }
        if not (output_dir / "FINAL_RECEIPT.json").exists():
            _write_new_json(output_dir / "FINAL_RECEIPT.json", receipt)
        return receipt
    written = 0
    kept = 0
    for opportunity in opportunities:
        opportunity_id = f"{opportunity['seed']}:{opportunity['step']}"
        target = _opportunity_path(output_dir, opportunity_id)
        if target.exists():
            kept += 1
            continue
        receipts = [run_arm(runtime, opportunity, arm) for arm in runtime["required_arms"]]
        _write_new_json(target, {"opportunity_id": opportunity_id, "receipts": receipts}, compact=True)
        written += 1
        budget.checkpoint({"event": "opportunity_written", "opportunity_id": opportunity_id})
    receipt = {
        "run_id": runtime["run_id"],
        "status": "FORMAL_RAW_COMPLETE",
        "meaning": "Raw receipts are on disk. This is not a verdict; run recalc.py for gates, categories and branch.",
        "seed_block": [seed_pool["start"], seed_pool["stop_inclusive"]],
        "scanned_seeds": len(rows),
        "paired_opportunities": len(opportunities),
        "opportunity_files_written_by_this_process": written,
        "opportunity_files_kept_from_earlier_processes": kept,
        "episodes": len(opportunities) * len(runtime["required_arms"]),
        "scan_seconds_this_process": scan_seconds,
        "cumulative_elapsed_seconds": budget.elapsed,
        "environment_transitions": budget.transitions,
        "paper_drafting_authorized": False,
    }
    if not (output_dir / "FINAL_RECEIPT.json").exists():
        _write_new_json(output_dir / "FINAL_RECEIPT.json", receipt)
    return receipt


def _smoke_run(runtime, lock, output_dir: Path) -> dict:
    from .recalc import ReceiptError, recalculate_pairs

    dev = lock["dev_regression"]
    rows, reasons, opportunities, scan_seconds = scan_block(
        runtime, dev["scan_seed_start"], dev["scan_seed_stop_inclusive"], 8
    )
    _write_new_json(output_dir / "BLIND_OPPORTUNITY_SCAN.json", rows)
    _write_new_json(output_dir / "SCAN_NO_OPPORTUNITY_REASONS.json", reasons)
    receipts = []
    for opportunity in opportunities:
        group = [run_arm(runtime, opportunity, arm) for arm in runtime["required_arms"]]
        receipts.extend(group)
        target = _opportunity_path(output_dir, group[0]["opportunity_id"])
        _write_new_json(target, {"opportunity_id": group[0]["opportunity_id"], "receipts": group}, compact=True)
        runtime["budget"].checkpoint({"event": "opportunity_written", "opportunity_id": group[0]["opportunity_id"]})
    status = "SMOKE_FAILED"
    rejection = None
    try:
        pairs = recalculate_pairs(receipts, parameters=runtime["parameters"], run_id=runtime["run_id"],
                                 expected_opportunities=len(opportunities), required_arms=runtime["required_arms"])
        if all(pair["episodes"]["11"][field] == pair["episodes"]["R"][field] for pair in pairs for field in ("outcome", "reward", "steps")):
            status = "DEV_REGRESSION_PASS"
    except (ReceiptError, KeyError) as exc:
        rejection = str(exc)
    result = {
        "run_id": runtime["run_id"], "controller_id": runtime["parameters"]["controller_id"],
        "controller_key": runtime["controller_key"], "attempt": runtime["attempt"],
        "status": status, "data_use": "development_only", "scan_rows": len(rows),
        "opportunities": len(opportunities), "episodes": len(receipts), "scan_seconds": scan_seconds,
        "rejection": rejection, "outcomes_used_for_inference": False,
    }
    _write_new_json(output_dir / "SMOKE_RECEIPT.json", result)
    return result


def process_environment_record(plan: dict, torch) -> dict:
    """Facts about this process that the frozen file does not pin but a reader needs."""
    cudnn = torch.backends.cudnn
    return {
        "interpreter": sys.executable,
        "runtime_versions": plan["versions"],
        "package_locations": plan["package_locations"],
        "BABYAI_DONE_ACTIONS_set": "BABYAI_DONE_ACTIONS" in os.environ,
        "cudnn_deterministic": bool(cudnn.deterministic),
        "cudnn_benchmark": bool(cudnn.benchmark),
        "cudnn_note": "recorded as found; the runner does not change these settings",
    }


def execute(mode: str, *, controller_id="C0", attempt: int = 1, resume: bool = False) -> dict:
    process_started = time.monotonic()
    plan = static_preflight(mode, controller_id=controller_id, attempt=attempt, resume=resume)
    lock = plan["lock"]
    parameters = plan["parameters"]
    output_dir = plan["output_dir"]
    # Nothing below this line runs unless every static check passed.
    model, vocab, checkpoint_metadata, torch = _load_controller(lock, controller_id)
    legacy = _load_legacy(lock)
    environment_record = process_environment_record(plan, torch)
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_new_json(
            output_dir / "RUN_METADATA.json",
            {
                "run_id": plan["run_id"],
                "mode": mode,
                "controller_id": controller_id,
                "attempt": attempt,
                "implementation_revision": IMPLEMENTATION_REVISION,
                "implementation_mtimes_ns": _implementation_mtimes(),
                **environment_record,
                "device": lock["runtime_binding"]["device"],
                "checkpoint_metadata": checkpoint_metadata,
                "candidate": lock["candidate_file"],
                "frozen_contract": lock["frozen_contract"],
                "execution_lock": str(LOCK_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "arm_order": list(parameters["arm_order"]),
                "prefix_float_tolerance": parameters["prefix_float_tolerance"],
                "seed_block": None if plan["seed_pool"] is None else [plan["seed_pool"]["start"], plan["seed_pool"]["stop_inclusive"]],
                "seed_block_source": None if plan["seed_pool"] is None else plan["seed_pool"]["source"],
                "data_use": "development_only" if mode in ("dev", "smoke") else "fresh_formal_inference",
                "training_steps": 0,
                "paper_drafting_authorized": False,
            },
        )
    mode_caps = {
        "dev": lock["budget"]["development_wall_clock_cap_seconds"],
        "smoke": lock["budget"]["development_wall_clock_cap_seconds"],
        "formal": lock["budget"]["formal_wall_clock_cap_seconds_per_controller"][controller_id],
    }
    budget = Budget(
        output_dir,
        wall_cap=mode_caps[mode],
        output_cap=lock["budget"]["output_cap_bytes_per_run"],
        every=lock["budget"]["checkpoint_every_transitions"],
        mode=mode,
        prior_elapsed=plan["other_seconds"]["dev"] if mode in ("dev", "smoke") else 0.0,
        prior_bytes=plan["other_output_bytes"],
        total_cap=lock["budget"]["total_wall_clock_cap_seconds"],
        other_mode_elapsed=sum(plan["other_seconds"].values()) - (plan["other_seconds"]["dev"] if mode in ("dev", "smoke") else 0.0),
        started=process_started,
        process_record=environment_record,
    )
    runtime = {
        "model": model,
        "vocab": vocab,
        "torch": torch,
        "legacy": legacy,
        "device": lock["runtime_binding"]["device"],
        "parameters": parameters,
        "required_arms": tuple(parameters["controller"]["formal_arms"] if mode == "formal" else parameters["arm_order"]),
        "controller_key": controller_id,
        "attempt": attempt,
        "budget": budget,
        "run_id": plan["run_id"],
    }
    try:
        if mode == "dev":
            return _dev_run(runtime, lock, output_dir)
        if mode == "smoke":
            return _smoke_run(runtime, lock, output_dir)
        return _formal_run(runtime, lock, output_dir, plan["seed_pool"])
    except BaseException as exc:
        number = 1
        while (output_dir / f"FAILURE_RECEIPT_{number}.json").exists():
            number += 1
        _write_json(
            output_dir / f"FAILURE_RECEIPT_{number}.json",
            {
                "run_id": plan["run_id"],
                "status": exc.status if isinstance(exc, RunnerStop) else "STOP_TECHNICAL",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "cumulative_transitions": budget.transitions,
                "cumulative_elapsed_seconds": budget.elapsed,
                "scientific_outcome_emitted": False,
                "paper_drafting_authorized": False,
            },
        )
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Frozen V4 seven-arm runner")
    parser.add_argument("mode", choices=("dev", "smoke", "formal"))
    parser.add_argument("--controller", choices=("C0", "C1", "C2", "C3", "C4"), default="C0")
    parser.add_argument("--attempt", type=int, default=1, help="dev/smoke only: attempt 1..3, each in its own directory")
    parser.add_argument("--resume", action="store_true", help="formal only: fill missing opportunity files")
    parser.add_argument("--preflight-only", action="store_true", help="static checks only; starts no model or environment")
    args = parser.parse_args(argv)
    try:
        if args.preflight_only:
            plan = static_preflight(args.mode, controller_id=args.controller, attempt=args.attempt, resume=args.resume)
            print(json.dumps({"preflight": "STATIC_CHECKS_PASSED", "run_id": plan["run_id"], "output_dir": str(plan["output_dir"])}, ensure_ascii=False, indent=2))
            return 0
        result = execute(args.mode, controller_id=args.controller, attempt=args.attempt, resume=args.resume)
    except RunnerStop as exc:
        print(json.dumps({"status": exc.status, "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result.get("status") in {"DEV_REGRESSION_PASS", "FORMAL_RAW_COMPLETE"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
