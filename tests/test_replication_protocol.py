"""Pure-data contract fixtures for V4; no model or environment imports."""

from __future__ import annotations

import copy
from contextlib import ExitStack
import importlib.util
import json
import types
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from babyai_ledger.replication import recalc, state_core, stats
from babyai_ledger.replication import runner, train_controller
from babyai_ledger.replication import aggregate
from babyai_ledger.replication.runner import (
    latest_round_verdict_is,
    round_files,
    verdict_is,
)


LOCK = state_core.load_execution_lock()
FROZEN = state_core.load_frozen_contract()
SUPPLEMENT = state_core.load_frozen_supplement()

_v3_spec = importlib.util.spec_from_file_location(
    "v2_receipt_fixtures", ROOT / "tests" / "_ablation_fixtures.py"
)
_v3_fixtures = importlib.util.module_from_spec(_v3_spec)
_v3_spec.loader.exec_module(_v3_fixtures)


def fixture_parameters():
    lock = copy.deepcopy(LOCK)
    lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
    lock["receipt_shapes"]["task_hidden"] = [1, 3]
    lock["receipt_shapes"]["image"] = [7, 7, 3]
    lock["paired_opportunities"] = 1
    lock["episodes"] = 7
    lock["controllers"]["C1"]["formal_arms"] = list(state_core.ARM_CODES)
    return state_core.lock_parameters(lock, controller_id="C1", mode="formal")


def v4_fault_receipt(arm):
    v3_params = copy.deepcopy(_v3_fixtures.PARAMS)
    receipt = _v3_fixtures.make_receipt(arm, parameters=v3_params, total_steps=5)
    receipt["schema"] = recalc.EPISODE_SCHEMA
    receipt["controller_id"] = LOCK["controllers"]["C1"]["controller_id"]
    receipt["environment_id"] = LOCK["environment_id"]
    receipt["config_id"] = LOCK["config_id"]
    receipt["event"]["forced_action"] = True
    receipt["event"]["restoration"]["mask"] = copy.deepcopy(state_core.ARM_MASKS[arm])
    return receipt


def v4_no_fault_receipt(arm):
    receipt = v4_fault_receipt("11")
    receipt["arm"] = arm
    receipt["episode_id"] = f"{receipt['opportunity_id']}:{arm}"
    event_step = receipt["opportunity_step"]
    row = receipt["trace"][event_step]
    signature = row["matched_prefix"]
    proposal = row["proposed_action"]
    row["executed_action"] = proposal
    row["ledger_advanced"] = False
    signature["actual_action"] = proposal
    signature["forced_toggle"] = False
    event = receipt["event"]
    event["forced_action"] = False
    event["monitor"] = None
    after = event["after_action_and_write"]
    after["ledger"] = {"stage": 1, "writes": 1}
    after["navigation_hidden"] = copy.deepcopy(event["snapshot"]["navigation_hidden"])
    after["task_hidden"] = copy.deepcopy(event["snapshot"]["task_hidden"])
    restoration = event["restoration"]
    restoration["mask"] = copy.deepcopy(state_core.ARM_MASKS[arm])
    restoration["ledger"] = {"stage": 1, "writes": 1}
    restoration["navigation_hidden"] = copy.deepcopy(event["snapshot"]["navigation_hidden"])
    if arm == "Nz":
        restoration["task_hidden"] = [[0.0, 0.0, 0.0]]
        restoration["task_hidden_noop"] = False
    else:
        restoration["task_hidden"] = copy.deepcopy(event["snapshot"]["task_hidden"])
        restoration["task_hidden_noop"] = True
    restoration["previous_action"] = proposal
    restoration["reset_task"] = False
    next_row = receipt["trace"][event_step + 1]
    next_row["stage_before"] = 1
    next_row["writes_before"] = 1
    consumed = next_row["consumed_state"]
    consumed["ledger"] = {"stage": 1, "writes": 1}
    consumed["navigation_hidden"] = copy.deepcopy(restoration["navigation_hidden"])
    consumed["task_hidden"] = copy.deepcopy(restoration["task_hidden"])
    consumed["previous_action"] = proposal
    consumed["reset_task"] = False
    decision = next_row["decision_input"]
    decision["current_mission"] = "open the green door"
    decision["current_color"] = "green"
    decision["previous_action"] = proposal
    decision["task_hidden_before"] = copy.deepcopy(restoration["task_hidden"])
    decision["navigation_hidden_before"] = copy.deepcopy(restoration["navigation_hidden"])
    decision["hidden_argument_was_none"] = False
    return receipt


def seven_receipts():
    return [v4_fault_receipt(arm) for arm in ("00", "10", "01", "11", "R")] + [
        v4_no_fault_receipt("N"), v4_no_fault_receipt("Nz")
    ]


def _identified_group(arms, *, controller_key, run_id, seed, step=2):
    controller_id = LOCK["controllers"][controller_key]["controller_id"]
    group = []
    for source in seven_receipts():
        if source["arm"] not in arms:
            continue
        receipt = copy.deepcopy(source)
        opportunity_id = f"{seed}:{step}"
        receipt["run_id"] = run_id
        receipt["seed"] = seed
        receipt["opportunity_id"] = opportunity_id
        receipt["episode_id"] = f"{opportunity_id}:{receipt['arm']}"
        receipt["opportunity_step"] = step
        receipt["controller_id"] = controller_id
        group.append(receipt)
    return group


def _write_smoke_fixture(root, *, lock=LOCK, controller_key="C2", attempt=1, status="DEV_REGRESSION_PASS"):
    run_id = runner.attempt_run_id(lock, "smoke", controller_key, attempt)
    directory = root / controller_key / run_id
    (directory / "opportunities").mkdir(parents=True)
    metadata = {"run_id": run_id, "mode": "smoke", "controller_id": controller_key, "attempt": attempt}
    (directory / "RUN_METADATA.json").write_text(json.dumps(metadata), encoding="utf-8")
    scans = []
    ledger = []
    opportunity_ids = []
    for index in range(8):
        seed = 550000 + index
        opportunity_id = f"{seed}:2"
        opportunity_ids.append(opportunity_id)
        scans.append({"seed": seed, "opportunity_found": True,
                      "pre_event_record": {"seed": seed, "step": 2}})
        ledger.append({"event": "seed_scanned", "seed": seed})
        group = _identified_group(state_core.ARM_CODES, controller_key=controller_key,
                                  run_id=run_id, seed=seed)
        target = directory / "opportunities" / f"{seed}_2.json"
        target.write_text(json.dumps({"opportunity_id": opportunity_id, "receipts": group}), encoding="utf-8")
        ledger.append({"event": "opportunity_written", "opportunity_id": opportunity_id})
    (directory / "BLIND_OPPORTUNITY_SCAN.json").write_text(json.dumps(scans), encoding="utf-8")
    (directory / "BUDGET_LEDGER.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ledger), encoding="utf-8"
    )
    receipt = {
        "run_id": run_id,
        "controller_key": controller_key,
        "controller_id": lock["controllers"][controller_key]["controller_id"],
        "attempt": attempt,
        "status": status,
        "data_use": "development_only",
        "scan_rows": len(scans),
        "opportunities": len(opportunity_ids),
        "episodes": len(opportunity_ids) * len(state_core.ARM_CODES),
        "outcomes_used_for_inference": False,
    }
    (directory / "SMOKE_RECEIPT.json").write_text(json.dumps(receipt), encoding="utf-8")
    return directory


def _write_dev_fixture(root):
    lock = copy.deepcopy(LOCK)
    lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
    lock["receipt_shapes"]["task_hidden"] = [1, 3]
    lock["receipt_shapes"]["image"] = [7, 7, 3]
    lock["dev_regression"].update({
        "legacy_arms": [],
        "legacy_arm_episodes": 0,
        "new_arm_smoke_opportunities": 0,
        "new_arm_smoke_episodes": 0,
        "n_arm_smoke_episodes": 0,
        "legacy_scan_file": "v2_scan_fixture.json",
        "v3_scan_file": "v3_scan_fixture.json",
        "legacy_episodes_file": "legacy_episodes_fixture.jsonl",
        "v3_receipts_directory": "v3_receipts_fixture",
    })
    run_id = runner.attempt_run_id(lock, "dev", "C0", 1)
    directory = root / "C0" / run_id
    (directory / "opportunities").mkdir(parents=True)
    (root / "v3_receipts_fixture").mkdir()
    scan = []
    ledger = []
    for index in range(483):
        seed = 550000 + index
        found = index < 48
        row = {"seed": seed, "opportunity_found": found,
               "pre_event_record": {"seed": seed, "step": 2} if found else None}
        scan.append(row)
        ledger.append({"event": "seed_scanned", "seed": seed})
        if not found:
            continue
        arms = ("00", "10", "01", "11", "R")
        group = _identified_group(arms, controller_key="C0", run_id=run_id, seed=seed)
        target = directory / "opportunities" / f"{seed}_2.json"
        target.write_text(json.dumps({"opportunity_id": f"{seed}:2", "receipts": group}), encoding="utf-8")
        ledger.append({"event": "opportunity_written", "opportunity_id": f"{seed}:2"})
    (directory / "BLIND_OPPORTUNITY_SCAN.json").write_text(json.dumps(scan), encoding="utf-8")
    (root / "v2_scan_fixture.json").write_text(json.dumps(scan), encoding="utf-8")
    (root / "v3_scan_fixture.json").write_text(json.dumps(scan), encoding="utf-8")
    (root / "legacy_episodes_fixture.jsonl").write_text("", encoding="utf-8")
    (directory / "RUN_METADATA.json").write_text(json.dumps({
        "run_id": run_id, "mode": "dev", "controller_id": "C0", "attempt": 1,
    }), encoding="utf-8")
    (directory / "BUDGET_LEDGER.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ledger), encoding="utf-8"
    )
    checks = {name: True for name in (
        "scan_regression", "legacy_arm_regression", "v3_all_fault_arms_checked",
        "v3_fault_receipt_regression", "hidden_difference", "new_arm_smoke",
        "n_arm_smoke", "joint_reference_identity",
    )}
    receipt = {
        "run_id": run_id, "controller_key": "C0",
        "controller_id": lock["controllers"]["C0"]["controller_id"],
        "attempt": 1, "status": "DEV_REGRESSION_PASS", "data_use": "development_only",
        "scan": {"rows": 483, "opportunities": 48},
        "legacy_arm_episodes": 0, "fault_arm_episodes": 240,
        "new_arm_smoke_episodes": 0, "n_arm_smoke_episodes": 0,
        "training_steps": 0, "outcomes_used_for_inference": False,
        "checks": checks,
    }
    (directory / "DEV_REGRESSION_RECEIPT.json").write_text(json.dumps(receipt), encoding="utf-8")
    return lock, directory


def _aggregate_project_fixture(root):
    docs = root / "configs"
    docs.mkdir(parents=True)
    for source, name in (
        (state_core.FROZEN_PATH, "decision_rules.json"),
        (state_core.SUPPLEMENT_PATH, "decision_supplement.json"),
        (state_core.LOCK_PATH, "execution_lock.json"),
        (recalc.SEED_LEDGER_PATH, "seed_ledger.json"),
        (recalc.SEED_LEDGER_ADDENDUM_PATH, "seed_ledger_addendum.json"),
    ):
        (docs / name).write_bytes(source.read_bytes())
    lock = json.loads((docs / "execution_lock.json").read_text(encoding="utf-8"))
    lock["paired_opportunities"] = 1
    lock["episodes"] = 7
    for controller in lock["controllers"].values():
        controller["formal_opportunities"] = 1
    (docs / "execution_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    return root, lock


def _write_training_fixture(root, controller, *, starts=1, complete=True):
    record = LOCK["controllers"][controller]
    directory = root / "results" / "babyai_v4_state_component_replication_2026_11_12" / "controllers" / f"seed_{record['train_seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    events = [
        {"event": "training_start", "train_seed": record["train_seed"], "controller_id": controller}
        for _ in range(starts)
    ]
    if complete:
        events.append({"event": "training_complete", "elapsed_seconds": 100.0})
        for name in ("controller.pt", "expert_history.json", "anchored_history.json"):
            (directory / name).write_bytes(b"fixture")
        (directory / "summary.json").write_text(
            json.dumps({
                "schema": "explicit_target_binding_checkpoint_v5",
                "policy": "semantic_bound",
                "config": {"train_seed": record["train_seed"]},
            }), encoding="utf-8"
        )
    (directory / "TRAINING_BUDGET_LEDGER.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return directory


def _write_training_identity_fixture(root, directory_controller, *, ledger_controller=None):
    record = LOCK["controllers"][directory_controller]
    ledger_controller = directory_controller if ledger_controller is None else ledger_controller
    directory = root / "results" / "babyai_v4_state_component_replication_2026_11_12" / "controllers" / f"seed_{record['train_seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "TRAINING_BUDGET_LEDGER.jsonl").write_text(
        json.dumps({"event": "training_start", "train_seed": record["train_seed"], "controller_id": ledger_controller}) + "\n"
        + json.dumps({"event": "training_complete", "elapsed_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    for name in ("controller.pt", "expert_history.json", "anchored_history.json"):
        (directory / name).write_bytes(b"fixture")
    summary = {
        "schema": "explicit_target_binding_checkpoint_v5",
        "policy": "semantic_bound",
        "config": {"train_seed": record["train_seed"]},
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


def _write_formal_aggregate_fixture(results_root, controller, *, lock=LOCK, complete=True):
    record = lock["controllers"][controller]
    run_id = lock["modes"]["formal"]["run_id_template"].format(controller_id=controller)
    directory = results_root / controller / run_id
    directory.mkdir(parents=True, exist_ok=True)
    if not complete:
        return directory
    stub_lock, runtime, opportunities, rows, pool = _formal_stub_fixture(controller, paired=1)
    stub_lock["paired_opportunities"] = 1
    stub_lock["episodes"] = len(record["formal_arms"])
    stub_lock["controllers"][controller]["formal_opportunities"] = 1
    stub_lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
    stub_lock["receipt_shapes"]["task_hidden"] = [1, 3]
    stub_lock["receipt_shapes"]["image"] = [7, 7, 3]
    parameters = state_core.lock_parameters(stub_lock, controller_id=controller, mode="formal")
    for opportunity in opportunities:
        group = [_formal_receipt(stub_lock, runtime, opportunity, arm) for arm in record["formal_arms"]]
        recalc.recalculate_pairs(
            group,
            parameters=parameters,
            run_id=run_id,
            expected_opportunities=1,
            required_arms=record["formal_arms"],
        )
    runtime["parameters"] = state_core.lock_parameters(stub_lock, controller_id=controller, mode="formal")
    runtime["required_arms"] = tuple(record["formal_arms"])
    runtime["budget"] = _FormalStubBudget()
    temp_lock_path = results_root.parent.parent / "configs" / "execution_lock.json"
    temp_lock_path.write_text(json.dumps(stub_lock), encoding="utf-8")
    with mock.patch.object(runner, "scan_block", return_value=(rows, {}, opportunities, 0.1)):
        receipt = runner._formal_run(runtime, stub_lock, directory, pool)
    (directory / "FINAL_RECEIPT.json").write_text(json.dumps(receipt), encoding="utf-8")
    docs = temp_lock_path.parent
    summary = recalc.recalculate_directory(
        directory,
        lock_path=temp_lock_path,
        frozen_path=docs / "decision_rules.json",
        supplement_path=docs / "decision_supplement.json",
        seed_ledger_path=docs / "seed_ledger.json",
        seed_ledger_addendum_path=docs / "seed_ledger_addendum.json",
        controller_id=controller,
        write=False,
    )
    summary["run_id"] = run_id
    (directory / "RECALCULATED_SUMMARY.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


class _StubTorch:
    @staticmethod
    def zeros(shape, device=None):
        return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]

    @staticmethod
    def equal(left, right):
        return left == right


class _StubEnvironment:
    def __init__(self):
        self.step_index = 0

    def reset(self, seed):
        self.step_index = 0
        return self._observation(), {}

    def _observation(self):
        fronts = ([4, 0, 1], [4, 2, 1], [4, 3, 1], [4, 2, 1], [4, 2, 1])
        grid = [[[1, 0, 0] for _ in range(7)] for _ in range(7)]
        grid[3][5] = list(fronts[min(self.step_index, len(fronts) - 1)])
        return {"image": grid, "direction": 0, "mission": _StubTracker.MISSION}

    def step(self, action):
        self.step_index += 1
        terminated = self.step_index == 5
        reward = recalc.success_reward(5, fixture_parameters()["horizon_steps"]) if terminated else 0.0
        return self._observation(), reward, terminated, False, {}

    def close(self):
        pass


class _StubTracker:
    MISSION = "open the red door, then open the green door, then open the blue door"
    COLORS = ("red", "green", "blue")

    def __init__(self):
        self.stage = 0
        self.writes = 0
        self.mode = "fact"

    @property
    def current_color(self):
        return self.COLORS[self.stage]

    @property
    def current_mission(self):
        return f"open the {self.current_color} door"

    def observe_action(self, observation, action):
        front = observation["image"][3][5]
        if hasattr(front, "tolist"):
            front = front.tolist()
        valid_target_toggle = action == 5 and front == [4, self.COLORS.index(self.current_color), 1]
        advanced = self.stage < 2 and (self.mode == "toggle" or valid_target_toggle)
        if advanced:
            self.stage += 1
            self.writes += 1
        return advanced


def _runner_stub_runtime():
    parameters = fixture_parameters()
    parameters["horizon_steps"] = 720
    environment = _StubEnvironment()
    tracker = _StubTracker()
    model = types.SimpleNamespace(binding_config=types.SimpleNamespace(navigation_dim=4, task_dim=3))
    step_counter = {"value": 0}

    def model_call(_model, _vocab, _observation, _previous, _hidden, _tracker, _device, _reset):
        action = 5 if step_counter["value"] == 0 else 1
        step_counter["value"] += 1
        value = float(step_counter["value"])
        hidden = ([[value] * 4], [[value + 10] * 3])
        logits = [0.0] * 7
        logits[action] = 1.0
        return action, hidden, logits

    def monitor_decision(pre_observation, target_color, executed_action, stage_before, writes_before,
                         stage_after_write, writes_after_write):
        inputs = {
            "pre_action_image": pre_observation["image"],
            "target_color_before_action": target_color,
            "executed_action": executed_action,
            "stage_before": stage_before,
            "writes_before": writes_before,
            "stage_after_write": stage_after_write,
            "writes_after_write": writes_after_write,
        }
        return recalc.expected_monitor_decision(inputs, 5, 2)

    legacy = types.SimpleNamespace(
        _model_call=model_call,
        _mission_tensors=lambda _vocab, _mission, _device: ([[1, 2, 3, 4]], [[True, True, True, True]]),
        _opportunity=lambda observation, proposal, tracker: (
            observation["image"][3][5]
            if tracker.stage == 1 and tracker.writes == 1 and proposal not in (5, parameters["done_action"])
            and observation["image"][3][5] == [4, 3, 1]
            else None
        ),
        opportunity_window_open=lambda stage, writes, reached: stage == 1 and writes == 1 and not reached,
        _copy_hidden=copy.deepcopy,
        _zeros_like=lambda value: [[0.0 for _ in row] for row in value],
        _monitor_decision=monitor_decision,
    )
    runtime = {
        "legacy": legacy,
        "torch": _StubTorch(),
        "parameters": parameters,
        "budget": types.SimpleNamespace(transition=lambda: None),
        "model": model,
        "vocab": object(),
        "device": "stub",
        "run_id": "runner-stub-run",
    }

    def new_episode(_runtime, seed):
        step_counter["value"] = 0
        env = _StubEnvironment()
        observation, _ = env.reset(seed)
        return env, observation, _StubTracker.MISSION, _StubTracker()

    return runtime, new_episode


class _FormalStubBudget:
    def __init__(self, fail_after=None, *, output_dir=None):
        self.transitions = 0
        self.run_elapsed = 1.0
        self.elapsed = 1.0
        self.fail_after = fail_after
        self.checkpoints = 0
        self.output_dir = output_dir

    def checkpoint(self, extra):
        self.checkpoints += 1
        if self.output_dir is not None:
            runner._append_budget_row(
                self.output_dir / "BUDGET_LEDGER.jsonl",
                mode="formal",
                cumulative_transitions=0,
                run_elapsed_seconds=self.run_elapsed,
                cumulative_elapsed_seconds=self.elapsed,
                total_elapsed_seconds_all_runs=self.elapsed,
                output_bytes=0,
                **extra,
            )
        if self.fail_after is not None and self.checkpoints == self.fail_after:
            raise runner.RunnerStop("fixture process interruption", "STOP_TECHNICAL")

    def transition(self):
        self.transitions += 1


def _formal_stub_fixture(controller_key="C1", *, paired=2):
    lock = copy.deepcopy(LOCK)
    lock["paired_opportunities"] = paired
    lock["episodes"] = paired * len(state_core.ARM_CODES)
    lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
    lock["receipt_shapes"]["task_hidden"] = [1, 3]
    lock["receipt_shapes"]["image"] = [7, 7, 3]
    parameters = state_core.lock_parameters(lock, controller_id=controller_key, mode="formal")
    runtime, new_episode = _runner_stub_runtime()
    runtime["parameters"] = parameters
    runtime["controller_key"] = controller_key
    runtime["required_arms"] = tuple(parameters["controller"]["formal_arms"])
    run_id = lock["modes"]["formal"]["run_id_template"].format(controller_id=controller_key)
    runtime["run_id"] = run_id

    start = lock["seed_blocks"][controller_key][0]
    opportunities = []
    rows = []
    for offset in range(paired):
        seed = start + offset
        opportunity = {
            "seed": seed,
            "step": 2,
            "mission": _StubTracker.MISSION,
            "front_cell": [4, 3, 1],
            "proposed_action": 1,
        }
        opportunities.append(opportunity)
        rows.append({
            "seed": seed,
            "opportunity_found": True,
            "pre_event_record": {
                "seed": seed,
                "step": 2,
                "mission": opportunity["mission"],
                "stage": 1,
                "writes": 1,
                "front_cell": [4, 3, 1],
                "proposed_action": 1,
                "previous_action": 1,
            },
        })
    pool = {"start": lock["seed_blocks"][controller_key][0],
            "stop_inclusive": lock["seed_blocks"][controller_key][1], "source": "fixture"}
    runtime["scan_rows"] = rows
    runtime["scan_opportunities"] = opportunities
    runtime["environment_factory"] = lambda _runtime, seed: new_episode(None, seed)
    return lock, runtime, opportunities, rows, pool


def _write_formal_fixture_files(directory, lock, controller_key, scan_rows, groups):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "opportunities").mkdir(exist_ok=True)
    (directory / "BLIND_OPPORTUNITY_SCAN.json").write_text(json.dumps(scan_rows), encoding="utf-8")
    for record in groups:
        target = directory / "opportunities" / f"{record['opportunity_id'].replace(':', '_')}.json"
        target.write_text(json.dumps(record), encoding="utf-8")
    docs = directory.parent.parent / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    ledger_path = docs / "SEED_LEDGER.json"
    addendum_path = docs / "SEED_LEDGER_ADDENDUM.json"
    ledger_path.write_text(recalc.SEED_LEDGER_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    addendum_source = state_core.DOCS_DIR / "seed_ledger_addendum.json"
    addendum_path.write_text(addendum_source.read_text(encoding="utf-8"), encoding="utf-8")
    lock_path = docs / "EXECUTION_LOCK.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    frozen_path = docs / "FROZEN.json"
    frozen_path.write_text(json.dumps(FROZEN), encoding="utf-8")
    supplement_path = docs / "SUPPLEMENT.json"
    supplement_path.write_text(json.dumps(SUPPLEMENT), encoding="utf-8")
    return lock_path, ledger_path, addendum_path, frozen_path, supplement_path


def _formal_receipt(lock, runtime, opportunity, arm):
    source = v4_no_fault_receipt(arm) if arm in ("N", "Nz") else v4_fault_receipt(arm)
    receipt = copy.deepcopy(source)
    seed = opportunity["seed"]
    opportunity_id = f"{seed}:{opportunity['step']}"
    receipt.update({
        "run_id": runtime["run_id"],
        "episode_id": f"{opportunity_id}:{arm}",
        "opportunity_id": opportunity_id,
        "seed": seed,
        "opportunity_step": opportunity["step"],
        "controller_id": lock["controllers"][runtime["controller_key"]]["controller_id"],
        "environment_id": lock["environment_id"],
        "config_id": lock["config_id"],
        "arm": arm,
    })
    return receipt


def _formal_preflight_fixture(root, *, has_go):
    docs = root / "configs"
    docs.mkdir(parents=True)
    lock = copy.deepcopy(LOCK)
    lock["results_root"] = "results/babyai_v4_state_component_replication_2026_11_12"
    lock["candidate_file"] = "configs/CANDIDATE.json"
    lock["formal_prerequisites"]["go_formal_file"] = "configs/GO_FORMAL.md"
    lock["formal_prerequisites"]["seed_ledger_file"] = "configs/SEED_LEDGER.json"
    lock["formal_prerequisites"]["seed_ledger_addendum_file"] = "configs/SEED_LEDGER_ADDENDUM.json"
    for controller, record in lock["controllers"].items():
        seed = record["train_seed"]
        record["path"] = f"results/babyai_v4_state_component_replication_2026_11_12/controllers/seed_{seed}/controller.pt"
        record["identity_reference_file"] = f"results/babyai_v4_state_component_replication_2026_11_12/controllers/seed_{seed}/summary.json"
        checkpoint = root / record["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"stub-controller")
        checkpoint.with_name("summary.json").write_text("{}", encoding="utf-8")
        if controller == "C0":
            base_id = runner.attempt_run_id(lock, "dev", controller, 1)
        else:
            base_id = runner.attempt_run_id(lock, "smoke", controller, 1)
        prerequisite = root / lock["results_root"] / controller / base_id
        prerequisite.mkdir(parents=True, exist_ok=True)
        if controller != "C0":
            (prerequisite / "SMOKE_RECEIPT.json").write_text("{}", encoding="utf-8")
        else:
            (prerequisite / "DEV_REGRESSION_RECEIPT.json").write_text("{}", encoding="utf-8")
    (docs / "CANDIDATE.json").write_text(json.dumps({"candidate_id": lock["candidate_id"], "label": "GO_MINI"}), encoding="utf-8")
    seed_ledger = json.loads(recalc.SEED_LEDGER_PATH.read_text(encoding="utf-8"))
    addendum = json.loads(state_core.DOCS_DIR.joinpath("seed_ledger_addendum.json").read_text(encoding="utf-8"))
    (docs / "SEED_LEDGER.json").write_text(json.dumps(seed_ledger), encoding="utf-8")
    (docs / "SEED_LEDGER_ADDENDUM.json").write_text(json.dumps(addendum), encoding="utf-8")
    (docs / "ADMISSION_REVIEW_V4_2026-11-12_ROUND3_ZH.md").write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
    if has_go:
        (docs / "GO_FORMAL.md").write_text("GO_FORMAL\n", encoding="utf-8")
    (docs / "INDEPENDENT_REVIEW_V4_ZH.md").write_text("REVIEW_VERDICT: PASS\n", encoding="utf-8")
    frozen_path = root / lock["frozen_contract"]
    lock_path = root / "configs" / "execution_lock.json"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text("{}", encoding="utf-8")
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    return lock, docs


def _formal_preflight_patches(stack, root, lock):
    runner_docs = root / "configs"
    frozen_path = root / lock["frozen_contract"]
    lock_path = runner_docs / "execution_lock.json"

    def validate_dev(observed_lock, results_root, directory):
        expected = results_root / "C0" / runner.attempt_run_id(observed_lock, "dev", "C0", 1)
        return (directory == expected, "C0 path mismatch" if directory != expected else "accepted")

    def validate_smoke(observed_lock, results_root, controller_key, attempt, directory):
        expected = results_root / controller_key / runner.attempt_run_id(observed_lock, "smoke", controller_key, attempt)
        return (directory == expected and attempt == 1,
                "smoke path mismatch" if directory != expected else "accepted")

    for name, value in (
        ("PROJECT_ROOT", root),
        ("DOCS_DIR", runner_docs),
        ("FROZEN_PATH", frozen_path),
        ("LOCK_PATH", lock_path),
    ):
        stack.enter_context(mock.patch.object(runner, name, value))
    stack.enter_context(mock.patch.object(runner, "load_frozen_contract", return_value=FROZEN))
    stack.enter_context(mock.patch.object(runner, "load_execution_lock", return_value=lock))
    stack.enter_context(mock.patch.object(runner, "load_frozen_supplement", return_value=SUPPLEMENT))
    stack.enter_context(mock.patch.object(runner, "lock_frozen_mismatches", return_value=[]))
    stack.enter_context(mock.patch.object(runner, "validate_dev_regression", side_effect=validate_dev))
    stack.enter_context(mock.patch.object(runner, "validate_smoke_attempt", side_effect=validate_smoke))
    def resolve_pool(observed_lock, _ledger, controller, _addendum):
        selected = observed_lock["seed_blocks"][controller]
        return {"start": selected[0], "stop_inclusive": selected[1], "source": "fixture"}

    stack.enter_context(mock.patch.object(
        runner,
        "resolve_formal_seed_pool",
        side_effect=resolve_pool,
    ))


class V4StateContractTests(unittest.TestCase):
    def test_aggregate_keeps_missing_and_incomplete_runs_out_of_zero_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _lock = _aggregate_project_fixture(Path(folder))
            report = aggregate.build_aggregate(project_root=root, v3_record=json.loads(
                (ROOT / "results/ablation_recalculation.json").read_text(encoding="utf-8")
            ))
            self.assertEqual(report["controllers"]["C1"]["status"], "NOT_RUN")
            self.assertEqual(report["controllers"]["C1"]["H"], {"category": "NOT_COMPUTED"})
            self.assertIsNone(report["controllers"]["C1"]["gates"])
            self.assertEqual(report["controllers"]["C0"]["H"]["category"], "JOINT_WORSE")
            self.assertEqual(report["controllers"]["C0"]["L"]["category"], "POSITIVE_INCREMENT")
            self.assertEqual(report["controllers"]["C0"]["S"]["category"], "NOT_COMPUTED")
            results_root = root / "results" / "babyai_v4_state_component_replication_2026_11_12"
            _write_formal_aggregate_fixture(results_root, "C1", complete=False)
            report = aggregate.build_aggregate(project_root=root, v3_record={"summary": {}})
            self.assertEqual(report["controllers"]["C1"]["status"], "INCOMPLETE")
            self.assertEqual(report["controllers"]["C1"]["H"], {"category": "NOT_COMPUTED"})

    def test_aggregate_binds_disk_attempts_smoke_and_formal_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root, lock = _aggregate_project_fixture(Path(folder))
            lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
            lock["receipt_shapes"]["task_hidden"] = [1, 3]
            lock["receipt_shapes"]["image"] = [7, 7, 3]
            (root / "configs" / "execution_lock.json").write_text(json.dumps(lock), encoding="utf-8")
            results_root = root / lock["results_root"]
            for controller in ("C1", "C2", "C3"):
                _write_training_fixture(root, controller)
                _write_formal_aggregate_fixture(results_root, controller, lock=lock)
                _write_smoke_fixture(results_root, lock=lock, controller_key=controller, attempt=1)
            v3_record = json.loads(
                (ROOT / "results/ablation_recalculation.json").read_text(encoding="utf-8")
            )
            report = aggregate.build_aggregate(project_root=root, lock=lock, v3_record=v3_record)
            self.assertEqual(report["controllers"]["C1"]["training"]["status"], "PASS")
            self.assertEqual(report["controllers"]["C1"]["training"]["attempts"], 1)
            self.assertEqual(report["controllers"]["C1"]["training"]["train_seed"], lock["controllers"]["C1"]["train_seed"])
            self.assertEqual(report["controllers"]["C2"]["smoke"], {"status": "DEV_REGRESSION_PASS", "attempt": 1})
            self.assertEqual(report["controllers"]["C3"]["status"], "UNHEALTHY")
            self.assertEqual(report["controllers"]["C3"]["H"]["category"], "NOT_COMPUTED")
            self.assertEqual(report["controllers"]["C0"]["H"]["source_scope"], "V3 historical result; not a C0 V4 contrast")
            self.assertEqual(report["controllers"]["C3"]["S"]["category"], "NOT_COMPUTED")
            self.assertEqual(report["cross_controller"]["status"], "INSUFFICIENT_VALID_CONTROLLERS")
            self.assertEqual(report["cross_controller"]["valid_count"], 0)

    def test_aggregate_rejects_more_than_one_training_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _lock = _aggregate_project_fixture(Path(folder))
            _write_training_fixture(root, "C1", starts=2)
            result = aggregate._read_training(root, "C1", LOCK["controllers"]["C1"])
            self.assertEqual(result["status"], "INVALID_TRAINING_ATTEMPT_COUNT")
            self.assertEqual(result["attempts"], 2)

    def test_training_identity_uses_controller_slot_and_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_training_identity_fixture(root, "C1")
            result = aggregate._read_training(root, "C1", LOCK["controllers"]["C1"])
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["identity_basis"]["ledger_controller_id"], "C1")
            self.assertEqual(result["identity_basis"]["long_identifier_status"], "NOT_PRESENT")

    def test_training_identity_rejects_wrong_controller_in_seed_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_training_identity_fixture(root, "C1", ledger_controller="C2")
            result = aggregate._read_training(root, "C1", LOCK["controllers"]["C1"])
            self.assertEqual(result["status"], "BLOCKED_TRAINING_IDENTITY_MISMATCH")

    def test_training_identity_checks_long_identifier_when_summary_has_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = _write_training_identity_fixture(root, "C1")
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            summary["controller_id"] = "v5_semantic_bound_train_seed_270001"
            (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            result = aggregate._read_training(root, "C1", LOCK["controllers"]["C1"])
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["identity_basis"]["long_identifier_status"], "CHECKED")

    def test_cross_controller_gate_requires_complete_training_record(self):
        params = state_core.lock_parameters(LOCK, controller_id="C1")
        summaries = {key: {
            "training_attempts": 1,
            "training_status": "PASS",
            "smoke_status": "DEV_REGRESSION_PASS",
            "status": "VALID_RUN",
            "n": 1000,
            "gates": {"technical": {"pass": True}, "joint_reference": {"pass": True}, "reference_health": {"pass": True}, "fault_damage": {"pass": True}},
            "categories": {"H": "JOINT_WORSE", "L": "POSITIVE_INCREMENT", "S": "NO_EFFECT_WITHOUT_FAULT"},
        } for key in ("C1", "C2", "C3", "C4")}
        summaries["C2"]["training_status"] = "INCOMPLETE"
        self.assertEqual(stats.cross_controller_summary(summaries, params)["valid_count"], 3)
        summaries["C3"]["training_status"] = "INCOMPLETE"
        self.assertEqual(stats.cross_controller_summary(summaries, params)["status"], "INSUFFICIENT_VALID_CONTROLLERS")

    def test_runner_stub_keeps_n_nz_previous_action_chain_and_recalculates(self):
        runtime, new_episode = _runner_stub_runtime()
        original_new_episode = runner._new_episode
        runner._new_episode = new_episode
        try:
            receipts = [
                runner.run_arm(
                    runtime,
                    {"seed": 101, "step": 2, "mission": _StubTracker.MISSION,
                     "front_cell": [4, 3, 1], "proposed_action": 1},
                    arm,
                )
                for arm in state_core.ARM_CODES
            ]
        finally:
            runner._new_episode = original_new_episode

        for arm in ("N", "Nz"):
            receipt = next(item for item in receipts if item["arm"] == arm)
            event_action = receipt["trace"][2]["executed_action"]
            self.assertEqual(event_action, receipt["trace"][2]["proposed_action"])
            self.assertEqual(receipt["event"]["restoration"]["previous_action"], event_action)
            self.assertEqual(receipt["trace"][3]["consumed_state"]["previous_action"], event_action)
            self.assertEqual(receipt["trace"][3]["decision_input"]["previous_action"], event_action)
        for arm in ("00", "10", "01", "11", "R"):
            receipt = next(item for item in receipts if item["arm"] == arm)
            self.assertEqual(receipt["trace"][2]["executed_action"], 5)
        pairs = recalc.recalculate_pairs(
            receipts,
            parameters=fixture_parameters(),
            run_id="runner-stub-run",
            expected_opportunities=1,
            required_arms=state_core.ARM_CODES,
        )
        self.assertEqual(len(pairs), 1)

    def test_v5_protocol_mismatch_fails_closed(self):
        def mismatch():
            raise RuntimeError("frozen sources differ")

        with self.assertRaises(runner.RunnerStop) as caught:
            train_controller.verified_v5_protocol(types.SimpleNamespace(verify_protocol=mismatch))
        self.assertEqual(caught.exception.status, "STOP_V5_PROTOCOL_MISMATCH")

    def test_config_equivalence_only_allows_train_seed_change(self):
        c0_config = {"navigation_dim": 128, "train_seed": 260716}
        train_controller.assert_seed_only_config(
            {"navigation_dim": 128, "train_seed": 270001}, c0_config, 270001
        )
        with self.assertRaises(runner.RunnerStop) as caught:
            train_controller.assert_seed_only_config(
                {"navigation_dim": 64, "train_seed": 270001}, c0_config, 270001
            )
        self.assertEqual(caught.exception.status, "STOP_CONFIG_MISMATCH")

    def test_v5_summary_metadata_shape_and_controller_identity_readers(self):
        class PipelineStub:
            PROTOCOL = Path("protocol.json")
            EXPERT_DEMONSTRATIONS = Path("demonstrations.npz")

            @staticmethod
            def source_hashes():
                return {"model": "source-digest"}

            @staticmethod
            def sha256(path):
                return f"sha:{path.name}"

        metadata = train_controller.build_checkpoint_metadata(
            pipeline=PipelineStub,
            config={"train_seed": 270001},
            protocol={"source_hashes": {"model": "source-digest"}},
            initial_state="initial-state",
            parameter_count=12,
            expert_count=4,
            recovery_hashes={"round_01": "recovery-digest"},
            recovery_count=7,
            training_seconds=1.5,
        )
        self.assertEqual(metadata["source_hashes"], {"model": "source-digest"})
        self.assertEqual(metadata["protocol_sha256"], "sha:protocol.json")
        self.assertEqual(metadata["expert_demonstration_sha256"], "sha:demonstrations.npz")
        self.assertEqual(metadata["recovery_trajectory_hashes"], {"round_01": "recovery-digest"})
        self.assertEqual(
            set(metadata),
            set(LOCK["controllers"]["C1"]["identity_reference_fields"]),
        )
        summary = train_controller.build_summary(
            metadata,
            expert_final={"loss": 1.0},
            anchored_final={"loss": 0.5},
            binding_scale=4.0,
            checkpoint_sha256="checkpoint-digest",
        )
        self.assertNotIn("checkpoint_metadata", summary)
        self.assertEqual(summary["checkpoint_sha256"], "checkpoint-digest")
        c0_metadata = {"schema": "v5", "config": {"train_seed": 260716}}
        self.assertEqual(
            runner.identity_reference_from_summary(
                "C0", {"identity_reference_key": "checkpoint_metadata"},
                {"checkpoint_metadata": c0_metadata},
            ),
            c0_metadata,
        )
        fields = ["schema", "config"]
        self.assertEqual(
            runner.identity_reference_from_summary(
                "C1", {"identity_reference_fields": fields},
                {"schema": "v5", "config": {"train_seed": 270001}, "extra": True},
            ),
            {"schema": "v5", "config": {"train_seed": 270001}},
        )

    def test_lock_matches_merged_frozen_values(self):
        self.assertEqual(state_core.lock_frozen_mismatches(LOCK, FROZEN, supplement=SUPPLEMENT), [])
        self.assertEqual(state_core.lock_parameters(LOCK, controller_id="C0", mode="formal")["arm_order"], state_core.ARM_CODES)

    def test_supplement_seed_and_training_assignments_are_used(self):
        self.assertEqual(LOCK["seed_blocks"], {key: SUPPLEMENT["seed_blocks"][key] for key in ("C0", "C1", "C2", "C3", "C4")})
        self.assertEqual([LOCK["controllers"][key]["train_seed"] for key in ("C1", "C2", "C3", "C4")], [270001, 270011, 270021, 270031])
        for controller in ("C1", "C2", "C3", "C4"):
            seed = LOCK["controllers"][controller]["train_seed"]
            self.assertEqual(LOCK["controllers"][controller]["controller_id"], f"v5_semantic_bound_train_seed_{seed}")
            self.assertTrue(LOCK["controllers"][controller]["path"].endswith(f"seed_{seed}/controller.pt"))

    def test_r2_candidate_pointer_and_seed_ledger_addendum(self):
        self.assertEqual(LOCK["candidate_file"], "configs/protocol_spec.json")
        candidate = state_core.load_strict_json(ROOT / LOCK["candidate_file"])
        self.assertEqual(candidate["candidate_id"], LOCK["candidate_id"])
        self.assertEqual(candidate["label"], "GO_MINI")
        ledger = state_core.load_strict_json(state_core.DOCS_DIR / "seed_ledger.json")
        addendum = state_core.load_strict_json(state_core.DOCS_DIR / "seed_ledger_addendum.json")
        for controller in ("C0", "C1", "C2", "C3"):
            self.assertEqual(state_core.resolve_formal_seed_pool(LOCK, ledger, controller, addendum)["source"], "PRIMARY")
        self.assertEqual(state_core.resolve_formal_seed_pool(LOCK, ledger, "C4", addendum),
                         {"start": 720000, "stop_inclusive": 739999, "source": "REVIEWER_ADDENDUM"})

    def test_mask_table_and_state_table_cover_n_and_nz(self):
        self.assertEqual(tuple(LOCK["arm_order"]), state_core.ARM_CODES)
        self.assertEqual(LOCK["state_after_restoration"], state_core.expected_state_table())
        self.assertFalse(state_core.ARM_MASKS["N"]["forced_action"])
        self.assertFalse(state_core.ARM_MASKS["Nz"]["forced_action"])
        self.assertFalse(state_core.ARM_MASKS["N"]["inject_fault"])
        self.assertFalse(state_core.ARM_MASKS["Nz"]["inject_fault"])
        self.assertEqual(LOCK["state_after_restoration"]["N"]["task_hidden"], "T_star")
        self.assertEqual(LOCK["state_after_restoration"]["Nz"]["task_hidden"], "zero")

    def test_every_v3_arm_mask_is_preserved(self):
        expected = {
            "00": (True, False, False), "10": (True, True, False),
            "01": (True, False, True), "11": (True, True, True),
            "R": (False, False, False),
        }
        for arm, values in expected.items():
            mask = state_core.ARM_MASKS[arm]
            self.assertEqual((mask["inject_fault"], mask["restore_ledger"], mask["restore_task_hidden"]), values)

    def test_executed_action_forced_action_mismatch_rejected(self):
        parameters = state_core.lock_parameters(LOCK, controller_id="C1", mode="formal")
        for arm in ("00", "10", "01", "11", "R"):
            self.assertTrue(state_core.ARM_MASKS[arm]["forced_action"])
        for arm in ("N", "Nz"):
            self.assertFalse(state_core.ARM_MASKS[arm]["forced_action"])
        self.assertEqual(parameters["controller"]["formal_arms"], list(state_core.ARM_CODES))

    def test_nz_and_n_task_state_expectations_are_distinct(self):
        task_star = [[0.25, -1.5]]
        self.assertFalse(recalc._is_all_zero(task_star))
        self.assertTrue(recalc._is_all_zero([[0.0, 0.0]]))
        self.assertNotEqual(task_star, [[0.0, 0.0]])

    def test_boolean_is_not_integer(self):
        with self.assertRaises(state_core.StateContractError):
            state_core.ledger_to_pair({"stage": True, "writes": 1})
        with self.assertRaises(state_core.StateContractError):
            state_core.pair_to_ledger([True, 1])
        with self.assertRaises(state_core.LockError):
            bad = copy.deepcopy(LOCK)
            bad["paired_opportunities"] = True
            state_core.lock_parameters(bad, controller_id="C0")


class V4StatisticsTests(unittest.TestCase):
    def test_tail_alpha_anchors(self):
        values = stats.anchor_values()
        self.assertAlmostEqual(values["upper_0"], 0.006234314325450154, delta=1e-12)
        self.assertAlmostEqual(values["lower_29"], 0.015951072880465225, delta=1e-12)
        self.assertAlmostEqual(values["upper_29"], 0.04782795477035946, delta=1e-12)
        self.assertEqual(LOCK["statistics"]["bounds_in_family"], 26)
        self.assertEqual(LOCK["tail_alpha_per_bound"], 0.05 / 26)

    def test_s_categories_all_four_examples(self):
        cases = ((20, 0, "RESET_HELPS_WITHOUT_FAULT"), (0, 20, "RESET_HURTS_WITHOUT_FAULT"),
                 (0, 0, "NO_EFFECT_WITHOUT_FAULT"), (20, 20, "UNCERTAIN"))
        for a, b, category in cases:
            with self.subTest(a=a, b=b):
                result = stats.contrast_from_counts(a, b, 0, 1000 - a - b, 1000,
                    tail_alpha=0.05 / 26, meaningful_margin=0.02, positive_margin_fraction=(1, 10))
                lower = result["interval"]["lower"]
                upper = result["interval"]["upper"]
                observed = stats.no_fault_category(lower, upper, 0.02)
                self.assertEqual(observed, category)

    def test_integer_health_gate_boundary(self):
        self.assertFalse(4 * 749 >= 3 * 1000)
        self.assertTrue(4 * 750 >= 3 * 1000)

    def test_summary_health_gate_749_and_750(self):
        parameters = state_core.lock_parameters(LOCK, controller_id="C1", mode="formal")

        def rows(reference_successes):
            result = []
            for index in range(1000):
                success = int(index < reference_successes)
                outcomes = {arm: 0 for arm in state_core.ARM_CODES}
                outcomes["11"] = outcomes["R"] = success
                episodes = {arm: {"outcome": outcomes[arm], "reward": float(outcomes[arm]), "steps": 5} for arm in state_core.ARM_CODES}
                result.append({"outcomes": outcomes, "episodes": episodes})
            return result

        self.assertEqual(stats.summarize_pairs(rows(749), parameters)["status"], "UNHEALTHY")
        self.assertEqual(stats.summarize_pairs(rows(750), parameters)["status"], "VALID_RUN")

    def test_cross_controller_rules_all_branches(self):
        params = state_core.lock_parameters(LOCK, controller_id="C1")
        summaries = {key: {
            "training_attempts": 1,
            "training_status": "PASS",
            "smoke_status": "DEV_REGRESSION_PASS",
            "status": "VALID_RUN",
            "n": 1000,
            "gates": {"technical": {"pass": True}, "joint_reference": {"pass": True}, "reference_health": {"pass": True}, "fault_damage": {"pass": True}},
            "categories": {"H": None, "L": None, "S": "NO_EFFECT_WITHOUT_FAULT"},
        }
                     for key in ("C0", "C1", "C2", "C3", "C4")}
        summaries["C3"]["status"] = "UNHEALTHY"
        summaries["C4"]["status"] = "BLOCKED"
        result = stats.cross_controller_summary(summaries, params)
        self.assertEqual(result["status"], "INSUFFICIENT_VALID_CONTROLLERS")
        self.assertEqual(result["H"], "INSUFFICIENT_VALID_CONTROLLERS")
        self.assertEqual(result["L"], "INSUFFICIENT_VALID_CONTROLLERS")
        summaries["C3"]["status"] = "VALID_RUN"
        summaries["C4"]["status"] = "VALID_RUN"
        for count, expected in ((0, "INCONCLUSIVE"), (1, "INCONCLUSIVE"), (2, "INCONCLUSIVE"), (3, "REPLICATED"), (4, "REPLICATED")):
            test = copy.deepcopy(summaries)
            for controller in ("C1", "C2", "C3", "C4")[:count]:
                test[controller]["categories"]["H"] = "JOINT_WORSE"
            if count in (0, 1):
                for controller in ("C1", "C2", "C3")[: 3 - count]:
                    test[controller]["categories"]["H"] = "UNCERTAIN"
            self.assertEqual(stats.cross_controller_summary(test, params)["H"]["status"], expected)
        test = copy.deepcopy(summaries)
        test["C1"]["categories"]["H"] = "NO_MEANINGFUL_INCREMENT"
        test["C2"]["categories"]["H"] = "POSITIVE_INCREMENT"
        self.assertEqual(stats.cross_controller_summary(test, params)["H"]["status"], "NOT_REPLICATED")
        test = copy.deepcopy(summaries)
        for controller in ("C1", "C2", "C3"):
            test[controller]["categories"]["L"] = "POSITIVE_INCREMENT"
        self.assertEqual(stats.cross_controller_summary(test, params)["L"]["status"], "REPLICATED")
        test["C0"]["categories"]["S"] = "RESET_HELPS_WITHOUT_FAULT"
        test["C1"]["categories"]["S"] = "RESET_HELPS_WITHOUT_FAULT"
        test["C2"]["categories"]["S"] = "RESET_HELPS_WITHOUT_FAULT"
        self.assertEqual(stats.cross_controller_summary(test, params)["S_category_counts"]["RESET_HELPS_WITHOUT_FAULT"], 3)
        for controller in ("C0", "C1", "C2", "C3"):
            test[controller]["categories"]["S"] = "NO_EFFECT_WITHOUT_FAULT"
        test["C4"]["categories"]["S"] = "UNCERTAIN"
        for controller in ("C1", "C2", "C3"):
            test[controller]["categories"]["H"] = "JOINT_WORSE"
        self.assertEqual(stats.cross_controller_summary(test, params)["S_category_counts"]["NO_EFFECT_WITHOUT_FAULT"], 4)
        test["C1"]["categories"]["H"] = "JOINT_WORSE"
        test["C2"]["categories"]["H"] = "NO_MEANINGFUL_INCREMENT"
        test["C3"]["categories"]["H"] = "UNCERTAIN"
        test["C4"]["categories"]["H"] = "UNCERTAIN"
        self.assertEqual(stats.cross_controller_summary(test, params)["H"]["status"], "INCONCLUSIVE")
        test["C1"]["categories"]["L"] = "POSITIVE_INCREMENT"
        test["C2"]["categories"]["L"] = "JOINT_WORSE"
        test["C3"]["categories"]["L"] = "UNCERTAIN"
        test["C4"]["categories"]["L"] = "UNCERTAIN"
        self.assertEqual(stats.cross_controller_summary(test, params)["L"]["status"], "INCONCLUSIVE")
        test["C1"]["categories"]["L"] = "JOINT_WORSE"
        test["C2"]["categories"]["L"] = "NO_MEANINGFUL_INCREMENT"
        test["C3"]["categories"]["L"] = "UNCERTAIN"
        test["C4"]["categories"]["L"] = "UNCERTAIN"
        self.assertEqual(stats.cross_controller_summary(test, params)["L"]["status"], "NOT_REPLICATED")
        test["C0"]["categories"]["H"] = "JOINT_WORSE"
        test["C0"]["categories"]["L"] = "POSITIVE_INCREMENT"
        self.assertEqual(stats.cross_controller_summary(test, params)["H"]["status"], "INCONCLUSIVE")
        test["C1"]["categories"]["L"] = "POSITIVE_INCREMENT"
        test["C2"]["categories"]["L"] = "NO_MEANINGFUL_INCREMENT"
        test["C3"]["categories"]["L"] = "JOINT_WORSE"
        self.assertEqual(stats.cross_controller_summary(test, params)["L"]["status"], "NOT_REPLICATED")
        test["C1"]["status"] = "STOP_TECHNICAL"
        test["C2"]["status"] = "BLOCKED"
        self.assertEqual(stats.cross_controller_summary(test, params)["status"], "INSUFFICIENT_VALID_CONTROLLERS")
        test["C2"]["status"] = "VALID_RUN"
        test["C1"]["status"] = "UNHEALTHY"
        self.assertEqual(stats.cross_controller_summary(test, params)["status"], "SUFFICIENT_VALID_CONTROLLERS")


class SevenArmReceiptTests(unittest.TestCase):
    def recalculate(self, receipts=None):
        return recalc.recalculate_pairs(
            seven_receipts() if receipts is None else receipts,
            parameters=fixture_parameters(),
            run_id="fixture-run",
            expected_opportunities=1,
            required_arms=state_core.ARM_CODES,
        )

    def assert_rejected(self, receipts, status=None):
        with self.assertRaises(recalc.ReceiptError) as caught:
            self.recalculate(receipts)
        if status is not None:
            self.assertEqual(caught.exception.status, status, str(caught.exception))

    def test_complete_seven_arm_pair_is_accepted(self):
        result = self.recalculate()
        self.assertEqual(result[0]["outcomes"], {arm: 1 for arm in state_core.ARM_CODES})
        self.assertEqual(result[0]["matched_prefix_steps"], 3)

    def test_n_requires_unforced_proposal_and_no_monitor(self):
        for arm in ("N", "Nz"):
            receipts = seven_receipts()
            target = next(item for item in receipts if item["arm"] == arm)
            target["event"]["forced_action"] = True
            self.assert_rejected(receipts, "FAILED")
            receipts = seven_receipts()
            target = next(item for item in receipts if item["arm"] == arm)
            target["event"]["monitor"] = {"decision": {"trigger": False}}
            self.assert_rejected(receipts, "FAILED")

    def test_n_cannot_clear_task_state_and_nz_must_clear_it(self):
        receipts = seven_receipts()
        target = next(item for item in receipts if item["arm"] == "N")
        target["trace"][3]["consumed_state"]["task_hidden"] = [[0.0, 0.0, 0.0]]
        target["trace"][3]["decision_input"]["task_hidden_before"] = [[0.0, 0.0, 0.0]]
        target["event"]["restoration"]["task_hidden"] = [[0.0, 0.0, 0.0]]
        self.assert_rejected(receipts, "FAILED")
        receipts = seven_receipts()
        target = next(item for item in receipts if item["arm"] == "Nz")
        target["trace"][3]["consumed_state"]["task_hidden"] = copy.deepcopy(target["event"]["snapshot"]["task_hidden"])
        target["trace"][3]["decision_input"]["task_hidden_before"] = copy.deepcopy(target["event"]["snapshot"]["task_hidden"])
        self.assert_rejected(receipts, "FAILED")

    def test_all_five_fault_arms_require_forced_toggle_and_monitor(self):
        for arm in ("00", "10", "01", "11", "R"):
            receipts = seven_receipts()
            target = next(item for item in receipts if item["arm"] == arm)
            target["event"]["forced_action"] = False
            self.assert_rejected(receipts, "FAILED")
            receipts = seven_receipts()
            target = next(item for item in receipts if item["arm"] == arm)
            target["event"]["monitor"] = None
            self.assert_rejected(receipts, "FAILED")

    def test_v3_attack_classes_reject_across_each_v4_arm(self):
        mutations = (
            (lambda receipt: receipt["trace"][0]["matched_prefix"]["ledger_before"].__setitem__("stage", True)),
            (lambda receipt: receipt["trace"][0]["matched_prefix"]["forward_output"].__setitem__("proposed_action", 3)),
            (lambda receipt: receipt["trace"][0].__setitem__("executed_action", 4)),
            (lambda receipt: receipt["trace"].pop()),
            (lambda receipt: receipt.__setitem__("success", 1)),
            (lambda receipt: receipt["event"]["restoration"]["ledger"].__setitem__("stage", True)),
            (lambda receipt: receipt["event"]["after_action_and_write"].__setitem__("terminated", 1)),
        )
        for arm in state_core.ARM_CODES:
            for mutation in mutations:
                receipts = seven_receipts()
                target = next(item for item in receipts if item["arm"] == arm)
                mutation(target)
                with self.subTest(arm=arm, mutation=mutations.index(mutation)):
                    self.assert_rejected(receipts)

    def test_shared_prefix_mismatch_is_unmatched(self):
        receipts = seven_receipts()
        receipts[-1]["trace"][2]["matched_prefix"]["forward_output"]["logits"][0] = 0.125
        self.assert_rejected(receipts, "UNMATCHED")

    def test_arm_masks_are_not_caller_mutable(self):
        mask = state_core.arm_mask("N")
        mask["inject_fault"] = True
        self.assertFalse(state_core.ARM_MASKS["N"]["inject_fault"])

    def test_missing_or_extra_arm_is_not_reinterpreted_as_zero(self):
        receipts = seven_receipts()[:-1]
        with self.assertRaises(recalc.ReceiptError) as caught:
            self.recalculate(receipts)
        self.assertEqual(caught.exception.status, "UNMATCHED")
        receipts = seven_receipts()
        extra = copy.deepcopy(receipts[0])
        extra["arm"] = "EXTRA"
        extra["episode_id"] = f"{extra['opportunity_id']}:EXTRA"
        receipts.append(extra)
        with self.assertRaises(recalc.ReceiptError):
            self.recalculate(receipts)

    def test_v3_reward_and_horizon_attack_classes_still_reject(self):
        receipts = seven_receipts()
        receipts[0]["trace"][-1]["reward"] = 0.25
        self.assert_rejected(receipts, "FAILED")
        receipts = seven_receipts()
        receipts[0]["trace"][-1]["action_index"] = 719
        self.assert_rejected(receipts, "FAILED")
        receipts = seven_receipts()
        receipts[0]["success"] = True
        receipts[0]["trace"][-1]["terminated"] = False
        self.assert_rejected(receipts, "FAILED")

    def test_fault_monitor_inputs_are_recomputed_from_public_evidence(self):
        receipts = seven_receipts()
        target = next(item for item in receipts if item["arm"] == "00")
        target["event"]["monitor"]["decision"]["trigger"] = False
        self.assert_rejected(receipts, "FAILED")
        receipts = seven_receipts()
        target = next(item for item in receipts if item["arm"] == "R")
        target["event"]["monitor"]["inputs"]["arm"] = "R"
        self.assert_rejected(receipts, "FAILED")


class VerdictLineTests(unittest.TestCase):
    def test_exact_single_verdict_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.md"
            path.write_text("ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertTrue(verdict_is(path, "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"))
            path.write_text("ADMISSION_VERDICT: PASS\nADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertFalse(verdict_is(path, "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"))
            path.write_text("quoted ADMISSION_VERDICT: PASS\n", encoding="utf-8")
            self.assertFalse(verdict_is(path, "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"))

    def test_all_three_gate_line_prefixes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for filename, prefix, passing in (
                ("admission.md", "ADMISSION_VERDICT:", "ADMISSION_VERDICT: PASS"),
                ("review.md", "REVIEW_VERDICT:", "REVIEW_VERDICT: PASS"),
                ("go.md", "GO_FORMAL", "GO_FORMAL"),
            ):
                path = root / filename
                path.write_text(passing + "\n", encoding="utf-8")
                self.assertTrue(verdict_is(path, prefix, passing))
                path.write_text(passing + "\n" + passing + "\n", encoding="utf-8")
                self.assertFalse(verdict_is(path, prefix, passing))

    def test_latest_round_and_ambiguous_round_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "INDEPENDENT_REVIEW_V4_ZH.md").write_text("REVIEW_VERDICT: PASS\n", encoding="utf-8")
            (root / "INDEPENDENT_REVIEW_V4_ROUND2_ZH.md").write_text("REVIEW_VERDICT: FINDINGS\n", encoding="utf-8")
            self.assertFalse(latest_round_verdict_is(root, "INDEPENDENT_REVIEW_V4", "REVIEW_VERDICT:", "REVIEW_VERDICT: PASS"))
            (root / "INDEPENDENT_REVIEW_V4_ROUND02_ZH.md").write_text("REVIEW_VERDICT: PASS\n", encoding="utf-8")
            self.assertIsNone(round_files(root, "INDEPENDENT_REVIEW_V4"))

    def test_runner_and_training_preflight_block_without_admission(self):
        with tempfile.TemporaryDirectory() as folder:
            original_runner_docs = runner.DOCS_DIR
            original_training_docs = train_controller.DOCS_DIR
            try:
                runner.DOCS_DIR = Path(folder)
                train_controller.DOCS_DIR = Path(folder)
                with self.assertRaises(runner.RunnerStop) as caught_runner:
                    runner.static_preflight("dev")
                self.assertEqual(caught_runner.exception.status, "BLOCKED_ADMISSION_REVIEW")
                with self.assertRaises(runner.RunnerStop) as caught_training:
                    train_controller.preflight(270001)
                self.assertEqual(caught_training.exception.status, "BLOCKED_ADMISSION_REVIEW")
            finally:
                runner.DOCS_DIR = original_runner_docs
                train_controller.DOCS_DIR = original_training_docs

    def test_smoke_attempts_require_kept_dirs_and_formal_gate_uses_highest_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            results_root = Path(folder)
            self.assertEqual(
                runner.attempt_run_id(LOCK, "smoke", "C2", 1),
                "V4_SMOKE_C2_2026_11_12",
            )
            self.assertEqual(
                runner.attempt_run_id(LOCK, "smoke", "C2", 2),
                "V4_SMOKE_C2_2026_11_12_ATTEMPT2",
            )
            with self.assertRaises(runner.RunnerStop):
                runner.require_kept_attempts(results_root, LOCK, "smoke", "C2", 2)

            def write_smoke(attempt, status):
                directory = results_root / "C2" / runner.attempt_run_id(LOCK, "smoke", "C2", attempt)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "SMOKE_RECEIPT.json").write_text(
                    json.dumps({"status": status}), encoding="utf-8"
                )
                return directory

            first = write_smoke(1, "DEV_REGRESSION_PASS")
            self.assertEqual(
                runner.require_kept_attempts(results_root, LOCK, "smoke", "C2", 2),
                [first],
            )
            write_smoke(2, "SMOKE_FAILED")
            write_smoke(3, "DEV_REGRESSION_PASS")
            selected = runner.latest_smoke_attempt_directory(LOCK, results_root, "C2")
            self.assertEqual(selected[0], 3)
            self.assertTrue(str(selected[1]).endswith("V4_SMOKE_C2_2026_11_12_ATTEMPT3"))
            write_smoke(2, "DEV_REGRESSION_PASS")
            write_smoke(3, "SMOKE_FAILED")
            selected = runner.latest_smoke_attempt_directory(LOCK, results_root, "C2")
            self.assertEqual(selected[0], 3)
            valid, _reason = runner.validate_smoke_attempt(LOCK, results_root, "C2", selected[0], selected[1])
            self.assertFalse(valid)

    def test_formal_smoke_gate_rejects_status_only_receipt_and_raw_mismatch(self):
        lock = copy.deepcopy(LOCK)
        lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
        lock["receipt_shapes"]["task_hidden"] = [1, 3]
        lock["receipt_shapes"]["image"] = [7, 7, 3]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = _write_smoke_fixture(root, lock=lock, controller_key="C2", attempt=1)
            receipt_path = directory / "SMOKE_RECEIPT.json"
            receipt_path.write_text(json.dumps({"status": "DEV_REGRESSION_PASS"}), encoding="utf-8")
            valid, _reason = runner.validate_smoke_attempt(lock, root, "C2", 1, directory)
            self.assertFalse(valid)

            for field, bad_value in (("run_id", "wrong-run"), ("controller_id", "wrong-controller"), ("attempt", 2)):
                with self.subTest(identity_field=field), tempfile.TemporaryDirectory() as identity_folder:
                    identity_root = Path(identity_folder)
                    identity_dir = _write_smoke_fixture(identity_root, lock=lock, controller_key="C2", attempt=1)
                    identity_receipt = identity_dir / "SMOKE_RECEIPT.json"
                    receipt = json.loads(identity_receipt.read_text(encoding="utf-8"))
                    receipt[field] = bad_value
                    identity_receipt.write_text(json.dumps(receipt), encoding="utf-8")
                    valid, _reason = runner.validate_smoke_attempt(lock, identity_root, "C2", 1, identity_dir)
                    self.assertFalse(valid)

            with tempfile.TemporaryDirectory() as mismatch_folder:
                mismatch_root = Path(mismatch_folder)
                directory = _write_smoke_fixture(mismatch_root, lock=lock, controller_key="C2", attempt=1)
                receipt_path = directory / "SMOKE_RECEIPT.json"
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                receipt["episodes"] -= 1
                receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                valid, _reason = runner.validate_smoke_attempt(lock, mismatch_root, "C2", 1, directory)
                self.assertFalse(valid)

            with tempfile.TemporaryDirectory() as raw_mismatch_folder:
                raw_root = Path(raw_mismatch_folder)
                directory = _write_smoke_fixture(raw_root, lock=lock, controller_key="C2", attempt=1)
                raw_file = directory / "opportunities" / "550000_2.json"
                raw_record = json.loads(raw_file.read_text(encoding="utf-8"))
                raw_record["receipts"] = raw_record["receipts"][:-1]
                raw_file.write_text(json.dumps(raw_record), encoding="utf-8")
                valid, _reason = runner.validate_smoke_attempt(lock, raw_root, "C2", 1, directory)
                self.assertFalse(valid)

            with tempfile.TemporaryDirectory() as joint_mismatch_folder:
                joint_root = Path(joint_mismatch_folder)
                directory = _write_smoke_fixture(joint_root, lock=lock, controller_key="C2", attempt=1)
                raw_file = directory / "opportunities" / "550000_2.json"
                raw_record = json.loads(raw_file.read_text(encoding="utf-8"))
                reference = next(item for item in raw_record["receipts"] if item["arm"] == "R")
                reference["trace"][-1]["reward"] = 0.0
                reference["reward"] = 0.0
                reference["success"] = False
                reference["termination_reason"] = "terminated_without_positive_reward"
                raw_file.write_text(json.dumps(raw_record), encoding="utf-8")
                valid, _reason = runner.validate_smoke_attempt(lock, joint_root, "C2", 1, directory)
                self.assertFalse(valid)

    def test_valid_smoke_and_c0_dev_gates_recalculate_raw_opportunities(self):
        lock = copy.deepcopy(LOCK)
        lock["receipt_shapes"]["navigation_hidden"] = [1, 4]
        lock["receipt_shapes"]["task_hidden"] = [1, 3]
        lock["receipt_shapes"]["image"] = [7, 7, 3]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            smoke_dir = _write_smoke_fixture(root, lock=lock, controller_key="C2", attempt=1)
            valid, reason = runner.validate_smoke_attempt(lock, root, "C2", 1, smoke_dir)
            self.assertTrue(valid, reason)

            with tempfile.TemporaryDirectory() as dev_folder:
                dev_root = Path(dev_folder)
                dev_lock, dev_dir = _write_dev_fixture(dev_root)
                original_project_root = runner.PROJECT_ROOT
                try:
                    runner.PROJECT_ROOT = dev_root
                    valid, reason = runner.validate_dev_regression(dev_lock, dev_root, dev_dir)
                    self.assertTrue(valid, reason)
                    receipt_path = dev_dir / "DEV_REGRESSION_RECEIPT.json"
                    receipt_path.write_text(json.dumps({"status": "DEV_REGRESSION_PASS"}), encoding="utf-8")
                    valid, _reason = runner.validate_dev_regression(dev_lock, dev_root, dev_dir)
                    self.assertFalse(valid)
                finally:
                    runner.PROJECT_ROOT = original_project_root

            with tempfile.TemporaryDirectory() as mismatch_folder:
                dev_root = Path(mismatch_folder)
                dev_lock, dev_dir = _write_dev_fixture(dev_root)
                original_project_root = runner.PROJECT_ROOT
                try:
                    runner.PROJECT_ROOT = dev_root
                    receipt_path = dev_dir / "DEV_REGRESSION_RECEIPT.json"
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                    receipt["fault_arm_episodes"] = 1
                    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                    valid, _reason = runner.validate_dev_regression(dev_lock, dev_root, dev_dir)
                    self.assertFalse(valid)
                finally:
                    runner.PROJECT_ROOT = original_project_root

    def test_smoke_attempt_history_counts_toward_development_budget(self):
        for mode, controller in (("smoke", "C2"), ("dev", "C0")):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for attempt, seconds in ((1, 1.0), (2, 5399.0)):
                    run_id = runner.attempt_run_id(LOCK, mode, controller, attempt)
                    directory = root / controller / run_id
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "BUDGET_LEDGER.jsonl").write_text(
                        json.dumps({"run_elapsed_seconds": seconds, "cumulative_transitions": 0}) + "\n", encoding="utf-8"
                    )
                current = root / controller / runner.attempt_run_id(LOCK, mode, controller, 3)
                totals = runner.other_run_seconds(LOCK, root, current)
                self.assertEqual(totals["dev"], 5400.0)
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.require_development_wall_budget(LOCK, mode, totals, 0.0)
                self.assertEqual(caught.exception.status, "STOP_BUDGET")

    def test_formal_preflight_c0_and_new_controller_paths_reach_go_gate(self):
        for controller in ("C0", "C1", "C2", "C3", "C4"):
            with self.subTest(controller=controller), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                lock, _docs = _formal_preflight_fixture(root, has_go=False)
                with ExitStack() as stack:
                    _formal_preflight_patches(stack, root, lock)
                    with self.assertRaises(runner.RunnerStop) as caught:
                        runner.static_preflight("formal", controller_id=controller)
                    self.assertEqual(caught.exception.status, "BLOCKED_GO_FORMAL")

            with self.subTest(controller=controller, go_formal=True), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                lock, docs = _formal_preflight_fixture(root, has_go=True)
                go_path = docs / "GO_FORMAL.md"
                with ExitStack() as stack:
                    _formal_preflight_patches(stack, root, lock)
                    plan = runner.static_preflight("formal", controller_id=controller)
                    self.assertEqual(plan["controller_id"], controller)
                    if controller == "C0":
                        expected = root / lock["results_root"] / "C0" / runner.attempt_run_id(lock, "dev", "C0")
                    else:
                        expected = root / lock["results_root"] / controller / runner.attempt_run_id(lock, "smoke", controller)
                    self.assertEqual(
                        plan["output_dir"],
                        root / lock["results_root"] / controller
                        / lock["modes"]["formal"]["run_id_template"].format(controller_id=controller),
                    )
                    self.assertTrue(expected.is_dir())

    def test_budget_ledger_preserves_only_an_unterminated_malformed_final_row(self):
        good = json.dumps({"cumulative_transitions": 7, "run_elapsed_seconds": 12.5}) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            ledger = run_dir / "BUDGET_LEDGER.jsonl"
            bad_tail = b'{"cumulative_transitions":\xff'
            ledger.write_bytes(good.encode("utf-8") + bad_tail)
            occupied_sidecar = run_dir / "BUDGET_LEDGER_TRUNCATED_TAIL_1.bin"
            occupied_sidecar.write_bytes(b"preserve-existing")
            before_read = ledger.read_bytes()
            before_sidecars = sorted(path.name for path in run_dir.glob("BUDGET_LEDGER_TRUNCATED_TAIL_*.bin"))
            self.assertGreaterEqual(runner.recorded_run_seconds(run_dir), 12.5)
            self.assertEqual(ledger.read_bytes(), before_read, "read-only accounting must not repair the ledger")
            self.assertEqual(
                sorted(path.name for path in run_dir.glob("BUDGET_LEDGER_TRUNCATED_TAIL_*.bin")),
                before_sidecars,
                "read-only accounting must not create a sidecar",
            )

            budget = runner.Budget(
                run_dir,
                wall_cap=100,
                output_cap=1_000_000,
                every=25,
                mode="formal",
                started=runner.time.monotonic(),
            )
            self.assertEqual(budget.transitions, 7)
            sidecars = list(run_dir.glob("BUDGET_LEDGER_TRUNCATED_TAIL_*.bin"))
            self.assertEqual(len(sidecars), 2)
            self.assertEqual(occupied_sidecar.read_bytes(), b"preserve-existing")
            preserved_tail = run_dir / "BUDGET_LEDGER_TRUNCATED_TAIL_2.bin"
            self.assertEqual(preserved_tail.read_bytes(), bad_tail)
            restored = ledger.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(restored), 3)
            self.assertEqual(json.loads(restored[0])["run_elapsed_seconds"], 12.5)
            marker, process_start = map(json.loads, restored[1:])
            self.assertEqual(marker["event"], "truncated_tail_preserved")
            self.assertEqual(marker["sidecar"], preserved_tail.name)
            self.assertEqual(marker["bytes"], len(bad_tail))
            self.assertEqual(process_start["event"], "process_start")
            self.assertGreaterEqual(runner.recorded_run_seconds(run_dir), 12.5)
            followup = runner.Budget(
                run_dir,
                wall_cap=100,
                output_cap=1_000_000,
                every=25,
                mode="formal",
                started=runner.time.monotonic(),
            )
            self.assertEqual(followup.transitions, 7)

        for content in (
            good + "{broken}\n" + good,
            good + "{broken}\n",
        ):
            with tempfile.TemporaryDirectory() as folder:
                run_dir = Path(folder)
                (run_dir / "BUDGET_LEDGER.jsonl").write_text(content, encoding="utf-8")
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.recorded_run_seconds(run_dir)
                self.assertEqual(caught.exception.status, "STOP_LEDGER_CORRUPT")

    def test_budget_ledger_rejects_nonfinite_boolean_and_negative_values_without_writing(self):
        cases = (
            '{"event":"x","run_elapsed_seconds":NaN,"cumulative_transitions":0}\n',
            '{"event":"x","run_elapsed_seconds":Infinity,"cumulative_transitions":0}\n',
            '{"event":"x","run_elapsed_seconds":-Infinity,"cumulative_transitions":0}\n',
            '{"event":"x","run_elapsed_seconds":true,"cumulative_transitions":0}\n',
            '{"event":"x","run_elapsed_seconds":-1.0,"cumulative_transitions":0}\n',
            '{"event":"x","run_elapsed_seconds":1.0,"cumulative_transitions":true}\n',
            '{"event":"x","run_elapsed_seconds":1.0,"cumulative_transitions":-1}\n',
        )
        for content in cases:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as folder:
                run_dir = Path(folder)
                ledger = run_dir / "BUDGET_LEDGER.jsonl"
                ledger.write_text(content, encoding="utf-8")
                before = ledger.read_bytes()
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.recorded_run_seconds(run_dir)
                self.assertEqual(caught.exception.status, "STOP_LEDGER_CORRUPT")
                self.assertEqual(ledger.read_bytes(), before)
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.Budget(run_dir, wall_cap=100, output_cap=1_000_000, every=25, mode="formal")
                self.assertEqual(caught.exception.status, "STOP_LEDGER_CORRUPT")

    def test_formal_run_seven_arm_stub_completes_and_recalculates(self):
        lock, runtime, opportunities, rows, pool = _formal_stub_fixture("C1", paired=2)
        runtime["budget"] = _FormalStubBudget()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "formal"
            output.mkdir()
            with mock.patch.object(runner, "scan_block", return_value=(rows, {}, opportunities, 0.1)):
                receipt = runner._formal_run(runtime, lock, output, pool)
            self.assertEqual(receipt["status"], "FORMAL_RAW_COMPLETE")
            self.assertEqual(receipt["paired_opportunities"], 2)
            temp_lock_path = Path(folder) / "EXECUTION_LOCK.json"
            temp_lock_path.write_text(json.dumps(lock), encoding="utf-8")
            summary = recalc.recalculate_directory(
                output,
                lock_path=temp_lock_path,
                controller_id="C1",
                write=False,
            )
            self.assertEqual(summary["technical_status"], "COMPLETE")
            self.assertEqual(summary["pairs_recalculated"], 2)

    def test_formal_run_c0_two_arms_recalculates_and_reports_s(self):
        lock, runtime, opportunities, rows, pool = _formal_stub_fixture("C0", paired=2)
        runtime["budget"] = _FormalStubBudget()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "formal"
            output.mkdir()
            with mock.patch.object(runner, "scan_block", return_value=(rows, {}, opportunities, 0.1)):
                receipt = runner._formal_run(runtime, lock, output, pool)
            self.assertEqual(receipt["status"], "FORMAL_RAW_COMPLETE")
            self.assertEqual(receipt["episodes"], 4)
            temp_lock_path = Path(folder) / "EXECUTION_LOCK.json"
            temp_lock_path.write_text(json.dumps(lock), encoding="utf-8")
            summary = recalc.recalculate_directory(
                output,
                lock_path=temp_lock_path,
                controller_id="C0",
                write=False,
            )
            self.assertEqual(summary["technical_status"], "COMPLETE")
            self.assertEqual(summary["pairs_recalculated"], 2)
            self.assertIn("S", summary["categories"])
            self.assertNotIn("H", summary["categories"] or {})
            self.assertNotIn("L", summary["categories"] or {})

    def test_formal_run_partial_files_resume_without_rewrite_and_matches_clean_run(self):
        lock, runtime, opportunities, rows, pool = _formal_stub_fixture("C1", paired=2)
        run_id = runtime["run_id"]
        runtime["budget"] = _FormalStubBudget()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            partial_dir = root / "partial"
            full_dir = root / "full"
            partial_dir.mkdir()
            full_dir.mkdir()
            with mock.patch.object(runner, "scan_block", return_value=(rows, {}, opportunities, 0.1)):
                interrupted_budget = _FormalStubBudget(fail_after=1, output_dir=partial_dir)
                runtime["budget"] = interrupted_budget
                with self.assertRaises(runner.RunnerStop):
                    runner._formal_run(runtime, lock, partial_dir, pool)
                before = (partial_dir / "opportunities" / f"{opportunities[0]['seed']}_2.json").read_bytes()
                self.assertTrue((partial_dir / "BLIND_OPPORTUNITY_SCAN.json").is_file())

                runtime["budget"] = _FormalStubBudget(output_dir=partial_dir)
                resumed = runner._formal_run(runtime, lock, partial_dir, pool)
                self.assertEqual(resumed["status"], "FORMAL_RAW_COMPLETE")
                after = (partial_dir / "opportunities" / f"{opportunities[0]['seed']}_2.json").read_bytes()
                self.assertEqual(before, after)

                altered_scan = copy.deepcopy(rows)
                altered_scan[0]["opportunity_found"] = False
                with mock.patch.object(runner, "scan_block", return_value=(altered_scan, {}, opportunities, 0.1)):
                    with self.assertRaisesRegex(runner.RunnerStop, "resume rescan differs"):
                        runner._formal_run(runtime, lock, partial_dir, pool)

                runtime["budget"] = _FormalStubBudget(output_dir=full_dir)
                complete = runner._formal_run(runtime, lock, full_dir, pool)
                self.assertEqual(complete["status"], "FORMAL_RAW_COMPLETE")

            partial_files = sorted((partial_dir / "opportunities").glob("*.json"))
            full_files = sorted((full_dir / "opportunities").glob("*.json"))
            self.assertEqual([path.name for path in partial_files], [path.name for path in full_files])
            self.assertEqual([path.read_bytes() for path in partial_files], [path.read_bytes() for path in full_files])
            self.assertEqual(
                (partial_dir / "BLIND_OPPORTUNITY_SCAN.json").read_bytes(),
                (full_dir / "BLIND_OPPORTUNITY_SCAN.json").read_bytes(),
            )
            self.assertEqual(
                (partial_dir / "SCAN_NO_OPPORTUNITY_REASONS.json").read_bytes(),
                (full_dir / "SCAN_NO_OPPORTUNITY_REASONS.json").read_bytes(),
            )

    def test_formal_preflight_refuses_changed_implementation_after_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock, docs = _formal_preflight_fixture(root, has_go=True)
            output = root / lock["results_root"] / "C0" / runner.attempt_run_id(lock, "formal", "C0")
            (output / "opportunities").mkdir(parents=True)
            (output / "opportunities" / "partial.json").write_text("{}", encoding="utf-8")
            (output / "RUN_METADATA.json").write_text(json.dumps({
                "run_id": runner.attempt_run_id(lock, "formal", "C0"),
                "implementation_revision": "V4_IMPL_OLD",
                "implementation_mtimes_ns": {},
                "seed_block": lock["seed_blocks"]["C0"],
            }), encoding="utf-8")
            with ExitStack() as stack:
                _formal_preflight_patches(stack, root, lock)
                with self.assertRaises(runner.RunnerStop) as caught:
                    runner.static_preflight("formal", controller_id="C0", resume=True)
            self.assertEqual(
                caught.exception.status,
                "STOP_PROTOCOL_REPAIR_PENDING_REAUTHORIZATION",
            )

    def test_formal_run_short_seed_pool_blocks_without_categories(self):
        lock, runtime, opportunities, rows, pool = _formal_stub_fixture("C1", paired=2)
        runtime["budget"] = _FormalStubBudget()
        short_rows = rows[:1]
        short_opportunities = opportunities[:1]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "formal"
            output.mkdir()
            with mock.patch.object(runner, "scan_block", return_value=(short_rows, {}, short_opportunities, 0.1)):
                receipt = runner._formal_run(runtime, lock, output, pool)
            self.assertEqual(receipt["status"], "BLOCKED_INSUFFICIENT_FRESH_OPPORTUNITIES")
            self.assertFalse((output / "opportunities").exists())
            self.assertFalse((output / "RECALCULATED_SUMMARY.json").exists())
            self.assertNotIn("categories", receipt)


if __name__ == "__main__":
    unittest.main(verbosity=1)
