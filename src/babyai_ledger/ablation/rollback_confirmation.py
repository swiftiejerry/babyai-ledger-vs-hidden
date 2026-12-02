"""Bounded task-success confirmation for observation-grounded selective rollback."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RUN_ID = "BABYAI_SELECTIVE_ROLLBACK_TASK_SUCCESS_CONFIRMATION_2026_11_02_V2"
OUTPUT_RELATIVE = Path(
    "results/babyai_vspr_broute/OBSERVATION_GROUNDED_ROLLBACK_TASK_SUCCESS_2026_11_02_V2"
)
CHECKPOINT_RELATIVE = Path(
    "results/semantic_subgoal_memory_v5/checkpoints/semantic_bound/controller.pt"
)
SEEDS = tuple(range(550000, 550512))
MAX_OPPORTUNITIES = 48
ARMS = (
    "invalid_write_auto_selective",
    "invalid_write_monitor_log_only",
    "invalid_write_full_state_zero",
    "no_write_control_auto_monitor",
    "invalid_action_correct_tracker",
)
WALL_CLOCK_LIMIT_SECONDS = 7200
OUTPUT_LIMIT_BYTES = 524_288_000
MAX_STEPS = 720

COLOR_RE = re.compile(
    r"^open the (\w+) door, then open the (\w+) door, then open the (\w+) door$"
)
DOOR_OBJECT_INDEX = 4
DOOR_CLOSED_STATE = 1
FRONT_CELL = (3, 5)
TOGGLE_ACTION = 5
START_ACTION = 7


def parse_three_subgoals(mission: str) -> tuple[str, str, str]:
    match = COLOR_RE.fullmatch(mission.strip().lower())
    if not match:
        raise ValueError(f"unsupported three-stage mission: {mission!r}")
    return match.group(1), match.group(2), match.group(3)


def visible_valid_toggle(observation: dict, action: int, target_color: str) -> bool:
    if int(action) != TOGGLE_ACTION:
        return False
    image = np.asarray(observation["image"])
    obj, color_index, state = [int(value) for value in image[FRONT_CELL]]
    from babyai_ledger.memory.base.subgoals import COLOR_TO_INDEX

    return (
        obj == DOOR_OBJECT_INDEX
        and color_index == COLOR_TO_INDEX[target_color]
        and state == DOOR_CLOSED_STATE
    )


def front_closed_distractor(observation: dict, subgoals: tuple[str, ...]) -> list[int] | None:
    image = np.asarray(observation["image"])
    front = [int(value) for value in image[FRONT_CELL]]
    if front[0] != DOOR_OBJECT_INDEX or front[2] != DOOR_CLOSED_STATE:
        return None
    from babyai_ledger.memory.base.subgoals import COLORS

    if not 0 <= front[1] < len(COLORS):
        return None
    if COLORS[front[1]] in subgoals:
        return None
    return front


def _zeros_like(value):
    if hasattr(value, "new_zeros"):
        import torch

        return torch.zeros_like(value)
    return np.zeros_like(value)


def apply_operator(operator: str, tracker, hidden, snapshot):
    """Apply an operator after the monitor has made its label-independent decision."""
    if operator == "none":
        return hidden
    if operator == "selective_rollback":
        tracker.stage = int(snapshot["stage"])
        tracker.writes = int(snapshot["writes"])
        return tuple(value.clone() if hasattr(value, "clone") else value.copy() for value in snapshot["hidden"])
    if operator == "full_state_zero":
        tracker.stage = 0
        tracker.writes = 0
        return (_zeros_like(hidden[0]), _zeros_like(hidden[1]))
    raise ValueError(f"unsupported operator: {operator}")


class ThreeOpenVerifier:
    """BabyAI-style verifier for three ordered OpenInstr subgoals."""

    def __init__(self, instructions):
        self.instructions = tuple(instructions)
        if len(self.instructions) != 3:
            raise ValueError("three instructions required")
        self.index = 0

    def surface(self, env):
        return ", then ".join(item.surface(env) for item in self.instructions)

    def reset_verifier(self, env):
        self.index = 0
        for item in self.instructions:
            item.reset_verifier(env)

    def update_objs_poss(self):
        for item in self.instructions:
            item.update_objs_poss()

    def verify(self, action):
        result = self.instructions[self.index].verify(action)
        if result == "failure":
            return "failure"
        if result == "success":
            self.index += 1
            if self.index == len(self.instructions):
                return "success"
        return "continue"


def make_three_stage_env():
    from minigrid.core.constants import COLOR_NAMES
    from minigrid.envs.babyai.core.verifier import ObjDesc, OpenInstr
    from minigrid.envs.babyai.open import OpenDoorsOrder

    class ThreeStageOpenDoors(OpenDoorsOrder):
        def __init__(self):
            super().__init__(num_doors=4, debug=False, max_steps=MAX_STEPS)

        def gen_mission(self):
            colors = self._rand_subset(COLOR_NAMES, self.num_doors)
            doors = [
                self.add_door(1, 1, color=color, locked=False)[0]
                for color in colors
            ]
            self.place_agent(1, 1)
            target_doors = self._rand_subset(doors, 3)
            self.instrs = ThreeOpenVerifier(
                [
                    OpenInstr(ObjDesc("door", door.color), strict=False)
                    for door in target_doors
                ]
            )

        def validate_instrs(self, instr):
            if isinstance(instr, ThreeOpenVerifier):
                for item in instr.instructions:
                    super().validate_instrs(item)
                return
            super().validate_instrs(instr)

        def num_navs_needed(self, instr):
            if isinstance(instr, ThreeOpenVerifier):
                return len(instr.instructions)
            return super().num_navs_needed(instr)

    return ThreeStageOpenDoors()


def _json_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _copy_hidden(hidden):
    return tuple(item.detach().clone() if hasattr(item, "detach") else item.copy() for item in hidden)


def _target_index(color: str) -> int:
    from babyai_ledger.memory.base.subgoals import COLOR_TO_INDEX

    return COLOR_TO_INDEX[color]


def _mission_tensors(vocab, mission, device):
    from babyai_ledger.carrier.train_controller import mission_tensors

    return mission_tensors(vocab, mission, device)


def _model_call(model, vocab, observation, previous_action, hidden, tracker, device, reset_task):
    tokens, mask = _mission_tensors(vocab, tracker.current_mission, device)
    action, next_hidden, logits = model.act(
        observation,
        int(previous_action),
        hidden,
        tokens,
        mask,
        _target_index(tracker.current_color),
        True,
        reset_task=bool(reset_task),
    )
    return int(action), next_hidden, logits


def _opportunity(observation, proposed_action, tracker) -> list[int] | None:
    if int(proposed_action) in {TOGGLE_ACTION, 6}:
        return None
    return front_closed_distractor(observation, tracker.subgoals)


def opportunity_window_open(stage: int, writes: int, already_intervened: bool) -> bool:
    """Only the episode's first eligible opportunity may be paired or intervened on."""
    return not already_intervened and int(stage) == 1 and int(writes) == 1


def _monitor_decision(pre_observation, target_color, action, stage_before, writes_before,
                      stage_after_write, writes_after_write):
    """Decide from public pre-action data and the observed tracker delta only."""
    valid = bool(visible_valid_toggle(pre_observation, action, target_color))
    expected_advance = bool(valid and stage_before < 2)
    actual_advance = bool(
        stage_after_write == stage_before + 1
        and writes_after_write == writes_before + 1
    )
    expected_stage_after = int(stage_before + 1 if expected_advance else stage_before)
    expected_writes_after = int(writes_before + 1 if expected_advance else writes_before)
    mismatch = bool(
        stage_after_write != expected_stage_after
        or writes_after_write != expected_writes_after
    )
    if mismatch and not expected_advance:
        reason = "invalid_action_created_tracker_write"
    elif mismatch:
        reason = "valid_action_progress_write_mismatch"
    else:
        reason = "public_expectation_matches_tracker"
    return {
        "public_fact_valid": valid,
        "expected_advance": expected_advance,
        "expected_stage_after": expected_stage_after,
        "expected_writes_after": expected_writes_after,
        "actual_tracker_advance": actual_advance,
        "trigger": mismatch,
        "reason": reason,
        "input_channels": [
            "pre_action_image", "target_color_before_action", "executed_action",
            "stage_before", "writes_before", "stage_after_write", "writes_after_write"
        ],
        "excluded_channels": ["arm", "fault_injected", "gold_state", "future_outcome"],
    }


def _execute_intervention_step(env, tracker, observation, action, arm, next_hidden, snapshot):
    """Execute an action, let the monitor decide, then apply the arm's operator."""
    pre_action_observation = {"image": np.asarray(observation["image"]).copy()}
    post_observation, reward, terminated, truncated, info = env.step(int(action))
    if terminated or truncated:
        raise RuntimeError(
            "carrier terminated before the fault-write and recovery receipt was complete"
        )

    invalid_write_arm = arm.startswith("invalid_write_")
    old_mode = tracker.mode
    try:
        if invalid_write_arm:
            tracker.mode = "toggle"
        advanced = tracker.observe_action(pre_action_observation, int(action))
    finally:
        tracker.mode = old_mode

    stage_after_write = int(tracker.stage)
    writes_after_write = int(tracker.writes)
    if invalid_write_arm and not advanced:
        raise RuntimeError("invalid-write arm failed to create stage 1->2 write")
    hidden_after_write = (next_hidden[0], _zeros_like(next_hidden[1])) if advanced else next_hidden
    monitor = _monitor_decision(
        pre_action_observation,
        snapshot["current_color"],
        int(action),
        int(snapshot["stage"]),
        int(snapshot["writes"]),
        stage_after_write,
        writes_after_write,
    )
    operator = "none"
    if monitor["trigger"]:
        if arm in {"invalid_write_auto_selective", "no_write_control_auto_monitor"}:
            operator = "selective_rollback"
        elif arm == "invalid_write_full_state_zero":
            operator = "full_state_zero"
    hidden_after_recovery = apply_operator(operator, tracker, hidden_after_write, snapshot)

    event_receipt = {
        "arm": arm,
        "fault_injected": bool(invalid_write_arm),
        "executed_action": int(action),
        "target_color_before_action": snapshot["current_color"],
        "pre_action_front_cell": [int(value) for value in np.asarray(pre_action_observation["image"])[FRONT_CELL]],
        "monitor": monitor,
        "stage_before_error": int(snapshot["stage"]),
        "writes_before_error": int(snapshot["writes"]),
        "stage_after_error_write": stage_after_write,
        "writes_after_error_write": writes_after_write,
        "recovery_invoked": operator != "none",
        "operator": operator,
        "stage_after_recovery": int(tracker.stage),
        "writes_after_recovery": int(tracker.writes),
        "snapshot_stage": int(snapshot["stage"]),
        "snapshot_writes": int(snapshot["writes"]),
        "snapshot_hidden": [_json_value(item) for item in snapshot["hidden"]],
        "hidden_after_recovery": [_json_value(item) for item in hidden_after_recovery],
        "snapshot_previous_action": int(snapshot["previous_action"]),
        "snapshot_current_color": snapshot["current_color"],
        "previous_action_after_recovery": int(action),
        "environment_action_executed_before_recovery": True,
        "operator_applied_after_progress_write": bool(operator != "none"),
        "post_action_observation_front_cell": [
            int(value) for value in np.asarray(post_observation["image"])[FRONT_CELL]
        ],
        "terminated_at_intervention": bool(terminated),
        "truncated_at_intervention": bool(truncated),
    }
    return (
        post_observation,
        float(reward),
        bool(terminated),
        bool(truncated),
        info,
        hidden_after_recovery,
        event_receipt,
    )


def _check_caps(started: float, output_dir: Path):
    if time.monotonic() - started > WALL_CLOCK_LIMIT_SECONDS:
        raise TimeoutError("120-minute execution lock reached")
    size = sum(item.stat().st_size for item in output_dir.rglob("*") if item.is_file())
    if size > OUTPUT_LIMIT_BYTES:
        raise RuntimeError("500 MB output cap reached")


def scan_seed(model, vocab, seed: int, device: str, started: float, output_dir: Path):
    from babyai_ledger.memory.base.subgoals import FactTracker
    from babyai_ledger.carrier.babyai_data import assert_policy_fields

    env = make_three_stage_env()
    observation, _info = env.reset(seed=int(seed))
    assert_policy_fields(observation)
    mission = str(observation["mission"])
    subgoals = parse_three_subgoals(mission)
    tracker = FactTracker(subgoals, "fact")
    hidden = None
    previous_action = START_ACTION
    reset_task = True
    try:
        for step in range(MAX_STEPS):
            _check_caps(started, output_dir)
            proposal, next_hidden, _logits = _model_call(
                model, vocab, observation, previous_action, hidden, tracker, device, reset_task
            )
            if opportunity_window_open(tracker.stage, tracker.writes, False):
                front = _opportunity(observation, proposal, tracker)
                if front is not None:
                    return {
                        "seed": int(seed),
                        "step": int(step),
                        "mission": mission,
                        "stage": int(tracker.stage),
                        "writes": int(tracker.writes),
                        "front_cell": front,
                        "proposed_action": proposal,
                        "previous_action": int(previous_action),
                    }
            valid = visible_valid_toggle(
                observation, proposal, tracker.current_color
            )
            stage_before = int(tracker.stage)
            advanced = tracker.observe_action(observation, proposal)
            action = proposal
            observation, reward, terminated, truncated, _info = env.step(action)
            hidden = next_hidden
            if advanced:
                hidden = (hidden[0], _zeros_like(hidden[1]))
            reset_task = False
            previous_action = action
            if terminated or truncated:
                return None
            if valid and stage_before == 0 and tracker.stage != 1:
                raise RuntimeError("stage-1 prefix commit did not produce stage=1")
        return None
    finally:
        env.close()


def run_arm(model, vocab, opportunity: dict[str, Any], arm: str, device: str, started: float, output_dir: Path):
    from babyai_ledger.memory.base.subgoals import FactTracker
    from babyai_ledger.carrier.babyai_data import assert_policy_fields

    seed = int(opportunity["seed"])
    env = make_three_stage_env()
    observation, _info = env.reset(seed=seed)
    assert_policy_fields(observation)
    mission = str(observation["mission"])
    if mission != opportunity["mission"]:
        raise RuntimeError(f"paired mission changed for seed {seed}")
    tracker = FactTracker(parse_three_subgoals(mission), "fact")
    hidden = None
    previous_action = START_ACTION
    reset_task = True
    injected = False
    event_receipt = None
    total_reward = 0.0
    try:
        for step in range(MAX_STEPS):
            _check_caps(started, output_dir)
            proposal, next_hidden, _logits = _model_call(
                model, vocab, observation, previous_action, hidden, tracker, device, reset_task
            )
            front = (
                _opportunity(observation, proposal, tracker)
                if opportunity_window_open(tracker.stage, tracker.writes, injected)
                else None
            )
            if front is not None:
                expected = (
                    int(opportunity["step"]),
                    opportunity["front_cell"],
                    int(opportunity["proposed_action"]),
                )
                actual = (int(step), front, int(proposal))
                if actual != expected:
                    raise RuntimeError(f"paired opportunity mismatch: {actual!r} != {expected!r}")
                if injected:
                    raise RuntimeError("same episode produced a second frozen opportunity")
                injected = True
                snapshot = {
                    "stage": int(tracker.stage),
                    "writes": int(tracker.writes),
                    "current_color": tracker.current_color,
                    "hidden": _copy_hidden(next_hidden),
                    "previous_action": int(previous_action),
                }
                invalid_write_arm = arm.startswith("invalid_write_")
                invalid_action_arm = arm == "invalid_action_correct_tracker"
                action = TOGGLE_ACTION if (invalid_write_arm or invalid_action_arm) else proposal
                stage_before = int(tracker.stage)
                writes_before = int(tracker.writes)
                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    _info,
                    hidden,
                    event_receipt,
                ) = _execute_intervention_step(
                    env, tracker, observation, action, arm, next_hidden, snapshot
                )
                total_reward += reward
                previous_action = int(action)
                reset_task = False
                event_receipt.update(
                    {
                        "step": int(step),
                        "front_cell": front,
                        "proposed_action": int(proposal),
                        "stage_before_error": stage_before,
                        "writes_before_error": writes_before,
                    }
                )
                if terminated or truncated:
                    return {
                        "schema": "babyai_observation_only_progress_monitor_episode_v1",
                        "run_id": RUN_ID,
                        "seed": seed,
                        "opportunity_id": f"{seed}:{opportunity['step']}",
                        "mission": mission,
                        "arm": arm,
                        "success": bool(terminated and reward > 0),
                        "reward": float(total_reward),
                        "steps": int(step + 1),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "termination_reason": "success" if terminated and reward > 0 else "terminated" if terminated else "truncated",
                        "event": event_receipt,
                        "exception": None,
                    }
                continue
            else:
                action = proposal
                valid = visible_valid_toggle(observation, action, tracker.current_color)
                advanced = tracker.observe_action(observation, action)
                hidden = next_hidden
                if advanced:
                    hidden = (hidden[0], _zeros_like(hidden[1]))
            observation, reward, terminated, truncated, _info = env.step(int(action))
            total_reward += float(reward)
            previous_action = int(action)
            reset_task = False
            if terminated or truncated:
                return {
                    "schema": "babyai_observation_only_progress_monitor_episode_v1",
                    "run_id": RUN_ID,
                    "seed": seed,
                    "opportunity_id": f"{seed}:{opportunity['step']}",
                    "mission": mission,
                    "arm": arm,
                    "success": bool(terminated and reward > 0),
                    "reward": float(total_reward),
                    "steps": int(step + 1),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "termination_reason": "success" if terminated and reward > 0 else "terminated" if terminated else "truncated",
                    "event": event_receipt,
                    "exception": None,
                }
        raise RuntimeError(f"environment exceeded {MAX_STEPS} steps: {arm}/{seed}")
    finally:
        env.close()


def _write_json(path: Path, value: Any):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def execute() -> int:
    output_dir = PROJECT_ROOT / OUTPUT_RELATIVE
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_dir}")
    output_dir.mkdir(parents=True)
    started = time.monotonic()
    wall_start = time.time()
    import importlib.metadata
    import torch

    from babyai_ledger.memory.model import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, checkpoint_metadata = load_checkpoint(
        PROJECT_ROOT / CHECKPOINT_RELATIVE, device
    )
    opportunities = []
    scan_rows = []
    for seed in SEEDS:
        _check_caps(started, output_dir)
        found = scan_seed(model, vocab, seed, device, started, output_dir)
        scan_rows.append(
            {
                "seed": int(seed),
                "opportunity_found": found is not None,
                "pre_event_record": found,
            }
        )
        if found is not None:
            opportunities.append(found)
            if len(opportunities) == MAX_OPPORTUNITIES:
                break
    _write_json(output_dir / "BLIND_OPPORTUNITY_SCAN.json", scan_rows)
    if len(opportunities) < MAX_OPPORTUNITIES:
        _write_json(
            output_dir / "FINAL_RECEIPT.json",
            {
                "run_id": RUN_ID,
                "status": "STOP_INSUFFICIENT_48_OPPORTUNITIES_WITHIN_512_SEEDS",
                "scan_seed_count": len(scan_rows),
                "paired_opportunity_count": len(opportunities),
                "episodes": 0,
                "runtime_started": True,
                "training_steps": 0,
                "paper_edit_authorized": False,
            },
        )
        return 0

    receipts = []
    for opportunity in opportunities:
        for arm in ARMS:
            _check_caps(started, output_dir)
            receipt = run_arm(
                model, vocab, opportunity, arm, device, started, output_dir
            )
            if receipt["event"] is None:
                raise RuntimeError(f"missing event receipt: {arm}/{opportunity['seed']}")
            receipts.append(receipt)
            with (output_dir / "EPISODES.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")

    event_contract_pass = True
    for receipt in receipts:
        event = receipt["event"]
        arm = receipt["arm"]
        required_event_fields = {
            "executed_action",
            "target_color_before_action",
            "pre_action_front_cell",
            "monitor",
            "stage_before_error",
            "writes_before_error",
            "stage_after_error_write",
            "writes_after_error_write",
            "stage_after_recovery",
            "writes_after_recovery",
            "snapshot_hidden",
            "hidden_after_recovery",
            "snapshot_previous_action",
            "previous_action_after_recovery",
            "environment_action_executed_before_recovery",
            "recovery_invoked",
            "post_action_observation_front_cell",
        }
        if not required_event_fields.issubset(event):
            event_contract_pass = False
        if event.get("environment_action_executed_before_recovery") is not True:
            event_contract_pass = False
        if event.get("previous_action_after_recovery") != event.get("executed_action"):
            event_contract_pass = False
        expected_recovery = arm in {
            "invalid_write_auto_selective",
            "invalid_write_full_state_zero",
        }
        if event.get("recovery_invoked") != expected_recovery:
            event_contract_pass = False
        expected = {
            "invalid_write_auto_selective": (1, 1),
            "invalid_write_monitor_log_only": (2, 2),
            "invalid_write_full_state_zero": (0, 0),
            "no_write_control_auto_monitor": (1, 1),
            "invalid_action_correct_tracker": (1, 1),
        }[arm]
        if (event["stage_after_recovery"], event["writes_after_recovery"]) != expected:
            event_contract_pass = False
        monitor = event.get("monitor", {})
        if arm.startswith("invalid_write_"):
            if (event["stage_before_error"], event["writes_before_error"]) != (1, 1):
                event_contract_pass = False
            if (event["stage_after_error_write"], event["writes_after_error_write"]) != (2, 2):
                event_contract_pass = False
            if monitor.get("public_fact_valid"):
                event_contract_pass = False
            if monitor.get("trigger") is not True:
                event_contract_pass = False
        else:
            if (event["stage_after_error_write"], event["writes_after_error_write"]) != (1, 1):
                event_contract_pass = False
            if monitor.get("trigger") is not False:
                event_contract_pass = False

    versions = {}
    for package in ("torch", "gymnasium", "minigrid"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "NOT_FOUND"
    summary = {
        "run_id": RUN_ID,
        "verdict": "MECHANISM_CONTRACT_PASS" if event_contract_pass else "MECHANISM_CONTRACT_FAIL",
        "paired_opportunity_count": len(opportunities),
        "episode_count": len(receipts),
        "arm_counts": {arm: sum(row["arm"] == arm for row in receipts) for arm in ARMS},
        "success_counts": {
            arm: sum(bool(row["success"]) for row in receipts if row["arm"] == arm)
            for arm in ARMS
        },
        "stage_transition_contract_pass": event_contract_pass,
        "elapsed_seconds": time.monotonic() - started,
        "wall_clock_started": wall_start,
        "runtime_versions": versions,
        "device": device,
        "checkpoint_metadata": checkpoint_metadata,
        "training_steps": 0,
        "paper_edit_authorized": False,
    }
    _write_json(output_dir / "SUMMARY.json", summary)
    _write_json(
        output_dir / "FINAL_RECEIPT.json",
        {
            "run_id": RUN_ID,
            "status": "COMPLETE" if event_contract_pass else "STOP_MECHANISM_CONTRACT_FAILED",
            "exit_code": 0 if event_contract_pass else 2,
            "scan_seed_count": len(scan_rows),
            "paired_opportunity_count": len(opportunities),
            "episode_count": len(receipts),
            "summary": "SUMMARY.json",
            "episodes": "EPISODES.jsonl",
            "training_steps": 0,
            "formal_v8_reconstruction": False,
            "second_task_runtime": False,
            "paper_edit": False,
        },
    )
    return 0 if event_contract_pass else 2


def main() -> None:
    try:
        code = execute()
    except BaseException as error:
        output_dir = PROJECT_ROOT / OUTPUT_RELATIVE
        if output_dir.exists():
            _write_json(
                output_dir / "FAILURE_RECEIPT.json",
                {
                    "run_id": RUN_ID,
                    "status": "STOPPED_WITH_EXCEPTION",
                    "exception_type": type(error).__name__,
                    "exception": str(error),
                    "training_steps": 0,
                    "paper_edit": False,
                },
            )
        raise
    raise SystemExit(code)


if __name__ == "__main__":
    main()
