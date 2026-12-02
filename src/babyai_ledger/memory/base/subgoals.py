"""Parse ordered door missions and track observable completion facts."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


COLORS = ("red", "green", "blue", "purple", "yellow", "grey")
COLOR_TO_INDEX = {name: index for index, name in enumerate(COLORS)}
DOOR_OBJECT_INDEX = 4
CLOSED_STATE = 1
TOGGLE_ACTION = 5
FRONT_CELL = (3, 5)
SINGLE = re.compile(r"^open the (\w+) door$")
BEFORE = re.compile(r"^open the (\w+) door, then open the (\w+) door$")
AFTER = re.compile(r"^open the (\w+) door after you open the (\w+) door$")


def parse_subgoals(mission: str) -> tuple[str, ...]:
    text = mission.strip().lower()
    match = SINGLE.fullmatch(text)
    if match:
        colors = (match.group(1),)
    else:
        match = BEFORE.fullmatch(text)
        if match:
            colors = (match.group(1), match.group(2))
        else:
            match = AFTER.fullmatch(text)
            if not match:
                raise ValueError(f"unsupported door mission: {mission!r}")
            colors = (match.group(2), match.group(1))
    if any(color not in COLOR_TO_INDEX for color in colors):
        raise ValueError(f"unsupported door color in mission: {mission!r}")
    return colors


def instruction_mode(mission: str) -> str:
    if AFTER.fullmatch(mission.strip().lower()):
        return "after"
    if BEFORE.fullmatch(mission.strip().lower()):
        return "before"
    if SINGLE.fullmatch(mission.strip().lower()):
        return "single"
    raise ValueError(f"unsupported door mission: {mission!r}")


def atomic_mission(color: str) -> str:
    if color not in COLOR_TO_INDEX:
        raise ValueError(f"unsupported color: {color}")
    return f"open the {color} door"


def visible_target_toggle(observation: dict, action: int, target_color: str) -> bool:
    if int(action) != TOGGLE_ACTION:
        return False
    image = np.asarray(observation["image"])
    object_index, color_index, state = [
        int(value) for value in image[FRONT_CELL[0], FRONT_CELL[1]]
    ]
    return bool(
        object_index == DOOR_OBJECT_INDEX
        and color_index == COLOR_TO_INDEX[target_color]
        and state == CLOSED_STATE
    )


@dataclass
class FactTracker:
    subgoals: tuple[str, ...]
    mode: str = "fact"
    stage: int = 0
    writes: int = 0

    def __post_init__(self):
        if self.mode not in {"fact", "toggle", "static"}:
            raise ValueError(f"unsupported tracker mode: {self.mode}")
        if not self.subgoals:
            raise ValueError("tracker requires at least one subgoal")

    @property
    def current_color(self) -> str:
        return self.subgoals[min(self.stage, len(self.subgoals) - 1)]

    @property
    def current_mission(self) -> str:
        return atomic_mission(self.current_color)

    def observe_action(self, observation: dict, action: int) -> bool:
        if self.stage >= len(self.subgoals) - 1 or self.mode == "static":
            return False
        if self.mode == "fact":
            advance = visible_target_toggle(observation, action, self.current_color)
        else:
            advance = int(action) == TOGGLE_ACTION
        if advance:
            self.stage += 1
            self.writes += 1
        return advance


def step_missions(mission: str, images: np.ndarray, actions: np.ndarray) -> list[str]:
    tracker = FactTracker(parse_subgoals(mission), mode="fact")
    labels = []
    for image, action in zip(images, actions):
        labels.append(tracker.current_mission)
        tracker.observe_action({"image": image}, int(action))
    expected_writes = max(0, len(tracker.subgoals) - 1)
    if tracker.writes != expected_writes:
        raise RuntimeError(
            f"demonstration completion facts mismatch: {mission!r}, "
            f"expected {expected_writes}, observed {tracker.writes}"
        )
    return labels
