"""
What a policy reads and answers, as its training wrote it down from its recordings: `robot_io`, part of what the
platform says at GET /v1/deployments/<name>/robot-io, read before any GPU starts.

In one sentence: robot_io → Needs: the robot, its joints by name in the state's order and in the action's, the cameras,
the words it was told, where each recording began and how far and how fast its joints went → observation(), what the
policy is sent, and rows(), its answer in the action's order, checked number by number.

WHY the units are proved and not taken from a default: the same arm's joints are degrees in LeRobot from 0.4.4 and
-100 to 100 before it, and no recording says which. A joint is read off an encoder, so its values lie on a grid: one
count is 360/4095 of a degree, or 200 over the counts of its own range (units_of).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from seq.run.robot import Halt, Picture

DEGREES = "degrees"
PERCENT = "-100 to 100"
_COUNT = 360 / 4095


@dataclass(frozen=True)
class Turn:
    """Of a joint that its robot counts within one turn and starts over, and the recordings count on: 350 is -10."""

    turn: float
    here: float
    robot: float


@dataclass(frozen=True)
class Joints:
    """The state, or the action: the key the policy has it by, and each of its numbers in order."""

    key: str
    names: Tuple[str, ...]
    low: Optional[np.ndarray] = None
    high: Optional[np.ndarray] = None
    units: Optional[str] = None
    words: Tuple[str, ...] = ()
    step: Tuple[Optional[float], ...] = ()
    turns: Tuple[Optional[Turn], ...] = ()
    numbered: bool = False


@dataclass(frozen=True)
class Camera:
    key: str
    name: str
    height: int
    width: int

    @property
    def on_the_arm(self) -> bool:
        return any(place in self.name.lower() for place in ("wrist", "gripper", "hand"))


@dataclass(frozen=True)
class Start:
    """Where the joints were as each recording began, in the state's order."""

    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class Needs:
    policy: str
    robot: str
    hz: float
    state: Joints
    action: Joints
    cameras: Tuple[Camera, ...]
    any_order: bool = False
    max_step: Optional[np.ndarray] = None
    start: Optional[Start] = None
    task_key: Optional[str] = None
    tasks: Tuple[str, ...] = ()
    samples: Optional[str] = None
    mode: Optional[str] = None
    said: Mapping = field(default_factory=dict)

    @classmethod
    def of(cls, policy: str, said: Any) -> "Needs":
        """`said`, a robot_io, read. Halt for one that lacks what an arm cannot safely be moved without."""
        said = said if isinstance(said, Mapping) else {}
        state, action = (_joints(said.get(which)) for which in ("state", "action"))
        lacking = [what for what, there in (
            ("its steps a second", _positive(said.get("fps"))),
            ("the names of the joints it reads", state), ("the names of the joints it moves", action),
        ) if not there]
        if lacking:
            raise Halt(f"{policy} does not say {_and(lacking)}.")
        assert state is not None and action is not None
        cameras = tuple(_camera(c) for c in said.get("cameras") or ())
        begins = _mapping(said["state"].get("start"))
        start = [_numbers(begins.get(which), len(state.names)) for which in ("mean", "min", "max")]
        words = _mapping(said.get("task")).get("key")
        robot = str(said.get("robot_type") or "").strip()
        tasks = said.get("tasks")
        return cls(
            policy=policy, robot="" if robot.lower() in ("unknown", "none", "unspecified") else robot,
            hz=float(said["fps"]), state=state, action=action,
            cameras=cameras,
            any_order=said.get("cameras_any_order") is True and len({(c.height, c.width) for c in cameras}) == 1,
            max_step=_numbers(said["action"].get("max_step"), len(action.names)),
            start=None if any(s is None for s in start) else Start(*start),
            task_key=words if isinstance(words, str) and words else None,
            tasks=tuple(t for t in tasks if isinstance(t, str) and t.strip()) if isinstance(tasks, list) else (),
            mode=str(said["action"].get("mode") or "") or None, samples=said.get("samples_url") or None, said=said)

    @property
    def numbered(self) -> bool:
        return self.state.numbered or self.action.numbered

    def strange(self) -> Optional[str]:
        """Why its numbers cannot move an arm the way LeRobot does, None where they can: each has to be where a joint
        goes, in degrees or -100 to 100. LeRobot writes no word of either, so the recorded numbers have to show it."""
        state, action = self.state, self.action
        if self.numbered:
            return "The recordings have numbered axes. Map them to your robot before moving it."
        over = [name for joints in (state, action) for name, turn in zip(joints.names, joints.turns) if turn]
        if over:
            return f"Your recordings count {over[0]} on past a full turn, and this arm starts it over there."
        if state.low is None or state.high is None or action.low is None or action.high is None:
            return "Your recordings do not say how far each joint of it went."
        body = [not name.endswith("gripper.pos") for name in state.names]
        low, high = float(state.low[body].min()), float(state.high[body].max())
        if not (high - low > 10 and max(-low, high) <= 360):
            return ("Your recordings hold this arm's joints in other numbers than LeRobot writes (they stay between "
                    f"{low:.1f} and {high:.1f}{': radians?' if 1 < max(-low, high) < 6.3 else ''}).")
        if self.mode.lower().startswith(("absolute", "position")) if self.mode else _positions(state, action):
            return None
        return ("Your recordings do not show that what the arm is told are places for its joints to go to"
                + (f": they say {self.mode!r}." if self.mode else "."))

    def observation(self, joints: Mapping[str, float], pictures: Mapping[str, Picture],
                    task: Optional[str] = None) -> Dict[str, Any]:
        """What the policy is sent: each joint by its name, in the state's own order, and each camera's picture."""
        seen: Dict[str, Any] = {self.state.key: np.array([joints[n] for n in self.state.names], np.float32)}
        for camera in self.cameras:
            seen[camera.key] = pictures[camera.key].image
        if self.task_key is not None and task is not None:
            seen[self.task_key] = task
        return seen

    def rows(self, answer: Any) -> np.ndarray:
        """`answer`'s steps, one a row, a number for each joint in the action's order. Halt for any other shape and for
        a number that is not finite: nothing of such an answer is played."""
        held = answer.get(self.action.key) if isinstance(answer, Mapping) else answer
        try:
            rows = np.asarray(held, dtype=np.float64)
        except (TypeError, ValueError):
            rows = np.empty(0)
        if rows.ndim == 3 and rows.shape[0] == 1:
            rows = rows[0]
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != len(self.action.names):
            raise Halt(f"{self.policy} answered something else than steps of {len(self.action.names)} joints.")
        if not np.isfinite(rows).all():
            raise Halt(f"{self.policy} answered a number that is none (NaN or infinite).")
        return rows

    def joints(self, state: np.ndarray, action: np.ndarray, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """What a recording has of them, a row each frame, as an arm with joints of those `names` reads its own and is told."""
        return (state[:, [self.state.names.index(name) for name in names]],
                action[:, [self.action.names.index(name) for name in names]])

    def recorded(self, goal: np.ndarray) -> np.ndarray:
        """A goal of the arm's, in the action's order, as its recordings have one."""
        return goal


def units_of(joints: Joints, body: Sequence[bool]) -> Optional[str]:
    """DEGREES or PERCENT, whichever `joints`' own numbers prove; None where they prove neither. `body`: which are
    joints of the body, a gripper being 0 to 100 either way.

    One count of an encoder is 360/4095 of a degree on every joint, and 200 over its range's counts between -100 and
    100. The two are alike on a joint whose range is 2275 counts: so one joint off the degree's grid proves PERCENT,
    and two or more, all of them on it, prove DEGREES. A step finer than any encoder's, of numbers that were smoothed,
    or of many counts, of a joint that hardly moved, proves nothing."""
    seen = [step for step, is_body in zip(joints.step, body) if is_body and step and 0.048 < step < 8.5 * _COUNT]
    if any(not _whole(step / _COUNT, 2e-3) for step in seen):
        return PERCENT
    return DEGREES if len(seen) >= 2 else None


def same_calibration(joints: Joints, units: str, body: Sequence[bool], counts: Sequence[int]) -> Optional[bool]:
    """Whether the arm is calibrated as it was when these were recorded: `counts`, how many counts of its encoder each
    joint's range has now, against the grid its recorded values lie on. None where no joint's grid tells.

    WHY: an arm calibrated again after its recordings raises no error anywhere. It only misses. In degrees the body's
    grid is the same whatever the calibration, and its gripper's alone, 0 to 100, tells."""
    told = [_whole(step * count / (200 if is_body else 100), 4e-4)
            for step, is_body, count in zip(joints.step, body, counts) if step and not (is_body and units == DEGREES)]
    return all(told) if told else None


def _positions(state: Joints, action: Joints) -> bool:
    """Whether the recorded numbers show an action of positions to go to, where nothing says so. Positions reach as far
    as the joints themselves went and lie where they were. Steps from where a joint is reach a small part of that,
    around 0. Every joint that moved has to show it, and two of them at least."""
    shown = []
    for i, name in enumerate(action.names):
        if name not in state.names:
            return False
        j = state.names.index(name)
        went, sent = state.high[j] - state.low[j], action.high[i] - action.low[i]
        apart = abs(state.high[j] + state.low[j] - action.high[i] - action.low[i]) / 2
        if went > 10:
            shown.append(0.5 <= sent / went <= 2 and apart <= 0.25 * went + 5)
    return len(shown) >= 2 and all(shown)


def _whole(ratio: float, off: float) -> bool:
    """Whether `ratio` is 1, 2, 3 ... 8: the least two values seen on a grid may differ by more counts than one."""
    return 1 <= round(ratio) <= 8 and abs(ratio - round(ratio)) <= off * ratio


def _joints(said: Any) -> Optional[Joints]:
    said = _mapping(said)
    names = said.get("names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        return None
    if len(set(names)) != len(names) or not isinstance(said.get("key"), str):
        return None
    step, units = said.get("step"), said.get("units")
    words = units if isinstance(units, list) else [units] * len(names) if units else []
    return Joints(
        key=said["key"], names=tuple(names), units=_units(units),
        words=tuple(str(w or "") for w in words) if len(words) == len(names) else (),
        low=_numbers(said.get("min"), len(names)), high=_numbers(said.get("max"), len(names)),
        step=tuple(_positive(s) for s in step) if isinstance(step, list) and len(step) == len(names) else (),
        turns=_turns(said.get("wraps"), len(names)),
        numbered=said.get("names_source") == "numbered")


def _turns(said: Any, count: int) -> Tuple[Optional[Turn], ...]:
    """Halt for what is not read as it was meant: the arm would be sent all the way round."""
    if said is None:
        return ()
    its = [None if one is None else _numbers([_mapping(one).get(key) for key in ("turn", "from", "robot_from")], 3)
           for one in said] if isinstance(said, list) else []
    if len(its) != count or any(one is not None and (it is None or it[0] <= 0) for one, it in zip(said, its)):
        raise Halt("the policy counts a joint on past a full turn, and this sequence cannot read how. Get the newest:  "
                   "pip install -U sequence-ai")
    return tuple(None if it is None else Turn(*it.tolist()) for it in its)


def _units(said: Any) -> Optional[str]:
    """The units a training declared: one word for them all, or one a joint. None for a word not known here: it is not
    guessed at."""
    words = {str(w).strip().lower() for w in (said if isinstance(said, list) else [said]) if w}
    words -= {"0..100", "0 to 100", "range_0_100", "percent"}
    if words and words <= {"degrees", "degree", "deg"}:
        return DEGREES
    if words and words <= {"-100..100", "-100 to 100", "range_m100_100", "normalized"}:
        return PERCENT
    return None


def _camera(said: Any) -> Camera:
    said = _mapping(said)
    shape = [n for n in said.get("shape") or () if isinstance(n, int)]
    feature = str(said.get("feature") or said.get("key") or "")
    if not isinstance(said.get("key"), str) or len(shape) != 3:
        raise Halt(f"the policy does not say how large the pictures of its camera {feature!r} are.")
    height, width = shape[1:] if shape[0] in (1, 3) and shape[2] not in (1, 3) else shape[:2]
    return Camera(key=said["key"], name=feature.rsplit(".", 1)[-1], height=height, width=width)


def _mapping(said: Any) -> Mapping:
    return said if isinstance(said, Mapping) else {}


def _positive(said: Any) -> Optional[float]:
    good = isinstance(said, (int, float)) and not isinstance(said, bool) and np.isfinite(said) and said > 0
    return float(said) if good else None


def _numbers(said: Any, count: int) -> Optional[np.ndarray]:
    if not isinstance(said, list) or len(said) != count:
        return None
    try:
        numbers = np.asarray(said, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return numbers if numbers.shape == (count,) and np.isfinite(numbers).all() else None


def _and(words: Sequence[str]) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)
