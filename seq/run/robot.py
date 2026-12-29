"""
What `sequence run` drives: an arm and its cameras, as its loop knows them. arms.py and cameras.py make them over the
LeRobot of this computer, and tests make them over a simulated arm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, NamedTuple, Optional, Protocol, Tuple

import numpy as np

TICK = 1 / 50


class Halt(Exception):
    """The command ends here: what is wrong and what to do about it, in the words of who runs the robot, a line each."""

    def __init__(self, *lines: str) -> None:
        super().__init__("\n".join(lines))
        self.lines = lines


class Lost(Exception):
    """A part of the robot no longer answers while it runs. Its words follow "Stopped: " on the screen: "wrist_roll
    (motor 5) does not answer any more. Check its cable."."""


class TakenOver(Lost):
    """The arm answers, and is no longer moved from here: somebody beside it is about to move it by its own tablet."""


class Trouble(NamedTuple):
    """What keeps an arm from being moved."""

    what: str
    lines: Tuple[str, ...]

    def said(self) -> str:
        """In one line, to follow "Stopped: "."""
        return " ".join(line.strip() for line in self.lines)


class Arm(Protocol):
    """One arm or two, its joints together in one order. Every number is in the policy's own units, read by the
    calibration that is in the motors. No call but hold(), write(), stop() and release() changes anything in a motor."""

    names: Tuple[str, ...]
    low: np.ndarray
    high: np.ndarray
    lies_down: bool
    turns_off: bool
    has_gripper: bool
    gives_way: bool
    gently: bool

    hurries: float

    def points(self, joints: np.ndarray) -> np.ndarray:
        """Where it is with its joints so: [..., arm, part, xyz], in meters from the arm's base. The parts are what may
        hit something, the elbow first and the fingertip last. `joints` are in the order and the units of read()."""

    def read(self) -> np.ndarray:
        """Where each joint is now. Lost when a motor does not answer."""

    def goal(self) -> np.ndarray:
        """Where each joint was last told to go. A held arm hangs a little below it: told to stay where it hangs, it
        sinks by as much again."""

    def write(self, goal: np.ndarray) -> None:
        """The goal of each joint, written at once and never waited for. Lost when the port is gone."""

    def stop(self) -> bool:
        """It goes no further. Never waited for, and nothing is raised. True for an arm that brakes and then holds itself
        where it came to rest; False for one whose motors go on holding the last goal they were given."""

    def turned(self, pose: np.ndarray) -> Optional[Trouble]:
        """Why it is not to be taken to `pose`, None where it may be: a joint that goes around more than once is not
        turned back more than half a turn, or the arm's cables go around with it."""

    def loose(self) -> bool:
        """Whether every motor's torque is off: the arm lies as its own weight has it."""

    def hold(self) -> None:
        """Torque on, each motor's goal set first to where it is: the arm takes its own weight and goes nowhere. An
        arm that holds already is left as it is, its motors never let go of on the way."""

    def release(self) -> None:
        """Torque off. The arm falls."""

    def heat(self) -> Optional[Tuple[str, int, int]]:
        """Its hottest motor: which one, how hot it is, and how hot it lets go of itself, in Celsius. None where its
        motors do not say."""

    def close(self) -> None:
        """The port given back with the motors as they are: an arm that holds goes on holding."""


@dataclass(frozen=True)
class Picture:
    image: np.ndarray
    at: float


class Cameras(Protocol):
    """The policy's cameras, each read on a thread of its own."""

    def latest(self) -> Dict[str, Picture]:
        """The newest picture of each, by the key the policy reads it by. Never waits."""

    def close(self) -> None: ...
