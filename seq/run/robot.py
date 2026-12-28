"""
What `sequence run` drives: an arm and its cameras, as its loop knows them. arms.py and cameras.py make them over the
LeRobot of this computer, and tests make them over a simulated arm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Tuple

import numpy as np


class Halt(Exception):
    """The command ends here: what is wrong and what to do about it, in the words of who runs the robot, a line each."""

    def __init__(self, *lines: str) -> None:
        super().__init__("\n".join(lines))
        self.lines = lines


class Lost(Exception):
    """A part of the robot no longer answers while it runs. Its words follow "Stopped: " on the screen: "wrist_roll
    (motor 5) does not answer any more. Check its cable."."""


class Arm(Protocol):
    """One arm or two, its joints together in one order. Every number is in the policy's own units, read by the
    calibration that is in the motors. No call but hold(), write() and release() changes anything in a motor."""

    names: Tuple[str, ...]
    low: np.ndarray
    high: np.ndarray

    def read(self) -> np.ndarray:
        """Where each joint is now. Lost when a motor does not answer."""

    def goal(self) -> np.ndarray:
        """Where each joint was last told to go. A held arm hangs a little below it: told to stay where it hangs, it
        sinks by as much again."""

    def write(self, goal: np.ndarray) -> None:
        """The goal of each joint, written at once and never waited for. Lost when the port is gone."""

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
