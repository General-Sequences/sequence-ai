"""
An SO-100's or an SO-101's hand moved a few centimeters from where a recording had it, and turned: its joints there. And
how far beside what it lets go of the hand has to come down again, to have it in the middle between its jaws.

In one sentence: joints → where the fingertip is, which way the jaws open and how the hand leans (hand) → the same moved
and turned → the joints again, in closed form: the pan by where the fingertip is, shoulder and elbow by the triangle that
they make with the wrist, the wrist by the lean that is kept, the roll by the way the jaws are to open (shifted).

WHY closed: an arm of five joints has one way only to put its fingertip somewhere, leaning and turned as told. Steps
towards it end a millimeter beside, or at the other bend of the elbow.
WHY the 12 millimeters: the roll turns the fingertip around a line beside it. Put down and picked up a quarter turn apart,
a thing would be 17 mm from where it was looked for.
Every angle is in degrees but `turn`; x is ahead of the arm, y to its left, z up, in meters from under its first axis.
"""
from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple

import numpy as np

from seq.run.arms import _BONES, _SHOULDER, _TURNS, points_of

_BESIDE = 0.0122
_ROLL = -2.8
_ROLLS = -157.0, 157.0
_MOST = 60.0


_READS = np.array([0.0, 10, 17, 20, 25, 30, 35, 40, 46, 52])
_APART = np.array([1.9, 17.1, 26.8, 30.9, 37.7, 43.9, 50.7, 58.2, 67.1, 77.9])
_ALIKE = 8.0


class Hand(NamedTuple):
    at: np.ndarray
    opens: float
    leans: float


def hand(joints: np.ndarray) -> Hand:
    """Where the hand is with its joints so: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex and wrist_roll first."""
    pan, down, roll = math.radians(joints[0]), math.radians(joints[1] + joints[2] + joints[3]), math.radians(joints[4] + _ROLL)
    across, along, up = _opening(pan, down, roll)
    return Hand(points_of(np.asarray(joints[:4], float))[-1] + _BESIDE * np.array([across, along, up]), math.atan2(along, across), math.degrees(down))


def _opening(pan: float, down: float, roll: float) -> Tuple[float, float, float]:
    """The way the jaws open, one long: straight ahead at a roll of 0 where the hand points down."""
    ahead, left = math.cos(roll) * math.sin(down), math.sin(roll)
    return math.cos(pan) * ahead + math.sin(pan) * left, -math.sin(pan) * ahead + math.cos(pan) * left, math.cos(roll) * math.cos(down)


def shifted(joints: np.ndarray, dx: float, dy: float, dz: float, turn: float = 0.0) -> Optional[np.ndarray]:
    """The joints with the fingertip (dx, dy, dz) meters from where `joints` have it, the jaws opening `turn` radians further round
    and the hand leaning as before. None where the arm does not reach, or only another way round. What follows the fifth of
    them, the gripper, stays as it is."""
    joints = np.asarray(joints, float)
    was = hand(joints)
    to, opens, down = was.at + (dx, dy, dz), was.opens + turn, math.radians(was.leans)
    if math.sin(down) < 0.2:
        return None
    pan, roll = math.radians(joints[0]), 0.0
    for _ in range(12):
        roll = math.atan2(math.sin(opens + pan) * math.sin(down), math.cos(opens + pan))
        line = to - _BESIDE * np.array(_opening(pan, down, roll))
        pan = -math.atan2(line[1], line[0])
    wrist = complex(math.hypot(line[0], line[1]), line[2]) - _BONES[2] * np.exp(-1j * down) - _SHOULDER
    upper, lower = _BONES[0], _BONES[1]
    bend = (abs(wrist) ** 2 - abs(upper) ** 2 - abs(lower) ** 2) / (2 * abs(upper) * abs(lower))
    if abs(bend) > 1:
        return None

    skew = np.angle(lower) - np.angle(upper)
    bent = math.copysign(math.acos(bend), skew - math.radians(joints[2]))
    elbow = skew - bent
    lift = np.angle(upper + lower * np.exp(-1j * elbow)) - np.angle(wrist)
    new = joints.copy()
    new[:4] = np.degrees([pan, lift, elbow, down - lift - elbow])
    turned = math.degrees(roll) - _ROLL
    new[4] = turned + 360 * round((joints[4] - turned) / 360)
    if (np.abs(new[:4]) > _TURNS).any() or not _ROLLS[0] <= new[4] <= _ROLLS[1] or np.abs(new[:4] - joints[:4]).max() > _MOST:
        return None
    return new


def apart(reads: float) -> float:
    """How far apart the jaws are at the fingertip, in meters, with the gripper `reads` open."""
    return float(np.interp(reads, _READS, _APART)) / 1000


def middle(taught_open: object, held: object) -> Optional[float]:
    """How many meters beside where it let go of a thing the hand has to come down again, for the thing to be in the middle between
    its jaws. Let go of, it lies at the jaw that does not move: the hand goes the way of aside(). `taught_open`, `held`: how far
    open the gripper read as people came down to things, and as it held them, one number or one for each recording. None where
    they held it differently from one time to the next, or no more open than it held: soft, or of no one width."""
    wide, held = np.atleast_1d(np.asarray(taught_open, float)), np.atleast_1d(np.asarray(held, float))
    if not len(wide) or not len(held) or not (np.isfinite(wide).all() and np.isfinite(held).all()):
        return None
    least, most = np.percentile([1000 * apart(each) for each in held], [10, 90])
    by = (apart(float(np.median(wide))) - apart(float(np.median(held)))) / 2
    return by if most - least <= _ALIKE and by > 0 else None


def aside(joints: np.ndarray) -> np.ndarray:
    """The way over the table that middle() is in, one long, (x, y): from the jaw that moves to the one that does not."""
    opens = hand(np.asarray(joints, float)).opens
    return -np.array([math.cos(opens), math.sin(opens)])
