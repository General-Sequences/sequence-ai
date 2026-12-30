"""
A Universal Robots arm's hand moved from where a recording had it, and turned about the upright: its joints there. What
shift_so101.py is for an SO-101.

In one sentence: joints → where the fingertip is and how the hand is turned, by the bones that the arm's own controller says it
has (ur.UrArm) → the same moved and turned → steps towards that from the joints that it had, every pose of a path at once (each).

WHY steps, and not in closed form: the bones are each arm's own, and what is screwed to its end may end anywhere.
WHY from the joints that it had: an arm of six joints puts its hand to one place in up to eight ways, and between two of those
its elbow swings through whatever stands there.
Joints are in degrees, `turn` in radians, lengths in meters from the arm's base.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

import numpy as np

_MOST = 60.0
_THERE_M, _TURNED = 1e-6, 1e-6
_STEPS, _STEP = 40, 0.2
_LONG_M = 0.25


class Hand(NamedTuple):
    at: np.ndarray
    opens: Any



def hand(arm: Any, joints: np.ndarray) -> Hand:
    """Where the hand is with the arm's joints so: base, shoulder, elbow, wrist 1, 2 and 3 first. Of a path, a row each."""
    at, turned = _hand(arm, np.radians(np.asarray(joints, float)[..., :6]))

    opens = np.arctan2(turned[..., 1, 0] + turned[..., 0, 1], turned[..., 0, 0] - turned[..., 1, 1])
    return Hand(at, opens if opens.ndim else float(opens))


def shifted(arm: Any, joints: np.ndarray, dx: float, dy: float, dz: float, turn: float = 0.0) -> Optional[np.ndarray]:
    """The joints with the fingertip (dx, dy, dz) meters from where `joints` have it, the hand turned `turn` radians further round
    the upright and leaning as before. None where the arm does not reach, or only another way round. What follows the sixth of
    them, the gripper, stays as it is."""
    new = each(arm, np.asarray(joints, float)[None], np.array([[dx, dy, dz]]), np.array([turn]))[0]
    return None if np.isnan(new).any() else new


def each(arm: Any, joints: np.ndarray, by: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """shifted() of every row of `joints`, each by its own row of `by` and of `turns`. A row that the arm does not reach is nan."""
    was, n = np.radians(joints[:, :6]), len(joints)
    tip, turned = _hand(arm, was)
    cos, sin, none, one = np.cos(turns), np.sin(turns), np.zeros(n), np.ones(n)
    to, about = tip + by, np.stack([cos, -sin, none, sin, cos, none, none, none, one], axis=1).reshape(n, 3, 3)
    goal, low, high, now = about @ turned, np.radians(arm.low[:6]), np.radians(arm.high[:6]), was.copy()
    left = np.arange(n)
    for _ in range(_STEPS):
        off = _off(arm, now[left], to[left], goal[left])
        far = (np.abs(off[:, :3]).max(axis=1) > _THERE_M) | (np.abs(off[:, 3:]).max(axis=1) > _TURNED * _LONG_M)
        left, off = left[far], off[far]
        if not len(left):
            break
        little = 1e-6
        beside = now[left][:, None, :] + little * np.eye(6)
        slope = np.swapaxes((_off(arm, beside, to[left][:, None], goal[left][:, None]) - off[:, None]) / little, 1, 2)
        square = np.swapaxes(slope, 1, 2) @ slope + 1e-9 * np.eye(6)
        step = np.linalg.solve(square, np.swapaxes(slope, 1, 2) @ off[..., None])[..., 0]
        step *= np.minimum(1.0, _STEP / np.maximum(np.abs(step).max(axis=1, keepdims=True), 1e-12))
        now[left] = np.clip(now[left] - step, low, high)
    out = joints.astype(float)
    out[:, :6] = np.degrees(now)
    out[left] = np.nan
    out[np.abs(out[:, :6] - joints[:, :6]).max(axis=1) > _MOST] = np.nan
    return out


def _hand(arm: Any, at: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The fingertip, and how the hand is turned: the sums of UrArm.points(), whose last part it is."""
    ends, turned = arm._along(at)
    return ends[..., -1, :] + turned @ arm.tip, turned


def _off(arm: Any, at: np.ndarray, to: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """How far the hand is from there: where it is, and each number of how it is turned, all as if meters."""
    tip, turned = _hand(arm, at)
    return np.concatenate([tip - to, _LONG_M * (turned - goal).reshape(*turned.shape[:-2], 9)], axis=-1)
