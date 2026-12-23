# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a robot is told where nothing holds its arm's steps to the arm's limits before its motors: connect(arm=) with one
of the platform's arms, or one made from one, and no limits=. Those arms change no step and check none, so the check is
move()'s, against limits=. Said once a process for each arm, with the connect() that adds it; nothing is refused.

And where an arm lists guards of its own and connect() is given move=: what each does with a step it stops differs.
"""
from __future__ import annotations

import json
import math
import os
import threading
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Optional

from .._core.warn import warn
from ..act.gate import Limits, _plain
from .robot import RobotArm, folder_of

# the arms told of in this process, by name: a program of two arms may connect each on a thread of its own
_SAID: set = set()
_lock = threading.Lock()
# what limits= holds, where an arm says none of its own
_SHAPE = '{"unit": ..., "low": ..., "high": ...}'


def say(arm: Any, written: Any, policies: tuple, moves: bool) -> None:
    """connect(*policies, arm=written) - `moves`, with a move= - told that nothing checks the steps of `arm`, the
    RobotArm it loaded; nothing said of an arm its owner wrote - neither the platform's nor one that says its limits -
    or of one that lists guards."""
    if not isinstance(arm, RobotArm) or arm.guarded:
        return
    says = getattr(arm.instance, "step_limits", None)
    if not arm.official and not callable(says):
        return
    with _lock:
        if arm.name in _SAID:
            return
        _SAID.add(arm.name)
    limits, arm_is = _limits(says), f"arm={_text(_as_written(written))}"
    shaped = ", low and high shaped as a step" if limits is None else ""
    call = ", ".join([*map(_text, policies), arm_is, "move=arm_user.move_to", f"limits={limits or _SHAPE}"])
    add = "limits=" if moves else "move= and limits="
    warn(f"{arm_is}: nothing checks a step against the arm's limits before your motors. Add {add} to "
         f"connect(){shaped}:\n    sequence_ai.connect({call})\n"
         "and hand each step to policy.move(step): https://generalsequences.com/docs/arms/")


def guards_too(arm: Any) -> None:
    """connect(move=) told, once a process, that `arm` lists guards: a step they stop comes back from act() as where the
    arm reads then, which move() writes as any other - a target that lets a held arm sink by its servos' sag - where
    limits= has a step it stops written nowhere."""
    if not isinstance(arm, RobotArm) or not arm.guarded:
        return
    with _lock:
        if arm.name in _SAID:
            return
        _SAID.add(arm.name)
    warn(f"{arm.name} lists guards: a step they stop comes back from act() as where the arm reads then, and "
         "policy.move() writes it, so the arm sinks. In their place, limits= writes nothing: take guards out of its "
         "arm.py. https://generalsequences.com/docs/arms/")


def _limits(says: Any) -> Optional[str]:
    """What the arm's step_limits() says, as code connect(limits=) takes; None where it has none, or says none that it
    does."""
    try:
        said = _plain(says())
        Limits(said)
        return "{" + ", ".join(f"{_text(key)}: {_code(value, up=key != 'low')}" for key, value in said.items()) + "}"
    except Exception:  # noqa: BLE001 - whatever an arm's own code raises here, a reminder never stops its connect
        return None


def _code(value: Any, up: bool) -> str:
    """A value of limits= as code: each number in 5 decimals at most, as arm.urdf has its joints' limits - rounded `up`,
    or down, so a step at the very end of the arm's range is within them."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_text(key)}: {_code(item, up)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_code(item, up) for item in value) + "]"
    if isinstance(value, str):
        return _text(value)
    number = float(value)
    if math.isinf(number):                              # a joint that turns without end
        return f'float("{number}")'
    short = Decimal(repr(number)).quantize(Decimal("0.00001"), ROUND_CEILING if up else ROUND_FLOOR)
    return repr(float(short) + 0.0)                     # + 0.0: never "-0.0"


def _text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _as_written(ref: Any) -> str:
    """arm= as the robot wrote it, a Path as the string that names the same folder."""
    said = os.fsdecode(os.fspath(ref))
    return said if isinstance(ref, str) or folder_of(said) is not None else f"./{said}"
