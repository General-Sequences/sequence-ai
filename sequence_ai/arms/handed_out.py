# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The action()s that official arms were handed out with while a gripper answered closed was dropped, made right in every
copy of one.

In one sentence: an arm's class is imported (check._imported; robot._made for one that the robot's own code imported) →
mended(): each action() that it or a base of it has, and that is word for word one of those, is handed a step's
grippers as a list → a gripper that the policy answered closed is sent closed, however the policy wrote it.

WHY: those ask a step's grippers for their own truth (`if one.get("grippers")`), and of an array 0.0 alone - closed - is
false: the arm's joints went out without its gripper, which stayed as open as it was, with no error, and an array of two
raised. A robot's folder holds a copy of its arm, which no newer official arm reaches.
WHY word for word, as it is loaded: an action() that its owner wrote or changed has the answer as the policy wrote it -
it may do with an array what a list does not (`one["grippers"] * 0.5`), also where it calls its base's after. What runs
is what was imported: its file may be edited, or gone, once the robot moves.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
from math import isfinite
from types import CodeType, FunctionType
from typing import Any, Callable

__all__ = ["mended"]

# The first 16 hex digits of each published action's sha256: three in arm.py, three in the shared urdf_arm.py,
# and one in the OpenArms.
_TEXTS = frozenset({"2c3a7f84ed2f6f52", "74c9841829bc161d", "befee5cc40517864",
                    "efa40100ea260487", "ebbf8bec6cad902f", "f49de20d03385d1f",
                    "c4f3c3932c3e8c18"})


def mended(cls: type) -> type:
    """`cls`, an arm's class as it was just imported, each such action() of it and of its bases handed grippers in a
    list."""
    for of in cls.__mro__:
        action = of.__dict__.get("action")
        if isinstance(action, FunctionType) and _handed_out(action.__code__):
            of.action = _handed_lists(action)
    return cls


def _handed_out(code: CodeType) -> bool:
    try:
        lines, start = inspect.findsource(code)
        method = "".join(inspect.getblock(lines[start:]))
        if hashlib.sha256(method.encode()).hexdigest()[:16] not in _TEXTS:
            return False
        # An adopted module may already be running different code from the file now on disk.
        module = compile("".join(lines), code.co_filename, "exec", dont_inherit=True)
    except (OSError, SyntaxError, TypeError):
        return False
    return _contains_code(module, code)


def _contains_code(parent: CodeType, code: CodeType) -> bool:
    return any(part == code or _contains_code(part, code) for part in parent.co_consts if isinstance(part, CodeType))


def _handed_lists(action: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(action)
    def with_lists(self: Any, native: Any, state: Any) -> Any:
        if isinstance(native, (list, tuple)):
            return action(self, [_listed(step) for step in native], state)
        return action(self, _listed(native), state)

    return with_lists


def _listed(step: Any) -> Any:
    """`step` with its grippers in a list, where they are an array of any library."""
    grippers = step.get("grippers") if isinstance(step, dict) else None
    if not getattr(grippers, "ndim", 0):
        return step
    openings = grippers.tolist()
    if len(openings) > 1:
        # The old two-hand action checked only the first opening after conversion to a list.
        for index, opening in enumerate(openings):
            if opening is not None and not isfinite(opening):
                raise ValueError(f"grippers[{index}] must be a finite number")
    return {**step, "grippers": openings}
