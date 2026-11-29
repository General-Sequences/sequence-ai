# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An answer's steps: which of what a policy answers are the actions a robot plays, one after another.

In one sentence: a server that times its robots (serve(hz=)) reads the steps of the policy's answer to its example as it
warms up (engine.serve) → warns where it holds fewer than its robots are timed to play of each answer, as each robot
would run out of them before its next answer came.

WHY no loop here that plays them: a robot's loop is its own, on connect(). The quickstart writes one out
(examples/quickstart_robot.py), for the robot's to start from.
"""
from __future__ import annotations

from typing import Any, Sequence

__all__ = ["steps"]


def steps(answer: Any) -> Sequence:
    """An answer's steps: the answer itself when it is a list, a tuple or an array of them; in a dict, the only list or
    array it holds, else its "actions". ValueError for anything else."""
    if isinstance(answer, (list, tuple)) or hasattr(answer, "__array_interface__"):
        return answer
    if isinstance(answer, dict):
        held = [v for v in answer.values() if isinstance(v, (list, tuple)) or hasattr(v, "__array_interface__")]
        if len(held) == 1:
            return held[0]
        if "actions" in answer:
            return answer["actions"]
    raise ValueError("cannot tell which of the answer's values are its steps")
