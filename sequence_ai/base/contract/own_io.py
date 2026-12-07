"""
What a policy of its own inputs declares (contract 0.5.24): whether its inputs reach it as torch tensors - and what an
eval plays of its answers (rows_of). A policy that declares nothing is sent and handed what it is today.

`observations=seq.Observations(...)` and `seq.Stream(...)`, which said which keys of an observation a policy read at
which steps, are gone: a policy is handed every observation as its robot sends it, and one that reads more than the
newest keeps them in an @seq.observe method (on self, or in episode.state). A spec or a deploy that still names them
is refused as any unknown field is.

"""
from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

__all__ = ["rows_of"]


def rows_of(answer: Any, actions: Any = None) -> list:
    """The rows of a policy's own answer that play, in order, each one step's action as the benchmark's step or the
    robot takes it. `actions`: what its caller says of the rows, a dict or an object - each element of the field its
    `key` names (the answer itself for none) is a row, a dict one too, cut at its `open_loop_horizon`. Without it, the
    default: a dict, or a list of numbers, is one action; a list of dicts, a list of lists of one length, or a 2-D
    array, plays row by row; a ragged or deeper nesting is refused, saying the shapes that play - and a number, a text
    or any other object is one action, as before. A list of dicts plays from contract 0.5.59, when the adapter that
    turned one into actions went: a benchmark plays a policy's actions as its own step takes them.
    

"""
    if actions is not None:
        key = actions.get("key") if isinstance(actions, dict) else actions.key
        horizon = actions.get("open_loop_horizon") if isinstance(actions, dict) else actions.open_loop_horizon
        where = "answer" if key is None else f"answer's {key!r} field"
        if key is not None:
            if not isinstance(answer, Mapping) or key not in answer:
                raise ValueError(f"the policy's answer has no {key!r} field, which holds the rows to play")
            answer = answer[key]
        if isinstance(answer, (Mapping, str, bytes)) or not (isinstance(answer, (list, tuple))
                                                             or (getattr(answer, "ndim", 0) or 0) >= 1):
            raise ValueError(f"the policy's {where} is {type(answer).__name__}, not a list of rows or an array of them")
        rows = list(answer)
        if not rows:
            raise ValueError(f"the policy's {where} holds no rows to play")
        return rows[:horizon] if horizon else rows
    ndim = getattr(answer, "ndim", None)
    if isinstance(ndim, int) and not isinstance(answer, (Mapping, str, bytes)):
        if ndim <= 1:
            return [answer]
        if ndim == 2:
            return list(answer)
        raise ValueError(_unplayable(f"an array of {ndim} dimensions"))
    if isinstance(answer, (list, tuple)):
        if all(isinstance(v, numbers.Number) for v in answer):
            return [answer]
        if all(isinstance(v, (list, tuple)) or getattr(v, "ndim", None) == 1 for v in answer):
            lengths = [len(v) for v in answer]
            if len(set(lengths)) == 1:
                return list(answer)
            raise ValueError(_unplayable(f"a list of lists of lengths {', '.join(map(str, lengths))}"))
        if all(isinstance(v, Mapping) for v in answer):
            return list(answer)
        kinds = dict.fromkeys("numbers" if isinstance(v, numbers.Number) else "lists" if isinstance(v, (list, tuple))
                              else type(v).__name__ for v in answer)
        raise ValueError(_unplayable(f"a list of {' and '.join(kinds)}"))
    return [answer]


def _unplayable(what: str) -> str:
    return (f"the policy's answer is {what}, which plays neither as one action (a dict, or a list of numbers) nor row by "
            "row (a list of dicts, a list of lists of one length, or a 2-D array): return one of these")
