# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a robot recorded with its arm (connect(arm=, record=)): what it sent at each frame, and the answer of its policy's
that the step its motors took then was made of.

    taken = Taken(data, arm, keys)                  # data: the dataset, as engine.lerobot.Episodes reads it
    raw = taken.raw(i)                              # frame i, as the arm's observation(raw) had it
    answer = taken.answer(arm.instance, i, raw)     # its step, as the policy answers one
    taken.play(answers)                             # those of every frame, checked: what is to be said of them

In one sentence: how far a step of the arm's action() moves with each number of an answer says how far an answer is from
the one a step was made of -> each frame's is moved by that until action() makes of it the very step its motors took
(_found) -> play() has action() make the steps of whole answers, as on the robot, and refuses an arm whose steps are not
the ones taken.

WHY action() is asked, and nothing is written: it is the arm's own code for units, zeros, signs and limits, so that a
step is turned back by what made it. One that does not say what the answer was - a rotation as angles, a gripper that is
open or closed - is turned back by the arm's answered(self, command, state), where it has one: the answer behind one
step, {"actions": [[...]]}, `state` as action() has it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from .._core.dataset import _rows_of
from ..act.gate import _name, _number, _numbers_in
from ..engine.lerobot import Episodes, _nest
from ..errors import InvalidRequest
from .check import _raised
from .robot import RobotArm

__all__ = ["Taken", "Unfit", "frame_said", "one_answer", "steps_of"]

_TRIES = 40             # how many times an answer is moved towards the one a step was made of
_ROUNDING = 2e-6        # of a number: what 32 bits round off it, on its way there and back
_SAME = 1e-3            # of a step's largest number, or of 1: what another zero, sign or unit is past


class Unfit(ValueError):
    """What an arm's method returned is not what it is to return."""


class _Raised(InvalidRequest):
    """A method of the arm's raised."""


class _OtherNumbers(InvalidRequest):
    """action() makes a step of other numbers than were taken."""


def one_answer(native: Any, said: str) -> np.ndarray:
    """The one step of numbers `native` holds, which the arm's method `said` returned. Unfit where it holds none, or
    more."""
    steps = _rows_of(native)
    count = 0 if steps is None else len(steps)
    if count != 1:
        raise Unfit(f"{said} holds {count or 'no'} steps: it is the policy's answer of the one step the frame holds, "
                    "{\"actions\": [[...]]}")
    return np.asarray(steps[0])


def steps_of(made: Any) -> list:
    """The steps an arm's action() returned: a list of them, an array of them, or one alone."""
    several = np.ndim(made) > 1 if not isinstance(made, (list, tuple)) else not all(map(_number, made))
    return list(made) if several else [made]


def frame_said(data: Episodes, i: int) -> str:
    """Frame i of `data` in words: its dataset, its episode there and its place in it."""
    episode = int(data.episode[i])
    return f"{data.folder}: episode {int(data._own_index[episode])}, frame {i - int(data.start[episode])}"


class Taken:
    """The frames of a dataset recorded with an arm, and the answers behind the steps in them."""

    def __init__(self, data: Episodes, arm: RobotArm, keys: Sequence[Sequence], empty: Sequence = ()) -> None:
        """`data`, recorded with `arm`. `keys`: where each number of a step was in it, in the dataset's order; none for
        a step that is a list or an array. `empty`: where its robot, which was asked nothing in any episode, sent a task
        with no word in it. InvalidRequest, saying what to write, where the arm has no answered(command, state) and a
        step's answer is not to be found without."""
        self.data, self.name, self.keys, self._empty = data, arm.name, [tuple(at) for at in keys], tuple(empty)
        self.took = data.action.astype(float)               # a frame a row, as the motors took them
        self._arm, self._folder = type(arm.instance)(), Path(arm.module.__file__).parent
        # how action() takes an answer: an array, and no dict that holds one; and all its steps, and no fewer
        self._bare = self._whole = False
        self._black = {c: np.zeros(data.info["features"][c]["shape"], np.uint8) for c in data.cameras}
        self.answers: Optional[np.ndarray] = None
        from seq.arm import says_answers

        if not says_answers(type(self._arm)):
            try:
                self.answers = self._found()
            except (_Raised, _OtherNumbers) as exc:
                raise self._unsaid(exc.message) from exc.__cause__

    def raw(self, i: int, blank: Optional[Mapping] = None) -> Any:
        """What the robot sent at frame i. `blank`: what stands for its pictures, and none of its maps is read."""
        data = self.data
        columns = {c: v[i] for c, v in data.numbers.items()}
        for c in data.maps:
            columns[c] = data._map(c, i) if blank is None else np.zeros(data.info["features"][c]["shape"], np.float32)
        for c in data.cameras:
            columns[data.called.get(c, c)] = data._picture(c, int(data.episode[i]), i) if blank is None else blank[c]
        columns["task"] = data.asked(i)
        sent = data._as_sent(columns)
        if self._empty:                             # its robot sent a task with no word in it, and so none is kept
            _nest(sent, self._empty, "")
        return sent

    def answer(self, arm: Any, i: int, raw: Any) -> np.ndarray:
        """The policy's answer that the step of frame i was made of, `raw` what the robot sent then."""
        if self.answers is not None:
            return self.answers[i]
        answered = arm.answered(self._command(i), raw)
        self._bare = not isinstance(answered, Mapping)
        return one_answer(answered, "answered(command, state)")

    def play(self, answers: np.ndarray) -> List[str]:
        """`answers`, a frame a row, played as a robot plays its policy's, and InvalidRequest where action() does not
        make of them the steps taken. Where answered() says what they are, some of the steps may be none of action()'s -
        a person's, ones the robot's own loop changed -, which is said: a line for the user, if any."""
        data, most = self.data, np.abs(self.took).max(0)
        # a motor of whole ticks may come back one off, cut to the one below
        near = np.maximum(_SAME * np.maximum(1, most), (most > 1) & (self.took == np.rint(self.took)).all(0))
        try:
            made = self._played(answers, near)
        except _OtherNumbers as exc:
            return [f"{exc.message}: what is learned of them is what answered() says"]
        far = ~(_apart(made, self.took) <= near)
        other = far.any(1)
        if not other.any():
            return []
        i = int(np.argmax(other))
        at = int(np.argmax(far[i]))
        said = (f"{frame_said(data, i)}: {self.name}'s action() makes {self._cell(i, at, made[i, at])} of what its "
                f"answered() says of {self._cell(i, at)}")
        policys = ~data._column("intervention").reshape(-1)
        wrong, sent = int((other & policys).sum()), int(policys.sum())
        if 2 * wrong > sent:
            raise InvalidRequest(f"{said}, and not the step taken of {wrong} of the {sent} the policy sent: each is to "
                                 "undo the other")
        return [f"{said}: {other.sum()} of the {len(other)} steps are none of action()'s, and are learned as "
                "answered() says"]

    def _played(self, answers: np.ndarray, near: np.ndarray) -> np.ndarray:
        """The step action() makes of each frame's answer, a frame a row, asked for one after another as on the robot:
        a whole answer at a time, its steps sent before the next. InvalidRequest where that makes other steps than each
        frame's own answer asked for there, which is what is learned."""
        data, made = self.data, self.took.copy()
        for i, end in zip(data.start.tolist(), data.end.tolist()):
            while i < end:
                self._ask("observation", i, self.raw(i, self._black))       # action() may need what it kept
                sent = self._sends(answers[np.minimum(np.arange(i, i + data.horizon), end - 1)], i)[:end - i]
                frames = range(i, i + len(sent))
                if self.answers is None:                                    # else found to be the steps taken
                    made[frames] = [self._alone(answers[k], k) for k in frames]
                for step, at in np.argwhere(~(_apart(sent, made[frames]) <= near))[:1].tolist():
                    raise self._mixed(answers, i, i + step, at, sent[step, at], near[at])
                i += len(sent)
        return made

    # --- an answer, found ---------------------------------------------------------------------------------------------
    def _found(self) -> np.ndarray:
        """The answer behind each frame's step, a frame a row, by action() alone."""
        rest, declared = self._at_zero()
        width = declared or len(rest)
        slopes = np.stack([self._slope(rest, k, width) for k in range(width)], axis=1)
        if not declared:                                    # as many as a step has, but for the last it makes no use of
            slopes = slopes[:, :1 + max(np.flatnonzero(slopes.any(0)), default=width - 1)]
        unsaid = _undetermined(slopes)
        if unsaid:
            raise self._unsaid(f"{self.name}'s action() makes steps that do not say what "
                               f"{', '.join(f'actions[{k}]' for k in unsaid)} of the answer was")
        back = np.linalg.pinv(slopes).T
        answers = (self.took - rest) @ back
        near = _ROUNDING * (np.abs(rest) + np.abs(slopes) @ np.abs(answers).max(0))
        left = np.arange(len(answers))
        for _ in range(_TRIES):
            sent = np.stack([self._alone(answers[i], i) for i in left])
            off, far = sent - self.took[left], ~(_apart(sent, self.took[left]) <= near)
            left, off, far = left[far.any(1)], off[far.any(1)], far[far.any(1)]
            if not len(left):
                return answers
            answers[left] -= off @ back
        raise self._unsaid(f"{frame_said(self.data, left[0])}: no answer was found that {self.name}'s action() sends "
                           f"{self._cell(left[0], int(np.argmax(far[0])))} for")

    def _at_zero(self) -> tuple:
        """(the step action() makes of an answer of zeros, how many numbers the arm's sample() says an answer has: None
        where it says none)."""
        said = self._arm.sample()[1] if callable(getattr(self._arm, "sample", None)) else None
        rows, refused = _rows_of(said), []
        width = self.took.shape[1] if rows is None else rows.shape[1]
        for self._bare in (False, True) if rows is None else (not isinstance(said, Mapping),):
            self._whole = False
            try:
                return self._alone(np.zeros(width), 0), None if rows is None else width
            except InvalidRequest as exc:
                refused.append(exc)
        raise min(refused, key=lambda exc: isinstance(exc, _Raised))        # what it made, before what it raised

    def _slope(self, rest: np.ndarray, k: int, width: int) -> np.ndarray:
        """How far each number of a step moves with number k of an answer."""
        # a step of 1 tells a gripper's two ends apart, and one of 0.1 stays within a joint's limits
        each = [(self._alone(far * np.eye(width)[k], 0) - rest) / far for far in (1.0, -1.0, 0.1, -0.1)]
        return max(each, key=np.linalg.norm)

    # --- the arm, asked -----------------------------------------------------------------------------------------------
    def _ask(self, method: str, i: int, *given: Any) -> Any:
        try:
            return getattr(self._arm, method)(*given)
        except Exception as exc:
            raise _Raised(f"{frame_said(self.data, i)}: {self.name}'s {method}() raised "
                          f"{_raised(exc, self._folder)}") from exc

    def _alone(self, answer: np.ndarray, i: int) -> np.ndarray:
        """The step action() makes of `answer`, asked for by itself at frame i."""
        if not self._whole:
            try:
                return self._sends(answer[None], i)[0]
            except _Raised:
                self._whole = True
        return self._sends(np.tile(answer, (self.data.horizon, 1)), i)[0]

    def _sends(self, answers: np.ndarray, i: int) -> np.ndarray:
        """The steps action() makes of `answers`, asked for at frame i: a row each, of the numbers `took` has."""
        rows = answers.astype(np.float32)
        made = self._ask("action", i, rows if self._bare else {"actions": rows}, self.raw(i, self._black))
        sent = []
        for step in steps_of(made):
            numbers = _numbers_in(step)
            keys = self.keys or list(numbers)
            if isinstance(step, Mapping) != bool(self.keys) or set(keys) != set(numbers) or (
                    len(keys) != self.took.shape[1]):
                held = ", ".join(map(_name, self.keys)) or f"{self.took.shape[1]} numbers in a row"
                raise _OtherNumbers(f"{self.data.folder}: {self.name}'s action() makes a step of "
                                    f"{', '.join(map(_name, numbers)) or 'no number'}, and the steps recorded here "
                                    f"hold {held}")
            sent.append([float(numbers[at]) for at in keys])
        return np.array(sent)

    def _command(self, i: int) -> Any:
        """The step of frame i, as action() made it."""
        if not self.keys:
            return self.took[i].copy()
        step: dict = {}
        for at, value in zip(self.keys, self.took[i].tolist()):
            _nest(step, at, value)
        return step

    # --- what is wrong with it ----------------------------------------------------------------------------------------
    def _cell(self, i: int, at: int, value: Any = None) -> str:
        """A number of the step of frame i by its name: as the motors took it, or `value`."""
        name = _name(self.keys[at]) if self.keys else f"number {at}"
        return f"{name} {self.took[i, at] if value is None else value:.6g}"

    def _unsaid(self, why: str) -> InvalidRequest:
        return InvalidRequest(f"{why}: write answered(self, command, state) in its arm.py, which returns the answer "
                              "behind `command`, one step of action()'s, {\"actions\": [[...]]}")

    def _mixed(self, answers: np.ndarray, asked: int, i: int, at: int, sent: float, near: float) -> InvalidRequest:
        """Of a step action() makes another way in the answer asked for at frame `asked` than at its own frame, i: what
        of, its number `at` being `sent` there."""
        made = f"{frame_said(self.data, i)}: {self.name}'s action() makes"
        learned = f"so that the {self.data.horizon} steps learned as one answer are not the ones taken"
        if _apart(self._alone(answers[i], asked)[at], sent) <= near:
            return InvalidRequest(f"{made} each step of an answer from where the robot was when it was asked for, "
                                  f"{learned}: have the policy answer where to go, and action() send that")
        return InvalidRequest(f"{made} a step of more rows of its answer than its own, {learned}: have it make each of "
                              "its own row, and smooth them in the function given to connect(move=)")


def _apart(some: Any, others: Any) -> np.ndarray:
    """How far each number of some steps is from the others': an angle by less than a turn, pi and -pi being one."""
    off = np.abs(some - others)
    return np.minimum(off, np.minimum(np.abs(off - 2 * np.pi), np.abs(off - 360)))


def _undetermined(slopes: np.ndarray) -> list:
    """Which numbers of an answer no step says: `slopes`, how far each number of a step (a row) moves with each of an
    answer's (a column)."""
    each = slopes / np.maximum(np.linalg.norm(slopes, axis=0), 1e-30)

    def rank(columns: np.ndarray) -> int:
        return int(np.linalg.matrix_rank(columns, tol=1e-4)) if columns.size else 0

    whole = rank(each)
    return [k for k in range(each.shape[1]) if whole < each.shape[1] and rank(np.delete(each, k, axis=1)) == whole]
