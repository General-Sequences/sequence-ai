# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A dataset of a robot's own units, read as its policy's: the robot's arm, run on what was recorded before.

A teleoperated recording, or a public dataset, holds what a robot observed and what it was sent, both as the robot
counts them. An arm's observation(raw) already turns the one into what its policy reads; recorded(row), which an arm may
have, says how a frame of such a dataset is that robot's:

    @sequence_ai.arm(name="my-so101-user")
    class MySo101_user:
        ...
        def recorded(self, row):                    # one frame -> (raw, native)
            seen, sent = row["observation.state"], row["action"]
            raw = {"motors": {m: seen[f"{m}.pos"] for m in MOTORS}, "instruction": row["task"],
                   "cameras": {"top": row["observation.images.top"]}}
            return raw, {"actions": [[radians(sent[f"{m}.pos"]) for m in MOTORS]]}

        def sample_recorded(self):                  # (a frame, the command the robot was sent then), for `sequence
            ...                                     # arm check`

In one sentence: `sequence train towels --dataset ./teleop --arm ./arm` -> each frame by its columns' own names (Row) ->
recorded(row): `raw`, the frame as observation(raw) takes it, and `native`, its command as the policy would have
answered it, one step -> an example (Recorded) is observation(raw) and the natives of the frames that follow, each made
of its own frame -> `sequence arm check` runs action(native, raw) once and says how far its command came back (apart).

What a robot recorded with its arm (connect(arm=, record=)) needs no recorded(row): it holds what observation(raw) was
given, and the steps that action() made, each turned back into the answer it was made of (sequence_ai.arms.taken).
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from timeit import repeat
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .._core.printable import shell_word
from ..engine.lerobot import _CAMERA, _VISUAL, _WIDE, Episodes, _wide
from ..engine.lerobot_check import _and, names_of, unasked_said
from ..engine.stack import _pictures
from ..errors import InvalidRequest
from ..markers import _Marked
from .check import _raised
from .robot import RobotArm
from .robot import load as load_arm
from .taken import Taken, Unfit, frame_said, one_answer, steps_of

__all__ = ["Numbers", "Recorded", "Row", "Unfit", "apart", "load", "needs_recorded", "one_step", "words"]

_ACTIONS = ("actions",)


class Numbers(np.ndarray):
    """A column's numbers in one frame: an array, each number by the name the dataset gives it too -
    row["action"]["shoulder_pan.pos"] - where it gives one (`names`, in their order)."""

    names: Tuple[str, ...] = ()
    column = ""

    @classmethod
    def of(cls, values: Any, column: str, names: Iterable[str] = ()) -> Numbers:
        """A copy of `values`, which `column` holds, by their `names`."""
        made = np.array(values).view(cls)
        made.column, made.names = column, tuple(names)
        return made

    def __getitem__(self, at: Any) -> Any:
        if not isinstance(at, str):
            return super().__getitem__(at)
        if at not in self.names:
            raise KeyError(f"{self.column} has no {at!r}: its numbers are named {', '.join(self.names)}" if self.names
                           else f"the dataset names none of {self.column}'s numbers: take {at!r} by its place")
        return super().__getitem__(self.names.index(at)).item()


class Row(Mapping):
    """One frame of a dataset, as an arm's recorded(row) is handed it: each column by the name the dataset has it by -
    its numbers an array (Numbers), a camera's picture (height, width, 3) uint8, a text a str - and the frame's
    instruction under "task". A KeyError for a name it does not have says which it has."""

    def __init__(self, columns: Sequence[str], read: Callable[[str], Any], cameras: Sequence[str] = ()) -> None:
        """`columns`: the names it has. `read`: what gives a column's value, as it is asked for. `cameras`: those of
        the dataset's cameras, read by its own names."""
        self._columns, self._read, self._cameras = columns, read, cameras

    @classmethod
    def of(cls, frame: Mapping) -> Row:
        """A frame written out, as an arm's sample_recorded() returns one: a column whose numbers the dataset names is
        {name: number}."""
        def read(column: str) -> Any:
            value = frame[column]
            if isinstance(value, Mapping):
                return Numbers.of(list(value.values()), column, value)
            if isinstance(value, str):
                return value
            return np.asarray(value, np.uint8) if np.ndim(value) > 2 else Numbers.of(value, column)

        return cls(list(frame), read)

    def __getitem__(self, column: str) -> Any:
        if column not in self._columns:
            raise KeyError(f"the dataset has no {column!r}: {self._instead(column)}")
        return self._read(column)

    def _instead(self, column: str) -> str:
        """What it has where it has no `column`; of a camera's, its cameras, and how to say that one of them is that."""
        named = column.startswith(_CAMERA)
        own = [c.removeprefix(_CAMERA) for c in self._cameras if c.startswith(_CAMERA) == named]
        if not own or "image" not in column:
            return f"it has {', '.join(self._columns)}"
        camera, one = shell_word(column.removeprefix(_CAMERA)), shell_word(own[0])
        if len(own) > 1 or one != own[0]:                   # one in quotes too: KeyError quotes what it says again
            one = "<its name>"
        return (f"its camera{' is' if len(own) == 1 else 's are'} {_and(own)}. Where "
                f"{'that' if len(own) == 1 else 'one of them'} is {camera}, say so as you train: --camera "
                f"{camera}={one}, or cameras={{{camera!r}: {one!r}}}")

    def __contains__(self, column: object) -> bool:
        return column in self._columns

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)


def load(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> RobotArm:
    """The arm `ref` names, as connect(arm=ref) takes it - its folder, written as a path, or its name - to read
    datasets with."""
    return load_arm(ref, api_key=api_key, base_url=base_url, doing="train")


def needs_recorded(arm: RobotArm) -> None:
    """InvalidRequest, saying what to write, for an arm that has no recorded(row): of a dataset that was not recorded
    with it."""
    from seq.arm import reads_rows

    if not reads_rows(type(arm.instance)):
        raise InvalidRequest(
            f"{arm.name} has no recorded(self, row), which reads a dataset of its robot's own units: write one that "
            "returns (raw, native) - raw, a frame as observation(raw) takes it, and native, the frame's action as the "
            "policy answers it, {\"actions\": [[...]]}",
            hint=None if arm.local else f"`sequence arm pull {shell_word(arm.name)}` moves this machine to its newest")


def one_step(got: Any) -> Tuple[Any, Any, np.ndarray]:
    """What recorded(row) returned, read: (raw, native, the step native holds as an array). Unfit for what is no pair,
    or a native that is not one step of numbers."""
    if not (isinstance(got, tuple) and len(got) == 2):
        raise Unfit(f"recorded(row) returns (raw, native), a pair, and it returned {type(got).__name__}")
    return (*got, one_answer(got[1], "recorded(row)'s native"))


def apart(given: Any, command: Any) -> Tuple[float, str]:
    """How far `given`, what action(native, raw) made of a recorded frame, is from `command`, what the robot was sent
    then: (the largest difference between two of their numbers, which one that is). Unfit where the two do not hold
    the same numbers."""
    sent, made = dict(_leaves(_handed(command))), _handed(given)
    # an answer of one step is a list of one command, or an array of one row
    steps = [made, *(made[:1] if isinstance(made, list) or np.ndim(made) else ())]
    held = next((h for h in map(dict, map(_leaves, steps)) if _shapes(h) == _shapes(sent)), None)
    if held is None:
        raise Unfit(f"action(native, raw) gives {_listed(dict(_leaves(steps[-1])))}, and sample_recorded()'s command "
                    f"holds {_listed(sent)}")
    each = [(float(off), f"{_said(at)}{_place(place)}") for at, v in sent.items()
            for place, off in np.ndenumerate(np.abs(held[at].astype(float) - v.astype(float)))]
    return max(each, key=lambda one: (one[0] != one[0], one[0]), default=(0.0, ""))         # a NaN before any number


class Recorded(Episodes):
    """A dataset of a robot's own units, its examples in its policy's: each frame through the robot's arm."""

    def __init__(self, data: Episodes, arm: RobotArm) -> None:
        """`data`, as it was read, through `arm`: the one it was recorded with, or one that has recorded(row)
        (needs_recorded). The numbers of every frame are turned here and kept: its actions, and what its statistics are
        of. An example's observation is made as it is asked for, with its pictures. `notes`: what its user is to know of
        it, a line each.

        InvalidRequest, naming the episode and the frame, where the arm raises, or makes of a frame what is no number
        or not of the first frame's shape."""
        self.__dict__.update(data.__dict__)
        self.arm, self._each = arm, threading.local()
        features = self.info["features"]
        self._names = {c: names_of(f) for c, f in features.items() if f["dtype"] not in _VISUAL or c in self.cameras}
        self._wide = {c for c in self._names if c not in self.cameras and _wide(features[c])}
        self._its = {name: column for column, name in self.called.items()}
        self._read_so_far = {data.action_column: data.action, **data.numbers}      # {column: a frame a row}
        capture = self.folder / "meta" / "capture.json"
        capture = json.loads(capture.read_text()) if capture.is_file() else {}
        self._taken = Taken(data, arm, capture.get("action", ()), capture.get("empty_task", ())) if capture.get("arm") \
            else None
        first = self._numbers(0)
        blank = self._blank(first)
        held = {at: np.empty((len(data), *v.shape), np.float32) for at, v in first.items()}
        for i in range(len(data)):
            numbers = self._numbers(i, blank)
            if _shapes(numbers) != _shapes(first):
                raise self._unlike(i, numbers, first)
            for at, value in numbers.items():
                held[at][i] = value
        for at, values in held.items():
            for i, *place in np.argwhere(~np.isfinite(values))[:1]:
                raise InvalidRequest(f"{self._made(i, at)} {_said(at)}{_place(place)} {values[(i, *place)]}: no "
                                     "policy learns from it - correct the arm, or leave that episode out of the "
                                     "dataset")
        self.action, self._seen = held.pop(_ACTIONS), held
        self.notes: List[str] = [] if self._taken is None else self._taken.play(self.action)
        # of a failure a policy learns nothing, so nothing is said of one
        learned, unasked = self._own_index[self.success].tolist(), set(self.unasked)
        unasked = [n for n in learned if n in unasked]
        if unasked:
            i = int(self.start[self._own_index.tolist().index(unasked[0])])
            # an arm may say something of its own for those, or hand its policy no words at all
            if not all(text.strip() for text in _texts(self._turned(i, blank)[0])):
                self.notes.append(f"{unasked_said(unasked, len(learned))}. The policy learns from them with no "
                                  "instruction")

    def columns(self) -> dict:
        """The numbers of every frame as the policy reads them (Episodes.columns), those in no picture or map."""
        return {**self._seen, _ACTIONS: self.action}

    def fingerprint(self, *, hz: Optional[float] = None, horizon: Optional[int] = None,
                    columns: Optional[Iterable[str]] = None) -> str:
        """What tells this dataset, through this arm, from another (Episodes.fingerprint)."""
        own = super().fingerprint(hz=hz, horizon=horizon, columns=columns)
        return hashlib.sha256(f"{own} {self.arm.sha256}".encode()).hexdigest()[:32]

    def sent(self, i: int, answer: Any) -> list:
        """The steps the robot is sent for `answer`, its policy's at frame i: what the arm's action() makes of it."""
        arm, method = type(self.arm.instance)(), self._way_back
        try:
            raw = one_step(arm.recorded(self._row(i, None)))[0] if self._taken is None else self._taken.raw(i)
            method = "observation(raw)"
            arm.observation(raw)                    # as on the robot: action() may need what it kept
            method = "action(native, raw)"
            return steps_of(arm.action(answer, raw))
        except Exception as exc:
            raise self._raises(i, method, exc) from exc

    def _observation(self, i: int) -> Any:
        return self._turned(i)[0]

    def _turned(self, i: int, blank: Optional[Mapping] = None) -> Tuple[Any, np.ndarray]:
        """Frame i in the policy's units: (its observation, its action). `blank`: what stands for its pictures."""
        mine, method = self._each, self._way_back
        if not hasattr(mine, "arm"):            # one a thread: an arm may keep something of the frame it had last
            mine.arm = type(self.arm.instance)()
        try:
            if self._taken is None:
                raw, _, action = one_step(mine.arm.recorded(self._row(i, blank)))
            else:
                raw = self._taken.raw(i, blank)
                action = self._taken.answer(mine.arm, i, raw)
            method = "observation(raw)"
            return _handed(mine.arm.observation(raw)), action
        except Unfit as exc:
            raise InvalidRequest(f"{frame_said(self, i)}: {self.arm.name}'s {exc}") from None
        except Exception as exc:
            raise self._raises(i, method, exc) from exc

    def _raises(self, i: int, method: str, exc: Exception) -> InvalidRequest:
        """What the arm's `method` raised of frame i."""
        return InvalidRequest(f"{frame_said(self, i)}: {self.arm.name}'s {method} raised "
                              f"{_raised(exc, Path(self.arm.module.__file__).parent)}")

    @property
    def _way_back(self) -> str:
        """The arm's method that says what a frame's action is in the policy's units."""
        return "recorded(row)" if self._taken is None else "answered(command, state)"

    def _row(self, i: int, blank: Optional[Mapping]) -> Row:
        def read(column: str) -> Any:
            if column == "task":
                return self.asked(i)
            column = self._its.get(column, column)
            if column in self.cameras:
                return self._picture(column, int(self.episode[i]), i) if blank is None else blank[column]
            if column in self._wide:
                return Numbers.of(self._map(column, i), column)
            if column not in self._read_so_far:
                self._read_so_far[column] = self._column(column)
            value = self._read_so_far[column][i]
            return value[0] if value.dtype == object else Numbers.of(value, column, self._names[column])

        return Row((*(self.called.get(c, c) for c in self._names), "task"), read,
                   [c for c in self.cameras if c not in self.called])

    def _numbers(self, i: int, blank: Optional[Mapping] = None) -> Dict[tuple, np.ndarray]:
        """{where the policy reads it: each number and array of frame i that is no picture and no map}, its action
        beside them."""
        observation, action = self._turned(i, blank)
        return {**{at: v for at, v in _leaves(observation)
                   if v.dtype != np.uint8 and v.size <= _WIDE and not _pictures(v)}, _ACTIONS: action}

    def _blank(self, first: Dict[tuple, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        """What stands for the pictures while the numbers of every frame are read: black, a pixel each, as large as the
        arm makes them, which it then has no need to resize, or as its own, where the arm crops them or says their
        size. Of those that give the numbers its own pictures give (`first`, frame 0's), the one it is quickest with;
        None, its own, where none does: the arm reads a number off what they show."""
        own = {camera: self._picture(camera, 0, 0).shape for camera in self.cameras}
        made = [v.shape for _, v in _leaves(self._turned(0)[0]) if v.dtype == np.uint8 and v.shape[2:] == (3,)]
        fit = []
        for sizes in (*(dict.fromkeys(own, size) for size in dict.fromkeys([(1, 1, 3), *made])), own):
            blank = {camera: np.zeros(size, np.uint8) for camera, size in sizes.items()}
            try:
                numbers = self._numbers(0, blank)
            except InvalidRequest:
                continue
            if _shapes(numbers) == _shapes(first) and all(np.array_equal(numbers[at], first[at], equal_nan=True)
                                                          for at in first):
                fit.append((min(repeat(partial(self._numbers, 0, blank), number=1, repeat=3)), len(fit), blank))
        return min(fit, default=(0, 0, None))[-1]

    def _made(self, i: int, at: tuple = ()) -> str:
        """Frame i, and the method of the arm that made what is at `at` of it."""
        method = self._way_back if at == _ACTIONS else "observation(raw)"
        return f"{frame_said(self, i)}: {self.arm.name}'s {method} made"

    def _unlike(self, i: int, numbers: Dict[tuple, np.ndarray], first: Dict[tuple, np.ndarray]) -> InvalidRequest:
        for at, value in numbers.items():
            if at in first and value.shape != first[at].shape:
                return InvalidRequest(f"{self._made(i, at)} {_said(at)} of shape {value.shape}, and of "
                                      f"{first[at].shape} from the first frame: every frame's are alike")
        numbers, first = ({at: v for at, v in held.items() if at != _ACTIONS} for held in (numbers, first))
        return InvalidRequest(f"{self._made(i)} {_listed(numbers)}, and {_listed(first)} from the first frame: every "
                              "frame's are alike")


def _handed(value: Any) -> Any:
    """`value`, an arm's, as a policy is handed it: what a marker marks (Video, Depth, Tactile) alone, and each number
    and list of numbers an array."""
    if isinstance(value, _Marked):
        value = value.value
    if isinstance(value, Mapping):
        return {k: _handed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and not (value and all(isinstance(v, (int, float, np.number)) for v in value)):
        return [_handed(v) for v in value]
    return np.asarray(value) if isinstance(value, (list, tuple, bool, int, float, np.generic, np.ndarray)) else value


def _leaves(value: Any, at: tuple = ()) -> Iterator[Tuple[tuple, np.ndarray]]:
    """(where, array) for each array of numbers in a _handed value, in its own order."""
    if isinstance(value, (dict, list)):
        for k, v in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _leaves(v, (*at, k))
    elif isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        yield at, value


def words(observation: Any) -> List[str]:
    """What an observation says in words, each once."""
    return list(dict.fromkeys(filter(str.strip, _texts(observation))))


def _texts(value: Any) -> Iterator[str]:
    """Each text in a _handed value."""
    if isinstance(value, (dict, list)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from _texts(v)
    elif isinstance(value, str):
        yield value


def _shapes(numbers: Dict[tuple, np.ndarray]) -> Dict[tuple, tuple]:
    return {at: v.shape for at, v in numbers.items()}


def _said(at: tuple) -> str:
    return ".".join(map(str, at))


def _place(place: Iterable[int]) -> str:
    return "".join(f"[{i}]" for i in place)


def _listed(numbers: Dict[tuple, np.ndarray]) -> str:
    return ", ".join(_said(at) + (f" {v.shape}" if v.shape else "") for at, v in numbers.items()) or "no number"
