# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A LeRobot dataset read to train on: each frame's observation, with the actions that followed it.

    from sequence_ai.engine.lerobot import Episodes

    data = Episodes("towels", hz=15, horizon=15)       # a folder in LeRobot's v3.0 or v2.1 form
    example = data[1200]
    example["observation"]     # {"observation.images.top": (480, 640, 3) uint8, "observation.state": ..., "task": ...}
    example["actions"]         # (15, 6): one a step at 15 a second, the episode's last repeated past its end
    example["mask"]            # (15,): False there
    example["success"]         # whether its episode is a success
    example["intervention"]    # (15,): whether a person drove each step
    data.learned().frames      # the examples a policy learns from, by their numbers
    data.hand(["advantage"])   # a column of your own, which each example has from now on: example["columns"]

In one sentence: meta/info.json says what each frame holds and where -> the numbers of every frame are read once and
kept -> example i is frame i's observation, its pictures decoded from their video or their file as it is asked for and
its maps (a depth camera's numbers, a cloud of points) read from theirs, and the next `horizon` actions, each a step of
the policy's own rate after the last -> while a run goes on, what it has decoded stays in memory for its next pass over
the dataset, as much as a quarter of the machine's holds.

A dataset `sequence data export` wrote gives each observation under the names the robot sent it by, so a policy is
trained on what it will be handed. An episode is a failure where the dataset says so of it (lerobot_check): `success` in
its meta/episodes, else a column of its frames that is true of some episode and of no frame of this one. A dataset that
says it of none is one of demonstrations. An episode that cannot be trained on - its video cut short, a NaN among its
actions - is left out, and `left_out` says why.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import math
import mmap
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np

from sequence_ai.base.codec.marked import on_one_thread
from sequence_ai.base.contract.robot_io import recorded_sizes

from ..errors import InvalidRequest, MissingPackage
from . import stack
from .lerobot_check import (
    _DRIVEN,
    _VISUAL,
    _WIDE,
    _inside,
    _reading,
    action_of,
    check,
    columns_named,
    data_files,
    names_of,
    no_action,
    observed,
    one_number,
    read_capture,
    read_info,
    says_nothing,
    with_numpy,
)

__all__ = ["Episodes", "Learned", "Together", "stats"]

_NEAR = 64                      # how many frames after a keyframe the next one is looked for, before any is decoded
_BLOCK = 64 << 20               # the bytes of memory that pictures are kept in side by side
_CAMERA = "observation.images."         # LeRobot's columns of cameras, before each one's name; openpi's have no such
_LIMITS = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")      # a container's, of memory
# how many videos stay open, whichever threads read them: each is a file open, where a Mac's shell gives a process 256,
# and megabytes of decoded pictures
_OPEN_VIDEOS = 64
_NO_POSITION = re.compile(r"delta|relative|offset|velocity")     # in what `mode` calls an action, whatever else it says
_JOINT_VECTORS = ("observation.state", "action")
_GRIPPER_OVERRUN = 0.2                 # a gripper can move a little past its recorded stops
_PERCENT_OPENINGS = {"%", "pct", "percent", "percentage", "0-100", "0..100", "0 to 100", "range_0_100",
                     "-100..100", "-100 to 100", "range_m100_100"}


class _JointLayout(NamedTuple):
    names: dict[str, tuple]                 # {each vector: what the recording calls its joints}
    radians: list[int]
    radians_limit: float | None
    grippers: list[int]


def _absolute(action: Mapping) -> bool:
    """Whether what an action column says of its `mode` leaves its numbers positions, and no steps from one."""
    mode = action.get("mode")
    said = mode.strip().lower() if isinstance(mode, str) else ""
    return said in ("", "none", "unknown", "unspecified") or (
        said.startswith(("position", "absolute")) and _NO_POSITION.search(said) is None)


def _from_one(joints: Iterable[str], *, first: int = 1) -> list[str]:
    """These joints as i2rt's driver and raiden count them, from 1, where they are counted from `first`: left_joint_0 is
    left_joint_1, and left_joint1 is it too."""
    return [re.sub(r"joint_?(\d+)$", lambda at: f"joint_{int(at[1]) + 1 - first}", joint) for joint in joints]


def _joint_layout(folder: Path, features: Mapping, recipe: Mapping, action_column: str) -> _JointLayout | None:
    """Check the vector headers before any retiming or training on the alternate named layout."""
    layout = recipe.get("joint_layout")
    if not isinstance(layout, Mapping):
        return None
    order, widths = layout.get("joint_order"), recipe.get("widths")
    if not isinstance(order, (list, tuple)) or not order or not all(isinstance(joint, str) for joint in order):
        return None
    shapes = {column: features.get(column, {}).get("shape") for column in _JOINT_VECTORS}
    alternate = [len(order)] in shapes.values()
    widths = widths if isinstance(widths, Mapping) else {}
    needed = dict.fromkeys(_JOINT_VECTORS, len(order)) if alternate else widths
    for column, shape in shapes.items():
        width = needed.get(column)
        if width is not None and shape != [width]:
            raise InvalidRequest(f"{folder}: {column} needs {width} numbers per frame. Choose a recording whose "
                                 "observation.state and action use the same training layout.")
    if not alternate:
        return None
    if action_column != "action":
        raise InvalidRequest(f"{folder}: the alternate joint layout must be trained using the action column.")

    target = tuple(joint.removesuffix(".pos") for joint in order)
    positions = {}
    for kind in ("radians", "grippers"):
        names = layout.get(kind)
        names = names if isinstance(names, (list, tuple)) else ()
        positions[kind] = [i for i, joint in enumerate(order) if joint in names]
    radians, grippers = positions["radians"], positions["grippers"]
    for column in _JOINT_VECTORS:
        feature = features[column]
        actual = tuple(joint.removesuffix(".pos") for joint in names_of(feature))
        if actual != target and _from_one(actual) != _from_one(target, first=0):
            raise InvalidRequest(f"{folder}: {column} must give joint names in the order {', '.join(target)}.")
        units = feature.get("units")
        units = [units] * len(order) if isinstance(units, str) else units
        units = units if isinstance(units, list) else ()
        words = [unit.strip().lower() if isinstance(unit, str) else "" for unit in units]
        if any(unit not in ("", "rad", "radian", "radians") for i, unit in enumerate(words) if i in radians):
            raise InvalidRequest(f"{folder}: {column} must record its joint positions in radians.")
        if any(unit in _PERCENT_OPENINGS for i, unit in enumerate(words) if i in grippers):
            raise InvalidRequest(f"{folder}: {column} records gripper openings as percentages. "
                                 "Use openings from 0 to 1.")
    if not _absolute(features["action"]):
        raise InvalidRequest(f"{folder}: action must give absolute joint positions.")
    limit = layout.get("radians_limit")
    limit = limit if type(limit) in (int, float) and 0 < limit < math.inf else None
    return _JointLayout({column: names_of(features[column]) for column in _JOINT_VECTORS}, radians, limit, grippers)


def _check_joint_ranges(folder: Path, column: str, values: np.ndarray, episodes: np.ndarray,
                        layout: _JointLayout) -> None:
    """InvalidRequest for a number of a named joint that cannot be one, which says the first: whose it is, and in which
    of the `episodes`, one a row."""
    limit, past = layout.radians_limit, _GRIPPER_OVERRUN
    held, turns, openings = np.isfinite(values), np.zeros(values.shape[1], bool), np.zeros(values.shape[1], bool)
    turns[layout.radians], openings[layout.grippers] = limit is not None, True
    for wrong, why in ((~held, "must give finite joint positions and gripper openings"),
                       (turns & (np.abs(values) > (limit or 0)),
                        f"has joint positions outside ±{limit or 0:g} radians"),
                       (openings & ((values < -past) | (values > 1 + past)), "has gripper openings outside 0 to 1")):
        if wrong.any():
            row, joint = np.argwhere(wrong)[0]
            raise InvalidRequest(f"{folder}: {column} {why}: {layout.names[column][joint]} is {values[row, joint]:g} "
                                 f"in episode {episodes[row]}.")


class Learned(NamedTuple):
    """What a policy learns of a dataset, where its loss does not say so itself: the frames that begin a chunk of its
    actions, by their numbers, and what they are of."""

    frames: np.ndarray
    whole: int          # episodes learned from end to end
    taken: int          # episodes a person took over, learned where they drove
    steps: int          # how many of the frames are of those
    short: int          # how many times a person drove less than a chunk, from which nothing is learned
    failures: int       # episodes labelled a failure: nothing is learned of them either


class Episodes:
    """A LeRobot dataset, a frame an example: len() of them, each read by its number. `left_out` says why of each
    episode, by its number in the dataset, that is not among them, and `unread` of each column of the observations that
    an example leaves out."""

    handed: dict = {}           # {an argument of the loss: what its column holds, a frame a row} (hand)

    def __init__(self, folder: str | os.PathLike, *, hz: float, horizon: int,
                 cameras: Optional[Mapping[str, str]] = None, action_column: str | None = None,
                 state_column: str | None = None, camera_columns: set[str] | None = None,
                 videos: bool = True, recording_fps: int | None = None,
                 resample_next_state_actions: bool = False, training_data: Mapping | None = None) -> None:
        """The dataset in `folder`, for a policy that plays `hz` steps a second and answers `horizon` of them.
        `cameras`: {the name the policy, or the arm it is read with, has for a camera: the dataset's own for it}, for
        those it is read under another name (default: none). `camera_columns` gives the views that the policy reads,
        defaulting to all. `videos=False`: of one whose videos are not here, everything but them. InvalidRequest, saying
        why, for a folder that is no dataset, one whose rate `hz` does not divide, one with no episode to train on, or
        no such camera. `recording_fps`: the rate a policy expects. `resample_next_state_actions` keeps complete steps
        of that rate in a faster recording, if each action really is the state of the next source frame.
        `training_data` can declare a named joint layout beside the policy's usual vector widths."""
        self.folder, self.hz, self.horizon = Path(folder), float(hz), int(horizon)
        self.info = read_info(self.folder)
        self.fps, features = float(self.info["fps"]), self.info["features"]
        self._source_stride = 1
        if recording_fps is not None and abs((times := self.fps / recording_fps) - 1) > 1e-6:
            multiple = times > 1 and abs(round(times) - times) <= 1e-6 * times
            copy = (f", or a copy of this one that keeps one frame in {times:g}, with each action set to the state of "
                    "the next frame kept" if multiple else "")
            self._rate_refusal = (f"{folder} was recorded at {self.fps:g} fps, and this policy trains on "
                                  f"{recording_fps} fps only. Use a recording at {recording_fps} fps{copy}.")
            if not (multiple and resample_next_state_actions and recording_fps == self.hz):
                raise InvalidRequest(self._rate_refusal)
            self._source_stride = round(times)
        self.stride = round(self.fps / hz) if math.isfinite(self.fps) else 0
        if self.stride < 1 or abs(self.stride * hz - self.fps) > 1e-6 * self.fps:
            meant = max(1, self.stride) * hz                # of a robot that runs late, at the policy's rate
            raise InvalidRequest(f"{folder} holds {self.fps:g} frames a second and the policy plays {hz:g}: " + (
                f"if its robot was to observe {meant:g} a second and ran late, write it again with sequence data "
                f"export --fps {meant:g}" if self.exported and abs(self.fps - meant) < 0.15 * meant else
                "train on a dataset whose frame rate is a whole multiple of the policy's hz"))
        self.stride //= self._source_stride
        self.action_column = action_column or action_of(features)
        if action_column is not None and action_column not in features:
            raise InvalidRequest(f"{folder} has no action column named {action_column!r}")
        if self.action_column is None:
            raise InvalidRequest(f"{folder} has {no_action(features)}")
        layout = _joint_layout(self.folder, features, training_data or {}, self.action_column)
        with _reading(self.folder):
            self._sent, self._sizes = self._sent_as(), recorded_sizes(features, read_capture(self.folder))
            self._read(features, state_column=state_column, camera_columns=camera_columns, videos=videos,
                       joint_layout=layout)
            for column in self._sent.keys() & self.numbers.keys():  # a number sent alone is a list of one in its column
                values = self.numbers[column]
                self.numbers[column] = values.reshape(len(values), *self._sent[column].get("shape", values.shape[1:]))
        self.passed_by: dict = {}       # {a name asked for that it is read by as it is: that it lacks the other, said}
        self.called = self._called(cameras or {})

    def _called(self, cameras: Mapping[str, str]) -> dict:
        """{a camera's column: the one an example has it under} of those of `cameras` that this dataset has. One it has
        under the name asked for, and not under the other, is as it is: for another of several datasets to have the
        other (passed_by). A robot's recording keeps the keys its robot sent, which its policy or its arm reads: only
        those that trade names with one another have each other's pictures."""
        its = {column.removeprefix(_CAMERA): column for column in self.cameras}

        def one_way(name: str, own: str) -> str:
            return (f"{self.folder} has a camera {name} of its own: to read its {own} as {name}, say which its {name} "
                    "is read as too")

        if self.exported:
            traded = trades({name: own for name, own in cameras.items() if own in its})
            self.passed_by = {name: one_way(name, own) if name in its and own in its else (
                f"{self.folder} gives each camera under the key its robot sent it by, which its policy or its arm "
                "reads: train on it with no other name for one") for name, own in cameras.items() if name not in traded}
            cameras = traded
        called: dict = {}
        for name, own in cameras.items():
            if own not in its:
                none = (f"{self.folder} has no camera {own} to read as {name}: its cameras are "
                        f"{' and '.join(sorted(its)) or 'none'}")
                if name not in its:
                    raise InvalidRequest(none)
                self.passed_by[name] = none
                continue
            column = its[own]
            if column in called:
                raise InvalidRequest(f"{self.folder} has one camera {own}, to be read as both "
                                     f"{called[column].removeprefix(_CAMERA)} and {name}")
            called[column] = its.get(name) or (_CAMERA + name if column.startswith(_CAMERA) else name)
        for column, name in called.items():
            if name in self.cameras and name not in called:
                raise InvalidRequest(one_way(name.removeprefix(_CAMERA), column.removeprefix(_CAMERA)))
        return {column: name for column, name in called.items() if column != name}

    def __len__(self) -> int:
        return len(self.action)

    def __getitem__(self, i: int) -> dict:
        return self.example(i)

    def observations_fit(self, frames: np.ndarray, length: int) -> np.ndarray:
        """Whether each start has `length` observations at the policy's rate before its episode ends."""
        return frames + (length - 1) * self.stride < self.end[self.episode[frames]]

    def example(self, i: int, observation_chunk_len: int | None = None, *,
                observation_offsets: Sequence[int] | None = None, action_chunk_start: int = 0) -> dict:
        """One example, with the center observation, a complete window or padded offsets."""
        episode = int(self.episode[i])
        first, last = int(self.start[episode]), int(self.end[episode]) - 1
        steps = i + (action_chunk_start + np.arange(self.horizon)) * self.stride
        there = np.clip(steps, first, last)
        extra = {}
        if observation_offsets is not None:
            history = i + np.asarray(observation_offsets) * self.stride
            frames = np.clip(history, first, last).tolist()
            held = {frame: self._observation(frame) for frame in dict.fromkeys(frames)}
            observation = stack.stack([held[frame] for frame in frames])
            extra["observation_mask"] = (history >= first) & (history <= last)
        elif observation_chunk_len is None:
            observation = self._observation(i)
        else:
            stop = i + observation_chunk_len * self.stride
            if stop - self.stride > last:
                raise InvalidRequest(f"{self.folder}: this example needs {observation_chunk_len:,} observations "
                                     "within its episode")
            observation = stack.stack([self._observation(frame) for frame in range(i, stop, self.stride)])
        return {"observation": observation, "actions": self.action[there], "mask": (steps >= first) & (steps <= last),
                "success": bool(self.success[episode]), "intervention": self.intervention[there],
                **extra,
                **({"columns": {name: held[there] for name, held in self.handed.items()}} if self.handed else {})}

    def _observation(self, i: int) -> Any:
        """What a policy is handed of frame i."""
        observation = {k: v[i].copy() for k, v in self.numbers.items()}
        for column in self.maps:
            observation[column] = self._map(column, i)
        for camera in self.cameras:
            observation[self.called.get(camera, camera)] = self._picture(camera, int(self.episode[i]), i)
        observation["task"] = self.asked(i)
        return self._as_sent(observation) if self._sent else observation

    def asked(self, i: int) -> str:
        """What the robot was asked to do at frame i, in the dataset's words; "" where it does not say."""
        words = self.tasks.get(int(self._task_index[i]), "")
        return "" if says_nothing(words) else words

    def ask(self, task: str) -> None:
        """Every frame's robot was asked to do `task` from now on, whatever the dataset says: under the name it sent its
        own by, or "task", where it sent none. InvalidRequest for a recording that has no place for one."""
        if self._sent and "task" not in self._sent:
            begins = {(*sent["key"], None)[0] for sent in self._sent.values()}
            if None in begins:
                raise InvalidRequest(f"{self.folder}'s observations are one array, with no place for a task: leave "
                                     "--task out")
            if "task" in begins:
                raise InvalidRequest(f"{self.folder}'s robot sent numbers as its task, and no words: leave --task out")
            self._sent = {**self._sent, "task": {"key": ["task"]}}
        self.tasks, self.unasked, self._task_index = {0: task}, [], np.zeros(len(self), np.int64)

    @property
    def episodes(self) -> int:
        """How many episodes it holds."""
        return len(self.start)

    @property
    def exported(self) -> bool:
        """Whether sequence-ai wrote it - `sequence data export`, or connect(record=) - and not another tool."""
        return (self.folder / "meta" / "capture.json").is_file()

    def successes(self) -> np.ndarray:
        """The frames of its successes, by their numbers."""
        return np.flatnonzero(self.success[self.episode])

    def learned(self, skip_idle: bool = False, *, action_chunk_start: int = 0) -> Learned:
        """What a policy learns of it: of a success, or an episode that has no label, every step; where a person took
        over in it, only those from which they drove the whole chunk, as the policy's own are what they corrected.
        `skip_idle`: none before the episode's robot moves."""
        hand, driven = self.intervention, np.ones(len(self), bool)
        if hand.any():
            centers = np.arange(len(self))
            first, end = self.start[self.episode], self.end[self.episode]
            for step in range(action_chunk_start, action_chunk_start + self.horizon):
                at = centers + step * self.stride
                driven &= hand[np.clip(at, first, end - 1)] | (at < first) | (at >= end)
        # one that a person drove from end to end is a demonstration
        took = self.success & np.logical_or.reduceat(hand, self.start) & ~np.logical_and.reduceat(hand, self.start)
        won, taken = self.success[self.episode], took[self.episode]
        frames = won & (driven | ~taken) & ~(self.idle & skip_idle)
        begins = hand & ~np.r_[False, hand[:-1]]
        begins[self.start] = hand[self.start]
        time = np.cumsum(begins & won)                              # which of the times a person drove each frame is of
        return Learned(np.flatnonzero(frames), int((self.success & ~took).sum()), int(took.sum()),
                       int((frames & taken).sum()), int(time[-1]) - len(np.unique(time[frames & hand])),
                       int((~self.success).sum()))

    def acted(self, among: np.ndarray, *, action_chunk_start: int = 0) -> np.ndarray:
        """The frames whose actions the examples `among` hold, by their numbers."""
        held, episodes = np.zeros(len(self), bool), self.episode[among]
        first, end = self.start[episodes], self.end[episodes]
        for step in range(action_chunk_start, action_chunk_start + self.horizon):
            at = among + step * self.stride
            held[at[(first <= at) & (at < end)]] = True
        return np.flatnonzero(held)

    def steps(self, among: np.ndarray, *, action_chunk_start: int = 0) -> tuple:
        """(the frame whose action each step of the examples `among` is, by its number, an example a row: past its
        episode's edge, its nearest frame; whether each example has all of its steps within the episode)."""
        at = among[:, None] + (action_chunk_start + np.arange(self.horizon)) * self.stride
        episodes = self.episode[among]
        first, last = self.start[episodes], self.end[episodes] - 1
        return np.clip(at, first[:, None], last[:, None]), (at[:, 0] >= first) & (at[:, -1] <= last)

    def columns(self) -> dict:
        """The numbers of every frame but its maps', a frame a row: {where an example has them, its keys in order:
        array}, the actions under ("actions",)."""
        named = {(k,): v for k, v in self.numbers.items()} if not self._sent else \
            {tuple(sent["key"]) or (k,): self.numbers[k] for k, sent in self._sent.items() if k in self.numbers}
        return {**named, ("actions",): self.action}

    def hand(self, names: Iterable[str], named: Any = None) -> None:
        """Each example holds from now on, under "columns", what the column of each of these `names` (columns_named) has
        at the steps of its actions: a fraction as float32, a whole number as int64, yes or no as bool. InvalidRequest,
        of the dataset as its user `named` it, for a column that holds nothing at some frame, which a fraction has nan
        to say."""
        named = named or self.folder
        self.handed = {name: self.handed[name] if name in self.handed else self._handed(name, named) for name in names}

    def _handed(self, name: str, dataset: Any) -> np.ndarray:
        import pyarrow.parquet as pq

        column, = columns_named(self.info["features"], name)
        with _reading(self.folder):
            without = [file for file in self.files if column not in pq.read_schema(file).names]
            if without:
                first = without[0].relative_to(self.folder).as_posix()
                raise InvalidRequest(f"{dataset}: {len(without):,} of its {len(self.files):,} data files have no "
                                     f"column {column}, {first} the first of them")
            try:
                values = self._column(column)
            except InvalidRequest:                                  # of lists, which are to be of one length
                raise InvalidRequest(f"{dataset}: {column} is not the {self.info['features'][column]['shape']} numbers "
                                     "a frame that its meta/info.json says") from None
        kind, said = values.dtype.kind, str(self.info["features"][column]["dtype"])
        # of whole numbers with a gap it comes as fractions, and of yes and no with one as objects
        gone = values == None if kind == "O" else np.isnan(values) if (  # noqa: E711 - each of its values
            kind == "f" and not said.startswith("float")) else np.zeros(1, bool)
        if gone.any():
            frames = np.unique(np.nonzero(gone)[0])
            raise InvalidRequest(f"{dataset}: {column} holds nothing at {len(frames):,} of its frames, the first in "
                                 f"episode {self._own_index[self.episode[frames[0]]]}")
        if kind not in "biuf":
            raise InvalidRequest(f"{dataset}: {column} holds no numbers, and its meta/info.json says {said}")
        values = values.astype({"f": np.float32, "b": bool}.get(kind, np.int64))
        return values.reshape(len(values)) if values[0].size == 1 else values

    def fingerprint(self, *, hz: Optional[float] = None, horizon: Optional[int] = None,
                    columns: Optional[Iterable[str]] = None) -> str:
        """What tells this dataset, read at this rate and horizon (or as if at `hz` and `horizon`), from another: a run
        is gone on with on its own. Its pictures and its maps, too many to read, are told by the names and the sizes of
        the files they are in. What its loss is handed of it is told too: `columns`, as if that were these."""
        stride = self.stride if hz is None else round(self.fps / hz)
        files = sorted((path.relative_to(self.folder).as_posix(), path.stat().st_size)
                       for part in ("data", "videos") for path in (self.folder / part).rglob("*")
                       if path.is_file() and not path.name.startswith("."))
        h = hashlib.sha256(json.dumps([self.info["features"], self.fps, stride, horizon or self.horizon,
                                       sorted(self.tasks.items()), files, *([self.called] if self.called else [])],
                                      sort_keys=True).encode())
        for part in (self.action, self.episode, self.success, self._task_index, *self.numbers.values(),
                     *([self.intervention] if self.intervention.any() else [])):
            h.update(np.ascontiguousarray(part))
        for name in self.handed if columns is None else columns:
            h.update(name.encode())
            if name in self.handed or len(columns_named(self.info["features"], name)) == 1:
                h.update(np.ascontiguousarray(self.handed[name] if name in self.handed else
                                              self._handed(name, self.folder)))
        return h.hexdigest()[:32]

    # --- the numbers of every frame ---------------------------------------------------------------------------------
    def _read(self, features: dict, *, state_column: str | None = None,
              camera_columns: set[str] | None = None, videos: bool = True,
              joint_layout: _JointLayout | None = None) -> None:
        with_numpy()
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise MissingPackage("a LeRobot dataset is parquet files, which pyarrow reads",
                                 hint="pip install 'sequence-ai[train]'") from None

        found = check(self.folder, videos=videos, action_column=self.action_column, state_column=state_column,
                      camera_columns=camera_columns, strict_columns=_JOINT_VECTORS if joint_layout else ())
        self.left_out, self.unread, self._between = found.left_out(), found.unread, found.between
        own = observed(features)
        if state_column is not None:
            own[state_column] = features[state_column]
        seen = {k: f for k, f in own.items() if k not in self.unread}
        self.cameras = [k for k, f in seen.items() if f["dtype"] in _VISUAL]
        self.files = [f for f in data_files(self.folder) if f not in found.unread_files]
        numbers = [k for k in seen if k not in self.cameras]
        self.maps = [k for k in numbers if _wide(features[k])]
        numbers = [k for k in numbers if k not in self.maps]
        drove = [k for k in _DRIVEN if k in features][:1]
        if drove and not one_number(features[drove[0]]):
            self.unread = {**self.unread, drove.pop(): "it is not one bool a frame, whether a person drove it"}
        tables, kept = [], []
        for file in self.files:
            table = pq.read_table(file, columns=[self.action_column, "episode_index", "task_index", *numbers, *drove])
            kept.append(np.isin(table["episode_index"].to_numpy(), list(self.left_out), invert=True))
            if kept[-1].any():
                tables.append(table.filter(pa.array(kept[-1])))
        self._rows = np.cumsum([0, *map(len, kept)])                        # each file's first row, among all of them,
        self._kept = np.flatnonzero(np.concatenate(kept))                    # and each frame's
        # a column that came to hold a wider number is of another type in the files of before
        table = pa.concat_tables(tables, promote_options="permissive")

        self.action = self._column(self.action_column, table)
        states = None
        if joint_layout is not None:
            if "observation.state" not in numbers:
                raise InvalidRequest(f"{self.folder}: observation.state must give numeric joint positions.")
            states = self._column("observation.state", table)
            # Check the recorded rows while the intermediate frames and action targets are still here.
            for column, values in (("observation.state", states), ("action", self.action)):
                _check_joint_ranges(self.folder, column, values, table["episode_index"].to_numpy(), joint_layout)
        driven = self._column(*drove, table).reshape(-1) if drove else np.zeros(len(self.action), bool)
        index = table["episode_index"].to_numpy()
        unsaid = np.flatnonzero(~np.isin(driven, (0, 1)))
        if len(unsaid):
            raise InvalidRequest(f"{self.folder}: {drove[0]} is neither true nor false at {len(unsaid):,} of its "
                                 f"frames, the first in episode {index[unsaid[0]]}: write at each whether a person "
                                 "drove it, or leave the column out")
        self._action_rows = self._kept
        if self._source_stride > 1:
            frames, ahead = self._retimed_rows(table, index, states)
            actions = frames + ahead
            self._action_rows, self._kept = self._kept[actions], self._kept[frames]
            self.action = self.action[actions]
            if drove:
                driven_count = np.r_[0, np.cumsum(driven, dtype=np.int64)]
                driven = driven_count[frames + self._source_stride] - driven_count[frames] == self._source_stride
            else:
                driven = driven[frames]
            table, index = table.take(frames), index[frames]
            if states is not None:
                states = states[frames]
        state = {"observation.state": states} if states is not None else {}
        self.numbers = {name: state[name] if name in state else self._column(name, table) for name in numbers}
        self.intervention = driven.astype(bool)
        self._task_index = table["task_index"].to_numpy()
        self.start = np.flatnonzero(np.r_[True, index[1:] != index[:-1]])   # each episode's first frame, and its end
        self.end = np.r_[self.start[1:], len(index)]
        self.episode = np.repeat(np.arange(len(self.start)), self.end - self.start)
        self.tasks, self._episodes = found.tasks, found.said
        self.unasked = [n for n in found.unasked() if n not in self.left_out]      # the episodes that say none
        self.still = found.still()
        self.late = found.late
        self._own_index = index[self.start]                                 # each episode's number in the dataset
        waits = np.array([found.idle[int(e)] for e in self._own_index])
        self.waits_s = waits / self.fps                                     # how long each one's robot stands at first
        self.idle = (np.arange(len(index)) - self.start[self.episode]) * self._source_stride < waits[self.episode]
        # a dataset that labels none is one of demonstrations
        self.success = np.array([found.success[int(e)] is not False for e in self._own_index])

    def _retimed_rows(self, table: Any, episodes: np.ndarray, checked_states: np.ndarray | None) -> tuple:
        """(the first row of each complete policy step of each episode, how many rows later its action is). An action
        that is the next frame's state: the step's last, whose state the next step begins at. Of named joints, whose
        `checked_states` are given, one may also be the command sent at its frame: that of the step's first, as a
        recording at the policy's rate would hold. InvalidRequest where neither is shown."""
        state, action = (self.info["features"].get(name, {}) for name in ("observation.state", self.action_column))
        commands = checked_states is not None
        if not commands and (
                "observation.state" not in table.column_names or self.action_column != "action"
                or state["shape"] != action["shape"] or not _absolute(action)
                or any(state.get(key) and action.get(key) and state[key] != action[key] for key in ("names", "units"))):
            raise InvalidRequest(self._rate_refusal)
        states = checked_states if commands else self._column("observation.state", table)
        edges = np.r_[0, np.flatnonzero(episodes[1:] != episodes[:-1]) + 1, len(episodes)]
        frames, moved, reached = [], False, True
        for first, end in zip(edges, edges[1:]):
            episode = int(episodes[first])
            if end - first < self._source_stride:
                self.left_out[episode] = f"it has no complete step at {self.hz:g} fps"
                continue
            after = states[first + 1:end]
            reached = reached and np.array_equal(self.action[first:end - 1], after)
            if not reached and not commands:
                raise InvalidRequest(f"{self.folder}: episode {episode} does not show that each action is the absolute "
                                     f"position of the next frame. {self._rate_refusal}")
            moved |= not np.array_equal(states[first:end - 1], after)
            frames.append(np.arange(first, end - self._source_stride + 1, self._source_stride))
        if not frames or not (moved or commands):
            raise InvalidRequest(self._rate_refusal)
        return np.concatenate(frames), self._source_stride - 1 if reached else 0

    def _column(self, name: str, table: Any = None) -> np.ndarray:
        """A column's value in every frame, a frame a row: of `table`, or read from its files."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if table is None:
            table = pa.concat_tables([pq.read_table(f, columns=[name]) for f in self.files],
                                     promote_options="permissive").take(self._action_rows)
        return self._values(name, table[name])

    def _map(self, name: str, i: int) -> np.ndarray:
        """Frame i's numbers of a column too wide to keep every frame's."""
        path, row = self._row_of(i)
        with _reading(path):
            return self._values(name, _files().column(path, name).slice(row, 1))[0].copy()

    def _values(self, name: str, held: Any) -> np.ndarray:
        """What some rows of a column hold, a row each in the shape the dataset says."""
        import pyarrow as pa

        shape, flat = self.info["features"][name].get("shape") or [1], held.combine_chunks()
        while pa.types.is_list(flat.type) or pa.types.is_large_list(flat.type) \
                or pa.types.is_fixed_size_list(flat.type):
            flat = flat.flatten()
        values = flat.to_numpy(zero_copy_only=False)
        if values.dtype == np.float64 and name not in self._sent:       # what a robot sent is handed back as it was
            values = values.astype(np.float32)
        if len(values) != len(held) * int(np.prod(shape)):
            raise InvalidRequest(f"{self.folder}: some frames have no {name}")
        return values.reshape(len(held), *shape)

    def _row_of(self, i: int) -> tuple:
        """(the file that holds frame i, which of its rows it is)."""
        i = int(self._kept[i])
        file = int(np.searchsorted(self._rows, i, side="right")) - 1
        return self.files[file], i - int(self._rows[file])

    def _sent_as(self) -> dict:
        """{a column: {"key": where the robot's observation held it, "dtype", "shape", and "plain" where it was a list
        or a number of Python's own and no array}} of a dataset `sequence data export` wrote; empty for any other."""
        path = self.folder / "meta" / "capture.json"
        if not path.is_file():
            return {}
        with _reading(path):
            sent_as = json.loads(path.read_text()).get("sent_as") or {}
            for column, sent in sent_as.items():
                dtype = np.dtype(sent.get("dtype", "f4"))
                if dtype.kind not in "biuf" or dtype.itemsize > 8:
                    raise InvalidRequest(f"{path}: {column} was sent as {dtype}, and an observation holds numbers")
        return sent_as

    def _as_sent(self, columns: dict) -> dict:
        """The observation the robot sent, of its columns: each under its own key again, in its own type."""
        out: dict = {}
        for column, sent in self._sent.items():
            value = columns[column]
            if "dtype" in sent:
                value = value.astype(sent["dtype"])
            if sent.get("plain"):
                value = value.tolist()
            if not sent["key"]:                                     # an observation that is one array, under no key
                return value
            _nest(out, sent["key"], value)
        return out

    # --- its pictures ------------------------------------------------------------------------------------------------
    shrinks: Mapping[str, Callable] = {}    # {a camera: what makes of its picture the smaller one that is learned from}

    def _picture(self, camera: str, episode: int, i: int) -> np.ndarray:
        """Frame i of `camera`, (height, width, 3) uint8, as it was recorded: without the line that a video, whose sides
        are even, has more of an odd size. Of a depth camera's pictures, (height, width) distances."""
        kept, name, shrink = _files().kept, self._picture_key(camera, i), self.shrinks.get(camera)
        picture = None if kept is None else kept.get(name)
        if picture is None:
            still = self.info["features"][camera]["dtype"] == "image"
            held = self._still(camera, i) if still else self._frame(camera, episode, i, kept)
            if shrink is not None:
                held = shrink(held if still else _rgb(held))
            if kept is not None:
                kept.keep(name, held)
            picture = held if isinstance(held, np.ndarray) else _rgb(held)
        height, width = self._sizes.get(camera, (None, None))
        return picture[:height, :width]

    def _picture_key(self, camera: str, i: int) -> tuple:
        """A frame number is local to a sampling grid, even where it is of the same file."""
        if self._source_stride > 1:
            return self.folder, camera, self._source_stride, i
        return self.folder, camera, i

    def _frame(self, camera: str, episode: int, i: int, kept: Optional[_Kept]) -> Any:
        """Frame i of a camera's video, as it is decoded; `kept` is given those before it that it is decoded from."""
        own = int(self._own_index[episode])
        meta = self._episodes.get(own, {})
        place = {"video_key": camera, "episode_index": own,
                 "episode_chunk": own // int(self.info.get("chunks_size", 1000)),
                 "chunk_index": meta.get(f"videos/{camera}/chunk_index", 0),
                 "file_index": meta.get(f"videos/{camera}/file_index", 0)}
        elapsed = (i - int(self.start[episode])) * self._source_stride / self.fps
        at = float(meta.get(f"videos/{camera}/from_timestamp") or 0.0) + elapsed
        path = _inside(self.folder, self.info["video_path"], place)

        def passed(frame: Any, before: int) -> None:
            steps, skipped = divmod(before, self._source_stride)
            if not skipped and i - steps >= self.start[episode]:
                kept.keep(self._picture_key(camera, i - steps), frame, self.shrinks.get(camera))

        with _reading(path), _files().video(path) as video:
            if own in self._between:
                return video.nearest(at, 0.5 / self.fps)
            return video.at(at, 0.5 / self.fps, None if kept is None else passed)

    def _still(self, camera: str, i: int) -> np.ndarray:
        from PIL import Image

        path, row = self._row_of(i)
        with _reading(path):
            held = _files().column(path, camera)[row].as_py()
        if held["bytes"] is None:
            path = _inside(self.folder, held["path"], {})
        with _reading(path):
            image = Image.open(path if held["bytes"] is None else io.BytesIO(held["bytes"]))
            # 16 bits or a float a pixel (PIL's modes I;16, I, F) is a depth camera's: its distances, and no shades
            return np.array(image) if image.mode[0] in "IF" else np.asarray(image.convert("RGB"))


class UntoldTask:
    """The task of every example of several datasets of which one, `dataset`, says nothing of what its robot was asked:
    it is handed on and copied as any value is, and whatever reads it raises, saying `why`.
    WHY not left out: a loss that reads obs.get("task", "") would learn with no instruction, and no error say so."""

    def __init__(self, dataset: Any, why: str) -> None:
        self.dataset, self.why = dataset, why

    def __reduce__(self) -> tuple:
        return UntoldTask, (self.dataset, self.why)

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(self.why)              # and no InvalidRequest: so is asked what is no tensor

    def _read(self, *_: Any) -> Any:
        raise InvalidRequest(self.why)

    __str__ = __repr__ = __format__ = __bool__ = __len__ = __iter__ = __getitem__ = __contains__ = _read
    __eq__ = __hash__ = __lt__ = __gt__ = __add__ = __radd__ = __mod__ = __rmod__ = _read


class Together:
    """Several datasets as one, their frames one after another: a policy's demonstrations, say, and what its own robots
    recorded. `untold`: the task of all their examples, where one of them says none; None where they are alike in it.
    WHY of all: LeRobot's datasets have a task at every frame, and a robot's recording what that robot sent. What reads
    none learns from both."""

    def __init__(self, parts: Sequence[Episodes], named: Optional[Sequence] = None) -> None:
        """`parts`, each read at one rate and horizon. InvalidRequest, naming what differs, for two whose observations
        or actions are not alike, each called what `named` has for it (default: its folder)."""
        self.parts, self.hz, self.horizon = list(parts), parts[0].hz, parts[0].horizon
        named = named or [part.folder for part in self.parts]
        self.ends = np.cumsum([len(p) for p in self.parts])
        self.untold: Optional[UntoldTask] = None
        like = _like(self.parts[0])
        for part, name in zip(self.parts[1:], named[1:]):
            theirs = _like(part)
            differs = sorted(k for k in {*like, *theirs} if like.get(k) != theirs.get(k))
            if differs:
                said = ", ".join(f"{k} ({like.get(k, 'none')} and {theirs.get(k, 'none')})" for k in differs)
                again = _again(self.parts[0], named[0], like, theirs) or _again(part, name, theirs, like)
                if differs == ["task"] and again:
                    if self.untold is None:
                        its = name if "task" in like else named[0]
                        self.untold = UntoldTask(its, (
                            f"{its} says nothing of what its robot was asked to do, and the policy's loss reads the "
                            f"task{again}, or have the loss read none"))
                    continue
                raise InvalidRequest(
                    f"{named[0]} and {name} cannot be trained on together: they differ in {said}{again}")

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, i: int) -> dict:
        return self.example(i)

    def observations_fit(self, frames: np.ndarray, length: int) -> np.ndarray:
        """Each window stays inside its dataset as well as its episode."""
        fit = np.zeros(len(frames), dtype=bool)
        for part, first, end in zip(self.parts, [0, *self.ends], self.ends):
            its = (first <= frames) & (frames < end)
            fit[its] = part.observations_fit(frames[its] - first, length)
        return fit

    def example(self, i: int, observation_chunk_len: int | None = None, *,
                observation_offsets: Sequence[int] | None = None, action_chunk_start: int = 0) -> dict:
        """The example of frame `i` among all of theirs (Episodes.example)."""
        part = int(np.searchsorted(self.ends, i, side="right"))
        window = {
            **({"observation_offsets": observation_offsets} if observation_offsets is not None else {}),
            **({"action_chunk_start": action_chunk_start} if action_chunk_start else {}),
        }
        example = self.parts[part].example(i - (int(self.ends[part - 1]) if part else 0), observation_chunk_len,
                                          **window)
        if self.untold is not None:
            example["observation"]["task"] = self.untold
        return example

    @property
    def episodes(self) -> int:
        """How many episodes they hold."""
        return sum(p.episodes for p in self.parts)

    @property
    def episode(self) -> np.ndarray:
        """The episode each of their frames is of, by its place among all of theirs."""
        first = np.cumsum([0, *(p.episodes for p in self.parts)])
        return np.concatenate([p.episode + at for p, at in zip(self.parts, first)])

    @property
    def success(self) -> np.ndarray:
        """Whether each episode is labelled a success, in their order."""
        return np.concatenate([p.success for p in self.parts])

    def columns(self) -> dict:
        """The numbers of every frame of each, in their order (Episodes.columns)."""
        each = [p.columns() for p in self.parts]
        return {at: np.concatenate([columns[at] for columns in each]) for at in each[0]}

    def successes(self) -> np.ndarray:
        """The frames of their successes, by their numbers."""
        return np.concatenate([p.successes() + first for p, first in zip(self.parts, [0, *self.ends])])

    @property
    def idle(self) -> np.ndarray:
        """Whether each of their frames is before its episode's robot moves."""
        return np.concatenate([p.idle for p in self.parts])

    @property
    def waits_s(self) -> np.ndarray:
        """How long the robot of each episode stands before it moves, in seconds."""
        return np.concatenate([p.waits_s for p in self.parts])

    def learned(self, skip_idle: bool = False, *, action_chunk_start: int = 0) -> Learned:
        """What a policy learns of each (Episodes.learned)."""
        shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
        each = [p.learned(skip_idle, **shift) for p in self.parts]
        return Learned(np.concatenate([one.frames + first for one, first in zip(each, [0, *self.ends])]),
                       *(sum(counts) for counts in zip(*(one[1:] for one in each))))

    def acted(self, among: np.ndarray, *, action_chunk_start: int = 0) -> np.ndarray:
        """The frames whose actions the examples `among` hold, by their numbers."""
        shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
        return np.concatenate([p.acted(among[(among >= first) & (among < end)] - first, **shift) + first
                               for p, first, end in zip(self.parts, [0, *self.ends], self.ends)])

    def steps(self, among: np.ndarray, *, action_chunk_start: int = 0) -> tuple:
        """The frame whose action each step of the examples `among` is, and which have them all (Episodes.steps)."""
        out, whole = np.empty((len(among), self.horizon), int), np.empty(len(among), bool)
        shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
        for p, first, end in zip(self.parts, [0, *self.ends], self.ends):
            its = (among >= first) & (among < end)
            at, whole[its] = p.steps(among[its] - first, **shift)
            out[its] = at + first
        return out, whole

    def fingerprint(self, *, hz: Optional[float] = None, horizon: Optional[int] = None,
                    columns: Optional[Sequence[str]] = None) -> str:
        """What tells these datasets, in this order, from others (Episodes.fingerprint)."""
        return hashlib.sha256("".join(p.fingerprint(hz=hz, horizon=horizon, columns=columns) for p in self.parts
                                      ).encode()).hexdigest()[:32]


def held_out(data: Any, count: int, skip_idle: bool = False, these: Sequence[str] = (), *,
             only_these: bool = False, action_chunk_start: int = 0) -> np.ndarray:
    """`count` episodes of `data` (Episodes, or Together) to keep out of a training and test what it learned on, by
    their places among its own: evenly spaced among those that are learned from end to end (`skip_idle`: from where
    their robot moves) and are there once, so that each part of it has its share of them, and the same at every call.
    `these` of them, by their digests, before any other, where they are such. `only_these` restricts the test to those
    eligible digests even if there are fewer than `count` left.
    InvalidRequest where that leaves none of those to learn, or for a dataset named twice, which has none there once."""
    parts = getattr(data, "parts", ())
    if len({part.fingerprint() for part in parts}) < len(parts):
        raise InvalidRequest("--hold-out, and one dataset is named twice: an episode held out of the one would be "
                             "learned from the other. Name it once")
    moving = ~data.idle if skip_idle else slice(None)
    shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
    learned = data.learned(skip_idle, **shift).frames
    learned, whole = (np.bincount(data.episode[frames], minlength=data.episodes) for frames in (learned, moving))
    known = digests(data)
    # A copied episode would be learned from the other dataset even if one copy is held out.
    _, same, times = np.unique(known, return_inverse=True, return_counts=True)
    once = times[same] == 1
    fit = np.flatnonzero((learned == whole) & (learned > 0) & once)
    wanted = set(these)
    kept = np.array([e for e in fit if known[e] in wanted][:count], fit.dtype)
    if only_these:
        count = len(kept)
        if not count:
            return kept
    if count >= len(fit):
        raise InvalidRequest(f"--hold-out {count:,} leaves nothing to learn from: {len(fit):,} of its "
                             f"{data.episodes:,} episodes are learned from end to end"
                             f"{'' if once.all() else ' and there once'}, and it takes from those")
    if only_these:
        return kept
    rest, more = np.setdiff1d(fit, kept), count - len(kept)
    return np.union1d(kept, rest[(2 * np.arange(more) + 1) * len(rest) // (2 * more)] if more else kept)


def digests(data: Any) -> list[str]:
    """What tells each episode of `data` from any other, by the numbers recorded in every frame of it: the same wherever
    it lies, in whichever dataset. WHY as float32: put together with a robot's own float64, any other's are too."""
    columns = [each.astype(np.float32, copy=False) for each in data.columns().values()]
    ends = np.cumsum(np.bincount(data.episode, minlength=data.episodes))
    return [hashlib.sha256(b"".join(c[first:end].tobytes() for c in columns)).hexdigest()[:12]
            for first, end in zip([0, *ends], ends)]


def numbered(data: Any, episodes: Sequence[int]) -> list:
    """`episodes` of `data`, by their places among its own, as each of its datasets numbers them: a list a dataset."""
    out, first = [], 0
    for part in getattr(data, "parts", [data]):
        out.append([int(part._own_index[e - first]) for e in episodes if first <= e < first + part.episodes])
        first += part.episodes
    return out


def places(data: Any, held: Sequence[Sequence[int]]) -> Optional[list[int]]:
    """The episodes of `data` that its datasets number as `held` says (numbered), by their places in it; None where it
    has other datasets, or not all of those."""
    parts, out, first = getattr(data, "parts", [data]), [], 0
    for part, numbers in zip(parts, held):
        out += [first + int(e) for e in np.flatnonzero(np.isin(part._own_index, numbers))]
        first += part.episodes
    return out if len(parts) == len(held) and len(out) == sum(map(len, held)) else None


def stats(data: Any, among: Optional[np.ndarray] = None, *, action_chunk_start: int = 0) -> dict:
    """The statistics of `data`'s numbers (Episodes, or Together) over the examples `among` (None: all), nested as an
    example's observation is, with the actions' of every step of their chunks: {"observation.state": {"mean", "std",
    "min", "max", "q01", "q99"}, ..., "actions": {...}}, each an array of a frame's own shape. Nested the same under
    "relative_actions", for each of the observation's numbers of an action's shape: those of every step of the actions
    an example is handed less that number as the example has it. And under "relative_actions_by_step" those of each such
    step apart, a row a step, over the examples whose every step is in their episode: not there where none is."""
    columns, out = data.columns(), {}
    shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}

    def put(at: Sequence, held: dict) -> None:
        holder = out
        for key in at[:-1]:
            holder = holder.setdefault(key, {})
        holder[at[-1]] = held

    for at, values in columns.items():
        frames = among if among is None or at != ("actions",) else data.acted(among, **shift)
        put(at, _statistics(values if frames is None else values[frames]))
    actions = columns.pop(("actions",))
    alike = {at: seen for at, seen in columns.items() if seen.shape[1:] == actions.shape[1:]}
    # Preserve an observation with either name and its checkpoint metadata layout.
    ours = {"relative_actions", "relative_actions_by_step"} - out.keys()
    if alike and ours:
        begins = np.arange(len(data)) if among is None else among
        steps, whole = data.steps(begins, **shift)
        for at, seen in alike.items():
            held = {"relative_actions": [], "relative_actions_by_step": []}
            # a number of theirs at a time: every step of every example of a large dataset is many
            for n in np.ndindex(seen.shape[1:]):
                went = actions[(steps, *n)].astype(np.float64) - seen[(begins, *n)][:, None]
                held["relative_actions"].append(_statistics(went.reshape(-1)))
                if whole.any():
                    held["relative_actions_by_step"].append(_statistics(went[whole]))
            for name, each in held.items():
                if each and name in ours:
                    put((name, *at), {k: np.stack([one[k] for one in each], -1).reshape(
                        *each[0][k].shape, *seen.shape[1:]) for k in each[0]})
    return out


def _statistics(values: np.ndarray) -> dict:
    """`values`' own along their first axis, float32."""
    values = np.asarray(values, np.float64)
    q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
    held = {"mean": values.mean(0), "std": values.std(0), "min": values.min(0), "max": values.max(0), "q01": q01,
            "q99": q99}
    return {k: np.asarray(v, dtype=np.float32) for k, v in held.items()}


def _like(data: Episodes) -> dict:
    """The shape of each value of an example of `data`, by its name in the observation the policy is handed."""
    shapes = {"actions": data.action.shape[1:]}

    def walk(value: Any, name: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{name}.{k}" if name else str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{name}.{i}")
        else:
            shapes[name] = "text" if isinstance(value, str) else np.shape(value)     # a number of Python's own: ()

    walk(data[0]["observation"], "")
    return shapes


def _again(data: Any, name: Any, held: dict, other: dict) -> str:
    """How the robot whose own steps `data` is, called `name`, is recorded to be like the dataset `other` is of, where
    a task is all that `held` lacks; "" where a task would not do."""
    words = next((k for k in held if held[k] == "text" and k not in other), None)
    rest = {k: v for k, v in held.items() if k != words}
    # an arm says itself what it hands the policy
    if hasattr(data, "arm") or "task" in held or {**rest, "task": "text"} != other:
        return ""
    task = f'"{words}" as "task"' if words else '"task"'
    return f": have the robot of {name} send {task} in its observations, and record it again"


class _Video:
    """One video file, read a frame at a time at any time in it."""

    def __init__(self, path: Path) -> None:
        import av

        self.path = path
        self.container = av.open(os.path.abspath(path))     # a relative http:/there/a.mp4 would be asked of the network
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_count = 1      # a frame at random is a keyframe, or the one after it
        self.frames: Optional[Iterator] = None
        self.time = -1.0

    def at(self, t: float, within: float, passed: Optional[Callable] = None) -> Any:
        """The frame shown at `t` seconds, `within` seconds of it. `passed` is called with each that is decoded on the
        way there, and with how many frames before it that one is."""
        # read on from the last frame where it is just before this one, else from the keyframe before it
        if self.frames is None or not self.time < t - within <= self.time + 4 * within:
            self.frames = self._decoded(t - within, t + within)
        for frame in self.frames:
            self.time = self._shown(frame)
            if self.time > t - within:
                if self.time >= t + within:
                    break
                return frame
            if passed is not None:
                passed(frame, round((t - self.time) / (2 * within)))
        self.frames = None
        raise InvalidRequest(f"{self.path} has no frame at {t:.3f} s")

    def nearest(self, t: float, within: float) -> Any:
        """The frame shown nearest `t` seconds, of the several a video of more frames than its episode shows within
        `within` seconds of it: the first of them is from before the robot was where the episode's numbers say."""
        frame = self.at(t, within)
        while self.time < t and (after := next(self.frames, None)) is not None:
            off, self.time = t - self.time, self._shown(after)
            if self.time - t >= off:
                break
            frame = after
        return frame

    def _decoded(self, after: float, before: float) -> Iterator:
        """The frames from the last keyframe on that the one shown between `after` and `before` needs: what is before it
        is read and not decoded."""
        packets, held = self._sought(after, before), []
        for packet in itertools.islice(packets, _NEAR):
            at = self._shown(packet)
            if packet.is_keyframe and at < before:
                held.clear()
            held.append(packet)
            if at > after:
                break
        while held:                                     # let go as it is decoded: a video is kept open
            yield from held.pop(0).decode()
        for packet in packets:
            yield from packet.decode()

    def _sought(self, after: float, before: float) -> Iterator:
        """The packets from a keyframe on that the frame shown between `after` and `before` is decoded from. A file is
        sought by when its frames are decoded, and one that is decoded after a keyframe may be shown before it, and need
        what is before it too: where that keyframe is found, another is looked for further back."""
        back = 0.0
        while True:
            self.container.seek(max(0, int((after - back) / self.stream.time_base)), stream=self.stream)
            packets = self.container.demux(self.stream)
            first = next(packets)
            if self._shown(first) < before or first.pts is None or back >= after:
                return itertools.chain([first], packets)
            back = 2 * back or 16 * (before - after)

    def _shown(self, held: Any) -> float:
        """When a frame or a packet of one is shown, in seconds; at no time, the packet a file ends with."""
        return math.inf if held.pts is None else float(held.pts * self.stream.time_base)

    def close(self) -> None:
        """The file let go, and the decoder."""
        self.frames = None                              # which hold this video, as it holds them
        self.container.close()


def _rgb(frame: Any) -> np.ndarray:
    """A decoded frame's picture, (height, width, 3) uint8."""
    import av

    return frame.to_ndarray(format="rgb24", **on_one_thread(av))


class _Kept:
    """The pictures a run has decoded, for the next time it asks for each: it reads a dataset many times over, and to
    decode a picture takes ten times what else there is to do for it. The first it asks for, as many as there is room
    for: in an order that is drawn, none is asked for sooner than another.

    A video's are kept as they were decoded, which is half the bytes of their shades. They are copied, side by side: a
    frame of a decoder's own has a margin, and stands between what is let go a moment later."""

    def __init__(self, room: int) -> None:
        """`room`: how many bytes of them there are at the most."""
        self.room, self.held, self.lock = room, {}, threading.Lock()
        self.full: set = set()                          # (a dataset, its camera), of which one more found no room
        self.blocks: dict = {}                          # {the bytes of a picture: the block more go in, how many are}

    def get(self, name: tuple) -> Optional[np.ndarray]:
        """The picture kept as `name`, the caller's own; None where there is none."""
        import av

        held, form, *colors = self.held.get(name) or (None, None)
        if form is None:
            return None if held is None else held.copy()
        frame = av.VideoFrame.from_numpy_buffer(held, format=form)
        frame.colorspace, frame.color_range = colors
        return _rgb(frame)

    def keep(self, name: tuple, held: Any, shrink: Optional[Callable] = None) -> None:
        """A picture kept as `name`, an array or a frame as it was decoded, where there is room: what `shrink` makes of
        its shades, where that is what is learned from."""
        how: tuple = (None,)
        if name in self.held or name[:2] in self.full:
            return
        if shrink is not None:
            held = shrink(_rgb(held))
        if not isinstance(held, np.ndarray):
            if held.width * held.height * 3 // 2 > self.room:
                return
            form = held.format.name                     # one that PyAV takes back: 17 does of heights in fours alone
            if form in ("yuv420p", "yuvj420p") and not (held.width % 2 or held.height % 4):
                held, how = held.to_ndarray(), (form, held.colorspace, held.color_range)
            else:
                held = _rgb(held)
        with self.lock:
            if name in self.held:
                return
            place = self._place(held.nbytes)
            if place is None:
                self.full.add(name[:2])
                return
            self.held[name] = None                      # it is there once it has been copied, by this thread alone
        place = place.view(held.dtype).reshape(held.shape)
        place[...] = held
        self.held[name] = place, *how

    def _place(self, size: int) -> Optional[np.ndarray]:
        if size > self.room:
            return None
        block, used = self.blocks.get(size) or (None, 0)
        if block is None or used == len(block):
            # not malloc's, as a Mac's keeps what it is given back; and a page more, as FFmpeg reads past a row's end
            rows, private = max(1, _BLOCK // size), mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            try:
                taken = mmap.mmap(-1, rows * size + mmap.PAGESIZE, private)
            except OSError:                             # a system that promises no more memory than it has
                self.room = 0
                return None
            block, used = np.frombuffer(taken, np.uint8, rows * size).reshape(rows, size), 0
        self.blocks[size] = block, used + 1
        self.room -= size
        return block[used]


def _room(checkpoint: int = 0) -> int:
    """How many bytes of pictures a run keeps: a quarter of the memory of the machine, or of the container it is in,
    and no more than half of what is free beside a `checkpoint` of so many bytes: while one is written, what is trained
    and what its optimizer holds are in memory once more, up to three quarters of what a GPU holds."""
    from .load import _available

    if "SC_PHYS_PAGES" not in getattr(os, "sysconf_names", ()):
        return 0
    whole = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    for limit in _LIMITS:                           # "max" is the machine's, which on the platform a training has alone
        with contextlib.suppress(OSError, ValueError):
            whole = min(whole, int(Path(limit).read_text()))
    return min(whole // 4, max(0, (_available() or whole) - checkpoint) // 2)


@contextlib.contextmanager
def _keeping(room: Optional[int] = None) -> Iterator[None]:
    """The pictures that are decoded are kept, for a run that reads its datasets more than once, until it is over: in
    `room` bytes (default: _room())."""
    files = _files()
    files.kept = _Kept(_room() if room is None else room)
    try:
        yield
    finally:
        files.kept = None


class _Files:
    """What a process has open to read pictures from, whichever dataset and thread asks: videos, each read by one
    thread at a time, and the columns of parquet files that hold pictures or maps."""

    def __init__(self) -> None:
        self.process, self.lock, self.unpacking = os.getpid(), threading.Lock(), threading.Lock()
        self.idle: OrderedDict = OrderedDict()      # {a file: its videos that no thread reads now}, the last read last
        self.videos = 0                             # how many are open, those a thread reads now among them
        self.columns: dict = {}                     # {(a parquet file, a column of it): its values}
        self.kept: Optional[_Kept] = None           # the pictures of a run, while one goes on

    @contextlib.contextmanager
    def video(self, path: Path) -> Iterator[_Video]:
        """The video at `path`, no other thread's until this one is done with it."""
        file = _file(path)
        with self.lock:
            idle = self.idle.pop(file, [])
            video = idle.pop() if idle else None
            if idle:
                self.idle[file] = idle
            self.videos += video is None
            unused = self._longest_idle() if self.videos > _OPEN_VIDEOS else None
        if unused is not None:
            unused.close()
        try:
            video = video or _Video(path)
            yield video
        finally:
            with self.lock:
                if video is None:                       # it did not open
                    self.videos -= 1
                else:
                    self.idle.setdefault(file, []).append(video)
                    self.idle.move_to_end(file)

    def _longest_idle(self) -> Optional[_Video]:
        for file, idle in self.idle.items():
            video = idle.pop(0)
            if not idle:
                del self.idle[file]
            self.videos -= 1
            return video
        return None

    def column(self, path: Path, name: str) -> Any:
        """The values of the column `name` of the parquet file at `path`, read through memory. One is unpacked at a
        time: it is as much as a file holds, and every thread asks for one at once as a training begins."""
        held = _file(path), name
        if held not in self.columns:
            with self.unpacking:
                if held not in self.columns:
                    self.columns[held] = _mapped(path, name)
        return self.columns[held]


_FILES = _Files()


def _files() -> _Files:
    """This process's: one forked from another opens its own, as the two would move each other's place in a file, and
    keeps the pictures of the run it was forked from."""
    global _FILES
    if _FILES.process != os.getpid():
        files = _Files()                                # another thread of it may come here at once
        files.kept = _FILES.kept
        _FILES = files
    return _FILES


def _file(path: Path) -> tuple:
    """Which file is at `path` now: a dataset may be written again where the one that was read is, and a path may start
    from another directory than it did."""
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _wide(feature: dict) -> bool:
    """Whether a column of numbers is a map: a depth camera's, a cloud of points. The memory of a machine does not hold
    every frame's, and no statistics are of them."""
    return math.prod(feature.get("shape") or [1]) > _WIDE


def trades(names: Mapping[str, str]) -> dict:
    """Those of {a name: another} that are one another's: both of {"a": "b", "b": "a"}, and neither of {"a": "b"}."""
    kept = {name: other for name, other in names.items() if name in names.values() and other in names}
    return kept if len(kept) == len(names) else trades(kept)


def _nest(out: dict, keys: Sequence, value: Any) -> None:
    """`value` put in `out` where `keys` say, one inside the other: each dict or list on the way made."""
    *above, last = keys
    for key, after in zip(above, [*above[1:], last]):
        out = _put(out, key, [] if isinstance(after, int) else {})
    _put(out, last, value)


def _put(holder: Any, key: Any, value: Any) -> Any:
    """`value` at `key` of a dict or a list, where nothing is there yet: what is there then."""
    if isinstance(holder, dict):
        return holder.setdefault(key, value)
    holder.extend([None] * (key - len(holder)))                     # places that held what is no column
    if key == len(holder):
        holder.append(value)
    return holder[key]


def _mapped(path: Path, column: str) -> Any:
    """`column` of a parquet file as an arrow file in the cache, read from there through memory: a parquet file's
    pictures and maps are read a hundred megabytes at a time, whichever of them is asked for."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .compiled import CACHE

    st = path.stat()
    named = hashlib.sha256(json.dumps([str(path.resolve()), column, st.st_size, st.st_mtime_ns]).encode()).hexdigest()
    kept = CACHE / "datasets" / f"{named[:32]}.arrow"
    if not kept.is_file():
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(f".{os.getpid()}-{threading.get_ident()}")
        with pq.ParquetFile(path) as packed, pa.OSFile(str(part), "wb") as f:
            with pa.ipc.new_file(f, pa.schema([packed.schema_arrow.field(column)])) as writer:
                for rows in packed.iter_batches(batch_size=256, columns=[column]):
                    writer.write_batch(rows.select([column]))
        os.replace(part, kept)
    return pa.ipc.open_file(pa.memory_map(str(kept))).read_all()[column]
