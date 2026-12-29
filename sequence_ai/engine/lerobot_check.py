# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a LeRobot dataset holds, and which of its episodes cannot be trained on: read from its metadata, its numbers and
its videos' own tables, no picture decoded.

    from sequence_ai.engine.lerobot_check import check

    found = check("towels")         # a folder in LeRobot's v3.0 or v2.1 form
    found.wrong                     # [{"episode": 3, "file": "videos/...", "why": "the video has 43 of its 50 frames"}]
    found.suspicious                # the same of what is trained on and worth a look: nothing moves in it
    found.success                   # {0: True, 1: False, 2: None}: each episode's label
    found.driven                    # {0: False, 1: True, 2: None}: whether a person drove any of it
    found.runs                      # {0: "9f2c...", 1: "41ab..."}: what a copy of an episode alone has the same

In one sentence: meta/episodes says how many frames each episode has, in which rows, and at which seconds of which
video -> the numbers of every frame are read, and of each video the table that says when its frames are shown -> an
episode whose frames are not all there, not in order or not numbers is listed by its number, with the file and the
reason. What is wrong of every episode is listed once, under none: "episode": None.

WHY by episode: one take whose video was cut short is no reason to train on none of the four hundred others.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .._core.printable import shell_word
from ..errors import InvalidRequest, MissingPackage, SequencesError
from .mp4 import shown

__all__ = ["Found", "LeRobotStateGuard", "action_of", "check", "columns_named", "data_files", "listed", "names_of",
           "no_action", "observed", "one_number", "passed_by", "read_info", "says_nothing", "unasked_said"]

_VISUAL = ("video", "image")
_ACTION = ("action", "actions")                     # the column of what a robot was sent: LeRobot's, openpi's scripts'
_WON = ("next.success", "is_episode_successful", "is_success")      # a frame's columns that say its episode succeeded
# a frame's column that says a person drove it: LeRobot's own name for it, then what other recorders call it
_DRIVEN = ("intervention", "complementary_info.is_intervention", "is_intervention", "info.is_intervention")
_LABELS = "a label is True, False, 1, 0 or nothing"
_WORDS = {"success": True, "failure": False}        # and in meta/episodes' `episode_success`, which is Evo-RL's
_COUNTS = ("timestamp", "frame_index", "episode_index", "index", "task_index")     # columns every dataset has
# of a dataset that names no column observation., the words in a column's name by which no robot sends it: {why: words}
_NO_ROBOT_SENDS = {"another form of its actions": {"action", "actions"},
                   "how its episode goes": {"reward", "rewards", "discount", "done", "dones", "terminal", "terminals",
                                            "terminated", "truncated", "success", "failure"},
                   "when a frame was": {"timestamp", "timestamps"}}
# and those that are a column's whole name
_ALONE = {"value": "how its episode goes", "return": "how its episode goes", "advantage": "how its episode goes",
          "progress": "how its episode goes", "time": "when a frame was"}
_WIDE = 1024                    # a column of more numbers a frame is a map, a depth camera's: they are not read here
_SHORT_S = 1.0                  # an episode shorter than this holds hardly one chunk of actions
_STILL = 0.01                   # of the dataset's range: an episode in which every number moves by less is still
_MOVES = 0.03                   # of how far a number goes in its episode: as far from where it began, it has moved
_STANDS_S = 0.5                 # a robot that stands as long before it moves is worth a word
_TOLD = 0.1                     # of how far a number of the action goes in the dataset: as far, it is told to move
_HELD = 0.005                   # of how far most of the action's go: one that goes no farther is held, and shakes
# Of an action written a row late (_Check._row_late). It is told by the joints alone, by the words in their names, and
# by three at the least: a speed, a force and a step are no place to go to, what a gripper closes on stops it, and a
# hand's pose may be written from what its robot read, beside joints that are what it was sent
_JOINT = re.compile(r"joint|shoulder|elbow|forearm|wrist|waist|torso|neck|hip|knee|ankle|(?:^|[^a-z])(?:[lr]?j|q)\d",
                    re.I)
_NO_JOINT = re.compile(r"grip|jaw|claw|hand|finger|thumb|index|middle|ring|pinky|vel|speed|accel|rate|torque|effort|"
                       r"force|current|(?:^|[^a-z])(?:[xyz]|[rq][xyzw]|eef|ee|tcp|pose|quat|euler|effector)"
                       r"(?:[^a-z]|$)", re.I)
_JOINTS = 3
_BACK = 6                       # rows back, as far as a change of the action may still move the robot
_GAP = 4.0                      # of a number's usual step: as far in one row, frames are missing between two
_LESS = 0.8                     # of what a frame's own action leaves unexplained: no more is left by the next frame's
_FIRST = 1.25                   # of the most the robot does in any step after: as much of it, before the row is seen
_EVEN = 0.25                    # of how unevenly the action goes: what it asks for is so much more even, and so is
#                                 a step from where its robot was read to be
_ROWS, _AGAIN = 500, 100        # of fewer frames, nothing is said of it; and of one that is its state again
_LONG = 50_000                  # frames of one episode, as many are looked at: it may be hours long
UNASKED = "unspecified"         # the task that is recorded of a robot that sent none (engine/lerobot_writer)
# What a policy's contract (base/contract/robot_io.py) says of its robot's numbers: where they are, then of each axis,
# which a recording says in its column's own words. Here, as a robot records on a Python that contract is not read on.
VECTOR_PLACE = ("key", "feature", "shape", "names_source")
VECTOR_FIELDS = {"state": (*VECTOR_PLACE, "names", "units", "wraps"),
                 "action": (*VECTOR_PLACE, "names", "units", "wraps", "mode", "grippers")}
_THREADS = 8
_JOINT_LANES = {"state": "observed joints", "action": "action targets"}
_JointAxis = tuple[str, str]


def _joint_axes(robot_io: Mapping, source: str) -> dict[str, tuple[_JointAxis, ...]]:
    axes = {}
    for lane, label in _JOINT_LANES.items():
        vector = robot_io.get(lane) if isinstance(robot_io, Mapping) else None
        names = vector.get("names") if isinstance(vector, Mapping) else None
        units = vector.get("units") if isinstance(vector, Mapping) else None
        if (not isinstance(names, (list, tuple)) or not names
                or not all(isinstance(name, str) and name.strip() for name in names)
                or len(set(names)) != len(names)
                or not isinstance(units, (list, tuple)) or len(units) != len(names)
                or not all(isinstance(unit, str) and unit.strip() for unit in units)):
            raise ValueError(f"Give {source} robot_io.{lane} distinct names and one unit per joint for "
                             f"{label}, in order.")
        axes[lane] = tuple(zip(names, units))
    return axes


class LeRobotStateGuard:
    """Check a LeRobot policy's joint units and order, and its first reading against the saved observation range.

    Set `robot_io` to the checkpoint's state and action names and units to require the connected robot to declare its
    own names and units. Without a checkpoint declaration, only the numerical range is checked.
    """

    def __init__(self, preprocessor: Any, *, robot_io: Mapping | None = None) -> None:
        self.center: np.ndarray | None = None
        self._range: tuple[np.ndarray, np.ndarray] | None = None
        self._axes = _joint_axes(robot_io, "the checkpoint's") if robot_io is not None else None
        for step in preprocessor.steps:
            recorded = (getattr(step, "stats", None) or {}).get("observation.state")
            if recorded and (bounds := _joint_range(recorded)) is not None:
                low, high = self._range = bounds
                self.center = ((low + high) / 2).astype(np.float32)
                break
        if self._axes is not None and self.center is not None and len(self._axes["state"]) != self.center.size:
            raise ValueError(f"The checkpoint's robot_io.state must describe all {self.center.size} observed joints.")

    def check(self, state: Any, episode: Any, *, robot_io: Mapping | None = None) -> None:
        """Raise ConversionError if the robot's declared joint units or order differ, or if the first state is far
        outside the recording range. Pass the robot's own `robot_io` for every observation used for an action."""
        # the contract's, which a robot that only records does without
        from .convert import ConversionError
        if self._axes is not None:
            if robot_io is None:
                raise ConversionError("Include robot_io with the names and units of the joints your robot reads and "
                                      "writes, in order, before requesting actions.")
            try:
                given_axes = _joint_axes(robot_io, "the robot's")
            except ValueError as exc:
                raise ConversionError(str(exc)) from None
            for lane, label in _JOINT_LANES.items():
                expected, actual = self._axes[lane], given_axes[lane]
                if tuple(name for name, _ in expected) != tuple(name for name, _ in actual):
                    raise ConversionError(f"The robot's {label} differ from the checkpoint's joint order. "
                                          f"Check the names in robot_io.{lane}.")
                for (name, want), (_, got) in zip(expected, actual):
                    if got != want:
                        raise ConversionError(f"For {label}, joint {name!r} expects {want!r}. "
                                              f"The robot reports {got!r}.")

        checked = "lerobot.state_checked"
        if episode.local.get(checked) or (self._axes is None and (self._range is None or state is None)):
            return
        joints = len(self._axes["state"]) if self._axes is not None else self._range[0].size
        shape_error = f"observation.state must contain {joints} finite joint values in the checkpoint's order."
        try:
            given = np.asarray(state, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            raise ConversionError(shape_error) from None
        if given.shape != (joints,) or not np.isfinite(given).all():
            raise ConversionError(shape_error)
        if self._range is None:
            episode.local[checked] = True
            return
        low, high = self._range

        width = high - low
        varied = width > 0
        if np.any(varied):
            distance = np.maximum(low - given, given - high)
            scale = np.maximum(width, np.median(width[varied]))
            far = varied & (distance > scale / 2)
            # A scale mismatch can affect just a gripper. Numeric ranges overlap, so require a distant reading first.
            rescaled = any(np.any(far & (low <= given * factor) & (given * factor <= high))
                           for factor in (0.01, 100.0, np.pi / 180, 180 / np.pi))
            if (np.any(distance > 2 * scale) or rescaled or 2 * np.count_nonzero(far) > np.count_nonzero(varied)
                    or _looks_swapped(given, low, high, far)):
                raise ConversionError("The first joint readings are far from your recordings. Check the units and "
                                      "joint order of observation.state before moving the robot.")
        episode.local[checked] = True


def _looks_swapped(state: np.ndarray, low: np.ndarray, high: np.ndarray, far: np.ndarray) -> bool:
    """Two distant readings each fit the other's recorded axis."""
    given = state[far]
    if given.size < 2:
        return False
    fits = (low[far, None] <= given) & (given <= high[far, None])
    return bool(np.any(fits & fits.T))


def _joint_range(stats: Mapping) -> tuple[np.ndarray, np.ndarray] | None:
    if "min" in stats and "max" in stats:
        low, high = (np.asarray(stats[key], dtype=np.float64).ravel() for key in ("min", "max"))
    elif "mean" in stats and "std" in stats:
        mean, std = (np.asarray(stats[key], dtype=np.float64).ravel() for key in ("mean", "std"))
        if mean.shape != std.shape:
            return None
        low, high = mean - 3 * std, mean + 3 * std
    else:
        return None
    finite = low.size and low.shape == high.shape and np.isfinite(low).all() and np.isfinite(high).all()
    return (low, high) if finite and np.all(low <= high) else None


@dataclass
class Found:
    """What check() read of a dataset, each episode by its number."""

    folder: Path
    info: dict                                          # meta/info.json
    said: dict = field(default_factory=dict)            # {an episode: its row of meta/episodes, but for its statistics}
    frames: dict = field(default_factory=dict)          # {an episode: how many frames its data holds}
    success: dict = field(default_factory=dict)         # {an episode: True, False, or None where nothing labels it}
    # {an episode: whether a person drove any frame of it; None where one does not say, and none says that they did}
    driven: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)            # {an episode: what its copies alone have the same, or ""}
    tasks: dict = field(default_factory=dict)           # {task_index: the task in words}
    episode_tasks: dict = field(default_factory=dict)   # {an episode: the task_index of each task its frames are of}
    videos: dict = field(default_factory=dict)          # {an episode: {a camera: (file, from second, to or None)}}
    wrong: list = field(default_factory=list)           # [{"episode", "file", "why"}]: what cannot be trained on
    suspicious: list = field(default_factory=list)      # the same of what is worth a look
    joints: list = field(default_factory=list)          # those of it of a joint whose reading does not change
    unread: dict = field(default_factory=dict)          # {a column of the observations no example holds: why}
    unread_files: set = field(default_factory=set)      # the data files that cannot be read
    between: set = field(default_factory=set)           # the episodes whose videos hold more frames between their own
    idle: dict = field(default_factory=dict)            # {an episode: how many frames pass before its robot sets off}
    late: str = ""                                      # what is said of an action that is surely written a row late
    late_episodes: tuple = ()                           # and the episodes it is so of, where one row up puts it right
    data: dict = field(default_factory=dict)            # {an episode: the data file its frames are in}

    def left_out(self) -> dict:
        """{an episode that cannot be trained on: why}. InvalidRequest where none can."""
        why: dict = {}
        for each in self.wrong:
            why.setdefault(each["episode"], f"{each['why']} ({each['file']})" if each["file"] else each["why"])
        if None in why:
            raise InvalidRequest(f"{self.folder}: {why[None]}")
        if not self.frames:
            raise InvalidRequest(f"{self.folder} holds no episode to train on")
        if len(why) == len(self.frames):
            raise InvalidRequest(f"{self.folder}: {_none_of(why)}")
        return why

    def tasks_of(self, episode: int) -> list:
        """The task_index of each task of an episode: of one whose robot was asked after it began, what it was asked."""
        own = self.episode_tasks.get(episode, [])
        return [t for t in own if t not in self.tasks or not says_nothing(self.tasks[t])] or own

    def unasked(self) -> list:
        """The episodes that say nothing of what their robot was asked to do."""
        said = {t for t, words in self.tasks.items() if not says_nothing(words)}
        return [n for n, own in self.episode_tasks.items() if own and not said.intersection(own)]

    def still(self) -> list:
        """Its `joints`, but for those of an episode labelled a failure: nothing is learned of one."""
        return [each for each in self.joints if self.success.get(each["episode"]) is not False]

    def idle_start(self) -> dict:
        """How many of its episodes begin with the robot standing still, and for how long (idle_start)."""
        return idle_start(np.array(list(self.idle.values()), float) / float(self.info["fps"]))


def read_info(folder: str | os.PathLike) -> dict:
    """A dataset's meta/info.json, its rate a number and each column's shape a list of them. InvalidRequest for a folder
    with none, one that does not say its frames' rate and columns, or a dataset in a form that is not read."""
    path = Path(folder) / "meta" / "info.json"
    if not path.is_file():
        raise InvalidRequest(f"{folder} is no LeRobot dataset: it has no meta/info.json")
    with _reading(path):
        info = json.loads(path.read_text())
        version, fps = str(info.get("codebase_version", "")), float(info["fps"])
        info["fps"] = int(fps) if fps.is_integer() else fps
        for feature in dict(info["features"]).values():
            feature["shape"] = [int(n) for n in feature.get("shape") or [1]]
            feature["dtype"], int(np.prod(feature["shape"])), iter(feature.get("names") or ())
    if not version.startswith(("v3.", "v2.")):
        raise InvalidRequest(f"{folder} is a LeRobot {version or 'dataset of no version'}: v3.0 and v2.1 are read")
    if not (math.isfinite(fps) and fps > 0):
        raise InvalidRequest(f"{folder} holds {fps:g} frames a second, by its meta/info.json: no such rate is played")
    return info


def read_capture(folder: str | os.PathLike) -> Optional[bytes]:
    """What says the size a camera's pictures had where its video, whose sides are even, has a line more ("sent_as",
    base.contract.robot_io): the meta/capture.json of a dataset written as its robot ran, or the meta/converted.json of
    one made of recordings in HDF5 (seq.data_convert). None for any other."""
    held = (Path(folder) / "meta" / name for name in ("capture.json", "converted.json"))
    return next((path.read_bytes() for path in held if path.is_file()), None)


def data_files(folder: Path) -> list:
    """The files of a dataset's frames, in the order of their rows. InvalidRequest where it has none."""
    files = sorted(p for p in (folder / "data").glob("*/*.parquet") if not p.name.startswith("."))
    if not files:
        raise InvalidRequest(f"{folder} holds no data/*/*.parquet file")
    return files


def listed(folder: Path) -> dict:
    """A dataset's own list of its episodes: {each file of it: its rows, but for their statistics}. InvalidRequest where
    there is none, or one that cannot be read."""
    import pyarrow.parquet as pq

    out: dict = {}
    if not str(read_info(folder)["codebase_version"]).startswith("v3."):
        files = [folder / "meta" / "episodes.jsonl"]
    else:
        files = sorted(p for p in (folder / "meta" / "episodes").glob("*/*.parquet") if not p.name.startswith("."))
        if not files:
            raise InvalidRequest(f"{folder} has no meta/episodes, which says where each episode is")
    for path in files:
        try:
            if path.suffix == ".jsonl":
                out[path] = _lines(path)
            else:
                file = pq.ParquetFile(path)
                out[path] = file.read(columns=[c for c in file.schema_arrow.names if not c.startswith("stats/")]
                                      ).to_pylist()
            for row in out[path]:
                row["episode_index"] = int(row["episode_index"])
        except (OSError, ValueError, KeyError) as exc:
            raise InvalidRequest(f"{folder}: {path.relative_to(folder).as_posix()}: {_why(exc, path)}") from None
    return out


def with_numpy(needs: str = "a LeRobot dataset is parquet files, and") -> None:
    """MissingPackage, `needs` said first, where this machine's pyarrow does not load beside its numpy, with the command
    that puts in one that does: from 26 on it takes no numpy 1, and one of before 16 no numpy 2, and pip puts in either.
    Of a machine with no pyarrow at all its caller says what to install."""
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError:
        return
    except ImportError as exc:
        fits = "'pyarrow<26'" if np.__version__.startswith("1.") else "-U pyarrow"
        raise MissingPackage(f"{needs} pyarrow does not load beside numpy {np.__version__}: {exc}",
                             hint=f"pip install {fits}") from None


def check(folder: str | os.PathLike, *, videos: bool = True, pictures: bool = True,
          action_column: str | None = None, state_column: str | None = None,
          camera_columns: set[str] | None = None, strict_columns: Sequence[str] = ()) -> Found:
    """The LeRobot dataset in `folder`, held to what it says of itself. InvalidRequest, saying why, for a folder that
    is no such dataset. `videos=False`: of one whose videos are not here, everything but them. `pictures=False`: of one
    whose data files hold none of their pictures' bytes here, everything but which episodes are one again.
    `camera_columns` limits camera validation to the views the policy reads. With `strict_columns` a bad vector in one
    of those columns refuses the whole recording."""
    with_numpy()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise MissingPackage("a LeRobot dataset is parquet files, which pyarrow reads",
                             hint="pip install 'sequence-ai[data]'") from None
    with _reading(Path(folder)):
        return _Check(Path(folder), videos, pictures, action_column, state_column, camera_columns, strict_columns).run()


@dataclass
class _Rows:
    """What a data file holds of one episode, rows that stand one after another."""

    file: str
    first: Optional[int]                                # its first row in the dataset, where that is known
    n: int
    index: Optional[tuple]                              # from and to which number its frames count themselves
    tasks: list
    won: dict                                           # {a column of _WON: what it says of the episode}
    wrong: list                                         # why its numbers cannot be trained on
    blank: dict                                         # {a column with no number in it from end to end: the same}
    low: np.ndarray                                     # each number's least and most
    high: np.ndarray
    pace: float                                         # frames a second, by their timestamps; 0 where they say none
    digest: Any                                         # of its numbers, and then of its videos' frames
    between: bool = False                               # whether a video of it holds more frames between them
    idle: int = 0                                       # how many of them pass before its robot sets off
    driven: Optional[bool] = None                       # whether a person drove any of them (_by_hand)
    lag: Optional[np.ndarray] = None                    # how its robot follows its action (_lag)
    again: Optional[np.ndarray] = None                  # of each joint, whether its action is its state again
    run: str = ""                                       # its numbers and when each frame was seen, to the microsecond:
    #                                                     no two runs of a robot have the same; "" of a single frame,
    #                                                     which is seen as its episode begins


class _Check:
    """One look through a dataset."""

    def __init__(self, folder: Path, opened: bool, pictures: bool,
                 action_column: str | None, state_column: str | None, camera_columns: set[str] | None,
                 strict_columns: Sequence[str]) -> None:
        self.folder, self.opened, self.pictures, info = folder, opened, pictures, read_info(folder)
        self.strict_columns = strict_columns
        self.fps, self.v3 = float(info["fps"]), str(info["codebase_version"]).startswith("v3.")
        self.action = action_column or action_of(info["features"])
        self.state = state_column or "observation.state"
        own = observed(info["features"])
        if state_column is not None:
            own[state_column] = info["features"][state_column]
        # what says the robot moves: its action, which may be one velocity all along, and where it is
        self.moves = [self.action, *(k for k in own if k in (state_column, "observation.state")
                                   or not k.startswith("observation."))]
        seen = {k: f for k, f in info["features"].items() if k in own or k == self.action}
        unread = passed_by(info["features"])
        unread.pop(state_column, None)
        if camera_columns is not None:
            unread.update({k: "the policy does not read this camera" for k, f in seen.items()
                           if f["dtype"] in _VISUAL and k not in camera_columns})
        self.found = Found(folder, info, unread={**unread, **{k: _unread(f) for k, f in seen.items() if _unread(f)}})
        seen = {k: f for k, f in seen.items() if k not in self.found.unread}
        self.videos = [k for k, f in seen.items() if f["dtype"] == "video"]
        self.images = [k for k, f in seen.items() if f["dtype"] == "image"]
        numbers = {k: int(np.prod(f.get("shape") or [1])) for k, f in seen.items() if f["dtype"] not in _VISUAL}
        self.numbers = {k: n for k, n in numbers.items() if n <= _WIDE}
        self.maps = [k for k in numbers if k not in self.numbers]
        self.won = [k for k in _WON if k in info["features"]]
        self.drove = [k for k in _DRIVEN if k in info["features"]][:1]
        # as info.json lists them: of a dataset that is not all here, no other column is (the platform's reader)
        self.single = [k for k in (*self.drove, "observed_at") if one_number(info["features"].get(k))]
        # the joints that the state and the action both name, by their places in each
        self.joints: list = []
        if {self.state, self.action} <= self.numbers.keys():
            names = self._called(self.state)
            its = [(i, j) for i, j, *_ in self._joints(0, 0)
                   if _JOINT.search(names[i]) and not _NO_JOINT.search(names[i])]
            self.joints = its if len(its) >= _JOINTS else []
        self.rows: dict = {}                            # {an episode: [_Rows]}

    def run(self) -> Found:
        """Everything looked at, once."""
        found = self.found
        self._meta()
        with ThreadPoolExecutor(_THREADS) as pool:
            unread = self._data(pool)
            for n in sorted({*found.said, *self.rows}):
                self._episode(n, unread)
            self._labels()
            self._videos(pool)
        self._look()
        good = self._good()
        blank = [n for n in good if found.success[n] is None]
        if blank and len(blank) < len(good):
            named, others = _named(blank)
            label = " ".join(["sequence data label", shell_word(self.folder), *named])
            self._wrong(None, "", f"{len(blank)} of its {len(good)} episodes are labelled neither a success nor a "
                                  f"failure: label episode{'s' * (len(blank) > 1)} {' '.join(named)}"
                                  f"{f' and {others:,} more' if others else ''} too, with `{label} --success` or "
                                  f"`{label} --failed`")
        total, of_why = len(found.frames), {}                           # {why: {an episode: what is said of it first}}
        for each in found.wrong:
            of_why.setdefault(each["why"], {}).setdefault(each["episode"], each)
        for why, alike in of_why.items():                               # said of every episode, it is the dataset's
            if 1 < total == len(alike) and None not in alike:
                found.wrong = [{**alike[min(alike)], "episode": None, "why": _none_of({n: why for n in alike})},
                               *(each for each in found.wrong if each["why"] != why)]
        found.wrong.sort(key=lambda each: -1 if each["episode"] is None else each["episode"])
        return found

    def _wrong(self, episode: Optional[int], file: str, why: str) -> None:
        self.found.wrong.append({"episode": episode, "file": file, "why": why})

    def _odd(self, episode: Optional[int], why: str, file: str = "") -> None:
        self.found.suspicious.append({"episode": episode, "file": file, "why": why})

    def _good(self) -> list:
        """The episodes nothing is wrong of so far."""
        broken = {each["episode"] for each in self.found.wrong}
        return [n for n in sorted(self.rows) if n not in broken]

    # --- what it says of itself ---------------------------------------------------------------------------------------
    def _meta(self) -> None:
        """The list of its episodes and that of its tasks."""
        for row in (row for rows in listed(self.folder).values() for row in rows):
            if row["episode_index"] in self.found.said:
                self._wrong(row["episode_index"], "", "meta/episodes lists it twice")
            self.found.said[row["episode_index"]] = row
        if self.action not in {*self.numbers, *self.maps}:
            self._wrong(None, "meta/info.json", f"its column {self.action} holds no numbers" if self.action else
                        f"it has {no_action(self.found.info['features'])}")
        path = self.folder / "meta" / ("tasks.parquet" if self.v3 else "tasks.jsonl")
        try:
            self.found.tasks = _tasks(path)
        except (OSError, ValueError, KeyError) as exc:
            self._wrong(None, f"meta/{path.name}", _why(exc, path))

    # --- the numbers of every frame -----------------------------------------------------------------------------------
    def _data(self, pool: Any) -> dict:
        """Every data file read, its episodes put in `rows`: {a file that cannot be read: why}."""
        unread, at = {}, 0
        files = data_files(self.folder)
        for path, got in zip(files, pool.map(self._file, files)):
            if isinstance(got, str):
                unread[self._name(path)], at = got, None                # which rows the next ones are is not known then
                self.found.unread_files.add(path)
                continue
            episodes, count, label = got
            if label:
                self._wrong(None, self._name(path), label)
            for n, rows in episodes:
                rows.first = None if at is None else at + rows.first
                self.rows.setdefault(n, []).append(rows)
            at = None if at is None else at + count
        # a column with no number in any episode is one that nobody filled in: no policy is trained on it
        parts = [rows for each in self.rows.values() for rows in each]
        for column in {c: None for rows in parts for c in rows.blank}:
            if all(column in rows.blank for rows in parts):
                self._odd(None, f"{column} holds no number in any episode")
                continue
            for rows in parts:
                rows.wrong += [rows.blank[column]] if column in rows.blank else []
        return unread

    def _file(self, path: Path) -> Any:
        """([(an episode, its _Rows)], how many rows there are, what is wrong of its labels) of a data file, or why it
        cannot be read."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        needed = ["episode_index", "task_index", *self.numbers]
        try:
            file = pq.ParquetFile(pa.memory_map(str(path)))         # a path would be asked first what it is a path of
            there = file.schema_arrow.names
            gone = [c for c in (*needed, *self.maps, *self.images) if c not in there]
            if gone:
                raise ValueError(f"it has no column {', '.join(gone)}")
            more = ("frame_index", "timestamp", "index", *self.won, *self.single)
            table = file.read(columns=[*needed, *(c for c in more if c in there)], use_threads=False)
            absent = {**{c: _absent(file, c, c) for c in self.maps},
                      **{c: _absent(file, c, f"{c}.bytes") for c in self.images}}
        except (OSError, ValueError) as exc:
            return _why(exc, path)
        columns, label, read = {}, "", {**dict.fromkeys(self.won, _votes), **dict.fromkeys(self.single, _single)}
        for name in table.column_names:
            try:
                columns[name] = read[name](table[name]) if name in read else _numbers(table[name],
                                                                                      self.numbers.get(name, 1))
            except ValueError as exc:
                label = f"{name} is {exc} at a frame: {_LABELS}"
        episode = np.nan_to_num(columns["episode_index"][0][:, 0], nan=-1).astype(np.int64)
        starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]][:len(episode)])
        name = self._name(path)
        return [(int(episode[a]), self._rows(name, columns, absent, int(a), int(b)))
                for a, b in zip(starts, [*starts[1:], len(episode)])], len(episode), label

    def _rows(self, file: str, columns: dict, absent: dict, a: int, b: int) -> _Rows:
        """Rows a to b of a data file, an episode's."""
        held = {c: tuple(part[a:b] for part in parts) for c, parts in columns.items()}
        digest, wrong, blank = hashlib.blake2b(digest_size=16), [], {}
        for c, width in self.numbers.items():
            why = _unfit(c, *held[c], width)
            if why:
                if c in self.strict_columns:
                    bad, joints = np.argwhere(~np.isfinite(held[c][0])), names_of(self.found.info["features"][c])
                    where = [f"episode {held['episode_index'][0][0, 0]:g}", *(joints[i] for _, i in bad[:1] if joints)]
                    raise InvalidRequest(f"{self.folder}: {why} ({', '.join([*where, file])})")
                if c not in (self.action, self.state) and np.isnan(held[c][0]).all() and held[c][1].all():
                    blank[c] = why
                else:
                    wrong.append(why)
            digest.update(held[c][0].tobytes())
        wrong += [f"frame {np.flatnonzero(gone[a:b])[0]} has no {c}" for c, gone in absent.items()
                  if gone is not None and gone[a:b].any()]
        numbers = np.concatenate([held[c][0] for c in self.numbers] or [np.zeros((b - a, 1))], axis=1)
        index = held["index"][0][:, 0] if "index" in held else None
        frame, at = (held[c][0][:, 0] if c in held else None for c in ("frame_index", "timestamp"))
        its = [held[c][0][:_LONG, list(places)].astype(float) for c, places in
               zip((self.state, self.action), zip(*self.joints))] if self.joints and not wrong else ()
        took = float(at[-1] - at[0]) if at is not None else 0
        run = digest.copy()
        run.update(held["observed_at"][0].tobytes() if "observed_at" in held else b"")
        run = run.hexdigest() if b - a > 1 else ""
        return _Rows(file, a, b - a, None if index is None else (index[0], index[-1] + 1),
                     np.unique(held["task_index"][0]).tolist(),
                     {c: _said(held[c][0]) for c in self.won if c in held}, [*wrong, *self._in_time(frame, at)], blank,
                     numbers.min(axis=0), numbers.max(axis=0), (b - a - 1) / took if took > 0 else 0.0, digest,
                     idle=_idle([held[c][0] for c in self.moves if c in self.numbers]),
                     driven=next((_by_hand(held[c][0]) for c in self.drove if c in held), None), run=run,
                     lag=_lag(*its) if its else None, again=_again(*its) if its else None)

    def _in_time(self, frame: Optional[np.ndarray], at: Optional[np.ndarray]) -> Iterable[str]:
        """What is wrong of when an episode's frames are. A picture in a video is found by its frame's place among the
        episode's rows, which are then one a picture from the first on; without one they only are to be in order."""
        if frame is not None:
            step = np.diff(frame)
            off = np.flatnonzero(step != 1 if self.videos else step <= 0)
            if len(off):
                yield f"frame {frame[off[0] + 1]:g} comes after frame {frame[off[0]]:g}"
        if at is not None and self.videos:
            off = np.flatnonzero(~(np.abs(at - np.arange(len(at)) / self.fps) < 0.5 / self.fps))
            if len(off):
                yield (f"frame {off[0]} is at {at[off[0]]:.3f} s by its timestamp, and at {self.fps:g} frames a second "
                       f"it is at {off[0] / self.fps:.3f} s")

    # --- an episode ---------------------------------------------------------------------------------------------------
    def _episode(self, n: int, unread: dict) -> None:
        """What meta/episodes says of episode n, held to its rows."""
        said, rows = self.found.said.get(n, {}), self.rows.get(n, [])
        self.found.frames[n] = sum(r.n for r in rows)
        self.found.episode_tasks[n] = sorted({int(t) for r in rows for t in r.tasks if t == t})
        hands = {r.driven for r in rows}
        self.found.driven[n] = True in hands or (False if hands == {False} else None)
        self.found.runs[n] = rows[0].run if rows else ""
        where, length = self._place(n, said), said.get("length")
        if not rows:
            where = where or next(iter(unread), "")         # nothing says where they are: in a file that is not read
            self._wrong(n, where, unread.get(where) or (
                "the file is not there" if where and not (self.folder / where).is_file() else
                f"none of its {length} frames is in the data" if length else "it has no frame"))
            return
        first, others = rows[0], rows[1:]
        self.found.idle[n], self.found.data[n] = first.idle, first.file
        for why in first.wrong:
            self._wrong(n, first.file, why)
        begin, end = said.get("dataset_from_index"), said.get("dataset_to_index")
        own = None if first.first is None else (first.first, first.first + first.n)
        unknown = [t for t in first.tasks if t not in self.found.tasks]
        if others:
            self._wrong(n, others[0].file, f"its rows are in {len(rows)} places of the data, not one after another")
        elif n not in self.found.said:
            self._wrong(n, first.file, "meta/episodes does not list it")
        elif length not in (None, first.n):
            self._wrong(n, first.file, f"meta/episodes says it has {length} frames, and its data has {first.n}")
        elif None not in (begin, end) and (own or first.index) and (begin, end) not in (own, first.index):
            self._wrong(n, first.file, "meta/episodes says its rows are {} to {}, and they are {:g} to {:g}".format(
                begin, end, *(own or first.index)))
        elif where not in ("", first.file):
            self._wrong(n, where, f"meta/episodes says it is in this file, and it is in {first.file}")
        if unknown and self.found.tasks:
            self._wrong(n, first.file, f"it is of task {unknown[0]:g}, which meta/tasks."
                                       f"{'parquet' if self.v3 else 'jsonl'} does not name")

    def _place(self, n: int, said: dict) -> str:
        """The file an episode's rows are in, by what the dataset says of it; empty where it does not say."""
        held = {"chunk_index": said.get("data/chunk_index"), "file_index": said.get("data/file_index")}
        if self.v3 and None in held.values():
            return ""
        path = self.found.info.get("data_path") or (
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet" if self.v3 else
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        chunk = n // int(self.found.info.get("chunks_size", 1000))
        return self._name(_inside(self.folder, path, {**held, "episode_index": n, "episode_chunk": chunk}))

    def _labels(self) -> None:
        """Each episode's label: that of meta/episodes, else of the frames' own column where it says one of them won."""
        labels = {}
        for n in self.found.frames:
            try:
                labels[n] = _label(_said_of(self.found.said.get(n, {})))
            except ValueError as exc:
                self._wrong(None, "", f"episode {n}'s success is {exc} in meta/episodes: {_LABELS}")
                labels[n] = None
        for column in self.won:
            if all(label is None for label in labels.values()):
                each = {n: next((r.won.get(column) for r in self.rows.get(n, ())), None) for n in labels}
                # false of every frame it has is a column nobody filled in: public sets of demonstrations hold one
                labels = each if any(each.values()) else labels
        self.found.success = labels

    # --- its videos ---------------------------------------------------------------------------------------------------
    def _videos(self, pool: Any) -> None:
        """Where each episode's videos are, and its frames looked for in them, where a reader looks for them."""
        wanted, good = {}, set(self._good())
        for n in sorted(self.found.frames):
            for camera in self.videos:
                try:
                    path, *span = self._span(n, camera)
                except ValueError as exc:
                    if n in good:
                        self._wrong(n, "", str(exc))
                    continue
                self.found.videos.setdefault(n, {})[camera] = (path, *span)
                if n in good and self.opened:
                    wanted.setdefault(path, []).append((n, *span))
        for path, got in zip(wanted, pool.map(self._shown, wanted)):
            for n, begin, end in wanted[path]:
                why = got if isinstance(got, str) else self._held(self.rows[n][0], begin, end, *got)
                if why:
                    self._wrong(n, path, why)
        good = set(self._good())
        self.found.between = {n for n in good if self.rows[n][0].between}
        for path, parts in wanted.items():              # frames two have in common, though not all: whose are they?
            parts = sorted((begin, n) for n, begin, _ in parts if n in good)
            for (begin, n), (after, m) in zip(parts, parts[1:]):
                both = round((begin - after) * self.fps) + self.found.frames[n]
                if 0 < both < min(self.found.frames[n], self.found.frames[m]):
                    self._odd(m, f"its first {both} frames of the video are episode {n}'s last", path)

    def _span(self, n: int, camera: str) -> tuple:
        """(an episode's video, from which second of it, to which or None). ValueError where that is not said."""
        said, path = self.found.said.get(n, {}), self.found.info.get("video_path")
        if not path:
            raise ValueError("meta/info.json says no video_path, where the videos are")
        chunk = n // int(self.found.info.get("chunks_size", 1000))
        held = {k: said.get(f"videos/{camera}/{k}") for k in ("chunk_index", "file_index", "from_timestamp")}
        if self.v3 and None in held.values():
            raise ValueError(f"meta/episodes does not say where its video of {camera} is")
        path = _inside(self.folder, path, {**held, "video_key": camera, "episode_chunk": chunk, "episode_index": n})
        end = said.get(f"videos/{camera}/to_timestamp") if self.v3 else None
        return self._name(path), float(held["from_timestamp"] or 0), None if end is None else float(end)

    def _shown(self, path: str) -> Any:
        """(when the frames of one of its videos are shown, their sizes), or why it has none."""
        try:
            return shown(self.folder / path)
        except (OSError, ValueError) as exc:
            return _why(exc, self.folder / path)

    def _held(self, rows: _Rows, begin: float, end: Optional[float], times: np.ndarray, sizes: np.ndarray) -> str:
        """Why an episode's frames are not in its video from `begin` on; empty where each is."""
        half, at = 0.5 / self.fps, begin + np.arange(rows.n) / self.fps
        k = np.searchsorted(times, at - half, side="right")         # the first of the frames shown in each one's time
        there = np.append(times, np.inf)[k] < at + half
        if not there.all():
            return f"the video has {int(there.sum()) or 'none'} of its {rows.n} frames"
        rows.digest.update(sizes[k].tobytes())
        rows.between |= bool((np.diff(k) != 1).any())
        if end is not None and end - begin < (rows.n - 0.5) / self.fps:
            return (f"meta/episodes gives it {end - begin:.2f} s of the video, and its {rows.n} frames are "
                    f"{rows.n / self.fps:.2f} s")
        return ""

    # --- the whole ----------------------------------------------------------------------------------------------------
    def _look(self) -> None:
        """What is worth a look in the episodes nothing is wrong of."""
        rows = {n: self.rows[n][0] for n in self._good()}
        if not rows:
            return
        low, high = np.stack([r.low for r in rows.values()]), np.stack([r.high for r in rows.values()])
        with np.errstate(invalid="ignore"):                         # of a column nobody filled in
            moves = (high - low > _STILL * (high.max(axis=0) - low.min(axis=0))).any(axis=1)
        seen: dict = {}
        for (n, r), moved in zip(rows.items(), moves):
            if r.n / self.fps < _SHORT_S:
                self._odd(n, f"it is {r.n / self.fps:.2g} s long")
            if not moved:
                self._odd(n, "nothing moves in it: its action and its state stay where they are")
            alike = seen.setdefault((r.n, r.digest.digest()), [])
            if alike and self._compared() and self._stills(alike[0]) == self._stills(n):
                self._odd(n, f"it is episode {alike[0]} again, byte for byte")
            alike.append(n)
        before = len(self.found.suspicious)
        self._read_still(rows, low, high)
        self.found.joints = self.found.suspicious[before:]
        self._row_late(rows, low, high)
        unasked = [n for n in self.found.unasked() if n in rows]
        if len(unasked) < len(rows) and unasked:        # where none is asked anything, no policy need read it
            self._odd(None, unasked_said(unasked, len(rows)))
        paces = [r.pace for r in rows.values() if r.pace]
        if paces and not self.videos and not 0.9 < np.median(paces) / self.fps < 1.1:
            self._odd(None, f"its timestamps are {np.median(paces):.3g} frames a second, and meta/info.json says "
                            f"{self.fps:g}")
        self.found.suspicious.sort(key=lambda each: -1 if each["episode"] is None else each["episode"])

    def _read_still(self, rows: Mapping, low: np.ndarray, high: np.ndarray) -> None:
        """The numbers of the robot's state that stay the very same through an episode while its action moves them: of a
        joint that is not read any more, a policy learns that what it is told does nothing. `low`, `high`: the least and
        the most of every number in each of `rows`."""
        begins = self._begins()
        if not {self.state, self.action} <= begins.keys():
            return
        with np.errstate(invalid="ignore"):                         # of a column nobody filled in
            goes = high.max(axis=0) - low.min(axis=0)
            most = np.quantile(goes[begins[self.action]:][:self.numbers[self.action]], 0.75)
            still, told = low == high, high - low > np.maximum(_TOLD * goes, _HELD * most)
        long = np.array([r.n / self.fps >= _SHORT_S for r in rows.values()])
        numbers = np.array(list(rows))
        for state, action, here, by in self._joints(begins[self.state], begins[self.action]):
            found = np.flatnonzero(still[:, state] & told[:, action] & long)
            if len(found) == len(rows) > 1:
                stays = ("does not move in any episode" if np.ptp(low[:, state]) else
                         f"stays at {low[0, state]:.4g} in every episode")
                self._odd(None, f"{here} {stays}, while {by} goes from {low[:, action].min():.4g} to "
                                f"{high[:, action].max():.4g}")
                continue
            for k in found:
                self._odd(int(numbers[k]), f"{here} stays at {low[k, state]:.4g} all along, while {by} goes from "
                                           f"{low[k, action]:.4g} to {high[k, action]:.4g}")

    def _row_late(self, rows: Mapping, low: np.ndarray, high: np.ndarray) -> None:
        """An action that says where the robot goes one row late: it stands beside a frame that was seen after it was
        sent, or is the state of its own frame again. A training on it ends well, and its robot falls short.
        `low`, `high`: the least and the most of every number in each of `rows`.
        WHY only where it is sure: of an arm that follows slowly a row more or less is hardly told, nor does it lose
        much by it, and whoever puts a right dataset one row up has it wrong. So nothing is said of one that is not."""
        if not self.joints:
            return
        state = self._begins()[self.state]
        here = [state + i for i, _ in self.joints]
        low, high = low[:, here], high[:, here]
        most = high.max(axis=0) - low.min(axis=0)
        goes = high - low > _TOLD * np.maximum(most, _TOLD * most.max())    # one held all along shakes in each
        # by every joint that goes anywhere in it, and all of them in one where none does. Of a robot stepped
        # from where it is, those that nobody steps are told to be there, and the one that moves is not.
        again = {n: its.any() for (n, r), its in zip(rows.items(), goes)
                 if r.again is not None and r.again[its if its.any() else slice(None)].all()}
        lags = {n: r.lag for n, r in rows.items() if r.lag is not None}
        sure, own, following = _late(sum(lags.values())) if lags else (False, 0, 0)
        sure = sure and sum(first > after for first, after in map(_answers, lags.values())) * 3 >= len(lags) * 2
        learns = "A policy learns every move a frame late from it, and its robot falls short"
        put = "Move each action up one row: the one at frame 1 belongs to frame 0"
        if sum(rows[n].n for n, moves in again.items() if moves) >= _AGAIN:
            named, others = _named(again)
            which = ", ".join(named) + f" and {others:,} more" * bool(others)
            some = f"{len(again):,} of {len(rows):,} episodes ({which})" if len(again) < len(rows) else "every episode"
            self.found.late = (f"{self.action} is {self.state} again in {some}: it says where the robot is, not "
                               f"where it goes. {learns} or stands still. {put}")
        elif sure:
            self.found.late = (f"{self.action} is a row late: what the robot does after a frame is what the next "
                               f"frame's action says ({following:.0%} off), not its own ({own:.0%} off). {learns}. "
                               f"{put}")
        else:
            return
        if self._can_shift_action():
            # One recorder writes all of a dataset, and a training of half of it put right learns both. Where the
            # whole is sure, leave an episode alone only if its own row says what the robot does as well as the next.
            self.found.late_episodes = tuple(
                n for n in rows if n in again or sure and not (n in lags and np.less_equal(*_off(lags[n])[:2])))
        self._odd(None, self.found.late)

    def _can_shift_action(self) -> bool:
        """Whether the aligned joints describe positions in the same units in the action column we can shift."""
        if (self.state, self.action) != ("observation.state", "action"):
            return False
        features = self.found.info["features"]
        if features[self.action].get("mode") not in (None, "absolute", "position"):
            return False
        units = []
        for column in (self.state, self.action):
            held = features[column].get("units")
            width = self.numbers[column]
            if isinstance(held, str):
                held = [held] * width
            if held is not None and (not isinstance(held, list) or len(held) != width
                                     or any(not isinstance(unit, str) or not unit.strip() for unit in held)):
                return False
            units.append(held)
        state, action = units
        if state is None or action is None:
            return state is None and action is None
        return all(state[i] == action[j] for i, j in self.joints)

    def _begins(self) -> dict:
        """{a column: where its numbers begin among those of all of them}"""
        return dict(zip(self.numbers, np.cumsum([0, *self.numbers.values()]).tolist()))

    def _joints(self, state: int, action: int) -> Iterator[tuple]:
        """(where a number of the robot's state is among all of them, where the one of its action is that moves the same
        joint, how each is said): those of one name. `state`, `action`: where the numbers of the two begin.
        WHY never by their place: a state of poses and an action of steps are as many numbers, and connect(record=)
        writes a state in the order of its names and an action in that of the robot's own."""
        read, sent = self._called(self.state), self._called(self.action)
        for i, name in enumerate(read):
            if read.count(name) == sent.count(name) == 1:
                j = sent.index(name)
                yield state + i, action + j, f"{self.state}[{i}] ({name})", f"{self.action}[{j}]"

    def _called(self, column: str) -> tuple:
        """What the dataset calls each number of a column, in order; none where it says no more than their places."""
        names = names_of(self.found.info["features"][column])
        if not names and column == self.action:
            # where connect(record=) keeps an action's: a file that is not here, or not whole, is no error of the data
            with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                sent = json.loads((self.folder / "meta" / "capture.json").read_text()).get("action")
                names = tuple(".".join(map(str, keys)) for keys in sent)
        numbered = tuple(f"motor_{i}" for i in range(len(names)))           # as LeRobot's port of Open X-Embodiment has
        return names if len(names) == self.numbers[column] and names != numbered else ()

    def _compared(self) -> bool:
        """Whether all that tells two episodes apart is here to be read."""
        return (self.opened or not self.videos) and (self.pictures or not self.images)

    def _stills(self, n: int) -> list:
        """What tells the pictures of an episode that are kept in its data file."""
        import pyarrow.parquet as pq

        if not self.images:
            return []
        held = pq.read_table(self.folder / self.rows[n][0].file, columns=self.images,
                             filters=[("episode_index", "=", n)])
        return [hashlib.sha256(b"".join(p["bytes"] or str(p["path"]).encode() for p in held[c].to_pylist())).digest()
                for c in self.images]

    def _name(self, path: Path) -> str:
        return "/".join(path.parts[len(self.folder.parts):])


# --- a frame's numbers ------------------------------------------------------------------------------------------------
def _idle(parts: Sequence[np.ndarray]) -> int:
    """How many frames of an episode pass before the one its robot sets off from: the last in which none of its numbers,
    in `parts` a frame a row, is as far from where it began as _MOVES of how far that number goes in the episode. None
    of one that goes half as fast until then as after it: a slow robot is on its way from the first."""
    values = np.concatenate(parts, axis=1) if parts else np.zeros((0, 1))
    if not len(values):
        return 0
    with np.errstate(invalid="ignore"):                                     # one with an infinite number is left out
        goes = np.ptp(values, axis=0)
        moved = (np.abs(values - values[0]) > _MOVES * goes).any(axis=1)
        if not moved.any():
            return len(values)
        idle = int(moved.argmax()) - 1                                      # the first is as far as itself: none
        pace = np.abs(np.diff(values[:, goes > 0] / goes[goes > 0], axis=0)).mean(axis=1)
        return idle if idle and pace[:idle].mean() < pace[idle:].mean() / 2 else 0


def _again(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Of each joint, a column of both, whether its action is its state again: at nearly every frame, and at nearly all
    of the tenth of its steps that go the farthest. While a robot stands, where it is told to go may well be there."""
    same = np.abs(action - state) <= 1e-6 * np.maximum(1.0, np.abs(state))
    again, step = same.mean(axis=0) >= 0.9, np.abs(np.diff(state, axis=0))
    for joint in np.flatnonzero(again):
        moves = np.flatnonzero(step[:, joint])
        most = moves[np.argsort(-step[moves, joint])[:max(5, len(moves) // 10)]]
        again[joint] = same[most, joint].mean() >= 0.9 if len(most) else True
    return again


def _lag(state: np.ndarray, action: np.ndarray) -> Optional[np.ndarray]:
    """How the robot follows its action in one episode, a joint a column of both: sums, which are those of several
    episodes added up (_answers, _late); None of one too short. Of each step from a row to the next: by how much each
    change of the action moves it, from the one that the next row makes to that of _BACK rows before; and how far it is
    from what the action asks at its own row, at the next and at the one after; and how unevenly the action goes, and
    what it asks at its own row. A step near frames that are missing is left out: there both leap at once."""
    moved, sent = np.diff(state, axis=0), np.diff(action, axis=0)
    n, joints = moved.shape
    if n - 1 - _BACK < _BACK:
        return None
    whole = np.ones(moved.shape, bool)
    for step in (np.abs(moved), np.abs(sent)):
        most = (0.05 * (step > 0).sum(axis=0)).astype(int)                      # of those that move at all, a twentieth
        whole &= step <= _GAP * np.sort(step, axis=0)[n - 1 - most, np.arange(joints)]
    near = [slice(_BACK + k, n - 1 + k) for k in range(1, -_BACK - 1, -1)]
    clean = np.ones((n - 1 - _BACK, joints), bool)
    for at in near:
        clean &= whole[at]
    changes, went = [sent[at].ravel() for at in near], moved[_BACK:n - 1].ravel()
    pairs, by = np.zeros((len(near), len(near))), np.zeros(len(near))
    for a, change in enumerate(changes):
        change = np.where(clean.ravel(), change, 0.0)
        pairs[a, a:], by[a] = [change @ other for other in changes[a:]], change @ went
    full = _BACK + np.flatnonzero(clean.all(axis=1))
    asks = ((action[full + k] - state[full], moved[full]) for k in (0, 1, 2))
    uneven = sent[full] - sent[full - 1]
    return np.concatenate([(pairs + np.triu(pairs, 1).T).ravel(), by,
                           *([(ask * did).sum(), (ask * ask).sum()] for ask, did in asks),
                           [(uneven ** 2).sum(), ((uneven - moved[full] + moved[full - 1]) ** 2).sum(),
                            (moved[full] ** 2).sum(), len(full)]])


def _answers(sums: np.ndarray) -> tuple:
    """Of a change of the action, how much of it the robot has made by the very row that it is written in, and the most
    that it makes in any one step from there on, by _lag's sums."""
    k = _BACK + 2
    changes, moved = sums[:k * k].reshape(k, k), sums[k * k:k * k + k]
    if not np.trace(changes) > 0:
        return 0.0, 0.0
    made = np.linalg.solve(changes + 1e-9 * np.trace(changes) * np.eye(k), moved)
    return float(made[1]), float(made[2:].max())


def _off(sums: np.ndarray) -> np.ndarray:
    """What is off of the robot's steps by the action of the row they begin at, by the next row's and by that of the one
    after it, by _lag's sums."""
    asks, went = sums[-10:-4].reshape(3, 2), sums[-2]
    return np.sqrt(np.maximum(0.0, 1 - asks[:, 0] ** 2 / np.maximum(asks[:, 1], 1e-300) / max(went, 1e-300)))


def _late(sums: np.ndarray) -> tuple:
    """(whether the action is surely written a row late, what is off of the robot's steps by the action of the row they
    begin at, and by the next row's), by _lag's sums of all episodes.
    WHY not of one that asks for more than its robot does, evenly, and goes unevenly itself: it was put together from
    where the robot was read to be in that very row, and what shook in the reading is in it too."""
    asked, (goes, asks, went, n) = sums[-9], sums[-4:]
    if n < _ROWS or not went > 0:
        return False, 0.0, 0.0
    off, (first, after) = _off(sums), _answers(sums)
    late = off[1] <= _LESS * off[0] and off[1] < off[2] and first >= _FIRST * after
    return bool(late and not (asked >= went and asks < _EVEN * goes)), float(off[0]), float(off[1])


# what follows idle_said where a training is near
IDLE_HOW = "from those steps a policy can learn to stand still. @loss(skip_idle_start=True) leaves them out"


def says_nothing(task: Any) -> bool:
    """Whether a dataset's task is no words of what its robot was asked to do: a v2.1 may write a null."""
    return not isinstance(task, str) or task.strip() in ("", UNASKED)


def unasked_said(unasked: Sequence[int], episodes: int) -> str:
    """Which of so many `episodes` do not say what their robot was asked to do, in a sentence; "" where none is."""
    if len(unasked) == episodes:
        return "no episode says what the robot was asked to do" * bool(unasked)
    named, others = _named(unasked)
    return (f"{len(unasked):,} of {episodes:,} episodes do not say what the robot was asked to do: "
            f"{', '.join(named)}{f' and {others:,} more' if others else ''}") * bool(unasked)


def idle_start(waits_s: np.ndarray) -> dict:
    """Of robots that stand `waits_s`, each episode's seconds, before they move: how many `episodes` do for _STANDS_S or
    more, and for how many `seconds` the middle one of those does."""
    stand = waits_s[waits_s >= _STANDS_S]
    return {"episodes": len(stand), "seconds": round(float(np.median(stand)), 3) if len(stand) else 0.0}


def idle_said(start: Mapping, episodes: int) -> str:
    """idle_start's in a sentence, of a dataset of so many `episodes`; "" where fewer than a tenth of them do."""
    if not start["episodes"] or start["episodes"] * 10 < episodes:
        return ""
    return (f"{start['episodes']:,} of {episodes:,} episodes begin with the robot standing still, for "
            f"{start['seconds']:.1f} s in the middle one")


def _numbers(column: Any, width: int) -> tuple:
    """(the numbers of each row, `width` of them; how many each row has) of a column: NaN for what is none."""
    import pyarrow as pa
    import pyarrow.compute as pc

    held = column.combine_chunks()
    widths, ends = np.broadcast_to(1, len(held)), None
    if pa.types.is_fixed_size_list(held.type) and not held.null_count:
        widths, held = np.broadcast_to(held.type.list_size, len(held)), held.flatten()
    while hasattr(held.type, "value_type"):                         # lists, of lists, to the numbers in them
        inside = pc.fill_null(pc.list_value_length(held), 0).to_numpy(zero_copy_only=False)
        ends = np.append(0, np.cumsum(widths)) if ends is None else ends
        ends, held = np.append(0, np.cumsum(inside))[ends], held.flatten()
        widths = np.diff(ends)
    if held.null_count or pa.types.is_boolean(held.type):
        held = held.cast(pa.float64())
    values = held.to_numpy(zero_copy_only=False)
    right = widths == width
    if not right.all():
        whole = np.full((len(widths), width), np.nan)
        whole[right] = values[np.repeat(right, widths)].reshape(-1, width)
        values = whole
    return values.reshape(-1, width), widths


def _unfit(name: str, values: np.ndarray, widths: np.ndarray, width: int) -> str:
    """Why an episode's numbers of a column cannot be trained on; empty where they can."""
    finite = np.isfinite(values)
    bad = np.flatnonzero(~finite.all(axis=1))
    if not len(bad):
        return ""
    k, more = bad[0], f", and at {len(bad) - 1} more" if len(bad) > 1 else ""
    if not widths[k]:
        return f"frame {k} has no {name}"
    if widths[k] != width:
        return f"{name} is {widths[k]} numbers a frame, and meta/info.json says {width}"
    return f"{name} is {values[k][~finite[k]][0]:g} at frame {k}{more}"


def _absent(file: Any, column: str, leaf: str) -> Optional[np.ndarray]:
    """Which rows of a parquet file hold nothing in a column whose values are large, by what the file says of its part
    `leaf`; None for no row, without the column read."""
    import pyarrow.compute as pc

    meta = file.metadata
    leaves = [i for i in range(meta.num_columns) if f"{meta.schema.column(i).path}.".startswith(f"{leaf}.")]
    said = [meta.row_group(g).column(i).statistics for g in range(meta.num_row_groups) for i in leaves]
    if not any(s is not None and s.null_count for s in said):
        return None
    held = file.read(columns=[column])[column].combine_chunks()
    if leaf == column:
        return held.is_null().to_numpy(zero_copy_only=False)
    return pc.and_(*(pc.struct_field(held, k).is_null() for k in ("bytes", "path"))).to_numpy(zero_copy_only=False)


def action_of(features: Iterable[str]) -> Optional[str]:
    """The column of a dataset's actions: `action`, as LeRobot names it, else `actions`, as openpi's scripts that write
    a dataset do. None where it has neither."""
    return next((name for name in _ACTION if name in features), None)


def names_in(raw: object) -> list[object]:
    """Match sequence_ai.base.contract.robot_io, which a robot's Python 3.9 cannot import.
    tests/engine/test_lerobot_check.py checks that both read the same names."""
    if isinstance(raw, Mapping):
        if sorted(map(str, raw.values())) == sorted(map(str, range(len(raw)))):
            return sorted(raw, key=lambda name: int(raw[name]))
        groups = list(raw.values())
    else:
        groups = raw if isinstance(raw, (list, tuple)) else []
        if not any(isinstance(held, (list, tuple)) for held in groups):
            return list(groups)
    return [name for held in groups if isinstance(held, (list, tuple)) for name in held]


def names_of(feature: Mapping) -> tuple:
    """The names a dataset gives the numbers of one of its columns, in order (names_in); none where it names no number,
    or not each."""
    names, shape = names_in(feature.get("names")), feature.get("shape") or [1]
    return tuple(map(str, names)) if len(shape) == 1 and len(names) == shape[0] else ()


def columns_named(features: Iterable[str], name: str) -> list:
    """The columns of a dataset that an argument `name` of a policy's loss may be (engine/handed): the one of that very
    name, else each whose name ends in it, as next.reward does in reward, but for what the robot observed."""
    return [name] if name in features else [column for column in features if column.rpartition(".")[2] == name
                                            and not column.startswith("observation.")]


def observed(features: Mapping) -> dict:
    """The columns of a dataset that are what its robot observed: those named observation., as LeRobot names them. Of a
    dataset with none, as openpi's scripts write one (image, wrist_image, state), its pictures and its floats, but for
    those that passed_by names."""
    named = {k: f for k, f in features.items() if k.startswith("observation.")}
    others = passed_by(features)
    return named or {k: f for k, f in features.items() if not _apart(k) and k not in others}


def passed_by(features: Mapping) -> dict:
    """{a column of a dataset that names none observation. and that is not taken for what its robot saw: why}: one that
    no robot sends its policy, by its name or its type, which would learn from what it has on none. None of those that
    are read for what they are (_apart), nor of one of words, which is said to be that (_unread)."""
    if any(k.startswith("observation.") for k in features):
        return {}
    out = {}
    for name, feature in features.items():
        if _apart(name) or feature["dtype"] == "string":
            continue
        words = set(re.split(r"[^a-z0-9]+", name.lower()))
        why = _ALONE.get(name.lower()) or next((why for why, of in _NO_ROBOT_SENDS.items() if words & of), None)
        if why is None and feature["dtype"] not in _VISUAL and not str(feature["dtype"]).startswith("float"):
            why = f"numbers of {feature['dtype']}, which count or mark its frames"
        if why:
            out[name] = f"{why}, and not what its robot saw"
    return out


def _apart(name: str) -> bool:
    """Whether a column is read for what it is, and never as an observation: the actions, what counts the frames, how an
    episode went, who drove it."""
    return name in (*_ACTION, *_COUNTS, "observed_at", *_WON, *_DRIVEN) or name.startswith("next.")


def no_action(features: Iterable[str]) -> str:
    """What is said of a dataset without an action, with the columns it has: those that count its frames, as every
    dataset's do, only where it has no other."""
    names = [name for name in features if name not in _COUNTS] or list(features)
    more = [f"{len(names) - 10:,} more"] if len(names) > 10 else []
    return f"no column named {' or '.join(_ACTION)} to train on" + (
        f", only {_and([*names[:10], *more])}" if names else "")


def _none_of(why: Mapping) -> str:
    """What is said of a dataset all of whose episodes are broken, {its number: why}."""
    first = min(why)
    if len(why) == 1:
        return f"its one episode cannot be trained on: episode {first}: {why[first]}"
    named, others = _named(why)
    return (f"none of its {len(why):,} episodes ({', '.join(named)}{f' and {others:,} more' if others else ''}) can be "
            f"trained on: episode {first}: {why[first]}")


def _and(words: Sequence[str]) -> str:
    """Several in words: a, b and c."""
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def _named(numbers: Iterable[int], most: int = 10) -> tuple:
    """Episodes by their numbers: (as `sequence data label` takes them, ["3", "7", "12-20"], the first of many; how
    many others there are)."""
    runs: list = []
    for n in sorted(numbers):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return [f"{a}-{b}" if b > a else f"{a}" for a, b in runs[:most]], sum(b - a + 1 for a, b in runs[most:])


def _said_of(row: Mapping) -> Any:
    """What an episode's row of meta/episodes says of whether it is a success: None where nothing does."""
    own, word = row.get("success"), row.get("episode_success")
    return _WORDS.get(str(word), word) if own is None else own


def _label(value: Any) -> Optional[bool]:
    """An episode's label, as a dataset may keep it: None for none. ValueError, holding it, for what is no label."""
    if value is None or value == "" or value != value:
        return None
    if isinstance(value, (bool, int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(repr(value))


def _votes(column: Any) -> tuple:
    """(what each frame of a column of labels says: 1, 0, or -1 for nothing,). ValueError, holding it, for what is no
    label."""
    held = column.combine_chunks()
    while hasattr(held.type, "value_type"):
        held = held.flatten()
    coded = held.dictionary_encode()
    votes = [{True: 1, False: 0, None: -1}[_label(value)] for value in coded.dictionary.to_pylist()]
    return (np.array([*votes, -1])[coded.indices.fill_null(len(votes)).to_numpy(zero_copy_only=False)],)


def _single(column: Any) -> tuple:
    """(the number that each frame of a column says, nan where it says no one number,): who drove it, 1 a person and 0
    none, or when it was seen. Never an error here: what trains on such a column says what is wrong of it
    (engine/lerobot)."""
    import pyarrow as pa

    try:
        return (_numbers(column, 1)[0][:, 0],)
    except (ValueError, pa.ArrowException):
        return (np.full(len(column), np.nan),)


def _by_hand(said: np.ndarray) -> Optional[bool]:
    """Whether a person drove any of an episode's frames, by what each says of it (_single)."""
    return bool((said == 1).any()) or (False if (said == 0).all() else None)


def _said(votes: np.ndarray) -> Optional[bool]:
    """What an episode's frames say of it: it won where one of them does."""
    most = votes.max(initial=-1)
    return None if most < 0 else bool(most)


# --- files ------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _reading(path: Path) -> Iterator[None]:
    """What a library raises of a file of the dataset that is missing or broken, as InvalidRequest that names it."""
    try:
        yield
    except (SequencesError, MemoryError):
        raise
    except Exception as exc:
        said = str(exc).partition("\n")[0]
        raise InvalidRequest(f"{path!s:.300} cannot be read, and the dataset may not be whole: {type(exc).__name__}: "
                             f"{said:.300}") from exc


def _inside(folder: Path, named: Any, of: dict) -> Path:
    """The file of a dataset that it calls `named`, each "{file_index:03d}" there filled from `of`. InvalidRequest for
    one outside `folder`: a dataset may be anybody's, downloaded, and names what of this machine is read."""
    name = re.sub(r"\{(\w+)(?::0(\d)d)?\}", lambda at: str(of.get(at[1], at[0])).zfill(int(at[2] or 0)), str(named))
    name = os.path.normpath(name)
    if os.path.isabs(name) or name.split(os.sep)[0] == os.pardir:
        raise InvalidRequest(f"{folder} names a file outside itself, {name:.300}, which is not read")
    return folder / name


def one_number(feature: Optional[Mapping]) -> bool:
    """Whether a column of a dataset says one number of each frame, or a bool, as whether a person drove it: it has the
    column, and that holds no pictures, no words and no more."""
    return feature is not None and feature["dtype"] not in (*_VISUAL, "string") and (
        math.prod(feature.get("shape") or [1]) == 1)


def _unread(feature: dict) -> Optional[str]:
    """Why an example leaves a column of the observations out, where it does."""
    if feature["dtype"] == "string":
        return "words, where a policy is handed its episode's task"
    if feature["dtype"] == "depth_video":       # as Flex-π's datasets have it: in a file beside the cameras' videos
        return "depth in a video of its own, which no policy is handed"
    # what some datasets say there of a camera is words
    said = [its for its in (feature.get("video_info"), feature.get("info")) if isinstance(its, dict)]
    if feature["dtype"] == "video" and any(its.get("is_depth_map") or its.get("video.is_depth_map")
                                           or str(its.get("video.pix_fmt")).startswith("gray1") for its in said):
        return "depth packed into the shades of a video, which are not its distances"
    return None


def _tasks(path: Path) -> dict:
    """{task_index: the task in words}, of a dataset's table of them. ValueError for one that does not say them."""
    if path.suffix == ".jsonl":
        return {int(line["task_index"]): line["task"] for line in _lines(path)}
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    names = table.column_names
    # LeRobot keeps the words as the index of a pandas table, which it named only later
    index = json.loads((table.schema.metadata or {}).get(b"pandas", b"{}")).get("index_columns", [])
    words = next((c for c in ("task", *index, "__index_level_0__") if isinstance(c, str) and c in names), "task")
    for column, what in ((words, "the words"), ("task_index", "the number")):
        if column not in names:
            raise ValueError(f"it has no column {column}, {what} of each task: it has {', '.join(names)}")
    return {n: text for n, text in zip(table["task_index"].to_pylist(), table[words].to_pylist()) if text is not None}


def _lines(path: Path) -> list:
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def _why(exc: Exception, path: Path) -> str:
    """Why a file cannot be read, in a few words."""
    if isinstance(exc, FileNotFoundError):
        return "the file is not there"
    with open(path, "rb") as f:
        if f.read(20).startswith(b"version https://git-"):
            return "it is a Git LFS pointer, not the file it stands for: run git lfs pull"
    said = f"it has no {exc}" if isinstance(exc, KeyError) else (str(exc).splitlines() or [""])[0].rstrip(".")
    return f"it cannot be read: {said}"
