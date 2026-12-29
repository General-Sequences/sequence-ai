# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A robot's steps written as a LeRobot v3.0 dataset, an episode at a time.

    from sequence_ai.engine.lerobot_writer import Writer

    with Writer("towels", fps=15) as out:
        for rgb, joints, action in steps:
            out.add({"top": rgb, "joints": joints, "prompt": "fold the towel"}, action)
        out.end_episode(success=True)              # or False; without it the episode is not labelled

In one sentence: add() takes what the robot saw at one step and the action it was given there, each picture into its
camera's video as it comes -> end_episode() closes the videos and moves the episode's files into the dataset -> the
folder is a whole dataset after every episode, for LeRobot to read and for `sequence train`, which hands a policy each
observation back as it was added.

A picture is an RGB array, HxWx3 uint8, encoded here with a keyframe every second frame, so that training reads any of
them at once; or a sequence_ai.Video frame as its robot encoded it, which goes into the video as it is. Every number
beside them is a column of its own, of a type that holds it to its last digit, and the numbers together are
observation.state, float32 as LeRobot's own policies take it, where the robot sends no state.

WHY files of its own for each episode, moved in when they are done: a machine that loses its power loses the episode it
was in and no other. A folder written here before is gone on with, after its last episode, by one writer at a time.

Needs pyarrow (pip install 'sequence-ai[data]') and, for pictures, PyAV, which sequence-ai installs on Python 3.10 on.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from functools import reduce
from itertools import zip_longest
from operator import getitem
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .._core import marked_observe
from ..errors import InvalidRequest, MissingPackage
from .lerobot_check import UNASKED, VECTOR_FIELDS, VECTOR_PLACE, _inside, _reading, with_numpy

__all__ = ["VERSION", "Writer", "instruction"]

VERSION = "v3.0"
_CHUNK = 1000                       # the files a folder of the dataset holds
_DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
_EPISODE = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_FLUSH = 32 * 2 ** 20               # an episode's numbers go to its file at this many bytes, as depth maps come to
_STAT_FRAMES, _STAT_LINES = 100, 16  # a picture's statistics are of 100 to 200 frames of an episode; a map's, of up to
#                                     16 lines of each of as many
_QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
_STATS = ("min", "max", "mean", "std", *_QUANTILES)
_LOCK = "lock"
_NAME = 250                         # bytes of a camera's column, which names files: a name of one has 255 at most
_EPISODE_KEYS = ("episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index", "success")
_CAPTURE_KEYS = ("observed_fps", "sent_as", "empty_task")
_FRAME = {"timestamp": "float32", "frame_index": "int64", "episode_index": "int64", "index": "int64",
          "task_index": "int64", "next.done": "bool", "observed_at": "float32"}
# the keys an instruction is under, by the last part of a key; and the words another key holds one under
_TASK_KEYS = ("instruction", "task", "prompt", "language_instruction")
_TASK_WORDS = ("instruction", "task", "prompt")


class Writer:
    """A LeRobot dataset being written: add() a step at a time, end_episode() after an episode's last. `episodes` and
    `frames` are what the dataset holds, and `about` what its meta/capture.json says of all of it beside how its numbers
    were sent, there before each episode is: what is known from the first step on may be put in it."""

    def __init__(self, folder: str | os.PathLike, *, fps: float, like: Any = None,
                 about: Optional[Mapping] = None, robot_io: Optional[Mapping] = None) -> None:
        """The dataset in `folder`, of `fps` steps a second. `like`: an observation with every item any step has
        (default: the first one added). `about`: what is said of the whole of it, {"arm": "so101"}; of a folder gone on
        with, what it says already. `robot_io`: how the recordings its policy learned from name the robot, its joints
        and its columns (base/contract/robot_io.py): said the same here, so that both can be learned from together.
        InvalidRequest for a folder that holds another dataset."""
        self._pa, self._pq = _parquet()
        if not float(fps) > 0:
            raise InvalidRequest(f"fps={fps}: a dataset's frame rate is more than 0")
        self.folder, self.fps = Path(folder), int(fps) if float(fps).is_integer() else float(fps)
        self.episodes = self.frames = 0
        self.about: dict = json.loads(json.dumps(dict(about or {})))         # as a file says it, or refused here
        for name in self.about.keys() & set(_CAPTURE_KEYS):
            raise InvalidRequest(f"about={about!r}: {name} is the dataset's own: say it under another name")
        self._names = _Names(robot_io)
        self._layout = _layout(like, self.fps, self._names) if like is not None else None
        self._features: dict = {}
        self._schema: Any = None
        self._episode_schema: Any = None
        self._tasks: dict = {}
        self._paces: list = []
        self._stats: dict = {}
        self._episode: Optional[_Episode] = None
        self._hint: Optional[str] = None            # what to do about a first step unlike what the folder holds
        self._made = not self.folder.exists()
        self._parts = self.folder / ".writing"
        self._lock = _claimed(self._parts)
        try:
            with _reading(self.folder):
                self._resume()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def add(self, observation: Mapping, action: Optional[Sequence] = None, *, at: Optional[float] = None,
            task: Optional[str] = None, **columns: Any) -> None:
        """One step: what the robot observed and the action it was given there, a row of numbers. `at`: when, in
        seconds (default: now); `task`: its instruction (default: the one the observation holds, else the step's before
        it). Each of `columns` is a bool or a number of the step's own: add(..., intervention=True).

        InvalidRequest for a step unlike the ones before it, of which nothing is kept."""
        at = time.monotonic() if at is None else float(at)
        try:
            layout = self._layout or _layout(observation, self.fps, self._names)
            row = layout.row(observation)
            if action is not None and np.size(action):
                row["action"] = np.asarray(action, dtype=np.float32).reshape(-1)
            row.update({name: np.asarray(value) for name, value in columns.items()})
            self._fits(layout, row, columns)
            episode = self._episode or self._begin(at)
            for column, camera in episode.cameras.items():
                camera.check(row[column])
        except InvalidRequest as unlike:
            raise (InvalidRequest(unlike.message, hint=self._hint) if self._hint else unlike) from None
        self._episode, self._hint = episode, None
        if self._layout.widen(row):
            self._widen(episode)
        for column, camera in episode.cameras.items():
            camera.add(row.pop(column))
        asked = layout.instruction(observation)
        episode.task = (task if (task or "").strip() else asked) or episode.task or UNASKED
        row.update({"timestamp": episode.frames / self.fps, "frame_index": episode.frames, "next.done": False,
                    "episode_index": self.episodes, "index": self.frames + episode.frames,
                    "task_index": self._tasks.setdefault(episode.task, len(self._tasks)),
                    "observed_at": at - episode.began})
        if episode.pending > _FLUSH:
            self._flush(episode)
        episode.keep(row, at)

    def end_episode(self, success: Optional[bool] = None, **columns: Any) -> int:
        """The steps added since the last episode ended are one, and in the dataset when this returns: its number.
        `success`: whether the robot did what it was asked to; None leaves the episode unlabelled. Each of `columns` is
        kept in the dataset's list of episodes: end_episode(True, policy="towels"), the same ones for each."""
        if self._episode is None:
            raise InvalidRequest("an episode of no step: add() its steps, then end it")
        if not (success is None or isinstance(success, (bool, np.bool_))):
            raise InvalidRequest(f"success={success!r}: an episode's label is True, False, or None for none")
        self._sayable(columns)
        episode, self._episode = self._episode, None
        chunk, file = self.episodes // _CHUNK, self.episodes % _CHUNK
        place = {"chunk_index": chunk, "file_index": file}
        episodes, frames = self.episodes + 1, self.frames + episode.frames
        row = {"episode_index": self.episodes, "tasks": sorted(episode.tasks, key=self._tasks.get),
               "length": episode.frames, "data/chunk_index": chunk, "data/file_index": file,
               "dataset_from_index": self.frames, "dataset_to_index": frames}
        stats, videos = {}, []
        for column, camera in episode.cameras.items():
            camera.close()
            stats[column] = camera.stats()
            videos.append((camera.path, _VIDEO.format(video_key=column, **place)))
            row.update({f"videos/{column}/{k}": v for k, v in (*place.items(), ("from_timestamp", 0.0),
                                                               ("to_timestamp", episode.frames / self.fps))})
        episode.end()
        self._flush(episode)
        episode.sheet.close()
        stats.update(episode.stats(self._features))
        row.update({f"stats/{name}/{stat}": np.asarray(value).tolist()
                    for name, held in stats.items() for stat, value in held.items()})
        row.update({"meta/episodes/chunk_index": chunk, "meta/episodes/file_index": file,
                    "success": None if success is None else bool(success), **columns})
        whole = _together(self._stats, stats)
        if episode.last > episode.began:
            self._paces.append((episode.frames - 1) / (episode.last - episode.began))
        pace = {"observed_fps": round(sum(self._paces) / len(self._paces), 1)} if self._paces else {}
        # its row of meta/episodes is what puts it in the dataset: after all it names, before what sums the dataset up
        empty = {"empty_task": list(self._layout.empty)} if self._layout.empty else {}
        self._keep([(self._json("capture.json", {**self.about, **pace, "sent_as": self._layout.sent_as, **empty}),
                     "meta/capture.json"),
                    (task_table(self._pa, self._pq, self._tasks, self._parts / "tasks.parquet"), "meta/tasks.parquet"),
                    *videos,
                    (self._parts / "data.parquet", _DATA.format(**place))],
                   [(self._episode_row(row), _EPISODE.format(**place))],
                   [(self._json("stats.json", {name: {stat: np.asarray(v).tolist() for stat, v in held.items()}
                                               for name, held in whole.items()}), "meta/stats.json"),
                    (self._json("info.json", info_of(self._features, self.fps, episodes, frames, len(self._tasks),
                                                     self._names.robot)), "meta/info.json")])
        self.episodes, self.frames, self._stats = episodes, frames, whole
        return episodes - 1

    @property
    def asked_at(self) -> tuple:
        """The keys its robot's instruction is under; () while none was sent."""
        return self._layout.asked_at if self._layout else ()

    def takes(self, name: str) -> bool:
        """Whether an episode may say `name` as one that says None of it begins its column (_said_as): the dataset holds
        no episode yet, or its list of them has that column."""
        held = self._episode_schema
        return held is None or name in held.names and held.field(name).type == _said_as(self._pa, name, None)

    def close(self) -> None:
        """Nothing more is added. Steps added since the last episode ended are of none, and are not kept."""
        episode, self._episode = self._episode, None
        try:
            if episode is not None:
                for camera in episode.cameras.values():
                    camera.close()
                if episode.sheet is not None:
                    episode.sheet.close()
        finally:                                    # as where the disk is full, of what is let go here
            self._lock.close()
            shutil.rmtree(self._parts, ignore_errors=True)
            if self._made:                          # and holds nothing still
                with contextlib.suppress(OSError):
                    self.folder.rmdir()

    # --- a step ------------------------------------------------------------------------------------------------------
    def _fits(self, layout: _Layout, row: dict, columns: dict) -> None:
        """InvalidRequest for a step unlike those before it; the first one says what the dataset holds."""
        now = {name: _own_column(name, value) for name, value in columns.items()}
        if "action" in row:
            now = {"action": self._names.action(len(row["action"])), **now}
        if not self._features:
            self._features = {**layout.features, **now,
                              **{name: {"dtype": dtype, "shape": [1], "names": None} for name, dtype in _FRAME.items()}}
            self._layout, self._schema = layout, _data_schema(self._pa, self._features)
        held = {name: f for name, f in self._features.items() if name not in layout.features and name not in _FRAME}
        for name in {**held, **now}:
            was, is_now = ((f["dtype"], tuple(f["shape"])) if f else None for f in (held.get(name), now.get(name)))
            if was != is_now:
                raise InvalidRequest(f"{name} is {_told(is_now)} at this step and {_told(was)} at those before it: "
                                     "every step of a dataset holds the same")

    def _begin(self, at: float) -> _Episode:
        for left in self._parts.iterdir():                                  # of an episode that was not ended
            if left.name != _LOCK:
                left.unlink()
        rate = Fraction(self.fps).limit_denominator(100_000)
        cameras = {name: _Camera(self._parts / f"{name}.mp4", rate) for name, f in self._features.items()
                   if f["dtype"] == "video"}
        return _Episode(self._schema.names, cameras, at)

    def _flush(self, episode: _Episode) -> None:
        """The rows held in memory, into the episode's file."""
        self._write(episode, episode.rows)
        episode.clear()

    def _write(self, episode: _Episode, rows: dict) -> None:
        table = self._pa.Table.from_arrays([_column(self._pa, rows[name], self._features[name])
                                            for name in self._schema.names], schema=self._schema)
        if episode.sheet is None:
            episode.sheet = self._pq.ParquetWriter(str(self._parts / "data.parquet"), self._schema)
        episode.sheet.write_table(table)

    def _widen(self, episode: _Episode) -> None:
        """A column is of a wider type from here on, and in all of the episode's file, whose rows are of one type: what
        is in it is written again. The files of the episodes before are left as they are."""
        self._schema = _data_schema(self._pa, self._features)
        if episode.sheet is None:
            return
        episode.sheet.close()
        episode.sheet, narrow = None, self._parts / "narrow.parquet"
        os.replace(self._parts / "data.parquet", narrow)
        with self._pq.ParquetFile(narrow) as held:
            for group in range(held.num_row_groups):
                self._write(episode, held.read_row_group(group).to_pydict())
        narrow.unlink()

    # --- an episode --------------------------------------------------------------------------------------------------
    def _sayable(self, columns: dict) -> None:
        """InvalidRequest for what is said of an episode and cannot be kept, before any of the episode is touched."""
        before = self._episode_schema
        for name, value in columns.items():
            kind = _said_as(self._pa, name, value)
            if name in _EPISODE_KEYS or "/" in name:
                raise InvalidRequest(f"{name}={value!r}: {name} is the dataset's own: say it under another name")
            if before is not None and (name not in before.names
                                       or value is not None and before.field(name).type != kind):
                raise InvalidRequest(f"{name}={value!r} is said of this episode and not of those before it: say the "
                                     "same of each, in the same type")

    def _episode_row(self, row: dict) -> Path:
        """The episode's row of meta/episodes, in the columns of those before it: LeRobot reads their files as one."""
        pa = self._pa
        if self._episode_schema is None:
            kinds = {**{f"stats/{name}/{stat}": _nested(pa, pa.float64(), 3 if f["dtype"] == "video" else 1)
                        for name, f in self._features.items() for stat in _STATS},
                     **{f"stats/{name}/count": pa.list_(pa.int64()) for name in self._features},
                     "tasks": pa.list_(pa.string()), "success": pa.bool_()}
            wanted = [*row, *(name for name in kinds if name not in row)]
            self._episode_schema = pa.schema([pa.field(n, kinds.get(n) or _said_as(pa, n, row[n])) for n in wanted])
        table = pa.Table.from_pylist([row], schema=self._episode_schema)
        path = self._parts / "episode.parquet"
        self._pq.write_table(table, path)
        return path

    def _json(self, name: str, held: dict) -> Path:
        path = self._parts / name
        path.write_text(json.dumps(held, indent=2))
        return path

    def _keep(self, *files: list) -> None:
        """An episode's files moved into the dataset, each list of them on the disk before the next one is moved."""
        for part, _ in [each for group in files for each in group]:
            _to_disk(part)
        for group in files:
            folders = {self.folder, self.folder.parent}
            for part, name in group:
                path = self.folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(part, path)
                folders.update(p for p in path.parents if self.folder in p.parents)
            for folder in folders:
                _to_disk(folder)

    # --- a folder written before -------------------------------------------------------------------------------------
    def _resume(self) -> None:
        meta = self.folder / "meta"
        if not (meta / "info.json").is_file():
            # a first episode that was moved in by halves leaves the first file of each, which the next one writes over
            if any((path.parent.name, path.stem) != ("chunk-000", "file-000")
                   for part in ("data", "meta/episodes", "videos/*") for path in self.folder.glob(f"{part}/chunk-*/*")):
                raise InvalidRequest(f"{self.folder} holds part of a dataset: delete it, or name another folder")
            return
        info = json.loads((meta / "info.json").read_text())
        files = sorted((meta / "episodes").glob("*/*.parquet"))
        capture = json.loads((meta / "capture.json").read_text()) if (meta / "capture.json").is_file() else {}
        sent_as = capture.get("sent_as")
        if info.get("codebase_version") != VERSION or not files or sent_as is None or any(
                "shape" not in held for column, held in sent_as.items() if column != "task"):
            raise InvalidRequest(f"{self.folder} holds a dataset that was not written here: name another folder")
        if float(info["fps"]) != float(self.fps):
            raise InvalidRequest(f"{self.folder} holds {info['fps']:g} steps a second and these are {self.fps:g}: name "
                                 "another folder")
        self._names.go_on(info, self.folder)
        said = {name: held for name, held in capture.items() if name not in _CAPTURE_KEYS}
        for name, held in self.about.items():
            if said.get(name) != held:
                raise InvalidRequest(f"{self.folder} holds a dataset of {name}={said.get(name)!r} and these steps are "
                                     f"of {name}={held!r}: name another folder")
        self.about = {**said, **self.about}
        last = self._pq.read_table(files[-1])
        self._episode_schema, row = last.schema, last.to_pylist()[-1]
        self.episodes, self.frames = row["episode_index"] + 1, row["dataset_to_index"]
        tasks = self._pq.read_table(meta / "tasks.parquet").to_pydict()
        self._tasks = dict(zip(tasks["task"], tasks["task_index"]))
        if capture.get("observed_fps"):
            self._paces = [capture["observed_fps"]] * self.episodes
        self._features, self._schema = info["features"], _data_schema(self._pa, info["features"])
        self._layout = _Layout({k: f for k, f in info["features"].items() if k.startswith("observation.")}, sent_as,
                               capture.get("empty_task", ()))
        self._hint = f"{self.folder} holds a dataset already: name another folder"
        stats = json.loads((meta / "stats.json").read_text())
        self._stats = {name: {stat: np.asarray(v) for stat, v in held.items()} for name, held in stats.items()}
        # what a machine that lost its power as an episode was moved in left undone, or left behind
        if int(self._stats["index"]["count"][0]) < self.frames:
            self._stats = _together(self._stats, _stats_of(row))
        place = {"chunk_index": self.episodes // _CHUNK, "file_index": self.episodes % _CHUNK}
        for path in [_inside(self.folder, _DATA, place),
                     *(_inside(self.folder, _VIDEO, {**place, "video_key": c}) for c in info["features"])]:
            path.unlink(missing_ok=True)


class _Episode:
    """The episode being written: its cameras' videos, and its other columns until they go to its file."""

    def __init__(self, names: Sequence, cameras: dict, began: float) -> None:
        self.cameras, self.began, self.last, self.frames = cameras, began, began, 0
        self.rows: dict = {name: [] for name in names}
        self.pending, self.sheet = 0, None
        self.task, self.tasks = "", set()
        self._numbers: dict = {name: [] for name in names}          # what the statistics are taken of
        self._spread: dict = {}

    def keep(self, row: dict, at: float) -> None:
        for name, rows in self.rows.items():
            value = row.get(name)
            rows.append(value)
            if value is None:
                continue
            self.pending += getattr(value, "nbytes", 8)
            if np.ndim(value) < 2:
                self._numbers[name].append(value)
                continue
            spread = self._spread.setdefault(name, _Spread())
            if spread.wants(self.frames):
                lines = value.reshape(-1, value.shape[-1])
                spread.add(self.frames, lines[::-(-len(lines) // _STAT_LINES)].copy())
        self.tasks.add(self.task)
        self.last, self.frames = at, self.frames + 1

    def end(self) -> None:
        """The step kept last is the episode's last: in its file, and in its statistics."""
        for held in (self.rows, self._numbers):
            held["next.done"][-1] = True

    def clear(self) -> None:
        self.rows, self.pending = {name: [] for name in self.rows}, 0

    def stats(self, features: dict) -> dict:
        """The statistics of each column but the cameras', of its finite frames; none for one that has none. An array's
        are of each place along its last side."""
        out = {}
        for name in self.rows:
            held = self._spread[name].kept() if name in self._spread else self._numbers[name]
            if not held:
                continue
            values = np.stack([np.asarray(v, dtype=np.float64) for v in held]).reshape(len(held), -1)
            frames = np.isfinite(values).all(axis=1)
            if frames.any():
                values = values[frames].reshape(-1, features[name]["shape"][-1])
                out[name] = {"min": values.min(0), "max": values.max(0), "mean": values.mean(0), "std": values.std(0),
                             **{q: np.quantile(values, at, axis=0) for q, at in _QUANTILES.items()},
                             "count": np.array([int(frames.sum())])}
        return out


# --- what an observation holds ----------------------------------------------------------------------------------------
class _Names:
    """What a policy's own recordings call its robot, its joints and its columns: `robot_io`, or nothing."""

    def __init__(self, robot_io: Optional[Mapping]) -> None:
        said = robot_io or {}
        self.robot: Optional[str] = said.get("robot_type")
        self._state, self._action = said.get("state") or {}, said.get("action") or {}
        lanes = [self._state, *(said.get("cameras") or ())]
        self._columns = {lane["key"]: lane["feature"] for lane in lanes if lane.get("key") and lane.get("feature")}

    def column(self, keys: tuple, kind: tuple) -> Optional[str]:
        """The column of the item under `keys`, where the policy's own recordings had one of its kind."""
        name = self._columns.get(keys[0]) if len(keys) == 1 else None
        if name == self._state.get("feature"):
            return name if kind == ("number", (len(self._state.get("names") or ()),)) else None
        return name if kind[0] == "video" else None

    def state(self, column: str) -> dict:
        return _axes(self._state) if column == self._state.get("feature") else {"names": None}

    def action(self, size: int) -> dict:
        its = _axes(self._action) if size == len(self._action.get("names") or ()) else {"names": None}
        return {"dtype": "float32", "shape": [size], **its}

    def go_on(self, info: dict, folder: Path) -> None:
        """With a folder begun before: what it says stays, and what it does not say yet is said from here on, where its
        axes are these: called the same, in the same units, or not said to be any, as before 0.84. InvalidRequest where
        its numbers of one are counted from another place: the same pose would be two numbers in it."""
        held = info.get("robot_type")
        held = None if held in (None, "unknown") else held
        if held and self.robot and held != self.robot:
            raise InvalidRequest(f"{folder} holds recordings of a robot named {held} and these are of {self.robot}: "
                                 "name another folder")
        self.robot = held or self.robot
        for column, feature in info["features"].items():
            size = feature["shape"][0] if len(feature["shape"]) == 1 else 0
            its = self.action(size) if column == "action" else self.state(column) if (
                size == len(self._state.get("names") or ())) else {}
            called = (self._action if column == "action" else self._state).get("names") or ()  # axis_1 too, as by 0.84
            names, units = feature.get("names"), feature.get("units")
            if its and ((names, units) == (None, None) or names in (None, called) and units == its.get("units")):
                # where the robot was, and not what it was told, which a policy may say past the turn
                went = None if column == "action" else json.loads((folder / "meta/stats.json").read_text()).get(column)
                if joint := _counted_elsewhere(feature.get("wraps"), its.get("wraps"), called, went or {}):
                    raise InvalidRequest(f"{folder} counts {joint} from another place than this policy does, and the "
                                         "same number is not the same pose: name another folder")
                feature.update({key: said for key, said in its.items() if feature.get(key) is None})


def _counted_elsewhere(held: Optional[list], its: Optional[list], names: Sequence, went: Mapping) -> Optional[str]:
    """The first joint that a folder counts from another place than a policy does (`wraps`), None for none. Where the
    folder says nothing of it, `held`, how far its joints `went` does: all of it is in the turn the policy counts in."""
    if held is not None:
        return next((name for name, here, there in zip_longest(names, held, its or ()) if here != there), None)
    for name, turn, low, high in zip(names, its or (), went.get("min", ()), went.get("max", ())):
        slack = turn and turn["turn"] / 100                             # what a joint at rest may tremble
        if turn and not turn["from"] - slack <= low <= high <= turn["from"] + turn["turn"] + slack:
            return name
    return None


def _axes(lane: Mapping) -> dict:
    """What the recordings a policy learned from say of each axis, all of it: two datasets are learned from together
    where both say the same. Units tell degrees from -100 to 100, and `wraps` a joint that starts over after a turn:
    of one said by the policy's alone, the platform takes the same pose for another, and training on these alone sends
    the arm once around."""
    said = {key: lane[key] for key in VECTOR_FIELDS["action"] if key not in VECTOR_PLACE and lane.get(key) is not None}
    return {**said, "names": None if lane.get("names_source") == "numbered" else list(lane["names"])}


class _Layout:
    """The column of each item of an observation, by the item's keys in it."""

    def __init__(self, features: dict, sent_as: dict, empty: Sequence = ()) -> None:
        """As a dataset's info.json and capture.json say it. `empty`: where a robot that was asked nothing yet sends an
        instruction with no word in it."""
        self.features, self.sent_as = features, sent_as
        sent = {column: held for column, held in sent_as.items() if column != "task"}
        self._columns = {tuple(held["key"]): column for column, held in sent.items()}
        self._kinds = {tuple(held["key"]): (dtype if dtype in ("video", "bool") else "number",
                                            tuple(held["shape"]) or (1,))
                       for column, held in sent.items() for dtype in (features[column]["dtype"],)}
        self._state = [] if "observation.state" in sent else _state(self._columns, self._kinds)
        self.asked_at, self.empty = tuple(sent_as.get("task", {}).get("key", ())), tuple(empty)

    def row(self, observation: Any) -> dict:
        """{column: its value} of one observation. InvalidRequest, naming it, for an item that is not as it was."""
        out: dict = {}
        for keys, value in _items(observation):
            if keys not in self._kinds:
                raise InvalidRequest(f"{_dotted(keys)} is in this observation and not in those before it: every step "
                                     "of a dataset holds the same")
            kind = _kind(value)
            if kind[0] == "bool" and self._kinds[keys] == ("number", (1,)):
                kind, value = self._kinds[keys], value.astype(np.uint8)                 # 0 or 1
            if kind != self._kinds[keys]:
                raise InvalidRequest(f"{_dotted(keys)} is {_told(kind)} at this step and {_told(self._kinds[keys])} at "
                                     "those before it: a dataset holds it at one size")
            # a copy: a robot may write its next numbers where these are
            out[self._columns[keys]] = value if kind[0] == "video" else value.reshape(kind[1]).copy()
        for keys, (dtype, _) in self._kinds.items():
            if dtype == "video" and self._columns[keys] not in out:
                raise InvalidRequest(f"{_dotted(keys)} is not in this observation: a LeRobot dataset holds a picture "
                                     "of every camera at every step")
        if self._state:
            parts = [out.get(self._columns[keys]) for keys in self._state]
            if all(p is not None for p in parts):
                out["observation.state"] = np.concatenate(parts).astype(np.float32)
        return out

    def widen(self, row: dict) -> bool:
        """The types of the columns, and those the robot's items are handed back in, made to hold the numbers of `row`
        too: 0 at one step, 0.5 at the next. Whether a column's is another now."""
        wider = False
        for column, sent in self.sent_as.items():
            feature, value = self.features.get(column), row.get(column)
            if feature is None or value is None or feature["dtype"] in ("video", "bool"):
                continue
            sent["dtype"] = np.promote_types(sent["dtype"], value.dtype).str
            dtype = _held(np.promote_types(feature["dtype"], value.dtype))
            wider, feature["dtype"] = wider or dtype != feature["dtype"], dtype
        return wider

    def instruction(self, observation: Any) -> str:
        """The instruction `observation` holds where the robot's observations hold it; empty for none. That is where the
        first one with words is, whenever it comes: a robot may be asked long after it began. One under a key named so
        takes the place of one that was not: a prompt that was empty till then, beside a task_id."""
        if not _named(self.asked_at):
            keys, text = instruction(observation)
            if text and (not self.asked_at or _named(keys)):
                self.asked_at, self.empty = keys, ()
                self.sent_as["task"] = {"key": list(keys)}
            elif keys and not self.asked_at:
                self.empty = keys
        if not self.asked_at:
            return ""
        value = observation
        for key in self.asked_at:
            value = value.get(key) if isinstance(value, Mapping) else None
        return value.strip() if isinstance(value, str) else ""


def _layout(example: Any, fps: float, called: _Names) -> _Layout:
    """The columns of a dataset of observations like `example`, `called` as its policy's own recordings call them."""
    items = list(_items(example))
    kinds = {keys: _kind(value) for keys, value in items}
    own = {keys: name for keys, kind in kinds.items() if (name := called.column(keys, kind))}
    columns = {keys: _cut(name) if kinds[keys][0] == "video" else name
               for keys, name in _column_names(kinds, own).items()}
    features, sent_as = {}, {}
    if "observation.state" not in columns.values():
        names = []
        for keys in _state(columns, kinds):
            name, size = columns[keys][len("observation."):], kinds[keys][1][0]
            names += [name] if size == 1 else [f"{name}.{i}" for i in range(size)]
        if names:
            features["observation.state"] = {"dtype": "float32", "shape": [len(names)], "names": names}
    for keys, value in items:
        column, (dtype, shape) = columns[keys], kinds[keys]
        features[column] = {"dtype": _held(value.dtype) if dtype == "number" else dtype, "shape": list(shape),
                            **called.state(column)}
        # what the column has lost of it: a number alone is a list of one there, and a picture's sides are even
        sent_as[column] = {"key": list(keys), "dtype": "|u1" if dtype == "video" else value.dtype.str,
                           "shape": list(shape if dtype == "video" else value.shape)}
        if isinstance(reduce(getitem, keys, example), (list, tuple, int, float)):
            sent_as[column]["plain"] = True
        if dtype == "video":
            h, w = shape[0] + shape[0] % 2, shape[1] + shape[1] % 2         # H.264's sides are even
            features[column].update(shape=[h, w, 3], names=["height", "width", "channels"], info={
                "video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                "video.fps": fps, "video.channels": 3, "has_audio": False, "is_depth_map": False})
    layout = _Layout(features, sent_as)
    layout.instruction(example)
    return layout


def _state(columns: dict, kinds: dict) -> list:
    """The keys of the numbers observation.state is made of, in its order: every one that is a row of them."""
    return sorted((k for k, (kind, shape) in kinds.items() if kind == "number" and len(shape) == 1), key=columns.get)


def _items(value: Any, keys: tuple = ()) -> Iterator[tuple]:
    """(its keys, the item) for each item of an observation that is a column: a video frame as its robot encoded it, any
    other picture, number or array of numbers as an array. Text is none."""
    if isinstance(value, Mapping):
        if value.get("__seq__") in ("video", "depth", "tactile"):
            if value.get("codec") == "h264":
                yield keys, value
            else:
                yield from _items(_decoded(value), keys)
            return
        for k, v in value.items():
            yield from _items(v, (*keys, k))
    elif isinstance(value, np.ndarray):
        if value.size and value.dtype.kind in "uifb":
            yield keys, value
    elif isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value):
            yield keys, np.asarray(value)
        else:
            for i, v in enumerate(value):
                yield from _items(v, (*keys, i))
    elif isinstance(value, (int, float, np.number, np.bool_)):
        yield keys, np.asarray(value)


def _kind(value: Any) -> tuple:
    """("video", "bool" or "number", the shape) of an item of an observation, as its column has it."""
    if isinstance(value, Mapping):
        return "video", (int(value["h"]), int(value["w"]), 3)
    if value.dtype == np.uint8 and value.ndim == 3 and value.shape[2] == 3 and min(value.shape[:2]) > 1:
        return "video", value.shape
    return "bool" if value.dtype.kind == "b" and not value.ndim else "number", value.shape or (1,)


def _held(kind: np.dtype) -> str:
    """The type of a column that holds a number of `kind` to its last digit: float32, as LeRobot's numbers are, where
    that does."""
    if kind.kind in "iu" and kind.itemsize > 2:                     # a float32 holds whole numbers up to 2**24
        return "uint64" if kind == np.uint64 else "int64"
    return "float64" if kind.itemsize > 4 else "float32"


def _column_names(kinds: dict, own: Mapping = {}) -> dict:                                 # noqa: B006 - read alone
    """{an item's keys: its column}, as LeRobot names them: observation.images.<its key> for a camera, observation.<its
    key> for any other, nested keys joined by dots. Two that would come out the same keep their keys whole. `own`: those
    that have a column already."""
    out: dict = dict(own)
    for keys, (dtype, _) in kinds.items():
        if keys in own:
            continue
        whole = [p for p in re.split(r"[./\\]", _dotted(keys)) if p] or [_dotted(keys)]
        head, short = "observation.", whole[1:] if len(whole) > 1 and whole[0].lower() == "observation" else whole
        if dtype == "video":
            head, short = "observation.images.", short[1:] if len(short) > 1 and short[0] == "images" else short
        named = [head + ".".join(short), head + ".".join(whole)]
        named += [f"{named[1]}_{n}" for n in range(2, len(kinds) + 2)]
        out[keys] = next(name for name in named if name not in out.values())
    return out


def _cut(name: str) -> str:
    """A camera's column as its videos' folder can be named: one too long is cut short, and told by its digest."""
    whole = name.encode()
    if len(whole) <= _NAME:
        return name
    return whole[:_NAME - 9].decode(errors="ignore") + "-" + hashlib.sha256(whole).hexdigest()[:8]


def _named(keys: tuple) -> bool:
    """Whether what is under `keys` is named an instruction, and not by a word of one alone: a task, and no task_id."""
    return bool(keys) and re.split(r"[./]", str(keys[-1]))[-1].lower() in _TASK_KEYS


def instruction(observation: Any) -> tuple:
    """(its keys, the text) of an observation's instruction, at any depth: under a key named instruction, task, prompt
    or language_instruction, else under one that holds one of those words. Where each of those is empty, the first of
    them, and ""; (None, None) where there is none."""
    found: list = []

    def look(value: Any, at: tuple) -> None:
        for key, v in value.items():
            keys, last = (*at, key), re.split(r"[./]", str(key))[-1].lower()
            if isinstance(v, Mapping):
                look(v, keys)
            elif isinstance(v, str) and (_named(keys) or any(word in last for word in _TASK_WORDS)):
                found.append((not v.strip(), not _named(keys), keys, v.strip()))

    if isinstance(observation, Mapping):
        look(observation, ())
    return min(found, key=lambda one: one[:2], default=(True, True, None, None))[2:]


def _dotted(keys: tuple) -> str:
    return ".".join(str(k) for k in keys) or "value"            # an observation that is one array, under no key


def _told(kind: Optional[tuple]) -> str:
    """A column's (dtype, shape) in words."""
    if kind is None:
        return "not there"
    dtype, shape = kind
    size = "x".join(str(n) for n in (shape[:2] if dtype == "video" else shape))
    return {"video": f"a {size} picture", "int64": "a whole number", "bool": "a bool"}.get(
        dtype, f"{size} number{'s' * (size != '1')}")


def _own_column(name: str, value: Any) -> dict:
    value = np.asarray(value)
    dtype = {"b": "bool", "i": "int64", "u": "int64", "f": "float64"}.get(value.dtype.kind)
    if dtype is None or value.ndim or name in _FRAME or name.startswith("observation") or "/" in name:
        raise InvalidRequest(f"{name}={value!r}: a column of a step's own is a bool or a number, under a name the "
                             "dataset does not use already")
    return {"dtype": dtype, "shape": [1], "names": None}


# --- a camera's video -------------------------------------------------------------------------------------------------
class _Camera:
    """One camera's video of an episode, an H.264 frame a step: the robot's own as it was sent, or one encoded here."""

    def __init__(self, path: Path, rate: Fraction) -> None:
        self.path, self._rate, self._frames = path, rate, 0
        self._sink = self._stream = self._encoder = self._decoder = None
        self._next: Optional[int] = None            # the number of the robot's frame that decodes from the last here
        self._spread = _Spread()

    def check(self, picture: Any) -> None:
        """InvalidRequest for a robot's frame that nothing here decodes."""
        if isinstance(picture, Mapping) and not picture["kf"] and int(picture["n"]) != self._next:
            raise InvalidRequest(f"frame {picture['n']} of a robot's video is decoded from the one before it, which "
                                 "this episode does not hold: begin at a keyframe")

    def add(self, picture: Any) -> None:
        marked, wanted = _codec(), self._spread.wants(self._frames)
        if isinstance(picture, Mapping):
            frame, self._next = picture, int(picture["n"]) + 1
            # a keyframe is decoded alone: a robot's video has one a second
            if wanted and frame["kf"]:
                self._decoder = self._decoder or marked.Streams()
                self._spread.add(self._frames, _histogram(marked.decode({"": frame}, self._decoder)[""]))
        else:
            if self._encoder is None:
                # the robot's own encoder, which writes a keyframe a second: at two frames a second, every other one
                self._encoder = marked.encoder("video", clock=lambda: self._frames / 2)
            if self._next is not None:
                self._encoder.force_keyframe()
                self._next = None
            frame = self._encoder.encode(picture)
            if wanted:
                self._spread.add(self._frames, _histogram(picture))
        self._mux(bytes(frame["data"]), bool(frame["kf"]))
        self._frames += 1

    def _mux(self, unit: bytes, key: bool) -> None:
        import av

        if self._sink is None:
            self._sink = av.open(str(self.path), "w", format="mp4", options={"movflags": "faststart"})
            with av.open(io.BytesIO(unit), format="h264") as first:
                own = first.streams.video[0]
                self._stream = self._sink.add_stream_from_template(own)
                # PyAV does this itself from 15 on: 14 has the file's header say an encoder's parameters, not its own
                self._stream.codec_context.flags = own.codec_context.flags
            self._stream.time_base = 1 / self._rate
        packet = av.Packet(unit)
        packet.stream, packet.time_base, packet.duration = self._stream, 1 / self._rate, 1
        packet.pts = packet.dts = self._frames
        packet.is_keyframe = key
        self._sink.mux(packet)

    def close(self) -> None:
        if self._sink is not None:
            self._sink.close()
        self._encoder = self._decoder = None        # its threads end now: it holds this too, by its clock

    def stats(self) -> dict:
        """The statistics of each colour over the frames kept for it, 0 to 1."""
        kept = self._spread.kept()
        counts = np.sum(kept, axis=0)                                       # (3, 256): how often each shade was seen
        shades, total = np.arange(256) / 255, counts.sum(axis=1)
        mean = counts @ shades / total
        below = counts.cumsum(axis=1)
        out = {"min": shades[(counts > 0).argmax(axis=1)], "max": shades[255 - (counts[:, ::-1] > 0).argmax(axis=1)],
               "mean": mean, "std": np.sqrt(np.maximum(counts @ shades ** 2 / total - mean ** 2, 0)),
               **{q: shades[(below >= at * total[:, None]).argmax(axis=1)] for q, at in _QUANTILES.items()}}
        return {**{k: v.reshape(3, 1, 1) for k, v in out.items()}, "count": np.array([len(kept)])}


class _Spread:
    """Something of some of an episode's frames, spread evenly over it however long it becomes: every one of its first
    ones, then every other, and so on, _STAT_FRAMES to twice as many."""

    def __init__(self) -> None:
        self._kept: list = []
        self._every, self._next = 1, 0

    def wants(self, i: int) -> bool:
        return i >= self._next

    def add(self, i: int, held: Any) -> None:
        self._kept.append((i, held))
        if len(self._kept) >= 2 * _STAT_FRAMES:
            self._kept = self._kept[::2]
            self._every = self._kept[1][0] - self._kept[0][0]
        self._next = i + self._every

    def kept(self) -> list:
        return [held for _, held in self._kept]


def _histogram(picture: np.ndarray) -> np.ndarray:
    """How many pixels of each shade each colour has, (3, 256), of a picture read at some 150 to its longer side."""
    side = max(picture.shape[:2])
    step = side // 150 if side >= 300 else 1
    return np.stack([np.bincount(picture[::step, ::step, c].ravel(), minlength=256) for c in range(3)])


# --- files ------------------------------------------------------------------------------------------------------------
def _parquet() -> tuple:
    with_numpy()
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise MissingPackage("a LeRobot dataset is parquet files, which pyarrow writes",
                             hint="pip install 'sequence-ai[data]'") from None
    return pa, pq


def _codec() -> Any:
    try:
        import av  # noqa: F401
    except ImportError:
        raise MissingPackage("a dataset's cameras are H.264 video, and av is not installed",
                             hint="pip install -U sequence-ai, on Python 3.10 or later") from None
    return marked_observe._codec()


def _decoded(item: Mapping) -> Any:
    """A robot's Depth or Tactile item, as the array it was."""
    marked = marked_observe._codec()
    try:
        return marked.decode_one(item)
    except ImportError as missing:
        raise MissingPackage(f"a robot's {item['__seq__']} items are read with {missing.name}, which is not installed",
                             hint="pip install -U sequence-ai, on Python 3.10 or later") from None


def task_table(pa: Any, pq: Any, tasks: Mapping, path: Path) -> Path:
    """A dataset's meta/tasks.parquet, {a task's words: its number}, written at `path`."""
    columns = [{"name": name, "field_name": name, "pandas_type": kind, "numpy_type": kept, "metadata": None}
               for name, kind, kept in (("task_index", "int64", "int64"), ("task", "unicode", "object"))]
    # as pandas writes it with the words its index, which is how LeRobot reads them back
    pandas = {"index_columns": ["task"], "columns": columns, "attributes": {}, "pandas_version": "2.0.0",
              "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode",
                                  "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
              "creator": {"library": "pyarrow", "version": pa.__version__}}
    table = pa.table({"task_index": pa.array(list(tasks.values()), pa.int64()),
                      "task": pa.array(list(tasks), pa.string())})
    pq.write_table(table.replace_schema_metadata({"pandas": json.dumps(pandas)}), path)
    return path


def info_of(features: dict, fps: Any, episodes: int, frames: int, tasks: int, robot: Optional[str] = None) -> dict:
    """A dataset's meta/info.json."""
    return {"codebase_version": VERSION, "robot_type": robot or "unknown", "total_episodes": episodes,
            "total_frames": frames, "total_tasks": tasks, "chunks_size": _CHUNK, "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200, "fps": fps, "splits": {"train": f"0:{episodes}"}, "data_path": _DATA,
            "video_path": _VIDEO if any(f["dtype"] == "video" for f in features.values()) else None,
            "features": features}


def _nested(pa: Any, kind: Any, depth: int) -> Any:
    for _ in range(depth):
        kind = pa.list_(kind)
    return kind


def _data_schema(pa: Any, features: dict) -> Any:
    """The columns of a data file, typed as LeRobot's own writer types them, with what datasets names each beside."""
    fields, named = [], {}
    for name, feature in features.items():
        dtype, shape = feature["dtype"], feature["shape"]
        if dtype == "video":
            continue
        kind = {"float32": pa.float32(), "float64": pa.float64(), "int64": pa.int64(), "uint64": pa.uint64(),
                "bool": pa.bool_()}[dtype]
        value = {"dtype": dtype, "_type": "Value"}
        if shape == [1]:
            named[name] = value
        elif len(shape) == 1:
            named[name] = {"feature": value, "length": shape[0], "_type": "List"}
        else:
            named[name] = {"shape": shape, "dtype": dtype, "_type": f"Array{len(shape)}D"}
        # lists of any length, each of its shape's: pyarrow before 26 writes no null among lists of a fixed one
        fields.append(pa.field(name, kind if shape == [1] else _nested(pa, kind, len(shape))))
    return pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": named}})})


def _column(pa: Any, values: list, feature: dict) -> Any:
    """A column's values as arrow holds them: a step that has none is null, and of no numbers."""
    shape, dtype = feature["shape"], np.dtype(feature["dtype"])
    there = np.array([v is not None for v in values])
    held = np.concatenate([np.zeros(0, dtype), *(np.asarray(v, dtype).reshape(-1) for v in values if v is not None)])
    if shape == [1]:
        rows = np.zeros(len(values), dtype)
        rows[there] = held
        return pa.array(rows, mask=~there)
    out = pa.array(held)
    for size in reversed(shape[1:]):
        out = pa.ListArray.from_arrays(pa.array(np.arange(0, len(out) + 1, size, dtype=np.int32)), out)
    begins = np.r_[0, np.cumsum(there)] * shape[0]
    return pa.ListArray.from_arrays(pa.array(begins.astype(np.int32), mask=np.r_[~there, False]), out)


def _said_as(pa: Any, name: str, value: Any) -> Any:
    """The arrow type of what is said of an episode; text where the first one says nothing, but of the number a policy's
    version has."""
    if value is None and name == "version":
        return pa.int64()
    for kinds, kind in (((bool, np.bool_), pa.bool_()), ((int, np.integer), pa.int64()), ((float,), pa.float64()),
                        ((str, type(None)), pa.string())):
        if isinstance(value, kinds):
            return kind
    raise InvalidRequest(f"{name}={value!r}: what is said of an episode is text, a number or a bool")


def _together(before: dict, new: dict) -> dict:
    """The statistics of two parts of a dataset as the whole's, combined as LeRobot does: the quantiles are the wider
    of the two."""
    out = {**before, **new}
    for name in before.keys() & new.keys():
        a, b = before[name], new[name]
        n, m = int(a["count"][0]), int(b["count"][0])
        mean = (a["mean"] * n + b["mean"] * m) / (n + m)
        square = sum((part["std"] ** 2 + (part["mean"] - mean) ** 2) * k for part, k in ((a, n), (b, m))) / (n + m)
        out[name] = {"mean": mean, "std": np.sqrt(square), "count": np.array([n + m]),
                     **{k: np.minimum(a[k], b[k]) for k in ("min", "q01", "q10", "q50")},
                     **{k: np.maximum(a[k], b[k]) for k in ("max", "q90", "q99")}}
    return out


def _stats_of(row: dict) -> dict:
    """An episode's statistics, of its row of meta/episodes."""
    out: dict = {}
    for name, value in row.items():
        if name.startswith("stats/") and value is not None:
            _, column, stat = name.split("/")
            out.setdefault(column, {})[stat] = np.asarray(value)
    return out


def _claimed(parts: Path) -> Any:
    """The folder `parts`, made, for one writer alone until the file this answers is closed: by it, or by its end."""
    parts.mkdir(parents=True, exist_ok=True)
    lock = open(parts / _LOCK, "w")                             # noqa: SIM115 - open for as long as the writer is
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        lock.close()
        raise InvalidRequest(f"{parts.parent} is being written by another writer: name another folder") from None
    except OSError:                                             # a disk that keeps no locks
        pass
    return lock


def _to_disk(path: Path) -> None:
    """What was written at `path`, a file's or a folder's, on the disk when this returns."""
    if path.is_dir() and os.name == "nt":            # Windows opens no folder to say it of
        return
    fd = os.open(path, os.O_RDONLY if path.is_dir() else os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
