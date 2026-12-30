# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Episodes that lerobot_writer.Writer wrote joined in one LeRobot v3.0 dataset: many in a file, as LeRobot's own tools
keep them, and no picture encoded again. Each is a dataset of its own (Joined), or all are one that was recorded
(joined).

In one sentence: an episode's rows go after those of the episodes before it, numbered as the dataset's next -> its
videos' packets are copied after theirs -> once a file is some 200 MB, or there is no other episode, the files are moved
into the dataset, then the list of the episodes in them, then what sums the dataset up (join).

WHY not a file an episode, as the Writer leaves them: a training on GS's platform reads 3,000 files at most, which 600
episodes of three cameras are.
WHY one that says two things of itself is refused, and nothing of it left out: an episode that a power cut left half
saved looks the same as one that was not copied whole. As it was recorded, a file an episode, it is there all the same.
WHY a dataset that was recorded is joined as it is sent and not as it is written: the files of an episode are whole on
the disk as it ends, so a robot's machine that loses its power loses no other; what was recorded before has them too.
WHY Joined writes no meta/capture.json, which a Writer's dataset has: it says that a policy was handed these very
numbers, so a training reads them through no arm and calls no camera by another name (seq.train_local,
Episodes.exported). What seq.data_convert joins are the robot's own. The one thing of it that is wanted of them, how
large each camera's pictures were, is in the meta/converted.json that seq.data_convert writes beside them
(lerobot_check.read_capture).
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..errors import InvalidRequest
from .lerobot_check import _reading
from .lerobot_writer import (
    _CHUNK,
    _DATA,
    _EPISODE,
    _QUANTILES,
    _VIDEO,
    _claimed,
    _data_schema,
    _parquet,
    _stats_of,
    _to_disk,
    _together,
    info_of,
    task_table,
)

__all__ = ["Joined", "NoRoom", "joined"]

_FILE_BYTES = 200 * 10 ** 6         # as LeRobot's own of a camera: a file is done at this size, and so are the others
_RENUMBERED = ("episode_index", "index", "task_index")
_PARTS = ("meta/", "data/", "videos/")
_INFO, _STATS = "meta/info.json", "meta/stats.json"
# of meta/info.json: how the episodes lie in files, and how many there are
_LAID_OUT = ("chunks_size", "data_files_size_in_mb", "video_files_size_in_mb", "data_path", "video_path")
_COUNTED = ("total_episodes", "total_frames", "total_tasks")
# the files an episode is recorded in, by their names, and their numbers
_RECORDED = re.compile(r"(?:data|videos/.+)/chunk-(\d+)/file-(\d+)\.\w+")
_AGAIN = "copy it again from where it was recorded"


class NoRoom(InvalidRequest):
    """The disk has no room for the joined dataset: the bytes it `needs`, and those that are `free` there."""

    def __init__(self, source: Path, kept: Path, needs: int) -> None:
        self.needs, self.free = needs, shutil.disk_usage(kept).free
        super().__init__(f"{source} needs {needs / 1e9:,.1f} GB on the disk {kept} is on, which has "
                         f"{self.free / 1e9:,.1f} GB left")


def joined(source: str | os.PathLike, kept: str | os.PathLike, *, files: Optional[Iterable[str]] = None,
           say: Optional[Callable[[int, int], Any]] = None) -> Path:
    """The dataset that a Writer recorded in `source`, with many episodes in a file: the folder in `kept` it is in, each
    episode and each frame of it as it was, under its own number, and whatever else its meta, data and videos hold.
    `source` is only read, and only its `files` where they are given, by their names in it. `say` is told how many of
    how many episodes are joined, before each. InvalidRequest for one whose files, its list of episodes and what sums it
    up are not of the same episodes (_Source.episodes), NoRoom where the disk is too small for it.

    WHY from the beginning each time, with nothing gone on from: the same recordings come out the same to the byte, in
    minutes, and what a run that was cut off left is never taken for all of them."""
    source, kept = Path(source), Path(kept)
    out, work = kept / "dataset", kept / "work"
    names = {name for name in ((p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file())
                               if files is None else files) if name.startswith(_PARTS)}
    needs = sum((source / name).stat().st_size for name in names)
    lock = _claimed(work)
    try:
        shutil.rmtree(out, ignore_errors=True)
        if needs > shutil.disk_usage(kept).free:
            raise NoRoom(source, kept, needs)
        held = Joined(out, work)
        its = _Source(held._pq, source, names)
        episodes = its.episodes()
        held._tasks = {task: n for n, task in its.tasks.items()}            # each by its own number

        def each() -> Iterator[tuple]:
            for n in range(episodes):
                if say is not None:
                    say(n, episodes)
                yield its, n

        for _ in held._join(each()):
            pass
        _the_rest(its, names, held)
        return out
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        shutil.rmtree(out, ignore_errors=True)
        raise NoRoom(source, kept, needs) from None
    finally:
        lock.close()


def _the_rest(its: _Source, names: set, held: Joined) -> None:
    """What `its` folder holds beside its episodes, in the dataset they were joined in: each file as it is, then what
    its meta/info.json says but for how the episodes lie in files."""
    made = json.loads((held.folder / _INFO).read_text())
    # it says fewer than it lists where a machine lost its power between the two: then they are counted here
    whole = its.info["total_episodes"] == held.episodes
    for name in sorted(names - its.read - {_INFO, *(() if whole else (_STATS,))}):
        path = held.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(its.folder / name, path)
    if not whole and _STATS in names:
        said = [json.loads((folder / _STATS).read_text()) for folder in (its.folder, held.folder)]
        held._moved([(held._json("stats.json", {**said[0], **said[1]}), _STATS)])
    ours = {key: made[key] for key in (*_LAID_OUT, *(() if whole else _COUNTED))}
    if its.info.get("splits") == {"train": f"0:{its.info.get('total_episodes')}"}:
        ours["splits"] = made["splits"]             # one its owner made stays: an episode it does not name is in none
    held._moved([(held._json("info.json", {**made, **its.info, **ours}), _INFO)])


class Joined:
    """The dataset in `folder` that episodes are joined in, new or one joined before: how many `episodes` and `frames`
    it holds, and of each episode what its list says, but for its numbers' statistics (`rows`). `work` is a folder on
    the same disk, for the files that are being written."""

    def __init__(self, folder: str | os.PathLike, work: str | os.PathLike) -> None:
        self._pa, self._pq = _parquet()
        self.folder, self._work = Path(folder), Path(work)
        self.episodes = self.frames = self._files = 0
        self.rows: list = []
        self.fps: Any = None
        self._robot: Optional[str] = None
        self._tasks: dict = {}
        self._stats: dict = {}
        self._features: dict = {}
        if (self.folder / "meta" / "info.json").is_file():
            with _reading(self.folder):
                self._read()

    def _read(self) -> None:
        meta = self.folder / "meta"
        info = json.loads((meta / "info.json").read_text())
        self._features, self.fps, self._robot = info["features"], info["fps"], info.get("robot_type")
        tasks = self._pq.read_table(meta / "tasks.parquet").to_pydict()
        self._tasks = dict(zip(tasks["task"], tasks["task_index"]))
        stats = json.loads((meta / "stats.json").read_text())
        self._stats = {name: {stat: np.asarray(v) for stat, v in held.items()} for name, held in stats.items()}
        for path in sorted((meta / "episodes").glob("*/*.parquet")):
            names = self._pq.read_schema(path).names
            rows = self._pq.read_table(path, columns=[n for n in names if not n.startswith("stats/")]).to_pylist()
            # moved in by a run that was cut off before the dataset's sums were
            if rows[0]["dataset_from_index"] >= int(self._stats["index"]["count"][0]):
                for row in self._pq.read_table(path).to_pylist():
                    self._stats = _together(self._stats, _stats_of(row))
            self.rows += rows
        self.episodes, self.frames = len(self.rows), self.rows[-1]["dataset_to_index"]
        if (info["total_episodes"], info["total_frames"]) != (self.episodes, self.frames):
            self._sum_up(self._stats, self.episodes, self.frames)
        self._files = 1 + max(r["data/chunk_index"] * _CHUNK + r["data/file_index"] for r in self.rows)

    def join(self, parts: Iterable) -> Iterator[list]:
        """Each episode of `parts`, (a dataset's folder, the number an episode has there), after those the dataset
        holds: the files that hold them, as each lot of them is moved in and will not change again. An episode's part is
        read no more once its lot is."""
        def each() -> Iterator[tuple]:
            source = None
            for folder, number in parts:
                if source is None or source.folder != Path(folder):
                    source = _Source(self._pq, Path(folder))
                yield source, number

        return self._join(each())

    def _join(self, parts: Iterable) -> Iterator[list]:
        """join() of (a _Source, the number an episode has there)."""
        lot = its = None
        try:
            for source, number in parts:
                if source is not its:
                    its, info = source, source.info
                    if self._features and (info["features"], info["fps"]) != (self._features, self.fps):
                        raise InvalidRequest(f"{source.folder} holds other columns, or another rate, than "
                                             f"{self.folder}")
                    self._features, self.fps, self._robot = info["features"], info["fps"], info.get("robot_type")
                if lot is not None and not lot.takes(source, number):
                    files, lot = self._keep(lot), None
                    yield files
                lot = lot or _Lot(self)
                lot.add(source, number)
                if lot.full:
                    files, lot = self._keep(lot), None
                    yield files
            if lot is not None:
                files, lot = self._keep(lot), None
                yield files
        finally:
            if lot is not None:                 # stopped half-way: a file left open is written to as it is let go of
                lot.close()

    def _keep(self, lot: _Lot) -> list:
        """A lot moved into the dataset: each group of its files on the disk before the next one is moved."""
        place, frames = lot.place, self.frames + lot.frames
        whole = self._stats
        for row in lot.rows:
            whole = _together(whole, _stats_of(row))
        listed = self._work / "episodes.parquet"
        self._pq.write_table(self._pa.Table.from_pylist(lot.rows, schema=lot.listing), listed)
        files = lot.close()
        for path, _ in files:
            if (there := self._frames_in(path)) != lot.frames:
                raise InvalidRequest(f"{path} holds {there} of the {lot.frames} frames that were written to it")
        self._moved([(task_table(self._pa, self._pq, self._tasks, self._work / "tasks.parquet"), "meta/tasks.parquet"),
                     *files])
        self._moved([(listed, _EPISODE.format(**place))])
        self._sum_up(whole, self.episodes + len(lot.rows), frames)
        self.rows += [{k: v for k, v in row.items() if not k.startswith("stats/")} for row in lot.rows]
        self.episodes, self.frames, self._stats, self._files = len(self.rows), frames, whole, self._files + 1
        return [self.folder / name for _, name in files]

    def _frames_in(self, path: Path) -> int:
        if path.suffix == ".parquet":
            return self._pq.read_metadata(path).num_rows
        with _read(path) as held:
            return held.streams.video[0].frames

    def _sum_up(self, stats: dict, episodes: int, frames: int) -> None:
        info = info_of(self._features, self.fps, episodes, frames, len(self._tasks), self._robot)
        self._moved([(self._json("stats.json", {name: {stat: np.asarray(v).tolist() for stat, v in held.items()}
                                                for name, held in stats.items()}), _STATS),
                     (self._json("info.json", info), _INFO)])

    def _json(self, name: str, held: dict) -> Path:
        path = self._work / name
        path.write_text(json.dumps(held, indent=2))
        return path

    def _moved(self, files: list) -> None:
        for part, _ in files:
            _to_disk(part)
        for part, name in files:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, path)
            _to_disk(path.parent)


class _Source:
    """A dataset that episodes are joined from, what it says of all of them read once: of its files only those `names`
    has, where it is given. `read`: the names of those that its episodes are in, and `frames` how many each holds of
    them."""

    def __init__(self, pq: Any, folder: Path, names: Optional[set] = None) -> None:
        self._pq, self.folder, self._names, self.read = pq, folder, names, set()
        self.info = json.loads(self._named(_INFO).read_text())
        tasks = pq.read_table(self._named("meta/tasks.parquet")).to_pydict()
        self.tasks = dict(zip(tasks["task_index"], tasks["task"]))
        self._cameras = [name for name, feature in self.info["features"].items() if feature["dtype"] == "video"]
        places = [f"{part}/{at}" for part in ("data", *(f"videos/{camera}" for camera in self._cameras))
                  for at in ("chunk_index", "file_index")]
        self._list: dict = {}
        self._lengths: dict = {}
        self.frames: Counter = Counter()
        for path in sorted((folder / "meta" / "episodes").glob("*/*.parquet")):
            name = path.relative_to(folder).as_posix()
            if names is not None and name not in names:
                continue
            self.read.add(name)
            for row in pq.read_table(path, columns=["episode_index", "length", *places]).to_pylist():
                number = row["episode_index"]
                if number in self._list:
                    raise InvalidRequest(f"{folder} lists episode {number} twice", hint=_AGAIN)
                self._list[number], self._lengths[number] = path, row["length"]
                self.frames.update({self._of(row, camera): row["length"] for camera in (None, *self._cameras)})
        self.read.update(self.frames)

    def _named(self, name: str) -> Path:
        if self._names is not None and name not in self._names:
            raise InvalidRequest(f"{self.folder / name} is not there, or not among the files that are read")
        return self.folder / name

    def episodes(self) -> int:
        """How many it lists: all of them, numbered from 0, and the files of each among `names`. InvalidRequest where
        anything there says that there are others: one would be gone, and nobody told. It may count one fewer than it
        lists, as where the power went between the two."""
        listed, frames = len(self._list), sum(self._lengths.values())
        counted = tuple(self.info.get(f"total_{each}") for each in ("episodes", "frames"))
        there = max([counted[0] or 0, *(number + 1 for number in self._list)])
        if not there or listed != there:
            gone = self._missing(next((n for n in range(there) if n not in self._list), 0))
            raise InvalidRequest(f"{self.folder} lists {listed} of its {there} episodes"
                                 + (f": {gone} is missing" if gone else ""), hint=_AGAIN)
        for name in sorted(self.read):
            self._named(name)
        others: dict = {}
        for name in sorted(self._names - self.read):
            if of := _RECORDED.fullmatch(name):
                others.setdefault(int(of[1]) * _CHUNK + int(of[2]), []).append(name)
        if others:
            number, its = min(others.items())
            gone = self._missing(number)
            raise InvalidRequest(f"{self.folder} lists {listed} episodes, and {its[0]} is of none of them"
                                 + (f": {gone} is missing" if gone else ""),
                                 hint=f"copy {gone} again from where it was recorded; if it is not there either, that "
                                 f"episode is not whole: delete {', '.join(its)}" if gone else _AGAIN)
        if counted not in ((listed, frames), (listed - 1, frames - self._lengths[listed - 1])):
            raise InvalidRequest(f"{self.folder / _INFO} counts {counted[0]} episodes of {counted[1]} frames, and its "
                                 f"meta/episodes lists {listed} of {frames}", hint=_AGAIN)
        stats = json.loads((self.folder / _STATS).read_text()) if _STATS in self._names else {}
        if (of := stats.get("index", {}).get("count", [0])[0]) > frames:
            raise InvalidRequest(f"{self.folder / _STATS} is of {of} frames, and its meta/episodes lists {frames}",
                                 hint=_AGAIN)
        return there

    def _missing(self, number: int) -> Optional[str]:
        """The file a Writer lists an episode in, where it is not among `names`."""
        name = _EPISODE.format(**dict(zip(("chunk_index", "file_index"), divmod(number, _CHUNK))))
        return None if name in self._names else name

    def row(self, number: int) -> tuple:
        """(an episode's row of its dataset's list, the columns of that list)."""
        if number not in self._list:
            raise InvalidRequest(f"{self.folder} has no episode {number}")
        table = self._pq.read_table(self._list[number])
        return table.slice(table["episode_index"].to_pylist().index(number), 1).to_pylist()[0], table.schema

    def data(self, row: dict) -> Path:
        return self._named(self._of(row))

    def video(self, row: dict, camera: str) -> Path:
        return self._named(self._of(row, camera))

    def holds(self, row: dict, camera: Optional[str], frames: int) -> None:
        """InvalidRequest where the file of an episode's numbers, or of a `camera`'s pictures, holds other `frames` than
        those of the episodes listed in it: some are of one that is not."""
        name = self._of(row, camera)
        if frames != self.frames[name]:
            raise InvalidRequest(f"{self.folder / name} holds {frames} frames, and the episodes listed in it have "
                                 f"{self.frames[name]}", hint=_AGAIN)

    def _of(self, row: dict, camera: Optional[str] = None) -> str:
        """The file an episode's numbers are in, by its row; of a `camera`, its pictures."""
        said, part = ("data_path", "data") if camera is None else ("video_path", f"videos/{camera}")
        return self.info[said].format(chunk_index=row[f"{part}/chunk_index"], file_index=row[f"{part}/file_index"],
                                      video_key=camera)


class _Lot:
    """The episodes that go in one file of numbers and one of each camera."""

    def __init__(self, into: Joined) -> None:
        self._into, self.rows, self.frames, self.listing = into, [], 0, None
        self.place = {"chunk_index": into._files // _CHUNK, "file_index": into._files % _CHUNK}
        self._cameras = {name: _Copied(into._work / f"{name}.mp4", into.fps)
                         for name, feature in into._features.items() if feature["dtype"] == "video"}
        self._numbers, self._sheet = into._work / "data.parquet", None
        self._schema = _data_schema(into._pa, into._features)

    @property
    def full(self) -> bool:
        return self.frames >= 10 ** 6 or self._numbers.stat().st_size >= _FILE_BYTES or \
            any(camera.bytes >= _FILE_BYTES for camera in self._cameras.values())

    def takes(self, source: _Source, number: int) -> bool:
        """Whether an episode's videos can go after those there: a player is told how to decode a file once, at its
        beginning, and would show one that was encoded another way as noise."""
        row, _ = source.row(number)
        return all(camera.takes(source.video(row, name)) for name, camera in self._cameras.items())

    def add(self, source: _Source, number: int) -> None:
        pq, into = self._into._pq, self._into
        row, schema = source.row(number)
        self.listing = self.listing or schema
        if more := {*schema.names} ^ {*self.listing.names}:
            raise InvalidRequest(f"{source.folder} says {', '.join(sorted(more))} of episode {number} and not of those "
                                 "before it, or of those alone")
        first = {"episode_index": into.episodes + len(self.rows), "index": into.frames + self.frames}
        length = row["length"]
        if self._sheet is None:
            self._sheet = pq.ParquetWriter(str(self._numbers), self._schema)
        numbered: dict = {name: [] for name in _RENUMBERED}
        with pq.ParquetFile(source.data(row)) as held:
            source.holds(row, None, held.metadata.num_rows)
            for group in range(held.num_row_groups):            # a depth map's episode is more than memory may hold
                self._write(held.read_row_group(group), source, number, first, numbered)
        for name, values in numbered.items():
            its = np.concatenate(values) if values else np.empty(0, np.int64)
            if len(its) != length:
                raise InvalidRequest(f"{source.data(row)} holds {len(its)} of its episode's {length} rows")
            row.update({f"stats/{name}/{stat}": value for stat, value in _summed(its).items()})
        for name, camera in self._cameras.items():
            began = camera.frames
            source.holds(row, name, camera.add(source.video(row, name),
                                               float(row[f"videos/{name}/from_timestamp"] or 0), length))
            row.update({**{f"videos/{name}/{k}": v for k, v in self.place.items()},
                        f"videos/{name}/from_timestamp": began / into.fps,
                        f"videos/{name}/to_timestamp": (began + length) / into.fps})
        row.update({"episode_index": first["episode_index"], "dataset_from_index": first["index"],
                    "dataset_to_index": first["index"] + length,
                    **{f"{part}/{k}": v for part in ("data", "meta/episodes") for k, v in self.place.items()}})
        self.rows.append(row)
        self.frames += length

    def _write(self, rows: Any, source: _Source, number: int, first: dict, numbered: dict) -> None:
        """The rows of the episode among `rows`, numbered as the dataset's next, and in its types: an episode recorded
        before a column was of a wider one is in the narrower."""
        pa, tasks = self._into._pa, self._into._tasks
        rows = rows.filter(pa.array(np.asarray(rows["episode_index"]) == number))
        if not rows.num_rows:
            return
        asked = np.asarray(rows["task_index"])
        its = {n: tasks.setdefault(source.tasks[n], len(tasks)) for n in np.unique(asked).tolist()}
        before = sum(map(len, numbered["index"]))
        values = {"episode_index": np.full(len(asked), first["episode_index"]),
                  "index": first["index"] + before + np.arange(len(asked)),
                  "task_index": np.array([its[n] for n in asked.tolist()], np.int64)}
        for name, its_own in values.items():
            rows = rows.set_column(rows.schema.get_field_index(name), rows.schema.field(name), pa.array(its_own))
            numbered[name].append(its_own)
        if more := {*rows.schema.names} - {*self._schema.names}:
            raise InvalidRequest(f"{source.folder} holds columns its {_INFO} does not say: {', '.join(sorted(more))}")
        rows = rows.select(self._schema.names)
        for its_own, wider in zip(rows.schema, self._schema):
            if not _holds(wider.type, its_own.type):        # what says so is from before it was of a wider one
                raise InvalidRequest(f"{source.folder}: {its_own.name} is of {its_own.type} in episode {number}, of "
                                     f"{wider.type} by {_INFO}", hint=_AGAIN)
        self._sheet.write_table(rows.cast(self._schema))

    def close(self) -> list:
        """[(a file, its name in the dataset)] of the lot, whole."""
        if self._sheet is not None:
            self._sheet.close()
        for camera in self._cameras.values():
            camera.close()
        return [(self._numbers, _DATA.format(**self.place)),
                *((camera.path, _VIDEO.format(video_key=name, **self.place)) for name, camera in self._cameras.items())]


class _Copied:
    """One camera's file, the packets of its episodes one after another."""

    def __init__(self, path: Path, fps: Any) -> None:
        self.path, self.frames, self.bytes = path, 0, 0
        self._tick = 1 / Fraction(fps).limit_denominator(100_000)
        self._sink: Any = None
        self._stream: Any = None
        self._begins = b""

    def takes(self, source: Path) -> bool:
        with _read(source) as held:
            return self._sink is None or bytes(held.streams.video[0].codec_context.extradata or b"") == self._begins

    def add(self, source: Path, begins: float, length: int) -> int:
        """The `length` pictures of an episode, which `begins` at that second of the video `source`; how many that
        holds."""
        import av

        with _read(source) as held:
            stream = held.streams.video[0]
            if self._sink is None:
                self._sink = av.open(str(self.path), "w", format="mp4", options={"movflags": "faststart"})
                self._stream = self._sink.add_stream_from_template(stream)
                self._stream.time_base, self._begins = self._tick, bytes(stream.codec_context.extradata or b"")
                if int(av.__version__.split(".")[0]) < 15:
                    # PyAV 14 opens an encoder of its own as the file begins, whose header, not this video's, then has
                    # every picture written empty: opened before that, and told this video's
                    self._stream.codec_context.open()
                    self._stream.codec_context.extradata = self._begins or None
            if begins:
                held.seek(round(begins / stream.time_base), stream=stream)
            copied = 0
            for packet in held.demux(stream):
                if packet.pts is None or packet.pts * stream.time_base < begins - self._tick / 2:
                    continue
                if copied == length:
                    break
                # numbered anew as they come: one shown at another time, or after one that comes later, would move
                if packet.is_corrupt or not (copied or packet.is_keyframe) or abs(
                        packet.pts * stream.time_base - begins - copied * self._tick) > self._tick / 2:
                    raise InvalidRequest(f"{source} does not hold a picture for each step, in their order")
                packet.stream, packet.time_base, packet.duration = self._stream, self._tick, 1
                packet.pts = packet.dts = self.frames + copied
                self.bytes += packet.size
                self._sink.mux(packet)
                copied += 1
            if copied != length:
                raise InvalidRequest(f"{source} holds {copied} of its episode's {length} pictures")
            there = stream.frames
        self.frames += length
        return there

    def close(self) -> None:
        if self._sink is not None:
            self._sink.close()


@contextlib.contextmanager
def _read(source: Path) -> Iterator[Any]:
    import av

    try:
        held = av.open(str(source))
    except (FileNotFoundError, ValueError):                     # ValueError: PyAV's of a file that is no video
        raise InvalidRequest(f"{source} is not there, or cannot be read as a video") from None
    with held:
        if not held.streams.video:
            raise InvalidRequest(f"{source} has no video in it: it is not all there")
        yield held


def _holds(wider: Any, its: Any) -> bool:
    """Whether numbers of the arrow type `its` are all in `wider`, or a whole number too large for it is refused."""
    import pyarrow as pa

    kinds = []
    for kind in (wider, its):
        while hasattr(kind, "value_type"):
            kind = kind.value_type
        # of an array of none: a type's own to_pandas_dtype imports pandas, which not every machine has
        kinds.append(pa.array([], kind).to_numpy(zero_copy_only=False).dtype)
    return np.promote_types(*kinds) == kinds[0]


def _summed(values: np.ndarray) -> dict:
    """The statistics of an episode's own numbering, as the Writer keeps them of every column."""
    held = values.astype(np.float64)
    return {"min": [float(held.min())], "max": [float(held.max())], "mean": [float(held.mean())],
            "std": [float(held.std())], **{q: [float(np.quantile(held, at))] for q, at in _QUANTILES.items()},
            "count": [len(held)]}
