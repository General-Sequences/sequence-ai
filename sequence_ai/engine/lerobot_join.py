# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Episodes that lerobot_writer.Writer wrote, each a dataset of its own, joined in one LeRobot v3.0 dataset: many in a
file, as LeRobot's own tools keep them, and no picture encoded again.

In one sentence: an episode's rows go after those of the episodes before it, numbered as the dataset's next -> its
videos' packets are copied after theirs -> once a camera's file is some 200 MB, or there is no other episode, the files
are moved into the dataset, then the list of the episodes in them, then what sums the dataset up (join).

WHY not a file an episode, as the Writer leaves them: a training on GS's platform reads 3,000 files at most, which 600
episodes of three cameras are.
WHY no meta/capture.json, which a Writer's dataset has: it says that a policy was handed these very numbers, so a
training reads them through no arm and calls no camera by another name (seq.train_local, Episodes.exported). These are
the robot's own. The one thing of it that is wanted of them, how large each camera's pictures were, is in the
meta/converted.json that seq.data_convert writes beside them (lerobot_check.read_capture).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InvalidRequest
from .lerobot_check import _reading
from .lerobot_writer import (
    _CHUNK,
    _DATA,
    _EPISODE,
    _QUANTILES,
    _VIDEO,
    _parquet,
    _stats_of,
    _to_disk,
    _together,
    info_of,
    task_table,
)

__all__ = ["Joined"]

_VIDEO_BYTES = 200 * 10 ** 6        # as LeRobot's own: a camera's file is done at this size, and so are the others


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
        self._tasks: dict = {}
        self._stats: dict = {}
        self._features: dict = {}
        if (self.folder / "meta" / "info.json").is_file():
            with _reading(self.folder):
                self._read()

    def _read(self) -> None:
        meta = self.folder / "meta"
        info = json.loads((meta / "info.json").read_text())
        self._features, self.fps = info["features"], info["fps"]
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
        self._files = 1 + max(r["data/chunk_index"] * _CHUNK + r["data/file_index"] for r in self.rows)

    def join(self, parts: Iterable) -> Iterator[list]:
        """Each episode of `parts`, (a dataset's folder, the number an episode has there), after those the dataset
        holds: the files that hold them, as each lot of them is moved in and will not change again. An episode's part is
        read no more once its lot is."""
        lot = None
        try:
            for folder, number in parts:
                info = json.loads((Path(folder) / "meta" / "info.json").read_text())
                if self._features and (info["features"], info["fps"]) != (self._features, self.fps):
                    raise InvalidRequest(f"{folder} holds other columns, or another rate, than {self.folder}")
                self._features, self.fps = info["features"], info["fps"]
                lot = lot or _Lot(self)
                lot.add(Path(folder), info, number)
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
        info = {**info_of(self._features, self.fps, self.episodes + len(lot.rows), frames, len(self._tasks))}
        files = lot.close()
        self._moved([(task_table(self._pa, self._pq, self._tasks, self._work / "tasks.parquet"), "meta/tasks.parquet"),
                     *files])
        self._moved([(listed, _EPISODE.format(**place))])
        self._moved([(self._json("stats.json", {name: {stat: np.asarray(v).tolist() for stat, v in held.items()}
                                                for name, held in whole.items()}), "meta/stats.json"),
                     (self._json("info.json", info), "meta/info.json")])
        self.rows += [{k: v for k, v in row.items() if not k.startswith("stats/")} for row in lot.rows]
        self.episodes, self.frames, self._stats, self._files = len(self.rows), frames, whole, self._files + 1
        return [self.folder / name for _, name in files]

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


class _Lot:
    """The episodes that go in one file of numbers and one of each camera."""

    def __init__(self, into: Joined) -> None:
        self._into, self.rows, self.frames, self.listing = into, [], 0, None
        self.place = {"chunk_index": into._files // _CHUNK, "file_index": into._files % _CHUNK}
        self._cameras = {name: _Copied(into._work / f"{name}.mp4", into.fps)
                         for name, feature in into._features.items() if feature["dtype"] == "video"}
        self._sheet: Any = None

    @property
    def full(self) -> bool:
        return any(camera.bytes >= _VIDEO_BYTES for camera in self._cameras.values()) or \
            not self._cameras and self.frames >= 10 ** 6

    def add(self, folder: Path, info: dict, number: int) -> None:
        pa, pq, into = self._into._pa, self._into._pq, self._into
        row, schema = _row(pq, folder, number)
        self.listing = self.listing or schema
        words = [row["tasks"][0]] if row["tasks"] else [""]
        its = {"episode_index": into.episodes + len(self.rows), "index": into.frames + self.frames,
               "task_index": into._tasks.setdefault(words[0], len(into._tasks))}
        length = row["length"]
        rows = pq.read_table(_at(folder, info["data_path"], row, "data"))
        rows = rows.filter(pa.array(np.asarray(rows["episode_index"]) == number)) if rows.num_rows != length else rows
        numbered = {name: np.full(length, first) + (np.arange(length) if name == "index" else 0)
                    for name, first in its.items()}
        for name, values in numbered.items():
            rows = rows.set_column(rows.schema.get_field_index(name), rows.schema.field(name), pa.array(values))
            row.update({f"stats/{name}/{stat}": value for stat, value in _summed(values).items()})
        if self._sheet is None:
            self._sheet = pq.ParquetWriter(str(into._work / "data.parquet"), rows.schema)
        self._sheet.write_table(rows)
        for name, camera in self._cameras.items():
            began = camera.frames
            camera.add(_at(folder, info["video_path"], row, f"videos/{name}", video_key=name),
                       float(row[f"videos/{name}/from_timestamp"] or 0), length)
            row.update({**{f"videos/{name}/{k}": v for k, v in self.place.items()},
                        f"videos/{name}/from_timestamp": began / into.fps,
                        f"videos/{name}/to_timestamp": (began + length) / into.fps})
        row.update({"episode_index": its["episode_index"], "dataset_from_index": its["index"],
                    "dataset_to_index": its["index"] + length,
                    **{f"{part}/{k}": v for part in ("data", "meta/episodes") for k, v in self.place.items()}})
        self.rows.append(row)
        self.frames += length

    def close(self) -> list:
        """[(a file, its name in the dataset)] of the lot, whole."""
        if self._sheet is not None:
            self._sheet.close()
        for camera in self._cameras.values():
            camera.close()
        return [(self._into._work / "data.parquet", _DATA.format(**self.place)),
                *((camera.path, _VIDEO.format(video_key=name, **self.place)) for name, camera in self._cameras.items())]


class _Copied:
    """One camera's file, the packets of its episodes one after another."""

    def __init__(self, path: Path, fps: Any) -> None:
        self.path, self.frames, self.bytes = path, 0, 0
        self._tick = 1 / Fraction(fps).limit_denominator(100_000)
        self._sink: Any = None
        self._stream: Any = None
        self._begins = b""

    def add(self, source: Path, begins: float, length: int) -> None:
        import av

        with av.open(str(source)) as held:
            stream = held.streams.video[0]
            if self._sink is None:
                self._sink = av.open(str(self.path), "w", format="mp4", options={"movflags": "faststart"})
                self._stream = self._sink.add_stream_from_template(stream)
                self._stream.time_base, self._begins = self._tick, bytes(stream.codec_context.extradata or b"")
            # what a player sets its decoder up by is said once a file: another's would be shown as noise
            if bytes(stream.codec_context.extradata or b"") != self._begins:
                raise InvalidRequest(f"{source} was encoded another way than the videos before it")
            if begins:
                held.seek(round(begins / stream.time_base), stream=stream)
            copied = 0
            for packet in held.demux(stream):
                if packet.pts is None or packet.pts * stream.time_base < begins - self._tick / 2:
                    continue
                if copied == length:
                    break
                packet.stream, packet.time_base, packet.duration = self._stream, self._tick, 1
                packet.pts = packet.dts = self.frames + copied
                self.bytes += packet.size
                self._sink.mux(packet)
                copied += 1
            if copied != length:
                raise InvalidRequest(f"{source} holds {copied} of its episode's {length} pictures")
        self.frames += length

    def close(self) -> None:
        if self._sink is not None:
            self._sink.close()


def _row(pq: Any, folder: Path, number: int) -> tuple:
    """(an episode's row of its dataset's list, the columns of that list)."""
    for path in sorted((folder / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        for i, n in enumerate(table["episode_index"].to_pylist()):
            if n == number:
                return table.slice(i, 1).to_pylist()[0], table.schema
    raise InvalidRequest(f"{folder} has no episode {number}")


def _at(folder: Path, name: str, row: dict, part: str, **more: Any) -> Path:
    return folder / name.format(chunk_index=row[f"{part}/chunk_index"], file_index=row[f"{part}/file_index"], **more)


def _summed(values: np.ndarray) -> dict:
    """The statistics of an episode's own numbering, as the Writer keeps them of every column."""
    held = values.astype(np.float64)
    return {"min": [float(held.min())], "max": [float(held.max())], "mean": [float(held.mean())],
            "std": [float(held.std())], **{q: [float(np.quantile(held, at))] for q, at in _QUANTILES.items()},
            "count": [len(held)]}
