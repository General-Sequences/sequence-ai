"""
What one camera saw as each recording on this computer began, went on and ended: a table with nothing on it is told from
that.

In one sentence: LeRobot's list of its recordings says at which second of which video each begins and ends → the few
frames asked for are sought there, and none of the thousands between is decoded (engine/lerobot.py) → side by side, or
None.

WHY on a thread of its own: an arm may be in the air meanwhile, and a disk that does not answer would hold it there.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

_LEAST = 5


def of(at: Path, feature: str, most: int = 60, during: int = 4,
       seconds: float = 20.0) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The first picture of each recording in the LeRobot folder `at`, its last, and `during` of each on the way, as the
    camera `feature` ("observation.images.top") took them: RGB uint8, (n, height, width, 3) each, those on the way
    `during` times as many, one recording's after another's. The newest `most` of them. None where they cannot be read
    here, or not within `seconds`."""
    got: List[Any] = []
    until = time.monotonic() + seconds

    def read() -> None:
        try:
            got.append(_read(at, feature, most, during, until))
        except Exception as exc:
            got.append(repr(exc))

    reads = threading.Thread(target=read, daemon=True, name="seq-run-pictures")
    reads.start()
    reads.join(seconds)
    seen = got[0] if got else None
    if isinstance(seen, tuple):
        return seen
    why = seen or f"not within {seconds:g} s"
    print(f"no pictures of the recordings in {at}: {why}", file=sys.stderr)
    return None


def _read(at: Path, feature: str, most: int, during: int,
          until: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from sequence_ai.engine.lerobot import _rgb, _Video
    from sequence_ai.engine.lerobot_check import _inside, listed, read_info

    info, key = read_info(at), f"videos/{feature}"
    camera, fps, v3 = info["features"][feature], info["fps"], str(info["codebase_version"]).startswith("v3")
    if camera["dtype"] != "video":
        raise ValueError(f"{feature} is not kept as video, but as {camera['dtype']}")
    height, width = (side for side in camera["shape"] if side != 3)
    rows = sorted((row for rows in listed(at).values() for row in rows), key=lambda row: row["episode_index"])[-most:]

    firsts, lasts, between = (np.empty((many, height, width, 3), np.uint8)
                              for many in (len(rows), len(rows), during * len(rows)))
    n, why = 0, ""
    for row in rows:
        if time.monotonic() > until:
            return None
        try:
            e, length = row["episode_index"], row["length"]
            path = _inside(at, info["video_path"], {
                "video_key": feature, "episode_index": e, "episode_chunk": e // int(info.get("chunks_size", 1000)),
                "chunk_index": row.get(f"{key}/chunk_index"), "file_index": row.get(f"{key}/file_index")})
            begins, ends = (row[f"{key}/{k}_timestamp"] for k in ("from", "to")) if v3 else (0.0, length / fps)

            frames = min(length, round((ends - begins) * fps))
            if frames < 1:
                raise ValueError("it has no frame")
            places = [firsts[n], *between[n * during:(n + 1) * during], lasts[n]]
            with contextlib.closing(_Video(path)) as video:
                for place, i in zip(places, np.linspace(0, frames - 1, len(places)).round()):
                    place[...] = _rgb(video.at(begins + i / fps, 0.5 / fps))
            n += 1
        except Exception as exc:
            why = f". Recording {row['episode_index']}: {exc!r}"
    if n < _LEAST:
        raise ValueError(f"{n} of {len(rows)} can be read, and it takes {_LEAST}{why}")
    return firsts[:n], lasts[:n], between[:n * during]
