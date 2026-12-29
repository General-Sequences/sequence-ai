"""
How people let go of things in the recordings on this computer: what an arm left to itself lets go of anywhere else, or never had
between its fingers as they did, is not done.

In one sentence: each recording's joints and what they were told, in the arm's own order → through alone.Watch, as an arm's own are →
where its fingertip stood above the table each time that it let go, and how far open it was till then.
WHY learned from them, and not asked for: a box is where it is, and nobody can say where that is in an arm's own meters. Without
recordings here what it carried away from where it took it counts, wherever it fell.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, List, NamedTuple, Optional

import numpy as np

from seq.run import alone
from seq.run.needs import Needs

_SHARE, _LEAST = 0.8, 5


class Places(NamedTuple):



    each: List[np.ndarray]
    several: bool


def of(at: Path, needs: Needs, arm: Any, most: int = 60, seconds: float = 12.0) -> Optional[Places]:
    """Where `arm` let go in the newest `most` recordings of the LeRobot folder `at`. None where that is not to be told from them,
    or not within `seconds`."""
    try:
        return _read(at, needs, arm, most, time.monotonic() + seconds)
    except Exception as exc:
        print(f"where the recordings in {at} let go is not known: {exc!r}", file=sys.stderr)
        return None


def _read(at: Path, needs: Needs, arm: Any, most: int, until: float) -> Places:
    import pyarrow.parquet as pq

    columns = [needs.said[lane].get("feature") or feature
               for lane, feature in (("state", "observation.state"), ("action", "action"))]
    seen: List[Any] = []
    for file in sorted((at / "data").glob("*/*.parquet"), reverse=True):
        held = pq.read_table(file, columns=[*columns, "episode_index"])
        numbers = needs.joints(*(_numbers(held[column]) for column in columns), arm.names)
        which = np.asarray(held["episode_index"]).reshape(-1)
        seen += [[each[which == e] for each in numbers] for e in np.unique(which)[::-1]]
        if len(seen) >= most:
            break
    action = needs.action
    order = [action.names.index(name) for name in arm.names]
    low, high = action.low[order], action.high[order]
    places: List[List[np.ndarray]] = []
    times: List[int] = []
    for state, goal in seen[:most]:
        watch = alone.Watch(arm.names, low, high, getattr(arm, "HELD", alone.HELD), arm.points)
        places = places or [[] for _ in watch.places_seen()]
        times.append(0)
        for n in range(len(state)):
            if watch.step(n / needs.hz, state[n], goal[n]) == alone.LET_GO:
                times[-1] += 1
                for its, there in zip(places, watch.places_seen()):
                    its += [] if there is None else [there]
        if time.monotonic() > until:
            raise TimeoutError
    shown = sum(each > 0 for each in times)
    if not shown and len(times) >= _LEAST:
        return Places([], False)
    if shown < max(_LEAST, _SHARE * len(times)):
        raise ValueError(f"{shown} of {len(times)} let go of something that they had carried")
    return Places([np.array(its).reshape(-1, 5) for its in places], sum(each > 1 for each in times) > len(times) / 2)


def _numbers(column: Any) -> np.ndarray:
    """A column of joints as it was recorded, a row each frame."""
    whole = column.combine_chunks()
    return np.asarray(whole.flatten(), np.float64).reshape(len(whole), -1)
