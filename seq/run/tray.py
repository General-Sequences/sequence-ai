"""
Several things on the table, and a policy whose recordings had one there at a time: what `sequence run` shows it as the arm works
by itself.

In one sentence: the recordings on this computer say what the table is with nothing on it, by the one camera that stands still
(open_) → the arm at its start: what is there to pick up, once nothing moves (look) → until it is back there, each picture that
the policy is asked with has one of them, the others painted over (shown), and something that reaches in stops the arm (other).
one_piece.py does the seeing.

WHY from this computer's recordings: nobody has to clear the table for a picture first. With none here, or a table that is not
surely told from them, not one pixel is changed, and a thing at a time is put there, as it was recorded.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from seq.run import one_piece
from seq.run.needs import Camera
from seq.run.robot import Picture



PROVEN = False


TRAYS = False
MOST = 10
CLEAR_S = 1.0
_LOOKS_S = 0.12


def open_(at: Path, cameras: List[Camera], features: Dict[str, str],
          latest: Callable[[], Dict[str, Picture]], *, setup_only: bool = False) -> Tuple[Optional["Tray"], str]:
    """The table of the recordings in `at`, by the camera of theirs that stands still. None where none does, or where they do not
    say for sure what is on the table and what is not, and why, in words to stand after "one at a time: "."""
    from seq.run import recorded_pictures

    options = {"most": 12, "during": 2, "seconds": 5.0} if setup_only else {}
    which, table, why = one_piece.before_enter(
        [None if camera.on_the_arm else recorded_pictures.of(at, features[camera.key], **options) for camera in cameras])
    return (None, why) if which is None else (Tray(table, cameras[which].key, latest), "")


class Tray:
    """What is on the table, and what of it the policy is shown."""

    def __init__(self, table: Any, key: str, latest: Callable[[], Dict[str, Picture]]) -> None:
        self._eyes, self._key, self._latest = one_piece.OneAtATime(table), key, latest
        self._lock, self._works = threading.Lock(), threading.Event()
        self.left: Optional[int] = None
        self.other = ""

    def more_than_one(self) -> bool:
        """A warning before Enter uses the picture as it is."""
        picture = self._latest().get(self._key)
        found = self._eyes.table.find(picture.image) if picture is not None else None
        return found is not None and len(found) > 1

    @property
    def stuck(self) -> bool:
        """Whether each of those that are left was tried, and is still there."""
        return bool(self._eyes.stuck)

    def look(self) -> bool:
        """The arm stands at its start: one look. True once it is known what is there, and one of them is shown from now on."""
        with self._lock:
            picture = self._latest()[self._key]
            seen = self._eyes.step(picture.at, picture.image, True)
            self.other = seen.other
            if seen.sure:
                self.left = seen.left
            return bool(seen.sure)

    def shown(self, pictures: Dict[str, Picture]) -> Dict[str, Picture]:
        """`pictures` as the policy is asked with them."""
        with self._lock:
            picture = pictures[self._key]
            seen = self._eyes.step(time.monotonic(), picture.image, False)
            self.other = self.other or seen.other
        return {**pictures, self._key: Picture(np.asarray(seen.frame), picture.at)}

    def works(self) -> None:
        """The arm sets off: looked at until rests() for something that reaches in, on a thread of its own."""
        self.other = ""
        self._works = over = threading.Event()
        threading.Thread(target=self._heeds, args=(over,), daemon=True, name="seq-run-tray").start()

    def rests(self) -> None:
        self._works.set()

    def _heeds(self, over: threading.Event) -> None:
        while not over.wait(_LOOKS_S):
            with self._lock:
                seen = self._eyes.step(time.monotonic(), self._latest()[self._key].image, False)
                self.other = self.other or seen.other

    def clear(self) -> bool:
        """Whether nothing reaches into the picture now, the arm wherever it stands."""
        with self._lock:
            return bool(self._eyes.clear(self._latest()[self._key].image))
