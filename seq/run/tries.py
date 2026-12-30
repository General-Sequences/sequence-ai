"""
What the policy did at the arm, one try after another: whether each did its job, in the words of who stands there, and
what it saw and what its motors were told, as a LeRobot dataset on this computer alone.

In one sentence: a try begins with the first goal the policy has written (step) and goes on until somebody says how it
went (over) → it is counted, by the weights that made it (kept.Answers) → it is an episode labelled so, in a folder
named as the policy is, written by a thread of its own (act/record.py).

WHY its robot, its joints, their units and its cameras are called as in the recordings it learned from: both are then
learned from together. A goal is no number an encoder reads: with no word of its units, one in degrees is taken for one
between -100 and 100.
WHY nothing here ever raises into the loop: an arm in the air waits for no disk, and stops for none.
"""
from __future__ import annotations

import base64
import contextlib
import copy
import errno
import io
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from seq.run import more
from seq.run.kept import Answers, _write
from seq.run.needs import Needs
from seq.run.robot import Picture
from sequence_ai.act.record import Recording, _load, _size, _Step

_LEAST_FREE = 2 * 10 ** 9


class Tries:
    """The tries of one policy. go(), step() and over() are the loop's and the person's; a folder's thread writes."""

    def __init__(self, needs: Needs, units: str, names: Tuple[str, ...], answers: Answers, task: Optional[str],
                 record: bool = True) -> None:
        """`record`: whether they are kept. They are counted either way."""
        self._robot_io, self._record = _said(needs, units), record
        self.at = _folder(needs.policy, self._robot_io)
        self.now = False
        self.worked = False
        self.unsaid = 0
        self.missed: List[Any] = []
        self._sheet = self.at / time.strftime("missed-%m%d-%H%M.jpg")
        self._needs, self._answers = needs, answers
        self._task = task or (needs.tasks[0] if needs.tasks else None)
        self._names, self._order = names, [names.index(name) for name in needs.action.names]
        self._eye = min(needs.cameras, key=lambda camera: camera.on_the_arm).key
        self._began: Dict[str, Picture] = {}
        self._policy: Any = None
        self._recording: Optional[Recording] = None
        self._lost, self._why = 0, ""

    def ready(self) -> None:
        """All that keeping one takes, loaded before an arm is up: loading it holds the whole program half a second."""
        if not self._record:
            return
        try:
            _load()
        except Exception as exc:
            self._off(str(exc))

    def beside(self, at: Path) -> "Tries":
        """Another folder kept as this one is, with nothing in it yet: for what the arm records by itself."""
        its = copy.copy(self)
        its.at, its._record, its._recording, its.now, its.worked = at, True, None, False, False
        its.missed, its._began, its._lost, its._why = [], {}, 0, ""
        return its

    def reads(self, needs: Needs) -> None:
        """What the arm and its recordings have in common, taken another way from the next one on."""
        self._needs = needs

    def go(self, policy: Any) -> None:
        """Before `policy` works the arm: the folder open, where this disk has room."""
        self._policy = policy
        if not self._record:
            return
        try:
            home = next(folder for folder in (self.at, *self.at.parents) if folder.exists())
            if shutil.disk_usage(home).free < _LEAST_FREE:
                self._off("this computer's disk is nearly full")
            elif self._recording is None:
                recording = Recording(self.at, labelled=True)
                recording.begin(self._needs.hz, self._needs.policy, None, self._robot_io)
                self._recording, self._lost = recording, 0
        except Exception as exc:
            self._off(str(exc))

    def step(self, at: float, joints: np.ndarray, pictures: Dict[str, Picture], goal: np.ndarray,
             by_hand: bool = False) -> None:
        """`goal` was written to the motors, after `joints` and `pictures` were read `at`: the policy's own, or, where
        `by_hand`, what a person showed it. Never raises or waits."""
        if not self.now:
            self._began = pictures
        self.now = self.worked = True
        recording = self._recording
        if recording is None:
            return
        try:
            seen = self._needs.observation(dict(zip(self._names, joints)), pictures, self._task)
            if self._needs.task_key is None and self._task:
                seen["task"] = self._task
            recording.acting()
            if not by_hand:
                recording.answered.by(self._policy.version)
            recording.moved(_Step(at, seen, _size(seen), by_hand), self._needs.recorded(goal[self._order]))
        except Exception as exc:
            self._off(f"{type(exc).__name__}: {exc}")

    def over(self, did: Optional[bool]) -> None:
        """How the last one went, in the words of who saw it; None: nobody said, and it is neither counted nor kept."""
        if not self.now:
            return
        self.now = False
        self.unsaid += did is None
        if did is not None:
            self._answers.tried(weights_of(self._policy), did)
        if did is False:
            self.missed.append(more.small(self._began[self._eye].image))
        if self._recording is not None:
            self._recording.end(did)

    def passed(self) -> None:
        """The last one was an arm's left to itself: nobody saw it, and nobody is asked how it went."""
        unsaid = self.unsaid
        self.over(None)
        self.unsaid = unsaid

    def sees(self, pictures: Mapping[str, Picture]) -> Optional[str]:
        """The table as it is now, a JPEG in base64 for a mail; None where no camera sees it."""
        try:
            from PIL import Image

            image, page = Image.fromarray(pictures[self._eye].image), io.BytesIO()
            image.thumbnail((960, 960))
            image.convert("RGB").save(page, "JPEG", quality=80)
            return base64.b64encode(page.getvalue()).decode()
        except Exception as exc:
            print(f"no picture of the table: {exc}", file=sys.stderr)
            return None

    def shown(self) -> None:
        """The last one was a person's, who showed it the job where it had just missed: kept as one that did it, and not
        counted as its own. One given up on part way is over(None)."""
        self.now = False
        self.missed = self.missed[:-1]
        if self._recording is not None:
            self._recording.end(True)

    def said(self, own: int = 0) -> str:
        """How it does, so far, in the words of who saw it. `own`: how many more it did, as the screen has it, that are not in there."""
        did, of = self._answers.did()
        return f"It did {did} of the {of} you gave Y or N." if own else f"It did {did} of {of}."

    def picture(self) -> Optional[Path]:
        """Where the table is on one picture, as it stood each time it missed, a numbered place each. None: this disk
        did not take it, or nothing is to be kept."""
        if not self._record:
            return None
        try:
            page = io.BytesIO()
            more.sheet(self.missed).save(page, "JPEG", quality=90)
            _write(self._sheet, page.getvalue())
            return self._sheet
        except Exception as exc:
            print(f"where it missed is on no picture: {exc}", file=sys.stderr)
            return None

    def takes(self) -> bool:
        """Whether what is done next would be kept."""
        return self._recording is not None

    def written(self) -> int:
        """How many this disk has since go()."""
        return 0 if self._recording is None else self._recording.stats()["episodes"]

    def not_kept(self) -> Optional[str]:
        """Why the last one is not in the folder, said once."""
        if self._recording is not None and self._recording.stats()["lost"] > self._lost:
            self._lost, self._why = self._recording.stats()["lost"], self._recording.why
        why, self._why = self._why, ""
        return "this computer's disk is full" if os.strerror(errno.ENOSPC) in why else why or None

    def close(self) -> None:
        """What waits written, half a minute at most; one nobody said the end of is not kept."""
        recording, self._recording = self._recording, None
        if recording is not None:
            recording.close()

    def held(self) -> Tuple[int, int]:
        """How many are in the folder, of every day, and its bytes."""
        try:
            count = int(json.loads((self.at / "meta" / "info.json").read_text())["total_episodes"])
            return count, sum(file.stat().st_size for file in self.at.rglob("*") if file.is_file())
        except (OSError, ValueError, KeyError):
            return 0, 0

    def _off(self, why: str) -> None:
        print(f"the tries are not kept: {why}", file=sys.stderr)
        self._why = why
        recording, self._recording = self._recording, None
        if recording is not None:
            threading.Thread(target=recording.close, name="seq-run-tries", daemon=True).start()


def _folder(policy: str, robot_io: Mapping[str, Any]) -> Path:
    """<policy>-tries; <policy>-tries-2 where that has numbers of other units, from before they were told right
    (find._units): a folder says one unit for all of it."""
    at = Path.home() / f"{policy}-tries"
    with contextlib.suppress(OSError, ValueError, LookupError, TypeError):
        held = json.loads((at / "meta" / "info.json").read_text(encoding="utf-8"))["features"]["action"]["units"]
        if held != robot_io["action"]["units"]:
            return at.with_name(f"{at.name}-2")
    return at


def weights_of(policy: Any) -> str:
    """What a policy's tries are counted by: the training that made it."""
    said = policy.version
    return "@".join(str(said[each]) for each in ("policy", "weights", "weights_revision", "version") if said.get(each))


def _said(needs: Needs, units: str) -> Mapping[str, Any]:
    said = dict(needs.said)
    for which, joints in (("state", needs.state), ("action", needs.action)) if units else ():
        words = ["0 to 100" if name.endswith("gripper.pos") else units for name in joints.names]
        said[which] = {**said[which], "units": said[which].get("units") or words}
    return said
