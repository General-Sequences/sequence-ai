

"""
connect(record=): what a robot saw and did at each step, on its own disk, as a LeRobot dataset `sequence train` reads.

    with sequence_ai.connect(url_user, observe=read_user, move=move_user, record="./towels-runs") as policy_user:
        ...                                                      # the robot's loop, the same as without record=
            policy_user.move(rows_user[row_user])                # a frame: what the robot saw, the step its motors took
            policy_user.move(step_user, intervention=True)       # one a person drove
        policy_user.end_episode(success=True)                    # or False; left out, the episode has no label

In one sentence: move() reads the robot on its own thread before the step is checked (read) -> a step that was written
is queued with what was seen before it (moved) -> one thread encodes the pictures and writes the dataset
(engine/lerobot_writer.py), which an episode enters whole as it ends.
WHY an episode begins with an act, an observation or a person's step, not with the first step moved: those that bring
the arm home once the last one ended would be an episode with no label, and training refuses a dataset labelled in part.
WHY an episode is dropped whole where its steps come faster than the disk takes them: the motors wait for no disk, and
an episode with steps missing would be trained on as a robot that jumped.
"""
from __future__ import annotations

import atexit
import contextlib
import copy
import functools
import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

import numpy as np

from .._core import marked_observe as _marked
from .._core import names as _names
from .._core import seat as _seat
from .._core import which as _which
from ..errors import InvalidRequest, MissingPackage, SequencesError
from ..markers import _Marked
from .gate import _by_no_one, _leaves, _name, _number, _numbers_in, _raised

_log = logging.getLogger("sequence_ai.record")



_MOST_BYTES = 256 * 2 ** 20
_MOST_S = 2.0


_END_S = 30.0
_SOON_S = 2.0

_READ_S = 0.5
_ASKED_S = 1.0
_TELLS = 5


def recording_of(record: Any, observe: Any, move: Any) -> "Recording":
    """connect()'s record=, read before anything is asked: InvalidRequest for one that is no folder, or that comes
    without observe= and move=; MissingPackage where this machine can write no dataset."""
    if not isinstance(record, (str, os.PathLike)) or not os.fspath(record) or "://" in os.fspath(record):
        raise InvalidRequest('record= is the folder on this machine the robot is recorded into, as "./towels-runs", '
                             f"not {record!r:.40}")
    if observe is None or move is None:
        raise InvalidRequest("record= keeps what the robot saw at each step and the step its motors took: give both "
                             "observe=, the function that reads the robot, and move=, the one that writes its motors")
    from ..engine.lerobot_check import with_numpy

    needs = "record= writes a dataset, parquet files and a video of each camera, and"
    with_numpy(needs)
    try:
        import pyarrow
    except ImportError:
        raise MissingPackage(f"{needs} pyarrow is not installed", hint="pip install 'sequence-ai[data]'") from None
    if not _marked._can_encode():
        raise MissingPackage(f"{needs} PyAV is not installed",
                             hint="pip install -U sequence-ai, on Python 3.10 or later") from None
    folder = Path(os.path.abspath(os.path.expanduser(os.fspath(record))))
    there = next((path for path in (folder, *folder.parents) if os.path.exists(path)), None)
    if there is not None and not (there.is_dir() and os.access(there, os.W_OK | os.X_OK)):
        why = f"this program may not write in {there}" if there.is_dir() else f"{there} is a file"
        raise InvalidRequest(f"record={os.fspath(record)!r}: {why}: name another folder")
    _load()
    return Recording(folder, observe)


@functools.lru_cache(maxsize=None)
def _load() -> None:
    """Load all that writing a dataset does, by writing one of one frame and throwing it away. A module that loads holds
    the interpreter, and the robot's loop with it: pyarrow's first array loads pandas, where this machine has it, which
    takes half a second or more. A machine with no temporary folder to write in loads it with the first episode."""
    from ..engine.lerobot_writer import Writer

    with contextlib.suppress(OSError), tempfile.TemporaryDirectory() as folder, \
            Writer(Path(folder) / "runs", fps=1) as out:
        out.add({"camera": np.zeros((16, 16, 3), np.uint8), "state": np.zeros(2)}, [0.0, 0.0])
        out.end_episode()


class _Step(NamedTuple):
    """A step: when the robot was read, what it saw, the bytes of that, whether a person drove it, and what the motors
    took."""

    at: float
    seen: Any
    size: int
    intervention: Any
    action: Any = None
    unread: str = ""


class _End(NamedTuple):
    success: Optional[bool]
    answered: "_Answered"
    size: int = 0


class _Answered:
    """The versions of the policy that answered the acts of one episode, in their order."""

    def __init__(self) -> None:
        self.versions: List[dict] = []

    def by(self, version: dict) -> None:
        if self.versions[-1:] != [version]:
            self.versions.append(version)


class _Episode:
    lost = False


class Recording:
    """What one connect(record=) records. read(), moved() and end() are the robot's, and wait for no disk; what they
    queue, a thread of its own writes. stats() and close() are the Policy's."""

    def __init__(self, folder: Path, observe: Optional[Callable[[], Any]] = None, *, labelled: bool = False) -> None:
        """`observe`: what read() reads the robot with; None for a loop that makes its _Steps itself. `labelled`: an
        episode nobody said the end of is not kept, as training refuses a dataset labelled in part."""
        self.folder, self._observe, self._labelled = folder, observe, labelled


        self._reading = threading.RLock()
        self._last: Tuple[float, float, Any] = (0.0, 0.0, None)
        self.begun = False

        self._wake = threading.Condition()
        self._queue: Deque[Tuple[_Episode, Any, float]] = deque()
        self._waiting = 0
        self._episode: Optional[_Episode] = None
        self._acted = False
        self.answered = _Answered()
        self._moved = False
        self._given = False
        self._closing = False
        self._over = threading.Event()
        self._ending = False
        self._kept = {"episodes": 0, "frames": 0, "lost": 0}
        self.why = ""
        self._robot_io: Optional[Mapping] = None
        self._asking: Optional[threading.Thread] = None


        self._writer: Any = None
        self._in: Optional[_Episode] = None
        self._keys: List[Tuple[Any, ...]] = []
        self._told = False
        self._left: Set[Tuple[Any, ...]] = set()
        self._tells = _TELLS

    def ask(self, policy: Any) -> None:
        """What the recordings `policy` learned from call the robot, its joints and its columns (Writer's robot_io),
        asked of the platform as connect() begins, on a thread of its own: training learns from two datasets together
        where they call them the same, and no observation says it. A server of its own, and a policy that learned from
        no recordings, say none."""
        def ask() -> None:
            with contextlib.suppress(Exception):
                self._robot_io = policy._t.get(
                    f"/v1/deployments/{_names.segment(policy._model)}/robot-io").get("robot_io")

        if self._asking is None:
            self._asking = threading.Thread(target=ask, name="seq-record-ask", daemon=True)
            self._asking.start()

    def begin(self, hz: Optional[float], policy: str, arm: Any, robot_io: Optional[Mapping] = None) -> None:
        """Open the folder, for steps at `hz`, of the policy of this name and of `arm`, the RobotArm this robot runs, or
        None. `robot_io`: what ask() asks for, where it is known. InvalidRequest for a policy that declares no rate, or
        a folder that holds something else."""
        if self._asking is not None:
            self._asking.join(_ASKED_S)
        with self._wake:
            if self.begun:
                return
            if hz is None:
                raise InvalidRequest("record= writes a dataset, which has one frame rate, and this policy's server "
                                     "declares none: serve it as a @policy, whose hz= says it, or by serve(hz=...)")
            if any(other.folder == self.folder for other in list(_OPEN)):
                raise InvalidRequest(f"this program records into {self.folder} already: close() the policy that does, "
                                     "or name another folder")
            self._hz, self._policy, self._arm = hz, policy, arm

            self._robot_io = (robot_io or self._robot_io) if arm is None else None
            self._writer = self._open()
            self._thread = threading.Thread(target=self._run, name="seq-record", daemon=True)
            self._thread.start()
            self.begun = True
            _OPEN.add(self)
        _log.info("recording into %s, %g steps a second", self.folder, hz)


    def observe(self) -> Any:
        """The robot, read by the function given to connect(observe=), for act() on the thread that calls it. What it
        hands on is the act's own: the arm and the policy may change it."""
        with self._reading:
            self._read()
            return _copied(self._last[2])

    def acting(self) -> None:
        """act() or observe() was called, whatever comes of it: from here on the robot is in an episode."""
        with self._wake:
            self._acted = True

    def _within(self, intervention: Any) -> bool:
        """Under _wake: whether a step is in an episode - the one under way, or one that begins with it, as an act was
        asked for or a person drives. One that is in none moves the robot home, or to where the next one begins."""
        return self._episode is not None or self._acted or not _by_no_one(intervention)

    def read(self, intervention: Any) -> Optional[_Step]:
        """What the robot sees, before a step: read on the thread that moves it - but where another thread was reading
        it for an act, what that one saw, so that a step waits for one read of the robot at most. Where it could not be
        read, why: the step is the motors' all the same, as it may be the one that stops them. None, and the robot not
        read, for a step in no episode."""
        with self._wake:
            if not self._within(intervention):
                return None
            self._given = True
        asked = time.monotonic()
        unread = _Step(asked, None, 0, intervention)
        if not self._reading.acquire(timeout=_READ_S):
            return unread._replace(unread=f"the robot was still being read for an act after {_READ_S:g} s")
        try:
            if self._last[1] <= asked:
                self._read()
            began, _, seen = self._last
        except Exception as exc:
            return unread._replace(unread=f"the function given to connect(observe=) raised {_raised(exc)}")
        finally:
            self._reading.release()
        return _Step(began, seen, _size(seen), intervention)

    def _read(self) -> None:
        """Under _reading, as the robot is never read by two threads at once; with arrays of its own, as a function that
        fills one picture again and again would fill it while the last one is still written."""
        assert self._observe is not None
        began = time.monotonic()
        seen = _copied(_marked.as_arrays(self._observe()))
        self._last = began, time.monotonic(), seen

    def moved(self, step: Optional[_Step], action: Any) -> None:
        """`action` was written to the motors after `step` was read. Called in the gate's lock, so that steps are in the
        order they were written; never raises, and waits for nothing."""
        now = time.monotonic()
        with self._wake:
            if self._closing:
                return
            self._moved = True

            if step is None or not self._within(step.intervention):
                return
            self._given = True
            if self._episode is None:
                self._episode = _Episode()
            if self._episode.lost:
                return
            behind, ending = "", self._ending
            if step.unread:
                pass
            elif self._queue and now - self._queue[0][2] > (_END_S if ending else _MOST_S):
                behind = f"{now - self._queue[0][2]:.1f} s"
            elif self._queue and self._waiting + step.size > _MOST_BYTES:
                behind = f"{self._waiting / 2 ** 20:.0f} MB"
            if not behind and not step.unread:
                self._queue.append((self._episode, step._replace(action=action), now))
                self._waiting += step.size
                self._wake.notify()
                return
            self._lose(self._episode)
        if step.unread:
            self._say(f"a step of it was written without the robot being read: {step.unread}")
        elif ending:
            self._say(f"{behind} of it waited for the disk to take the episode before it: give it longer between "
                      "episodes, record smaller pictures, or to a faster disk")
        else:
            self._say(f"this machine writes it slower than the robot makes it, and is {behind} behind: record smaller "
                      "pictures, or to a faster disk")

    def end(self, success: Any = None, name: Any = None, another: bool = False) -> None:
        """end_episode(name, success=): the robot's episode is over - but where the name is `another`'s, which act() was
        given and which the robot is no longer in. Never raises."""
        if another:
            if success is not None:
                _log.warning("end_episode(%r, success=%r): the robot is in another episode by now, and the recording "
                             "goes on with its steps as one, without this label: end an episode before act() names the "
                             "next one", name, success)
            return
        if isinstance(name, bool):
            _log.warning("end_episode(%r): an episode's label is success=%r, and this one is kept without a label",
                         name, name)
        with self._wake:
            self._unmoved()
            episode, self._episode, self._acted = self._episode, None, False
            answered, self.answered = self.answered, _Answered()
            if episode is None or episode.lost:
                return
            if success is None and self._labelled:
                self._forget(episode)
                return
            if not (success is None or isinstance(success, (bool, np.bool_))):
                _log.warning("end_episode(success=%.40r): an episode's label is True or False, and this one is kept "
                             "without a label", success)
                success = None
            self._queue.append((episode, _End(success, answered), time.monotonic()))
            self._wake.notify()

    def stats(self) -> Dict[str, int]:
        with self._wake:
            return dict(self._kept)

    def close(self) -> None:
        """The episode under way kept without a label, what waits written, and the folder let go. Never raises."""
        with self._wake:
            self._unmoved()
            if not self.begun:
                return
            self.end()
            nothing = self._moved and not self._given and not self._closing
            self._closing = True
            self._wake.notify()
        if nothing:
            _log.warning("nothing is recorded in %s: an episode begins with act(), or with a step a person drives, "
                         "move(step, intervention=True), and none of the steps this program moved was in one",
                         self.folder)


        if not self._over.wait(_SOON_S):
            _log.warning("the last episode is still being written to %s: this waits for it, %g s at most, and a "
                         "program stopped before then loses it", self.folder, _END_S)
            self._over.wait(_END_S - _SOON_S)
        _OPEN.discard(self)
        if not self._over.is_set():
            _log.warning("the last episode was still being written to %s after %g s, and may not be kept", self.folder,
                         _END_S)

    def _unmoved(self) -> None:
        """Under _wake, as an episode ends: said at the first of them, and once, where the program asks for answers and
        writes the motors itself. Nothing of a day of that would be there."""
        if self.answered.versions and not self._given:
            self._given = True
            _log.warning("nothing is recorded in %s: an episode is the steps given to policy.move(step), which writes "
                         "them by connect(move=) and records them, and this one had none: give it each step in place "
                         "of writing the motors yourself", self.folder)

    def _lose(self, episode: _Episode) -> None:
        """Under _wake: nothing more of `episode` is written, and what waits of it is let go."""
        self._kept["lost"] += 1
        self._forget(episode)

    def _forget(self, episode: _Episode) -> None:
        episode.lost = True
        self._queue = deque(waits for waits in self._queue if waits[0] is not episode)
        self._waiting = sum(waits[1].size for waits in self._queue)

    def _say(self, why: str) -> None:
        self.why = why
        _log.warning("the recording in %s does not keep this episode: %s. The robot goes on, and recording begins "
                     "again with its next episode", self.folder, why)


    def _run(self) -> None:
        while True:
            with self._wake:
                while not self._queue and not self._closing:
                    self._ending = False
                    self._wake.wait()
                if not self._queue:
                    break
                episode, what, _ = self._queue.popleft()
                self._waiting -= what.size
                self._ending |= isinstance(what, _End)
            try:
                if self._in is not None and self._in is not episode:
                    self._let_go()
                self._write(episode, what)
            except Exception as exc:
                self._let_go()
                with self._wake:
                    said = episode.lost
                    if not said:
                        self._lose(episode)
                if not said:
                    self._say(str(exc) if isinstance(exc, SequencesError) else _raised(exc))
        self._let_go()
        self._over.set()

    def _write(self, episode: _Episode, what: Any) -> None:
        if self._writer is None:
            self._writer = self._open()
        self._in = episode
        if isinstance(what, _Step):
            person = what.intervention
            if not isinstance(person, (bool, np.bool_, int, np.integer)):
                raise InvalidRequest(f"a step of it came with intervention={person!r:.40}, which is True for one a "
                                     "person drove and False for one of the policy's")
            self._writer.add(_holds(what.seen), self._row(what.action), at=what.at, intervention=bool(person))
            self._tell(what.seen, what.action)
            return
        before = self._writer.frames
        said = _which.row(what.answered.versions)

        said["policy"] = said["policy"] or self._policy
        number = self._writer.end_episode(what.success, **{name: said[name] for name in self._says})
        self._in = None
        with self._wake:
            self._kept["episodes"] += 1
            self._kept["frames"] += self._writer.frames - before
        _log.info("episode %d of %s: %d steps, success %s", number, self.folder, self._writer.frames - before,
                  what.success)
        if _which.changed(what.answered.versions):
            _log.warning("episode %d of %s was answered by more than one version of the policy: its row of "
                         "meta/episodes says each, in their order", number, self.folder)

    def _open(self) -> Any:
        from ..engine.lerobot_writer import Writer

        info = self._meta("info.json")
        capture = self._meta("capture.json") if info else {}
        if info and "intervention" not in info.get("features", ()):
            raise InvalidRequest(f"{self.folder} holds a dataset that connect(record=) did not record: name another "
                                 "folder")
        name = None if self._arm is None else self._arm.name
        if info and capture.get("arm") != name:
            theirs, ours = (f"the arm {arm}" if arm else "no arm" for arm in (capture.get("arm"), name))
            raise InvalidRequest(f"{self.folder} was recorded with {theirs} and this robot runs {ours}, which is in "
                                 "other units: name another folder")
        self._keys = [tuple(keys) for keys in capture.get("action", ())]
        writer = Writer(self.folder, fps=self._hz, about=None if self._arm is None else {"arm": name},
                        robot_io=self._robot_io)
        self._says = [each for each in _which.FIELDS if writer.takes(each)]
        if len(self._says) < len(_which.FIELDS) and not self._told:
            _log.warning("%s was begun without the version of the policy that answers an episode, and goes on without "
                         "its %s: name another folder to have it", self.folder,
                         ", ".join(each for each in _which.FIELDS if each not in self._says))
        if self._arm is not None:

            used = writer.about.setdefault("arm_sha256", [])
            if used[-1:] != [self._arm.sha256]:
                used.append(self._arm.sha256)
        return writer

    def _tell(self, seen: Any, action: Any) -> None:
        """Say, once, what the dataset has no place for: an observation's text but the robot's instruction, as it comes,
        and what of a step is no number."""
        kept = self._writer.asked_at
        left = [path for path in _texts(seen) if path != kept and path not in self._left] if self._tells else []
        if left:
            self._tells -= 1
            self._left.update(left)
            _log.warning("the recording in %s does not keep %s: a dataset holds one text, the robot's instruction, "
                         "under a key named prompt, task or instruction%s", self.folder, ", ".join(map(_name, left)),
                         f", and here that is {_name(kept)}" if kept else "")
        if self._told:
            return
        self._told = True
        left = [_name(path) for path, value in _leaves(action) if not (_number(value) or isinstance(value, bool))]
        if left:
            _log.warning("the recording in %s does not keep %s of a step, which is no number: a policy trained on it "
                         "learns to answer the others alone", self.folder, ", ".join(left))

    def _let_go(self) -> None:
        """The writer closed, with the steps it holds of an episode that is not kept."""
        writer, self._writer, self._in = self._writer, None, None
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                _log.debug("closing %s raised %s", self.folder, _raised(exc))

    def _row(self, action: Any) -> List[float]:
        """The numbers of a step, a dict's by their keys in the order the folder's first step had them."""
        numbers = _numbers_in(action)
        if not numbers:
            raise InvalidRequest("a step of it holds no number, which is what a policy is trained to answer: give "
                                 "move() steps of numbers, or of True and False")
        if not isinstance(action, Mapping):
            return list(numbers.values())
        if not self._keys:
            its = [(name,) for name in ((self._robot_io or {}).get("action") or {}).get("names") or ()]
            self._keys = self._writer.about["action"] = its if set(its) == set(numbers) else list(numbers)
        if set(self._keys) != set(numbers):
            now, before = (", ".join(map(_name, keys)) for keys in (numbers, self._keys))
            raise InvalidRequest(f"the step has {now}, and those before it {before}: every step of a dataset holds the "
                                 "same")
        return [numbers[keys] for keys in self._keys]

    def _meta(self, name: str) -> dict:
        path = self.folder / "meta" / name
        return json.loads(path.read_text()) if path.is_file() else {}




_OPEN: Set[Recording] = set()


def _end_all(reason: str) -> None:
    began = time.monotonic()
    for recording in list(_OPEN):
        recording.close()
    _seat.longer(time.monotonic() - began)


_seat.on_ending(_end_all)
atexit.register(_end_all, "exit")


def _copied(value: Any) -> Any:
    """`value` with arrays of its own: what the robot's code fills or moves next is not what was seen."""
    if isinstance(value, np.ndarray):


        way = (..., *(slice(None, None, -1 if stride < 0 else 1) for stride in value.strides))
        return value[way].copy()[way]
    if isinstance(value, _Marked):
        return type(value)(_copied(value.value))
    if isinstance(value, dict):
        out = copy.copy(value)
        for key, item in value.items():
            out[key] = _copied(item)
        return out
    if isinstance(value, tuple):
        items = [_copied(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return [_copied(item) for item in value] if isinstance(value, list) else value


def _size(value: Any) -> int:
    """The bytes of an observation's arrays."""
    if isinstance(value, _Marked):
        value = value.value
    if isinstance(value, (Mapping, list, tuple)):
        return sum(map(_size, value.values() if isinstance(value, Mapping) else value))
    return getattr(value, "nbytes", 0)


def _texts(value: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Any, ...]]:
    """Where an observation holds text."""
    if isinstance(value, str) and value.strip():
        yield path
    elif isinstance(value, (Mapping, list, tuple)):
        for key, item in value.items() if isinstance(value, Mapping) else enumerate(value):
            yield from _texts(item, (*path, key))


def _holds(value: Any, path: Tuple[Any, ...] = ()) -> Any:
    """An observation as a dataset holds it: what a marker marks alone. InvalidRequest, naming it, for what none can."""
    if isinstance(value, _Marked):
        value = value.value
    if isinstance(value, Mapping):
        return {key: _holds(item, (*path, key)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_holds(item, (*path, index)) for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, bool, int, float, np.generic)):
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return value
    kind = f"an array of {value.dtype}" if isinstance(value, np.ndarray) else type(value).__name__
    raise InvalidRequest(f"{_name(path)} is {kind}, and a dataset holds numbers, arrays of them, pictures as uint8 "
                         "arrays, and the instruction: hand it on as one of those from observe='s function")
