"""
The arm that records by itself: what it lays down somewhere it picks up there as people did, and that is one recording more.

In one sentence: somebody gives one thing into its hand (_handed) → it lays that down where it missed today, lets go, and is back at its
start (practise.Taught.lays) → it does the job there as its recordings do, each step of it kept (Taught.job, _along) → it has it in its
hand again, over its place, and lays it down somewhere else; until there are as many as were asked for, or something stops it.
A Universal Robots arm puts it into its tray each time, and takes it out of there for the next (_fetches): a tray is flat, and nobody
recorded for it how to let go.

WHY it looks for nothing: it knows where it laid it.
WHY nothing answers for it, and nothing is billed: each goal is one of the recordings', a little beside where they had it. It goes no
faster than they did, and all that stops a policy stops it: a key, a camera that sends nothing (loop.Drive). And a hand: the recordings
have where the arm is, row for row, with nobody at it (_off).
WHY one is kept whole or not at all: where it closed on nothing, lost it or was held back, that is what would be learned.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import re
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from seq.run import alone, command, recorded_places
from seq.run.by_itself import _ANY, BROKE, FEELS_S
from seq.run.cameras import light
from seq.run.keys import CTRL_C, ENTER, about, counts_down
from seq.run.loop import _BEHIND, _EASE_S, ARM, DARK, HELD, LOCKED, TAKEN, Stopped, _Stop
from seq.run.practise import Missed, Way
from seq.run.robot import Lost
from seq.run.ur import OFF
from seq.run.ur_here import GONE

if TYPE_CHECKING:
    from seq.run.practise import Spot, Square, Taught
    from seq.run.robot import Picture


LOST, STUCK, CAMERA, POWER, ROBOT, DISK, HOT, KEY, ASLEEP = (
    "lost", "stuck", "camera", "power", "robot", "disk", "hot", "key", "asleep")

TWICE = 2
COUNTS_S = 3.0
STOOD_S = 3.0
_SHUTS_S, _SETTLES_S = 1.0, 0.5
_WRITES_S = 30.0
_DRAWS_S = 0.5



_AGO_S, _AHEAD_S = 0.33, 0.1
_JOB, _ELSE, _BETWEEN = (0.03, 10.0), (0.05, 12.0), 8





_JOB_SLOW, _ELSE_SLOW, _FEELS_S, _FOLDED = (0.015, 5.0), (0.0125, 5.0), 0.5, 35.0




_DARK, _DARK_S, _DIMMER, _BLACK = 0.4, 0.3, 0.85, 0.1
_STAYS_S, _STAYS, _STILL = 0.25, 4, 2.0


class Recorded(NamedTuple):
    """What came of one records()."""

    kept: int
    of: int
    why: Optional[str]
    holding: bool
    folder: Optional[Path]
    stopped: Optional[Stopped]
    recording_id: str


class Left(NamedTuple):
    """The last ones recorded for a policy here, all in all."""

    recording_id: str
    kept: int
    of: int
    folder: Path
    done: Optional["Told"] = None


class Told(NamedTuple):
    """What its owner is told as it waits for somebody, or is done."""

    recording_id: str
    event_id: str
    kept: int
    of: int
    why: Optional[str]
    holding: bool
    arm: str
    at: datetime
    folder: str


def records(run: Any, taught: "Taught", missed: Sequence[Missed], many: int = 30, tell: Callable[[Told], None] = lambda told: None,
            then: str = "", recording_id: str = "") -> Recorded:
    """`run`, a command._Run whose arm stands at its start with nothing in its hand: `many` more recordings of its job, done as `taught`
    has it, where it `missed` first. `tell`: on a thread of its own, whatever it does. `then`: what becomes of them, for the screen.
    `recording_id`: of those that these are more of."""
    its = _Records(run, taught, many, tell, then, recording_id)
    try:
        return its.through(missed)
    finally:
        run.alone.nobody = False
        its.tries.close()


def left(run: Any) -> Optional[Left]:
    """What was recorded last for this policy on this computer, also where the power went meanwhile; None: nothing was."""
    said = run.answers.said.get("recording")
    with contextlib.suppress(KeyError, TypeError, ValueError):
        at, done = Path.home() / said["folder"], said.get("done")
        if at.is_dir():
            return Left(str(said["id"]), _count(at), int(said["of"]), at,
                        done and Told(**{**done, "at": datetime.fromisoformat(done["at"])}))
    return None


def missed_poses(run: Any) -> List[Missed]:
    """Where its arm was each time that its gripper shut on nothing, the last ones first."""
    shift = run.alone.shift
    return [] if shift is None else [Missed(*each) for each in shift.watch.missed[::-1]]


class _Over(Exception):
    """It records no more, for now."""

    def __init__(self, why: str, stopped: Optional[Stopped] = None) -> None:
        super().__init__(why)
        self.why, self.stopped = why, stopped


class _Records:
    def __init__(self, run: Any, taught: "Taught", many: int, tell: Callable[[Told], None], then: str, recording_id: str) -> None:
        self.run, self.taught, self.many, self.then = run, taught, many, then
        self._tell = tell
        said, name = run.answers.said.get("recording") or {}, run.needs.policy
        goes_on = bool(recording_id) and said.get("id") == recording_id
        self.id = recording_id or str(uuid.uuid4())
        self.at = Path.home() / said["folder"] if goes_on else _folder(name)
        self.before = _count(self.at) if goes_on else 0
        self.of = self.before + many
        run.answers.keep(recording={"id": self.id, "of": self.of, "folder": self.at.name})
        self.tries = run.tries.beside(self.at)
        self.kept = 0
        self._lost = 0
        self._grip = np.array(["gripper" in joint for joint in run.arm.names])
        self._been = np.empty((0, len(self._grip)))
        self._hers = {camera.key: min(map(light, run.samples.get(camera.key, ())), default=0.0) for camera in run.needs.cameras
                        if not camera.on_the_arm}
        self._dim_since: Optional[float] = None
        self._felt: Tuple[Optional[float], float] = None, 0.0
        self._told_s = 0.0
        self._drawn, self._round_s = 0.0, taught.round_s
        self._missed: Sequence[Missed] = ()
        self._spots: Deque["Spot"] = deque()
        self._did: List["Spot"] = []

    def through(self, missed: Sequence[Missed]) -> Recorded:
        run, broke = self.run, False
        why: Optional[str] = None
        stopped: Optional[Stopped] = None
        try:
            self.tries.go(None)
            self._all(missed)
        except _Over as over:
            why, stopped = over.why, over.stopped
        except Lost as lost:
            stopped = Stopped.by(lost)
            why = self._why(stopped)
        except Exception:
            traceback.print_exc()
            why, broke = ROBOT, True
            run.screen.ring()
            self._says(BROKE)
            stopped = run.alone.puts_down() if run.ur is None else None
        holding = False
        with contextlib.suppress(Exception):
            holding = (stopped is not None or broke and run.up is not False) and self._has()
        self.tries.over(None)
        self.tries.close()
        self.kept = max(0, _count(self.at) - self.before)
        if broke:
            kept = self.before + self.kept
            run.screen.say(*[f"       What it recorded is kept: {kept} of {self.of}."] * bool(kept), *run.whose(),
                           f"       To go on recording:  {run.again}")
        self._tells(why, holding)
        return Recorded(self.kept, self.many, why, holding, self.at if self.at.is_dir() else None, stopped, self.id)

    def _all(self, missed: Sequence[Missed]) -> None:
        run, taught, brakes, right = self.run, self.taught, self.run.ur is not None, False
        if not self.tries.takes():
            self._full(self.tries.not_kept())
        self._missed, self._did = missed, self._done()
        taught.even = bool(run.answers.said.get("even"))
        self._chooses()
        self._handed(first=True)
        while True:
            if not self._spots:
                self._chooses()
            spot = self._spots.popleft()
            square = taught.square(spot)
            self._squares(lambda turn=0.0: taught.lays(spot, turn), square)
            spot = square.spot
            if run.alone.warm():
                self._cools()
            self._sees()
            if not self._does(spot):
                self._lost_it()
                self._handed()
                continue
            if brakes:
                self._along(taught.lets_go(), kept=True)
            if not right and self.many - self.kept > 1:
                right = self._right()
                if right or not brakes:
                    self._counts()
                if not right:
                    self.tries.over(None)
                    if not brakes:
                        self._along(taught.lets_go())
                    self._handed(first=True)
                    continue
                run.alone.nobody = True
            self._did.append(spot)
            self._keeps()
            if self.kept >= self.many:
                break
            if brakes and not self._fetches():
                self._lost_it()
                self._handed()
        if not brakes:
            self._along(taught.lets_go())

    def _chooses(self) -> None:
        """Where it goes next, instead of what it had yet to go to."""
        taught = self.taught
        self._spots = deque(taught.choose(self._missed, self.many - self.kept, np.random.default_rng(), self._did) or taught.spots)

    def _done(self) -> List["Spot"]:
        """Where it recorded some by itself before: they are as many places that it need not go to again."""
        name, out = self.run.needs.policy, []
        for at in sorted(Path.home().glob(f"{name}-by-itself*")):
            if re.fullmatch(r"-by-itself(-\d+)?", at.name[len(name):]) and _count(at):
                try:
                    out += self.taught.been(recorded_places.episodes(at, self.run.needs, self.run.arm))
                except Exception:
                    traceback.print_exc()
        return out

    def _squares(self, way_of: Callable[..., Way], square: "Square") -> None:
        """Along that way; before it goes on from where the thing stands on the table in its hand, that is square between its fingers."""
        way = way_of()
        if way.asks is not None:
            self._along(_part(way, 0, way.asks))
            while (turns := square.held(self._open())) is not None:
                self._along(turns)
            way = way_of(square.turn)
        self._along(_part(way, way.asks or 0, None))

    def _fetches(self) -> bool:
        """The thing out of the tray again, from where it was just let go of there, and square between its fingers: whether it has it, over
        its place. Else it stands at its start."""
        for _ in range(TWICE):
            self._squares(self.taught.fetches, self.taught.square())
            if self._whole():
                return True
            if self._has():
                self._along(self.taught.lets_go())
            else:
                self._empty()
        return False

    def _does(self, spot: "Spot") -> bool:
        """The job done there, whatever it closes on: whether it has that in its hand over its place. Else it stands at its start."""
        for _ in range(TWICE):
            self._along(self.taught.job(spot), kept=True)
            if self._whole():
                return True
            self.tries.over(None)
            if self._has():
                self._along(self.taught.lays(spot))
            else:
                self._empty()
        return False

    def _empty(self) -> None:
        """Back to its start from over its place, nothing in its hand. WHY one with brakes opens it up there: that way goes down into its tray
        first, and shut it would come down on what it did not get hold of."""
        way = self.taught.lets_go()
        if self.run.ur is not None:
            self._grips(way.goals[0], way.goals[-1], way.reads[0])
            way = way._replace(goals=np.where(self._grip, way.goals[-1], way.goals))
        self._along(way)

    def _keeps(self) -> None:
        """The last one is whole, and this disk has it once its thread wrote it."""
        self.tries.shown()
        self.kept += 1
        if self.kept == self.many:
            until = time.monotonic() + _WRITES_S
            while self.tries.written() < self.kept and self.tries.takes() and time.monotonic() < until:
                time.sleep(0.05)
        why = self.tries.not_kept()
        if why is None:
            self._lost = 0
            return
        self.kept, self._lost = self.kept - 1, self._lost + 1
        if self._lost < TWICE and self.tries.takes():
            print(f"one is not kept: {why}", file=sys.stderr)
            return
        if self.run.ur is None:
            self._along(self.taught.lets_go())
        self._full(why)

    def _full(self, why: Optional[str]) -> None:
        """This disk takes no more of them: the arm is at its start, and does not go on for nothing."""
        self._says(f"Nothing more is recorded: {why or 'this computer does not take it'}.")
        raise _Over(DISK)



    def _handed(self, first: bool = False) -> None:
        """One thing in its hand, out of somebody's, and the arm over its place with that. WHY down where one was picked up in the
        recordings: it is on the table there as it was then, and is held as high up as those were. WHY counted before it goes there: at its
        start an arm stands till a key is pressed, everywhere else, and they come nearer."""
        run, brakes = self.run, self.run.ur is not None
        way = self.taught.job(self._middle_one())
        shuts = way.shuts
        assert shuts is not None
        stands, holds, reads = way.goals[max(0, shuts - 1)], way.goals[-1], way.reads[max(0, shuts - 1)]
        if first:
            run.screen.say("", "       Stay back: it goes down to where you will give it one.")
        self._counts()
        self._along(_part(way, 0, shuts))
        gives = "Lay it between its fingers. Take your hands away, then press Enter: it shuts." if brakes else (
            "Hold one between its fingers and press Enter: it closes.")
        goes = (f" It lays that one down {'where it missed' if len(self._missed) else 'somewhere'} and picks it up again. Watch this first time."
                if first else " Then it goes on.")
        while True:
            run.screen.say("", f"       It stands still now, and moves only at your Enter. {gives}{goes}", "")
            self._asked("       ")
            self._grips(stands, holds, reads)
            if self._whole():
                break
            has = self._has()
            self._grips(np.where(self._grip, holds, stands), stands, reads)
            run.screen.say(f"       {'It holds only an edge. Put the piece further between its fingers' if has else 'There is nothing between its fingers'}.")
        if not brakes and run.answers.said.get("even") is None and self._even():
            self.taught.even = True
            self._chooses()
        self._counts()
        rest = _part(way, shuts, None)
        shut = np.where(self._grip, np.minimum(rest.goals, holds), rest.goals)
        self._along(rest._replace(goals=shut))

    def _even(self) -> bool:
        """Whether it is as long as it is wide, once for each policy: then it is laid down a quarter turn from how it was picked up (Taught.even).
        WHY asked: its gripper feels how wide it is, and nothing here how long. An Enter, meant for something else, is as if it were longer."""
        run = self.run
        run.screen.say("", "       Is it longer one way than the other, like a pencil or a bar of soap?", "", "       Y   yes",
                       "       N   no, like a cube or a cup", "")
        key = self._asked("       ", "yYnN")
        if key not in ENTER:
            run.answers.keep(even=key in "nN")
        return key in "nN"

    def _middle_one(self) -> "Spot":
        """The one of the places where the recordings pick up that is nearest to the middle of them."""
        at = np.array([(spot.x, spot.y) for spot in self.taught.spots])
        return self.taught.spots[int(np.linalg.norm(at - np.median(at, axis=0), axis=1).argmin())]

    def _grips(self, stands: np.ndarray, goes: np.ndarray, reads: np.ndarray) -> None:
        """The gripper alone, from as `stands` has it to as `goes` does, and a moment more; the arm stays where it `reads` so."""
        hz = self.run.needs.hz
        share = np.append(np.linspace(0, 1, max(2, round(_SHUTS_S * hz))), np.ones(round(_SETTLES_S * hz)))[:, None]
        goals = np.where(self._grip, stands + (goes - stands) * share, stands)
        self._along(Way(goals, np.repeat(reads[None], len(goals), axis=0), None, 0), given=True)

    def _open(self) -> float:
        """How far open its gripper is, the arm at rest."""
        return float(self.run._held(alone.HELD)[1][self._grip][0])

    def _whole(self) -> bool:
        """Whether it has all of the thing between its fingers, as people had it. WHY not by a corner: laid down so, it lies elsewhere than it knows."""
        return self._has() and self.taught.whole(self._open())

    def _sees(self) -> None:
        """Whether its cameras stand as they did when it was recorded, asked before each. WHY: one that was knocked is not seen by the arm, and has all that is
        recorded from then on askew. Where they went on with one as it was (command._cameras_there), that is how it is to be."""
        from seq.run.cameras import shifted

        run, now = self.run, self.run.cameras.latest()
        dark = self._dark(now)
        if dark is not None:
            raise _Over(CAMERA, dark)
        for camera in run.needs.cameras if not run._as_they_are else ():
            if camera.on_the_arm or camera.key not in now or light(now[camera.key].image) < _DIMMER * run.lit[camera.key]:
                continue
            shift = shifted(now[camera.key].image, run.samples.get(camera.key, ()), 0)
            if shift is not None and shift.said:
                raise _Over(CAMERA, Stopped(f"the {camera.name} camera was moved: {shift.said}.", CAMERA, camera.name))

    def _dark(self, pictures: Dict[str, "Picture"]) -> Optional[Stopped]:
        """What stops it where a camera beside the arm sees too little by now. One on the arm is close to things, and dark there by itself. WHY
        by the light that this began in too, in whatever run: somebody was there then, and saw it do the first."""
        for camera in self.run.needs.cameras:
            if camera.on_the_arm or camera.key not in pictures:
                continue
            sees, hers = light(pictures[camera.key].image), self._hers[camera.key]
            began = self.run.lit.setdefault(camera.key, sees)
            if sees < _DARK * (hers if began < _BLACK * hers else min(hers or began, began)):
                return Stopped(f"it is too dark for the {camera.name} camera.", DARK, camera.name)
        return None

    def _has(self) -> bool:
        """Whether something is between its fingers, looked at now."""
        held, _ = self.run._held(getattr(self.run.arm, "HELD", alone.HELD))
        return bool(held.any())



    def _along(self, way: Way, kept: bool = False, given: bool = False) -> None:
        """The arm goes from one of its goals to the next, and stands at the last. _Over at whatever stops it. `given`: it stands, and somebody
        has their hand at its fingers."""
        drive = self.run.drive
        if not len(way.goals):
            return
        if time.monotonic() - max(drive._wrote, self._told_s) > STOOD_S:
            self._counts()
        at = drive.goal if drive.goal is not None else self.run.arm.goal()
        far = np.abs(way.goals[0] - at)[~self._grip].max() > _BEHIND
        stopped = drive.go(np.where(self._grip, at, way.goals[0])) if far else None
        been, self._been = self._been[:0] if far else self._been, self._been[:0]
        stopped = stopped or drive._until_stopped(lambda: self._goes(way, been, kept, given))
        if stopped is not None:
            raise _Over(self._why(stopped), stopped)

    def _goes(self, way: Way, been: np.ndarray, kept: bool, given: bool) -> None:
        """A row a step, as recorded; the next one only once its motors were told this one, so that a way faster than its recordings
        takes longer, and stays the way it is. `been`: the last rows of the one before. WHY only one with brakes goes as fast as people did
        where it is recorded: whoever stands beside an SO-101 stops it by pushing it, and the harder the faster it goes."""
        drive, bounds, hz = self.run.drive, self.run.drive.bounds, self.run.needs.hz
        gentle = np.minimum(bounds.slow / hz, bounds.max_step)
        fast = drive._fast if kept and self.run.ur is not None else drive._gentle
        reads, first, ago, ahead = way.reads, 0, round(_AGO_S * hz), max(1, round(_AHEAD_S * hz))
        far, near = (_JOB, _JOB_SLOW) if way.opens is None else (_ELSE, _ELSE_SLOW)
        feels, start = self.run.ur is None and not given, self.run._at_start()
        began, row, touched = time.monotonic(), 0, 0
        while row < len(way.goals):
            joints = drive._look(1 / hz)
            if joints is None:
                drive._pause(1 / hz)
                continue
            if not first:
                been = been if len(been) else joints[None]
                reads, first = np.concatenate([been, way.reads]), len(been)
            off = self._off(joints, reads[max(0, first + row - ago):first + row + ahead])
            touched = touched + 1 if _further(off, far) else 0
            folded = start is not None and np.abs(way.reads[row] - start)[~self._grip].max() < _FOLDED
            if touched == TWICE or self._feels(feels and not folded and _further(off, near)):
                self._stays(joints, way.goals[row] - way.reads[row])
                raise _Stop(Stopped("something touched it.", HELD))
            drive._held_back(joints, though_it_moves=False)
            pictures, missing = drive._pictures()
            if missing is not None:
                raise _Stop(Stopped(f"the {missing} camera sends no new picture.", CAMERA, missing))
            dark = self._dark(pictures)
            self._dim_since = None if dark is None else self._dim_since or time.monotonic()
            if dark is not None and time.monotonic() - self._dim_since >= _DARK_S:
                raise _Stop(dark)
            now, aim = time.monotonic(), drive._within(way.goals[row])
            share = min(1.0, (now - began) / _EASE_S)
            drive._towards(aim, gentle + share * (bounds.max_step - gentle), (drive._gentle + share * (fast - drive._gentle)) / hz)
            row += bool(np.abs(aim - drive.goal).max() < 1e-6)
            if kept:
                self.tries.step(now, joints, pictures, drive.goal, by_hand=True)
            self._draws(now)
            drive._pause(1 / hz)
        self._been = reads[-ago:]

    def _off(self, joints: np.ndarray, reads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """How far the arm is from each of the rows `reads` of its way: in meters, and in degrees of a joint. WHY from between them too: it goes
        slower than people did, and of few frames a second two are further apart than that."""
        points, share = self.run.drive.bounds.points, np.linspace(0, 1, _BETWEEN, endpoint=False)[:, None, None]
        reads = np.vstack([(reads[:-1] + share * np.diff(reads, axis=0)).reshape(-1, reads.shape[1]), reads[-1:]])
        away = np.linalg.norm(points(reads) - points(joints), axis=-1).reshape(len(reads), -1).max(axis=1)
        return away, np.abs(reads - joints)[:, ~self._grip].max(axis=1)

    def _feels(self, off: bool) -> bool:
        """Whether it has been `off` its way for _FEELS_S, from one way to the next too: a hand that stays in its way is pushed on that long."""
        now, (since, last) = time.monotonic(), self._felt
        since = None if not off else now if since is None or now - last > _FEELS_S else since
        self._felt = since, now
        return since is not None and now - since >= _FEELS_S

    def _stays(self, joints: np.ndarray, further: np.ndarray) -> None:
        """Told to stay where somebody has it, what it holds still in its hand: `further` than there, as it is told on its way, or it sinks by
        what it weighs. And again where they had it move on meanwhile, or it springs back as they let go. One with brakes uses them."""
        drive = self.run.drive
        for _ in range(_STAYS if self.run.ur is None else 0):
            goal = drive._within(np.where(self._grip, drive.goal, joints + further))
            drive.gate.reset(goal)
            drive._write(goal)
            until, seen = time.monotonic() + _STAYS_S, None
            while time.monotonic() < until or seen is None:
                drive._pause(1 / self.run.needs.hz)
                seen = drive._look(1 / self.run.needs.hz)
            if np.abs(seen - joints)[~self._grip].max() <= _STILL:
                return
            joints = seen

    def _why(self, stopped: Stopped) -> str:
        if stopped.what in (KEY, CAMERA):
            return stopped.what
        if stopped.what == DARK:
            return CAMERA
        if stopped.what == HELD:
            return STUCK
        if stopped.what in (ASLEEP, LOCKED):
            return ASLEEP
        if self.run.ur is not None:
            trouble = self.run.ur._trouble() if stopped.what == ARM else None
            return POWER if trouble is not None and trouble.what in (OFF, GONE) else ROBOT
        return POWER if stopped.what == ARM else ROBOT if stopped.what == TAKEN else STUCK



    def _right(self) -> bool:
        """They watched the first one: whether it looked right, or is to be done once more. The arm stands over its place meanwhile, the thing
        in its hand; one with brakes at its start, with nothing in it."""
        run, to = self.run, self.run.platform is not None and self.run.platform.mails_to
        did = "It has it again, and keeps it for the next." if run.ur is None else "It put it back, and takes it from there for the next."
        run.screen.ring()
        run.screen.say("", f"       {did} Did that look right?", "",
                       f"       Enter   yes: {self.many - self.kept - 1} more with the same one{f', {self.then}' if self.then else ''}. You can "
                       f"leave: if it drops it, it stops{' and mails you' if to else ''}",
                       "       N       no: once more", "")
        return self._asked("       ", "nN") == ENTER

    def _asked(self, prompt: str, wanted: str = "") -> str:
        """Enter, or one of `wanted`, pressed at `prompt`, however long that takes: any other key is a stop. An arm whose motors get too
        warm meanwhile does not wait."""
        run = self.run
        while (key := run._press(prompt, _ANY, FEELS_S)) == command.NOBODY:
            if run.alone.warm():
                self._cools()
        if key == CTRL_C or key not in ENTER + wanted:
            raise _Over(KEY, Stopped())
        self._told_s = time.monotonic()
        return str(key)

    def _lost_it(self) -> None:
        """At its start with nothing in its hand, and it does not know where the thing is: somebody has to give it one."""
        run = self.run
        run.screen.ring()
        self._says("It lost it. Pick it up, or take another one.")
        self._tells(LOST, False)
        self._asked("       Press Enter, and keep clear as the arm comes for it: ")

    def _counts(self) -> None:
        """The bell, and the seconds that whoever is near has before it moves. _Over at a key, or where something keeps it from that. WHY
        one with brakes waits for a key again where this computer slept meanwhile: it is moved by nothing else."""
        run = self.run
        if run.ur is None:
            came: Optional[str] = None
            while came is None:
                run.screen.ring()
                came = counts_down(run.keys, run.screen, COUNTS_S, lambda left: f"       The arm moves in {left} s. Space stops it.")
            stopped = Stopped() if came else None
        else:
            while (stopped := run.ur.kept() or run.ur.steps_back()) is not None and stopped.what == ASLEEP:
                self._asked("       Take your hands away, then press Enter: ")
        if stopped is not None:
            raise _Over(self._why(stopped), stopped)
        self._told_s = time.monotonic()

    def _cools(self) -> None:
        """Before its motors let go by themselves: down slowly with what it has in its hand, and it is over."""
        self._says(self.run.alone._warmed())
        raise _Over(HOT, self.run.alone.puts_down())

    def _draws(self, now: float) -> None:
        """The line that changes, twice a second."""
        if now - self._drawn < _DRAWS_S:
            return
        self._drawn, more = now, (self.many - self.kept) * self._round_s
        self.run.screen.live(f"       {self.before + self.kept} of {self.of} recorded{f', about {about(more)} to go' if more else ''}. "
                             "Space stops it.")

    def _says(self, line: str) -> None:
        self.run.screen.say(f"       {time.strftime('%H:%M')}   {line}")

    def _tells(self, why: Optional[str], holding: bool) -> None:
        """WHY beside: what it does with it may wait for a line that is out, and nothing here waits for that."""
        told = Told(self.id, str(uuid.uuid4()), self.before + self.kept, self.of, why, holding, _called(self.run), datetime.now().astimezone(),
                    self.at.name)
        if why is None:
            self.run.answers.keep(recording={**self.run.answers.said["recording"], "done": {**told._asdict(), "at": told.at.isoformat()}})

        def tells() -> None:
            try:
                self._tell(told)
            except Exception:
                traceback.print_exc()

        threading.Thread(target=tells, daemon=True, name="seq-run-told").start()


def _further(off: Tuple[np.ndarray, np.ndarray], line: Tuple[float, float]) -> bool:
    """Whether it is further than `line`, meters and degrees, from all of the rows that it is so far `off`."""
    return bool(np.maximum(off[0] / line[0], off[1] / line[1]).min() > 1)


def _part(way: Way, begin: int, end: Optional[int]) -> Way:
    """Those rows of it alone."""
    return way._replace(goals=way.goals[begin:end], reads=way.reads[begin:end])


def _called(run: Any) -> str:
    """The arm by its maker's name, for a mail: the first, where what it answers fits two of them."""
    return str(run.here.which).partition(" or ")[0] if run.ur is not None else "SO-101"


def _folder(policy: str) -> Path:
    """One of its own each time: what is in the account already is not sent again with it."""
    names = (f"{policy}-by-itself{f'-{n}' if n > 1 else ''}" for n in itertools.count(1))
    return next(at for name in names if not (at := Path.home() / name).exists())


def _count(at: Path) -> int:
    """How many recordings are in this folder, whole: 0 where the first never was."""
    with contextlib.suppress(OSError, ValueError, KeyError):
        return int(json.loads((at / "meta" / "info.json").read_text(encoding="utf-8"))["total_episodes"])
    return 0
