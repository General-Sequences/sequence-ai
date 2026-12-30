"""
`sequence record <name>`: the first recordings of a job, for a Universal Robots arm that has none. A hand leads it through
the job a few times, and from there on it does the job alone and records it.

In one sentence: the arm, its gripper and the cameras found as `sequence run` finds them, with no policy that says what to
look for (_its_own) → the job, in the words of who types → a hand leads the arm through it (teach.py) → what a training
would write down of that: all that holds the arm back from there on (robot_io) → Enter, and a count for whoever stands
there to step back → it does the job so many times, by itself (records.py) → the folder they are in, for the page that
trains on it.

WHY its numbers are the arm's own, degrees and percent: nothing recorded it before in others.
WHY nothing here is billed, or asks for a key of the platform: no policy answers, and what is recorded stays here.
"""
from __future__ import annotations

import itertools
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from seq.run import command, find, more, ur
from seq.run.keys import CTRL_C, ENTER, Keys, Screen
from seq.run.needs import Camera, Joints, Needs
from seq.run.robot import Halt
from seq.run.teach import FASTEST, HZ, MANY, OPEN, SHUT, Pass, Words, taught_by_hand

NAMES = (*ur.JOINTS, ur.GRIPPER)
_WORDS = ("degrees",) * 6 + ("percent",)
_SIZE = 480, 640
TABLE, WRIST = "front", "wrist"


def record(name: str, many: int = 100) -> int:
    """The command, and its exit code."""
    return command.at_the_keys(lambda screen, keys: _Record(name, many, screen, keys))


class _Record(command._Run):
    def __init__(self, name: str, many: int, screen: Screen, keys: Keys) -> None:
        super().__init__(name, None, None, screen, keys, True)
        self.again, self.many = f"sequence record {shlex.quote(name)}", many
        self.needs = _its_own(name)
        self.led = False

    def _goes(self) -> None:
        self.screen.say("", "1/4  Looking for your robot. Nothing moves.", "")
        self._find()
        shown, left, whose = self._before()
        self.led = True
        while True:
            if not shown:
                self._asks()
                taught = taught_by_hand(self, MANY)
            else:
                from seq.run.practise import Taught

                self.learned(shown, kept=True)
                taught = Taught.of(shown, self.arm, HZ)
            if not self._by_itself(taught, left, whose):
                break
            shown, left, whose = [], self.many, ""
        self.ur.over()

    def _before(self) -> Tuple[List[Pass], int, str]:
        """What a hand showed it the last time, how many are left to record with that, and whose they are, where they have it
        go on from there: the power went, or they ended it. Nothing, all of them, and nobody's, where it begins anew.

        WHY by that very arm alone: with its joints at the same angles the hand of another one is somewhere else, and may
        hit the table."""
        from seq.run.recorded_places import episodes
        from seq.run.records import left

        was, led, passes = left(self), self.answers.said.get("by_hand"), []
        if was is not None and was.kept < was.of and led and self.answers.said.get("job"):
            if led["arm"] != str(self.here.which):
                self.screen.say("", f"     {was.kept} of {was.of} recorded the last time, with another arm. Lead this one "
                                "through the job too.")
                return [], self.many, ""
            try:
                passes = episodes(Path.home() / led["folder"], self.needs, self.arm)
            except Exception as exc:
                print(f"what a hand showed it is not read: {exc}", file=sys.stderr)
        if not passes:
            return [], self.many, ""
        self.screen.say(
            "", f"     {was.kept} of {was.of} recorded the last time: {self.answers.said['job']}.",
            f"       Enter   go on: {was.of - was.kept} more, the way you led it then",
            "       N       begin anew: lead it through the job again", "")
        if self._press("       ", ENTER + "nN") != ENTER:
            return [], self.many, ""
        self.task, self.many = self.answers.said["job"], was.of
        return passes, was.of - was.kept, was.recording_id

    def _still(self) -> str:
        return super()._still() if not self.led else "" if self.up else "The arm holds still, and nothing was billed."



    def _find(self) -> None:
        from seq.run import ur_here

        self.ur = ur_here.Ur(self)
        self.ur.strange()
        self.here = self.ur.find()
        self.arm = self.here.arm
        self.cameras = self._cameras()

    def _cameras(self) -> find.Eyes:
        """What it learns to look through: a camera that sees where it works, and one on its wrist, where there is one."""
        from seq.run import cameras as eyes

        seen = eyes.look(*_SIZE, HZ)
        there = [s for s in seen if s.image is not None]
        if not there:
            broken = " ".join(f"{s.name}: {s.why}" for s in seen if s.why)
            raise Halt("It learns from what a camera sees, and this computer has none" + (
                f" that works. {broken}" if broken else ". Plug in one that sees all of where it works. A second one, on its "
                "wrist, helps it grip."))
        chosen = self._known(there) or self._chosen(there)
        self.eyes = tuple(Camera(name, name, *s.image.shape[:2]) for name, s in chosen.items())
        opened = eyes.open_cameras({name: (s, 0) for name, s in chosen.items()}, self.eyes, HZ)
        for name, s in chosen.items():
            find._keep(self.answers, name, s, 0)
        self.screen.say(f"       {'cameras':<15} " + (
            "2: one sees where it works, one is on its wrist" if WRIST in chosen else "1: it sees where it works"))
        return find.Eyes(opened)

    def _known(self, there: Sequence[Any]) -> Dict[str, Any]:
        """Those of the last time, where each is found again."""
        from seq.run import cameras as eyes

        kept = {}
        for name, said in (self.answers.said.get("cameras") or {}).items():
            image = self.answers.picture(name)
            if image is not None:
                kept[name] = eyes.Kept(where=said["where"], name=said["name"], turns=0, image=image)
        found = eyes.match(there, [Camera(name, name, *one.image.shape[:2]) for name, one in kept.items()], {}, kept).of
        return {name: taken for name, (taken, _) in found.items()} if kept and len(found) == len(kept) else {}

    def _chosen(self, there: Sequence[Any]) -> Dict[str, Any]:
        if len(there) == 1:
            return dict(zip((TABLE,), there))
        table = self._which(TABLE, "Which of these sees where it works?", there)
        if table is None:
            raise Halt("It learns from what a camera sees. Stand one so that it sees all of where it works.")
        wrist = self._which(WRIST, "Which of these is on its wrist?", [s for s in there if s is not table])
        return dict(zip((TABLE, WRIST), (table,) if wrist is None else (table, wrist)))

    def _which(self, name: str, asks: str, there: Sequence[Any]) -> Any:
        from seq.run import cameras as eyes

        at = Path.cwd() / f"{self.name}-{name}.png"
        eyes.sheet(Camera(name, name, *_SIZE), (), there).save(at)
        opened, most = find.shown(at), min(len(there), 8)
        which = self._ask([asks, f"The pictures are in {'a window that just opened, and in ' if opened else ''}{at}"],
                          [*"ABCDEFGH"[:most], "none of them"])
        return there[which] if which < most else None

    def _asks(self) -> None:
        """How it goes from here, and the job in their words: the recordings carry them, and so does what learns from them."""
        prompt, was = "     ", self.answers.said.get("job")
        self.screen.say(
            "", "     How it learns a job:", f"       You lead its arm by hand, {MANY} times.",
            f"       It does the job alone, {self.many} times, and records it. That is free.",
            "       It learns from what it recorded, in the cloud: you start that, and see first what it costs.",
            "     From then on it does the job wherever the next one lies.", "",
            "     What is the job? Type it in a few words, such as: put the lunchbox on the tray",
            *([f"     (Enter alone: {was})"] if was else []))
        while True:
            self.screen.live(prompt)
            words = " ".join(self.keys.line(lambda line: self.screen.live(prompt + line)).split()) or was
            self.screen.say(f"{prompt}{words or ''}")
            if words:
                break
        self.task = words
        self.answers.keep(job=words)



    def learned(self, passes: Sequence[Pass], kept: bool = False) -> None:
        """What a hand showed it, in place of what a policy would need: from here on the arm goes by that. `kept`: it is on
        this disk already."""
        from seq.run import ur_here
        from seq.run.tries import Tries

        model = str(self.here.which).split(" ")[0].lower()
        needs = Needs.of(self.name, robot_io(passes, model, self.eyes, self.task or ""))
        self.needs = self.ur._recorded = needs
        self.ur._lanes = ur_here.angles(needs)
        self.ur._read(True, self.arm.read()[:6])
        self.tries = Tries(self.needs, self.here.units, self.arm.names, self.answers, self.task, self.record)
        self.tries.ready()
        self.drive = self.drives(None)
        if not kept:
            self._shows(passes)

    def _shows(self, passes: Sequence[Pass]) -> None:
        """What a hand showed it, on this computer's disk as any recording is, but for pictures (there is a hand in each),
        and in a folder of its own, as nothing is to learn from those: the next time it goes on by them (_before)."""
        from sequence_ai.engine.lerobot_writer import Writer

        names = (f"{self.name}-by-hand{f'-{n}' if n > 1 else ''}" for n in itertools.count(1))
        at = next(there for name in names if not (there := Path.home() / name).exists())
        try:
            with Writer(at, fps=HZ, robot_io={**self.needs.said, "cameras": []}) as out:
                for was, goals in passes:
                    for n, (joints, goal) in enumerate(zip(was, goals)):
                        out.add({self.needs.state.key: joints.astype(np.float32)}, goal, at=n / HZ, task=self.task)
                    out.end_episode(True)
            self.answers.keep(by_hand={"folder": at.name, "arm": str(self.here.which)})
        except Exception as exc:
            print(f"what a hand showed it is not kept: {exc}", file=sys.stderr)



    def _by_itself(self, taught: Any, left: int, whose: str) -> bool:
        """So many times by itself, gone on with after each stop until they are recorded, or whoever is there ends it.
        Whether they lead it through the job again. `left`, `whose`: how many there are to record, and to what others."""
        from seq.run.records import records

        its = Words.of(self.task).thing if Words.of(self.task) != Words() else "one of them"
        self.screen.say(
            "", "3/4  Now it does it alone.",
            f"       Have {its} at hand: the arm goes to where it picks one up, and waits there for you to give it that.",
            "       Then it lays it down somewhere and does the job with it, by itself, each time in another place.",
            f"       Nobody nearer than {self.ur._reaches()} to its foot, you neither: it does not see you.",
            "       Press Enter, and step back: it beeps for 10 seconds, then it moves. Watch this first time. Space stops it.",
            *(f"       {line}" for line in self.ur.stays("the red button on its tablet this first time")), "")
        folder = None
        self._press("       Press Enter: ", ENTER)
        self.keys.no_signals()
        self.up = True
        while True:
            stopped = self.ur.kept() or self.ur.steps_back() or self._go(self._at_start())
            if stopped is None:
                told = records(self, taught, [], left, recording_id=whose)
                left, whose, folder, stopped = left - told.kept, told.recording_id, told.folder, told.stopped
            if stopped is None and left <= 0:
                break
            key = self._goes_on(stopped, left)
            if key == "2":
                self.keys.no_signals(False)
                self.up = False
                return True
            if key != "1":
                break
        if folder is not None and left < self.many:
            self._done(folder, self.many - left)
        return False

    def _goes_on(self, stopped: Any, left: int) -> str:
        """1 to go on, 2 to lead it through again, 3 to end it, once what stopped it is seen to: an arm that stopped by
        itself is seen to first."""
        if stopped is not None and stopped.lost and not self.ur.see_to(stopped):
            return "3"
        self.keys.settle()
        done, holds = self.many - left, self.ur.holds()
        said = f"Stopped: {stopped.why}" if stopped is not None and stopped.why and not stopped.lost else "Stopped."
        while True:
            self.screen.say(
                "", f"       {said} The arm holds still and does not move until you say so. {done} of {self.many} recorded.", "",
                f"       1   go on: {left} more. It beeps for 10 seconds first",
                f"       2   that is not how it goes: lead it through again, {MANY} times",
                "       3   finish: it stays as it is, and what is recorded is kept",
                "       4   open the gripper" + (": what it holds drops" if holds else ""),
                "       5   push the arm by hand: one of you keeps 5 down, another pushes", "")
            key = self._press("       ", "12345" + CTRL_C)
            if key in ("4", "5"):
                stopped = self.ur.open_gripper() if key == "4" else self.ur.push("1, and it goes on")
                if stopped.lost and not self.ur.see_to(stopped):
                    return "3"
                said, holds = "Stopped.", self.ur.holds()
                continue
            return key if key in ("1", "2") else "3"

    def _done(self, folder: Path, kept: int) -> None:
        """What is recorded, and what they do with it: the page that takes a folder."""
        opened = more.shown(folder)
        self.screen.say(
            "", f"4/4  {kept} recorded. To have it learn from them, drop the folder {folder.name}, whole, into "
            f"{command.CONSOLE}/training/new/ and press Train." + (" It is in the window that just opened." if opened else ""),
            *([] if opened else [f"    {folder}"]),
            f"     Once it has learned:  sequence run {shlex.quote(self.name)}")


def _its_own(name: str) -> Needs:
    """In place of what a policy needs, for the steps that find the arm: its own joints as far as any of them goes, and a
    gripper that something keeps from shutting all the way, which says that its greater number is open."""
    low, high = np.append(np.full(6, -360.0), SHUT), np.append(np.full(6, 360.0), OPEN)
    return Needs(policy=name, robot="", hz=HZ, mode="absolute", cameras=(),
                 state=Joints("state", NAMES, np.append(low[:6], 10.0), high, words=_WORDS),
                 action=Joints("actions", NAMES, low, high, words=_WORDS), said={"state": {}, "action": {}})


def robot_io(passes: Sequence[Pass], robot: str, cameras: Sequence[Camera], task: str) -> Dict[str, Any]:
    """What a training would write down of `passes`, had they been recorded, by the function that writes it.

    But for how fast: whoever led the arm may have been faster than it is to go where nobody holds it, and led one joint
    slowly that has further to go somewhere else. So each may go as fast as the fastest was led, and none faster than
    FASTEST; its fingertip goes a meter a second at most as it is, wherever `sequence run` moves an arm (loop._FAST)."""
    from sequence_ai.base.contract.robot_io import infer_robot_io
    from sequence_ai.engine.robot_io import statistics

    lane = {"dtype": "float32", "shape": [len(NAMES)], "names": list(NAMES), "units": list(_WORDS)}
    profile, _ = infer_robot_io({"fps": HZ, "robot_type": robot, "features": {
        "observation.state": lane, "action": {**lane, "mode": "absolute"},
        **{f"observation.images.{camera.key}": {"dtype": "video", "shape": [camera.height, camera.width, 3],
                                                "names": ["height", "width", "channels"]} for camera in cameras}}})
    said = statistics(_Led(passes, task), profile, None)
    fastest = min(max(step or 0.0 for step in said["action"]["max_step"][:6]), FASTEST / HZ)
    said["action"]["max_step"] = [fastest] * 6 + [OPEN - SHUT]
    return said


class _Led:
    """`passes` as statistics() reads the frames of a training."""

    def __init__(self, passes: Sequence[Pass], task: str) -> None:
        self._columns: Mapping[Tuple[str], np.ndarray] = {
            ("state",): np.concatenate([was for was, _ in passes]).astype(np.float32),
            ("actions",): np.concatenate([goal for _, goal in passes]).astype(np.float32)}
        self.episode = np.repeat(np.arange(len(passes)), [len(was) for was, _ in passes])
        self._task_index, self.tasks = np.zeros(len(self.episode), int), {0: task}

    def __len__(self) -> int:
        return len(self.episode)

    def columns(self) -> Mapping[Tuple[str], np.ndarray]:
        return self._columns

