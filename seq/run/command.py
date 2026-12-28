"""
`sequence run <name>`: what the person at the arm sees, from the line they paste to the arm lying down again.

In one sentence: the arm and the cameras found, with nothing billed (find.py) → the policy's GPU, and one answer from
what its cameras see now, with nothing moved → Enter: the arm takes its own weight and goes slowly to where the
recordings begin → Enter: the policy works it, until a key, or anything lost on the way, stops it where it is → a number
says what next, and every way out but one leads the arm down slowly before its motors are off.

WHY one Enter does one thing: whoever types this has had an arm drop, or close on a finger. What a key does is said
before it is pressed, and what stops the arm is any key at all. The screen names Space: with a Chinese or a Japanese
input method on, a letter is held back until its word is chosen, and does not get here.
"""
from __future__ import annotations

import contextlib
import difflib
import os
import shlex
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from seq.run import find, kept
from seq.run.keys import CTRL_C, ENTER, Keys, Screen
from seq.run.needs import Needs
from seq.run.platform import Bill, Platform
from seq.run.robot import Arm, Halt, Lost

CONSOLE = "https://app.generalsequences.com"
NUMBERS = "123456789"
ALONE_S = 300.0
HOLD = "       Hold the arm with your hand, then press 9 again: "


def run(name: str, task: Optional[str] = None, base_url: Optional[str] = None) -> int:
    """The command, and its exit code."""
    screen = Screen()
    try:
        with Keys() as keys:
            here = _Run(name, task, base_url, screen, keys)
            with screen.aside(here.answers.log):
                return here.through()
    except Halt as halt:
        screen.say("", *halt.lines, "")
        return 1


class _Run:
    def __init__(self, name: str, task: Optional[str], base_url: Optional[str], screen: Screen, keys: Keys) -> None:
        self.name, self.task, self.base_url, self.screen, self.keys = name, task, base_url, screen, keys
        self.again = f"sequence run {shlex.quote(name)}"
        self.answers = kept.Answers(name)
        self.platform: Optional[Platform] = None
        self.needs: Needs = None
        self.samples: Dict[str, List[np.ndarray]] = {}
        self.here: Any = None
        self.arm: Optional[Arm] = None
        self.cameras: Optional[find.Eyes] = None
        self.drive: Any = None
        self.price: Any = None
        self.bill: Optional[Bill] = None
        self.up: Optional[bool] = False
        self.rest: Optional[np.ndarray] = None
        self._as_they_are = False
        self._shown, self._doing = 0.0, ""

    def through(self) -> int:
        try:
            self._know()
            self.screen.say("", "1/4  Looking for your robot. Nothing moves.", "")
            self._find()
            if not self.up or self._taken_over():
                self._start()
                self.screen.say("", "     Now set the table up as it was when you recorded, and take your hands away.")
                self._until_down(self._begin())
            code = 0
        except (Halt, Lost) as end:
            again = f"When it is done:  {self.again}" if self.again and not self.up else ""
            last = " ".join(said for said in (self._still(), again) if said)
            self.screen.say("", *(end.lines if isinstance(end, Halt) else [f"Stopped: {end}"]),
                            *(["", last] if last else []))
            code = 1
        except KeyboardInterrupt:
            self.screen.say("", self._still())
            code = 130
        finally:
            self._close()
        return code

    def _still(self) -> str:
        """What a stop before the arm took its weight left as it was."""
        if self.up is not False or self.rest is not None:
            return ""
        billed = self.bill is not None and self.bill.billed
        return "The arm has not moved" + ("." if billed else " and nothing was billed.")

    def _holds(self) -> Optional[bool]:
        """Whether the arm holds itself up, by its own word: a hand lets go of one that is said to. None where it says
        nothing any more."""
        try:
            return not self.arm.loose()
        except Lost:
            return None



    def _ask(self, lines: Sequence[str], answers: Sequence[str]) -> int:
        """Which of `answers`, a key each: a letter where they are letters, else a number."""
        lettered = answers[0] == "A"
        keys = [a.lower() if lettered and len(a) == 1 else "n" if lettered else str(i + 1)
                for i, a in enumerate(answers)]
        self.screen.say("", *(f"     {line}" for line in lines), "")
        if lettered:
            self.screen.live(f"     {', '.join(a for a in answers if len(a) == 1)}, or N for none of them: ")
        else:
            self.screen.say(*(f"       {key}   {answer}" for key, answer in zip(keys, answers)), "")
            self.screen.live("     ")
        came = self.keys.ask("".join(keys) + "".join(keys).upper())
        assert came is not None
        self.screen.say(f"     {came.upper()}", "")
        return keys.index(came.lower())

    def _press(self, prompt: str, wanted: str) -> Optional[str]:
        """The key pressed at `prompt`. After ALONE_S with none its GPU is given back, once, and the wait goes on: an
        arm that holds itself up is not moved by anybody's absence."""
        self.screen.live(prompt)
        came = self.keys.ask(wanted, ALONE_S if self.drive.policy is not None else None)
        if came is None:
            self._give_back()
            on = self.price.idle_s
            self.screen.say(prompt, "", "     Nobody pressed a key for 5 minutes, so its GPU was given back" + (
                            f". It turns itself off in {_about(on)}, and waiting costs nothing after that." if on else
                            ", and waiting costs nothing now."), *self._warm())
            self.screen.live(prompt)
            came = self.keys.ask(wanted)
        self.screen.say(prompt + ("" if came in (ENTER, CTRL_C) else str(came)))
        return came

    def _warm(self) -> List[str]:
        """What an arm that holds itself up for long does to its motors. Said only: nothing here moves it."""
        heat = self.arm.heat() if self.up and self.arm is not None else None
        if heat is None:
            return []
        name, now, most = heat
        return [f"     Holding still, its motors get warm: {name} is at {now} C now. Near {most} C they can let go,",
                "     and the arm drops. " + (f"Press {self._down()} before you leave it." if self._down() else
                                             "Do not leave it like this.")]

    def _down(self) -> Optional[str]:
        """The key of the menu that brings the arm down slowly, where one does."""
        return "3" if self.rest is not None or self._at_start() is not None else None



    def _know(self) -> None:
        """What the policy reads and answers, with the key of the environment, one kept here, or one asked for."""
        from sequence_ai.errors import AuthError, NotFound, PermissionDenied, SequencesError

        given = os.environ.get("SEQUENCES_API_KEY")
        keys = ([given] if given else []) + [k for k in kept.keys(self.name, self.base_url) if k != given]
        said = ""
        while True:
            key = keys.pop(0) if keys else self._key(said)
            try:
                self.platform = Platform(key, self.base_url)
                needs, self.price = self.platform.of(self.name)
                break
            except AuthError:
                said = "The platform does not know this key."
            except PermissionDenied as exc:
                only = [str(name) for name in exc.details.get("policies") or ()]
                if not only:
                    raise Halt(exc.message, f"Make another one on {CONSOLE}/keys/") from None
                said = f"This key runs only: {', '.join(only)}."
                if self._meant(only):
                    raise Halt(said) from None
            except NotFound:
                raise Halt(self._no_such()) from None
            except SequencesError as exc:
                raise Halt(*self._words(exc)) from None
        kept.keep_key(key, self.name, self.base_url)
        if needs is None:
            raise Halt(f"{self.name} does not say yet what robot it is for. If it is still being made ready, its page "
                       f"says so: {CONSOLE}/", "One that was not trained from recordings never says it, and sequence "
                       "run cannot run it.")
        self.needs = needs

    def _key(self, said: str) -> str:
        self.screen.say(*([said] if said else []), f"Copy your key from {CONSOLE}/keys/ and paste it here. "
                        "It is kept on this computer, and nothing is shown as you paste.")
        self.screen.live("Key: ")
        key = self.keys.line()
        self.screen.say("Key: got it")
        return key

    def _no_such(self) -> str:
        assert self.platform is not None
        names = self.platform.names()
        if not self._meant(names or ()):
            self.again = ""
        if names is None:
            return f"There is no {self.name} in this account. Its name is on {CONSOLE}/"
        have = f". You have: {', '.join(names)}." if names else ", and no other policy yet."
        return f"You have no {self.name}{have}"

    def _meant(self, names: Sequence[str]) -> bool:
        """Whether one of `names` is this one typed wrong: the line to type once it is done then names that one."""
        near = difflib.get_close_matches(self.name, names, 1)
        if near:
            self.again = f"sequence run {shlex.quote(near[0])}"
        return bool(near)

    def _find(self) -> None:
        from seq.run import arms, program
        from seq.run.loop import Drive

        kind = arms.kind_of(self.needs.robot, self.needs.action.names)
        its = f": {self.needs.robot}" if self.needs.robot else ""
        why = self.needs.strange() if kind else f"sequence run cannot drive this robot yet{its}."
        if why:
            self.again = ""
            raise Halt(*program.write(self.needs, Path.cwd(), why, self.platform.samples(self.needs),
                                      self.price.said()))
        lerobot = find.lerobot_of(self.again)
        self.task = self._words_for()
        self.samples = self.platform.samples(self.needs)
        self.here = find.arm_of(lerobot, kind, self.needs, self.answers, self._ask, self.screen.say)
        self.arm = self.here.arm
        self.up = not self.arm.loose()
        self.rest = kept.rest(self.here.which) if self.up else None
        self.cameras = find.cameras_of(self.needs, self.samples, self.answers, self._ask, self.screen.say)

        self.drive = Drive(self.needs, self.arm, self.cameras, None, self.task, self.keys.pressed, self._moving,
                           self.keys.locked)

    def _words_for(self) -> Optional[str]:
        """What it is told to do: --task's words, else the recordings'."""
        needs = self.needs
        if needs.task_key is None:
            if self.task:
                raise Halt(f"{self.name} was trained with no words to do anything by: leave out --task.")
            return None
        if self.task or len(needs.tasks) == 1:
            return self.task or needs.tasks[0]
        if not needs.tasks:
            raise Halt(f'Your recordings say nowhere what the arm does. Say it:  {self.again} --task "..."')
        return needs.tasks[self._ask(["What should it do?"], needs.tasks[:9])]



    def _start(self) -> None:
        """Its GPU, waited for, and one answer of the policy to what its cameras see now. Halt for whatever keeps it."""
        from sequence_ai.errors import SequencesError

        assert self.platform is not None
        began, ahead = time.time(), [None]
        try:
            self.bill = bill = self.bill or Bill(self.price)
            self.screen.say("", ("     " if self.up else "2/4  ")
                            + f"Starting its GPU, {bill.price.said()}. Nothing moves.", "")
            self.drive.policy = policy = self.platform.connect(
                self.name, lambda position: ahead.__setitem__(0, position))
            try:
                self._wait(policy, began, ahead)
            finally:
                self._billed(began)
        except SequencesError as exc:
            self._give_back()
            raise Halt(*self._words(exc)) from None
        except Lost as lost:
            self._give_back()
            raise Halt(str(lost)[:1].upper() + str(lost)[1:]) from None
        except BaseException:
            self._give_back()
            raise
        self.screen.say(f"       ready after {_long(time.time() - began)}. It has looked through your cameras and "
                        "knows its first move.")

    def _billed(self, began: float) -> None:
        """The bill begun, once a GPU is on: one that never came costs nothing."""
        from sequence_ai.errors import SequencesError

        with contextlib.suppress(SequencesError):
            on = self.platform.on_since(self.name, began)
            if on is not None and self.bill is not None:
                self.bill.on(on)

    def _wait(self, policy: Any, began: float, ahead: List[Optional[int]]) -> None:
        """Until it has answered once, the seconds counted on the screen; Ctrl-C ends the wait."""
        failed: List[BaseException] = []

        def wait() -> None:
            try:
                policy.wait_until_ready()
                self.drive.ask()
            except BaseException as exc:
                failed.append(exc)

        waiting = threading.Thread(target=wait, daemon=True, name="seq-run-wait")
        waiting.start()
        try:
            while waiting.is_alive():
                place = f", {ahead[0]} ahead of you in line" if ahead[0] else ""
                self.screen.live(f"       starting ... {_clock(time.time() - began)}{place}")
                waiting.join(0.2)
                if CTRL_C in self.keys.came():
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            policy.interrupt()
            waiting.join(1)
            raise
        if failed:
            raise failed[0]

    def _give_back(self) -> None:
        """The connection closed. The GPU itself stays on for its idle time, and is billed for it."""
        if self.drive is None or self.drive.policy is None:
            return
        policy, self.drive.policy = self.drive.policy, None
        with contextlib.suppress(Exception):
            policy.close()
        if self.bill is not None:
            self.bill.given_back(time.time())

    def _words(self, exc: Any) -> List[str]:
        """Why its GPU could not be had, in the words of who runs the arm."""
        from sequence_ai.errors import OutOfCredit, Unavailable

        print(repr(exc), file=sys.stderr)
        if isinstance(exc, OutOfCredit):
            return [exc.message, f"Add credit: {CONSOLE}/billing/"]
        if isinstance(exc, Unavailable):
            if self.platform is not None and self.platform.answers():
                return ["Its GPU did not answer. Try again in a minute.", f"What it said is in {self.answers.log}"]
            return ["This computer does not reach the platform. Is it online?"]
        return [exc.message]



    def _taken_over(self) -> bool:
        """An arm found holding itself up - its window was closed, its computer went down: brought down with no GPU
        started, or gone on with (True)."""
        self.keys.no_signals()
        self.screen.say("", "     The arm holds itself up since last time, and does not move until you say so.",
                        *self._warm(), *(f"     {line}" for line in self.keys.stay()))
        stopped: Any = None
        while True:
            key = self._menu(stopped, first=True)
            if key == "1":
                return True
            stopped, done = self._does(key)
            if done:
                return False

    def _begin(self) -> Any:
        """The arm up, its weight its own, and at the start of its recordings: None once it is there, else what stopped
        it on the way."""
        start = self._at_start()
        if start is None:
            first = ["3/4  Press Enter, and the arm holds itself up where it is now.", "",
                     "       From then on Space stops it, or any other key: it holds still and does not drop."]
        else:
            first = ["3/4  Press Enter, and the arm goes slowly to where your recordings begin. It waits there.", "",
                     f"       It takes about {_about(self.drive.seconds_to(start))}. Space stops it, or any other key: "
                     "it holds still and does not drop."]
        stays = self.keys.stay()
        self.screen.say("", *first, "       (Pulling its plug makes it drop. Keys pressed in another window do not "
                                    "stop it.)", *([""] if stays else []), *(f"       {line}" for line in stays), "")
        if self._press("       Press Enter: ", ENTER + (CTRL_C + NUMBERS if self.up else "")) != ENTER:
            return _Stop(None)
        arm = self.arm
        assert arm is not None
        self.keys.no_signals()
        if not self.up:
            self.rest = arm.read()
            kept.keep_rest(self.here.which, self.rest)
            try:
                arm.hold()
            finally:
                self.up = self._holds()
        return self._go(start)

    def _at_start(self) -> Optional[np.ndarray]:
        """Where the recordings began, in the arm's own order."""
        begins, names = self.needs.start, self.needs.state.names
        if begins is None:
            return None
        return np.array([begins.mean[names.index(name)] for name in self.arm.names])

    def _until_down(self, stopped: Any) -> None:
        """Every turn of it, from the arm at its start (`stopped` None) or stopped before it, to the arm lying down."""
        while True:
            if stopped is None:
                self.screen.say("       It is there, holding still.")
                stopped = self._cameras_there()
            if stopped is None:
                self.screen.say("", "4/4  Press Enter, and the arm works by itself" + (
                                    f': "{self.task}".' if self.task else "."), "",
                                "       It moves no faster than you moved it in your recordings, and about as far.",
                                "       It goes on until you press a key, also when the job is done.", "")
                if self._press("       Press Enter: ", ENTER + CTRL_C + NUMBERS) == ENTER:
                    stopped = self._work()
            stopped, done = self._does(self._menu(stopped))
            if done:
                return

    def _cameras_there(self) -> Any:
        """Each camera against what it saw as the recordings began, now that the arm stands there as well: a stop where
        one is not the recordings' at all. One that was moved since has the policy miss by as much, and nothing else
        would say so."""
        from seq.run.cameras import shifted

        eyes = self.cameras
        assert eyes is not None
        if not eyes.there(self.needs, self.samples, self.answers, self._ask):
            return _Stop(find.not_there(eyes.left[0]))
        while not self._as_they_are:
            now, moved = eyes.latest(), []
            for camera in self.needs.cameras:
                known = self.samples.get(camera.key, ())
                shift = shifted(now[camera.key].image, known, 0) if camera.key in now else None
                if shift is not None and shift.said:
                    moved.append(f"       The {camera.name} camera was moved since you recorded: {shift.said}.")
            if not moved:
                break
            self.screen.say("", *moved, "", "       1   look again", "       2   go on with it as it is", "")
            self._as_they_are = self._press("       ", "12") == "2"
        return None

    def _does(self, key: str) -> Tuple[Any, bool]:
        """What a key of the menu asks for, done: what stopped it, None where the arm stands at its start, and whether
        the arm is down and all is over."""
        if key == "1":
            return self._work(), False
        if key == "2":
            return self._go(self._at_start()), False
        if key == "4":
            return self._open_gripper(), False
        stopped = self._lie_down() if key == "3" else None
        if stopped is None:
            try:
                self.arm.release()
            finally:
                self.up = self._holds()
            self.screen.say("       " + ("Lying down ... done, its" if key == "3" else "Its") + " motors are off.")
        return stopped, stopped is None

    def _menu(self, stopped: Any, first: bool = False) -> str:
        """What next, once the arm holds still. A key pressed a moment ago to stop it answers nothing here. `first`: the
        arm was found so, with no GPU on."""
        if stopped is not None and stopped.lost:
            self.up = self._holds()
            raise Halt(f"Stopped: {stopped.why}" if stopped.why else "The arm no longer answers.",
                       "It holds still as long as its motors have power, and drops without it.")
        self.keys.settle()
        why = self._why(stopped) if stopped is not None else []
        if not why and not first:
            why = ["       Stopped. The arm holds still and does not move until you say so."]
        begins = self._at_start() is not None
        lines = ["       1   " + ("go on: its GPU is started first" if first else "go on")]
        if begins and not first:
            lines.append("       2   go back slowly to where it began, and wait there")
        if self.rest is not None:
            lines.append("       3   lie down slowly, the way it lay at first, and finish")
        elif begins:
            lines.append("       3   go slowly to where your recordings begin, and turn its motors off there. Hold it "
                         "then.")
        lines += ["       4   open the gripper", "",
                  "       9   turn its motors off now. The arm drops: hold it first."]
        while True:
            self.screen.say("", *why, *([""] if why else []), *lines, "")
            key = str(self._press("       ", "".join(line.strip()[0] for line in lines if line)))
            if key != "9" or self._press(HOLD, ENTER + NUMBERS) == "9":
                return key
            why = []

    def _why(self, stopped: Any) -> List[str]:
        """What stopped it, in the words of who runs the arm. What the platform or the policy's own code said is for who
        made it: in the log."""
        from sequence_ai.errors import OutOfCredit, SequencesError, StepRefused

        error = stopped.error
        if error is None or isinstance(error, Halt):
            said = [stopped.why] if stopped.why else []
        else:
            traceback.print_exception(type(error), error, error.__traceback__)
            log = f"       What it said is in {self.answers.log}"
            if isinstance(error, OutOfCredit):
                said = [f"your balance is used up. Add credit: {CONSOLE}/billing/"]
            elif isinstance(error, StepRefused):
                said = ["it wanted a move that this arm must not make, and the arm did not make it.", log]
            elif isinstance(error, SequencesError) and error.status is None:
                said = ["its GPU does not answer. The internet is slow or gone.", log]
            else:
                said = ["it ran into an error, and gave no answer.", log,
                        f"       If it happens again, send us that file: {CONSOLE}/support/"]
        if stopped.what == "camera" and self._down():
            said.append(f"       Press {self._down()} before you touch its cable.")
        return [f"       Stopped: {said[0]}", *said[1:]] if said else []

    def _work(self) -> Any:
        try:
            while self.drive.policy is None:
                self._start()

                self.screen.say("", "     Set the table up as it was when you recorded, and take your hands away.", "")
                if self._press("       Press Enter: ", ENTER + CTRL_C + NUMBERS) != ENTER:
                    return _Stop(None)
            self.screen.live("       Working.")
            return self.drive.work()
        except Halt as halt:
            return _Stop(" ".join(halt.lines))
        except KeyboardInterrupt:
            return _Stop(None)

    def _go(self, pose: Optional[np.ndarray], doing: str = "Moving slowly") -> Any:
        """The arm slowly to `pose`: None once it is there, else what stopped it."""
        self._doing = doing
        return None if pose is None else self.drive.go(pose)

    def _lie_down(self) -> Any:
        """Back over the start, the way it came up, then down to how it lay; where that is not known, held by a hand.
        What stopped it, or None: its motors may go off."""
        stopped = self._go(self._at_start(), "Lying down")
        if stopped is None and self.rest is not None:
            stopped = self._go(self.rest, "Lying down")
        elif stopped is None:
            wanted = "       It is there. Hold the arm with your hand, then press 3 again: "
            if self._press(wanted, ENTER + NUMBERS) != "3":
                return _Stop(None)
        return stopped

    def _open_gripper(self) -> Any:
        arm = self.arm
        assert arm is not None
        pose = np.array(self.drive.goal if self.drive.goal is not None else arm.goal())
        gripper = [name.endswith("gripper.pos") for name in arm.names]
        return self._go(np.where(gripper, self.drive.bounds.high, pose), "Opening") or _Stop(None)

    def _moving(self, what: str, seconds: float) -> None:
        """The line that changes while the arm moves, twice a second."""
        now = time.monotonic()
        if now - self._shown < 0.5:
            return
        self._shown = now
        cost = self.bill.so_far() if self.bill is not None else None
        self.screen.live(f"       Working for {_clock(seconds)}{f', {cost} so far' if cost else ''}. Space stops it."
                         if what == "work" else f"       {self._doing}, {_long(seconds)} to go. Space stops it.")



    def _close(self) -> None:
        """Everything given back, the motors as they are, then what it cost."""
        self._give_back()
        for part in (self.cameras, self.arm, self.platform):
            if part is not None:
                with contextlib.suppress(Exception):
                    part.close()
        if self.up:
            self.screen.say("", "The arm holds itself up, its motors on. To take it over:  " + self.again)
        if self.bill is None or not self.bill.billed:
            return
        cost, idle = self.bill.so_far(), self.bill.price.idle_s
        after = self.bill.price.of(idle)
        self.screen.say("", *([f"This run cost {cost}."] if cost else []),
                        *([f"Its GPU stays on {_about(idle)} more in case you run it again"
                           + (f", {after}," if after else ",") + " then turns itself off."]
                          if self.bill.is_on() else []))


class _Stop:
    """A stop of this file's own, as the loop's (loop.Stopped)."""

    lost, what, error = False, "key", None

    def __init__(self, why: Optional[str]) -> None:
        self.why = why


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _long(seconds: float) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def _about(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} seconds"
    return f"{round(seconds / 60)} minutes"
