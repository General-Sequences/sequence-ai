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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import numpy as np

from seq.run import by_itself, find, kept, learns, lerobot_here, more
from seq.run.alone import HELD as _HELD
from seq.run.alone import HOLDING, IDLE_S, LONGEST_S
from seq.run.by_itself import ANEW, BACK_S, NEXT_S, OVER
from seq.run.by_itself import Stop as _Stop
from seq.run.keys import CTRL_C, ENTER, LINE, Keys, Screen, ahead, drift, fold
from seq.run.keys import about as _about
from seq.run.keys import clock as _clock
from seq.run.keys import long as _long
from seq.run.needs import Needs
from seq.run.newer import Newer
from seq.run.platform import CONSOLE, Bill, Platform, Price
from seq.run.robot import Arm, Halt, Lost
from seq.run.tray import MOST
from sequence_ai._core.printable import shell_word

NUMBERS = "123456789"
ALONE_S = 300.0
HOLD = "       Hold the arm with your hand, then press 9 again: "
DONE = "done"
NOBODY = "nobody"
TOLD_S = 10.0




_MONEY = {
    "insufficient_credit": ("there is not enough credit left", "add credit"),
    "unpaid_charge": ("a payment did not go through", "replace the card on file or add credit"),
    "card_required": ("this account needs a credit card", "add a credit card"),
    "card_needs_confirmation": ("the bank asks to confirm the card on file", "confirm the card"),
    "card_declined": ("the card on file did not pass verification", "replace the card"),
}


def _for_money(error: Any, runs: str) -> List[str]:
    """Why the platform runs the policy `runs` no further until somebody sees to its account, and where that is done: a
    line each. The platform's own words where they say another thing, as those of a key at its own limit do."""
    reason, asks = by_itself.billing_reason(error), "owner" in (error.hint or "")
    if reason == "budget_exhausted":
        return [f"the monthly budget of {runs} is used up.",
                f"Raise the budget, then press Start: {CONSOLE}/detail/?id={quote(runs, safe='')}&tab=settings"]
    why, do = _MONEY.get(reason or "", (error.message.rstrip("."), ""))
    said, _, card = error.message.partition(" - ")
    if reason == "insufficient_credit" and "credit card" in card:
        why, do = said, do if asks else card
    if asks:
        return [f"{why}.", f"Ask this account's owner to {do}." if do else f"{error.hint[:1].upper()}{error.hint[1:].rstrip('.')}."]
    if not do:
        return [f"{why}.", *([f"{CONSOLE}/billing/"] if "Billing page" in why else [])]
    return [f"{why}.", f"{do[:1].upper()}{do[1:]}: {CONSOLE}/billing/"]


def run(name: str, task: Optional[str] = None, base_url: Optional[str] = None, record: bool = True) -> int:
    """The command, and its exit code. `record`: whether each try is kept on this computer (tries.py)."""
    return at_the_keys(lambda screen, keys: _Run(name, task, base_url, screen, keys, record))


def at_the_keys(of: Callable[[Screen, Keys], "_Run"]) -> int:
    """A command that an arm is run by, from its first line to its exit code, in the terminal it is typed in."""
    screen = Screen()
    ahead()
    try:
        with Keys() as keys:
            here = of(screen, keys)
            with screen.aside(here.answers.log):
                return here.through()
    except Halt as halt:
        screen.say("", *halt.lines, "")
        return 1


class _Run:
    def __init__(self, name: str, task: Optional[str], base_url: Optional[str], screen: Screen, keys: Keys,
                 record: bool) -> None:
        self.name, self.task, self.base_url, self.screen, self.keys = name, task, base_url, screen, keys
        self.record = record
        self._told = f" --task {shell_word(task)}" if task else ""
        self.again = f"sequence run {shell_word(name)}{self._told}"
        self.answers = kept.Answers(name)
        self.newer = Newer(name, self.answers)
        self.platform: Optional[Platform] = None
        self.needs: Needs = None
        self.samples: Dict[str, List[np.ndarray]] = {}
        self.lerobot: Any = None
        self.kind: Any = None
        self.here: Any = None
        self.ur: Any = None
        self.arm: Optional[Arm] = None
        self.cameras: Optional[find.Eyes] = None
        self.drive: Any = None
        self.tries: Any = None
        self._did: Optional[bool] = None
        self._well = False
        self.shown = 0
        self.touched = False
        self.went_back = False
        self.no_leader = False
        self.price = Price(None, None, 0.0)
        self.bill: Optional[Bill] = None
        self.up: Optional[bool] = False
        self.rest: Optional[np.ndarray] = None
        self._as_they_are = False
        self.lit: Dict[str, float] = {}
        self._shown, self._doing, self._phase = 0.0, "", ""
        self.alone = by_itself.ByItself(self)
        self.learns = learns.Learns(self)
        self._stood = 0.0

    def through(self) -> int:
        try:
            self._goes()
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
        except Exception:
            if self._still():
                raise
            self.alone.broke()
            code = 1
        finally:
            self._close()
        return code

    def _goes(self) -> None:
        self._know()
        self.screen.say("", "1/4  Looking for your robot. Nothing moves.", "")
        self._find()
        if (not self.up or self._taken_over()) and not self.learns.goes_on():
            self._start()
            setup = ("Your recordings start with one item. Leave only one item to pick up."
                     if self.alone.extra_items_at_start() else
                     "Set the table up as it was in your recordings. If there was one item on it, put out just one.")
            self.screen.say("", f"     {setup} Take your hands away.")
            self._until_down(self._begin())
            self._last_one()
            self._which_next()
            self.learns.goes()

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



    def _ask(self, lines: Sequence[str], answers: Sequence[str], default: Optional[int] = None) -> int:
        """Which of `answers`, a key each. Enter picks `default` where it is offered."""
        lettered = answers[0] == "A"
        keys = [a.lower() if lettered and len(a) == 1 else "n" if lettered else str(i + 1)
                for i, a in enumerate(answers)]
        self.screen.say("", *(f"     {line}" for line in lines), "")
        prompt = "     "
        if lettered:
            prompt += f"{', '.join(a for a in answers if len(a) == 1)}, or N for none of them: "
        else:
            self.screen.say(*(f"       {key}   {answer}" + (" (Enter)" if index == default else "")
                              for index, (key, answer) in enumerate(zip(keys, answers))), "")
        came = self._heard(prompt, "".join(keys) + "".join(keys).upper() + (ENTER if default is not None else ""))
        assert came is not None
        if came == ENTER and default is not None:
            came = keys[default]
        self.screen.say(f"     {came.upper()}", "")
        return keys.index(came.lower())

    def _press(self, prompt: str, wanted: str, ends_s: Optional[float] = None) -> Optional[str]:
        """The key pressed at `prompt`. After ALONE_S with none its GPU is given back, once, and the wait goes on: an
        arm that holds itself up is not moved by anybody's absence. NOBODY after `ends_s` with none, where that is said."""
        clocks = drift()
        came = self._heard(prompt, wanted, ends_s if ends_s is not None else
                           ALONE_S if self.drive is not None and self.drive.policy is not None else None)
        if (slept := drift() - clocks) > by_itself.SLEPT_S:
            self._give_back(time.time() - slept)
        if came is None and ends_s is not None:
            return NOBODY
        if came is None:
            self._alone(prompt)
            came = self._heard(prompt, wanted)
        self.screen.say(prompt + ("" if came in (ENTER, CTRL_C) else str(came)))
        return came

    def _heard(self, prompt: str, wanted: str, seconds: Optional[float] = None) -> Optional[str]:
        """The key of `wanted` pressed at `prompt`, and never a line; None after `seconds` with none at all."""
        self.keys.fresh()
        self.screen.live(prompt)
        while (came := self.keys.ask(wanted, seconds)) == LINE:
            self._no_shell(prompt)
        return came

    def _no_shell(self, prompt: str) -> None:
        """A line was pasted or typed at `prompt`, or a key was brushed before the Enter: that hand is told what counts."""
        there = prompt[:len(prompt) - len(prompt.lstrip())]
        self.screen.say(*([prompt, ""] if prompt.strip() else []), f"{there}That did nothing: this window runs the arm, "
                        "one key at a time. To paste or type a command, finish here first or use another window.", "")
        self.keys.settle()
        self.screen.live(prompt)

    def _alone(self, prompt: str) -> None:
        """Nobody pressed a key at `prompt` for ALONE_S."""
        self._give_back()
        on = self.price.idle_s
        self.screen.say(prompt, "", "     Nobody pressed a key for 5 minutes, so its "
                        f"{self.price.what} was given back" + (
                        f". It turns itself off in {_about(on)}, and waiting costs nothing after that." if on else
                        ", and waiting costs nothing now."), *self._warm())
        self.screen.live(prompt)

    def _warm(self) -> List[str]:
        """What an arm that holds itself up for long does to its motors. Said only: nothing here moves it."""
        heat = self.arm.heat() if self.up and self.arm is not None else None
        if heat is None:
            return []
        name, now, most = heat
        return [f"     Holding still, its motors get warm: {name} is at {now} C now. Near {most} C they can let go, "
                "and the arm drops. " + (f"Press {self._down()} before you leave it." if self._down() else
                                         "Do not leave it like this.")]

    def _down(self) -> Optional[str]:
        """The key of the menu that brings the arm down slowly, where one does."""
        lies = self.arm is not None and self.arm.lies_down
        return "3" if lies and (self.rest is not None or self._at_start() is not None) else None



    def _know(self) -> None:
        """What the policy reads and answers, with the key of the environment, one kept here, or one asked for."""
        from sequence_ai.errors import AuthError, NotFound, PermissionDenied, SequencesError

        given = os.environ.get("SEQUENCES_API_KEY")
        keys = ([given] if given else []) + [k for k in kept.keys(self.name, self.base_url) if k != given]
        said, runs = "", []
        while True:
            key = keys.pop(0) if keys else self._key(said)
            try:
                self.platform = Platform(key, self.base_url)
                needs, self.price = self.platform.of(self.newer.runs)
                break
            except AuthError:
                said = "The platform does not know this key."
            except (PermissionDenied, NotFound) if self.newer.runs != self.name else ():
                self.screen.say("", self.newer.gone())
                keys.insert(0, key)
            except PermissionDenied as exc:
                only = [str(name) for name in exc.details.get("policies") or ()]
                if not only:
                    raise Halt(exc.message, f"Make another one on {CONSOLE}/keys/") from None
                runs += [name for name in only if name not in runs]

                said = f"The keys here run only: {', '.join(runs)}." if len(runs) > len(only) else \
                    f"This key runs only: {', '.join(only)}."
                if not keys and self._meant(runs):
                    raise Halt(said) from None
            except NotFound:
                raise Halt(self._no_such()) from None
            except SequencesError as exc:
                raise Halt(*self._words(exc)) from None
        kept.keep_key(key, self.name, self.base_url)
        if self.platform.update:
            self.screen.say("", f"The platform is on sequence-ai {self.platform.update}, and this computer on an older one. To look "
                            "for the update, press Ctrl-C and paste this, then type your line again:", "",
                            f"    {lerobot_here.updates_this()}")
        needs = self._newest(needs)
        if needs is None:
            raise self._halt(f"{self.newer.runs} does not say yet what robot it is for. If it is still being made ready, "
                             f"its page says so: {CONSOLE}/", "One that was not trained from recordings never says it, "
                             "and sequence run cannot run it.")
        self.needs = needs

    def _halt(self, *words: str) -> Halt:
        """Why the one that runs here does not. Where that is one trained again since, the one before is a key away: with
        a newer one that its owner stopped, this line would run nothing any more."""
        if self.newer.runs == self.name or self.up or self._ask(
                words, [f"stay with {self.newer.runs}", f"go back to {self.newer.before}"]) == 0:
            return Halt(*words)
        self.newer.back()
        return Halt(f"From the next time on, {self.again} runs {self.newer.runs}.")

    def _newest(self, needs: Optional[Needs]) -> Optional[Needs]:
        """One trained again since, where the platform says of one: taken or left, before the arm is looked for. What the
        one that runs then reads."""
        from sequence_ai.errors import SequencesError

        assert self.platform is not None
        name = self.newer.offered(self.platform.newer)
        if name is None:
            if self.newer.runs != self.name:
                self.screen.say("", f"This runs {self.newer.runs}, {self.name} trained again.")
            return needs
        if self.newer.went_back_from(name):

            if self._ask([f"This runs {self.newer.runs}."],
                         [f"run {name} again", f"stay with {self.newer.runs}"], default=1) == 1:
                return needs
        elif self._ask(self.newer.says(self.platform.newer),
                       ["run it from now on. When you finish, you can go back", f"stay with {self.newer.runs}"]) == 1:
            self.newer.leave(name)
            return needs
        try:
            its, price = self.platform.of(name)
        except SequencesError as exc:
            self.screen.say(*self._words(exc), f"This runs {self.newer.runs}, and asks again the next time.")
            return needs
        if its is None:
            return needs
        self.price = price
        self.newer.take(name)
        return its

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
            self.again = f"sequence run {shell_word(near[0])}{self._told}"
        return bool(near)

    def _find(self) -> None:
        from seq.run import arms, ur_here
        from seq.run.tries import Tries

        self.kind = kind = arms.kind_of(self.needs.robot, self.needs.action.names)
        numbered = self.needs.numbered
        self.ur = None if kind or numbered else ur_here.of(self)
        its = f": {self.needs.robot}" if self.needs.robot else ""
        why = (self.needs.strange() if kind or numbered else self.ur.strange() if self.ur else
               f"sequence run cannot drive this robot yet{its}.")
        if why:
            raise self._program(why)
        self.lerobot = lerobot = find.lerobot_of(self.again) if kind else None
        self.task = self._words_for()
        self.samples = self.platform.samples(self.needs)
        self.here = self.ur.find() if self.ur else find.arm_of(lerobot, kind, self.needs, self.answers, self._ask,
                                                               self.screen.say)
        self.arm = self.here.arm
        self.up = self.arm.turns_off and not self.arm.loose()
        self.rest = kept.rest(self.here.which) if self.up else None
        self.cameras = find.cameras_of(self.needs, self.samples, self.answers, self._ask, self.screen.say)

        self.tries = Tries(self.needs, self.here.units, self.arm.names, self.answers, self.task, self.record)
        self.drive = self.drives(None)
        self.alone.begin()
        self.learns.reads()

    def drives(self, policy: Any) -> Any:
        """What moves the arm as `policy` says, by the numbers of self.needs."""
        from seq.run.loop import Drive

        return Drive(self.needs, self.arm, self.cameras, policy, self.task, self.keys.pressed,
                     self._moving, self._locked, self.tries.step)

    def _locked(self) -> bool:
        """Whether a lock stops the arm: nobody could by a key. One that is left alone has nobody at the keys as it is."""
        return not self.alone.nobody and self.keys.locked()

    def _program(self, why: str, passed_on: bool = False) -> Halt:
        """A robot this does not move: `why`, and a program for whoever programs it. `passed_on`: that is another."""
        from seq.run import program

        self.again = ""
        return Halt(*program.write(self.needs, Path.cwd(), why, self.platform.samples(self.needs),
                                   self.price.starts(), passed_on))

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
        from sequence_ai.errors import OutOfCredit, SequencesError, Unavailable

        assert self.platform is not None
        began, ahead = time.time(), [None]
        try:
            self.bill = bill = self.bill or Bill(self.price)
            costs = ("     " if self.up else "2/4  ") + self._costs(bill.price)
            self.screen.say("", *(self.ur.starts(bill.price, costs) if self.ur else [f"{costs} Nothing moves."]), "")
            self.drive.policy = policy = self.platform.connect(
                self.newer.runs, lambda position: ahead.__setitem__(0, position))
            try:
                self._wait(policy, began, ahead)
            finally:
                self._billed(began)
        except SequencesError as exc:
            self._give_back()
            either = isinstance(exc, (OutOfCredit, Unavailable))
            raise (Halt if either else self._halt)(*self._words(exc)) from None
        except Lost as lost:
            self._give_back()
            raise Halt(str(lost)[:1].upper() + str(lost)[1:]) from None
        except BaseException:
            self._give_back()
            raise
        self.screen.say(f"       ready after {_long(time.time() - began)}. It has looked through your cameras and "
                        "knows its first move.")

    def _costs(self, price: Any) -> str:
        """What is about to be billed, to whom and until when, for whoever never heard of a GPU."""
        return (f"Starting its {price.what}, the computer in the cloud that runs {self.newer.runs}. {price.told()}, paid "
                "by the account your key is from. " + (f"It turns itself off {_about(price.idle_s)} after you finish."
                                                       if price.idle_s else "It is on only while your arm is connected."))

    def _billed(self, began: float) -> None:
        """The bill begun, once a GPU is on: one that never came costs nothing."""
        from sequence_ai.errors import SequencesError

        with contextlib.suppress(SequencesError):
            on = self.platform.on_since(self.newer.runs, began)
            if on is not None and self.bill is not None:
                self.bill.on(on)

    def _wait(self, policy: Any, began: float, ahead: List[Optional[int]]) -> None:
        """Until it has answered once, the seconds counted on the screen, and about how many are left; Ctrl-C ends the wait."""
        from sequence_ai.act.waits import _about as _in_words

        failed: List[BaseException] = []

        def wait() -> None:
            try:
                self.tries.ready()
                policy.wait_until_ready()
                self.drive.ask()
            except BaseException as exc:
                failed.append(exc)

        waiting = threading.Thread(target=wait, daemon=True, name="seq-run-wait")
        waiting.start()
        try:
            while waiting.is_alive():
                left = getattr(getattr(policy, "_waits_for", None), "left_s", None)
                said = f", {ahead[0]} ahead of you in line" if ahead[0] else f", about {_in_words(left)} to go" if left else ""
                self.screen.live(f"       starting ... {_clock(time.time() - began)}{said}")
                waiting.join(0.2)
                if CTRL_C in self.keys.came():
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            policy.interrupt()
            waiting.join(1)
            raise
        if failed:
            raise failed[0]

    def _give_back(self, at: Optional[float] = None) -> None:
        """The connection closed, or gone since `at`. The GPU itself stays on for its idle time, and is billed for it."""
        if self.drive is None or self.drive.policy is None:
            return
        policy, self.drive.policy = self.drive.policy, None
        with contextlib.suppress(Exception):
            policy.close()
        if self.bill is not None:
            self.bill.given_back(time.time() if at is None else at)

    def _words(self, exc: Any) -> List[str]:
        """Why its GPU could not be had, in the words of who runs the arm."""
        from sequence_ai.errors import OutOfCredit, Unavailable

        print(repr(exc), file=sys.stderr)
        if isinstance(exc, OutOfCredit):
            why, *then = _for_money(exc, self.newer.runs)
            return [why[:1].upper() + why[1:], *then]
        if isinstance(exc, Unavailable):
            if self.platform is not None and self.platform.answers():
                return [f"Its {self.price.what} did not answer. Try again in a minute.",
                        f"What it said is in {self.answers.log}"]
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
            key = self._menu(stopped, first=True, goes_on=self.learns.left_off())
            if key == "1":
                return True
            stopped, done = self._does(key)
            if done:
                return False

    def _begin(self, first: Optional[List[str]] = None) -> Any:
        """The arm up, its weight its own, and at the start of its recordings: None once it is there, else what stopped
        it on the way. `first`: what is said of it, where it is not to work next."""
        start, leaves = self._at_start(), CTRL_C + NUMBERS if self.up or first else ""
        told = first is not None and self.rest is not None
        if self.ur is not None:
            return self.ur.begin(start)
        if first is not None:
            pass
        elif start is None:
            first = ["3/4  Press Enter, and the arm holds itself up where it is now.", "",
                     "       From then on Space stops it, or any other key: it holds still and does not drop."]
        else:
            first = ["3/4  Press Enter, and the arm goes slowly to where your recordings begin. It waits there.", "",
                     f"       It takes about {_about(self.drive.seconds_to(start))}. Space stops it, or any other key: "
                     "it holds still and does not drop."]
        stays = self.keys.stay()
        drops = "Pulling its plug makes it drop. " if self.arm.turns_off else ""
        self.screen.say("", *first, *([] if told else [
            f"       ({drops}Keys pressed in another window do not stop it.)",
            *([""] if stays else []), *(f"       {line}" for line in stays)]), "")
        if self._press("       Press Enter: ", ENTER + leaves) != ENTER:
            return _Stop(None)
        arm, loose = self.arm, not self.up
        assert arm is not None
        self.keys.no_signals()
        if loose:
            self.rest = arm.read()
            kept.keep_rest(self.here.which, self.rest)
            try:
                arm.hold()
            finally:
                self.up = self._holds()
        return self._go(start, at_once=loose)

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
                self.screen.say("       It is there, holding still.", *(self.ur.there() if self.ur else []))
                stopped = self._cameras_there()
            if stopped is None and self._did is False:
                stopped = self._show()
            if stopped is None:
                did = self._did
                self.screen.say("", *self._next(), "")
                stopped = self._waits(did) or self._work()
            if stopped.what == OVER:
                return
            stopped, done = self._does("3" if stopped.what == DONE else self._menu(stopped))
            if done:
                return

    def _waits(self, did: Optional[bool] = True) -> Any:
        """None at the Enter that has the arm work by itself, else a stop. `did`: as in Ur.enter(). An arm with brakes
        moves nowhere to be left, so there 3 is the end at once. A number moves it only where the screen asks which: at any
        other Enter it is answered with the menu."""
        prompt, goes = "       Press Enter: ", (ENTER,)
        if self.alone.chooses:
            last = self.alone.many
            prompt = "       Press 1 or 2: " if last is None else f"       Press Enter for {2 if last else 1}, as last time, or {1 if last else 2}: "
            goes = ("1", "2") if last is None else (ENTER, "1", "2")
        while True:
            key = self.ur.enter(did, prompt) if self.ur else self._press(prompt, ENTER + CTRL_C + NUMBERS)
            if key != ENTER or ENTER in goes:
                break
        if key not in goes:
            return _Stop(None, DONE if self.ur and key == "3" else "key")
        self.alone.leave(key)
        return None

    def _show(self) -> Any:
        """The job shown by hand where the arm just missed it: what stopped the arm away from its start, or None."""
        from seq.run.show import show

        shown, stopped = show(self)
        self._did = shown > 0
        self.shown += shown
        with contextlib.suppress(OSError):
            self.answers.keep(shown=int(self.answers.said.get("shown") or 0) + shown)
        return stopped

    def _last_one(self) -> None:
        """The arm lies, and nobody said yet how its last try went. Nothing is billed while they think."""
        self._well = True
        if not self.tries.now:
            return
        self._give_back()
        came = self._press("       And this last one: did it do it? Y or N, or Enter to leave it out: ",
                           "yYnN" + ENTER + CTRL_C)
        if came not in (ENTER, CTRL_C):
            self._judged(came in ("y", "Y"))

    def _judged(self, did: bool) -> None:
        """Whoever saw its last try gave their word on it."""
        self.tries.over(did)
        self.alone.told(did)
        self.newer.counted()
        self.screen.say(f"       {self.tries.said(self.alone.own)}")

    def _which_next(self) -> None:
        """The arm lies, and one trained again worked it: how often that did its job here beside the one before, and which
        of the two runs the next time. Nothing is billed while they think."""
        lines, more_tries = self.newer.compared()
        if not lines:
            return
        self._give_back()
        answers = [f"keep {self.newer.runs}", f"go back to {self.newer.before}"]
        if more_tries:
            answers.append(f"keep {self.newer.runs} and try more")
        chosen = self._ask(lines, answers, default=2 if more_tries else None)
        if chosen == 2:
            return
        if chosen == 0:
            self.newer.stays()
            return
        left = self.newer.runs
        self.newer.back()
        self.went_back = True
        self.screen.say(f"     From the next time on, {self.again} runs {self.newer.runs}.",
                        f"     sequence run {left} runs the new one still.")

    def _next(self) -> List[str]:
        """What is theirs to do before the arm at its start sets off: the first time, and after a stop. WHY not how it goes on from
        there: when it tries again, what stops it and what that costs is seen to here, and nothing of it asks for a key."""
        did, self._did = self._did, None
        if did is None and not (self.ur and self.tries.worked):
            self.alone.table()
            several, asks, chooses = self.alone.several, self.alone.asks, self.alone.chooses
            to, told = self.platform.mails_to, f': "{self.task}".' if self.task else "."
            over = f"{'lies down' if self.alone.lies() else 'stands still'}" + (f" and mails {to}." if to else ".")
            if not self.alone.picks:
                return [f"4/4  Press Enter, and the arm works by itself{told}", "",
                        f"       It goes on until it stands still for {_about(IDLE_S)}, {round(LONGEST_S / 3600)} hours at most.",
                        f"       Then it {over} Space stops it.",
                        "       It does not see hands: keep them away.",
                        "       Keep this window open and this screen unlocked."]
            first = ("How many are on the table?" if chooses else
                     f"Lay out {'as many as you like' if self.alone.tray else f'up to {MOST}' if self.alone.many else 'as many as you recorded'}"
                     f", then press Enter{'. You can leave' if self.alone.tray or self.alone.many else ''}{told}" if several else
                     f"Put one on the table, then press Enter{told}")
            if not several and not chooses and self.alone.extra_items_at_start():
                first = f"It learned to pick up one at a time. Leave only one item to pick up, then press Enter{told}"
            again = "until you press Enter again: put the next there first." if asks else f"for {round(NEXT_S)} seconds: put the next there."
            return [f"4/4  {first}", "", *([self.ur.stand_back(), ""] if self.ur else []),
                    *(["       1   one: I put the next one there after each",
                       f"       2   up to {MOST}: it does them all, and I can leave", ""] if chooses else
                      [] if several else [f"       After each one it stands still {again}"]),
                    f"       Done or stuck, it {over}",
                    "       It does not see hands: " + (
                        "keep them away." if several else "take them away, then press Enter." if asks else
                        "reach in only as it counts down.")
                    + (" Its red button stops it, and so does Space." if self.ur else " Space stops it."),
                    "       Keep this window open and this screen unlocked."]
        why = self.tries.not_kept()
        kept = [f"       That one is not kept: {why}.", ""] if why else []
        return [*kept, *(self._missed() if did is False else []),
                f"       {'' if self.alone.several or not self.alone.picks else 'Put one on the table. '}Take your hands away, "
                "then press Enter."
                + ("" if self.ur else " To finish, press 3 twice.")]

    def _missed(self) -> List[str]:
        """What to do about a job it missed: the arm went back slowly, and holds itself up at its start."""
        return ["       " + ("Where it missed is on a picture" if self.tries.picture() else "Mark where it missed")
                + ". Add more recordings there: when you finish, with 3, this says how.", ""]

    def _more(self, ask: bool = False) -> Tuple[Any, int]:
        """The folder here that it learned from (_recorded), and how many more recordings make it worth training again,
        less the times they showed it the job since it last was."""
        home = lerobot_here.home()
        one = self._recorded(home, ask)
        return one, more.most(one, self.needs, home) - self.answers.shown()

    def _keeps(self) -> List[str]:
        """What is kept of what its cameras see, and where, said before any of it is. WHY little is: of what it did by itself nobody
        said how it went, and only a try with somebody's word on it is one to learn from (Tries.over)."""
        self.tries.go(self.drive.policy)
        why = self.tries.not_kept()
        mails = self.platform.mails_to
        one = " One picture goes with the mail: the table, as it stops." if mails else ""
        return ["       What its cameras see is not kept" + (f": {why}." if why else ", and the mail has no picture." if mails else ".")
                if why or not self.record else
                "       What its cameras see is not kept, but for a try that you stop and give Y or N: that one stays on this "
                f"computer, in {_folder(self.tries.at)}.{one}",
                *([] if why or not self.record else [f"       To keep none of it, the next time:  {self.again} --no-record"])]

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
                if camera.on_the_arm and self._did is not None:
                    continue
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
        arm = self.arm
        assert arm is not None
        if key == NOBODY:
            return self.alone.ends(), False
        if key == "1":
            return self._work(), False
        if key == "2":
            self.tries.over(None)
            return self._go(self._at_start()), False
        if key == "4":
            return self._open_gripper(), False
        if key == "5":
            return self.ur.push(), False
        if key == "g":
            self.tries.over(None)
            self.ur.turn_round()
            return self._go(self._at_start()), False
        if self.ur is not None and key == "3":
            self.ur.over()
        if key in "yn":
            self._did = key == "y"
            self._judged(self._did)
            return self._go(self._at_start()), False
        stopped = self._lie_down() if key == "3" and arm.lies_down else None
        if stopped is None and arm.turns_off:
            try:
                arm.release()
            finally:
                self.up = self._holds()
            self.screen.say("       " + ("Lying down ... done, its" if key == "3" else "Its") + " motors are off.")
        return stopped, stopped is None

    def _menu(self, stopped: Any, first: bool = False, goes_on: Optional[str] = None) -> str:
        """What next, once the arm holds still: what this arm can do of it. A key pressed a moment ago to stop it
        answers nothing here. `first`: the arm was found so, with no GPU on. `goes_on`: what 1 goes on with, where that is
        not its job: from its start, so there is no 2."""
        arm = self.arm
        assert arm is not None
        seen_to = self.ur is not None and stopped is not None and stopped.lost
        if seen_to:
            if not self.ur.see_to(stopped):
                return "3"
            stopped = None
        if stopped is not None and stopped.lost:
            self.up = self._holds()
            if not self.up:
                raise Halt(f"Stopped: {stopped.why}" if stopped.why else "The arm no longer answers.",
                           *(["It holds still as long as its motors have power, and drops without it."]
                             if arm.turns_off else []))
        self.keys.settle()
        why = self._why(stopped) if stopped is not None else []
        stands = stopped is not None and stopped is self.alone.standing
        ends_s = by_itself.FEELS_S if stands else (
            by_itself.UNANSWERED_S if stopped is not None and stopped is self.alone.unanswered else None)
        stays = "The arm holds still and does not move until you say so." if ends_s is None else (
            "The arm holds still. Nobody presses a key before its motors get hot? It lies down slowly, with what it holds." if stands else
            f"The arm holds still. Nobody presses a key for {round(ends_s / 60)} minutes? It {self.alone.ending()}, and its {self.price.what} is "
            "given back.")
        why = [*why, f"       {stays}"] if why or seen_to else [] if first else [f"       Stopped. {stays}"]
        on = self.bill is not None and self.bill.left()
        after = f". Billing stops by itself {_about(on)} later" if on and not goes_on else ""
        begins, keeps = self._at_start() is not None, " without letting go" if self.ur and self.ur.holds() else ""
        lines = [] if self.ur is not None and self.ur.knocked else [
            "       1   " + (goes_on if goes_on else
                             f"go on: its {self.price.what} is started first" if first or self.drive.policy is None else
                             "go on by itself, from where it is now" if self.touched else
                             "go on: the arm moves at once" if self.ur else "go on")]
        waited = stopped is not None and (stopped.what == "no answer" or getattr(stopped.error, "status", 0) is None)
        if self.tries.now:
            back = f": go back slowly{keeps}" if begins else ""
            lines = [f"       Y   it did this one{back}{'' if keeps else ', for the next one'}",
                     f"       N   it missed this one{back}, and see how to make it better", *lines]
        if begins and not first and not goes_on:
            lines.append("       2   go back slowly" + (
                f" to where it began{keeps}, and wait there" if not self.tries.now else
                f"{keeps},{' and' if keeps else ''} without saying whether it did this one" if self.ur else
                ", and leave this one out of the count"))
        if not arm.lies_down:
            lines.append(f"       3   finish: it stays as it is{after}")
        elif self.rest is not None:
            lines.append(f"       3   lie down slowly, the way it lay at first, and finish{after}")
        elif begins:
            lines.append("       3   go slowly to where your recordings begin, and turn its motors off there. Hold it "
                         "then.")
        if arm.has_gripper:
            lines.append("       4   open the gripper" + (": what it holds drops" if self.ur else ""))
        if self.ur is not None and self.ur.by_word:
            lines.append(f"       G   {self.ur.other_way()}")
        if arm.gives_way:
            lines.append("       5   push the arm by hand: one of you keeps 5 down, another pushes")
        if arm.turns_off:
            lines += ["", "       9   turn its motors off now. The arm drops: hold it first."]
        pressed = threading.Event()
        if waited and not first:
            threading.Thread(target=self._back, args=(pressed,), daemon=True, name="seq-run-back").start()
        try:
            while True:
                self.screen.say("", *why, *([""] if why else []), *lines, "")
                wanted = "".join(line.strip()[0] for line in lines if line)
                while (key := str(self._press("       ", wanted + wanted.lower(), ends_s)).lower()) == NOBODY and stands:
                    if self.alone.warm():
                        break
                pressed.set()
                if key != "9" or self._press(HOLD, ENTER + NUMBERS) == "9":
                    return key
                why, ends_s = [], ends_s if stands else None
        finally:
            pressed.set()

    def _back(self, pressed: threading.Event) -> None:
        """Beside the menu, after answers stayed away: a line once the platform is reached again, for who waits to go on."""
        from sequence_ai.errors import SequencesError

        while not pressed.wait(BACK_S):
            with contextlib.suppress(SequencesError):
                self.platform.on_since(self.newer.runs, 0.0)
                if not pressed.is_set():
                    self.screen.say("       The internet is back: press 1 to go on.", "")
                    self.screen.live("       ")
                return

    def _why(self, stopped: Any) -> List[str]:
        """What stopped it, in the words of who runs the arm. What the platform or the policy's own code said is for who
        made it: in the log."""
        from sequence_ai.errors import OutOfCredit, SequencesError, StepRefused

        error = stopped.error
        if error is None or isinstance(error, Halt):
            said = [stopped.why] if stopped.why else []
        else:
            traceback.print_exception(type(error), error, error.__traceback__)
            log = self.whose()[:1]
            if isinstance(error, OutOfCredit):
                why, *then = _for_money(error, self.newer.runs)
                said = [why, *(f"       {line}" for line in then)]
            elif isinstance(error, StepRefused):
                said = ["it wanted a move that this arm must not make, and the arm did not make it.", *log]
            elif isinstance(error, SequencesError) and error.status is None:
                said = [f"its {self.price.what} does not answer. The internet is slow or gone.", *log]
            else:
                said = ["it ran into an error, and gave no answer.", *self.whose()]
        if stopped.what == "camera" and self._down():
            said.append(f"       Press {self._down()} before you touch its cable.")
        if stopped.what == "dark":
            said.append("       Turn on a light, then press 1.")
        if stopped.what == "taken over":
            said.append(f"       {self.ur.TO_REMOTE}")
        if stopped.what in ("further", "faster") and not self.touched:
            said.append("       This happens. Press 1: it looks again, and goes on from here.")
        if stopped.what == "asleep":
            said.append(f"       Close what else is running on it{'' if self.touched else ', then press 1'}.")
        return [f"       Stopped: {said[0]}", *said[1:]] if said else []

    def whose(self) -> List[str]:
        """Where an error says what it is, and who is to have that."""
        return [f"       What it said is in {self.answers.log}", f"       If it happens again, send us that file: {CONSOLE}/support/"]

    def _work(self) -> Any:
        try:
            while True:
                if self.ur is not None and (kept := self.ur.kept()) is not None:
                    return kept
                while self.drive.policy is None:
                    self._start()

                    self.screen.say("", "     Set the table up as it was when you recorded, nothing else on it, and take your "
                                    "hands away.", "", *(self._next() if self.alone.shift is None else self._keeps()), "")
                    if (stopped := self._waits()) is not None:
                        return stopped
                self.screen.live("       Working.")
                self._doing = "Moving slowly"
                self.touched = False
                self.tries.go(self.drive.policy)
                if (stopped := self.alone.work()).what != ANEW:
                    return stopped
        except Halt as halt:
            return _Stop(" ".join(halt.lines))
        except KeyboardInterrupt:
            return _Stop(None)

    def _go(self, pose: Optional[np.ndarray], doing: str = "Moving slowly", at_once: bool = False,
            keeps: bool = False) -> Any:
        """The arm slowly to `pose`: None once it is there, else what stopped it. On the way its gripper shuts at most,
        whatever was read of it: cloth, or the rim of a cup, is too thin to be told from nothing, and would fall from up
        there. It opens at the end, and lets go of what it is seen to hold only once told to. `at_once`: it opens with
        the rest. `keeps`: it does not open at all."""
        from seq.run.loop import ARM, Stopped

        self._doing = doing
        if pose is None:
            return None
        gripper, line = self._gripper(), getattr(self.arm, "HELD", _HELD)
        if at_once or not gripper.any():
            return self.drive.go(pose)
        try:
            held, now = self._held(line)
            shut = np.where(held, self._goal(), np.minimum(self._goal(), pose))
            stopped = self.drive.go(np.where(gripper, shut, pose))
            if stopped is not None or keeps or not (held | gripper & (now < pose - line)).any():
                return stopped
            held, now = self._held(line)
        except Lost as lost:
            return Stopped(str(lost), ARM)
        lies = doing == "Lying down"
        if held.any() and self.alone.nobody:
            return _Stop(None, HOLDING)
        if held.any():
            if not (held & (pose > now)).any():
                if not lies:
                    takes = "One of you takes hold of it, and another presses" if self.ur else (
                        "Take hold of it, then press")
                    self.screen.say("", f"       It still holds something. {takes} 4 twice: its gripper opens.", "")
                return None
            if self.ur:
                key = self.ur.lets_go()
            else:
                self.screen.say("", "       It is there, still holding something. Take hold of it, then press 4: its "
                                f"gripper opens.{' 3 again, and it lies down with it.' if lies else ''}", "")
                key = self._press("       ", CTRL_C + NUMBERS)
            if key != "4":
                return None if lies and key == "3" else _Stop(None)
        self._doing = "Opening its gripper"
        return self.drive.go(pose)

    def _gripper(self) -> np.ndarray:
        return np.array(["gripper" in name for name in self.arm.names])

    def _goal(self) -> np.ndarray:
        return np.array(self.drive.goal if self.drive.goal is not None else self.arm.goal())

    def _held(self, line: float) -> Tuple[np.ndarray, np.ndarray]:
        """Which joints are a gripper with something between its fingers, and where each joint is. Looked at three
        times: read wrong once, or not at all, it drops nothing. A gripper that knows it by itself is asked."""
        if (own := getattr(self.arm, "holds", None)) is not None:
            holds, at = own()
            return self._gripper() & holds, np.where(self._gripper(), at, 0.0)
        seen: List[np.ndarray] = []
        for last in (False, False, True):
            try:
                seen.append(self.arm.read())
            except Lost:
                if last and not seen:
                    raise
        now = np.max(seen, axis=0)
        return self._gripper() & (now - self._goal() > line), now

    def _lie_down(self, keeps: bool = False) -> Any:
        """Back over the start, the way it came up, then down to how it lay; where that is not known, held by a hand.
        What stopped it, or None: its motors may go off."""
        stopped = self._go(self._at_start(), "Lying down", keeps=keeps)
        if stopped is None and self.rest is not None:
            stopped = self._go(self.rest, "Lying down", keeps=True)
        elif stopped is None:
            wanted = "       It is there. Hold the arm with your hand, then press 3 again: "
            if self._press(wanted, ENTER + NUMBERS) != "3":
                return _Stop(None)
        return stopped

    def _open_gripper(self) -> Any:
        if self.ur is not None:
            return self.ur.open_gripper()
        opened = np.where(self._gripper(), self.drive.bounds.high, self._goal())
        return self._go(opened, "Opening its gripper", at_once=True) or _Stop(None)

    def _moving(self, what: str, seconds: float) -> None:
        """The line that changes while the arm moves, twice a second."""
        now, stands = time.monotonic(), what in ("waits", "back")
        if now - self._shown < 0.5 and what == self._phase:
            return
        if stands and what != self._phase:
            self.screen.ring()
        self._stood = seconds if what == "waits" else self._stood if what == "back" or self._stood >= TOLD_S else 0.0
        if what == "work" and self._stood:
            self.screen.say(f"       {time.strftime('%H:%M')}   The internet was slow or gone for {_long(self._stood)}. The arm stood "
                            "still, and goes on.")
            self._stood = 0.0
        self._shown, self._phase = now, what
        cost = self.bill.so_far() if self.bill is not None else None
        shift = self.alone.shift
        done = shift.done if shift is not None else 0
        did = f"{done} done, the last at {self.alone.last}" if done else f"Working for {_clock(seconds)}"
        self.screen.live(f"       {did}{f', {cost} so far' if cost else ''}. Space stops it." if what == "work" else
                         f"       No answer for {_clock(seconds)}. The arm waits{'' if self.alone.asks else ', then goes on'}. Space stops it."
                         if what == "waits" else
                         f"       The internet is back. The arm moves in {max(1, round(seconds + 0.5))}. Space stops it."
                         if what == "back" else f"       {self._doing}, {_long(seconds)} to go. Space stops it.")



    def _close(self) -> None:
        """Everything given back, the motors as they are, then what it cost."""
        self._give_back()
        if self.alone.mail is not None:
            self.alone.mailed()
        for part in (self.cameras, self.arm, self.platform, self.tries):
            if part is not None:
                with contextlib.suppress(Exception):
                    part.close()
        if self.up:
            self.screen.say("", "The arm holds itself up, its motors on. To take it over:  " + self.again)
        if self.ur is not None and (tablet := self.ur.gives_back()):
            self.screen.say("", *tablet)
        if self.tries is not None and self.tries.worked and self.tries.held()[0]:
            count, size = self.tries.held()
            what = "try" if count == 1 else "tries, its own and yours," if self.answers.shown() else "tries"
            unsaid = self.tries.unsaid + self.tries.now if self.ur and self.record else 0
            self.screen.say("", f"{count} {what} {'are' if count > 1 else 'is'} kept on this computer alone, in "
                                f"{_folder(self.tries.at)}: {_size(size)}." + (
                                    "" if not unsaid else " The one that you gave neither Y nor N is not kept."
                                    if unsaid == 1 else f" The {unsaid} that you gave neither Y nor N are not kept."))
        worked = self.tries is not None and self.tries.worked and self.answers.did()[1] and not self.went_back
        ends = [self.tries.said(self.alone.own)] if worked else []
        shift = self.alone.shift
        if self.bill is not None and self.bill.billed and not (shift and shift.over):
            cost, idle = self.bill.so_far(), self.bill.left()
            after = self.bill.price.of(idle)
            ends += [f"This run cost {cost}."] if cost else []
            ends += [f"Its {self.bill.price.what} stays on {_about(idle)} more in case you run it again"
                     f"{f', {after}' if after else ''}, then turns itself off."] if self.bill.is_on() else []
        if ends:
            self.screen.say("", " ".join(ends))
        if self._well and not self.went_back and not self.learns.did and (self.tries.missed or self.shown):
            self._better()

    def _better(self) -> None:
        """What they do next, so last of all, and with the lines above it on one screen of 24 rows: where it missed and
        nobody showed it the job, and what records more of it."""
        missed, at = len(self.tries.missed), self.tries.picture() if self.tries.missed else None
        if missed:
            said = (f"It missed {'once' if missed == 1 else f'{missed} times'}." if not self.shown else
                    f"{'1 place is' if missed == 1 else f'{missed} places are'} left where it missed and you did not "
                    "show it the job.")
            if at is not None:
                opened = ", in the window that just opened" if find.shown(at) else ""
                said += (f" How the table stood {'then' if missed == 1 else 'each time'} is on one picture, {missed} "
                         f"numbered place{'s' * (missed > 1)}{opened}:")
            self.screen.say("", said, *([f"    {at}"] if at else []))
        eyes, tries = self.answers.said.get("cameras") or {}, self.tries.at
        ours = self.here.found is not None and all(camera.key in eyes for camera in self.needs.cameras)

        shown = self.answers.shown()
        into = f"whole, into {CONSOLE}/training/new/?more={quote(self.name, safe='')} and press Train again"
        one, many = self._more(ask=ours and shown < more.MORE)
        if many <= 0:
            there = more.shown(tries)
            self.screen.say("", f"What you showed it is in the folder {tries.name}, in the window that just opened. Drop it, "
                            f"{into}." if there else f"What you showed it is in this folder. Drop it, {into}:",
                            *([] if there else [f"    {tries}"]))
            return
        leader = self._leader() if ours and one is not None else None
        place = (f"Set the table as {'in place 1' if at else 'it stood then' if missed else 'when you recorded'} and "
                 "record the job there, " + ("then place 2, and so on, round and round." if at and missed > 1 else
                                             "then a little differently each time."))
        self.screen.say("", "If it misses, add more recordings" + (
            ": go on showing it where it misses, or record more now." if shown else "."))
        both = shown > 0 and tries.exists()
        if one is None or not ours:
            there = both and more.shown(tries)
            self.screen.say(place, "", "Record them as you did before, into the same folder"
                            + ("" if self.ur else ": LeRobot's --resume=true does that")
                            + f". Then drop {'two folders' if both else 'that folder'}, {into}" + (
                                "." if not both else f": that one, and {tries.name}, in the window that just opened."
                                if there else ": that one, and this one:"),
                            *([f"    {tries}"] if both and not there else []))
            return
        folder, goes_on = more.into(one, self.needs, lerobot_here.home(), self.lerobot.release)
        folders = [folder, tries] if both else [folder]
        lines = more.line(one, folder, goes_on, many, self.needs, self.task, self.here.units, eyes, self.here.found,
                          leader, self.lerobot.release)
        if more.shows(folder):
            drop = [f"Drop both folders, {folder.name} and {tries.name}, {into}. They are in the windows that just "
                    "opened." if both else
                    f"Drop the folder {folder.name}, {into}. It is in the window that just opened."]
        else:
            drop = [f"Drop {'both of these folders' if both else 'this folder'}, {into}:",
                    *(f"    {each}" for each in folders)]
        self.screen.say(f"{place} {self._ends(one)}", "",
                        "Take the arm you move by hand first, then paste this here and press Enter: it records from "
                        "its first moment on, and says at the end how to train with them."
                        + ("" if leader else " Put that arm's port in place of PORT: lerobot-find-port finds it."),
                        "", *self._pasted(lines, more.script(lines, folders, [row for each in drop
                                                                              for row in fold(each, 79)]), leader))

    def _pasted(self, lines: List[str], script: str, leader: Any) -> List[str]:
        """One short line that runs `script`, in a file of its own: `lines`, which it is made of, fill the screen by
        themselves. They are what is pasted where this disk takes no file."""
        at = (self.tries.at if self.tries.at.is_dir() else self.answers.log.parent) / "record-more"
        try:
            kept._write(at, script.encode())
        except OSError:
            return lines
        typed = shell_word(at)
        with contextlib.suppress(ValueError):
            typed = f"~/{shell_word(at.relative_to(Path.home()))}"
        return [f"    sh {typed}{'' if leader else ' PORT'}"]

    def _ends(self, one: Any) -> str:
        """What ends each recording that LeRobot makes, and the seconds to set the table after it."""
        release = self.lerobot.release
        if not more.hears(release):
            return ("No key reaches this LeRobot here: each recording ends by itself after "
                    f"{more.longest(one, release)} seconds, and then you have {more.RESET_S} seconds to set the table.")
        return (f"The right arrow ends a recording, and again once the table is set, {more.RESET_S} seconds at most. Esc "
                "then finishes: all you recorded is kept.")

    def _recorded(self, home: Path, ask: bool = False) -> Any:
        """The folder here that it learned from (more.Recorded). None: they have none here, or it is not plain which it
        is and this does not `ask`."""
        known = self.answers.said.get("recordings")
        one = more.folder(Path(known), self.needs, home) if known else None
        there = [one] if one is not None else more.recorded(self.needs, self.task, home)
        if not ask:
            return there[0] if len(there) == 1 else None
        if len(there) > 1:
            there = [there[self._ask(["Which of these did it learn from?"],
                                     [f"{each.name}, {each.count} recordings" for each in there[:9]])]]
        while not there:
            self.screen.say("", "Which folder did you record into? Drag it into this window and press Enter, or press "
                            "Enter alone to leave it.")
            words = self.keys.line().strip()
            if not words:
                return None
            with contextlib.suppress(ValueError):
                words = shlex.split(words)[0]
            at = Path(words).expanduser()
            there = [one for one in [more.folder(at, self.needs, home)] if one is not None]
            self.screen.say(f"     {at}", *([] if there else ["     No recordings of this robot are in it."]))
        self.answers.keep(recordings=str(there[0].at))
        return there[0]

    def _leader(self) -> Any:
        """The arm they move by hand (arms.Found), plugged in while this waits. None: they go on without it."""
        while (arm := find.leader_of(self.lerobot, self.kind, self.here.found)) is None:
            self.screen.say("", "To record, plug in the arm you move by hand as well, and turn it on.")
            if self._press("Press Enter once it is, or N to do that later: ", ENTER + "nN" + CTRL_C) != ENTER:
                return None
        return arm


def _folder(at: Path) -> str:
    return f"the folder {at.name} of your home folder"


def _size(count: int) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{max(1, round(count / 1e6))} MB"
