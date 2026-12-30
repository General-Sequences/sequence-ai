"""
The second step of `sequence record`: a Universal Robots arm led by hand through a job, so many times, for it to learn
the way from (practise.py).

In one sentence: hands off the arm, and an Enter → what it carries by its tablet's word, and its gripper, empty and open
→ it goes loose, at a beep → a hand leads it over the thing and Space shuts its gripper, to where that goes and Space
opens it, clear of there and Enter → it holds itself again, and that once is kept, or it is said why not → after the last
of them Taught, from where its joints were led and what its gripper was told.

WHY nobody touches it as it goes loose: its controller weighs what it carries then (ur_program.led), and its maker says
so: "Do not enable Freedrive while you are pushing or touching the robot" (UR5e user manual, SW 5.26, 7.7).
WHY it stays loose as its gripper shuts, on a line of its own: let go of again with something in its hand it carries more
than its tablet knows of, and a hand is on it: both have the controller stop it. And loose it gives way where one finger
meets the thing before the other.
WHY a hand stays on it while it holds something: loose it holds up what its tablet was told, and no more.
WHY none of its pictures are kept: there is a hand in each.
"""
from __future__ import annotations

import re
import time
from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np

from seq.run import ur
from seq.run.keys import ENTER
from seq.run.loop import Stopped
from seq.run.robot import Lost, Trouble

HZ = 15.0
MANY = 5
SHUT, OPEN = 0.0, 100.0
FASTEST = 60.0

_LIGHTEST = 0.8
_DOWN_S = 1.0
_SETTLES_S = 0.3
_SURE = 3
_STILL_DEG, _STILL_S = 0.5, 60.0
_BEGINS_S = 1.0
_THERE_M = 0.03
_MORE = 3

_JOB = re.compile(r"(?:.*\b(?:pick|take|grab|lift)s?(?: up)? (?P<a>(?:the|an?|one|each|every) )?(?P<thing>[\w -]+?)"
                  r"(?: up)?(?: from .+?)?(?:,)?(?: and)?(?: then)? )?"
                  r"\b(?:put|place|lay|set|stand|drop|move|bring|load|pack|sort|stack|insert)s? "
                  r"(?P<b>(?:the|an?|one|each|every) )?(?P<what>[\w -]+?) (?P<where>on|onto|in|into|inside) "
                  r"(?:top of )?(?P<c>(?:the|an?|its|your) )?(?P<place>[\w -]+)", re.I)


class Words(NamedTuple):
    """What a hand leads it to do, in the words of who does: from "put the lunchbox on the tray"."""

    thing: str = "the thing"
    stands: str = "where it goes"
    place: str = "there"

    @classmethod
    def of(cls, task: Optional[str]) -> "Words":
        """Those of `task`, or words for anything where it says it in another way."""
        said = _JOB.fullmatch((task or "").strip().rstrip("."))
        if said is None:
            return cls()
        what = said["what"].strip()
        if what.lower() in ("it", "them", "that"):
            what = said["thing"] or ""
        if not what or len(what) > 24 or len(said["place"]) > 24:
            return cls()
        on = {"onto": "on", "into": "in", "inside": "in"}.get(said["where"].lower(), said["where"].lower())
        return cls(f"the {what}", f"{on} the {said['place'].strip()}", f"the {said['place'].strip()}")


Pass = Tuple[np.ndarray, np.ndarray]


def taught_by_hand(run: Any, many: int = MANY) -> Any:
    """What a hand showed the arm of `run` (record._Record): Taught (practise.py), and `run` goes by what that says from
    here on. The arm holds itself after that, its gripper as fast and as strong as it was. KeyboardInterrupt for who
    leaves before: it holds itself then too."""
    from seq.run.practise import Taught

    passes = _Hand(run, many).teaches()
    run.learned(passes)
    return Taught.of(passes, run.arm, HZ)


class _Hand:
    """Whoever leads the arm of `run`."""

    def __init__(self, run: Any, many: int) -> None:
        self.run, self.arm, self.many = run, run.arm, many
        self.words = Words.of(run.task)
        self.passes: List[Pass] = []
        self.more, self.where = 0, None

    def teaches(self) -> List[Pass]:
        from seq.run.practise import Taught

        self._begins()
        softly = self.run.ur.softly()
        try:
            asks = ""
            while len(self.passes) < self.many or self._lacks():
                self._looks(asks or self._place(), again=bool(asks))
                once, asks = self._led()
                if once is None:
                    continue
                try:
                    Taught.of([once], self.arm, HZ)
                except ValueError as why:
                    self._say(f"Not kept: {why}")
                    asks = self._back()
                    continue
                self.passes.append(once)
                self._say("kept", len(self.passes) - 1)
            return [self._from_there(self.passes[0]), *self.passes[1:]]
        finally:
            self.arm.stop()
            self.run.ur.as_it_was(softly)



    def _begins(self) -> None:
        thing = self.words.thing
        self.run.screen.say(
            "", f"2/4  Lead the arm through the job, {self.many} times.",
            f"       Stop any belt there. Clear where it works, but for one {thing[4:]}. Nobody but you within reach of the arm.",
            "       It goes loose after a beep: touch it only then.",
            f"       Let go of the arm where you like: it stays there. Only while it carries {thing}, keep a hand on it.",
            "       Hold it above its gripper, and keep your fingers out of that.",
            "       Space   shuts the gripper, and opens it again",
            "       X       that went wrong: once more",
            "       The red button on its tablet turns its motors off.",
            *(f"       {line}" for line in self.run.ur.stays("that red button")))

    def _say(self, line: str, n: Optional[int] = None) -> None:
        self.run.screen.say(f"       {(len(self.passes) if n is None else n) + 1} of {self.many}   {line}")

    def _lacks(self) -> bool:
        """Whether one more is to be shown: what they showed is all in one line, or in one spot."""
        from seq.run.practise import Taught

        self.where = None if self.more == _MORE else Taught.of(self.passes, self.arm, HZ).one_more()
        self.more, self.many = self.more + (self.where is not None), self.many + (self.where is not None)
        return self.where is not None

    def _place(self) -> str:
        """Where the next one is to lie. WHY corners: the arm takes it from anywhere between the places it was shown, and
        from nowhere else. WHY none of them by a side: the keys may stand on any."""
        n, thing = len(self.passes), self.words.thing
        if self.where is not None:
            return f"One more, {self.where}: it learns what lies between the places you show it."
        if self.many != MANY:
            return f"Lay {thing} where it may come." if n == 0 else "Now somewhere else."
        return (f"Lay {thing} in a corner of where it can come.", "Now in the corner across from there.",
                "Now in one of the two corners left.", "Now in the last corner.", "Now in the middle.")[n] + self._near()

    def _near(self) -> str:
        """Of the last two places, where they are as good as one."""
        if len(self.passes) < 2:
            return ""
        last, before = (self._picked(one) for one in self.passes[:-3:-1])
        off = float(np.linalg.norm(last - before))
        return "" if off > _THERE_M else (f" ({100 * off:.0f} cm from the last one: it learns what lies between the places "
                                          "you show it.)")

    @staticmethod
    def _from_there(once: Pass) -> Pass:
        """The first time from where it came nearest to where it ended. WHY: the arm stood anywhere before that, and each
        of the others began where the one before it ended."""
        states, goals = once
        shut = int(np.argmax(goals[:, 6] < (SHUT + OPEN) / 2))
        first = int(np.abs(states[:max(1, shut), :6] - states[-1, :6]).max(axis=1).argmin())
        return states[first:], goals[first:]

    def _picked(self, once: Pass) -> np.ndarray:
        """Where its fingertip was over the table as its gripper shut."""
        states, goals = once
        shut = int(np.argmax(goals[:, 6] < (SHUT + OPEN) / 2))
        return self.arm.points(states[shut])[0, -1, :2]

    def _back(self) -> str:
        return f"Lay {self.words.thing} back where it was."



    def _looks(self, asks: str, again: bool) -> None:
        """Their hands off the arm, by an Enter, and nothing in the way of letting go of it.

        WHY 5 there too, and said once it held itself before it was through (`again`): it may have come to hold itself with
        a hand under it. To go loose as before it is weighed, and its controller stops it for that hand."""
        run, arm = self.run, self.arm
        held_by_it = ["                Is somebody held by the arm? Press 5 instead."] if again else []
        while True:
            run.ur.clear()
            if self._heavy():
                continue
            try:
                held, at = arm.holds()
                if held:
                    run.screen.say("", f"       Its gripper still holds {self._what()}. One hand under that, then press Space: it "
                                   "opens.", *held_by_it)
                    if run._press("       ", " 5") == "5":
                        self._frees("Space")
                    else:
                        run.ur.open_gripper()
                    continue
                self._say(asks)
                run.screen.say(*held_by_it)
                if run._press("                Hands off the arm, then press Enter: ", ENTER + "5") == "5":
                    self._frees("Enter")
                elif run.ur._trouble() is None and (at >= _OPEN or arm.open_gripper() is None):
                    return
            except Lost:
                continue

    def _frees(self, key: str) -> None:
        """Whoever is held by it pushes it away: loose for that without being weighed (ur_program.gives_way)."""
        stopped = self.run.ur.push(f"{key}, once nobody is held")
        if stopped.lost:
            self.run.ur.see_to(stopped)

    def _what(self) -> str:
        return "something" if self.words.thing == Words().thing else self.words.thing

    def _heavy(self) -> bool:
        """Whether its tablet was told of no gripper at all: said, and an Enter waited for. None said by an older one:
        its controller weighs it as it goes loose."""
        carries = self.arm.carries()
        if carries is None or carries >= _LIGHTEST:
            return False
        self.run.screen.say(
            "", f"       Its tablet says that the arm carries {carries:.1g} kg, and a Robotiq gripper alone weighs 0.9. Loose, "
            "the arm would sink.",
            "       On its tablet: change Remote Control to Local (or Manual), then Installation, General, Payload: Measure. "
            "Then change it back to Remote Control.")
        self.run._press("       Press Enter once that is done. That moves nothing: ", ENTER)
        return True



    def _led(self) -> Tuple[Optional[Pass], str]:
        """The arm let go of and led, until it holds itself again: that once, or None, and what is asked of them then."""
        run, arm = self.run, self.arm
        run.keys.no_signals()
        run.keys.came()
        began, once = time.monotonic(), None
        try:
            arm.let_go()
            run.screen.ring()
            self._say(f"It is loose. Lead it over {self.words.thing}, then press Space.")
            began = time.monotonic()
            once, why = self._follows()
        except Lost as lost:
            why = self._stopped(lost, time.monotonic() - began < _BEGINS_S)
        finally:
            arm.stop()
            run.keys.no_signals(False)
        return (once, "") if once is not None else (None, f"{why}{self._back()}")

    def _stopped(self, lost: Lost, at_once: bool) -> str:
        """It holds itself again by its controller's word, or by this computer's silence: said, and seen to."""
        run = self.run
        if str(lost) == ur.LED_TOO_FAST:
            return "That was too fast: it holds itself. Slower, once more. "
        run.keys.settle()
        trouble = run.ur._trouble()
        if at_once and trouble is not None and trouble.what == ur.PROTECTIVE:
            run.ur.clear(first=Trouble(ur.PROTECTIVE, (
                "it did not go loose. Something pushed it just then, or the weight that its tablet has for its gripper is "
                "wrong (Installation, General, Payload). Hands off the arm.", "Is somebody held by it? Press Enter, then 5.")))
        else:
            run.ur.see_to(Stopped.by(lost))
        return ""

    def _follows(self) -> Tuple[Optional[Pass], str]:
        """Where the arm is led, frame by frame, and what the keys do meanwhile. None, and why, where that is not to be
        kept."""
        run, arm, words = self.run, self.arm, self.words
        states: List[np.ndarray] = []
        goals: List[np.ndarray] = []
        holds, told, shut = _Holds(arm), OPEN, 0
        phase, space, due = _EMPTY, -np.inf, time.monotonic()
        stood, since = None, due
        while True:
            now = time.monotonic()
            at = arm.led()
            states.append(at)
            goals.append(np.append(at[:6], told))
            if stood is None or np.abs(at[:6] - stood).max() > _STILL_DEG:
                stood, since = at[:6], now
            if now - since > _STILL_S:
                return None, "Nobody led it for a minute: it holds itself again. "

            sure = holds.now()
            if phase == _SHUTS and sure is not None:
                phase = _HOLDS if sure else _NOTHING
                self._say(f"It holds {words.thing}. Lead it down until that stands {words.stands}, then press Space." if sure else
                          "Its gripper shut on nothing. Press Space: it opens. Then lead it further.")
            elif phase == _HOLDS and sure is False:
                phase = _SLIPPED
                self._say(f"{words.thing[0].upper()}{words.thing[1:]} slipped out. Press X: once more.")

            came = run.keys.came()
            if run.keys.locked() or came.strip(" " + ENTER + "xX"):
                return None, "It holds itself again. "
            if came.strip(" " + ENTER):
                return None, "Not kept. "
            if " " in came:
                down, space = now - space < _DOWN_S, now
                if phase == _EMPTY and not down:
                    told, phase, shut = SHUT, _SHUTS, len(states)
                    arm.gripper.write(told)
                    holds.anew()
                elif told == SHUT:
                    told = OPEN
                    arm.gripper.write(told)
                    if phase == _HOLDS and self._moved(states[shut - 1], at) > _THERE_M:
                        phase = _LET_GO
                        self._say(f"It let go. Lead it clear of {words.place}, then press Enter.")
                    elif phase != _SLIPPED:
                        phase = _EMPTY
                        for goal in goals[shut:]:
                            goal[6] = OPEN
                        self._say(f"Its gripper opens. Lead it over {words.thing}, then press Space.")
                elif phase == _LET_GO and not down:
                    self._say(f"(Not where it should be? X: once more.) Else lead it clear of {words.place}, and press Enter.")
            elif ENTER in came:
                if phase == _LET_GO:
                    return (np.array(states), np.array(goals)), ""
                self._say(f"It still holds {words.thing}. Lead it down until that stands {words.stands}, then press Space."
                          if phase in (_HOLDS, _SHUTS) else
                          f"{words.thing[0].upper()}{words.thing[1:]} slipped out. Press X: once more." if phase == _SLIPPED else
                          "Press Space: its gripper opens. Then lead it further." if phase == _NOTHING else
                          f"It has not held {words.thing} yet. Lead it over that, then press Space.")
            due = max(due + 1 / HZ, time.monotonic() - 1 / HZ)
            time.sleep(max(0.0, due - time.monotonic()))

    def _moved(self, before: np.ndarray, at: np.ndarray) -> float:
        """How far its fingertip is from where it was."""
        ends = self.arm.points(np.array([before, at]))[:, 0, -1]
        return float(np.linalg.norm(ends[1] - ends[0]))


_EMPTY, _SHUTS, _NOTHING, _HOLDS, _SLIPPED, _LET_GO = range(6)
_OPEN = 85.0


class _Holds:
    """Whether its gripper holds something, by several of its answers in a row; None until that is sure."""

    def __init__(self, arm: Any) -> None:
        self._arm = arm
        self.anew()

    def anew(self) -> None:
        self._from, self._last, self._times = time.monotonic() + _SETTLES_S, None, 0

    def now(self) -> Optional[bool]:
        said = self._arm.grips() if time.monotonic() > self._from else None
        self._times = self._times + 1 if said is not None and said == self._last else 1
        self._last = said
        return said if said is not None and self._times >= _SURE else None
