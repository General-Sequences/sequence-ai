"""
The arm that `sequence run` leaves to work with nobody there: from the Enter after which they may go to the arm lying down again
and a mail about it.

In one sentence: the arm at its start → what is on the table, where this computer can see it (tray.py) → the policy works it until
alone.Shift has it that one is done, that it is stuck or that this is over, or a key is pressed → back to its start for the next, or:
its GPU given back, the arm laid down, its owner written to.

WHY what it holds is never let go of here, and no stop of an arm's own is taken back: nobody is there to catch the one, or to
look why the other. It stands as it is then, and whoever comes chooses.
WHY a locked screen does not stop it, as it does with somebody beside it: nobody is at the keys as it is.
"""
from __future__ import annotations

import contextlib
import math
import re
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from seq.run import alone, lerobot_here, one_piece, recorded_places, tray
from seq.run.keys import CTRL_C, ENTER, about, counts_down, drift
from seq.run.keys import clock as _clock
from seq.run.platform import Platform
from seq.run.tries import weights_of

OVER = "over"
ANEW = "anew"

BACK_S = 3.0
SEES_S = 60.0
FEELS_S = 20.0
OTHER_S = 120.0
READS_S = 15.0
COUNTS_S = 3.0



NEXT_S = 8.0
_OPENS = 0.1
HELD_MOST = 2
NAP_S, SLEPT_S = 1.0, 10.0
UNANSWERED_S = 120.0
DOWN_MOST, AGAIN_S = 3, 2.0
DROPS_M = 0.05
MAILS, TRIES_S = 6, 6 * 3600.0


_ANY = ENTER + CTRL_C + "".join(map(chr, range(32, 127)))
BROKE = "This program ran into an error. That is our fault, not the robot's."


def asleep(seconds: float) -> Any:
    from seq.run import loop

    return loop.asleep(seconds)


class Stop:
    """A stop that is not the loop's own, as one of those (loop.Stopped)."""

    lost, error = False, None

    def __init__(self, why: Optional[str], what: str = "key") -> None:
        self.why, self.what = why, what


class ByItself:
    """`run`: command._Run, whose arm, screen and keys these are."""

    def __init__(self, run: Any) -> None:
        self.run = run
        self.shift: Any = None
        self.nobody = False
        self.tray: Any = None
        self.mail: Any = None
        self._pays: List[str] = []
        self.last = ""
        self._theirs = 0
        self._from = 0.0
        self._felt, self._heat = 0.0, ("", 0, 0)
        self._held = 0, 0
        self._clocks = drift()
        self._let_go = False
        self._missed = False
        self.unanswered: Any = None
        self.standing: Any = None
        self.places: Any = None
        self.many: Optional[bool] = None
        self.chooses = False
        self._tray: Any = None
        self._places: Any = None
        self._setup_tray: Optional[tray.Tray] = None
        self._reads = threading.Thread(target=self._sees, daemon=True, name="seq-run-recordings")

    def begin(self) -> None:
        """Its arm and its cameras are known."""
        self._reads.start()

    def leave(self, key: str) -> None:
        """They have it work by itself. `key`, where they were asked how many lie there: 1 or 2; Enter: as the last time."""
        names, action = self.run.arm.names, self.run.needs.action
        if self.shift is not None:
            return
        if self.chooses:
            self.chooses, self.many = False, self.many if key == ENTER else key == "2"
            with contextlib.suppress(OSError):
                self.run.answers.keep(tray=self.many)
        order = [action.names.index(name) for name in names]
        low, high, places = action.low[order], action.high[order], self.places and self.places.each
        watch = alone.Watch(names, low, high, getattr(self.run.arm, "HELD", alone.HELD), self.run.arm.points, places or None)
        self.shift = alone.Shift(watch, time.monotonic(), self.run._at_start(), self.tray is not None, not self.several,
                                 picks=self.picks)
        self._from = time.time()
        self.run.screen.say("", *self.run._keeps(), "")

    def _sees(self) -> None:
        """Beside all that is asked: where people let go in the recordings that are here, and what the table is with nothing on it.
        Whatever is wrong with those, the arm does one thing at a time, and counts what it carried away."""
        try:
            one = self.run._recorded(lerobot_here.home())
            if one is not None:
                self._places = recorded_places.of(one.at, self.run.needs, self.run.arm)
            if tray.PROVEN:
                self._tray, why = (None, one_piece.NOT_HERE) if one is None else self._tray_at(one.at)
                if why:
                    print(f"one thing at a time: {why}", file=sys.stderr)
            elif self._places is not None and self._places.each and not self._places.several:

                threading.Thread(target=self._read_setup, args=(one.at,), daemon=True, name="seq-run-table-setup").start()
        except Exception:
            traceback.print_exc()

    def _tray_at(self, path: Path, **sampling: bool) -> tuple[Optional[tray.Tray], str]:
        needs = self.run.needs
        eyes = {camera["key"]: camera["feature"] for camera in needs.said["cameras"]}
        return tray.open_(path, list(needs.cameras), eyes, self.run.cameras.latest, **sampling)

    def _read_setup(self, path: Path) -> None:
        self._setup_tray, _ = self._tray_at(path, setup_only=True)

    def extra_items_at_start(self) -> bool:
        return self._setup_tray is not None and self._setup_tray.more_than_one()

    def table(self) -> None:
        """The recordings waited for, before the arm works by itself for the first time: later nothing changes."""
        reads, self._reads = self._reads, None
        if reads is None:
            return
        until = time.monotonic() + READS_S
        while reads.is_alive() and time.monotonic() < until:
            self.run.screen.live("       Looking through your recordings ...")
            reads.join(0.2)
        self.tray, self.places = self._tray, self._places
        if tray.TRAYS and not self.several:
            said = self.run.answers.said
            shown = said.get("trays") or {}
            known = bool(shown.get("episodes")) and shown.get("by") != weights_of(self.run.drive.policy)
            self.many, self.chooses = known or said.get("tray"), not known

    @property
    def picks(self) -> bool:
        """Whether what it learned is to pick things up and put them down: its recordings open and shut the gripper, and those that
        are here carry something. One that wipes or presses is done when somebody says so. WHY always, of a Universal Robots arm:
        its recordings may say what its gripper was told and not what it held, and it has to stand still for whoever reaches in."""
        if self.run.ur is not None:
            return True
        arm, action = self.run.arm, self.run.needs.action
        order, grips = [action.names.index(name) for name in arm.names], np.array(["gripper" in name for name in arm.names])
        opens = (action.high[order] - action.low[order] >= _OPENS * (arm.high - arm.low))[grips].any()
        return bool(opens) and (self.places is None or self.places.each != [])

    @property
    def several(self) -> bool:
        """Whether more than one may lie on the table: this computer sees them, or they lay there as it was recorded. Else somebody
        puts the next one there."""
        return self.tray is not None or self.places is not None and self.places.several or bool(self.many)

    @property
    def asks(self) -> bool:
        """Whether a key alone has it move again once it stood still, for the next one or whatever else it stood for: whoever puts
        that there has their hands under it. WHY a Universal Robots arm alone: it is too heavy to come down on a hand, as one on a
        desk may."""
        return self.run.ur is not None

    def work(self) -> Any:
        """The arm works, one after another, each from its start, until alone.Shift has it that this is over, or a key is
        pressed. What stopped it, for the menu; OVER: it ended by itself, and there is nothing to choose; ANEW."""
        if self.shift is None:
            self.table()
            self.leave(ENTER)
        drive, shift = self.run.drive, self.shift
        drive.watch, drive.goes_on, drive.asks, drive.left = self._watched, True, self.asks, False
        drive.shows = None if self.tray is None else self.tray.shown
        shift.begins()
        self._held = shift.done, 0
        self._slept()
        self.nobody, self.unanswered, back = True, None, False
        try:
            while True:
                stopped = self._looks(back) or self._works()
                first, drive.left = not drive.left, True
                if stopped.what == "back":
                    self.run.screen.ring()
                    stopped, back = self._enter("The internet is back. Take your hands away, then press Enter: "), False
                    if stopped is None:
                        continue
                if stopped.what == alone.OTHER:
                    stopped = self._clears()
                    if stopped is None and shift.watch.holding:
                        continue
                if stopped is not None:
                    if stopped.what in ("key", ANEW) or (cause := self._cause(stopped)) == "key":
                        return stopped
                    if cause == alone.INTERNET and first and shift.still:
                        self.unanswered = stopped
                        return stopped
                    slept = cause is None and stopped.what == "asleep"
                    over = None if slept else shift.after(stopped.what, time.monotonic(), cause)
                    on = slept or over is None and shift.keeps(stopped.what)
                    self._tells(stopped, over, on)
                    if on:
                        if (held := self._counts(True)) is not None:
                            return held if held.what in ("key", ANEW) else self._ends_by(held, self._cause(held))
                        back = False
                        continue
                    self.run.tries.passed()
                    if over is not None:
                        return self._over_now(stopped)
                    if stopped.what == alone.RESTS and self.asks and shift.fed:
                        back = True
                        continue
                stood = stopped is None or stopped.what not in (alone.DID, alone.NEXT)
                back = not (stood and self.asks)
                while (held := self._counts(stood) or self.run._go(self.run._at_start(), "Going back for the next one")) is not None:
                    if held.what in ("key", ANEW):
                        return held
                    over, stood = shift.after(held.what, time.monotonic(), self._cause(held)), True
                    self._tells(held, over)
                    if over is not None:
                        return self._over_now(held)
        except Exception:
            traceback.print_exc()
            return self._ends_by(Stop(BROKE, alone.BROKE), alone.BROKE)
        finally:
            drive.watch, drive.goes_on, drive.left, drive.shows, self.nobody = None, False, False, None, False

    def ends(self) -> Any:
        """Nobody pressed a key at the menu. Its first answer had not come: over, as after any other that stays away. Or it was over,
        and stood with something in its hand till its motors got warm."""
        stopped, self.unanswered, self.nobody = self.unanswered, None, True
        try:
            return self._lays_that_down() if stopped is None else self._ends_by(stopped, alone.INTERNET)
        finally:
            self.nobody = False

    def _ends_by(self, stopped: Any, cause: Optional[str]) -> Any:
        self.run.tries.passed()
        self.shift.after(stopped.what, time.monotonic(), cause)
        return self._over_now(stopped)

    def _lays_that_down(self) -> Any:
        """Before its motors let go by themselves, and all falls from up there: down slowly, with what it holds. Once: what stops it
        then is for whoever comes. OVER as it lies."""
        self.run.screen.say(f"       {time.strftime('%H:%M')}   {self._warmed()}")
        if (stopped := self.puts_down()) is not None:
            return stopped
        self.run.screen.say("       It lies down, its motors off.", *self._lies_there())
        return Stop(None, OVER)

    def puts_down(self) -> Any:
        """The bell, the seconds in which one stops it, and an arm that nobody may be beside lies down slowly, with what it has in its
        hand, its motors off. What kept it from that; None as it lies. WHY not once and no more, where a motor does not answer or this
        program errs again: left up, it falls hours later, as its motors let go by themselves. So they go off too where it cannot fall far."""
        run, stopped = self.run, None
        if not self.lies():
            return Stop(None, "stands")
        for more in reversed(range(DOWN_MOST)):
            try:
                stopped = self._counts(True) or run._lie_down(keeps=True)
            except Exception:
                traceback.print_exc()
                stopped = Stop(BROKE, alone.BROKE)
            if stopped is None or not (stopped.lost or stopped.what == alone.BROKE):
                break
            time.sleep(AGAIN_S * bool(more))
        if stopped is None or stopped.what != "key" and self._low():
            try:
                run.arm.release()
            finally:
                run.up = run._holds()
        return stopped if run.up is not False else None

    def _low(self) -> bool:
        """Whether it hardly falls from where it is, by its own word."""
        with contextlib.suppress(Exception):
            now, lay = (np.asarray(self.run.arm.points(np.asarray(at, float)))[..., 2] for at in (self.run.arm.read(), self.run.rest))
            return bool((now - lay).max() < DROPS_M)
        return False

    def broke(self) -> None:
        """Called in an `except`: something that nobody foresaw, wherever that was, and the arm is up. It is not left so: see puts_down().
        One with brakes stands as it always does."""
        run = self.run
        traceback.print_exc()
        run.screen.ring()
        run.screen.say("", f"       {time.strftime('%H:%M')}   {BROKE}")
        if run.ur is None and run.up is not False:
            self.puts_down()
        run.screen.say(*(["       It lies down, its motors off."] if run.up is False else []), *run.whose())

    def _counts(self, stood: bool) -> Any:
        """Before an arm that `stood` moves again with nobody's key: the bell, and the seconds in which one stops it. Where one alone
        has it move, that one. None, and it may go: whoever sees an arm stand reaches in, and so does who opened the lid of its
        computer. For them all of it begins anew; after a night it is over, unless it is that already and is only to lie down."""
        run, slept, naps = self.run, self._slept(), SLEPT_S if self.shift is not None and self.shift.over is None else math.inf
        if slept > naps:
            return asleep(slept)
        if not stood and slept <= NAP_S:
            return None
        while True:
            run.screen.ring()
            if self.asks:
                return self._enter("Take your hands away, then press Enter: ")
            came = counts_down(run.keys, run.screen, COUNTS_S, lambda left: f"       The arm moves in {left} s. Space stops it.")
            if came is not None:
                return Stop(None) if came else None
            if (slept := self._slept()) > naps:
                return asleep(slept)

    def _slept(self) -> float:
        """For how long this computer was asleep since this was asked last."""
        was, self._clocks = self._clocks, drift()
        return self._clocks - was

    def _next(self) -> Any:
        """The arm back at its start stands there, and somebody puts the next one on the table. None, and it sets off."""
        if self.asks:
            if self._missed:
                self.run.screen.say("       If one is there, move it a little.")
            return self._enter("Put the next one there and step away. Press Enter, and the arm moves: ")
        until, rung = time.monotonic() + NEXT_S, False
        while True:
            if (slept := self._slept()) > SLEPT_S:
                return asleep(slept)
            if slept > NAP_S:
                until, rung = time.monotonic() + NEXT_S, False
            if (left := until - time.monotonic()) <= 0:
                return None
            came = self.run.keys.came()
            if came == ENTER:
                self.shift.came()
                return None
            if came:
                return Stop(None)
            if left <= COUNTS_S and not rung:
                rung = True
                self.run.screen.ring()
            self.run.screen.live("       " + ("It missed: move that one." if self._missed else "Put the next one there.")
                                 + f" It moves in {int(left) + 1} s. Enter: now. Space: stop.")
            time.sleep(0.05)

    def _enter(self, prompt: str) -> Any:
        """Asked for the Enter that alone has it move: None at that, at any other key a stop. ANEW, where something is to be done
        first."""
        came = self.run._press(f"       {prompt}", _ANY)
        self._slept()
        if came != ENTER:
            return Stop(None)
        self.shift.came()
        return Stop(None, ANEW) if self.run.drive.policy is None or self.run.ur.kept() is not None else None

    def _works(self) -> Any:
        """One job, or as many as the policy goes on to by itself, until something stops the arm."""
        self.run._doing = "Moving slowly"
        self.run.tries.go(self.run.drive.policy)
        self.shift.tried *= self.run.tries.now
        if self.tray is None:
            return self.run.drive.work()
        self.tray.works()
        try:
            return self.run.drive.work()
        finally:
            self.tray.rests()

    def _looks(self, back: bool) -> Any:
        """The arm at its start, `back` there from work, or with something in its hand: None, and it sets off. Where the table is
        seen, that is once one thing on it is shown alone; else a stop: nothing is left, or none that it can pick up, or something
        else is there."""
        tray, shift = self.tray, self.shift
        if shift.watch.holding:
            return None
        if tray is None:
            return self._next() if back and shift.fed else None
        since = began = time.monotonic()
        known = False
        while not self.run.keys.pressed():
            before, known, now = known, tray.look(), time.monotonic()
            if known:
                self._did(shift.counts(tray.left))
            if known and tray.left and not tray.stuck:
                return self._counts(now - began > COUNTS_S)
            if known or now - since > OTHER_S:
                return Stop(None, alone.IDLE if known else alone.STUCK)
            since = since if known == before else now
            if self._warm_now(now):
                return Stop(None, alone.HOT)
            self.run.screen.live("       Looking at the table. Space stops it." if now - since < 3 else
                             "       Something else is on the table. The arm waits. Space stops it.")
            time.sleep(0.1)
        return Stop(None)

    def _clears(self) -> Any:
        """Something reached into the picture, a hand for all that is known, and the arm stands where it was: None once
        that is gone."""
        since = clear = time.monotonic()
        self.run.screen.ring()
        self.run.screen.say(f"       {time.strftime('%H:%M')}   Something reached in. The arm stands still until it is gone.")
        while not self.run.keys.pressed():
            now = time.monotonic()
            clear = clear if self.tray.clear() else now
            if now - clear > tray.CLEAR_S:
                return self._counts(self.shift.watch.holding)
            if now - since > OTHER_S:
                return Stop(None, alone.HOLDING if self.shift.watch.holding else alone.STUCK)
            self.run.screen.live(f"       The arm stands still for {_clock(now - since)}. Space stops it.")
            time.sleep(0.1)
        return Stop(None)

    def _warm_now(self, now: float) -> bool:
        """Whether one of its motors is near letting go, looked at every FEELS_S: that takes a read of its own."""
        if now - self._felt <= FEELS_S:
            return False
        self._felt = now
        return self.warm()

    def warm(self) -> bool:
        """The same, looked at now."""
        heat = self.run.arm.heat()
        if heat is None or heat[1] < heat[2] - alone.COOLER:
            return False
        self._heat = heat
        return True

    def _warmed(self) -> str:
        from seq.run.loop import called

        print("%s: %d C, and it lets go near %d" % self._heat, file=sys.stderr)
        said = called(self._heat[0])
        return f"{said[:1].upper()}{said[1:]} got warm. Let it cool before you go on."

    def _watched(self, now: float, joints: np.ndarray, goal: np.ndarray) -> Optional[str]:
        """Told of each goal, on the thread at the motors: a word stops the arm."""
        shift, own = self.shift, getattr(self.run.arm, "grips", None)
        done = shift.done
        word = shift.step(now, joints, goal, None if own is None else own())
        if shift.done != done:
            self._did(shift.done - done)
        if self.tray is not None and self.tray.other:
            return alone.OTHER
        return alone.HOT if self._warm_now(now) else word

    def _did(self, count: Optional[int]) -> None:
        """A line for each time that it did some; for one that it let go of where that is not away from the table; and for one said to
        be done that it is not: less than none."""
        let_go, self._let_go = self._let_go, False
        if count is None:
            return
        if count > 0:
            self.last = time.strftime("%H:%M")
            self.run.screen.say(f"       {self.last}   {self.shift.done} done")
        elif count or let_go:
            self.run.screen.say(f"       {time.strftime('%H:%M')}   It dropped one on the table.")

    def told(self, did: bool) -> None:
        """Somebody saw its last try, and says whether it `did` it: what the screen and the mail count goes by that."""
        shift, clock = self.shift, time.strftime("%H:%M")
        if not shift.picks:
            return
        done = shift.done
        shift.told(did)
        self._theirs += did
        if shift.done != done:
            self.last = clock if did else self.last
            self.run.screen.say(f"       {clock}   {shift.done} done")

    @property
    def own(self) -> int:
        """How many of those done nobody gave a word on."""
        return max(0, self.shift.done - self._theirs)

    def _cause(self, stopped: Any) -> Optional[str]:
        """Which end it is that `stopped` an arm with nobody there; None where it goes back to its start and tries again; "key" where
        somebody is there after all.
        WHY never after a stop of the arm's own, nor where something held it back twice: that is somebody at its red button,
        or a hand in its way."""
        from sequence_ai.errors import OutOfCredit, Unavailable

        self._let_go = self._let_go or stopped.what == alone.DID
        done, held = self.shift.done, self._held[1] if self._held[0] == self.shift.done else 0
        self._held = done, held + (stopped.what == "held back")
        if stopped.lost or stopped.what in ("taken over", "turned") or self._held[1] >= HELD_MOST:
            return alone.ROBOT
        if stopped.what == "asleep" and stopped.seconds > SLEPT_S:
            return alone.ASLEEP
        if stopped.what == "no answer" or isinstance(stopped.error, Unavailable):
            return alone.INTERNET
        if isinstance(stopped.error, OutOfCredit):
            return alone.CREDIT
        if stopped.what == "camera":
            until = time.monotonic() + SEES_S
            self.run.screen.live("       A camera sends no new picture. The arm waits for it. Space stops it.")
            while not self.run.drive.sees():
                if self.run.keys.pressed():
                    return "key"
                if time.monotonic() > until:
                    return alone.ROBOT
                time.sleep(0.2)
            return None
        return stopped.what if stopped.what in (alone.HOT, alone.STUCK) else None

    def _tells(self, stopped: Any, over: Optional[str], on: bool = False) -> None:
        """A line for what stopped it by itself, but for one done, which has its own. `on`: it goes on from there."""
        rests = stopped.what == alone.RESTS and self.asks
        self._missed = stopped.what == alone.NEXT or rests
        if stopped.what in (alone.DID, alone.RESTS) and not rests or over is not None:
            return
        if stopped.what == alone.NEXT:
            self.run.screen.say(f"       {time.strftime('%H:%M')}   " + (
                f"It missed {alone.EMPTY_BACK} times." if self.shift.fed else
                f"It missed {alone.EMPTY_ONE} times over one. It tries another."))
            return
        why = self.run._why(stopped)
        if stopped.what in ("further", "faster", "held back"):
            print(*why, sep="\n", file=sys.stderr)
            why = []
        said = ("It stood still." if stopped.what in (alone.AGAIN, alone.RESTS) else
                "Something touched it." if stopped.what == "held back" else
                f"This computer stood still for {stopped.seconds:.1f} seconds, and the arm with it." if stopped.what == "asleep" else
                why[0].strip() if why else "It stopped.")
        then = "" if rests or on and self.asks else " It goes on." if on else (
            f" It goes back and tries again{' once you press Enter' if self.asks else ''}.")
        self.run.screen.say(f"       {time.strftime('%H:%M')}   {said}{then}")

    def _over_now(self, stopped: Any) -> Any:
        """It is over with nobody there: its GPU given back, the arm laid down where that is known to be safe, its owner
        written to. OVER, or what whoever comes sees to first: one that holds something, or that something stopped, is moved
        by nobody's absence, and no stop of an arm's own is ever taken back here. WHY one with brakes does not go back to its start
        either: it has nothing to lie down for, and whoever comes to see why it stopped is near it by then."""
        shift, arm, at = self.shift, self.run.arm, time.time()
        assert arm is not None and self.run.platform is not None
        self.run._give_back(at - stopped.seconds if shift.over == alone.ASLEEP else at)
        off, usd = self.run.bill.in_all() if self.run.bill is not None else (None, None)
        brakes = self.run.ur is not None
        has = brakes and self.run.ur.holds()
        if has and shift.over not in (alone.ROBOT, alone.ASLEEP):
            shift.over = alone.HOLDING
        clock, why = time.strftime("%H:%M"), self._ended_for(stopped)


        keeps = has or shift.watch.holding or shift.watch.unsure and shift.over in (alone.HOT, alone.ROBOT, alone.ASLEEP, alone.BROKE)

        stands = brakes or keeps and not self.lies() or (
            shift.over in (alone.HOLDING, alone.ROBOT, alone.ASLEEP) or stopped.what == alone.STUCK)
        left: Any = None
        self.run.screen.say(f"       {clock}   {why}" + (" It stands still." if stands else ""))
        if not stands and (pressed := self._counts(True)) is not None:
            return pressed
        if not stands:
            left = self.run._lie_down(keeps=keeps) if self.lies() else self.run._go(self.run._at_start(), "Going back")
            stands = left is not None
            if left is not None and left.what == alone.HOLDING:
                shift.over = alone.HOLDING
            if not stands and self.lies():
                try:
                    arm.release()
                finally:
                    self.run.up = self.run._holds()
        lies = arm.turns_off and self.run.up is False
        holds = shift.over == alone.HOLDING or keeps and not lies
        mails = self.run.record and self.run.platform.mails_to
        seen = None
        with contextlib.suppress(Exception):
            seen = self.run.tries.sees(self.run.cameras.latest()) if mails else None
        report = {
            "id": uuid.uuid4().hex, "began_at": _iso(self._from), "ended_at": _iso(at),
            "done": shift.done if shift.picks else None,
            "missed": shift.empty + shift.drops, "left": shift.left, "holding": holds,
            "why": alone.STUCK if stopped.what == "held back" else alone.ROBOT if shift.over == alone.BROKE else shift.over,
            "arm": "lies" if lies else "stands", "usd": usd, "gpu_off_at": off and _iso(off), "picture": seen}
        if report["why"] in (alone.CREDIT, alone.HOLDING) and (reason := billing_reason(stopped.error)):
            report["billing_reason"] = reason
        self.mail = _Mail(self.run.platform, self.run.newer.runs, report)
        self.run.screen.ring()
        self.run.screen.say(*self._sum(clock, why, lies, holds, off, usd))
        if brakes and shift.over not in (alone.HOLDING, alone.ROBOT, alone.ASLEEP) and stopped.what != alone.STUCK:
            self.run.ur.over()
            return Stop(None, OVER)
        if lies:
            return Stop(None, OVER)
        threading.Thread(target=self._mail_beside, daemon=True, name="seq-run-mail").start()
        said = stopped if shift.over in (alone.ROBOT, alone.ASLEEP) and stopped.what != alone.STUCK else Stop(None, "stands")

        if holds and self.lies() and shift.over != alone.ROBOT and (left is None or left.what == alone.HOLDING):
            self.standing = said
        return said

    def _ended_for(self, stopped: Any) -> str:
        """Why it ended by itself, in a sentence."""
        from sequence_ai.errors import OutOfCredit

        shift, over = self.shift, self.shift.over
        said, *then = self.run._why(stopped) or ["it stopped by itself."]
        said = said.strip().removeprefix("Stopped: ")
        self._pays = then if isinstance(stopped.error, OutOfCredit) else []
        if stopped.lost and self.run.ur is not None:
            said = said.partition(". ")[0].rstrip(".") + "."
        said = said[:1].upper() + said[1:]
        if over == alone.HOLDING and (stopped.why or stopped.error):
            return f"{said} The arm holds something."
        if over == alone.NOTHING_LEFT:
            left = shift.left
            return (f"{left} {'is' if left == 1 else 'are'} left: it could not pick {'it' if left == 1 else 'them'} up." if left else
                    "Nothing is left on the table." if left == 0 else
                    "It finds nothing more to pick up." if shift.done else
                    f"It missed {'once' if shift.row == 1 else f'{shift.row} times in a row'}." if shift.row else
                    "It finds nothing to pick up.")
        if over == alone.HOT:
            return self._warmed()
        if over == alone.STUCK and stopped.what == alone.IDLE:
            return f"It stood still for {round(alone.IDLE_S / 60)} minutes."
        return {alone.HOLDING: "It holds something, and does not go on with it.",
                alone.ASLEEP: "This computer was asleep.",
                alone.STUCK: "Something else is on the table." if stopped.what == alone.STUCK else
                f"It went back {alone.AGAIN_MOST} times, and did not get on with it.",
                alone.TIME: f"It worked for {round(alone.LONGEST_S / 3600)} hours."}.get(over) or said

    def _sum(self, clock: str, why: str, lies: bool, holds: bool, off: Optional[float], usd: Optional[float]) -> List[str]:
        """What whoever comes back reads first: the mail has the same."""
        shift, cost = self.shift, None if usd is None else f"about ${usd:.2f}" if usd else "less than $0.01"
        did = "It worked for" if not shift.picks else f"About {shift.done} done in" if shift.done else "None done in"
        how = ("It lies down, its motors off." if lies else "It stands still, and keeps holding what it has." if holds else
               "It stands still.")
        until = off and time.strftime("%H:%M", time.localtime(off + 59))

        billed = "" if not off else (f" The ${usd:.2f} is until {until}, when its {self.run.price.what} turns off." if usd else
                                     f" Nothing is billed after {until}.")
        said = shift.over == alone.TIME and not shift.picks
        lines = ["", f"       {did} {about(time.monotonic() - shift.began)}{f', {cost}' if cost else ''}. It stopped by itself at {clock}"
                     + ("." if said else f": {why[:1].lower() + why[1:]}"),
                 f"       {how}{billed}", ""]
        if shift.over == alone.NOTHING_LEFT and (shift.left or shift.row) and not self.run.learns.offers:
            lines.append("       If one is left there, add more recordings." if shift.done else "       If it misses, add more recordings.")
        if shift.over == alone.BROKE:
            lines += [*self.run.whose(), ""]
        if holds:
            lines.append("       Take hold of that, then press 4: its gripper opens.")
        lines += self._pays
        return lines + self._lies_there() if lies else lines

    def _lies_there(self) -> List[str]:
        """Of an arm that lies: what it had in its hand, and how to go on."""
        held = self.shift.watch.holding or self.shift.over == alone.HOLDING
        return ["       It held something as it lay down, and let go of it there."] * held + (
            [f"       To go on:  {self.run.again}"] * (not self.run.learns.offers))

    def lies(self) -> bool:
        """Whether the arm can be laid down with nobody there: as it lay before it was taken up."""
        return self.run.arm is not None and self.run.arm.lies_down and self.run.rest is not None

    def ending(self) -> str:
        """What the arm does where ends() is called, in words to stand after "it"."""
        return ("stands still" if self.run.ur is not None or self.shift.watch.holding else
                "lies down" if self.lies() else "goes back to its start")

    def mailed(self) -> None:
        """The mail on its way, waited for as the command ends: any key ends that."""
        mail, to = self.mail, self.run.platform.mails_to
        self.run.keys.fresh()
        while mail is not None and not mail.over.wait(0.5):
            if self.run.keys.pressed():
                self.run.screen.say("       " + ("The mail about it was not sent." if to else "This run was not recorded."))
                self.mail = None
                return
            what, does = ("The mail", "goes out") if to else ("The record of this run", "is kept")
            self.run.screen.live("       " + (f"{what} {does} as soon as the internet is back. Any key closes this." if mail.unreached
                                              else "Writing you a mail ..." if to else "Recording this run ..."))
        self._mail_said()

    def _mail_beside(self) -> None:
        """The same beside the menu, which waits for a key under it."""
        self._mail_said()
        self.run.screen.live("       ")

    def _mail_said(self) -> None:
        """Once it is out, or is not to be."""
        mail = self.mail
        if mail is not None:
            mail.over.wait()
            if self.mail is mail:
                self.mail = None
                if mail.to:
                    self.run.screen.say(f"       A mail about it went to {mail.to}.")
                elif mail.kept:
                    self.run.screen.say("       This run is recorded" + (
                        ", but the mail about it is not confirmed as sent." if self.run.platform.mails_to else "."))




_ADD_CREDIT = re.compile(r" - add (?:credit|a credit card) on the Billing page")


def billing_reason(error: Optional[BaseException]) -> Optional[str]:
    """What an arm's account has to see to before it goes on, as the mail to its owner is told it; None where that is
    nothing of money, or nothing that this knows."""
    from sequence_ai.errors import OutOfCredit

    if not isinstance(error, OutOfCredit):
        return None
    reason = error.details.get("reason")
    if reason == "unpaid_charge" or error.code == "card_required" and reason in ("card_needs_confirmation", "card_declined"):
        return reason
    if error.code in ("card_required", "budget_exhausted"):
        return error.code
    return "insufficient_credit" if _ADD_CREDIT.search(error.message) else None


class _Mail:
    """What came of an arm left alone, on its way to its owner on a thread of its own, once the platform is reached."""

    def __init__(self, platform: Platform, runs: str, said: Dict[str, Any], *,
                 send: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        self.over, self.to, self.kept, self.unreached = threading.Event(), None, False, False
        self._ask = send or platform.ended, runs, said
        threading.Thread(target=self._send, daemon=True, name="seq-run-mail-out").start()

    def _send(self) -> None:
        from sequence_ai.errors import SequencesError, Unavailable

        ended, runs, said = self._ask
        wait, asked, until = BACK_S, 0, time.monotonic() + TRIES_S
        try:
            while asked < MAILS and time.monotonic() < until:
                try:
                    answer = ended(runs, said)
                    self.to, self.kept = answer.get("to"), answer.get("state") == "recorded"
                    return
                except Unavailable as exc:
                    self.unreached, asked = exc.status is None, asked + (exc.status is not None)
                time.sleep(wait)
                wait = min(60.0, 2 * wait)
        except SequencesError as exc:
            print(f"no mail: {exc}", file=sys.stderr)
        finally:
            self.over.set()


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
