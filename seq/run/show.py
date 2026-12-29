"""
The job shown where the policy missed it: the arm somebody recorded with in their hand, and this one follows it.

In one sentence: the leader, told from every other arm by its calibration file, opened and only ever read (_Hand) → how
its joints stand beside this arm's, a line that changes until the two are alike (_alike) → Enter: this arm goes where
the hand goes, a goal a step, by the loop's own limits and stops (_led) → a key: one episode that a person drove from
end to end, among the tries of the policy, for its next training to learn from.

WHY nothing follows before they stand alike: this arm would set off for wherever the leader happens to lie.
WHY each way out of it waits for a key before this arm goes back: whoever stopped it may have had a finger in it.
WHY the hand may take it past where the recordings went, to the ends of its calibration: they lack this place. No faster
than them, though, and a hand that gets away is not run after: a leader that is dropped is one that falls.
"""
from __future__ import annotations

import contextlib
import re
import time
from dataclasses import replace
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np

from seq.run import command
from seq.run.keys import CTRL_C, ENTER, LINE
from seq.run.loop import _ASTRAY, _BEHIND, _EASE_S, _FAST, _GENTLE, _READS, CAMERA, KEY, Drive, Stopped, _joint, _Stop, called
from seq.run.robot import Halt, Lost

HAND = "hand"



_ALIKE, _SHARE = 15.0, 0.75
_LEAP = 3
_LEAST_S = 2.0
_STILL = 5.0
_LOOKS_S = 0.05
OTHERS = command.NUMBERS + CTRL_C
_LOST = "What you just showed it is not kept."


class _Hand:
    """The arm somebody moves by hand, open. Nothing is ever written to its motors: one that came on pulls at a hand."""

    def __init__(self, lerobot: Any, kind: Any, found: Any, units: str) -> None:
        from seq.run import find
        from seq.run.arms import _Arm

        self.name = find._name(found)
        self._arm = _Arm(lerobot, kind, found, units)
        self.close = self._arm.close

    def read(self) -> np.ndarray:
        try:
            return self._arm.read()
        except Lost as lost:
            raise Lost(f"{self.name}: {lost}") from lost


def show(run: Any) -> Tuple[int, Optional[Stopped]]:
    """`run`, a command._Run whose arm stands at its start, the table as it was missed: how many times the job was shown
    there, and what stopped the arm away from its start, None where it stands there again."""
    shown, screen, missed = 0, run.screen, run.tries.missed[:-1]
    hand = _leader(run) if run.tries._recording is not None else None
    if hand is None or isinstance(hand, str) and run.no_leader:
        return shown, None
    its_own = run.tries.not_kept()
    place = ("Put the table back as it was when it missed. That" if run.touched else
             "Leave the table as it is: here, where it missed,")
    screen.say(*(["", f"       That one is not kept: {its_own}."] if its_own else []), "",
               f"       {place} is where to show it the job, once.")
    try:
        while run.tries._recording is not None:
            hand = hand or _leader(run)
            if hand is None:
                break
            if isinstance(hand, str):
                screen.say("", f"       {hand}")
                key = run._press("       Press Enter to look again, or S to go on without it: ", f"{ENTER}sS{OTHERS}")
                if key != ENTER:
                    run.no_leader = key in "sS"
                    return shown, None if run.no_leader else Stopped()
                hand = None
                continue
            screen.say("", f"       Take {hand.name} in your hand, and hold it the way this arm stands.",
                       "       S leaves this place out.", "")
            try:
                key = _alike(run, hand)
            except Lost as lost:
                screen.live("")
                hand.close()
                hand = re.sub("^the ", "The ", str(lost))
                continue
            if key != ENTER:
                return shown, None if key in "sS" else Stopped()

            run.touched = True
            stopped, why = _follow(run, hand)
            if stopped.what not in (KEY, HAND):
                run.tries.over(None)
                return shown, replace(stopped, why=f"{stopped.why} {_LOST}")
            run.keys.settle()
            if stopped.what == HAND:
                hand.close()
                hand = None
            if why:
                run.tries.over(None)
                screen.say("", f"       {why}", "",
                           "       Enter   go back slowly, to be shown it again",
                           "       S       go back slowly, and leave this place out", "")
                key = run._press("       ", f"{ENTER}sS{OTHERS}")
                again = key == ENTER
            else:
                key = _kept(run)
                shown += key not in "xX"
                again = key in "aAxX"
                if shown:
                    run.tries.missed = missed
            if key in OTHERS:
                return shown, Stopped()
            away = run._go(run._at_start())
            if away is not None or not again:
                return shown, away
            screen.say("       It is there, holding still.", "", "       Put the table back as it was when it missed.")
        return shown, None
    finally:
        if hand is not None and not isinstance(hand, str):
            hand.close()


def _kept(run: Any) -> str:
    """What to do with the one just shown: it is kept but for X, whatever else ends the question."""
    key = ""
    try:
        run.screen.say("", "       Kept: this is what it learns from the next time you train it.", "",
                       "       Enter   go back slowly, and on to the next try",
                       "       A       go back slowly, and show it here once more",
                       "       X       that one went wrong: throw it away, go back slowly, and show it again", "")
        key = run._press("       ", f"{ENTER}aAxX{OTHERS}")
    finally:
        if key and key in "xX":
            run.tries.over(None)
        else:
            run.tries.shown()
    return key


def _leader(run: Any) -> Union[_Hand, str, None]:
    """The arm they move by hand, on this computer's USB, open; else why there is none to show the job with. None: they
    have none, as this arm is no LeRobot's, or none was ever calibrated here and none is plugged in."""
    from seq.run import arms, find

    if run.here.found is None:
        return None
    ports = [port for port in arms.look(run.lerobot, run.kind) if port.port != run.here.found.port]
    there = [port.arm for port in ports if port.arm is not None and port.arm.role != arms.FOLLOWER]
    why = ""
    for arm in sorted(there, key=lambda arm: arm.role is None):
        name = find._name(arm, "The")
        if arm.missing:
            why = why or f"{name}: {find._missing(arm.missing, len(run.kind.motors))}"
        elif not arm.calibrated:
            why = why or (f"{name} is not calibrated. In another terminal:  lerobot-calibrate "
                          f"--teleop.type=so101_leader --teleop.port={arm.port} --teleop.id=my_leader")
        elif not arm.loose:
            why = why or f"{name} holds itself up, and no hand moves it like that. Turn its power off and on."
        else:
            with contextlib.suppress(Halt):
                return _Hand(run.lerobot, run.kind, arm, run.here.units)
    if why:
        return why
    names = sorted({file.stem for file in run.lerobot.calibration.glob("teleoperators/so*_leader/*.json")})
    name = names[0] if len(names) == 1 else "the arm you move by hand"
    states = {port.state: port.port for port in ports}
    if arms.BUSY in states:
        return f"Another program is using {name}. Close it: lerobot-record or lerobot-teleoperate, most likely."
    if arms.NO_POWER in states:
        return f"The USB cable of {name} is in, but none of its motors answer. Turn on its own power."
    if arms.NO_PERMISSION in states:
        return (f"This computer does not let you use the USB port of {name} yet. In another terminal:  "
                f"sudo chmod 666 {states[arms.NO_PERMISSION]}")
    if not names:
        return None
    return (f"{names[0] if len(names) == 1 else 'The arm you move by hand'} is not plugged in. It needs two cables: USB "
            "to this computer, and its own power.")


def _alike(run: Any, hand: Any) -> str:
    """The key pressed while the leader is looked at: Enter counts once it stands as this arm does, and not before."""
    stands, near = run.drive.goal if run.drive.goal is not None else run.arm.goal(), _near(run.drive)
    run.keys.fresh()
    since, line, unread = time.monotonic(), "", 0
    while True:
        try:
            off, unread = np.abs(hand.read() - stands), 0
        except Lost:
            unread += 1
            if unread >= _READS:
                raise
            continue
        far, said = int((off > near).sum()), "       Alike. Press Enter, and this arm follows your hand: "
        if far:

            most, degrees = int(np.argmax(off / near)), off * getattr(run.arm, "degrees", 1.0)
            by = f"{degrees[most]:.0f} degrees" if run.drive._body[most] else f"{off[most]:.0f}%"
            said = f"       Not yet alike: {called(_joint(run.arm.names[most]))} by {by}"
            said += f", and {far - 1} more" if far > 1 else ""
        if said != line:
            line = said
            run.screen.live(line)
        key = run.keys.ask(f"sS{OTHERS}{'' if far else ENTER}", _LOOKS_S)
        if key == LINE:
            since = time.monotonic()
            run._no_shell(line)
        elif key is not None:
            run.screen.say(line if key in (ENTER, CTRL_C) else f"       {key}")
            return key
        if run.drive.policy is not None and time.monotonic() - since > command.ALONE_S:
            run._alone(line)


def _near(drive: Drive) -> np.ndarray:
    """How far from this arm's each joint of the leader may stand, and Enter has this arm come to it."""
    return np.minimum(_ALIKE, _SHARE * drive.bounds.reach)


def _follow(run: Any, hand: Any) -> Tuple[Stopped, str]:
    """This arm led by the hand until a key, or a stop, each step of it kept as a person's. And what to say where it is
    not kept: "" where it is."""
    drawn, lasted, went = 0.0, 0.0, 0.0

    def tell(seconds: float, far: float) -> None:
        nonlocal drawn, lasted, went
        lasted, went = seconds, far
        if time.monotonic() - drawn >= 0.5:
            drawn = time.monotonic()
            run.screen.live(f"       Recording {command._clock(seconds)}. This arm follows your hand. Press Space when "
                            "it is done.")

    def kept(*step: Any) -> None:
        run.tries.step(*step, by_hand=True)

    stopped = led(run.drive, hand, kept, tell)
    lost = run.tries.not_kept()
    if stopped.what != KEY:
        return stopped, f"Stopped: {stopped.why} {_LOST}"
    if lasted < _LEAST_S:
        return stopped, "That was too short to be the job, and is not kept."
    if went < _STILL:
        return stopped, f"{hand.name} stood still in your hand, so that one is not kept."
    return stopped, f"That one is not kept: {lost}." if lost else ""


def led(drive: Drive, hand: Any, kept: Callable[..., None], tell: Callable[[float, float], None]) -> Stopped:
    """`drive`'s arm where `hand` is, until it is stopped: Drive.work(), with a hand in place of the policy. `tell` is
    called each step: how many seconds it has followed, and how far any joint of the hand has gone from where it was."""
    stopped = drive._until_stopped(lambda: _led(drive, hand, kept, tell))
    assert stopped is not None
    return stopped


def _led(drive: Drive, hand: Any, kept: Callable[..., None], tell: Callable[[float, float], None]) -> None:
    bounds, body, step_s = drive.bounds, drive._body, 1 / drive._needs.hz
    gentle = np.minimum(bounds.slow * step_s, bounds.max_step)
    leap = np.where(body, np.maximum(_LEAP * bounds.max_step, _BEHIND), np.inf)
    was: Optional[np.ndarray] = None
    was_at, unread = 0.0, 0
    first: Optional[np.ndarray] = None
    began, went = 0.0, 0.0
    while True:
        joints, at, asked = drive._look(step_s), None, time.monotonic()
        try:
            at, unread = hand.read(), 0
        except Lost as lost:
            unread += 1
            if unread >= _READS:
                raise _Stop(Stopped(str(lost), HAND)) from lost
        if joints is None or at is None:
            drive._pause(step_s)
            continue
        drive._held_back(joints, though_it_moves=False)
        pictures, missing = drive._pictures()
        if missing is not None:
            raise _Stop(Stopped(f"the {missing} camera sends no new picture.", CAMERA, missing))
        now = time.monotonic()
        if was is not None and (over := np.abs(at - was) - leap * max(1.0, (now - was_at) / step_s)).max() > 0:
            joint = _joint(drive._arm.names[int(np.argmax(over))])
            raise _Stop(Stopped(f"{hand.name} leapt further than a hand moves it, at {called(joint)}. Did it slip out of yours?",
                                HAND, joint))
        was, was_at = at, asked
        aim = drive._within(at)
        assert drive.goal is not None
        if (np.abs(aim - drive.goal) > bounds.reach)[body].any() or bounds.travel(drive.goal, aim) > _ASTRAY:
            raise _Stop(Stopped("your hand was faster than this arm may follow it: no faster than in your recordings.",
                                HAND))
        if first is None:
            first, began = at, now
        went = max(went, float(np.abs(at - first).max()))
        share = min(1.0, (now - began) / _EASE_S)
        drive._towards(aim, gentle + share * (bounds.max_step - gentle), (_GENTLE + share * (_FAST - _GENTLE)) * step_s)
        kept(now, joints, pictures, drive.goal)
        tell(now - began, went)
        drive._pause(step_s)
