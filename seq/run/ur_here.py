"""
A Universal Robots arm at `sequence run`: its recordings' numbers read as its own, and all that is said and done beside
it that an arm of LeRobot's has no need of - an address, a tablet, brakes, a red button, and stops of its own.

In one sentence: the recordings say it is one, or whoever runs this does (of) → its joints by their names, in degrees
whatever they were recorded in (angles) → its address, its tablet on Remote Control, its gripper (Ur.find) → UrNeeds: what
the policy is sent and answers stays in its recordings' numbers, and everything else here is in the arm's → from then on,
whatever keeps the arm from being moved is said, and seen to at an Enter of its own (clear, see_to).

WHY each doubt is a question: radians taken for degrees, or a gripper the wrong way round, raise no error anywhere. The
arm moves wrong, beside somebody.
WHY it is never unlocked, turned on or let go of but by a key that says so: somebody may be held by it.
"""
from __future__ import annotations

import contextlib
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from seq.run import command, lerobot_here, robotiq, ur
from seq.run.find import Here
from seq.run.keys import CTRL_C, ENTER, LINE, counts_down
from seq.run.loop import _GENTLE, Stopped
from seq.run.needs import DEGREES, Joints, Needs, Start, _positions
from seq.run.robot import TICK, Halt, Lost, Picture, Trouble
from sequence_ai.base.contract.robot_io import _words

_NAMED = re.compile(r"(?:^|[^a-z])ur(?:$|[^a-z])|universal.?robots?")
_MODEL = re.compile(r"(?:^|[^a-z])ur[ _-]?(\d+e?)(?![a-z0-9])")
_GRIPS = {"gripper", "grip", "finger", "fingers", "robotiq", "jaw", "jaws", "claw", "hande"}

_NO_ANGLE = {"x", "y", "z", "rx", "ry", "rz", "qx", "qy", "qz", "qw", "roll", "pitch", "yaw", "tcp", "ee", "eef", "pose",
             "qd", "qdd", "vel", "velocity", "speed", "acceleration", "torque", "effort", "force", "current", "delta"}
_RADIANS, _DEGREES = {"rad", "rads", "radian", "radians"}, {"deg", "degs", "degree", "degrees"}
_RADIAN = float(np.degrees(1))
_WHOLE = 6.34
_STRAIGHT = 35.0
_FULL = (0.05, 0.085, 0.14, 0.8, 1.0, 100.0, 255.0)

_HOLDS_M = 0.2
_DOWN_S = 0.8
_FINDS_S = 15.0
_TELLS_S = 2.0
_LOOSE_S = 0.5
_LATE_S = 0.25

_NOWHERE = "0.0.0.0"
_AGAIN_S = 0.05
_LOOKS_S = 0.3
_GRIPS_S = 1.5
_TAKES_S = 10.0
_UP_S = 1.0

GONE = "gone"
_OTHER = {"open": "shut", "shut": "open"}

NO_JOINTS = ("Your recordings do not hold the angles of its six joints, and sequence run moves a Universal Robots arm by "
             "those alone.")


class Unread(Exception):
    """Why a policy's numbers cannot move this arm, for whoever recorded them."""


class Doubt(Exception):
    """Its joints' numbers have the arm stretched out along the table. It was, or they are none of its joints'."""





@dataclass(frozen=True)
class Lane:
    """The numbers of the state, or of the action, beside the arm's own: a row for each of ur.JOINTS, then for its
    gripper."""

    at: np.ndarray
    by: np.ndarray
    zero: np.ndarray

    def ours(self, theirs: Any) -> np.ndarray:
        return np.asarray(theirs, np.float64)[..., self.at] * self.by + self.zero

    def theirs(self, ours: np.ndarray) -> np.ndarray:
        out = np.empty(np.shape(ours))
        out[..., self.at] = (np.asarray(ours, np.float64) - self.zero) / self.by
        return out

    def ends(self, its: Joints) -> np.ndarray:
        """As far as each went, the least first."""
        return np.sort([self.ours(its.low), self.ours(its.high)], axis=0)

    def joints(self, its: Joints) -> Joints:
        return Joints(its.key, (*ur.JOINTS, ur.GRIPPER)[:len(self.at)], *self.ends(its), DEGREES)

    def body(self) -> "Lane":
        return Lane(self.at[:6], self.by[:6], self.zero[:6])


@dataclass(frozen=True)
class UrNeeds(Needs):
    """What a policy reads and answers, in the arm's own numbers and names. What it is sent, and its answer as it comes,
    are in its recordings' (`theirs`)."""

    theirs: Any = None
    lanes: Tuple[Lane, ...] = ()
    told: Optional[Callable[[], float]] = None


    def observation(self, joints: Mapping[str, float], pictures: Mapping[str, Picture],
                    task: Optional[str] = None) -> Dict[str, Any]:
        ours = np.array([joints[name] for name in self.state.names])
        if self.told is not None:
            ends = np.array([self.state.low[6], self.state.high[6]])
            ours[6] = ends[np.abs(ends - self.told()).argmin()]
        its = self.lanes[0].theirs(ours)
        return self.theirs.observation(dict(zip(self.theirs.state.names, its)), pictures, task)

    def rows(self, answer: Any) -> np.ndarray:
        return self.lanes[1].ours(self.theirs.rows(answer))

    def joints(self, state: np.ndarray, action: np.ndarray, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        return self.lanes[0].ours(state), self.lanes[1].ours(action)

    def recorded(self, goal: np.ndarray) -> np.ndarray:
        return self.lanes[1].theirs(goal)


def angles(needs: Needs, bent: Optional[bool] = None) -> Tuple[Lane, Lane]:
    """Which of the state's numbers, and of the action's, each joint is, and what one of them is in degrees; the
    gripper's row says only where it is. Unread for recordings of anything else. Doubt where only whoever made them
    knows: `bent` is then their word on it, whether the arm was bent."""
    state, action = needs.state, needs.action
    at, to = _places(state.names), _places(action.names)
    if at is None or to is None or len(at) != len(to):
        raise Unread(NO_JOINTS)
    if state.low is None or state.high is None or action.low is None or action.high is None:
        raise Unread("Your recordings do not say how far each joint of it went.")

    by = _said(state, at) or (_RADIAN if max(np.abs(state.low[at[:6]]).max(), np.abs(state.high[at[:6]]).max()) <= _WHOLE
                              else 1.0)
    begins = (needs.start.mean if needs.start is not None else (state.low + state.high) / 2)[at]
    if not _said(state, at) and bent is not False and _stretched(begins * by):
        if bent is None:
            raise Doubt
        by = 1.0 if by == _RADIAN else _RADIAN

        if _stretched(begins * by) or max(-state.low[at[:5]].min(), state.high[at[:5]].max()) * by > 366:
            raise Unread(NO_JOINTS)

    lanes = [_lane(at, by), _lane(to, _said(action, to) or by)]
    mode, was = (needs.mode or "").lower(), lanes[0].body().joints(state)
    if not mode and not _said(action, to) and not _positions(was, lanes[1].body().joints(action)):
        lanes[1] = _lane(to, 1.0 if by == _RADIAN else _RADIAN)
    if not (mode.startswith(("absolute", "position")) if mode else _positions(was, lanes[1].body().joints(action))):
        raise Unread("Your recordings do not show that what the arm is told are places for its joints to go to"
                     + (f": they say {needs.mode!r}." if mode else "."))
    return lanes[0], lanes[1]


def needs_of(needs: Needs, lanes: Tuple[Lane, Lane], open_first: bool, now: np.ndarray,
             told: Optional[Callable[[], float]] = None) -> UrNeeds:
    """`needs` in the arm's own numbers. `open_first`: whether its gripper was open as each recording began, by the word
    of who made them. `now`: where its joints stand, in degrees. `told`: as in UrNeeds, asked where the recordings call
    for it. Unread for a gripper nothing tells the ends of."""
    state, action = (replace(lane, by=lane.by.copy(), zero=lane.zero.copy()) for lane in lanes)
    as_told = False
    if len(state.at) == 7:
        at, to = int(state.at[6]), int(action.at[6])
        state.by[6], state.zero[6] = action.by[6], action.zero[6] = _opens(needs, at, to, open_first)
        as_told = _as_told(needs, at, to)
    begins = state.ours(needs.start.mean) if needs.start is not None else state.ends(needs.state).mean(0)
    _meet(needs.state, state, begins, now)
    _meet(needs.action, action, action.ends(needs.action).mean(0), state.ends(needs.state).mean(0))

    most, start = needs.max_step, needs.start
    return UrNeeds(**{
        **vars(needs), "state": state.joints(needs.state), "action": action.joints(needs.action),
        "max_step": None if most is None else np.abs(most[action.at] * action.by),
        "start": None if start is None else Start(state.ours(start.mean), *np.sort(
            [state.ours(start.low), state.ours(start.high)], axis=0)),
        "theirs": needs, "lanes": (state, action), "told": told if as_told else None})


def _places(names: Sequence[str]) -> Optional[np.ndarray]:
    """Where each of ur.JOINTS is among `names`, then its gripper, where there is one. None for anything but six joints
    and one gripper or none."""
    words = [_words(name) for name in names]
    grips = [i for i, its in enumerate(words) if _GRIPS.intersection(its)]
    rest = [i for i in range(len(names)) if i not in grips]
    if len(grips) > 1 or any(_NO_ANGLE.intersection(words[i]) for i in rest):
        return None
    called = {i: _joint(words[i]) for i in rest}
    if None not in called.values():
        rest = sorted(rest, key=called.__getitem__) if sorted(called.values()) == list(range(6)) else []
    elif set(called.values()) == {None}:
        counted = {i: next((int(word) for word in reversed(words[i]) if word.isdigit()), None) for i in rest}
        if None in counted.values():
            return None
        rest = sorted(rest, key=counted.__getitem__)
        if [counted[i] - counted[rest[0]] for i in rest] != list(range(len(rest))):
            return None
        if len(rest) == 7 and not grips:
            grips = [rest.pop()]
    return np.array(rest + grips) if len(rest) == 6 else None


def _joint(words: Sequence[str]) -> Optional[int]:
    """Which of ur.JOINTS a column is by its words, as ROS calls them or as its tablet does."""
    if "wrist" in words:
        return {"1": 3, "2": 4, "3": 5}.get(words[words.index("wrist") + 1] if words[-1] != "wrist" else "")
    if "elbow" in words:
        return 2
    if "shoulder" in words:
        return 0 if "pan" in words else 1
    return 0 if "base" in words else None


def _lane(at: np.ndarray, by: float) -> Lane:
    return Lane(at, np.append(np.full(6, by), np.ones(len(at) - 6)), np.zeros(len(at)))


def _said(its: Joints, at: np.ndarray) -> Optional[float]:
    """What one of its joints' numbers is in degrees, where the training said the unit."""
    words = {its.words[i].strip().lower() for i in at[:6]} if its.words else set()
    return _RADIAN if words and words <= _RADIANS else 1.0 if words and words <= _DEGREES else None


def _stretched(pose: np.ndarray) -> bool:
    """Whether the arm lies straight out along its table with its joints so, in degrees: nobody does a job like that,
    and it is what small numbers that are none of its joints' come out as, meters above all."""
    elbow, shoulder = (pose[2] + 180) % 360 - 180, (pose[1] + 90) % 180 - 90
    return bool(abs(elbow) < _STRAIGHT and abs(shoulder) < _STRAIGHT)


def _meet(its: Joints, lane: Lane, ours: np.ndarray, near: np.ndarray) -> None:
    """A joint that the recordings count on past a turn, counted from the turn that has `ours` closest to `near`: its
    controller counts on as well, but from wherever it was turned on."""
    for joint, turn in enumerate(its.turns[i] for i in lane.at[:6]) if its.turns else ():
        if turn is None:
            continue
        if abs(turn.turn * lane.by[joint] - 360) > 1:
            raise Unread(f"Your recordings count {ur.JOINTS[joint]} past a turn, in numbers that are no angle of it.")
        low, high = lane.ends(its)[:, joint]
        fit = [turns for turns in range(-2, 3) if low + 360 * turns >= -366 and high + 360 * turns <= 366] or [0]
        lane.zero[joint] += 360 * min(fit, key=lambda turns: abs(ours[joint] + 360 * turns - near[joint]))


def _grips(needs: Needs, at: int, to: int) -> Tuple[float, float, Optional[bool]]:
    """The two ends of what the gripper's numbers may be, the least first, and whether it was at the greater one as the
    recordings began: None where it was at neither. The state's `at`, the action's `to`."""
    was, told = ((float(its.low[i]), float(its.high[i])) for its, i in ((needs.state, at), (needs.action, to)))
    low, high = min(was[0], told[0]), max(was[1], told[1])
    full = next((end for end in _FULL if max(-low, high) <= 1.02 * end), None)

    if full is None or full >= 100 and min(max(-was[0], was[1]), max(-told[0], told[1])) <= 1.02:
        raise Unread("Your recordings hold its gripper in numbers that sequence run cannot read yet.")
    least = -full if low < -0.05 * full else 0.0
    if needs.start is None:
        return least, full, None
    ends = (low, high) if high - low > 0.05 * (full - least) else (least, full)
    share = (float(needs.start.mean[at]) - ends[0]) / (ends[1] - ends[0])
    return least, full, None if 1 / 3 < share < 2 / 3 else share > 0.5


def _as_told(needs: Needs, at: int, to: int) -> bool:
    """Whether the recordings have the gripper where it was told to go, and not where it was: at the two ends of what it
    was told, told from one to the other at once, and in no number between. A training writes a step of whatever was read
    off a gripper, and none of a joint that has fewer than eight numbers (sequence_ai/engine/robot_io.py)."""
    state, action, most = needs.state, needs.action, needs.max_step
    if not state.step or state.step[at] is not None or most is None:
        return False
    least, full = float(action.low[to]), float(action.high[to])
    off = 1e-3 * (full - least)
    return (0 < full - least <= most[to] + off and abs(state.low[at] - least) <= off
            and abs(state.high[at] - full) <= off)


def _opens(needs: Needs, at: int, to: int, open_first: bool) -> Tuple[float, float]:
    """What one of the gripper's numbers is in percent of how far it is open, and what their 0 is."""
    least, full, high_first = _grips(needs, at, to)
    shut_high = robotiq.shut_is_more(needs, needs.state.names[at]) if high_first is None else high_first != open_first
    if shut_high is None:
        raise Unread("Your recordings do not show which of its gripper's numbers is open.")
    by = 100 / (full - least)
    return (-by, 100 + least * by) if shut_high else (by, -least * by)





def of(run: Any) -> Optional["Ur"]:
    """The Universal Robots arm that the policy of `run`, a command._Run, was recorded on; None for any other robot.
    Recordings that do not say, of six joints and a gripper as such an arm has, are asked about, once."""
    needs, said = run.needs, run.answers.said
    if needs.robot:
        return Ur(run) if _NAMED.search(needs.robot.lower()) else None
    if any((at := _places(joints.names)) is None or len(at) < 7 or not _GRIPS.intersection(_words(joints.names[at[6]]))
           for joints in (needs.state, needs.action)):
        return None
    if "robot" not in said:
        which = run._ask(["Which robot did you record with? Your recordings do not say."], [
            "Universal Robots: its name is UR and a number, such as UR5e or UR12e", "another robot"])
        run.answers.keep(robot=("universal robots", "another")[which])
    return Ur(run) if said["robot"] == "universal robots" else None


class Ur:
    """The arm of `run`, and whoever stands beside it."""

    TO_REMOTE = ("To go on from here, first change its tablet back to Remote Control: the arm does not move when you "
                 "do.")


    BY_ITS_TABLET = ("Its tablet can let go of it: change that to Local (or Manual), keep the Freedrive button at the top "
                     "of its back down, and push the arm. (On one with a three-position button: press that lightly, let "
                     "go, press it lightly again, and keep it so.)")

    def __init__(self, run: Any) -> None:
        self.run = run
        self.arm: Any = None
        self.knocked = False
        self.by_word = False
        self._given_back = False
        self._lanes: Any = None
        self._recorded: Needs = run.needs

    def strange(self) -> Optional[str]:
        """Why its recordings cannot move it; None where they can."""
        answers, bent = self.run.answers, self.run.answers.said.get("bent")
        while self._lanes is None:
            try:
                self._lanes = angles(self.run.needs, bent)
            except Unread as why:
                return str(why)
            except Doubt:
                bent = self.run._ask(["As you recorded, was the arm bent at its elbow, or was it stretched out", "straight "
                                      "and level?"], ["bent at its elbow", "stretched out straight, and level"]) == 0
                answers.keep(bent=bent)
        return None



    def find(self) -> Here:
        """The arm open, nothing keeping it from being moved, and run.needs in its numbers."""
        run = self.run
        _can_see(run.again)
        robot, new = self._looked()
        run.screen.say(f"       {'robot':<15} {robot.model}, serial {robot.serial}",
                       *([" " * 23 + "(Not yours? Press Ctrl-C, and run this again.)"] if new else []))
        if new:
            self._as_long(robot.model)
        self._open(robot)
        self.clear()
        known = {**({} if new else run.answers.said["ur"]), "address": robot.address, "serial": robot.serial}
        run.answers.keep(ur=known)
        if len(self._lanes[0].at) == 7:
            gripper = self._gripper(robot.address)
            self.arm.close()
            self._open(robot, gripper)
            if "force" in known:
                self.as_it_was(int(known.pop("force")))
            now = gripper.read()
            run.screen.say(f"       {'gripper':<15} Robotiq, "
                           + ("open now" if now >= 85 else "shut now" if now <= 15 else f"{now:.0f}% open now"))
        try:
            self._read(len(self._lanes[0].at) < 7 or self._was_open(known), self.arm.read()[:6])
        except Unread as why:
            raise run._program(str(why)) from None
        run.screen.live("       looking through your cameras ...")
        return Here(self.arm, f"{robot.model} {robot.serial}")

    def _as_long(self, model: str) -> None:
        """Asked where the recordings name another of its maker's arms than `model`, as it stands on this one. WHY: with
        its joints at the same angles a hand that was just above the table is 6 cm lower on a UR3e or on a UR5 without
        the e than on a UR5e, and 23 cm further out on a UR10e. Halt where it is another."""
        named = _MODEL.search((self._recorded.robot or "").lower())
        if named is None or f"ur{named[1]}" in model.lower().split(" or "):
            return
        if self.run._ask([f"Your recordings say that you made them with a UR{named[1]}, and this is a {model}. Those are "
                          "not the same size: moved as you recorded it, its hand is somewhere else, and may hit the "
                          "table."],
                         ["it is the one I recorded with: my recordings have its name wrong",
                          "it is another one: leave, and nothing moves"]) == 1:
            raise Halt("Run it on the arm that you recorded with, or record on this one, and train a policy on that.")

    def _looked(self) -> Tuple[ur.Found, bool]:
        """The robot at the address of its tablet, and whether it is new here: asked for the first time, and where
        another one answers there, or none."""
        run, known = self.run, self.run.answers.said.get("ur") or {}
        address = known.get("address")
        if address is None:
            self._say("Type your robot's address: the one that whoever installed it wrote down for you. It looks like "
                      "192.168.1.10.",
                      "You have none? It is on the robot's tablet: press the three lines at the top right, and then "
                      "About.",
                      f"(It says {_NOWHERE} there? Then your robot is on no network yet. Type {_NOWHERE}, and see what "
                      "to do.)", gap=False)
        while True:
            address = address or self._typed("     Address: ")
            if not address:
                continue
            if address == _NOWHERE:
                address = None
                self._say(f"Your robot is on no network yet: that is what {_NOWHERE} says. Whoever installed it can change "
                          "that:",
                          "  1.  A network cable goes from the robot's control box to the network this computer is on.",
                          "  2.  On its tablet: the three lines at the top right, Settings, System, Network. Choose DHCP, "
                          "and press Apply.",
                          "Then About shows its address. This waits here until it does.")
                continue
            run.screen.live("       looking ...")
            try:
                robot = ur.look(address)
                if address != known.get("address") or robot.serial == known.get("serial"):
                    return robot, address != known.get("address")
                self._say(f"Another robot than the last time answers at {address}: {robot.model}, serial {robot.serial}.")
                typed = self._typed("     Press Enter if it is yours, or type the address of yours: ")
                if not typed:
                    return robot, True
            except ur.NotYet as halt:
                raise run._program(halt.lines[0], passed_on=True) from None
            except Halt as halt:
                self._say(*halt.lines)
                typed = self._typed("     Press Enter to look again, or type its address: ")
            address = typed or address

    def _typed(self, prompt: str) -> str:
        """An address, shown as it is typed: the first word of it, as its tablet may say more in the same line."""
        screen = self.run.screen
        screen.live(prompt)
        words = self.run.keys.line(lambda line: screen.live(prompt + line))
        screen.say(prompt + words)
        return re.sub(r"^\w+://|[/\s].*$", "", words.strip())

    def _open(self, robot: ur.Found, gripper: Any = None) -> None:
        while True:
            try:
                self.arm = self.run.arm = ur.open_arm(robot, self.run.needs.hz, gripper)
                return
            except Halt as halt:
                self._say(*halt.lines)
                self._enter("Press Enter once they are: ")

    def _gripper(self, address: str) -> robotiq.Robotiq:
        while True:
            try:
                return robotiq.Robotiq(address, robotiq.PORT)
            except Halt as halt:
                self._say(*halt.lines)
            if self.run._press("     Press Enter once it is, or N if its gripper is no Robotiq: ", ENTER + "nN") != ENTER:
                raise self.run._program("sequence run works no other gripper than a Robotiq yet.")

    def softly(self) -> int:
        """Its gripper slow and light from now on, for hands beside it. How strong it was, for as_it_was(): kept on this
        computer meanwhile, and given back the next time it is found, should this one go down before."""
        was = self.arm.gripper.softly()
        self.run.answers.keep(ur={**self.run.answers.said.get("ur", {}), "force": was})
        return was

    def as_it_was(self, force: int) -> None:
        with contextlib.suppress(Lost):
            self.arm.gripper.as_it_was(force)
            self.run.answers.keep(ur={k: v for k, v in self.run.answers.said.get("ur", {}).items() if k != "force"})

    def _read(self, open_first: bool, now: np.ndarray) -> None:
        self.run.needs = needs_of(self._recorded, self._lanes, open_first, now,
                                  self.arm.gripper.goal if self.arm.has_gripper else None)

    def _was_open(self, known: Dict[str, Any]) -> bool:
        """Whether the gripper was open as each recording began, in any case where that says which end of its numbers is
        open. WHY that is asked, and not how it is now: now it says so itself, and of the recordings nothing does. Where
        they show it the other way, by what it gripped, it is asked again."""
        run, needs = self.run, self._recorded
        at, to = (int(lane.at[6]) for lane in self._lanes)
        high_first, shut_high = _grips(needs, at, to)[2], robotiq.shut_is_more(needs, needs.state.names[at])
        if high_first is None:
            return True
        shown = None if shut_high is None else high_first != shut_high
        doubted = False
        while "began" not in known:
            self._say("As you began each recording, was the gripper open or shut?")
            opened = run._press("     O if it was open, S if it was shut: ", "oOsS") in ("o", "O")
            if shown is None and not opened:
                self._say("Then it held things with its gripper open? O if it began open after all,", gap=False)
                opened = run._press("     S if it really was shut: ", "oOsS") in ("o", "O")
            if shown in (None, opened) or doubted:
                known["began"] = "open" if opened else "shut"
                run.answers.keep(ur=known)
            else:
                doubted = True
                self._say("In your recordings it looks the other way round. See how one of them begins, and say it "
                          "again.")
        opened = known["began"] == "open"
        self.by_word = shown != opened
        return opened



    def clear(self, pose: Optional[np.ndarray] = None, first: Optional[Trouble] = None) -> bool:
        """Until nothing keeps the arm from being moved, nor from `pose`: each thing said, and seen to at an Enter of its
        own. `first`: what stopped it just now. False for who ends it here instead."""
        trouble, last, stopped = first or self._trouble(pose), "", first is not None
        while trouble is not None:
            lines, prompt, does = self._words(trouble, trouble.what == last)
            if stopped:
                lines = [f"Stopped: {lines[0][:1].lower()}{lines[0][1:]}", *lines[1:]]
            self._say(*lines)
            if not (self._enter(prompt) if prompt else self._pulled()):
                return False
            last, stopped = trouble.what, False
            trouble = (self._told(does) if does is not None else None) or self._trouble(pose)
        return True

    def _words(self, trouble: Trouble, again: bool) -> Tuple[List[str], str, Optional[Callable[[], Any]]]:
        """What to say of it, what to press, and what that does. Nothing to press: it is seen from here (_pulled)."""
        lines, what = list(trouble.lines), trouble.what
        if what == ur.SLOW:
            return [*lines, "No key is needed: this computer sees it by itself, and nothing moves."], "", None
        if what == ur.LOCAL:
            prompt = "Press Enter once the tablet says Remote. That moves nothing: "
            if again:
                return ["Its tablet does not say Remote yet."], prompt, None
            slider = self._slider()
            if self.run.answers.said.get("ur"):
                return [f"Its tablet says Local (or Manual){slider and f', and its speed slider is at {slider}'}. " + (
                            "Pull it, at the bottom, to 100%. Then press Local," if slider else "Press that,")
                        + " at the top right beside the three lines, and choose Remote Control."], prompt, None
            return ["This computer cannot move it yet. On its tablet:",
                    "  1.  Press the three lines at the top right, then Settings, System, Remote Control. Press Enable, "
                    "then Exit. (Enable is gray? Then it is on already: press Exit alone.)",
                    "      (It wants the admin password? Whoever installed the robot has it. This can wait here until "
                    "you do.)",
                    *([f"  2.  Pull the speed slider, at the bottom, to 100%. It is at {slider}."] if slider else []),
                    f"  {3 if slider else 2}.  At the top right, beside the three lines, it now says Local (or Manual). Press that, and "
                    "choose Remote Control.",
                    "From then on this computer runs the robot, and its tablet's Stop does not work. The red button "
                    "always does."], prompt, None
        if what in (ur.OFF, ur.BRAKES):
            return lines, "Press Enter, and it turns on: its brakes click, and it goes nowhere: ", self._turn_on
        if what == ur.PROTECTIVE:
            return lines, "Press Enter once nothing presses on it. That moves nothing: ", self.arm.unlock
        if what == ur.EMERGENCY:
            return (["Its red button is still pressed in. Turn it until it comes out."] if again else lines,
                    "Press Enter once it is out. That moves nothing: ", None)
        return lines, ("Press Enter to look for it again: " if what == GONE else
                       "Press Enter once that is done. That moves nothing: "), None

    def _trouble(self, pose: Optional[np.ndarray] = None) -> Optional[Trouble]:
        arm = self.arm
        return (self._told(arm.trouble) or (arm.gripper.trouble() if arm.has_gripper else None)
                or (self._told(lambda: arm.turned(pose)) if pose is not None else None))

    @staticmethod
    def _told(ask: Callable[[], Optional[Trouble]]) -> Optional[Trouble]:
        try:
            return ask()
        except Lost as lost:
            return Trouble(GONE, (str(lost)[:1].upper() + str(lost)[1:],))

    def _turn_on(self) -> Optional[Trouble]:
        self.run.screen.live(f"{self._in}It turns on ...")
        return self.arm.power_on()

    @property
    def _in(self) -> str:
        return "       " if self.run.up else "     "

    def _say(self, *lines: str, gap: bool = True) -> None:
        self.run.screen.say(*([""] if gap else []), *(f"{self._in}{line}" if line else "" for line in lines))

    def _enter(self, prompt: str) -> bool:
        """An Enter waited for. Once the arm is up there is another way out: False."""
        if not self.run.up:
            self.run._press(self._in + prompt, ENTER)
            return True
        self._say("(Or 3 to finish here: the arm stays as it is.)")
        return self.run._press(self._in + prompt, ENTER + "3" + CTRL_C) == ENTER

    def _pulled(self) -> bool:
        """The speed slider waited for, and its tablet back on Remote. False for who ends it here instead.
        WHY no Enter says so: whoever pulls it stands at the tablet, and the next Enter may be one that moves the arm."""
        run, since = self.run, time.monotonic()
        if run.up:
            self._say("(Or 3 to finish here: the arm stays as it is.)")
        run.keys.fresh()
        with contextlib.suppress(Lost):
            while True:
                now = self.arm.now()
                line = (f"{self._in}Now: the slider at {100 * now.speed:.0f}%"
                        + {True: ", the tablet on Remote.", False: ", the tablet on Local (or Manual)."}.get(now.remote, "."))
                if not now.slowed and now.remote is not False:
                    run.screen.say(line)
                    break
                run.screen.live(line)
                key = run.keys.ask("3" + CTRL_C if run.up else "", _LOOKS_S)
                if key == LINE:
                    run._no_shell(line)
                elif key is not None:
                    run.screen.say(line)
                    return False
                if run.drive is not None and run.drive.policy is not None and time.monotonic() - since > command.ALONE_S:
                    run._alone(line)
        return True

    def _slider(self) -> str:
        """Where its speed slider is, "" where that is all the way up."""
        with contextlib.suppress(Lost):
            if (now := self.arm.now()).slowed:
                return f"{100 * now.speed:.0f}%"
        return ""



    def starts(self, price: Any, costs: str) -> List[str]:
        """What its GPU `costs`, and how long what they have lasts: a key that runs policies alone is not told."""
        from sequence_ai._core.money import left as amount

        left = self.run.platform.left() if price.hour else None
        if left is None:
            return [f"{costs} Nothing moves."]
        hours = left / price.hour
        lasts = (f"{hours:.0f} hours" if hours >= 1.5 else "an hour" if hours >= 0.75 else
                 f"{max(1, round(60 * hours))} minutes")
        return [costs, f"     You have {amount(left)}, enough for about {lasts}. (When it is used up, the arm stops and "
                "holds still.) Nothing moves."]

    def begin(self, start: Optional[np.ndarray]) -> Any:
        """The arm at the start of its recordings: None once it is there, else what stopped it on the way."""
        run = self.run
        self.clear(start)
        first = (["3/4  Press Enter, and this computer holds the arm where it is now. It goes nowhere."] if start is None
                 else [f"3/4  Press Enter, and the arm goes slowly, at most {_GENTLE:g} m a second, to where your "
                       "recordings begin. It waits there.", "",
                       f"       It takes about {command._about(run.drive.seconds_to(start))}, by the shortest way: it does "
                       "not steer around anything in its way. Clear what is between, and stop the conveyor, if there is "
                       "one."])
        stays = " ".join(self.stays("that red button"))
        run.screen.say(
            "", *first, f"       Nobody nearer than {self._reaches()} to its foot, you neither: move this computer first if "
            "it stands nearer.",
            "       Have the tablet in your hand. Its red button stops the arm, and so does Space here, or any other key: "
            "it holds still. (Keys pressed in another window do not stop it.)",
            *(["", f"       {stays}"] if stays else []), "")
        run._press("       Press Enter (Ctrl-C leaves, and nothing moves): ", ENTER)
        run.keys.no_signals()
        run.up = True
        return run._go(start)

    def stays(self, button: str) -> List[str]:
        """What keeps a key within reach, as keys.stay says it. This arm is stopped at its tablet: it has no plug to pull."""
        return [line.replace("the arm's plug", button) for line in self.run.keys.stay()]

    def _reaches(self) -> str:
        """How far from its foot it gets with what it holds, in whole feet."""
        pose, turns = np.zeros((36, 36, 6)), np.arange(0, 360, 10)
        pose[..., 3], pose[..., 4] = turns[:, None], turns
        meters = np.linalg.norm(self.arm.points(pose)[..., 0, -1, :2], axis=-1).max() + _HOLDS_M
        feet = int(np.ceil(meters / 0.3048))
        return f"{feet} feet ({feet * 0.3048:.1f} m)"

    def enter(self, did: Optional[bool], prompt: str) -> Optional[str]:
        """The key pressed as it stands at its start, the last one done (`did`) or not. Where its gripper goes by their
        word, they look at it first, and one key turns it round: the wrong way round it lets go where it is to grip."""
        run = self.run
        turns = self.by_word and did is not True
        while True:
            stands = self._stands() if turns else None
            if stands is not None:
                run.screen.say(stands, "")
            key = run._press(f"{prompt[:-2]} (3 finishes): ", ENTER + CTRL_C + command.NUMBERS + ("gG" if stands else ""))
            if key not in ("g", "G"):
                return key
            self.turn_round()
            self.arm.gripper.write(run.needs.start.mean[6])
            run.screen.say("")

    def _stands(self) -> Optional[str]:
        """How its gripper is, and how it is to be there. None for one that does not answer: the arm does not move with
        that, and says why."""
        began = self.run.needs.start.mean[6]
        first, ends = "open" if began > 50 else "shut", time.monotonic() + _GRIPS_S
        try:
            while abs((at := self.arm.gripper.read()) - began) > 15 and time.monotonic() < ends:
                time.sleep(_AGAIN_S)
        except Lost:
            return None
        now, other = "open" if at >= 85 else "shut" if at <= 45 else f"{at:.0f}% open", _OTHER[first]
        return (f"       Its gripper is {now} now" + (", as" if now == first else f". It is to be {first} here, as")
                + f" you said it was when you began each recording. (It was {other}? Press G, and it {other}s.)")

    def other_way(self) -> str:
        """The same question, asked where they saw it open at what it is to grip."""
        other = _OTHER[self.run.answers.said["ur"]["began"]]
        return f"was its gripper {other} when you began each recording? Go back slowly, and {other} it there"

    def turn_round(self) -> None:
        """What was open in its recordings is shut, and the other way round: so from here on, and the next time."""
        run = self.run
        known, begins = run.answers.said["ur"], run.needs.start.mean[:6]
        known["began"] = "shut" if known["began"] == "open" else "open"
        run.answers.keep(ur=known)
        self._read(known["began"] == "open", begins)
        run.tries.reads(run.needs)
        run.drive = run.drives(run.drive.policy)

    def there(self) -> List[str]:
        """Said as it stands at its start: from there it may go on whatever it was that stopped it before."""
        self.knocked = False
        return ["       You can go up to it now: it moves only after Enter."]

    def stand_back(self) -> str:
        """Before the Enter that sets it to work: they were told that they can go up to it, and may just have taken what
        it held out of its hand."""
        return f"       Take your hands away first, and again nobody nearer than {self._reaches()} to its foot."

    def holds(self) -> bool:
        """Whether its gripper is seen to hold something. Of one that does not answer nothing is said."""
        try:
            return self.arm.has_gripper and self.arm.holds()[0]
        except Lost:
            return False

    def lets_go(self) -> Optional[str]:
        """"4" once what it still holds at its start may be let go of: _TAKES_S after that key, or at the next one. None
        where a key says not to. WHY it waits: the keys stand farther from the arm than it reaches, and one who is alone
        has to get there."""
        run = self.run
        self._say("It is there, still holding something. Press 4, then go and take hold of it: its gripper opens "
                  f"{_TAKES_S:.0f} seconds later.",
                  "(Two of you? One takes hold of it first, and the other presses 4 twice.)", "")
        if run._press("       ", CTRL_C + command.NUMBERS) != "4":
            return None
        run.keys.settle(_UP_S)
        came = counts_down(run.keys, run.screen, _TAKES_S, lambda left: (
            f"       Its gripper opens in {left} s. 4 opens it now, any other key stops this."))
        return None if came is None or came.strip("4") else "4"

    def steps_back(self) -> Any:
        """From the Enter that has the arm move by itself until it does, for who just had a hand on it, or laid something
        down for it: _TAKES_S, rung and counted, to get out of its reach. None, and it may move; a stop at any key."""
        run = self.run
        run.keys.settle(_UP_S)
        came = counts_down(run.keys, run.screen, _TAKES_S, lambda left: (
            f"       Step back: it moves in {left} s. Space stops it, or any other key."), rings=True)
        return None if came == "" else command._Stop(None, "asleep" if came is None else "key")



    def kept(self) -> Any:
        """A stop, for what keeps the arm from being moved now; None for nothing, and then what stopped it before counts no more:
        whoever asks just pressed a key for it to go on."""
        trouble = self._trouble()
        if trouble is not None:
            return Stopped.by(Lost(trouble.said()))
        self.arm.forget()
        return None

    def see_to(self, stopped: Any) -> bool:
        """The arm stopped by itself, or somebody stopped it at its button or its tablet: said, and seen to before the
        menu. False for who ends it here instead."""
        seen = self._seen_to(stopped)
        if seen:
            self.arm.forget()
        return seen

    def _seen_to(self, stopped: Any) -> bool:
        self.run.keys.settle()
        trouble = self._trouble()
        if trouble is None:
            self._say(f"Stopped: {stopped.why}")
            return True
        if trouble.what == ur.LOCAL and stopped.why != trouble.said():
            self._say(f"Stopped: {ur.SET_TO_LOCAL}", self.TO_REMOTE)
            return True
        if trouble.what == ur.PROTECTIVE:
            self._say("Stopped: it bumped into something, or was about to go too far, and stopped itself. It holds still, "
                      "and Enter alone moves nothing.")
            return self._held()
        if trouble.what not in (ur.EMERGENCY, ur.OFF, ur.BRAKES):
            self.knocked = self.knocked or trouble.what == ur.FAULT
            return self.clear(first=trouble)
        self.knocked = True
        button = trouble.what == ur.EMERGENCY
        self._say("Stopped: " + ("its red button is pressed in." if button else "its power went off.")
                  + " Its motors are off: its brakes hold it.", "", *([
                      "Somebody is held by it? Turn the button until it comes out, and press Enter: you hear its brakes "
                      "click, and then you can push the arm away by hand.",
                      "Nobody is? Look why it was pressed first. When all is well, turn the button until it comes out, and "
                      "press Enter."] if button else ["At Enter it turns on again: you hear its brakes click."]),
                  "It goes nowhere: you are asked before it moves.")
        while trouble is not None and trouble.what in (ur.EMERGENCY, ur.OFF, ur.BRAKES):
            if not self._enter("Press Enter: "):
                return False
            trouble = self._trouble()
            if trouble is not None and trouble.what in (ur.OFF, ur.BRAKES):
                trouble = self._told(self._turn_on)
            if trouble is not None and trouble.what in (ur.EMERGENCY, ur.OFF, ur.BRAKES):
                self._say(*self._words(trouble, True)[0])
        return self._held()

    def _held(self) -> bool:
        """Something, or somebody, may be held by it: let go before anything else is asked. False for who ends it."""
        self.knocked = True
        while True:
            off = self.arm.gripper.trouble() if self.arm.has_gripper else None
            if off is not None:
                self._say(*off.lines)
            opens = self.arm.has_gripper and off is None
            self._say(*(["4       open the gripper, if something or somebody is held in it"] if opens else []),
                      "5       push the arm away by hand, if it presses on something or somebody: keep the 5 key down, and "
                      "somebody else pushes",
                      "Enter   nobody is held, and what it touched is back where it was when you recorded", "")
            key = self.run._press("       ", ("45" if opens else "5") + ENTER)
            if key == "4":
                self.open_gripper()
            elif key == "5":
                if (lost := self._pushed("Enter, once nobody is held")) is not None:
                    self._say(f"Stopped: {lost}")
                    self.run.keys.settle(_UP_S)
            else:
                trouble = self._told(self.arm.trouble)
                if trouble is not None and trouble.what == ur.PROTECTIVE:
                    self.run.screen.live("       ...")
                    trouble = self._told(self.arm.unlock)
                return self.clear(first=trouble)

    def open_gripper(self) -> Any:
        """Its gripper opened, the arm as it is, also where that may not move."""
        trouble = self._told(self.arm.open_gripper)
        self._say(*(trouble.lines if trouble else ["Its gripper is open."]), gap=False)
        return command._Stop(None)

    def push(self, then: str = "2, and it goes back slowly to where it began") -> Any:
        """At a menu (_pushed): what stopped it but a key, or a stop of that kind."""
        lost = self._pushed(then)
        return Stopped.by(lost) if lost is not None else command._Stop(None)

    def _pushed(self, then: str) -> Optional[Lost]:
        """A hand pushes the arm for as long as the 5 key is down. Where it does not come loose, it goes back by itself
        for as long as that key is down. Any other key ends either at once. `then`: what to press after it. What stopped
        it but a key, None where that is said already."""
        arm = self.arm
        self._say("Keep the 5 key down, and somebody else holds the arm and pushes it: loose, it may sink. Let go of the "
                  "key, and it holds still. If it does not come loose, it goes back slowly by itself, the way it came.")
        trouble = self._unlocked("It takes a few seconds before it can be pushed. Keep the 5 key down.")
        if trouble is not None and trouble.what != ur.SLOW:
            self._say(*([self.BY_ITS_TABLET, "This computer cannot let go of it now: its tablet is not on Remote Control."]
                        if trouble.what == ur.LOCAL else trouble.lines), gap=False)
            self.run.keys.settle(_UP_S)
            return None
        try:
            down = self._while_5_is_down(
                lambda since, late: arm.give_way() or ("The arm is loose." if since > _LOOSE_S else "It lets go ..."))
            self._holds_still(down, then)
        except ur.Tight:
            self._backs_off(then)
        except Lost as lost:
            return lost
        return None

    def _backs_off(self, then: str) -> None:
        """It presses on somebody and does not come loose: back the way it came, which was free. WHY not with something
        in its gripper: that may be a hand, and it would be pulled along. Where it does not go back, what there is to do
        is said first and why after it, and the stop it is in is ended: else its tablet asks for that before all else."""
        arm, told, self.knocked, first = self.arm, time.monotonic(), True, [self.BY_ITS_TABLET]
        self._say("It does not come loose.", gap=False)
        try:
            if self._grips():
                first.insert(0, "Open the gripper first, then press 5 again.")
                raise Lost("its gripper holds something, and that may be a hand.")
            arm.way_back()
            if arm.now().slowed:
                raise Lost("the speed slider on its tablet is not all the way up.")
            self._say("Keep the 5 key down, and in a few seconds it goes back slowly by itself, the way it came. Say so to "
                      "whoever pushes it. Let go of the key, and it holds still.", gap=False)
            trouble = self._unlocked()
            if trouble is not None:
                raise Lost(trouble.said())
            time.sleep(max(0.0, told + _TELLS_S - time.monotonic()))
            down = self._while_5_is_down(lambda since, late: (
                "It is back as far as it goes at a time. Let go of the 5 key." if arm.go_back(on=not late) else
                "It goes back slowly. Let go of the 5 key, and it holds still."))
            self._holds_still(down, then)
        except Lost as lost:
            self._say(*first, f"It does not go back by itself: {lost}", gap=False)
            self._unlocked("...")
            self.run.keys.settle(_UP_S)

    def _unlocked(self, says: str = "") -> Optional[Trouble]:
        """What keeps it from being moved, once the protective stop it is in, if any, is ended: that takes 5 seconds from
        when it came. A gripper that is off is no reason not to push the arm away."""
        trouble = self._told(self.arm.trouble)
        if trouble is not None and trouble.what == ur.PROTECTIVE:
            if says:
                self.run.screen.live(f"       {says}")
            trouble = self._told(self.arm.unlock)
        return trouble

    def _while_5_is_down(self, does: Callable[[float, bool], str]) -> bool:
        """`does` again and again as long as the 5 key is, told for how many seconds by now and whether that key is late
        (_LATE_S), and the line that it answers with on the screen; whether that key was down at all. The arm holds still
        after it, whatever ends it."""
        run, shown, began = self.run, "", 0.0
        run.keys.came()
        until = time.monotonic() + _FINDS_S
        try:
            while time.monotonic() < until and not run.keys.locked():
                came = run.keys.came()
                if came.strip("5"):
                    break
                if came:
                    until = time.monotonic() + _DOWN_S
                if came or shown:
                    now = time.monotonic()
                    line = does(now - began if shown else 0.0, now > until - _DOWN_S + _LATE_S)
                    if line != shown:
                        run.screen.live(f"       {line}")
                    began, shown = began if shown else time.monotonic(), line
                time.sleep(TICK)
        finally:
            self.arm.stop()
        return bool(shown)

    def _holds_still(self, down: bool, then: str) -> None:
        self.run.screen.say(f"       It holds still again. Press {then}. Or 5 again, to push it further." if down else
                            "       The 5 key was not kept down: it held still.")

    def _grips(self) -> bool:
        """Whether its gripper may have hold of something: by what it says, and by the last it said where it says nothing
        any more, as after its red button."""
        if not self.arm.has_gripper:
            return False
        try:
            return self.arm.holds()[0]
        except Lost:
            return self.arm.grips() is not False

    def over(self) -> None:
        """They are done: the arm stays where it stands, and is its tablet's again."""
        self.arm.release()
        self.run.up = False
        self.run.screen.say("", " ".join(["       The arm holds still.", *self.gives_back()]),
                            "       You can leave it on like this. To turn it off, press the three lines at the top "
                            "right of its tablet, then Shutdown Robot.", f"       The next time:  {self.run.again}")

    def gives_back(self) -> List[str]:
        """What is left to do on its tablet for whoever leaves, however they do: said once, and only where that is on
        Remote Control."""
        asked, self._given_back = self._given_back or self.arm is None, True
        return [] if asked or not self.arm.remote() else [
            "On its tablet, change Remote back to Local (or Manual), and Start and Stop work there again."]


def _can_see(again: str) -> None:
    """Halt where nothing here looks through a camera. LeRobot brings what does, and this arm needs no LeRobot."""
    lacks = []
    for module, part in (("cv2", "opencv-python-headless"), ("pyarrow", '"sequence-ai[data]"')):
        try:
            __import__(module)
        except ImportError:
            lacks.append(part)
    if "opencv-python-headless" in lacks:
        raise Halt("This computer lacks what looks through its cameras. Paste these:", "",
                   f"    {lerobot_here.installs(Path(sys.prefix))} {' '.join(lacks)}", f"    {again}")
