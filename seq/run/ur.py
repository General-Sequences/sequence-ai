"""
A Universal Robots arm as `sequence run` drives one: found by its address, read, moved, and stopped by its own
controller.

In one sentence: look() says which arm it is → open_arm() → an Arm (robot.py) in degrees, whose controller says how long
its bones are → now() and trouble() say what keeps it from being moved → hold() starts our program on that controller
(ur_program.py), which goes from goal to goal and brakes by itself → every read() and write() is a word to it: no word,
and it stops → meanwhile its tablet is asked whether it was set to Local, and once it was, the next of them stops it.

WHY a word comes only with read() and write(), and never from a thread of its own: a thread goes on talking for a loop
that hangs. The arm moves as long as whoever decides where it goes is there. The thread that asks its tablet says
nothing to our program.
WHY its tablet is asked at all: who sets it to Local is about to move the arm from there. Our program goes on in Local as
well, and nothing on RTDE says that it is so.
WHY in degrees, whatever its recordings are in: loop.py says how near is near and how far is far in degrees.
WHY nothing here calls unlock(), power_on() or give_way() by itself: whoever has them called has looked at the arm.
"""
from __future__ import annotations

import contextlib
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from seq.run import ur_program, ur_wire
from seq.run.robot import TICK, Halt, Lost, TakenOver, Trouble
from seq.run.ur_wire import Gone, Old, Rtde, Taken

JOINTS = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")
GRIPPER = "gripper"

EMERGENCY, SAFEGUARD, FAULT, LOCAL, PROTECTIVE, OFF, BRAKES, BUSY, SLOW = (
    "emergency stop", "safeguard stop", "fault", "local", "protective stop", "off", "brakes", "busy", "slow")
TURNED = "turned"

SET_TO_LOCAL = "its tablet was set to Local (or Manual)."
LED_TOO_FAST = "it was moved too fast, so it holds itself."

_SAYS = ("timestamp", "actual_q", "target_q", "robot_mode", "safety_status", "safety_mode", "robot_status_bits",
         "target_speed_fraction", "tcp_offset", "payload") + ur_program.READS
_MAY_LACK = ("safety_status", "safety_mode", "tcp_offset", "payload")
_RUNS = 2
_IDLE, _RUNNING = 5, 7
_SAFETY = {
    1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP", 6: "SYSTEM_EMERGENCY_STOP",
    7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT", 12: "AUTOMATIC_MODE_SAFEGUARD_STOP",
    13: "SYSTEM_THREE_POSITION_ENABLING_STOP", 14: "TP_THREE_POSITION_ENABLING_STOP", 15: "IMMI_EMERGENCY_STOP",
    16: "IMMI_SAFEGUARD_STOP", 17: "PROFISAFE_WAITING_FOR_PARAMETERS", 18: "PROFISAFE_AUTOMATIC_MODE_SAFEGUARD_STOP",
    19: "PROFISAFE_SAFEGUARD_STOP", 20: "PROFISAFE_EMERGENCY_STOP", 22: "SAFETY_API_SAFEGUARD_STOP"}
_SILENT_S = 0.2
_QUIET_S = 0.25

_PUSHED_S = 0.5

_ASKS_S = 0.5
_UNHEARD = 4
_STARTS_S = 3.0
_UNLOCKS_S = 9.0
_POWERS_S, _FREES_S = 40.0, 20.0
_ALL = 0.995
_HALF = 180.0
_TIP = np.array([0.0, 0.0, 0.2])

_APART, _KEPT = np.radians(0.2), 600
_GOES = np.radians(0.02)
_SAME = np.radians(0.6)
_LEAPS = np.radians(6)
_BRAKES_S = 1.0
_BACK_M, _LEAST_M = 0.1, 0.01
_TURNS = ur_program.AWAY / 0.2
_NEARER_M = 0.005
_PAST_M = 0.001
_JOINS_M = 0.02
_BESIDE_M = 0.07
_STANDS_S, _LEANT_M = 0.5, 0.001



class Now(NamedTuple):
    """How the arm is, an answer to each question."""

    remote: Optional[bool]
    on: bool
    free: bool
    emergency: bool
    protective: bool
    safety: str
    speed: float
    busy: bool

    @property
    def slowed(self) -> bool:
        return self.speed < _ALL


@dataclass(frozen=True)
class Found:
    address: str
    model: str
    serial: str
    software: str


_WORDS = {
    EMERGENCY: ("Its emergency stop is pressed in. Look why, and turn it to let it out.",),
    SAFEGUARD: ("Its safeguard stop is on: a gate, a mat or a light curtain beside it. Look there, then on its tablet "
                "let it go on.",),
    LOCAL: ("Your robot takes no commands from this computer yet. On its tablet:",
            "  1. the three lines at the top right, Settings, System, Remote Control: press Enable",
            "  2. at the top right, change Local (or Manual) to Remote Control"),
    PROTECTIVE: ("It stopped itself: it touched something, or was about to go too far. Look at it first.",),
    OFF: ("Your robot is off.",),
    BRAKES: ("Your robot holds its brakes.",),

    BUSY: ("A program is running on your robot, and only one can move the arm. On its tablet: change Remote Control to "
           "Local (or Manual), press Stop, and change it back to Remote Control.",),
}


_STANDS_ON_IT = {"UR3": "UR3e", "UR5": "UR5e or UR7e", "UR7": "UR7e", "UR10": "UR10e or UR12e", "UR12": "UR12e",
                 "UR16": "UR16e"}
_SERVICES = ("On its tablet: the three lines at the top right, Settings, Security, Services. Dashboard Server, Secondary "
             "Client Interface and Real-Time Data Exchange (RTDE) have to be enabled there.")


class NotYet(Halt):
    """An arm that this does not move, whatever is changed beside it."""


class Tight(Lost):
    """It was let go of for a hand to push it, and did not come loose: its controller stopped it at once."""


class OtherSize(NotYet):
    """One of a size that nobody has gone through this with. WHY that keeps it from being moved: a large one reaches
    further and pushes harder, and how soon it stops is not known."""

    def __init__(self, model: str) -> None:
        *most, last = (name.split(" or ")[0] for name in _STANDS_ON_IT.values())
        super().__init__(f"Your robot is a {model}, and sequence run has not been tried on one of that size yet, only on "
                         f"a {', '.join(most)} or {last}.")


class OtherTablet(NotYet):
    """Its tablet has another PolyScope than 5.
    WHY not PolyScope 3, whose controller takes the same programs: after a stop of its own it only pauses ours, and the
    next one that is sent does nothing but end that. All of it has to be gone through on one first."""

    def __init__(self, polyscope: str) -> None:
        super().__init__(f"Your robot has PolyScope {polyscope} on its tablet, and sequence run cannot move one of "
                         "those yet, only one with PolyScope 5.")


class Way(NamedTuple):
    """How an arm came to where it is."""

    came: np.ndarray

    went: np.ndarray
    leant: np.ndarray

    pressed: Optional[np.ndarray]


class Back(NamedTuple):
    """A way back."""

    poses: np.ndarray
    at: np.ndarray
    came: np.ndarray
    pressed: np.ndarray


class Came:
    """The way an arm came by our program: the poses it went through, in radians, the last of them where it is. Where a
    hand or its tablet took it is not kept, and it came there by no way of its own: also where it had come by before. WHY:
    it came there from the other side, and whom it presses on now may stand on that way."""

    def __init__(self) -> None:
        self._poses: "Deque[np.ndarray]" = deque(maxlen=_KEPT)
        self._last: Optional[np.ndarray] = None
        self._from: Optional[np.ndarray] = None
        self._went: Any = None
        self._leant = np.zeros(6)
        self._pressed: Optional[np.ndarray] = None
        self._moved = np.inf
        self._until = -1e9
        self._back = False
        self._lock = threading.Lock()

    def starts(self, fast: float) -> None:
        """A program of ours is about to, as _begin() has it: one that takes it to its goals, back (AWAY), or lets a hand
        push it (0)."""
        with self._lock:
            self._last = self._from = None
            self._back = fast == ur_program.AWAY
            if not fast:
                self._until = -1e9
            elif not self._back:
                self._pressed = None

    def hears(self, at: float, pose: np.ndarray, wanted: np.ndarray, holds: bool, goes: bool) -> None:
        """A state of the arm's: where it is, and where its controller has it be. `holds`: nothing stopped it, and it is
        not let go of. `goes`: and the program that takes it to its goals runs."""
        with self._lock:
            if self._back or not holds:
                self._moved = np.inf
            elif at - self._moved > _STANDS_S and np.abs(pose - wanted).max() > np.abs(self._leant).max():
                self._leant = pose - wanted
            if goes:
                self._until = at + _BRAKES_S
            if at > self._until:
                return
            if self._back:
                self._poses[-1] = pose
                return
            if self._poses:
                was, most = (self._poses[-1], _SAME) if self._last is None else (self._last, _LEAPS)
                if np.abs(pose - was).max() > most:
                    self._poses.clear()
            self._last = pose
            both = np.stack([pose, wanted])
            if goes and (self._from is None or (np.abs(both - self._from).max(axis=1) >= _GOES).all()):
                if self._from is not None:
                    self._went, self._moved, self._leant = (self._from[0], pose), at, np.zeros(6)
                self._from = both
            if not self._poses or np.abs(pose - self._poses[-1]).max() >= _APART:
                self._poses.append(pose)

    def before(self, pose: np.ndarray) -> Way:
        """How it came to `pose`, where it is."""
        with self._lock:
            poses, went = np.array(self._poses).reshape(-1, 6)[::-1], np.array(self._went or (pose, pose))
            leant, pressed = self._leant, self._pressed
        came = poses[1:] if len(poses) and np.abs(poses[0] - pose).max() <= _SAME else poses[:0]
        return Way(came, went, leant, pressed)

    def goes_back(self, back: Back, gone: int, pose: np.ndarray) -> None:
        """It is at `pose`, on that way back, and past the first `gone` of its poses: the others are its way still."""
        with self._lock:
            self._poses, self._pressed = deque([*back.came[gone - 1:][::-1], pose], maxlen=_KEPT), back.pressed


def look(address: str) -> Found:
    """Which arm answers there. Nothing is written to it. Halt where no such arm does, or one that cannot be moved."""
    try:
        model, serial, software = ur_wire.ask(address, "get robot model", "get serial number", "PolyscopeVersion")
    except Gone as e:
        with contextlib.suppress(Gone):
            if ur_wire.version(address)[0] >= 10:
                raise OtherTablet("X") from e
            raise Halt(f"The robot at {address} answers, but does not say how it is. {_SERVICES}") from e
        raise Halt(f"No Universal Robots arm answers at {address}. Its address is on its tablet: the three lines at the "
                   "top right, then About. This computer has to be on the same network.") from e
    words = software.split()
    number = ".".join(words[1].split(".")[:3]) if len(words) > 1 else software
    major = number.split(".")[0]
    if major.isdigit() and int(major) < 5:
        raise OtherTablet(major)
    if (stands := _STANDS_ON_IT.get(model.removesuffix("e"))) is None:
        raise OtherSize(model)
    return Found(address, stands, serial, number)


def open_arm(found: Found, hz: float, gripper: Any = None) -> "UrArm":
    """The arm, its goals so many a second. `gripper`: what opens and closes at its end (robotiq.py), None for none.
    Nothing on it is changed until hold() or write()."""
    return UrArm(found, hz, gripper)


class UrArm:
    """robot.py's Arm: six joints in degrees, and a gripper in percent of how far it is open."""

    lies_down = turns_off = False
    gives_way = True
    hurries = 1.01 * ur_program.HURRIES
    HELD = 5.0

    def __init__(self, found: Found, hz: float, gripper: Any = None) -> None:
        self.found, self.gripper = found, gripper
        self.names = JOINTS + ((GRIPPER,) if gripper is not None else ())
        self.has_gripper = gripper is not None
        self._start = 0
        self._came = Came()
        try:
            self._measures = ur_wire.measures(found.address)
            self._rtde = Rtde(found.address, _SAYS, may_lack=_MAY_LACK, heard=self._hears)
        except Gone as e:
            raise Halt(f"The robot at {found.address} answers, but does not say where its joints are. {_SERVICES}"
                       ) from e
        self._ours = False
        self.low, self.high = (np.degrees(at) for at in (self._measures.low, self._measures.high))
        if gripper is not None:
            self.low, self.high = np.append(self.low, 0.0), np.append(self.high, 100.0)
        told = self._rtde.latest.said.get("tcp_offset") if self._rtde.latest else None
        self.tip = np.array(told[:3]) if told is not None and np.abs(told[:3]).max() > 0.01 else _TIP
        self._step = 1 / hz
        self._quiet = max(_QUIET_S, 2.5 / hz)
        self._smooth = min(max(self._step / 2, 0.01), 0.05)
        self._wrote: "Deque[float]" = deque(maxlen=6)
        self._fast = 0.0

        self._led = False
        self._over: Optional[Lost] = None
        self._tablet: Tuple[int, Optional[Lost]] = (0, None)
        self._back: Optional[Back] = None
        self._back_s = self._back_at = 0.0
        self._word = self._number = 0
        self._spoke = -1e9
        self._from = self._goal = np.zeros(6)
        self._let_go = np.zeros(6)
        self.gently = False



    def read(self) -> np.ndarray:
        """Where its joints are, as its controller says it. Lost where it says nothing any more, and where the arm was
        stopped while it is held: by its safety system, on its tablet, by anything but us."""
        said = self._said()
        if self._start:
            if time.monotonic() - self._spoke > self._patience():
                self._start, self._over = 0, None
            elif lost := self._stopped(said):
                raise self._ended(lost)
            elif self._fast:
                self._say()
        elif self._over:
            raise self._over
        return self._with_gripper(np.degrees(said["actual_q"]))

    def forget(self) -> None:
        """What stopped it was seen to: from here on read() says where it is, as before it was ever moved."""
        self._over = None

    def goal(self) -> np.ndarray:
        joints = self._goal if self._start else self._said()["target_q"]
        at = np.degrees(joints)
        return np.append(at, self.gripper.goal()) if self.gripper is not None else at

    def write(self, goal: np.ndarray) -> None:
        if not self._start or not self._fast:
            raise self._over or self._unheard()
        said = self._said()
        if lost := self._stopped(said):
            raise self._ended(lost)
        joints = np.radians(np.asarray(goal[:6], np.float64))
        turned = np.degrees(np.abs(joints - self._from))
        if turned.max() > _HALF:
            raise self._ended(Lost(f"{JOINTS[int(np.argmax(turned))]} was to turn more than half a turn."))
        self._goes_to(joints)
        if self.gripper is not None:
            self.gripper.write(float(goal[6]))

    def _goes_to(self, joints: np.ndarray) -> None:
        self._wrote.append(time.monotonic())
        self._goal, self._number = joints, self._number + 1
        self._say()

    def hold(self) -> None:
        """Our program started on its controller, its goal where the arm is, and its end no faster than on a slow way as
        long as `gently` is so. Lost for whatever keeps the arm, or its gripper, from being moved, in words for whoever
        stands beside it."""
        fast = ur_program.GENTLE if self.gently else ur_program.FAST
        if self._start and self._fast == fast and not self._stopped(self._said(again=True)):
            self._say()
            return
        self.stop()
        self._over = None
        if trouble := self.trouble() or (self.gripper.trouble() if self.gripper is not None else None):
            raise Lost(trouble.said())
        self._begin(ur_program.GENTLE if self.gently else ur_program.FAST)

    def loose(self) -> bool:
        """Never: with its motors off, its brakes hold it."""
        return False

    def release(self) -> None:
        """Our program ended. The arm stays where it is."""
        self.stop()

    def heat(self) -> None:
        return None

    def close(self) -> None:
        self.stop()
        self._rtde.close()
        if self.gripper is not None:
            self.gripper.close()

    def points(self, joints: np.ndarray) -> np.ndarray:
        """Where its elbow, its wrist and its fingertip are, in meters from its base: [..., 1, part, xyz]. The parts:
        the far end of each of its bones from the elbow on, the fingertip last."""
        ends, turn = self._along(np.radians(np.asarray(joints, np.float64)[..., :6]))
        tip = ends[..., -1, :] + np.einsum("...ij,j->...i", turn, self.tip)
        return np.concatenate([ends[..., 1:, :], tip[..., None, :]], axis=-2)[..., None, :, :]

    def stop(self) -> bool:
        """The arm brakes now, as hard as it does for itself, and our program ends. Nothing where that does not run, and
        where nothing gets through: then it stops by itself."""
        if self._start:
            with contextlib.suppress(Lost):
                self._say(ur_program.STOP)
            self._start = 0
        self._back = None
        return True

    def turned(self, pose: np.ndarray) -> Optional[Trouble]:
        away = np.asarray(pose, np.float64)[:6] - np.degrees(self._said()["actual_q"])
        joint = int(np.argmax(np.abs(away)))
        if abs(away[joint]) <= _HALF:
            return None
        name, back = JOINTS[joint], away[joint] - 360 * np.sign(away[joint])
        return Trouble(TURNED, (
            f"Its {name} is {_a_turn(away[joint], back)} from where it was when you recorded. It is not turned that far "
            "by itself: its cables would go around with it.",
            f"  On its tablet: change Remote Control to Local (or Manual), press Move, and hold the arrow to the "
            f"{'right' if away[joint] > 0 else 'left'} of {name.capitalize()} until it says {pose[joint]:.0f}. Then change "
            "it back to Remote Control."))



    def now(self) -> Now:
        """How it is now, all of it at once. Nothing is written to it."""
        said, remote = self._said(again=True), self.remote()
        safety, mode = _safety(said), said["robot_mode"]
        return Now(remote=remote, on=mode in (4, _IDLE, 6, _RUNNING),
                   free=mode == _RUNNING, emergency=_stop(safety) == EMERGENCY, protective=_stop(safety) == PROTECTIVE,
                   safety=safety, speed=said["target_speed_fraction"],
                   busy=bool(said["robot_status_bits"] & _RUNS) and not self._start)

    def remote(self) -> Optional[bool]:
        """Whether its tablet is on Remote Control. None where that is not said: by an older one, that knows none, and by
        one that does not answer."""
        try:
            says, = ur_wire.ask(self.found.address, "is in remote control")
        except Gone:
            return None
        return {"true": True, "false": False}.get(says)

    def trouble(self) -> Optional[Trouble]:
        """What keeps it from being moved now, the first thing to see to; None where nothing does. Nothing is written
        to it. unlock() sees to PROTECTIVE, power_on() to OFF and BRAKES, both on Remote Control alone, and somebody
        beside it to the others. Not here: what is wrong with its gripper (gripper.trouble()). After an emergency stop
        that is off, and is no reason not to push the arm away from whoever it holds."""
        if not self._start:
            self._rtde.wait(lambda said: not said["robot_status_bits"] & _RUNS, 2 * self._quiet + 0.5)
        now = self.now()
        stop = _stop(now.safety)
        if stop or not now.free or now.remote is False:
            self.gently = True
        if stop and stop != PROTECTIVE:
            return _trouble(stop, now.safety)
        for what, true in ((LOCAL, now.remote is False), (PROTECTIVE, stop), (OFF, not now.on), (BRAKES, not now.free),
                           (BUSY, now.busy)):
            if true:
                return _trouble(what)
        return _slow(now) if now.slowed else None

    def unlock(self) -> Optional[Trouble]:
        """The protective stop it is in ended. It moves nothing, and the way after it is a slow one. What trouble()
        says then: None where it can be moved. In any other trouble nothing is done: an emergency stop is let out by
        hand, and a fault is not for this to end."""
        self.stop()
        trouble, ends = self.trouble(), time.monotonic() + _UNLOCKS_S
        while trouble is not None and trouble.what == PROTECTIVE:
            if time.monotonic() > ends:
                return Trouble(PROTECTIVE, ("Its controller does not let it go on. Its tablet says why.",))
            self._press("close safety popup", "unlock protective stop")
            self._rtde.wait(lambda said: _stop(_safety(said)) != PROTECTIVE, 0.5)
            trouble = self.trouble()
        self._over = self._over if trouble else None
        return trouble

    def power_on(self) -> Optional[Trouble]:
        """Its power turned on and its brakes let go: a clicking of its joints, and no way anywhere. The way after it is
        a slow one. What trouble() says then: None where it can be moved. In any other trouble nothing is done."""
        self.stop()
        trouble = self.trouble()
        for what, question, mode, seconds in ((OFF, "power on", _IDLE, _POWERS_S),
                                              (BRAKES, "brake release", _RUNNING, _FREES_S)):
            if trouble is None or trouble.what != what:
                continue
            self._press("close safety popup", question)
            self._rtde.wait(lambda said: said["robot_mode"] == mode or _stop(_safety(said)) is not None, seconds)
            if (trouble := self.trouble()) is not None and trouble.what == what:
                return Trouble(what, ("It does not turn on. Its tablet says why.",))
        self._over = self._over if trouble else None
        return trouble

    def give_way(self) -> None:
        """A hand may push the arm now, as long as this is called again within _PUSHED_S, and again: that is said by a
        key held down. Not called, or nothing gets through, and it holds itself where it is; so does stop() at once. The
        way after it is a slow one. Lost where it cannot be let go of: with the words of trouble(), and Tight where its
        controller does not let it. How far up its speed slider is counts for its own ways alone.

        It carries what its tablet was told that it carries: told wrong, it sinks or rises by itself."""
        if self._start and not self._fast and not self._led and time.monotonic() - self._spoke <= _PUSHED_S:
            said = self._said()
            if lost := self._stopped(said):
                self._ended(lost)
                raise lost if said[ur_program.READS[1]] == ur_program.HEARD_NOTHING else self._tight(lost)
            self._say(ur_program.GIVE_WAY)
            return
        self.stop()
        if (trouble := self.trouble()) and trouble.what != SLOW:
            raise Lost(trouble.said())
        self.gently, self._let_go = True, self._said()["actual_q"]
        try:
            self._begin(0.0)
        except Lost as lost:
            raise self._tight(lost) from lost

    def _tight(self, lost: Lost) -> Lost:
        """What to raise for `lost`, once it was let go of. Tight, where it stands as it stood before and nothing that
        somebody beside it has to see to first is why. WHY not by how soon: how long its controller looks at what
        presses on it before it stops is written nowhere."""
        trouble = self.trouble()
        pushed = np.abs(self._said()["actual_q"] - self._let_go).max() > _SAME
        return lost if pushed or (trouble and trouble.what not in (PROTECTIVE, SLOW)) else Tight(str(lost))

    def go_back(self, on: bool = True) -> bool:
        """The way it came, gone back slowly as long as this is called again within _QUIET_S, and again: that is said by
        a key held down, of an arm that presses on somebody and is Tight. Not called, or nothing gets through, and it
        holds itself where it is; so does stop() at once. `on`: False, and it stands where it is on that way until it is
        told to go on. True once it is as far back as it goes at a time: _BACK_M, and no further than all of it goes on
        leaving where it presses. WHY not past where it had turned round: from there on it came at them. Lost where it
        cannot be moved, where nothing shows which way it came, and once something stopped it on that way: it lies
        behind the arm, and may be who pushes it. That way is not gone on, however often it is asked for."""
        if self._back is None:
            self.stop()
            if trouble := self.trouble():
                raise Lost(trouble.said())
            back = self.way_back()
            self._came.goes_back(back, 1, back.poses[0])
            self.gently = True
            self._begin(ur_program.AWAY)
            self._back, self._back_s, self._back_at = back, 0.0, time.monotonic()
        said, back, now = self._said(), self._back, time.monotonic()
        if lost := self._stopped(said):
            gone = self._outline(said["actual_q"]) - self._outline(back.pressed)
            if _stop(_safety(said)) and np.linalg.norm(gone, axis=-1).max() > _NEARER_M:
                self._came = Came()
            raise self._ended(lost)
        self._back_s, self._back_at = min(self._back_s + min(now - self._back_at, 0.1) * on, back.at[-1]), now
        self._came.goes_back(back, int(np.searchsorted(back.at, self._back_s, "right")), said["actual_q"])
        self._goes_to(np.array([np.interp(self._back_s, back.at, joint) for joint in back.poses.T]))
        return bool(self._back_s == back.at[-1])

    def way_back(self) -> Back:
        """Where go_back() would take it from here. Lost where nothing shows which way it came, and where somebody leans on
        it from there. It moves nothing.
        WHY it leaves out what lies about where it presses, and what is further on, the way it was going: it bounces off
        whom it runs into, and what it went through last is then between here and them."""
        here = self._said()["actual_q"]
        came, went, leant, pressed = self._came.before(here)
        pressed = here if pressed is None else pressed
        poses = np.concatenate([here[None], came])
        parts, on = self._outline(poses) - self._outline(pressed), np.diff(self._outline(went), axis=0)[0]
        away = np.linalg.norm(parts, axis=-1)
        past = (parts * on).sum(axis=-1).max(axis=-1) / max(float(np.linalg.norm(on, axis=-1).max()), 1e-9)
        first = 1 + int(np.argmin(np.append((past > _PAST_M) | (away.max(axis=-1) <= _NEARER_M), False)[1:]))
        poses, away, past = (np.delete(each, np.s_[1:first], 0) for each in (poses, away, past))
        legs = np.maximum(
            np.linalg.norm(np.diff(self._outline(poses), axis=0), axis=-1).max(axis=-1, initial=0) / ur_program.AWAY,
            np.abs(np.diff(poses, axis=0)).max(axis=-1, initial=0) / _TURNS)
        at = np.append(0.0, np.cumsum(legs))
        turned = (past > _PAST_M) | (away < np.maximum.accumulate(away, axis=0) - _NEARER_M).any(axis=-1)
        ends = np.flatnonzero(turned | (at > _BACK_M / ur_program.AWAY))
        far = away[:ends[0] if len(ends) else None].max(axis=-1)
        count = 1 + int(np.argmax(far))
        if far[count - 1] - far[0] < _LEAST_M or at[1] > _JOINS_M / ur_program.AWAY:
            raise Lost("nothing here shows which way it came.")
        by, back = self._outline(here) - self._outline(here - leant), self._outline(poses[1]) - self._outline(here)
        if np.linalg.norm(by, axis=-1).max() > _LEANT_M and (by * back).sum() < 0:
            raise Lost("who presses on it may stand where it came from.")
        return Back(poses[:count], at[:count], came[first - 1:], pressed)

    def _outline(self, joints: np.ndarray) -> np.ndarray:
        """points() of poses in radians, and two more, beside its fingertip: [..., part, xyz]. WHY those two: its last wrist
        turns its gripper's fingers against somebody, and takes none of the others anywhere."""
        ends, turn = self._along(joints)
        tips = self.tip + _BESIDE_M * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        return np.concatenate([ends[..., 1:, :], ends[..., -1:, :] + np.einsum("...ij,kj->...ki", turn, tips)], axis=-2)

    def let_go(self) -> None:
        """A hand may lead the arm through a job now, as long as led() is called within _PUSHED_S, and again. Nothing may
        touch the arm as this is called (ur_program.led). Lost as give_way() has it."""
        self.stop()
        if trouble := self.trouble():
            raise Lost(trouble.said())
        self.gently = True
        self._begin(0.0, led=True)

    def led(self) -> np.ndarray:
        """Where that hand has led it by now, and leave to go on. Lost once the arm holds itself, for whatever reason, this
        computer's own silence too. WHY it is not let go of again by this: a hand is on it, and it may hold something."""
        if not (self._start and self._led) or time.monotonic() - self._spoke > _PUSHED_S:
            raise self._over or self._ended(self._unheard())
        if lost := self._stopped(self._said()):
            raise self._ended(lost)
        self._say(ur_program.GIVE_WAY)
        return self.read()

    def carries(self) -> Optional[float]:
        """What its tablet was told that it carries, in kilograms: its gripper, and nothing that is in it. Loose, it
        holds up that much. None: its software says nothing of it."""
        return self._said(again=True).get("payload")

    def holds(self) -> Tuple[bool, float]:
        """Whether its gripper has something in its hand, by its own word, and how far it is open. Its joints are not
        read for that: read() has a stop of the arm's own to say until it is held again."""
        return self.gripper.holds(), self.gripper.read()

    def grips(self) -> Optional[bool]:
        """Whether its gripper has something in its hand by its last word, never waited for; None while its fingers move."""
        return self.gripper.now() if self.gripper is not None else None

    def open_gripper(self) -> Optional[Trouble]:
        """Its gripper opened all the way, and what it holds let go. The gripper has a line of its own and nothing is
        asked of the arm, so this works in a protective stop too. None once it is open, else what is wrong with it."""
        return self.gripper.opens() if self.gripper is not None else None



    def _begin(self, fast: float, led: bool = False) -> None:
        """Our program started: the one that goes to its goals, its end so `fast` at most, or at 0 the one that a hand
        may push, or lead."""
        if not self._ours:
            self._open(ur_program.WRITES)
        said = self._said()
        self._came.starts(fast)
        self._from = self._goal = said["target_q"]
        self._wrote.clear()
        self._start, self._word, self._number = random.randrange(1, 2 ** 31), 0, 0
        self._fast, self._led, self._over = fast, led, None
        wanted, does = ur_program.FOLLOW if fast else ur_program.GIVE_WAY, self._doing
        start, started = self._start, time.monotonic()
        self._say(wanted)
        try:
            ur_wire.play(self.found.address, ur_program.program(
                start, self._quiet, self._smooth, self._measures.fastest.tolist(), self.tip.tolist(), fast)
                if fast else ur_program.led(start, _PUSHED_S, ur_program.FAST) if led else
                ur_program.gives_way(start, _PUSHED_S, self.found.software))
        except Gone as e:
            self._start = 0
            raise Lost("its controller takes no program from this computer.") from e
        names = ur_program.READS
        while not self._rtde.wait(lambda now: now[names[0]] == start and now[names[1]] == does, 0.02):
            self._say(wanted)
            if stop := _stop(safety := _safety(self._said())):
                self._start, self.gently = 0, True
                raise Lost(_trouble(stop, safety).said())
            if time.monotonic() - started > _STARTS_S:
                self._start = 0
                raise Lost("its controller did not start the program that moves it. Look at its tablet.")
        threading.Thread(target=self._heeds_tablet, args=(start,), name="ur-tablet", daemon=True).start()

    def _heeds_tablet(self, start: int) -> None:
        """On a thread of its own, as long as the program of that start goes on: whether its tablet still leaves the arm
        to this computer. What it hears is seen to by the next read() or write()."""
        unheard, says = 0, "true"
        with contextlib.closing(ur_wire.Dashboard(self.found.address, _ASKS_S)) as tablet:
            while self._start == start and says == "true" and unheard < _UNHEARD:
                due = time.monotonic() + _ASKS_S
                try:
                    says, unheard = tablet.ask("is in remote control"), 0
                except Gone:
                    unheard += 1
                if says == "false":
                    self._tablet = start, TakenOver(SET_TO_LOCAL)
                elif unheard == _UNHEARD:
                    self._tablet = start, self._lost()
                else:
                    time.sleep(max(0.0, due - time.monotonic()))

    def _press(self, *buttons: str) -> None:
        """As on its tablet. Whether it came of it is read off its state, not its answer."""
        with contextlib.suppress(Gone):
            ur_wire.ask(self.found.address, *buttons)

    def _say(self, wanted: int = ur_program.FOLLOW) -> None:
        self._word += 1
        try:
            self._rtde.write(self._start, self._word, self._number, wanted, *self._goal, self._next())
        except Gone as e:
            raise self._lost() from e
        self._spoke = time.monotonic()

    def _next(self) -> float:
        """The seconds until the next goal: the policy's step, or a slow way's tick, whichever the last ones were nearer
        to. Never as they were measured: on a busy computer one comes late and the next early, and that is no hurry."""
        if len(self._wrote) < 2:
            return self._step
        apart = (self._wrote[-1] - self._wrote[0]) / (len(self._wrote) - 1)
        return min(self._step, TICK, key=lambda seconds: abs(seconds - apart))

    def _said(self, again: bool = False) -> Any:
        """What the controller said last. `again`: connected to once more where it says nothing any more."""
        state = self._rtde.latest
        if self._rtde.why is None and state is not None and time.monotonic() - state.at <= _SILENT_S:
            return state.said
        if not again:
            raise self._lost()
        self._rtde.close()
        self._open(ur_program.WRITES if self._ours else ())
        assert self._rtde.latest is not None
        return self._rtde.latest.said

    def _hears(self, state: ur_wire.State) -> None:
        """Every state as it comes, on the thread that reads them. WHY not by our program's own word alone: once the arm
        is stopped, that stands there still."""
        said = state.said
        start, does = (said[name] for name in ur_program.READS)
        runs = said["robot_status_bits"] & _RUNS
        holds = said["robot_mode"] == _RUNNING and not _stop(_safety(said)) and not (runs and does == ur_program.GIVES_WAY)
        self._came.hears(state.at, said["actual_q"], said["target_q"], holds,
                         bool(holds and runs and start == self._start != 0 and does == ur_program.FOLLOWS))

    def _open(self, writes: Sequence[str]) -> None:
        try:
            fresh = Rtde(self.found.address, _SAYS, writes, may_lack=_MAY_LACK, heard=self._hears)
        except Taken:
            raise Lost("another program on this network moves this arm. Close it first.") from None
        except Old:
            raise Lost(f"its software, {self.found.software}, is too old to be moved from here. Universal Robots has a "
                       "newer one: 5.3 or later.") from None
        except Gone as e:
            raise self._lost() from e
        self._rtde.close()
        self._rtde, self._ours = fresh, bool(writes)

    def _stopped(self, said: Any) -> Optional[Lost]:
        """Why the arm no longer goes on, None as long as it does."""
        stop = _stop(_safety(said))
        if stop or said["robot_mode"] != _RUNNING:
            self.gently = True
            return Lost(" ".join(_trouble(stop, _safety(said)).lines) if stop else "its power went off.")
        about, lost = self._tablet
        if lost is not None and about == self._start:
            self.gently = True
            return lost
        start, does = (said[name] for name in ur_program.READS)
        if start == self._start and does == ur_program.HEARD_NOTHING:
            return self._unheard()
        if start == self._start and does == ur_program.TOO_FAST:
            return Lost(LED_TOO_FAST)
        if start != self._start or does != self._doing or not said["robot_status_bits"] & _RUNS:
            return Lost("its program was stopped, on its tablet or from another computer.")
        if self._fast and (speed := said["target_speed_fraction"]) < _ALL:
            return Lost(f"the speed slider on its tablet was pulled to {100 * speed:.0f}%.")
        return None

    def _ended(self, lost: Lost) -> Lost:
        """What is to be raised of it. No goal is written any more until hold(): what stops the arm is told to, whatever
        stopped it already."""
        self.stop()
        self._over = lost
        return lost

    @property
    def _doing(self) -> int:
        """What our program says that it does, as long as it goes on."""
        return ur_program.FOLLOWS if self._fast else ur_program.LED if self._led else ur_program.GIVES_WAY

    def _patience(self) -> float:
        """How long our program goes on without a word, in seconds."""
        return self._quiet if self._fast else _PUSHED_S

    def _unheard(self) -> Lost:
        return Lost(f"nothing from this computer reached it for {self._patience():.2g} seconds, so it stopped by itself.")

    def _lost(self) -> Lost:
        return Lost("the robot does not answer any more. Check its power and the network cable between it and this "
                    "computer.")

    def _with_gripper(self, joints: np.ndarray) -> np.ndarray:
        return np.append(joints, self.gripper.read()) if self.gripper is not None else joints

    def _along(self, at: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The far end of each of its six bones, one after another, and how the last of them is turned."""
        a, d, alpha = self._measures.a, self._measures.d, self._measures.alpha
        turn = np.broadcast_to(np.eye(3), at.shape[:-1] + (3, 3))
        end, ends = np.zeros(at.shape[:-1] + (3,)), []
        for joint in range(6):
            cos, sin = np.cos(at[..., joint]), np.sin(at[..., joint])
            end = end + turn[..., :, 2] * d[joint]
            x = turn[..., :, 0] * cos[..., None] + turn[..., :, 1] * sin[..., None]
            y = turn[..., :, 1] * cos[..., None] - turn[..., :, 0] * sin[..., None]
            z = turn[..., :, 2]
            end = end + x * a[joint]
            up, over = np.cos(alpha[joint]), np.sin(alpha[joint])
            turn = np.stack([x, y * up + z * over, z * up - y * over], axis=-1)
            ends.append(end)
        return np.stack(ends, axis=-2), turn


def _safety(said: Any) -> str:
    return _SAFETY.get(said.get("safety_status", said.get("safety_mode", 1)), "UNKNOWN")


def _stop(safety: str) -> Optional[str]:
    """Which stop that state is, None for one the arm moves in."""
    if safety in ("NORMAL", "REDUCED"):
        return None
    if safety == "PROTECTIVE_STOP":
        return PROTECTIVE
    return EMERGENCY if "EMERGENCY" in safety else SAFEGUARD if safety.endswith("_STOP") else FAULT


def _trouble(what: str, safety: str = "") -> Trouble:
    if what == FAULT:
        return Trouble(FAULT, (f"Its own safety system stopped it ({safety}). Its tablet says why.",))
    return Trouble(what, _WORDS[what])


def _slow(now: Now) -> Trouble:
    stands = f"The speed slider on its tablet is at {100 * now.speed:.0f}%."
    goes = "the arm goes as fast as in your recordings, and no faster."
    if now.remote is None:
        return Trouble(SLOW, (f"{stands} Pull it to 100%: {goes}",))
    return Trouble(SLOW, (f"{stands} It needs to be at 100%: {goes} On its tablet:",
                          "  1.  At the top right, change Remote to Local (or Manual). Before that the slider does not move.",
                          "  2.  Pull the speed slider, at the bottom, to 100%.",
                          "  3.  At the top right, change it back to Remote."))


def _a_turn(away: float, back: float) -> str:
    return "a whole turn" if abs(back) < 45 else f"{abs(away):.0f} degrees, more than half a turn,"
