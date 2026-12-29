"""
The arm of a policy among everything on this computer's USB: found by what its motors keep, then read, moved, held up
and let go through the LeRobot installed here.

In one sentence: every USB serial port (look) → a board known to carry such an arm's motors is opened and only read:
which motors answer, the calibration each keeps, whether it pulls → the calibration file those numbers came from says
which arm it is, and whether it is the leader → open_arm() → an Arm (robot.py) over LeRobot's own bus, in the units the
policy was recorded in.

WHY LeRobot's bus and never its robot: the robot's connect() turns the torque on with whatever goal the motors last had,
0 in one just powered, and the arm leaps to it; it turns the torque off to set the motors up, and an arm held up falls;
and a robot object that is forgotten, or ends with its process, turns the torque off.
"""
from __future__ import annotations

import contextlib
import errno
import glob
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, TypeVar

import numpy as np

from seq.run.lerobot_here import LeRobot
from seq.run.needs import DEGREES
from seq.run.robot import Arm, Halt, Lost

try:
    import fcntl
    import termios
except ImportError:
    fcntl = termios = None

FOLLOWER, LEADER = "follower", "leader"

ARM, NO_POWER, NO_PERMISSION, BUSY, NOT_AN_ARM, UNKNOWN_BOARD = (
    "arm", "no power", "no permission", "busy", "not an arm", "unknown board")


_BOARDS = {(0x1A86, 0x55D3)}
_MODEL = "sts3215"
_MODEL_NUMBER = 777
_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_GRIPPER = "gripper"
_COUNTS = 4095
_TRIES = 3
_FAR = round(3 * _COUNTS / 360)
_STILL = 4
_SETTLES_S = 0.3
_LATE_S = 0.005


_SET = (("Operating_Mode", 0), ("P_Coefficient", 16), ("I_Coefficient", 0), ("D_Coefficient", 32))
_SET_GRIPPER = (("Max_Torque_Limit", 500), ("Protection_Current", 250), ("Overload_Torque", 25))
_LETS_GO_HOT = 4



_BENDS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
_SHOULDER, _BONES = 0.0304 + 0.1166j, np.array([0.0280 + 0.1126j, 0.1349 + 0.0052j, 0.1592 + 0j])
_TURNS = np.array([110.0, 100.0, 97.0, 95.0])

_BROKEN = (OSError, RuntimeError, termios.error if termios else OSError)

T = TypeVar("T")


@dataclass(frozen=True)
class Kind:
    """A robot this can move: an SO-100 or an SO-101."""

    motors: Tuple[str, ...] = _MOTORS

    @property
    def joints(self) -> Tuple[str, ...]:
        """As LeRobot records them."""
        return tuple(f"{motor}.pos" for motor in self.motors)


class _Kept(NamedTuple):
    """What one motor keeps of its joint's calibration."""

    homing: int
    low: int
    high: int


@dataclass(frozen=True)
class Found:
    """An arm on a port, by what its motors keep."""

    port: str
    name: Optional[str]
    role: Optional[str]
    counts: Tuple[int, ...]
    missing: Tuple[Tuple[str, int], ...]
    loose: bool
    marks: Tuple[int, ...]
    turned: Tuple[int, ...] = ()

    @property
    def calibrated(self) -> bool:
        """Whether it was, to the end: a motor as it is sold goes a whole turn, and of these joints only a wrist's roll
        can."""
        return any(count < _COUNTS for motor, count in zip(_MOTORS, self.counts) if motor != "wrist_roll")


@dataclass(frozen=True)
class Port:
    port: str
    state: str

    arm: Optional[Found] = None
    board: str = ""


def kind_of(robot_type: str, joints: Sequence[str]) -> Optional[Kind]:
    """The robot a policy was recorded on, by LeRobot's name for it and its joints'; None for one not known here."""
    kind = Kind()
    ours = robot_type in ("so100_follower", "so101_follower", "so_follower") and set(joints) == set(kind.joints)
    return kind if ours else None


def look(lerobot: LeRobot, kind: Kind, ports: Optional[Iterable[str]] = None) -> List[Port]:
    """Every USB serial port and what is on it; with `ports`, those alone, which someone says an arm is on. Nothing is
    written to any motor."""
    listed = _listed()
    if ports is None:
        known = {name: (p.vid, p.pid) in _BOARDS for name, p in listed.items() if p.vid is not None}
    else:
        known = {_one_name(port): True for port in ports}
    seen = []
    for name, ours in sorted(known.items()):
        info = listed.get(name)
        board = (info.product or info.description or "") if info else ""
        seen.append(_look_at(lerobot, name, board) if ours else Port(name, UNKNOWN_BOARD, board=board))
    return seen


def open_arm(lerobot: LeRobot, kind: Kind, found: Found, units: str) -> Arm:
    """The arm on that port, its joints in `units`, DEGREES or PERCENT. Nothing in its motors is changed until hold() or
    write()."""
    if found.role == LEADER or found.missing:
        raise ValueError(f"a whole arm that is no leader is opened here, not {found}")
    return _Arm(lerobot, kind, found, units)


def so_points(arm: Any, joints: np.ndarray) -> np.ndarray:
    """Arm.points() of an SO-100 or an SO-101, one or two of them (left_, right_). An arm in units of its own range goes
    from -100 to 100, whose ends its calibration has; where it does not say how many `degrees` a unit is, they are taken
    to be an SO-101's own, to which people turn each joint as they calibrate it."""
    names = list(arm.names)
    arms = [name[:-len("shoulder_pan.pos")] for name in names if name.endswith("shoulder_pan.pos")]
    bends = np.array([[names.index(f"{which}{joint}.pos") for joint in _BENDS] for which in arms or [""]])
    degrees: Optional[np.ndarray] = getattr(arm, "degrees", None)
    if degrees is None:
        degrees = np.ones(len(names))
        if (arm.low[bends] == -100).all():
            degrees[bends] = _TURNS / 100
    return points_of((joints * degrees)[..., bends])


def points_of(degrees: np.ndarray) -> np.ndarray:
    """Where an SO-101's elbow, wrist and fingertip are, in meters from its base, with its _BENDS at `degrees`."""
    at = np.radians(degrees)
    pan, bent = at[..., :1], np.cumsum(at[..., 1:], axis=-1)
    out = _SHOULDER + np.cumsum(_BONES * np.exp(-1j * bent), axis=-1)
    return np.stack([out.real * np.cos(pan), -out.real * np.sin(pan), out.imag], axis=-1)


def _listed() -> Dict[str, Any]:
    """This computer's serial ports now, by name."""
    from serial.tools import list_ports

    return {_one_name(p.device): p for p in list_ports.comports()}


def _one_name(port: str) -> str:
    """macOS has every port twice, /dev/tty.x and /dev/cu.x: one name for the two."""
    return port.replace("/dev/tty.", "/dev/cu.", 1) if sys.platform == "darwin" else port


def _taken(port: str) -> bool:
    """Whether another program has this port open. It would open here all the same, and of two on one bus each takes the
    other's answers: an arm that the first one holds up would fall."""
    by, us, device = set(), str(os.getpid()), os.path.realpath(port)
    if sys.platform == "darwin" and os.path.exists(port):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            by.update(subprocess.run(["/usr/sbin/lsof", "-t", "--", port, port.replace("/dev/cu.", "/dev/tty.", 1)],
                                     capture_output=True, text=True, timeout=10).stdout.split())
    for fd in glob.iglob("/proc/[0-9]*/fd/*"):
        with contextlib.suppress(OSError):
            if os.readlink(fd) == device:
                by.add(fd.split("/")[2])
    return bool(by - {us})


def _look_at(lerobot: LeRobot, port: str, board: str) -> Port:
    if _taken(port):
        return Port(port, BUSY, board=board)
    bus = _bus(port, DEGREES)
    try:
        bus.connect(handshake=False)
    except _BROKEN as e:
        return Port(port, _refused(e), board=board)
    try:
        models = {m: n for m in _MOTORS if (n := _model(bus, m)) is not None}
        if not models:
            return Port(port, NO_POWER, board=board)
        if set(models.values()) != {_MODEL_NUMBER}:
            return Port(port, NOT_AN_ARM, board=board)
        kept = _calibration(bus, list(models))
        pulls = _read(bus, "Torque_Enable", list(models))
    except _BROKEN:
        return Port(port, NO_POWER, board=board)
    finally:
        _shut(bus)
    name, role, turned = _whose(lerobot, kept)
    return Port(port, ARM, board=board, arm=Found(
        port, name, role, tuple(kept[m].high - kept[m].low if m in kept else 0 for m in _MOTORS),
        tuple((m, n) for n, m in enumerate(_MOTORS, 1) if m not in models), not any(pulls.values()), _marks(kept),
        turned))


def _model(bus: Any, motor: str, tries: int = 2) -> Optional[int]:
    """The model a motor says it is, None where none answers. Not LeRobot's ping(), to which a motor with an alarm on is
    no motor."""
    try:
        return _read(bus, "Model_Number", [motor], tries=tries)[motor]
    except ConnectionError:
        return None


def _whose(lerobot: LeRobot, kept: Dict[str, _Kept]) -> Tuple[Optional[str], Optional[str], Tuple[int, ...]]:
    """The arm whose calibration file holds the very numbers its motors keep: its name, its role, each joint's
    drive_mode. A leader and a follower are the same motors under the same numbers: only the file tells them apart, and
    where a robot's and a teleoperator's both fit, neither does."""
    fits = []
    for folder, role in (("robots", FOLLOWER), ("teleoperators", LEADER)):
        for file in sorted(lerobot.calibration.glob(f"{folder}/*/*.json")):
            try:
                said = json.loads(file.read_text(encoding="utf-8"))
                theirs = {m: _Kept(said[m]["homing_offset"], said[m]["range_min"], said[m]["range_max"]) for m in kept}
                turned = tuple(int(said[m].get("drive_mode") or 0) for m in _MOTORS)
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                continue
            if theirs == kept:
                fits.append((file.stem, role, turned))
    return fits[0] if len({role for _, role, _ in fits}) == 1 else (None, None, ())


class _Arm:
    """robot.py's Arm: six motors on one port."""

    lies_down = turns_off = has_gripper = True
    gives_way = gently = False
    hurries = 1.0

    def __init__(self, lerobot: LeRobot, kind: Kind, found: Found, units: str) -> None:
        kept = {m: _Kept(*found.marks[3 * n:3 * n + 3]) for n, m in enumerate(_MOTORS)}
        self._lerobot, self._port, self.names = lerobot, found.port, kind.joints
        self._bus = _bus(found.port, units, kept, found.turned)
        try:
            self._bus.connect(handshake=False)
            _alone(self._bus)
            now = _calibration(self._bus)
            self._limits = (_read(self._bus, "Max_Temperature_Limit"), _read(self._bus, "Unloading_Condition"))
        except _BROKEN as e:
            _shut(self._bus)
            raise Halt(f"The arm on {found.port} does not answer any more. Check its power and its cable.") from e
        if now != kept:
            _shut(self._bus)
            raise Halt(f"The arm on {found.port} is another one than a moment ago.")
        turns = np.array([(c.high - c.low) / 2 * 360 / _COUNTS for c in kept.values()])
        body, in_degrees = np.array(_MOTORS) != _GRIPPER, units == DEGREES
        self.high = np.where(body & in_degrees, turns, 100.0)
        self.low = np.where(body, -self.high, 0.0)

        self.degrees = np.where(body & (not in_degrees), turns / 100, 1.0)

    points = so_points

    def read(self) -> np.ndarray:
        """Asked of all six at once, and where that came back broken of each alone, which also says which one is gone.
        LeRobot waits 50 ms for an answer, and the first that is silent ends it."""
        at: Dict[str, float] = {}
        motor = None
        try:
            try:
                at = _read(self._bus, "Present_Position", tries=1, normalize=True)
            except ConnectionError:
                for motor in _MOTORS:
                    at.update(_read(self._bus, "Present_Position", [motor], tries=1, normalize=True))
        except _BROKEN as e:
            raise self._lost(e, motor) from e
        return np.array([at[m] for m in _MOTORS], dtype=np.float64)

    def goal(self) -> np.ndarray:
        """No motor goes past its range, whatever it was told: in degrees, LeRobot writes a goal out there as it is."""
        at = self._sure(self._bus.sync_read, "Goal_Position", normalize=True)
        return np.clip(np.array([at[m] for m in _MOTORS], dtype=np.float64), self.low, self.high)

    def write(self, goal: np.ndarray) -> None:
        self._sure(self._bus.sync_write, "Goal_Position", {m: float(g) for m, g in zip(_MOTORS, goal)})

    def stop(self) -> bool:
        return False

    def turned(self, pose: np.ndarray) -> None:
        return None

    def loose(self) -> bool:
        return len(self._off()) == len(_MOTORS)

    def hold(self) -> None:
        if not (off := self._off()):
            return
        if len(off) == len(_MOTORS):
            self._set_up()
        at = self._all("Present_Position")
        for motor in off:
            if (past := abs(at[motor] - self._within(motor, at[motor]))) > _FAR:
                raise Lost(f"{motor} is {past * 360 / _COUNTS:.0f} degrees past where its calibration ends. Move it "
                           "back by hand.")
        ours = off
        for _ in range(_TRIES):
            at = self._take(off)
            if not (off := self._off()):
                break
        else:
            self._let_go(ours)
            raise Lost(f"{_named(off[0])} does not hold.")
        ends = time.monotonic() + _SETTLES_S
        while time.monotonic() < ends:
            now = self._all("Present_Position")
            for motor in _MOTORS:
                if motor != _GRIPPER and abs(now[motor] - at[motor]) > _FAR:
                    self._let_go(ours)
                    raise Lost(f"{motor} moved as its motor came on, so the arm was let go.")

    def _take(self, motors: List[str]) -> Dict[str, int]:
        """The torque of `motors` on, the goal of each read back first as where it is, or as the end of its range just
        short of that: the arm leaps to a goal that did not get there. Returns where every motor was."""
        for _ in range(10):
            at = self._all("Present_Position")
            self._put("Goal_Position", {m: at[m] for m in motors})
            goal, now = self._all("Goal_Position"), self._all("Present_Position")
            if all(goal[m] in (at[m], self._within(m, at[m])) and abs(now[m] - at[m]) <= _STILL for m in motors):
                break
        else:
            raise Lost("the arm would not lie still to be held.")
        self._put("Torque_Enable", {m: 1 for m in motors})
        return at

    def _set_up(self) -> None:
        """The motors, all of them loose, set as LeRobot's own robot sets them, and unlocked for it: they keep it."""
        self._sure(self._bus.disable_torque, num_retry=_TRIES)
        self._sure(self._bus.configure_motors)
        for motor in _MOTORS:
            also = _SET_GRIPPER if motor == _GRIPPER and self._lerobot.release >= (0, 4) else ()
            for register, value in (*_SET, *also):
                self._sure(self._bus.write, register, motor, value, normalize=False)
        self._put("Lock", {m: 1 for m in _MOTORS})

    def release(self) -> None:
        self._let_go(list(_MOTORS))

    def _let_go(self, motors: List[str]) -> None:
        """All at once, and read back: LeRobot's own goes motor by motor and stops at one with an alarm on."""
        for _ in range(_TRIES):
            self._put("Torque_Enable", {m: 0 for m in motors})
            if not (pull := [m for m in motors if m not in self._off()]):
                return
        raise Lost(f"{_named(pull[0])} does not let go.")

    def heat(self) -> Optional[Tuple[str, int, int]]:
        limit, lets_go = self._limits
        try:
            now = _read(self._bus, "Present_Temperature", tries=1)
        except _BROKEN:
            return None
        hottest = max((m for m in _MOTORS if lets_go[m] & _LETS_GO_HOT), key=lambda m: now[m], default=None)
        return (hottest, now[hottest], limit[hottest]) if hottest else None

    def close(self) -> None:
        _shut(self._bus)

    def _within(self, motor: str, at: int) -> int:
        """The place nearest to `at` that is in the motor's range."""
        kept = self._bus.calibration[motor]
        return min(kept.range_max, max(kept.range_min, at))

    def _off(self) -> List[str]:
        """The motors that do not pull."""
        pulls = self._all("Torque_Enable")
        return [m for m in _MOTORS if not pulls[m]]

    def _all(self, register: str) -> Dict[str, int]:
        return self._sure(self._bus.sync_read, register, normalize=False)

    def _put(self, register: str, values: Dict[str, int]) -> None:
        self._sure(self._bus.sync_write, register, values, normalize=False)

    def _sure(self, call: Callable[..., T], *args: Any, **said: Any) -> T:
        try:
            return _again(self._bus, _TRIES, call, *args, **said)
        except _BROKEN as e:
            raise self._lost(e) from e

    def _lost(self, e: BaseException, silent: Optional[str] = None) -> Lost:
        """What to look at. The motors are one chain from the board on: where the first is silent, all are."""
        if isinstance(e, RuntimeError):
            which = re.search(r"(?:id_=|motor ID )(\d)", str(e))
            return Lost(f"{_named(_MOTORS[int(which[1]) - 1]) if which else 'a motor'} reports a fault: "
                        f"{str(e).rsplit('] ', 1)[-1]} With the arm lying down, turn its power off and on.")
        if self._port in _listed():
            with contextlib.suppress(*_BROKEN):
                silent = silent or next((m for m in _MOTORS if _model(self._bus, m, tries=1) is None), None)
                if silent == _MOTORS[0]:
                    return Lost("the arm does not answer any more. Check its power.")
                return Lost(f"{_named(silent)} does not answer any more. Check its cable." if silent else
                            "the arm's motors answer only now and then. Check its cables.")
        return Lost("the arm is gone from USB. Check its cable to this computer.")


def _bus(port: str, units: str, kept: Optional[Dict[str, _Kept]] = None, turned: Sequence[int] = ()) -> Any:
    """LeRobot's own bus over the six motors of an SO arm, not opened yet."""
    import lerobot.motors as motors

    make = getattr(motors, "SerialMotorsBus", None)
    if make is None:
        from lerobot.motors.feetech import FeetechMotorsBus as make
    body = motors.MotorNormMode.DEGREES if units == DEGREES else motors.MotorNormMode.RANGE_M100_100
    return make(port=port, motors={
        m: motors.Motor(n, _MODEL, motors.MotorNormMode.RANGE_0_100 if m == _GRIPPER else body)
        for n, m in enumerate(_MOTORS, 1)
    }, calibration={
        m: motors.MotorCalibration(id=n, drive_mode=turned[n - 1] if turned else 0, homing_offset=kept[m].homing,
                                   range_min=kept[m].low, range_max=kept[m].high)
        for n, m in enumerate(_MOTORS, 1)
    } if kept else {})


def _calibration(bus: Any, motors: Optional[List[str]] = None) -> Dict[str, _Kept]:
    homing, low, high = (_read(bus, r, motors) for r in ("Homing_Offset", "Min_Position_Limit", "Max_Position_Limit"))
    return {m: _Kept(homing[m], low[m], high[m]) for m in homing}


def _marks(kept: Dict[str, _Kept]) -> Tuple[int, ...]:
    return tuple(number for m in _MOTORS if m in kept for number in kept[m])


def _read(bus: Any, register: str, motors: Optional[List[str]] = None, tries: int = _TRIES,
          normalize: bool = False) -> Dict[str, Any]:
    """One register of each motor, by one packet to all: what a motor with an alarm on answers to that is read as any
    other's, where LeRobot raises on its answer to a read of it alone."""
    return _again(bus, tries, bus.sync_read, register, motors, normalize=normalize)


def _again(bus: Any, tries: int, call: Callable[..., T], *args: Any, **said: Any) -> T:
    """What `call` returns, asked for again where the bus garbled it, and the line quiet after it: an answer that comes
    late is not taken for the next one's, nor a packet broken off for one still under way."""
    while True:
        tries -= 1
        try:
            return call(*args, **said)
        except ConnectionError:
            if port := getattr(bus, "port_handler", None):
                time.sleep(_LATE_S)
                port.is_using = False
                port.ser.reset_input_buffer()
            if not tries:
                raise


def _alone(bus: Any) -> None:
    """No other program opens the port while it is open here: LeRobot's own, started beside this one, would let go of
    the arm. From 0.7 its driver sees to that."""
    line = getattr(getattr(bus, "port_handler", None), "ser", None)
    if termios and (fd := getattr(line, "fd", None)) is not None:
        fcntl.ioctl(fd, termios.TIOCEXCL)


def _shut(bus: Any) -> None:
    with contextlib.suppress(*_BROKEN):
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def _named(motor: str) -> str:
    return f"{motor} (motor {_MOTORS.index(motor) + 1})"


def _refused(e: BaseException) -> str:
    """The state of a port that would not open."""
    while e.__cause__ is not None:
        e = e.__cause__
    number, said = getattr(e, "errno", None), str(e).lower()
    if number in (errno.EACCES, errno.EPERM) or "denied" in said:
        return BUSY if sys.platform == "win32" else NO_PERMISSION
    return BUSY if number == errno.EBUSY or "busy" in said else NOT_AN_ARM
