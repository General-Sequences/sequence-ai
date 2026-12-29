"""
connect(move=, limits=): one gate before a robot's motors. Each step its loop hands policy.move(step) is checked, then
written once by the function given to connect(move=) - on the thread that called move(), the step as it was handed - or
refused: nothing written, StepRefused raised, and every move() after it refused until policy.reset(at). Nothing here
keeps a time, plays a step on its own or changes a value: when to move and what a step is stay the loop's.

    with sequence_ai.connect(url_user, move=arm_user.move_to, limits=limits_user) as policy_user:
        policy_user.reset(read_joints_user())      # where the arm reads now: the first step is measured from here
        policy_user.move(rows_user[row_user])      # checked, then arm_user.move_to(rows_user[row_user]) - or refused

A step is checked for every number finite, always; with limits=, for one number at each cell limits= declares (a key
that holds no number, "thinking": true, goes as it is), each within its low and high, and each within its max_step of
the step written before it - or of reset(at), after a reset. A mixin `Policy` inherits (sequence_ai/act/policy.py).
"""
from __future__ import annotations

import inspect
import logging
import math
import numbers
import threading
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterator, List, NoReturn, Optional, Tuple

from ..errors import InvalidRequest, StepRefused

_log = logging.getLogger("sequence_ai.move")


_UNTIL = ("Nothing is written until policy.reset(<where the arm reads now>): a motor holding position stays at the "
          "last target written to it; one driven by velocity keeps going, so stop it yourself.")

_FAR = "The arm is too far from this step: take it slowly to where the episode starts first, then reset and run again. "
_KEYS = ("unit", "low", "high", "max_step")
_DEGREE = math.pi / 180

Path = Tuple[Any, ...]
Problem = Tuple[str, str, str, Dict[str, Any]]


def gate_of(move: Any, limits: Any) -> Optional["Gate"]:
    """connect()'s move= and limits=, read before anything is asked: the gate move() writes through, or None for
    neither. InvalidRequest for a move= that is no function, limits= without move=, or limits= written wrong."""
    if move is None:
        if limits is not None:
            raise InvalidRequest("limits= declares what move() checks each step against before it writes it with the "
                                 "function given to connect(move=): give move= too")
        return None
    if not callable(move):
        raise InvalidRequest(f"move= is the function move() writes each step to the motors with - one that takes a "
                             f"step - not {type(move).__name__}")
    if inspect.iscoroutinefunction(move) or inspect.iscoroutinefunction(type(move).__call__):
        raise InvalidRequest("move= is called and has written the step when it returns, and an async def function "
                             "returns before it runs: give a plain function that writes the step")
    return Gate(move, None if limits is None else Limits(limits))


def _leaves(value: Any, path: Path = ()) -> Iterator[Tuple[Path, Any]]:
    """Each leaf of a step with where it is: a dict by its keys, a list or tuple by its indices, an array (numpy, torch)
    by its numbers."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, path + (key,))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _leaves(item, path + (index,))
    elif hasattr(value, "ndim") and callable(getattr(value, "tolist", None)):
        yield from _leaves(value.tolist(), path)
    else:
        yield path, value


def _plain(value: Any) -> Any:
    """A copy of a step in lists, dicts and Python's numbers: what stats() keeps of it, whatever the loop does next with
    its own arrays."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "ndim") and callable(getattr(value, "tolist", None)):
        return value.tolist()
    return value


def _number(value: Any) -> bool:
    """A number a motor could take: a real number - Python's or numpy's - and not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _numbers_in(step: Any) -> Dict[Path, Any]:
    """The numbers of a step by where each is, as a dataset holds them: True and False are 1 and 0, and a key that is
    neither text nor a whole number - an enum's member - is what it prints as."""
    return {tuple(int(key) if isinstance(key, numbers.Integral) else key if isinstance(key, str) else str(key)
                  for key in path): value
            for path, value in _leaves(step) if _number(value) or isinstance(value, bool)}


def _float(value: Any) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _name(path: Path) -> str:
    """A cell as the robot's code writes it: joints[3], gripper, step[2] where the step is a list."""
    if not path:
        return "the step"
    said = "" if isinstance(path[0], str) else "step"
    for key in path:
        said += (f".{key}" if said else key) if isinstance(key, str) else f"[{key}]"
    return said


def _rounding(*values: float) -> float:
    """How far float32 rounds at these numbers: a policy answers in float32 most often, and a value its own arithmetic
    put on a bound lands up to a rounding past it, which no motor tells apart."""
    return sum(math.ulp(abs(value)) for value in values) * 2 ** 29


def _n(value: float) -> str:
    return f"{value:.6g}"


def _d(value: float) -> str:
    """A difference, or a value in another unit: four digits say it."""
    return f"{value:.4g}"


def _numbers(count: int) -> str:
    return f"{count} number{'' if count == 1 else 's'}"


def _in_other_unit(value: float, low: float, high: float, unit: str, over: float) -> str:
    """The question a value in degrees where radians are declared - or the other way - is asked: only where it lands
    within its range in that unit, and is further past it than the range is wide, a step too far being no unit's."""
    if over <= high - low:
        return ""
    if unit == "rad" and low <= value * _DEGREE <= high:
        return f" - in degrees? {_n(value)} degrees is {_d(value * _DEGREE)} rad"
    if unit == "deg" and low <= value / _DEGREE <= high:
        return f" - in radians? {_n(value)} radians is {_d(value / _DEGREE)} deg"
    return ""


class Limits:
    """connect(limits=), read: each cell - a number of a step, by where it is in the step - with its low, high, unit
    and max_step. InvalidRequest for anything written wrong."""

    def __init__(self, limits: Any) -> None:
        if not isinstance(limits, Mapping):
            raise InvalidRequest('limits= is a dict - {"unit": "rad", "low": [...], "high": [...]}, with "max_step" '
                                 f"where a value may move only so far a step - not {type(limits).__name__}")
        for key in limits:
            if key not in _KEYS:
                raise InvalidRequest(f"limits= takes unit, low, high and max_step, not {key!r}")
        for key in _KEYS[:3]:
            if key not in limits:
                raise InvalidRequest(f"limits= has no {key}: unit, low and high are needed, and max_step where a "
                                     "value may move only so far a step")
        self.paths: Dict[Path, int] = {}
        self.names: List[str] = []
        self.low: List[float] = []
        for path, value in _leaves(limits["low"]):
            self.low.append(_bound("low", path, value))
            self.paths[path] = len(self.names)
            self.names.append(_name(path))
        if not self.names:
            raise InvalidRequest("limits= low declares no number: it holds one for each number of a step, shaped as a "
                                 "step is")
        self.high = [_bound("high", path, value) for path, value in self._shaped("high", limits["high"])]
        for name, low, high in zip(self.names, self.low, self.high):
            if low > high:
                raise InvalidRequest(f"limits= low is above high at {name} ({_n(low)} and {_n(high)})")
        self.unit: List[str] = self._each("unit", limits["unit"], _unit)
        self.max_step: Optional[List[float]] = (self._each("max_step", limits["max_step"], _max_step)
                                                if "max_step" in limits else None)

    def _shaped(self, key: str, value: Any) -> List[Tuple[Path, Any]]:
        """`value`'s leaves in cell order, where it holds one at each cell low declares and none elsewhere."""
        held = dict(_leaves(value))
        for path in held:
            if path not in self.paths:
                raise InvalidRequest(f"limits= {key} has {_name(path)}, which low does not declare")
        for path, at in self.paths.items():
            if path not in held:
                raise InvalidRequest(f"limits= {key} has no {self.names[at]}, which low declares")
        return [(path, held[path]) for path in self.paths]

    def _each(self, key: str, value: Any, read: Callable[[str, Any, Optional[str]], Any]) -> list:
        """`key`'s value for each cell: one for them all, or one at each cell, shaped as low is."""
        leaves = list(_leaves(value))
        if len(leaves) == 1 and leaves[0][0] == () and () not in self.paths:
            return [read(key, leaves[0][1], None)] * len(self.names)
        return [read(key, leaf, self.names[self.paths[path]]) for path, leaf in self._shaped(key, value)]

    def values(self, leaves: List[Tuple[Path, Any]], what: str) -> Tuple[List[float], Optional[Tuple[str, dict]]]:
        """`what`'s numbers in cell order - a step's, or reset's reading - or, where its shape is not the one declared,
        what is wrong with it in words, and its details."""
        values: List[Optional[float]] = [None] * len(self.names)
        given = sum(1 for _, value in leaves if _number(value))
        declared = len(self.names)
        for path, value in leaves:
            at = self.paths.get(path)
            if at is None:
                if _number(value):
                    return [], self._shape(f"{_name(path)} has no cell in limits=", _name(path), what, declared, given)
                continue
            if not _number(value):
                return [], (f"{_name(path)} is {value!r:.40}, where limits= declares a number",
                            {"cell": _name(path), "declared": declared, "given": given})
            values[at] = _float(value)
        for at, value in enumerate(values):
            if value is None:
                subject = "the step" if what == "this step" else what
                return [], self._shape(f"{subject} has no number at {self.names[at]}, a cell of limits=",
                                       self.names[at], what, declared, given)
        return values, None

    def _shape(self, said: str, cell: str, what: str, declared: int, given: int) -> Tuple[str, dict]:
        said += f": limits= declares {_numbers(declared)}, and {what} has {given}"
        if given == declared:
            said += f" in another shape - limits= begins at {self.names[0]}"
        elif given > declared and given % declared == 0:
            said += f" - {given // declared} steps of {declared}: move() takes one at a time"
        return said, {"cell": cell, "declared": declared, "given": given}


def _bound(key: str, path: Path, value: Any) -> float:
    if not _number(value) or math.isnan(_float(value)):
        raise InvalidRequest(f"limits= {key} has {value!r:.40} at {_name(path)}: it holds a number for each number of "
                             "a step")
    return _float(value)


def _unit(key: str, value: Any, name: Optional[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        where = "" if name is None else f" at {name}"
        raise InvalidRequest(f'limits= unit is a name - "rad", "deg", "m" - for every number of a step, or one for '
                             f"each number, shaped as a step; not {value!r:.40}{where}")
    return value


def _max_step(key: str, value: Any, name: Optional[str]) -> float:
    if not _number(value) or not _float(value) > 0:
        where = "" if name is None else f" at {name}"
        raise InvalidRequest(f"limits= max_step{where} is {value!r:.40}: how far a value may move from one step to the "
                             "next, more than 0 - one number for every number of a step, or one for each, shaped as a "
                             "step; leave it out for none")
    return _float(value)


def _by_no_one(intervention: Any) -> bool:
    """Whether move()'s `intervention` says that no person drove the step: False or 0, Python's or numpy's. What says
    neither yes nor no does not, and raises nothing: the motors get the step, and the recording says what is wrong."""
    import numpy as np

    return isinstance(intervention, (bool, np.bool_, int, np.integer)) and not intervention


def _raised(exc: BaseException) -> str:
    """What a write raised, in a line: its class, and its words where it has any."""
    try:
        words = str(exc)
    except Exception:
        words = ""
    return type(exc).__name__ + (f": {words[:200]}" if words else "")


class Gate:
    """The one gate a robot's steps go through (the module's docstring): shared by the handles one connect() made, as
    they drive one robot's motors."""

    def __init__(self, write: Callable[[Any], Any], limits: Optional[Limits]) -> None:
        self._write, self._limits = write, limits


        self._lock = threading.Lock()

        self._writing: Optional[int] = None

        self.thread: Optional[threading.Thread] = None


        self._before: Optional[List[float]] = None
        self._from_reset = False

        self._stopped: Optional[Tuple[str, str]] = None

        self._record = threading.Lock()
        self._moved = self._refused = self._failed = 0
        self._last_moved: Any = None
        self._last_refused: Optional[Dict[str, Any]] = None

    def move(self, step: Any, moved: Optional[Callable[[Any], None]] = None) -> Any:
        """`step` checked, then written; `moved` called with a copy of it once it is, before another is."""
        self._not_from_the_write("move()")
        with self._lock:
            if self._stopped is not None:
                reason, why = self._stopped
                words = (f"the write of an earlier step raised {why} - where the motors went is not known -"
                         if reason == "write" else f"an earlier step was refused - {why} -")
                self._refuse(step, "stopped", f"not moved: nothing is written since {words} until "
                             "policy.reset(<where the arm reads now>).", {"reason": "stopped", "by": reason})
            values, problem = self._check(step)
            if problem is not None:
                reason, why, message, details = problem
                self._stopped = (reason, why)
                self._refuse(step, reason, message, details)
            plain = _plain(step)

            if values is not None:
                self._before, self._from_reset = values, False
            self._writing = threading.get_ident()
            try:
                returned = self._write(step)
            except BaseException as exc:
                self._stopped = ("write", _raised(exc))
                with self._record:
                    self._failed += 1
                _log.warning("the write of %s raised %s: nothing is written until policy.reset(<where the arm reads "
                             "now>)", plain, _raised(exc))
                raise
            finally:
                self._writing = None
            with self._record:
                self._moved += 1
                self._last_moved = plain
            if moved is not None:
                moved(plain)
            _log.debug("moved %s", plain)
            return returned

    def reset(self, at: Any = None) -> None:
        self._not_from_the_write("reset()")
        values = self._reading(at)
        with self._lock:
            self._stopped = None
            self._before, self._from_reset = values, values is not None
        _log.info("reset at %s: steps are written again", _plain(at))

    def stats(self) -> Dict[str, Any]:
        with self._record:
            return {"moved": self._moved, "refused": self._refused, "failed": self._failed,
                    "stopped": None if self._stopped is None else self._stopped[0],
                    "last_moved": self._last_moved, "last_refused": self._last_refused}

    def _not_from_the_write(self, call: str) -> None:
        if self._writing == threading.get_ident():
            raise InvalidRequest(f"{call} was called from inside the function given to connect(move=): that function "
                                 "writes the step move() checked, and move() and reset() are the loop's to call")

    def _refuse(self, step: Any, reason: str, message: str, details: Dict[str, Any]) -> NoReturn:
        plain = _plain(step)
        with self._record:
            self._refused += 1
            self._last_refused = {"step": plain, "reason": reason, "message": message}


        _log.log(logging.DEBUG if reason == "stopped" else logging.WARNING, "refused %s: %s", plain, message)
        raise StepRefused(message, details=details)

    def _check(self, step: Any) -> Tuple[Optional[List[float]], Optional[Problem]]:
        """The step's numbers in cell order, and why it is not to be written - or None where it is."""
        leaves = list(_leaves(step))
        for path, value in leaves:
            if _number(value) and not math.isfinite(_float(value)):
                why = f"{_name(path)} is {_n(_float(value))}"
                return None, ("nan", why, f"not moved: {why}. {_UNTIL}",
                              {"reason": "nan", "cell": _name(path), "value": _float(value)})
        limits = self._limits
        if limits is None:
            return None, None
        values, shape = limits.values(leaves, "this step")
        if shape is not None:
            why, details = shape
            return None, ("shape", why, f"not moved: {why}. {_UNTIL}", {"reason": "shape", **details})
        for at, value in enumerate(values):
            low, high, unit = limits.low[at], limits.high[at], limits.unit[at]
            bound = high if value > high else low
            over = value - high if value > high else low - value
            if over <= _rounding(bound):
                continue
            side = f"over its high {_n(high)}" if value > high else f"under its low {_n(low)}"
            why = (f"{limits.names[at]} is {_n(value)}, {_d(over)} {side} {unit}"
                   + _in_other_unit(value, low, high, unit, over))
            return values, ("range", why, f"not moved: {why}. {_UNTIL}",
                            {"reason": "range", "cell": limits.names[at], "value": value, "low": low, "high": high,
                             "over": over, "unit": unit})
        if limits.max_step is None:
            return values, None
        if self._before is None:
            why = ("limits= declares max_step, and nothing says yet where the arm is to measure this step from: call "
                   "policy.reset(<where the arm reads now>) before the first move()")
            return values, ("max_step", why, f"not moved: {why}.", {"reason": "max_step", "before": None})
        for at, value in enumerate(values):
            before, most = self._before[at], limits.max_step[at]
            move = abs(value - before)
            if move - most <= _rounding(value, before, most):
                continue
            since = "where policy.reset() said the arm is" if self._from_reset else "the step written before it"
            why = (f"{limits.names[at]} would move {_d(move)} {limits.unit[at]} from {since} ({_n(before)} to "
                   f"{_n(value)}), {_d(move - most)} over its max_step {_n(most)}")
            return values, ("max_step", why, f"not moved: {why}. {_FAR if self._from_reset else ''}{_UNTIL}",
                            {"reason": "max_step", "cell": limits.names[at], "value": value, "before": before,
                             "max_step": most, "over": move - most, "unit": limits.unit[at]})
        return values, None

    def _reading(self, at: Any) -> Optional[List[float]]:
        """reset(at)'s reading, in cell order - None with no limits=, or none given where max_step is not declared.
        InvalidRequest for one the next step could not be measured from."""
        limits = self._limits
        if at is None:
            if limits is not None and limits.max_step is not None:
                raise InvalidRequest("reset(at): limits= declares max_step, and the next step is measured from where "
                                     "the arm reads now - give it, shaped as a step: policy.reset(<the arm's reading>)")
            return None
        leaves = list(_leaves(at))
        for path, value in leaves:
            if _number(value) and not math.isfinite(_float(value)):
                raise InvalidRequest(f"reset(at): {_name(path)} is {_n(_float(value))}, which no step can be measured "
                                     "from")
        if limits is None:
            return None
        values, shape = limits.values(leaves, "at")
        if shape is not None:
            raise InvalidRequest(f"reset(at): {shape[0]} - at is where the arm reads now, shaped as a step")
        return values


class _Moving:
    """connect(move=, limits=) for `Policy`: move(step) and reset(at), through the gate connect() made (sequence_ai's
    _ready hands it over, the same to each handle of one connect()) - and connect(record=)'s recording with it."""

    _gate: Optional[Gate] = None
    _recording: Any = None

    def _move_through(self, gate: Gate, recording: Any = None) -> None:
        self._gate, self._recording = gate, recording
        if recording is not None:
            recording.ask(self)

    def move(self, step: Any, *, intervention: bool = False) -> Any:
        """
        One step to the motors: checked, then written by the function given to connect(move=) - once, on this thread,
        the step as it is - and what that function returned handed back.

            policy_user.move(rows_user[row_user])      # a row your loop chose, at the time your loop chose

        Every number of it is checked to be finite. With connect(limits=), it holds one number at each cell limits=
        declares (a key that holds no number goes as it is), each within its low and high, and within its max_step of
        the step written before it - or of reset(at), after a reset.

        A step that fails is not written: StepRefused says which cell is off and by how much, and every move() after it
        raises StepRefused, writing nothing, until reset(at). What the function raises is raised as it is, never tried
        again, and stops move() the same way, as where the motors went is not known. Two threads that move at once are
        written one after the other. Nothing here writes a step on its own, keeps a time or changes a value.

        With connect(record=), the robot is read before the step is checked, on this thread, and a step that was written
        is a frame of the recording; `intervention=True` says a person drove it. An episode begins with its first act()
        or observe(), or with the first step a person drove: one moved before that, to bring the arm home, is written,
        and not recorded. A robot that cannot be read - its camera is unplugged, or stuck in an act on another thread -
        is moved all the same, and its episode is not kept. Without record=, `intervention` changes nothing of a step.
        """
        gate, recording = self._gated(), self._recording
        self._cost.motion.stepped()
        if _by_no_one(intervention):
            gate.thread = threading.current_thread()
        if recording is None:
            return gate.move(step)
        if not recording.begun:
            self._begin_recording()
        seen = recording.read(intervention)
        return gate.move(step, lambda written: recording.moved(seen, written))

    def reset(self, at: Any = None) -> None:
        """
        Let move() write again after a step it refused or a write that raised, and measure the next step from `at`:
        where the arm reads now, shaped as a step.

            policy_user.reset(read_joints_user())

        Where limits= declares max_step, call it once before the first move(), and again once someone has looked at
        the arm after a refusal, or after anything moved the motors without move(). Without max_step, `at` may be left
        out.
        """
        self._gated().reset(at)

    def _gated(self) -> Gate:
        self._assert_open()
        gate = self._gate
        if gate is None:
            raise InvalidRequest("move() and reset() write through the function given to connect(move=), and this "
                                 "connection was given none: connect(..., move=your_write_function)")
        return gate
