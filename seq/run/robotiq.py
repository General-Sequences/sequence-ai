"""
A Robotiq gripper at the end of a Universal Robots arm, over the port that Robotiq's own URCap opens on the robot.

In one sentence: a line a question, "GET POS", and its answer, "POS 3" → asked all the time by a thread of its own, so
that whoever moves the arm never waits for the gripper → a goal is sent once, when it is another than the last.

It speaks in percent of how far it is open, 100 for open and 0 for closed; the gripper's own numbers go from 0, open, to
255. WHY its force is left as it is: how hard it may press what it holds is set beside the robot, for what it holds.
Only while hands are beside it, to show it a job, it is another (softly), and then what it was.

https://sdurobotics.gitlab.io/ur_rtde/_static/robotiq_gripper.py has the words, "tested with HAND-E"
"""
from __future__ import annotations

import socket
import threading
import time
from typing import Dict, List, Optional

from seq.run.needs import Needs
from seq.run.robot import Halt, Lost, Trouble

PORT = 63352
_CONNECT_S, _ANSWER_S = 3.0, 1.0
_SILENT_S = 1.0
_BETWEEN_S, _AGAIN_S = 0.01, 0.2
_OPENS_S = 3.0
_NEAR = 2
_OPEN = 85.0
GRIPPER = "gripper"

_SHORT, _THERE, _MOVED = 0.05, 0.02, 0.2





_SLOWLY, _LIGHTLY = 59, 36
_ACTIVE = "3"
_MOVES, _FULL = "0", ("1", "2")

_ACTIVATE = ("On the robot's tablet, set to Local (or Manual): Installation, URCaps, Gripper, Activate. It opens and closes "
             "once, all the way, and drops what it holds. Then set the tablet to Remote Control again.")
_OFF = Trouble(GRIPPER, ("The gripper was off, and has to be activated again.", "  " + _ACTIVATE))
_GONE = Trouble(GRIPPER, ("The gripper does not answer any more. Check its cable at the end of the arm.",))


class Robotiq:
    """Halt where none answers, and where it was not activated: activated, it opens and closes all the way once, and
    whoever stands beside it presses that. One that loses its power, as every emergency stop has it, or its connection,
    is asked until it is back, and is then wherever it is: what it was told before is not told again."""

    def __init__(self, address: str, port: int = PORT) -> None:
        self._there = address, port
        self._line: Optional[socket.socket] = None
        self._speaks = threading.Lock()
        self._speed, self._force = 255, None
        try:
            active, at = self._ask("STA"), self._ask("POS")
        except OSError as e:
            raise Halt(f"No Robotiq gripper answers at {address}. On the robot's tablet: Installation, URCaps, Gripper. "
                       "It is listed there once it is connected.") from e
        if active != _ACTIVE:
            self._hang_up()
            raise Halt("The gripper is not activated yet. " + _ACTIVATE)
        self._at, self._heard, self._reads, self._object = _percent(at), time.monotonic(), 0, _MOVES
        self._why: Optional[Trouble] = None
        self._goal: Optional[int] = None
        self._again = False
        self._closed = threading.Event()
        threading.Thread(target=self._talk, name="ur-gripper", daemon=True).start()

    def read(self) -> float:
        """How far it is open, in percent. Lost where it does not answer any more, or was off."""
        if why := self.trouble():
            raise Lost(why.said())
        return self._at

    def goal(self) -> float:
        """As it was told last; where it is, before it was told anything."""
        return self._at if self._goal is None else _percent(self._goal)

    def write(self, open_percent: float) -> None:
        goal = 255 * (1 - min(max(open_percent, 0.0), 100.0) / 100)

        if self._goal is None and abs(goal - 255 * (1 - self._at / 100)) <= _NEAR:
            return
        self._goal = round(goal)

    def now(self) -> Optional[bool]:
        """Whether something is between its fingers, by its last word alone; None while they move."""
        return None if self._object == _MOVES else self._object in _FULL

    def holds(self) -> bool:
        """Whether something is between its fingers, or around them, by its own word: three answers in a row, as one may
        be wrong, and from when it has got to where it was told to go. How far it is open does not tell: with nothing in
        its hand a 2F-85 stops a tenth short of shut. Lost as read() has it."""
        said: List[str] = []
        reads, ends = self._reads, time.monotonic() + _OPENS_S
        while (why := self.trouble()) is None:
            if self._reads != reads:
                reads, said = self._reads, [*said[-2:], self._object]
                if len(said) == 3 and (said[-1] != _MOVES or self._goal is None or time.monotonic() > ends):
                    return any(each in _FULL for each in said)
            time.sleep(_BETWEEN_S / 2)
        raise Lost(why.said())

    def trouble(self) -> Optional[Trouble]:
        """Why the arm is not to be moved with it, None where it may be."""
        return self._why or (_GONE if time.monotonic() - self._heard > _SILENT_S else None)

    def softly(self) -> int:
        """Slowly and lightly from its next goal on: hands are beside it. How hard it pressed until now, for as_it_was().
        Lost where it does not say so: then it is as it was."""
        try:
            was = int(self._ask("FOR"))
        except (OSError, ValueError):
            raise Lost(_GONE.said()) from None
        self._speed, self._force = _SLOWLY, _LIGHTLY
        return was

    def as_it_was(self, force: int) -> None:
        """As fast as its goals come again, and as hard as it was set. It lets go of nothing by that. Lost where that does
        not get through."""
        self._speed, self._force = 255, None
        try:
            self._tell({"FOR": force})
        except OSError:
            raise Lost(_GONE.said()) from None

    def opens(self) -> Optional[Trouble]:
        """Opened all the way, and waited for. None once it is, else what is wrong with it."""
        self._goal, self._again = 0, True
        ends, reads = time.monotonic() + _OPENS_S, self._reads
        while (why := self.trouble()) is None and time.monotonic() < ends:
            if self._at >= _OPEN and self._reads >= reads + 2:
                return None
            time.sleep(_BETWEEN_S)
        return why or Trouble(GRIPPER, (f"The gripper does not open: it was told to, and is {self._at:.0f}% open.",))

    def close(self) -> None:
        """The connection. It keeps hold of what it holds."""
        self._closed.set()

    def _talk(self) -> None:
        sent: Optional[int] = None
        while not self._closed.wait(_BETWEEN_S if self._why is None else _AGAIN_S):
            try:
                active, at, holds = self._ask("STA"), self._ask("POS"), self._ask("OBJ")
                if active != _ACTIVE:
                    self._why = _OFF
                    continue
                self._object, self._at, self._heard = holds, _percent(at), time.monotonic()
                self._reads += 1
                if self._why is not None:
                    self._goal = sent = None
                    self._again, self._why = False, None
                if (goal := self._goal) != sent or self._again:
                    self._again = False
                    how = {} if self._force is None else {"FOR": self._force}
                    self._tell({"POS": goal, "SPE": self._speed, **how, "GTO": 1})
                    sent = goal
            except (OSError, ValueError):
                self._why = _GONE
                self._hang_up()
        self._hang_up()

    def _ask(self, name: str) -> str:
        said = self._said(f"GET {name}")
        if not said.startswith(name + " "):
            raise OSError(f"{said!r} to GET {name}")
        return said.split()[1]

    def _tell(self, numbers: "Dict[str, Optional[int]]") -> None:
        said = self._said("SET " + " ".join(f"{name} {number}" for name, number in numbers.items()))
        if said != "ack":
            raise OSError(f"{said!r} to SET")

    def _said(self, line: str) -> str:
        with self._speaks:
            if self._line is None:
                self._line = socket.create_connection(self._there, _CONNECT_S)
                self._line.settimeout(_ANSWER_S)
            self._line.sendall(line.encode("ascii") + b"\n")
            said = self._line.recv(1024)
        if not said:
            raise OSError("it closed the connection")
        return said.decode("ascii", "replace").strip()

    def _hang_up(self) -> None:
        with self._speaks:
            if self._line is not None:
                self._line.close()
                self._line = None


def shut_is_more(needs: Needs, joint: str) -> Optional[bool]:
    """Whether `joint`, a gripper, is shut at the greater of the numbers that the recordings have it in; None where they
    do not show it, and somebody has to be asked how it stood as they began (needs.start).

    What it grips keeps it from shutting all the way, and so do its own fingers, one on the other; nothing keeps it from
    opening. So it is shut at the end where it was told to go further than it went. They do not show it where the numbers
    it was told are the ones it was at a step later, and where it hardly moved. Not seen here: an action that counts the
    other way than the state. Such a policy sends the gripper to its other end with its first answer."""
    state, action = needs.state, needs.action
    if (joint not in state.names or joint not in action.names or state.low is None or state.high is None
            or action.low is None or action.high is None):
        return None
    was, told = state.names.index(joint), action.names.index(joint)
    span = max(state.high[was], action.high[told]) - min(state.low[was], action.low[told])
    if not state.high[was] - state.low[was] > _MOVED * span:
        return None
    above, below = (action.high[told] - state.high[was]) / span, (state.low[was] - action.low[told]) / span
    if min(above, below) > _THERE or max(above, below) < _SHORT:
        return None
    return bool(above > below)


def _percent(position: "str | int") -> float:
    return 100 * (1 - int(position) / 255)
