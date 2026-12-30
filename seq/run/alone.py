"""
The arm left to work with nobody there: what it did, told from its joints alone, and what comes next.

In one sentence: each step's joints and the goal its motors were given → Watch says when a gripper shut on nothing, held
something, let it go, and when the arm stands → Shift counts them, has the arm go back to its start for the next one or from
where it is stuck, and says when it is over and why → the screen has a line for each, and its owner's mail the sum.

WHY from its joints: they say the same with any camera, in any light. What they cannot tell is whether what it let go of is
where it belongs, and an empty table from one thing that it cannot pick up: so that is said as "about 14". Where the table is
seen (tray.py), what is gone from it is what it did.
WHY it does not judge a gripper as it shuts: propped on a thing's edge it stands as far open as around the thing. Once the
arm has lifted, only what it truly holds still keeps it open.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Sequence, Tuple

import numpy as np


EMPTY, HOLDS, LET_GO, LOST, STILL = "empty", "holds", "let go", "lost", "still"



DID, AGAIN, HOLDING, IDLE = "did one", "again", "holding", "idle"
NEXT, OTHER = "next", "other"
RESTS = "rests"
_WORDS = DID, AGAIN, HOLDING, IDLE, NEXT, OTHER, RESTS


NOTHING_LEFT, STUCK, INTERNET, TIME, HOT, ROBOT, CREDIT, ASLEEP = (
    "nothing_left", "stuck", "internet", "time", "hot", "robot", "credit", "asleep")
BROKE = "broke"






EMPTY_MOST = 15
EMPTY_ONE = 6
EMPTY_BACK = 4
STANDS_S, STANDS = 10.0, 5.0
HOME = 15.0
IDLE_S = 180.0

AGAIN_MOST = 3
JOB_S = 120.0
AFTER_S = 2.0
LONGEST_S = 4 * 3600.0
COOLER = 10



HELD = 0.9



_WIDE, _FALLS = 0.4, 0.34

_OPENS, _OPENS_S = 0.23, 0.33
_WIDER = 0.05

_LIFTS_S = 2.0
_CARRIES = 25.0
_PLACES_M = 0.04





_BESIDE_M = 0.02



_AGAIN = 0.5
_HOLDS = 0.37
_LOSES_S = 1.0
_SEEN_S = 0.3
_PAUSE_S = 1.0
_LONG_S = 10.0


class Watch:
    """One gripper or more of an arm that works, told of every step. It knows no clock, no camera and no motor: what was
    recorded of an arm plays through it again."""

    def __init__(self, names: Sequence[str], low: np.ndarray, high: np.ndarray, held: float = HELD,
                 points: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 places: Optional[Sequence[np.ndarray]] = None) -> None:
        """`names`: the arm's joints; `low`, `high`: from where to where each was told to go in its recordings; `points`: where the
        arm is with its joints so (robot.Arm.points), where that is known; `places`: and how people let go, for each of its
        grippers (recorded_places.of)."""
        self.body = np.array(["gripper" not in name for name in names])
        grips = [at for at, name in enumerate(names) if "gripper" in name]

        def tip(which: int) -> Optional[Callable[[np.ndarray], np.ndarray]]:
            return None if points is None else lambda joints: points(joints)[which, -1, :2]

        self._grips = [_Grip(at, float(low[at]), float(high[at]), held, self.body, tip(which),
                             None if places is None or not len(places[which]) else places[which])
                       for which, at in enumerate(grips)]


        self.missed: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        self._empties = 0
        self._stood: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        self._last: Optional[float] = None

    def places_seen(self) -> List[Optional[np.ndarray]]:
        """For each gripper that let go just now: where, above the table, how far open it was till then, and where it had picked that
        up; None for one that did not."""
        return [grip.let_go for grip in self._grips]

    @property
    def again(self) -> bool:
        """Whether what a gripper is known to have in its hand from this step on is what it let go of last, said to be done."""
        return any(grip.again for grip in self._grips)

    @property
    def holding(self) -> bool:
        return any(grip.holds for grip in self._grips)

    @property
    def unsure(self) -> bool:
        """Whether a gripper just shut on what may be something."""
        return any(grip.unsure for grip in self._grips)

    def begins(self) -> None:
        """Somebody was there, and set it to work again: what they took out of its hand it did not put away."""
        self._empties = 0
        for grip in self._grips:
            grip.anew = True

    def next(self) -> None:
        """What it picks up from here on is not what it missed last."""
        self._empties = 0

    def told(self) -> None:
        """Somebody gave their word on what it let go of last: what it picks up next says nothing of that any more."""
        for grip in self._grips:
            grip.put = None

    def step(self, now: float, joints: np.ndarray, goal: np.ndarray, holds: Optional[bool] = None) -> Optional[str]:
        """What this step shows, None for nothing new. `holds`: whether a gripper that knows it says that it has something."""
        if self._last is None or now - self._last > _LONG_S:
            self._empties = 0
        if self._last is None or now - self._last > _PAUSE_S:
            self._stood = None
            for grip in self._grips:
                grip.pause()
        self._last = now
        said = [grip.step(now, joints, goal, holds) for grip in self._grips]
        for grip, seen in zip(self._grips, said):
            if seen == EMPTY:
                self.missed.append((grip.took, None))
                self._empties += 1
            elif seen in (HOLDS, LET_GO, LOST) and self._empties:
                self.missed[-self._empties:] = [(self.missed[-1][0], grip.took)]
                self._empties = 0
        said = [seen for seen in said if seen is not None]
        if said:
            self._stood = None
            return next((each for each in (LET_GO, LOST, EMPTY, HOLDS) if each in said), None)
        body = joints[self.body]
        since, least, most = self._stood or (now, body, body)
        least, most = np.minimum(least, body), np.maximum(most, body)
        if (most - least).max(initial=0.0) > STANDS:
            since, least, most = now, body, body
        self._stood = since, least, most
        if now - since >= STANDS_S:
            self._stood = None
            return STILL
        return None


class _Grip:
    """One gripper: open, shut on what is not known yet, around something, or shut on nothing."""

    def __init__(self, at: int, low: float, high: float, held: float, body: np.ndarray,
                 tip: Optional[Callable[[np.ndarray], np.ndarray]], places: Optional[np.ndarray]) -> None:
        self._at, self._low, self._way, self._some, self._body = at, low, max(high - low, 1e-6), held, body
        self._tip, self.took = tip, np.zeros(0)
        self._places, self._near, self._wide, self._short = None if places is None else places[:, :2], np.inf, 0.0, 0.0
        if places is not None:

            ways = np.linalg.norm(places[:, None, 3:] - places[None, :, :2], axis=2)
            self._short = min(_AGAIN * float(np.median(ways.diagonal())), float(np.percentile(ways, 1)))
            apart = np.linalg.norm(places[:, None, :2] - places[None, :, :2], axis=2) + 9.0 * np.eye(len(places))
            self._near = max(_BESIDE_M, 2 * float(np.percentile(apart.min(axis=1), 95)))


            self._wide = _HOLDS * float(np.percentile(places[:, 2], 10))
        self.let_go: Optional[np.ndarray] = None
        self.again = False
        self._same = False
        self.put: Optional[np.ndarray] = None
        self._gaps: Deque[Tuple[float, float]] = deque()
        self._held_so: List[Tuple[float, float]] = []
        self._shut = False
        self._known = True
        self._peak = self._least = low
        self._since = 0.0
        self._where = np.zeros(0)
        self._up: Optional[float] = None
        self._free = np.zeros(0)
        self._gone: Optional[float] = None
        self.holds = False
        self.anew = False

    @property
    def unsure(self) -> bool:
        """Not measured since a pause, it may; and told to open for less than _OPENS_S, it did not."""
        return self._shut and not self._known and (not self._gaps or self._has(None))

    def _has(self, holds: Optional[bool]) -> bool:
        """Whether something is between its fingers, by its own word where it knows it, else by how far shut they are."""
        return holds if holds is not None else self._gap() > self._some

    def _gap(self) -> float:
        """How much further open it is than it was told to be."""
        return float(np.median([gap for _, gap in self._gaps])) if self._gaps else 0.0

    def _held(self) -> float:
        """How far open it was as it held what it lets go of. WHY not against what it was told: people squeeze more or less, and a
        policy tells it to open little by little while the thing keeps it where it is."""
        steady = [at for when, at in self._held_so if when >= self._since + _LIFTS_S / 2] or [at for _, at in self._held_so]
        return float(np.median(steady)) if steady else self._low

    def _opened(self, at: float) -> bool:
        """Whether it is open, by its own reading: wider than what it held, or as wide as it goes."""
        return at > min(self._held() + _WIDER * self._way, self._low + (1 - _WIDER) * self._way)

    def pause(self) -> None:
        self._gaps.clear()
        self._up = self._gone = None

    def _as_theirs(self, holds: Optional[bool]) -> bool:
        """Whether it has something between its fingers as people had theirs: by its own word, or by how far open it is."""
        return holds is not None or self._held() - self._low > self._wide

    def _knows(self, holds: Optional[bool]) -> None:
        """It is known to have something in its hand: whether that is the last it let go of. What is thinner than all that people
        carried is not, and says nothing of that one: a bowl has an edge too, right where it lies."""
        self.again = self._same = False
        if self._as_theirs(holds):
            put, self.put = self.put, None
            self.again = self._same = bool(
                put is not None and self._tip is not None and np.linalg.norm(self._tip(self.took) - put) < self._short)

    def _done(self, joints: np.ndarray, holds: Optional[bool]) -> bool:
        """Whether what it lets go of here is where it belongs: away from where it took it, and, where that is known, near to where
        people let go, and held as they held theirs, by its own word or by how far open it was."""
        if self._tip is None:
            return True
        here, took = self._tip(joints), self._tip(self.took)
        self.let_go = np.array([*here, self._held() - self._low, *took])
        done = bool((self._same or np.linalg.norm(here - took) >= _PLACES_M) and self._as_theirs(holds) and (
            self._places is None or np.linalg.norm(self._places - here, axis=1).min() <= self._near))
        self.put = here if done else self.put
        return done

    def step(self, now: float, joints: np.ndarray, goal: np.ndarray, holds: Optional[bool]) -> Optional[str]:
        told, way = float(goal[self._at]), self._way
        self.let_go, self.again, anew, self.anew = None, False, self.anew, False
        if anew and self._shut and (self._opened(float(joints[self._at])) if holds is None else not holds):
            self._shut, self._known, self._peak, self.holds, self._gone = False, True, told, False, None
        if not self._shut:
            self._peak = max(self._peak, told)
            if self._peak - self._low >= _WIDE * way and self._peak - told >= _FALLS * way:
                self._shut, self._known, self._least, self._since, self._up = True, False, told, now, None
                self._where, self.took, self._held_so = joints[self._body], joints, []
                self._gaps.clear()
            return None
        if told < self._least - 0.03 * way:
            self._least, self._since, self._where = told, now, joints[self._body]
        if told <= self._least + _OPENS * way:
            self._up = None
            self._gaps.append((now, float(joints[self._at]) - told))
            self._held_so.append((now, float(joints[self._at])))
            while self._gaps[0][0] < now - _SEEN_S:
                self._gaps.popleft()
        elif self._up is None:
            self._up, self._free = now, np.zeros(0)
        if self._up is not None and not len(self._free) and (self._opened(float(joints[self._at])) if holds is None else not holds):
            self._free = joints
        has = self._has(holds)
        if self._up is not None and now - self._up >= _OPENS_S and (holds is not None or self._opened(float(joints[self._at]))):
            carried = not self._known and has and now - self._since >= _LIFTS_S / 2 and bool(
                np.abs(joints[self._body] - self._where).max(initial=0.0) > _CARRIES)
            if carried:
                self._knows(holds)
            said = (LET_GO if self._done(self._free if len(self._free) else joints, holds) else LOST) if self.holds or carried else (
                None if self._known else EMPTY)
            self._shut, self._known, self._peak, self.holds, self._gone = False, True, told, False, None
            return said
        if self._up is None and not self._known and now - self._since >= _LIFTS_S:
            self._known, self.holds = True, has
            if has:
                self._knows(holds)
            return HOLDS if has else EMPTY
        self._gone = (self._gone or now) if self._up is None and self.holds and not has else None
        if self._gone is not None and now - self._gone >= _LOSES_S:
            self.holds, self._gone = False, None
            return LOST
        return None


@dataclass
class Shift:
    """One time that it is left alone: from the key that has it work by itself to whatever ends it."""

    watch: Watch
    began: float
    home: Optional[np.ndarray] = None
    seen: bool = False
    fed: bool = False


    picks: bool = True
    left: Optional[int] = None
    done: int = 0
    empty: int = 0
    drops: int = 0
    row: int = 0
    tried: int = 0
    over: Optional[str] = None
    _again: int = 0
    _one: int = 0
    _puts: int = 0
    _let_go: Optional[float] = None
    _since: Optional[float] = None
    _last: Optional[float] = None
    _busy: Optional[float] = None
    _at: Optional[np.ndarray] = None

    @property
    def still(self) -> bool:
        """Whether it made no step since it was set to work, or went back."""
        return self._last is None

    def begins(self) -> None:
        """Somebody set it to work: what was counted in a row begins anew, for they may have set the table."""
        self.over, self.left, self.row, self._again, self._one, self._puts = None, None, 0, 0, 0, 0
        self._let_go = self._since = self._last = self._busy = None
        self.watch.begins()

    def came(self) -> None:
        """Somebody pressed the key that has it move, however long that took them: as often as they do, it tries again."""
        self._busy, self.row, self._again = None, 0, 0
        self.watch.begins()

    def told(self, did: bool) -> None:
        """Somebody saw its last try, and says whether it `did` it: so it counts, whatever its joints had of it. Not where the table is
        seen: what is gone from there is what it did."""
        if self.seen:
            return
        missed = self._let_go is not None and not did
        self.done, self.drops, self._let_go = self.done + (did and not self.tried) - missed, self.drops + missed, None
        if self.tried:
            self.watch.told()

    def step(self, now: float, joints: np.ndarray, goal: np.ndarray, holds: Optional[bool] = None) -> Optional[str]:
        """Told each step of work(). A word ends it there (loop.Drive.watch): what is next is after()'s to say."""
        seen = self.watch.step(now, joints, goal, holds)
        paused, self._last = now - (now if self._last is None else self._last), now
        gone = paused * (paused > _PAUSE_S)
        if not self.picks:
            return self._stands(now, gone, joints[self.watch.body])
        self._since = now if self._since is None else self._since + gone
        self._busy = now if self._busy is None or seen in (EMPTY, HOLDS, LET_GO, LOST) else self._busy + gone
        self.row *= paused <= _LONG_S
        if self.watch.again and not self.seen:
            self.done, self.drops, self.tried = self.done - 1, self.drops + 1, max(0, self.tried - 1)
        if self._let_go is not None and seen in (HOLDS, LET_GO):
            self._let_go, self._since = None, now
        if self._let_go is not None:
            return DID if now - self._let_go >= AFTER_S and not self.watch.unsure else None
        if seen == LET_GO:
            self._since = self._let_go = now
            self.done, self._puts = self.done + (not self.seen), self._puts + 1
            self.row, self._again, self.tried = 0, 0, self.tried + 1
        elif seen in (EMPTY, LOST):
            self.empty, self.drops = self.empty + (seen == EMPTY), self.drops + (seen == LOST)
            self.row, self._one, self._since = self.row + 1, self._one + 1, now
            if self.row >= EMPTY_MOST and not self.seen:
                return IDLE
            if self._one >= (EMPTY_ONE if self.seen else EMPTY_BACK if self.fed else np.inf):
                return NEXT
        elif seen == HOLDS:
            self._since = now
        elif seen == STILL and self.watch.holding:
            return HOLDING
        elif seen == STILL or now - self._since > JOB_S:
            return IDLE if now - self._busy > IDLE_S else RESTS if self._at_home(joints) else AGAIN
        return None

    def _stands(self, now: float, gone: float, body: np.ndarray) -> Optional[str]:
        """Of an arm that carries nothing: whether it stood for so long that it is done, or stuck."""
        if self._busy is None or self._at is None or np.abs(body - self._at).max(initial=0.0) > STANDS:
            self._busy, self._at = now, body
        else:
            self._busy += gone
        return IDLE if now - self._busy > IDLE_S else AGAIN if now - self.began >= LONGEST_S else None

    def _at_home(self, joints: np.ndarray) -> bool:
        body = self.watch.body
        return self.home is not None and bool(np.abs(joints - self.home)[body].max() < HOME)

    def counts(self, left: Optional[int]) -> Optional[int]:
        """The arm is back at its start, and `left` of them are on the table, None where that is not known: how many it did since
        it was counted last, None where it was not. One done is let go of where it belongs, and gone from the table.
"""
        was, self.left = self.left, left if left is not None else self.left
        if was is None or left is None:
            return None
        did, self._puts = max(0, min(was - left, self._puts)), 0
        self.done += did
        return did

    def keeps(self, what: str) -> bool:
        """Whether an arm that `what` stopped has something in its hand, or may have, and has only to try again: from there, for with
        that it is moved nowhere else.
"""
        return what not in _WORDS and (self.watch.holding or self.watch.unsure)

    def after(self, what: str, now: float, cause: Optional[str] = None) -> Optional[str]:
        """Why it is over, once work() ended by `what`; None: it goes back to its start, or on from there (keeps()), and works on.
        `cause`: why, where what stopped it is nothing that trying again would mend."""
        self._let_go, self._since, self._last, self._one = None, None, None, 0
        if what == NEXT:
            self.watch.next()
        holds = self.watch.holding
        if what == HOLDING or holds and (what in _WORDS or cause not in (None, HOT, ROBOT, ASLEEP, BROKE)):
            self.over = HOLDING
        elif cause is not None:
            self.over = cause
        elif what == IDLE:
            self.over = NOTHING_LEFT if self.picks else STUCK
        elif what not in (DID, NEXT, RESTS):
            self._again += 1
            self.over = None if self._again < AGAIN_MOST else HOLDING if holds else STUCK
        if self.over is None and now - self.began >= LONGEST_S:
            self.over = HOLDING if holds else TIME
        return self.over
