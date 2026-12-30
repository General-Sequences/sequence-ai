"""
The way an arm goes to record more by itself, row for row, out of how people had it go.

In one sentence: recordings of one thing picked up and put down, by their joints alone (Taught.of) → where each of them closed on it →
where the policy missed it today, and places in between that nobody showed (choose) → one of the recordings bent to end at such a one:
forwards it is the next recording (job), backwards the thing is laid there first (lays) → rows of goals, none faster than people went.

WHY nothing is looked for: the arm lays the thing down by itself, so that it lies where the hand was.
WHY backwards: what the hand sweeps is what somebody has just led it through, that thing in its hand. Nothing stands there.
WHY bent only from _ZONE on: nearer to the thing the hand comes, shuts and lifts as people had it, all of it moved alike.
Lengths are in meters from the arm's base, turns in radians about the upright, rows in the arm's own joints and units.
"""
from __future__ import annotations

import math
from functools import cached_property, lru_cache
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from seq.run import alone, shift_so101, shift_ur
from seq.run.arms import points_of

_ZONE = 0.08
_CLOSE = 0.04
_SHARES = 1.0, 0.5, 0.0
_STANDS_S, _SLIDES = 0.4, 0.05
_SETTLED = 0.02
_RADIAN = 0.15
_OUT = 0.04
_OF = 100
_SHARE = 0.6
_NARROW = 0.05
_HOP = 0.10
_QUIET = 0.1


_BACK, _STEEP = (0.042, 0.055), 1.9


_ASKEW, _LESS, _ALIKE = 0.8, 0.3, 1.6
_LOW = 0.03
_PAST = 3.0
_ROOM = 0.04
_TURNS, _TURNS_MOST = math.radians(35), 5


class Spot(NamedTuple):
    """Where a hand holds what it picks up: its fingertip, and how far round it is turned."""

    x: float
    y: float
    turn: float
    begins: int = 0


class Missed(NamedTuple):
    """A time that its gripper shut on nothing: the arm's joints then."""

    shut: np.ndarray
    had: Optional[np.ndarray] = None


class Way(NamedTuple):
    """A way for the arm, a row each frame of its recordings, the gripper's among them: where its motors are told to go."""

    goals: np.ndarray
    reads: np.ndarray
    shuts: Optional[int]
    opens: Optional[int]

    asks: Optional[int] = None


class _Unlike(ValueError):
    """What a recording shows is something else than to pick one thing up and put it down."""


class _Far(Exception):
    """The arm does not get there the way people had it."""





class _So101:
    """What it puts in a bowl it does not get out of there again: it keeps hold of it, and `over` its place is where it would let go."""

    fetches, over = False, False
    begins = None
    lifts = 0.003
    clear = 0.006



    side, gives, _jaw = 1, 1.6, 0.02


    quarters = math.pi / 2, -math.pi / 2
    _STILL = -0.020
    _thick = 0.012


    _MOTOR = np.array([(up, to, by) for up in (0.061, 0.076, 0.091) for to in (-0.047, -0.025, -0.003, 0.018) for by in (-0.015, 0.0, 0.015)])
    _SHOULDER = np.array([0.0, -0.020, 0.024]), np.array([0.050, 0.020, 0.100])
    narrower = 3.0

    def __init__(self, arm: Any) -> None:
        names, self.ends = list(arm.names), (np.asarray(arm.low, float), np.asarray(arm.high, float))
        self.degrees = np.ones(len(names)) if getattr(arm, "degrees", None) is None else np.asarray(arm.degrees, float)
        if getattr(arm, "degrees", None) is None and (np.asarray(arm.low)[:4] == -100).all():
            self.degrees[:4] = shift_so101._TURNS / 100

    def keeps(self, went: np.ndarray, grip: int) -> None:
        """No joint goes further than it `went` as people had it, but for as much as its policy may too (loop.Bounds). WHY: what goes round with it,
        the cable of the camera on its hand, was seen to go so far and no further.
"""
        low, high, (least, most) = went.min(axis=0), went.max(axis=0), self.ends
        room, joints = np.maximum((high - low) / 10, _PAST), np.arange(len(low)) != grip
        self.ends = np.where(joints, np.maximum(least, low - room), least), np.where(joints, np.minimum(most, high + room), most)

    def hands(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """shift_so101.hand() of each of them, at once."""
        at = rows * self.degrees
        pan, down, roll = np.radians(at[:, 0]), np.radians(at[:, 1:4].sum(axis=1)), np.radians(at[:, 4] + shift_so101._ROLL)
        ahead, left = np.cos(roll) * np.sin(down), np.sin(roll)
        across, along = np.cos(pan) * ahead + np.sin(pan) * left, np.cos(pan) * left - np.sin(pan) * ahead
        beside = shift_so101._BESIDE * np.stack([across, along, np.cos(roll) * np.cos(down)], axis=1)
        return points_of(at[:, :4])[:, -1] + beside, np.arctan2(along, across)

    def moved(self, rows: np.ndarray, by: np.ndarray, turns: np.ndarray) -> np.ndarray:
        out = np.full(rows.shape, np.nan)
        for at, (row, (dx, dy, dz), turn) in enumerate(zip(rows * self.degrees, by, turns)):
            new = shift_so101.shifted(row, dx, dy, dz, turn)
            if new is not None:
                out[at] = new / self.degrees
        least, most = self.ends
        out[((out < np.minimum(least, rows)) | (out > np.maximum(most, rows))).any(axis=1)] = np.nan
        return out

    def room(self, rows: np.ndarray) -> np.ndarray:
        """How far the motor in its hand is from its shoulder. Folded, they lie beside each other, and that motor is longer the way the jaws open
        than it is wide: turned there it catches, and springs free 20 to 60 rows later."""
        at = rows * self.degrees
        down, roll, no = np.radians(at[:, 1:4].sum(axis=1)), np.radians(at[:, 4] + shift_so101._ROLL), np.zeros(len(at))
        tip = points_of(at[:, :4])[:, -1]
        opens = np.stack([np.cos(roll) * np.sin(down), np.sin(roll), np.cos(roll) * np.cos(down)], axis=1)
        up = np.stack([-np.cos(down), no, np.sin(down)], axis=1)
        motor = np.einsum("pk,nkx->npx", self._MOTOR, np.stack([up, opens, np.cross(up, opens)], axis=1))
        motor += (np.stack([np.hypot(tip[:, 0], tip[:, 1]), no, tip[:, 2]], axis=1) + shift_so101._BESIDE * opens)[:, None]
        least, most = self._SHOULDER
        return np.asarray(np.linalg.norm(np.maximum(np.maximum(least - motor, motor - most), 0), axis=2).min(axis=1))

    def aside(self, turn: float) -> np.ndarray:
        """shift_so101.aside(), by which way the jaws open."""
        return -np.array([math.cos(turn), math.sin(turn), 0.0])

    def middle(self, wide: Sequence[float], held: Sequence[float]) -> float:
        return shift_so101.middle(np.asarray(wide), np.asarray(held)) or 0.0

    def beside(self, held: float) -> float:
        """How far from its fingertip the middle of the thing is, the way that the jaws open."""
        return self._STILL + shift_so101.apart(held) / 2

    def strikes(self, tips: np.ndarray, turns: np.ndarray, opens: np.ndarray, middle: np.ndarray, held: float) -> bool:
        """Whether a jaw comes to what stands there, however that is turned."""
        to, away = middle - tips[:, :2], shift_so101.apart(held) * math.sqrt(0.5)
        along, beside = to[:, 0] * np.cos(turns) + to[:, 1] * np.sin(turns), to[:, 1] * np.cos(turns) - to[:, 0] * np.sin(turns)
        front = self._STILL + np.array([shift_so101.apart(each) for each in opens]) + self._thick
        return bool((np.maximum(np.maximum(self._STILL - self._thick - along, along - front), np.abs(beside) - self._jaw / 2) < away).any())

    def skew(self, held: float, now: float) -> float:
        """Turned by a, what is `was` wide and `long` deep between the jaws holds them was cos a + long sin a apart."""
        wide, was = shift_so101.apart(now), shift_so101.apart(held)
        long = max(was, self._jaw)
        return math.asin(min(wide / math.hypot(was, long), 1.0)) - math.atan2(was, long)


class _Ur:
    """What it puts in a tray it lets go of there, and fetches again."""

    fetches, over = True, True
    begins = 0.02, 0.01, math.radians(5)



    lifts = 0.015
    clear = 0.0



    side, gives, quarters = 1, 1.0, ()


    _a_degree = 0.39
    narrower = 5.0

    def __init__(self, arm: Any) -> None:
        self._arm, self.ends = arm, (np.asarray(arm.low, float), np.asarray(arm.high, float))

    def keeps(self, went: np.ndarray, grip: int) -> None:
        """It goes no more than 3 degrees further as it is."""

    def hands(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        at, turns = shift_ur.hand(self._arm, rows)
        return at, turns

    def moved(self, rows: np.ndarray, by: np.ndarray, turns: np.ndarray) -> np.ndarray:
        return shift_ur.each(self._arm, rows, by, turns)

    def room(self, rows: np.ndarray) -> np.ndarray:
        return np.full(len(rows), np.inf)

    def aside(self, turn: float) -> np.ndarray:
        return np.zeros(3)

    def middle(self, wide: Sequence[float], held: Sequence[float]) -> float:
        return 0.0

    def beside(self, held: float) -> float:
        return 0.0

    def strikes(self, tips: np.ndarray, turns: np.ndarray, opens: np.ndarray, middle: np.ndarray, held: float) -> bool:
        return True

    def skew(self, held: float, now: float) -> float:
        return math.radians((now - held) / self._a_degree)





class _Take:
    """One recording by its rows: `closes`, the last with its gripper open over the thing; `grips`, the first with that in its hand and at
    rest; `last`, the last before it is told to let go; `free`, the first with its gripper open again; `over`, where its place begins;
    `clears`, the first with its hand away from its own shoulder."""

    def __init__(self, arm: Any, grip: int, state: np.ndarray, goal: np.ndarray, low: float, way: float, hz: float, held: float, late: int) -> None:
        state, self.goal, self.grip = np.asarray(state, float), np.asarray(goal, float), grip
        self.lies = state[np.minimum(np.arange(len(state)) + late, len(state) - 1)]
        self.both = np.hstack([self.goal, self.lies])
        self.starts = np.append(self.goal[0], state[0])
        self.at, turns = arm.hands(self.lies)
        self.turns = np.unwrap(turns)
        told, read = self.goal[:, grip], state[:, grip]
        self.closes, shut, self.last = self._one(told, read, low, way, hz, held)
        tight = float(np.median(told[shut:self.last + 1]))
        settled = shut + min(round(hz / 2), (self.last - shut) // 2)
        self.held, self.wide = float(np.median(read[settled:self.last + 1])), float(read[self.closes])
        rests = np.flatnonzero(np.abs(read[shut:settled + 1] - self.held) <= _SETTLED * way)
        self.grips = shut + int(rests[0]) if len(rests) else settled
        opens = float(read[self.last:self.last + round(hz) + 1].max())
        self.free = self.last + int(np.flatnonzero(read[self.last:] >= self.held + 0.8 * (opens - self.held))[0])
        self.told = tight
        self.long = np.append(0, np.cumsum(np.linalg.norm(np.diff(self.at, axis=0), axis=1)))
        near = np.flatnonzero(arm.room(self.lies[:self.closes + 1]) < _ROOM)
        half = int(np.searchsorted(self.long, self.long[self.closes] / 2))
        self.clears = min(int(near[-1]) + 1, half) if len(near) else 0
        self.enters, _ = self._zone(self.closes, 0, self.closes)
        _, self.leaves = self._zone(self.grips, self.grips, self.last)
        self.arrives, _ = self._zone(self.last, self.grips, self.last)
        for zone in (_ZONE * 0.8 ** n for n in range(1, 9)):
            if self.long[self.arrives] - self.long[self.leaves] >= 0.3 * (self.long[self.last] - self.long[self.grips]):
                break
            _, self.leaves = self._zone(self.grips, self.grips, self.last, zone)
            self.arrives, _ = self._zone(self.last, self.grips, self.last, zone)
        for zone in (_ZONE * 0.8 ** n for n in range(1, 9)):
            if self.long[self.enters] - self.long[self.clears] >= 0.4 * (self.long[self.closes] - self.long[self.clears]):
                break
            self.enters, _ = self._zone(self.closes, 0, self.closes, zone)
        _, self.departs = self._zone(self.free, self.free, len(self.at) - 1)
        self.lowers, _ = self._zone(self.closes, 0, self.closes, _CLOSE)
        _, self.rises = self._zone(self.grips, self.grips, self.last, _CLOSE)
        self.over = self.arrives if arm.over else self.last
        self.spot = Spot(float(self.at[self.grips, 0]), float(self.at[self.grips, 1]), float(self.turns[self.grips]))
        self.reaches = float(np.linalg.norm(self.at[self.last, :2] - self.at[self.grips, :2]))

    def _zone(self, row: int, first: int, last: int, zone: float = _ZONE) -> Tuple[int, int]:
        """The rows around `row` that are no further than `zone` from it, no earlier than `first` and no later than `last`."""
        far = np.linalg.norm(self.at - self.at[row], axis=1) > zone
        before, after = np.flatnonzero(far[first:row]), np.flatnonzero(far[row:last + 1])
        return first + int(before[-1]) + 1 if len(before) else first, row + int(after[0]) - 1 if len(after) else last

    def _one(self, told: np.ndarray, read: np.ndarray, low: float, way: float, hz: float, held: float) -> Tuple[int, int, int]:
        """The one thing that it carries: the last row open, the first told to be shut, the last before it opens. As alone.Watch has it,
        what is told is what counts: what it reads is as wide as the thing."""
        shuts = _shuts(told, low, way, hz)
        if not shuts:
            raise _Unlike("its gripper does not shut")
        jobs, kept = [], False
        for shut, opens in shuts:
            has = float(np.median((read - told)[shut + (opens - shut) // 3:opens])) > held
            far = np.linalg.norm(self.at[min(opens, len(told) - 1), :2] - self.at[shut, :2]) >= alone._PLACES_M
            if has and opens == len(told):
                kept = True
            elif has and far:
                jobs.append((shut, opens))
        if len(jobs) > 1:
            raise _Unlike(f"it picks something up {len(jobs)} times")
        if not jobs:
            raise _Unlike("it does not let go of what it holds" if kept else "it picks nothing up and puts it somewhere else")
        (shut, opens), = jobs
        if shuts[0] != jobs[0]:
            raise _Unlike("its gripper shuts on nothing first")
        tight, closes = float(np.median(told[shut:opens])), shut
        while told[shut] > tight + 0.05 * way:
            shut += 1
        while opens > shut + 1 and told[opens - 1] > tight + 0.03 * way:
            opens -= 1
        back = max(1, round(hz / 10))
        while closes > 0 and told[max(closes - back, 0)] - told[closes] > 0.02 * way:
            closes -= 1
        return closes, shut, opens - 1


def _shuts(told: np.ndarray, low: float, way: float, hz: float) -> List[Tuple[int, int]]:
    """Each time that a gripper is told to shut: the row, and the first where it is told to be open again, len(told) for never. How far, and
    for how long, is alone.Watch's."""
    out, peak, least, shut, up = [], float(told[0]), 0.0, -1, -1
    for row, at in enumerate(told):
        if shut < 0:
            peak = max(peak, at)
            if peak - low >= alone._WIDE * way and peak - at >= alone._FALLS * way:
                shut, least, up = row, at, -1
            continue
        least = min(least, at)
        if at <= least + alone._OPENS * way:
            up = -1
        elif up < 0:
            up = row
        if up >= 0 and (row - up >= alone._OPENS_S * hz or row == len(told) - 1):
            out.append((shut, up))
            shut, peak = -1, at
    return out + ([(shut, len(told))] if shut >= 0 else [])





class Taught:
    """What recordings, or the few times that somebody led its hand, show of one job: pick a thing up here, put it there."""



    even = False

    @classmethod
    def of(cls, episodes: Sequence[Tuple[np.ndarray, np.ndarray]], arm: Any, hz: float) -> "Taught":
        """`episodes`: of each recording where the joints of `arm` were and where they were told to go, a row each frame, `hz` of them a
        second. ValueError where they do not show it, and why, for whoever recorded them. One alone may be asked about too."""
        grips = [at for at, name in enumerate(arm.names) if "gripper" in name]
        if len(grips) != 1:
            raise ValueError("this takes one arm with one gripper")
        kind = _So101(arm) if len(arm.names) == 6 else _Ur(arm)
        (grip,), whole = grips, [goal[:, grips[0]] for _, goal in episodes if len(goal)]
        low, high = min((each.min() for each in whole), default=0.0), max((each.max() for each in whole), default=0.0)
        opening, some, late = (float(low), max(float(high - low), 1.0)), getattr(arm, "HELD", alone.HELD), _late(episodes, grip, hz)
        takes, whys = [], []
        for state, goal in episodes:
            try:
                takes.append(_Take(kind, grip, state, goal, *opening, hz, some, late))
            except _Unlike as why:
                whys.append(str(why))
        if len(takes) * 2 < len(episodes) or not takes:
            most = max(set(whys), key=whys.count) if whys else "nothing was recorded"
            raise ValueError(most if len(episodes) < 2 else f"{len(whys)} of {len(episodes)} recordings do not show one thing picked up and "
                                                            f"put down: in {whys.count(most)} of them {most}")
        return cls(kind, takes, hz, opening, some, late)

    def __init__(self, arm: Any, takes: List[_Take], hz: float, opening: Tuple[float, float], some: float, late: int) -> None:
        self._arm, self._takes, self._hz, self._opening, self._some, self._late = arm, takes, hz, opening, some, late
        self._grip, self._joints = takes[0].grip, takes[0].goal.shape[1]
        self._grips = [self._grip, self._joints + self._grip]
        arm.keeps(np.concatenate([take.both.reshape(-1, self._joints) for take in takes]), self._grip)
        for take in takes:
            by = 2 * math.pi * round((takes[0].spot.turn - take.spot.turn) / (2 * math.pi))
            take.turns = take.turns + by
            take.spot = take.spot._replace(turn=take.spot.turn + by)
        self.spots = [take.spot for take in takes]
        self.held = float(np.median([take.held for take in takes]))
        self.alike = bool(np.ptp(np.percentile([take.held for take in takes], [10, 90])) <= _ALIKE)
        self.middle = arm.middle([take.wide for take in takes], [take.held for take in takes])
        self._beside = arm.beside(self.held)

        self._middle = np.median([take.starts for take in takes], axis=0)
        self.start = self._middle[:self._joints]


        ends = np.array([take.at[take.last] for take in takes])
        apart = np.linalg.norm(ends - np.median(ends, axis=0), axis=1)
        self._first = takes[int(np.argmin(apart)) if np.median(apart) < 0.03 else 0]
        self._floor = _floor(np.array([take.at[take.grips] for take in takes]))
        first = self._first
        self._place = np.append(first.at[first.last], first.turns[first.last])
        self._place[2] += self._low(first.spot) - first.at[first.grips, 2]
        self._most = {part: _fastest(arm, [take.goal[a:b + 1] for take in takes for a, b in [rows(take)] if b > a]) for part, rows in _PARTS.items()}



    def spot(self, joints: np.ndarray) -> Spot:
        """Where the hand is with the arm's joints so."""
        at, turns = self._arm.hands(np.asarray(joints, float)[None])
        near = self.spots[0].turn
        return Spot(float(at[0, 0]), float(at[0, 1]), near + _between(float(turns[0]), near))

    def whole(self, jaw: float) -> bool:
        """Whether its gripper, which reads `jaw`, has all of the thing between its fingers, not a corner of it. WHY by the narrowest that people
        held it: that it is held further open than it was told to is true of a corner too.
"""
        return float(jaw) > min(take.held for take in self._takes) - self._arm.narrower

    def choose(self, missed: Sequence[Missed], many: int, rng: np.random.Generator, done: Sequence[Spot] = (), where: str = "before") -> List[Spot]:
        """So many places, or as many as there are. First where its gripper shut on nothing, in that order, once each, and just there; then where
        nobody was, each as far as can be from those that were shown and chosen. None is nearer to its place, and to where the hand stands as it
        starts, than people had it; and each of them the arm reaches. `where`="now" is for a bench to compare: where it had the thing after all, _SHARE
        of them at most, and then away from `done` too, which it recorded by itself already.

        WHY outside of what was shown too, up to _OUT: shown less far apart, a policy reaches less far.
 WHY only just there, and turned as it was: its open hand was down
        there today, so nothing stands there. Anywhere else out there a cup may.
        """
        now, out, no = where == "now", [], []
        for each in missed:
            if len(out) >= (math.ceil(_SHARE * many) if now else many):
                break
            at = self.spot(each.had if now and each.had is not None else each.shut)
            off = _outside(self._ring, at.x, at.y)
            if off <= _OUT:
                spot = self._reached(at if off else at._replace(turn=float(rng.uniform(*self._turned(at.x, at.y)))), rng)
                out += [spot] if spot else []
        while len(out) < many and len(no) < many // 2 + 20:
            taken = np.array([spot[:2] for spot in (*self.spots, *(done if now else ()), *out, *no)])
            some = max((self._somewhere(rng) for _ in range(_OF)), key=lambda one: np.linalg.norm(taken - one[:2], axis=1).min())
            spot = self._reached(some, rng)
            (out if spot else no).append(spot or some)
        return out

    def been(self, episodes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> List[Spot]:
        """Where the thing was picked up in those that the arm recorded by itself, whether it let go of it there or not: for choose()."""
        out = []
        for state, goal in episodes:
            told, read = np.asarray(goal, float)[:, self._grip], np.asarray(state, float)[:, self._grip]
            for shut, opens in _shuts(told, *self._opening, self._hz):
                rests = shut + (opens - shut) // 3
                if float(np.median((read - told)[rests:opens])) > self._some:
                    out.append(self.spot(np.asarray(state, float)[rests]))
                    break
        return out

    def one_more(self) -> Optional[str]:
        """Where one more has to be shown, for a screen, as in "one more, farther from the arm": what was shown is all in a row, or in one spot.
        None where it is spread out."""
        at = np.array([spot[:2] for spot in self.spots])
        across = min(([math.cos(angle), math.sin(angle)] for angle in np.linspace(0, math.pi, 36, endpoint=False)), key=lambda way: np.ptp(at @ way))
        if np.ptp(at @ across) >= _NARROW:
            return None
        out = np.median(at, axis=0) / max(float(np.linalg.norm(np.median(at, axis=0))), 1e-6)
        ways = (("farther from the arm", out), ("closer to the arm", -out), ("to the left, seen from the arm", np.array([-out[1], out[0]])),
                ("to the right, seen from the arm", np.array([out[1], -out[0]])))
        two = ways[:2] if abs(out @ across) >= math.sqrt(0.5) else ways[2:]
        middle = Spot(*np.median([spot[:3] for spot in self.spots], axis=0))
        reached = [said for said, way in two if self._goes(Spot(middle.x + 0.1 * way[0], middle.y + 0.1 * way[1], middle.turn))]
        return (reached or [two[0][0]])[0]

    @cached_property
    def round_s(self) -> float:
        """How long it takes to lay the thing down somewhere and record it there, in seconds."""
        rows = []
        for spot in self.spots[:5]:
            try:
                rows.append(len(self.lays(spot).goals) + len(self.job(spot).goals))
            except ValueError:
                continue
        its = len(self.lets_go().goals) + len(self.fetches().goals) if self._arm.fetches else 0
        return (float(np.mean(rows or [0])) + its) / self._hz



    def job(self, spot: Spot, *, middle: Optional[float] = None, wander: float = 0.0) -> Way:
        """What is recorded: from the start to there, shut, up, and over its place with the thing in its hand. `middle`: so many meters beside
        it comes down, for the thing to be in the middle between its fingers; None: as the recordings have it. `wander`: on its way there it goes
        astray by so many meters at most, once or twice, and is back before its fingers reach the thing. ValueError where the arm does not get there.
        """
        beside = self._arm.aside(spot.turn) * (self.middle if middle is None else middle)

        def way(take: _Take, share: float) -> Way:
            to = self._there(spot) + share * beside
            carries = self._carries(take, to, spot.turn)
            comes = self._comes(take, to, spot.turn, spot.begins, wander, np.random.default_rng([round(1e5 * abs(v)) for v in spot]))
            shuts = _stands(comes[-1], carries[0], take.both[take.closes + 1:take.grips + 1][:, self._grips], self._grips)
            return self._way(np.concatenate([comes, shuts, carries[1:]]), shuts=len(comes))

        return self._first_of(spot, way)

    def lays(self, spot: Spot, turn: float = 0.0) -> Way:
        """From over its place, the thing in its hand, to where job() picks it up; it lets go, and goes back to where that begins. `turn`: as Square
        has the hand turned further there."""
        return self._lays(spot, self._quarter(spot) + turn)

    @lru_cache(maxsize=256)
    def _quarter(self, spot: Spot) -> float:
        """The quarter turn to lay it down with there: that which is nearer to how the hand comes from its place, where the arm does it."""
        for by in sorted(self._arm.quarters if self.even else (), key=lambda by: abs(_between(spot.turn + by, float(self._place[3])))):
            try:
                self._lays(spot, by)
                return by
            except ValueError:
                continue
        return 0.0

    def _lays(self, spot: Spot, turn: float) -> Way:
        lifts, clear, spot = self._arm.lifts, max(self.middle, self._arm.clear), self._round(spot, turn)

        def way(take: _Take, share: float) -> Way:
            to, turned = self._there(spot) + (0, 0, lifts), spot.turn
            carries = self._carries(take, to, turned)[::-1]
            leaves = self._comes(take, to + self._arm.aside(turned) * max(share * clear, self._arm.clear), turned, spot.begins)[::-1]
            opens = self._opens(take, carries[-1])
            slides = self._slides(opens[-1], leaves[0])
            begins = np.flatnonzero(opens[:, self._grip] > take.told + 0.1 * (leaves[0, self._grip] - take.told))[0]
            asks = None if self._arm.fetches else len(carries)
            return self._way(np.concatenate([carries, opens, slides, leaves[1:]]), opens=len(carries) + int(begins), asks=asks)

        return self._first_of(spot, way)

    def lets_go(self) -> Way:
        """From over its place to where it lets go, and back to its start."""
        take, down, home = self._first, self._down(), self._home()
        opens = _stands(down[-1], home[0], take.both[take.last + 1:take.free + 1][:, self._grips], self._grips)
        stays = np.repeat(home[:1], round(_STANDS_S * self._hz), axis=0)
        return self._way(np.concatenate([down, opens, stays, home[1:]]), opens=len(down))

    def fetches(self, turn: float = 0.0) -> Way:
        """Out of the tray again, where lets_go() left it: from its start to there, shut, and up over it. `turn`: as Square has the hand turned
        further there."""
        comes, down = self._home(turn)[::-1], self._down(turn)[::-1]
        shuts = self._shuts(self._first, comes[-1], down[0])
        return self._way(np.concatenate([comes, shuts, down[1:]]), shuts=len(comes), asks=len(comes) + len(shuts))

    def square(self, spot: Optional[Spot] = None, gives: Optional[float] = None) -> "Square":
        """Asked where a way of lays(), with its `spot`, or of fetches() says so (Way.asks). `gives`: turned back by so many times what its width says;
        None: what does it for this arm."""
        def way(turn: float) -> Way:
            return self.fetches(turn) if spot is None else self.lays(spot, turn)

        return Square(self, way, spot, self._arm.gives if gives is None else gives)




    def _which(self, begins: int) -> _Take:
        """The recording that it goes like. WHY by a number of its own, and not the nearest: where it begins would say where the thing is, and a
        policy learns to tell by that."""
        return self._takes[int(np.random.default_rng(begins).integers(len(self._takes)))]

    @lru_cache(maxsize=512)
    def _start(self, begins: int) -> np.ndarray:
        """Where it begins."""
        if not begins:
            return self._middle
        one, most = self._which(begins).starts, self._arm.begins
        if most is None:
            return one
        rng, was = np.random.default_rng([begins, 1]), one[self._joints:]
        off, way, up = float(rng.uniform(0, most[0])), float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, most[1]))
        new = self._arm.moved(was[None], np.array([[off * math.cos(way), off * math.sin(way), up]]), rng.uniform(-most[2], most[2], 1))[0]
        return one + np.append(new - was, new - was) if np.isfinite(new).all() and np.abs(new - was).max() < 10 else one

    def _way(self, rows: np.ndarray, shuts: Optional[int] = None, opens: Optional[int] = None, asks: Optional[int] = None) -> Way:
        """As it goes along them, it comes to each as much later as it did in the recordings."""
        then = np.maximum(np.arange(len(rows)) - self._late, 0)
        return Way(rows[:, :self._joints], rows[then, self._joints:], shuts, opens, asks)

    def _comes(self, take: _Take, to: np.ndarray, turn: float, begins: int = 0, wander: float = 0.0, rng: Any = None) -> np.ndarray:
        """From the start to where it shuts, the hand at `to`, turned as `turn` has it."""
        end = take.closes
        rows, long = slice(0, end + 1), take.long[:end + 1]
        near = _rise(long, take.clears, take.enters)
        by, turns = _alike(take.at[rows], end, take.enters, end, to, turn - take.turns[end])
        by, turns = by * near[:, None], turns * near
        takes, plain = None, take.at[rows] + by
        if wander > 0:
            went = np.linalg.norm(np.diff(plain, axis=0), axis=1)
            left = np.append(np.cumsum(went[::-1])[::-1], 0.0)
            astray = np.zeros(end + 1)
            for leaves, peak, back, off, round_ in _strays(float(left[0]), wander, turn, self._arm, rng):
                share = _smooth(np.where(left > peak, (leaves - left) / (leaves - peak), (left - back) / (peak - back)))
                astray, by, turns = astray + share, by + share[:, None] * off, turns + share * round_
            goes, still = np.linalg.norm(np.diff(take.at[rows] + by, axis=0), axis=1), 0.0075 / self._hz

            takes = np.where((went < still) & (astray[:-1] > 0.1), 1e-3, np.where(went > still, np.maximum(goes / np.maximum(went, still), 1), 1))
        goals = self._bent(take, rows, by, turns, take.lowers)
        return self._paced(goals + (1 - near)[:, None] * (self._start(begins) - goals[0]), "comes", takes)

    def _carries(self, take: _Take, to: np.ndarray, turn: float) -> np.ndarray:
        """From the thing in its hand at `to` to over its place."""
        begin, end = take.grips, take.over
        rows, at = slice(begin, end + 1), take.at[begin:end + 1]
        off = _rise(take.long[rows], take.leaves - begin, take.arrives - begin)
        here, turned = _alike(at, 0, 0, take.leaves - begin, to, turn - take.turns[begin])
        place = self._place[3] - take.turns[take.last]
        there, round_ = _alike(np.append(at, take.at[take.last:take.last + 1], axis=0), len(at), take.arrives - begin, len(at), self._place[:3], place)
        by = (1 - off)[:, None] * here + off[:, None] * there[:-1]
        goals = self._bent(take, rows, by, (1 - off) * turned + off * round_[:-1], 0, take.rises - begin)
        return self._paced(goals + off[:, None] * (self._down()[0] - goals[-1]), "carries")

    @lru_cache(maxsize=8)
    def _down(self, turn: float = 0.0) -> np.ndarray:
        """From over its place to where it lets go, there turned so much further: one row, where that is the same."""
        take = self._first
        rows, last = slice(take.over, take.last + 1), take.last - take.over
        by, turns = _alike(take.at[rows], last, 0, last, self._place[:3], 0.0)
        return self._paced(self._bent(take, rows, by, turns + turn * _rise(take.long[rows], 0, (last + 1) // 2), 0), "carries")

    @lru_cache(maxsize=8)
    def _home(self, turn: float = 0.0) -> np.ndarray:
        """From where it let go to its start: as people went, or, where they went elsewhere, back along the way that the hand came."""
        take = self._first
        rows, near = slice(take.free, len(take.at)), take.departs - take.free
        by, turns = _alike(take.at[rows], 0, 0, near, self._place[:3], turn)
        far = 1 - _rise(take.long[rows], near, len(by) - 1)
        by = by * far[:, None] + (1 - far)[:, None] * (self._place[:3] - take.at[take.free])
        goals = self._bent(take, rows, by, turns * far, 0, near)
        away = self._middle - goals[-1]
        if np.abs(np.delete(away[:self._joints], self._grip)).max() <= alone.HOME:
            return self._paced(goals + _rise(take.long[rows], min(near, len(by) - 2), len(by) - 1)[:, None] * away, "leaves")
        came = self._comes(take, self._there(take.spot), take.spot.turn)[::-1]
        carried = self._carries(take, self._there(take.spot), take.spot.turn)[::-1]
        for way in (came, carried):
            way[:, self._grips] = goals[-1, self._grips]
        return np.concatenate([self._paced(goals, "leaves"), self._back(goals[-1], carried, came)])

    def _back(self, end: np.ndarray, carried: np.ndarray, came: np.ndarray) -> np.ndarray:
        """From `end` to the last row of `came`: along what it `carried` the thing, and across to there where that is near."""
        first, second = (self._hands(way) for way in (carried, came))
        hop = np.linalg.norm(first - self._hands(end[None]), axis=1)
        on = int(np.argmin(hop))
        long, left = (np.append(0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))) for way in (first, second[::-1]))
        across = np.linalg.norm(first[on:, None] - second[None], axis=2)
        cost = (long[on:] - long[on])[:, None] + 3 * across + left[::-1][None] + np.where(across > _HOP, 100 * across, 0)
        a, b = np.unravel_index(int(np.argmin(cost)), cost.shape)
        along = carried[on:on + a + 1]
        ways = [self._hops(end, along[0])[1:], along[1:], self._hops(along[-1], came[b])[1:], came[b + 1:]]
        return np.concatenate(ways)

    def _shuts(self, take: _Take, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """It stands and shuts, and a moment more: how far open it is then tells whether it holds something, and how that lies in its hand."""
        stands = np.repeat([[take.told, take.held]], round(_STANDS_S * self._hz), axis=0)
        return _stands(a, b, np.concatenate([take.both[take.closes + 1:take.grips + 1][:, self._grips], stands]), self._grips)

    def _opens(self, take: _Take, at: np.ndarray) -> np.ndarray:
        """It stands at `at` and lets go: as people closed, backwards, and a moment more."""
        wide = take.both[take.closes:take.grips][::-1][:, self._grips]
        return _stands(at, at, np.concatenate([wide, np.repeat(wide[-1:], round(_STANDS_S * self._hz), axis=0)]), self._grips)

    def _slides(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Beside what it let go of, before it lifts."""
        at = self._hands(np.array([a, b]))
        rows = math.ceil(float(np.linalg.norm(at[1] - at[0])) / _SLIDES * self._hz + 1e-6)
        return a + np.linspace(0, 1, rows + 1)[1:, None] * (b - a)

    def _hops(self, a: np.ndarray, b: np.ndarray, part: str = "leaves") -> np.ndarray:
        """Straight across from one to the other: half as fast as people went at most."""
        joints, hand = self._most[part]
        at = self._hands(np.array([a, b]))
        longest = max(float((np.abs(b - a)[:self._joints] / joints).max()), float(np.linalg.norm(at[1] - at[0])) / hand)
        rows = math.ceil(2 * 1.875 * longest) + 1
        return a + _smooth(np.linspace(0, 1, rows + 1))[:, None] * (b - a)



    def _hands(self, rows: np.ndarray) -> np.ndarray:
        """Where its hand is told to be."""
        return self._arm.hands(rows[:, :self._joints])[0]

    def _bent(self, take: _Take, rows: slice, by: np.ndarray, turns: np.ndarray, first: int, last: Optional[int] = None) -> np.ndarray:
        """What it was told in those rows, moved as far as its joints are for its hand to be `by` further and turned by `turns`. WHY its joints,
        and not what they were told: that is further on by what the arm weighs. _Far where it does not reach a row from `first` to `last`; between
        those, as it lies folded or goes over from one to the other, what it does not reach is what is left between its neighbours."""
        was = take.lies[rows]
        moves = (np.abs(by).max(axis=1) > 1e-6) | (np.abs(turns) > 1e-6)
        new = was.copy()
        new[moves] = self._arm.moved(was[moves], by[moves], turns[moves])
        lacks = np.isnan(new).any(axis=1)
        if lacks[first:None if last is None else last + 1].any() or lacks.mean() > 0.5:
            raise _Far
        further = new - was
        if lacks.any():
            long = take.long[rows] + 1e-9 * np.arange(len(was))
            further = np.stack([np.interp(long, long[~lacks], joint[~lacks]) for joint in further.T], axis=1)

            least, most = self._arm.ends
            further = np.clip(was + further, np.minimum(least, was), np.maximum(most, was)) - was
        both, ends = take.both[rows], [np.tile(end, 2) for end in self._arm.ends]

        goals = np.clip(both + np.hstack([further, further]), np.minimum(ends[0], both), np.maximum(ends[1], both))
        if len(goals) > 1 and (np.abs(np.diff(further, axis=0)).max(axis=0) > 20).any():
            raise _Far
        return goals

    def _paced(self, goals: np.ndarray, part: str, takes: Optional[np.ndarray] = None) -> np.ndarray:
        """The same way, and no row of it further from the one before than people went in one there, neither a joint nor the hand: what is further
        takes more rows. `takes`: and so many each, before that."""
        if len(goals) < 2:
            return goals
        joints, hand = self._most[part]
        went = np.linalg.norm(np.diff(self._hands(goals), axis=0), axis=1)
        least = np.maximum((np.abs(np.diff(goals[:, :self._joints], axis=0)) / joints).max(axis=1), went / hand)
        takes = np.maximum(np.ones(len(goals) - 1) if takes is None else takes, least)
        out, a = [goals[:1]], 0
        while a < len(takes):
            b = a + 1
            while b < len(takes) and (takes[b] == 1) == (takes[a] == 1):
                b += 1
            if takes[a] == 1:
                out.append(goals[a + 1:b + 1])
            else:
                at = np.append(0, np.cumsum(takes[a:b]))
                when = np.linspace(0, at[-1], max(1, math.ceil(at[-1] - 1e-9)) + 1)[1:]
                out.append(np.stack([np.interp(when, at, joint) for joint in goals[a:b + 1].T], axis=1))
            a = b
        return np.concatenate(out)



    def _first_of(self, spot: Spot, way: Any) -> Way:
        """The first `way` that the arm goes, of the few recordings nearest to there, and as far beside it as it gets."""
        near = [self._which(spot.begins)] if spot.begins else sorted(self._takes, key=lambda take: _apart(take.spot, spot))[:3]
        for share in _SHARES if self.middle else _SHARES[:1]:
            for take in near:
                try:
                    return way(take, share)
                except _Far:
                    continue
        raise ValueError("the arm does not get there the way that people had it")

    def _goes(self, spot: Spot) -> bool:
        """Whether the arm gets there and back, and its hand, opening as it rises from the table, does not strike the thing there."""
        try:
            way = self.job(spot)
            self.lays(spot)
        except ValueError:
            return False
        (tips, turns), middle = self._arm.hands(way.reads), np.array(spot[:2]) + self._beside * np.array([math.cos(spot.turn), math.sin(spot.turn)])
        low = int(np.argmax(tips[:, 2] > self._low(spot) + _LOW))
        return not (low and self._arm.strikes(tips[:low], turns[:low], way.reads[:low, self._grip], middle, self.held))

    def _low(self, spot: Spot) -> float:
        """How high the hand is as it closes there, by all of them."""
        low, high, middle, slopes = self._floor
        return float(np.clip(middle[2] + slopes @ (np.array(spot[:2]) - middle[:2]), low, high))

    def _round(self, spot: Spot, turn: float) -> Spot:
        """The hand turned round the middle of what it holds there."""
        by = self._beside
        return spot._replace(x=spot.x + by * (math.cos(spot.turn) - math.cos(spot.turn + turn)),
                             y=spot.y + by * (math.sin(spot.turn) - math.sin(spot.turn + turn)), turn=spot.turn + turn)

    def _there(self, spot: Spot) -> np.ndarray:
        return np.array([spot.x, spot.y, self._low(spot)])

    @cached_property
    def _ring(self) -> np.ndarray:
        return _around(np.array([spot[:2] for spot in self.spots]))

    def _turned(self, x: float, y: float) -> Tuple[float, float]:
        """From where to where people had the hand turned, near there."""
        near = sorted(self.spots, key=lambda spot: math.hypot(spot.x - x, spot.y - y))[:max(5, len(self.spots) // 5)]
        return min(spot.turn for spot in near), max(spot.turn for spot in near)

    def _somewhere(self, rng: np.random.Generator) -> Spot:
        """Anywhere in between those that were shown."""
        ring = self._ring
        while True:
            x, y = rng.uniform(ring.min(axis=0), ring.max(axis=0)) if len(ring) > 2 else ring[0] + rng.uniform() * (ring[-1] - ring[0])
            if not _outside(ring, x, y):
                return Spot(float(x), float(y), float(rng.uniform(*self._turned(x, y))), _some(rng))

    def _reached(self, spot: Spot, rng: np.random.Generator) -> Optional[Spot]:
        """There, going as whichever of the recordings gets there and does not have its hand stand there as it starts."""
        for _ in range(5):
            spot = spot._replace(begins=_some(rng))
            if self._free(spot) and self._goes(spot):
                return spot
        return None

    def _free(self, spot: Spot) -> bool:
        """Whether it is as far from its place, and from the hand as it starts, as those that were shown."""
        hands = self._hands(self._start(spot.begins)[None])[0]
        away = min(float(np.linalg.norm(take.at[take.grips] - take.at[0])) for take in self._takes)
        return (math.dist(spot[:2], self._place[:2]) >= min(take.reaches for take in self._takes) - 1e-9
                and float(np.linalg.norm(self._there(spot) - hands)) >= away - 0.01)





class Square:
    """Whether a thing with flat sides lies square between the two fingers, and the way that turns the hand round it where it does not. WHY it is asked
    each time: let go of, it turns a little; shut on, it does not turn back. And from the middle an SO-101's one jaw pushes it 2 cm to the other, and
    turns it. Askew it is held further open than it was as people held it: by how far it is turned, not which way."""

    def __init__(self, taught: Taught, way: Callable[[float], Way], spot: Optional[Spot], gives: float) -> None:
        self._taught, self._way, self._spot, self._gives, self.turn = taught, way, spot, gives, 0.0
        self._side, self._last, self._left = taught._arm.side, math.inf, _TURNS_MOST

    @property
    def spot(self) -> Spot:
        """Where job() has it, laid down by the hand turned so."""
        assert self._spot is not None
        return self._taught._round(self._spot, self.turn)

    def held(self, now: float) -> Optional[Way]:
        """`now`: how far open the gripper is around the thing, the arm at rest. None: it is square, or gets no squarer; else a way to go: opened,
        turned round the thing, shut again. Then ask again. What comes after is for the hand turned by `turn`."""
        taught = self._taught
        if now - taught.held < _ASKEW or not taught.alike or not self._left:
            return None
        if now > self._last - _LESS:
            self._side = -self._side
        self._last, self._left = now, self._left - 1
        turn = self.turn + self._side * min(self._gives * taught._arm.skew(taught.held, now), _TURNS)
        try:
            a, b = (np.append(way.goals[way.asks - 1], way.reads[way.asks - 1]) for way in (self._way(self.turn), self._way(turn)))
        except ValueError:
            return None
        self.turn, take = turn, taught._first
        opens = taught._opens(take, a)
        there = b.copy()
        there[taught._grips] = opens[-1, taught._grips]
        turns = taught._hops(opens[-1], there, "carries")[1:]
        return taught._way(np.concatenate([opens, turns, taught._shuts(take, turns[-1], b)]), shuts=len(opens) + len(turns), opens=0)





_PARTS: Dict[str, Any] = {
    "comes": lambda take: (0, take.closes),
    "carries": lambda take: (take.grips, take.last),
    "leaves": lambda take: (take.free, len(take.at) - 1),
}


def _late(episodes: Sequence[Tuple[np.ndarray, np.ndarray]], grip: int, hz: float) -> int:
    """How many rows an arm is behind what it is told, as it moves: with them taken off it is nearest to that. Led by hand, none."""
    def off(rows: int) -> float:
        return float(np.mean([np.square(np.delete(state[rows:] - goal[:len(goal) - rows], grip, axis=1)).mean()
                              for state, goal in ((np.asarray(a, float), np.asarray(b, float)) for a, b in episodes) if len(state) > 2 * hz]
                             or [rows]))

    return min(range(round(0.4 * hz) + 1), key=off)


def _fastest(arm: Any, ways: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    """The furthest that each joint, and the hand, went from one row to the next, a little less for what lies between two rows."""
    joints = np.max([np.abs(np.diff(way, axis=0)).max(axis=0) for way in ways], axis=0)
    hand = max(float(np.linalg.norm(np.diff(arm.hands(way)[0], axis=0), axis=1).max()) for way in ways)
    return 0.99 * np.maximum(joints, _QUIET * joints[:-1].max()), 0.99 * hand


def _smooth(share: Any) -> Any:
    """0 to 1, from rest to rest."""
    share = np.clip(share, 0, 1)
    return share ** 3 * (10 - 15 * share + 6 * share ** 2)


def _rise(long: np.ndarray, a: int, b: int) -> np.ndarray:
    """0 up to row `a`, 1 from row `b` on, and in between by how far the hand has gone: as it stands, nothing is moved."""
    return _smooth((long - long[a]) / max(float(long[b] - long[a]), 1e-9))


def _alike(at: np.ndarray, row: int, first: int, last: int, to: np.ndarray, turn: float) -> Tuple[np.ndarray, np.ndarray]:
    """How far each row is moved, and turned, where the hand at `row` is to be at `to` and turned by `turn`: from `first` to `last` they are one
    piece with it, and those before and after go with the nearest of these."""
    arm = at[np.clip(np.arange(len(at)), first, last)] - at[row]
    cos, sin = math.cos(turn), math.sin(turn)
    round_ = np.stack([arm[:, 0] * (cos - 1) - arm[:, 1] * sin, arm[:, 0] * sin + arm[:, 1] * (cos - 1), np.zeros(len(at))], axis=1)
    return round_ + (to - at[row]), np.full(len(at), turn)


def _stands(a: np.ndarray, b: np.ndarray, grip: np.ndarray, which: List[int]) -> np.ndarray:
    """The arm stands, from as `a` has it to as `b` does, which is all but the same, while its gripper is told one of `grip` a row."""
    out = a + np.linspace(0, 1, len(grip) + 1)[1:, None] * (b - a)
    out[:, which] = grip
    return out


def _strays(whole: float, most: float, turn: float, arm: Any, rng: Any) -> List[Tuple[float, float, float, np.ndarray, float]]:
    """Once or twice astray on a way that is `whole` long: with how much of it left it goes off, is `most` off at most, and is back; by what, and turned
    how far. The first is on its way down to the thing: what a policy lacks is how to come back from a centimeter or two beside it."""
    end, out = float(rng.uniform(*_BACK)), []
    while len(out) < 2 and (not out or rng.uniform() < 0.5):
        size = min(float(rng.uniform(most / 3, most)), (whole - end) / 2 / _STEEP)
        if size < most / 6:
            break
        least = _STEEP * size
        peak = end + float(rng.uniform(least, max(least, min(0.080, whole - end - least))))
        leaves = peak + float(rng.uniform(least, max(least, min(0.070, whole - peak))))

        across = float(rng.uniform(0, 2 * math.pi)) if arm.fetches else turn + float(rng.normal(0, math.radians(25))) + math.pi * int(rng.integers(2))
        off = size * np.array([math.cos(across), math.sin(across), float(rng.uniform(-0.3, 0.3))])
        out.append((leaves, peak, end, off, math.radians(float(rng.uniform(-6, 6)))))
        end = leaves
    return out


def _some(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 2 ** 31))


def _between(a: float, b: float) -> float:
    """From b to a, less than half a turn."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def _apart(a: Spot, b: Spot) -> float:
    return math.hypot(a.x - b.x, a.y - b.y) + _RADIAN * abs(_between(a.turn, b.turn))


def _floor(at: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """How high people closed, by where: the lowest, the highest, the middle of them all, and how much it slopes. WHY not each as it was: a thing is
    then held as high up each time, and stands as it is laid down. WHY a slope: an arm that is screwed on a little askew has its table so."""
    middle = at.mean(axis=0)
    flat = at[:, :2] - middle[:2]
    slopes = np.linalg.solve(flat.T @ flat + len(at) * 0.03 ** 2 * np.eye(2), flat.T @ (at[:, 2] - middle[2]))
    return float(at[:, 2].min()), float(at[:, 2].max()), middle, slopes


def _around(points: np.ndarray) -> np.ndarray:
    """The ring around them, counterclockwise. Fewer than three: they are in a row."""
    ordered, ring = sorted(map(tuple, points)), []
    for some in (ordered, ordered[::-1]):
        half: List[Any] = []
        for p in some:
            while len(half) > 1 and _side(half[-2], half[-1], p) <= 1e-9:
                half.pop()
            half.append(p)
        ring += half[:-1]
    return np.array(ring or ordered[:1])


def _side(a: Any, b: Any, p: Any) -> float:
    """More than 0: p is to the left of the way from a to b."""
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _outside(ring: np.ndarray, x: float, y: float) -> float:
    """How far."""
    a, b = ring, np.roll(ring, -1, axis=0)
    if len(ring) > 2 and all(_side(p, q, (x, y)) >= -1e-9 for p, q in zip(a, b)):
        return 0.0
    share = np.clip((((x, y) - a) * (b - a)).sum(axis=1) / np.maximum(((b - a) ** 2).sum(axis=1), 1e-12), 0, 1)
    off = float(np.linalg.norm(a + share[:, None] * (b - a) - (x, y), axis=1).min())
    return off if off > 1e-9 else 0.0
