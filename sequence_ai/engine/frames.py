# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
How much of a replica's time its robots' frames take, and how many robots that leaves it time for. A policy with an
observe function (@seq.observe) is handed every frame each robot sends, one after another, by the replica that answers
its acts: four robots at 30 frames a second, 8 ms each, are 96% of that replica, whatever their acts take.

    from sequence_ai.engine import frames, slack

    read = frames.FrameTime(timed_ms=8.0)                # what one frame takes, timed until the GPU was done with it
    read.came("near", 1, now)                            # a robot sent one ...
    read.ran(1, 8.2, now)                                # ... which the policy read in 8.2 ms
    read.batch(2, 41.0, frames_ms=7.0)                   # two acts took 41 ms, 7 of them frames they waited for
    seats, over = frames.seating(slack.Seating(table, buffer_ms, sizes=[1, 2, 4], cycle_ms=cycle_ms, step_ms=step_ms),
                                 read.share(hz=30.0, now=now), frames.acts_alone(table, read.acts_ms), buffer_ms,
                                 sizes=[1, 2, 4], cycle_ms=cycle_ms, step_ms=step_ms).seat([("near", 30.0)])

In one sentence: what a frame takes (`timed_ms`: an example's, each waited for until the GPU was done with it; the
robots' own since, where they take longer) times how many a robot sends a second (came: until READINGS_MIN seconds of
them were counted, as many as was said before, or its policy's hz) is one robot's share of a replica (share), which
leaves the batches of its acts that much less (seating) - their times without the frames read in the same call or left
to the GPU by those before it (taken_ms), which that share counts already (acts_ms).

WHY the robots' own frames only ever make it longer: most observe functions hand the GPU their work and return, so a
frame looks quicker than it is wherever nothing waits for it - and nothing ever does for a robot's.
WHY the middle of WINDOW seconds, and the most of HELD_S: a robot whose line was down sends all it kept at once, one
that rests sends none, and a machine held up for a second reads every frame of it late, and none of them is what comes
as robots move. A seat given for a robot's rest would be taken back as it moved again.

serve() counts by this file, and so do the servers General Sequences runs. It imports the standard library and slack.
"""
from __future__ import annotations

import sys
from collections import deque
from typing import Callable, Iterable

from . import slack

# The most of a replica's time its robots' frames and their batches may take together for one more robot to be seated
# there: of 2,688 fleets run on a simulated clock it parts 263 of the 286 whose replica was over 95% busy, and 2 of the
# 2,277 whose replica was under 90%.
FRAMES_MOST = 0.95
# ... and for those there already to stay: a share read a little higher than as they came moves none of them
FRAMES_OVER = 0.98
# Over how many starts usual_load is averaged: over 16 of a fleet's 64 or 128 it was within 3.5 points of all of them,
# in an eighth of the time
LOAD_STARTS = 16

# The latest seconds whose middle says what a robot sends, and what a frame takes: what changes is seen once it has
# lasted for half of them ...
WINDOW = 20
# ... and how many of them are needed for either to be said
READINGS_MIN = 10
# Fewer than this many a second: a second has one or none, and their middle says neither
SELDOM = 2.0
# The latest batches of a size that say what its acts take (acts_ms), and how many of them are needed
BATCHES, BATCHES_MIN = 50, 10
# How long the most of either stands once it is less
HELD_S = 600.0
# A robot that sent none for this long is not counted among those that send
THERE_S = 10


# ── what they take ──────────────────────────────────────────────────────────────────────────────────────────────────
def _middle(values: Iterable[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def frames_share(ms: float | None, per_s: float) -> float:
    """The share of a replica's time one robot's frames take, `per_s` a second of `ms` each; 0.0 where nothing says what
    one takes."""
    return min(1.0, max(0.0, ms * per_s / 1000.0)) if ms else 0.0


def taken_ms(frames: int, call_ms: float, ms: float | None) -> float:
    """What `frames` frames take a replica that read them in a call of `call_ms`: as long as it - or, where it returned
    in under half of what they take (`ms` each), all of that: its function handed its GPU the work, which goes on."""
    whole = frames * (ms or 0.0)
    return call_ms if 2.0 * call_ms >= whole else whole


def settle() -> None:
    """Returns once the GPUs are done with all this process handed them: what an example's frame is timed by. Never
    after a robot's: nothing of a GPU's work would overlap the next frame's any more."""
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    if torch is not None:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            for card in range(torch.cuda.device_count()):
                torch.cuda.synchronize(card)
        elif torch.backends.mps.is_available():
            torch.mps.synchronize()
    if jax is not None:
        jax.block_until_ready(jax.live_arrays())


class LeftToGpu:
    """What a replica's GPU has still to do of the frames handed to it, by what each takes (taken_ms)."""

    def __init__(self) -> None:
        self._until = 0.0                                          # when it is done with them, one after another

    def read(self, began: float, took_ms: float) -> None:
        """A call on it from `began` on handed it frames that take `took_ms`."""
        self._until = max(self._until, began) + took_ms / 1000.0

    def ms(self, now: float) -> float:
        """What is left of them as a batch begins, whose answer waits for all of it: nothing is left to the next."""
        left, self._until = self._until - now, 0.0
        return max(0.0, left * 1000.0)

    def over_in(self, now: float) -> float:
        """In how many seconds it is done with all of them: none under a microsecond, which a sum of floats leaves."""
        left = self._until - now
        return left if left > 1e-6 else 0.0


class _Most:
    """The most of what it was told in the last HELD_S, or the last it was told."""

    def __init__(self) -> None:
        self._told: deque[tuple[float, float]] = deque()          # (when, what), each less than the one before

    def tell(self, now: float, what: float) -> None:
        while self._told and self._told[-1][1] <= what:
            self._told.pop()
        self._told.append((now, what))

    def read(self, now: float) -> float | None:
        while len(self._told) > 1 and now - self._told[0][0] > HELD_S:
            self._told.popleft()
        return self._told[0][1] if self._told else None


class FrameTime:
    """One server's. Told and asked on the loop that answers its robots; every `now` that loop's clock. `ahead_ms`: how
    much of what a batch of each size took as it was timed was its frames. `per_s`: how many a second its policy's
    robots sent on the servers before it, where one counted them."""

    # what the acts of a size's latest batches come to: a server that counts its load by the middle one sets _middle
    typically: Callable[[Iterable[float]], float] = staticmethod(slack._mean)

    def __init__(self, timed_ms: float | None = None, ahead_ms: dict[int, float] | None = None,
                 per_s: float | None = None) -> None:
        self.timed_ms, self._ahead_ms = timed_ms, {} if ahead_ms is None else ahead_ms
        self._before_per_s, self._counted_s = per_s, 0             # the seconds a robot was there, counted since
        self._acts: dict[int, deque[float]] = {}                   # what the acts of the latest batches took, by size
        self._times: deque[float] = deque(maxlen=WINDOW)           # ms a frame, of each second that read any
        self._reading: int | None = None                           # the second being read, its frames and their ms
        self._read, self._took = 0, 0.0
        self._readings: deque[float] = deque(maxlen=WINDOW)        # frames a robot, of each second
        self._ms, self._per_s = _Most(), _Most()
        self._second: int | None = None                            # the second being counted, and its frames
        self._frames = 0
        self._last: dict[str, int] = {}                            # each robot's latest second with a frame

    def ran(self, frames: int, ms: float, now: float) -> None:
        """A replica read `frames` robots' frames in `ms`. WHY a second's mean: they fill it by their sum, of which the
        middle one says nothing where a model reads eight at a time and the first seven only wait."""
        second = int(now)
        if self._read and second != self._reading:
            self._times.append(self._took / self._read)
            self._read, self._took = 0, 0.0
            if len(self._times) >= READINGS_MIN:
                self._ms.tell(now, _middle(self._times))
        self._reading = second
        self._read, self._took = self._read + frames, self._took + ms

    def taken(self, frames: int, call_ms: float) -> float:
        """What `frames` of them take a replica that read them in a call of `call_ms` (taken_ms), by what one was timed
        at until the GPU was done with it. WHY not by `ms`: of frames read eight at a time, the seven that only wait
        return in far less than one takes on average, and leave the GPU nothing."""
        return taken_ms(frames, call_ms, self.timed_ms)

    def batch(self, size: int, ms: float, frames_ms: float) -> None:
        """A batch of `size` took `ms`, `frames_ms` of them the frames its acts waited for."""
        self._acts.setdefault(size, deque(maxlen=BATCHES)).append(max(0.0, ms - frames_ms))

    def acts_ms(self, size: int, ms: float) -> float:
        """What the acts of a batch of `size` take: of those served, else of one that took `ms` as it was timed."""
        served = self._acts.get(size, ())
        return self.typically(served) if len(served) >= BATCHES_MIN else max(0.0, ms - self._ahead_ms.get(size, 0.0))

    def came(self, robot: str, frames: int, now: float) -> None:
        """`robot` sent `frames`. WHY the robot and not its episode: one just over would be a robot that sends none."""
        second = int(now)
        if self._second is None:
            self._second = second
        if second > self._second:
            self._count(second, now)
        self._last[robot] = second
        self._frames += frames

    def left(self, robot: str) -> None:
        """`robot` closed its last connection here: no robot that sends none, as one that rests is for THERE_S."""
        self._last.pop(robot, None)

    def _count(self, until: int, now: float) -> None:
        """Each second from the one being counted to `until`, once a robot was there."""
        for second in range(self._second, min(until, self._second + THERE_S)):
            self._last = {robot: last for robot, last in self._last.items() if second - last < THERE_S}
            if self._last:
                self._readings.append(self._frames / len(self._last))
                self._counted_s += 1
            self._frames = 0
        self._second, self._frames = until, 0
        if len(self._readings) >= READINGS_MIN:
            middle = _middle(self._readings)
            self._per_s.tell(now, middle if middle >= SELDOM else sum(self._readings) / len(self._readings))

    def ms(self, now: float) -> float | None:
        """What a frame takes; None while nothing says."""
        said = [ms for ms in (self.timed_ms, self._ms.read(now)) if ms is not None]
        return max(said) if said else None

    def per_s(self, hz: float, now: float) -> float:
        """How many frames a robot sends a second; until they were counted, as many as those before them sent, or `hz`,
        its policy's."""
        said = (self._per_s.read(now), self._before_per_s, hz)
        return next(per_s for per_s in said if per_s is not None)

    def counted(self, now: float) -> dict | None:
        """{"per_s": how many frames a robot sends a second, "counted_s": how many seconds a robot was there of which
        that is said}: None until they were counted."""
        per_s = self._per_s.read(now)
        return None if per_s is None else {"per_s": max(0.1, round(per_s, 1)), "counted_s": self._counted_s}

    def share(self, hz: float, now: float) -> float:
        """The share of a replica's time one robot's frames take; 0.0 while nothing says what a frame takes."""
        return frames_share(self.ms(now), self.per_s(hz, now))


# ── how many robots that leaves a replica time for ──────────────────────────────────────────────────────────────────
def acts_alone(table: slack.Table, acts_ms: Callable[[int, float], float]) -> slack.Table:
    """What the acts of a batch of each size take: its median in `table`, less the frames they waited for (`acts_ms`,
    given a size and that median)."""
    alone = slack.Table()
    for size in table.sizes():
        alone.add(size, acts_ms(size, table.p50(size) or 0.0))
    return alone


def seating(batches: slack.Seating, share: float, acts: slack.Table, buffer_ms: float, *, sizes: list[int],
            cycle_ms: float, step_ms: float, wait_ms: float | None = None, most: float = FRAMES_MOST,
            load: Callable[..., float] | None = None) -> slack.Seating:
    """`batches`, a replica's seating by its batches' times, with `share` of its time taken by each robot's frames
    (frames_share) beside batches that take what `acts` says (acts_alone); `batches` itself where they take none.
    `most`: of its time, for both together. `load`: what counts usual_load, for a server that keeps its counts its own
    way."""
    if not share:
        return batches
    return Framed(batches, share, most, wait_ms, _Fills(acts, buffer_ms, cycle_ms, step_ms, wait_ms, sizes,
                                                         load or usual_load))


def _kept(key: tuple, answer: Callable[[], float]) -> float:
    """The answer kept under `key` beside slack.in_time's verdicts, or `answer()`, kept from then on."""
    said = slack._CLOCKED.get(key)
    if said is None:
        if getattr(slack._ASKING, "kept_only", False):
            raise slack.NotKept
        said = answer()
        with slack._KEEPING:
            if len(slack._CLOCKED) >= slack._CLOCKED_MOST:
                del slack._CLOCKED[next(iter(slack._CLOCKED))]
            slack._CLOCKED[key] = said
    return said


def usual_load(table: slack.Table, play: slack.Playback, robots: int, *, sizes: list[int],
               keep: Callable[[tuple, Callable[[], float]], float] = _kept) -> float:
    """How much of a cycle the batches of `robots` robots at ROUND_TRIP_MS fill (slack.on_a_clock's load), on average
    over LOAD_STARTS of the ways their requests can fall: kept (`keep`), and run or not, as slack.in_time's verdicts
    are."""
    known = set(table.sizes())
    timed = [b for b in sorted(sizes) if b in known]
    took = slack._resolved(table, None, timed)

    def answer() -> float:
        of, begins = slack._of_times(took), slack.starts(robots, play["play_s"] - play["buffer_s"], LOAD_STARTS)
        trips = [slack.ROUND_TRIP_MS] * robots
        loads = [slack.on_a_clock(of, play, trips, begin, sizes=timed, early=True)[2] for begin in begins]
        return sum(loads) / len(loads)

    return keep(("load", tuple(took), play["play_s"], play["buffer_s"], play.get("step_s"), robots), answer)


class _Fills:
    """How much of a cycle the batches of a replica's robots fill."""

    def __init__(self, table: slack.Table, buffer_ms: float, cycle_ms: float, step_ms: float, wait_ms: float | None,
                 sizes: list[int], load: Callable[..., float]) -> None:
        self._table, self._buffer_ms, self._cycle_ms, self._wait_ms = table, buffer_ms, cycle_ms, wait_ms
        self._play, self._sizes = slack._played(buffer_ms, cycle_ms, step_ms), sorted(set(sizes) & set(table.sizes()))
        self._load = load

    def within(self, robots: int, room: float) -> bool:
        """Whether those of `robots` robots fill no more than `room`, on average over the ways their acts can fall
        (usual_load) - which is asked only where the fewest batches they can go in and the most do not say."""
        if self._wait_ms is not None:
            fill = slack.wait_fill(robots, self._table, timed=self._sizes, cycle_ms=self._cycle_ms,
                                   slack_ms=self._buffer_ms, trip_ms=slack.ROUND_TRIP_MS)
            return fill is None or fill[1] <= room
        most = min(robots, self._sizes[-1]) if self._sizes else 0
        a_robot = [(self._table.p50(n) or 0.0) / n / self._cycle_ms for n in range(1, most + 1)] or [0.0]
        if robots * min(a_robot) > room:
            return False
        return (robots * max(a_robot) <= room
                or self._load(self._table, self._play, robots, sizes=self._sizes) <= room)


class Framed(slack.Seating):
    """A replica whose robots' frames take part of its time: the robots its batches seat (`batches`), and no more than
    it has time for, `share` of it for each one's frames and what the batches of all of them fill, `most` of it at most.
    WHY their batches on average, where alone they must fit however the robots' acts fall: by the fullest of those ways
    31 of FRAMES_MOST's fleets under 90% busy lose a robot, on average 2, and no fewer of the others stand still."""

    def __init__(self, batches: slack.Seating, share: float, most: float, wait_ms: float | None, fills: _Fills) -> None:
        self._batches, self._share, self._most, self._fills = batches, share, most, fills
        self._wait_ms = wait_ms                      # what seat_banded reads

    def fit(self, outside_ms: float | None) -> int:
        """The largest size of its batches that answers a robot whose RTT is `outside_ms` in time (slack.Seating)."""
        return self._batches.fit(outside_ms)

    def seat(self, robots: list) -> tuple[int, list[str]]:
        """(seats, over) for `robots`, given and said as slack.Seating's: of those its batches seat, as many as it has
        time for, never fewer than one, and the furthest beyond them over."""
        seats, over = self._batches.seat(robots)
        held = seats
        while held > 1 and not self._fills.within(held, self._most - held * self._share):
            held -= 1
        if held == seats:
            return seats, over
        order = sorted(robots, key=lambda r: (slack.ROUND_TRIP_MS if r[1] is None else r[1], r[0]))
        return held, [robot for robot, _ in order[min(held, len(order) - len(over)):]]

    def keeps_up(self, robots: int) -> bool:
        """Whether it has time for `robots` robots' frames and batches at all: it seats one whether it does or not."""
        return self._fills.within(robots, 1.0 - robots * self._share)

    def slower(self, factor: float) -> "Framed":
        """Its seating were each of its batches to last `factor` times what it typically takes; its frames, as now."""
        return Framed(self._batches.slower(factor), self._share, self._most, self._wait_ms, self._fills)

    def at_most(self, most: int) -> "Framed":
        """Its seating of `most` robots at most (slack.Seating.at_most)."""
        return Framed(self._batches.at_most(most), self._share, self._most, self._wait_ms, self._fills)
