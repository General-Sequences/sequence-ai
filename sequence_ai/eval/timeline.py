# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
One eval episode's virtual timeline: which observations reach the policy before each act and which row the engine
plays at each step - the order a robot running the policy's control loop produces, worked out without waiting for real
time. GS's platform runs its evals by the same rules, so an episode run here and there sends its policy the same calls
and plays the same rows.

In one sentence: each chunk plays its first action_chunk_valid_len rows (N; every row when the policy declares none) →
the act for the next chunk goes right after the observation its action_chunk_replan_at-th row returns (k; its last
played row when none is declared), the engine stepping the chunk's other rows meanwhile → the next chunk starts where
these rows end, the engine held still until its answer is in → an eval models no network, so a wait costs the robot's
clock nothing: an episode's seconds are its steps over hz.

WHY the order and not the clock: a policy is a black box that knows only what it is sent - which observations, in what
order, which of them before each act, and each act's seed. The same sequence gives the same answers, so the eval
reproduces the sequence and is free to run as fast as its engine and its policy allow.

WHY the switch at the chunk's N-th row, never when an answer happens to come: the same policy plays the same episode
however fast its machines answer - each answer is worked out from the observation k rows into the chunk before it and
plays from that chunk's N-th row on, the most a robot with an N - k step buffer can lag. Equal, (8, 8), the robot asks
at the end of every chunk and waits for the answer: inference and stepping never overlap.

Indices: observation j is what the engine returned after its j-th step (0: the reset's), so step k plays one row and
returns observation k + 1. Chunk 0 is asked for right after observation 0 and starts at step 0.

The loop that runs an episode by it hands its Sender each observation as the engine returns it and each answer as it
comes back, and sends the calls the Sender returns, in order; before stepping it asks the Timeline which row this step
plays - None: wait for the answer out.

An eval with eval.latency_ms above 0 runs each episode on Realtime instead: the same calls, on the robot's clock with
every answer that late (sequence_ai.network.realtime.Clock) - the engine playing the rows it has while an answer is on
its way, the robot standing still once they run out (row() is STAND: the loop steps no engine then).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

__all__ = ["STAND", "Realtime", "Sender", "Timeline"]


def _declared(hz: Any, n: Any, k: Any) -> None:
    """The policy's hz, action_chunk_valid_len (n) and action_chunk_replan_at (k) as an episode's timeline takes them:
    ValueError says which one it cannot."""
    if not hz > 0:
        raise ValueError(f"the policy's hz must be above 0, not {hz!r}")
    for name, value in (("action_chunk_valid_len", n), ("action_chunk_replan_at", k)):
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be 1 or more, not {value!r}")
    if n is not None and k is not None and int(k) > int(n):
        raise ValueError(f"action_chunk_replan_at {k} is more than action_chunk_valid_len {n}: the next answer is "
                         "asked for no later than this one's valid rows run out")


@dataclass
class Timeline:
    """One episode's chunks as they are asked for and answered: one act at a time, as a robot sends them.

    `hz`, `action_chunk_valid_len` and `action_chunk_replan_at` are the policy's own declaration on @seq.policy; either
    None takes the whole chunk - every row played, the next asked for after the last."""

    hz: float
    action_chunk_valid_len: Optional[int] = None
    action_chunk_replan_at: Optional[int] = None
    _after: list = field(default_factory=list, init=False)    # the observation each act was sent right after
    _start: list = field(default_factory=list, init=False)    # the step each answered chunk starts at
    _plays: list = field(default_factory=list, init=False)    # how many of its rows each answered chunk plays

    def __post_init__(self) -> None:
        _declared(self.hz, self.action_chunk_valid_len, self.action_chunk_replan_at)

    @property
    def out(self) -> bool:
        """Whether an act is out, its answer not in yet."""
        return len(self._after) > len(self._start)

    def next_act(self) -> Optional[int]:
        """The observation the next act goes right after: the one the current chunk's action_chunk_replan_at-th row
        returns - its last played row's when that comes first or none is declared. None while an act is out."""
        if self.out:
            return None
        if not self._start:
            return 0
        start, plays = self._start[-1], self._plays[-1]
        k = self.action_chunk_replan_at
        return start + (plays if k is None else min(int(k), plays))

    def ask(self) -> int:
        """The next act is sent: the observation it comes right after."""
        after = self.next_act()
        if after is None:
            raise RuntimeError("an act is already out: a robot sends the next one once the last is answered")
        self._after.append(after)
        return after

    def answer(self, length: int) -> int:
        """The act out came back with a chunk of `length` rows: the step that chunk starts at - where the rows before it
        end, the engine held still until it came."""
        if not self.out:
            raise RuntimeError("no act is out to answer")
        n = self.action_chunk_valid_len
        plays = min(int(length), int(n)) if n is not None else int(length)
        if plays < 1:
            raise ValueError(f"an answer needs at least one row to play, not {length!r}")
        self._start.append(self._start[-1] + self._plays[-1] if self._start else 0)
        self._plays.append(plays)
        return self._start[-1]

    def row(self, step: int) -> Optional[Tuple[int, int]]:
        """(chunk, row) the engine plays at `step`, or None when the chunk that step belongs to is not answered yet."""
        if not self._start:
            return None
        chunk = len(self._start) - 1
        while chunk >= 0 and self._start[chunk] > step:
            chunk -= 1
        if chunk < 0:
            return None
        offset = step - self._start[chunk]
        if offset < self._plays[chunk]:
            return chunk, offset
        return None

    def elapsed_s(self, steps: int) -> float:
        """Seconds of the robot's time after `steps` steps: an eval models no network, so waiting for an answer stands
        nothing still on the robot's clock. An episode ends once this passes its max_seconds."""
        return int(steps) / float(self.hz)


class _Stand:
    def __repr__(self) -> str:
        return "STAND"


# row()'s step the robot stands still - no row to play, its answer on its way: the loop steps no engine for it
STAND = _Stand()


@dataclass
class Realtime:
    """One episode on the robot's clock with every answer `latency_ms` late (eval.latency_ms above 0): a Timeline's
    calls - out, next_act, ask, answer, row, elapsed_s - on sequence_ai.network.realtime.Clock, so the loop and its
    Sender run it as they run a Timeline.

    In one sentence: an act goes where the Clock's rule says → the loop sends it at once and steps on: the engine plays
    the rows the robot has while its answer is on its way, and once they run out the robot stands still (row() STAND: no
    engine step, its clock going on) → at the step the answer arrives on the robot's clock the loop waits for it, if it
    is not back yet (row() None) → the robot plays it from the row it has played since its act went, the steps it stood
    still none of them.

    WHY wait only there: the episode is the same however fast the policy's machines answer - what it plays at each step
    is the Clock's alone - and it runs as fast as its engine and its policy allow, as a Timeline's does."""

    hz: float
    action_chunk_valid_len: Optional[int] = None
    action_chunk_replan_at: Optional[int] = None
    latency_ms: float = 0.0
    stood: int = field(default=0, init=False)                # the steps the robot stood still so far
    _clock: Any = field(default=None, init=False)
    _decided: int = field(default=-1, init=False)            # the last step the Clock said whether an act goes at
    _due: Optional[int] = field(default=None, init=False)    # ... that step, when one does and it is not sent yet
    _sent: int = field(default=0, init=False)                # acts sent
    _back: int = field(default=0, init=False)                # ... of them answered
    _played: Optional[tuple] = field(default=None, init=False)   # (step, what row() said of it), the last step played

    def __post_init__(self) -> None:
        from sequence_ai.network.realtime import Clock

        _declared(self.hz, self.action_chunk_valid_len, self.action_chunk_replan_at)
        self._clock = Clock(self.hz, self.action_chunk_replan_at, self.action_chunk_valid_len,
                            latency_ms=self.latency_ms)

    @property
    def out(self) -> bool:
        """Whether an act is out, its answer not in yet."""
        return self._sent > self._back

    def next_act(self) -> Optional[int]:
        """The observation the next act goes right after: the step the robot is at, when one goes before that step's
        row. None while an act is out, or when none goes there."""
        if self.out:
            return None
        self._decide()
        return self._due

    def ask(self) -> int:
        """The next act is sent: the observation it comes right after."""
        after = self.next_act()
        if after is None:
            raise RuntimeError("no act goes at this step: a robot sends the next one where its clock says")
        self._due, self._sent = None, self._sent + 1
        return after

    def answer(self, length: int) -> None:
        """The act out came back with a chunk of `length` rows: the robot has them `latency_ms` after the act went."""
        if not self.out:
            raise RuntimeError("no act is out to answer")
        if int(length) < 1:
            raise ValueError(f"an answer needs at least one row to play, not {length!r}")
        self._back += 1
        self._clock.answered(range(int(length)))

    def row(self, step: int) -> Union[Tuple[int, int], _Stand, None]:
        """(chunk, row) the engine plays at `step`, STAND when the robot stands still at it, or None while it waits for
        the answer that arrives by then. The step is played the first time it is asked for: the robot's clock is on."""
        if self._played is not None and self._played[0] == step:
            return self._played[1]
        if step != self._clock.step or self._clock.waits:
            return None
        self._decide()
        at = self._clock.play()
        if at is None:
            self.stood += 1
        self._played = (step, STAND if at is None else at)
        return self._played[1]

    def elapsed_s(self, steps: int) -> float:
        """Seconds of the robot's time after `steps` steps, the steps it stood still among them: an episode ends once
        this passes its max_seconds."""
        return int(steps) / float(self.hz)

    def _decide(self) -> None:
        # whether an act goes before the robot's step - once a step, and only once an answer due by then is in
        step = self._clock.step
        if step != self._decided and not self._clock.waits:
            self._decided = step
            if self._clock.due():
                self._due = step


@dataclass
class Sender:
    """What one episode sends its policy, in the order a robot in real time sends it: each observation as the engine
    returns it, except those taken after an act that is still out - held, and sent once its answer is in - and each act
    right after the last observation it may see. Calls are ("observe", j) and ("act", n)."""

    timeline: Any                                             # a Timeline, or a Realtime
    _held: list = field(default_factory=list, init=False)     # (observation, last) taken after the act out
    _sent: int = field(default=0, init=False)                 # the last observation sent
    _sent_last: bool = field(default=False, init=False)
    _acts: int = field(default=0, init=False)

    def start(self) -> List[tuple]:
        """The reset's observation and the first act."""
        return self._send(0, False)

    def observed(self, j: int, *, last: bool = False) -> List[tuple]:
        """Observation j came from the engine - `last` when the episode ended with it, so no act follows it: what to
        send now, nothing while an act is out."""
        if self.timeline.out or self._held:
            self._held.append((j, last))
            return []
        return self._send(j, last)

    def answered(self, length: int) -> List[tuple]:
        """The act out came back with `length` rows: the next act when it goes right after an observation already sent,
        then the observations held behind the answer, up to the next act out."""
        self.timeline.answer(length)
        calls = self._ask(self._sent, self._sent_last)
        while self._held and not self.timeline.out:
            calls += self._send(*self._held.pop(0))
        return calls

    def flush(self) -> List[tuple]:
        """The episode ended with an act out: the observations taken after it, sent all the same, as a robot sends what
        it takes - so its record holds them."""
        calls = [("observe", j) for j, _ in self._held]
        self._held.clear()
        return calls

    def _send(self, j: int, last: bool) -> List[tuple]:
        self._sent, self._sent_last = j, last
        return [("observe", j)] + self._ask(j, last)

    def _ask(self, j: int, last: bool) -> List[tuple]:
        if last or self.timeline.out or self.timeline.next_act() != j:
            return []
        self.timeline.ask()
        self._acts += 1
        return [("act", self._acts - 1)]
