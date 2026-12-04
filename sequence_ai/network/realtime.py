# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An eval episode on the robot's clock with every answer a fixed `latency_ms` late: the world goes on while each answer is
on its way, and the robot asks for its next answer while it plays the last (Schedule, below) - for an eval in simulation
that scores a policy with that latency counted. An eval with no latency holds the world still for each answer instead,
by its own timeline, not by this clock.

    from sequence_ai.network import realtime

    clock = realtime.Clock(hz=15, replan_at=8, valid_steps=15, latency_ms=50)
    answers, ended = [], False
    while not ended and clock.elapsed_s() < max_seconds:
        if clock.due():                           # an act goes before this step, on the frame the env returned last
            answers.append(ask_the_policy(frame))
            clock.answered(answers[-1])
        played = clock.play()                     # (answer, row) this step plays; None: the robot stands still
        frame, ended = env.step(answers[played[0]][played[1]] if played else stand_still)

In one sentence: an act goes at the step Schedule says - `replan_at` rows into the answer the robot plays, counted from
when that answer's act went, or once it has no row left → the caller asks the policy and waits for its answer, the
robot's clock standing still meanwhile → the answer arrives `latency_ms` after its act went, rounded up to a whole step,
the robot playing its valid rows until then and standing still once they run out → it switches to the answer at the row
it has played since that answer's act went, the steps it stood still none of them, so no row plays twice.

A caller that sends its acts and steps on before their answers are back - an eval stepping many worlds while their acts
go in rounds - hands each answer over once it has it, and asks `waits` before each step: True at the step the act out's
answer arrives on the robot's clock while it is not handed over yet, the step played only once it is - so the episode
plays as it does with each answer waited for at once.

WHY wait for the answer and put the latency on the robot's clock: the episode is the same whichever machines run it, and
it runs as fast as its env and its policy allow, as an eval with the world held still does.
WHY Schedule apart from Clock: the rule alone, with nothing of time in it, which the tests also run on a wall's clock.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

__all__ = ["Clock"]


class Schedule:
    """The rule a robot asks for its next answer and plays its rows by, on any clock: when an act goes, which row of
    which answer each step plays, and when the robot waits - with nothing of time in it, so Clock runs it on the
    robot's clock and the tests on a wall's.

    Each step, in this order: answered(rows) where the act out is in by now; ask(), True when an act goes now; then
    take() the step's row where `playing`, else the robot stands still this step.

    The rule (the module's docstring): an act goes when none is out and the robot has played `replan_at` rows of its
    answer counted from when that answer's act went - or has no answer yet, or its rows ran out first, and then waits
    for it. An answer is switched to as soon as it is in, at the row the robot has played since its act went - the
    steps it stood still are none of them - so no step plays twice. `valid_steps`: how many of an answer's rows may play
    (all of them when None); `replan_at` None: the next act goes once the rows run out."""

    def __init__(self, replan_at: Optional[int], valid_steps: Optional[int] = None) -> None:
        if replan_at is not None and replan_at < 0:
            raise ValueError(f"replan_at must be 0 or more, got {replan_at}")
        if valid_steps is not None and valid_steps < 1:
            raise ValueError(f"valid_steps must be 1 or more, got {valid_steps}")
        self.replan_at, self.valid_steps = replan_at, valid_steps
        self.rows: Optional[Sequence] = None    # the answer the robot plays
        self.at = 0                             # the row of it the robot is at
        self.since = 0                          # rows played since the act out went
        self.out = False                        # an act is out, its answer not in yet

    @property
    def playing(self) -> bool:
        """Whether the robot has a row to play this step; else it stands still, waiting for the act out."""
        return self.rows is not None and self.at < len(self.rows)

    def ask(self) -> bool:
        """Whether an act goes now, before this step's row (the class's rule): marked out when it does."""
        if self.out or (self.playing and (self.replan_at is None or self.at < self.replan_at)):
            return False
        self.out, self.since = True, 0
        return True

    def answered(self, rows: Sequence) -> None:
        """The act out came back with `rows`: the robot plays them from the row it has played since that act went."""
        if not self.out:
            raise RuntimeError("no act is out to answer")
        self.rows = rows[:self.valid_steps] if self.valid_steps is not None else rows
        self.at, self.out = self.since, False

    def take(self) -> Any:
        """This step's row, played: the robot is one row on, and one more since the act out went."""
        if not self.playing:
            raise RuntimeError("no row to play: the robot waits for the act out")
        row = self.rows[self.at]
        self.at, self.since = self.at + 1, self.since + 1
        return row


class Clock:
    """One episode on the robot's clock (the module's docstring). `hz`, `replan_at` and `valid_steps` as the policy
    declares them (hz, action_chunk_replan_at, action_chunk_valid_len; None: the next act once the rows run out, every
    row valid); `latency_ms`: how late every answer comes."""

    def __init__(self, hz: float, replan_at: Optional[int], valid_steps: Optional[int] = None, *,
                 latency_ms: float) -> None:
        if not hz > 0:
            raise ValueError(f"hz must be positive, got {hz!r}")
        if not latency_ms >= 0:
            raise ValueError(f"latency_ms must be 0 or more, got {latency_ms!r}")
        self.hz = float(hz)
        # whole steps, rounded up - to a billionth of a step first, so 35 ms at 200 Hz is 7 steps, not the 8 that
        # 7.000000000000001 rounds up to
        self.latency_steps = math.ceil(round(latency_ms / 1000.0 * self.hz, 9))
        self._plan = Schedule(replan_at, valid_steps)
        self.step = 0                           # the step the robot plays next
        self._went: Optional[int] = None        # the step the act out went at
        self._arrives: Optional[int] = None     # the step its answer arrives at, once it is back
        self._rows: Optional[Sequence] = None   # that answer, held until then
        self._answer = -1                       # the answer the robot plays: acts count from 0 as they go

    @property
    def waits(self) -> bool:
        """Whether this step waits for the act out's answer: it arrives by this step on the robot's clock and is not
        handed over (answered()) yet - met only by a caller that steps on while its answers are on their way."""
        return self._went is not None and self._arrives is None and self.step >= self._went + self.latency_steps

    def due(self) -> bool:
        """Whether an act goes before this step's row, on the frame the env returned last. An answer due by now is
        switched to first."""
        self._unless_waiting()
        self._arrive()
        if not self._plan.ask():
            return False
        self._went = self.step
        return True

    def answered(self, rows: Sequence) -> None:
        """The act that went came back with `rows`: the robot has them `latency_ms` after the act went."""
        if self._went is None or self._arrives is not None:
            raise RuntimeError("no act is out to answer")
        self._arrives, self._rows = self._went + self.latency_steps, rows
        self._arrive()

    def play(self) -> Optional[tuple]:
        """This step: (answer, row) the robot plays - its answers counted from 0 in the order their acts went - or
        None, the robot standing still. Its clock is one step on after."""
        self._unless_waiting()
        self._arrive()
        played = None
        if self._plan.playing:
            played = (self._answer, self._plan.at)
            self._plan.take()
        self.step += 1
        return played

    def elapsed_s(self) -> float:
        """Seconds on the robot's clock so far, the steps it stood still among them: what an episode's limit reads."""
        return self.step / self.hz

    def _unless_waiting(self) -> None:
        if self.waits:
            raise RuntimeError(f"the act out's answer arrives at step {self.step}: hand it over (answered()) before "
                               "this step")

    def _arrive(self) -> None:
        """The act out's answer, switched to once its step has come."""
        if self._arrives is not None and self.step >= self._arrives:
            self._plan.answered(self._rows)
            self._answer += 1
            self._went, self._arrives, self._rows = None, None, None
