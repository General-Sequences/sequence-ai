# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
network.realtime: an eval episode with every answer a fixed latency late plays its answers as a robot's loop on a wall's
clock does, its acts on a thread - the same rows at the same steps for the same latency - and never scores a later
answer higher.
"""
from __future__ import annotations

import random

import pytest

from sequence_ai.network import realtime
from sequence_ai.network.realtime import Schedule

# -- the rule ------------------------------------------------------------------------------------------------------


def test_an_act_goes_replan_at_rows_after_the_last_went_and_its_answer_starts_at_the_rows_played_since():
    plan = Schedule(replan_at=3, valid_steps=5)
    assert plan.ask() and not plan.ask()                     # one act out at a time
    plan.answered(list("abcdefg"))
    assert plan.rows == list("abcde") and plan.at == 0       # its valid rows, from the first: nothing played since
    assert [plan.take() for _ in range(3)] == list("abc")
    assert plan.ask()                                        # 3 rows into the answer its act went for
    assert [plan.take() for _ in range(2)] == list("de")
    assert not plan.playing and not plan.ask()               # its valid rows ran out: the robot stands still, waiting
    plan.answered(list("ABCDEFG"))                           # 2 rows played since its act went, however long it waited
    assert plan.at == 2 and plan.take() == "C"
    last = Schedule(replan_at=None)                          # none declared: the next act once the rows run out
    assert last.ask()
    last.answered([1, 2])
    assert not last.ask() and last.take() == 1 and not last.ask() and last.take() == 2 and last.ask()


# -- a loop on a wall's clock and the clock: the same rows at the same steps -----------------------------------------

HZ = 4.0      # a step is a quarter of a second: every time below is exact


class Wall:
    """The loop's clock and sleep, on a time that goes on only as the loop sleeps or waits for an answer."""

    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def step(self) -> int:
        return round(self.now * HZ)


class Answer:
    """An act's answer, in once its time has come: waiting for it moves the time on to then."""

    def __init__(self, wall: Wall, at: float, rows: list) -> None:
        self.wall, self.at, self.rows = wall, at, rows

    def done(self) -> bool:
        return self.wall.now >= self.at

    def result(self) -> list:
        self.wall.now = max(self.wall.now, self.at)
        return self.rows


class Acts:
    """The loop's thread for its acts: each act runs as it is sent, its answer `latency` steps later."""

    def __init__(self, wall: Wall, latency: int) -> None:
        self.wall, self.latency, self.sent = wall, latency, []

    def submit(self, ask) -> Answer:
        self.sent.append(self.wall.step())
        rows = ask()
        return Answer(self.wall, self.wall.now + self.latency / HZ, rows)


class Tagged:
    """observe() then act(): its k-th answer's rows are (k, 0), (k, 1), ..."""

    def __init__(self, rows: int) -> None:
        self.rows, self.acts = rows, 0

    def observe(self, observation) -> None:
        pass

    def act(self) -> list:
        self.acts += 1
        return [(self.acts - 1, r) for r in range(self.rows)]


def on_the_wall(latency: int, count: int, rows: int, replan_at, valid_steps=None) -> tuple:
    """A robot's loop on the wall's clock, its acts on a thread, by Schedule: each step the answer out is switched to
    once it is in - or once the robot has nothing left to play, waiting for it - then an act goes where Schedule says,
    then the step's row plays and the loop sleeps to the next step's tick."""
    wall = Wall()
    acts, policy, plan = Acts(wall, latency), Tagged(rows), Schedule(replan_at, valid_steps)
    played: list = []
    ahead, t0 = None, wall.clock()

    def ask() -> list:
        policy.observe(wall.step())
        return policy.act()

    while len(played) < count:
        if ahead is not None and (ahead.done() or not plan.playing):
            plan.answered(ahead.result())
            ahead, t0 = None, wall.clock() - plan.at / HZ
        if plan.ask():
            ahead = acts.submit(ask)
        if not plan.playing:
            continue
        played.append((wall.step(), plan.take()))
        wall.sleep(max(0.0, t0 + plan.at / HZ - wall.clock()))
    return played, acts.sent


def by_the_clock(latency: int, count: int, rows: int, **rule) -> tuple:
    clock = realtime.Clock(hz=HZ, latency_ms=latency * 1000 / HZ, **rule)
    played, sent, answers = [], [], []
    while len(played) < count:
        if clock.due():
            sent.append(clock.step)
            answers.append([(len(answers), r) for r in range(rows)])
            clock.answered(answers[-1])
        step, at = clock.step, clock.play()
        if at is not None:
            played.append((step, answers[at[0]][at[1]]))
    return played, sent


RULES = {
    "an answer a step after its act": (dict(replan_at=4, valid_steps=8, rows=10), 1),
    "an answer within the rows left": (dict(replan_at=4, valid_steps=8, rows=10), 3),
    "an answer past them, the robot standing still": (dict(replan_at=4, valid_steps=8, rows=10), 7),
    "acts at once, answers older than their rows": (dict(replan_at=0, valid_steps=3, rows=5), 4),
    "every row valid": (dict(replan_at=3, valid_steps=None, rows=6), 5),
    "an act once the valid rows run out": (dict(replan_at=6, valid_steps=4, rows=8), 2),
}


@pytest.mark.parametrize("rule, latency", RULES.values(), ids=list(RULES))
def test_a_loop_on_the_wall_and_the_clock_play_the_same_rows_at_the_same_steps_for_the_same_latency(rule, latency):
    played, sent = on_the_wall(latency, 30, **rule)
    assert (played, sent) == by_the_clock(latency, 30, **rule)
    assert len({row for _, row in played}) == len(played)   # no row twice


@pytest.mark.parametrize("rule, latency", RULES.values(), ids=list(RULES))
def test_each_answer_handed_over_only_at_the_step_it_arrives_plays_as_each_handed_over_at_once(rule, latency):
    # a caller that steps on while its acts are out: the step an answer arrives at waits for it, and nothing before
    rule = dict(rule)
    rows = rule.pop("rows")
    clock = realtime.Clock(hz=HZ, latency_ms=latency * 1000 / HZ, **rule)
    played, sent, answers, waited = [], [], [], []
    while len(played) < 30 and clock.step < 300:            # a clock that never waits is handed nothing, plays nothing
        if clock.waits:
            waited.append(clock.step)
            for early in (clock.play, clock.due):
                with pytest.raises(RuntimeError, match="hand it over"):
                    early()
            clock.answered(answers[-1])
        if clock.due():
            sent.append(clock.step)
            answers.append([(len(answers), r) for r in range(rows)])
        step, at = clock.step, clock.play()
        if at is not None:
            played.append((step, answers[at[0]][at[1]]))
    assert (played, sent) == by_the_clock(latency, 30, rows, **rule)
    assert waited == [s + latency for s in sent[:len(waited)]] and len(waited) >= len(sent) - 1


# -- an episode: a later answer never scores higher ----------------------------------------------------------------

TOY_HZ, VMAX, EPS, SETTLE, LIMIT_S, ROWS = 10, 1.5, 0.05, 5, 3.0, 16


class Chase:
    """A point that moves up to VMAX a second after a target that turns back every few steps: done once it has kept
    within EPS of it SETTLE steps running. Its frame: where both are, and how fast the target goes."""

    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self.x = 2.0 * rng.random() - 1.0
        self.v = (0.3 + 0.5 * rng.random()) * (1.0 if rng.random() < 0.5 else -1.0)
        self.turn = 6 + int(9 * rng.random())
        self.p, self.k, self.near = 0.0, 0, 0

    def frame(self) -> tuple:
        return self.p, self.x, self.v

    def step(self, move) -> bool:
        if move is not None:
            self.p += max(-VMAX / TOY_HZ, min(VMAX / TOY_HZ, move))
        self.k += 1
        if self.k % self.turn == 0:
            self.v = -self.v
        self.x += self.v / TOY_HZ
        self.near = self.near + 1 if abs(self.p - self.x) <= EPS else 0
        return self.near >= SETTLE


def chase(frame: tuple) -> list:
    """A chunk of moves after where the target will be, worked out from the frame alone: wrong once the target turns,
    or once the point is not where the frame had it."""
    p, x, v = frame
    moves = []
    for r in range(ROWS):
        moves.append(max(-VMAX / TOY_HZ, min(VMAX / TOY_HZ, x + v * (r + 1) / TOY_HZ - p)))
        p += moves[-1]
    return moves


def episode(seed: int, latency_ms: float) -> bool:
    env = Chase(seed)
    clock = realtime.Clock(hz=TOY_HZ, replan_at=5, valid_steps=10, latency_ms=latency_ms)
    frame, answers = env.frame(), []
    while clock.elapsed_s() < LIMIT_S:
        if clock.due():
            answers.append(chase(frame))
            clock.answered(answers[-1])
        played = clock.play()
        done = env.step(answers[played[0]][played[1]] if played else None)
        frame = env.frame()
        if done:
            return True
    return False


def test_a_later_answer_never_raises_the_success_rate():
    # 0 steps late here is the clock with every answer at once
    done = [sum(episode(seed, steps * 1000 / TOY_HZ) for seed in range(50)) for steps in (0, 1, 2, 4)]
    assert done == sorted(done, reverse=True) and done[0] > done[-1], done
