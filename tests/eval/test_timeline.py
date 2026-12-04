# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.timeline: an eval episode sends its policy the calls a robot running the policy's control loop sends -
the same observations, in the same order, the same ones before each act, the same row played at each step - however
fast or late its answers come back; and every declaration and latency plays, step by step, what GS's platform plays
(timeline_traces.json, recorded from the platform's timeline by tools/record_timeline_traces.py).

The reference is the control loop itself: a robot plays the first action_chunk_valid_len rows of each chunk (N; every
row when none is declared), sends the next act right after the observation its action_chunk_replan_at-th row returns
(k; its last row when none is declared), and switches to that act's chunk at the N-th row, waiting for it there - a
wait the eval's robot never spends on its clock, as an eval models no network.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pytest

from sequence_ai.eval.timeline import STAND, Realtime, Sender, Timeline

TRACES = Path(__file__).resolve().parent / "timeline_traces.json"


def robot_by_the_rule(valid_len: Optional[int], replan_at: Optional[int], lengths: List[int], steps: int):
    """What a robot running the control loop sends and plays: (calls, played) - calls in the order its policy gets them
    ("observe", j) / ("act", c), played[s] = (chunk, row) of step s."""
    after: dict = {0: [0]}           # observation -> the acts sent right after it
    played: list = []
    chunk = -1
    while len(played) < steps:
        chunk += 1
        length = lengths[chunk % len(lengths)]
        plays = min(length, valid_len) if valid_len else length
        pick = len(played) + (plays if replan_at is None else min(replan_at, plays))
        for i in range(plays):
            if len(played) == steps:
                break
            played.append((chunk, i))
        if pick < steps:             # no act after the last observation: the episode is over
            after.setdefault(pick, []).append(chunk + 1)
    calls = []
    for j in range(len(played) + 1):
        calls.append(("observe", j))
        calls.extend(("act", c) for c in after.get(j, []))
    return calls, played


def eval_by_timeline(valid_len: Optional[int], replan_at: Optional[int], lengths: List[int], steps: int, *,
                     lazy: bool):
    """An eval episode stepped by Timeline and Sender as fast as it goes: (calls, played). `lazy` answers an act only
    when the engine cannot step without its chunk - the most an eval runs ahead; else each act the moment it goes."""
    tl = Timeline(hz=20.0, action_chunk_valid_len=valid_len, action_chunk_replan_at=replan_at)
    sender = Sender(tl)
    calls = sender.start()
    answered = 0

    def answer() -> None:
        nonlocal answered
        calls.extend(sender.answered(lengths[answered % len(lengths)]))
        answered += 1

    if not lazy:
        answer()
    k = 0
    while k < steps:
        if tl.row(k) is None:
            answer()
            continue
        k += 1
        calls.extend(sender.observed(k, last=k == steps))
        if not lazy and tl.out:
            answer()
    calls.extend(sender.flush())
    return calls, [tl.row(i) for i in range(steps)]


# (action_chunk_valid_len, action_chunk_replan_at): openpi's LIBERO (5, 5), DROID's (15, 8), every k of an 8-row chunk,
# none declared, and k alone
DECLARED = [(5, 5), (15, 8), (1, 1), (3, 1), (3, 3)] + [(8, k) for k in range(1, 9)] + [(None, None), (8, None),
                                                                                        (None, 4), (15, 15)]


@pytest.mark.parametrize("valid_len,replan_at", DECLARED)
def test_the_eval_sends_and_plays_what_the_control_loop_does(valid_len, replan_at):
    lengths, steps = [15], 60
    robot = robot_by_the_rule(valid_len, replan_at, lengths, steps)
    for lazy in (False, True):
        assert eval_by_timeline(valid_len, replan_at, lengths, steps, lazy=lazy) == robot, (valid_len, replan_at, lazy)


@pytest.mark.parametrize("valid_len,replan_at", [(None, None), (8, 3), (6, 6), (None, 2)])
def test_chunks_of_different_lengths_play_as_on_the_robot(valid_len, replan_at):
    lengths, steps = [10, 4, 15, 7], 80
    robot = robot_by_the_rule(valid_len, replan_at, lengths, steps)
    for lazy in (False, True):
        assert eval_by_timeline(valid_len, replan_at, lengths, steps, lazy=lazy) == robot


def test_k_equal_to_n_asks_after_each_chunks_last_row_and_waits_for_the_answer_as_openpi_replans():
    tl = Timeline(hz=20.0, action_chunk_valid_len=5, action_chunk_replan_at=5)
    assert tl.ask() == 0 and tl.answer(10) == 0     # 10 rows come, the first 5 play
    assert tl.row(4) == (0, 4) and tl.row(5) is None
    assert tl.next_act() == 5                       # the newest observation, after the 5th row: nothing stale
    tl.ask()
    assert tl.answer(10) == 5 and tl.row(5) == (1, 0) and tl.next_act() == 10


def test_k_below_n_asks_mid_chunk_and_steps_on_to_the_nth_row_before_the_answer_plays():
    tl = Timeline(hz=15.0, action_chunk_valid_len=15, action_chunk_replan_at=8)
    tl.ask()
    tl.answer(25)                                   # 25 rows, the first 15 valid
    assert tl.next_act() == 8                       # asked after the 8th row ...
    tl.ask()
    assert [tl.row(s) for s in (8, 14)] == [(0, 8), (0, 14)] and tl.row(15) is None   # ... rows 8-14 step on meanwhile
    assert tl.answer(25) == 15 and tl.row(15) == (1, 0) and tl.next_act() == 23       # swapped in at the 15th row


def test_with_nothing_declared_every_row_plays_and_the_next_is_asked_for_after_the_last():
    tl = Timeline(hz=10.0)
    tl.ask()
    assert tl.answer(7) == 0 and tl.next_act() == 7 and tl.row(6) == (0, 6) and tl.row(7) is None


def test_an_answer_shorter_than_k_is_played_whole_and_the_next_asked_for_when_its_rows_run_out():
    tl = Timeline(hz=15.0, action_chunk_valid_len=15, action_chunk_replan_at=8)
    tl.ask()
    assert tl.answer(5) == 0 and tl.next_act() == 5


def test_waiting_for_an_answer_costs_the_robot_nothing_on_its_clock():
    tl = Timeline(hz=20.0, action_chunk_valid_len=5, action_chunk_replan_at=5)
    tl.ask()
    tl.answer(10)
    tl.ask()
    tl.answer(10)
    assert tl.elapsed_s(5) == pytest.approx(0.25) and tl.elapsed_s(10) == pytest.approx(0.5)


def test_one_act_at_a_time_and_none_answered_that_was_not_asked():
    tl = Timeline(hz=20.0)
    tl.ask()
    with pytest.raises(RuntimeError, match="already out"):
        tl.ask()
    tl.answer(5)
    with pytest.raises(RuntimeError, match="no act is out"):
        tl.answer(5)
    assert tl.row(4) == (0, 4) and tl.row(5) is None


@pytest.mark.parametrize("bad", [dict(hz=0), dict(hz=20, action_chunk_valid_len=0),
                                 dict(hz=20, action_chunk_replan_at=0),
                                 dict(hz=20, action_chunk_valid_len=5, action_chunk_replan_at=6)])
def test_a_declaration_it_cannot_run_is_refused_saying_so(bad):
    with pytest.raises(ValueError):
        Timeline(**bad)


def test_observations_taken_while_an_act_is_out_wait_for_its_answer_and_the_next_act_follows_its_observation():
    tl = Timeline(hz=20.0, action_chunk_valid_len=8, action_chunk_replan_at=2)   # each act after a chunk's 2nd row
    sender = Sender(tl)
    assert sender.start() == [("observe", 0), ("act", 0)]
    assert sender.answered(15) == []                  # act 1 goes after observation 2, not yet taken
    assert sender.observed(1) == [("observe", 1)]
    assert sender.observed(2) == [("observe", 2), ("act", 1)]
    assert [sender.observed(j) for j in range(3, 9)] == [[]] * 6     # stepped on while act 1 is out, held
    assert sender.answered(15) == [("observe", j) for j in range(3, 9)]
    assert sender.observed(9) == [("observe", 9)] and sender.observed(10) == [("observe", 10), ("act", 2)]
    assert sender.observed(11, last=True) == [] and sender.flush() == [("observe", 11)]


def test_realtime_takes_the_policys_declaration_as_a_timeline_does_and_an_answer_needs_a_row():
    for bad in ((0, None, None), (20.0, 0, None), (20.0, 5, 6)):
        with pytest.raises(ValueError):
            Realtime(*bad, latency_ms=50)
    episode = Realtime(20.0, 8, 2, latency_ms=50)
    assert episode.ask() == 0
    with pytest.raises(ValueError, match="at least one row"):
        episode.answer(0)


# Every case the traces hold: (hz, latency_ms) - 0 on a Timeline, above 0 on a Realtime, from one step late to more than
# a chunk's valid rows - by (action_chunk_valid_len, action_chunk_replan_at), by the chunks' lengths.
CLOCKS = [(20.0, 0.0), (20.0, 50.0), (20.0, 60.0), (50.0, 30.0), (100.0, 25.0), (100.0, 55.0), (200.0, 55.0)]
CHUNKS = [(5, 5), (15, 8), (8, 2), (1, 1), (8, None), (None, 4), (None, None)]
LENGTHS = [[15], [10, 4, 15, 7]]
STEPS = 60


def case_name(hz: float, latency_ms: float, n: Optional[int], k: Optional[int], lengths: List[int]) -> str:
    return f"{hz:g} Hz, {latency_ms:g} ms, ({n}, {k}), {'+'.join(map(str, lengths))}"


def drive(timeline, lengths: List[int], steps: int, *, eager: bool, stand=STAND) -> dict:
    """What an episode's loop does with `timeline` for `steps` steps: each act that goes (the step it goes before and
    the observation it follows) and what each step plays ("STAND" where the robot stands still: `stand`, the timeline's
    own) - each act answered with the next of `lengths` rows the moment it goes (eager), or only once the loop has to
    wait for it."""
    acts, rows, answered = [], [], 0

    def answer() -> None:
        nonlocal answered
        timeline.answer(lengths[answered % len(lengths)])
        answered += 1

    step = 0
    while step < steps:
        if not timeline.out and timeline.next_act() == step:
            acts.append([step, timeline.ask()])
            if eager:
                answer()
        played = timeline.row(step)
        if played is None:
            answer()
            continue
        rows.append("STAND" if played is stand else list(played))
        step += 1
    return {"acts": acts, "rows": rows, "stood": getattr(timeline, "stood", 0)}


def timeline_of(kinds, hz: float, latency_ms: float, n: Optional[int], k: Optional[int]):
    """The episode's timeline as the platform's loop picks it: a Timeline at latency 0, else a Realtime."""
    timeline_cls, realtime_cls = kinds
    if latency_ms == 0:
        return timeline_cls(hz=hz, action_chunk_valid_len=n, action_chunk_replan_at=k)
    return realtime_cls(hz, n, k, latency_ms=latency_ms)


def test_every_declaration_and_latency_plays_step_by_step_what_the_platform_plays():
    traces = json.loads(TRACES.read_text())
    cases = [(hz, ms, n, k, lengths) for hz, ms in CLOCKS for n, k in CHUNKS for lengths in LENGTHS]
    assert sorted(traces) == sorted(case_name(*c) for c in cases)
    for hz, ms, n, k, lengths in cases:
        want = traces[case_name(hz, ms, n, k, lengths)]
        for eager in (True, False):
            got = drive(timeline_of((Timeline, Realtime), hz, ms, n, k), lengths, STEPS, eager=eager)
            assert got == want, (case_name(hz, ms, n, k, lengths), eager)
    stood = sum(t["stood"] for t in traces.values())
    assert stood > 0 and any("STAND" in t["rows"] for t in traces.values())     # the traces hold standing still too
