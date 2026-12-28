# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A replica's capacity stays the same each time its model is timed (sequence_ai/engine/slack.py): each batch size is timed
RUNS times and read by its p90, which one slow run does not move, and the capacity a replica opens with is one it still
has with its batches SEAT_BAND times their median (Seating.seat_banded), so a model timed next to the point where one
robot more or fewer fits opens with one number and not with either of two.

    python -m pytest -q tests/engine/test_steady_seats.py
"""
from __future__ import annotations

import itertools
import random

import pytest

from sequence_ai.engine import slack

# 15 valid steps per response at 15 Hz, the next requested at the 8th: 467 ms left as a robot sends its request
AT_15 = slack.playback(hz=15.0, valid_len=15, replan_at=8)
BUFFER_MS, CYCLE_MS = AT_15["buffer_s"] * 1000.0, (AT_15["play_s"] - AT_15["buffer_s"]) * 1000.0
# One policy on one L4, each size's median and slowest of three runs, in ms: four robots 100 ms away fit up to a batch
# of 2 in 184.0 ms, three past it
L4 = {1: (122.5, 123.3), 2: (181.9, 183.4), 4: (298.7, 299.5), 8: (587.2, 597.2)}
# Its batches as a server ran 2,940 of them, over their median: 40 evenly spaced quantiles
RAN = [0.9987, 0.9989, 0.9990, 0.9991, 0.9992, 0.9993, 0.9994, 0.9995, 0.9995, 0.9996, 0.9996, 0.9997, 0.9997, 0.9998,
       0.9998, 0.9999, 0.9999, 1.0000, 1.0000, 1.0001, 1.0002, 1.0003, 1.0003, 1.0004, 1.0005, 1.0006, 1.0008, 1.0009,
       1.0011, 1.0014, 1.0019, 1.0026, 1.0034, 1.0043, 1.0049, 1.0057, 1.0065, 1.0080, 1.0112, 1.0181]
# The same policy on another machine of that card: 5% slower its batch of 4 is 0.5% from the step to two robots
ANOTHER_L4 = {1: 122.6, 2: 182.2, 4: 300.1, 8: 590.2}


def _measured(ms_of) -> slack.Table:
    """measure()'s table of a model whose run i of a batch of `size` takes ms_of(size, i) ms (run 0 is the untimed one),
    on a clock that only its runs advance."""
    clock, ran = [0.0], {size: itertools.count() for size in L4}

    def run(size: int) -> None:
        clock[0] += ms_of(size, next(ran[size])) / 1000.0

    return slack.measure(run, sizes=sorted(L4), clock=lambda: clock[0])


def _seating(table: slack.Table) -> slack.Seating:
    return slack.Seating(table, BUFFER_MS, sizes=sorted(L4), cycle_ms=CYCLE_MS, most=max(L4),
                         step_ms=AT_15["step_s"] * 1000.0)


def _of(times: dict) -> slack.Table:
    return slack._of_times((size, *ms) for size, ms in times.items())


@pytest.mark.parametrize("slow", [1, 2, 4])
def test_one_run_15_percent_slow_moves_no_capacity(slow):
    """The third timed run of one size 15% slow: the capacity is the one its other runs give."""
    even = _seating(_measured(lambda size, i: L4[size][0])).seat([])
    assert _seating(_measured(lambda size, i: L4[size][0] * (1.15 if (size, i) == (slow, 3) else 1.0))).seat([]) == even


@pytest.mark.parametrize("median, same", [({size: ms[0] for size, ms in L4.items()}, 200), (ANOTHER_L4, 199)],
                         ids=["one", "another"])
def test_a_model_timed_200_times_opens_with_one_capacity(median, same):
    """The L4s above timed again 200 times each, every run drawn from what a server ran: each timing opens a replica
    with the same three robots, or, half a percent from the next step, all but one do."""
    drawn = random.Random(666)
    opened = [_seating(_measured(lambda size, i: median[size] * drawn.choice(RAN))).seat_banded([])[0]
              for _ in range(200)]
    assert opened.count(3) >= same, {n: opened.count(n) for n in sorted(set(opened))}


@pytest.mark.parametrize("median", [{size: ms[0] for size, ms in L4.items()}, ANOTHER_L4,
                                    {1: 195.0, 2: 312.0, 3: 429.0}, {1: 256.0, 2: 273.0, 4: 303.0, 8: 377.0},
                                    {1: 60.0, 2: 80.0, 4: 120.0, 8: 200.0}],
                         ids=["one", "another", "pi0.5", "SmolVLA", "a fast one"])
def test_a_replica_whose_batches_all_take_about_as_long_is_seated_as_by_their_median(median):
    """Its load is counted by the mean of what its batches took (Served.typical_ms): of batches a server ran, within 2%
    of each other, it gives each robot the seat that their median does, at any distance."""
    served, middle = slack.Served(), {}
    for size, ms in median.items():
        ran = [ms * RAN[(7 * i) % len(RAN)] for i in range(len(RAN))]
        middle[size] = slack.quantile(ran, 0.5), slack.quantile(ran, 0.9)
        for took in ran:
            served.add(size, took, took)
    for far in (0.0, 30.0, 100.0, 160.0):
        robots = [(f"robot-{i}", far) for i in range(max(median))]
        by_mean, by_median = (slack.Seating(table, BUFFER_MS, sizes=sorted(median), cycle_ms=CYCLE_MS, most=max(median),
                                            step_ms=AT_15["step_s"] * 1000.0, served=how).seat(robots)
                              for table, how in ((_of({size: (ms, ms) for size, ms in median.items()}), served),
                                                 (_of(middle), None)))
        assert by_mean == by_median


def test_a_table_reports_the_p90_its_capacity_is_computed_from_beside_the_p95():
    """Ten runs: the p90 is the second slowest, the p95 the slowest, and a batch is taken to last the p90."""
    table = slack.Table()
    for ms in (*[100.0] * 8, 103.0, 180.0):
        table.add(1, ms)
    assert table.as_dict() == {"1": {"p50": 100.0, "p90": 103.0, "p95": 180.0, "n": 10}}
    assert table.p90(1) == 103.0 == slack.Served().post_ms(1, table)
    assert table.p90(2) == pytest.approx(206.0) and slack.Table().p90(1) is None


# ── the capacity a replica opens with ────────────────────────────────────────────────────────────────────────────────

def test_a_replica_opens_with_the_robots_it_still_serves_with_every_batch_5_percent_slower():
    seating = _seating(_of(L4))
    assert seating.seat([]) == (4, [])                                   # as timed, 0.6 ms from the step to three
    assert seating.slower(slack.SEAT_BAND).seat([]) == (3, []) == seating.seat_banded([])


def test_a_batch_whose_slower_runs_are_past_the_margin_is_taken_to_last_those():
    """A batch of one at 200 ms and one run in five at 320, past 5% more: a robot 100 ms away is late behind it."""
    heavy = slack.Seating(_of({1: (200.0, 320.0)}), BUFFER_MS, sizes=[1], cycle_ms=CYCLE_MS)
    assert heavy.fit(None) == heavy.slower(slack.SEAT_BAND).fit(None) == 0
    assert slack.Seating(_of({1: (200.0, 201.0)}), BUFFER_MS, sizes=[1]).slower(1.5).fit(None) == 1    # 300 ms: in time
    assert slack.Seating(_of({1: (200.0, 201.0)}), BUFFER_MS, sizes=[1]).slower(1.6).fit(None) == 0


def test_a_robot_on_a_replica_is_over_by_the_times_as_they_are_and_never_for_the_margin():
    """Two robots 9 ms away share a replica whose batches of 1 and 2 take 235 and 304 ms, and with those 5% slower the
    second is late: it keeps its place, and the replica has room for no other."""
    pair = slack.Seating(_of({1: (235.0, 235.0), 2: (304.0, 304.0)}), BUFFER_MS, sizes=[1, 2], cycle_ms=CYCLE_MS,
                         most=2, step_ms=AT_15["step_s"] * 1000.0)
    robots = [("a", 9.0), ("b", 9.0)]
    assert pair.slower(slack.SEAT_BAND).seat(robots) == (1, ["b"])
    assert pair.seat(robots) == (2, []) == pair.seat_banded(robots)
    far = [("a", 9.0), ("b", 150.0)]                                     # late by the times as they are: over
    assert pair.seat_banded(far) == pair.seat(far) == (1, ["b"])


def test_a_server_counts_its_free_seats_by_the_times_it_holds():
    """`room`: the times a server counts its free seats by, in place of these 5% slower."""
    now, held = _seating(_of(L4)), _seating(_of({size: (p50 * 1.02, slow * 1.02) for size, (p50, slow) in L4.items()}))
    assert now.seat_banded([], room=now) == (4, []) and now.seat_banded([], room=held) == (3, [])


def test_how_many_requests_a_batch_time_is_read_from():
    """The requests of the size it is read from once SERVED_MIN were answered, else those whose handling is added to its
    forward pass."""
    served = slack.Served()
    assert served.seen(1) == 0
    for _ in range(slack.SERVED_MIN - 1):
        served.add(2, 190.0, 182.0)
    assert (served.seen(1), served.seen(2), served.seen(4)) == (slack.SERVED_MIN - 1,) * 3
    for _ in range(40):
        served.add(1, 126.0, 122.0)
    served.add(2, 190.0, 182.0)
    assert (served.seen(1), served.seen(2), served.seen(4)) == (40, slack.SERVED_MIN, 40 + slack.SERVED_MIN)


def test_a_policy_that_sets_a_wait_is_seated_by_its_times_with_no_margin():
    """Its owner sets how long its robots wait by what its batches take: a wait of 1.7 s has room for a batch of 8 in
    1,550 ms beside a robot 100 ms away, and not for one 5% longer."""
    play = slack.playback(hz=20.0, valid_len=10, replan_at=10, max_wait_s=1.7)
    table = _of({1: (1050.0, 1050.0), 2: (1150.0, 1150.0), 4: (1250.0, 1250.0), 8: (1550.0, 1550.0)})
    waits = slack.Seating(table, 0.0, sizes=[1, 2, 4, 8], cycle_ms=play["play_s"] * 1000.0, most=8, wait_ms=1700.0)
    assert waits.slower(slack.SEAT_BAND).seat([]) == (4, [])
    assert waits.seat([]) == (8, []) == waits.seat_banded([])
