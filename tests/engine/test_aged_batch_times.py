# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A batch size a server has run no batch of for ten minutes (sequence_ai/engine/slack.py, AGED_S): those of its last ones
that took longer than its timed runs and the server's own handling no longer time it. Two slow batches of a replica's
largest size cost it seats, and the robots it has left never fill a batch of that size again, so nothing newer would
ever time it: the seats are back ten minutes later, and go again as soon as it is slow again. A size still run, one
whose last batches were no slower, and the server's own handling are read as before.

    python -m pytest -q tests/engine/test_aged_batch_times.py
"""
from __future__ import annotations

import types

import pytest

from sequence_ai.engine import slack

# 15 valid steps per response at 20 Hz, the next requested at the 8th: 350 ms left as a robot sends its request, one
# every 400 ms. A replica that runs these batches, with 5 ms of the server's own around each, serves four robots 100 ms
# away, and two while its batch of 4 takes 200 ms more
AT_20 = slack.playback(hz=20.0, valid_len=15, replan_at=8)
CYCLE_S = AT_20["play_s"] - AT_20["buffer_s"]
FORWARD_MS, HANDLING_MS = {1: 40.0, 2: 50.0, 4: 60.0, 8: 90.0}, 5.0
TEN_MINUTES = 600.0


@pytest.fixture
def clock(monkeypatch) -> list:
    """The time slack.py reads, in seconds: a test's batches move it on, and the test itself."""
    now = [0.0]
    monkeypatch.setattr(slack, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    return now


class _Replica:
    """A replica of that policy, each size timed as its server started, and what the server records of each batch."""

    def __init__(self, clock: list) -> None:
        self.clock, self.table, self.served = clock, slack.Table(), slack.Served()
        for size, ms in FORWARD_MS.items():
            for _ in range(slack.RUNS):
                self.table.add(size, ms)

    def run(self, size: int, batches: int = 1, *, forward: float = 0.0, handling: float = 0.0) -> "_Replica":
        """`batches` of `size`, one a cycle, each one's forward pass and the server's own handling that many ms more."""
        for _ in range(batches):
            self.clock[0] += CYCLE_S
            took = FORWARD_MS[size] + forward
            self.table.ran(size, took)
            for _ in range(size):
                self.served.add(size, took + HANDLING_MS + handling, took)
        return self

    def seats(self) -> int:
        """The robots 100 ms away it serves, in batches of 1, 2 and 4."""
        return slack.Seating(self.table, AT_20["buffer_s"] * 1000.0, sizes=[1, 2, 4], served=self.served, most=4,
                             cycle_ms=CYCLE_S * 1000.0, step_ms=AT_20["step_s"] * 1000.0).seat([])[0]

    def reads(self, size: int) -> tuple:
        """What a batch of `size` is taken to last: on average, as its load is counted, and at its slower."""
        return self.served.typical_ms(size, self.table), self.served.post_ms(size, self.table)


@pytest.fixture
def replica(clock) -> _Replica:
    """One whose robots came one after another: 8 batches of 1, then 4 of 2, before any of 4."""
    return _Replica(clock).run(1, 8).run(2, 4)


@pytest.mark.parametrize("before", [3, 14], ids=["just started", "started a while ago"])
@pytest.mark.parametrize("slow", [{"forward": 200.0}, {"handling": 200.0}], ids=["forward pass", "handling"])
def test_two_slow_batches_of_a_size_that_is_run_no_more_cost_the_seats_ten_minutes(replica, clock, before, slow):
    assert replica.run(4, before).seats() == 4
    slow_until = replica.run(4, 2, **slow).clock[0]
    assert replica.seats() == 2
    replica.run(2, 1498)                                              # its two robots go on, in batches of 2
    assert 599.0 < clock[0] - slow_until < TEN_MINUTES and replica.seats() == 2
    replica.run(2, 5)
    assert TEN_MINUTES < clock[0] - slow_until < 602.0 and replica.seats() == 4
    assert replica.reads(4) == (65.0, 65.0)


def test_a_size_still_run_is_timed_by_its_batches_however_long_ago_they_were_slow(replica, clock):
    """A batch of 4 every nine minutes: an hour on, the slow ones are still among its latest, and still time it."""
    replica.run(4, 14).run(4, 2, forward=200.0)
    for _ in range(7):
        clock[0] += 540.0
        assert replica.run(2).run(4).seats() == 2
    assert replica.reads(4) == (90.0, 265.0)                          # 8 answers of 64 took 200 ms more


def test_a_size_slow_again_after_its_ten_minutes_costs_the_seats_at_once(replica, clock):
    """At its second slow batch, as the first time, the one before it costing none - and for ten minutes again."""
    replica.run(4, 14).run(4, 2, forward=200.0)
    for _ in range(2):
        clock[0] += TEN_MINUTES + 1.0
        assert replica.run(2).seats() == 4
        assert replica.run(4, forward=200.0).seats() == 4
        assert replica.run(4, forward=200.0).seats() == 2


def test_a_size_with_too_few_answers_left_is_timed_by_its_own_runs_and_not_by_a_larger_size_served_since(replica):
    """Every batch of 4 it ran was slow: its forward pass as timed and the server's handling time it, and an unlisted 3
    with it, until SERVED_MIN of its requests are answered again - not a batch of 8, which it ran all along."""
    replica.run(4, 5, forward=200.0)
    assert replica.reads(3) == replica.reads(4) == (265.0, 265.0)
    replica.run(8, round(TEN_MINUTES / CYCLE_S) + 5)
    assert (replica.reads(3), replica.reads(4), replica.reads(8)) == ((65.0, 65.0), (65.0, 65.0), (95.0, 95.0))
    assert replica.run(4, forward=1.0).reads(4) == (65.0, 65.0)
    assert replica.run(4, forward=1.0).reads(4) == (66.0, 66.0)


def test_a_size_whose_last_batches_were_not_slow_is_read_as_ever(replica, clock):
    """Its handling was 3 ms a batch, and that of the batches run since is 9: its own answers say it better than its
    forward pass and those 9 ms do, however old, and a batch of it that comes later is one more of them."""
    replica.run(4, 14, handling=-2.0).run(2, round(TEN_MINUTES / CYCLE_S) + 5, handling=4.0)
    assert replica.reads(4) == (63.0, 63.0)
    clock[0] += 6 * TEN_MINUTES
    assert replica.reads(4) == (63.0, 63.0)
    assert replica.run(4, handling=6.0).reads(4) == (63.0, 63.0)      # 4 answers of 60 slower: its p90 does not move
    assert replica.run(4, handling=6.0).reads(4) == (64.0, 71.0)      # ... and 8 of 64 do


def test_a_size_let_go_of_its_slow_batches_is_timed_by_the_rest_of_its_own(replica):
    """As above, two slow ones among them: 63 ms again, not the 69 of its forward pass and the 9 ms of batches of 2."""
    replica.run(4, 14, handling=-2.0).run(4, 2, forward=200.0)
    replica.run(2, round(TEN_MINUTES / CYCLE_S) - 5, handling=4.0)
    assert replica.reads(4) == (88.25, 265.0)
    assert replica.run(2, 10, handling=4.0).reads(4) == (63.0, 63.0)


def test_one_slow_batch_too_few_to_cost_a_seat_stays_among_a_sizes_last(replica, clock):
    """4 answers of 60 move no p90, before or after ten minutes; a second such batch does, whenever it comes."""
    replica.run(4, 14).run(4, forward=200.0)
    assert replica.reads(4) == (65.0, 65.0)
    clock[0] += TEN_MINUTES + 1.0
    assert replica.reads(4) == (65.0, 65.0)
    assert replica.run(4, forward=200.0).reads(4) == (90.0, 265.0)


@pytest.mark.parametrize("slower, reads", [(3.0, 68.0), (4.0, 65.0)])
@pytest.mark.parametrize("what", ["forward", "handling"])
def test_a_size_a_little_slower_than_it_was_timed_keeps_its_answers(replica, clock, what, slower, reads):
    """68 ms where its timed runs and its server's handling come to 65, within SEAT_BAND of it, cost no seat; 69 may."""
    replica.run(4, 14, **{what: slower}).run(2, 40)
    clock[0] += TEN_MINUTES + 1.0
    assert replica.reads(4) == (reads, reads)


def test_a_replica_no_robot_has_used_for_an_hour_keeps_what_it_knows_of_its_own_handling(replica, clock):
    """All its sizes are ten minutes old at once: the slow batches are let go, and the rest and the 5 ms its server adds
    to each forward pass are read as they were, so it does not seat robots as if it had never served one."""
    replica.run(4, 3).run(4, 2, forward=200.0)
    before = [replica.reads(size) for size in (1, 2, 8)]
    assert replica.seats() == 2 and before == [(45.0, 45.0), (55.0, 55.0), (95.0, 95.0)]
    clock[0] += 3600.0
    assert replica.seats() == 4 and [replica.reads(size) for size in (1, 2, 8)] == before
    assert replica.reads(4) == (65.0, 65.0)


def test_whether_any_newer_answer_is_coming_to_say_what_a_size_takes(replica, clock):
    """`aged`: ten minutes after the last of the requests a size is timed by - of any size, for one served too few
    times, which is timed by the server's handling of them all - and never on a replica that has served none."""
    def aged() -> dict:
        return {size: replica.served.aged(size) for size in FORWARD_MS}

    replica.run(4)
    assert aged() == {1: False, 2: False, 4: False, 8: False}
    clock[0] += TEN_MINUTES + 1.0
    assert aged() == {1: True, 2: True, 4: True, 8: True}
    replica.run(2)
    assert aged() == {1: True, 2: False, 4: False, 8: False}          # 4: its four answers are too few to time it by
    clock[0] += TEN_MINUTES + 1.0
    assert aged() == {1: True, 2: True, 4: True, 8: True}
    assert not slack.Served().aged(1)


# ── the forward passes alone ────────────────────────────────────────────────────────────────────────────────────────

def _forwards(timed: dict, ran: dict) -> slack.Table:
    """Each size of `timed` timed ten times, then those of `ran` run by the server: {size: how long each took}."""
    table = slack.Table()
    for size, ms in timed.items():
        for _ in range(slack.RUNS):
            table.add(size, ms)
    for size, runs in ran.items():
        for ms in runs:
            table.ran(size, ms)
    return table


def _row(p50: float, p90: float, p95: float, n: int) -> dict:
    return {"p50": p50, "p90": p90, "p95": p95, "n": n}


def test_a_table_lets_a_sizes_slow_runs_go_ten_minutes_after_its_last_one(clock):
    table = _forwards({4: 60.0}, {4: [60.0, 260.0, 260.0]})
    clock[0] += TEN_MINUTES
    assert table.as_dict() == {"4": _row(60.0, 260.0, 260.0, 13)} and table.p90(4) == 260.0
    clock[0] += 1.0
    assert table.as_dict() == {"4": _row(60.0, 60.0, 60.0, 11)} and table.p90(4) == 60.0
    assert table.sizes() == [4] and table.p90(8) == 120.0             # past the largest: from the same runs
    table.ran(4, 260.0)                                               # slow again: the first slow run of these twelve
    assert table.as_dict() == {"4": _row(60.0, 60.0, 260.0, 12)}


def test_a_size_whose_every_run_was_slow_goes_back_to_its_timed_ones(clock):
    """Its timed runs long pushed out of its latest: they are kept by themselves."""
    table = _forwards({4: 60.0}, {4: [64.0] * slack.WINDOW})
    assert table.as_dict() == {"4": _row(64.0, 64.0, 64.0, slack.WINDOW)}
    clock[0] += TEN_MINUTES + 1.0
    assert table.as_dict() == {"4": _row(60.0, 60.0, 60.0, slack.RUNS)}


@pytest.mark.parametrize("ms", [58.0, 63.0])
def test_a_size_run_no_more_than_a_little_slower_than_it_was_timed_is_read_as_ever(clock, ms):
    table = _forwards({4: 60.0}, {4: [ms] * slack.WINDOW})
    was = table.as_dict()
    assert was == {"4": _row(ms, ms, ms, slack.WINDOW)}
    clock[0] += TEN_MINUTES + 1.0
    assert table.as_dict() == was


def test_a_size_run_and_never_timed_goes_back_to_the_timed_size_above_it(clock):
    """A batch of 3, which no list has, is timed as one of 4 until it is run, and again once its slow runs are old; one
    with no timed size above it is all that is known of its size."""
    table = _forwards({4: 60.0}, {3: [260.0], 8: [300.0]})
    assert (table.p90(3), table.p90(8)) == (260.0, 300.0)
    clock[0] += TEN_MINUTES + 1.0
    assert (table.p50(3), table.p90(3), table.p50(8), table.p90(8)) == (60.0, 60.0, 300.0, 300.0)


def test_a_table_taken_again_at_each_size_timed_keeps_what_the_server_ran_between_them(clock):
    """A server whose larger sizes are timed as it serves takes that timing again at each: its slow runs of a size
    count for ten minutes from its last one, not for good, nor again at the next take."""
    timing, held = _forwards({4: 60.0}, {}), slack.Table()
    held.take(timing)
    held.ran(4, 260.0)
    held.ran(4, 260.0)
    for _ in range(slack.RUNS):
        timing.add(8, 90.0)
    held.take(timing)
    assert (held.p90(4), held.p90(8)) == (260.0, 90.0)
    clock[0] += TEN_MINUTES + 1.0
    assert held.as_dict() == {"4": _row(60.0, 60.0, 60.0, 10), "8": _row(90.0, 90.0, 90.0, 10)}
    held.ran(4, 61.0)
    held.take(timing)
    assert held.as_dict() == {"4": _row(60.0, 60.0, 61.0, 11), "8": _row(90.0, 90.0, 90.0, 10)}


def test_a_table_taken_from_another_and_a_size_dropped_carry_their_timed_runs(clock):
    held = slack.Table()
    held.take(_forwards({4: 60.0}, {4: [260.0] * slack.WINDOW}))
    assert held.p90(4) == 260.0
    clock[0] += TEN_MINUTES + 1.0
    assert held.p90(4) == 60.0
    held.drop(4)
    assert held.sizes() == [] and held.p90(4) is None and held.as_dict() == {}
    held.ran(4, 70.0)
    assert held.as_dict() == {"4": _row(70.0, 70.0, 70.0, 1)}
    clock[0] += TEN_MINUTES + 1.0
    assert held.p90(4) == 70.0                                        # nothing timed is left to go back to
