# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What robots' frames take of a replica, and how many robots that leaves it time for (sequence_ai/engine/frames.py): how
many a robot sends a second and what one takes, as they come and are read - with a line that was down, a robot that
rests and a machine held up for a second counted as none of it - and the seats beside them.

    python -m pytest -q tests/engine/test_frames.py
"""
from __future__ import annotations

import sys
import types

import pytest

from sequence_ai.engine import frames, slack

BATCHES = {1: 30.0, 2: 34.0, 4: 42.0}                    # ms a batch of so many
HOW = {"sizes": [1, 2, 4], "cycle_ms": 25 / 30 * 1000.0, "step_ms": 1000.0 / 30}      # 30 Hz, asked for at step 25 ...
BUFFER_MS = 25 / 30 * 1000.0                             # ... of 50


def _table(ms: dict = BATCHES, frame_ms: float = 0.0) -> slack.Table:
    """Batches timed ten times each, `frame_ms` for the frame ahead of each act in the same call."""
    table = slack.Table()
    for size, took in ms.items():
        for _ in range(slack.RUNS):
            table.add(size, took + size * frame_ms)
    return table


def _seating(frame_ms: float, per_s: float = 30.0, wait_ms: float | None = None, **more) -> slack.Seating:
    how = {**HOW, "wait_ms": wait_ms}
    ahead = frames.FrameTime(frame_ms, {size: size * frame_ms for size in BATCHES})
    table = _table(frame_ms=frame_ms)
    return frames.seating(slack.Seating(table, BUFFER_MS, **how), frames.frames_share(frame_ms, per_s),
                          frames.acts_alone(table, ahead.acts_ms), BUFFER_MS, **how, **more)


# ── the seats beside them ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("frame_ms, robots", [(0.1, 4), (3.0, 4), (8.0, 3), (12.0, 2), (40.0, 1)])
def test_a_replica_seats_as_many_robots_as_their_frames_leave_it_time_for(frame_ms, robots):
    """30 frames a second of each: four robots' are 1.2% of it at 0.1 ms each, and 96% at 8."""
    assert _seating(frame_ms).seat([]) == (robots, [])


def test_fewer_frames_a_second_leave_time_for_more_robots():
    assert [_seating(8.0, per_s).seat([])[0] for per_s in (60.0, 30.0, 10.0)] == [1, 3, 4]


def test_the_robots_nearest_are_seated_and_the_furthest_is_the_one_over():
    three = [("near", 10.0), ("far", 90.0), ("nearer", 5.0)]
    assert _seating(8.0).seat(three) == (3, [])
    assert _seating(11.5).seat(three) == (2, ["far"])
    assert _seating(10.0).seat(three) == (2, ["far"])             # 90% of it for three robots' frames, and 6% for acts
    assert _seating(10.0, most=frames.FRAMES_OVER).seat(three) == (3, [])        # ... which those there keep seats at


def test_where_a_wait_is_set_its_batches_are_left_what_the_frames_do_not_take():
    assert _seating(0.1, wait_ms=1500.0).seat([])[0] == 4 and _seating(8.0, wait_ms=1500.0).seat([])[0] == 3


def test_with_no_frame_to_count_the_seating_is_its_batches_own():
    batches = slack.Seating(_table(), BUFFER_MS, **HOW)
    assert frames.seating(batches, 0.0, _table(), BUFFER_MS, **HOW) is batches


def test_it_says_whether_it_keeps_up_with_one_robot_which_it_seats_all_the_same():
    kept, frames_alone, with_its_acts = _seating(12.0), _seating(40.0), _seating(32.5)
    assert [s.seat([])[0] for s in (kept, frames_alone, with_its_acts)] == [2, 1, 1]
    assert [s.keeps_up(1) for s in (kept, frames_alone, with_its_acts)] == [True, False, False]     # 97.5% and 3.6%
    assert _seating(31.0).keeps_up(1)                                                               # 93% and 3.6%


def test_a_free_seat_is_counted_with_the_margin_its_batches_have():
    """Seating.seat_banded: the frames' part stays as it is while the batches are taken a little longer."""
    for frame_ms in (3.0, 8.0, 12.0):
        assert _seating(frame_ms).seat_banded([])[0] == _seating(frame_ms).seat([])[0]
    assert _seating(8.0).fit(None) == slack.Seating(_table(frame_ms=8.0), BUFFER_MS, **HOW).fit(None)


def test_how_much_its_batches_fill_is_counted_once_and_kept_beside_the_clocks_verdicts(monkeypatch):
    play, asked, run = slack._played(BUFFER_MS, HOW["cycle_ms"], HOW["step_ms"]), [], slack.on_a_clock
    monkeypatch.setattr(slack, "on_a_clock", lambda *a, **k: asked.append(1) or run(*a, **k))
    table = _table({1: 31.0, 2: 35.0, 4: 43.0})
    first = frames.usual_load(table, play, 3, sizes=[1, 2, 4])
    assert 0.04 < first < 0.12 and len(asked) == frames.LOAD_STARTS
    assert frames.usual_load(table, play, 3, sizes=[1, 2, 4]) == first and len(asked) == frames.LOAD_STARTS
    with slack.kept_only():
        assert frames.usual_load(table, play, 3, sizes=[1, 2, 4]) == first
        with pytest.raises(slack.NotKept):
            frames.usual_load(table, play, 2, sizes=[1, 2, 4])


# ── how many a robot sends ──────────────────────────────────────────────────────────────────────────────────────────
def _sends(of: frames.FrameTime, since_s: float, until_s: float, *per_s: float) -> None:
    """Robots r1, r2, ... each sending as many frames a second."""
    at = sorted((since_s + n / hz + i * 0.001, f"r{i + 1}") for i, hz in enumerate(per_s)
                for n in range(round((until_s - since_s) * hz)))
    for when, robot in at:
        of.came(robot, 1, when)


def test_a_robot_sends_one_a_control_step_until_its_frames_were_counted():
    of = frames.FrameTime(8.0)
    _sends(of, 0.0, 9.0, 10.0)
    assert (of.per_s(30.0, 9.0), of.share(30.0, 9.0)) == (30.0, pytest.approx(0.24))
    _sends(of, 9.0, 12.0, 10.0)
    assert (of.per_s(30.0, 12.0), of.share(30.0, 12.0)) == (pytest.approx(10.0), pytest.approx(0.08))


def test_frames_kept_while_a_line_was_down_and_sent_at_once_are_none_it_sends_as_it_moves():
    of = frames.FrameTime(8.0)
    _sends(of, 0.0, 30.0, 20.0, 20.0)
    of.came("r1", 400, 30.5)
    _sends(of, 31.0, 38.0, 60.0, 20.0)
    assert of.per_s(30.0, 38.0) == pytest.approx(20.0, abs=0.1)


def test_more_of_them_count_once_they_have_come_for_10_s_and_fewer_once_for_10_minutes():
    of = frames.FrameTime(8.0)
    _sends(of, 0.0, 40.0, 10.0)
    _sends(of, 40.0, 48.0, 25.0)
    assert of.per_s(30.0, 48.0) == pytest.approx(10.0, abs=0.1)
    _sends(of, 48.0, 53.0, 25.0)
    assert of.per_s(30.0, 53.0) == pytest.approx(25.0, abs=0.1)
    _sends(of, 53.0, 600.0, 5.0)
    assert of.per_s(30.0, 600.0) == pytest.approx(25.0, abs=0.1)
    _sends(of, 600.0, 680.0, 5.0)
    assert of.per_s(30.0, 680.0) == pytest.approx(5.0, abs=0.1)


def test_a_robot_that_rests_and_one_that_sends_less_than_one_a_second():
    of = frames.FrameTime(100.0)
    _sends(of, 0.0, 30.0, 10.0, 10.0, 10.0)
    _sends(of, 30.0, 700.0, 10.0)                        # two of the three rest, past what their first 30 s stand for
    assert of.per_s(30.0, 700.0) == pytest.approx(10.0, abs=0.1)
    _sends(of, 900.0, 915.0, 10.0, 10.0, 10.0)
    assert of.per_s(30.0, 915.0) == pytest.approx(10.0, abs=0.1)
    slow = frames.FrameTime(1000.0)
    _sends(slow, 0.0, 40.0, 0.5)
    assert slow.per_s(30.0, 40.0) == pytest.approx(0.5, abs=0.06)


def test_one_that_left_is_no_robot_that_sends_nothing():
    of = frames.FrameTime(8.0)
    _sends(of, 0.0, 20.0, 10.0, 10.0)
    of.left("r1")
    of.left("r1")
    of.left("nobody")
    _sends(of, 20.0, 45.0, 0.0001, 10.0)
    assert of.counted(45.0) == {"per_s": 10.0, "counted_s": 44}
    of.left("r2")                                        # the last of them, and nobody for a while
    of.came("r3", 1, 300.0)
    of.came("r3", 1, 301.0)
    assert of.counted(301.0)["per_s"] == 10.0


def test_a_robot_that_connects_anew_for_each_episode_is_one_robot_all_along():
    """10 frames a second, under another name every 12 s: with the one just gone counted beside it, 5 of it once the ten
    minutes were over that its first seconds stood for."""
    of = frames.FrameTime(8.0)
    for n in range(10 * 780):
        of.came(f"r{n // 120}", 1, n / 10.0)
        if n % 120 == 119:
            of.left(f"r{n // 120}")
    assert of.per_s(30.0, 780.0) == pytest.approx(10.0, abs=0.1)


def test_it_says_how_many_they_send_and_over_how_many_seconds_of_theirs_it_counted_them():
    of = frames.FrameTime(8.0)
    _sends(of, 0.0, 10.0, 12.0)
    assert of.counted(10.0) is None
    _sends(of, 10.0, 31.0, 12.0)
    assert of.counted(31.0) == {"per_s": 12.0, "counted_s": 30}
    _sends(of, 200.0, 211.0, 12.0)                       # it rested, and the 10 s till that is seen count
    assert of.counted(211.0) == {"per_s": 12.0, "counted_s": 50}


def test_until_they_were_counted_as_many_come_as_a_server_before_it_counted():
    of = frames.FrameTime(8.0, None, 12.0)
    assert of.per_s(30.0, 0.0) == 12.0 and of.counted(0.0) is None
    _sends(of, 0.0, 12.0, 20.0)
    assert of.per_s(30.0, 12.0) == pytest.approx(20.0)


# ── what one takes ──────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_frame_takes_no_less_than_it_was_timed_at_and_longer_once_its_robots_do():
    """Its function returns before the GPU is done: 2 ms a frame, as its robots' are read."""
    of = frames.FrameTime(8.0)
    for n in range(20):
        of.ran(3, 6.0, float(n))
    assert of.ms(20.0) == 8.0
    of.ran(1, 900.0, 20.0)                               # one slow call says nothing
    assert of.ms(20.0) == 8.0
    for n in range(40):
        of.ran(2, 24.0, 21.0 + n)
    assert of.ms(61.0) == 12.0
    slow_at_first = frames.FrameTime(8.0)
    for n in range(frames.READINGS_MIN):
        slow_at_first.ran(1, 40.0, float(n))
    assert slow_at_first.ms(10.0) == 8.0
    unknown = frames.FrameTime()
    assert unknown.share(30.0, 0.0) == 0.0
    for n in range(11):
        unknown.ran(1, 5.0, float(n))
    assert unknown.share(30.0, 11.0) == pytest.approx(0.15)


def test_a_second_or_two_its_machine_was_held_up_makes_no_frame_slower_and_ten_do():
    """A robot sends 30 a second: its last 50 calls are under 2 s, and what they say would stand for 10 minutes."""
    of = frames.FrameTime(8.0)
    for n in range(2100):
        at = n / 30.0
        of.ran(1, 40.0 if 20.0 <= at < 22.0 or 50.0 <= at < 62.0 else 8.0, at)
        assert of.ms(at) == (8.0 if at < 60.0 else 40.0), at


def test_frames_of_which_one_in_eight_takes_long_count_for_all_they_take():
    """A model that reads its frames eight at a time: seven take 1 ms and the eighth 57, which fill as much of a
    replica as 8 ms each. By the middle one of a second's, four robots sat where there was time for three, and all of
    them stood still."""
    of, together = frames.FrameTime(1.0), frames.FrameTime(1.0)
    for n in range(90 * 21):
        of.ran(1, 57.0 if n % 8 == 7 else 1.0, n / 90.0)
        if n % 8 == 7:
            together.ran(8, 64.0, n / 90.0)
    assert of.ms(21.0) == pytest.approx(8.0, rel=0.1) and together.ms(21.0) == pytest.approx(8.0)
    assert (of.taken(1, 1.0), of.taken(1, 57.0)) == (1.0, 57.0)                # none left to the GPU by the seven
    assert (frames.FrameTime(8.0).taken(1, 1.0), frames.FrameTime().taken(1, 1.0)) == (8.0, 1.0)


def test_what_frames_take_is_their_calls_time_unless_it_returned_long_before_they_were_read():
    assert frames.taken_ms(3, 3.0, 8.0) == 24.0
    assert frames.taken_ms(3, 15.0, 8.0) == 15.0 and frames.taken_ms(3, 30.0, 8.0) == 30.0
    assert frames.taken_ms(3, 3.0, None) == 3.0          # nothing says what one takes


def test_frames_left_to_a_gpu_are_read_one_after_another_and_none_is_left_after_a_batch():
    left = frames.LeftToGpu()
    assert left.ms(9.0) == 0.0
    left.read(10.0, 8.0)
    left.read(10.001, 16.0)
    assert left.ms(10.002) == pytest.approx(22.0) and left.ms(10.003) == 0.0
    left.read(11.0, 8.0)
    assert (left.over_in(11.003), left.over_in(11.008 - 1e-9), left.over_in(12.0)) == (pytest.approx(0.005), 0.0, 0.0)
    assert left.ms(12.0) == 0.0


def test_the_acts_of_a_batch_take_what_is_left_of_it_without_its_frames():
    """Of those served once ten were; until then of the one timed, less its own frames."""
    of = frames.FrameTime(8.0, {1: 8.0, 2: 16.0})
    timed = _table(frame_ms=8.0)
    assert [frames.acts_alone(timed, of.acts_ms).p50(size) for size in (1, 2, 4)] == [30.0, 34.0, 74.0]
    for _ in range(frames.BATCHES_MIN - 1):
        of.batch(2, 47.0, 10.0)
    assert of.acts_ms(2, 50.0) == 34.0
    of.batch(2, 47.0, 10.0)
    assert of.acts_ms(2, 50.0) == 37.0


def test_the_acts_of_batches_that_take_one_of_two_times_count_by_both():
    """Two robots' acts take 144 or 186 ms, by which two share a batch: five of them fill a cycle by their sum,
    however few more took the one time than the other. A batch its machine held up for two seconds counts as the
    slowest but one."""
    of, by_the_middle = frames.FrameTime(2.0), frames.FrameTime(2.0)
    by_the_middle.typically = frames._middle
    for took in [144.0, 186.0] * 12 + [144.0]:
        for each in (of, by_the_middle):
            each.batch(2, took + 6.0, 6.0)
    assert of.acts_ms(2, 138.0) == pytest.approx((13 * 144.0 + 12 * 186.0) / 25)
    assert by_the_middle.acts_ms(2, 138.0) == 144.0
    of.batch(2, 2000.0, 6.0)
    assert of.acts_ms(2, 138.0) == pytest.approx((13 * 144.0 + 13 * 186.0) / 26)


# ── the GPU waited for ──────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cuda, begun, mps, waited", [
    (True, True, False, ["cuda:0", "cuda:1"]), (True, False, False, []), (False, False, True, ["mps"]),
    (False, False, False, [])], ids=["two GPUs", "a GPU nothing used yet", "a Mac's", "none"])
def test_it_waits_for_every_gpu_this_process_uses(monkeypatch, cuda, begun, mps, waited):
    asked = []
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda, is_initialized=lambda: begun, device_count=lambda: 2,
                                   synchronize=lambda card: asked.append(f"cuda:{card}")),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        mps=types.SimpleNamespace(synchronize=lambda: asked.append("mps")))
    jax = types.SimpleNamespace(live_arrays=lambda: ["an array"], block_until_ready=lambda live: asked.append(live))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    frames.settle()
    assert asked == waited
    asked.clear()
    monkeypatch.setitem(sys.modules, "jax", jax)
    frames.settle()
    assert asked == [*waited, ["an array"]]


def test_with_no_framework_loaded_there_is_nothing_to_wait_for(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    frames.settle()
