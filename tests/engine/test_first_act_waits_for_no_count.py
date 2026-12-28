# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
How long a robot waits for `sequence serve` to count how many more robots it has room for (engine/serve.py
_Fleet.admit). A server is started for real, as its owner starts one, with a policy whose batches take what GR00T
N1.7's take on an L4:
  the first robot, which any server seats, has its first act answered as soon as its later ones;
  a second is told there is a seat, and answered, in seconds, while the first goes on asking, none of its acts late.
And of the server's robots (_Fleet) alone, with times of its batches made up:
  who is seated, who is refused and the seats counted are what counting them all at each robot's first act gave;
  the first robot asks nothing of the clock the count runs, another only whether it and those seated fit;
  one that comes while the seats are counted waits for one question of the count at most, and told there is a seat, for
  none as it acts;
  all of that where its policy reads every frame its robots send, too, whose time the seats are counted by.

    python -m pytest -q tests/engine/test_first_act_waits_for_no_count.py
"""
from __future__ import annotations

import asyncio
import os
import random
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs the contract

import sequence_ai  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from sequence_ai.engine import slack  # noqa: E402

# timed on an L4, in s
GROOT = {1: 0.0875, 2: 0.1274, 4: 0.2564, 8: 0.5084, 16: 1.0}
POLICY = f"""
import time
import numpy as np
import sequence_ai

TOOK = {GROOT!r}


@sequence_ai.policy(name="as-long-as-groot-user", hz=15, action_chunk_valid_len=40, action_chunk_replan_at=15)
class AsLongAsGrootUser:
    @sequence_ai.sample
    def sample_user(self):
        return [("observe", {{"q": [0.0] * 7}}), ("act",)]

    @sequence_ai.concurrent(sizes=[1, 2, 4, 8, 16], collate=False)
    @sequence_ai.infer
    def infer_user(self, obs):
        time.sleep(TOOK[min(n for n in TOOK if n >= len(obs))])
        return [{{"actions": np.zeros((40, 8))}} for _ in obs]
"""
SEEN = {"q": [0.1] * 7}
# acts the first robot has had answered before the second comes: past slack.SERVED_MIN, from which a server times a
# batch by what its batches took and no longer by its warm-up, so nothing counted as it started is of use any more
SERVED = 12


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """The address of a `sequence serve` of the policy above, once it says it is ready."""
    folder = tmp_path_factory.mktemp("policy")
    (folder / "policy.py").write_text(textwrap.dedent(POLICY))
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    said = folder / "said.txt"
    with open(said, "w") as out:
        server = subprocess.Popen([sys.executable, "-c", "from seq.cli import main; main()", "serve", ".", "--host",
                                   "127.0.0.1", "--token", "", "--port", str(port)], cwd=folder, stdout=out,
                                  stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        until = time.monotonic() + 180
        while " ready\n" not in said.read_text().replace("\r", ""):
            assert server.poll() is None and time.monotonic() < until, said.read_text()[-2000:]
            time.sleep(0.2)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()


def _timed(call):
    began = time.monotonic()
    try:
        call()
        return round(time.monotonic() - began, 2)
    except sequence_ai.SequencesError as e:
        return f"{type(e).__name__} after {time.monotonic() - began:.0f} s: {' '.join(str(e).split())[:160]}"


def test_no_robot_waits_for_the_server_to_count_the_room_it_has_left(served):
    took, first_goes_on, stop = {}, [], threading.Event()
    with sequence_ai.connect(served, startup_timeout_s=60, timeout_s=60) as first:
        first.wait_until_ready()
        first.observe(SEEN)
        took["the first robot's first act"] = _timed(first.act)
        first.observe(SEEN)
        took["its second"] = _timed(first.act)
        for _ in range(SERVED):
            first.observe(SEEN)
            first.act()

        def goes_on():
            while not first_goes_on or not stop.wait(0.9):
                first.observe(SEEN)
                first_goes_on.append(_timed(first.act))

        going = threading.Thread(target=goes_on, daemon=True)
        going.start()
        came = []

        def comes():
            came.append(sequence_ai.connect(served, startup_timeout_s=60, timeout_s=60).__enter__())
            came[0].wait_until_ready()

        try:
            took["the second robot connected"] = _timed(comes)
            if isinstance(took["the second robot connected"], float):
                came[0].observe(SEEN)
                took["its first act"] = _timed(came[0].act)
        finally:
            stop.set()
            going.join(70)
            for second in came:
                second.close()
    slowest = max(first_goes_on, key=lambda s: s if isinstance(s, float) else 1e9)
    took["the first robot's acts meanwhile, the slowest"] = slowest
    late = {what: s for what, s in took.items() if not isinstance(s, float) or s > 3.0}
    assert not late, "; ".join(f"{what}: {s}" for what, s in took.items())


@pytest.mark.skipif(os.name == "nt", reason="stopped by a signal")
@pytest.mark.parametrize("sig, ends", [("SIGINT", 0), ("SIGTERM", -signal.SIGTERM)], ids=["ctrl-c", "sigterm"])
def test_a_server_told_to_stop_as_it_counts_its_seats_stops(sig, ends):
    """Once a robot is seated: its policy is shut down first, and nothing waits for the count to end."""
    program = textwrap.dedent(f"""
        import signal, threading, time
        import sequence_ai
        from sequence_ai.engine import serve as serving

        really, seated = serving._count, threading.Event()

        def count(seating, robots):
            if not seated.is_set():
                return really(seating, robots)
            print("counting", flush=True)
            threading.Timer(0.5, signal.raise_signal, [signal.{sig}]).start()
            time.sleep(30)

        def robot():
            with sequence_ai.connect("http://127.0.0.1:" + str(port), startup_timeout_s=60) as policy:
                policy.wait_until_ready()
                policy.observe({{"x": 1}})
                policy.act()
                seated.set()
                time.sleep(60)

        def down():
            print("saved", flush=True)

        import socket
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        serving._count, serving.COMING_S = count, 1.0
        threading.Thread(target=robot, daemon=True).start()
        serving.serve(lambda observations: [[[0.0]] * 10 for _ in observations], host="127.0.0.1", port=port, token="",
                      batch=[1, 2, 4], example={{"x": 1}}, hz=20, action_chunk_valid_len=10, shutdown=down)
        print("returned", flush=True)
    """)
    began = time.monotonic()
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False)
    took = time.monotonic() - began
    said = ["counting", "returned" if sig == "SIGINT" else "saved"]
    assert (done.returncode, done.stdout.splitlines()) == (ends, said), done.stderr[-3000:]
    assert took < 25, (took, done.stderr[-3000:])


# ── the robots a server seats, and the seats it counts, alone ────────────────────────────────────────────────────────
@pytest.fixture
def clock(monkeypatch):
    """The clock a count runs, from 8 starts and not 128 and with no other test's verdicts kept: whether two ways of
    asking it agree is said 16 times sooner. The seats are counted as soon as a robot is seated."""
    monkeypatch.setattr(slack, "CLOCK_STARTS", 8)
    monkeypatch.setattr(slack, "_CLOCKED", {})
    monkeypatch.setattr(serving, "COMING_S", 0.0)
    return monkeypatch


def _fleet(took: dict, *, wait_s=None, frame_ms=None) -> "serving._Fleet":
    """The robots of a server whose batch of n took `took[n]` ms each time it was timed, its robots at 15 Hz with 25 of
    each answer's 40 steps left as they ask for the next - and a frame of theirs `frame_ms`, where it reads each."""
    fleet = serving._Fleet(slack.playback(15, 40, 15, wait_s), {"hz": 15, "action_chunk_valid_len": 40,
                                                              "action_chunk_replan_at": 15}, sorted(took))
    for n, ms in took.items():
        for _ in range(slack.RUNS):
            fleet.table.add(n, ms)
    fleet.timed(frame_ms)
    return fleet


def _slower(fleet, took: dict) -> None:
    """Its batches take `took` from here on, in ms."""
    for n, ms in took.items():
        for _ in range(slack.WINDOW):
            fleet.table.ran(n, ms)


def _asked(clock, takes_s: float = 0.0) -> list:
    """Each question the clock is run for from here on, by the round trips of its robots: none whose verdict is kept."""
    asked, really = [], slack.in_time

    def in_time(table, play, outsides_ms, **how):
        kept = len(slack._CLOCKED)
        said = really(table, play, outsides_ms, **how)
        if len(slack._CLOCKED) > kept:
            time.sleep(takes_s)
            asked.append(tuple(outsides_ms))
        return said

    clock.setattr(slack, "in_time", in_time)
    return asked


def _as_before(seating, robots: list, new: tuple, most: int) -> tuple:
    """(whether `new` was seated beside `robots`, the seats) where a first act counted them all, as serve() did."""
    seats, over = seating.seat(robots)
    if len(robots) >= most:
        return False, seats
    _, beside = seating.seat(robots + [new])
    return new[0] not in beside and not set(beside) - set(over) - {new[0]}, seats


@pytest.mark.parametrize("frames_ms", [(None,), (0.5, 3.0, 8.0, 15.0, 30.0)], ids=["the newest", "every frame"])
def test_who_is_seated_and_the_seats_counted_are_those_of_a_count_at_each_first_act(clock, frames_ms):
    said = random.Random(1978)
    seated = refused = 0

    async def go():
        nonlocal seated, refused
        for _ in range(30):
            sizes, ms, took = said.choice(([1, 2], [1, 2, 4], [1, 2, 3, 5], [2, 4])), said.uniform(20, 420), {}
            for n in sizes:
                took[n], ms = ms, ms * said.uniform(1.0, 1.9)
            fleet = _fleet(took, frame_ms=said.choice(frames_ms))
            try:
                for i in range(sizes[-1] + 1):
                    if said.random() < 0.3:
                        took = {n: ms * 1.3 for n, ms in took.items()}
                        _slower(fleet, took)
                    seating = fleet._with_frames(fleet._share_now())
                    new = (f"r{i}", said.choice((None, 5, 30, 100, 100, 240, 600)))
                    robots = [(name, seat.outside) for name, seat in fleet.seats.items()]
                    fits, _ = _as_before(seating, robots, new, sizes[-1])
                    why = await fleet.admit(*new)
                    assert (why is None) == fits, (took, robots, new, why)
                    seated, refused = seated + fits, refused + (not fits)
                    if fleet._counting is not None:
                        await fleet._counting
                    now = [(name, seat.outside) for name, seat in fleet.seats.items()]
                    seats, _ = seating.seat(now)
                    if fits:
                        assert fleet.capacity == seats, (took, now)
                    assert (fleet.capacity > len(now)) == (seats > len(now)), (took, now)      # whether one is free
                    for name in list(fleet.seats):
                        fleet.done(name)
            finally:
                fleet.close()

    asyncio.run(go())
    assert min(seated, refused) > 30, (seated, refused)                # both were tried


def test_a_robot_that_fits_is_seated_beside_one_no_longer_answered_in_time(clock):
    """That one is late with it or without it, as the batches take four times as long as when it was seated."""
    async def go():
        fleet = _fleet({1: 60.0, 2: 80.0, 4: 120.0})
        try:
            for robot in (("near", 20), ("far", 1200)):
                assert await fleet.admit(*robot) is None
            _slower(fleet, {1: 240.0, 2: 320.0, 4: 480.0})
            seated, new = fleet._seated(), ("new", 20)
            assert fleet.seating.seat(seated)[1] == ["far"] and _as_before(fleet.seating, seated, new, 4)[0]
            return await fleet.admit(*new)
        finally:
            fleet.close()

    assert asyncio.run(go()) is None


def test_the_first_robot_asks_nothing_of_the_clock_and_a_second_whether_the_two_fit(clock):
    asked = _asked(clock)

    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()})
        try:
            assert await fleet.admit("first", 20) is None
            alone = list(asked)
            await fleet._counting
            counted, asked[:] = len(asked), []
            for n in GROOT:                             # its batches take longer now: no verdict kept is of use
                for _ in range(slack.SERVED_MIN):
                    fleet.served.add(n, GROOT[n] * 1300.0, GROOT[n] * 1280.0)
            assert await fleet.admit("second", 40) is None
            return alone, counted, list(asked)
        finally:
            fleet.close()

    alone, counted, second = asyncio.run(go())
    assert alone == [] and counted > 0
    assert second == [(20, 40)]


def test_a_robot_that_comes_while_the_seats_are_counted_waits_for_one_question_of_the_count(clock, caplog):
    asked = _asked(clock, takes_s=0.05)
    caplog.set_level("INFO", logger="sequence_ai.serve")

    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()})
        try:
            await fleet.admit("first", 20)
            while len(asked) < 2:
                await asyncio.sleep(0.005)
            came = len(asked)
            assert await fleet.admit("second", 40) is None
            before = asked[came:].index((20, 40))                       # asked since it came, ahead of its own
            await fleet._counting
            without = [trips for trips in asked[came + before:] if 40 not in trips]
            return before, len(without), fleet.capacity, fleet.seating.seat(fleet._seated())[0]
        finally:
            fleet.close()

    before, without, seats, counted = asyncio.run(go())
    assert before <= 1
    assert without <= 1 and seats == counted                            # begun again with the second robot seated
    said = [record.getMessage() for record in caplog.records if record.getMessage().endswith(" seats")]
    assert said == [f"2 seated, {seats} seats"]                         # and nothing said of the one begun before it


def test_a_robot_that_leaves_while_the_seats_are_counted_is_none_of_those_they_are_counted_for(clock):
    asked = _asked(clock, takes_s=0.02)

    async def go():
        fleet = _fleet({1: 90.0, 2: 130.0, 4: 260.0})
        try:
            await fleet.admit("near", 20)
            await fleet._counting
            await fleet.admit("far", 1200)
            fleet.done("far")
            with_it, _ = fleet.seating.seat(fleet._seated())
            asked.clear()
            clock.setattr(slack, "_CLOCKED", {})
            while not asked:
                await asyncio.sleep(0.005)
            fleet.opened("far")
            fleet.closed("far")
            await fleet._counting
            return with_it, fleet.capacity, fleet.seating.seat(fleet._seated())[0]
        finally:
            fleet.close()

    with_it, seats, counted = asyncio.run(go())
    assert with_it < seats == counted


def test_a_robot_told_there_is_a_seat_finds_nothing_being_counted_as_it_acts(clock):
    asked = _asked(clock, takes_s=0.02)

    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()})
        try:
            await fleet.admit("first", 20)
            while len(asked) < 2:
                await asyncio.sleep(0.005)
            clock.setattr(serving, "COMING_S", 60.0)                    # longer than this takes on a busy machine
            assert await fleet.admit("second", 40, look=True) is None   # its ready poll
            told = len(asked)
            await asyncio.sleep(0.3)
            waited = len(asked)
            assert await fleet.admit("second", 40) is None
            acted = len(asked)
            await asyncio.sleep(0.3)
            return told, waited, acted, len(asked)
        finally:
            fleet.close()

    told, waited, acted, after = asyncio.run(go())
    assert told == waited == acted == after                             # what it asked as it was told is kept


def test_a_robot_with_no_seat_that_asks_again_and_again_does_not_keep_the_seats_from_being_counted(clock):
    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()})
        try:
            clock.setattr(serving, "COMING_S", 0.5)
            await fleet.admit("first", 20)
            until = time.monotonic() + 60
            while not fleet._counting.done() and time.monotonic() < until:
                assert await fleet.admit("too far", 1650, look=True) is not None
                await asyncio.sleep(0.1)
            return fleet._counting.done()
        finally:
            fleet.close()

    assert asyncio.run(go())


def test_a_robot_refused_says_there_is_no_seat_free_for_the_next(clock):
    """Its frames wait for those of the robots seated while there is none (_Fleet.turn), and it asks again and again:
    the seats counted before may have been more, by batches that take longer since."""
    async def go():
        fleet = _fleet({1: 90.0, 2: 130.0, 4: 260.0}, frame_ms=16.0)
        try:
            clock.setattr(serving, "COMING_S", 60.0)                    # the seats are not counted again here
            fleet.capacity = 4
            said = [await fleet.admit(f"r{i}", 20) for i in range(4)]
            return said, fleet.capacity, fleet._waits("r3"), fleet._waits("r0")
        finally:
            fleet.close()

    said, seats, waits, seated = asyncio.run(go())
    taken = said.index(next(why for why in said if why))
    assert 0 < taken < 4 and "no time for another robot" in said[taken], said
    assert (seats, waits, seated) == (taken, True, False)

    async def too_far():
        fleet = _fleet({1: 90.0, 2: 130.0, 4: 260.0})
        try:
            clock.setattr(serving, "COMING_S", 60.0)
            fleet.capacity = 3
            await fleet.admit("near", 20)
            return await fleet.admit("far", 1650), fleet.capacity, len(fleet.seats)
        finally:
            fleet.close()

    why, seats, robots = asyncio.run(too_far())
    assert why and (seats, robots) == (3, 1)                            # none for it, and as many as before for others


def test_seats_are_counted_by_what_the_frames_take_as_that_moves_one_count_at_a_time(clock):
    asked = _asked(clock, takes_s=0.01)

    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()}, frame_ms=0.1)
        try:
            await fleet.admit("first", 20)
            while len(asked) < 2:
                await asyncio.sleep(0.005)
            counting = fleet._counting
            fleet.frames.timed_ms = 20.0                                # 30% of the GPU for each robot's
            for _ in range(5):
                fleet.read(time.perf_counter(), 20.0)
            assert fleet._counting is counting
            await counting
            return fleet.capacity, fleet._with_frames(fleet._share_now()).seat(fleet._seated())[0]
        finally:
            fleet.close()

    seats, counted = asyncio.run(go())
    assert seats == counted < 4


def test_seats_counted_as_a_batch_grows_slower_are_those_of_when_the_count_began(clock):
    asked = _asked(clock, takes_s=0.01)

    async def go():
        fleet = _fleet({n: s * 1000.0 for n, s in GROOT.items()})
        try:
            began = fleet.seating.seat([("first", 20)])[0]
            clock.setattr(slack, "_CLOCKED", {})
            asked.clear()
            await fleet.admit("first", 20)
            while len(asked) < 2:
                await asyncio.sleep(0.005)
            for _ in range(slack.SERVED_MIN):
                fleet.served.add(1, 900.0, 890.0)
            await fleet._counting
            return began, fleet.capacity, len(asked)
        finally:
            fleet.close()

    began, seats, questions = asyncio.run(go())
    assert seats == began > 2 and questions < 16                        # one for each robot more


def test_a_policy_that_says_how_long_its_robots_wait_has_its_seats_counted_at_their_first_act(clock):
    """A first act's batch waits for a robot that may still take a seat there (Aligner.hold_s)."""
    async def go():
        fleet = _fleet({1: 90.0, 2: 130.0, 4: 260.0}, wait_s=0.8)
        try:
            for i in range(3):
                robots = [(name, seat.outside) for name, seat in fleet.seats.items()]
                assert await fleet.admit(f"r{i}", 20) is None
                assert fleet.capacity == fleet.seating.seat(robots)[0] and fleet._counting is None
        finally:
            fleet.close()

    asyncio.run(go())


def test_the_seats_counted_again_for_a_policy_that_says_how_long_its_robots_wait_are_all_it_has(clock):
    """Seven of its robots do not fit where eight do: asked about one more at a time, the count would end at six."""
    async def go():
        fleet = _fleet({1: 340, 8: 357}, wait_s=0.8, frame_ms=1.0)
        try:
            all_, _ = await fleet.count([])
            fleet._count_again()
            await fleet._counting
            return all_, fleet.capacity
        finally:
            fleet.close()

    assert asyncio.run(go()) == (8, 8)


@pytest.mark.parametrize("frame_ms", [None, 12.0], ids=["the newest", "every frame"])
def test_a_seating_of_as_many_robots_as_it_is_given_says_the_same_ones_are_over_and_asks_of_none_to_come(
        clock, frame_ms):
    said, asked = random.Random(7), _asked(clock)
    for _ in range(30):
        took, ms = {}, said.uniform(20, 300)
        for n in (1, 2, 4):
            took[n], ms = ms, ms * said.uniform(1.0, 1.9)
        fleet = _fleet(took, frame_ms=frame_ms)
        seating = fleet._with_frames(fleet._share_now())
        robots = [(f"r{i}", said.choice((None, 5, 60, 100, 240, 600))) for i in range(said.randint(1, 4))]
        seats, over = seating.seat(robots)
        clock.setattr(slack, "_CLOCKED", {})
        asked.clear()
        fewer, said_over = seating.at_most(len(robots)).seat(robots)
        assert said_over == over and fewer == min(seats, len(robots))
        assert all(len(trips) <= len(robots) for trips in asked)
        assert seating.slower(1.0).seat(robots) == (seats, over)        # the times as they are, kept as they are
