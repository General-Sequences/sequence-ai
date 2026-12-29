# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
serve() in front of robots whose policy reads every frame they send (@seq.observe): what those take of the GPU counts in
how many robots it seats (sequence_ai/engine/serve.py's _Fleet, by engine/frames.py) - as many as it says act and none
of them stands still, the next is refused with why and what to do about it, as its log says from the start - and one
robot's frames, sent all at once, hold up no other robot's act (engine/episodes.py).

Real robots on a real server, by the platform's own client; then fleets on a clock (tests/engine/_serve_on_a_clock.py),
where a GPU's 30 seconds are a tenth of one here, and the same on a busy machine.

    python -m pytest -q tests/engine/test_serve_frames.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import pathlib
import re
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("sequence_ai.base")         # `sequence serve` reads a policy's declarations with it

from sequence_ai.engine import serve as serving  # noqa: E402
from sequence_ai.engine.episodes import PolicyCopy  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402

POLICY = '''
import time
import numpy as np
import seq

ACT_S = {1: 0.030, 2: 0.034, 4: 0.042}


@seq.policy(name="frames_user", hz=30, action_chunk_valid_len=50, action_chunk_replan_at=25)
class FramesUser(seq.Policy):
    @seq.sample
    def sample(self) -> list:
        return [("observe", {"state": np.zeros(7)}), ("act",)]

    @seq.observe
    def see(self, obs, episode) -> None:
        time.sleep(0.012)

    @seq.concurrent(sizes=[1, 2, 4])
    @seq.infer
    def infer(self, episode: list) -> list:
        time.sleep(next(s for size, s in ACT_S.items() if size >= len(episode)))
        return [{"actions": [[0.0] * 7] * 50} for _ in episode]
'''
WHY = (r"Every frame is read on the GPU, [\d.]+ ms each and 30 a second from each robot, so one GPU keeps up with (\d) "
       r"robots?\. Send smaller frames or fewer of them to fit more on one\.")


HALT_S = 0.4              # a halt of this whole process of 0.5 s left each robot its next steps in time, one of 0.6 not


class _Robot(threading.Thread):
    """One robot of a fleet: its camera's 30 frames a second on this thread, its acts on another, one every 25 steps or
    as soon as the last is answered; then it closes. `stood_s`: how long it was out of steps before an answer came."""

    def __init__(self, url: str, seconds: float, begins: float) -> None:
        import sequence_ai

        super().__init__(daemon=True)
        self.policy, self.seconds, self.begins = sequence_ai.connect(url), seconds, begins
        self.stood_s, self.acts, self.raised = 0.0, 0, None

    def run(self) -> None:
        time.sleep(self.begins)
        acting = threading.Thread(target=self._acts, daemon=True)
        ends, n, began = time.perf_counter() + self.seconds, 0, time.perf_counter()
        try:
            self._see()
            acting.start()
            while time.perf_counter() < ends:
                n += 1
                time.sleep(max(0.0, began + n / 30.0 - time.perf_counter()))
                self._see()
        except Exception as e:  # noqa: BLE001 - the test's to say
            self.raised = e
        acting.join(30.0)
        self.policy.close()

    def _see(self) -> None:
        self.policy.observe({"state": [0.0] * 7})

    def _acts(self) -> None:
        ends, runs_out = time.perf_counter() + self.seconds - 0.2, None
        try:
            while time.perf_counter() < ends:
                asked = time.perf_counter()
                self.policy.act()
                now, self.acts = time.perf_counter(), self.acts + 1
                self.stood_s += 0.0 if runs_out is None else max(0.0, now - runs_out)
                runs_out = asked + 50 / 30.0
                time.sleep(max(0.0, asked + 25 / 30.0 - now))
        except Exception as e:  # noqa: BLE001
            self.raised = e


class _Halts(threading.Thread):
    """The longest that the machine ran nothing of this process, `most_s`. It looks a hundred times a second: what it
    was late by is a halt, but for what the process itself worked meanwhile - code of its own that lets no other thread
    run is no halt, and the robots that stand still for it are the test's to say."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.most_s, self._over = 0.0, threading.Event()

    def run(self) -> None:
        at, worked = time.perf_counter(), time.process_time()
        while not self._over.wait(0.01):
            now, work = time.perf_counter(), time.process_time()
            self.most_s = max(self.most_s, now - at - 0.01 - (work - worked))
            at, worked = now, work

    def __enter__(self) -> "_Halts":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self.join()


@pytest.fixture
def frames_user(tmp_path, monkeypatch):
    """POLICY's folder, built as `sequence serve` builds it, what it keeps on this machine in the test's own folder."""
    import importlib

    from seq import serve_local

    monkeypatch.setattr(importlib.import_module("sequence_ai.engine.kept"), "CACHE", tmp_path / "kept")
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "policy.py").write_text(POLICY)
    yield serve_local.build(tmp_path)
    sys.modules.pop("policy", None)


def test_as_many_robots_as_it_says_act_none_stands_still_and_the_next_is_told_why(frames_user):
    """30 frames a second, 12 ms each, are 36% of the GPU a robot: four of them were seated, by their acts alone, and
    from the third second on all four stood still. One more than it says it seats, all connected before any of them
    acts, as one program starts them: its act says why it has no seat, and its camera, left on, makes no other wait."""
    import sequence_ai
    from sequence_ai.errors import Unavailable

    app = App(frames_user.call, batch=frames_user.batch, example=frames_user.example, examples=frames_user.examples,
              copy=frames_user.copy, cuda_graphs=False, whole_graph=False, **frames_user.plays)
    took, read = [], app._plane.copy.on_read
    app._plane.copy.on_read = lambda began, ms: took.append(ms) or read(began, ms)
    server, sockets = serving._uvicorn(app, "warning"), serving._listen("127.0.0.1", 0)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    try:
        url = serving._url(sockets[0])
        with sequence_ai.connect(url) as first:
            first.wait_until_ready(60)
        seats = app._fleet.capacity
        fleet = [_Robot(url, 8.0, begins=0.1 * n) for n in range(seats + 1)]
        with _Halts() as halts:
            for robot in fleet:
                robot.start()
            for robot in fleet:
                robot.join(40.0)
        slow_ms = sorted(took)[len(took) * 3 // 4]
        if slow_ms > 14.0:
            pytest.skip(f"this machine's load stretched a frame of 12 ms to {slow_ms:.0f}: it is what stands still")
        if halts.most_s > HALT_S:
            pytest.skip(f"this machine ran nothing of this process for {halts.most_s:.1f} s: it is what stands still")
        assert seats == 2
        *seated, refused = sorted(fleet, key=lambda robot: -robot.acts)
        assert all(robot.raised is None and robot.acts >= 8 and robot.stood_s < 0.5 for robot in seated), [
            (robot.raised, robot.acts, robot.stood_s) for robot in fleet]
        assert isinstance(refused.raised, Unavailable) and refused.raised.details.get("reason") == "not_seated"
        said = re.search(WHY, str(refused.raised))
        assert said and int(said[1]) == seats, refused.raised
        assert ("Or serve this robot from another machine, or act again once one of them has stopped"
                in str(refused.raised))
    finally:
        server.should_exit = True
        thread.join(10)
        app.close()


# ── fleets on a clock ───────────────────────────────────────────────────────────────────────────────────────────────
def _on_a_clock(*fleets: dict) -> list:
    """What came of each fleet (_serve_on_a_clock.py), run as a process of its own."""
    here = pathlib.Path(__file__).resolve().parent
    ran = subprocess.run([sys.executable, str(here / "_serve_on_a_clock.py")], input=json.dumps(list(fleets)),
                         capture_output=True, text=True, timeout=300, cwd=here.parents[1])
    assert ran.returncode == 0, ran.stderr[-2000:]
    return [json.loads(line) for line in ran.stdout.splitlines()]


SLOW, QUICK = {"1": 120.0, "2": 138.0, "4": 168.0}, {"1": 10.0, "2": 11.0, "4": 13.0}


@pytest.mark.parametrize("lazy", [False, True], ids=["its function reads each", "its function leaves each to the GPU"])
def test_every_fleet_it_says_it_seats_is_seated_and_never_stands_still(lazy):
    fleets = [{"frame_ms": ms, "acts_ms": acts, "hz": hz, "valid": valid, "replan": replan, "lazy": lazy,
               "seconds": 12.0}
              for acts, hz, valid, replan, takes in (
                  ({"1": 30.0, "2": 34.0, "4": 42.0}, 30.0, 50, 25, (7.0, 8.0, 12.0)),
                  (SLOW, 15.0, 30, 15, (12.0, 25.0)), (QUICK, 50.0, 25, 10, (2.5, 5.0)))
              for ms in takes]
    out = _on_a_clock(*fleets)
    assert [one["seats"] for one in out] == [4, 3, 2, 4, 2, 4, 3]
    for fleet, one in zip(fleets, out):
        assert one["refused"] == [] and max(one["stood_s"]) == 0.0, (fleet, one)
        assert one["seats_after"] == one["seats"], (fleet, one)      # as it says once they were counted, too


def test_its_log_says_from_the_start_why_it_seats_no_more_and_nothing_where_its_frames_cost_no_robot():
    def of_frames(one: dict) -> list:
        return [line for line in one["said"] if "frame" in line[1]]

    three, four, none, newest = _on_a_clock({"seconds": 1.0}, {"frame_ms": 3.0, "seconds": 1.0},
                                            {"frame_ms": 31.5, "seconds": 1.0}, {"frame_ms": None, "seconds": 1.0})
    assert of_frames(three) == [["INFO", "Every frame is read on the GPU, 8 ms each and 30 a second from each robot, "
                                 "so one GPU keeps up with 3 robots. Send smaller frames or fewer of them to fit more "
                                 "on one."]]
    assert of_frames(four) == of_frames(newest) == [] and four["seats"] == newest["seats"] == 4
    assert four["counts_frames"] and not newest["counts_frames"]
    # 94.5% for its frames, and 3.6% for its acts: under all of it; one more ms a frame is past it
    assert none["seats"] == 1
    assert of_frames(none)[0][1].endswith("so one GPU keeps up with 1 robot. Send smaller frames or fewer of them to "
                                          "fit more on one.")
    past, = _on_a_clock({"frame_ms": 32.5, "seconds": 1.0, "robots": 2})
    said = ("Every frame is read on the GPU, 32.5 ms each and 30 a second from each robot, so one GPU does not keep up "
            "with even one robot. Send smaller frames or fewer of them.")
    assert past["seats"] == 1 and of_frames(past) == [["WARNING", said]]
    assert past["refused"][0].startswith(f"this server has no time for another robot beside the 1 robot it serves. "
                                         f"{said} Or serve this robot from another machine")


def test_a_robot_too_many_for_its_acts_is_told_of_those_and_not_of_its_frames():
    """One robot's act of 300 ms fills 6 in 10 of each half second, and a second's does not fit beside it: frames of 0.2
    ms are not why."""
    out, = _on_a_clock({"frame_ms": 0.2, "acts_ms": {"1": 300.0, "2": 460.0}, "valid": 45, "replan": 15,
                        "robots": 2, "seconds": 5.0})
    assert out["seats"] == 1 and len(out["refused"]) == 1 and "Every frame" not in out["refused"][0]
    assert "ms left of each answer" in out["refused"][0]


def test_frames_that_take_its_robots_longer_than_its_sample_are_counted_as_they_are_read():
    """Its sample's take 8 ms and theirs 12, as video that is decoded first: 108% of the GPU for the three it seated."""
    out, = _on_a_clock({"robots_ms": 12.0, "seconds": 14.0})
    assert out["seats"] == out["robots"] == 3 and out["seats_after"] == 2
    assert [message for level, message in out["said"] if level == "WARNING"] == [
        "this server serves 3 robots, more than it keeps up with. Every frame is read on the GPU, 12 ms each and 30 a "
        "second from each robot, so one GPU keeps up with 2 robots. Send smaller frames or fewer of them to fit more "
        "on one."]


def test_more_frames_than_its_policys_rate_are_counted_as_they_come_and_its_owner_is_told():
    """Its robots' cameras send 60 a second to a policy that steps at 30: three are seated by its rate, their frames
    are 144% of the GPU, and 10 s later it says so - and seats no more."""
    out, = _on_a_clock({"robots": 3, "camera_hz": 60.0, "seconds": 14.0})
    assert out["seats"] == 3 and out["refused"] == [] and out["seats_after"] == 1
    said = [message for level, message in out["said"] if level == "WARNING"]
    assert said == ["this server serves 3 robots, more than it keeps up with. Every frame is read on the GPU, 8 ms "
                    "each and 60 a second from each robot, so one GPU keeps up with 1 robot. Send smaller frames or "
                    "fewer of them to fit more on one."]
    fewer, a_few_more = _on_a_clock({"robots": 3, "camera_hz": 10.0, "seconds": 14.0},
                                    {"robots": 4, "frame_ms": 7.0, "camera_hz": 32.0, "seconds": 14.0})
    assert fewer["seats"] == 3 and fewer["seats_after"] == 4 and max(fewer["stood_s"]) == 0.0
    # 84% of the GPU for their frames as they came, 89.6% as they send, and 7% or so for their acts: one robot fewer
    # would be seated now, and none of those there is too many
    assert a_few_more["seats"] == 4 and a_few_more["seats_after"] == 3 and max(a_few_more["stood_s"]) == 0.0
    assert not [message for level, message in a_few_more["said"] if level == "WARNING"]


@pytest.mark.parametrize("frame_ms, act_ms, said", [(8.0, 30.0, 1), (8.0, 420.0, 0), (0.1, 420.0, 0)],
                         ids=["for their frames", "for their acts and frames both", "for their acts"])
def test_robots_too_many_for_its_acts_are_none_of_what_it_says_of_their_frames(caplog, frame_ms, act_ms, said):
    """Four are seated as their batches come to take longer than one robot's act has time for."""
    app = App(lambda batch: [{"actions": [[0.0]] * 50} for _ in batch], batch=[1, 2, 4], example={"state": [0.0]},
              hz=30, action_chunk_valid_len=50, action_chunk_replan_at=25)
    fleet = app._fleet
    try:
        for size in (1, 2, 4):
            for _ in range(10):
                fleet.table.add(size, act_ms * (1 + 0.2 * (size - 1)))
        fleet.timed(frame_ms, {})
        fleet.seats.update({f"r{n}": serving._Seat(20.0, time.perf_counter()) for n in range(4)})
        with caplog.at_level("WARNING", logger="sequence_ai.serve"):
            for _ in range(2):
                asyncio.run(fleet._recount())
        assert len([1 for record in caplog.records if "more than it keeps up with" in record.message]) == said
        assert fleet.capacity < 4
    finally:
        app.close()


def test_frames_of_no_time_to_speak_of_are_still_said_with_a_number():
    """0.04 ms a frame, 200 a second, beside batches that fill nine tenths of the GPU: the last bit is the frames'."""
    app = App(lambda batch: [{"actions": [[0.0]] * 50} for _ in batch], batch=[1], example={"state": [0.0]}, hz=200,
              action_chunk_valid_len=50, action_chunk_replan_at=25)
    try:
        for _ in range(10):
            app._fleet.table.add(1, 30.0)
        app._fleet.timed(0.04, {})
        assert app._fleet._why(3).startswith("Every frame is read on the GPU, 0.1 ms each and 200 a second from each")
    finally:
        app.close()


@pytest.mark.parametrize("lazy", [False, True], ids=["its function reads each", "its function leaves each to the GPU"])
def test_a_robot_that_waits_for_a_seat_with_its_camera_on_holds_up_none_of_those_seated(lazy):
    """The fourth of three asks again each second, its 30 frames a second read as the GPU has nothing else to do: read
    as they came, each of the three stood still for 9.5 of their 27 s; kept for it until it was seated, its own arm did
    for as long as they took to read. It acts from its first second on."""
    waits, two_wait, after = _on_a_clock(
        {"robots": 4, "stays": True, "lazy": lazy, "seconds": 20.0},
        {"robots": 5, "stays": True, "lazy": lazy, "seconds": 20.0},
        {"robots": 4, "stays": True, "lazy": lazy, "first_leaves_s": 10.0, "seconds": 36.0})
    for one, waiting in ((waits, 1), (two_wait, 2)):
        assert one["seats"] == 3 and one["busy"] > 0.95
        assert sorted(one["acts"])[:waiting] == [0] * waiting and sorted(one["acts"])[waiting] >= 20
        assert max(one["stood_s"]) == 0.0 and len(one["refused"]) == waiting
        assert "no time for another robot beside the 3 robots" in one["refused"][0]
    assert max(after["stood_s"]) == 0.0 and min(after["acts"][1:]) >= 15


@pytest.mark.parametrize("lazy", [False, True], ids=["its function reads each", "its function leaves each to the GPU"])
def test_what_an_act_waited_for_frames_is_none_of_what_its_batches_take(lazy):
    """A batch of two takes 34 ms: with the frames it waited for in it, up to 50, and fewer robots were seated by that
    than its warm-up had said."""
    out, = _on_a_clock({"lazy": lazy, "seconds": 14.0})
    assert out["acts_ms"]["2"] == pytest.approx(34.0, abs=0.5) and out["busy"] > 0.7


@pytest.fixture
def fleet():
    """serve()'s robots, its batches timed as POLICY's take and its frames at 1 ms, none served yet."""
    app = App(lambda batch: [{"actions": [[0.0]] * 50} for _ in batch], batch=[1, 2, 4], example={"state": [0.0]},
              hz=30, action_chunk_valid_len=50, action_chunk_replan_at=25)
    for size, ms in ((1, 30.0), (2, 34.0), (4, 42.0)):
        for _ in range(10):
            app._fleet.table.add(size, ms)
    app._fleet.timed(1.0, {})
    yield app._fleet
    app.close()


def test_batches_that_waited_long_for_frames_cost_no_robot_its_seat(fleet):
    """0.8 s behind frames and 42 ms of their own: with the wait in it, no robot would be answered in time."""
    assert asyncio.run(fleet.count([]))[0] == 4
    for _ in range(12):
        now = time.perf_counter()
        fleet.ran(4, 42.0, dispatched=now - 0.842, began=now - 0.042)
        for _ in range(4):
            fleet.answered(None, 4, now - 0.842, 0.042)
    assert fleet.served.post_ms(4, fleet.table) > 800.0
    assert asyncio.run(fleet.count([]))[0] == 4


def test_a_robot_that_gives_up_as_it_waits_for_its_turn_leaves_it_to_the_next(fleet):
    """Two wait for a seat with their cameras on while the policy is at work: one ends its episode, none of its frames
    is read, and the other's are as soon as the policy has nothing else to do."""
    adapter = _Adapter()
    copy, thread = _copy(adapter)
    fleet.capacity, copy.turn = 0, fleet.turn

    async def go() -> list:
        with fleet.at_work():
            waits = [asyncio.ensure_future(copy.observe(robot, [(n, {}) for n in range(3)], lambda: None))
                     for robot in ("gives up", "stays")]
            await asyncio.sleep(0.02)
            assert adapter.calls == []
            copy.end("gives up")
        return await asyncio.wait_for(asyncio.gather(*waits), 10.0)
    gave_up, stayed = asyncio.run(go())
    thread.shutdown()
    assert gave_up == [{"ok": True, "dropped": True}] * 3 and stayed == [{"ok": True}] * 3
    assert [call for call in adapter.calls if call[0] == "gives up"] == [("gives up", "ended")]
    assert [call for call in adapter.calls if call[0] == "stays"] == [("stays", n) for n in range(3)]
    assert fleet._at_work == 0


def test_a_frame_of_a_robot_that_waits_for_a_seat_waits_for_the_act_under_way():
    """In line behind it, it would hold up what the robots seated send meanwhile."""
    begun, ends = threading.Event(), threading.Event()

    def policy(batch: list) -> list:
        begun.set()
        assert ends.wait(10.0)
        return [{"actions": [[0.0]] * 50} for _ in batch]
    app = App(policy, batch=[1, 2, 4], example={"state": [0.0]}, hz=30, action_chunk_valid_len=50,
              action_chunk_replan_at=25)
    app._fleet.capacity, turns = 0, []

    async def turn() -> None:
        async with app._fleet.turn("waits"):
            turns.append(ends.is_set())

    async def go() -> None:
        act = asyncio.ensure_future(app._run([{"state": [0.0]}]))
        assert await asyncio.get_running_loop().run_in_executor(None, begun.wait, 10.0)
        waits = asyncio.ensure_future(turn())
        await asyncio.sleep(0.02)
        ends.set()
        await asyncio.wait_for(asyncio.gather(act, waits), 10.0)
    try:
        asyncio.run(go())
    finally:
        app.close()
    assert turns == [True]


def test_frames_are_counted_by_the_robot_that_sends_them_or_by_its_episode_where_it_has_no_name():
    """By the episode, a robot that plays one of a few seconds after another was several that sent less each."""
    from sequence_ai.engine.data_plane import DataPlane

    plane, came = DataPlane(), []
    plane.on_came = lambda who, n: came.append((who, n))

    async def go() -> None:
        for episode, robot, seqs in (("e1", "near", (0, 1)), ("e2", "near", (0,)), ("e3", "", (0,))):
            await plane.observe(json.dumps({"episode_id": episode, "frames": [
                {"seq": seq, "inputs": {"state": [0.0]}} for seq in seqs]}).encode(), "application/json", robot=robot)
    asyncio.run(go())
    plane.close()
    assert came == [("near", 2), ("near", 1), ("e3", 1)]


def test_a_robot_whose_last_stream_closes_is_none_of_those_whose_frames_are_counted(fleet, monkeypatch):
    left = []
    monkeypatch.setattr(fleet.frames, "left", left.append)
    fleet.opened("near")
    fleet.opened("near")
    fleet.closed("near")
    assert left == []
    fleet.closed("near")
    assert left == ["near"]


# ── one frame a call ────────────────────────────────────────────────────────────────────────────────────────────────
class _Adapter:
    """What PolicyCopy asks of a loaded policy with an observe function, each call of it noted in order."""

    batch, takes_latest, keeps_state, plan_every_s = {"sizes": [1, 2]}, False, True, None

    def __init__(self, takes_s: float = 0.002) -> None:
        self.calls, self.takes_s = [], takes_s

    def observe(self, inputs, *, episode_id, seq) -> dict:
        time.sleep(self.takes_s)
        self.calls.append((episode_id, seq))
        return {"ok": True}

    def infer_batch(self, *, seeds, episode_ids, params) -> list:
        self.calls.append(tuple(episode_ids))
        return [{} for _ in episode_ids]

    def episode_reset(self, episode_id) -> None:
        self.calls.append((episode_id, "ended"))

    def failure(self, episode_id):
        return None


def _copy(adapter) -> tuple:
    copy, thread = PolicyCopy(adapter), concurrent.futures.ThreadPoolExecutor(max_workers=1)
    copy.attach(thread)
    return copy, thread


def test_a_robots_frames_sent_all_at_once_hold_up_another_robots_act_by_one_of_them():
    """60 frames kept while its line was down: an act of the robot beside it waited for them all."""
    adapter = _Adapter()
    copy, thread = _copy(adapter)

    async def go() -> None:
        kept = asyncio.ensure_future(copy.observe("back", [(n, {}) for n in range(60)], lambda: None))
        while len(adapter.calls) < 5:
            await asyncio.sleep(0.001)
        read = len(adapter.calls)
        await asyncio.get_running_loop().run_in_executor(thread, copy.call, [copy.latest("beside")])
        assert adapter.calls.index(("beside",)) - read <= 2          # the one being read, and one handed over since
        assert await kept == [{"ok": True}] * 60
    asyncio.run(go())
    assert [call for call in adapter.calls if call[0] == "back"] == [("back", n) for n in range(60)]


@pytest.mark.parametrize("again", [False, True], ids=["for good", "and begins again under its name"])
def test_an_episode_that_ends_while_its_frames_are_handed_over_is_handed_no_more_of_them(again):
    """One read after its end would begin it again, on_episode and all, for a robot that is gone."""
    adapter = _Adapter()
    copy, thread = _copy(adapter)

    async def go() -> list:
        kept = asyncio.ensure_future(copy.observe("over", [(n, {}) for n in range(40)], lambda: None))
        while len(adapter.calls) < 3:
            await asyncio.sleep(0.001)
        copy.end("over")
        if again:
            assert await copy.observe("over", [(0, {}), (1, {})], lambda: None) == [{"ok": True}] * 2
        return await kept
    answers = asyncio.run(go())
    thread.shutdown()                                             # its end runs there: no answer waits for it
    ended = adapter.calls.index(("over", "ended"))
    assert ended < 8 and adapter.calls[ended + 1:] == ([("over", 0), ("over", 1)] if again else [])
    assert len(answers) == 40 and answers[-1] == {"ok": True, "dropped": True}


def test_a_policy_that_reads_the_newest_alone_is_handed_all_there_are_in_one_call():
    adapter = _Adapter()
    adapter.takes_latest = True
    copy, thread = _copy(adapter)
    handed, submit = [], thread.submit
    thread.submit = lambda call, *args: handed.append(call) or submit(call, *args)
    asyncio.run(copy.observe("one", [(n, {}) for n in range(5)], lambda: None))
    assert len(handed) == 1 and len(adapter.calls) == 5


# ── a frame timed ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_frame_is_timed_until_the_gpu_is_done_with_it_in_an_episode_of_its_own(monkeypatch):
    """Its function hands the GPU 20 ms of work and returns at once; asking a GPU that is done takes 15 ms here."""
    from sequence_ai.engine import frames

    adapter, asked = _Adapter(takes_s=0.0), []
    copy, thread = _copy(adapter)

    def settles() -> None:
        asked.append(len(adapter.calls))
        time.sleep(0.015 + (0.020 if asked.count(asked[-1]) == 1 else 0.0))

    monkeypatch.setattr(frames, "settle", settles)
    ms = asyncio.run(copy.time_a_frame([{"a": 1}, {"b": 2}], frames=6))
    thread.shutdown()                                             # its episode's end comes last
    assert 17.0 <= ms <= 30.0
    assert adapter.calls == [*(("seq-frames", n) for n in range(7)), ("seq-frames", "ended")]


def test_a_frame_that_every_rank_reads_takes_what_sending_it_to_them_does_too():
    """A model across several processes (engine/ranks.py): with three cameras of 480x640, 6 ms of its function's were 26
    of the policy's thread."""
    from sequence_ai.engine import ranks

    class Group:
        ops: list = []

        def run(self, op: str, args: list, local):
            self.ops.append((op, args[0]))
            time.sleep(0.008)
            answer = local()
            time.sleep(0.008)
            return answer

    adapter, read = _Adapter(takes_s=0.004), []
    copy, thread = PolicyCopy(adapter), concurrent.futures.ThreadPoolExecutor(max_workers=1)
    copy.attach(ranks.Mirrored(thread, Group(), copy.mirrored()))
    copy.on_read = lambda began, ms: read.append(ms)

    async def go() -> float:
        assert await copy.observe("one", [(0, {}), (1, {})], lambda: None) == [{"ok": True}] * 2
        return await copy.time_a_frame([{}], frames=4)
    ms = asyncio.run(go())
    thread.shutdown()
    assert 19.0 <= ms <= 40.0 and len(read) == 2 and min(read) >= 19.0
    assert Group.ops == [("observe", "one")] * 2 + [("observe", "seq-frames")] * 5 + [("end", "seq-frames")]


def test_what_its_samples_frames_take_in_a_batchs_call_is_none_of_what_its_acts_take():
    """As that call took them, 10 ms each on a machine busy for a moment, and not the 2 they took when timed alone."""
    adapter = _Adapter()

    def observe(inputs, *, episode_id, seq) -> dict:
        time.sleep(0.002 if episode_id == "seq-frames" else 0.010)
        return {"ok": True}
    adapter.observe = observe
    copy = PolicyCopy(adapter)
    app = App(copy.call, batch=[1, 2], example={"state": [0.0]}, copy=copy, hz=30, action_chunk_valid_len=50,
              action_chunk_replan_at=25)
    try:
        asyncio.run(app._warm_up())
    finally:
        app.close()
    assert app.failure is None and app._fleet.frames.acts_ms(2, 100.0) <= 80.0


@pytest.mark.parametrize("examples, fails", [([], False), ([{}], True)], ids=["no example", "its function raises"])
def test_no_frame_is_timed_where_there_is_none_to_time(examples, fails):
    adapter = _Adapter()
    if fails:
        adapter.observe = lambda inputs, *, episode_id, seq: {"ok": False, "error": "no"}
    copy, _ = _copy(adapter)
    assert asyncio.run(copy.time_a_frame(examples)) is None


def test_a_server_whose_policy_reads_the_newest_alone_counts_no_frame():
    """A function served as it is, and its robots' observations: seated by its batches, each time as it was."""
    app = App(lambda batch: [{"actions": [[0.0]] * 50} for _ in batch], batch=[1, 2], example={"state": [0.0]}, hz=30,
              action_chunk_valid_len=50, action_chunk_replan_at=25)
    try:
        assert app._plane.on_came is None and not app._reads_frames
        asyncio.run(app._warm_up())
        fleet = app._fleet
        assert fleet.frames is None and fleet._with_frames(fleet._share_now()) is fleet.seating
        assert fleet.seating._served is fleet.served
    finally:
        app.close()


