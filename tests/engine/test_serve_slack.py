# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
serve() holding and seating each robot by the slack its chunk leaves (sequence_ai/engine/serve.py with engine/slack.py):
how a robot plays an answer, given or refused, and an answer with fewer steps than that warned of; the warm-up timing
each batch size as slack.measure does, and /ping saying how robots play, the robots seated, the seats and the batch
times; a robot seated at its first act - each act the platform's, its observation posted first - one that would be late
beside the seated refused with why at each act, and none seated by putting a seated one out; robots that report no round
trip seated while seats are left; an act that names no robot served, unseated; a robot gone giving its seat up, and one
whose last stream closed giving it up then, or as its act in flight ends; an act in flight from its admission, its seat
kept while it waits for its observation - a ping letting the gone go, or its stream closing, meanwhile - and no longer
than that wait, another robot refused meanwhile with why, and one refused once its robot was seated ending there; a
ping that names a robot with no seat saying why, a seat looked for by the round trip it says; an act held for a robot
due before it must go, and the two run as one batch; an episode's end clearing its robot's timing, its seat and round
trip kept; the platform's own Policy (connect(url)) naming its robot on every act, saying its round trip and what is
left of the answer it plays (none of a pause), raising serve()'s words for a robot with no seat, the next robot served
at once after the one that held the only seat closed, and its wait_until_ready() waiting while it has no seat; and four
robots in front of serve() (examples/fleet_on_serve.py): three of them seated and answered, the fourth refused with why.

    python -m pytest -q tests/engine/test_serve_slack.py
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import pathlib
import threading
import time
import types

import pytest

from sequence_ai.engine import serve as serving
from sequence_ai.engine import slack
from sequence_ai.engine.serve import App
from sequence_ai.network import msgpack_io
from tests.engine import _clock

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

TIMES = {1: 0.080, 2: 0.110}                     # the stand-in's batches, in seconds
PLAY = dict(hz=20, action_chunk_valid_len=15, action_chunk_replan_at=8)  # a 350 ms buffer, an act every 400 ms
OBSERVATION = {"state": [0.0] * 7}


def stand_in(observations: list) -> list:
    time.sleep(TIMES[len(observations)])
    return [{"actions": [[0.0] * 7] * 15} for _ in observations]


def _app(**options) -> App:
    return App(stand_in, batch=sorted(TIMES), example=OBSERVATION, **{**PLAY, **options})


def _run(coroutine, timeout: float = 30.0):
    return asyncio.run(asyncio.wait_for(coroutine, timeout))


async def _request(app: App, method: str, path: str, body: bytes = b"", *, headers=()):
    """One request through the ASGI app: (status, headers, body)."""
    parts, sent = [body], []

    async def receive():
        if parts:
            return {"type": "http.request", "body": parts.pop(0), "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    given = [(k.lower().encode(), v.encode()) for k, v in headers] + [(b"content-length", str(len(body)).encode())]
    await app({"type": "http", "method": method, "path": path, "headers": given}, receive, send)
    start, *rest = sent
    return (start["status"], {k.decode(): v.decode() for k, v in start["headers"]},
            b"".join(m.get("body", b"") for m in rest))


_SENT: dict = {}                                 # (app, episode): the observations posted, each next act's seq


def _act_headers(robot=None, outside=None, left=None) -> list:
    """An act's headers as the platform's client sends them: its robot, its round trip and what is left of its chunk,
    each if given."""
    return [(name, str(value)) for name, value in (("X-Seq-Session", robot), ("X-Seq-Outside-Ms", outside),
                                                   ("X-Seq-Chunk-Left-Ms", left)) if value is not None] + [
        ("Content-Type", "application/json"), ("Accept", msgpack_io.MEDIA_TYPE)]


def _call(episode: str, seq: int) -> bytes:
    return json.dumps({"call": "act", "episode_id": episode, "seq": seq}).encode()


async def _observe(app: App, robot, episode: str, seq: int) -> None:
    """Observation `seq` of `episode` posted (POST /observe), naming its robot."""
    post = json.dumps({"episode_id": episode, "frames": [{"seq": seq, "inputs": OBSERVATION}]}).encode()
    named = [("X-Seq-Session", str(robot))] if robot is not None else []
    status, _, said = await _request(app, "POST", "/observe", post,
                                     headers=[*named, ("Content-Type", "application/json")])
    assert status == 200, said


async def _act(app: App, robot=None, outside=None, left=None, *, episode=None):
    """An act as the platform's client sends it to serve(): its episode's next observation posted (POST /observe),
    then the act on it (POST /act), both naming its robot, the act its round trip and what is left of its chunk, each
    if given - the act's (status, headers, body). A robot keeps one episode; an act that names none, one of its own."""
    pytest.importorskip("sequence_ai.base")
    # Keep the caller-selected episode for tests that move a robot to another one.
    if episode is None:
        episode = f"episode-{robot}" if robot is not None else f"episode-{len(_SENT)}-{time.perf_counter_ns()}"
    seq = _SENT.get((id(app), episode), 0)
    _SENT[(id(app), episode)] = seq + 1
    await _observe(app, robot, episode, seq)
    return await _request(app, "POST", "/act", _call(episode, seq + 1), headers=_act_headers(robot, outside, left))


def _actions(body: bytes) -> list:
    """The actions of the platform's answer to an act: {"outputs": what the policy returned, "perf"}."""
    return msgpack_io.unpack(body)["outputs"]["actions"]


def _refusal(answer: tuple) -> str:
    """Why an act was refused, as the platform's refusal (ErrorBody) says it: unavailable, its reason not_seated."""
    status, headers, body = answer
    said = json.loads(body)
    assert status == 503 and headers["content-type"].startswith("application/json")
    assert said["code"] == "unavailable" and said["details"] == {"reason": "not_seated"}
    return said["detail"]


async def _ready(app: App) -> dict:
    """The warm-up started and waited for; /ping's JSON then."""
    await _request(app, "GET", "/ping")
    for _ in range(1000):
        if app.ready:
            break
        await asyncio.sleep(0.01)
    return json.loads((await _request(app, "GET", "/ping"))[2])


# ── before the warm-up is done ──────────────────────────────────────────────────────────────────────────────────────
def test_an_act_before_the_warm_up_is_done_is_answered_warming_and_served_after():
    gate = threading.Event()

    def held(observations: list) -> list:
        gate.wait(10)
        return stand_in(observations)

    async def go():
        app = App(held, batch=sorted(TIMES), example=OBSERVATION, **PLAY)
        try:
            await _request(app, "GET", "/ping")                    # the first request starts the warm-up
            before = await _act(app, "one")
            gate.set()
            await _ready(app)
            return before, await _act(app, "one")
        finally:
            gate.set()
            app.close()

    (status, headers, body), (after, _, answer) = _run(go())
    said = json.loads(body)
    assert (status, headers["retry-after"], said["code"], said["retryable"]) == (503, "1", "warming", True), said
    assert after == 200 and len(_actions(answer)) == 15


def test_an_act_on_a_policy_that_failed_on_the_example_says_so():
    def failing(observations: list) -> list:
        raise ValueError("no camera named wrist")

    async def go():
        app = App(failing, batch=sorted(TIMES), example=OBSERVATION, **PLAY)
        try:
            for _ in range(1000):
                if (await _request(app, "GET", "/ping"))[0] == 500:
                    break
                await asyncio.sleep(0.01)
            return await _act(app, "one")
        finally:
            app.close()

    status, _, body = _run(go())
    said = json.loads(body)
    assert status == 503 and said["code"] == "unavailable" and "no camera named wrist" in said["detail"], said


def test_a_robot_connected_while_the_server_warms_up_is_told_so_and_gets_its_answer(capfd):
    """connect(url), observe() and act() with no wait_until_ready(), as the line `sequence serve` prints first is
    pasted: the act waits for the warm-up, saying so, where it raised a 500 that said nothing."""
    import sequence_ai

    gate = threading.Event()

    def held(observations: list) -> list:
        gate.wait(10)
        return stand_in(observations)

    app = App(held, batch=sorted(TIMES), example=OBSERVATION, **PLAY)
    try:
        with _served(app) as url, sequence_ai.connect(url, wait=False) as policy:
            policy.observe(_observation())
            threading.Timer(1.5, gate.set).start()
            out = policy.act()
    finally:
        gate.set()
    assert len(out["actions"]) == 15
    assert "warming up" in capfd.readouterr().err


# ── how a robot plays an answer ───────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("given", [dict(hz=0, action_chunk_valid_len=15), dict(action_chunk_valid_len=15), dict(hz=20),
                                   dict(hz=20, action_chunk_valid_len=0), dict(hz=20, action_chunk_replan_at=1.5),
                                   dict(hz=20, action_chunk_valid_len=15, max_wait_for_batch=120),
                                   dict(hz=2000, action_chunk_valid_len=15)])
def test_numbers_that_do_not_say_how_a_robot_plays_an_answer_are_refused_with_what_each_is(given):
    with pytest.raises(ValueError, match="hz, the steps it plays a second"):
        App(stand_in, batch=[1, 2], example=OBSERVATION, **given)


def test_how_a_robot_plays_an_answer_needs_an_example_to_time_the_batches_by():
    with pytest.raises(ValueError, match="pass example="):
        App(stand_in, batch=[1, 2], **PLAY)


def test_an_answer_with_fewer_steps_than_a_robot_plays_of_each_is_warned_of_at_the_warm_up(caplog):
    np = pytest.importorskip("numpy")

    async def warmed(answer, **play):
        app = App(lambda observation: answer, example=OBSERVATION, **play)
        try:
            await _ready(app)
            return app.ready
        finally:
            app.close()

    said = []
    for answer, play in (({"actions": [[0.0] * 7] * 5}, dict(hz=20, action_chunk_valid_len=15)),
                         (np.zeros((1, 7)), dict(hz=20, action_chunk_replan_at=8)),
                         ({"actions": np.zeros((15, 7)), "value": 0.5}, dict(hz=20, action_chunk_valid_len=15))):
        caplog.clear()
        with caplog.at_level("WARNING", logger="sequence_ai.serve"):
            assert _run(warmed(answer, **play))                      # ready all the same
        said.append([r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"])
    assert said == [["the policy answers 5 steps, fewer than the 15 it declares valid (action_chunk_valid_len): its "
                     "robots run out of steps before the next answer comes"],
                    ["the policy answers 1 step, fewer than the 8 it plays before asking for the next "
                     "(action_chunk_replan_at): its robots run out of steps before the next answer comes"],
                    []]


def test_the_warm_up_times_each_size_as_slack_measure_does_and_ping_says_how_robots_play_and_the_seats(monkeypatch):
    # the stand-in's batches take their time on the clock serve() times them with (tests/engine/_clock.py), so what
    # /ping says of each size is the policy's own time exactly - a sleep of 80 ms lasted 151 on a loaded machine, and
    # the warm-up measured it as it was
    clock = _clock.Clock()
    monkeypatch.setattr(importlib.import_module("sequence_ai.engine.serve"), "time", _clock.TimeWith(clock.counted))

    def timed(observations: list) -> list:
        clock.wait(TIMES[len(observations)])
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    async def go():
        app = App(timed, batch=sorted(TIMES), example=OBSERVATION, **PLAY)
        try:
            return await _ready(app), app._fleet.table
        finally:
            app.close()

    said, table = _run(go())
    assert said["play"] == {"hz": 20.0, "action_chunk_valid_len": 15, "action_chunk_replan_at": 8}
    assert said["robots"] == 0 and said["seats"] == 2                 # two robots 100 ms away, at most its largest size
    assert table.sizes() == [1, 2] and sorted(table.first_ms) == [1, 2]
    assert table.as_dict()["1"]["n"] == slack.RUNS == table.as_dict()["2"]["n"]
    assert said["batch_ms"] == {"1": 80.0, "2": 110.0}               # each size's time, the stand-in's own (TIMES)


def _timed_on(monkeypatch, takes: dict, sizes_run: list, slowed: tuple = ()):
    """A policy on a list whose batches take `takes` on the clock serve() times them with, the first of them as many
    times as long as `slowed` says of each; each one's size kept."""
    clock = _clock.Clock()
    monkeypatch.setattr(importlib.import_module("sequence_ai.engine.serve"), "time", _clock.TimeWith(clock.counted))

    def timed(observations: list) -> list:
        sizes_run.append(len(observations))
        clock.wait(takes[len(observations)] * (slowed[len(sizes_run) - 1] if len(sizes_run) <= len(slowed) else 1))
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    return timed


@pytest.mark.parametrize("play, takes, run", [
    # the robot asks for its next answer as this one ends: no time to wait on any card, however quick
    (dict(hz=20, action_chunk_valid_len=15, action_chunk_replan_at=15), {1: 0.010, 2: 0.012, 4: 0.015}, [1]),
    # one act alone is past the 350 ms left of an answer: nor is a batch of 2 ever in time
    (PLAY, {1: 0.310, 2: 0.500, 4: 0.900}, [1]),
    # a batch of 4 is past it by 1 ms, with 50 to spare; one of 2 is not
    (PLAY, {1: 0.080, 2: 0.110, 4: 0.301, 8: 0.600}, [1, 2, 4]),
    # a policy that says how long its robots wait is held to that
    ({**PLAY, "max_wait_for_batch": 0.2}, {1: 0.080, 2: 0.160, 4: 0.170}, [1, 2]),
], ids=["no-time-left", "alone-too-slow", "the-third-too-slow", "past-its-wait"])
def test_the_warm_up_runs_no_batch_past_the_first_too_slow(monkeypatch, caplog, play, takes, run):
    """A larger batch is never quicker, so it seats no robot more: compiled and timed all the same, it kept the first
    robot of each start waiting. cosmos-droid's took 120 of the 143 s before its robot had an answer, on an L4."""
    sizes_run: list = []
    timed, gate = _timed_on(monkeypatch, takes, sizes_run), threading.Event()

    def policy(observations: list) -> list:
        gate.wait(10)
        return timed(observations)

    async def go():
        gate.set()
        app = App(policy, batch=sorted(takes), example=OBSERVATION, **play)
        try:
            said = await _ready(app)
            warmed = list(sizes_run)
            # five that name no robot, four of them waiting as the first is answered: in batches as large as it warmed
            # up, and in none of a size it did not, which may compile then
            gate.clear()
            asked = [asyncio.ensure_future(_act(app)) for _ in range(5)]
            for _ in range(1000):
                if len(app._batcher._open) == 4:
                    break
                await asyncio.sleep(0.01)
            gate.set()
            answers = await asyncio.gather(*asked)
            return said, warmed, [status for status, _, _ in answers], sizes_run[len(warmed):]
        finally:
            gate.set()
            app.close()

    with caplog.at_level("INFO", logger="sequence_ai.serve"):
        said, warmed, statuses, after = _run(go())
    assert warmed == [n for n in run for _ in range(1 + slack.RUNS)]
    assert statuses == [200] * 5 and after == [1] + [run[-1]] * (4 // run[-1])
    assert said["batch_ms"] == {str(n): round(takes[n] * 1000.0, 1) for n in run}      # none said for those left out
    left_out = " or ".join(str(n) for n in sorted(takes) if n > run[-1])
    waits = {0.2: "the 200 ms a robot waits for an answer",
             15: "the 0 ms left of each answer as a robot asks for the next (0 of 15 steps at 20 Hz)",
             8: "the 350 ms left of each answer as a robot asks for the next (7 of 15 steps at 20 Hz)"}
    waits = waits[play.get("max_wait_for_batch", play["action_chunk_replan_at"])]
    assert f"warm-up: a batch of {run[-1]} already takes up {waits}, so none of {left_out} is run" in [
        r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"]


def test_a_second_robot_of_a_server_that_stopped_its_warm_up_is_refused_as_before(monkeypatch):
    async def go():
        app = App(_timed_on(monkeypatch, {1: 0.310, 2: 0.500}, []), batch=[1, 2], example=OBSERVATION, **PLAY)
        try:
            said = await _ready(app)
            return said, await _act(app, "a"), await _act(app, "b")
        finally:
            app.close()

    said, a, b = _run(go())
    assert said["seats"] == 1 and a[0] == 200
    words = _refusal(b)
    assert "beside the 1 robot it serves" in words, words
    # timed on a machine busy all through its warm-up, it would seat more once started again
    assert ("(a batch takes 1: 310 ms here, and no larger one was timed: if the server's machine was busy with "
            "something else as it started, restart the server once its robots have stopped)") in words, words


@pytest.mark.parametrize("slowed", [(4,) * slack.RUNS, (6, 5.1, 7.4, 4.2, 9, 6.6, 4.4, 8.1, 5.7, 7, 4.9)],
                         ids=["one-run-in-its-own-time", "none-in-its-own-time"])
def test_a_machine_busy_as_its_server_warms_up_costs_no_robot_its_seat(monkeypatch, slowed):
    """A batch of 1 was timed past what a robot waits, nine of its ten runs or all of them, the machine busy with
    something else: 2 and 4 are timed all the same, and a second robot is seated once the first has acted a few times.
    A size left out is never run later: left out by those runs, the second robot was refused for as long as its server
    ran."""
    sizes_run: list = []

    async def go():
        app = App(_timed_on(monkeypatch, {1: 0.080, 2: 0.110, 4: 0.150}, sizes_run, slowed), batch=[1, 2, 4],
                  example=OBSERVATION, **PLAY)
        try:
            said, warmed = await _ready(app), list(sizes_run)
            first = [(await _act(app, "a", outside=30))[0] for _ in range(slack.SERVED_MIN)]
            return said, warmed, first, await _act(app, "b", outside=30)
        finally:
            app.close()

    said, warmed, first, second = _run(go())
    assert warmed == [n for n in (1, 2, 4) for _ in range(1 + slack.RUNS)]
    assert said["seats"] == 1 and (said["batch_ms"]["2"], said["batch_ms"]["4"]) == (110.0, 150.0)
    assert first == [200] * slack.SERVED_MIN and second[0] == 200, second


def test_sequence_serve_time_times_every_listed_size(monkeypatch):
    """--time serves no robot: what a batch of each size takes is what it is asked for (App.time_acts)."""
    sizes_run: list = []
    app = App(_timed_on(monkeypatch, {1: 0.400, 2: 0.700, 4: 1.300}, sizes_run), batch=[1, 2, 4], example=OBSERVATION,
              **PLAY)
    try:
        app.time_acts(runs=2)
    finally:
        app.close()
    assert sizes_run[:3 * (1 + slack.RUNS)] == [n for n in (1, 2, 4) for _ in range(1 + slack.RUNS)]


def test_two_slow_batches_of_the_largest_size_cost_a_server_its_seats_for_ten_minutes_and_not_for_good(monkeypatch):
    """A server of four seats, whose robots came one after another, takes 200 ms longer over two batches of 4: it seats
    two, whose batches never fill 4 again - and four once no batch of 4 has run for ten minutes."""
    clock = _clock.Clock()
    monkeypatch.setattr(importlib.import_module("sequence_ai.engine.serve"), "time", _clock.TimeWith(clock.counted))
    monkeypatch.setattr(slack, "time", types.SimpleNamespace(monotonic=clock.counted))
    takes, slower = {1: 0.040, 2: 0.050, 4: 0.060}, [0.0]

    def timed(observations: list) -> list:
        clock.wait(takes[len(observations)] + slower[0])
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    async def go():
        app = App(timed, batch=sorted(takes), example=OBSERVATION, **PLAY)

        async def seats_after(size: int, batches: int) -> int:
            for _ in range(batches):
                for _, model_s, dispatched, n in await app._run([OBSERVATION] * size):
                    app._fleet.answered(None, n, dispatched, model_s)
            return (await app._fleet.count([]))[0]

        try:
            seats = [(await _ready(app))["seats"]]
            seats += [await seats_after(1, 8), await seats_after(2, 4), await seats_after(4, 3)]
            slower[0] = 0.200
            seats.append(await seats_after(4, 2))
            slower[0] = 0.0
            for wait_s in (590.0, 11.0):
                clock.wait(wait_s)
                seats.append(await seats_after(2, 1))
            return seats
        finally:
            app.close()

    assert _run(go()) == [4, 4, 4, 4, 2, 2, 4]


def test_ping_and_the_log_say_no_valid_length_where_none_is_given_and_its_robots_are_seated_all_the_same(monkeypatch,
                                                                                                      caplog):
    """hz and action_chunk_replan_at given, and no action_chunk_valid_len: /ping and serve()'s log say the two given and
    no valid length - none made up from the step its robot asks again at - so its robot reads None for it and plays
    every row of an answer. Its robots are seated all the same, as slack.playback times them: by the steps up to the
    next ask."""
    def quick(observations: list) -> list:
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    class Server:                                                     # serve() run to where it serves, then returned
        should_exit = False

        def run(self, sockets):
            pass

    monkeypatch.setattr(serving, "_uvicorn", lambda app, log_level, **options: Server())
    with caplog.at_level("INFO", logger="sequence_ai.serve"):
        serving.serve(quick, host="127.0.0.1", port=0, log_level=None, token="t", batch=sorted(TIMES),
                      example=OBSERVATION, hz=20, action_chunk_replan_at=8)
    timed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("holds and seats")]
    assert timed == ["holds and seats each robot by its own time: 20 Hz, the next asked for at step 8"]

    async def go():
        app = App(quick, batch=sorted(TIMES), example=OBSERVATION, hz=20, action_chunk_replan_at=8)
        try:
            return await _ready(app)
        finally:
            app.close()

    said = _run(go())
    assert said["play"] == {"hz": 20.0, "action_chunk_replan_at": 8}
    assert said["seats"] == 1                                         # seated by the steps up to the next ask


# ── seats ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_robot_is_seated_at_its_first_act_and_one_that_would_be_late_beside_it_is_refused_with_why_at_each_act():
    async def go():
        app = _app()
        try:
            await _ready(app)
            return (await _act(app, "near", 20), await _act(app, "far", 200), await _act(app, "far", 200),
                    json.loads((await _request(app, "GET", "/ping"))[2]))
        finally:
            app.close()

    near, far, again, said = _run(go())
    assert near[0] == 200 and _actions(near[2])
    words = _refusal(far)
    assert _refusal(again) == words
    assert words.startswith("this server cannot answer this robot within the 350 ms left of each answer as a robot "
                            "asks for the next (7 of 15 steps at 20 Hz) beside the 1 robot it serves, however their "
                            "requests fall, with this robot at the network latency it reports (a batch takes 1: ")
    assert " ms away" not in words                                    # no robot's network latency as a number
    assert "no larger one was timed" not in words                     # its warm-up left none out
    assert words.endswith("Serve it from a GPU nearer it, or from this one once the others have stopped: a robot gives "
                          "its place up as its connection closes, or 3 s after its last act")
    assert said["robots"] == 1


def test_no_robot_is_seated_by_putting_a_seated_one_out():
    async def go():
        app = _app()
        try:
            await _ready(app)
            return await _act(app, "far", 200), await _act(app, "near", 20)
        finally:
            app.close()

    far, near = _run(go())
    assert far[0] == 200                                              # an empty server seats a robot, however far
    assert ("seated beside the 1 robot it serves, this robot, at the network latency it reports, would leave one of "
            "them without its answers within the 350 ms left") in _refusal(near)
    assert " ms away" not in _refusal(near)


def test_robots_that_report_no_round_trip_are_seated_as_robots_at_the_default_and_no_more_than_a_batch_holds():
    def quick(observations: list) -> list:
        time.sleep(0.01 * len(observations))
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    async def go():
        app = App(quick, batch=[1, 2], example=OBSERVATION, **PLAY)
        try:
            await _ready(app)
            return [await _act(app, robot) for robot in ("a", "b", "c")]
        finally:
            app.close()

    a, b, c = _run(go())
    assert a[0] == 200 == b[0]
    assert _refusal(c).startswith("this server already serves 2 robots, as many as its largest batch holds (2)")


def test_the_seats_and_a_robot_that_reports_no_round_trip_are_said_at_a_default_round_trip_with_no_number(caplog):
    """The default round trip is what robots are counted at until they report their own: the seats line at the warm-up
    and a refusal of a robot that reported none say it as a default, never as slack.ROUND_TRIP_MS's number. One act
    at a time takes 150 ms here: a robot at the default is answered in time alone, and a second, asking as the first
    one's act runs, is not."""
    def slow(observations: list) -> list:
        time.sleep({1: 0.150, 2: 0.250}[len(observations)])
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    async def go():
        app = App(slow, batch=[1, 2], example=OBSERVATION, **PLAY)
        try:
            await _ready(app)
            return await _act(app, "a"), await _act(app, "b")
        finally:
            app.close()

    with caplog.at_level("INFO", logger="sequence_ai.serve"):
        a, b = _run(go())
    said = [r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"]
    # the seats said as it starts are an estimate, which changes as robots connect and report their round trips: said
    # so, in the quickstart's sample output too
    seats = [line for line in said if line.startswith("seats ")]
    assert seats == ["seats about 1 robot (an estimate: a default network latency, the warm-up's batch times); it "
                     "changes as robots connect, each seated by the network latency it reports"]
    quickstart = pathlib.Path(__file__).resolve().parents[2] / "docs" / "quickstart.md"
    assert f"INFO:     {seats[0]}\n" in quickstart.read_text()
    assert a[0] == 200
    words = _refusal(b)
    assert ("however their requests fall, with this robot at a default network latency, having reported none (a "
            "batch takes 1: ") in words
    assert " ms away" not in words and f"{slack.ROUND_TRIP_MS:.0f} ms" not in words


def test_an_act_that_names_no_robot_is_served_and_seats_nobody():
    async def go():
        app = _app()
        try:
            await _ready(app)
            return await _act(app), json.loads((await _request(app, "GET", "/ping"))[2])
        finally:
            app.close()

    (status, _, body), said = _run(go())
    assert status == 200 and _actions(body) and said["robots"] == 0


def test_a_robot_that_stopped_acting_gives_its_seat_up():
    async def go():
        app = _app()
        try:
            await _ready(app)
            first = await _act(app, "near", 20)
            app._fleet.gone_s = 0.05                                  # in place of its 4 chunks' 3 s
            await asyncio.sleep(0.1)
            far = await _act(app, "far", 200)
            app._fleet.gone_s = 60.0                                  # the far one stays, however slow the machine
            return first, far, await _act(app, "near", 20)
        finally:
            app.close()

    first, far, near_again = _run(go())
    assert first[0] == 200 and far[0] == 200                          # the near robot's seat went to the far one
    assert _refusal(near_again)                                       # ... which it would now put out


def test_a_robot_whose_last_stream_closes_gives_its_seat_up_then_or_as_its_act_in_flight_ends():
    """A robot's streams (GET /stream) open and close: its seat is kept while one of them is open, given up as the last
    one closes - at once with no act of it in flight, else as that act ends - and kept by a robot that reconnects
    before its act ends. A robot that never opened a stream keeps its seat until it has been gone for gone_s."""
    play, plays = serving._plays(20, 15, 8, None)
    fleet = serving._Fleet(play, plays, sizes=[1, 2])
    try:
        now = time.perf_counter()
        for robot in ("a", "b", "c"):
            fleet.seats[robot] = serving._Seat(None, now)
        fleet.opened("a")
        fleet.opened("a")                                             # two lines of one robot
        fleet.closed("a")
        assert "a" in fleet.seats                                     # one still open
        fleet.closed("a")
        assert "a" not in fleet.seats                                 # its last: given up at once
        fleet.opened("b")
        fleet.seats["b"].acting = 1
        fleet.closed("b")
        assert "b" in fleet.seats                                     # its act still runs
        fleet.done("b")
        assert "b" not in fleet.seats                                 # ... and ends: given up
        fleet.opened("c")
        fleet.seats["c"].acting = 1
        fleet.closed("c")
        fleet.opened("c")                                             # back before its act ended
        fleet.done("c")
        assert "c" in fleet.seats
        fleet.seats["d"] = serving._Seat(None, now)                   # acts over HTTP alone: no stream to close
        fleet.seats["d"].acting = 1
        fleet.done("d")
        assert "d" in fleet.seats
    finally:
        fleet.close()


def test_a_robot_back_after_a_pause_keeps_its_seat_while_its_act_waits_for_its_observation():
    """A seated robot back after a pause longer than gone_s - its next episode's scene loading - has its act admitted at
    once, and the act waits for its observation: a ping meanwhile, which lets the robots gone go, leaves its seat, as
    the act is in flight from its admission, and the act is answered once its observation comes."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            first = await _act(app, "r", 20)
            app._fleet.gone_s = 0.05                                  # in place of its 4 chunks' 3 s
            await asyncio.sleep(0.1)
            act = asyncio.ensure_future(_request(app, "POST", "/act", _call("next", 1), headers=_act_headers("r", 20)))
            await asyncio.sleep(0.05)                                 # admitted: it waits for observation 0
            said = json.loads((await _request(app, "GET", "/ping"))[2])
            await _observe(app, "r", "next", 0)
            return first, said, await act, "r" in app._fleet.seats
        finally:
            app.close()

    first, said, (status, _, body), seated = _run(go())
    assert first[0] == 200 and said["robots"] == 1
    assert status == 200 and _actions(body) and seated


def test_an_act_whose_stream_closes_while_it_waits_for_its_observation_is_answered_and_the_seat_goes_as_it_ends():
    """An act on its robot's only stream (GET /stream) waits for its observation, and the stream closes: the act runs
    on, in flight from its admission, and the same act sent again over HTTP by its request id is handed its answer;
    the seat goes as the act ends, not under it."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            first = await _act(app, "r", 20)
            inbox: asyncio.Queue = asyncio.Queue()
            await inbox.put({"type": "websocket.connect"})
            headers = _act_headers("r", 20) + [("X-Seq-Request-Id", "act-1")]
            await inbox.put({"type": "websocket.receive", "bytes": msgpack_io.pack(
                {"i": 1, "m": "POST", "p": "/act", "h": headers, "b": _call("next", 1)})})

            async def send(message):
                pass

            stream = asyncio.ensure_future(app({"type": "websocket", "path": "/stream",
                                                "headers": [(b"x-seq-session", b"r")]}, inbox.get, send))
            await asyncio.sleep(0.05)                                 # admitted: it waits for observation 0
            await inbox.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(stream, 5)
            again = asyncio.ensure_future(_request(app, "POST", "/act", _call("next", 1), headers=headers))
            await asyncio.sleep(0.05)
            await _observe(app, "r", "next", 0)
            return first, await again, "r" in app._fleet.seats
        finally:
            app.close()

    first, (status, _, body), seated = _run(go())
    assert first[0] == 200
    assert status == 200 and _actions(body) and not seated


def test_an_act_refused_once_its_robot_was_seated_is_no_longer_in_flight():
    """An act refused after its robot was seated - one that carries its data, which goes by POST /observe - ended
    there: its robot's seat goes gone_s after it, as after any act."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            refused = await _request(app, "POST", "/act", json.dumps(
                {"call": "act", "episode_id": "e", "seq": 1, "inputs": OBSERVATION}).encode(),
                headers=_act_headers("r", 20))
            app._fleet.gone_s = 0.05
            await asyncio.sleep(0.1)
            return refused, json.loads((await _request(app, "GET", "/ping"))[2])
        finally:
            app.close()

    (status, _, body), said = _run(go())
    assert status == 400 and json.loads(body)["details"]["reason"] == "call" and said["robots"] == 0


def test_an_act_whose_stream_closed_keeps_the_seat_no_longer_than_its_wait_for_an_observation_that_never_comes():
    """An act on its robot's only stream waits for an observation that never comes, and the stream closes: its seat goes
    as the act's wait for it ends (STREAM_WAIT_S, here 1 s), refused frames_missing - as the same act sent again by
    its request id is told - and no later. Another robot asking for the one seat meanwhile is refused at once with why,
    and seated once it goes."""
    async def go():
        app = App(stand_in, batch=[1], example=OBSERVATION, **PLAY)    # one seat
        try:
            await _ready(app)
            app._plane.store._wait_s = 1.0
            first = await _act(app, "r", 20)
            inbox: asyncio.Queue = asyncio.Queue()
            await inbox.put({"type": "websocket.connect"})
            headers = _act_headers("r", 20) + [("X-Seq-Request-Id", "act-1")]
            await inbox.put({"type": "websocket.receive", "bytes": msgpack_io.pack(
                {"i": 1, "m": "POST", "p": "/act", "h": headers, "b": _call("next", 1)})})

            async def send(message):
                pass

            stream = asyncio.ensure_future(app({"type": "websocket", "path": "/stream",
                                                "headers": [(b"x-seq-session", b"r")]}, inbox.get, send))
            await asyncio.sleep(0.05)                                 # admitted: it waits for observation 0
            await inbox.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(stream, 5)
            closed, kept = time.perf_counter(), "r" in app._fleet.seats
            other = await _act(app, "q", 20)
            again = await _request(app, "POST", "/act", _call("next", 1), headers=headers)
            gone_in, gone = time.perf_counter() - closed, "r" not in app._fleet.seats
            return first, other, kept, again, gone_in, gone, await _act(app, "q", 20)
        finally:
            app.close()

    first, other, kept, (status, _, body), gone_in, gone, seated = _run(go())
    assert first[0] == 200 and kept                                   # its act still waits as its stream closes
    assert other[0] == 503 and "already serves 1 robot" in _refusal(other)
    assert status == 409 and json.loads(body)["details"]["reason"] == "frames_missing"
    assert gone and gone_in < 1.0 + 1.0                               # by its wait, before gone_s (3 s)
    assert seated[0] == 200 and _actions(seated[2])


def test_a_ping_that_names_a_robot_with_no_seat_and_none_free_says_why_and_any_other_ping_is_answered_as_before():
    """GET /ping naming a robot (X-Seq-Session) where robots are seated: 200 for a robot seated, or one a seat would be
    found for now; 503 unavailable, reason not_seated, with why and Retry-After, for one there is none for - what its
    act would be refused with. A ping that names no robot is answered as it always was."""
    async def go():
        app = App(stand_in, batch=[1], example=OBSERVATION, **PLAY)
        try:
            await _ready(app)
            free = await _request(app, "GET", "/ping", headers=[("X-Seq-Session", "second")])
            first = await _act(app, "first")
            return (free, first, await _request(app, "GET", "/ping", headers=[("X-Seq-Session", "first")]),
                    await _request(app, "GET", "/ping", headers=[("X-Seq-Session", "second")]),
                    await _request(app, "GET", "/ping"), json.loads((await _request(app, "GET", "/ping"))[2]))
        finally:
            app.close()

    free, first, seated, waiting, anyone, said = _run(go())
    assert free[0] == 200 and first[0] == 200 and seated[0] == 200 and anyone[0] == 200
    assert said["robots"] == 1                                        # the ping that found a seat took none
    assert waiting[1]["retry-after"] == "1"
    assert _refusal(waiting).startswith("this server already serves 1 robot, as many as its largest batch holds (1). "
                                        "Serve this robot from another machine, or act again once one of them has "
                                        "stopped: ")


def test_a_ping_looks_for_a_seat_by_the_round_trip_it_says_and_by_the_default_where_it_says_none(monkeypatch):
    """GET /ping naming a robot and saying its round trip (X-Seq-Outside-Ms), as its acts say it: a seat looked for by
    that round trip, as its first act would be seated - a robot 20 ms away finds one beside the robot seated, where the
    same robot saying none, looked at by the default round trip, is told why there is none, as is one saying 100 ms -
    and none taken."""
    # batches of 120 and 220 ms on the clock serve() times them with (tests/engine/_clock.py), whatever the load: two
    # robots 20 ms away answered within the 350 ms left (220 + 20 + slack.MARGIN_MS); one at 100 ms in neither a batch
    # of two (220 + 100 + MARGIN_MS) nor one of its own behind the other's (120 + 120 + 100 + MARGIN_MS)
    times = {1: 0.120, 2: 0.220}
    clock = _clock.Clock()
    monkeypatch.setattr(importlib.import_module("sequence_ai.engine.serve"), "time", _clock.TimeWith(clock.counted))

    def timed(observations: list) -> list:
        clock.wait(times[len(observations)])
        return [{"actions": [[0.0] * 7] * 15} for _ in observations]

    async def go():
        app = App(timed, batch=sorted(times), example=OBSERVATION, **PLAY)
        try:
            await _ready(app)
            first = await _act(app, "first", 20)
            looks = [await _request(app, "GET", "/ping", headers=[("X-Seq-Session", "second"), *outside])
                     for outside in ([("X-Seq-Outside-Ms", "20")], [], [("X-Seq-Outside-Ms", "100")])]
            return first, looks, json.loads((await _request(app, "GET", "/ping"))[2])
        finally:
            app.close()

    first, (near, none, far), said = _run(go())
    assert first[0] == 200 and near[0] == 200
    assert "with this robot at a default network latency, having reported none (" in _refusal(none)
    assert "with this robot at the network latency it reports (" in _refusal(far)
    assert said["robots"] == 1                                        # the ping that found a seat took none


def test_without_a_robots_time_a_request_waits_for_no_other_and_those_that_waited_for_the_policy_go_together():
    """Told nothing of how a robot plays an answer, serve() holds no request for a batch: the first, with the policy
    free, runs alone at once; the two that come while it runs wait for the policy, and go together after it."""
    seen: list = []

    def policy(observations):
        seen.append(len(observations))
        time.sleep(0.05)
        return [{"actions": [[0.0] * 7]} for _ in observations]

    async def go():
        app = App(policy, batch=[1, 2, 4])
        try:
            first = asyncio.ensure_future(_act(app))
            await asyncio.sleep(0.001)
            rest = [asyncio.ensure_future(_act(app)) for _ in range(2)]
            return [status for status, _, _ in await asyncio.gather(first, *rest)]
        finally:
            app.close()

    assert _run(go()) == [200, 200, 200] and seen == [1, 2]


# ── an act that is not the call alone ─────────────────────────────────────────────────────────────────────────────────
def test_an_act_that_is_not_the_call_alone_is_refused_with_the_reason_the_platforms_worker_gives():
    """sequence_ai.base.contract.dataplane's reasons, as the platform's worker answers them: a body that is no object
    "body"; a call other than "act", or an act that carries data, "call"."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            said = []
            for body in (b"[1, 2]", json.dumps({"call": "jump"}).encode(),
                         json.dumps({"call": "act", "episode_id": "e", "seq": 1, "inputs": OBSERVATION}).encode()):
                status, _, answer = await _request(app, "POST", "/act", body,
                                                   headers=[("Content-Type", "application/json")])
                said.append((status, json.loads(answer)["details"]["reason"]))
            return said
        finally:
            app.close()

    assert _run(go()) == [(400, "body"), (400, "call"), (400, "call")]


# ── each robot's time ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_an_act_waits_for_a_robot_due_before_it_must_go_and_the_two_run_as_one_batch():
    async def go():
        # a 1.6 s buffer (32 steps at 20 Hz): room for a's act to wait for b's however a loaded machine stretched the
        # batches the warm-up timed - with 350 ms, a batch timed past 300 ms leaves a nothing to wait with
        app = _app(action_chunk_valid_len=40)
        try:
            await _ready(app)
            await asyncio.gather(_act(app, "a", 20), _act(app, "b", 20))     # first acts: nothing playing, not held
            sent = dict(app._batcher.sent)
            await asyncio.sleep(0.4 - 0.2)                                    # a round later: a's act, b's 30 ms on
            began = time.perf_counter()

            async def later():
                await asyncio.sleep(0.03)
                return await _act(app, "b", 20)

            a_answer = asyncio.ensure_future(_act(app, "a", 20))
            await later()
            await a_answer
            return sent, dict(app._batcher.sent), time.perf_counter() - began
        finally:
            app.close()

    before, after, took = _run(go())
    assert after.get(2, 0) == before.get(2, 0) + 1                     # a's act waited for b's: one batch of two
    assert took >= 0.03 + TIMES[2]


def test_an_episodes_end_clears_its_robots_timing_and_keeps_its_seat_and_its_round_trip():
    """A seated robot ends its episode (POST /act/episode_end): its seat stays, and its next act - which says no round
    trip - is scheduled as a first request, with nothing of the episode that ended: no actions left to run out, no
    pause counted as the time between its requests, and the round trip it last reported. Alone, it is dispatched at
    once, as before. Kept, the ended episode's timing had a robot back after a short pause judged too late to share a
    batch (sequence-ai issue 4 on GitHub)."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            status, _, said = await _act(app, "r1", 20)
            assert status == 200, said
            aligner = app._fleet.aligner
            assert aligner._robots["r1"].dry_at is not None              # its answer plays: its actions run out later
            ended = json.dumps({"episode_id": "episode-r1"}).encode()
            status, _, said = await _request(app, "POST", "/act/episode_end", ended,
                                             headers=[("X-Seq-Session", "r1"), ("Content-Type", "application/json")])
            assert status == 200, said
            seated = "r1" in app._fleet.seats
            # its next episode's first act, as _policy_on tells the fleet of it: no round trip said
            app._fleet.arrived("r1", time.perf_counter(), None, None)
            r1 = aligner._robots["r1"]
            timing = (r1.dry_at, r1.period_s, r1.outside_s)
            held = aligner.hold_s(["r1"], time.perf_counter())
            return seated, timing, held
        finally:
            app.close()

    seated, (dry_at, period_s, outside_s), held = _run(go())
    assert seated
    assert dry_at is None and period_s is None                           # a first request: nothing of the last episode
    assert outside_s == 0.020                                            # the round trip it reported before
    assert held == 0.0                                                   # alone, with no max_wait_for_batch: at once


def test_an_episodes_end_that_names_no_robot_clears_the_timing_of_the_robot_whose_episode_it_ends():
    """A client that names its robot on its acts and not on POST /act/episode_end: the end is its robot's, the one robot
    with an episode of that id here, and clears that robot's timing as a named end does - the fix of sequence-ai issue 4
    on GitHub, for each client. Fails on the end as it was: the ended episode's timing kept."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            status, _, said = await _act(app, "r1", 20)
            assert status == 200, said
            aligner = app._fleet.aligner
            assert aligner._robots["r1"].dry_at is not None
            ended = json.dumps({"episode_id": "episode-r1"}).encode()
            status, _, said = await _request(app, "POST", "/act/episode_end", ended,
                                             headers=[("Content-Type", "application/json")])
            assert status == 200, said
            seated = "r1" in app._fleet.seats
            # its next episode's first act, as _policy_on tells the fleet of it: no round trip said
            app._fleet.arrived("r1", time.perf_counter(), None, None)
            r1 = aligner._robots["r1"]
            timing = (r1.dry_at, r1.period_s)
            return seated, timing
        finally:
            app.close()

    seated, (dry_at, period_s) = _run(go())
    assert seated
    assert dry_at is None and period_s is None                           # a first request: nothing of the last episode


def test_replaying_an_old_episode_end_keeps_the_current_episodes_timing():
    """A late duplicate end answers as before and leaves the timing of the next episode intact.
    The older episode and the current one share a seat, so the episode ID must govern the reset."""
    async def go():
        app = _app()
        try:
            await _ready(app)
            headers = [("X-Seq-Session", "r1"), ("Content-Type", "application/json")]
            old_end = b'{"episode_id": "old"}'
            assert (await _act(app, "r1", 20, episode="old"))[0] == 200
            assert (await _request(app, "POST", "/act/episode_end", old_end, headers=headers))[0] == 200
            assert (await _act(app, "r1", 20, episode="current"))[0] == 200
            timing = app._fleet.aligner._robots["r1"].dry_at
            status, _, body = await _request(app, "POST", "/act/episode_end", old_end, headers=headers)
            assert (status, json.loads(body)) == (200, {"ok": True, "episode_id": "old"})
            current = app._fleet.aligner._robots.get("r1")
            print("current timing kept:", current is not None and current.dry_at == timing)
            assert current is not None and current.dry_at == timing
        finally:
            app.close()

    _run(go())


# ── the robot's side: the platform's own Policy ─────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _served(app: App):
    """`app` on uvicorn as serve() runs it - a robot's stream on its WebSocket - on a free port of this machine; its
    URL. The app is closed after."""
    server = serving._uvicorn(app, "warning")
    sockets = serving._listen("127.0.0.1", 0)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    try:
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.01)
        yield serving._url(sockets[0])
    finally:
        server.should_exit = True
        thread.join(10)
        app.close()


def _reads(app: App) -> list:
    """What `app` reads of each act's robot from now on, in order: (its name, its round trip in ms, what is left of
    the answer it plays in ms), as App._said reads them."""
    said, read = [], app._said
    app._said = lambda scope: said.append(read(scope)) or said[-1]
    return said


def _observation():
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    return {"state": np.zeros(7, np.float32)}


def test_the_policy_names_its_robot_on_each_act_and_says_its_round_trip_and_what_is_left_of_its_answer():
    """connect(url) - the platform's own Policy - on serve(hz=...): every act names the same robot (X-Seq-Session), says
    its round trip once it has one (X-Seq-Outside-Ms) and, from its second act on, what is left of the answer it plays
    (X-Seq-Chunk-Left-Ms), by the hz and action_chunk_valid_len serve()'s /ping says, which its connect hands it."""
    import sequence_ai

    observation, app = _observation(), _app()
    said = _reads(app)
    with _served(app) as url, sequence_ai.connect(url) as policy:
        policy.wait_until_ready(30)
        first = time.perf_counter()
        policy.observe(observation)
        policy.act()
        time.sleep(0.2)
        policy.observe(observation)
        policy.act()
        since = time.perf_counter() - first
    (robot, _, left), (again, outside, then) = said
    assert robot and robot == again and left is None
    assert 750 - since * 1000 - 50 <= then <= 750 - 200       # its 750 ms, from when its first act was sent
    assert outside is None or 0 <= outside <= 5000


def test_a_robot_back_from_a_pause_says_none_of_the_pause_is_left():
    """A robot that stood past the end of its answer before it asked again (a pause between episodes): the act that
    ends the pause says 0 is left, and the act after it its 750 ms less the time since that act was sent - nothing of
    the pause on top, which would have its server hold its act past what the robot has."""
    import sequence_ai

    observation, app = _observation(), _app()
    said = _reads(app)
    with _served(app) as url, sequence_ai.connect(url) as policy:
        policy.wait_until_ready(30)
        policy.observe(observation)
        policy.act()
        time.sleep(1.0)                                       # past its 750 ms of steps: the robot stands
        sent = time.perf_counter()
        policy.observe(observation)
        policy.act()
        time.sleep(0.2)
        policy.observe(observation)
        policy.act()
        since = time.perf_counter() - sent
    assert said[1][2] == 0
    assert 750 - since * 1000 - 50 <= said[2][2] <= 750 - 200


def test_a_robot_with_no_seat_is_told_why_by_its_policys_act():
    """A robot serve() cannot seat has its act refused unavailable, reason not_seated, with why - which its Policy's
    act() raises as it is, trying no other worker: here a batch holds one robot, and the second robot is told so."""
    import sequence_ai
    from sequence_ai.errors import Unavailable

    observation, app = _observation(), App(stand_in, batch=[1], example=OBSERVATION, **PLAY)
    with _served(app) as url, sequence_ai.connect(url) as first, sequence_ai.connect(url) as second:
        first.wait_until_ready(30)
        first.observe(observation)
        first.act()
        with pytest.raises(Unavailable, match=r"this server already serves 1 robot, as many as its largest batch "
                                              r"holds \(1\)"):
            second.observe(observation)
            second.act()


def test_the_next_robot_is_served_at_once_after_the_one_that_held_the_only_seat_closes():
    """One seat, kept for a minute after a robot's last act: the robot that holds it ends its `with`, and the next
    robot's wait_until_ready(), observe() and act() go through at once - the seat given up as the first one's stream
    closed."""
    import sequence_ai

    observation, app = _observation(), App(stand_in, batch=[1], example=OBSERVATION, **PLAY)
    with _served(app) as url:
        app._fleet.gone_s = 60.0
        with sequence_ai.connect(url) as first:
            first.wait_until_ready(30)
            first.observe(observation)
            first.act()
        began = time.perf_counter()
        with sequence_ai.connect(url) as second:
            second.wait_until_ready(10)
            second.observe(observation)
            second.act()
        took = time.perf_counter() - began
    assert took < 10


def test_wait_until_ready_waits_while_its_robot_has_no_seat_and_says_why_at_its_bound():
    """One seat, held by a robot still connected: the next robot's wait_until_ready() does not say ready - at its bound
    it raises Unavailable, reason not_seated, with the server's why - and returns once the first robot closes."""
    import sequence_ai
    from sequence_ai.errors import Unavailable

    observation, app = _observation(), App(stand_in, batch=[1], example=OBSERVATION, **PLAY)
    with _served(app) as url, sequence_ai.connect(url) as second:
        app._fleet.gone_s = 60.0
        first = sequence_ai.connect(url)
        first.wait_until_ready(30)
        first.observe(observation)
        first.act()
        began = time.perf_counter()
        with pytest.raises(Unavailable, match=r"had no seat for this robot after 1s \(wait_until_ready timeout_s\): "
                                              r"this server already serves 1 robot") as no_seat:
            second.wait_until_ready(1.0)
        assert time.perf_counter() - began >= 1.0
        assert no_seat.value.details.get("reason") == "not_seated"
        threading.Timer(0.5, first.close).start()
        waited = second.wait_until_ready(10)
        second.observe(observation)
        second.act()
    assert 0.3 <= waited < 10


# ── four robots in front of serve() ───────────────────────────────────────────────────────────────────────────────────
def test_four_robots_three_seated_and_answered_and_the_far_one_refused_with_why():
    """Four robots through proxies on this machine in front of serve(hz=...): those 20, 20 and 100 ms away seated and
    answered, the one 300 ms away refused with why. Whether their answers come in time as slack's clock says is what
    examples/fleet_on_serve.py measures, on a machine quiet enough to tell: each act waits for others up to MARGIN_MS
    before its deadline, so on a machine loaded past its cores (a load of 29 on 10) its threads and timers run late and
    so do its answers, whatever the scheduling (14 of 48 late there, 0 on the clock)."""
    pytest.importorskip("httpx")
    path = pathlib.Path(__file__).resolve().parents[2] / "examples" / "fleet_on_serve.py"
    spec = importlib.util.spec_from_file_location("fleet_on_serve", path)
    fleet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fleet)

    # quick batches beside the 350 ms buffer, and the far robot past it even alone (40 + 300 + 50 ms): what is seated
    # does not move with the load of the machine the test runs on
    robots_ms = [("near-a", 20.0), ("near-b", 20.0), ("mid", 100.0), ("far", 300.0)]
    out = fleet.run(seconds=10.0, robots=robots_ms, times={1: 40.0, 2: 50.0, 4: 60.0})
    robots, clock = out["robots"], out["clock"]
    # refused with why: late itself, or - where the machine's load stretched the batches - putting a seated robot out
    refused = robots["far"]["refused"] or ""
    assert ("cannot answer this robot within the 350 ms left" in refused
            or "would leave one of them without its answers within the 350 ms left" in refused)
    seated = [robot for name, robot in robots.items() if name != "far"]
    batch_ms = out["server"]["batch_ms"]
    if any(robot["refused"] for robot in seated) and max(batch_ms.values(), default=0.0) > 100.0:
        # the 40 to 60 ms batches timed past 100 ms: a load that leaves even a robot 20 ms away no answer within its
        # 350 ms at its worst start, refused rightly - what is seated is then the load's, not the scheduling's
        pytest.skip(f"this machine's load stretched the batches serve() timed to {batch_ms} ms")
    assert all(robot["refused"] is None and robot["answers"] >= 10 for robot in seated), robots
    assert clock["late"] == 0 and clock["answers"] > 0              # the clock has them in time, from these starts
    # the three seated; the seats - robots at the default round trip, further than two of these - at least one, however
    # a loaded machine stretched the batches it timed
    assert out["server"]["robots"] == 3 and out["server"]["seats"] >= 1
