# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
python -m sequence_ai.check against serve() on this machine, reached as a robot reaches it - sequence_ai.connect(url),
each act an observation handed over and the act after it, on the robot's stream: a server that runs its model on a
thread of its own and hands out an example observation, one that runs its model in its event loop and says nothing of
how long it took, one whose ping does not say what it is, one that takes no robot's stream - and against no server, a
server that wants a token, and a string that is no address; and a deployment on GS's platform by its name, its worker
checked as a robot reaches it and its address never said. And what the "no" of pings in inference costs a robot: an act
much slower than its usual ones sent again on another connection.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("httpx")
pytest.importorskip("uvicorn")
pytest.importorskip("sequence_ai.base")         # the robot's stream: serve() takes it where the contract imports

from sequence_ai import check  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from tests.network._listener import let_go  # noqa: E402

MODEL_S = 0.15
ACTS = ("pings in inference", "server time", "first act", "answers in time")      # the lines that send an act
# what a policy declares of its rows: 7 steps for an answer, a robot having one act on its way at a time - half of 16
ROWS = {"action_chunk_valid_len": 16, "action_chunk_replan_at": 8}
WINDOW_ROWS = check._window_rows        # the real one: this_machine fixes it for every other test here


def model(observation: dict) -> dict:
    """The policy: MODEL_S of work, then a chunk of actions."""
    time.sleep(MODEL_S)
    return {"actions": np.zeros((8, 7), np.float32)}


def observation() -> dict:
    """A robot's observation: a camera frame, channels first, and the arm's state."""
    return {"image": np.zeros((3, 96, 96), np.uint8), "state": np.arange(7, dtype=np.float32)}


class Silent(serving.App):
    """serve() as a server of another kind may be written: its model run in its event loop, so nothing else - a ping,
    anything on a robot's stream - is answered while it runs, and its answers say nothing of how long it took (no
    handler_ms in their perf)."""

    async def _run(self, items: list) -> list:
        dispatched = time.perf_counter()
        return [(output, took, dispatched, len(items)) for output, took in self._call(items)]

    async def _policy_on(self, observation, **said) -> tuple:
        return await super()._policy_on(observation, **{**said, "began": None})


class Anonymous:
    """serve() behind a ping of another program's: 200, and nothing said of what it is or of the robot's stream."""

    def __init__(self, app: serving.App) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope["path"] == check.PING:
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", b"text/plain"), (b"content-length", b"4")]})
            await send({"type": "http.response.body", "body": b"pong"})
            return
        await self.app(scope, receive, send)

    def close(self) -> None:
        self.app.close()


class Streams:
    """`app`, each robot's stream counted as it opens."""

    def __init__(self, app) -> None:
        self.app, self.opened = app, 0

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":
            self.opened += 1
        await self.app(scope, receive, send)

    def close(self) -> None:
        self.app.close()


@contextlib.contextmanager
def serving_on(app):
    """`app` on a port of this machine, as serve() runs it: its address while it runs."""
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


@pytest.fixture(autouse=True)
def this_machine(monkeypatch):
    """The window's and the Wi-Fi's lines read this machine, which differs between machines: fixed here."""
    monkeypatch.setattr(check, "_window_rows", lambda: [check.Row("ok", "send window", "kept")])
    monkeypatch.setattr(check, "_wifi_row", lambda: check.Row("--", "Wi-Fi power saving", "not read"))


def by_name(rows) -> dict:
    return {row.name: row for row in rows}


def test_a_linux_robot_that_restarts_its_window_and_has_no_bbr_is_told_its_pings_keep_it(monkeypatch):
    """A stock Ubuntu robot (tcp_slow_start_after_idle 1, no BBR): connect()'s pings keep its window, so neither line
    says "no" and sends it to sudo; what keeps the window past the pings' 60 s is still said."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(check.window, "bbr_options", lambda: None)
    monkeypatch.setattr(check.window, "restarts_after_idle", lambda: True)
    got = by_name(WINDOW_ROWS())
    assert got["send window"].status == "ok" and "connect()'s pings" in got["send window"].detail
    assert "60 s" in got["send window"].detail and "tcp_slow_start_after_idle=0" in got["send window"].detail
    assert got["BBR"].status == "--"


def test_a_server_that_does_it_all_has_every_line_ok_with_its_own_example():
    with serving_on(serving.App(model, example=observation(), hz=1, **ROWS)) as url:
        rows, status = check.run(url, pings=5)
    got = by_name(rows)
    for name in ("server", "network", "pings when idle", *ACTS):
        assert got[name].status == "ok", got[name]
    server, idle = got["server"].detail, got["pings when idle"].detail
    assert server.startswith(f"sequence-ai {serving._version()}, pid {os.getpid()}, up ")
    # the speed-ups its warm-up kept (engine.optimize): none, a model with no torch module and no jax.jit function
    assert server.endswith(", policy model, no speed-up on; it answers /ping with 200 and takes the robot's stream "
                           "(x-seq-stream/3)")
    assert "after each 100.0 ms of idle time" in idle and "until 60 s after its last observation or act" in idle
    assert "the server says it took" in got["server time"].detail and "GET /example" in got["first act"].detail
    assert not {"pictures as JPEG", "compression"} & set(got) and status == 0
    # the network's own times are said with no number: the server's and an act's own are
    assert got["network"].detail == ("5 pings answered on a kept connection, the middle one within the 7 steps at 1 Hz "
                                     "this policy leaves for an answer, and a TCP connect")
    assert got["answers in time"].detail == ("3 of 3 acts were answered within the 7 steps at 1 Hz this policy leaves "
                                             "for one: the arm keeps moving")
    assert got["pings in inference"].detail.startswith("answered while the model ran (")
    assert got["server time"].detail.endswith(" act; the rest was outside it, on the network and in this machine")
    assert not any(" ms" in got[name].detail for name in ("network", "pings in inference", "answers in time"))


def plays(hz=15, action_chunk_valid_len=16, action_chunk_replan_at=8):
    """A connected policy, as the lines that hold its answers to its rows read it: what it declares of them."""
    return types.SimpleNamespace(hz=hz, action_chunk_valid_len=action_chunk_valid_len,
                                 action_chunk_replan_at=action_chunk_replan_at)


@pytest.mark.parametrize("acts, says", [
    # each act's time and its worker's, in s; 7 steps at 15 Hz are 0.467 s
    ([(0.8, 0.2)] * 3, "most of their time was outside its worker, on the network or in this machine"),
    ([(0.8, 0.6)] * 3, "most of their time was in its worker. A faster GPU or model"),
    ([(0.8, 0.2), (0.3, 0.2), (0.7, 0.2)], "2 of 3 acts took longer"),
])
def test_answers_that_come_after_the_arm_ran_out_of_rows_are_slow_and_the_line_says_whose_time_it_was(acts, says):
    """WHY: two robots stood still on a slow network while every line of the check said ok, and what they were told of
    the network was that its pings were answered."""
    row = check._in_time_row(plays(), acts)
    assert row.status == "slow" and says in row.detail and "the 7 steps at 15 Hz this policy leaves" in row.detail, row
    assert "the arm stands still" in row.detail and "a longer action_chunk_valid_len" in row.detail
    assert " ms" not in row.detail and "round trip" not in row.detail


def test_one_late_answer_of_three_is_no_slow_network():
    row = check._in_time_row(plays(), [(0.3, 0.2), (0.9, 0.2), (0.3, 0.2)])
    assert row.status == "ok" and row.detail.startswith("2 of 3 acts were answered within"), row


def test_a_worker_that_does_not_say_its_time_has_no_one_blamed():
    row = check._in_time_row(plays(), [(0.8, None)] * 3)
    assert row.status == "slow" and "most of their time" not in row.detail, row
    assert row.detail.endswith("the arm stands still between them; a longer action_chunk_valid_len leaves more steps")


@pytest.mark.parametrize("declares, says", [
    ({"hz": None}, "does not declare both hz and action_chunk_valid_len"),
    ({"action_chunk_valid_len": None, "action_chunk_replan_at": None}, "does not declare both"),
    ({"action_chunk_replan_at": None}, "waits for every answer"),
    ({"action_chunk_replan_at": 16}, "waits for every answer"),
])
def test_a_policy_whose_rows_say_no_time_for_an_answer_is_held_to_none(declares, says):
    policy = plays(**declares)
    row = check._in_time_row(policy, [(9.0, 0.2)] * 3)
    assert row.status == "--" and says in row.detail, row
    assert check._network_row(policy, 10, 9.0, True) == check.Row(
        "ok", "network", "10 pings answered on a kept connection, and a TCP connect")


def test_a_ping_slower_than_an_answer_may_be_is_slow_before_any_act():
    """A check with no observation to send, as most are run: the network alone can already be too slow."""
    row = check._network_row(plays(), 10, 0.6, True)
    assert row.status == "slow" and "a ping alone takes longer than the 7 steps at 15 Hz" in row.detail, row
    assert " ms" not in row.detail


@contextlib.contextmanager
def far_away(url: str, later_s: float):
    """The address of `url`'s server as a robot far from it reaches it: what it sends goes on to the robot `later_s`
    later, in order, as a link of that latency passes it."""
    here = socket.create_server(("127.0.0.1", 0))

    def carry(read: socket.socket, write: socket.socket, later_s: float) -> None:
        on_its_way: queue.Queue = queue.Queue()
        threading.Thread(target=deliver, args=(on_its_way, write), daemon=True).start()
        data = b"-"
        while data:
            try:
                data = read.recv(65536)
            except OSError:
                data = b""
            on_its_way.put((time.monotonic() + later_s, data))

    def deliver(on_its_way: queue.Queue, write: socket.socket) -> None:
        while True:
            due, data = on_its_way.get()
            time.sleep(max(0.0, due - time.monotonic()))
            try:
                if not data:
                    return write.shutdown(socket.SHUT_WR)
                write.sendall(data)
            except OSError:
                return

    def take() -> None:
        while True:
            try:
                robot, _ = here.accept()
            except OSError:
                return                                  # the test is over
            server = socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])))
            for way in ((robot, server, 0.0), (server, robot, later_s)):
                threading.Thread(target=carry, args=way, daemon=True).start()

    threading.Thread(target=take, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{here.getsockname()[1]}"
    finally:
        let_go(here)


def test_a_robot_far_from_its_server_is_told_its_arm_will_stand_still_and_the_check_still_ends_with_0():
    """The real client and server, MODEL_S an answer and 300 ms more on its way: 7 steps at 50 Hz are 140 ms. WHY 0: a
    script that starts its robot after `sequence check` starts it on that network as it did."""
    with serving_on(serving.App(model, example=observation(), hz=50, **ROWS)) as url, far_away(url, 0.3) as there:
        rows, status = check.run(there, pings=3)
    got = by_name(rows)
    assert got["network"].status == got["answers in time"].status == "slow" and status == 0, rows
    said = got["answers in time"].detail
    assert "3 of 3 acts took longer than the 7 steps at 50 Hz" in said
    assert "most of their time was outside the server, on the network or in this machine" in said
    # each ping took longer than the act it was sent during: no word on the server, and no number for the network
    assert got["pings in inference"].status == "--", rows
    assert "answered before a ping sent during it could be" in got["pings in inference"].detail, rows
    assert not any(" ms" in got[name].detail for name in ("network", "pings in inference", "answers in time")), rows


def test_a_server_that_runs_its_model_in_its_event_loop_and_says_nothing_has_those_lines_no():
    with serving_on(Silent(model)) as url:
        rows, status = check.run(url, observation=observation(), pings=5)
    got = by_name(rows)
    held = got["pings in inference"].detail
    assert got["pings in inference"].status == "no" and "held while the model ran" in held
    assert "waited for the act" in held and " ms" not in held
    # what a held ping costs the robot (the test below), not a silent connection: its stream's pings wait for no answer
    assert "silent" not in held and "takes the server for gone" in held and "again on another connection" in held
    assert got["server time"].status == "no" and "no handler_ms" in got["server time"].detail
    assert got["server"].status == "ok" and "--observation" in got["first act"].detail and status == 1


@pytest.mark.parametrize("app, streams", [(serving.App, 1), (Silent, 2)], ids=["serve", "ping held"])
def test_an_act_slower_than_the_usual_ones_goes_again_on_another_connection_where_the_ping_waits_for_it(app, streams):
    """What a held ping costs a robot: once its connection has answered _STUCK_AFTER acts, an act slower than the usual
    ones has the robot ask /ping whether the server still runs it. serve() answers while its model runs, and the act is
    waited for on its connection; a server whose ping waits for its model is taken for gone, and the act goes again on
    another connection, answered when the model is done."""
    import sequence_ai
    from sequence_ai._core.worker_transport import _STUCK_AFTER

    slow = [0.0]

    def policy(observation: dict) -> dict:
        time.sleep(slow[0])
        return {"actions": np.zeros((8, 7), np.float32)}

    counted = Streams(app(policy))
    with serving_on(counted) as url:
        robot = sequence_ai.connect(url)
        try:
            for _ in range(_STUCK_AFTER + 1):              # a connection's first act is no round trip of the policy's
                robot.observe(observation())
                robot.act()
            worker = robot._t._worker
            slow[0] = worker.stuck_after() + worker.network_probe_budget() + 0.4     # past the question's own bound
            robot.observe(observation())
            assert robot.act()["actions"].shape == (8, 7)
        finally:
            robot.close()
    assert counted.opened == streams


def test_no_observation_and_no_example_says_what_the_act_lines_need():
    with serving_on(serving.App(model)) as url:
        rows, status = check.run(url, pings=2)
    got = by_name(rows)
    for name in ACTS:
        assert got[name].status == "--" and "--observation" in got[name].detail
    assert status == 0


def test_no_server_a_server_that_wants_a_token_and_no_address_end_with_status_2_and_say_why():
    rows, status = check.run("http://127.0.0.1:9", wait_s=0.3)
    assert status == 2 and rows == [check.Row("no", "server", "http://127.0.0.1:9 was not ready in 0.3 s: nothing "
                                                              "answered")]
    with serving_on(serving.App(model, token="s3cret", example=observation())) as url:
        began = time.monotonic()
        rows, status = check.run(url, wait_s=30.0)
        assert status == 2 and rows[0].detail == "refused this machine's ping (401): give it with --token"
        assert time.monotonic() - began < 5.0                # said at once: a refusal is not waited out
        rows, status = check.run(url, token="not-it", wait_s=30.0)
        assert status == 2 and rows[0].detail == "refused this machine's ping (401)"
        rows, status = check.run(url, token="s3cret", pings=2)
        assert status == 0 and by_name(rows)["first act"].status == "ok", rows
    rows, status = check.run("127.0.0.1:8000")
    assert status == 2 and rows[0].detail == "127.0.0.1:8000 is not an address: give it as http://<host>:<port>"


class Platform:
    """sequence-cloud as connect() reaches it for a deployment's name: by_name() hands back the robot's connection to
    the worker the platform seats it on - here, serve() on this machine at `url`."""

    def __init__(self, url: str) -> None:
        self.url, self.asked = url, []

    def by_name(self, name, *more, **options):
        import sequence_ai

        self.asked.append((name, options.get("api_key")))
        return sequence_ai.connect(self.url)

    def follow(self, token, url, base_url, lines):
        return None                                         # no rented GPU's allow list to join


def test_a_deployment_is_checked_by_its_name_on_its_worker_whose_address_is_never_said(monkeypatch, tmp_path, capsys):
    import sequence_ai

    np.savez(tmp_path / "observation.npz", **observation())
    with serving_on(serving.App(model, example=observation(), hz=1, **ROWS)) as url:
        platform = Platform(url)
        monkeypatch.setattr(sequence_ai, "first", lambda group: platform if group == "sequence_ai.api" else None)
        rows, status = check.run("my_policy_user", api_key="seq_inference_xxxxxxxx", observation=observation(), pings=5)
        with pytest.raises(SystemExit) as ended:
            check.main(["my_policy_user", "--api-key", "seq_inference_xxxxxxxx",
                        "--observation", str(tmp_path / "observation.npz")])
        out = capsys.readouterr().out
    got = by_name(rows)
    assert platform.asked == [("my_policy_user", "seq_inference_xxxxxxxx")] * 2
    assert status == 0 and ended.value.code == 0, (rows, out)
    for name in ("server", "network", "pings when idle", *ACTS):
        assert got[name].status == "ok", got[name]
    assert got["server"].detail == ("my_policy_user, a deployment on GS's platform: its worker answers /ping with 200 "
                                    "and takes the robot's stream (x-seq-stream/3)")
    # the worker's own time alone: an act's whole time holds the network's, which is not said
    assert re.fullmatch(r"its worker says it took \d+\.\d ms of an act; the rest was outside it, on the network and in "
                        r"this machine", got["server time"].detail), got["server time"]
    assert re.fullmatch(r"its worker took \d+\.\d ms on the first act, \d+\.\d ms on the next ones \(observation from "
                        r"--observation\)", got["first act"].detail), got["first act"]
    assert not any(" ms" in got[name].detail for name in ("network", "pings in inference", "answers in time"))
    assert out.startswith("sequence-ai check: my_policy_user\n") and "  ok  first act" in out
    where = url.split("://", 1)[1]
    assert where not in out and not any(where in row.detail for row in rows)      # the worker's address, never said


def test_a_name_without_sequence_cloud_says_where_names_come_from_and_ends_with_status_2(monkeypatch):
    import sequence_ai

    monkeypatch.setattr(sequence_ai, "first", lambda group: None)
    rows, status = check.run("my_policy_user")
    assert status == 2 and rows[0].name == "server" and rows[0].status == "no"
    assert "sequence-cloud" in rows[0].detail and "pip install -U sequence-ai" in rows[0].detail


def _checked(monkeypatch, rows, status):
    """check.run as a stand-in that answers `rows`, `status`: each call's arguments kept."""
    calls = []

    def run(target, **options):
        calls.append((target, options))
        return rows, status

    monkeypatch.setattr(check, "run", run)
    return calls


@pytest.mark.parametrize("status", [0, 1, 2])
def test_seq_check_is_python_m_sequence_ai_check_its_arguments_lines_and_exit_status(monkeypatch, tmp_path, capsys,
                                                                                    status):
    from seq import cli

    (tmp_path / "observation.json").write_text('{"state": [0.1]}')
    rows = [check.Row("ok", "server", "it answers"), check.Row("no" if status else "ok", "network", "3 pings")]
    for argv in (["http://127.0.0.1:9", "--token", "s3cret", "--wait", "5"],
                 ["my_policy_user", "--api-key", "seq_inference_xxxxxxxx", "--observation",
                  str(tmp_path / "observation.json")]):
        calls = _checked(monkeypatch, rows, status)
        with pytest.raises(SystemExit) as ended:
            check.main(argv)
        by_module = capsys.readouterr().out
        assert cli.main(["check", *argv]) == ended.value.code == status
        assert capsys.readouterr().out == by_module and by_module.startswith(f"sequence-ai check: {argv[0]}\n")
        assert len(calls) == 2 and calls[0] == calls[1]                  # the same check, asked the same way
    # and the same arguments, each with its help: one definition read by both
    module = check.add_arguments(__import__("argparse").ArgumentParser())
    seq_check = cli.build_parser()._subparsers._group_actions[0].choices["check"]
    said = lambda parser: sorted((a.dest, tuple(a.option_strings), a.default, a.type, a.help)  # noqa: E731
                                 for a in parser._actions if a.dest != "help")
    assert said(seq_check) == said(module) and seq_check.description == check.DESCRIPTION


def test_seq_help_lists_check(capsys):
    from seq import cli

    with pytest.raises(SystemExit) as ended:
        cli.main(["--help"])
    assert ended.value.code == 0 and "\n  check <url|name>  " in capsys.readouterr().out


def test_a_refusal_is_said_as_soon_as_the_server_listens_not_at_the_end_of_the_wait():
    with socket.socket() as free:                       # a port with nothing on it: a connect there is refused at once
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    app = serving.App(model, token="s3cret")
    server = serving._uvicorn(app, "warning")
    starts = threading.Timer(1.0, lambda: server.run(sockets=serving._listen("127.0.0.1", port)))
    starts.daemon = True
    starts.start()
    try:
        began = time.monotonic()
        rows, status = check.run(f"http://127.0.0.1:{port}", wait_s=30.0)
        assert status == 2 and rows[0].detail == "refused this machine's ping (401): give it with --token"
        assert 1.0 <= time.monotonic() - began < 10.0        # after the server came up, long before the wait's end
    finally:
        server.should_exit = True
        starts.join(10)
        app.close()


def test_main_prints_one_line_a_check_and_exits_with_its_status(capsys):
    with serving_on(serving.App(model, example=observation())) as url:
        with pytest.raises(SystemExit) as ended:
            check.main([url])
    out = capsys.readouterr().out
    assert ended.value.code == 0 and out.startswith(f"sequence-ai check: {url}")
    assert "  ok  pings in inference" in out


def test_the_flags_of_the_http_path_are_gone(capsys):
    for gone in (["--lines", "eth0,wwan0"], ["--act-path", "/act"], ["--ping-path", "/ping"]):
        with pytest.raises(SystemExit) as ended:
            check.main(["http://127.0.0.1:9", *gone])
        assert ended.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


def test_a_server_that_answers_its_ping_but_does_not_say_it_is_serve_may_be_another_program():
    with serving_on(Anonymous(serving.App(model))) as url:
        rows, status = check.run(url, observation=observation(), pings=2)
    server = by_name(rows)["server"]
    assert server.status == "no" and "is not one serve() runs" in server.detail and status == 2


class GripperStuck(Exception):
    pass


BEFORE_THE_ACT = ["server", "network", "route", "send window", "Wi-Fi power saving", "pings when idle"]


@pytest.mark.parametrize("raised, said", [
    (KeyError("camera"), "KeyError: 'camera'"),
    (RuntimeError("joint 3 is out of range\x1b[2J"), "RuntimeError: joint 3 is out of range[2J"),
    (GripperStuck("closed at 12 N"), f"{__name__}.GripperStuck: closed at 12 N"),
], ids=["KeyError", "RuntimeError", "a type of its own"])
def test_a_policy_that_raises_has_the_lines_before_its_act_then_what_it_raised(tmp_path, capsys, raised, said):
    """A built-in exception comes back as itself and any other as PolicyError: `sequence check` says either alike, its
    traceback under the line - with nothing in it that a terminal acts on - and exits 1."""
    from seq import cli

    def policy(observation: dict) -> dict:
        raise type(raised)(*raised.args)

    (tmp_path / "observation.json").write_text('{"state": [0.1]}')
    with serving_on(serving.App(policy)) as url:
        status = cli.main(["check", url, "--observation", str(tmp_path / "observation.json")])
    out, err = capsys.readouterr()
    assert (status, err) == (1, "")
    assert re.findall(r"^  (?:ok|no|--) +(.+?)  ", out, re.M) == [*BEFORE_THE_ACT, "act"]
    line, _, traceback = out.partition("\nTraceback (most recent call last):\n")
    assert line.endswith(f"failed: the policy raised {said} "
                         "(its traceback: below, and the log of the server that answered)")
    assert "\n    raise type(raised)(*raised.args)\n" in traceback and traceback.endswith(f"{said}\n")
    assert "\x1b" not in out


@pytest.mark.parametrize("hint, traceback, said", [
    ("its logs keep the error and the lines it raised in", True,
     "(its traceback: below) (hint: its logs keep the error and the lines it raised in: sequence policy logs "
     "my_policy_user) [policy_error, request r-0123abcd]"),
    ("tell General Sequences this request's id", False,
     "(hint: tell General Sequences this request's id) [policy_error, request r-0123abcd]"),
], ids=["your own", "a robot-use agent"])
def test_a_deployment_whose_policy_raises_says_what_to_do_of_it(monkeypatch, hint, traceback, said):
    """The platform's hint and the request's id, as its workers answer them: your own deployment's logs are read by a
    command, which its line gives; a robot-use agent's are not yours, and its worker sends no traceback."""
    import sequence_ai
    from sequence_ai.engine import data_plane

    answered = data_plane.Refused.body

    def body(self, robot: str = "") -> bytes:
        answer = {**json.loads(answered(self, robot)), "hint": hint, "request_id": "r-0123abcd"}
        if not traceback:
            del answer["details"]["exception"]["traceback"]
        return json.dumps(answer).encode()

    def policy(observation: dict) -> dict:
        raise KeyError("camera")

    monkeypatch.setattr(data_plane.Refused, "body", body)
    with serving_on(serving.App(policy)) as url:
        monkeypatch.setattr(sequence_ai, "first", lambda group: Platform(url) if group == "sequence_ai.api" else None)
        rows, status = check.run("my_policy_user", observation=observation(), pings=2)
    assert status == 1 and [row.name for row in rows] == [*BEFORE_THE_ACT, "act"]
    line, _, under = rows[-1].detail.partition("\n")
    assert line == f"an act on the observation from --observation failed: the policy raised KeyError: 'camera' {said}"
    assert under.startswith("Traceback (most recent call last):\n") if traceback else under == ""


def test_it_prints_its_lines_where_seq_cannot_be_imported():
    """On Python 3.9 sequence-ai is the robot's client alone, and importing seq raises: `python -m sequence_ai.check` is
    how such a robot checks its server."""
    without = ("import sys; sys.modules.update({'seq': None, 'seq.cli': None}); from sequence_ai.check import main; "
               "main(sys.argv[1:])")
    with serving_on(serving.App(model)) as url:
        ran = subprocess.run([sys.executable, "-c", without, url, "--wait", "10"], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    assert re.findall(r"^  (?:ok|no|--) +(.+?)  ", ran.stdout, re.M)[:3] == BEFORE_THE_ACT[:3], ran.stdout


def test_an_error_of_the_checks_own_is_not_said_as_the_policys(monkeypatch):
    def broken(*args, **options):
        raise KeyError("a bug here")

    monkeypatch.setattr(check, "_pings_in_inference", broken)
    with serving_on(serving.App(model)) as url, pytest.raises(KeyError, match="a bug here"):
        check.run(url, observation=observation(), pings=2)


@pytest.mark.filterwarnings("ignore::UserWarning")         # wait_until_ready() warns that the stream did not open
class _NoStream:
    """A server that answers /ping as serve() does and takes no robot's stream: X-Seq-Server on its answers, no
    X-Seq-Act-Formats."""

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return
        if scope["path"] == "/example":                              # its example, as serve() hands one out
            from sequence_ai.network import msgpack_io

            body, kind = msgpack_io.pack(observation()), msgpack_io.MEDIA_TYPE.encode()
        else:
            body, kind = b'{"server": "sequence-ai", "version": "0", "policy": "model"}', b"application/json"
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", kind), (b"content-length", str(len(body)).encode()),
                                (b"x-seq-server", b"sequence-ai/0")]})
        await send({"type": "http.response.body", "body": body})

    def close(self):
        pass


def test_a_server_that_takes_no_robots_stream_says_so_and_sends_no_act():
    with serving_on(_NoStream()) as url:
        rows, status = check.run(url, pings=2)
    got, said = by_name(rows), "does not take the robot's stream (no x-seq-stream/3 in X-Seq-Act-Formats)"
    assert got["server"].status == "no" and said in got["server"].detail
    for name in ("pings when idle", *ACTS):                 # its /ping answers 200, and says nothing of either
        assert got[name] == check.Row("--", name, "needs a server that takes the robot's stream")
    assert status == 1


def test_on_macos_the_wi_fi_line_says_it_was_not_checked_and_whether_the_machine_is_on_wi_fi(monkeypatch):
    monkeypatch.undo()                                   # the real _wifi_row, not the fixture's
    from sequence_ai.network import wifi_power

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(wifi_power, "mac_wifi_iface", lambda: "en0")
    row = check._wifi_row()
    assert row.status == "--" and "not checked" in row.detail and "(en0)" in row.detail
    monkeypatch.setattr(wifi_power, "mac_wifi_iface", lambda: None)
    assert "not on Wi-Fi" in check._wifi_row().detail
