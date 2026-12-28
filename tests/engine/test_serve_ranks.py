# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
serve() as several processes, one model across them (sequence_ai/engine/ranks.py): the group a launcher's environment
names (WORLD_SIZE, RANK, MASTER_ADDR, MASTER_PORT), or none; each call reaching every rank before rank 0 runs its own,
and rank 0 answering with its own; a rank that raised where rank 0 did not, or left, halting the group, where a call
that raised on every rank is the policy's own error, and an act that failed alone on every rank its own; rank 0's stop
reaching each rank after a call under way and each rank's word on it, and no call running after it; and, in processes
of their own as torchrun starts them, a classifier-free-guidance policy split across two ranks over gloo answering a
robot bit for bit as one process does, every rank running every call of a policy of numpy alone, an act after a rank
died refused with why, and each rank's policy shut down as a SIGTERM stops them all.

    python -m pytest -q tests/engine/test_serve_ranks.py
"""
from __future__ import annotations

import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from sequence_ai.engine import ranks

HERE = pathlib.Path(__file__).resolve().parent
SERVER = HERE / "_ranks_server.py"


@pytest.fixture(autouse=True)
def _open_to_its_ranks(monkeypatch):
    """Rank 0 listens on every address of its machine for the others, which may be on another machine; its robots' port
    is this machine's alone."""
    monkeypatch.setenv("SEQ_TESTS_EVERY_ADDRESS", "1")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ── the group a launcher names ────────────────────────────────────────────────────────────────────────────────────────
def test_a_process_alone_is_no_group_and_a_launchers_names_its_rank_and_rank_0():
    assert ranks.from_env({}) is None and ranks.from_env({"WORLD_SIZE": "1", "RANK": "0"}) is None
    group = ranks.from_env({"WORLD_SIZE": "2", "RANK": "1", "MASTER_ADDR": "10.0.0.7", "MASTER_PORT": "29500"})
    assert (group.rank, group.size, group.host, group.port, group.leads) == (1, 2, "10.0.0.7", 29501, False)
    assert ranks.from_env({"WORLD_SIZE": "2", "RANK": "0", "MASTER_PORT": "29500",
                           ranks.RANKS_PORT_ENV: "31000"}).port == 31000
    for bad in ({"WORLD_SIZE": "2", "MASTER_PORT": "29500"}, {"WORLD_SIZE": "2", "RANK": "0"},
                {"WORLD_SIZE": "2", "RANK": "2", "MASTER_PORT": "29500"}, {"WORLD_SIZE": "two", "RANK": "0"}):
        with pytest.raises(ValueError):
            ranks.from_env(bad)


# ── a group in this process, its ranks on threads ─────────────────────────────────────────────────────────────────────
def _pair(run_one):
    """Rank 0 of two, its rank 1 following on a thread with `run_one`: (rank 0, rank 1's thread)."""
    port = _free_port()
    leader, follower = ranks.Group(0, 2, "127.0.0.1", port, join_s=10), ranks.Group(1, 2, "127.0.0.1", port, join_s=10)
    leader.listen()
    thread = threading.Thread(target=follower.follow, args=(run_one,), daemon=True)
    thread.start()
    leader.wait_joined()
    return leader, thread


def test_each_call_reaches_every_rank_before_rank_0_runs_it_and_rank_0_answers_with_its_own():
    """Rank 0's call waits for rank 1's, as a collective does: it returns only because rank 1 had the call first."""
    seen, entered = [], threading.Event()

    def run_one(op, args):
        seen.append((op, args))
        entered.set()

    leader, thread = _pair(run_one)

    def here():
        assert entered.wait(5), "rank 1 never had the call: rank 0 ran it alone"
        return "rank 0's"

    assert leader.run("call", [[{"state": [1.0, 2.0]}]], here) == "rank 0's"
    assert seen == [("call", [[{"state": [1.0, 2.0]}]])] and leader.halted is None
    leader.close()
    thread.join(5)
    assert not thread.is_alive()                                     # told the server stopped, rank 1 returned


def test_a_rank_that_raised_where_rank_0_did_not_halts_the_group_and_a_call_every_rank_raised_on_is_the_policys():
    def run_one(op, args):
        if args[0] == "both":
            raise ValueError("the policy refused it")
        if args[0] == "only rank 1":
            raise RuntimeError("CUDA error: out of memory")

    leader, _ = _pair(run_one)

    def raises():
        raise ValueError("the policy refused it")

    with pytest.raises(ValueError, match="the policy refused it"):
        leader.run("call", ["both"], raises)
    assert leader.halted is None                                     # the policy's own error: the group serves on
    with pytest.raises(ranks.GroupHalted, match="rank 1 raised where rank 0 did not: RuntimeError: CUDA error"):
        leader.run("call", ["only rank 1"], lambda: "fine")
    with pytest.raises(ranks.GroupHalted, match="rank 1 raised where rank 0 did not"):
        leader.run("call", ["after"], lambda: "fine")                # halted: no call after it
    assert isinstance(ranks.GroupHalted("x"), ranks.PoolHalted)       # as a pool with no replica left


def test_acts_that_fail_on_every_rank_are_their_own_and_ones_that_fail_on_one_rank_alone_halt_the_group():
    """Through serve()'s own call: an act of a batch that fails alone (Failed) fails on each rank, and rank 0's answers
    are the batch's. Where rank 1 fails one rank 0 answers, its model went another way: the group halts."""
    pytest.importorskip("sequence_ai.base")                 # serve() takes each robot's stream: it needs the contract
    from sequence_ai.engine.batcher import Failed
    from sequence_ai.engine.serve import App

    def answers(items: list) -> list:
        return [Failed(ValueError("frame 1 was refused")) if item == "refused" else item.upper() for item in items]

    app = App(answers, batch=[1, 2])

    def run_one(op, args):
        return ranks.whole(app._call_here(args[0]))

    try:
        app._group, _ = _pair(run_one)
        refused, answered = (output for output, _ in app._call(["refused", "ok"]))
        assert isinstance(refused, Failed) and str(refused.error) == "frame 1 was refused" and answered == "OK"
        assert [output for output, _ in app._call(["a", "b"])] == ["A", "B"] and app._group.halted is None
        app._call_here = lambda items: [(item, 0.0) for item in items]          # rank 0 answers what rank 1 fails
        app._group.close()                  # the first group closed here: app.close() closes the one it holds alone
        app._group, _ = _pair(lambda op, args: ranks.whole([(Failed(ValueError("frame 1 was refused")), 0.0)]))
        with pytest.raises(ranks.GroupHalted, match="rank 1 raised where rank 0 did not: PartlyFailed: ValueError: "
                                                    "frame 1 was refused"):
            app._call(["refused"])
    finally:
        app.close()


def test_a_rank_that_left_halts_the_group_saying_which():
    port = _free_port()
    leader = ranks.Group(0, 2, "127.0.0.1", port, join_s=10)
    leader.listen()
    gone = socket.create_connection(("127.0.0.1", port))
    ranks._send(gone, ranks.msgpack_io.pack({"rank": 1}))           # rank 1 joins, then goes
    leader.wait_joined()
    gone.close()
    with pytest.raises(ranks.GroupHalted, match="rank 1 left"):
        leader.run("call", [[1]], lambda: "fine")


def test_a_rank_that_never_joined_is_said_once_the_wait_is_over():
    leader = ranks.Group(0, 3, "127.0.0.1", _free_port(), join_s=0.3)
    leader.listen()
    with pytest.raises(ranks.GroupHalted, match="ranks 1, 2 of 3 did not join rank 0"):
        leader.wait_joined()


def test_a_call_once_rank_0_stopped_runs_on_no_rank():
    """A call that comes once rank 0's server stopped - an episode's end a robot sent as it left, still on the policy's
    thread at Ctrl-C - runs on no rank: rank 0 alone in it would hold what the others do not, and would wait forever in
    a collective of its model."""
    seen = []
    leader, thread = _pair(lambda op, args: seen.append(op))
    leader.close()
    thread.join(5)
    assert not thread.is_alive()
    ran = []
    with pytest.raises(ranks.GroupHalted, match="the server stopped"):
        leader.run("end", ["episode-1"], lambda: ran.append("rank 0"))
    assert ran == [] and seen == []


@pytest.mark.parametrize("rank_1_raises", [False, True], ids=["ran", "raised"])
def test_a_stop_while_a_call_runs_reaches_each_rank_after_the_call_and_its_word_on_it(rank_1_raises):
    """The server stopping while a call runs: the call finishes on every rank, rank 0 hearing each rank's word on it -
    answering with its own, or saying the rank that raised where it did not, as at any other time - and each rank is
    told the server stopped after it."""
    ops, had = [], threading.Event()

    def run_one(op, args):
        ops.append(op)
        had.set()
        if rank_1_raises:
            raise RuntimeError("CUDA error: out of memory")

    leader, thread = _pair(run_one)
    rank_0_on, answered = threading.Event(), []

    def local():
        assert rank_0_on.wait(5)
        return "rank 0's"

    def call():
        try:
            answered.append(leader.run("end", ["episode-1"], local))
        except ranks.GroupHalted as e:
            answered.append(str(e))

    calling = threading.Thread(target=call)
    calling.start()
    assert had.wait(5)                               # rank 1 ran the call; rank 0's own part runs on
    leader.close()                                   # Ctrl-C, while it does
    rank_0_on.set()
    calling.join(5)
    thread.join(5)
    said = "rank 1 raised where rank 0 did not: RuntimeError: CUDA error: out of memory"
    assert answered == [said if rank_1_raises else "rank 0's"] and ops == ["end"] and not thread.is_alive()


# ── processes of their own, as torchrun starts them ───────────────────────────────────────────────────────────────────
class _Servers:
    """The processes of one server, each one's output to a file of its own (never a pipe no one reads)."""

    def __init__(self, tmp: pathlib.Path, mode: str, world: int, *, started: "int | None" = None, **env) -> None:
        self.port, master, rankport = _free_port(), _free_port(), _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.logs, self.procs = [], []
        base = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT",
                                                                  ranks.RANKS_PORT_ENV, "LOCAL_RANK")}
        base["HOME"] = str(tmp)                    # what a server keeps for its next start (engine.kept) is the test's
        for rank in range(world if started is None else started):
            ranked = {} if world == 1 else {"WORLD_SIZE": str(world), "RANK": str(rank), "MASTER_ADDR": "127.0.0.1",
                                            "MASTER_PORT": str(master), ranks.RANKS_PORT_ENV: str(rankport)}
            log = tmp / f"{mode}-{world}-{rank}.log"
            self.logs.append(log)
            with open(log, "w") as out:
                self.procs.append(subprocess.Popen([sys.executable, str(SERVER), mode, str(self.port)],
                                                   env={**base, **ranked, **env}, stdout=out, stderr=subprocess.STDOUT))

    def ready(self, timeout: float = 120.0) -> None:
        import httpx

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for proc, log in zip(self.procs, self.logs):
                assert proc.poll() is None, f"a rank exited: {log.read_text()[-2000:]}"
            try:
                if httpx.get(self.url + "/ping", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise AssertionError("no rank 0 ready: " + " | ".join(log.read_text()[-500:] for log in self.logs))

    def stop(self) -> None:
        """Rank 0 first, as Ctrl-C at its launcher would end it: it tells each rank it stopped after every call it sent,
        and each returns once it ran them; any rank still up after that is stopped too."""
        for proc in self.procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)


def _acts(url: str, states: list) -> list:
    """A robot's answers on the platform's own Policy, one act after each observation."""
    np = pytest.importorskip("numpy")
    import sequence_ai

    out = []
    with sequence_ai.connect(url) as policy:
        policy.wait_until_ready(60)
        for state in states:
            policy.observe({"state": np.asarray(state, np.float32)})
            out.append(np.asarray(policy.act()["actions"]))
    return out


def _states():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    return [rng.standard_normal(7).astype(np.float32) for _ in range(5)]


def test_a_policy_split_across_two_ranks_answers_bit_for_bit_as_one_process_does(tmp_path):
    """Classifier-free guidance, its conditional branch on rank 0 and its unconditional one on rank 1, each sent to the
    other over gloo - every act answered as the same policy alone answers it, byte for byte."""
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    states = _states()
    answers = {}
    for world in (1, 2):
        servers = _Servers(tmp_path, "cfg", world)
        try:
            servers.ready()
            answers[world] = _acts(servers.url, states)
        finally:
            servers.stop()
    assert len(answers[2]) == len(states)
    assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(answers[1], answers[2]))


def test_every_rank_runs_every_call_of_a_policy_of_numpy_alone(tmp_path):
    """No torch in the policy, none in the engine's dispatch: rank 1 runs each call rank 0 runs - the warm-up's, each
    act's - and the answers are what one process gives."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    calls = tmp_path / "calls"
    states = _states()
    servers = _Servers(tmp_path, "plain", 2, SEQ_TEST_CALLS=str(calls))
    try:
        servers.ready()
        got = _acts(servers.url, states)
    finally:
        servers.stop()
    rank0, rank1 = (pathlib.Path(f"{calls}.{rank}").read_text().splitlines() for rank in (0, 1))
    assert rank0 == rank1 and len(rank0) == 2 * 2 + len(states)       # two warm-up runs at each size, then the acts
    assert all(np.array_equal(a, np.tanh(s * 3.0)) for a, s in zip(got, states))


def test_an_act_after_a_rank_died_is_refused_saying_which_rank(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    import sequence_ai
    from sequence_ai.errors import Unavailable

    servers = _Servers(tmp_path, "plain", 2)
    try:
        servers.ready()
        with sequence_ai.connect(servers.url) as policy:
            policy.wait_until_ready(60)
            policy.observe({"state": np.zeros(7, np.float32)})
            policy.act()
            servers.procs[1].kill()
            servers.procs[1].wait(10)
            policy.observe({"state": np.zeros(7, np.float32)})
            with pytest.raises(Unavailable, match="this server's ranks serve no more: rank 1 left"):
                policy.act()
    finally:
        servers.stop()


def test_a_policy_class_under_seq_serve_runs_its_observe_function_acts_and_episodes_on_every_rank(tmp_path):
    """`sequence serve` of a @seq.policy class as two ranks: each episode's frames reach every rank's observe function,
    and each act and each episode's end every rank, so every rank's copy holds what rank 0's does - and the robot's
    answers are what one process gives."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    states = _states()
    answers, calls = {}, {}
    for world in (1, 2):
        written = tmp_path / f"class-calls-{world}"
        servers = _Servers(tmp_path, "class", world, SEQ_TEST_CALLS=str(written),
                           SEQ_TEST_FOLDER=str(tmp_path / f"folders-{world}"))
        try:
            servers.ready()
            answers[world] = _acts(servers.url, states)
        finally:
            servers.stop()
        calls[world] = [pathlib.Path(f"{written}.{rank}").read_text().splitlines() for rank in range(world)]
    assert all(np.array_equal(a, b) for a, b in zip(answers[1], answers[2]))
    rank0, rank1 = calls[2]
    assert rank0 == rank1                                            # every observe, act and episode's end, on both
    acts = [line for line in rank0 if line.startswith("act ") and not line.startswith("act seq-")]
    assert len(acts) == len(states) and [line for line in rank0 if line.startswith("observe ")]


def test_each_ranks_policy_is_shut_down_before_a_sigterm_ends_it(tmp_path):
    """As a launcher told to stop, or systemd, sends it to every one of its processes."""
    pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    written = tmp_path / "class-calls"
    servers = _Servers(tmp_path, "class", 2, SEQ_TEST_CALLS=str(written), SEQ_TEST_FOLDER=str(tmp_path / "folders"))
    try:
        servers.ready()
        for proc in servers.procs:
            proc.send_signal(signal.SIGTERM)
        ended = [proc.wait(30) for proc in servers.procs]
    finally:
        servers.stop()
    assert ended == [-signal.SIGTERM] * 2, [log.read_text()[-2000:] for log in servers.logs]
    for rank in range(2):
        lines = pathlib.Path(f"{written}.{rank}").read_text().splitlines()
        assert lines[-1] == "shutdown" and lines.count("shutdown") == 1, (rank, lines[-3:])


@pytest.mark.parametrize("sent, ends", [(signal.SIGTERM, -signal.SIGTERM), (signal.SIGINT, 0)],
                         ids=["sigterm", "ctrl-c"])
def test_rank_0_told_to_stop_while_it_waits_for_the_others_ends_with_its_policy_shut_down(tmp_path, sent, ends):
    """One that never comes, as a rank whose weights did not load, is waited for no more."""
    pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    written = tmp_path / "class-calls"
    servers = _Servers(tmp_path, "class", 2, started=1, SEQ_TEST_CALLS=str(written),
                       SEQ_TEST_FOLDER=str(tmp_path / "folders"))
    rank_0 = servers.procs[0]
    try:
        until = time.monotonic() + 60
        while "Application startup complete." not in servers.logs[0].read_text():
            assert time.monotonic() < until and rank_0.poll() is None, servers.logs[0].read_text()[-2000:]
            time.sleep(0.05)
        time.sleep(1.0)
        began = time.monotonic()
        rank_0.send_signal(sent)
        ended = rank_0.wait(30)
        took = time.monotonic() - began
    finally:
        servers.stop()
    said = servers.logs[0].read_text()
    assert ended == ends and took < 6, (ended, took, said[-2000:])
    assert pathlib.Path(f"{written}.0").read_text().splitlines()[-1:] == ["shutdown"], said[-2000:]


def test_a_ctrl_c_to_every_rank_has_the_request_in_hand_answered_and_each_policy_shut_down(tmp_path):
    """As a terminal sends it, and torchrun once more: rank 0 answers, then tells the others that it stopped."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sequence_ai.base")
    import httpx

    from sequence_ai.network import msgpack_io

    written = tmp_path / "class-calls"
    servers = _Servers(tmp_path, "class", 2, SEQ_TEST_CALLS=str(written), SEQ_TEST_FOLDER=str(tmp_path / "folders"),
                       SEQ_TEST_ACT_S="3")
    answered: list = []
    try:
        servers.ready()
        posted = httpx.post(f"{servers.url}/observe", headers={"Content-Type": msgpack_io.MEDIA_TYPE},
                            content=msgpack_io.pack({"episode_id": "e-1", "skipped": [], "frames": [
                                {"seq": 0, "inputs": {"state": np.ones(7, np.float32)}}]}))
        assert posted.status_code == 200, posted.text
        asking = threading.Thread(target=lambda: answered.append(httpx.post(
            f"{servers.url}/act", json={"call": "act", "episode_id": "e-1", "seq": 1}, timeout=30)))
        asking.start()
        until = time.monotonic() + 30
        while "act e-1" not in pathlib.Path(f"{written}.1").read_text():
            assert time.monotonic() < until
            time.sleep(0.02)
        for proc in servers.procs * 2:
            proc.send_signal(signal.SIGINT)
        asking.join(30)
        ended = [proc.wait(30) for proc in servers.procs]
    finally:
        servers.stop()
    said = [log.read_text()[-2000:] for log in servers.logs]
    assert ended == [0, 0] and answered and answered[0].status_code == 200, (ended, answered, said)
    for rank in range(2):
        assert pathlib.Path(f"{written}.{rank}").read_text().splitlines()[-1] == "shutdown", (rank, said)


def test_each_rank_of_a_launcher_sees_its_own_card_alone():
    """own_card(): the LOCAL_RANK-th card where CUDA_VISIBLE_DEVICES named some, LOCAL_RANK where none; nothing for one
    process or with no LOCAL_RANK; a rank past the cards named is refused, saying so."""
    from sequence_ai.engine import ranks

    env = {"WORLD_SIZE": "2", "LOCAL_RANK": "1"}
    assert ranks.own_card(env) == "1" and env["CUDA_VISIBLE_DEVICES"] == "1"
    env = {"WORLD_SIZE": "2", "LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": "2,3"}
    assert ranks.own_card(env) == "3" and env["CUDA_VISIBLE_DEVICES"] == "3"
    for alone in ({"WORLD_SIZE": "1", "LOCAL_RANK": "0"}, {"WORLD_SIZE": "2", "RANK": "1"}, {}):
        assert ranks.own_card(alone) is None and "CUDA_VISIBLE_DEVICES" not in alone
    with pytest.raises(ValueError, match="LOCAL_RANK 1 has no card of its own"):
        ranks.own_card({"WORLD_SIZE": "2", "LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": "0"})
