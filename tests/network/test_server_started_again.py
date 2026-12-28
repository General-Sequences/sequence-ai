# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A server started again in the middle of an episode has none of what its policy kept of it: an act answered there would
be from a state that began part way, its robot told nothing - an observe function that keeps each observation has the
newest alone, a count of acts begins again, under the same episode. So the episode of a policy that keeps one - by an
observe function, its hook or its plans, or handed its seq.Episode - is refused there (409 episode_lost), and its robot
goes on in a new episode, the newest observation its first, saying so. A policy that reads the newest observation alone
goes on as it was.

What must not be taken for it: a robot back on the server it was on, after a few seconds or half a minute; an episode
whose first observations were left out, the first of them 0; one its server forgot after 300 s with no post or act,
whose policy has it still; an observation missing of an episode its server has, which is waited for and named.

    python -m pytest -q tests/network/test_server_started_again.py
"""
from __future__ import annotations

import threading
import time
import warnings

import numpy as np
import pytest

pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")
pytest.importorskip("sequence_ai.base")

import sequence_ai  # noqa: E402
from sequence_ai._core import worker_stream  # noqa: E402
from sequence_ai.act import waits  # noqa: E402
from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from sequence_ai.errors import SequencesError, Unavailable  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.network._slow_line import _SlowLine  # noqa: E402
from tests.network.test_stream import _serving  # noqa: E402

RESET = "episode was reset"
FIRSTS: dict = {}                    # the step each episode began with on its policy's observe function (_Steps)


class _Steps:
    """Keeps each observation of an episode in its state, by its observe function, begun by its hook."""

    def on_episode(self, episode):
        if episode.phase == "start":
            episode.state["seen_user"] = []

    def update(self, obs, episode, step):
        if not episode.state["seen_user"]:
            FIRSTS[episode.id] = step
        episode.state["seen_user"].append(int(obs["x"]))

    def act(self, episode):
        return {"seen": list(episode.state["seen_user"]), "episode": episode.id}


class _Counts:
    """Counts its acts in its episode's state."""

    def act(self, obs, episode):
        episode.state["acts_user"] = episode.state.get("acts_user", 0) + 1
        return {"x": int(obs["x"]), "acts": episode.state["acts_user"], "episode": episode.id}


class _History:
    """Reads what its robot observed of the episode (seq.observations) and was answered (seq.actions)."""

    def act(self, obs, episode):
        return {"x": int(obs["x"]), "observed": len(episode.state.get("seq.observations", [])),
                "answered": len(episode.state.get("seq.actions", [])), "episode": episode.id}


class _Plans:
    """Plans for each of its episodes (@seq.plan), and is handed them."""

    def act(self, obs, episode):
        return {"x": int(obs["x"]), "plans": len(episode.state.get("seq.plans", [])), "episode": episode.id}

    def plan_user(self, robot):
        return "a plan"


class _Begins:
    """Keeps each episode on itself, from its hook: its act function is handed no episode."""

    def __init__(self):
        self.acts, self.now = {}, None

    def on_episode(self, episode):
        if episode.phase == "start":
            self.acts[episode.id], self.now = 0, episode.id

    def act(self, obs):
        self.acts[self.now] += 1
        return {"x": int(obs["x"]), "acts": self.acts[self.now], "episode": self.now}


class _Reads:
    """Reads the newest observation alone, handed no episode."""

    def act(self, obs):
        return {"x": int(obs["x"])}


KEEPS = {
    "an observe function": (_Steps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update",
                                     SeqFlags.ON_EPISODE: "on_episode"}),
    "an act function handed its episode": (_Counts, {SeqFlags.INFER: "act"}),
    "what was observed and answered": (_History, {SeqFlags.INFER: "act"}),
    "plans": (_Plans, {SeqFlags.INFER: "act", SeqFlags.PLAN: "plan_user"}),
    "a hook": (_Begins, {SeqFlags.INFER: "act", SeqFlags.ON_EPISODE: "on_episode"}),
}


def _keeping(kind: str) -> serving.App:
    cls, bindings = KEEPS[kind]
    copy = _copy(cls, bindings, every_s=60.0 if SeqFlags.PLAN in bindings else None)
    return serving.App(copy.call, copy=copy)


def _function() -> serving.App:
    return serving.App(lambda o: {"x": int(o["x"])})


def _class_of_the_newest() -> serving.App:
    copy = _copy(_Reads, {SeqFlags.INFER: "act"})
    return serving.App(copy.call, copy=copy)


def _running(app: serving.App, port: int = 0):
    """`app` on a port of this machine - `port`, else a free one: its address, and what stops it."""
    server = serving._uvicorn(app, "warning")
    sockets = serving._listen("127.0.0.1", port)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    def stop() -> None:
        server.should_exit = True
        thread.join(10)
        app.close()
    return serving._url(sockets[0]), stop


def _acts(policy_user, numbers) -> list:
    out = []
    for k in numbers:
        policy_user.observe({"x": np.int64(k)})
        out.append(policy_user.act())
    return out


def _resets(said) -> list:
    return [str(w.message) for w in said if RESET in str(w.message)]


@pytest.mark.parametrize("kind", KEEPS)
def test_a_policy_that_keeps_its_episodes_begins_one_anew_on_a_server_started_again(kind):
    FIRSTS.clear()
    url, stop = _running(_keeping(kind))
    port = int(url.rsplit(":", 1)[1])
    try:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user:
            before = _acts(policy_user, range(3))
            stop()
            _, stop = _running(_keeping(kind), port)
            policy_user.observe({"x": np.int64(3)})
            with pytest.warns(UserWarning, match=RESET):
                after = policy_user.act()
            later = _acts(policy_user, range(4, 6))
    finally:
        stop()
    old = {answer["episode"] for answer in before}
    assert len(old) == 1 and after["episode"] not in old                 # a new episode, its robot told
    assert {answer["episode"] for answer in later} == {after["episode"]}
    if kind == "an observe function":
        assert [a["seen"] for a in before] == [[0], [0, 1], [0, 1, 2]]
        assert (after["seen"], later[-1]["seen"]) == ([3], [3, 4, 5])  # the newest its first
        assert set(FIRSTS.values()) == {0}                              # never handed an episode part way through
    elif kind in ("an act function handed its episode", "a hook"):
        assert ([a["acts"] for a in before], after["acts"], later[-1]["acts"]) == ([1, 2, 3], 1, 3)
    elif kind == "what was observed and answered":
        assert after["x"] == 3 and after["observed"] <= 1 and after["answered"] == 0
    else:
        assert (after["x"], later[-1]["x"]) == (3, 5)


def test_red_what_is_on_its_way_of_the_episode_it_lost_holds_up_no_act(monkeypatch):
    """Its camera goes on as its act is asked, and makes more than its line brings in 6 s. Its server, one from before
    it could be asked by the first of them, says that it lost the episode once it has what goes before that act: the act
    goes again on another connection, ahead of the rest."""
    pictures, asked = np.random.default_rng(0).integers(0, 256, (16, 128, 160, 3), np.uint8), threading.Event()
    submit = worker_stream.WorkerStream.submit

    def noted(stream, method, path, *args, **more):
        if path == "/act":
            asked.set()
        return submit(stream, method, path, *args, **more)
    apps = [_keeping("an observe function") for _ in range(2)]
    for app in apps:
        app._formats = app._formats.replace(serving.LOST_FORMAT.encode(), b"x-seq-none/1")
    (url, stop), (again, stop_again) = map(_running, apps)
    line = _SlowLine(url, 1e9)
    try:
        with sequence_ai.connect(line.url, token="", timeout_s=60.0) as policy_user:
            _acts(policy_user, range(3))

            def sees(numbers) -> None:
                for k in numbers:
                    policy_user.observe({"x": np.int64(k), "cam": pictures[k % 16]})
            line._to, line.rate = int(again.rsplit(":", 1)[1]), 500_000
            stop()
            sees(range(3, 11))
            monkeypatch.setattr(worker_stream.WorkerStream, "submit", noted)
            camera = threading.Thread(target=lambda: asked.wait(30) and sees(range(11, 63)), daemon=True)
            camera.start()
            began = time.monotonic()
            with pytest.warns(UserWarning, match=RESET) as said:
                after = policy_user.act()
            took = time.monotonic() - began
            camera.join(30)
            later = _acts(policy_user, [63])
    finally:
        stop()
        stop_again()
        line.close()
    print(f"answered after {took:.1f} s: {after['seen']}, {later[0]['seen']}")
    assert took < 4.0 and len(_resets(said)) == 1
    assert min(after["seen"]) > 10 and later[0]["seen"] == list(range(after["seen"][0], 64))


@pytest.mark.parametrize("make", [_function, _class_of_the_newest], ids=["a function", "a class handed no episode"])
def test_a_policy_that_reads_the_newest_alone_goes_on_where_its_server_started_again(make):
    url, stop = _running(make())
    try:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user:
            assert [a["x"] for a in _acts(policy_user, range(3))] == [0, 1, 2]
            stop()
            _, stop = _running(make(), int(url.rsplit(":", 1)[1]))
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                assert [a["x"] for a in _acts(policy_user, range(3, 6))] == [3, 4, 5]
    finally:
        stop()
    assert _resets(said) == []


@pytest.mark.parametrize("away_s", [0.0, 3.0, 30.0], ids=["not cut", "cut for 3 s", "cut for 30 s"])
def test_an_episode_goes_on_where_its_robot_comes_back_to_the_server_it_was_on(away_s):
    """Its stream cut under it, and nothing sent for a while: its server has the episode, and its policy all of it."""
    with _serving(_keeping("an observe function")) as url:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user:
            _acts(policy_user, range(3))
            if away_s:
                policy_user._t._worker._stream._sock.shutdown(2)
                time.sleep(away_s)
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                assert [a["seen"] for a in _acts(policy_user, range(3, 5))] == [[0, 1, 2, 3], [0, 1, 2, 3, 4]]
    assert _resets(said) == []


@pytest.mark.parametrize("let_go", [False, True], ids=["its policy keeps it", "its policy let it go too"])
def test_an_episode_its_server_forgot_goes_on_where_its_policy_has_it(let_go):
    """No post or act of it for longer than a server keeps an episode's observations (its store's 300 s): the copy of
    its policy has it still - or, where that ended it as well, the robot goes on in a new episode."""
    app = _keeping("an observe function")
    store, past, clock = app._plane.store, [0.0], app._plane.store._clock
    store._clock = lambda: clock() + past[0]
    with _serving(app) as url:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user:
            _acts(policy_user, range(3))
            if let_go:
                (kept,) = list(store._eps)
                app._plane.copy._adapter.episode_reset(kept)
            past[0] = store._ttl_s + 1.0
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                seen = _acts(policy_user, [3])[0]["seen"]
    assert (seen, bool(_resets(said))) == (([3], True) if let_go else ([0, 1, 2, 3], False))


def _post(url: str, path: str, body: dict):
    return httpx.post(url + path, json=body, timeout=20.0)


def _observed(url: str, numbers, skipped=()) -> None:
    posted = _post(url, "/observe", {"episode_id": "e", "skipped": list(skipped),
                                     "frames": [{"seq": n, "inputs": {"x": n}} for n in numbers]})
    assert posted.status_code == 200, posted.text


@pytest.mark.parametrize("numbers, skipped, lost", [([0], [], False), ([7], range(7), False), ([7], [], True),
                                                    ([1], [], True)],
                         ids=["from 0", "from 0, the rest left out", "past 0", "from 1"])
@pytest.mark.parametrize("kind", ["an act function handed its episode", None], ids=["a class that keeps it",
                                                                                   "a function"])
def test_an_episode_a_server_never_had_is_lost_there_where_its_first_is_past_0_and_its_policy_keeps_it(
        numbers, skipped, lost, kind):
    """As a robot's client that is not this SDK posts it: the first number of an episode is 0, so one from 1 is one
    begun elsewhere too."""
    with _serving(_keeping(kind) if kind else _function()) as url:
        _observed(url, numbers, skipped)
        act = _post(url, "/act", {"call": "act", "episode_id": "e", "seq": numbers[-1] + 1})
    if lost and kind:
        assert act.status_code == 409, act.text
        assert {k: act.json()["details"][k] for k in ("reason", "cause")} == {"reason": "episode_lost",
                                                                             "cause": "not_saved"}
    else:
        assert act.status_code == 200, act.text


def test_an_observation_missing_of_an_episode_its_server_has_is_waited_for_and_named():
    with _serving(_keeping("an observe function")) as url:
        _observed(url, range(3))
        assert _post(url, "/act", {"call": "act", "episode_id": "e", "seq": 3}).status_code == 200
        _observed(url, [5])
        act = _post(url, "/act", {"call": "act", "episode_id": "e", "seq": 6})
    assert act.status_code == 409 and act.json()["details"] == {"reason": "frames_missing", "from": 3}, act.text


def test_a_robot_whose_server_started_again_with_another_token_is_told_and_never_answered():
    """`sequence serve` makes a token of its own each time it starts, unless it is given one: the robot's is no longer
    its server's."""
    called = []

    def counted(observation):
        called.append(int(observation["x"]))
        return {"x": int(observation["x"])}

    url, stop = _running(serving.App(counted, token="first"))
    try:
        with sequence_ai.connect(url, token="first", timeout_s=10.0) as policy_user:
            assert _acts(policy_user, [0])[0]["x"] == 0
            stop()
            _, stop = _running(serving.App(counted, token="second"), int(url.rsplit(":", 1)[1]))
            with pytest.raises(SequencesError):
                _acts(policy_user, [1])
    finally:
        stop()
    assert called == [0]


def test_which_policies_keep_their_episodes():
    """What makes a policy's episode one a server that has none of it cannot answer from: an observe function, a hook,
    plans, or an act function handed its episode - and, of a batch, its episodes."""
    class _Batched:
        def act(self, obs):
            return [{"x": 0} for _ in obs]

    class _BatchedEpisodes:
        def act(self, obs, *, episode):
            return [{"x": 0} for _ in obs]

    for cls in (_Batched, _BatchedEpisodes):
        cls.act.__seq_concurrent__ = {"sizes": [1, 2], "collate": False}
    kept = {kind: _copy(cls, bindings).keeps_state for kind, (cls, bindings) in KEEPS.items() if kind != "plans"}
    assert kept == {kind: True for kind in KEEPS if kind != "plans"}
    assert _copy(_Plans, KEEPS["plans"][1], every_s=60.0).keeps_state
    assert not _copy(_Reads, {SeqFlags.INFER: "act"}).keeps_state
    assert (_copy(_Batched, {SeqFlags.INFER: "act"}).keeps_state,
            _copy(_BatchedEpisodes, {SeqFlags.INFER: "act"}).keeps_state) == (False, True)


@pytest.mark.parametrize("make", [_function, lambda: _keeping("an observe function")],
                         ids=["reads the newest", "reads each"])
def test_red_a_robot_told_that_its_server_is_gone_moves_next_on_a_new_picture(make):
    """Its server is started again as its next act waits with a picture some seconds old. A robot that stands already is
    told so, and the act after, on a new one, is answered at once."""
    url, stop = _running(make())
    back: dict = {}

    def start_again() -> None:
        time.sleep(2.0)
        back["stop"] = _running(make(), int(url.rsplit(":", 1)[1]))[1]

    again = threading.Thread(target=start_again, daemon=True)
    try:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _acts(policy_user, range(3))
            stop()
            stop, told = None, []
            for k in (3, 4):
                policy_user.observe({"x": np.int64(k)})
                if k == 4:
                    again.start()
                with pytest.raises(Unavailable) as raised:
                    policy_user.act()
                told.append(raised.value.details["reason"])
            began = time.monotonic()
            after = _acts(policy_user, [5])[0]
            took = time.monotonic() - began
    finally:
        if again.ident is not None:
            again.join(30)
        for end in (stop, back.get("stop")):
            if end is not None:
                end()
    assert told == ["network", "waited"]
    assert (after["seen"][-1] if "seen" in after else after["x"]) == 5 and took < 1.0, (after, took)


def test_a_robot_slow_by_itself_is_answered_as_ever_once_its_server_is_back():
    """Its own code takes longer from each picture to its act than a new picture may be old: that is no wait for a
    connection, and it is told so once, as its server is gone, not at every act after."""
    url, stop = _running(_function())
    try:
        with sequence_ai.connect(url, token="", timeout_s=20.0) as policy_user:
            _acts(policy_user, range(3))
            stop()
            policy_user.observe({"x": np.int64(3)})
            with pytest.raises(Unavailable):
                policy_user.act()
            _, stop = _running(_function(), int(url.rsplit(":", 1)[1]))
            policy_user.observe({"x": np.int64(4)})
            time.sleep(waits.NEW_S + 0.5)
            assert policy_user.act()["x"] == 4
    finally:
        stop()


def test_an_act_that_reads_the_robot_goes_on_once_its_server_killed_under_it_is_back():
    """connect(observe=): the server is gone at an act and back 1.5 s later. The act waits for it, reads the robot once
    it serves, and is answered from that read - not raised at once with its wait to RUN_WAIT_S unspent, which would end
    the loop /docs/run/ writes."""
    reads: list = []

    def read_user():
        reads.append(time.monotonic())
        return {"x": np.int64(len(reads))}

    url, stop = _running(_function())
    port = int(url.rsplit(":", 1)[1])
    back: dict = {}

    def start_again() -> None:
        time.sleep(1.5)
        back["stop"] = _running(_function(), port)[1]
        back["at"] = time.monotonic()

    try:
        with sequence_ai.connect(url, token="", timeout_s=20.0, observe=read_user) as policy_user:
            assert policy_user.act()["x"] == 1
            stop()
            stop = None
            threading.Thread(target=start_again, daemon=True).start()
            answer = policy_user.act()
    finally:
        for end in (stop, back.get("stop")):
            if end is not None:
                end()
    assert reads[answer["x"] - 1] >= back["at"] - 0.05            # answered from a read made once its server was back
