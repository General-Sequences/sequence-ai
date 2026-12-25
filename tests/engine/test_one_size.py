# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy of one batch size alone, `@concurrent(sizes=[4])`: its infer is handed 4 rows at every call, however many
robots act, so an act's answer cannot change with how many others came with it. The rows no robot sent are the last
act's again, and what the policy answers them goes to nobody and is counted nowhere. The same in a deployment's copy
(the adapter), through serve() as `sequence serve` runs it, and in the check of its speed-ups. A list that begins with 1
is served as it was.

    python -m pytest -q tests/engine/test_one_size.py
"""
from __future__ import annotations

import asyncio
import json
import time
import types

import numpy as np
import pytest

pytest.importorskip("sequence_ai.base")

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec  # noqa: E402
from sequence_ai.engine.adapter import RegisteredAdapter  # noqa: E402
from sequence_ai.engine.batcher import Failed  # noqa: E402
from sequence_ai.engine.episodes import PolicyCopy  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402


class Rows:
    """Answers each row the row's own number and its seed, and adds how many rows it was handed: what a model whose last
    digits hang on its batch would do. Keeps the rows of each call."""

    def __init__(self):
        self.calls, self.episodes = [], []

    def infer(self, obs, *, seed=None):
        rows = obs["state"][:, 0].astype(int).tolist()
        if -1 in rows:
            raise RuntimeError("this row does not run")
        self.calls.append(rows)
        seeds = np.array([[s or 0] for s in seed])
        return {"actions": np.concatenate([obs["state"][:, :1], seeds, np.full((len(rows), 1), len(rows))], axis=1)}


class Remembers(Rows):
    def infer(self, obs, *, episode, seed=None):
        self.episodes.append([e.id for e in episode])
        return Rows.infer(self, obs, seed=seed)


class Slow(Rows):
    def infer(self, obs, *, seed=None):
        time.sleep(0.3)
        return Rows.infer(self, obs, seed=seed)


def _adapter(cls=Rows, sizes=(4,), episodes=None) -> RegisteredAdapter:
    cls.infer.__seq_concurrent__ = {"sizes": list(sizes), "collate": True}
    spec = PolicySpec(name="p", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), episodes=episodes)
    reg = PolicyRegistration(spec=spec, handler_ref=f"{__name__}:{cls.__name__}", bindings={SeqFlags.INFER: "infer"})
    a = RegisteredAdapter(cls, types.SimpleNamespace(registration=reg, cls=cls))
    a.load(None)
    return a


def _act(a, *numbers) -> list:
    """Acts of the robots `numbers` that come together, robot n's state n and its seed 10n."""
    return a.infer_batch(seeds=[10 * n for n in numbers], episode_ids=[f"e{n}" for n in numbers],
                         params=[None] * len(numbers),
                         latest=[{"state": np.array([n, 0.5], np.float32)} for n in numbers])


# ── a copy: any number of acts up to the size is one call of it ─────────────────────────────────────────────────────
@pytest.mark.parametrize("numbers, rows", [((1,), [1, 1, 1, 1]), ((1, 2, 3), [1, 2, 3, 3]),
                                           ((1, 2, 3, 4), [1, 2, 3, 4])])
def test_infer_is_handed_the_size_at_every_call_and_each_robot_its_own_row(numbers, rows):
    a = _adapter()
    answers = _act(a, *numbers)
    assert a._inst.calls == [rows]
    assert [answer["actions"].tolist() for answer in answers] == [[n, 10 * n, 4] for n in numbers]


def test_a_robots_answer_is_the_same_bytes_whoever_acts_with_it():
    alone = _act(_adapter(), 2)[0]["actions"].tobytes()
    for others in ((1, 2), (2, 1), (4, 3, 2, 1)):
        assert _act(_adapter(), *others)[others.index(2)]["actions"].tobytes() == alone
    one, two = _act(_adapter(sizes=(1, 2, 4)), 2)[0], _act(_adapter(sizes=(1, 2, 4)), 1, 2)[1]
    assert one["actions"].tobytes() != two["actions"].tobytes()    # with a size for each number of robots it is not


def test_the_rows_no_robot_sent_are_no_episodes_step():
    a = _adapter(Remembers, episodes="shared")
    _act(a, 1, 2)
    _act(a, 1)
    assert a._inst.calls == [[1, 2, 2, 2], [1, 1, 1, 1]] and a._inst.episodes == [["e1", "e2"], ["e1"]]
    assert {e: a._episodes[e].steps for e in ("e1", "e2")} == {"e1": 2, "e2": 1}


def test_an_act_that_fails_is_run_again_in_the_size_too():
    a = _adapter()
    assert all(isinstance(answer, Failed) and answer.together for answer in _act(a, 1, -1))
    assert _act(a, 1)[0]["actions"].tolist() == [1, 10, 4]


@pytest.mark.parametrize("numbers, calls", [((1,), [[1]]), ((1, 2, 3), [[1, 2, 3, 3]]), ((1, 2), [[1, 2]])])
def test_a_list_that_begins_with_1_is_called_as_it_was(numbers, calls):
    a = _adapter(sizes=(1, 2, 4))
    _act(a, *numbers)
    assert a._inst.calls == calls


# ── through serve(), as `sequence serve` runs it ────────────────────────────────────────────────────────────────────
async def _asked(app: App, method: str, path: str, body: bytes = b"", kind: str = "application/json"):
    sent, parts = [], [body]

    async def receive():
        if parts:
            return {"type": "http.request", "body": parts.pop(), "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    headers = [(b"content-type", kind.encode()), (b"content-length", str(len(body)).encode())]
    await app({"type": "http", "method": method, "path": path, "headers": headers}, receive, send)
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:]))


def _served(sizes=(4,), cls=Rows, **play) -> tuple[App, RegisteredAdapter]:
    a = _adapter(cls, sizes=sizes)
    copy = PolicyCopy(a)
    app = App(copy.call, batch=copy.batch, copy=copy, example={"state": np.array([9, 0.5], np.float32)}, **play)
    return app, a


async def _act_together(app: App, numbers, seq: int = 0) -> list:
    """An observation of each of the robots `numbers`, its `seq`th, and then an act of each at once."""
    for n in numbers:
        seen = {"state": np.array([n, 0.5], np.float32)}
        frames = {"episode_id": f"e{n}", "frames": [{"seq": seq, "inputs": seen}], "skipped": []}
        assert (await _asked(app, "POST", "/observe", msgpack_io.pack(frames), msgpack_io.MEDIA_TYPE))[0] == 200
    acts = [json.dumps({"call": "act", "episode_id": f"e{n}", "seq": seq + 1}).encode() for n in numbers]
    return await asyncio.gather(*(_asked(app, "POST", "/act", act) for act in acts))


def test_through_serve_robots_that_act_together_share_one_call_of_the_size_and_each_gets_its_own():
    app, a = _served()
    try:
        together = asyncio.run(asyncio.wait_for(_act_together(app, (1, 2, 3)), 30))
        assert [(status, said["outputs"]["actions"][0]) for status, said in together] == [(200, 1), (200, 2), (200, 3)]
        calls = [rows for rows in a._inst.calls if rows[0] != 9]                    # not its warm-up's
        assert calls and all(len(rows) == 4 for rows in a._inst.calls)
        # as many were sent as came: what filled the size up is no act of the server's counts
        assert sum(size * n for size, n in app._batcher.sent.items()) == 3 and app._batcher.reruns == 0
    finally:
        app.close()


def test_through_serve_every_robot_up_to_the_size_is_seated_by_what_one_call_of_it_takes(monkeypatch):
    """A call takes as long for one robot as for four: four are seated where four fit one call, though two calls one
    after the other would come too late."""
    from sequence_ai.engine import slack

    monkeypatch.setattr(slack, "RUNS", 3)

    async def seats(sizes, slow):
        app, a = _served(sizes, hz=10, action_chunk_valid_len=8, action_chunk_replan_at=4)
        try:
            await app._warm_up()
            assert app._state == "ready", app.failure
            table = app._fleet.table
            assert table.sizes() == sorted(sizes) and all(len(rows) in sizes for rows in a._inst.calls)
            for size in sizes:                                      # the times of a model, in place of this one's
                table.drop(size)
                for _ in range(3):
                    table.add(size, slow[size])
            return (await app._fleet.count([]))[0]
        finally:
            app.close()

    assert asyncio.run(asyncio.wait_for(seats([4], {4: 120.0}), 60)) == 4
    assert asyncio.run(asyncio.wait_for(seats([1, 4], {1: 120.0, 4: 120.0}), 60)) < 4


def test_through_serve_calls_two_robots_share_say_what_the_size_takes_here(monkeypatch):
    """Two robots never fill a call of 4, and each of theirs is one all the same: where it takes longer than the warm-up
    timed, fewer robots are seated. Kept as calls of 2, which no seat is counted by, they would never say so."""
    from sequence_ai.engine import slack

    monkeypatch.setattr(slack, "RUNS", 3)
    app, _ = _served(cls=Slow, hz=10, action_chunk_valid_len=8, action_chunk_replan_at=4)

    async def go():
        await app._warm_up()
        fleet = app._fleet
        fleet.table.drop(4)
        for _ in range(3):
            fleet.table.add(4, 120.0)
        before = (await fleet.count([]))[0]
        for seq in range(5):
            assert [status for status, _ in await _act_together(app, (1, 2), seq)] == [200, 200]
        return before, (await fleet.count([]))[0], fleet.table.sizes()

    try:
        assert asyncio.run(asyncio.wait_for(go(), 60)) == (4, 1, [4])
    finally:
        app.close()


# ── the check of its speed-ups ──────────────────────────────────────────────────────────────────────────────────────
def test_the_speed_ups_are_tried_on_the_size_alone_also_where_the_samples_acts_do_not_stack():
    from seq import serve_local

    handed = []

    def infer(obs):
        handed.append(len(obs["front"]))
        return {"actions": np.zeros((len(obs["front"]), 2))}

    call = serve_local._call(infer, [4], True, False)
    alike, larger = {"front": np.zeros((4, 6, 3), np.uint8)}, {"front": np.zeros((5, 7, 3), np.uint8)}
    assert len(call([alike] * 4)) == 4 and handed == [4]
    assert len(call([alike, larger, alike, larger])) == 4 and handed == [4] * 5    # each apart, filled up to the size
