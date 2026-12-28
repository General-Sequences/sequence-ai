# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy's one hook for both ends of an episode, @seq.on_episode, as the server runs it (sequence_ai/engine/adapter.py,
the class a deployment's worker and `sequence serve` share): handed the episode's seq.Episode as it begins on a copy -
before its first frame or act there, episode.phase "start" - and as it ends, "end", the same Episode between; one that
raises as the episode begins fails that episode alone, said by its frame and every act of it until it ends, and one that
raises at its end is said on the server's log; an episode that never began on a copy has no end there; episode.local is
the episode's and the server's alone; and a policy that marks @seq.reset is refused where it is loaded.

    python -m pytest -q tests/engine/test_adapter_episodes.py
"""
from __future__ import annotations

import json
import types

import pytest

pytest.importorskip("sequence_ai.base")

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base.by_name import RESET_GONE  # noqa: E402
from sequence_ai.base.codec import marked  # noqa: E402
from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec  # noqa: E402
from sequence_ai.engine import adapter, record  # noqa: E402
from sequence_ai.engine.convert import ConversionError  # noqa: E402
from sequence_ai.engine.failed import SAID  # noqa: E402
from sequence_ai.network.frames import PictureRefused, screen  # noqa: E402

HOOKED = {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "on_episode"}


class _Hooked:
    """A class that keeps each episode in its seq.Episode: what it saw in episode.state, a history of its server's alone
    in episode.local, both begun as the episode starts; `broken`, the episode ids its hook raises on as they begin, and
    `end_broken` as they end."""

    broken: set = set()
    end_broken: set = set()

    def __init__(self):
        self.calls = []

    def on_episode(self, episode):
        own = {k: v for k, v in episode.state.items() if not k.startswith("seq.")}   # less the server's record
        self.calls.append((episode.phase, episode.id, own, dict(episode.local)))
        if episode.phase == "start":
            if episode.id in self.broken:
                raise ValueError("no gripper")
            episode.state["seen"], episode.local["history"] = [], []
        elif episode.id in self.end_broken:
            raise ValueError("the log is full")

    def update(self, obs, episode):
        episode.state["seen"].append(obs["x"])
        episode.local.setdefault("history", []).append(f"frame {obs['x']}")   # none after a switch: begun again

    def act(self, episode):
        return {"seen": list(episode.state["seen"]), "phase": episode.phase}


class _Plain(_Hooked):
    """With no observe function: its act function handed each act's inputs, and the episode."""

    def act(self, obs, episode):
        return {"x": obs["x"], "begun": episode.state.get("seen") == []}


def _adapter(bindings=None, *, episodes="own", cls=_Hooked) -> adapter.RegisteredAdapter:
    spec = PolicySpec(name="h", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), episodes=episodes)
    reg = PolicyRegistration(spec=spec, handler_ref=f"{__name__}:{cls.__name__}", bindings=bindings or HOOKED)
    a = adapter.RegisteredAdapter(cls, types.SimpleNamespace(registration=reg, cls=cls))
    a.load(None)
    return a


@pytest.fixture(autouse=True)
def _none_broken(monkeypatch):
    monkeypatch.setattr(_Hooked, "broken", set())
    monkeypatch.setattr(_Hooked, "end_broken", set())


def test_its_hook_runs_as_an_episode_begins_and_as_it_ends_with_the_same_episode_its_phase_said_then_alone():
    a = _adapter()
    assert a.observe({"x": 1}, episode_id="e1", seq=0) == {"ok": True}       # its first frame begins it
    assert a.observe({"x": 2}, episode_id="e1", seq=1) == {"ok": True}
    assert a.infer(episode_id="e1") == {"seen": [1, 2], "phase": None}
    begun = a._episodes["e1"]
    a.episode_reset("e1")
    assert a._inst.calls == [("start", "e1", {}, {}),
                             ("end", "e1", {"seen": [1, 2]}, {"history": ["frame 1", "frame 2"]})]
    assert begun.phase is None                                                 # said while its hook runs alone
    b = _adapter({SeqFlags.INFER: "act", SeqFlags.ON_EPISODE: "on_episode"}, cls=_Plain)   # its first frame begins it
    assert b.observe({"x": 0}, episode_id="e2", seq=0) == {"ok": True}
    assert b.infer(episode_id="e2") == {"x": 0, "begun": True}
    assert b._inst.calls == [("start", "e2", {}, {})]


def test_an_episode_whose_hook_raises_as_it_begins_fails_alone_said_by_its_every_act_and_begins_again_once_ended():
    _Hooked.broken = {"bad"}
    a = _adapter()
    said = "@on_episode raised as the episode began: ValueError: no gripper"
    assert a.observe({"x": 1}, episode_id="bad", seq=0) == {"ok": False, "error": said, "reason": None}
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"^{said}$") as raised:
            a.infer(episode_id="bad")
        assert isinstance(raised.value.__cause__, ValueError)                  # its own error under it
    assert [c[:2] for c in a._inst.calls] == [("start", "bad")]                # not run again for the same episode
    assert "bad" not in a._episodes
    assert a.observe({"x": 5}, episode_id="good", seq=0) == {"ok": True}      # another episode begins as ever
    assert a.infer(episode_id="good")["seen"] == [5]
    assert a.episode_reset("bad") is None                                      # it never began: no end of its own
    assert [c[:2] for c in a._inst.calls] == [("start", "bad"), ("start", "good")]
    _Hooked.broken = set()
    assert a.observe({"x": 7}, episode_id="bad", seq=0) == {"ok": True}       # ended, it begins anew
    assert a.infer(episode_id="bad")["seen"] == [7]


class _Latest:
    """No observe function and no hook: its act function handed its episode's latest observation."""

    def act(self, obs):
        return {"seen": [obs["x"]]}


class _Batch(_Hooked):
    def act(self, episode):
        return [{"seen": list(e.state["seen"])} for e in episode]


@pytest.mark.parametrize("cls, bindings", [
    (_Hooked, HOOKED), (_Latest, {SeqFlags.INFER: "act"}), (_Batch, HOOKED),
], ids=["keeps its state from its observe function", "no observe function", "batches"])
def test_an_episode_whose_frame_failed_answers_no_act_however_many_others_fail_after_it(cls, bindings):
    """Why each failed is kept for as many episodes as a copy keeps observations of (64). An older episode let go of
    was answered again: from its state, its later frames observed with that one missing - and its frames, from the next
    on, as if none had failed. It is refused all the same, saying to start a new one, which is answered as ever."""
    if cls is _Batch:
        cls.act.__seq_concurrent__ = {"sizes": [1, 2], "collate": False}
    a = _adapter(bindings, episodes="shared" if cls is not _Latest else None, cls=cls)
    assert a.observe({"x": 1}, episode_id="older", seq=0) == {"ok": True}
    for eid in ["older", *(f"newer-{n}" for n in range(70))]:
        refused = a.observe({"x": 2, "seq.mine": 1}, episode_id=eid, seq=1)
        assert refused["ok"] is False and refused["reason"] == "reserved_key"
    assert a.observe({"x": 3}, episode_id="older", seq=2) == {"ok": False, "error": SAID, "reason": "observation"}
    said = "frame 1 was refused: "
    for eid, why in (("older", SAID), ("newer-69", said)):
        with pytest.raises(ConversionError) as refused:
            a.infer(episode_id=eid)
        assert str(refused.value).startswith(why) and refused.value.reason == ("observation" if why is SAID else
                                                                               "reserved_key")
    assert a.observe({"x": 5}, episode_id="anew", seq=0) == {"ok": True}
    if cls is _Batch:
        older, anew = a.infer_batch(seeds=[None] * 2, episode_ids=["older", "anew"], params=[None] * 2)
        assert str(older.error) == SAID and anew == {"seen": [5]}
    else:
        assert a.infer(episode_id="anew")["seen"] == [5]
    a.episode_reset("newer-69")                                # its robot's end clears what is kept of one, as ever
    assert a.observe({"x": 7}, episode_id="newer-69", seq=0) == {"ok": True}
    # nothing of the refused one was observed past its failure, nor begun again
    if cls is not _Latest:
        assert [c[:2] for c in a._inst.calls if c[1] == "older"] in ([], [("start", "older")])


@pytest.mark.parametrize("cls, bindings", [(_Hooked, HOOKED), (_Latest, {SeqFlags.INFER: "act"})],
                         ids=["an observe function", "no observe function"])
def test_a_frame_that_does_not_decode_is_its_robots_to_put_right(cls, bindings):
    """None of the policy's code has seen it: told "observe raised", its author looks for the fault in his own."""
    a = _adapter(bindings, episodes="own" if cls is _Hooked else None, cls=cls)
    assert a.observe({"x": 1}, episode_id="e", seq=0) == {"ok": True}
    bad = {"x": {marked.MARK: "depth", "v": 2, "codec": "zstd-delta", "dtype": "<u2", "shape": [2], "data": b""}}
    refused = a.observe(bad, episode_id="e", seq=1)
    assert refused["reason"] == "observation" and refused["error"].startswith("frame 1 was refused: ")
    with pytest.raises(ConversionError) as said:
        a.infer(episode_id="e")
    assert str(said.value) == refused["error"]


def test_an_episode_pushed_out_of_its_copy_is_still_refused():
    """The copy keeps as many as its server places on it: one pushed out by others, its end never having reached the
    copy, may go on - and began again there, its failure forgotten."""
    a = _adapter(episodes="shared")
    a.observe({"x": 1}, episode_id="failed", seq=0)
    assert a.observe({"x": 2, "seq.mine": 1}, episode_id="failed", seq=1)["ok"] is False
    for eid in ("e1", "e2"):
        a.observe({"x": 1}, episode_id=eid, seq=0)
        a.infer(episode_id=eid, keep=2)
    assert "failed" not in a._episodes                         # pushed out, its on_episode run as it ended
    assert a.observe({"x": 3}, episode_id="failed", seq=2)["reason"] == "reserved_key"
    with pytest.raises(ConversionError, match="frame 1 was refused"):
        a.infer(episode_id="failed")


def test_a_hook_that_raises_as_an_episode_ends_is_said_on_the_servers_log_and_the_episode_ends(capsys):
    _Hooked.end_broken = {"e1"}
    a = _adapter()
    a.observe({"x": 1}, episode_id="e1", seq=0)
    assert a.episode_reset("e1") is None
    assert "e1" not in a._episodes
    assert "@on_episode for episode e1 raised ValueError: the log is full" in capsys.readouterr().out


def test_an_episode_that_never_began_on_a_copy_or_ended_there_already_has_no_end_there():
    """Its hook runs once as each episode begins and once as it ends: an episode placed on a copy that never saw a frame
    or act of it has no end there, nor one pushed out to make room, whose end ran then."""
    a = _adapter(episodes="shared")
    assert a.episode_reset("placed") is None
    a.observe({"x": 1}, episode_id="e1", seq=0)
    a.observe({"x": 2}, episode_id="e2", seq=0)
    a.observe({"x": 3}, episode_id="e3", seq=0)
    a.infer(episode_id="e3", keep=2)               # the copy keeps two: e1 pushed out
    assert [c[:2] for c in a._inst.calls] == [("start", "e1"), ("start", "e2"), ("start", "e3"), ("end", "e1")]
    a.episode_reset("e1")
    assert [c[:2] for c in a._inst.calls].count(("end", "e1")) == 1


def test_an_episode_taken_on_from_its_saved_state_goes_on_without_a_start_its_local_empty_and_ends_as_any():
    a = _adapter()
    assert a.restore_episode("e1", state={"seen": [1, 2]}, steps=1, through=1) is True
    assert a._episodes["e1"].local == {}                                       # never saved: begun on the first server
    assert a._inst.calls == []                                                 # it goes on rather than begins
    assert a.observe({"x": 3}, episode_id="e1", seq=2) == {"ok": True}
    assert a.infer(episode_id="e1")["seen"] == [1, 2, 3]
    a.episode_reset("e1")
    assert [c[:2] for c in a._inst.calls] == [("end", "e1")]


def test_what_it_kept_is_of_the_types_it_was_on_the_server_it_goes_on_at():
    """Saved by one server and handed another as JSON carries it, the types beside the state: said by none, as an older
    server's is, the state is what JSON made of it."""
    first, second, older = _adapter(), _adapter(), _adapter()
    first.observe({"x": 1}, episode_id="e1", seq=0)
    first._episodes["e1"].state.update(grip=(0.5, 2), held={3: "cup"})
    kept = json.loads(json.dumps(first.state_snapshot(["e1"])["e1"]))
    assert kept["state"] == {"seen": [1], "grip": [0.5, 2], "held": {"3": "cup"}}
    second.restore_episode("e1", state=kept["state"], types=kept["types"], through=kept["through"])
    older.restore_episode("e1", state=kept["state"], through=kept["through"])
    held = [{k: a._episodes["e1"].state[k] for k in kept["state"]} for a in (second, older)]
    assert held == [{"seen": [1], "grip": (0.5, 2), "held": {3: "cup"}}, kept["state"]]


def _filmed(n: int, keyframes: set) -> list:
    """`n` observations with a camera's picture each, as their robot's SDK encodes it: its keyframes those of
    `keyframes`."""
    np = pytest.importorskip("numpy")
    camera, made = marked.encoder("video", clock=lambda: 0.0), []
    for k in range(n):
        if k in keyframes:
            camera.force_keyframe()
        made.append({"x": k, "cam": camera.encode(np.full((32, 32, 3), 40 + 9 * k, "uint8"))})
    assert {k for k, frame in enumerate(made) if frame["cam"]["kf"]} == keyframes
    return made


def _taken_on(through: int, first: int, frames: list) -> tuple:
    """What a copy says on its log, what it answers each frame, and what its policy saw: an episode saved through
    `through`, its robot sending again all it kept, from `first`."""
    a, said = _adapter(), []
    a._obs._say = said.append
    a.restore_episode("e1", state={"seen": list(range(through + 1))}, steps=1, through=through)
    answers = [a.observe(frame, episode_id="e1", seq=n) for n, frame in enumerate(frames) if n >= first]
    return a, said, answers


def test_what_is_sent_again_from_before_the_saved_state_is_no_gap_told_wherever_it_begins():
    """A robot sends all it kept, which begins between two keyframes as often as not: those up to the next are decoded
    from nothing, and the state read back holds them already. Its owner is not told of frames left out."""
    a, said, answers = _taken_on(through=8, first=3, frames=_filmed(12, {0, 6}))
    assert said == [] and all(answer["ok"] for answer in answers), (said, answers)
    assert a.infer(episode_id="e1")["seen"] == list(range(12))


def test_a_frame_after_the_saved_state_that_follows_a_gap_is_told():
    """No keyframe among those sent again: the first the policy has not had is read from nothing, and lost to it."""
    _, said, answers = _taken_on(through=8, first=3, frames=_filmed(12, {0}))
    assert said == ["episode e1: frame 9's cam follows a gap in its stream and is no keyframe - frames left out until "
                    "its next keyframe"]
    assert [answer["ok"] for answer in answers] == [True] * 6 + [False] * 3


class _Counts(_Hooked):
    """No observe function, its acts together: counts them in its episode's state, which holds the server's record of
    the robot's observations, and raises, that count written, where one says so."""

    def act(self, obs, episode):
        for e in episode:
            e.state["acts"], e.local["cache"] = e.state.get("acts", 0) + 1, "warm"
        if any(o.get("fail") for o in obs):
            raise RuntimeError("this call does not run")
        return [{"acts": e.state["acts"], "steps": sorted(e.state[record.OBSERVATIONS]), "local": sorted(e.local)}
                for e in episode]


_Counts.act.__seq_concurrent__ = {"sizes": [1, 2], "collate": False}


def test_an_act_run_again_fresh_has_its_robots_record_and_plans_and_nothing_its_policy_kept():
    """The call that raised at its first act wrote into what its policy keeps: begun anew, its hook run on an empty
    state, as its first act found it. The server's record of the robot's observations, which come once, is there as it
    was, and so are its plans, one finishing as the act runs again among them."""
    a = _adapter({SeqFlags.INFER: "act", SeqFlags.ON_EPISODE: "on_episode"}, episodes="shared", cls=_Counts)

    def act(ids: list, **more) -> list:
        n = len(ids)
        return a.infer_batch(seeds=[None] * n, episode_ids=ids, params=[None] * n, keeps=[4] * n, **more)

    for step in range(3):
        a.observe({"x": step}, episode_id="new", seq=step)
    a.observe({"x": 0, "fail": True}, episode_id="bad", seq=0)
    began = a._episodes["new"]
    began.state[record.PLANS] = [{"step": 0, "value": "reach"}]
    assert [failed.together for failed in act(["new", "bad"])] == [True, True]
    planned = a.plan_episode("new")                          # a plan begun before the act runs again
    assert act(["new"], fresh=[True]) == [{"acts": 1, "steps": [0, 1, 2], "local": ["cache", "history"]}]
    planned.state[record.PLANS].append({"step": 2, "value": "grasp"})
    assert [plan["value"] for plan in a._episodes["new"].state[record.PLANS]] == ["reach", "grasp"]
    assert a._inst.calls == [("start", "new", {}, {}), ("start", "bad", {}, {}), ("start", "new", {}, {})]
    a.observe({"x": 3}, episode_id="new", seq=3)
    assert act(["new"]) == [{"acts": 2, "steps": [0, 1, 2, 3], "local": ["cache", "history"]}]
    assert record.ACTIONS in began.state and a._episodes["new"].steps == 2


def test_a_hook_that_raises_as_an_act_is_run_again_fresh_is_that_acts_error_and_every_later_ones():
    a = _adapter({SeqFlags.INFER: "act", SeqFlags.ON_EPISODE: "on_episode"}, episodes="shared", cls=_Counts)
    a.observe({"x": 0}, episode_id="e1", seq=0)
    _Hooked.broken = {"e1"}
    for _ in range(2):
        [failed] = a.infer_batch(seeds=[None], episode_ids=["e1"], params=[None], keeps=[4], fresh=[True])
        assert "@on_episode raised as the episode began: ValueError: no gripper" in str(failed.error)
    assert "e1" not in a._episodes


def test_what_a_checkpoint_takes_of_an_episode_is_its_state_never_its_local():
    a = _adapter()
    a.observe({"x": 1}, episode_id="e1", seq=0)
    kept = record.state_of(a._episodes["e1"])
    assert kept["state"]["seen"] == [1] and "frame 1" not in json.dumps(kept, default=str)
    assert a.episode_reset("e1") is None


def test_a_policy_that_marks_seq_reset_is_refused_where_it_is_loaded_in_the_sdks_words():
    with pytest.raises(TypeError, match=r"^_Hooked\.on_episode: @reset is gone: use @on_episode") as refused:
        _adapter({SeqFlags.INFER: "act", SeqFlags.RESET: "on_episode"})
    assert str(refused.value) == f"_Hooked.on_episode: {RESET_GONE}"


def test_a_camera_the_policy_refused_leaves_its_act_as_the_robots_to_put_right():
    """A deployment's worker answers 400 for a ConversionError the adapter raises, and 500 for whatever else."""
    class Opens:
        def act(self, obs):
            try:
                screen(obs["front"])
            except PictureRefused as why:
                raise ValueError(f"camera `front` is refused: {why}") from None

    a = _adapter({SeqFlags.INFER: "act"}, cls=Opens)
    a.observe({"front": b"GIF89a" + bytes(32)}, episode_id="e", seq=0)
    with pytest.raises(ConversionError, match="^camera `front` is refused: not a JPEG or PNG image$") as refused:
        a.infer(episode_id="e")
    assert refused.value.reason == "observation"
