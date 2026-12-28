# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy that keeps something of its own between two acts, its last frames say: no graph is tried of a call that goes by
it, which would read it where it was as it was captured, and it answers as it does with no speed-up; one that keeps
nothing has its graph, on a sample of one observation too (sequence_ai.engine.optimize, moved). What tells the two is in
tests/engine/test_outside.py.

    python -m pytest -q tests/engine/test_what_it_keeps.py
"""
from __future__ import annotations

import sys
import time
from collections import deque

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("a policy is written on Python 3.10 or later", allow_module_level=True)

import seq  # noqa: E402
from seq.serve_local import checked_call  # noqa: E402
from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import apply, optimize  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine import _kernels  # noqa: E402

nn = torch.nn
state_key, action_key = "observation.state", "action"


@pytest.fixture(autouse=True)
def one_thread():
    """What an act takes is what it sleeps, that a graph saves: a small product shared out over every core of a busy
    machine took ten times as long."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def capture(monkeypatch):
    return _kernels.install(monkeypatch)


def populate_queues(queues, batch):
    """LeRobot 0.7.1's (lerobot/policies/utils.py)."""
    for key in batch:
        if key not in queues:
            continue
        if len(queues[key]) != queues[key].maxlen:
            while len(queues[key]) != queues[key].maxlen:
                queues[key].append(batch[key])
        else:
            queues[key].append(batch[key])
    return queues


class _Unet(nn.Module):
    def __init__(self, cond: int = 8) -> None:
        super().__init__()
        self.lin = nn.Linear(4 + cond, 4)

    def forward(self, x, cond):
        time.sleep(0.002)                                            # what launching its kernels takes
        return x - 0.2 * torch.tanh(self.lin(torch.cat([x, cond.expand(*x.shape[:2], cond.shape[-1])], -1)))


class DiffusionPolicy(nn.Module):
    """LeRobot 0.7.1's select_action and predict_action_chunk (lerobot/policies/diffusion/modeling_diffusion.py) around
    a small network: what it queues of a frame is worked out in the call, as its pictures are put in one there."""

    def __init__(self, n_action_steps: int, n_obs_steps: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.unet, self.n_action_steps, self.n_obs_steps = _Unet(4 * n_obs_steps), n_action_steps, n_obs_steps
        self.reset()

    def reset(self) -> None:
        self._queues = {state_key: deque(maxlen=self.n_obs_steps), action_key: deque(maxlen=self.n_action_steps)}

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
        cond, x = batch[state_key].flatten(1)[:, None], torch.randn(1, max(self.n_action_steps, 4), 4)
        for _ in range(4):
            x = self.unet(x, cond)
        return x[:, : self.n_action_steps]

    @torch.no_grad()
    def select_action(self, batch):
        time.sleep(0.004)
        batch = dict(batch)
        batch[state_key] = torch.stack([batch[state_key]], dim=-2)[:, 0]
        self._queues = populate_queues(self._queues, batch)
        if len(self._queues[action_key]) == 0:
            actions = self.predict_action_chunk(batch)
            self._queues[action_key].extend(actions.transpose(0, 1))
        return self._queues[action_key].popleft()


class _Infer:
    """As its tutorial has it: a robot's act is a call of select_action."""

    def __init__(self, n_action_steps: int, n_obs_steps: int = 2) -> None:
        self.policy = DiffusionPolicy(n_action_steps, n_obs_steps).eval()

    def __call__(self, obs):
        return {"action": self.policy.select_action({state_key: torch.as_tensor(obs["state"])[None]})[0]}


def _obs(k: int) -> dict:
    return {"state": np.full(4, 0.1 + 0.3 * (k % 5), dtype=np.float32)}


def _wrong(made, report, capture, acts: int = 40) -> list:
    """The acts of a robot, of so many, that another process with the switches that the checks kept answers otherwise
    than eager mode does."""
    served, eager, wrong = apply(made(), report, capture=capture, say=lambda line: None), made(), []
    for k in range(acts):
        torch.manual_seed(k)
        got = served(_obs(k))["action"]
        torch.manual_seed(k)
        wrong += [k + 1] if not torch.equal(got, eager(_obs(k))["action"]) else []
    return wrong


def _tried(monkeypatch) -> list:
    """The calls that a graph is put in front of from here on, by their names in the policy."""
    out, install = [], cuda_graphs.install
    monkeypatch.setattr(cuda_graphs, "install", lambda *a, **kw: out.extend(
        path.partition(".policy.")[2] or path for path in a[1]) or install(*a, **kw))
    return out


@pytest.mark.parametrize("frames", [1, 2])
@pytest.mark.parametrize("steps", [1, 8, 32])
def test_a_policy_that_keeps_its_last_frames_answers_by_them_with_its_speedups_on(capture, monkeypatch, steps, frames):
    """Its last two in itself. At 1 step an act, on a sample of one, the frame before it stayed the one that its graph
    was captured at, from the third act on: 31 of these 40. The network, which is handed them, is graphed all the
    same."""
    tried = _tried(monkeypatch)
    report = optimize(_Infer(steps), [_obs(k) for k in range(frames)], capture=capture, say=lambda line: None).report
    assert _wrong(lambda: _Infer(steps), report, capture) == [], report["switches"]
    assert not {"select_action", "predict_action_chunk"} & set(tried) or steps > 1, tried
    if steps == 1:
        assert report["switches"]["cuda_graphs"]["on"], report["switches"]
        assert report["switches"]["whole_graph"]["why"].startswith(
            "self.policy.select_action goes by what the policy keeps between two acts"), report["switches"]


def test_one_that_keeps_more_frames_than_the_look_plays_is_left_as_a_pass_leaves_it(capture):
    """Its last five, on a sample of two: its first act in each pass goes by the last four before it, in their order."""
    report = optimize(_Infer(1, 5), [_obs(0), _obs(1)], capture=capture, say=lambda line: None).report
    assert report["switches"]["cuda_graphs"]["on"], report["switches"]
    assert _wrong(lambda: _Infer(1, 5), report, capture) == []


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("frames", [1, 2])
def test_no_graph_is_tried_of_one_that_empties_what_it_keeps_as_an_episode_begins(
        capture, monkeypatch, frames, carried):
    """As LeRobot's tutorial has it, with a sample as a server's worker is handed it, `carried` there by msgpack too:
    each of its calls a list. An L4's process ended as a graph of it was replayed, in the checks or right after them: it
    read the frame that the reset had let go of."""
    @seq.policy(name="resets", hz=10)
    class Resets(seq.Policy):
        def __init__(self) -> None:
            self.policy = DiffusionPolicy(1).eval()

        @seq.sample
        def sample(self):
            return [step for k in range(frames) for step in (("observe", _obs(k)), ("act",))]

        @seq.infer
        def infer(self, obs, *, episode):
            if not episode.state.get("begun"):
                episode.state["begun"] = True
                self.policy.reset()
            return {"action": self.policy.select_action({state_key: torch.as_tensor(np.array(obs["state"]))[None]})[0]}

    call, sizes, examples = checked_call(Resets())
    if carried:
        examples = msgpack_io.unpack(msgpack_io.pack(examples))
    tried = _tried(monkeypatch)
    switches = optimize(call, examples, batch=sizes, capture=capture, say=lambda line: None).report["switches"]
    assert not {"select_action", "predict_action_chunk"} & set(tried) and switches["cuda_graphs"]["on"], switches
    assert "select_action goes by what the policy keeps" in switches["whole_graph"]["why"], switches


class _Queued(nn.Module):
    """Its chunk of `steps`, each another, played one an act from a queue that no new episode empties."""

    def __init__(self, steps: int) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net, self.steps, self.queue = _Unet(), steps, deque()

    @torch.no_grad()
    def act(self, state):
        if not self.queue:
            x = torch.linspace(0, 1, 4 * self.steps).view(1, self.steps, 4)
            for _ in range(4):
                x = self.net(x, state.repeat(2)[None, None])
            self.queue.extend(x[0])
        return self.queue.popleft()


def _queued(steps: int, frames: int, episodes: bool) -> tuple:
    """The network that queues its actions, and its policy as optimize() takes it: with its episodes kept, or a call."""
    if not episodes:
        model = _Queued(steps).eval()
        return model, lambda obs: {"action": model.act(torch.as_tensor(obs["state"]))}, None, [_obs(0)] * frames

    @seq.policy(name="queues", hz=10)
    class Queues(seq.Policy):
        def __init__(self) -> None:
            self.model = _Queued(steps).eval()

        @seq.sample
        def sample(self):
            return [("observe", _obs(0)), ("act",)] * frames

        @seq.infer
        def infer(self, obs):
            return {"action": self.model.act(torch.as_tensor(np.array(obs["state"])))}

    policy = Queues()
    return policy.model, *checked_call(policy)


@pytest.mark.parametrize("episodes", [False, True])
@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("steps", [4, 8])
def test_a_queue_that_no_episode_empties_stands_after_the_look_as_it_did_before(
        capture, monkeypatch, steps, frames, episodes):
    """Each pass of the checks begins where the one before it left the queue. Acts of the look's own would have the next
    begin elsewhere in it, and the network lose its graph for outputs that differ: it plays as many as a pass."""
    model, call, sizes, examples = _queued(steps, frames, episodes)
    trial, stood = sys.modules["sequence_ai.engine.optimize"]._Trial, []
    was = trial.moved

    def moved(self):
        looked, before = self._moved is not None, list(model.queue)
        out = was(self)
        stood.extend([] if looked else [before, list(model.queue)])
        return out

    monkeypatch.setattr(trial, "moved", moved)
    switches = optimize(call, examples, batch=sizes, capture=capture, say=lambda line: None).report["switches"]
    before, after = stood
    assert before and len(after) == len(before) and all(map(torch.equal, after, before)), (before, after)
    assert "its outputs differed" not in str(switches["cuda_graphs"].get("why")), switches["cuda_graphs"]


class _Plain(nn.Module):
    """One that keeps nothing: its network once an act, and its noise drawn in the call."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.unet = _Unet()

    @torch.no_grad()
    def act(self, state):
        time.sleep(0.004)
        return self.unet(torch.randn(1, 4, 4), state.repeat(2)[None, None])[0]


class _PlainInfer:
    def __init__(self) -> None:
        self.model = _Plain().eval()

    def __call__(self, obs):
        return {"action": self.model.act(torch.as_tensor(obs["state"]))}


@pytest.mark.parametrize("frames", [1, 2])
def test_one_that_keeps_nothing_has_its_graph_on_a_sample_of_one_observation_too(capture, frames):
    """Most samples are of one, given again and again: what a policy with no loop gets faster by."""
    report = optimize(_PlainInfer(), [_obs(k) for k in range(frames)], capture=capture, say=lambda line: None).report
    assert report["switches"]["whole_graph"]["on"] and report["switches"]["whole_graph"]["call"] == "self.model.act"
    assert _wrong(_PlainInfer, report, capture) == []


class _Conditioned(nn.Module):
    """Its network goes by what the policy sets on it before each act, and is handed the actions alone."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net, self.cond = _Unet(), None

        def forward(x, net=self.net, ahead=_Unet.forward):
            return ahead(net, x, self.cond)

        self.net.forward = forward

    @torch.no_grad()
    def act(self, state):
        time.sleep(0.004)
        x = torch.zeros(1, 4, 4)
        self.cond = state.repeat(2)[None, None] * 1
        for _ in range(4):
            x = self.net(x)
        return x[0]


class _ConditionedInfer(_PlainInfer):
    def __init__(self) -> None:
        self.model = _Conditioned().eval()


def test_a_module_that_goes_by_what_is_set_on_it_is_not_graphed_and_its_policys_whole_call_is(capture, monkeypatch):
    """Handed the same noise at every act, its graph is never held to eager mode's answer again: it would answer every
    frame as it did the sample's. The whole call sets it and reads it: all of that is in its graph."""
    tried = _tried(monkeypatch)
    report = optimize(_ConditionedInfer(), [_obs(0)], capture=capture, say=lambda line: None).report
    assert "self.model.net" not in tried, tried
    assert report["switches"]["cuda_graphs"]["why"].startswith("self.model.net goes by what the policy keeps"), report
    assert report["switches"]["whole_graph"]["on"] and _wrong(_ConditionedInfer, report, capture) == []


def test_an_error_of_the_look_itself_leaves_the_graphs_off_and_the_policy_served(capture, monkeypatch):
    """Whatever it is: a policy starts as it would with no speed-up, and the log says why it has none; and a server that
    checked it in a process of its own serves from another, as what raised may have left it half-way."""
    def broken(self, look):
        raise ValueError("a mistake in the check")

    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"]._Trial, "_robot", broken)
    lines, tried = [], _tried(monkeypatch)
    served = optimize(_PlainInfer(), [_obs(0)], capture=capture, say=lines.append)
    assert served.report["on"] == [] and tried == [] and "a mistake in the check" in "\n".join(lines), lines
    assert served.report["captured"]
    assert served(_obs(1))["action"].shape == (4, 4)


def test_after_such_an_error_a_module_called_again_and_again_has_its_graph_as_ever(capture, monkeypatch):
    """That one is held to eager mode's answers, as it was before anything was looked at; a whole call has none."""
    def broken(self, look):
        raise ValueError("a mistake in the check")

    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"]._Trial, "_robot", broken)
    report = optimize(_Infer(1), [_obs(0)], capture=capture, say=lambda line: None).report
    assert report["on"] == ["cuda_graphs"], report["switches"]
    assert "a mistake in the check" in report["switches"]["whole_graph"]["why"], report["switches"]
    assert _wrong(lambda: _Infer(1), report, capture) == []


def test_the_look_is_four_acts_once(capture, monkeypatch):
    """Two robots' first two, for both switches together; and two more where those showed something."""
    robots, was = [], sys.modules["sequence_ai.engine.optimize"]._Trial._robot
    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"]._Trial, "_robot",
                        lambda self, look: robots.append(self.acts) or was(self, look) or robots.append(self.acts))
    optimize(_PlainInfer(), [_obs(0)], capture=capture, say=lambda line: None)
    assert [after - before for before, after in zip(robots[::2], robots[1::2])] == [2, 2]
    robots.clear()
    optimize(_Infer(1), [_obs(0)], capture=capture, say=lambda line: None)
    assert [after - before for before, after in zip(robots[::2], robots[1::2])] == [2, 2, 2]
