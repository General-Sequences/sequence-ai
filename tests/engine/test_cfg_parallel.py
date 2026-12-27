# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A model's classifier-free guidance split between two processes (sequence_ai/engine/cfg_parallel.py): a call is cut
along the even batch its tensors lead with, and one with none runs whole; in two processes as torchrun starts them,
over gloo, a toy sampler whose denoiser is split gives one process's actions, each process's denoiser called with half
the doubled batch, both processes' actions the same, its dict of outputs gathered back whole, a path that names nothing
said and left, and the model's own forward back once the split is taken back.

    python -m pytest -q tests/engine/test_cfg_parallel.py
"""
from __future__ import annotations

import json
import os
import pathlib
import socket
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cfg_parallel  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RANK = HERE / "_cfg_parallel_rank.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_call_is_cut_along_the_even_batch_its_tensors_lead_with_and_one_with_none_runs_whole():
    """batch_of: the first dimension of a call's first tensor that has one, where it is even and of two or more."""
    rows = torch.zeros(4, 3)
    assert cfg_parallel.batch_of((rows, torch.zeros(4)), {}) == 4
    assert cfg_parallel.batch_of((torch.tensor(0.5),), {"x": rows}) == 4          # a 0-d tensor leads with nothing
    assert cfg_parallel.batch_of((torch.zeros(3, 2),), {}) is None                 # an odd batch: whole on both
    assert cfg_parallel.batch_of((torch.zeros(1, 2),), {}) is None
    assert cfg_parallel.batch_of(("prompt", 7), {"steps": 4}) is None             # no tensor at all


def _ranks(out: pathlib.Path) -> list:
    """tests/engine/_cfg_parallel_rank.py as two processes, as torchrun starts each, both exiting 0 as their script
    ends: what each wrote to `out`."""
    port = _free_port()
    base = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT")}
    procs = [subprocess.Popen([sys.executable, str(RANK), str(out)],
                              env={**base, "WORLD_SIZE": "2", "RANK": str(rank), "MASTER_ADDR": "127.0.0.1",
                                   "MASTER_PORT": str(port), "OMP_NUM_THREADS": "1"},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for rank in range(2)]
    try:
        outs = [p.communicate(timeout=120)[0] for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    assert [p.returncode for p in procs] == [0, 0], outs
    return [json.loads((out / f"{rank}.json").read_text()) for rank in range(2)]


def test_two_processes_split_a_samplers_denoiser_and_give_one_processs_actions(tmp_path):
    """Each rank runs the sampler whole, split and whole again (tests/engine/_cfg_parallel_rank.py): split, its actions
    are one process's within a millionth, the same on both ranks, from the denoiser called with 3 of the doubled 6 on
    each; the dict it returns is gathered whole (its step too); "model.nothing" is said and not split; uninstall puts
    the model's own forward back."""
    got = _ranks(tmp_path)
    for one in got:
        assert one["seen_alone"] == [6, 6, 6, 6] and one["seen_split"] == [3, 3, 3, 3] and one["seen_again"] == [6] * 4
        assert one["max_abs"] <= 1e-6, one["max_abs"]
        assert one["again"] == one["alone"] and one["restored"] and one["patched"] == ["model"]
        assert one["said"] == ["cfg_parallel: model.nothing is not in this model: not split"]
    assert got[0]["split"] == got[1]["split"] and got[0]["alone"] == got[1]["alone"]


def test_the_halves_cross_by_a_send_and_a_receive_and_each_process_ends_as_its_script_ends(tmp_path):
    """Each call's two halves of an output go from one process to the other without a collective of torch.distributed's:
    gloo frees a collective's tensors on a thread of its own after the call has returned, and a process whose Python is
    ending by then is aborted, its work done (exit -6, on Python 3.12 and before:
    https://github.com/pytorch/pytorch/issues/179238). Both exit 0 (_ranks), and cfg_parallel called none."""
    got = _ranks(tmp_path)
    ours = [{key: n for key, n in one["collectives"].items() if key.startswith(f"{cfg_parallel.__name__} ")}
            for one in got]
    assert ours == [{}, {}], got


def test_the_halves_cross_with_their_own_card_the_processs_current_one(monkeypatch):
    """Over NCCL, torch's batch_isend_irecv may hang where the current card is not the tensors' (its docs: "users must
    set the current GPU device with `torch.cuda.set_device`"): a policy that puts its model on cuda:1 by itself has
    cuda:0 for the current one. The halves cross with theirs, and the one before is current again. With no card here, a
    tensor that says it is on one, torch.cuda.device and the exchange stood in for."""
    import contextlib

    import torch.distributed as dist

    class OnItsCard(torch.Tensor):
        is_cuda, device = True, torch.device("cuda:1")

    current, crossed_on = ["cuda:0"], []

    @contextlib.contextmanager
    def device(card):
        before, current[0] = current[0], str(card)
        yield
        current[0] = before

    def crosses(ops):
        crossed_on.append(current[0])
        for kind, tensor, *_ in ops:
            if kind is dist.irecv:
                tensor.fill_(7.0)
        return []

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(dist, "P2POp", lambda *op: op)
    monkeypatch.setattr(dist, "batch_isend_irecv", crosses)
    whole = cfg_parallel._gathered(torch.ones(1, 2).as_subclass(OnItsCard), None, 1)
    assert (crossed_on, current) == (["cuda:1"], ["cuda:0"])
    assert whole.tolist() == [[7.0, 7.0], [1.0, 1.0]]           # rank 0's half first


def test_a_group_of_any_size_but_two_is_refused_saying_how_to_start_it(monkeypatch):
    """group(): two processes, or a ValueError naming torchrun's --nproc-per-node 2."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    with pytest.raises(ValueError, match=r"has 4: start the server as 2 \(torchrun --nproc-per-node 2"):
        cfg_parallel.group()


class _Toy(torch.nn.Module):
    """A denoiser called with the doubled batch, and inside it a layer; beside it, a module called with an odd batch."""

    def __init__(self) -> None:
        super().__init__()
        self.inner = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.inner(x)


def test_census_finds_the_outermost_module_called_with_the_doubled_batch_and_none_called_with_an_odd_one():
    """census: of the modules every call of which led with one even batch and answered for it, the outermost that took
    the most time - here the denoiser, not the layer in it, nor the module called with three rows."""
    denoiser, odd = _Toy(), _Toy()

    def act():
        denoiser(torch.zeros(2, 4))
        odd(torch.zeros(3, 4))

    assert cfg_parallel.census({"denoiser": denoiser, "odd": odd}, act) == ["denoiser"]
    assert cfg_parallel.census({"odd": odd}, lambda: odd(torch.zeros(3, 4))) == []


def test_a_trial_keeps_the_split_it_times_faster_and_takes_out_one_without_a_tolerance():
    """trial, its calls and toggles given as serve() gives them on rank 0: the module found split, every run held to
    eager mode's, the act timed both ways and the split kept (min_speedup 0 here); with no tolerance, nothing tried."""
    model = _Toy()

    def policy(observation):
        return {"out": model(torch.cat([torch.as_tensor(observation["x"])] * 2)).detach().numpy()}

    toggled: list = []
    examples = [{"x": [[float(i), 1.0, 2.0, 3.0]]} for i in range(4)]
    report = cfg_parallel.trial(policy, policy, lambda paths, on: toggled.append((paths, on)), examples,
                                limits={"max_abs": 1e-6}, min_speedup=0.0, rounds=1, say=lambda line: None)
    assert report["on"] == ["cfg_parallel"] and report["switches"]["cfg_parallel"]["modules"] == ["model"]
    assert toggled[0] == (["model"], True) and toggled[-1] == (["model"], True)       # left in place: kept
    said: list = []
    off = cfg_parallel.trial(policy, policy, lambda paths, on: None, examples, limits=None, say=said.append)
    assert off["on"] == [] and said == ["optimize: cfg_parallel off - it changes the outputs: give tolerance=, the "
                                        "largest difference you accept from eager mode's"]


@pytest.mark.parametrize("changed, why", [
    (lambda out, i: out, None),
    (lambda out, i: out + 0.05, None),                                  # within the 0.1 accepted
    (lambda out, i: out + 0.5 * (i == 0), "its max_abs from eager mode's was 0.5 on run 1 of 8, past the 0.1 of the "
                                          "tolerance"),
    (lambda out, i: out + 0.5 * (i == 3), "its max_abs from eager mode's was 0.5 on run 4 of 8, past the 0.1 of the "
                                          "tolerance"),
    (lambda out, i: out[:, :2], "its outputs were not shaped as eager mode's on run 1 of 8"),
], ids=["the same", "within it", "the first run's past it", "the fourth run's past it", "another shape"])
def test_a_trial_takes_out_a_split_whose_answers_are_past_the_tolerance(changed, why):
    """What robots are answered with: a split that moves any run's answer further than its owner accepts, or answers in
    another shape, is taken out before it is timed, its reason said; one within it is kept. Every trial above plays the
    same answers with the split and without. This test also catches a trial that checks only the first run."""
    model, split = _Toy(), [False]

    def policy(observation):
        out = model(torch.cat([torch.as_tensor(observation["x"])] * 2)).detach().numpy()
        return {"out": changed(out, int(observation["x"][0][0])) if split[0] else out}

    toggled: list = []

    def toggle(paths, on):
        split[0] = on
        toggled.append(on)

    said: list = []
    report = cfg_parallel.trial(policy, policy, toggle, [{"x": [[float(i), 1.0, 2.0, 3.0]]} for i in range(4)],
                                limits={"max_abs": 0.1}, min_speedup=0.0, rounds=1, say=said.append)
    if why is None:
        assert report["on"] == ["cfg_parallel"] and toggled[-1] is True, report
    else:
        assert report["on"] == [] and said == [f"optimize: cfg_parallel off - {why}"]
        assert toggled == [True, False]                                 # put in, taken out, never timed
        assert report["switches"]["cfg_parallel"]["why"] == why


SERVER = HERE / "_cfg_parallel_server.py"


class _Servers:
    """The processes of one server (tests/engine/_cfg_parallel_server.py, or `server`), each one's output to a file of
    its own."""

    def __init__(self, tmp: pathlib.Path, world: int, *flags: str, server: pathlib.Path = SERVER) -> None:
        self.port, master, rankport = _free_port(), _free_port(), _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.logs, self.procs = [], []
        base = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT",
                                                                  "SEQ_SERVE_RANKS_PORT", "LOCAL_RANK")}
        for rank in range(world):
            # rank 0 listens on every address for the others, which may be on another machine
            ranked = {} if world == 1 else {"WORLD_SIZE": str(world), "RANK": str(rank), "MASTER_ADDR": "127.0.0.1",
                                            "MASTER_PORT": str(master), "SEQ_SERVE_RANKS_PORT": str(rankport),
                                            "SEQ_TESTS_EVERY_ADDRESS": "1"}
            log = tmp / f"server-{world}-{rank}.log"
            self.logs.append(log)
            with open(log, "w") as out:
                self.procs.append(subprocess.Popen([sys.executable, str(server), str(self.port), *flags],
                                                   env={**base, **ranked, "OMP_NUM_THREADS": "1"}, stdout=out,
                                                   stderr=subprocess.STDOUT))

    def ready(self, timeout: float = 120.0) -> dict:
        import time

        import httpx

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for proc, log in zip(self.procs, self.logs):
                assert proc.poll() is None, f"a rank exited: {log.read_text()[-3000:]}"
            try:
                got = httpx.get(self.url + "/ping", timeout=2)
                if got.status_code == 200:
                    return got.json()
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise AssertionError("no rank 0 ready: " + " | ".join(log.read_text()[-1500:] for log in self.logs))

    def stop(self) -> None:
        import signal

        for proc in self.procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)


def _answers(url: str, states: list) -> list:
    import numpy as np

    import sequence_ai

    out = []
    with sequence_ai.connect(url) as policy:
        policy.wait_until_ready(60)
        for state in states:
            policy.observe({"state": state})
            out.append(np.asarray(policy.act()["actions"]))
    return out


def test_a_server_of_two_processes_keeps_the_split_and_answers_as_one_process_does(tmp_path):
    """serve(cfg_parallel=True) as two ranks over gloo (tests/engine/_cfg_parallel_server.py, kept: any speed passes):
    its warm-up finds the denoiser, splits it on both ranks and keeps it - /ping says so - and every act is answered
    within a millionth of one process's answer, rank 1's half computed on rank 0's noise; one process alone says it is
    one, and tries nothing."""
    pytest.importorskip("sequence_ai.base")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(3)
    states = [rng.standard_normal(7).astype(np.float32) for _ in range(4)]
    alone = _Servers(tmp_path, 1)
    try:
        ping_alone = alone.ready()
        answers_alone = _answers(alone.url, states)
    finally:
        alone.stop()
    two = _Servers(tmp_path, 2, "kept")
    try:
        ping_two = two.ready()
        answers_two = _answers(two.url, states)
    finally:
        two.stop()
    said_alone, said_two = alone.logs[0].read_text(), two.logs[0].read_text()
    assert ping_alone["optimized"] == [] and "optimize: cfg_parallel off - it cuts a batch between 2 processes, and " \
                                             "this server is 1" in said_alone
    assert ping_two["optimized"] == ["cfg_parallel"], said_two[-3000:]
    assert "optimize: cfg_parallel on - policy.model, its batch cut between two processes" in said_two or \
           "optimize: cfg_parallel on - model, its batch cut between two processes" in said_two, said_two[-3000:]
    for one, split in zip(answers_alone, answers_two):
        assert float(np.max(np.abs(one - split))) <= 1e-6
