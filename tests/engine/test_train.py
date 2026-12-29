# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A policy trained by its own loss and optimizer: a run a machine is taken from ends with the weights an unbroken one
does, and what training changed, laid over the policy, answers as the trained one."""
import copy
import io
import json
import os
import shutil
import signal
import sys
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")         # how the loss is handed its observations is the contract's

from sequence_ai.engine import apart, lerobot, train, trained  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402

STEPS = 24


class Data:
    """Frames of a robot whose next two actions are a line of its state; `stop_at`: the example that has this machine
    told to stop as it is read."""

    def __init__(self, stop_at=None):
        rng = np.random.default_rng(3)
        self.state = rng.normal(size=(50, 3)).astype(np.float32)
        self.stop_at, self.read = stop_at, 0

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        self.read += 1
        if self.read == self.stop_at:
            os.kill(os.getpid(), signal.SIGTERM)
        x = self.state[i]
        return {"observation": {"state": x, "task": f"task {i}"}, "actions": np.stack([x[:2], x[1:]]),
                "mask": np.array([True, i % 5 != 0]), "success": i % 2 == 0}

    def fingerprint(self):
        return "the same data"

    @property
    def success(self):
        return np.arange(len(self)) % 2 == 0                                # each frame an episode of its own

    horizon = 2

    idle, waits_s = np.zeros(50, bool), np.zeros(50)

    def learned(self, skip_idle=False):
        frames = np.flatnonzero(self.success & ~(self.idle & skip_idle))
        return lerobot.Learned(frames, len(frames), 0, 0, 0, int((~self.success).sum()))

    def acted(self, among):
        return among

    def columns(self):
        return {("state",): self.state, ("actions",): self.state[:, :2]}


class Policy:
    """A small policy with all that must come back after a machine is gone: dropout's random numbers, batch
    normalization's running statistics, an optimizer's moments and a learning rate that falls."""

    def __init__(self, dtype=None):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.BatchNorm1d(16), torch.nn.Dropout(0.2),
                                         torch.nn.Linear(16, 4)).eval()
        if dtype is not None:
            self.model.to(dtype)
        self.handed = []

    def answer(self, state):
        return self.model(torch.as_tensor(state)).reshape(-1, 2, 2)

    def loss(self, obs, actions, *, mask, success):
        self.handed.append((obs, actions, mask, success))
        value = ((self.answer(obs["state"]) - actions).square().mean(-1) * mask).mean()
        return value, {"wins": success.float().mean()}

    def optimizer(self, params, *, steps):
        made = torch.optim.AdamW(params, lr=1e-2)
        return made, torch.optim.lr_scheduler.CosineAnnealingLR(made, steps)


def run(policy, out, data=None, **changed):
    said = []
    how = {"loss": "loss", "optimizer": "optimizer", "steps": STEPS, "batch_size": 8, "threads": 0, **changed}
    path = train.run(policy, data or Data(), out=out, say=said.append, **how)
    return path, said


def stopped(policy, out, at=10, **changed):
    """A run of `policy` in `out` whose machine is told to stop as the batch of step `at` is read."""
    with pytest.raises(train.Stopped, match=f"stopped at step {at} of 24"):
        run(policy, out, Data(stop_at=(at - 1) * 8 + 1), **changed)


def refused(policy, out, data=None, **changed):
    """What of the run in `out`, by what is said, this one differs in."""
    with pytest.raises(InvalidRequest) as said:
        run(policy, out, data, **changed)
    begins, ends = f"{out} holds a run that differs in ", ": name another folder with --out, or remove that one"
    assert str(said.value).startswith(begins) and str(said.value).endswith(ends), said.value
    return str(said.value)[len(begins):-len(ends)]


def tensors(path):
    from safetensors.torch import load_file

    return load_file(path)


def ends_as(whole, again):
    """Whether two runs' files hold the same weights, bit for bit."""
    a, b = tensors(whole), tensors(again)
    return a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


@pytest.mark.parametrize("lora", [None, {"rank": 2, "alpha": 4.0, "on": None}], ids=["every weight", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_a_run_whose_machine_is_taken_ends_as_an_unbroken_one(tmp_path, lora, dtype):
    whole, _ = run(Policy(dtype), tmp_path / "whole", lora=lora)
    stopped(Policy(dtype), tmp_path / "taken", lora=lora)
    again, said = run(Policy(dtype), tmp_path / "taken", lora=lora)
    assert "going on from step 10 of 24" in said
    assert ends_as(whole, again)
    assert not (tmp_path / "taken" / train.CHECKPOINT).exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="a Mac's own GPU")
def test_a_run_on_a_macs_gpu_goes_on_with_the_random_numbers_it_was_at(tmp_path):
    class There(Policy):
        def __init__(self):
            super().__init__()
            self.model.to("mps")

        def answer(self, state):
            return super().answer(torch.as_tensor(state).to("mps"))

    whole, _ = run(There(), tmp_path / "whole")
    stopped(There(), tmp_path / "taken")
    torch.rand(7, device="mps")
    assert ends_as(whole, run(There(), tmp_path / "taken")[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_a_run_told_to_stop_leaves_what_it_had_learned(tmp_path, dtype):
    out = tmp_path / "taken"
    with pytest.raises(train.Stopped) as said:
        run(Policy(dtype), out, Data(stop_at=9 * 8 + 1), about={"policy": "towels"})
    assert str(said.value) == f"stopped at step 10 of 24, written in {out}"
    about = trained.about(out)
    assert (about["step"], about["steps"], about["policy"]) == (10, STEPS, "towels")
    learned = torch.load(out / train.CHECKPOINT, weights_only=True)["tensors"]
    served = Policy(dtype)
    trained.lay(out, served)
    for name, tensor in (*served.model.named_parameters(), *served.model.named_buffers()):
        assert torch.equal(tensor, learned[f"model.{name}"].to(tensor.dtype)), name
    train.not_finished(out)                                             # and it is gone on with
    run(Policy(dtype), out, about={"policy": "towels"})
    assert "step" not in trained.about(out)
    with pytest.raises(InvalidRequest) as said:
        train.not_finished(out)
    assert str(said.value) == f"{out} holds a finished run: name another folder with --out, or remove that one"


def test_a_run_told_to_stop_writes_its_checkpoint_first(tmp_path):
    """A machine is gone soon after it says so: what it had learned is in the one as in the other."""
    (tmp_path / f".{trained.FILE}").mkdir()                             # where the other is written first
    with pytest.raises(BaseException, match="(?i)directory"):
        run(Policy(), tmp_path, Data(stop_at=9 * 8 + 1))
    assert (tmp_path / train.STEP).read_text() == "10"


@pytest.mark.parametrize("name, held", [
    (train.CHECKPOINT, {"model": {"weight": torch.zeros(3)}}), (train.CHECKPOINT, [1, 2]),
    (train.LOG, '{"step": 1, "loss": 0.3}\n'), (train.LOG, "epoch 1\n"), (trained.FILE, "a policy's own")])
def test_what_another_program_wrote_is_not_written_over(tmp_path, name, held):
    path = tmp_path / name
    path.write_text(held) if isinstance(held, str) else torch.save(held, path)
    before = path.read_bytes()
    for refused in (train.not_finished, lambda out: run(Policy(), out)):
        with pytest.raises(InvalidRequest, match=f"{name} is no file of a run's: name another folder with --out$"):
            refused(tmp_path)
    assert path.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == [name]


def test_a_folder_that_cannot_be_written_in_is_said_before_anything_is_read(tmp_path):
    (tmp_path / "file").write_text("")
    for out in (tmp_path / "file", tmp_path / "file" / "deeper"):
        with pytest.raises(InvalidRequest, match="file is a file: name a folder with --out$"):
            train.not_finished(out)
    (tmp_path / "closed").mkdir()
    (tmp_path / "closed").chmod(0o500)
    if not os.access(tmp_path / "closed", os.W_OK):                     # an administrator's process may, all the same
        with pytest.raises(InvalidRequest, match="closed cannot be written in: name another folder with --out$"):
            train.not_finished(tmp_path / "closed" / "new")
    (tmp_path / "killed").mkdir()
    (tmp_path / "killed" / train.LOG).touch()                           # one that was before its first step was taken
    for out in (tmp_path / "new" / "deeper", tmp_path, tmp_path / "killed", "."):
        train.not_finished(out)
    assert not (tmp_path / "new").exists()


class Asking(Data):
    """Asks this machine's run in `out` for a checkpoint as the batch of step 10 is read (`asks`), and as that of step
    16 is keeps the folder in `kept` as it is then: what a machine that ends there leaves."""

    def __init__(self, out, kept, asks=True):
        super().__init__()
        self.out, self.kept, self.asks = out, kept, asks

    def __getitem__(self, i):
        if self.read == 9 * 8 and self.asks:
            os.kill(os.getpid(), signal.SIGUSR1)
        if self.read == 15 * 8:
            until = time.monotonic() + 20
            while not (self.out / train.STEP).exists() and time.monotonic() < until:
                time.sleep(0.01)
            shutil.copytree(self.out, self.kept)
        return super().__getitem__(i)


@pytest.fixture
def own_handler():
    """This process's own handler of the signal a run is asked for a checkpoint by, which a run puts back."""
    def mine(*_):
        pass

    before = signal.signal(signal.SIGUSR1, mine)
    yield mine
    signal.signal(signal.SIGUSR1, before)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="this system has no such signal")
def test_a_run_asked_for_a_checkpoint_writes_it_and_goes_on(tmp_path, own_handler):
    whole, _ = run(Policy(), tmp_path / "whole")
    out, kept = tmp_path / "asked", tmp_path / "kept"
    asked, _ = run(Policy(), out, Asking(out, kept))
    assert (kept / train.CHECKPOINT).is_file() and (kept / train.STEP).read_text() == "10"
    assert not trained.holds(kept)
    assert {f.name for f in out.iterdir()} == {trained.FILE, train.LOG}              # none kept: the run is over
    assert signal.getsignal(signal.SIGUSR1) is own_handler
    again, said = run(Policy(), kept)
    assert "going on from step 10 of 24" in said
    for path in (asked, again):
        a, b = tensors(whole), tensors(path)
        assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="this system has no such signal")
def test_the_log_of_a_run_gone_on_with_holds_each_step_once(tmp_path, own_handler):
    """Of one that was killed: past its checkpoint it had taken five steps more, and was writing of a sixth."""
    kept = tmp_path / "kept"
    run(Policy(), tmp_path / "asked", Asking(tmp_path / "asked", kept))
    with open(kept / train.LOG, "a") as log:
        log.write('{"step": 16, "of')
    assert [json.loads(line)["step"] for line in (kept / train.LOG).read_text().splitlines()[:-1]] == [*range(1, 16)]
    run(Policy(), kept)
    assert [json.loads(line)["step"] for line in (kept / train.LOG).read_text().splitlines()] == [*range(1, STEPS + 1)]


def test_a_checkpoint_is_written_as_the_run_goes_on(tmp_path, monkeypatch):
    """One nobody asked for: a machine may be gone with no word of it."""
    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    whole, _ = run(Policy(), tmp_path / "whole")
    out, kept = tmp_path / "out", tmp_path / "kept"
    run(Policy(), out, Asking(out, kept, asks=False))
    step = int((kept / train.STEP).read_text())
    assert 1 <= step < 16
    again, said = run(Policy(), kept)
    assert f"going on from step {step} of 24" in said and ends_as(whole, again)


class Waiting(Data):
    """Has the checkpoints begun before step 16 written by then, or found that they cannot be."""

    def __getitem__(self, i):
        if self.read == 15 * 8:
            for thread in threading.enumerate():
                if thread.name == "checkpoint":
                    thread.join()
        return super().__getitem__(i)


def test_a_checkpoint_that_cannot_be_written_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    (tmp_path / "checkpoint.part").mkdir()                                      # where it is written first
    with pytest.raises(OSError, match="checkpoint.part"):
        run(Policy(), tmp_path, Waiting())


def by_numpy(made, steps):
    return torch.optim.lr_scheduler.LambdaLR(made, lambda step: 0.5 * (1 + np.cos(np.pi * step / steps)))


def one_after_another(made, steps):
    kinds = torch.optim.lr_scheduler
    return kinds.SequentialLR(made, [kinds.LinearLR(made, 0.1, 1.0, 12), kinds.MultiStepLR(made, [3, 6])], [12])


@pytest.mark.parametrize("schedule", [by_numpy, one_after_another])
def test_a_schedule_goes_on_from_where_it_was(tmp_path, schedule):
    class Scheduled(Policy):
        def optimizer(self, params, *, steps):
            made = torch.optim.AdamW(params, lr=np.float64(1e-2))
            return made, schedule(made, steps)

    whole, _ = run(Scheduled(), tmp_path / "whole")
    stopped(Scheduled(), tmp_path / "taken")
    assert ends_as(whole, run(Scheduled(), tmp_path / "taken")[0])


class Mark:
    """A class of somebody's own, which a checkpoint is read back without."""


class Marking(torch.optim.SGD):
    def step(self, closure=None):
        super().step(closure)
        self.state[self.param_groups[0]["params"][0]]["seen"] = [1, Mark()]


class Marked(torch.optim.lr_scheduler.ConstantLR):
    def __init__(self, optimizer):
        super().__init__(optimizer)
        self.mark = Mark()


def marking(params):
    return Marking(params, lr=1e-2)


def marked(params):
    made = torch.optim.SGD(params, lr=1e-2)
    return made, Marked(made)


def noted(params):
    return torch.optim.SGD([{"params": params, "note": lambda: 0}], lr=1e-2)


@pytest.mark.parametrize("made, says", [
    (marking, r"the state of the optimizer Marking holds \['state'\]\[0\]\['seen'\]\[1\], of type Mark, which no"),
    (marked, r"the state of the scheduler Marked holds \['mark'\], of type Mark, which no checkpoint gives back"),
    (noted, r"the state of the optimizer SGD holds \['param_groups'\]\[0\]\['note'\], of type function, which no"),
], ids=["an optimizer's", "a scheduler's", "what cannot be written"])
def test_a_run_no_checkpoint_would_give_back_says_so_at_its_first(tmp_path, monkeypatch, made, says):
    """And not once its machine is gone, and what it had learned with it."""
    class Odd(Policy):
        def optimizer(self, params):
            return made(params)

    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    with pytest.raises(InvalidRequest, match=says):
        run(Odd(), tmp_path, Waiting())
    assert {f.name for f in tmp_path.iterdir()} == {train.LOG}


def test_a_checkpoint_somebody_else_made_runs_no_code(tmp_path):
    class Runs:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "ran"),)

    (tmp_path / "out").mkdir()
    torch.save({"recipe": Runs()}, tmp_path / "out" / train.CHECKPOINT)
    with pytest.raises(InvalidRequest, match="checkpoint.pt cannot be read"):
        run(Policy(), tmp_path / "out")
    assert not (tmp_path / "ran").exists()


def test_a_run_that_ends_leaves_no_checkpoint(tmp_path):
    stopped(Policy(), tmp_path)
    (tmp_path / "checkpoint.part").write_bytes(b"one it was writing as it was killed")
    run(Policy(), tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {trained.FILE, train.LOG}


def test_what_a_run_learned_is_on_the_disk_before_its_checkpoint_goes(tmp_path, monkeypatch):
    """A machine that loses its power as a run ends has one or the other."""
    on_disk, fsync = set(), os.fsync

    def noted(fd):
        fsync(fd)
        on_disk.add(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "fsync", noted)
    path, _ = run(Policy(), tmp_path)
    assert path.stat().st_ino in on_disk


@pytest.mark.parametrize("left", [0.0, 0.5], ids=["nothing", "half"])
def test_a_checkpoint_cut_short_says_what_to_do(tmp_path, left):
    stopped(Policy(), tmp_path)
    path = tmp_path / train.CHECKPOINT
    held = path.read_bytes()
    path.write_bytes(held[:int(len(held) * left)])
    with pytest.raises(InvalidRequest, match=r"checkpoint.pt cannot be read \(.*\): name another folder with --out, or "
                                             "remove it, and the run begins again$"):
        run(Policy(), tmp_path)


class Breaks(Policy):
    """A loss that is a number at each step, whose gradient at its call `at` is none: a square root's, at zero."""

    def __init__(self, at=None):
        super().__init__()
        self.at, self.calls = at, 0

    def loss(self, obs, actions):
        self.calls += 1
        value = (self.answer(obs["state"]) - actions).square().mean()
        return value + torch.sqrt((self.model[0].weight * 0).sum()) if self.calls == self.at else value


def test_weights_that_are_no_numbers_are_never_written(tmp_path):
    with pytest.raises(InvalidRequest, match="model.0.weight holds nan by step 24: lower the learning rate"):
        run(Breaks(at=24), tmp_path / "last")
    assert not trained.holds(tmp_path / "last")
    whole, _ = run(Breaks(), tmp_path / "whole")
    out = tmp_path / "taken"
    stopped(Breaks(), out)
    kept = (out / train.CHECKPOINT).read_bytes()
    with pytest.raises(InvalidRequest, match="model.0.weight holds nan by step 12"):
        run(Breaks(at=2), out, Data(stop_at=9))                     # told to stop there, and so to write it
    assert (out / train.CHECKPOINT).read_bytes() == kept
    again, said = run(Breaks(), out)
    assert "going on from step 10 of 24" in said and ends_as(whole, again)


@pytest.mark.parametrize("lora", [None, {"rank": 2, "alpha": 4.0, "on": None}], ids=["every weight", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_what_changed_laid_over_the_policy_answers_as_the_trained_one(tmp_path, lora, dtype):
    policy, state = Policy(dtype), torch.randn(5, 3).to(dtype)
    before = policy.answer(state).detach().clone()
    run(policy, tmp_path, lora=lora)
    fresh = Policy(dtype)
    kept = {n: t.dtype for n, t in trained.tensors_of(fresh).items()}
    trained.lay(tmp_path, fresh)
    assert {n: t.dtype for n, t in trained.tensors_of(fresh).items()} == kept
    if lora is None:
        policy.model.to(dtype)                                           # trained in float32, kept as it was
    with torch.no_grad():
        got = fresh.answer(state)
        assert torch.allclose(got, policy.answer(state).to(dtype), atol=1e-6 if dtype is torch.float32 else 0.05)
        assert not torch.allclose(got, before, atol=1e-3)


def test_whoever_reads_the_folder_reads_what_changed(tmp_path):
    """A server under a user of its own, or a container's: safetensors leaves its file to its owner alone."""
    path, _ = run(Policy(), tmp_path, steps=1)
    assert path.stat().st_mode == (tmp_path / train.LOG).stat().st_mode


class Plain(Policy):
    """Two layers and no more, which learn a line of the state as closely as the numbers they compute in allow."""

    def __init__(self, dtype=torch.float32):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4)).to(dtype)

    def answer(self, state):
        return self.model(torch.as_tensor(state).to(self.model[0].weight.dtype)).float().reshape(-1, 2, 2)

    def loss(self, obs, actions):
        return (self.answer(obs["state"]) - actions).square().mean()

    def optimizer(self, params):
        return torch.optim.AdamW(params, lr=1e-2)


@pytest.mark.parametrize("lora", [None, {"rank": 8, "alpha": 8.0, "on": None}], ids=["every weight", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_it_learns(tmp_path, dtype, lora):
    data = Data()
    wanted = torch.as_tensor(np.stack([data[i]["actions"] for i in range(len(data))]))

    def error(p):
        with torch.no_grad():
            return float((p.answer(data.state) - wanted).square().mean())

    run(Plain(dtype), tmp_path, data, steps=120, batch_size=16, lora=lora)
    fresh = Plain(dtype)
    before = error(fresh)
    trained.lay(tmp_path, fresh)
    assert error(fresh) < before / 20


def test_a_weight_trained_beside_a_part_in_half_precision_is_each_steps_own(tmp_path):
    """The loss of a step is of the weights as the one before it left them."""
    class Beside(Plain):
        def __init__(self):
            super().__init__()
            self.eye = torch.nn.Linear(3, 3).to(torch.bfloat16).requires_grad_(False)
            self.seen = []

        def loss(self, obs, actions):
            value = super().loss(obs, actions)
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
                self.seen.append((float(value), float(super().loss(obs, actions))))
            return value

    policy = Beside()
    run(policy, tmp_path, steps=5)
    assert [a for a, _ in policy.seen] == [b for _, b in policy.seen]


def test_an_optimizers_own_arithmetic_is_in_its_weights_precision(tmp_path):
    """One that keeps a product of its gradients, as Shampoo does and Muon."""
    class Products(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {"lr": 1e-2})

        @torch.no_grad()
        def step(self):
            for p in self.param_groups[0]["params"]:
                held = self.state[p].setdefault("product", torch.zeros(len(p), len(p)))
                held.lerp_(p.grad.reshape(len(p), -1) @ p.grad.reshape(len(p), -1).T, 0.1)
                p.add_(p.grad, alpha=-1e-2)

    class Made(Plain):
        def optimizer(self, params):
            return Products(params)

    run(Made(torch.bfloat16), tmp_path, steps=2)


def test_a_step_too_small_for_half_precision_is_kept(tmp_path):
    class Slow(Plain):
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=2e-5)

    run(Slow(torch.bfloat16), tmp_path, steps=200)
    was = Slow(torch.bfloat16).model[0].weight
    assert float((tensors(tmp_path / trained.FILE)["model.0.weight"] != was).float().mean()) > 0.02


def test_the_loss_is_handed_the_batch_as_it_asks(tmp_path):
    policy = Policy()
    run(policy, tmp_path, steps=2)
    obs, actions, mask, success = policy.handed[0]
    assert obs["state"].shape == (8, 3) and isinstance(obs["state"], np.ndarray) and len(obs["task"]) == 8
    assert actions.shape == (8, 2, 2) and actions.dtype is torch.float32
    assert mask.shape == (8, 2) and mask.dtype is torch.bool and success.shape == (8,)
    for state, wanted, seen, task, won in zip(obs["state"], actions, mask, obs["task"], success):
        i = int(task.split()[1])
        assert np.array_equal(state, Data().state[i]) and torch.equal(wanted[0], torch.as_tensor(state[:2]))
        assert bool(seen[1]) == (i % 5 != 0) and bool(won) == (i % 2 == 0)


class Driven(Data):
    """Of its 50 episodes 25 are failures; a person took over in 7 of the others, and drove frames 4 and 5."""

    def __getitem__(self, i):
        return {**super().__getitem__(i), "intervention": np.array([i in (4, 5), i + 1 in (4, 5)])}

    def learned(self, skip_idle=False):
        return lerobot.Learned(np.arange(0, 46, 2), 18, 7, 5, 2, 25)


class Weighs(Plain):
    """A loss for each of what it may ask for."""

    def __init__(self):
        super().__init__()
        self.handed = []

    def kept(self, obs, actions, **given):
        self.handed.append((obs, given))
        return self.loss(obs, actions)

    def by_success(self, obs, actions, *, success):
        return self.kept(obs, actions, success=success)

    def by_hand(self, obs, actions, *, intervention):
        return self.kept(obs, actions, intervention=intervention)

    def by_both(self, obs, actions, *, success, intervention, mask):
        return self.kept(obs, actions, success=success, intervention=intervention, mask=mask)

    def by_name(self, state, task, actions, intervention):
        return self.kept({"state": state, "task": task}, actions, intervention=intervention)


@pytest.mark.parametrize("loss, given", [
    ("loss", None), ("kept", {"mask", "success"}), ("by_success", {"success"}), ("by_hand", {"intervention"}),
    ("by_both", {"success", "intervention", "mask"}), ("by_name", {"intervention"})])
def test_a_loss_that_says_itself_what_it_learns_is_handed_every_step(tmp_path, loss, given):
    """By the name of either; one of **kwargs names neither, and is handed what it was before there were two."""
    policy, drawn = Weighs(), []

    class Seen(Driven):
        def __getitem__(self, i):
            drawn.append(int(i))
            return super().__getitem__(i)

    _, said = run(policy, tmp_path, Seen(), loss=loss)
    every = loss.startswith("by_")
    assert set(drawn) == (set(range(50)) if every else set(range(0, 46, 2)))
    assert any("took over" in s for s in said) is not every
    for obs, handed in policy.handed:
        assert set(handed) == given
        if "intervention" in given:
            i = [int(task.split()[1]) for task in obs["task"]]
            assert handed["intervention"].dtype == torch.bool
            assert handed["intervention"].tolist() == [[k in (4, 5), k + 1 in (4, 5)] for k in i]


@pytest.mark.parametrize("how, says", [
    ((18, 7, 5, 2, 25), "learning 18 episodes whole and, of 7 a person took over, the 5 steps from which they drove a "
                        "whole chunk (2 steps); left out: 25 episodes labelled a failure and 2 times a person drove "
                        "less than a chunk. A loss that takes `success` or `intervention` is handed every step"),
    ((1, 1, 0, 1, 0), "learning 1 episode whole and, of 1 a person took over, none: they never drove a whole chunk (2 "
                      "steps). A loss that takes `success` or `intervention` is handed every step"),
    ((25, 0, 0, 0, 1), "1 of 26 episodes are labelled a failure and left out: a loss that takes `success` is handed "
                       "them too")])
def test_a_run_says_first_which_steps_it_learns(tmp_path, how, says):
    class Of(Driven):
        def learned(self, skip_idle=False):
            return lerobot.Learned(np.arange(0, 46, 2), *how)

    assert run(Plain(), tmp_path, Of())[1][1] == says


@pytest.mark.parametrize("how, says", [
    ((0, 0, 0, 0, 3), "every episode is labelled a failure: there is nothing to learn from"),
    ((0, 2, 0, 4, 3), "there is nothing to learn from: 3 episodes are labelled a failure, and in the 2 episodes a "
                      r"person took over they never drove a whole chunk \(2 steps\)\. A loss that takes `interventio"),
    ((0, 1, 0, 1, 1), "from: 1 episode is labelled a failure, and in the 1 episode a person took over they never dr"),
    ((0, 1, 0, 1, 0), "there is nothing to learn from: in the 1 episode a person took over they never drove a whole "),
])
def test_a_run_with_nothing_to_learn_says_why(tmp_path, how, says):
    class Nothing(Driven):
        def learned(self, skip_idle=False):
            return lerobot.Learned(np.arange(0), *how)

    with pytest.raises(InvalidRequest, match=says):
        run(Plain(), tmp_path, Nothing())


def test_a_run_is_not_gone_on_with_on_other_steps_of_its_dataset(tmp_path):
    stopped(Plain(), tmp_path)
    assert refused(Plain(), tmp_path, Driven()) == ("the steps it learns ('successes' there, 'successes, and where a "
                                                    "person took over what they drove' here)")


class Stands(Data):
    """Every fifth frame is one before its episode's robot moves; `waits` of the 50 episodes stand for 1.2 s."""

    def __init__(self, waits=5, idle=5):
        super().__init__()
        self.idle, self.waits_s = np.arange(50) % idle == 0, np.where(np.arange(50) < waits, 1.2, 0.1)


@pytest.mark.parametrize("loss, learns", [("loss", range(0, 50, 2)), ("by_success", range(50))])
def test_what_comes_before_the_robot_moves_is_learned_unless_it_is_asked_not_to_be(tmp_path, loss, learns):
    drawn = []

    class Seen(Stands):
        def __getitem__(self, i):
            drawn.append(int(i))
            return super().__getitem__(i)

    _, said = run(Weighs(), tmp_path / "every", Seen(), loss=loss)
    assert set(drawn) == set(learns)
    assert ("5 of 50 episodes begin with the robot standing still, for 1.2 s in the middle one: from those steps a "
            "policy can learn to stand still. @loss(skip_idle_start=True) leaves them out") in said
    drawn.clear()
    _, said = run(Weighs(), tmp_path / "skips", Seen(), loss=loss, skip_idle=True)
    assert set(drawn) == {i for i in learns if i % 5}
    assert "left out: 10 steps before the robot moves, at the start of 50 of 50 episodes" in said
    assert not any("standing still" in s for s in said)
    assert any("labelled a failure" in s for s in said) is (loss == "loss")
    drawn.clear()
    _, said = run(Weighs(), tmp_path / "says no", Seen(), loss=loss, skip_idle=False)       # its author has chosen
    assert set(drawn) == set(learns) and not any("stand" in s for s in said)


def test_a_few_robots_that_stand_are_not_worth_a_word(tmp_path):
    assert not any("standing still" in s for s in run(Plain(), tmp_path, Stands(waits=4))[1])


def test_a_run_goes_on_with_the_steps_it_began_with(tmp_path):
    stopped(Plain(), tmp_path)
    assert refused(Plain(), tmp_path, Stands(), skip_idle=True) == "skip_idle_start= (none there, True here)"


def test_a_run_of_robots_that_never_move_has_nothing_to_learn(tmp_path):
    for loss in ("loss", "by_success"):
        with pytest.raises(InvalidRequest, match=r"^the robot moves in no episode that is learned: there is nothing to "
                                                 r"learn from with @loss\(skip_idle_start=True\)$"):
            run(Weighs(), tmp_path, Stands(idle=1), loss=loss, skip_idle=True)

    class Failures(Stands):
        success = np.zeros(50, bool)

    with pytest.raises(InvalidRequest, match="every episode is labelled a failure"):
        run(Plain(), tmp_path, Failures(), skip_idle=True)


class Numbered(Data):
    """Each frame an episode, which its dataset has by a number of its own."""

    episode, episodes, _own_index = np.arange(50), 50, np.arange(50) + 100


@pytest.mark.parametrize("loss, learns", [("loss", range(0, 50, 2)), ("by_success", range(50))])
def test_nothing_is_learned_of_an_episode_held_out(tmp_path, loss, learns):
    """By a loss that says itself what it learns, and is handed every step there is, too."""
    drawn = []

    class Seen(Numbered):
        def __getitem__(self, i):
            drawn.append(int(i))
            return super().__getitem__(i)

    _, said = run(Weighs(), tmp_path, Seen(), loss=loss, hold_out=[4, 7, 20])
    assert set(drawn) == set(learns) - {4, 7, 20}
    assert "holding out 3 of 50 episodes, which it does not learn from: 104, 107, 120" in said
    assert trained.about(tmp_path)["held_out"] == [[104, 107, 120]]


def test_a_run_goes_on_with_the_episodes_it_held_out(tmp_path):
    stopped(Plain(), tmp_path, hold_out=())
    recipe = train._load(tmp_path / train.CHECKPOINT)["recipe"]
    assert set(recipe) == {"batch_size", "begin", "clip_norm", "dataset", "episodes", "lora", "loss", "model",
                           "optimizer", "seed", "steps"}       # as one that knew of none to hold out
    assert refused(Plain(), tmp_path, Numbered(), hold_out=[4, 20]) == "--hold-out (none there, 2 here)"


def test_a_failure_is_learned_from_only_by_a_loss_that_asks(tmp_path):
    class Plain(Policy):
        def loss(self, obs, actions):
            self.handed.append([int(t.split()[1]) for t in obs["task"]])
            return (self.answer(obs["state"]) - actions).square().mean()

    policy = Plain()
    _, said = run(policy, tmp_path / "plain", steps=12)
    drawn = [i for batch in policy.handed for i in batch]
    assert set(drawn) == set(range(0, 50, 2)) and any("25 of 50 episodes are labelled a failure" in s for s in said)
    asks = Policy()
    run(asks, tmp_path / "asks", steps=12)
    assert not all(success.all() for *_, success in asks.handed)


def test_every_frame_is_drawn_once_before_any_again():
    batches = train.Batches(Data(), 8, steps=STEPS)
    drawn = [i for step in range(STEPS) for i in batches.frames(step)]
    assert sorted(drawn[:50]) == list(range(50)) and sorted(drawn[50:100]) == list(range(50))
    assert drawn[:50] != drawn[50:100]
    assert train.Batches(Data(), 8, steps=STEPS).frames(17) == batches.frames(17)


def test_threads_read_the_batches_in_their_order():
    one, many = (train.Batches(Data(), 8, steps=STEPS, start=3, threads=n) for n in (0, 4))
    a, b = list(one), list(many)
    assert len(a) == len(b) == STEPS - 3
    assert all(x[0]["task"] == y[0]["task"] and np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_a_batch_holds_who_drove_only_where_that_is_asked_for():
    batch, = train.Batches(Data(), 8, steps=1)
    observations, actions, mask, success = batch
    more, = train.Batches(Driven(), 8, steps=1, driven=True)
    assert all(np.array_equal(a, b) for a, b in zip(batch[1:], more[1:4])) and more[0]["task"] == observations["task"]
    frames = train.Batches(Data(), 8, steps=1).frames(0)
    assert more[4].tolist() == [[i in (4, 5), i + 1 in (4, 5)] for i in frames]


# where a policy that asks for tensors is handed them, and so where its model is
WHERE = "cuda" if torch.cuda.is_available() else "cpu"


def sent(i):
    """What robot `i` sends: arrays, lists, numbers and text, a window of its own length, and a part of its own."""
    rng = np.random.default_rng(i)
    return {"state": rng.normal(size=3).astype(np.float32), "exact": rng.normal(size=2), "task": f"task {i}",
            "row": [0.5 * i, 1.0], "lift": 0.25 * i, "count": i, "open": i % 2 == 0,
            "arms": [rng.normal(size=2), rng.normal(size=2)], "past": rng.normal(size=(1 + i % 3, 2)),
            "cameras": {"top": rng.integers(256, size=(8, 6, 3), dtype=np.uint8)}, **({"extra": 1.0} if i % 4 else {})}


class Sent(Data):
    def __getitem__(self, i):
        return {**super().__getitem__(i), "observation": sent(i)}


def alike(a, b):
    """Whether two values are of one type, at any depth, and hold the same."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(alike(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(alike, a, b))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    return a.dtype == b.dtype and np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


@pytest.mark.parametrize("collate", [True, False], ids=["stacked", "a list"])
@pytest.mark.parametrize("note", [dict, dict[str, torch.Tensor]], ids=["as sent", "tensors"])
def test_a_loss_is_handed_a_batch_as_infer_is(tmp_path, collate, note):
    """The same eight observations: by the server that answers their robots, and by a run that trains on them."""
    from sequence_ai.base import SeqFlags
    from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec
    from sequence_ai.engine.adapter import RegisteredAdapter

    class Keeps(Plain):
        def __init__(self):
            super().__init__()
            self.model.to(WHERE)

        def infer(self, obs: note):
            self.served = obs
            return [0.0] * 8

        def loss(self, obs: note, actions):
            self.trained = obs
            states = obs["state"] if collate else [o["state"] for o in obs]
            return (self.answer(torch.stack([torch.as_tensor(s) for s in states]).to(WHERE)) - actions).square().mean()

    Keeps.infer.__seq_concurrent__ = {"sizes": [8], "collate": collate}
    spec = PolicySpec(name="keeps", gpu="cpu", image=ImageSpec(base="python:3.11-slim"))
    adapter = RegisteredAdapter(Keeps, SimpleNamespace(cls=Keeps, registration=PolicyRegistration(
        spec=spec, handler_ref=f"{__name__}:Keeps", bindings={SeqFlags.INFER: "infer"})))
    adapter.load(None)
    run(adapter.built, tmp_path, Sent(), steps=1)
    drawn = train.Batches(Data(), 8, steps=1, among=Data().learned().frames).frames(0)
    for i in drawn:
        adapter.observe(sent(i), episode_id=f"e{i}", seq=0)
    assert adapter.infer_batch(seeds=[None] * 8, episode_ids=[f"e{i}" for i in drawn], params=[None] * 8) == [0.0] * 8
    assert alike(adapter.built.served, adapter.built.trained)


def test_a_loss_by_the_names_of_its_inputs(tmp_path):
    class ByName(Policy):
        def loss(self, state, task, actions):
            assert len(task) == len(state) == len(actions) == 8
            return (self.answer(state) - actions).square().mean()

    run(ByName(), tmp_path, steps=2)


def test_a_run_of_another_recipe_is_not_gone_on_with(tmp_path):
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path, Data(stop_at=9))
    assert refused(Policy(), tmp_path, batch_size=4) == "batch_size= (8 there, 4 here)"
    run(Policy(), tmp_path)
    with pytest.raises(InvalidRequest, match="holds a finished run"):
        run(Policy(), tmp_path)


def test_a_run_goes_on_from_the_weights_it_was_given(tmp_path):
    """Every one of them trained, the checkpoint would put the first ones' in place of the others', and say nothing."""
    def about(weights, datasets):
        return {"policy": "towels", "weights": [weights], "datasets": datasets}

    whole, _ = run(Policy(), tmp_path / "whole")
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path / "taken", Data(stop_at=9), about=about("hf://org/a", ["there"]))
    assert refused(Policy(), tmp_path / "taken", about=about("hf://org/b", ["there"])) == (
        "weights= (hf://org/a there, hf://org/b here)")
    assert refused(Policy(), tmp_path / "taken", about=about("other", ["there"])) == (
        "--weights (hf://org/a there, other here)")
    again, _ = run(Policy(), tmp_path / "taken", about=about("hf://org/a", ["moved/here"]))         # the same data
    assert ends_as(whole, again) and trained.about(tmp_path / "taken")["datasets"] == ["moved/here"]


def test_a_loss_that_cannot_train_says_why(tmp_path):
    class Gone(Policy):
        def loss(self, obs, actions):
            return super().loss(obs, actions, mask=1.0, success=torch.ones(8))[0] * float("nan")

    class Number(Policy):
        def loss(self, obs, actions):
            return 0.5

    with pytest.raises(InvalidRequest, match="the loss is nan by step 1"):
        run(Gone(), tmp_path / "a")
    with pytest.raises(InvalidRequest, match="Number.loss returned float 0.5: a loss is one number"):
        run(Number(), tmp_path / "b")


@pytest.mark.parametrize("returns, says", [
    (lambda loss: None, "returned None: a loss is one number"),
    (lambda loss: {"loss": loss}, "returned a dict: a loss is one number, .*, or a tuple of it and more to log"),
    (lambda loss: (loss, loss, loss), "returned a tuple of 3: a loss is one number"),
    (lambda loss: loss.expand(2), r"returned a tensor of shape \(2,\): a loss is one number"),
    (lambda loss: (loss, loss), r"returned a tensor of shape \(\) beside its loss: more to log is {name: number}"),
    (lambda loss: (loss, {"a": 1.0, "each": loss.expand(3)}),
     r"returned a tensor of shape \(3,\) as 'each' beside its loss: more to log is {name: number}"),
    (lambda loss: (loss, {"said": "well"}), "returned str 'well' as 'said' beside its loss"),
], ids=["none", "a dict", "three", "a vector", "a tensor beside", "a vector beside", "text beside"])
def test_what_a_loss_may_return(tmp_path, returns, says):
    class Odd(Plain):
        def loss(self, obs, actions):
            return returns(super().loss(obs, actions))

    with pytest.raises(InvalidRequest, match=f"Odd.loss {says}"):
        run(Odd(), tmp_path)


def test_what_a_loss_measured_beside_itself_is_let_go_before_the_next(tmp_path):
    """The numbers alone are kept: the graph of what a loss only logs holds what it was computed from, and no backward
    frees that, so a batch would need the room of two."""
    kept, alive = [], []

    class Aside(Plain):
        def loss(self, obs, actions):
            alive.extend(one() is not None for one in kept[-1:])
            made = torch.ones(4, requires_grad=True).exp()
            kept.append(weakref.ref(made))
            return super().loss(obs, actions), {"aside": made.square().mean()}

    run(Aside(), tmp_path)
    assert alive == [False] * 23


@pytest.mark.parametrize("kind", [float, torch.tensor])
def test_the_log_says_the_learning_rate_each_step_was_taken_at(tmp_path, kind):
    """And not the one its schedule has set for the next; where a run was stopped and gone on with too."""
    used = []

    class Slows(Plain):
        def optimizer(self, params, steps):
            made = torch.optim.AdamW(params, lr=kind(1e-2))
            made.register_step_pre_hook(lambda one, *_: used.append(float(one.param_groups[0]["lr"])))
            return made, torch.optim.lr_scheduler.CosineAnnealingLR(made, steps)

    stopped(Slows(), tmp_path)
    run(Slows(), tmp_path)
    lines = [json.loads(line) for line in (tmp_path / train.LOG).read_text().splitlines()]
    assert [line["lr"] for line in lines] == used and len(set(used)) == STEPS


def test_the_log_holds_numbers_of_what_it_measured(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(train, "SOONEST_S", 1e9)
    monkeypatch.setattr(train, "_LOG_POINTS", 6)                        # a line every four steps

    class Timed(Plain):
        calls = 0

        def loss(self, obs, actions):
            self.calls += 1
            clock[0] += 60.0 if self.calls == 1 else 0.5                # what the first makes ready is made once
            now_and_then = {} if self.calls % 2 else {"even": np.float32(self.calls)}
            return super().loss(obs, actions), {"ratio": float("nan"), "step": 99, "loss": 7.0, **now_and_then}

        def optimizer(self, params):
            return torch.optim.AdamW(params, lr=torch.tensor(1e-2))

    def no_number(said):
        raise AssertionError(f"{said} is no JSON")

    class Slow(Data):
        def __getitem__(self, i):
            clock[0] += 0.0625
            return super().__getitem__(i)

    _, said = run(Timed(), tmp_path, Slow())
    lines = [json.loads(line, parse_constant=no_number) for line in (tmp_path / train.LOG).read_text().splitlines()]
    assert all(line["timing"]["data_s"] == 0.5 for line in lines)           # eight examples a step
    first, *lines = lines
    assert all(line["timing"]["data_share"] == 0.5 for line in lines)
    assert (first["step"], first["first"], first["steps_s"], first["ratio"]) == (1, True, None, None)
    assert [line["step"] for line in lines] == [4, 8, 12, 16, 20, 24]
    assert [line["even"] for line in lines] == [3, 7, 11, 15, 19, 23]
    assert all(line["ratio"] is None and 0 < line["loss"] < 7 for line in lines)
    assert all(line["lr"] == pytest.approx(1e-2) and line["steps_s"] == 1.0 for line in lines)
    began, then = [s for s in said if s.startswith("step ")][:2]
    assert began.startswith("step 1 of 24  loss ") and "steps/s" not in began
    assert then.startswith("step 4 of 24  loss ") and then.endswith("  1 steps/s  20 s left")


def test_a_run_says_its_first_step_as_it_is_taken_and_every_line_of_its_log_is_what_it_was(tmp_path, monkeypatch):
    """A line is written every thousandth of a run's steps: where one takes nine seconds and there are 20,000, three
    minutes would go by with nothing said of a run that gets on. A run gone on with says the first it takes too."""
    def lines(name: str, a_line_every: int, how=run) -> list[dict]:
        monkeypatch.setattr(train, "_LOG_POINTS", STEPS // a_line_every)
        how(Plain(), tmp_path / name)
        return [json.loads(line) for line in (tmp_path / name / train.LOG).read_text().splitlines()]

    every_step = lines("each", 1)
    each = {line["step"]: line["loss"] for line in every_step}
    assert [*each] == [*range(1, STEPS + 1)] and not any("first" in line for line in every_step)
    its = lines("its", 6)
    assert [(line["step"], line.get("first")) for line in its] == [
        (1, True), (6, None), (12, None), (18, None), (24, None)]
    assert its[0]["loss"] == pytest.approx(each[1]) and its[0]["steps_s"] is None and its[0]["of"] == STEPS
    for line in its[1:]:                                                        # that first one is in the next's too
        assert line["loss"] == pytest.approx(np.mean([each[n] for n in range(line["step"] - 5, line["step"] + 1)]))
    _, said = run(Plain(), tmp_path / "said")
    assert [line.split("  ")[0] for line in said if line.startswith("step ")][:2] == ["step 1 of 24", "step 6 of 24"]
    began = [(line["step"], line.get("first")) for line in lines("goes on", 6, stopped)]
    assert began == [(1, True), (6, None)]                                      # told to stop after the tenth
    assert [(line["step"], line.get("first")) for line in lines("goes on", 6)] == [
        *began, (11, True), (12, None), (18, None), (24, None)]


def paced(monkeypatch, out, policy=Plain, waits=0.0, takes=0.5, **changed):
    """The lines of a run, one a step, by a clock that `policy` and the data move: a step `takes` so long once five are
    taken, and each example but those of the first three batches, which are read before the first step is taken, `waits`
    seconds more."""
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])

    class Moves(policy):
        calls = 0

        def loss(self, obs, actions):
            self.calls += 1
            clock[0] += 60.0 if self.calls == 1 else 9.0 if self.calls <= 5 else takes      # it is made ready for five
            return super().loss(obs, actions)

        def optimizer(self, params):
            class Copied(torch.optim.AdamW):
                def state_dict(self):
                    clock[0] += 20.0                                            # as many gigabytes leave their GPU
                    return super().state_dict()

            return Copied(params, lr=1e-2)

    class Reads(Data):
        def __getitem__(self, i):
            clock[0] += waits if self.read >= 3 * 8 else 0.0
            return super().__getitem__(i)

    _, said = run(Moves(), out, Reads(), **changed)
    return [json.loads(line) for line in (out / train.LOG).read_text().splitlines()], said


def test_a_runs_pace_is_that_of_its_steps_once_it_is_under_way(tmp_path, monkeypatch):
    """The first five make ready what the others go by, and have their batches read before the run began: once as many
    are taken past them, what it still takes is reckoned from those alone."""
    monkeypatch.setattr(train, "SOONEST_S", 1e9)
    lines, said = paced(monkeypatch, tmp_path)
    assert [line["steps_s"] for line in lines[:9]] == [None, *(
        pytest.approx((n - 1) / (4 * 9.0 + 0.5 * (n - 5) if n > 5 else 9.0 * (n - 1)), abs=1e-3) for n in range(2, 10))]
    assert [line["steps_s"] for line in lines[9:]] == [2.0] * 15
    assert not any("steps/s" in line and "  2 steps/s" not in line for line in said if line.startswith("step 24 "))


@pytest.mark.parametrize("takes", [150.0, 7000.0])
def test_the_pace_of_long_steps_is_as_near_as_that_of_short_ones(tmp_path, monkeypatch, takes):
    """About how long all of them take is reckoned by it, on the platform too."""
    monkeypatch.setattr(train, "SOONEST_S", 1e9)
    assert paced(monkeypatch, tmp_path, takes=takes)[0][-1]["steps_s"] == pytest.approx(1 / takes, rel=1e-3)


def test_the_clock_is_read_once_the_gpu_is_done_with_a_step(monkeypatch):
    """It takes them a second each, long after they were asked of it: all at once, but for where its answer is read."""
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])

    class Asked:
        def __init__(self, done):
            self.done = done

        def detach(self):
            return self

        def __radd__(self, _):
            return self

        def __add__(self, later):
            return later

        def __float__(self):
            clock[0] = max(clock[0], self.done)
            return 1.0

    log = io.StringIO()
    lines = train._Lines(log, 20_000, 0, lambda _: None)
    for step in range(1, 41):
        lines.add(step, Asked(float(step)), None, SimpleNamespace(param_groups=[{"lr": 0.1}]))
    assert [(line["step"], line["steps_s"]) for line in map(json.loads, log.getvalue().splitlines())] == [
        (1, None), (20, 1.0), (40, 1.0)]


def test_the_time_a_checkpoint_takes_is_no_steps_pace(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    monkeypatch.setattr(train, "MACHINE_LASTS_S", 0.0)
    kept = []
    written = train._Checkpoint.write
    monkeypatch.setattr(train._Checkpoint, "write", lambda self, step, **how: (kept.append(step), written(
        self, step, **{**how, "wait": True})))
    lines, _ = paced(monkeypatch, tmp_path)
    assert len([step for step in kept if step > 10]) > 5                        # twenty seconds each
    assert [line["steps_s"] for line in lines[9:]] == [2.0] * 15


def test_the_log_says_how_much_of_its_time_a_run_waits_for_its_data(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SOONEST_S", 1e9)
    lines, _ = paced(monkeypatch, tmp_path, waits=0.0625)                       # half a second a batch
    assert [line["timing"]["data_share"] for line in lines[9:]] == [0.5] * 15
    assert lines[0]["timing"] == {"data_s": 0.0} and lines[9]["timing"]["data_s"] == 0.5
    assert [line["timing"]["data_share"] for line in paced(monkeypatch, tmp_path / "none")[0][9:]] == [0.0] * 15
    assert all("gpu" not in line for line in lines)                             # which has a memory of its own


@pytest.mark.skipif(not torch.cuda.is_available(), reason="an NVIDIA GPU's memory")
def test_the_log_says_the_most_of_a_gpus_memory_that_was_held(tmp_path):
    class There(Plain):
        def __init__(self):
            super().__init__()
            self.model.cuda()

        def answer(self, state):
            held = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")     # a quarter of a GiB, as a step's own
            return super().answer(torch.as_tensor(state).cuda()) + held[0]

    run(There(), tmp_path)
    held = {json.loads(line)["gpu"]["gib"] for line in (tmp_path / train.LOG).read_text().splitlines()}
    assert len(held) == 1 and 0.25 <= held.pop() < 0.5


def test_a_first_step_whose_loss_is_no_number_ends_the_run_there(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "_LOG_POINTS", 2)

    class Breaks(Plain):
        def loss(self, obs, actions):
            return super().loss(obs, actions) * float("nan")

    with pytest.raises(InvalidRequest, match="the loss is nan by step 1: "):
        run(Breaks(), tmp_path)


def keeps(collate):
    """A policy that keeps what its loss is handed: its observations as tensors, one batch or a list."""
    class Keeps(Plain):
        def __init__(self):
            super().__init__()
            self.model.to(WHERE)
            self.handed = []

        def infer(self, obs: dict[str, torch.Tensor]):
            return [0.0] * 8

        def loss(self, obs: dict[str, torch.Tensor], actions, mask, success):
            self.handed.append((obs, actions, mask, success))
            state = obs["state"] if collate else torch.stack([o["state"] for o in obs])
            return (self.answer(state) - actions).square().mean()

    Keeps.infer.__seq_concurrent__ = {"sizes": [8], "collate": collate}
    return Keeps()


class Kinds(Data):
    """Observations with something of each kind that a robot sends."""

    def __getitem__(self, i):
        rng, one = np.random.default_rng(i), super().__getitem__(i)
        still = rng.integers(0, 255, (72, 96, 3)).astype(np.uint8)
        still.flags.writeable = False                       # as a picture that was unpacked is
        return {**one, "observation": {
            **one["observation"], "still": still, "depth": rng.integers(0, 4000, (72, 96)).astype(np.uint16),
            "arm": {"joints": rng.normal(size=7), "gripper": np.float32(i), "closed": i % 2 == 0},
            "wrists": [rng.integers(0, 255, (72, 96, 3)).astype(np.uint8) for _ in range(2)],
            "window": rng.normal(size=(1 + i % 3, 4)).astype(np.float32), "speed": 0.1 * i, "words": ["a", str(i)]}}


@pytest.mark.parametrize("collate", [True, False], ids=["stacked", "a list"])
def test_a_batch_made_ready_ahead_is_the_one_a_loss_is_handed(collate):
    """To the bit, though another thread makes it, on the CPU, before it goes to the GPU."""
    policy, data = keeps(collate), Kinds()
    call, listed, near, _ = train._loss_of(policy, "loss")
    batch = train.Batches(data, 8, steps=1, listed=listed)._together([data[i] for i in range(8)])
    call(batch)
    call(near(batch))
    now, ahead = policy.handed
    assert alike(now, ahead) and isinstance(ahead[0], dict) == collate
    if collate:
        assert ahead[0]["still"].shape == (8, 72, 96, 3) and ahead[0]["window_mask"].dtype == torch.bool


@pytest.mark.parametrize("collate", [True, False], ids=["stacked", "a list"])
@pytest.mark.parametrize("read", [iter, pytest.param(apart._made_apart, marks=pytest.mark.skipif(
    sys.platform != "linux", reason="a run on an NVIDIA GPU reads so, which a Mac has not"))], ids=["here", "apart"])
def test_batches_made_ready_by_the_threads_that_read_them_come_in_order_and_whole(read, collate):
    policy, data = keeps(collate), Kinds()
    call, listed, near, _ = train._loss_of(policy, "loss")
    how = {"steps": 5, "threads": 3, "listed": listed}
    for ready, batch in zip(read(train._Near(near, data, 8, **how)), train.Batches(data, 8, **how), strict=True):
        call(ready)
        call(batch)
    assert len(policy.handed) == 10 and alike(policy.handed[::2], policy.handed[1::2])


class Bench:
    """A stand-in for a GPU: what is copied to it, computed on it and waited for, in the order that it was. A step it
    was given is computed once somebody waits for it."""

    def __init__(self):
        self.did, self.on, self.most = [], set(), 0

    def copied(self, batch):
        self.did.append(f"copied {batch}")
        self.on.add(batch)
        self.most = max(self.most, len(self.on))
        return batch, None

    def given(self, batch, there):
        self.now = batch
        return batch

    def mark(self):
        bench, step = self, self.now

        class Mark:
            def synchronize(self):
                if step in bench.on:
                    bench.did.append(f"computed {step}")
                    bench.on.discard(step)

        return Mark()


class Heard:
    waited = 0.0


def comes(there, seconds=20):
    """Waits until `there()`, as another thread has it."""
    until = time.perf_counter() + seconds
    while not there() and time.perf_counter() < until:
        time.sleep(0.001)
    assert there()


def test_the_next_batch_is_on_its_way_while_a_step_is_computed():
    bench, seen = Bench(), []
    for k in train._ahead(range(6), bench, Heard()):
        if k == 0:
            comes(lambda: "copied 1" in bench.did)          # nobody has asked for it
        seen.append(k)
    assert seen == list(range(6)) and [d for d in bench.did if "copied" in d] == [f"copied {k}" for k in seen]
    assert bench.most == 2                                  # a third goes there once the GPU is done with the first
    assert all(bench.did.index(f"computed {k}") < bench.did.index(f"copied {k + 2}") for k in range(4))


def test_a_run_waits_for_a_batch_that_is_late_from_when_the_gpu_has_no_more_to_compute(monkeypatch):
    clock, asked, bench, lines, waits = [0.0], [], Bench(), Heard(), []
    monkeypatch.setattr(train.time, "monotonic", lambda: asked.append(list(bench.did)) or clock[0])

    def read():
        yield from (0, 1)
        comes(lambda: any("computed 1" in did for did in asked))
        clock[0] += 5.0
        yield 2

    for _ in train._ahead(read(), bench, lines):
        waits.append(lines.waited)
    assert waits == [0.0, 0.0, 5.0]


def test_a_batch_that_cannot_be_read_ends_the_run_and_no_thread_is_left():
    before = set(threading.enumerate())         # the threads themselves: one of the test before may end meanwhile

    def read():
        yield 0
        raise InvalidRequest("a video cut short")

    with pytest.raises(InvalidRequest, match="a video cut short"):
        for _ in train._ahead(read(), Bench(), Heard()):
            pass
    for _ in train._ahead(range(9), Bench(), Heard()):
        break                                               # as a run that is told to stop
    comes(lambda: set(threading.enumerate()) <= before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="copies to a GPU")
@pytest.mark.parametrize("collate", [True, False], ids=["stacked", "a list"])
def test_what_goes_to_the_gpu_ahead_is_what_went_there_as_it_was_needed(tmp_path, monkeypatch, collate):
    held, of = [], train._loss_of
    for name in ("ahead", "as needed"):
        policy = keeps(collate)
        if name == "as needed":
            monkeypatch.setattr(train, "_loss_of", lambda *a: (*of(*a)[:3], None))
        path, _ = run(policy, tmp_path / name, Kinds(), threads=2)
        held.append((policy.handed, path))
    (ahead, one), (needed, other) = held
    assert len(ahead) == STEPS and alike(ahead, needed) and ends_as(one, other)
    assert ahead[0][1].device.type == "cuda"


class NoCard:
    """The CPU in the place of a GPU: a batch is where it is computed on already."""

    def __init__(self, device):
        pass

    def copied(self, batch):
        return batch, None

    def given(self, batch, there):
        return batch

    def mark(self):
        return SimpleNamespace(synchronize=lambda: None)


@pytest.mark.skipif(sys.platform != "linux", reason="a run on an NVIDIA GPU reads so, which a Mac has not")
@pytest.mark.parametrize("ends", ["trained", "told to stop", "broken"])
def test_the_process_that_reads_for_a_run_is_over_with_it(tmp_path, monkeypatch, ends):
    """While somebody still holds what the run raised, and with it all that the run had, as a notebook does."""
    of, held, fork, forked = train._loss_of, None, os.fork, []
    monkeypatch.setattr(os, "fork", lambda: forked.append(fork()) or forked[-1])
    monkeypatch.setattr(train, "_loss_of", lambda *a: (*of(*a)[:3], torch.device("cpu")))
    monkeypatch.setattr(train, "_Card", NoCard)

    class Ends(type(keeps(True))):
        def loss(self, obs: dict[str, torch.Tensor], actions, mask, success):
            if len(self.handed) == 5 and ends == "told to stop":
                os.kill(os.getpid(), signal.SIGTERM)
            if len(self.handed) == 5 and ends == "broken":
                raise ValueError("a loss of their own")
            return super().loss(obs, actions, mask, success)

    policy = Ends()
    try:
        run(policy, tmp_path, Kinds(), threads=2)
    except (train.Stopped, ValueError) as exc:
        held = exc

    def over():                                 # its own alone: a test before may have left this process another
        try:
            os.waitpid(forked[0], os.WNOHANG)
        except ChildProcessError:
            return True

    comes(over)
    assert len(forked) == 1
    assert len(policy.handed) == {"trained": STEPS, "told to stop": 6, "broken": 5}[ends]
    assert isinstance(held, {"trained": type(None), "told to stop": train.Stopped, "broken": ValueError}[ends])


def test_the_log_says_how_long_a_step_waited_for_its_batch(tmp_path, monkeypatch):
    """And says it nowhere else: beside the numbers of a line and not one of them, each of which is drawn."""
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(train, "SOONEST_S", 1e9)

    class Slow(Data):
        def __getitem__(self, i):
            clock[0] += 0.05
            return super().__getitem__(i)

    class Timed(Policy):
        def loss(self, obs, actions, *, mask, success):
            clock[0] += 3.0                                                 # of its own, which is no wait
            return super().loss(obs, actions, mask=mask, success=success)[0], {"timing": 7.0}

    _, said = run(Timed(), tmp_path, Slow())
    lines = [json.loads(line) for line in (tmp_path / train.LOG).read_text().splitlines()]
    assert len(lines) == STEPS and all(line["timing"]["data_s"] == pytest.approx(0.4) for line in lines)
    assert {name for line in lines for name, value in line.items() if isinstance(value, (int, float))} == {
        "step", "of", "loss", "lr", "steps_s", "at"}
    assert not any("data_s" in line or "timing" in line for line in said)


def test_weights_with_no_place_in_the_policy_change_nothing(tmp_path):
    run(Policy(), tmp_path, steps=2)
    other = Policy()
    other.model[3] = torch.nn.Linear(16, 6)
    before = copy.deepcopy(other.model.state_dict())
    with pytest.raises(InvalidRequest, match="another version of this policy: 2 of its .* model.3.bias among them"):
        trained.lay(tmp_path, other)
    assert all(torch.equal(before[n], t) for n, t in other.model.state_dict().items())


@pytest.mark.parametrize("lora", [None, {"rank": 2, "alpha": 4.0, "on": None}], ids=["part of the weights", "lora"])
def test_it_is_laid_over_the_weights_it_was_trained_from_alone(tmp_path, lora):
    policy = Policy()
    if lora is None:
        policy.model[0].requires_grad_(False)
    run(policy, tmp_path, steps=2, lora=lora)
    trained.lay(tmp_path, Policy())
    other = Policy()
    with torch.no_grad():
        other.model[0].weight.add_(0.1)
    before = copy.deepcopy(other.model.state_dict())
    with pytest.raises(InvalidRequest, match="trained from other weights than these .*model.0.weight among them"):
        trained.lay(tmp_path, other)
    assert all(torch.equal(before[n], t) for n, t in other.model.state_dict().items())


class Two(Policy):
    """An action head beside a trunk, whose last layer's weight is its embedding's too, and two optimizers."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        torch.manual_seed(1)
        self.words = torch.nn.Embedding(16, 16)
        self.read = torch.nn.Linear(16, 16, bias=False)
        self.read.weight = self.words.weight
        self.head = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.BatchNorm1d(16), torch.nn.Linear(16, 4))
        for module in (self.words, self.head):
            module.to(dtype or torch.float32).eval()

    def answer(self, state):
        return self.head(self.model(torch.as_tensor(state))).reshape(-1, 2, 2)

    def optimizer(self, params, *, steps):
        flat = [p for p in params if p.dim() == 1]
        made = (torch.optim.SGD([p for p in params if p.dim() > 1], lr=1e-2, momentum=0.9),
                *([torch.optim.AdamW(flat, lr=1e-2)] if flat else []))
        return *made, *(torch.optim.lr_scheduler.CosineAnnealingLR(m, steps) for m in made)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_a_part_named_whole_is_trained_itself_beside_a_lora_on_the_rest(tmp_path, dtype):
    lora = {"rank": 2, "alpha": 2.0, "on": None, "whole": r"^head\."}
    policy, state = Two(dtype), torch.randn(5, 3).to(dtype)
    path, said = run(policy, tmp_path, lora=lora)
    held = tensors(path)
    assert {n for n in held if n.endswith(".lora_A")} == {"model.0.lora_A", "model.3.lora_A"}   # the tied layer: none
    assert {"head.0.weight", "head.1.running_mean", "head.2.bias"} < held.keys() and "model.0.weight" not in held
    assert "(LoRA of rank 2 on 2 layers)" in said[0]
    fresh, before = Two(dtype), Two(dtype)
    trained.lay(tmp_path, fresh)
    for module in (policy.head, policy.model):
        module.to(dtype)
    with torch.no_grad():
        got = fresh.answer(state)
        assert torch.allclose(got, policy.answer(state), atol=1e-6 if dtype is torch.float32 else 0.05)
        assert not torch.allclose(got, before.answer(state), atol=1e-3)
    assert torch.equal(fresh.words.weight, before.words.weight)


def test_two_optimizers_and_their_schedules_go_on_as_they_were(tmp_path):
    lora = {"rank": 2, "alpha": 2.0, "on": None, "whole": "head"}
    whole, _ = run(Two(), tmp_path / "whole", lora=lora)
    with pytest.raises(train.Stopped):
        run(Two(), tmp_path / "taken", Data(stop_at=9 * 8 + 1), lora=lora)
    again, _ = run(Two(), tmp_path / "taken", lora=lora)
    a, b = tensors(whole), tensors(again)
    assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


def test_what_an_optimizer_may_be(tmp_path):
    class Twice(Policy):
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-2), torch.optim.AdamW(params[:1], lr=1e-2)

    class Rate(Policy):
        def optimizer(self, params):
            return 1e-4

    with pytest.raises(InvalidRequest, match="Twice.optimizer gives model.0.weight to two optimizers"):
        run(Twice(), tmp_path / "a")
    with pytest.raises(InvalidRequest, match="Rate.optimizer returned float 0.0001: return a torch optimizer, or a"):
        run(Rate(), tmp_path / "b")

    class Nothing(Policy):
        def optimizer(self, params):
            torch.optim.AdamW(params, lr=1e-4)

    with pytest.raises(InvalidRequest, match="Nothing.optimizer returned None: return a torch optimizer"):
        run(Nothing(), tmp_path / "c")


class Apart(Plain):
    """Keeps a part of what it answers by where no torch module holds it."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.heads = [torch.nn.Linear(4, 4)]

    def answer(self, state):
        return (super().answer(state) * self.scale).flatten(1)

    def loss(self, obs, actions):
        return (self.answer(obs["state"]) - actions.flatten(1)).square().mean()


class Listed(Apart):
    def answer(self, state):
        return self.heads[0](super().answer(state) / self.scale)


@pytest.mark.parametrize("make, handed, says", [
    (Apart, lambda p, params: [*params, p.scale], "Apart.optimizer steps self.scale, which is in none"),
    (Listed, lambda p, params: [*params, *p.heads[0].parameters()],
     r"Listed.optimizer steps a weight of shape \(4, 4\), which is in none"),
    (Apart, lambda p, params: params, "Apart.loss is computed with self.scale, which is in none of the policy's torch"),
    (Listed, lambda p, params: params, r"Listed.loss is computed with a weight of shape \(4, 4\), which is in none"),
], ids=["a weight", "a list's", "a weight not handed", "a list's not handed"])
def test_a_weight_no_module_holds_is_not_lost_without_a_word(tmp_path, make, handed, says):
    """It would be trained and not kept, or not even trained."""
    policy = make()
    policy.optimizer = lambda params: torch.optim.AdamW(handed(policy, params), lr=1e-2)
    with pytest.raises(InvalidRequest, match=f"{says}.*ParameterList"):
        run(policy, tmp_path / "whole")
    if handed(policy, []) == []:
        run(policy, tmp_path / "lora", lora={"rank": 2, "alpha": 2.0, "on": None})      # which leaves it as it is


def test_an_optimizer_steps_the_weights_it_is_handed(tmp_path):
    class Other(Plain):
        def optimizer(self, params):
            return torch.optim.AdamW([self.model[0].weight], lr=1e-2)

    class Thawed(Plain):
        def __init__(self):
            super().__init__()
            self.model[0].requires_grad_(False)

        def optimizer(self, params):
            return torch.optim.AdamW([*params, self.model[0].weight.requires_grad_(True)], lr=1e-2)

    lora = {"rank": 2, "alpha": 2.0, "on": None}
    with pytest.raises(InvalidRequest, match="Other.optimizer steps none of the 4 weights to train, which it is"):
        run(Other(), tmp_path / "a", lora=lora)
    run(Other(), tmp_path / "b")                                        # one of them, which is said
    with pytest.raises(InvalidRequest, match="Thawed.optimizer steps model.0.weight, which took no gradient as the"):
        run(Thawed(), tmp_path / "c")


def test_a_weight_that_takes_no_step_is_named(tmp_path):
    class Some(Two):
        def optimizer(self, params, *, steps):
            return torch.optim.SGD(params[:-1], lr=1e-2)

    policy, before = Some(), Some()
    _, said = run(policy, tmp_path)
    assert [s for s in said if "weights, which stay as they are" in s] == [
        "the loss does not reach 1 of the 13 weights, which stay as they are: words.weight",
        "the optimizer was not given 1 of the 13 weights, which stay as they are: head.2.bias"]
    assert torch.equal(policy.words.weight, before.words.weight)
    assert torch.equal(policy.head[2].bias, before.head[2].bias)
    for named, left in ((r"words\.", []), (r"head\.", ["the loss does not reach 1 of the 13"])):   # one it did not name
        again = Some()
        again.loss_never_reaches = named
        _, said = run(again, tmp_path / named[:4])
        assert [s[:35] for s in said if s.startswith("the loss does not reach")] == left


def test_the_gradients_norm_is_held_to_the_one_asked_for(tmp_path):
    class Plain(Policy):
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1.0)

    def moved(out, **how):
        policy, before = Plain(), Plain()
        run(policy, tmp_path / out, steps=1, **how)
        return float(torch.cat([(a - b).detach().reshape(-1) for a, b in zip(policy.model.parameters(),
                                                                             before.model.parameters())]).norm())

    assert moved("free") > 0.02 and moved("held", clip_norm=0.01) == pytest.approx(0.01, rel=1e-3)
    assert moved("above", clip_norm=1e6) == moved("again")


def test_a_run_begins_where_an_earlier_one_ended(tmp_path):
    lora = {"rank": 2, "alpha": 4.0, "on": None, "whole": None}
    run(Policy(), tmp_path / "first", lora=lora)
    run(Policy(), tmp_path / "second", lora=lora, steps=1, begin=tmp_path / "first")
    first, second, fresh = (tensors(p) for p in (tmp_path / "first" / trained.FILE, tmp_path / "second" / trained.FILE,
                                                 run(Policy(), tmp_path / "fresh", lora=lora, steps=1)[0]))
    b = "model.0.lora_B"                                            # zero before any step: each moves it by one
    assert (second[b] - first[b]).abs().max() < 0.011 < first[b].abs().max() and not torch.equal(first[b], second[b])
    assert fresh[b].abs().max() < 0.011
    served = Policy()                                       # laid over the policy's own weights, as the first is
    trained.lay(tmp_path / "second", served)
    with pytest.raises(InvalidRequest, match="trained other weights than this policy trains now"):
        run(Policy(), tmp_path / "third", begin=tmp_path / "first")
    other = Policy()
    with torch.no_grad():
        other.model[0].weight.add_(0.1)
    with pytest.raises(InvalidRequest, match="trained from other weights than these"):
        run(other, tmp_path / "third", lora=lora, begin=tmp_path / "first")


def test_a_run_is_gone_on_with_by_the_code_it_was_begun_with(tmp_path):
    class Changed(Policy):
        def loss(self, obs, actions):
            return (self.answer(obs["state"]) - actions).abs().mean()

    class Faster(Policy):
        rate = 1e-2

        def optimizer(self, params):
            return torch.optim.AdamW(params, lr=self.rate)

    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path / "a", Data(stop_at=9))
    assert refused(Changed(), tmp_path / "a") == "loss()"
    with pytest.raises(train.Stopped):
        run(Faster(), tmp_path / "b", Data(stop_at=9))
    Faster.rate = 1e-1                                              # the same code, and another number
    assert refused(Faster(), tmp_path / "b") == "optimizer()"

    class Rises(Faster):
        rate = 1e-2

        def optimizer(self, params):                                # the same numbers, and other code
            made = torch.optim.AdamW(params, lr=self.rate)
            return made, torch.optim.lr_scheduler.LambdaLR(made, lambda step: 1.0)

    class Falls(Rises):
        def optimizer(self, params):
            made = torch.optim.AdamW(params, lr=self.rate)
            return made, torch.optim.lr_scheduler.LambdaLR(made, lambda step: 1 / (1 + step))

    with pytest.raises(train.Stopped):
        run(Rises(), tmp_path / "c", Data(stop_at=9))
    assert refused(Falls(), tmp_path / "c") == "optimizer()"


class Held(Policy):
    """The policy of the run in data/run-0.79.0, whose recipe holds the text of these two methods: leave it as it
    is."""

    def loss(self, obs, actions):
        return (self.answer(obs["state"]) - actions).square().mean()

    def optimizer(self, params, *, steps):
        made = torch.optim.AdamW(params, lr=1e-2)
        return made, torch.optim.lr_scheduler.CosineAnnealingLR(made, steps)


def test_a_run_goes_on_after_a_release_and_after_torch_is_upgraded(tmp_path):
    """One that sequence-ai 0.79.0 wrote with torch 2.6.0, stopped at step 10: an AdamW of torch 2.7 says one thing more
    of itself, decoupled_weight_decay, which nobody changed."""
    shutil.copytree(Path(__file__).parent / "data" / "run-0.79.0", tmp_path / "held")
    held = torch.load(tmp_path / "held" / train.CHECKPOINT, weights_only=True)
    assert "decoupled_weight_decay" not in str(held["recipe"]["optimizer"]) + str(held["optimizers"][0]["param_groups"])
    path, said = run(Held(), tmp_path / "held")
    assert "going on from step 10 of 24" in said
    begun = held["tensors"]["model.0.weight"]
    assert 0 < (tensors(path)["model.0.weight"] - begun).abs().max() < 14 * 0.011        # AdamW's steps of 0.01 at most


def test_another_release_of_an_optimizers_package_may_say_more_of_it_and_change_no_number(tmp_path):
    class Own(torch.optim.Optimizer):
        more = {}

        def __init__(self, params, lr):
            super().__init__(params, {"lr": lr, **self.more})

        def step(self):
            for group in self.param_groups:
                assert group.keys() > self.more.keys()
                for p in group["params"]:
                    p.data.sub_(p.grad, alpha=group["lr"])

    class Uses(Policy):
        rate, both = 1e-2, False

        def optimizer(self, params):
            first, *others = params
            return (Own([first], self.rate), *([Own(others, self.rate)] if self.both else []))

    stopped(Uses(), tmp_path)
    Own.more = {"centred": False}
    for changed in ({"rate": 1e-1}, {"both": True}):
        assert refused(type("Uses", (Uses,), changed)(), tmp_path) == "optimizer()"
    assert "going on from step 10 of 24" in run(Uses(), tmp_path)[1]


def said_by(**numbers):
    """A decorator of numbers on a loss, as @seq.loss is."""
    def mark(fn):
        fn.__seq_loss__ = numbers
        return fn

    return mark


@pytest.mark.parametrize("steps, again", [(24, True), (7, True), (6, False)])
def test_a_run_that_reads_its_data_more_than_once_keeps_its_pictures(tmp_path, steps, again):
    """And no other, whose memory they would take for nothing: 50 frames, by eights."""
    keeps = []

    class Looks(Policy):
        def loss(self, obs, actions, *, mask, success):
            keeps.append(lerobot._files().kept.room > 0)
            return super().loss(obs, actions, mask=mask, success=success)

    run(Looks(), tmp_path / "whole", steps=steps)
    assert keeps == [again] * steps and lerobot._files().kept is None
    if steps == 24:
        stopped(Looks(), tmp_path / "taken")
        assert lerobot._files().kept is None


def test_the_pictures_a_run_keeps_leave_room_for_its_checkpoint(tmp_path, monkeypatch):
    """What is trained and AdamW's two moments of it, which are in memory once more while one is written."""
    asked, policy = [], Policy()
    monkeypatch.setattr(lerobot, "_room", lambda checkpoint: asked.append(checkpoint) or 1 << 20)
    run(policy, tmp_path)
    assert asked == [3 * sum(p.nbytes for p in policy.model.parameters())]


class Short(Policy):
    @said_by(steps=24, action_chunk_len=None)
    def loss(self, obs, actions, *, mask, success):
        return (self.answer(obs["state"]) - actions).square().mean()

    def optimizer(self, params, *, steps):
        return torch.optim.AdamW(params, lr=1 / steps)


class Longer(Short):
    @said_by(steps=48, action_chunk_len=None)
    def loss(self, obs, actions, *, mask, success):
        return (self.answer(obs["state"]) - actions).square().mean()


class Answers(Short):
    @said_by(steps=24, action_chunk_len=2)
    def loss(self, obs, actions, *, mask, success):
        return (self.answer(obs["state"]) - actions).square().mean()


class Wider(Short):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 32), torch.nn.Linear(32, 4))


class Read(Data):
    """Data that is told by the rate and the horizon it is read at, and by what is in it."""

    def __init__(self, hz=10, horizon=2, holds="frames", **more):
        super().__init__(**more)
        self.hz, self.horizon, self.holds = hz, horizon, holds

    def fingerprint(self, hz=None, horizon=None):
        return f"{self.holds} {hz or self.hz} {horizon or self.horizon}"


LORA = {"rank": 2, "alpha": 2.0, "on": None, "whole": None}


@pytest.mark.parametrize("policy, data, changed, says", [
    (Longer, {}, {"steps": 48}, "steps= (24 there, 48 here)"),
    (Short, {}, {"steps": 48, "batch_size": 4, "clip_norm": 1.0},
     "steps= (24 there, 48 here), batch_size= (8 there, 4 here) and clip_norm= (none there, 1 here)"),
    (Short, {"hz": 5}, {}, "hz= (10 there, 5 here)"),
    (Short, {"horizon": 4}, {}, "action_chunk_valid_len= (2 there, 4 here)"),
    (Answers, {"horizon": 2}, {}, "action_chunk_len= (none there, 2 here)"),
    (Short, {"holds": "others"}, {"datasets": ["./b"]}, "--dataset (./a there, ./b here)"),
    (Short, {"holds": "others", "hz": 5}, {"datasets": ["./b"]},
     "--dataset (./a there, ./b here) and hz= (10 there, 5 here)"),
    (Short, {"holds": "others"}, {}, "what --dataset ./a holds"),
    (Short, {}, {"weights": ["base", "more"]}, "--weights (base there, base, more here)"),
    (Short, {}, {"weights": []}, "--weights (base there, none here)"),
    (Short, {"holds": "turned"}, {"arm": {"name": "bench", "sha256": "b"}}, "--arm (none there, bench here)"),
    (Short, {"holds": "turned"}, {"cameras": {"top": "up"}}, "--camera (none there, top=up here)"),
    (Short, {}, {"lora": LORA}, "@lora (none there, rank=2, alpha=2 here)"),
    (Wider, {}, {}, "the shape of its model"),
    (Short, {}, {"policy": "folds", "steps": 48, "batch_size": 4}, "policy (towels there, folds here)"),
], ids=lambda held: held if isinstance(held, str) else "")
def test_only_what_was_changed_is_said_by_the_name_it_is_written_by(tmp_path, policy, data, changed, says):
    """What follows from it - the loss's source with its steps, a learning rate from them - nobody changed."""
    def about(**more):
        return {"policy": "towels", "weights": ["base"], "datasets": ["./a"], **more}

    with pytest.raises(train.Stopped):
        run(Short(), tmp_path, Read(stop_at=9), about=about())
    given = {k: changed.pop(k) for k in ("policy", "weights", "datasets", "arm", "cameras") if k in changed}
    assert refused(policy(), tmp_path, Read(**data), about=about(**given), **changed) == says
    run(Short(), tmp_path, Read(), about=about(datasets=["moved/a"]))


def test_what_was_changed_of_a_lora_is_said(tmp_path):
    with pytest.raises(train.Stopped):
        run(Short(), tmp_path, Read(stop_at=9), lora=LORA)
    for more, says in (({"rank": 4, "alpha": 4.0}, "@lora's rank= (2 there, 4 here)"),
                       ({"alpha": 1.0}, "@lora's alpha= (2 there, 1 here)"),
                       ({"whole": "3"}, "@lora's whole= (none there, 3 here)")):
        assert refused(Short(), tmp_path, Read(), lora={**LORA, **more}) == says


@pytest.mark.parametrize("arm, says", [("a", "what --dataset ./a holds"), ("b", "what --arm bench holds")])
def test_what_an_arm_or_a_dataset_of_the_same_name_holds_may_be_another(tmp_path, arm, says):
    def about(sha256):
        return {"policy": "towels", "weights": [], "datasets": ["./a"], "arm": {"name": "bench", "sha256": sha256}}

    with pytest.raises(train.Stopped):
        run(Short(), tmp_path, Read(stop_at=9), about=about("a"))
    assert refused(Short(), tmp_path, Read(holds="others"), about=about(arm)) == says


def test_the_training_a_run_goes_over_is_said_by_the_name_it_was_given_by(tmp_path):
    """And not by what the recipe has of what is in it."""
    def about(*weights):
        return {"policy": "towels", "weights": list(weights), "datasets": ["./a"]}

    done, more = (run(Short(), tmp_path / name, Read(), steps=steps)[0].parent
                  for name, steps in (("done", 1), ("more", 2)))
    with pytest.raises(train.Stopped):
        run(Short(), tmp_path / "alone", Read(stop_at=9), about=about())
    assert refused(Short(), tmp_path / "alone", Read(), begin=done, about=about("done")) == (
        "--weights (none there, done here)")
    with pytest.raises(train.Stopped):
        run(Short(), tmp_path / "over", Read(stop_at=9), begin=done, about=about("done"))
    for name, says in (("more", "--weights (done there, more here)"), ("done", "what --weights done holds")):
        assert refused(Short(), tmp_path / "over", Read(), begin=more, about=about(name)) == says
    run(Short(), tmp_path / "over", Read(), begin=done, about=about("done"))


def test_a_run_that_an_earlier_version_began_goes_on_and_says_what_it_can(tmp_path):
    """Its checkpoint says what its recipe is and not what the recipe's hashes are of."""
    whole, _ = run(Short(), tmp_path / "whole", Read())
    with pytest.raises(train.Stopped):
        run(Short(), tmp_path / "taken", Read(stop_at=9))
    path = tmp_path / "taken" / train.CHECKPOINT
    held = torch.load(path, weights_only=True)
    del held["of"]
    torch.save(held, path)

    class Changed(Short):
        def loss(self, obs, actions):
            return (self.answer(obs["state"]) - actions).abs().mean()

    for policy, data, changed, says in ((Longer, {}, {"steps": 48}, "steps= (24 there, 48 here)"),
                                        (Changed, {}, {}, "loss()"), (Short, {"holds": "others"}, {}, "--dataset"),
                                        (Changed, {"holds": "others"}, {}, "--dataset and loss()"),
                                        (Short, {}, {"clip_norm": 1.0}, "clip_norm= (none there, 1 here)")):
        assert refused(policy(), tmp_path / "taken", Read(**data), **changed) == says
    again, said = run(Short(), tmp_path / "taken", Read())
    assert ends_as(whole, again) and said[0].startswith("going on from step ")


def test_a_batch_the_gpu_has_no_room_for_says_what_to_lower(tmp_path):
    class Big(Policy):
        def loss(self, obs, actions):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    with pytest.raises(InvalidRequest, match="a batch of 8 does not fit the GPU's memory: lower batch_size"):
        run(Big(), tmp_path)


def test_a_policy_with_nothing_of_torchs_says_so(tmp_path):
    class Jax:
        def __init__(self):
            self.params = {"w": np.zeros(3)}

        loss, optimizer = Policy.loss, Policy.optimizer

    with pytest.raises(InvalidRequest, match="Jax holds no torch module in its attributes: .*@sequence_ai.trained$"):
        run(Jax(), tmp_path / "a")
    with pytest.raises(InvalidRequest, match="no weight of the policy has 'hed' in its name: they begin model.0, mode"):
        run(Policy(), tmp_path / "b", lora={"rank": 2, "alpha": 2.0, "on": None, "whole": "hed"})
    with pytest.raises(InvalidRequest, match="no linear layer of the policy has 'attn' in its name: its weights begin"):
        run(Policy(), tmp_path / "c", lora={"rank": 2, "alpha": 2.0, "on": "attn"})


def test_a_policy_loaded_in_inference_mode_trains(tmp_path):
    with torch.inference_mode():
        policy = Policy()
    run(policy, tmp_path, steps=2)


def test_a_checkpoint_costs_little_of_a_run():
    assert train.interval(0.01) == train.SOONEST_S
    assert 1000 < train.interval(30) < 2000


def test_a_machine_that_only_serves_needs_no_safetensors(tmp_path, monkeypatch):
    """Read as safetensors itself reads it, in every dtype a weight is kept in, and an empty one."""
    held = {f"model.{n}": (torch.arange(6) - 2).reshape(2, 3).to(dtype) for n, dtype in enumerate(
        (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.uint8, torch.bool))}
    held.update({"model.none": torch.empty(0), "model.count": torch.tensor(7)})
    path = trained.save(None, trained.Trained(held), tmp_path / "all", {"policy": "towels"})
    theirs = tensors(path)
    run(Policy(), tmp_path / "run", steps=2, lora={"rank": 2, "alpha": 4.0, "on": None})
    with monkeypatch.context() as without:
        for name in ("safetensors", "safetensors.torch"):
            without.setitem(sys.modules, name, None)
        ours = trained.read(path.parent)
        assert trained.about(path.parent)["policy"] == "towels"
        assert trained.lay(tmp_path / "run", Policy())
    assert ours.keys() == theirs.keys() == held.keys()
    assert all(torch.equal(ours[n], theirs[n]) and ours[n].dtype == theirs[n].dtype for n in held)
