"""
A run whose machine is about to go hands its checkpoint on (engine/train.py, SIGUSR2): down the pipes its machine names,
a part each and all at once, straight from where its weights are - no copy of them made, nothing written on a disk that
is slower than the network -, and stops. What came out of the pipes is gone on with elsewhere as any checkpoint is, to
the weights of a run nobody stopped.

    python -m pytest -q tests/engine/test_checkpoint_out.py
"""
import contextlib
import json
import os
import shutil
import signal
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")         # how the loss is handed its observations is the contract's
from safetensors.torch import load_file  # noqa: E402

from sequence_ai.engine import train, trained  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine._memory import most_beside  # noqa: E402
from tests.engine.test_train import STEPS, Breaks, Data, Plain, Policy, ends_as, run  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="this system has no such signal, nor such pipes")


class Going(Data):
    """Has this machine about to go as the batch of step `at` is read."""

    def __init__(self, at=10):
        super().__init__()
        self.at = at

    def __getitem__(self, i):
        if self.read == (self.at - 1) * 8:
            os.kill(os.getpid(), signal.SIGUSR2)
        return super().__getitem__(i)


@pytest.fixture
def pipes(tmp_path, monkeypatch):
    """(into, count=4) -> `count` pipes named to the run, and what comes out of each kept in the folder `into`, as the
    machine a run goes on on finds them: a function that waits for their end and says how many bytes came of each. Who
    reads the one of the number `leaves` leaves at its first byte."""
    def named(into, count=4, leaves=None):
        folder = tmp_path / "pipes"
        folder.mkdir()
        into.mkdir()
        monkeypatch.setenv(train.PIPES, str(folder))

        def drained(n):
            with open(folder / str(n), "rb") as pipe, open(into / train.PART.format(n), "wb") as file:
                file.write(pipe.read(1))
                if n != leaves:
                    shutil.copyfileobj(pipe, file)

        threads = []
        for n in range(1, count + 1):
            os.mkfifo(folder / str(n))
            threads.append(threading.Thread(target=drained, args=(n,), daemon=True))
            threads[-1].start()

        def came():
            for thread in threads:
                thread.join(20)
            return [(into / train.PART.format(n)).stat().st_size for n in range(1, count + 1)]

        return came

    return named


@pytest.mark.parametrize("lora", [None, {"rank": 2, "alpha": 4.0, "on": None}], ids=["every weight", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_a_run_whose_machine_goes_hands_its_checkpoint_on_and_ends_as_an_unbroken_one(tmp_path, pipes, lora, dtype):
    whole, _ = run(Policy(dtype), tmp_path / "whole", lora=lora)
    out, kept = tmp_path / "out", tmp_path / "kept"
    came = pipes(kept)
    with pytest.raises(train.Stopped, match="stopped at step 10 of 24, its checkpoint handed on") as said:
        run(Policy(dtype), out, Going(), lora=lora)
    assert str(out) in str(said.value)      # by which its machine keeps the line from who pays: it goes on elsewhere
    assert all(came()) and (out / train.HANDED).read_text() == "10"
    # nothing of it on this machine, nor what it had learned: it is not over
    assert {f.name for f in out.iterdir()} == {train.HANDED, train.LOG}
    shutil.copy(out / train.LOG, kept)
    again, said = run(Policy(dtype), kept, lora=lora)
    assert "going on from step 10 of 24" in said and ends_as(whole, again)
    assert {f.name for f in kept.iterdir()} == {trained.FILE, train.LOG}            # and no part left behind it


class Wide(Plain):
    """Its weights in several tensors of 8 MB, whose moments its optimizer holds: 24 MB for each."""

    def __init__(self, layers=6):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 1024), *(torch.nn.Linear(1024, 2048) if n % 2 == 0 else
                                         torch.nn.Linear(2048, 1024) for n in range(layers)), torch.nn.Linear(1024, 4))


def test_its_parts_are_of_one_size_and_no_copy_of_its_weights_is_made(tmp_path, pipes, monkeypatch):
    """As many go at once as there are pipes, and it is over with the largest. Its machine may not have the memory for a
    second of what fills its GPU."""
    beside, hands_on = [], train._Checkpoint.hand_on
    monkeypatch.setattr(train._Checkpoint, "hand_on", lambda self, *a: beside.append(
        most_beside(lambda: (hands_on(self, *a), torch.empty(10)))))
    came = pipes(tmp_path / "kept")
    with pytest.raises(train.Stopped):
        run(Wide(), tmp_path / "out", Going(at=2), steps=4)
    sizes = came()
    assert sum(sizes) > 140e6 and max(sizes) < 1.25 * sum(sizes) / len(sizes), sizes
    assert beside[0] < 1e6, (beside, sizes)


def test_a_checkpoint_on_its_way_to_the_disk_is_not_waited_for(tmp_path, pipes, monkeypatch):
    """The disk may take longer than the machine has."""
    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    held, saves = threading.Event(), torch.save

    def slow(value, file):
        if getattr(file, "name", "").endswith(".part"):
            held.wait(20)
        saves(value, file)

    monkeypatch.setattr(torch, "save", slow)
    came, began = pipes(tmp_path / "kept"), time.monotonic()
    with pytest.raises(train.Stopped, match="handed on"):
        run(Policy(), tmp_path / "out", Going())
    assert all(came()) and time.monotonic() - began < 15
    held.set()


def test_a_weight_that_is_a_slice_of_something_larger_goes_alone(tmp_path, pipes):
    """As one read out of a file of many is."""
    class Slices(Plain):
        def __init__(self):
            super().__init__()
            large = torch.zeros(20_000_000)
            for layer in (self.model[0], self.model[2]):
                was = layer.weight.detach()
                layer.weight = torch.nn.Parameter(large[:was.numel()].view_as(was).copy_(was))

    came = pipes(tmp_path / "kept")
    with pytest.raises(train.Stopped):
        run(Slices(), tmp_path / "out", Going())
    assert sum(came()) < 1e6


@pytest.mark.parametrize("wrong", ["cut short", "of another", "not there"])
def test_a_checkpoint_one_part_of_which_is_wrong_is_not_gone_on_from(tmp_path, pipes, wrong):
    came = pipes(tmp_path / "kept")
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path / "out", Going())
    came()
    part = tmp_path / "kept" / train.PART.format(3)
    if wrong == "cut short":
        part.write_bytes(part.read_bytes()[:200])
    elif wrong == "of another":
        torch.save({"one_of": "another", "here": []}, part)
    else:
        part.unlink()
    with pytest.raises(InvalidRequest, match=r"checkpoint-3\.pt .*: name another folder with --out, or remove"):
        run(Policy(), tmp_path / "kept")


def test_one_that_is_not_taken_whole_is_not_said_to_be_and_the_run_stops_all_the_same(tmp_path, pipes):
    """Its machine's network may go before it does: no fault of the run's, which goes on elsewhere from one before."""
    out = tmp_path / "out"
    came = pipes(tmp_path / "kept", leaves=3)
    with pytest.raises(train.Stopped, match=f"stopped at step 2, its checkpoint in {out} not taken whole"):
        run(Wide(), out, Going(at=2), steps=4)
    came()
    assert not (out / train.HANDED).exists()


def test_weights_that_are_no_numbers_are_not_handed_on(tmp_path, pipes):
    pipes(tmp_path / "kept")
    with pytest.raises(InvalidRequest, match="model.0.weight holds nan by step 10: lower the learning rate"):
        run(Breaks(at=10), tmp_path / "out", Going())
    assert not (tmp_path / "out" / train.HANDED).exists()


def test_a_run_of_your_own_is_left_its_signal(tmp_path, monkeypatch):
    """Only a machine that names pipes asks for it."""
    monkeypatch.delenv(train.PIPES, raising=False)
    seen = []
    before = signal.signal(signal.SIGUSR2, lambda *_: seen.append(1))
    try:
        run(Policy(), tmp_path, Going())
    finally:
        signal.signal(signal.SIGUSR2, before)
    assert seen == [1]


def test_a_stopped_run_is_gone_on_with_from_the_file_it_wrote_whatever_parts_are_beside_it(tmp_path, pipes):
    """A run gone on with from parts writes one file again, and they are let go of then."""
    whole, _ = run(Policy(), tmp_path / "whole")
    came, kept = pipes(tmp_path / "kept"), tmp_path / "kept"
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path / "out", Going())
    came()
    with pytest.raises(train.Stopped, match="stopped at step 15 of 24"):
        run(Policy(), kept, Data(stop_at=4 * 8 + 1))
    assert (kept / train.CHECKPOINT).is_file() and not list(kept.glob("checkpoint-*.pt"))
    again, said = run(Policy(), kept)
    assert "going on from step 15 of 24" in said and ends_as(whole, again)


@pytest.mark.parametrize("asked_for", [False, True], ids=["at home", "where its machine asks for them"])
def test_how_often_one_is_written_goes_by_how_long_the_run_stands_still_for_it(tmp_path, monkeypatch, asked_for):
    """Not by how long its disk takes over it while the run goes on: one of 40 GB takes fourteen seconds of the run's
    time and a hundred of the disk's. Where its machine names pipes the run goes on from what that asked for, and not
    from what it writes of its own accord: that takes no more of its time than it did."""
    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    monkeypatch.delenv(train.PIPES, raising=False)
    if asked_for:
        monkeypatch.setenv(train.PIPES, str(tmp_path / "pipes"))
    took, saves = [], torch.save
    monkeypatch.setattr(train, "interval", lambda seconds: took.append(seconds) or 1e9)
    monkeypatch.setattr(torch, "save", lambda value, file: time.sleep(0.5) or saves(value, file))
    run(Policy(), tmp_path / "out")
    assert len(took) == 1 and (took[0] > 0.5 if asked_for else took[0] < 0.25)


def test_what_is_beside_a_step_of_its_own_and_its_random_numbers_go_with_it(tmp_path, pipes):
    """All that a checkpoint holds, in whatever part."""
    state = np.random.get_state()[1].copy()
    came = pipes(tmp_path / "kept", count=2)
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path / "out", Going())
    assert len(came()) == 2
    held = train._checkpoint(tmp_path / "kept")
    assert set(held) >= {"step", "recipe", "of", "over", "tensors", "optimizers", "schedulers", "random"}
    assert not {"elsewhere", "here", "one_of", "parts"} & set(held)
    assert held["step"] == 10 and len(held["random"]["numpy"][0]) == len(state)


# ── a run its own code ends ───────────────────────────────────────────────────────────────────────────────────────────
class Raises(Policy):
    """A loss that raises at its call `at`, as one does on an episode that is broken."""

    def __init__(self, at=None, raises=ValueError):
        super().__init__()
        self.at, self.raises, self.calls = at, raises, 0

    def loss(self, obs, actions):
        self.calls += 1
        if self.calls == self.at:
            raise self.raises("episode 7 has no gripper")
        return (self.answer(obs["state"]) - actions).square().mean()


@pytest.fixture
def platforms(monkeypatch):
    """A machine that keeps what a run that breaks leaves."""
    monkeypatch.setenv("SEQ_KEEPS_BROKEN", "1")


@pytest.mark.parametrize("raises, says", [
    (ValueError, "episode 7 has no gripper"), (torch.cuda.OutOfMemoryError, "a batch of 8 does not fit")])
def test_a_run_its_own_code_ends_leaves_what_it_had_learned_by_then(tmp_path, platforms, raises, says):
    """What to mend is for its owner, who trains on from there with code that is another by then: its weights alone."""
    with pytest.raises(Exception, match=says):
        run(Raises(at=11, raises=raises), tmp_path / "out")
    assert {f.name for f in (tmp_path / "out").iterdir()} == {trained.FILE, train.LOG}
    assert trained.about(tmp_path / "out")["step"] == 10
    with pytest.raises(train.Stopped):
        run(Raises(), tmp_path / "stopped", Data(stop_at=9 * 8 + 1))
    assert ends_as(tmp_path / "out" / trained.FILE, tmp_path / "stopped" / trained.FILE)
    # trained on from with a loss, a batch and as many steps of its owner's choosing
    path, _ = run(Policy(), tmp_path / "next", begin=tmp_path / "out", steps=5, batch_size=4)
    assert trained.about(path.parent)["steps"] == 5


@pytest.mark.parametrize("breaks_at", [2, 4, 11])
def test_its_log_goes_as_far_as_what_it_leaves(tmp_path, platforms, monkeypatch, breaks_at):
    """A machine says how far one came by the last line of its log, which is due now and then alone."""
    monkeypatch.setattr(train, "_LOG_POINTS", 5)                                        # a line every four steps
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=breaks_at), tmp_path)
    lines = [json.loads(line) for line in (tmp_path / train.LOG).read_text().splitlines()]
    assert lines[-1]["step"] == trained.about(tmp_path)["step"] == breaks_at - 1
    assert lines[-1]["of"] == STEPS and lines[-1]["loss"] > 0
    assert len({line["step"] for line in lines}) == len(lines)


def test_one_gone_on_with_that_breaks_at_once_leaves_what_it_went_on_from(tmp_path, platforms):
    with pytest.raises(train.Stopped):
        run(Raises(), tmp_path, Data(stop_at=9 * 8 + 1))
    had = {name: tensor.clone() for name, tensor in load_file(tmp_path / trained.FILE).items()}
    (tmp_path / trained.FILE).unlink()                                                  # a checkpoint alone is kept
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=1), tmp_path)
    assert trained.about(tmp_path)["step"] == 10
    assert all(torch.equal(tensor, had[name]) for name, tensor in load_file(tmp_path / trained.FILE).items())


def test_one_trained_again_sooner_than_kept_leaves_what_it_went_on_from_alone(tmp_path, platforms, monkeypatch):
    """Gigabytes take a minute to be written, sent and kept, on its owner's bill, and a few steps some seconds."""
    monkeypatch.setattr(train, "KEPT_A_SECOND", 1)                                      # ten minutes for one this small
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=11), tmp_path / "new")
    assert {f.name for f in (tmp_path / "new").iterdir()} == {train.LOG}
    with pytest.raises(train.Stopped):
        run(Raises(), tmp_path / "again", Data(stop_at=9 * 8 + 1))
    (tmp_path / "again" / trained.FILE).unlink()
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=3), tmp_path / "again")
    assert trained.about(tmp_path / "again")["step"] == 12


@pytest.mark.parametrize("breaks_at", [2, None], ids=["its code ended it", "its last step taken"])
def test_what_it_learned_is_written_once_its_checkpoint_is(tmp_path, platforms, monkeypatch, breaks_at):
    """That is held in memory until it is on the disk, three times as much: not every machine has room for both."""
    save, leave, wrote, beside = torch.save, trained.save, [], []

    def slowly(*how):
        time.sleep(0.5)
        wrote.append(save(*how))

    def leaves(*how):
        beside.append((len(wrote), "checkpoint" in {thread.name for thread in threading.enumerate()}))
        return leave(*how)

    monkeypatch.setattr(train, "SOONEST_S", 0.0)
    monkeypatch.setattr(torch, "save", slowly)
    monkeypatch.setattr(trained, "save", leaves)
    with contextlib.suppress(ValueError):
        run(Raises(at=breaks_at), tmp_path, steps=3)
    assert beside == [(1, False)]


def test_one_that_breaks_before_its_first_step_leaves_nothing(tmp_path, platforms):
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=1), tmp_path)
    assert not trained.holds(tmp_path) and not list(tmp_path.glob("checkpoint*"))


def test_one_whose_weights_are_no_numbers_by_then_leaves_none(tmp_path, platforms):
    with pytest.raises(InvalidRequest, match="holds nan by step"):
        run(Breaks(at=24), tmp_path)
    assert not trained.holds(tmp_path)


def test_what_broke_it_is_said_though_what_it_had_learned_cannot_be_written(tmp_path, platforms, monkeypatch):
    monkeypatch.setattr(trained, "save", lambda *_: (_ for _ in ()).throw(OSError("the disk is full")))
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=11), tmp_path)


@pytest.mark.parametrize("pipes", [False, True], ids=["your own", "one that names pipes alone"])
def test_on_a_machine_that_keeps_none_of_that_it_goes_on_from_its_last_checkpoint(tmp_path, monkeypatch, pipes):
    """One that named pipes before it kept what broke takes this file for a run that took its every step."""
    monkeypatch.delenv("SEQ_KEEPS_BROKEN", raising=False)
    monkeypatch.delenv(train.PIPES, raising=False)
    if pipes:
        (tmp_path / "pipes").mkdir()
        monkeypatch.setenv(train.PIPES, str(tmp_path / "pipes"))
    with pytest.raises(ValueError, match="no gripper"):
        run(Raises(at=11), tmp_path / "out")
    assert {f.name for f in (tmp_path / "out").iterdir()} == {train.LOG}
