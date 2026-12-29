# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A trained policy's weights written whole (engine/merged.py) build the policy that was trained from those files alone,
with nothing laid over them; and where what was written builds another, that is told."""
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base.contract.policy import ImageSpec, PolicyConstructor, PolicyRegistration, PolicySpec  # noqa: E402
from sequence_ai.engine import merged, trained  # noqa: E402
from sequence_ai.engine.adapter import RegisteredAdapter  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine import test_robot_io_training as recorded  # noqa: E402
from tests.engine.test_train import Plain, Policy, run  # noqa: E402
from tests.engine.test_trained import ONES, STATE, Numbers, keeps, takes, turned  # noqa: E402


def writes(method):
    method.__seq_merged__ = {}
    return method


class Files(Numbers):
    """Numbers, built from the file its constructor is handed; from its own, as before any training, with none."""

    laid = 0                                    # how often it was handed what training changed

    def __init__(self, folder=None, training=False):
        super().__init__(training=training)
        self.normal = None
        if folder is not None:
            self.arrays = dict(np.load(f"{folder}/arrays.npz"))

    @takes
    def take(self, changed):
        self.laid += 1
        super().take(changed)

    @keeps
    def statistics(self, stats):
        self.normal = stats

    @writes
    def whole(self, folder):
        np.savez(f"{folder}/arrays.npz", **self.arrays)


def served(tmp_path, lora=None, make=Files):
    """`make`'s policy built to serve, with what a training of it in tmp_path/trained changed laid over it."""
    run(make(training=True), tmp_path / "trained", lora=lora)
    policy = make()
    trained.lay(tmp_path / "trained", policy)
    return policy


def built_again(make, out):
    """`make`'s policy as a worker builds it from what `merged.write` wrote in `out`, handed both folders by name."""
    spec = PolicySpec(name="numbers", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), weights="hf://org/numbers")
    adapter = RegisteredAdapter(make, SimpleNamespace(cls=make, registration=PolicyRegistration(
        spec=spec, handler_ref=f"{__name__}:{make.__name__}", bindings={SeqFlags.INFER: "answer"},
        constructor=PolicyConstructor(args=["{weights}"]))))
    adapter.load({"weights": str(out / merged.WEIGHTS), "trained": str(out / merged.TRAINED)})
    return adapter.built


@pytest.mark.parametrize("lora", [lora for lora, _ in ONES.values()], ids=ONES)
def test_the_files_written_build_the_policy_that_was_trained_and_nothing_is_laid_over_them(tmp_path, lora):
    policy, out = served(tmp_path, lora), tmp_path / "merged"
    assert merged.write(policy, tmp_path / "trained", out) is True
    again = built_again(Files, out)
    assert torch.equal(again.answer(STATE), policy.answer(STATE))
    assert not torch.allclose(again.answer(STATE), Files().answer(STATE), atol=1e-2)
    assert again.laid == 0 and policy.laid == 1
    assert again.normal["actions"]["mean"].tolist() == policy.normal["actions"]["mean"].tolist()
    assert merged.weights(again, tmp_path / "trained") == merged.weights(policy, tmp_path / "trained")
    assert len(merged.weights(again, tmp_path / "trained")) == 6            # those training left as they were too


class Robots(recorded.Policy):
    """One that reads its robot, and how fast it plays, in the recordings; its weights are a file of its own."""

    def __init__(self, weights_dir=None):
        super().__init__()
        if weights_dir is not None:
            self.model.load_state_dict(torch.load(f"{weights_dir}/model.pt"))

    @writes
    def whole(self, folder):
        torch.save(self.model.state_dict(), f"{folder}/model.pt")


def test_one_that_was_trained_for_the_robot_of_its_recordings_is_handed_that_robot_too(tmp_path):
    """One that is not reads the state of a robot it does not know, and plays at another rate."""
    import seq
    from seq.registry import registration

    recorded.recording(tmp_path / "recording")
    base = tmp_path / merged.WEIGHTS
    base.mkdir()
    Robots().whole(base)
    made = seq.policy(name="reads-its-robot", weights="hf://org/robots", init={"weights_dir": "{weights}"},
                      action_chunk_valid_len=1)(Robots)
    out = seq.train(made, dataset=tmp_path / "recording", hold_out=1, weights=str(base), out=tmp_path / "trained",
                    say=lambda _: None)

    def serves(folders):
        adapter = RegisteredAdapter(made, SimpleNamespace(cls=made, registration=registration(made)))
        adapter.load(folders)
        return adapter

    was = serves({"weights": str(base), "trained": str(out)})
    assert merged.write(was.built, out, tmp_path / "merged") is True
    now = serves({name: str(tmp_path / "merged" / name) for name in (merged.WEIGHTS, merged.TRAINED)})
    assert now.built.profile == was.built.profile == trained.about(out)["robot_io"]
    assert now.declared_plays == was.declared_plays and now.declared_plays["hz"] == 24
    asked = {"state": [3.0, 2.0], "prompt": "fold"}
    assert torch.equal(now.built.infer(asked)["actions"], was.built.infer(asked)["actions"])


NO_TORCH = """
import sys
from types import SimpleNamespace

import numpy as np

sys.modules["torch"] = None                 # `import torch` fails from here
from sequence_ai.base import SeqFlags
from sequence_ai.base.contract.policy import ImageSpec, PolicyConstructor, PolicyRegistration, PolicySpec
from sequence_ai.engine.adapter import RegisteredAdapter


class Files:
    def __init__(self, folder):
        self.arrays = dict(np.load(f"{folder}/arrays.npz"))

    def answer(self, state):
        return sorted(self.arrays), self.normal["actions"]["mean"].tolist()

    def statistics(self, stats):
        self.normal = stats

    def take(self, changed):
        for name, change in changed.items():
            name = name.removeprefix("model.").replace(".", "/")
            self.arrays[name] = change(self.arrays[name].T).T

    statistics.__seq_stats__ = take.__seq_trained__ = {}


adapter = RegisteredAdapter(Files, SimpleNamespace(cls=Files, registration=PolicyRegistration(
    spec=PolicySpec(name="numbers", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), weights="hf://org/numbers"),
    handler_ref="__main__:Files", bindings={SeqFlags.INFER: "answer"},
    constructor=PolicyConstructor(args=["{weights}"]))))
adapter.load({"weights": sys.argv[1], "trained": sys.argv[2]})
print(adapter.built.answer(None))
"""


def test_a_policy_that_needs_no_torch_starts_from_them_without_it(tmp_path):
    """Importing it alone takes a JAX policy seconds, at every start."""
    policy, out = served(tmp_path), tmp_path / "merged"
    merged.write(policy, tmp_path / "trained", out, draws=False)
    assert starts(NO_TORCH, out / merged.WEIGHTS, out / merged.TRAINED) == str(
        (sorted(policy.arrays), policy.normal["actions"]["mean"].tolist()))


def starts(program: str, *folders) -> str:
    """What a worker's process, which has imported no torch yet, prints of the policy it builds."""
    said = subprocess.run([sys.executable, "-c", program, *map(str, folders)], capture_output=True, text=True,
                          timeout=120)
    assert said.returncode == 0, said.stderr[-2000:]
    return said.stdout.strip()


def test_a_policy_that_draws_of_torch_as_it_is_built_draws_the_same_from_them(tmp_path):
    """Though it is the first to import it."""
    loads = 'f"{folder}/arrays.npz"))\n'
    draws = NO_TORCH.replace('sys.modules["torch"] = None ', "").replace("sorted(self.arrays)", "self.room").replace(
        loads, loads + "        import torch\n\n        self.room = torch.randn(4).tolist()\n")
    assert draws.count("self.room") == 2 and "= None " not in draws
    policy, out, own = served(tmp_path), tmp_path / "merged", tmp_path / "own"
    merged.write(policy, tmp_path / "trained", out)
    own.mkdir()
    np.savez(own / "arrays.npz", **Files().arrays)
    of_two = starts(draws, own, tmp_path / "trained")
    assert starts(draws, own, tmp_path / "trained") == of_two, "the one it was trained over"
    assert starts(draws, out / merged.WEIGHTS, out / merged.TRAINED) == of_two


def test_a_release_that_knows_nothing_of_it_builds_the_same_from_what_was_written(tmp_path):
    """One before this lays a file with no weight in it: the same policy, some seconds later."""
    policy, out = served(tmp_path), tmp_path / "merged"
    merged.write(policy, tmp_path / "trained", out)
    said = trained.about(out / merged.TRAINED)
    assert said.pop("merged") is True and trained.holds(out / merged.TRAINED)
    again = Files(out / merged.WEIGHTS)
    pairs = {n: t for n, t in trained.read(out / merged.TRAINED).items()}
    assert pairs == {} and not said["began"] and not said["over"]
    assert trained._handed(again.take, {}, pairs, {}, False, said["lora"]) == 0
    assert torch.equal(again.answer(STATE), policy.answer(STATE))


def test_reading_its_weights_leaves_the_policy_as_it_was(tmp_path):
    policy = served(tmp_path)
    before = policy.answer(STATE)
    merged.weights(policy, tmp_path / "trained")
    assert torch.equal(policy.answer(STATE), before)


class Forgets(Files):
    """Writes one layer as it was before the training."""

    @writes
    def whole(self, folder):
        np.savez(f"{folder}/arrays.npz", **{**self.arrays, "2/weight": Files().arrays["2/weight"]})


class Turns(Files):
    """Writes a square matrix the other way round: the same numbers, and the same sum of them."""

    @writes
    def whole(self, folder):
        np.savez(f"{folder}/arrays.npz", **{**self.arrays, "2/weight": self.arrays["2/weight"].T})


class Twice(Files):
    """Its constructor changes what it reads, which is changed again as it reads what it wrote: one of those that no
    training changed."""

    def __init__(self, folder=None, training=False):
        super().__init__(folder, training)
        if not training:
            self.arrays["0/bias"] = self.arrays["0/bias"] + 1


@pytest.mark.parametrize("make, lora, name", [
    (Forgets, None, "model.2.weight"), (Turns, None, "model.2.weight"),
    (Twice, {"rank": 2, "alpha": 4.0, "on": None, "whole": None}, "model.0.bias")])
def test_files_that_build_another_policy_are_told_by_the_weight(tmp_path, make, lora, name):
    policy = served(tmp_path, lora, make)
    merged.write(policy, tmp_path / "trained", tmp_path / "merged")
    again = built_again(make, tmp_path / "merged")
    was, now = (merged.weights(p, tmp_path / "trained") for p in (policy, again))
    assert [n for n in was if was[n] != now[n]] == [name]


def test_a_policy_that_does_not_say_how_its_weights_are_written_has_none_written(tmp_path):
    run(Numbers(training=True), tmp_path / "trained")
    policy = Numbers()
    trained.lay(tmp_path / "trained", policy)
    assert merged.write(policy, tmp_path / "trained", tmp_path / "merged") is False
    assert not (tmp_path / "merged").exists()


def test_a_method_that_writes_nothing_is_told_of_it(tmp_path):
    class Silent(Files):
        @writes
        def whole(self, folder):
            pass

    policy = served(tmp_path, None, Silent)
    with pytest.raises(InvalidRequest, match=r"Silent.whole\(\) wrote no file in the folder it was handed"):
        merged.write(policy, tmp_path / "trained", tmp_path / "merged")


def test_a_method_that_hands_not_every_weight_cannot_be_held_to_what_was_trained(tmp_path):
    """It takes what training changed alone: what it left as it was cannot be read of it."""
    class Few(Files):
        @takes
        def take(self, changed):
            for name, change in changed.items():
                if name != "model.0.bias":
                    at = name.removeprefix("model.").replace(".", "/")
                    self.arrays[at] = turned(change(turned(self.arrays[at])))

    lora = {"rank": 2, "alpha": 4.0, "on": None, "whole": None}
    policy = served(tmp_path, lora, Few)
    with pytest.raises(InvalidRequest, match=r"Few.take\(\) hands 5 of the 6 weights .* model.0.bias is not among"):
        merged.weights(policy, tmp_path / "trained")


def test_one_that_answers_with_a_torch_module_is_read_by_it(tmp_path):
    """Its statistics too, which are no weight of it."""
    class Kept(Plain):
        def __init__(self, folder=None):
            super().__init__()
            self.model.append(torch.nn.BatchNorm1d(4))
            if folder is not None:
                self.model.load_state_dict(torch.load(f"{folder}/model.pt"))

        @writes
        def whole(self, folder):
            torch.save(self.model.state_dict(), f"{folder}/model.pt")

    run(Kept(), tmp_path / "trained")
    policy, before = Kept(), merged.weights(Kept(), tmp_path / "trained")
    trained.lay(tmp_path / "trained", policy)
    merged.write(policy, tmp_path / "trained", tmp_path / "merged")
    again = built_again(Kept, tmp_path / "merged")
    was, now = (merged.weights(p, tmp_path / "trained") for p in (policy, again))
    assert was == now and {"model.3.running_mean", "model.0.weight"} <= {n for n in was if was[n] != before[n]}


def test_what_a_constructor_draws_is_not_taken_for_what_was_trained(tmp_path):
    """A layer it makes at random, which its files do not hold, is another at each worker's start."""
    class Drawn(Policy):
        def __init__(self, folder=None):
            head = torch.nn.Linear(4, 4)            # before the other, which seeds what it draws
            super().__init__()
            self.head = head
            if folder is not None:
                self.model.load_state_dict(torch.load(f"{folder}/model.pt"))

        @writes
        def whole(self, folder):
            torch.save(self.model.state_dict(), f"{folder}/model.pt")

    policy = Drawn()
    run(policy, tmp_path / "trained")
    merged.write(policy, tmp_path / "trained", tmp_path / "merged")
    torch.seed()                                    # as in another process
    again = built_again(Drawn, tmp_path / "merged")
    was, now = (merged.weights(p, tmp_path / "trained") for p in (policy, again))
    assert {n for n in was if was[n] != now[n]} == {"head.weight", "head.bias"}
