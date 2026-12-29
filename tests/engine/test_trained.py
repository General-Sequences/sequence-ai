# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What a run leaves in its folder is the policy it trained (engine/trained.py): every weight, statistic and buffer that
answers as it does, whatever the policy is made of, and told from a folder that is anybody else's."""
import copy
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")         # how the loss is handed its observations is the contract's

from sequence_ai.engine import lerobot, trained  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine._memory import most_beside  # noqa: E402
from tests.engine.test_train import Data, Plain, Policy, ends_as, run, stopped, tensors  # noqa: E402

LORA = {"rank": 2, "alpha": 4.0, "on": None, "whole": None}
STATE = torch.randn(32, 3, generator=torch.Generator().manual_seed(1))


def answers_as_trained(make, out, **changed):
    """A policy `make` builds, trained into `out` and laid over another it builds: whether that one answers as the
    trained does, and not as one untrained."""
    policy = make()
    run(policy, out, **changed)
    served = make()
    trained.lay(out, served)
    with torch.no_grad():
        learned, got, before = (p.answer(STATE).float() for p in (policy, served, make()))
    assert not torch.allclose(learned, before, atol=1e-2)
    return torch.allclose(got, learned, atol=1e-5)


# --- which layers a LoRA goes on -------------------------------------------------------------------------------------
class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))

    def forward(self, x):
        return self.model(x)


class Twice(Plain):
    """Keeps a name of its own for a part of the model it was handed, as a policy around a library's does."""

    def __init__(self):
        torch.manual_seed(0)
        self.policy = Inner()
        self.model = self.policy.model


class Normed(Plain):
    """One of its layers computes its weight of two others."""

    def __init__(self):
        super().__init__()
        self.model[2] = torch.nn.utils.parametrizations.weight_norm(self.model[2])


class ByKeyword(Plain):
    def answer(self, state):
        first, act, last = self.model
        return last(input=act(first(input=torch.as_tensor(state)))).reshape(-1, 2, 2)


@pytest.mark.parametrize("make, layers", [
    (Twice, {"policy.model.0", "policy.model.2"}), (Normed, {"model.0"}), (ByKeyword, {"model.0", "model.2"})])
def test_a_lora_goes_on_a_layer_once_and_where_it_can_be_laid(tmp_path, make, layers):
    assert answers_as_trained(make, tmp_path, lora=LORA)
    assert {n[:-len(".lora_A")] for n in tensors(tmp_path / trained.FILE) if n.endswith(".lora_A")} == layers


def test_a_policy_compiled_to_serve_alone_is_the_one_trained(tmp_path):
    """torch.compile wraps a module in one of its own, whose name is in none of the weights'."""
    run(Plain(), tmp_path, lora=LORA)
    policy, plain = Plain(), Plain()
    policy.model = torch.compile(policy.model, backend="eager")
    for one in (policy, plain):
        trained.lay(tmp_path, one)
    with torch.no_grad():
        assert torch.equal(policy.model._orig_mod(STATE), plain.model(STATE))


# --- the statistics a policy normalizes by ---------------------------------------------------------------------------
class Arms(Data):
    """A robot of two arms, which sends their joints as a list."""

    def __getitem__(self, i):
        example = super().__getitem__(i)
        return {**example, "observation": {"arms": [self.state[i], 2 * self.state[i]], "lift": self.state[i, 0]}}

    def columns(self):
        return {("arms", 0): self.state, ("arms", 1): 2 * self.state, ("lift",): self.state[:, 0],
                ("actions",): self.state[:, :2]}


def keeps(method):
    method.__seq_stats__ = {}
    return method


def test_statistics_come_back_under_the_keys_they_had(tmp_path):
    class Keeps(Plain):
        @keeps
        def keep(self, stats):
            self.stats = stats

        def loss(self, obs, actions):
            return (self.answer(obs["arms"][:, 0]) - actions).square().mean()

    policy, served = Keeps(), Keeps()
    run(policy, tmp_path, Arms(), steps=1)
    trained.lay(tmp_path, served)
    assert list(served.stats["arms"]) == [0, 1] and served.stats.keys() == {"arms", "lift", "actions"}
    for one, other in ((policy.stats, served.stats), (policy.stats, trained.stats_of(tmp_path))):
        for at in (("arms", 0), ("arms", 1), ("lift",), ("actions",)):
            a, b = one, other
            for key in at:
                a, b = a[key], b[key]
            assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)


def test_a_policy_that_moves_from_where_it_is_answers_as_the_docs_train_one(tmp_path):
    """The class of "Normalize by the data" that is handed how far each step goes, on demonstrations whose arm goes 4 a
    step, served from what its training wrote."""
    from tests.engine.test_lerobot import lerobot as demonstrations

    page = (Path(__file__).resolve().parents[2] / "docs/how-do-i-train-a-policy-on-my-own-data.md").read_text()
    code, = [c for c in re.findall(r"```python\n(.*?)```", page, re.S) if 'stats["relative_actions"]' in c]
    names: dict = {"DEVICE_user": "cpu"}
    exec(code, names)

    class Model_user(torch.nn.Module):
        """What the page's own model is: as many numbers a step as its state has, for each of 4 steps."""

        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.layer = torch.nn.Linear(2, 8)

        def forward(self, observations_user):
            return self.layer(observations_user["observation.state"] / 100).view(-1, 4, 2)

    class Moves(names["PushT_user"]):
        def __init__(self):
            self.model_user = Model_user()

        def optimizer(self, params):
            return torch.optim.Adam(params, lr=0.05)

    data = lerobot.Episodes(demonstrations(tmp_path / "demos", "v2.1", lengths=(60, 60)), hz=20, horizon=4)
    data.cameras, state = [], np.arange(120, dtype=np.float32)[:, None] * np.array([4, -4], np.float32)
    data.numbers["observation.state"], data.action = state, state + np.array([2, -2], np.float32)
    policy, served = Moves(), Moves()
    run(policy, tmp_path / "out", data, loss="loss_user", steps=400, batch_size=16)
    trained.lay(tmp_path / "out", served)
    assert served.low_user.tolist() == policy.low_user.tolist() == [2, -14]
    kept, of_data = trained.stats_of(tmp_path / "out"), lerobot.stats(data)
    for name, shape in (("relative_actions", (2,)), ("relative_actions_by_step", (4, 2))):
        for k, value in of_data[name]["observation.state"].items():
            its = kept[name]["observation.state"][k]
            assert its.shape == shape and np.array_equal(its, value), (name, k)
    state, answer = torch.as_tensor(state[20:40]), Moves.infer_user.raw_fn
    with torch.no_grad():
        got = answer(served, {"observation.state": state})
        assert torch.equal(got, answer(policy, {"observation.state": state}))
    wanted = state[:, None] + torch.tensor([[2.0, -2.0]]) + torch.arange(4)[:, None] * torch.tensor([[4.0, -4.0]])
    assert (got - wanted).abs().max() < 1.0


def test_a_policy_with_no_use_for_the_statistics_waits_for_none(tmp_path, monkeypatch):
    monkeypatch.setattr(lerobot, "stats", lambda *_: pytest.fail("worked out for a policy that takes none"))
    run(Plain(), tmp_path, steps=1)
    assert trained.stats_of(tmp_path) is None


@pytest.mark.parametrize("lora", [None, LORA], ids=["every weight", "lora"])
def test_a_module_made_of_the_statistics_is_there_before_the_weights_are(tmp_path, lora):
    """As a normalizer is that keeps them as weights with no gradient."""
    class Makes(Plain):
        @keeps
        def keep(self, stats):
            self.norm = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.as_tensor(stats["state"][k]), False)
                                                for k in ("mean", "std")})

        def answer(self, state):
            return super().answer((torch.as_tensor(state) - self.norm["mean"]) / self.norm["std"])

    run(Makes(), tmp_path, lora=lora)
    trained.lay(tmp_path, Makes())


# --- what else of the policy a run changes, or its constructor makes -------------------------------------------------
class Running(torch.nn.Module):
    """Takes away the mean of what it has seen."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("seen", torch.zeros(3), persistent=False)

    def forward(self, x):
        if self.training:
            self.mean = 0.9 * self.mean + 0.1 * (x.detach().mean(0) + 1)        # another tensor under the same name
            self.seen += 1
        return x - self.mean


class Seeing(Plain):
    def __init__(self):
        super().__init__()
        self.model.insert(0, Running())
        self.model.eval()

    def answer(self, state):
        return self.model(torch.as_tensor(state)).reshape(-1, 2, 2)


class Instances(Seeing):
    def __init__(self):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Unflatten(1, (3, 1)), torch.nn.Conv1d(3, 8, 1), torch.nn.Upsample(4),
                                         torch.nn.InstanceNorm1d(8, affine=True, track_running_stats=True),
                                         torch.nn.Flatten(), torch.nn.Linear(32, 4)).eval()


class Late(Seeing):
    """Makes its mean of the first it sees."""

    def __init__(self):
        super().__init__()
        self.model[0] = First()
        self.model.eval()


class First(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", None)

    def forward(self, x):
        if self.training and self.mean is None:
            self.mean = x.detach().mean(0) + 1
        return x if self.mean is None else x - self.mean


class Waves(Plain):
    """Reads its state through waves its constructor draws, and the state_dict has."""

    def __init__(self):
        super().__init__()
        self.model.insert(0, torch.nn.Linear(16, 3))
        self.waves = torch.nn.Module()
        torch.seed()
        self.waves.register_buffer("freqs", torch.randn(3, 8))

    def answer(self, state):
        x = torch.as_tensor(state) @ self.waves.freqs
        return self.model(torch.cat([x.sin(), x.cos()], dim=-1)).reshape(-1, 2, 2)


class Averaged(Plain):
    """Answers by an average of its weights over the steps, which takes no gradient, as diffusion policies do."""

    def __init__(self):
        super().__init__()
        self.average = copy.deepcopy(self.model).requires_grad_(False)

    def answer(self, state):
        return self.average(torch.as_tensor(state)).reshape(-1, 2, 2)

    def loss(self, obs, actions):
        return (self.model(torch.as_tensor(obs["state"])).reshape(-1, 2, 2) - actions).square().mean()

    def optimizer(self, params):
        made = super().optimizer(params)
        made.register_step_post_hook(self.follow)
        return made

    @torch.no_grad()
    def follow(self, *_):
        for slow, weight in zip(self.average.parameters(), self.model.parameters()):
            slow.lerp_(weight, 0.05)


class Turning(Plain):
    """Turns by numbers of two parts, as rotary position embeddings do, which it keeps in its state."""

    def __init__(self):
        super().__init__()
        self.model.insert(0, torch.nn.Linear(6, 3))
        self.turns = torch.nn.Module()
        torch.seed()
        for name, dtype in (("some", torch.complex64), ("more", torch.complex128)):
            self.turns.register_buffer(name, torch.view_as_complex(torch.randn(3, 2)).to(dtype))

    def answer(self, state):
        turned = torch.as_tensor(state) * self.turns.some * self.turns.more
        return self.model(torch.view_as_real(turned).float().flatten(1)).reshape(-1, 2, 2)


def test_a_complex_number_is_read_from_where_torch_may_read_one(tmp_path):
    """torch reads a complex128 at a multiple of 16 bytes and ends the process at any other, and a file has its numbers
    at multiples of 8: at one or the other, by how long what is said in its head is."""
    file, _ = run(Turning(), tmp_path / "d")
    whole = file.read_bytes()
    size = int.from_bytes(whole[:8], "little")
    for more in (0, 8):
        file.write_bytes((size + more).to_bytes(8, "little") + whole[8:8 + size] + b" " * more + whole[8 + size:])
        turns = [t for t in trained.read(tmp_path / "d").values() if t.dtype == torch.complex128]
        assert turns and all(t.data_ptr() % 16 == 0 for t in turns), more


@pytest.mark.parametrize("make", [Seeing, Instances, Late, Waves, Turning, Averaged])
@pytest.mark.parametrize("lora", [None, LORA], ids=["every weight", "lora"])
def test_what_answers_beside_the_weights_is_trained_kept_and_served(tmp_path, make, lora):
    assert answers_as_trained(make, tmp_path / "whole", lora=lora)
    if make not in (Waves, Turning):                                    # another is drawn by each constructor
        stopped(make(), tmp_path / "taken", lora=lora)
        assert ends_as(tmp_path / "whole" / trained.FILE, run(make(), tmp_path / "taken", lora=lora)[0])


def test_a_buffer_that_is_no_part_of_the_policys_state_is_left_out(tmp_path):
    path, _ = run(Seeing(), tmp_path)
    assert {n for n in tensors(path) if n.startswith("model.0.")} == {"model.0.mean"}


@pytest.mark.parametrize("lora", [None, LORA, {**LORA, "whole": r"\.1\."}], ids=["every weight", "lora", "it whole"])
@pytest.mark.parametrize("frozen", [False, True], ids=["trained", "frozen"])
def test_the_statistics_of_a_normalization_go_with_its_weights(tmp_path, lora, frozen):
    """Of a policy in bfloat16: its layer computes in one precision, that of its weights as they are trained."""
    class Batches(Policy):
        def __init__(self):
            super().__init__(torch.bfloat16)
            self.model[1].requires_grad_(not frozen)

    policy, served = Batches(), Batches()
    run(policy, tmp_path, lora=lora)
    trained.lay(tmp_path, served)
    for key in ("running_mean", "running_var"):
        kept = getattr(served.model[1], key)
        assert kept.dtype is torch.bfloat16 and torch.equal(kept, getattr(policy.model[1], key).to(torch.bfloat16))
        assert not torch.equal(kept, getattr(Batches().model[1], key))


class Worded(Plain):
    """Has a weight far larger than those trained, as a language model's embedding is."""

    def __init__(self):
        super().__init__()
        self.words = torch.nn.Embedding(4000, 64, dtype=torch.bfloat16)


def test_a_large_weight_that_is_not_trained_takes_no_room_as_a_run_begins_and_as_it_saves(tmp_path, monkeypatch):
    """A GPU the policy almost fills runs out of memory there, and the last save comes after every step."""
    monkeypatch.setattr(trained, "PIECE", 1000, raising=False)
    policy, weights = Worded(), []
    whole = policy.words.weight.nbytes
    assert most_beside(lambda: weights.append(trained.trainable(policy, lora=LORA))) < whole / 4
    assert most_beside(lambda: trained.save(policy, *weights, tmp_path)) < whole / 4


def test_a_number_that_moved_is_told_wherever_it_is_in_a_large_weight(monkeypatch):
    monkeypatch.setattr(trained, "PIECE", 1000, raising=False)
    policy = Worded()
    weights, numbers = trained.trainable(policy, lora=LORA), policy.words.weight.detach().reshape(-1)
    for at in (0, 999, 1000, len(numbers) - 1):
        was = numbers[at].clone()
        numbers[at] = was + 1
        assert "words.weight" in trained.changed(policy, weights), at
        numbers[at] = was
    assert "words.weight" not in trained.changed(policy, weights)


def test_a_strided_weight_is_summed_without_making_a_full_contiguous_copy(monkeypatch):
    """Bound the workspace of a sliced weight while retaining its original integer sum."""
    monkeypatch.setattr(trained, "PIECE", 1000, raising=False)
    weight = torch.randn(512, 256, dtype=torch.bfloat16)[:, ::2].T
    want = int(weight.contiguous().reshape(-1).view(torch.int16).sum())
    answers = []
    assert most_beside(lambda: answers.append(trained._bits({"weight": weight}))) < weight.nbytes / 4
    assert answers == [{"weight": want}]


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float16, torch.float32, torch.float64,
                                   torch.complex64, torch.complex128], ids=str)
def test_a_weights_bits_add_up_to_what_they_did_in_pieces_too(monkeypatch, dtype):
    monkeypatch.setattr(trained, "PIECE", 1000, raising=False)
    size = torch.empty(0, dtype=dtype).element_size()
    for shape in ((), (0, 4), (1,), (999,), (1000,), (1001,), (70, 90)):
        raw = torch.randint(-128, 128, (math.prod(shape) * size,), dtype=torch.int8)
        # Construct an empty tensor directly. Some torch builds give a zero-length random buffer a zero stride.
        weight = raw.view(dtype).reshape(shape) if raw.numel() else torch.empty(shape, dtype=dtype)
        turned = weight.T.contiguous().T if len(shape) == 2 else weight            # its axes the other way in memory
        want = int(raw.numpy().view(f"<i{min(8, size)}").sum(dtype=np.int64))
        assert trained._bits({"a": weight, "b": turned}) == {"a": want, "b": want}, shape


# --- the weights a run is of -----------------------------------------------------------------------------------------
HALVES = [torch.float32, torch.bfloat16, torch.float16]


class Wide(Plain):
    """Weights as a checkpoint has them, on no precision's grid, and small ones among them."""

    def __init__(self, dtype=torch.float32, moved=0.0):
        super().__init__()
        rng = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for weight in self.model.parameters():
                weight.copy_(0.02 * torch.randn(weight.shape, generator=rng) ** 3)
                weight.add_(moved * torch.randn(weight.shape, generator=rng))
        self.model.to(dtype)


@pytest.mark.parametrize("dtype", HALVES, ids=["float32", "bfloat16", "float16"])
def test_one_checkpoint_is_one_in_any_precision_and_another_is_not(tmp_path, dtype):
    run(Wide(torch.bfloat16 if dtype is torch.float16 else dtype), tmp_path, steps=1, lora=LORA)
    for served in HALVES:
        trained.lay(tmp_path, Wide(served))
        with pytest.raises(InvalidRequest, match="trained from other weights than these"):
            trained.lay(tmp_path, Wide(served, moved=1e-5))


def test_a_stopped_run_goes_on_from_the_weights_it_was_begun_from_alone(tmp_path):
    whole, _ = run(Wide(), tmp_path / "whole", lora=LORA)
    stopped(Wide(), tmp_path / "taken", lora=LORA)
    with pytest.raises(InvalidRequest, match="taken was begun from other weights than these .* model.0.weight among"):
        run(Wide(moved=1e-3), tmp_path / "taken", lora=LORA)
    assert ends_as(whole, run(Wide(), tmp_path / "taken", lora=LORA)[0])


# --- a policy that answers with no torch module ----------------------------------------------------------------------
def takes(method):
    method.__seq_trained__ = {}
    return method


def turned(array):
    return array.T if array.ndim == 2 else array


class Three(Plain):
    """A matrix as wide as it is high among its layers, which turned the wrong way round is of the right shape."""

    def __init__(self, dtype=torch.float32, moved=0.0):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16),
                                         torch.nn.ReLU(), torch.nn.Linear(16, 4)).to(dtype)
        with torch.no_grad():
            for weight in self.model.parameters():
                weight.add_(moved)


class Numbers(Three):
    """Trained as a torch module, and answers without one: with numpy arrays under names of its own, each matrix the
    other way round, as a model in another framework keeps them."""

    def __init__(self, dtype=torch.float32, moved=0.0, training=False):
        super().__init__(dtype, moved)
        if not training:
            self.arrays = {name.replace(".", "/"): self.kept(turned(weight.detach())) for name, weight in
                           self.model.named_parameters()}
            del self.model

    def kept(self, tensor):
        return tensor.numpy().copy()

    def answer(self, state):
        if hasattr(self, "model"):
            return super().answer(state)
        x = np.asarray(state, np.float32)
        for at in (0, 2, 4):
            x = (np.maximum(x, 0) if at else x) @ self.arrays[f"{at}/weight"] + self.arrays[f"{at}/bias"]
        return torch.as_tensor(x).reshape(-1, 2, 2)

    @takes
    def take(self, changed):
        for name, change in changed.items():
            at = name.removeprefix("model.").replace(".", "/")
            self.arrays[at] = turned(change(turned(self.arrays[at])))


ONES = {"every weight": (None, 6), "lora": (LORA, 3), "a lora and a layer whole": ({**LORA, "whole": r"\.4\."}, 4)}


def learned(out, lora=None, make=Numbers, **how):
    """What `make`'s policy answers, trained into `out`."""
    policy = make(training=True, **how)
    run(policy, out, lora=lora)
    with torch.no_grad():
        return policy.answer(STATE)


@pytest.mark.parametrize("lora, count", ONES.values(), ids=ONES)
def test_a_policy_without_a_torch_module_answers_as_the_one_that_was_trained(tmp_path, lora, count):
    wanted, served = learned(tmp_path, lora), Numbers()
    before = served.answer(STATE)
    assert trained.lay(tmp_path, served) == count
    assert torch.allclose(served.answer(STATE), wanted, atol=1e-5) and not torch.allclose(before, wanted, atol=1e-2)


def test_an_external_engine_starts_once_with_the_weights_that_were_trained(tmp_path):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from sequence_ai.base import SeqFlags
    from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec
    from sequence_ai.engine.adapter import RegisteredAdapter

    wanted = learned(tmp_path / "delta", LORA)
    combined = tmp_path / "combined"
    combined.mkdir()
    save_file({}, combined / trained.FILE, metadata={"sequence_ai": json.dumps({"merged": True})})
    starts = []
    moved = 0.0

    class Outside(Numbers):
        def __init__(self, *, training=False, pending_trained_weights=False):
            super().__init__(training=training, moved=moved)
            if not training and not pending_trained_weights:
                self.start()

        def start(self):
            starts.append(self.answer(STATE))

        @takes
        def take(self, changed):
            super().take(changed)
            self.start()

    spec = PolicySpec(name="outside", gpu="cpu", image=ImageSpec(base="python:3.12-slim"))
    reg = PolicyRegistration(spec=spec, handler_ref=f"{__name__}:Outside", bindings={SeqFlags.INFER: "answer"})

    def adapter():
        return RegisteredAdapter(Outside, SimpleNamespace(registration=reg, cls=Outside))

    before = Numbers().answer(STATE)
    adapter().load(None)
    adapter().load(None, trained=combined)
    adapter().load(None, training=True)
    assert len(starts) == 2 and all(torch.equal(loaded, before) for loaded in starts)

    served = adapter()
    moved = 0.01
    with pytest.raises(InvalidRequest, match="is not what it was before the training"):
        served.load(None, trained=tmp_path / "delta")
    assert len(starts) == 2 and served.built is None

    moved = 0.0
    served.load(None, trained=tmp_path / "delta")
    served.load(None, trained=tmp_path / "delta")
    assert len(starts) == 3 and torch.allclose(starts[-1], wanted, atol=1e-5)


def test_one_built_to_be_trained_has_them_laid_over_its_module(tmp_path):
    """As one that trains on from an earlier run is: what it answers with is there."""
    wanted, again = learned(tmp_path), Numbers(training=True)
    trained.lay(tmp_path, again)
    assert torch.allclose(again.answer(STATE), wanted, atol=1e-5)


@pytest.mark.parametrize("kind", ["bfloat16", "float16", "a torch tensor", "read only"])
def test_a_weight_comes_back_as_it_was_handed(tmp_path, kind):
    """In its own precision and its own kind, and the array handed in is left as it was."""
    ml_dtypes = pytest.importorskip("ml_dtypes") if kind == "bfloat16" else None
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(kind, torch.float32)

    class Kept(Numbers):
        def kept(self, tensor):
            if kind == "bfloat16":
                return tensor.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16).copy()
            held = tensor.clone() if kind == "a torch tensor" else tensor.numpy().copy()
            if kind == "read only":
                held.flags.writeable = False
            return held

        def __init__(self, **how):
            super().__init__(dtype, **how)

    learned(tmp_path, LORA, Kept)
    laid, served = Three(dtype), Kept()
    before = dict(served.arrays)
    held = {name: copy.deepcopy(array) for name, array in before.items()}
    trained.lay(tmp_path, laid)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # torch warns of an array it may not write in
        trained.lay(tmp_path, served)
    for name, weight in laid.model.named_parameters():
        now, was = served.arrays[name.replace(".", "/")], before[name.replace(".", "/")]
        assert type(now) is type(was) and now.dtype == was.dtype and now.shape == was.shape
        as_torch = torch.as_tensor(np.asarray(now, np.float32))
        # one LoRA added to two layouts of one weight: a matrix product may end in another last bit on x86
        assert torch.allclose(as_torch, turned(weight.detach()).float(), atol=1e-6), name
        assert np.array_equal(np.asarray(was), np.asarray(held[name.replace(".", "/")]))


def test_a_weight_is_the_policys_own_and_not_the_files(tmp_path, monkeypatch):
    """Its folder may be written over, or go, while the policy serves."""
    learned(tmp_path)
    served, held, read = Numbers(), {}, trained.read
    monkeypatch.setattr(trained, "read", lambda folder: held.update(read(folder)) or held)
    trained.lay(tmp_path, served)
    assert len(held) == 6 and not [name for name, tensor in held.items() if np.shares_memory(
        tensor.numpy(), served.arrays[name.removeprefix("model.").replace(".", "/")])]


@pytest.mark.parametrize("lora", [None, LORA], ids=["every weight", "lora"])
def test_a_weight_handed_as_the_trained_module_does_not_have_it_is_refused(tmp_path, lora):
    learned(tmp_path, lora)

    class Turned(Numbers):
        @takes
        def take(self, changed):
            for name in ("model.2.weight", "model.0.weight"):
                with pytest.raises(InvalidRequest) as said:
                    changed[name](self.arrays[name.removeprefix("model.").replace(".", "/")])
                self.said.append(str(said.value))
            super().take(changed)

        said = []

    trained.lay(tmp_path, Turned())
    square, wide = Turned.said
    assert square.startswith("model.2.weight, as Turned.take() hands it, is not what it was before the training: ")
    assert wide.startswith("model.0.weight is (16, 3) in the module that was trained, and Turned.take() hands it as (3")


class Heads(Plain):
    """Widths that are multiples of 32, as a model's are: a layer whose columns are 8 heads of 16, and a picture's
    patches, as high as they are wide."""

    def __init__(self):
        torch.manual_seed(0)
        self.model = torch.nn.ModuleDict({"patch": torch.nn.Conv2d(3, 64, 4, 4), "act": torch.nn.Linear(128, 64)})

    def loss(self, obs, actions):
        picture = torch.as_tensor(obs["state"]).mean().expand(1, 3, 4, 8)
        return self.model["act"](self.model["patch"](picture).reshape(1, 128)).square().mean()


@pytest.mark.parametrize("lora, name, wrong", [
    (None, "act", lambda kept: kept.reshape(64, 16, 8).swapaxes(1, 2).reshape(64, 128)),
    (LORA, "act", lambda kept: kept.reshape(64, 16, 8).swapaxes(1, 2).reshape(64, 128)),
    (None, "patch", lambda kept: kept.swapaxes(2, 3))],
    ids=["the heads along one axis", "those under a lora", "a picture's height and width"])
def test_a_weight_in_another_order_and_of_the_right_shape_is_refused(tmp_path, lora, name, wrong):
    """What was first in it still is, and its first column is the same."""
    run(Heads(), tmp_path, lora=lora, steps=1)

    class Serves(Heads):
        @takes
        def take(self, changed):
            for one, change in changed.items():
                kept = self.kept[one]
                change(wrong(kept) if one == f"model.{name}.weight" and self.turned else kept)

        def __init__(self, turned):
            super().__init__()
            self.turned = turned
            self.kept = {f"model.{n}": t.detach().numpy() for n, t in self.model.named_parameters()}
            del self.model

    trained.lay(tmp_path, Serves(turned=False))
    with pytest.raises(InvalidRequest, match=f"^model.{name}.weight, as .*take.. hands it, is not what it was before "):
        trained.lay(tmp_path, Serves(turned=True))


@pytest.mark.parametrize("lora", [None, LORA], ids=["every weight", "lora"])
def test_weights_trained_from_another_checkpoint_are_refused_without_a_module_too(tmp_path, lora):
    learned(tmp_path, lora)
    with pytest.raises(InvalidRequest, match="is not what it was before the training: build the policy from the wei"):
        trained.lay(tmp_path, Numbers(moved=1e-2))


def test_a_method_that_leaves_a_weight_as_it_was_is_told_of_it(tmp_path):
    learned(tmp_path, LORA)

    class Forgets(Numbers):
        @takes
        def take(self, changed):
            changed["model.0.weight"](self.arrays["0/weight"].T)

    with pytest.raises(InvalidRequest, match=r"Forgets.take\(\) left 2 of the 3 weights that were trained as they were"
                                             r", model.2.weight among them: "):
        trained.lay(tmp_path, Forgets())


def test_a_policy_that_has_no_way_to_take_them_is_told_how_to_write_one(tmp_path):
    learned(tmp_path)

    class Silent(Numbers):
        take = None

    with pytest.raises(InvalidRequest) as said:
        trained.lay(tmp_path, Silent())
    assert str(said.value).startswith("Silent holds no torch module for the trained weights to go over: write how it "
                                      "takes them,\n    @sequence_ai.trained\n    def trained(self, changed):\n")


def test_what_a_module_keeps_beside_its_weights_is_handed_too_and_said_where_it_is_left(tmp_path, monkeypatch):
    """The running statistics of a normalization, which a run changes and no optimizer does."""
    from sequence_ai.engine import adapter

    class Batches(Policy):
        @takes
        def take(self, changed):
            self.took = {n: change(self.was[n]) for n, change in changed.items() if "batches" not in n}

    policy, served = Batches(), Batches()
    run(policy, tmp_path)
    served.was = {n: t.numpy().copy() for n, t in served.model.state_dict(prefix="model.").items()}
    del served.model
    said = []
    monkeypatch.setattr(adapter, "say", said.append)
    trained.lay(tmp_path, served)
    assert np.array_equal(served.took["model.1.running_mean"], policy.model[1].running_mean.numpy())
    assert said == ["trained: Batches.take() did not take 1 of the buffers of the module that was trained: "
                    "model.1.num_batches_tracked"]


def test_a_file_an_earlier_version_wrote_is_handed_too(tmp_path):
    """It says nothing of what the weights trained whole were before."""
    wanted = learned(tmp_path)
    about = trained.about(tmp_path)
    about.pop("began")
    written(tmp_path, about, tensors(tmp_path / trained.FILE))
    served = Numbers()
    trained.lay(tmp_path, served)
    assert torch.allclose(served.answer(STATE), wanted, atol=1e-5)


# --- the folder ------------------------------------------------------------------------------------------------------
def written(folder, said, held=None):
    """A file of trained weights as another version of this package would have made it."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file(held or {"model.0.bias": torch.ones(64)}, folder / trained.FILE,
              metadata=None if said is None else {"sequence_ai": json.dumps(said)})
    return folder


def test_a_file_of_that_name_is_trainings_where_it_says_so(tmp_path):
    """A policy's own weights may be in a file somebody called trained.safetensors."""
    assert trained.holds(written(tmp_path / "ours", {"format": 1}))
    theirs = written(tmp_path / "theirs", None)
    (tmp_path / "empty").mkdir()
    for name, held in (("cut", b"\x40\0\0\0\0\0\0\0{"), ("none", b""), ("noise", b"\xff" * 64),
                       ("null", b"\x15\0\0\0\0\0\0\0" + b'{"__metadata__":null}' + b"\0" * 8)):
        (tmp_path / name).mkdir()
        (tmp_path / name / trained.FILE).write_bytes(held)
    for folder in (theirs, *(tmp_path / name for name in ("empty", "cut", "none", "noise", "null", "nowhere"))):
        assert not trained.holds(folder), folder
    assert trained.apart(str(theirs)) == (None, str(theirs))


def test_a_file_copied_in_part_is_said_to_be(tmp_path):
    out = tmp_path / "trained"
    path, _ = run(Policy(), out)
    whole = path.read_bytes()
    for left in (len(whole) - 1, len(whole) - 200):
        path.write_bytes(whole[:left])
        with pytest.raises(InvalidRequest, match=f"{trained.FILE} is cut short: copy it again"):
            trained.lay(out, Policy())


def test_a_file_this_version_cannot_lay_says_why_and_changes_nothing(tmp_path):
    policy, before = Plain(), Plain()
    newer = written(tmp_path / "newer", {"format": 2, "lora": None, "over": {}, "stats": None})
    with pytest.raises(InvalidRequest, match="written by a newer sequence-ai .*: pip install -U sequence-ai"):
        trained.lay(newer, policy)
    for rank in (0, -2, 1.5, True, None):
        lora = {"rank": rank, "alpha": 4.0, "on": None, "whole": None}
        broken = written(tmp_path / f"rank {rank}", {"format": 1, "lora": lora, "over": {}, "stats": None},
                         {"model.0.lora_A": torch.ones(2, 3), "model.0.lora_B": torch.ones(64, 2)})
        with pytest.raises(InvalidRequest, match=f"file of trained weights is damaged: its LoRA is of rank {rank}"):
            trained.lay(broken, policy)
    assert all(map(torch.equal, policy.model.parameters(), before.model.parameters()))
