# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What a run leaves in its folder is the policy it trained (engine/trained.py): every weight, statistic and buffer that
answers as it does, whatever the policy is made of, and told from a folder that is anybody else's."""
import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")         # how the loss is handed its observations is the contract's

from sequence_ai.engine import trained  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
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
