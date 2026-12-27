# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A policy that writes its own training step (@seq.step): the simplest is the one a run takes of a policy that writes
none, bit for bit; and whatever a step does - several batches, two networks in turn, a target network, a moving
average - a run a machine is taken from ends with the weights an unbroken one does.

    python -m pytest -q tests/engine/test_train_step.py
"""
import copy
import json
import queue
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")

from sequence_ai.engine import train, trained  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine.test_train import STEPS, Data, Plain, Policy, ends_as, run, tensors  # noqa: E402

LORA = {"rank": 2, "alpha": 4.0, "on": None}


class Own(Policy):
    """Policy with its step written out: what a run takes of a policy that writes none."""

    def loss(self, obs, actions, *, mask, success):
        said = super().loss(obs, actions, mask=mask, success=success)
        self.handed.clear()                                 # nothing of its own to go on with
        return said

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        value.backward()
        optimizers.step()
        return value, more


def own(policy, out, data=None, **changed):
    return run(policy, out, data, step="step", **changed)


def log(out):
    """The log of a run, less what no two runs say alike: how long it took."""
    lines = [json.loads(line) for line in (out / train.LOG).read_text().splitlines()]
    return [{k: v for k, v in line.items() if k not in ("steps_s", "at", "timing")} for line in lines]


def goes_on(make, tmp_path, *reads, **changed):
    """That a run of the policy `make` builds, whose machine is told to stop as it has read `reads` examples, and after
    that many more again, ends as an unbroken one does; and the policy of the unbroken one."""
    policy = make()
    whole, _ = own(policy, tmp_path / "whole", **changed)
    for some in reads or (77, 40):
        with pytest.raises(train.Stopped):
            own(make(), tmp_path / "taken", Data(stop_at=some), **changed)
    again, said = own(make(), tmp_path / "taken", **changed)
    assert any(line.startswith("going on from step ") for line in said)
    assert ends_as(whole, again) and log(tmp_path / "whole") == log(tmp_path / "taken")
    return policy


# ── the three it has to keep ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("lora", [None, LORA], ids=["every weight", "lora"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_the_simplest_step_is_the_one_a_run_takes_of_a_policy_that_writes_none(tmp_path, dtype, lora):
    none, _ = run(Policy(dtype), tmp_path / "none", lora=lora)
    written, _ = own(Own(dtype), tmp_path / "own", lora=lora)
    assert ends_as(none, written) and log(tmp_path / "none") == log(tmp_path / "own")


@pytest.mark.parametrize("threads", [0, 2], ids=["as it is asked for", "read ahead"])
@pytest.mark.parametrize("reads", [3, 77, 300])
def test_a_step_of_any_number_of_batches_goes_on_where_it_was(tmp_path, reads, threads):
    """No batch is learned twice and none is left out: a run counts those its steps took and not the steps."""
    class Several(Own):
        def step(self, batches, optimizers, n):
            total = 0.0
            for _ in range(n % 3 + 1):
                value, _ = self.loss(**next(batches))
                value.backward()
                total += value.item()
            optimizers.step()
            return total

    goes_on(Several, tmp_path, reads, threads=threads)


def test_the_batches_a_run_goes_on_with_are_the_ones_it_had_not_taken(tmp_path):
    class Notes(Data):
        def __init__(self, stop_at=None):
            super().__init__(stop_at)
            self.drawn = []

        def __getitem__(self, i):
            self.drawn.append(int(i))
            return super().__getitem__(i)

    class Several(Own):
        def step(self, batches, optimizers, n):
            values = [self.loss(**next(batches))[0] for _ in range(n % 3 + 1)]
            sum(values).backward()
            optimizers.step()
            return sum(values)

    whole, first, then = Notes(), Notes(stop_at=77), Notes()
    own(Several(), tmp_path / "whole", whole)
    with pytest.raises(train.Stopped):
        own(Several(), tmp_path / "taken", first)
    own(Several(), tmp_path / "taken", then)
    assert first.drawn + then.drawn == whole.drawn and len(whole.drawn) == 8 * sum(n % 3 + 1 for n in range(1, 25))


class Follows(Own):
    """Learns from a slow copy of itself too, as a critic does from its target network."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.target = copy.deepcopy(self.model).requires_grad_(False)

    def step(self, batches, optimizers):
        batch = next(batches)
        value, _ = self.loss(**batch)
        with torch.no_grad():
            wanted = self.target(batch["obs"]["state"] if torch.is_tensor(batch["obs"]["state"]) else
                                 torch.as_tensor(batch["obs"]["state"]))
        value = value + 0.1 * (self.answer(batch["obs"]["state"]).flatten(1) - wanted).square().mean()
        value.backward()
        optimizers.step()
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.model.parameters()):
                slow.lerp_(fast, 0.05)
        return value


def test_a_target_network_goes_on_as_it_was(tmp_path):
    policy = goes_on(Follows, tmp_path)
    served = Follows()
    trained.lay(tmp_path / "taken", served)
    for (name, slow), other in zip(policy.target.state_dict().items(), served.target.state_dict().values()):
        assert torch.equal(slow, other), name
    assert not torch.equal(policy.target[0].weight, Follows().target[0].weight)


class Averages(Own):
    """Keeps a moving average of its weights, held as `keeps` says, and answers by it in the loss of the next step."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.start()

    def start(self):
        self.average = torch.nn.Module()
        for name, weight in self.model.named_parameters():
            self.average.register_buffer(name.replace(".", "_"), weight.detach().clone())

    def averaged(self):
        return self.average._buffers.values()

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        apart = sum((slow - fast).square().sum() for slow, fast in zip(self.averaged(), self.model.parameters()))
        (value + 1e-2 * apart).backward()
        optimizers.step()
        with torch.no_grad():
            for slow, fast in zip(self.averaged(), self.model.parameters()):
                slow.mul_(0.9).add_(fast, alpha=0.1)
        return value, {**more, "apart": apart}


def test_a_moving_average_goes_on_as_it_was(tmp_path):
    policy = goes_on(Averages, tmp_path)
    served = Averages()
    trained.lay(tmp_path / "taken", served)
    assert all(torch.equal(a, b) for a, b in zip(policy.averaged(), served.averaged()))


class Copies(Averages):
    def start(self):
        self.average = [weight.detach().clone() for weight in self.model.parameters()]

    def averaged(self):
        return self.average


class Named(Copies):
    def start(self):
        self.held = {"decay": 0.9, "average": {n: w.detach().clone() for n, w in self.model.named_parameters()}}

    def averaged(self):
        return self.held["average"].values()


class Shadow:
    """A moving average as many libraries write one: an object of its own."""

    def __init__(self, params):
        self.shadow, self.updates, self.of = [p.detach().clone() for p in params], 0, print


class Helped(Copies):
    def start(self):
        self.helper = Shadow(self.model.parameters())

    def averaged(self):
        return self.helper.shadow


class Unkept(Averages):
    """In buffers that are not of their module's state."""

    def start(self):
        super().start()
        self.average._non_persistent_buffers_set.update(self.average._buffers)


class Late(Copies):
    """Made by the first step that needs it."""

    def start(self):
        pass

    def averaged(self):
        if not hasattr(self, "late"):
            self.late = [weight.detach().clone() for weight in self.model.parameters()]
        return self.late


class Anew(Copies):
    """A tensor of its own after each step, and none written into."""

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        apart = sum((slow - fast).square().sum() for slow, fast in zip(self.average, self.model.parameters()))
        (value + 1e-2 * apart).backward()
        optimizers.step()
        self.average = tuple(0.9 * a + 0.1 * b.detach() for a, b in zip(self.average, self.model.parameters()))
        return value, more


class Shuffles(Own):
    """An order of its own, a new one after each step: the numbers of each are the same, as is what they add up to."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.order = torch.arange(8)

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        (value * (1 + 0.1 * self.order[0])).backward()
        optimizers.step()
        self.order = self.order[torch.randperm(8)]
        return value, more


class Prompted(Copies):
    """What it holds was made in inference mode, which torch counts no changes of."""

    def start(self):
        with torch.inference_mode():
            self.prompt = torch.ones(3)
            self.average = [weight.detach().clone() for weight in self.model.parameters()]

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        apart = sum((slow.clone() - fast).square().sum() for slow, fast in zip(self.average, self.model.parameters()))
        (value + 1e-2 * apart).backward()
        optimizers.step()
        with torch.inference_mode():
            for slow, fast in zip(self.average, self.model.parameters()):
                slow.lerp_(fast, 0.1)
        return value, more


class BesideByData(Copies):
    """A list moved by `.data`, of which torch counts no change."""

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        apart = sum((slow - fast).square().sum() for slow, fast in zip(self.average, self.model.parameters()))
        (value + 1e-2 * apart).backward()
        optimizers.step()
        for slow, fast in zip(self.average, self.model.parameters()):
            slow.data.copy_(0.9 * slow.data + 0.1 * fast.data)
        return value, more


class Filled(Helped):
    """An object that is there from the start, and holds no tensor until the first step."""

    def start(self):
        self.helper = Shadow([])
        self.helper.shadow = None

    def averaged(self):
        if self.helper.shadow is None:
            self.helper.shadow = [weight.detach().clone() for weight in self.model.parameters()]
        self.helper.updates += 1
        return self.helper.shadow


class Shares(Own):
    """A weight by another name, in the same memory: the one is the other still in a run that goes on."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.first = self.model[0].weight.data

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        (value * (1 + 0.1 * self.first.square().sum())).backward()
        optimizers.step()
        return value, more


class Inside(Own):
    """A tensor and a count that a module has, and that are no buffer of it."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.model.seen, self.model[0].times = torch.zeros(2), 0

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        self.model.seen, self.model[0].times = 0.5 * self.model.seen + value.detach(), self.model[0].times + 1
        (value * (1 + self.model.seen.sum()) / self.model[0].times).backward()
        optimizers.step()
        return value, more


class Scheduled(Own):
    """A schedule that its step moves, and that its optimizer method did not return."""

    def optimizer(self, params, *, steps):
        made = torch.optim.AdamW(params, lr=1e-2)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(made, steps)
        return made

    def step(self, batches, optimizers):
        said = super().step(batches, optimizers)
        self.schedule.step()
        return said


class Rings(Copies):
    """A dict that leads to itself, as an object's own bookkeeping may."""

    def start(self):
        super().start()
        self.ring = {"count": 1}
        self.ring["ring"] = self.ring


class Unkeyed(Copies):
    """The model's state_dict() for a start, whose tensors are the weights themselves: each is another once it moved."""

    def start(self):
        self.average = self.model.state_dict()

    def step(self, batches, optimizers):
        said = Own.step(self, batches, optimizers)
        for name, weight in self.model.state_dict().items():
            self.average[name] = 0.9 * self.average[name] + 0.1 * weight
        return said


class Parameters(Copies):
    """As much diffusion code keeps one: copy.deepcopy(list(model.parameters()))."""

    def start(self):
        self.average = copy.deepcopy(list(self.model.parameters()))

    def averaged(self):
        return [weight.detach() for weight in self.average]


class Deeper(Helped):
    def start(self):
        super().start()
        self.outer, self.helper = Shadow([]), None
        self.outer.inner = Shadow(self.model.parameters())

    def averaged(self):
        return self.outer.inner.shadow


class ByWeight(Copies):
    def start(self):
        self.average = {weight: weight.detach().clone() for weight in self.model.parameters()}

    def averaged(self):
        return self.average.values()


class Running:
    """The mean of what it has seen, in numbers alone."""

    def __init__(self):
        self.mean, self.count = 0.0, 0

    def add(self, x):
        self.count += 1
        self.mean += (x - self.mean) / self.count


class Means(Own):
    """An object of numbers, a numpy array written into and a number of numpy's."""

    beta = 1.0

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.running, self.spread = Running(), np.ones(3)
        self.first = self.spread[:1]                        # the same number, by another name

    def step(self, batches, optimizers):
        batch = next(batches)
        value, more = self.loss(**batch)
        self.running.add(value.item())
        (value * self.beta * self.spread.mean() * (1 + self.first[0]) / self.running.mean).backward()
        optimizers.step()
        self.spread[:] = 0.9 * self.spread + 0.1 * np.abs(np.asarray(batch["obs"]["state"])).mean(0)
        self.beta = np.clip(self.beta * 1.1, 1e-3, 3.0)
        return value, more


class Remade(Own):
    """A target network that is the model copied anew every five steps, and that nobody froze."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.target = copy.deepcopy(self.model)

    def step(self, batches, optimizers, n):
        batch = next(batches)
        value, more = self.loss(**batch)
        state = torch.as_tensor(batch["obs"]["state"])
        with torch.no_grad():
            wanted = self.target(state)
        (value + 0.1 * (self.model(state) - wanted).square().mean()).backward()
        optimizers.step()
        if n % 5 == 0:
            self.target = copy.deepcopy(self.model)
        return value, more


class Reread(Own):
    """A network that nothing trains, made anew in inference mode with the numbers it had."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.target = copy.deepcopy(self.model).requires_grad_(False)

    def step(self, batches, optimizers, n):
        if n == 1:
            with torch.inference_mode():
                self.target = copy.deepcopy(self.target)
        batch = next(batches)
        value, more = self.loss(**batch)
        state = torch.as_tensor(batch["obs"]["state"])
        with torch.no_grad():
            wanted = self.target[0](state).square().mean()
        (value * (1 + wanted.clone())).backward()
        optimizers.step()
        return value, more


class Early(Own):
    """What its first step alone put in another order: a tensor of its own, one written into, and a weight."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.order, self.rows = torch.arange(4.0), torch.arange(4.0)
        self.turns = torch.nn.ParameterDict({"rows": torch.nn.Parameter(torch.arange(4.0), False)})

    def step(self, batches, optimizers, n):
        value, more = self.loss(**next(batches))
        (value * (1 + self.order[0] + 2 * self.rows[0] + 3 * self.turns["rows"][0])).backward()
        optimizers.step()
        if n == 1:
            with torch.no_grad():
                self.order = self.order.flip(0)
                self.rows.copy_(self.rows.flip(0))
                self.turns["rows"].copy_(self.turns["rows"].flip(0))
        return value, more


class Counts(Own):
    """By numbers of its own: how many batches it has had, and what the last loss was, a tensor of one."""

    seen, last = 0, None

    def step(self, batches, optimizers):
        value, more = self.loss(**next(batches))
        self.seen += 1
        (value * (1 + 0.1 * self.seen) * (1.0 if self.last is None else 1 + self.last)).backward()
        optimizers.step()
        self.last = value.detach()
        return value, more


class Switches(Follows):
    """Its target network out of training mode from the first step on, and its trunk frozen from the fifth."""

    def step(self, batches, optimizers, n):
        if n == 1:
            self.target.eval()
        if n == 5:
            self.model[0].requires_grad_(False)
        return super().step(batches, optimizers)


@pytest.mark.parametrize("make", [Copies, Named, Helped, Unkept, Late, Anew, Shuffles, Prompted, BesideByData, Filled,
                                  Shares, Inside, Scheduled, Rings, Unkeyed, Parameters, Deeper, ByWeight, Means,
                                  Remade, Reread, Early, Counts, Switches])
def test_what_a_step_keeps_beside_its_modules_goes_on_as_it_was(tmp_path, make):
    goes_on(make, tmp_path)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="a GPU")
@pytest.mark.parametrize("make", [Copies, Late, Helped])
def test_what_a_step_keeps_on_a_gpu_is_there_again(tmp_path, make):
    """Where the policy as it is built has it, and where only the run that was stopped had made it."""
    gpu = "cuda" if torch.cuda.is_available() else "mps"

    class There(make):
        def start(self):
            self.model.to(gpu)
            super().start()

        def answer(self, state):
            return super().answer(torch.as_tensor(state).to(gpu))

    policy = goes_on(There, tmp_path)
    assert {weight.device.type for weight in policy.averaged()} == {gpu}


def test_what_a_step_keeps_and_the_policy_would_be_served_without_is_said(tmp_path):
    for make, what in ((Copies, "self.average"), (Inside, "self.model.seen"), (Helped, "self.helper.shadow")):
        assert own(make(), tmp_path / make.__name__)[1].count(
            f"{what}, which step() changes, is no weight or buffer of a torch module: a run that was stopped goes on "
            "with it, and the trained policy is served without it") == 1
    for quiet in (Averages, Counts, Own, Follows, Unkept):              # weights, buffers, and one number alone
        assert not any("served without" in one for one in own(quiet(), tmp_path / quiet.__name__)[1]), quiet


def test_a_module_that_a_step_makes_is_refused_at_its_first(tmp_path):
    """A run that goes on would begin without it, and so would the policy where it serves."""
    class Makes(Follows):
        def __init__(self):
            super().__init__()
            del self.target

        def step(self, batches, optimizers, n):
            if n == 1:
                self.target = copy.deepcopy(self.model).requires_grad_(False)
            return super().step(batches, optimizers)

    with pytest.raises(InvalidRequest, match=re.escape("step() made target.0.weight, which the policy had not as the "
                                                       "run began: make its module in the constructor")):
        own(Makes(), tmp_path)


def test_a_target_network_that_was_made_anew_is_the_one_that_is_left(tmp_path):
    policy = Remade()
    path, _ = own(policy, tmp_path)
    assert torch.equal(tensors(path)["target.0.weight"], policy.target[0].weight)


@pytest.mark.parametrize("at", [2, STEPS - 1])
def test_a_module_that_a_later_step_makes_is_refused_as_it_does(tmp_path, at):
    """And not only once a checkpoint is due, or never, of a run too short for one."""
    class Makes(Own):
        def step(self, batches, optimizers, n):
            if n == at:
                self.target = copy.deepcopy(self.model).requires_grad_(False)
            return super().step(batches, optimizers)

    with pytest.raises(InvalidRequest, match=re.escape("step() made target.0.weight, which the policy had not as")):
        own(Makes(), tmp_path)
    assert len(log(tmp_path)) == at


class Ahead(torch.optim.Optimizer):
    """Lookahead as timm writes it, which leaves out super().__init__() on purpose."""

    def __init__(self, base, alpha=0.5, k=3):
        self._optimizer_step_pre_hooks, self._optimizer_step_post_hooks = {}, {}
        self._base, self.param_groups, self.defaults, self.state = base, base.param_groups, base.defaults, base.state

    def step(self, closure=None):
        return self._base.step(closure)

    def state_dict(self):
        return self._base.state_dict()

    def load_state_dict(self, state):
        self._base.load_state_dict(state)


class Sharpness(torch.optim.Optimizer):
    """SAM, whose step is two of its methods, the second of which steps another optimizer."""

    def __init__(self, params, rho=0.05):
        super().__init__(params, {"rho": rho, "lr": 1e-2})
        self.base = torch.optim.SGD(self.param_groups, lr=1e-2)

    @torch.no_grad()
    def first(self):
        for p in self.param_groups[0]["params"]:
            self.state[p]["was"] = p.clone()
            p.add_(p.grad, alpha=self.param_groups[0]["rho"])

    @torch.no_grad()
    def second(self):
        for p in self.param_groups[0]["params"]:
            p.copy_(self.state[p]["was"])
        self.base.step()

    def step(self, closure=None):
        raise RuntimeError("two halves")


def test_an_optimizer_that_steps_another_of_its_own_is_let(tmp_path):
    class Looks(Own):
        def optimizer(self, params, *, steps):
            return Ahead(torch.optim.AdamW(params, lr=1e-2))

    class Sharp(Own):
        def optimizer(self, params, *, steps):
            return Sharpness(params)

        def step(self, batches, optimizers):
            batch = next(batches)
            self.loss(**batch)[0].backward()
            optimizers.first()
            optimizers.zero_grad()
            value, more = self.loss(**batch)
            value.backward()
            optimizers.second()
            return value, more

    for make in (Looks, Sharp):
        _, said = own(make(), tmp_path / make.__name__)
        assert not any("took no step" in line for line in said)


def test_an_optimizer_the_run_was_not_given_is_refused_as_it_steps(tmp_path):
    """Its state would be in no checkpoint. One that is only there is nobody's trouble, and one that another steps is
    the other's."""
    class Hidden(Own):
        steps_it = False

        def __init__(self):
            super().__init__()
            self.hidden = torch.optim.Adam([self.model[0].weight], lr=1e-3)

        def step(self, batches, optimizers):
            said = super().step(batches, optimizers)
            if self.steps_it:
                self.hidden.step()
            return said

    class Outer(torch.optim.SGD):
        def step(self, closure=None):
            self.inner[0].step()
            return super().step(closure)

    class Nested(Own):
        def optimizer(self, params, *, steps):
            made = Outer(params, lr=1e-3)
            made.inner = [torch.optim.SGD(params, lr=1e-3)]
            return made

    own(Hidden(), tmp_path / "there")
    own(Nested(), tmp_path / "nested")
    with pytest.raises(InvalidRequest, match=re.escape("step() steps an optimizer, Adam, that the policy's @optimizer "
                                                       "method did not return: return it there too")):
        own(type("Steps", (Hidden,), {"steps_it": True})(), tmp_path / "steps")
    torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0).step()                     # and any, once it is over


def test_gradients_that_no_optimizer_took_a_step_by_are_said(tmp_path):
    """Added up over steps, as a loop of one's own may: each step's are let go of."""
    class Adds(Own):
        def step(self, batches, optimizers, n):
            value, more = self.loss(**next(batches))
            value.backward()
            if n % 4 == 0:
                optimizers.step()
            return value, more

    line = ("step 1 took no step of an optimizer, and its gradients are let go of, as each step's are: to add up "
            "several batches, take them all in one step()")
    assert own(Adds(), tmp_path / "adds")[1].count(line) == 1
    assert line not in own(Own(), tmp_path / "own")[1]


def test_a_step_that_lets_go_of_its_own_gradients_is_not_said_to_leave_weights_as_they_are(tmp_path):
    class Clears(Own):
        def step(self, batches, optimizers):
            said = super().step(batches, optimizers)
            optimizers.zero_grad()
            return said

    class Some(Clears):
        def optimizer(self, params, *, steps):
            return torch.optim.AdamW(params[:-1], lr=1e-2)

    assert not [line for line in own(Clears(), tmp_path / "all")[1] if "stay as they are" in line]
    assert [line for line in own(Some(), tmp_path / "some")[1] if "stay as they are" in line] == [
        "the optimizer was not given 1 of the 6 weights, which stay as they are: model.3.bias"]


@pytest.mark.parametrize("step", [None, "step"])
def test_a_batch_is_read_outside_of_what_its_loss_is_computed_under(tmp_path, step):
    seen = []

    class Looks(Data):
        def __getitem__(self, i):
            seen.append(torch.is_autocast_enabled("cpu"))
            return super().__getitem__(i)

    run(Own(torch.bfloat16), tmp_path, Looks(), step=step, steps=2)
    assert seen == [False] * 16


def test_a_loss_that_is_only_measured_takes_no_gradient(tmp_path):
    class Measures(Own):
        def step(self, batches, optimizers):
            batch = next(batches)
            with torch.no_grad():
                before, _ = self.loss(**batch)
            value, _ = self.loss(**batch)
            value.backward()
            optimizers.step()
            return value, {"before": before}

    own(Measures(), tmp_path)
    assert all(line["before"] > 0 for line in log(tmp_path))


def test_a_checkpoint_holds_no_more_of_a_policy_than_a_step_changed(tmp_path):
    class Large(Copies):
        def __init__(self, dtype=None):
            super().__init__(dtype)
            self.table, self.told, self.names, self.sent = torch.randn(300, 300), "towels", [1, 2], queue.Queue()
            self.params = list(self.model.parameters())

        def step(self, batches, optimizers):
            self.sent.put(1)                                # of which Python's own counts are not a run's to go on with
            return super().step(batches, optimizers)

    with pytest.raises(train.Stopped):
        own(Large(), tmp_path, Data(stop_at=9))
    held = torch.load(tmp_path / train.CHECKPOINT, weights_only=True)["beside"]
    assert set(held["parts"]) == {"self.average"}


# ── where it serves ───────────────────────────────────────────────────────────────────────────────────────────────────
class Taught(Own):
    """By a teacher that is never changed, and that the training alone has, where the constructor is handed
    `training`; and with a `critic` it is trained with, that alone has too."""

    critic = False

    def __init__(self, training=False):
        super().__init__()
        if training:
            self.teacher = torch.nn.Linear(3, 4).requires_grad_(False)
            if self.critic:
                self.nets = {"critic": torch.nn.Linear(4, 4)}

    def step(self, batches, optimizers):
        batch = next(batches)
        state = torch.as_tensor(batch["obs"]["state"])
        said, taught = self.answer(state).flatten(1), self.teacher(state)
        value = (said - taught).square().mean() + self.loss(**batch)[0]
        if self.critic:
            value = value + self.nets["critic"](said).square().mean()
        value.backward()
        optimizers.step()
        return value


@pytest.mark.parametrize("step", ["step", None], ids=["by a step of its own", "by its loss alone"])
def test_a_teacher_that_only_the_training_has_does_not_keep_the_policy_from_being_served(tmp_path, step):
    class By_loss(Taught):
        def loss(self, obs, actions, *, mask, success):
            said, more = super().loss(obs, actions, mask=mask, success=success)
            return said + (self.answer(obs["state"]).flatten(1) - self.teacher(torch.as_tensor(obs["state"]))
                           ).square().mean(), more

    make = Taught if step else By_loss
    policy, served = make(training=True), make()
    path, _ = run(policy, tmp_path, step=step)
    assert "teacher" not in str(tensors(path).keys())                       # nothing changed it
    trained.lay(tmp_path, served)
    state = torch.randn(5, 3)
    with torch.no_grad():
        assert torch.allclose(served.answer(state), policy.answer(state), atol=1e-6)
        assert not torch.allclose(served.answer(state), make().answer(state), atol=1e-3)

    class Renamed(Taught):
        def __init__(self, training=False):
            super().__init__(training)
            self.tutor = torch.nn.Linear(3, 4).requires_grad_(False)

    # one whose code has none, trained or not, and one that has it by another name: another version of the policy
    for other in (Own(), Renamed()):
        with pytest.raises(InvalidRequest, match=r"were trained from other weights than these \(2 of 2 differ"):
            trained.lay(tmp_path, other)


def test_a_part_that_training_changed_has_to_be_where_the_policy_serves(tmp_path):
    """A critic, or what answers there out of the engine's sight, and would answer as nobody trained it to."""
    class Critic(Taught):
        critic = True

    class Hidden(Own):
        """Where it serves an engine holds its model, where no module of it is found."""

        def __init__(self, training=False):
            super().__init__()
            self.vision = torch.nn.Linear(3, 3).requires_grad_(False)
            if not training:
                self.engine = [self.model]
                del self.model

        def answer(self, state):
            return super().answer(self.vision(torch.as_tensor(state)))

    for make, part, counts in ((Critic, "nets", "2 of its 11"), (Hidden, "model", "9 of its 9")):
        own(make(training=True), tmp_path / part)
        with pytest.raises(InvalidRequest) as said:
            trained.lay(tmp_path / part, make())
        assert f"of another version of this policy: {counts} weights have no place in it, {part}." in str(said.value)
        assert str(said.value).endswith(f" among them. Training changed {part}, which this policy has none of: make it "
                                        "in the constructor whether or not that is handed `training`")
        trained.lay(tmp_path / part, make(training=True))


class ByData(Follows):
    """Moves its target network as much code does, by `.data`: torch counts no change of the weight itself."""

    def step(self, batches, optimizers):
        value, _ = self.loss(**next(batches))
        value.backward()
        optimizers.step()
        for slow, fast in zip(self.target.parameters(), self.model.parameters()):
            slow.data.copy_(0.95 * slow.data + 0.05 * fast.data)
        return value


class Reorders(Own):
    """Moves the rows of a weight that is not trained, whose numbers added up are what they were."""

    def __init__(self, dtype=None):
        super().__init__(dtype)
        self.turns = torch.nn.ParameterDict({"rows": torch.nn.Parameter(torch.arange(14.0).view(7, 2), False)})

    def step(self, batches, optimizers, n):
        value, more = self.loss(**next(batches))
        ((1 + 0.1 * self.turns["rows"][0].sum()) * value).backward()
        optimizers.step()
        with torch.no_grad():
            self.turns["rows"].copy_(self.turns["rows"].roll(1, 0))
        return value, more


@pytest.mark.parametrize("make, name", [(Follows, "target.0.weight"), (ByData, "target.0.weight"),
                                        (Reorders, "turns.rows")])
def test_a_weight_that_a_step_moved_and_no_optimizer_did_is_told_from_one_that_stayed(tmp_path, make, name):
    """By its numbers, and by torch's own count of the changes to it."""
    policy = goes_on(make, tmp_path)
    held = tensors(tmp_path / "taken" / trained.FILE)
    ours = trained.tensors_of(policy)
    assert torch.equal(held[name], ours[name]) and not torch.equal(held[name], trained.tensors_of(make())[name])


def test_what_the_policy_answers_by_where_it_serves_is_the_average_that_was_trained(tmp_path):
    """The one it is served with, and not the one it was built with, nor the weights the average is of."""
    class Answers(Follows):
        def infer(self, obs):
            with torch.no_grad():
                return self.target.eval()(torch.as_tensor(obs["state"]))

    policy, served = Answers(), Answers()
    own(policy, tmp_path)
    trained.lay(tmp_path, served)
    obs = {"state": np.random.default_rng(5).normal(size=(4, 3)).astype(np.float32)}
    assert torch.equal(served.infer(obs), policy.infer(obs))
    assert not torch.allclose(served.infer(obs), Answers().infer(obs), atol=1e-3)
    assert not torch.allclose(served.infer(obs), policy.model.eval()(torch.as_tensor(obs["state"])), atol=1e-3)


def test_a_policy_whose_attributes_are_not_to_be_seen_says_so_in_words(tmp_path):
    """One with __slots__ has no vars(): no module of it is found, with a step of its own or without."""
    class Slots:
        __slots__ = ("model", "handed")
        __init__, answer, loss, optimizer, step = (vars(Own if name == "step" else Policy)[name] for name in (
            "__init__", "answer", "loss", "optimizer", "step"))

    for name, step in (("own", "step"), ("none", None)):
        with pytest.raises(InvalidRequest, match="Slots holds no torch module in its attributes"):
            run(Slots(), tmp_path / name, step=step)


def test_a_policy_whose_parts_have_other_names_is_still_another_version(tmp_path):
    """Its head by another name has nothing laid over it: a policy served so would answer as nobody trained it to."""
    class Headed(Own):
        def __init__(self, head="head"):
            super().__init__()
            self.name = head
            setattr(self, head, torch.nn.Linear(4, 4))

        def answer(self, state):
            return getattr(self, self.name)(super().answer(state).flatten(1)).view(-1, 2, 2)

    another = "the trained weights are of another version of this policy: 2 of its 11 weights have no place in it, "
    own(Headed(), tmp_path)
    with pytest.raises(InvalidRequest, match=another):
        trained.lay(tmp_path, Headed("action_head"))

    class Fewer(Headed):
        def __init__(self):
            super().__init__()
            self.model = self.model[:3]

    with pytest.raises(InvalidRequest, match=another):
        trained.lay(tmp_path, Fewer())
    with pytest.raises(InvalidRequest, match=another):                  # it has none by its own code, trained or not
        trained.lay(tmp_path, Own())


# ── what a step is handed ─────────────────────────────────────────────────────────────────────────────────────────────
def test_a_step_is_handed_its_optimizer_or_all_of_them_and_never_a_schedule(tmp_path):
    seen = []

    class One(Own):
        def step(self, batches, optimizers):
            seen.append(optimizers)
            return super().step(batches, optimizers)

    class Two(Own):
        def optimizer(self, params, *, steps):
            made = torch.optim.SGD(params[:2], lr=1e-2), torch.optim.AdamW(params[2:], lr=1e-2)
            return *made, *(torch.optim.lr_scheduler.CosineAnnealingLR(m, steps) for m in made)

        def step(self, batches, optimizers):
            seen.append(optimizers)
            value, more = self.loss(**next(batches))
            value.backward()
            for one in optimizers:
                one.step()
            return value, more

    own(One(), tmp_path / "one", steps=1)
    whole, _ = own(Two(), tmp_path / "two")
    assert isinstance(seen[0], torch.optim.AdamW)
    assert isinstance(seen[1], tuple) and [type(one) for one in seen[1]] == [torch.optim.SGD, torch.optim.AdamW]
    none, _ = run(Two(), tmp_path / "none")
    assert ends_as(none, whole)


def test_a_step_that_asks_which_it_is_is_told(tmp_path):
    seen = []

    class Asks(Own):
        def step(self, batches, optimizers, n):
            seen.append(n)
            return super().step(batches, optimizers)

    goes_on(Asks, tmp_path, 77)
    assert seen[:STEPS] == [*range(1, STEPS + 1)]
    assert seen[STEPS:] == [*range(1, 11), *range(11, STEPS + 1)]


def by_name(self, state, task, actions, mask=None):
    assert len(task) == len(state) == 8
    return (self.answer(state) - actions).square().mean()


def alone(self, obs, /, actions):
    return (self.answer(obs["state"]) - actions).square().mean()


def every(self, *args, **given):
    assert set(given) == {"actions", "mask", "success"}
    return (self.answer(args[0]["state"]) - given["actions"]).square().mean()


@pytest.mark.parametrize("loss, holds", [
    (Policy.loss, {"obs", "actions", "mask", "success"}), (by_name, {"state", "task", "actions", "mask"}),
    (alone, {"obs", "actions"}), (every, {"args", "actions", "mask", "success"}),
], ids=["whole", "by name", "by position only", "*args and **kwargs"])
def test_a_batch_is_what_the_loss_takes_by_its_own_names(tmp_path, loss, holds):
    seen = []

    class Named(Own):
        def step(self, batches, optimizers):
            batch = next(batches)
            seen.append(set(batch))
            value = self.loss(**batch)
            value = value[0] if isinstance(value, tuple) else value
            value.backward()
            optimizers.step()
            return value

    Named.loss = loss
    written, _ = own(Named(), tmp_path / "own")
    assert seen == [holds] * STEPS
    assert ends_as(written, run(Named(), tmp_path / "none")[0])


def test_a_step_that_goes_through_the_batches_themselves_is_told_that_they_do_not_end(tmp_path):
    class Through(Own):
        def step(self, batches, optimizers):
            for batch in batches:
                self.loss(**batch)[0].backward()
            optimizers.step()

    with pytest.raises(InvalidRequest, match=r"^a step's batches do not end, .* each by next\(batches\)$"):
        own(Through(), tmp_path)


def test_one_batch_can_be_used_twice(tmp_path):
    """As two networks trained in turn use it: what a loss does with one leaves it as it was."""
    class Twice(Own):
        def step(self, batches, optimizers):
            batch = next(batches)
            before = batch["actions"].clone()
            for _ in range(2):
                optimizers.zero_grad()
                value, _ = self.loss(**batch)
                value.backward()
                optimizers.step()
            assert torch.equal(before, batch["actions"]) and len(batch["obs"]["task"]) == 8
            return value

    goes_on(Twice, tmp_path)


def test_a_half_precision_loss_is_computed_as_it_is_without_a_step_and_its_gradients_outside_that(tmp_path):
    seen = {"loss": [], "step": []}

    class Half(Own):
        def loss(self, obs, actions, *, mask, success):
            seen["loss"].append(torch.is_autocast_enabled("cpu"))
            return super().loss(obs, actions, mask=mask, success=success)

        def step(self, batches, optimizers):
            value, more = self.loss(**next(batches))
            seen["step"].append(torch.is_autocast_enabled("cpu"))
            value.backward()
            optimizers.step()
            return value, more

    own(Half(torch.bfloat16), tmp_path / "half", steps=3)
    own(Half(), tmp_path / "full", steps=3)
    assert seen == {"loss": [True] * 3 + [False] * 3, "step": [False] * 6}


# ── what stays the run's ──────────────────────────────────────────────────────────────────────────────────────────────
def test_the_schedule_moves_once_a_step_whatever_the_step_does(tmp_path):
    """Four steps of the optimizer in one, and none in every other."""
    rates = []

    class Uneven(Own):
        def step(self, batches, optimizers, n):
            rates.append(optimizers.param_groups[0]["lr"])
            for _ in range(4 * (n % 2)):
                super().step(batches, optimizers)
            return 0.0

    class Even(Own):
        def step(self, batches, optimizers):
            rates.append(optimizers.param_groups[0]["lr"])
            return super().step(batches, optimizers)

    own(Uneven(), tmp_path / "uneven")
    own(Even(), tmp_path / "even")
    assert rates[:STEPS] == rates[STEPS:] and len(set(rates)) == STEPS


def test_the_gradients_a_step_leaves_are_not_the_next_ones(tmp_path):
    left = []

    class Leaves(Own):
        def step(self, batches, optimizers):
            left.append([p.grad for p in self.model.parameters()])
            return super().step(batches, optimizers)

    own(Leaves(), tmp_path)
    assert all(grad is None for grads in left for grad in grads)


@pytest.mark.parametrize("returns, logged", [
    (lambda value: 0.25, {"loss": 0.25}), (lambda value: np.float32(0.25), {"loss": 0.25}),
    (lambda value: value.detach() * 0 + 0.25, {"loss": 0.25}),
    (lambda value: (value * 0 + 0.25, {"wins": 3}), {"loss": 0.25, "wins": 3.0}),
], ids=["a number", "numpy's", "a tensor that takes no gradient", "and more to log"])
def test_what_a_step_returns_is_logged(tmp_path, returns, logged):
    class Returns(Own):
        def step(self, batches, optimizers):
            return returns(super().step(batches, optimizers)[0])

    own(Returns(), tmp_path)
    assert all({k: line[k] for k in logged} == logged for line in log(tmp_path)) and len(log(tmp_path)) == STEPS


@pytest.mark.parametrize("returns, says", [
    (lambda value: None, "returned None: a step returns its loss, one number, or a tuple of it and more to log, "
                         "(it, {name: number})"),
    (lambda value: {"loss": value}, "returned a dict: a step returns its loss, one number"),
    (lambda value: (value, value, value), "returned a tuple of 3: a step returns its loss, one number"),
    (lambda value: value.expand(2), "returned a tensor of shape (2,): a step returns its loss, one number"),
    (lambda value: "well", "returned str 'well': a step returns its loss, one number"),
    (lambda value: (value, value), "returned a tensor of shape () beside its loss: more to log is {name: number}"),
    (lambda value: (value, {"said": "well"}), "returned str 'well' as 'said' beside its loss: more to log is"),
], ids=["none", "a dict", "three", "a vector", "text", "a tensor beside", "text beside"])
def test_what_a_step_may_not_return(tmp_path, returns, says):
    class Odd(Own):
        def step(self, batches, optimizers):
            return returns(super().step(batches, optimizers)[0])

    with pytest.raises(InvalidRequest, match=re.escape(f"Odd.step {says}")):
        own(Odd(), tmp_path)


def test_a_loss_a_step_calls_is_held_to_what_a_loss_returns(tmp_path):
    class Vector(Own):
        def loss(self, obs, actions):
            return (self.answer(obs["state"]) - actions).square().mean((1, 2)), {}

    with pytest.raises(InvalidRequest, match=re.escape("Vector.loss returned a tensor of shape (8,): a loss is one")):
        own(Vector(), tmp_path)


def test_a_weight_no_module_holds_is_not_lost_in_a_step_either(tmp_path):
    class Apart(Plain):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def answer(self, state):
            return super().answer(state) * self.scale

        def step(self, batches, optimizers):
            value = self.loss(**next(batches))
            value.backward()
            optimizers.step()
            return value

    with pytest.raises(InvalidRequest, match=re.escape("Apart.loss is computed with self.scale, which is in none")):
        own(Apart(), tmp_path)


def test_the_policy_is_as_it_was_once_the_run_is_over(tmp_path):
    """Its loss is its own again: what a run calls it through is the run's."""
    policy = Own()
    before = set(vars(policy))
    own(policy, tmp_path / "ends", steps=2)
    assert set(vars(policy)) == before and policy.loss.__func__ is Own.loss
    with pytest.raises(train.Stopped):
        own(policy, tmp_path / "stops", Data(stop_at=9))
    assert set(vars(policy)) == before


def test_a_run_whose_step_was_changed_is_not_gone_on_with(tmp_path):
    class Changes(Own):
        def step(self, batches, optimizers):
            value, more = super().step(batches, optimizers)
            return value * 2, more

    with pytest.raises(train.Stopped):
        own(Own(), tmp_path, Data(stop_at=9))
    for policy, step in ((Changes(), "step"), (Own(), None)):
        with pytest.raises(InvalidRequest, match=re.escape("holds a run that differs in step(): name another folder")):
            run(policy, tmp_path, step=step)
    own(Own(), tmp_path)
    with pytest.raises(train.Stopped):
        run(Own(), tmp_path / "none", Data(stop_at=9))
    with pytest.raises(InvalidRequest, match=re.escape("holds a run that differs in step(): name another folder")):
        own(Own(), tmp_path / "none")


def test_the_recipe_of_a_policy_that_writes_no_step_says_nothing_of_one(tmp_path):
    """So a run that an earlier version began goes on."""
    with pytest.raises(train.Stopped):
        run(Policy(), tmp_path, Data(stop_at=9))
    held = torch.load(tmp_path / train.CHECKPOINT, weights_only=True)
    assert "step" not in held["recipe"] and "step" not in held["of"]
    assert set(held) == {"step", "recipe", "of", "over", "tensors", "optimizers", "schedulers", "random"}


def test_reading_ahead_ends_with_the_run(tmp_path):
    """A step may take any number of batches, so they are read without end: until the run's is there."""
    import threading

    before = set(threading.enumerate())
    own(Own(), tmp_path, threads=2)
    until = [t for t in set(threading.enumerate()) - before if t.name.startswith(("read", "batch"))]
    for thread in until:
        thread.join(20)
    assert not any(thread.is_alive() for thread in until)
    assert tensors(tmp_path / trained.FILE)
