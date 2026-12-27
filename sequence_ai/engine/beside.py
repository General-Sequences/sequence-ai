# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a policy that writes its own training step keeps from one step to the next beside the weights and the state of its
torch modules, for a checkpoint to hold and a run to go on with.

    beside = Beside(policy, "step", print)           # as the run begins
    held = beside.changed()                          # what its steps changed since, for a checkpoint
    Beside(another_policy, "step", print).put(held)  # one built anew, now as the other was

In one sentence: what the policy holds is looked through, down its dicts, its lists and its objects -> each part that is
tensors, arrays, numbers and text, and lists and dicts of them, has the name its code has it by, self.average[3] -> as
the run begins each is noted, a tensor by which one it is, torch's count of the changes made to it and its numbers ->
those that are not what they were are what the steps keep, and with them the modules they took out of training mode and
the weights they froze -> put back, a tensor that is still the one the policy was built with is written into, since the
policy may have it by another name too, and any other is a new one.

WHY only what they changed: a policy may hold much that no step does, and a checkpoint is written over and over. What
training changes of its modules' weights and state a checkpoint has already, and so has what the run leaves
(engine.trained); what is here serves nobody, which is said of it once.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
import weakref
from collections.abc import Callable, Iterator, Mapping
from types import ModuleType, SimpleNamespace
from typing import Any

from ..errors import InvalidRequest
from . import trained
from .cuda_graphs import modules_of

__all__ = ["Beside"]

_DEPTH = 3                      # how far down its attributes a policy is looked through, as modules_of is


class Beside:
    """What `policy` holds beside its modules' weights and state, noted as a run begins. `step`: the name of its method
    that takes a step. `say`: what is told of what is changed there."""

    def __init__(self, policy: Any, step: str, say: Callable[[str], Any]) -> None:
        self.policy, self.step, self.say = policy, step, say
        self.made = trained.tensors_of(policy).keys() | trained.buffers_of(policy).keys()
        self.turned = {name: weight.requires_grad for name, weight in trained.tensors_of(policy).items()}
        parts, holders = self._parts()
        self.began, self.held_by, self.said = _noted(parts), set(holders), set()
        self.attributes = -1                                # how many the policy had as it was looked at last

    def glance(self) -> None:
        """A look after the first step, and after each that gave the policy an attribute: it costs a run of others
        nothing."""
        if len(vars(self.policy)) != self.attributes:
            self.look()

    def look(self) -> dict:
        """{name: part} of what the steps have changed until now, said once each where the policy would be served
        without it. InvalidRequest for a module that a step made: a run that goes on would begin without it."""
        self.attributes = len(vars(self.policy))
        new = [name for name in (*trained.tensors_of(self.policy), *trained.buffers_of(self.policy))
               if name not in self.made]
        if new:
            raise InvalidRequest(f"{self.step}() made {new[0]}, which the policy had not as the run began: make its "
                                 "module in the constructor, or a run that was stopped would go on without it")
        parts, _ = self._parts()
        noted = _noted(parts)
        other = {at: part for at, part in parts.items() if not _as_it_was(self.began.get(at), noted[at])}
        some = [at for at, (_, _, value) in other.items() if at.startswith("self.") and at not in self.said
                and any((one.size if _numpy(one) else one.numel()) > 1 for one in _each_of(value))]
        self.said.update(some)
        late = [at for at in some if other[at][0] not in self.held_by]
        kept = [at for at in some if at not in late]
        if kept:
            them, are = ("it", "is") if len(kept) == 1 else ("them", "are")
            self.say(f"{_first(kept)}, which {self.step}() changes, {are} no weight or buffer of a torch module: a run "
                     f"that was stopped goes on with {them}, and the trained policy is served without {them}")
        if late:
            self.say(f"{_first(late)} {'is' if len(late) == 1 else 'are'} of an object that {self.step}() made: a run "
                     "that was stopped goes on without it, unless the constructor makes it")
        return other

    def changed(self) -> dict:
        """What the steps changed since the run began, as a checkpoint holds it."""
        parts = {}
        for at, (holder, key, value) in self.look().items():
            built, how = self.began.get(at, ((), (), ()))[2], []
            parts[at] = {"in": holder, "key": key, "is": _packed(value, built, how), "how": how}
        return {"parts": parts, "still": [name for name, module in _modules(self.policy) if not module.training],
                "turned": {name: weight.requires_grad for name, weight in trained.tensors_of(self.policy).items()
                           if weight.requires_grad != self.turned[name]}}

    def put(self, held: Mapping) -> None:
        """What changed() returned of a policy, put into this one, which was built as that one was."""
        parts, holders = self._parts()
        weights = trained.tensors_of(self.policy)
        for at, one in held["parts"].items():
            holder = holders.get(one["in"])
            if holder is None or isinstance(holder, list) and one["key"] >= len(holder):
                continue                                    # said as it was made (look)
            ours = [*_each_of(parts[at][2])] if at in parts else []
            key = weights[one["key"]["weight"]] if isinstance(one["key"], dict) else one["key"]
            holder[key] = _unpacked(one["is"], iter(one["how"]), iter(ours))
        for name, module in _modules(self.policy):
            module.training = name not in held["still"]
        for name, takes in held["turned"].items():
            weights[name].requires_grad_(takes)

    def _parts(self) -> tuple[dict, dict]:
        """({its name: (what holds it, by name, its key there, it)} of each part there is, {name: what holds some})."""
        import torch

        parts, holders, seen = {}, {}, {id(self.policy)}
        of_a_module, modules = set(vars(torch.nn.Module())), dict(_modules(self.policy))
        ours = {id(weight): name for name, weight in trained.tensors_of(self.policy).items()}
        state = {id(b) for module in modules.values() for b in module._buffers.values()} | ours.keys()

        def look(name: str, holder: Any, deeper: int, attributes: bool, but: Any = ()) -> None:
            holders[name] = holder
            for key, value in list(holder.items() if isinstance(holder, dict) else enumerate(holder)):
                if id(key) in ours:                         # a weight of the policy's, by its name
                    at, key = f"{name}[{ours[id(key)]}]", {"weight": ours[id(key)]}
                elif isinstance(key, (str, int)) and key not in but:
                    at = f"{name}.{key}" if attributes else f"{name}[{key!r}]"
                else:
                    continue
                if _plain(value, state):
                    parts[at] = name, key, value
                elif deeper and id(value) not in seen:
                    seen.add(id(value))
                    if isinstance(value, (dict, list)):
                        look(at, value, deeper - 1, False)
                    elif _own(value):
                        look(at, vars(value), deeper - 1, True)

        look("self", vars(self.policy), _DEPTH, True, of_a_module if isinstance(self.policy, torch.nn.Module) else ())
        for name, module in modules.items():
            if module is not self.policy:
                look(f"self.{name}", vars(module), 1, True, of_a_module)
            for key in module._non_persistent_buffers_set:
                if module._buffers.get(key) is not None:
                    holders[f"buffers of {name}"] = module._buffers
                    parts[f"buffer {name}.{key}"] = f"buffers of {name}", key, module._buffers[key]
        return parts, holders


def _first(names: list) -> str:
    """The first of `names`, in words, and how many more there are."""
    from .lerobot_check import _and

    return _and(names[:4] + [f"{len(names) - 4} more"] * (len(names) > 4))


def _modules(policy: Any) -> Iterator[tuple[str, Any]]:
    """Each module of `policy`'s, and each in one, by its name on it."""
    for path, root in modules_of(policy).items():
        for name, module in root.named_modules():
            yield trained._name(path, name), module


def _own(value: Any) -> bool:
    """Whether `value` is an object to look into: one with attributes, that a run has no other way to hold, and none of
    Python's own but a SimpleNamespace: what a thread or a queue counts is not another's to go on with."""
    import torch

    return hasattr(value, "__dict__") and not inspect.isroutine(value) \
        and not isinstance(value, (type, ModuleType, torch.Tensor, torch.nn.Module, torch.optim.Optimizer)) \
        and (type(value) is SimpleNamespace
             or str(type(value).__module__).partition(".")[0] not in sys.stdlib_module_names)


def _numpy(value: Any) -> bool:
    import numpy as np

    return isinstance(value, (np.ndarray, np.generic))


def _plain(value: Any, state: Any = (), within: tuple = ()) -> bool:
    """Whether `value` is of tensors, arrays, numbers and text alone, and lists and dicts of them: what a checkpoint
    gives back as what it was. `state`: the ids of those it has already, the modules' weights and buffers."""
    import torch

    from .train import _HOLD

    if type(value) in _HOLD:
        if id(value) in within or len(within) > 50:         # a dict that leads to itself
            return False
        within, inside = (*within, id(value)), [*value, *value.values()] if isinstance(value, dict) else value
        return all(_plain(one, state, within) for one in inside) and not (
            isinstance(value, set) and any(isinstance(one, torch.Tensor) or _numpy(one) for one in value))
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        return value.layout is torch.strided and not value.is_meta and id(value) not in state
    if _numpy(value):
        return value.dtype.kind in "biufc"
    return value is None or type(value) in (bool, int, float, str)


def _each_of(value: Any) -> Iterator[Any]:
    """The tensors and numpy's arrays and numbers in `value`, a plain one, in the order of its dicts and lists."""
    import torch

    if isinstance(value, torch.Tensor) or _numpy(value):
        yield value
    elif isinstance(value, (dict, list, tuple, set)):
        for one in value.values() if isinstance(value, dict) else value:
            yield from _each_of(one)


def _inside(value: Any, do: Callable[[Any], Any]) -> Any:
    """`value`, a dict or a list, with what `do` returns of each in its place; any other as it is."""
    if isinstance(value, dict):
        return type(value)({k: do(v) for k, v in value.items()})
    return type(value)([do(v) for v in value]) if isinstance(value, (list, tuple, set)) else value


def _noted(parts: Mapping) -> dict:
    """{name: what tells each of `parts` from what it is once a step changed it}: how it is made up, the bits of each of
    its tensors, added up, and which one each tensor and array is, with how often a tensor was changed."""
    out: dict = {at: (_outline(value), [], []) for at, (_, _, value) in parts.items()}
    tensors = {}
    for at, (_, _, value) in parts.items():
        for i, one in enumerate(_each_of(value)):
            if _numpy(one):
                out[at][2].append((_which(one), None))
            else:                                           # one that was made in inference mode counts no changes
                tensors[at, i] = one
                out[at][2].append((_which(one), None if one.is_inference() else one._version))
    for (at, _), bits in trained._bits(tensors).items():
        out[at][1].append(bits)
    return out


def _which(one: Any) -> Callable[[], Any]:
    """What gives `one` as long as it is there. None for a number of numpy's, which is never written into."""
    import numpy as np

    return (lambda: None) if isinstance(one, np.generic) else weakref.ref(one)


def _as_it_was(was: Any, now: tuple) -> bool:
    """Whether a part noted as `was`, or not at all, is that still."""
    return was is not None and was[:2] == now[:2] and all(
        a() is b() and count == counts for (a, count), (b, counts) in zip(was[2], now[2]))


def _outline(value: Any) -> Any:
    """`value` with what is the same of each tensor as long as its numbers are in its place, and a few characters of
    each of numpy's, which counts no changes either: a copy, as a list grows."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.dtype, tuple(value.shape), str(value.device)
    if _numpy(value):
        return str(value.dtype), value.shape, hashlib.blake2b(value.tobytes()).hexdigest()
    return _inside(value, _outline)


def _packed(value: Any, built: Any, how: list) -> Any:
    """`value` as a checkpoint holds it: each of its tensors one in memory, each of numpy's arrays and numbers a tensor
    of its bytes, and in `how`, in their order, what makes it what it was again. `built`: which each was as the policy
    was built (_noted)."""
    import numpy as np
    import torch

    if not isinstance(value, torch.Tensor) and not _numpy(value):
        return _inside(value, lambda one: _packed(one, built, how))
    was: dict = {"still": len(how) < len(built) and built[len(how)][0]() is value}
    how.append(was)
    if _numpy(value):
        was.update(dtype=value.dtype.str, shape=list(value.shape), number=isinstance(value, np.generic))
        return torch.from_numpy(np.frombuffer(value.tobytes(), np.uint8).copy())
    was.update(on=str(value.device), takes=value.is_leaf and value.requires_grad,
               weight=isinstance(value, torch.nn.Parameter))
    return value.detach().to("cpu", copy=True)


def _unpacked(value: Any, how: Iterator[Mapping], ours: Iterator[Any]) -> Any:
    """What _packed() made of a value, as it was. `ours`: what the policy has there as it is built, in the same order,
    of which one that was still the one as the checkpoint was written is written into."""
    import numpy as np
    import torch

    if not isinstance(value, torch.Tensor):
        return _inside(value, lambda one: _unpacked(one, how, ours))
    was, there = next(how), next(ours, None)
    if "dtype" in was:
        made = np.frombuffer(value.numpy().tobytes(), was["dtype"]).reshape(was["shape"]).copy()
        if was["still"] and isinstance(there, np.ndarray) and (there.shape, there.dtype) == (made.shape, made.dtype):
            there[...] = made
            return there
        return made[()] if was["number"] else made
    if was["still"] and isinstance(there, torch.Tensor) and there.shape == value.shape and there.dtype == value.dtype:
        with torch.inference_mode():
            there.copy_(value)
        return there
    made = value.to(was["on"], copy=True)
    return torch.nn.Parameter(made, was["takes"]) if was["weight"] else made.requires_grad_(was["takes"])
