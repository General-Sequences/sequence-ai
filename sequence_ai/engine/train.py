# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy trained on its own observations and actions, on a machine that may be taken away at any time.

    from sequence_ai.engine import train
    from sequence_ai.engine.lerobot import Episodes

    data = Episodes("towels", hz=15, horizon=15)
    train.run(policy, data, loss="loss", optimizer="optimizer", steps=20_000, batch_size=64, out="towels-trained")

In one sentence: step k's batch is the same wherever it is made (Batches: its frames drawn from the seed and k) ->
the policy's own loss method is handed it, as its infer method is handed a batch, and its own optimizer takes the step
-> now and then, and as the machine is told to stop, the weights being trained, the optimizer and the random states are
written whole -> the same call goes on from there, to the weights an unbroken run ends with -> what training changed is
written (engine.trained), and laid over the policy where it serves.

WHY how often a checkpoint is written is worked out, not asked: too often spends the machine on writing, too seldom
loses what a taken machine had done. sqrt(2 x the time one takes x the time a machine lasts) loses least (Young, 1974),
and only the run knows how long its own takes.

Needs Python 3.10 or later, where the contract sequence_ai.base comes with sequence-ai, as engine.adapter does.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import signal
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from ..errors import InvalidRequest, MissingPackage
from . import convert, lerobot, stack, trained
from .cuda_graphs import modules_of

__all__ = ["Batches", "Stopped", "interval", "not_finished", "run"]

CHECKPOINT = "checkpoint.pt"
STEP = "checkpoint.step"                # the step it was written after, for whoever keeps a copy of it to read
LOG = "log.jsonl"
MACHINE_LASTS_S = 10 * 3600.0           # how long a machine that may be taken away lasts, about
SOONEST_S = 60.0                        # the least between two checkpoints
_AHEAD = 3                              # how many batches are read before they are asked for
_LOG_POINTS = 1000                      # about how many lines of the log a run writes
_SAY_EVERY_S = 10.0


class Stopped(KeyboardInterrupt):
    """The machine was told to stop: the run is written as far as it got, to be gone on with by the same call and
    served as it is."""


class Batches:
    """Every batch of a run in order, from `start` on: (observations, actions, mask, success), each made of frames drawn
    without repeating until all have been, in an order the seed alone decides."""

    def __init__(self, data: Any, batch_size: int, *, steps: int, seed: int = 0, start: int = 0,
                 threads: int = 0, listed: bool = False, among: Any = None) -> None:
        """`data`: what gives an example by its number (engine.lerobot's Episodes). `threads`: how many read it ahead
        (0: each batch as it is asked for). `listed`: the observations as a list and not stacked. `among`: the numbers
        of the examples to draw from (None: all)."""
        self.data, self.batch_size, self.steps, self.seed = data, batch_size, steps, seed
        self.start, self.threads, self.listed, self.among = start, threads, listed, among

    def frames(self, step: int) -> list:
        """The examples of step `step`'s batch, by their numbers."""
        import numpy as np

        first, out = step * self.batch_size, []
        size = len(self.data) if self.among is None else len(self.among)
        while len(out) < self.batch_size:
            turn, at = divmod(first + len(out), size)
            order = self._order if self._turn == turn else np.random.default_rng([self.seed, turn]).permutation(
                size if self.among is None else self.among)
            self._turn, self._order = turn, order
            out += order[at: at + self.batch_size - len(out)].tolist()
        return out

    _turn, _order = -1, None

    def __iter__(self) -> Iterator:
        if not self.threads:
            for step in range(self.start, self.steps):
                yield self._together([self.data[i] for i in self.frames(step)])
            return
        # threads and not processes: nearly all of an example is a picture decoded, which holds no lock of Python's
        reads, puts = ThreadPoolExecutor(self.threads, "read"), ThreadPoolExecutor(_AHEAD, "batch")
        ahead: deque = deque()
        try:
            for step in range(self.start, self.steps):
                examples = [reads.submit(self.data.__getitem__, i) for i in self.frames(step)]
                ahead.append(puts.submit(lambda read: self._together([e.result() for e in read]), examples))
                if len(ahead) > _AHEAD:
                    yield ahead.popleft().result()
            while ahead:
                yield ahead.popleft().result()
        finally:
            reads.shutdown(wait=False, cancel_futures=True)
            puts.shutdown(wait=False, cancel_futures=True)

    def _together(self, examples: list) -> tuple:
        """Examples as one batch, their observations stacked as a @seq.concurrent policy's acts are."""
        import numpy as np

        observations = [e["observation"] for e in examples]
        return (observations if self.listed else stack.stack(observations),
                np.stack([e["actions"] for e in examples]).astype(np.float32),
                np.stack([e["mask"] for e in examples]), np.array([e["success"] for e in examples]))


def _processors() -> int:
    """How many of the machine's processors this process may use: more threads than those read a dataset slower."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def interval(takes_s: float) -> float:
    """How long to train between two checkpoints that each take `takes_s` seconds."""
    return max(SOONEST_S, math.sqrt(2 * takes_s * MACHINE_LASTS_S))


def not_finished(out: str | os.PathLike) -> None:
    """InvalidRequest where a run can be neither begun in the folder `out` nor gone on with there: one ended in it, a
    file of another program's is where a run writes its own, or it is no folder to write in."""
    out = Path(out)
    there = next(p for p in (out, *out.absolute().parents) if p.exists())
    if not there.is_dir():
        raise InvalidRequest(f"{there} is a file: name a folder")
    if not os.access(there, os.W_OK):
        raise InvalidRequest(f"{there} cannot be written in: name another folder")
    left, log, wrote = out / CHECKPOINT, out / LOG, trained.holds(out)
    if wrote and not left.is_file():
        raise InvalidRequest(f"{out} holds a finished run: name another folder, or remove that one")
    if (out / trained.FILE).is_file() and not wrote:
        raise _not_ours(out / trained.FILE)
    if left.is_file():
        _checkpoint(left)
    if log.is_file():
        with open(log, "rb") as f:
            first = f.readline()
        if first and not re.match(rb'\{"step": \d+, "of": \d', first):
            raise _not_ours(log)


def _not_ours(path: Path) -> InvalidRequest:
    return InvalidRequest(f"{path} is no file of a run's: name another folder")


def run(policy: Any, data: Any, *, loss: str, optimizer: str, steps: int, batch_size: int,
        lora: Optional[Mapping] = None, clip_norm: Optional[float] = None, out: str | os.PathLike,
        begin: Optional[str | os.PathLike] = None, seed: int = 0, threads: Optional[int] = None,
        about: Optional[Mapping] = None, say: Callable[[str], Any] = print) -> Path:
    """
    Train `policy`, an instance, on `data` (engine.lerobot's Episodes, or Together), and return the file of what
    changed, in `out`. An episode labelled a failure is left out, unless the loss takes `success` and so says itself
    what it does with one. A @seq.stats method of the policy is handed the data's statistics first.

    `loss` and `optimizer`: the names of its methods. loss(observations, actions=...) returns the batch's loss, or
    (it, {name: number}); optimizer(weights) returns a torch optimizer, or several and their learning rate schedulers,
    a tuple. `lora`: {"rank", "alpha", "on", "whole"} (engine.trained). `clip_norm`: the most the gradients' norm may be
    (None: any). `begin`: the folder an earlier run wrote, to train on from there, with the statistics that one had.
    `threads`: how many read the data (None: one a processor).

    A run that was stopped goes on where its last checkpoint in `out` was written. InvalidRequest for one of another
    recipe or dataset; Stopped as the machine is told to stop (SIGTERM, Ctrl-C), once a checkpoint is written and then
    the file of what changed, whose `step` says how far it is. SIGUSR1 has a checkpoint written too, after the step it
    comes in, and the run goes on.
    """
    try:
        import safetensors  # noqa: F401 - missed now, and not when the run is over and its weights are to be written
        import torch
    except ImportError as missing:
        raise MissingPackage(f"training needs {missing.name}", hint="pip install 'sequence-ai[train]' torch") from None

    out = Path(out)
    not_finished(out)
    out.mkdir(parents=True, exist_ok=True)
    asks = "success" in inspect.signature(getattr(policy, loss)).parameters
    among = None if asks or data.success.all() else data.successes()
    if among is not None and not len(among):
        raise InvalidRequest("every episode is labelled a failure: there is nothing to learn from")
    _seed(seed)
    stats = (trained.stats_of(begin) if begin is not None else None) or lerobot.stats(data, among)
    handed = trained.hand_stats(policy, stats)
    weights = trained.trainable(policy, lora)
    if begin is not None:
        trained.begin(begin, policy, weights)
    optimizers, schedules = _optimizers(policy, optimizer, weights, steps)
    recipe = {**{k: v for k, v in (about or {}).items() if k != "datasets"},    # a dataset is told by what is in it
              "steps": steps, "batch_size": batch_size, "seed": seed, "lora": dict(lora) if lora else None,
              "clip_norm": clip_norm, "dataset": data.fingerprint(),
              "episodes": "all" if among is None else "successes",
              "model": {n: list(t.shape) for n, t in weights.items()},
              "begin": None if begin is None else trained.prints(weights),
              "loss": _source(policy, loss),
              # what an optimizer was made with is in its state, which a checkpoint puts back over a new one's
              "optimizer": [_source(policy, optimizer), [_made_with(o) for o in optimizers]]}
    saved = _Checkpoint(out, recipe, weights, policy, optimizers, schedules)
    start = saved.read()
    _cut(out / LOG, start)
    if start:
        say(f"going on from step {start:,} of {steps:,}")
    call, listed = _loss_of(policy, loss)
    count, pairs = sum(t.numel() for t in weights.values()), sum(n.endswith(".lora_A") for n in weights)
    say(f"training {_many(count)} numbers in {len(weights)} weights"
        + (f" (LoRA of rank {lora['rank']} on {pairs} layers)" if lora else "")
        + f" on {len(data) if among is None else len(among):,} frames, {steps:,} steps of {batch_size}")
    if among is not None:
        say(f"{int((~data.success).sum())} of {len(data.success)} episodes are labelled a failure and left out: a loss "
            "that takes `success` is handed them too")

    def leave(**more: Any) -> Path:
        return trained.save(policy, weights, out, {**(about or {}), "steps": steps, "batch_size": batch_size, **more},
                            stats if handed else None)

    roots = list(modules_of(policy).values())
    was = [(m, m.training) for root in roots for m in root.modules()]
    for root in roots:
        root.train()
    computing = _computing(policy, weights)
    with _told() as (told, asked), open(out / LOG, "a") as log:
        lines = _Lines(log, steps, start, say)
        batches = Batches(data, batch_size, steps=steps, seed=seed, start=start, listed=listed, among=among,
                          threads=_processors() if threads is None else threads)
        trains = list(weights.values())
        for step, batch in enumerate(batches, start + 1):
            try:
                with computing():
                    value, more = call(batch)
                if step == start + 1 and lora is None:
                    other = _reached(value, weights)
                    if other is not None:
                        raise _not_trained(policy, other, f"{type(policy).__name__}.{loss} is computed with")
                value.backward()
                if step == start + 1:
                    _say_idle(weights, optimizers, say)
                if clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(trains, clip_norm)
                for one in optimizers:
                    one.step()
            except torch.cuda.OutOfMemoryError:
                raise InvalidRequest(f"a batch of {batch_size} does not fit the GPU's {_memory(trains[0])}: lower "
                                     "batch_size in @seq.loss, or train on a GPU with more memory") from None
            for one in schedules:
                one.step()
            for weight in trains:
                weight.grad = None
            lines.add(step, value.detach(), more, optimizers[0])
            value = more = None                             # and what they were computed from, before the next step's
            stop = told.is_set() and step < steps
            if stop or asked.is_set() or saved.due():
                asked.clear()
                lines.finite(step, weights)                 # a checkpoint a run cannot go on from is never written
                saved.write(step, wait=stop)
            if stop:
                leave(step=step)                            # after it: the checkpoint is what cannot be made again
                raise Stopped(f"stopped at step {step:,} of {steps:,}, written in {out}")
        lines.finite(steps, weights)
    for module, training in was:
        module.training = training
    path = leave()
    saved.remove()
    return path


# ── the optimizer ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _optimizers(policy: Any, name: str, weights: Mapping, steps: int) -> tuple:
    """(the torch optimizers, the learning rate schedulers) the policy's method `name` returns, one or a tuple of them.
    InvalidRequest for anything else, for optimizers of none of `weights` or of a weight that is none of them, and for
    a weight that two would each step."""
    import torch

    method, what = getattr(policy, name), f"{type(policy).__name__}.{name}"
    made = method(list(weights.values()),
                  **({"steps": steps} if "steps" in inspect.signature(method).parameters else {}))
    made = list(made) if isinstance(made, (tuple, list)) else [made]
    optimizers = [m for m in made if isinstance(m, torch.optim.Optimizer)]
    schedules = [m for m in made if isinstance(m, torch.optim.lr_scheduler.LRScheduler)]
    other = [m for m in made if not any(m is known for known in optimizers + schedules)]
    if other or not optimizers:
        raise InvalidRequest(f"{what} returned {_said((other or [made])[0])}: return a torch optimizer, or a tuple of "
                             "them and of their learning rate schedulers")
    held = [p for o in optimizers for group in o.param_groups for p in group["params"]]
    each, ours = [id(p) for p in held], {id(t) for t in weights.values()}
    twice = [n for n, t in weights.items() if each.count(id(t)) > 1] if len(set(each)) < len(each) else []
    if twice:
        raise InvalidRequest(f"{what} gives {twice[0]} to two optimizers: each weight goes to one")
    for weight in held:
        if weight.requires_grad and id(weight) not in ours:
            raise _not_trained(policy, weight, f"{what} steps")
    if not ours & set(each):
        raise InvalidRequest(f"{what} steps none of the {len(weights)} weights to train, which it is handed: return an "
                             "optimizer of them, torch.optim.AdamW(params, lr=1e-4)")
    return optimizers, schedules


def _not_trained(policy: Any, weight: Any, what: str) -> InvalidRequest:
    """`what`, a method of the policy's and what it does with `weight`, refused: it is none of those a run trains."""
    name = next((n for n, t in trained.tensors_of(policy).items() if t is weight), None)
    if name is not None:
        return InvalidRequest(f"{what} {name}, which took no gradient as the run began: leave its requires_grad on "
                              "where the policy is built, or, with a LoRA, name it in @seq.lora(whole=...)")
    held = next((f"self.{n}" for n, v in vars(policy).items() if v is weight), None)
    return InvalidRequest(f"{what} {held or f'a weight of shape {tuple(weight.shape)}'}, which is in none of the "
                          "policy's torch modules, and what it learned would be lost: hold it in one, as "
                          "torch.nn.ParameterList and torch.nn.ModuleList do")


def _reached(value: Any, weights: Mapping) -> Optional[Any]:
    """The first weight a loss's gradient comes to that is none of `weights`."""
    import torch

    ours, seen, nodes = {id(t) for t in weights.values()}, set(), [value.grad_fn]
    while nodes:
        node = nodes.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        weight = getattr(node, "variable", None)
        if isinstance(weight, torch.nn.Parameter) and id(weight) not in ours:
            return weight
        nodes += [after for after, _ in node.next_functions]
    return None


def _source(policy: Any, name: str) -> Optional[str]:
    """A method's own code, as a few characters: a run is gone on with by the code it was begun with."""
    try:
        return hashlib.sha256(inspect.getsource(getattr(type(policy), name)).encode()).hexdigest()[:16]
    except (OSError, TypeError):                            # typed into an interpreter: it has no file
        return None


def _made_with(optimizer: Any) -> str:
    """An optimizer's kind and its numbers, a group at a time."""
    return repr([type(optimizer).__name__, *({k: len(v) if k == "params" else v for k, v in sorted(group.items())}
                                             for group in optimizer.param_groups)])


def _say_idle(weights: Mapping, optimizers: list, say: Callable[[str], Any]) -> None:
    """Which weights no step changes, said once: named to be trained and not, they would be found out on the robot."""
    held = {id(p) for o in optimizers for group in o.param_groups for p in group["params"]}
    for idle, why in (([n for n, t in weights.items() if t.grad is None], "the loss does not reach"),
                      ([n for n, t in weights.items() if id(t) not in held], "the optimizer was not given")):
        if idle:
            say(f"{why} {len(idle)} of the {len(weights)} weights, which stay as they are: {idle[0]}"
                + (", ..." if len(idle) > 1 else ""))


def _memory(tensor: Any) -> str:
    import torch

    return f"{torch.cuda.get_device_properties(tensor.device).total_memory / 2 ** 30:.0f} GiB" \
        if tensor.device.type == "cuda" else "memory"


# ── the loss, called as the policy's infer is ─────────────────────────────────────────────────────────────────────────
def _listed(policy: Any) -> bool:
    """Whether the policy's infer takes its acts as a list and batches them itself, @seq.concurrent(collate=False)."""
    return any((getattr(f, "__seq_concurrent__", None) or {}).get("collate") is False
               for klass in type(policy).__mro__ for f in vars(klass).values())


def _loss_of(policy: Any, name: str) -> tuple[Callable[[tuple], tuple], bool]:
    """(a batch -> (its loss, what else to log), whether it takes the batch's observations as a list), by the policy's
    method `name`: the observations whole to its first argument, or by name to a method that takes two or more, and the
    actions, the mask and the success as it takes them."""
    import torch

    from sequence_ai.base.by_name import takes_by_name

    method, what = getattr(policy, name), f"{type(policy).__name__}.{name}"
    params = inspect.signature(method).parameters
    given = {"actions", "mask", "success"}
    every = any(p.kind is p.VAR_KEYWORD for p in params.values())
    by_name = takes_by_name(params.values(), frozenset(given))
    own = _listed(policy)
    tensors = convert.Conversions(tensors=True, batch=False) if convert.wants_tensors(method) else None
    device = next((p.device for root in modules_of(policy).values() for p in root.parameters()), torch.device("cpu"))

    def call(batch: tuple) -> tuple:
        observations, *rest = batch
        if tensors is not None:                             # each alone and then together, as where the policy serves
            observations = [tensors.observation(one, alone=False) for one in observations]
            observations = observations if own else stack.stack(observations)
        handed = {k: torch.from_numpy(v).to(device, non_blocking=True)
                  for k, v in zip(("actions", "mask", "success"), rest) if every or k in params}
        if by_name is not None:
            args, kwargs = by_name.call(observations, what)
            answered = method(*args, **kwargs, **handed)
        else:
            answered = method(observations, **handed)
        value, more = answered if isinstance(answered, tuple) and len(answered) == 2 else (answered, None)
        if not isinstance(value, torch.Tensor) or value.numel() != 1 or not value.requires_grad:
            alone = isinstance(value, torch.Tensor) and value.numel() == 1
            raise InvalidRequest(f"{what} returned {_said(value)}{' that takes no gradient' if alone else ''}: a loss "
                                 "is one number, the torch tensor the weights' gradients come from, or a tuple of it "
                                 "and more to log, (it, {name: number})")
        wrong = [_said(more)] if not isinstance(more, (Mapping, type(None))) else \
            [f"{_said(v)} as {name!r}" for name, v in (more or {}).items() if not _one(v)]
        if wrong:
            raise InvalidRequest(f"{what} returned {wrong[0]} beside its loss: more to log is {{name: number}}")
        return value.reshape(()), more

    return call, own or tensors is not None


def _said(value: Any) -> str:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"a tensor of shape {tuple(shape)}"
    if isinstance(value, (tuple, list, dict)):
        return f"a {type(value).__name__}" + ("" if isinstance(value, dict) else f" of {len(value)}")
    return "None" if value is None else f"{type(value).__name__} {value!r:.80}"


def _one(value: Any) -> bool:
    """Whether `value` is one number: Python's, numpy's or a tensor's."""
    import numpy as np

    size = getattr(value, "numel", None)
    return size() == 1 if callable(size) else isinstance(value, (int, float, np.number, np.bool_, np.ndarray)) \
        and np.size(value) == 1


def _computing(policy: Any, weights: trained.Trained) -> Callable[[], Any]:
    """What each step's loss is computed under: a policy that runs in half precision computes in that precision still,
    with the weights being trained in float32."""
    import torch

    halves = {t.dtype for t in trained.tensors_of(policy).values()} | set(weights.dtypes.values())
    if not halves & {torch.bfloat16, torch.float16}:
        return contextlib.nullcontext
    device = next(iter(weights.values())).device.type
    # one for each step: until it ends, autocast computes with the copies it first made of the weights
    return lambda: torch.autocast(device, dtype=torch.bfloat16)


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)


# ── going on after the machine is gone ────────────────────────────────────────────────────────────────────────────────
class _Checkpoint:
    """A run as far as it got, in `out`: written beside the run, whole or not at all."""

    def __init__(self, out: Path, recipe: dict, weights: trained.Trained, policy: Any, optimizers: list,
                 schedules: list) -> None:
        self.path, self.recipe, self.weights, self.policy = out / CHECKPOINT, recipe, weights, policy
        self.part = self.path.with_suffix(".part")          # what is being written, until it is whole
        self.optimizers, self.schedules = optimizers, schedules
        self.next, self.thread, self.failed = time.monotonic() + SOONEST_S, None, None
        self.reads = False                                  # whether what this run writes has been read back

    def read(self) -> int:
        """Everything as the last checkpoint has it: the step it was written after; 0 where there is none."""
        import numpy as np
        import torch

        if not self.path.is_file():
            return 0
        held = _checkpoint(self.path)
        recipe = held["recipe"]
        differs = " and ".join(_other(k, recipe.get(k), self.recipe.get(k)) for k in sorted({*self.recipe, *recipe})
                               if self.recipe.get(k) != recipe.get(k))
        if differs:
            raise InvalidRequest(f"{self.path.parent} holds a run that differs in {differs}: name another folder, or "
                                 "remove that one")
        others = trained.others(held["over"], self.weights.over)
        if others:
            raise InvalidRequest(f"{self.path.parent} was begun from other weights than these ({others}): name another "
                                 "folder, or remove that one")
        trained.put(self.policy, held["tensors"], as_it_was=True)
        for one, state in zip([*self.optimizers, *self.schedules], [*held["optimizers"], *held["schedulers"]]):
            one.load_state_dict(state)
        states = held["random"]
        random.setstate((states["python"][0], tuple(states["python"][1]), states["python"][2]))
        np.random.set_state(("MT19937", np.array(states["numpy"][0], dtype=np.uint32), *states["numpy"][1:]))
        torch.set_rng_state(states["torch"])
        if states["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["cuda"])
        if states["mps"] is not None and torch.backends.mps.is_available():
            torch.mps.set_rng_state(states["mps"])
        return int(held["step"])

    def due(self) -> bool:
        """Whether it is time for a checkpoint, the last one written. Raises what kept the last from being written."""
        if self.failed is not None:
            raise self.failed
        return time.monotonic() >= self.next

    def write(self, step: int, *, wait: bool) -> None:
        """The run as it is after `step`: taken now, and written now (`wait`) or while the run goes on."""
        import numpy as np
        import torch

        if self.thread is not None:
            self.thread.join()
        began, self.failed = time.monotonic(), None
        name, keys, *rest = np.random.get_state()
        python = random.getstate()
        held = {"step": step, "recipe": _on_cpu(self.recipe), "over": self.weights.over,
                "tensors": _on_cpu(trained.changed(self.policy, self.weights)),
                "optimizers": [_on_cpu(one.state_dict()) for one in self.optimizers],
                "schedulers": [_on_cpu(one.state_dict()) for one in self.schedules],
                "random": {"python": [python[0], list(python[1]), python[2]], "numpy": [keys.tolist(), *rest],
                           "torch": torch.get_rng_state(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                           "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None}}

        def put() -> None:
            try:
                with open(self.part, "wb") as f:
                    torch.save(held, f)
                    f.flush()
                    os.fsync(f.fileno())
                took = time.monotonic() - began
                if not self.reads:                          # what it could not go on with is said while it still runs
                    _load(self.part)
                    self.reads = True
                os.replace(self.part, self.path)
                self.path.with_name(STEP).write_text(str(step))     # after it: never a step it has not got to
                self.next = time.monotonic() + interval(took)
            except Exception as exc:                        # raised where the run is: this may be a thread of its own
                self.failed = exc if isinstance(exc, OSError) else self._refused(held) or exc
                with contextlib.suppress(OSError):
                    self.part.unlink()

        if wait:
            put()
            if self.failed is not None:
                raise self.failed
            return
        self.next = math.inf                                # not until this one is written
        self.thread = threading.Thread(target=put, name="checkpoint")
        self.thread.start()

    def remove(self) -> None:
        """None kept: the run is over."""
        if self.thread is not None:
            self.thread.join()
        for path in (self.path, self.part, self.path.with_name(STEP)):
            path.unlink(missing_ok=True)

    def _refused(self, held: Mapping) -> Optional[InvalidRequest]:
        """InvalidRequest, naming it, for what an optimizer or a scheduler has in its state and no file gives back."""
        for kind, ones in (("optimizer", self.optimizers), ("scheduler", self.schedules)):
            for one, state in zip(ones, held[f"{kind}s"]):
                at, what = _lost(state) or ("", "")
                if at:
                    return InvalidRequest(f"the state of the {kind} {type(one).__name__} holds {at}, of type {what}, "
                                          "which no checkpoint gives back: let its state_dict() be tensors, numbers, "
                                          "text, and lists and dicts of them")
        return None


def _other(name: str, there: Any, here: Any) -> str:
    """What of a recipe is another, with what it is in both, where that is something to read."""
    said = "" if name in ("dataset", "model", "begin", "loss", "optimizer") else f"{there!r} there, {here!r} here"
    return f"{name} ({said})" if said and len(said) < 200 else name


def _checkpoint(path: Path) -> dict:
    """The checkpoint at `path`. InvalidRequest for a file that is broken, or of another program's."""
    try:
        held = _load(path)
    except Exception as exc:
        why = f"{type(exc).__name__}: {exc}".splitlines()[0]
        raise InvalidRequest(f"{path} cannot be read ({why}): name another folder, or remove it, and the run begins "
                             "again") from exc
    if not isinstance(held, dict) or "recipe" not in held:
        raise _not_ours(path)
    return held


def _load(path: Path) -> dict:
    """A checkpoint, its tensors read from the disk as they are used. It runs no code: whoever wrote it."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _lost(value: Any, at: str = "") -> Optional[tuple[str, str]]:
    """(where it is, its type) of the first of what `value` holds that _load would not give back."""
    import torch

    if type(value) in (torch.Tensor, int, float, bool, str):
        return None
    if type(value) in _HOLD:
        each = value.items() if isinstance(value, dict) else enumerate(value)
        return next(filter(None, (_lost(v, f"{at}[{k!r}]") for k, v in each)), None)
    file = io.BytesIO()
    try:
        torch.save(value, file)
        file.seek(0)
        torch.load(file, weights_only=True)
    except Exception:
        return at, type(value).__name__
    return None


def _cut(log: Path, step: int) -> None:
    """The log up to `step`: the steps a run that was killed had taken past its checkpoint are taken, and said, anew."""
    if not log.is_file():
        return
    said = log.read_text().splitlines(keepends=True)
    kept = []
    for line in said:
        try:
            if json.loads(line)["step"] > step:
                break
        except ValueError:                                  # the one it was writing
            break
        kept.append(line)
    if len(kept) < len(said):
        log.write_text("".join(kept))


_HOLD = (dict, OrderedDict, Counter, list, tuple, set)        # what a checkpoint gives back as what it was


def _on_cpu(value: Any) -> Any:
    """`value` with a copy of its own of each tensor in it, in memory: training goes on changing the policy's."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, np.generic):                       # a rate numpy worked out: _load reads none of its types
        return value.item()
    if type(value) in _HOLD:
        return type(value)({k: _on_cpu(v) for k, v in value.items()} if isinstance(value, dict) else
                           [_on_cpu(v) for v in value])
    return value


@contextlib.contextmanager
def _told() -> Iterator[tuple[threading.Event, threading.Event]]:
    """Two events: one set as this machine is told to stop - SIGTERM, as a cloud taking it back sends, or Ctrl-C, a
    second of which stops at once - and one as it is asked for a checkpoint and to go on, SIGUSR1."""
    told, asked = threading.Event(), threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield told, asked
        return

    def tell(number: int, frame: Any) -> None:
        if told.is_set() and number == signal.SIGINT:
            raise KeyboardInterrupt
        told.set()

    handlers = {signal.SIGTERM: tell, signal.SIGINT: tell}
    if hasattr(signal, "SIGUSR1"):                          # Windows has none
        handlers[signal.SIGUSR1] = lambda *_: asked.set()
    before = {s: signal.signal(s, handler) for s, handler in handlers.items()}
    try:
        yield told, asked
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


# ── what it says ──────────────────────────────────────────────────────────────────────────────────────────────────────
class _Lines:
    """The run's log, a line of JSON every so many steps, and what it says of itself, a line every ten seconds."""

    def __init__(self, log: Any, steps: int, start: int, say: Callable[[str], Any]) -> None:
        self.log, self.steps, self.start, self.say = log, steps, start, say
        self.every = max(1, steps // _LOG_POINTS)
        self.began = self.said = time.monotonic()
        self.sums: dict = {}                                 # {name: (its sum since the last line, how many it is of)}

    def add(self, step: int, value: Any, more: Optional[Mapping], optimizer: Any) -> None:
        """A step taken, and its loss."""
        for name, number in {**(more or {}), "loss": value}.items():
            total, count = self.sums.get(name, (0.0, 0))
            self.sums[name] = total + (number.detach() if hasattr(number, "detach") else number), count + 1
        now = time.monotonic()
        if step == self.start + 1:
            self.began = now                                # what the first makes ready says nothing of the others
        if step % self.every and step != self.steps:
            return
        self.finite(step)
        means = {name: float(total) / count for name, (total, count) in self.sums.items()}
        self.sums = {}
        taken = step - self.start - 1
        rate = taken / max(now - self.began, 1e-9) if taken else None
        own = {"step": step, "of": self.steps, "loss": means["loss"], "lr": float(optimizer.param_groups[0]["lr"]),
               "steps_s": rate and round(rate, 3), "at": round(time.time(), 1)}
        # JSON has no nan; and a run's own names are its own, whatever a loss calls what it logs
        line = {**own, **{name: mean if math.isfinite(mean) else None for name, mean in means.items()}, **own}
        self.log.write(json.dumps(line) + "\n")
        self.log.flush()
        if now - self.said >= _SAY_EVERY_S or step == self.steps or step == self.start + self.every:
            self.said = now
            left = f"  {_long((self.steps - step) / rate)} left" if rate and step < self.steps else ""
            self.say(f"step {step:,} of {self.steps:,}  loss {means['loss']:.4g}"
                     + (f"  {rate:.3g} steps/s{left}" if rate else ""))

    def finite(self, step: int, weights: Optional[Mapping] = None) -> None:
        """InvalidRequest where a loss since the last line, or one of `weights`, is no number: asked now and then and
        not at each step, which would have the GPU wait for the answer."""
        import torch

        total = float(self.sums.get("loss", (0.0, 0))[0])
        what = f"the loss is {total}"
        if math.isfinite(total):
            # a sum is a number where all it adds are, and takes no memory
            sums = [weight.detach().sum() for weight in (weights or {}).values()]
            if not sums or math.isfinite(float(torch.stack([one.to(sums[0]) for one in sums]).sum())):
                return
            what = next(f"{name} holds {float(one)}" for name, one in zip(weights, sums) if not math.isfinite(one))
        raise InvalidRequest(f"{what} by step {step:,}: lower the learning rate, or look at what the loss divides by")


def _many(n: int) -> str:
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return str(n)


def _long(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{round(seconds)} s" if seconds < 90 else f"{minutes} min" if minutes < 90 else f"{minutes / 60:.1f} h"
