# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy trained on its own observations and actions, on a machine that may be taken away at any time.

    from sequence_ai.engine import train
    from sequence_ai.engine.lerobot import Episodes

    data = Episodes("towels", hz=15, horizon=15)
    train.run(policy, data, loss="loss", optimizer="optimizer", steps=20_000, batch_size=64, out="towels-trained")

In one sentence: step k's batch is the same wherever it is made (Batches: its frames drawn from the seed and k) ->
the policy's own loss method is handed it, as its infer method is handed a batch, and its own optimizer takes the step,
or its own step method takes it, of as many batches as it likes (_own_step) -> now and then, and as the machine is told
to stop, the weights being trained, the optimizer and the random states are written whole -> the same call goes on from
there, to the weights an unbroken run ends with -> what training changed is written (engine.trained), and laid over the
policy where it serves.

WHY how often a checkpoint is written is worked out, not asked: too often spends the machine on writing, too seldom
loses what a taken machine had done. sqrt(2 x the time one takes x the time a machine lasts) loses least (Young, 1974),
and only the run knows how long its own takes: how long it stands still for one, as its disk goes on beside its steps.

Needs Python 3.10 or later, where the contract sequence_ai.base comes with sequence-ai, as engine.adapter does.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import random
import re
import signal
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ..errors import InvalidRequest, MissingPackage
from . import convert, lerobot, stack, trained
from .beside import Beside
from .cuda_graphs import modules_of
from .handed import OURS, WITH_HISTORY, Handed, by_key, columns_said, gaps, hand, kept_said
from .lerobot_check import IDLE_HOW, _and, idle_said, idle_start, with_numpy

__all__ = ["Batches", "Stopped", "interval", "needs", "not_finished", "run"]

CHECKPOINT = "checkpoint.pt"
STEP = "checkpoint.step"                # the step it was written after, for whoever keeps a copy of it to read
PART = "checkpoint-{}.pt"               # those of one that was handed on in parts, from 1 (_Checkpoint.hand_on)
HANDED = "checkpoint.handed"            # the step one was handed on after, once all of it was
PIPES = "SEQ_CHECKPOINT_PIPES"          # names the folder of the pipes that a machine which is to go takes it from
KEEPS_BROKEN = "SEQ_KEEPS_BROKEN"       # set where the machine keeps what a run had learned that its own code ended
LOG = "log.jsonl"
MACHINE_LASTS_S = 10 * 3600.0           # how long a machine that may be taken away lasts, about
SOONEST_S = 60.0                        # the least between two checkpoints
# the bytes of what a run had learned that are taken off its card, written and sent in a second, as measured of 39 GB:
# one that its own code ends leaves none that it is trained again to sooner
KEPT_A_SECOND = 140_000_000
_AHEAD = 3                              # how many batches are read before they are asked for
_LOG_POINTS = 1000                      # about how many lines of the log a run writes
_WARM = 5                               # the steps that make ready what the others go by, their batches read ahead
_SAY_EVERY_S = 10.0
_ANOTHER = "name another folder with --out"


class Stopped(KeyboardInterrupt):
    """The machine was told to stop: the run is written as far as it got, to be gone on with by the same call and
    served as it is."""


class Batches:
    """Every batch of a run in order, from `start` on: (observations, actions, mask, success), each made of frames drawn
    without repeating until all have been, in an order the seed alone decides."""

    def __init__(self, data: Any, batch_size: int, *, steps: Optional[int], seed: int = 0, start: int = 0,
                 threads: int = 0, listed: bool = False, among: Any = None, driven: bool = False,
                 columns: Iterable[str] = (), observation_chunk_len: Optional[int] = None,
                 observation_offsets: Optional[Sequence[int]] = None, action_chunk_start: int = 0) -> None:
        """`data`: what gives an example by its number (engine.lerobot's Episodes). `steps`: how many batches there are
        (None: no end of them). `threads`: how many read it ahead (0: each batch as it is asked for). `listed`: the
        observations as a list and not stacked. `among`: the numbers of the examples to draw from (None: all). `driven`:
        a batch holds its examples' intervention too, as a fifth. A padded `observation_offsets` window adds its
        mask after that and before the `columns`. `observation_chunk_len` requests a complete observation window."""
        self.data, self.batch_size, self.steps, self.seed = data, batch_size, steps, seed
        self.start, self.threads, self.listed, self.among, self.driven = start, threads, listed, among, driven
        self.columns, self.history = tuple(columns), observation_offsets is not None
        window = {
            **({"observation_chunk_len": observation_chunk_len} if observation_chunk_len is not None else {}),
            **({"observation_offsets": observation_offsets} if self.history else {}),
            **({"action_chunk_start": action_chunk_start} if action_chunk_start else {}),
        }
        self.example = partial(data.example, **window) if window else data.__getitem__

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
        numbers = itertools.count(self.start) if self.steps is None else range(self.start, self.steps)
        if not self.threads:
            for step in numbers:
                yield self._together([self.example(i) for i in self.frames(step)])
            return
        # threads and not processes: nearly all of an example is a picture decoded, which holds no lock of Python's
        reads, puts = ThreadPoolExecutor(self.threads, "read"), ThreadPoolExecutor(_AHEAD, "batch")
        ahead: deque = deque()
        try:
            for step in numbers:
                examples = [reads.submit(self.example, i) for i in self.frames(step)]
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
                np.stack([e["mask"] for e in examples]), np.array([e["success"] for e in examples]),
                *([np.stack([e["intervention"] for e in examples])] if self.driven else []),
                *([np.stack([e["observation_mask"] for e in examples])] if self.history else []),
                *(np.stack([e["columns"][name] for e in examples]) for name in self.columns))


class _Made(NamedTuple):
    """A batch as a loss is handed it: its observations, and what else it takes, by name."""

    observations: Any
    handed: dict


class _Near(Batches):
    """Batches made what a loss is handed by the threads that put them together, in memory that a GPU copies from by
    itself."""

    def __init__(self, near: Callable[[tuple], _Made], *args: Any, **how: Any) -> None:
        super().__init__(*args, **how)
        self.near = near

    def _together(self, examples: list) -> Any:
        import torch

        return _each_tensor(self.near(super()._together(examples)), torch.Tensor.pin_memory)


class _Card:
    """The GPU a loss takes its tensors on, and batches copied there in their own stream beside what it computes."""

    def __init__(self, device: Any) -> None:
        import torch

        self.device, self.beside, self.now = device, torch.cuda.Stream(device), torch.cuda.current_stream(device)

    def copied(self, batch: _Made) -> tuple:
        """The batch (_Near's) on the GPU, and what says when it is there; the batch as it is, and None, where the GPU
        has no room for two: its step copies it, and says so where there is none for one."""
        import torch

        try:
            with torch.cuda.stream(self.beside):
                return _each_tensor(batch, lambda t: t.to(self.device, non_blocking=True)), self.beside.record_event()
        except torch.cuda.OutOfMemoryError:
            return batch, None

    def given(self, batch: _Made, there: Any) -> _Made:
        """A batch as copied() returned it, for what is computed from now on, which waits until it is there."""
        if there is not None:
            self.now.wait_event(there)
            _each_tensor(batch, lambda t: t.record_stream(self.now))    # its memory is another's once all that is done
        return batch

    def mark(self) -> Any:
        """What says when the GPU has computed all it was given until now."""
        return self.now.record_event()


def _ahead(batches: Iterable, card: _Card, lines: _Lines) -> Iterator:
    """Each of `batches` on the GPU, copied there while the loss computes with the one before it: a copy that is asked
    for as it is needed has the GPU wait for it. Two are there at the most. How long the GPU waited for one that was not
    read yet is told to the run's log."""
    each, none, pool = iter(batches), object(), ThreadPoolExecutor(1, "copy")

    def one(read: threading.Event, computed: Any) -> Any:
        try:
            batch = next(each, none)
        finally:
            read.set()
        if batch is none:
            return none
        if computed is not None:                        # the step before the last, whose batch makes room for this one
            computed.synchronize()
        return card.copied(batch)

    try:
        read, computed = threading.Event(), None
        coming = pool.submit(one, read, None)
        while True:
            if not read.is_set():
                if computed is not None:                # until then the GPU computes the last step, and does not wait
                    computed.synchronize()
                asked = time.monotonic()
                read.wait()
                lines.waited += time.monotonic() - asked
            got = coming.result()
            if got is none:
                return
            read = threading.Event()
            coming = pool.submit(one, read, computed)
            yield card.given(*got)
            got, computed = None, card.mark()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _each_tensor(value: Any, do: Callable[[Any], Any]) -> Any:
    """`value` with what `do` returns of each tensor in it, at any depth of its dicts and lists, in its place."""
    import torch

    if isinstance(value, torch.Tensor):
        return do(value)
    if isinstance(value, dict):
        return {k: _each_tensor(v, do) for k, v in value.items()}
    if isinstance(value, _Made):
        return _Made(*(_each_tensor(v, do) for v in value))
    return type(value)(_each_tensor(v, do) for v in value) if isinstance(value, (list, tuple)) else value


def _waited(batches: Iterable, lines: _Lines) -> Iterator:
    """Each batch, how long it was waited for told to the run's log."""
    each, none = iter(batches), object()
    while True:
        asked = time.monotonic()
        batch = next(each, none)
        if batch is none:
            return
        lines.waited += time.monotonic() - asked
        yield batch


# ── what is learned ───────────────────────────────────────────────────────────────────────────────────────────────────
_WEIGHS = {"success", "intervention"}       # what a loss asks for to say itself what it learns: it is handed every step


def _what(learned: Any, horizon: int) -> str:
    """What a run learns of its data (lerobot.Learned), in a sentence, where that is not all of it."""
    if not learned.taken:
        return (f"{learned.failures} of {learned.failures + learned.whole} episodes are labelled a failure and left "
                "out: a loss that takes `success` is handed them too")
    chunk = f"a whole chunk ({_many_of(horizon, 'step')})"
    learns = f"learning {_many_of(learned.whole, 'episode')} whole and, of {learned.taken:,} a person took over, " + \
        (f"the {_many_of(learned.steps, 'step')} from which they drove {chunk}" if learned.steps else
         f"none: they never drove {chunk}")
    leaves = [f"{_many_of(learned.failures, 'episode')} labelled a failure"] * bool(learned.failures) + \
        [f"{_many_of(learned.short, 'time')} a person drove less than a chunk"] * bool(learned.steps and learned.short)
    return (learns + f"; left out: {' and '.join(leaves)}" * bool(leaves)
            + ". A loss that takes `success` or `intervention` is handed every step")


def _held_out(numbers: list, named: Sequence, episodes: int) -> str:
    """Which of a run's `episodes` are held out of it, by the `numbers` each dataset has them by (lerobot.numbered), in
    a sentence. `named`: what its user calls each."""
    several = len(numbers) > 1
    each = [", ".join(map(str, some)) + f" of {name}" * several for some, name in zip(numbers, named) if some]
    return (f"holding out {sum(map(len, numbers)):,} of {_many_of(episodes, 'episode')}, which it does not learn from: "
            f"{_and(each)}")


def _nothing(learned: Any, horizon: int) -> str:
    """Why a run has nothing to learn from."""
    if not learned.taken:
        return "every episode is labelled a failure: there is nothing to learn from"
    failed = f"{_many_of(learned.failures, 'episode')} {'is' if learned.failures == 1 else 'are'} labelled a failure"
    return (f"there is nothing to learn from: {f'{failed}, and ' * bool(learned.failures)}in the "
            f"{_many_of(learned.taken, 'episode')} a person took over they never drove a whole chunk "
            f"({_many_of(horizon, 'step')}). A loss that takes `intervention` is handed every step, and says itself "
            "what it learns")


def _many_of(n: int, what: str) -> str:
    return f"{n:,} {what}" + "s" * (n != 1)


def _processors() -> int:
    """How many of the machine's processors this process may use: more threads than those read a dataset slower."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def interval(takes_s: float) -> float:
    """How long to train between two checkpoints that each take `takes_s` seconds."""
    return max(SOONEST_S, math.sqrt(2 * takes_s * MACHINE_LASTS_S))


def needs(*packages: str) -> None:
    """MissingPackage, with the one command that installs them, where any of `packages` is not on this machine: torch,
    or one that `sequence-ai[train]` brings; or where its pyarrow does not load beside its numpy."""
    lacks = [name for name in packages if find_spec(name) is None]
    if lacks:
        raise MissingPackage(f"training needs {_and(lacks)}",
                             hint="pip install 'sequence-ai[train]'" + " torch" * ("torch" in lacks))
    if "pyarrow" in packages:
        with_numpy("training reads a dataset, parquet files, and")


def not_finished(out: str | os.PathLike) -> None:
    """InvalidRequest where a run can be neither begun in the folder `out` nor gone on with there: one ended in it, a
    file of another program's is where a run writes its own, or it is no folder to write in."""
    out = Path(out)
    there = next(p for p in (out, *out.absolute().parents) if p.exists())
    if not there.is_dir():
        raise InvalidRequest(f"{there} is a file: name a folder with --out")
    if not os.access(there, os.W_OK):
        raise InvalidRequest(f"{there} cannot be written in: {_ANOTHER}")
    left, log, wrote = _begins(out), out / LOG, trained.holds(out)
    if wrote and not left:
        raise InvalidRequest(f"{out} holds a finished run: {_ANOTHER}, or remove that one")
    if (out / trained.FILE).is_file() and not wrote:
        raise _not_ours(out / trained.FILE)
    if left:
        _checkpoint(out)
    if log.is_file():
        with open(log, "rb") as f:
            first = f.readline()
        if first and not re.match(rb'\{"step": \d+, "of": \d', first):
            raise _not_ours(log)


def held_out_in(out: str | os.PathLike) -> Optional[list]:
    """The episodes that the run in the folder `out` holds out, to be gone on with, as each of its datasets numbers them
    (lerobot.numbered); None where there is no such run, or it holds none out."""
    out = Path(out)
    return _checkpoint(out)["recipe"].get("held_out") if _begins(out) else None


def _not_ours(path: Path) -> InvalidRequest:
    return InvalidRequest(f"{path} is no file of a run's: {_ANOTHER}")


def run(policy: Any, data: Any, *, loss: str, optimizer: str, step: Optional[str] = None, steps: int, batch_size: int,
        lora: Optional[Mapping] = None, clip_norm: Optional[float] = None, skip_idle: Optional[bool] = None,
        observation_chunk_len: Optional[int] = None, observation_offsets: Optional[Sequence[int]] = None,
        action_chunk_start: int = 0,
        hold_out: Sequence[int] = (), out: str | os.PathLike, begin: Optional[str | os.PathLike] = None, seed: int = 0,
        threads: Optional[int] = None, about: Optional[Mapping] = None, say: Callable[[str], Any] = print) -> Path:
    """
    Train `policy`, an instance, on `data` (engine.lerobot's Episodes, or Together), and return the file of what
    changed, in `out`. An episode labelled a failure is left out, and what the policy did in one a person took over
    (Episodes.learned), unless the loss takes `success` or `intervention` and so says itself what it learns. A
    @seq.stats method of the policy is handed the statistics of what is learned first.

    `loss` and `optimizer`: the names of its methods. loss(observations, actions=...) returns the batch's loss, or
    (it, {name: number}), and any other argument of it is a column of `data` by that name (engine.handed);
    optimizer(weights) returns a torch optimizer, or several and their learning rate schedulers, a tuple. `step`: the
    name of the method by which the policy takes a step itself (_own_step); None: a step is one batch, its loss, and
    each optimizer once. `lora`: {"rank", "alpha", "on", "whole"} (engine.trained). `clip_norm`: the most the gradients'
    norm may be (None: any), which a step of the policy's own sees to itself. `begin`: the folder an earlier run wrote,
    to train on from there, with the statistics that one had. `skip_idle`: nothing is learned of an episode before its
    robot moves; None: all of it is, and it is said how many begin so. `hold_out`: the episodes nothing is learned of,
    by their places in `data` (lerobot.held_out).
    `threads`: how many read the data (None: one a processor).

    A run that was stopped goes on where its last checkpoint in `out` was written. InvalidRequest for one of another
    recipe or dataset; Stopped as the machine is told to stop (SIGTERM, Ctrl-C), once a checkpoint is written and then
    the file of what changed, whose `step` says how far it is. SIGUSR1 has a checkpoint written too, after the step it
    comes in, and the run goes on. SIGUSR2, where the machine names pipes for it (PIPES), has one handed on down those,
    after the step it comes in, and the run stop there: Stopped, and nothing else written. A run that its own code
    ends leaves the file of what changed too, by the last step it took, where the machine keeps that (KEEPS_BROKEN): its
    owner trains on from it once the code is another, as from no checkpoint. None where that is trained again sooner
    than it is kept (KEPT_A_SECOND).
    """
    needs("torch", "safetensors")
    import numpy as np
    import torch

    out = Path(out)
    not_finished(out)
    out.mkdir(parents=True, exist_ok=True)
    parameters, named = inspect.signature(getattr(policy, loss)).parameters, _named(data, about)
    fields = {} if observation_offsets is None else {"batch_fields": WITH_HISTORY}
    takes = hand(parameters.values(), f"{type(policy).__name__}.{loss}", data, named, **fields)
    asks = _WEIGHS & set(parameters)
    shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
    learned, waited = None if asks else data.learned(bool(skip_idle), **shift), int(data.idle.sum()) if skip_idle else 0
    frames = (~data.idle).nonzero()[0] if asks and skip_idle else None if learned is None else learned.frames
    kept = {}                                       # said of the run only where any are: another run's is as it was
    if len(hold_out):
        frames = np.arange(len(data)) if frames is None else frames
        frames = frames[~np.isin(data.episode[frames], hold_out)]
        kept = {"held_out": lerobot.numbered(data, hold_out)}
    among = None if frames is None or len(frames) == len(data) else frames
    if among is not None and not len(among):
        stands = skip_idle and (asks or len(data.learned(**shift).frames))
        raise InvalidRequest("the robot moves in no episode that is learned: there is nothing to learn from with "
                             "@loss(skip_idle_start=True)" if stands else _nothing(learned, data.horizon))
    if observation_chunk_len is not None:
        candidates = np.arange(len(data)) if among is None else among
        among = candidates[data.observations_fit(candidates, observation_chunk_len)]
        if not len(among):
            raise InvalidRequest(f"no training example has {observation_chunk_len:,} observations within its episode "
                                 "at the policy's rate")
    every = learned is None or not (learned.failures or learned.taken)      # none left out by what its labels say
    _seed(seed)
    profile = (about or {}).get("robot_io")
    new_contract = profile is not None and callable(getattr(policy, "use_robot_io", None))
    from . import robot_io

    if new_contract:
        profile = robot_io.statistics(data, profile, among, **shift)
        trained.hand_robot_io(policy, profile)
    stats = None
    if trained.takes_stats(policy):
        stats = (trained.stats_of(begin) if begin is not None and profile is None else None) or \
            lerobot.stats(data, among, **shift)
        trained.hand_stats(policy, stats)
    weights = trained.trainable(policy, lora)
    if begin is not None:
        trained.begin(begin, policy, weights)
    optimizers, schedules = _optimizers(policy, optimizer, weights, steps)
    window = {
        **({"observation_chunk_len": observation_chunk_len} if observation_chunk_len is not None else {}),
        **({"observation_offsets": tuple(observation_offsets)} if observation_offsets is not None else {}),
        **shift,
    }
    recipe = {**{k: v for k, v in (about or {}).items() if k != "datasets"},    # a dataset is told by what is in it
              "steps": steps, "batch_size": batch_size, "seed": seed, "lora": dict(lora) if lora else None,
              "clip_norm": clip_norm, "dataset": data.fingerprint(),
              "episodes": "all" if every else "successes" if not learned.taken else
              "successes, and where a person took over what they drove",
              **({"skip_idle_start": True} if skip_idle else {}), **kept,
              **window,
              "model": {n: list(t.shape) for n, t in weights.items()},
              "begin": None if begin is None else trained.prints(weights),
              "loss": _source(policy, loss),
              # what an optimizer was made with is in its state, which a checkpoint puts back over a new one's
              "optimizer": [_source(policy, optimizer), [_made_with(o) for o in optimizers]],
              **({"step": _source(policy, step) or step} if step else {})}
    # what the recipe's hashes are of, to say what of them was changed
    marked = getattr(getattr(type(policy), loss), "__seq_loss__", None) or {}
    of = {"datasets": list((about or {}).get("datasets") or ()), "hz": getattr(data, "hz", None),
          "horizon": data.horizon, "action_chunk_len": marked.get("action_chunk_len"),
          **({"columns": list(takes.columns)} if takes.columns else {}),
          "loss": _source(policy, loss, marks=False), "optimizer": _source(policy, optimizer, marks=False),
          **({"step": step} if step else {})}
    beside = Beside(policy, step, say) if step else None
    if step:
        weights.counts = {n: t._version for n, t in trained.tensors_of(policy).items() if n not in weights}
    saved = _Checkpoint(out, recipe, of, weights, policy, optimizers, schedules)
    start, own = saved.read(lambda there: _changed(there["recipe"], recipe, there.get("of"), of, data, loss, optimizer))
    _cut(out / LOG, start)
    if start:
        say(f"going on from step {start:,} of {steps:,}")
    call, listed, near, card = _loss_of(policy, loss, takes, **fields)
    count, pairs = sum(t.numel() for t in weights.values()), sum(n.endswith(".lora_A") for n in weights)
    say(f"training {_many(count)} numbers in {len(weights)} weights"
        + (f" (LoRA of rank {lora['rank']} on {pairs} layers)" if lora else "")
        + f" on {len(data) if among is None else len(among):,} frames, {steps:,} steps of {batch_size}")
    if takes.columns:
        for line in (columns_said(takes, named), *gaps(data, among, named, **shift)):
            say(line)
    for line in kept_said(parameters.values(), data, **fields):
        say(line)
    if not every:
        say(_what(learned, data.horizon))
    if waited:
        say(f"left out: {_many_of(waited, 'step')} before the robot moves, at the start of "
            f"{int((data.waits_s > 0).sum()):,} of {_many_of(len(data.waits_s), 'episode')}")
    elif skip_idle is None and (stand := idle_said(idle_start(data.waits_s), len(data.waits_s))):
        say(f"{stand}: {IDLE_HOW}")
    if kept:
        say(_held_out(kept["held_out"], named, data.episodes))

    def leave(**more: Any) -> Path:
        saved.written()                                     # first: until then it holds three times as much in memory
        return trained.save(policy, weights, out, {**(about or {}), **kept, "steps": steps, "batch_size": batch_size,
                                                   **({"robot_io": profile} if profile is not None else {}),
                                                   **more}, stats)

    roots = list(modules_of(policy).values())
    was = [(m, m.training) for root in roots for m in root.modules()]
    for root in roots:
        root.train()
    if own:                                                 # after that: its steps may have had some answer as served
        beside.put(own["beside"])
    computing = _computing(policy, weights)
    # how many batches a step of the policy's own takes nobody knows before it has
    again = step is not None or (steps - start) * batch_size > (len(data) if among is None else len(among))
    size = sum(t.numel() * t.element_size() for t in weights.values())
    checkpoint = 3 * size                                   # Adam's holds two more of each
    if step:                                                # and those its steps may move, a target network
        rest = (t for n, t in trained.tensors_of(policy).items() if n not in weights)
        checkpoint += sum(t.numel() * t.element_size() for t in rest)
    trains = list(weights.values())

    def look(value: Any) -> None:
        """InvalidRequest where a loss reaches a weight that is not trained: asked of those of the first step."""
        other = _reached(value, weights) if lora is None else None
        if other is not None:
            raise _not_trained(policy, other, f"{type(policy).__name__}.{loss} is computed with")

    def one_batch(n: int, batches: Iterator) -> tuple:
        """Step `n` of a policy that writes none of its own: (its loss, what else to log)."""
        batch = next(batches)
        with computing():
            value, more = call(batch)
        if n == start + 1:
            look(value)
        value.backward()
        if n == start + 1:
            _say_idle(policy, weights, optimizers, say)
        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(trains, clip_norm)
        for one in optimizers:
            one.step()
        return value, more

    pipes, whole = os.environ.get(PIPES), [start]           # the last step it took all of
    began: list = []                                        # when it had taken its first

    @contextlib.contextmanager
    def left_where_it_breaks() -> Iterator[None]:
        try:
            yield
        except Exception:
            if os.environ.get(KEEPS_BROKEN) and whole[-1] and (
                    start or (time.monotonic() - began[0]) * KEPT_A_SECOND >= size):
                with contextlib.suppress(Exception):        # what broke it is what is said
                    _all_numbers(whole[-1], weights)
                    leave(step=whole[-1])
                    lines.last(whole[-1], optimizers[0])
            raise

    with _told(bool(pipes)) as (told, asked, goes), open(out / LOG, "a") as log, \
            lerobot._keeping(lerobot._room(checkpoint) if again else 0), \
            robot_io.shrinking(policy, data, profile if new_contract else None), \
            _own_step(policy, step, loss, optimizers, weights, computing, look, start + 1, say) if step else \
            contextlib.nullcontext(one_batch) as take, left_where_it_breaks():
        lines = _Lines(log, steps, start, say)
        taken = own.get("batches", start)
        how = {"steps": None if step else steps, "seed": seed, "start": taken, "listed": listed, "among": among,
               "driven": "intervention" in asks, "columns": takes.columns,
               "threads": _processors() if threads is None else threads, **window}
        batches = _waited(Batches(data, batch_size, **how), lines) if card is None else \
            _ahead(_Near(near, data, batch_size, **how), _Card(card), lines)
        taking = _Taken(batches, call.named, taken) if step else batches
        for n in range(start + 1, steps + 1):
            try:
                value, more = take(n, taking)
            except torch.cuda.OutOfMemoryError:
                raise InvalidRequest(f"a batch of {batch_size} does not fit the GPU's {_memory(trains[0])}: lower "
                                     "batch_size in @loss, or train on a GPU with more memory") from None
            whole[-1] = n
            if n == start + 1:
                began.append(time.monotonic())
            lines.add(n, value, more, optimizers[0])        # before the next step's learning rate is set
            value = more = None                             # and what they were computed from, before the next step's
            for one in schedules:
                one.step()
            for weight in trains:
                weight.grad = None
            if step:
                beside.glance()
            stop = told.is_set() and n < steps
            of_step = step and (lambda: {"batches": taking.count, "beside": beside.changed()})
            if goes.is_set() and n < steps:
                lines.finite(n, weights)
                saved.hand_on(n, sorted(Path(pipes).iterdir()), of_step)
                raise Stopped(f"stopped at step {n:,} of {steps:,}, its checkpoint handed on and not written in {out}")
            if stop or asked.is_set() or saved.due():
                asked.clear()
                with lines.between_steps():
                    lines.finite(n, weights)                # a checkpoint a run cannot go on from is never written
                    saved.write(n, wait=stop, of_step=of_step)
            if stop:
                leave(step=n)                               # after it: the checkpoint is what cannot be made again
                raise Stopped(f"stopped at step {n:,} of {steps:,}, written in {out}")
        batches.close()                                     # those read ahead for a step there is none of
        lines.finite(steps, weights)
    for module, training in was:
        module.training = training
    path = leave()
    if new_contract and profile.get("cameras"):
        try:
            robot_io.save_samples(data, among, out)
        except (InvalidRequest, ImportError, OSError, ValueError) as exc:
            say(f"its trained weights were saved, but its camera examples could not be made ({type(exc).__name__})")
    saved.remove()
    return path


def _named(data: Any, about: Optional[Mapping]) -> list:
    """What its user calls each dataset of a run."""
    parts = getattr(data, "parts", [data])
    return list((about or {}).get("datasets") or [getattr(part, "folder", "") for part in parts])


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
                              "where the policy is built, or, with a LoRA, name it in @lora(whole=...)")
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


def _source(policy: Any, name: str, *, marks: bool = True) -> Optional[str]:
    """A method's own code, as a few characters: a run is gone on with by the code it was begun with. `marks`: with its
    decorators, whose numbers the recipe has by their names too."""
    try:
        code = inspect.getsource(getattr(type(policy), name))
    except (OSError, TypeError):                            # typed into an interpreter: it has no file
        return None
    own = None if marks else re.search(r"^[ \t]*(async[ \t]+)?def[ \t]", code, re.MULTILINE)
    return hashlib.sha256(code[own.start() if own else 0:].encode()).hexdigest()[:16]


def _made_with(optimizer: Any) -> str:
    """An optimizer's kind and its numbers, a group at a time."""
    return repr([type(optimizer).__name__, *({k: len(v) if k == "params" else v for k, v in sorted(group.items())}
                                             for group in optimizer.param_groups)])


def _say_idle(policy: Any, weights: Mapping, optimizers: list, say: Callable[[str], Any], own: bool = False) -> None:
    """Which weights no step changes, said once: named to be trained and not, they would be found out on the robot. Not
    those `policy.loss_never_reaches` names, a regular expression: its author's own training leaves them as they are.
    `own`: a step of the policy's own was taken, which may have let go of its gradients, or train the others next."""
    held = {id(p) for o in optimizers for group in o.param_groups for p in group["params"]}
    known = getattr(policy, "loss_never_reaches", None)
    left = [n for n, t in weights.items() if t.grad is None and not own and not (known and re.search(known, n))]
    for idle, why in ((left, "the loss does not reach"),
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


def _loss_of(policy: Any, name: str, how: Optional[Handed] = None, *, batch_fields: Sequence[str] = OURS) -> tuple:
    """(a batch -> (its loss, what else to log), whether it takes the batch's observations as a list, a batch -> what
    the loss is handed of it but on the CPU, the GPU that is to be copied to: None where it takes no tensors on one), by
    the policy's method `name`: the observations whole to its first argument, or by name to a method that takes two or
    more, and the actions, the mask, the success, the intervention and the columns of its data as it takes them (`how`,
    as hand() told; None: by its arguments alone, of which none is a column)."""
    import torch

    from sequence_ai.base.by_name import takes_by_name

    method, what = getattr(policy, name), f"{type(policy).__name__}.{name}"
    params = inspect.signature(method).parameters
    columns, by_name = how or ((), takes_by_name(params.values(), frozenset(batch_fields)))
    every = any(p.kind is p.VAR_KEYWORD for p in params.values())
    # in a batch's own order (Batches._together); one of **kwargs may hand on what it is handed, to what knows the first
    # three alone
    given = (*(k for k in batch_fields if k in params or k != "intervention"), *columns)
    takes = {k for k in given if k in params or every}
    own = _listed(policy)
    tensors = convert.Conversions(tensors=True, batch=False) if convert.wants_tensors(method) else None
    # the names by which it is handed what it takes by its place: the observations whole, or those before a `/`
    placed = by_name.positional if by_name is not None else [p.name for p in params.values()
                                                             if p.kind not in (p.KEYWORD_ONLY, p.VAR_KEYWORD)][:1]
    device = next((p.device for root in modules_of(policy).values() for p in root.parameters()), torch.device("cpu"))
    # observations go to the GPU torch is set to; where the weights are on another, each part goes to its own as before
    ahead = tensors is not None and device.type == "cuda" and device.index == torch.cuda.current_device()
    card, on_cpu = device if ahead else None, tensors and tensors._near()

    def made(batch: tuple, tensors: Any = tensors) -> _Made:
        observations, *rest = batch
        if tensors is not None:                             # each alone and then together, as where the policy serves
            observations = [tensors.observation(one, alone=False) for one in observations]
            observations = observations if own else stack.stack(observations)
        return _Made(observations, {k: torch.from_numpy(v) for k, v in zip(given, rest) if k in takes})

    def near(batch: tuple) -> _Made:
        return made(batch, on_cpu)

    def handed_of(batch: tuple) -> tuple:
        observations, handed = batch if isinstance(batch, _Made) else made(batch)
        if card is not None:                                # what had no room there ahead
            observations = _each_tensor(observations, lambda t: t.to(card))
        handed = {k: v.to(device, non_blocking=True) for k, v in handed.items()}
        args, kwargs = ([observations], {}) if by_name is None else by_key(by_name, observations, what)
        return args, {**kwargs, **handed}

    def call(batch: tuple) -> tuple:
        args, kwargs = handed_of(batch)
        return _loss_said(what, method(*args, **kwargs))

    def named(batch: tuple) -> dict:
        """What the loss is handed of a batch, by its own names: loss(**named(batch))."""
        args, kwargs = handed_of(batch)
        return {**dict(zip(placed, args)), **kwargs}

    call.named = named
    return call, own or tensors is not None, near, card


def _loss_said(what: str, answered: Any) -> tuple:
    """(the loss, what else to log) of what `what`, a loss, returned. InvalidRequest for anything else."""
    import torch

    value, more = _apart(answered)
    if not isinstance(value, torch.Tensor) or value.numel() != 1 or not value.requires_grad:
        alone = isinstance(value, torch.Tensor) and value.numel() == 1
        raise InvalidRequest(f"{what} returned {_said(value)}{' that takes no gradient' if alone else ''}: a loss "
                             "is one number, the torch tensor the weights' gradients come from, or a tuple of it "
                             "and more to log, (it, {name: number})")
    return value.reshape(()), _to_log(what, more)


def _apart(answered: Any) -> tuple:
    return answered if isinstance(answered, tuple) and len(answered) == 2 else (answered, None)


def _to_log(what: str, more: Any) -> Any:
    """What `what` returned beside its loss, to log. InvalidRequest for what is no {name: number}."""
    wrong = [_said(more)] if not isinstance(more, (Mapping, type(None))) else \
        [f"{_said(v)} as {name!r}" for name, v in (more or {}).items() if not _one(v)]
    if wrong:
        raise InvalidRequest(f"{what} returned {wrong[0]} beside its loss: more to log is {{name: number}}")
    return more


# ── a step of the policy's own ────────────────────────────────────────────────────────────────────────────────────────
class _Taken:
    """A run's batches as a step of the policy's own takes them, next(batches): each what its loss takes, by its names.
    `count`: how many the run has taken, its steps' own number of them."""

    def __init__(self, batches: Iterator, named: Callable[[Any], dict], count: int) -> None:
        self.batches, self.named, self.count = batches, named, count

    def __iter__(self) -> Iterator:
        raise InvalidRequest("a step's batches do not end, and a `for` over them would not either: take as many as it "
                             "needs, each by next(batches)")

    def __next__(self) -> dict:
        batch = self.named(next(self.batches))
        self.count += 1
        return batch


@contextlib.contextmanager
def _own_step(policy: Any, name: str, loss: str, optimizers: list, weights: Mapping, computing: Callable[[], Any],
              look: Callable[[Any], None], first: int, say: Callable[[str], Any]) -> Iterator[Callable]:
    """
    How the policy's own method `name` takes a step of a run whose first is `first`: (which one, its batches) -> (its
    loss, what else to log). It is handed the batches (_Taken), and as it takes them by name `optimizers`, the one or a
    tuple of them, and `n`, which step it is.

    While this lasts its loss, which it calls as self.loss(**next(batches)), is called as a run calls it: computed in
    the precision the policy runs in (`computing`), with the backward pass outside of that, and held to what a loss
    returns. `look` is handed each one of the first step.
    """
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    step, its = getattr(policy, name), getattr(policy, loss)
    what, whose = f"{type(policy).__name__}.{name}", f"{type(policy).__name__}.{loss}"
    asks = inspect.signature(step).parameters.values()
    takes = {k for k in ("optimizers", "n") if any(p.name == k or p.kind is p.VAR_KEYWORD for p in asks)}
    # what a batch holds by a name and its loss takes by its place alone
    first_of, *others = inspect.signature(its).parameters.values()
    placed = [p.name for p in (first_of, *others) if p.kind is p.POSITIONAL_ONLY]
    placed = placed or [first_of.name] * (first_of.kind is first_of.VAR_POSITIONAL)
    given = optimizers[0] if len(optimizers) == 1 else tuple(optimizers)
    # each of theirs, and those they have to step themselves: a Lookahead's, a SAM's
    known = {id(one) for ours in optimizers for one in (ours, *vars(ours).values())
             if isinstance(one, torch.optim.Optimizer)}
    at, stepped, inside, held, was = first, [], [], vars(policy), vars(policy).get(loss)

    @functools.wraps(its)
    def computed(*args: Any, **kwargs: Any) -> Any:
        args = (*args, *(kwargs.pop(k) for k in placed[len(args):] if k in kwargs))
        with computing():
            answered = its(*args, **kwargs)
        if torch.is_grad_enabled():                         # one it asks for under no_grad is measured, and not learned
            value, _ = _loss_said(whose, answered)
            if at == first:
                look(value)
        return answered

    def take(n: int, batches: _Taken) -> tuple:
        nonlocal at
        at = n
        stepped.clear()
        answered = step(batches, **{k: v for k, v in (("optimizers", given), ("n", n)) if k in takes})
        value, more = _apart(answered)
        if not _one(value):
            raise InvalidRequest(f"{what} returned {_said(value)}: a step returns its loss, one number, or a tuple of "
                                 "it and more to log, (it, {name: number})")
        if n == first:
            _say_idle(policy, weights, optimizers, say, own=True)
        if not stepped and not warned and any(weight.grad is not None for weight in weights.values()):
            warned.append(n)
            say(f"step {n:,} took no step of an optimizer, and its gradients are let go of, as each step's are: to add "
                f"up several batches, take them all in one {name}()")
        return value, _to_log(what, more)

    def steps(one: Any, *_: Any) -> None:
        if id(one) in known:
            inside.append(one)
        elif not inside:                                    # and not one that an optimizer of theirs made as it stepped
            raise InvalidRequest(f"{name}() steps an optimizer, {type(one).__name__}, that the policy's @optimizer "
                                 "method did not return: return it there too, or a run that was stopped would go on "
                                 "without its state")

    def took(one: Any, *_: Any) -> None:
        if inside and one is inside[-1]:
            stepped.append(inside.pop())

    warned: list = []
    hooks = [register_optimizer_step_pre_hook(steps), register_optimizer_step_post_hook(took)]
    held[loss] = computed
    try:
        yield take
    finally:
        del held[loss]
        if was is not None:                                 # one of the instance's own
            held[loss] = was
        for hook in hooks:
            hook.remove()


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

    def __init__(self, out: Path, recipe: dict, of: dict, weights: trained.Trained, policy: Any, optimizers: list,
                 schedules: list) -> None:
        self.path, self.recipe, self.of, self.weights, self.policy = out / CHECKPOINT, recipe, of, weights, policy
        self.part = self.path.with_suffix(".part")          # what is being written, until it is whole
        self.optimizers, self.schedules = optimizers, schedules
        self.next, self.thread, self.failed = time.monotonic() + SOONEST_S, None, None
        self.reads = False                                  # whether what this run writes has been read back
        # a machine that names pipes asks for each one that it keeps elsewhere, and what is on its disk goes with it
        self.asked_for = bool(os.environ.get(PIPES))

    def read(self, changed: Callable[[Mapping], str]) -> tuple[int, dict]:
        """Everything as the last checkpoint has it: (the step it was written after, 0 where there is none; what write()
        was handed of a step of the policy's own). InvalidRequest for one of another recipe, saying what `changed` says
        of it."""
        import numpy as np
        import torch

        if not _begins(self.path.parent):
            return 0, {}
        held = _checkpoint(self.path.parent)
        if _unlike(held["recipe"], self.recipe):
            raise InvalidRequest(f"{self.path.parent} holds a run that differs in {changed(held)}: {_ANOTHER}, or "
                                 "remove that one")
        others = trained.others(held["over"], self.weights.over)
        if others:
            raise InvalidRequest(f"{self.path.parent} was begun from other weights than these ({others}): {_ANOTHER}, "
                                 "or remove that one")
        trained.put(self.policy, held["tensors"], as_it_was=True)
        for one, state in zip(self.optimizers, held["optimizers"]):
            made = [dict(group) for group in one.param_groups]
            one.load_state_dict(state)
            for group, new in zip(one.param_groups, made):    # what only this release of its library says (_made_alike)
                group.update({name: value for name, value in new.items() if name not in group})
        for one, state in zip(self.schedules, held["schedulers"]):
            one.load_state_dict(state)
        states = held["random"]
        random.setstate((states["python"][0], tuple(states["python"][1]), states["python"][2]))
        np.random.set_state(("MT19937", np.array(states["numpy"][0], dtype=np.uint32), *states["numpy"][1:]))
        torch.set_rng_state(states["torch"])
        if states["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["cuda"])
        if states["mps"] is not None and torch.backends.mps.is_available():
            torch.mps.set_rng_state(states["mps"])
        return int(held["step"]), {name: held[name] for name in ("batches", "beside") if name in held}

    def due(self) -> bool:
        """Whether it is time for a checkpoint, the last one written. Raises what kept the last from being written."""
        if self.failed is not None:
            raise self.failed
        return time.monotonic() >= self.next

    def write(self, step: int, *, wait: bool, of_step: Optional[Callable[[], dict]] = None) -> None:
        """The run as it is after `step`: taken now, and written now (`wait`) or while the run goes on. `of_step`: what
        gives, of a policy that takes its own, how many `batches` they took and what they keep `beside` its modules."""
        import torch

        self.written()
        began, self.failed = time.monotonic(), None
        held = self._held(step, of_step, _on_cpu)
        stood = time.monotonic() - began                    # the run's own time over it: the disk's goes by beside that

        def put() -> None:
            try:
                with open(self.part, "wb") as f:
                    torch.save(held, f)
                    f.flush()
                    os.fsync(f.fileno())
                if not self.reads:                          # what it could not go on with is said while it still runs
                    _load(self.part)
                    self.reads = True
                os.replace(self.part, self.path)
                self.path.with_name(STEP).write_text(str(step))     # after it: never a step it has not got to
                self._let_go_of_parts()
                now = time.monotonic()
                self.next = now + interval(now - began if self.asked_for else stood)
            except Exception as exc:                        # raised where the run is: this may be a thread of its own
                with contextlib.suppress(OSError):
                    self.part.unlink()                      # first: once it is raised, the run has left its folder
                self.failed = exc if isinstance(exc, OSError) else self._refused(held) or exc

        if wait:
            put()
            if self.failed is not None:
                raise self.failed
            return
        self.next = math.inf                                # not until this one is written
        self.thread = threading.Thread(target=put, name="checkpoint")
        self.thread.start()

    def _held(self, step: int, of_step: Optional[Callable[[], dict]], taken: Callable[[Any], Any]) -> dict:
        """All that a run goes on with after `step`, its tensors as `taken` gives each."""
        import numpy as np
        import torch

        name, keys, *rest = np.random.get_state()
        python = random.getstate()
        return {"step": step, **(of_step() if of_step else {}), "recipe": taken(self.recipe), "of": self.of,
                "over": self.weights.over, "tensors": taken(trained.changed(self.policy, self.weights)),
                "optimizers": [taken(one.state_dict()) for one in self.optimizers],
                "schedulers": [taken(one.state_dict()) for one in self.schedules],
                "random": {"python": [python[0], list(python[1]), python[2]], "numpy": [keys.tolist(), *rest],
                           "torch": torch.get_rng_state(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                           "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None}}

    def hand_on(self, step: int, to: Sequence[Path], of_step: Optional[Callable[[], dict]] = None) -> None:
        """The run as it is after `step`, down `to`, a part each and all at once, for a machine that has no time to put
        it on a disk first: straight from where its weights are, which nothing may move meanwhile, and with no copy made
        of them. What write() began before goes on beside it, not waited for. Stopped where not all of it was taken: the
        run goes on elsewhere, from one before."""
        import torch

        parts = _in_parts(self._held(step, of_step, functools.partial(_on_cpu, copy=False)), len(to))
        failed: list = []

        def put(part: dict, path: Path) -> None:
            try:
                with open(path, "wb") as f:
                    torch.save(part, f)
            except BaseException as exc:                    # whoever takes it left, or it cannot be written: said below
                failed.append(exc)

        # a sum of every byte, which takes longer than sending them; who takes them sums them too
        sums = getattr(torch.serialization, "set_crc32_options", None)
        if sums:
            sums(False)
        threads = [threading.Thread(target=put, args=each, name="hand on") for each in zip(parts, to)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failed:
            raise Stopped(f"stopped at step {step:,}, its checkpoint in {self.path.parent} not taken whole: "
                          f"{type(failed[0]).__name__}")
        self.path.with_name(HANDED).write_text(str(step))   # after them: who took them had them all

    def _let_go_of_parts(self) -> None:
        for path in self.path.parent.glob(PART.format("*")):
            path.unlink(missing_ok=True)

    def written(self) -> None:
        """Once what write() began while the run went on is written, or could not be."""
        if self.thread is not None:
            self.thread.join()

    def remove(self) -> None:
        """None kept: the run is over."""
        self.written()
        for path in (self.path, self.part, self.path.with_name(STEP)):
            path.unlink(missing_ok=True)
        self._let_go_of_parts()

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


def _unlike(there: Mapping, here: Mapping) -> set:
    """The keys by which two recipes are not the same."""
    return {k for k in {*there, *here} if there.get(k) != here.get(k)
            and not (k == "optimizer" and _made_alike(there.get(k), here.get(k)))}


def _made_alike(there: Any, here: Any) -> bool:
    """Whether two recipes' optimizers are by the same code of the same numbers, but for those that only one of them
    says: another release of torch, of which nobody changed anything (an AdamW has decoupled_weight_decay since 2.7)."""
    try:
        (code, made), (mine, making) = there, here
        ones = [(ast.literal_eval(a), ast.literal_eval(b)) for a, b in zip(made, making)]
    except (TypeError, ValueError, SyntaxError):            # none there, or a number that is a tensor
        return False
    return code == mine and len(made) == len(making) and all(
        kind == other and len(groups) == len(others)
        and all(a[k] == b[k] for a, b in zip(groups, others) for k in a.keys() & b.keys())
        for (kind, *groups), (other, *others) in ones)


def _changed(there: Mapping, here: Mapping, was: Optional[Mapping], now: Mapping, data: Any, loss: str,
             optimizer: str) -> str:
    """What was changed since the run of the recipe `there` was begun, each thing by the name its user writes it by and
    as it is in both. What only follows from another - a learning rate from the steps, the model from its LoRA - is not
    named. `was` and `now`: what the hashes of each are of (run); None for a run that an earlier version began."""
    other, said, earlier, was = _unlike(there, here), [], was is None, was or now
    took, takes = was.get("columns") or [], now.get("columns") or []

    def both(name: str, a: Any, b: Any) -> None:
        values = f" ({_short(a)} there, {_short(b)} here)"
        said.append(name + values * (len(values) < 200))

    def holds(flag: str, names: Iterable) -> None:
        said.append(f"what {' '.join([flag, *names])} holds")

    if "policy" in other:
        both("policy", there.get("policy"), here.get("policy"))
        return said[0]
    if "dataset" in other and earlier:
        said.append("--dataset")
    elif "dataset" in other and data.fingerprint(hz=was["hz"], horizon=was["horizon"], **(
            {"columns": took} if took != takes else {})) != there["dataset"]:
        if was["datasets"] != now["datasets"]:
            both("--dataset", was["datasets"], now["datasets"])
        elif not {"arm", "cameras", "task"} & other:        # it is read as another through another of any
            holds("--dataset", now["datasets"])
    if "weights" in other:
        a, b = there.get("weights") or [], here.get("weights") or []
        # --weights takes folders: a URI is the class's own
        both("weights=" if all("://" in one for one in {*a} ^ {*b}) else "--weights", a, b)
    elif "begin" in other:
        holds("--weights", here.get("weights") or ())
    if "arm" in other:
        a, b = ((recipe.get("arm") or {}).get("name") for recipe in (there, here))
        both("--arm", a, b) if a != b else holds("--arm", [a])
    if "cameras" in other:
        both("--camera", there.get("cameras"), here.get("cameras"))
    if "task" in other:
        both("--task", there.get("task"), here.get("task"))
    if was["hz"] != now["hz"]:
        both("hz=", was["hz"], now["hz"])
    if was["action_chunk_len"] != now["action_chunk_len"]:
        both("action_chunk_len=", was["action_chunk_len"], now["action_chunk_len"])
    elif was["horizon"] != now["horizon"]:
        both("action_chunk_valid_len=", was["horizon"], now["horizon"])
    for name in ("steps", "batch_size", "clip_norm", "seed", "skip_idle_start", "observation_chunk_len",
                 "observation_offsets", "action_chunk_start"):
        if name in other:                               # a tuple as it is written
            both(f"{name}=", *(str(v) if isinstance(v, tuple) else v for v in (there.get(name), here.get(name))))
    kept, keeps = (sum(map(len, recipe.get("held_out") or ())) or None for recipe in (there, here))
    if kept != keeps:
        both("--hold-out", kept, keeps)
    if "lora" in other and there["lora"] and here["lora"]:
        a, b = ({**one, "alpha": None if one.get("alpha") == one["rank"] else one.get("alpha")}
                for one in (there["lora"], here["lora"]))   # where nobody says one it is the rank
        for name in (k for k in b if a.get(k) != b[k]):
            both(f"@lora's {name}=", there["lora"].get(name), here["lora"].get(name))
    elif "lora" in other:
        both("@lora", there["lora"], here["lora"])
    if "loss" in other and (was["loss"] != now["loss"] or earlier and not {"steps", "batch_size", "lora"} & other):
        said.append(f"{loss}()")
    if "optimizer" in other:
        (code, made), (mine, making) = there["optimizer"], here["optimizer"]
        written = was["optimizer"] != now["optimizer"] or earlier and code != mine and "clip_norm" not in other
        if written or made != making and not {"steps", "lora", "model", "weights", "begin"} & other:
            said.append(f"{optimizer}()")
    if "step" in other:
        said.append(f"{now.get('step') or was.get('step')}()")
    if "model" in other and not {"lora", "weights"} & other:
        said.append("the shape of its model")
    if "episodes" in other and not {"dataset", "arm", "loss"} & other:
        both("the steps it learns", repr(there.get("episodes")), repr(here.get("episodes")))
    # nothing but how the lines above a method are written, which are of its code
    return _and(said or [{"loss": f"{loss}()", "optimizer": f"{optimizer}()"}.get(k, k) for k in sorted(other)])


def _short(value: Any) -> str:
    if isinstance(value, Mapping):
        value = [f"{k}={_short(v)}" for k, v in value.items() if v is not None]
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) or "none"
    return "none" if value is None else f"{value:g}" if isinstance(value, float) else str(value)


def _begins(out: Path) -> Optional[Path]:
    """The file that the checkpoint in `out` begins with, all of it or the first of its parts; None for none."""
    return next((path for path in (out / CHECKPOINT, out / PART.format(1)) if path.is_file()), None)


def _checkpoint(out: Path) -> dict:
    """The checkpoint in `out`. InvalidRequest for a file that is broken, or of another program's."""
    def broken(path: Path, why: str) -> InvalidRequest:
        return InvalidRequest(f"{path} cannot be read ({why}): {_ANOTHER}, or remove it, and the run begins again")

    def read(path: Path) -> Any:
        try:
            return _load(path)
        except Exception as exc:
            raise broken(path, f"{type(exc).__name__}: {exc}".splitlines()[0]) from exc

    path = _begins(out) or out / CHECKPOINT
    held = read(path)
    if not isinstance(held, dict) or "recipe" not in held:
        raise _not_ours(path)
    if "elsewhere" in held:
        here = [held["here"]]
        for path in (out / PART.format(n) for n in range(2, held["parts"] + 1)):
            other = read(path)
            if not isinstance(other, dict) or other.get("one_of") != held["one_of"]:
                raise broken(path, "it is a part of another checkpoint")
            here.append(other["here"])
        _together(held, here)
    return held


_LARGE = 1 << 16                        # the bytes from which on a tensor goes to whichever part has the fewest


def _in_parts(held: dict, count: int) -> list[dict]:
    """`held` as `count` files hold it between them, about as many bytes in each: its tensors shared out (`here`), and
    in the first the rest of it too, with where each of them was (`elsewhere`: the keys that lead to it, and whose
    `here` it is the next of)."""
    import torch

    found: list = []

    def without(value: Any, at: tuple) -> Any:
        if isinstance(value, torch.Tensor) and value.numel() * value.element_size() >= _LARGE:
            found.append((at, value))
            return None
        if isinstance(value, dict):
            return type(value)({k: without(v, (*at, k)) for k, v in value.items()})
        return [without(v, (*at, i)) for i, v in enumerate(value)] if type(value) is list else value

    mark, first = {"one_of": uuid.uuid4().hex, "parts": count}, without(held, ())
    parts: list = [{**mark, "here": []} for _ in range(count)]
    holds, elsewhere = [0] * count, []
    for at, tensor in sorted(found, key=lambda one: -one[1].numel() * one[1].element_size()):
        n = holds.index(min(holds))
        parts[n]["here"].append(tensor)
        holds[n] += tensor.numel() * tensor.element_size()
        elsewhere.append([list(at), n])
    return [{**first, **parts[0], "elsewhere": elsewhere}, *parts[1:]]


def _together(held: dict, here: list[list]) -> None:
    """What _in_parts shared out, back in `held`."""
    shares = [iter(share) for share in here]
    for (*above, last), n in held["elsewhere"]:
        holder: Any = held
        for key in above:
            holder = holder[key]
        holder[last] = next(shares[n])
    for name in ("one_of", "parts", "here", "elsewhere"):
        del held[name]


def _load(path: Path) -> dict:
    """A checkpoint of a run's own, its tensors read from the disk as they are used."""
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


def _on_cpu(value: Any, copy: bool = True) -> Any:
    """`value` with a copy of its own of each tensor in it, in memory: training goes on changing the policy's. Not
    `copy`: with each as it is, where it is, but for a slice of something larger, all of which would be saved with
    it."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        bytes_of = value.numel() * value.element_size()
        alone = value.layout == torch.strided and value.untyped_storage().nbytes() == bytes_of
        return value.detach() if alone and not copy else value.detach().to("cpu", copy=True)
    if isinstance(value, np.generic):                       # a rate numpy worked out: _load reads none of its types
        return value.item()
    if type(value) in _HOLD:
        return type(value)({k: _on_cpu(v, copy) for k, v in value.items()} if isinstance(value, dict) else
                           [_on_cpu(v, copy) for v in value])
    return value


@contextlib.contextmanager
def _told(hands_on: bool) -> Iterator[tuple[threading.Event, threading.Event, threading.Event]]:
    """Three events: one set as this machine is told to stop - SIGTERM, as a cloud taking it back sends, or Ctrl-C, a
    second of which stops at once -, one as it is asked for a checkpoint and to go on, SIGUSR1, and one, of a run that
    `hands_on`, as it is to hand its checkpoint on and stop, SIGUSR2."""
    told, asked, goes = threading.Event(), threading.Event(), threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield told, asked, goes
        return

    def tell(number: int, frame: Any) -> None:
        if told.is_set() and number == signal.SIGINT:
            raise KeyboardInterrupt
        told.set()

    handlers = {signal.SIGTERM: tell, signal.SIGINT: tell}
    if hasattr(signal, "SIGUSR1"):                          # Windows has none
        handlers[signal.SIGUSR1] = lambda *_: asked.set()
    if hands_on:
        handlers[signal.SIGUSR2] = lambda *_: goes.set()
    before = {s: signal.signal(s, handler) for s, handler in handlers.items()}
    try:
        yield told, asked, goes
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


# ── what it says ──────────────────────────────────────────────────────────────────────────────────────────────────────
class _Lines:
    """The run's log, a line of JSON as its first step is taken and then every so many, and what it says of itself, a
    line every ten seconds."""

    def __init__(self, log: Any, steps: int, start: int, say: Callable[[str], Any]) -> None:
        self.log, self.steps, self.start, self.say = log, steps, start, say
        self.lined = start                                   # the step of its last line
        self.every = max(1, steps // _LOG_POINTS)
        self.said = time.monotonic()
        self.sums: dict = {}                                 # {name: (its sum since the last line, how many it is of)}
        self.waited = 0.0                                    # the seconds the steps since then waited for their batches
        self.waits, self.between = 0.0, 0.0                  # those before that, and the seconds that were no step's
        self.since: list = []           # (a step, when it was taken, the seconds waited by then): the 1st, the _WARM-th

    def add(self, step: int, value: Any, more: Optional[Mapping], optimizer: Any) -> None:
        """A step taken, and its loss."""
        for name, number in {**(more or {}), "loss": value}.items():
            total, count = self.sums.get(name, (0.0, 0))
            self.sums[name] = total + (number.detach() if hasattr(number, "detach") else number), count + 1
        first, warm = step == self.start + 1, step == self.start + _WARM
        due = not step % self.every or step == self.steps
        if not (first or warm or due):
            return
        float(self.sums["loss"][0])                         # a GPU takes a step after it is asked to: timed once it has
        now, waits = time.monotonic() - self.between, self.waits + self.waited
        if first or warm:
            self.since.append((step, now, waits))
        if not (first or due):
            return
        self.finite(step)
        self._line(step, optimizer, due, now, waits)

    def last(self, step: int, optimizer: Any) -> None:
        """The line of the last step it took, where none was due of it: its code ended it there."""
        if step > self.lined:
            self._line(step, optimizer, True, time.monotonic() - self.between, self.waits + self.waited)

    def _line(self, step: int, optimizer: Any, due: bool, now: float, waits: float) -> None:
        self.lined, first = step, step == self.start + 1
        means = {name: float(total) / count for name, (total, count) in self.sums.items()}
        waited = self.waited / self.sums["loss"][1]
        if due:                                             # else it is in the next line's too, as with none before it
            self.sums, self.waited, self.waits = {}, 0.0, waits
        # by the steps past the _WARM-th, once there are as many of them; by those past the first until then
        of, began, before = self.since[step >= self.start + 2 * _WARM]
        took = max(now - began, 1e-9)
        rate = (step - of) / took if step > of else None
        own = {"step": step, "of": self.steps, "loss": means["loss"], "lr": float(optimizer.param_groups[0]["lr"]),
               "steps_s": rate and float(f"{rate:.4g}"), "at": round(time.time(), 1),
               # a step's wait for its batch, by LeRobot's name; in a dict, as what draws a line's numbers draws each
               "timing": {"data_s": round(waited, 4),
                          **({"data_share": round((waits - before) / took, 3)} if rate else {})},
               **_gpu_held(), **({} if due else {"first": True})}
        # JSON has no nan; and a run's own names are its own, whatever a loss calls what it logs
        line = {**own, **{name: mean if math.isfinite(mean) else None for name, mean in means.items()}, **own}
        self.log.write(json.dumps(line) + "\n")
        self.log.flush()
        if first or now - self.said >= _SAY_EVERY_S or step == self.steps or step == self.start + self.every:
            self.said = now
            left = f"  {_long((self.steps - step) / rate)} left" if rate and step < self.steps else ""
            self.say(f"step {step:,} of {self.steps:,}  loss {means['loss']:.4g}"
                     + (f"  {rate:.3g} steps/s{left}" if rate else ""))

    @contextlib.contextmanager
    def between_steps(self) -> Iterator[None]:
        """What this is around is no step's: the pace of the run leaves out the time it takes."""
        began = time.monotonic()
        try:
            yield
        finally:
            self.between += time.monotonic() - began

    def finite(self, step: int, weights: Optional[Mapping] = None) -> None:
        """InvalidRequest where a loss since the last line, or one of `weights`, is no number: asked now and then and
        not at each step, which would have the GPU wait for the answer."""
        total = float(self.sums.get("loss", (0.0, 0))[0])
        if not math.isfinite(total):
            raise _no_number(f"the loss is {total}", step)
        _all_numbers(step, weights or {})


def _all_numbers(step: int, weights: Mapping) -> None:
    """InvalidRequest where one of `weights` is no number."""
    import torch

    # a sum is a number where all it adds are, and takes no memory
    sums = [weight.detach().sum() for weight in weights.values()]
    if sums and not math.isfinite(float(torch.stack([one.to(sums[0]) for one in sums]).sum())):
        raise _no_number(next(f"{name} holds {float(one)}" for name, one in zip(weights, sums)
                              if not math.isfinite(one)), step)


def _no_number(what: str, step: int) -> InvalidRequest:
    return InvalidRequest(f"{what} by step {step:,}: lower the learning rate, or look at what the loss divides by")


def _gpu_held() -> dict:
    """{"gpu": {"gib": the most of its GPU's memory that this process held at once}}; {} for one with none on any."""
    import torch

    held = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    return {"gpu": {"gib": round(held / 2 ** 30, 2)}} if held else {}


def _many(n: int) -> str:
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return str(n)


def _long(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{round(seconds)} s" if seconds < 90 else f"{minutes} min" if minutes < 90 else f"{minutes / 60:.1f} h"
