

"""
What a trained policy answers in the episodes held out of its training, beside what was done in them: the end of
`sequence train --hold-out 5`.

In one sentence: the frames of those episodes that a robot would ask at, ASKS of them at the most (asked_at) -> the
policy built as `sequence serve` builds it, once with what it learned over it and once as it was before the training,
and asked at each (_answers) -> how far each number of its answers is from what was done there, on average: as the
robot is sent them, where its arm is given (_off) -> a line for each number, and the last line of the run's log (tell).

WHY built again, and not asked where it was trained: it is the policy a robot will run that is tested, in the precision
it is served in, and one that answers in JAX has nothing to answer with where it is built to be trained.
WHY once what it learned is written: an answer that fails takes nothing of the training with it.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np

from sequence_ai.errors import InvalidRequest

__all__ = ["ASKS", "asked_at", "tell"]

ASKS = 100


def tell(built: Callable[[Any], Any], data: Any, episodes: Sequence[int], out: str | os.PathLike, *, steps: int,
         plays: int, begin: Any = None, skip_idle: bool = False, say: Callable[[str], Any] = print) -> None:
    """How far the policy trained into `out`, `steps` steps, is from what was done in the `episodes` held out of its
    training, by their places in `data`, beside how far it was before: said, and written as the last line of the run's
    log. What cannot be told is said, and why.

    `built(over)`: the policy's adapter, loaded as it is served, with what the training in the folder `over` changed
    laid over it. `begin`: that of the training this one began from; None for the policy's own weights. `plays`: how
    many steps of an answer a robot plays before the next. `skip_idle`: asked from where its robot moves."""
    from sequence_ai.engine.train import LOG

    asks = asked_at(data, episodes, plays, skip_idle)
    say(f"testing it on the {_many(len(episodes), 'episode')} held out: {_many(len(asks), 'answer')}, after the "
        "training and as it was before")
    now, why = _told(built, out, asks, plays)
    if now is None:
        return say(f"not tested: {why}. What it learned is written")
    before, why = _told(built, begin, asks, plays)
    for line in _table(before or {}, now):
        say(line)
    if before is None:
        say(f"as it was before the training it was not tested: {why}")
    if begin is not None and _learned_from(begin, out):
        say(f"{begin} may have learned from them: its own training did not hold them out")
    held = {"answers": len(asks), "before": before and _numbers(before), "trained": _numbers(now)}
    with open(Path(out) / LOG, "a") as log:
        log.write(json.dumps({"step": steps, "of": steps, "at": round(time.time(), 1), "held_out": held}) + "\n")


def _learned_from(begin: Any, out: Any) -> bool:
    """Whether the training in the folder `begin` had a dataset of the name of one that the training in `out` has, and
    did not hold out of it each episode that this one does."""
    from sequence_ai.engine.trained import about

    were, are = ({os.path.normpath(name): {*held} for name, held in zip(
        said.get("datasets") or (), said.get("held_out") or repeat(()))} for said in (about(begin), about(out)))
    return any(are[name] - were[name] for name in are.keys() & were.keys())


def asked_at(data: Any, episodes: Sequence[int], plays: int, skip_idle: bool = False) -> list:
    """[(a dataset of `data`'s, a frame's place in it)]: where a robot that plays `plays` steps of each answer would ask
    in `episodes`, in their order; ASKS of them, evenly spaced, where there are more."""
    out, first = [], 0
    for part in getattr(data, "parts", [data]):
        for e in (e - first for e in episodes if first <= e < first + part.episodes):
            begin, end = int(part.start[e]), int(part.end[e])
            begin += int(part.idle[begin:end].sum()) if skip_idle else 0
            out += [(part, i) for i in range(begin, end, plays * part.stride)]
        first += part.episodes
    return [out[i] for i in np.unique(np.linspace(0, len(out) - 1, min(ASKS, len(out))).round().astype(int))]


class _OtherNumbers(Exception):
    """An answer that cannot be held against what was done, in words of its own."""


def _told(built: Callable[[Any], Any], over: Any, asks: Sequence, plays: int) -> tuple:
    """(_off's, None), or (None, why it cannot be told). `over` None: of the policy before any training."""
    try:
        return _off(built, over, asks, plays), None
    except KeyboardInterrupt:
        return None, "stopped"
    except _OtherNumbers as exc:
        return None, str(exc)
    except Exception as exc:
        if over is None and isinstance(exc, InvalidRequest):
            return None, "it answers only once it is trained"
        return None, f"{type(exc).__name__}: {getattr(exc, 'message', None) or exc}"


def _off(built: Callable[[Any], Any], over: Any, asks: Sequence, plays: int) -> dict:
    """{each number of a step by its name: how far the policy's is from what was done, on average over the steps a robot
    would play of its answers at `asks`}."""
    import torch

    from sequence_ai.engine.adapter import _drawing_the_same
    from sequence_ai.engine.kept import compiled_apart

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    far: dict = {}
    with compiled_apart():
        with _drawing_the_same():
            adapter = built(over)
        try:
            for part, i, example, answer in _answers(adapter, asks):
                for did, does in list(zip(*_steps(part, i, example, answer)))[:int(example["mask"][:plays].sum())]:
                    for name, value in did.items():
                        far.setdefault(name, []).append(abs(does.get(name, math.nan) - value))
        finally:
            adapter.shutdown()
    return {name: float(np.mean(each)) for name, each in far.items()}


def _answers(adapter: Any, asks: Sequence) -> Iterator[tuple]:
    """(the dataset, the frame, its example, what the policy answers) at each of `asks`, each episode's frames observed
    as its robot sent them: every one up to there, for a policy that is handed them as they come. What it draws at
    random is the same at every call of this."""
    import torch

    from sequence_ai.engine.batcher import output_of
    from sequence_ai.engine.robot_io import RobotEpisodes
    from sequence_ai.engine.serve import _numpy

    at = name = None
    for k, (part, i) in enumerate(asks):
        first = int(part.start[part.episode[i]])
        if (part, first) != at:
            if name is not None:
                adapter.episode_reset(name)
            at, name, coming = (part, first), f"held-out-{k}", first + (i - first) % part.stride
        for frame in range(i if adapter.takes_latest else coming, i + 1, part.stride):
            example = part[frame]
            observation = example["observation"]
            if isinstance(part, RobotEpisodes):
                observation = part.for_serving(observation)
            adapter.observe(observation, episode_id=name, seq=(frame - first) // part.stride)
        coming = i + part.stride
        random.seed(k)
        np.random.seed(k)
        torch.manual_seed(k)
        answer = adapter.infer(seed=k, episode_id=name) if adapter.batch is None else \
            output_of(adapter.infer_batch(seeds=[k], episode_ids=[name], params=[None])[0])
        yield part, i, example, _numpy(answer)
    if name is not None:
        adapter.episode_reset(name)


def _steps(part: Any, i: int, example: Mapping, answer: Any) -> tuple:
    """(what was done from frame i on, what the policy answers there), a step each, {a number's name: it}: as the robot
    is sent them by its arm, or in the policy's own units where the dataset is read without one."""
    from sequence_ai._core.dataset import _ACTION_KEYS, _rows_of
    from sequence_ai.act.gate import _name, _numbers_in
    from sequence_ai.arms.recorded import Recorded
    from sequence_ai.engine.lerobot_check import names_of

    done, rows = example["actions"], _rows_of(answer)
    if rows is None:
        raise _OtherNumbers(f"the policy answered {type(answer).__name__}, which holds no rows of actions")
    names = names_of(part.info["features"][part.action_column])
    names = names if len(set(names)) == len(names) else ()

    def named(step: Any) -> dict:
        numbers = {_name(at): float(value) for at, value in _numbers_in(step).items()}
        if isinstance(step, Mapping) or len(names) != len(numbers):
            return numbers
        return dict(zip(names, numbers.values()))

    if isinstance(part, Recorded):
        if isinstance(answer, Mapping):
            done = {**answer, next(k for k in (*_ACTION_KEYS, *answer) if _rows_of(answer.get(k)) is not None): done}
        return tuple([named(step) for step in part.sent(i, one)] for one in (done, answer))
    if rows.shape[1] != done.shape[1]:
        raise _OtherNumbers(f"the policy answers {rows.shape[1]} numbers a step, and the dataset's actions have "
                            f"{done.shape[1]}")
    return tuple([named(step) for step in one] for one in (done, rows))


def _table(before: Mapping, now: Mapping) -> list:
    """The lines that say both, a number a line."""
    wide = max(map(len, now))
    each = [("off from what was done, on average", "before", "trained"),
            *((f"  {name:<{wide}}", _said(before[name]) if name in before else "-", _said(off))
              for name, off in now.items())]
    wide = max(len(name) for name, *_ in each)
    return [f"{name:<{wide}}  {a:>9}  {b:>9}" for name, a, b in each]


def _said(off: float) -> str:
    return f"{off:,.0f}" if abs(off) >= 1000 else f"{off:.3g}"


def _numbers(off: Mapping) -> dict:
    """`off` as JSON has it, which has no nan."""
    return {name: value if math.isfinite(value) else None for name, value in off.items()}


def _many(n: int, what: str) -> str:
    return f"{n:,} {what}" + "s" * (n != 1)
