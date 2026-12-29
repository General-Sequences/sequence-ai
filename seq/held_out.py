

"""
What a trained policy answers in the episodes held out of its training, beside what was done in them: the end of
`sequence train --hold-out 5`.

In one sentence: the frames of those episodes that a robot would ask at, ASKS of them at the most (asked_at) -> the
policy built as `sequence serve` builds it, once with what it learned over it and once as it was before the training,
and asked at each (_answers) -> how far each number of its answers is from what was done there, on average: as the
robot is sent them, where its arm is given (_off) -> a line for each number, and the last line of the run's log, with how
far each number went there (_went), by which one who knows nothing of its unit reads how far off it is, and, of an arm
whose size is known (_hand_of), how far beside where it was its hand is as it grasps (_grasps) (tell).

WHY built again, and not asked where it was trained: it is the policy a robot will run that is tested, in the precision
it is served in, and one that answers in JAX has nothing to answer with where it is built to be trained.
WHY once what it learned is written: an answer that fails takes nothing of the training with it.
WHY the hand as it grasps, and asked before that: of 15 trainings of one job, those whose hand was nearer then did it more
often on the robot, and more surely so than by all of its joints' numbers.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import chain, repeat
from pathlib import Path
from typing import Any

import numpy as np

from sequence_ai.errors import InvalidRequest

__all__ = ["ASKS", "asked_at", "tell", "tell_none"]

ASKS = 100
_LEADS = (1.5, 1.0, 0.5)
_THE_SAME = 0.01


def tell(built: Callable[[Any], Any], data: Any, episodes: Sequence[int], out: str | os.PathLike, *, steps: int,
         plays: int, begin: Any = None, skip_idle: bool = False, say: Callable[[str], Any] = print) -> None:
    """How far the policy trained into `out`, `steps` steps, is from what was done in the `episodes` held out of its
    training, by their places in `data`, beside how far it was before: said, and written as the last line of the run's
    log. What cannot be told is said, and why.

    `built(over)`: the policy's adapter, loaded as it is served, with what the training in the folder `over` changed
    laid over it. `begin`: that of the training this one began from; None for the policy's own weights. `plays`: how
    many steps of an answer a robot plays before the next. `skip_idle`: asked from where its robot moves."""
    from sequence_ai.engine.lerobot import digests
    asks = asked_at(data, episodes, plays, skip_idle)
    say(f"testing it on the {_many(len(episodes), 'episode')} held out: {_many(len(asks), 'answer')}, after the "
        "training and as it was before")
    done: dict = {}
    hands: dict = {"trained": [], "before": []}
    grasps = _grasps(data, episodes)
    known = digests(data)
    now, why = _told(built, out, asks, plays, done, grasps, hands["trained"])
    if now is None:
        return say(f"not tested: {why}. What it learned is written")
    before, why = _told(built, begin, asks, plays, {}, grasps, hands["before"])
    for line in _table(before or {}, now):
        say(line)

    hand = {which: float(np.mean([m for _, m in far])) for which, far in hands.items() if far and np.isfinite([m for _, m in far]).all()}
    if "trained" in hand:
        was = f" (before the training {100 * hand['before']:.1f} cm)" if before and "before" in hand else ""
        say(f"as it grasps, its hand is {100 * hand['trained']:.1f} cm from where yours was, on average{was}")
    if before is None:
        say(f"as it was before the training it was not tested: {why}")
    of = [known[e] for e in episodes]
    apart = begin is not None and _apart(begin, of, before)
    if begin is not None and not apart and _learned_from(begin, out):
        say(f"{begin} may have learned from them: its own training did not hold them out")
    held = {"answers": len(asks), "before": before and _numbers(before), "trained": _numbers(now),
            "range": {name: _went(each) for name, each in done.items()}, "of": of,
            **({} if begin is None else {"apart": apart}),
            **({"hand_m": {"before": hand.get("before") if before else None, "trained": hand["trained"],
                           "each": {known[e]: float(np.mean([m for its, m in hands["trained"] if its == e]))
                                    for e, _ in hands["trained"]}}} if "trained" in hand else {})}
    _write(out, steps, held)


def tell_none(out: str | os.PathLike, steps: int, say: Callable[[str], Any]) -> None:
    """Distinguish an empty test set from a worker that never reported how many it held out."""
    say("not tested: none of the previous training's held-out episodes can still be tested. What it learned is written")
    _write(out, steps, {"answers": 0, "of": []})


def _write(out: str | os.PathLike, steps: int, held: dict) -> None:
    from sequence_ai.engine.train import LOG

    with open(Path(out) / LOG, "a") as log:
        log.write(json.dumps({"step": steps, "of": steps, "at": round(time.time(), 1), "held_out": held}) + "\n")


def _apart(begin: Any, of: Sequence[str], before: Mapping[str, float] | None) -> bool:
    """Whether the training in the folder `begin` is known to have learned from none of the episodes `of` a test, by their digests:
    it held out each of them too. Of one that kept their numbers alone: its own test, the last line of its log, came to what
    `before`, this test of it, comes to, as the same policy's does that is asked the same.
    WHY not by those numbers: they are others' once an episode is taken out, or a dataset is given in another place, which is all
    the name that the platform has for it."""
    from sequence_ai.engine.train import LOG
    from sequence_ai.engine.trained import about

    if held := about(begin).get("held_out_digests"):
        return {*of} <= {*chain(*held)}
    try:
        own = (json.loads((Path(begin) / LOG).read_text().splitlines()[-1]).get("held_out") or {}).get("trained")
    except (OSError, ValueError, IndexError):
        own = None
    return bool(own and before) and own.keys() == before.keys() and all(
        off is not None and math.isclose(off, before[name], rel_tol=_THE_SAME) for name, off in own.items())


def _learned_from(begin: Any, out: Any) -> bool:
    """Whether the training in the folder `begin` had a dataset of the name of one that the training in `out` has, and
    is not known to have held out of it each episode that this one does: one that kept their numbers alone, of none."""
    from sequence_ai.engine.trained import about

    were, are = ({os.path.normpath(name): {*held} for name, held in zip(
        said.get("datasets") or (), said.get("held_out_digests") or repeat(()))} for said in (about(begin), about(out)))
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


def _hand_of(part: Any) -> Callable[[Mapping[str, float]], np.ndarray] | None:
    """Where the hand is with the joints of an SO-100 or an SO-101 at a step of `part`'s, {a joint's name: its number}, in
    meters from its base: by the size and the units that `sequence run` moves one by. None for the recordings of any other
    robot, whose size nothing here knows, and for those that do not show that they hold places in degrees or in parts of its
    range."""
    from seq.run.arms import _BENDS, _TURNS, points_of
    from seq.recorded_units import units_of
    from seq.run.needs import DEGREES, Needs
    from seq.run.robot import Halt
    from sequence_ai.engine import robot_io

    if not isinstance(part, robot_io.RobotEpisodes):
        return None
    try:
        needs = Needs.of("", robot_io.statistics(part, part._profile, None))
    except Halt:
        return None
    names = [f"{joint}.pos" for joint in _BENDS]
    units = units_of(needs)
    if needs.robot not in robot_io.SO_ARMS or not {*names} <= {*needs.action.names} or needs.strange() or units is None:
        return None
    a_unit = 1.0 if units == DEGREES else _TURNS / 100
    return lambda step: points_of(np.array([step.get(name, math.nan) for name in names]) * a_unit)[-1]


def _beside(hand: Callable, did: Mapping[str, float], does: Mapping[str, float]) -> float:
    """How far to the side of where it was the hand is, in meters: what lies on a table is missed beside it."""
    return float(np.hypot(*(hand(does) - hand(did))[:2]))


def _grasps(data: Any, episodes: Sequence[int]) -> list:
    """[(a dataset of `data`'s, the frame it is asked at, how many steps later the hand closes, _hand_of that dataset, which
    of `episodes` it is)]: _LEADS before the first grasp of each of them - of as many, evenly spaced, as that is ASKS of at
    the most -, of an arm whose size is known. None of an episode that grasps nothing, nor of a moment before it begins."""
    out, first, most = [], 0, ASKS // len(_LEADS)
    episodes = [episodes[i] for i in np.unique(np.linspace(0, len(episodes) - 1, min(most, len(episodes))).round().astype(int))]
    for part in getattr(data, "parts", [data]):
        its, before = [e - first for e in episodes if first <= e < first + part.episodes], first
        first += part.episodes
        hand = _hand_of(part) if its else None
        names = part._profile["action"]["names"] if hand else ()
        if "gripper.pos" not in names:
            continue
        told = part.action[:, list(names).index("gripper.pos")]
        for e in its:
            begin, end = int(part.start[e]), int(part.end[e])
            closes = _closes(told[begin:end:part.stride])
            for lead in _LEADS:
                later = round(lead * part._profile["fps"] / part.stride)
                if closes is not None and 0 < later <= closes:
                    out.append((part, begin + (closes - later) * part.stride, later, hand, int(before + e)))
    return out


def _closes(gripper: np.ndarray) -> int | None:
    """The step at which a gripper, told a number of 0, shut, to 100, begins to close on something: it is told 8 less than it
    was open to, and it was open to 22 at the least. None for one that never is."""
    open_to = np.maximum.accumulate(gripper)
    at = np.flatnonzero((open_to >= 22) & (open_to - gripper >= 8))
    return int(at[0]) if len(at) else None


class _OtherNumbers(Exception):
    """An answer that cannot be held against what was done, in words of its own."""


def _told(built: Callable[[Any], Any], over: Any, asks: Sequence, plays: int, done: dict, grasps: Sequence, hands: list) -> tuple:
    """(_off's, None), or (None, why it cannot be told). `over` None: of the policy before any training."""
    try:
        return _off(built, over, asks, plays, done, grasps, hands), None
    except KeyboardInterrupt:
        return None, "stopped"
    except _OtherNumbers as exc:
        return None, str(exc)
    except Exception as exc:
        if over is None and isinstance(exc, InvalidRequest):
            return None, "it answers only once it is trained"
        return None, f"{type(exc).__name__}: {getattr(exc, 'message', None) or exc}"


def _off(built: Callable[[Any], Any], over: Any, asks: Sequence, plays: int, done: dict, grasps: Sequence, hands: list) -> dict:
    """{each number of a step by its name: how far the policy's is from what was done, on average over the steps a robot
    would play of its answers at `asks`}. What was done in those is put in `done`, by the same names, and in `hands` how far
    beside where it was the hand is at each of `grasps` (_grasps), in meters, with the episode it is of."""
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
                        done.setdefault(name, []).append(value)
            for (part, i, example, answer), (_, _, later, hand, episode) in zip(_answers(adapter, [its[:2] for its in grasps]), grasps):
                did, does = _steps(part, i, example, answer)
                if later < min(len(did), len(does)):
                    hands.append((episode, _beside(hand, did[later], does[later])))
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


def _went(done: Sequence[float]) -> float | None:
    """How far a number went in what was done, from its 1st percentile to its 99th; None where it stood still: under a
    degree or a percent of one that is said in those, by how large it gets, and a hundredth of one in radians, metres or
    0 to 1."""
    low, high = np.percentile(done, (1, 99))
    return float(high - low) if high - low >= (1 if np.abs(done).max() > 2 * math.pi else 0.01) else None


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
