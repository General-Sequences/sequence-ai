# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What each argument of a policy's loss is handed: the observation, what the engine makes of a batch, or a column that the
dataset's owner added to it.

    takes = hand(inspect.signature(policy.loss).parameters.values(), "Towels_user.loss", data)
    takes.columns               # {"reward": ("next.reward",)}: its arguments that are columns, each of which one
    takes.by_name               # the arguments its observation goes to key by key; None: whole, to its first
    data[0]["columns"]          # {"reward": (steps,) float32}: beside the actions, from now on

| an argument | is handed |
|---|---|
| actions, mask, success, intervention | the batch's own, whatever columns there are |
| the first | the observation, and never a column, though one has its name |
| any other whose name is a key of the observation | that key, and never a column, though one has its name |
| else, one with a default | its default, and never a column, though one has its name |
| else, one with the name of a column | the column |
| else, one a column's name ends in after a dot, as next.reward does in reward | the column; two such are refused |
| else | refused, with the columns there are |
| **kwargs | no column |

What is left once the columns are taken out says how the observation goes: two or more arguments without a default take
it key by key (base.by_name), and fewer have it whole, as the first.

WHY one with a default keeps it: a loss may have had it before there were columns, a `time=None` or a `weight=1.0`, and
the same class trained again would come out another policy. The run says how it is handed the column (kept_said).
WHY no argument is a column of what the robot saw, observation.state for `state`: the observation holds that already.
"""
from __future__ import annotations

import inspect
import json
import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, Optional

import numpy as np

from sequence_ai.base.by_name import ByName, takes_by_name

from ..errors import InvalidRequest
from .lerobot import UntoldTask
from .lerobot_check import _COUNTS, _VISUAL, _WIDE, _and, columns_named

__all__ = ["OURS", "Handed", "asked", "by_key", "columns_said", "gaps", "hand", "kept_said"]

OURS = ("actions", "mask", "success", "intervention")       # what a batch has for a loss beside its observations
WITH_HISTORY = (*OURS, "observation_mask")


class Handed(NamedTuple):
    """What a loss takes of its data."""

    columns: dict                       # {an argument: the column it is, in each dataset}
    by_name: Optional[ByName]           # how it takes an observation key by key; None: whole


def asked(parameters: Iterable[inspect.Parameter], batch_fields: Sequence[str] = OURS) -> list:
    """The names of a loss's arguments that may be columns of its data: neither its first, nor what a batch has, nor one
    with a default."""
    return [p.name for p in _own(parameters, batch_fields) if p.default is p.empty]


def _own(parameters: Iterable[inspect.Parameter], own: Sequence[str]) -> list:
    """A loss's arguments but its first, *args and **kwargs, and what a batch has."""
    params = list(parameters)
    first = _first(params)
    return [p for p in params if p is not first and p.name not in own
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _first(params: Sequence[inspect.Parameter]) -> Optional[inspect.Parameter]:
    return next((p for p in params if p.kind not in (p.KEYWORD_ONLY, p.VAR_KEYWORD)), None)


def hand(parameters: Iterable[inspect.Parameter], what: str, data: Any, named: Optional[Sequence] = None, *,
         batch_fields: Sequence[str] = OURS) -> Handed:
    """What a loss of these `parameters` (self left out), called `what` in an error, is handed of `data`
    (engine.lerobot's Episodes, or Together), whose examples hold its columns from now on. `named`: what its user calls
    each dataset (default: its folder). InvalidRequest, naming the dataset, for an argument that it has nothing for, or
    a column that is no numbers."""
    params, parts = list(parameters), list(getattr(data, "parts", [data]))
    first, names = _first(params), asked(params, batch_fields)
    if not names:                       # an argument for the observation and no other: nothing here is to be told apart
        for part in parts:
            part.handed = {}
        return Handed({}, None)
    named = list(named or [part.folder for part in parts])
    observation = data[0]["observation"]
    keys = list(observation) if isinstance(observation, Mapping) else []
    each = {name: [_column(part, name, what, dataset) for part, dataset in zip(parts, named)]
            for name in names if name not in keys}
    columns = {name: tuple(found) for name, found in each.items() if any(found)}
    left = [name for name in names if name not in columns]
    written = ", ".join(["obs", *(p.name for p in params if p.name in batch_fields or p.name in columns)])
    how = f"write def {what.rpartition('.')[2]}(self, {written})"
    if (first is None or first.name in batch_fields) and len(left) < 2:
        raise InvalidRequest(f"{what} is handed the observation first, whole: {how}")
    for i, (part, dataset) in enumerate(zip(parts, named)):
        lacks = [name for name, found in each.items() if found[i] is None]
        if lacks:
            raise _none(what, lacks, part, dataset, keys, first, batch_fields)
    by_name = takes_by_name([p for p in params if p.name not in columns], frozenset(batch_fields))
    if left and (by_name is None or _whole(first, keys, batch_fields)):
        raise InvalidRequest(f"{what} takes {_and(left)}, {'a key' if len(left) == 1 else 'keys'} of the observation, "
                             f"beside {first.name}, which is none: read {'it' if len(left) == 1 else 'them'} from the "
                             f"observation, {first.name}[{left[0]!r}], or take each of its keys by name "
                             f"({', '.join(map(str, keys))})" + _own_name(left[0], parts, named))
    if by_name is not None:
        try:
            by_key(by_name, observation, what)
        except ValueError as exc:
            raise InvalidRequest(f"{exc} - to take them whole, {how}") from None
    for part, dataset in zip(parts, named):
        if columns or getattr(part, "handed", None):
            part.hand(columns, dataset)
        for name in columns:
            one, other = (_kind(p.handed[name]) for p in (parts[0], part))
            if one != other:
                raise InvalidRequest(f"{named[0]} and {dataset} cannot be trained on together: they differ in {name} "
                                     f"({one} and {other})")
    return Handed(columns, by_name)


def by_key(by_name: ByName, observation: Any, what: str) -> tuple:
    """What a loss that takes an observation, or a batch of them, key by key is called with (ByName.call): with no task
    that is untold, where it has no argument for one and so cannot read it."""
    task = observation.get("task") if isinstance(observation, Mapping) else None
    untold = isinstance(task[0] if type(task) is list else task, UntoldTask)
    if untold and not by_name.rest and "task" not in by_name.names:
        observation = {key: value for key, value in observation.items() if key != "task"}
    return by_name.call(observation, what)


def _own_name(name: str, parts: Sequence, named: Sequence) -> str:
    """How a column is to be called of a dataset none of whose names begins observation., and which it would take for
    what its robot saw."""
    dataset = next((dataset for part, dataset in zip(parts, named) if name in part.info["features"] and
                    not any(column.startswith("observation.") for column in part.info["features"])), None)
    return "" if dataset is None else (f". Of {dataset}, whose names do not say what its robot saw, a column of your "
                                       f"own is told by the name next.{name}")


def _whole(first: Optional[inspect.Parameter], keys: Collection[str], own: Sequence[str]) -> bool:
    """Whether a loss's first argument can be nothing but the observation, whole."""
    return first is not None and first.name not in (*own, *keys) and first.default is first.empty \
        and first.kind is not first.VAR_POSITIONAL


def columns_said(takes: Handed, named: Sequence) -> str:
    """Which arguments of a loss are columns of its data, and which columns, in a line."""
    each = []
    for name, found in takes.columns.items():
        own = found[0] if len({*found}) == 1 else _and([f"{one} of {dataset}" for one, dataset in zip(found, named)])
        each.append(name + f", the column {own}" * (own != name))
    return f"its loss is handed columns of the data: {'; '.join(each)}"


def kept_said(parameters: Iterable[inspect.Parameter], data: Any, batch_fields: Sequence[str] = OURS) -> Iterator[str]:
    """A line for each argument of a loss that keeps its default where the data has a column by its name."""
    parts = getattr(data, "parts", [data])
    held = {p.name: next((column for part in parts for column in columns_named(part.info["features"], p.name)), None)
            for p in _own(parameters, batch_fields) if p.default is not p.empty}
    if not any(held.values()):
        return
    observation = data[0]["observation"]
    for name, column in held.items():
        if column and not (isinstance(observation, Mapping) and name in observation):
            yield f"{name} keeps its default: to hand the loss your column {column}, write the argument without one"


def gaps(data: Any, among: Optional[np.ndarray], named: Sequence, *, action_chunk_start: int = 0) -> Iterator[str]:
    """A line for each column a loss is handed that is no number at some of the steps of the examples `among` (None:
    all). What it makes of them is its own to say; where it does not, its run ends on a loss that is nan."""
    shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
    frames, first = data.acted(np.arange(len(data)) if among is None else among, **shift), 0
    for part, dataset in zip(getattr(data, "parts", [data]), named):
        own = frames[(frames >= first) & (frames < first + len(part))] - first
        for name, values in part.handed.items():
            numbers = np.isfinite(values[own])
            gone = own[~numbers.all(axis=tuple(range(1, numbers.ndim)))]
            if len(gone):
                episode = part.episode[gone[0]]
                yield (f"{name} of {dataset} is nan or infinite at {len(gone):,} of the {len(own):,} frames a loss is "
                       f"handed, the first of them frame {gone[0] - part.start[episode]} of episode "
                       f"{part._own_index[episode]}")
        first += len(part)


def _column(part: Any, name: str, what: str, dataset: Any) -> Optional[str]:
    """The column of a dataset that an argument is; None for none."""
    import pyarrow.parquet as pq

    features = part.info["features"]
    found = columns_named(features, name)
    if not found:
        kept = columns_named(pq.read_schema(part.files[0]).names, name)
        if kept:                                            # as pandas and pyarrow write one
            raise InvalidRequest(f"{dataset} keeps a column {kept[0]} in its data files that its meta/info.json does "
                                 f'not list: add "{kept[0]}": {_feature(part.files[0], kept[0])} to its "features"')
        return None
    if len(found) > 1:
        raise InvalidRequest(f"{what} takes {name}, and {dataset} has {len(found)} columns of that name, {_and(found)}"
                             f": write the one it is to be handed as a column named {name}")
    feature = features[found[0]]
    numbers, kind = math.prod(feature.get("shape") or [1]), feature["dtype"]
    holds, most = ("pictures", "numbers") if kind in _VISUAL else ("words", "numbers") if kind == "string" else \
        (f"{numbers:,} numbers a frame", f"{_WIDE:,} at the most")
    if kind in (*_VISUAL, "string") or numbers > _WIDE:
        raise InvalidRequest(f"{what} takes {name}, and {found[0]} of {dataset} holds {holds}: a loss is handed {most}")
    return found[0]


def _feature(file: Any, column: str) -> str:
    """What a dataset's meta/info.json says of a column that is in its data files, as JSON."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    held = pq.read_table(file, columns=[column])[column]
    shape, kind = np.shape(held[0].as_py()) or (1,), held.type
    while hasattr(kind, "value_type"):
        kind = kind.value_type
    # of an array of none: a type's own to_pandas_dtype imports pandas, which not every machine has
    dtype = pa.array([], kind).to_numpy(zero_copy_only=False).dtype.name
    return json.dumps({"dtype": "string" if dtype == "object" else dtype, "shape": shape, "names": None})


def _none(what: str, lacks: Sequence[str], part: Any, dataset: Any, keys: Collection[str],
          first: Optional[inspect.Parameter], own: Sequence[str]) -> InvalidRequest:
    """What is said of the arguments `lacks`, which `dataset` has no column for."""
    seen = [name for name in part.info["features"] if name not in (*_COUNTS, *keys)
            and not name.startswith("observation.")]
    more, s = [f"{len(seen) - 10:,} more"] if len(seen) > 10 else [], "" if len(lacks) == 1 else "s"
    whole = f" is handed the observation as {first.name}, and" if _whole(first, keys, own) else ""
    return InvalidRequest(
        f"{what}{whole} takes {_and(lacks)}, which {'are' if s else 'is'} no column{s} of {dataset} (it has "
        f"{_and([*seen[:10], *more])}) and no key{s} of the observation"
        + f" ({', '.join(map(str, keys))})" * bool(keys)
        + f": write the column{s} into the dataset, or give the argument{s} a default"
        + "; an observation_mask comes with @loss(observation_offsets=(-10, -5, 0))" * ("observation_mask" in lacks))


def _kind(values: np.ndarray) -> str:
    """What a step of a column is, as an error says it: "float32", or "3 float32"."""
    return " ".join([*["x".join(map(str, values.shape[1:]))] * (values.ndim > 1), str(values.dtype)])
