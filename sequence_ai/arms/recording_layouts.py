# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""Describe the names an arm reads from its sample. No recorded values leave the probe."""
from __future__ import annotations

import itertools
from collections.abc import Mapping

import numpy as np

from ..engine.lerobot import _CAMERA
from .recorded import Numbers, Row

_MOST = 5
_ZEROS = [0.0] * 64


class _Run:
    def __init__(self, flipped: tuple[str, ...]) -> None:
        self.flipped = flipped
        self.takes: set[str] = set()
        self.looks: dict[str, bool] = {}

    def has(self, what: str, present: bool) -> bool:
        answer = present != (what in self.flipped)
        self.looks[what] = answer
        return answer


class _Names(tuple):
    def __contains__(self, name: str) -> bool:
        return self.run.has(f"{self.column}/{name}", tuple.__contains__(self, name))

    def __iter__(self):
        raise ValueError("it goes over every name of a column's numbers, which says nothing of those it needs")


class _Noted(Numbers):
    @classmethod
    def by(cls, run: _Run, values, column: str, names: tuple = ()) -> _Noted:
        made = np.array(values).view(cls)
        made.run, made.column, made.names = run, column, _Names(names)
        made.names.run, made.names.column = run, column
        return made

    def __getitem__(self, at):
        if not isinstance(at, str):
            return np.ndarray.__getitem__(self, at)
        self.run.takes.add(f"{self.column}/{at}")
        if tuple.__contains__(self.names, at):
            return float(np.ndarray.__getitem__(self, self.names.index(at)))
        if not self.run.flipped:
            raise KeyError(f"{self.column} has no {at!r}")
        return 0.0


class _Frame(Row):
    def __getitem__(self, column: str):
        self.run.takes.add(column)
        return self._value(column)

    def _value(self, column: str):
        if column not in self._columns and self.run.flipped:
            if column.startswith(_CAMERA):
                for sampled in self._columns:
                    if sampled.startswith(_CAMERA):
                        image = super().__getitem__(sampled)
                        if isinstance(image, np.ndarray) and image.ndim == 3:
                            return image.copy()
            return _Noted.by(self.run, _ZEROS, column)
        value = super().__getitem__(column)
        return _Noted.by(self.run, value, column, value.names) if isinstance(value, Numbers) else value

    def get(self, column: str, default=None):
        if column not in self:
            return default
        if column.startswith(_CAMERA):
            self.run.takes.add(column)
        return self._value(column)

    def __contains__(self, column: str) -> bool:
        return self.run.has(column, column in self._columns)

    def __iter__(self):
        raise ValueError("it goes over every column of a frame, which says nothing of those it needs")


def layouts(arm_class: type, sample: Mapping) -> list[dict]:
    """The required input columns and named numbers for each layout the arm recognizes from `sample`.

    Recheck when the arm looks for a name, so an optional camera or an alternative column layout does not become a
    global requirement just because the sample used it.
    """
    known: list[str] = []
    runs: dict[tuple[str, ...], _Run] = {}
    unsupported: set[tuple[str, ...]] = set()
    while ways := [way for n in range(len(known) + 1) for way in itertools.combinations(known, n) if way not in runs]:
        for way in ways:
            run = runs[way] = _Run(way)
            row = _Frame.of(sample)
            row.run = run
            try:
                arm_class().recorded(row)
            except Exception:  # noqa: BLE001 - probe alternate schemas, which the arm might not support
                if not way:
                    raise
                unsupported.add(way)
            known.extend(what for what in run.looks if what not in known and what != "task")
            if len(known) > _MOST:
                raise ValueError(f"recorded(row) checks for more than {_MOST} names")

    def takes(way: tuple[str, ...]) -> set[str] | None:
        return None if way in unsupported else runs[way].takes

    distinguishing = {what for what in known for way in runs if what not in way
                      and takes(way) != takes(tuple(name for name in known if name in way or name == what))}
    result = {}
    for way, run in runs.items():
        if way in unsupported:
            continue
        has = {what: present for what, present in sorted(run.looks.items()) if what in distinguishing}
        result[tuple(has.items())] = {"has": has, "columns": sorted(run.takes - {"task"})}
    return list(result.values())
