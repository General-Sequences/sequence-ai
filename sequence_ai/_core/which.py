

"""
Which version of a policy answers a robot: the FIELDS of `policy.version`, and of each episode of a dataset.

In one sentence: what a worker is said to run - by the platform as it connects a robot, by a server of your own on its
/ping and as each robot's stream opens (HEADER) - and how its answers play are one version() -> the versions that
answered an episode's acts are one row() of its dataset's list of episodes.
"""
from __future__ import annotations

import itertools
import json
import re
from typing import Any, Iterable, Optional


_RUNS = {"policy": str, "version": int, "code": str, "weights": str, "weights_revision": str}
FIELDS = (*_RUNS, "settings")

_PLAYS = ("hz", "action_chunk_valid_len", "action_chunk_replan_at", "max_wait_for_batch")


HEADER = "x-seq-runs"


def runs(said: Any) -> dict:
    """What a worker is said to run, of what `said` holds; {} from one of before it was said."""
    if not isinstance(said, dict):
        return {}
    return {name: said[name] for name, kind in _RUNS.items() if type(said.get(name)) is kind}


def opened(headers: dict) -> dict:
    """runs() of the headers a stream was opened with."""
    try:
        return runs(json.loads(headers.get(HEADER) or "null"))
    except ValueError:
        return {}


def version(said: Any, plays: Optional[dict], policy: Optional[str] = None) -> dict:
    """The version that runs what `said` holds and whose answers play as `plays` says: each of FIELDS, None where
    nothing says it. `policy`: its name where `said` holds none - a deployment's, by which its robot connected."""
    plays = plays or {}
    settings = [f"{name}={_number(plays[name])}" for name in _PLAYS if plays.get(name)]
    return {**dict.fromkeys(FIELDS), "policy": policy, **runs(said), "settings": ", ".join(settings) or None}


def read(said: Any) -> dict:
    """A version() as a recording holds it."""
    settings = said.get("settings") if isinstance(said, dict) else None
    return {**version(said, None), "settings": settings if isinstance(settings, str) else None}


def row(versions: Iterable[dict]) -> dict:
    """The versions that answered an episode's acts, in their order, as one: a field that changed on the way says each,
    "9f2c... then 41ab..." - but for the number, which can say one alone."""
    out: dict = dict.fromkeys(FIELDS)
    each = list(versions)
    for name in FIELDS if each else ():
        said = [value for value, _ in itertools.groupby(one[name] for one in each)]
        if len(said) == 1:
            out[name] = said[0]
        elif name != "version":
            out[name] = " then ".join(value or "not said" for value in said)
    return out


def changed(versions: Iterable[dict]) -> bool:
    """Whether they are more than one version: what one of them does not say makes it no other."""
    each = list(versions)
    return any(len({one[name] for one in each} - {None}) > 1 for name in FIELDS)


def name_of(policy: Any) -> Optional[str]:
    """The name a server of your own says its policy by, as a name is written; None for none."""
    return (re.sub(r"[^A-Za-z0-9._-]+", "-", policy).strip("-._")[:64] or None) if isinstance(policy, str) else None


def _number(value: Any) -> Any:
    return int(value) if float(value).is_integer() else value
