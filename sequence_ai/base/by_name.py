"""
Which arguments of a method a policy class names (infer=, observe=) an act's inputs fill: the inputs whole, its one
argument - or, when it takes two or more without a default, each key of the inputs to its argument of that name.

In one sentence: `takes_by_name(parameters, platform)` reads the method's arguments - less *args, **kwargs and the ones
the platform hands it itself (`platform`: INFER_PLATFORM, OBSERVE_PLATFORM) → two or more of them without a default:
it takes its inputs by name (ByName), each of its arguments a key - one without a default a key the inputs must hold,
one with a default a key they may → `ByName.call(inputs, what)` makes what it is called with, refusing inputs that are
no dict, lack a key it needs, or hold one it takes no argument for (unless it takes **kwargs), each named; fewer than
two: None, the inputs go to its first argument whole and its others with a default are inference parameters, as before.

WHY by the arguments without a default: a method that needs two or more could never be handed an act's inputs whole -
the platform refused to deploy one - so binding them by name changes nothing a class deployed today does, and a method
that takes one beside its inference parameters keeps taking its inputs whole. The SDK reads the rule when a class is
declared (seq/named.py, registry.infer_params), the worker when it calls the method: one
rule on both sides.

What the platform hands a method itself is `episode` - an act function, an observe function and the method an
episode's end calls alike - and an act's `seed`; `ends(parameters, what)` refuses an end method that needs anything but
the episode, in words that say what to write instead, when the SDK declares a class; RESET_GONE is what both say
of a policy that marks @seq.reset, which @seq.on_episode replaced.



A composite's planner, @seq.plan, is called on a clock with the episode alone and what it returns is kept in the
episode's state, which the act function beside it reads: `plan_refused(plan, infer_takes_episode=...)` says why a plan
method cannot be served as it is written, and `wake_on_refused(value)` why a wake_on is no list of keys - one set of
words for the SDK and the worker.
"""
from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from sequence_ai.base.contract.dataplane import PLATFORM_KEYS

__all__ = ["INFER_PLATFORM", "OBSERVE_PLATFORM", "RESET_GONE", "WAKE_ON", "ByName", "ends", "plan_refused",
           "takes_by_name", "wake_on_refused"]



INFER_PLATFORM = frozenset({"seed", "episode"})
OBSERVE_PLATFORM = frozenset({"step", "episode"})


WAKE_ON = ('@seq.plan(wake_on=...) is a list of the observation\'s keys whose arrival plans at once, each a string - '
           'wake_on=["say"]: an observation that holds "say" plans its episode then, its clock going on beside')

_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


@dataclass(frozen=True)
class ByName:
    """A method that takes an act's inputs by name: `names`, the arguments they fill, in order; `required`, those with
    no default; `positional`, those it takes by position only (before a `/`); `rest`, whether it takes **kwargs - any
    other key of the inputs going there; `platform`, the names the platform hands it itself."""

    names: tuple[str, ...]
    required: tuple[str, ...]
    positional: tuple[str, ...]
    rest: bool
    platform: frozenset[str]

    def call(self, inputs: Any, what: str) -> tuple[list, dict]:
        """(args, kwargs) the method `what` ("Model.predict") is called with for an act's `inputs`; ValueError, in its
        words, for inputs that are not a dict of its arguments."""
        takes = ", ".join(n if n in self.required else f"{n} (optional)" for n in self.names) or "none of them"
        if not isinstance(inputs, Mapping):
            raise ValueError(f"{what} takes its inputs by name ({takes}): an act's inputs are a dict of them, and "
                             f"these are a {type(inputs).__name__}")
        if any(key in inputs for key in PLATFORM_KEYS):


            inputs = {key: value for key, value in inputs.items() if key not in PLATFORM_KEYS}
        missing = [n for n in self.required if n not in inputs]
        extra = [k for k in inputs if k not in self.names
                 and not (self.rest and isinstance(k, str) and k not in self.platform)]
        if missing or extra:
            held = f"lack {_keys(missing)}" if missing else ""
            if extra:
                held += (" and " if held else "") + f"hold {_keys(extra)}, which it takes no argument for"
            ours = [k for k in extra if k in self.platform]
            mine = f" ({_keys(ours)}: the platform's to hand it)" if ours else ""
            raise ValueError(f"{what} takes its inputs by name ({takes}), and these {held}{mine}")
        args: list = []
        for i, name in enumerate(self.positional):
            if name not in inputs:
                later = next((n for n in self.positional[i + 1:] if n in inputs), None)
                if later is not None:
                    raise ValueError(f"{what} takes {name} and {later} by position only, in that order: these hold "
                                     f"{later!r} and no {name!r}")
                break
            args.append(inputs[name])
        return args, {k: v for k, v in inputs.items() if k not in self.positional}


def takes_by_name(parameters: Iterable[inspect.Parameter], platform: frozenset[str] = frozenset(), *,
                  always: bool = False) -> ByName | None:
    """How a method of these `parameters` (self left out) takes an act's inputs: by name (ByName) when two or more of
    its arguments - *args, **kwargs and `platform`'s left out - have no default, else None: whole, as one argument.
    `always`: by name however many it takes - an infer= beside observe=, handed an act's arguments alone."""
    every = list(parameters)
    params = [p for p in every if p.kind not in _VARIADIC and p.name not in platform]
    required = tuple(p.name for p in params if p.default is inspect.Parameter.empty)
    if len(required) < 2 and not always:
        return None
    return ByName(names=tuple(p.name for p in params), required=required,
                  positional=tuple(p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY),
                  rest=any(p.kind is inspect.Parameter.VAR_KEYWORD for p in every), platform=frozenset(platform))


def ends(parameters: Iterable[inspect.Parameter], what: str) -> str | None:
    """Why `what` ("Model.on_episode"), the method an episode's start and end call (@seq.on_episode), cannot be
    deployed: it is handed the episode alone, as the episode begins (episode.phase "start") and as it ends ("end"), so
    it takes `episode` - by name, or **kwargs - and any other argument with a default; or None, when it does. One that
    takes no episode could not tell its start from its end.
"""
    params = list(parameters)
    taken = [p.name for p in params if p.kind not in _VARIADIC
             and p.name != "episode" and p.default is inspect.Parameter.empty]
    handed = any(p.name == "episode" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    if handed and not taken:
        return None
    name = what.rsplit(".", 1)[-1]
    took = f"takes {' and '.join(taken)}" if taken else "takes no episode"
    return (f"{what} {took}: @seq.on_episode runs as an episode begins and as it ends, handed the episode alone - "
            f"write def {name}(self, episode) and read episode.phase ('start' or 'end') and episode.id")





RESET_GONE = ("@seq.reset is gone: use @seq.on_episode, which runs as an episode begins (episode.phase == 'start') and "
              "as it ends")


def _keys(names: list) -> str:
    return ", ".join(repr(n) for n in names)


def plan_refused(plan: Any, *, infer_takes_episode: bool) -> str | None:
    """Why `plan`, a policy's @seq.plan method, cannot be served as it is written - or None, when it can: it is called on
    the robot's clock with the robot alone, plain or async, returning (never yielding) what is kept in the episode's state
    for the act function beside it, which must take the episode to read it.
    """
    name = getattr(plan, "__name__", "plan")
    if inspect.isgeneratorfunction(plan) or inspect.isasyncgenfunction(plan):
        return (f"@seq.plan {name} returns its plan rather than yielding it: return the value, which is kept in "
                'episode.state["seq.plans"] (None keeps the plans as they are)')
    try:
        params = inspect.signature(plan).parameters
    except (TypeError, ValueError):
        params = {}
    others = [n for n, p in params.items()
              if n not in ("self", "robot") and p.default is inspect.Parameter.empty and p.kind not in _VARIADIC]
    if "robot" not in params or others:
        return (f"@seq.plan is handed the robot alone: write def {name}(self, robot) - read what it needs from "
                'robot.state, and return the plan, which is kept in episode.state["seq.plans"] (None keeps the plans '
                "as they are)")
    if not infer_takes_episode:
        return ("a policy with @seq.plan reads its plans where its act function runs: take episode in it and read "
                'episode.state.get("seq.plans"), which has no plan until the first one returns')
    return None


def wake_on_refused(value: Any) -> str | None:
    """Why `value` cannot be a @seq.plan's wake_on - the observation's top-level keys whose arrival plans an episode at
    once - or None, when it can: a list (or tuple) of strings, or None for none.
"""
    if value is None or (isinstance(value, (list, tuple)) and all(isinstance(k, str) for k in value)):
        return None
    return WAKE_ON
