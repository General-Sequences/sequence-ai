"""
How a policy's class built by its constructor is built (PolicyRegistration.constructor): its constructor - or the
factory it names, a classmethod of it or a module's function - called with the arguments its decorator was given
(init=), once the forms in them are filled in.

In one sentence: a value {"$config": path, "$set": {...}} becomes the YAML or JSON file at `path` - from the folder of
the class's file - read where the class runs, with `$set`'s keys laid over its top level → in every string, "{weights}"
becomes the weights directory and "{weights.<part>}" a named part's → `cls.<make>(*args, **kwargs)`, or
`function(*args, **kwargs)` for make="package.module:function" - the module imported where the class runs - or
`cls(*args, **kwargs)` without a factory.

WHY a config file is read where the policy runs: it is part of the project (XPolicyLab's deploy.yml beside its
model.py) and goes up with it, so one copy - the one the policy runs with - is read, and "{weights}" in it means the
worker's directory.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CONFIG_KEY", "FORMS", "SET_KEY", "ConstructError", "build", "config", "expand", "is_config", "maker",
           "read_config", "taken"]

CONFIG_KEY, SET_KEY = "$config", "$set"

FORMS = re.compile(r"\{weights(?:\.(?P<part>[A-Za-z_][A-Za-z0-9_-]*))?\}")


class ConstructError(ValueError):
    """Arguments that cannot be filled in: a config file missing, unreadable or of another kind, or a weights placeholder
    with no weights - or no such part - to fill it."""


def config(path: str, **overrides: Any) -> dict:
    """A config file's contents with `overrides` laid over its top level, as the worker reads it
    (`sequence_ai.config`)."""
    if not isinstance(path, str) or not path:
        raise ConstructError("a config file is a path, from the folder of the class's file")
    if os.path.isabs(path):
        raise ConstructError(f"{path}: give a config file's path from the folder of the class's file - the policy runs "
                             "it where the upload puts it")
    return {CONFIG_KEY: path, SET_KEY: dict(overrides)}


def is_config(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {CONFIG_KEY, SET_KEY} and isinstance(value[CONFIG_KEY], str)


def read_config(path: str) -> Any:
    """The YAML (.yml, .yaml) or JSON (.json) file at `path`."""
    kind = os.path.splitext(path)[1].lower()
    if kind not in (".json", ".yml", ".yaml"):
        raise ConstructError(f"{path}: a config file is .json, .yml or .yaml")
    if not os.path.isfile(path):
        raise ConstructError(f"{path}: no such config file")
    with open(path, encoding="utf-8") as f:
        if kind == ".json":
            return json.load(f)
        try:
            import yaml
        except ImportError:
            raise ConstructError(f"{path}: reading YAML needs pyyaml") from None
        return yaml.safe_load(f)


def expand(value: Any, *, base_dir: str, weights: Any = None) -> Any:
    """`value` with its config files read (from `base_dir`) and its forms filled from `weights`: the weights directory,
    or {part: directory} for named parts, or None for a policy without weights."""
    if is_config(value):
        loaded = read_config(os.path.join(base_dir, value[CONFIG_KEY]))
        if value[SET_KEY] and not isinstance(loaded, dict):
            raise ConstructError(f"{value[CONFIG_KEY]} holds a {type(loaded).__name__}, which has no keys to set")
        merged = {**loaded, **value[SET_KEY]} if isinstance(loaded, dict) else loaded
        return expand(merged, base_dir=base_dir, weights=weights)
    if isinstance(value, dict):
        return {k: expand(v, base_dir=base_dir, weights=weights) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [expand(v, base_dir=base_dir, weights=weights) for v in value]
    if isinstance(value, str):
        return FORMS.sub(lambda m: _weights_of(m.group("part"), weights), value)
    return value


def _weights_of(part: str | None, weights: Any) -> str:
    if weights is None:
        raise ConstructError("{weights} names the weights directory, and this policy declares no weights=")
    if isinstance(weights, dict):
        if part is None:
            raise ConstructError(f"its weights come in named parts ({', '.join(sorted(weights))}): name one, "
                                 f"{{weights.<part>}}")
        if part not in weights:
            raise ConstructError(f"{{weights.{part}}}: its weights have no part {part!r} "
                                 f"({', '.join(sorted(weights))})")
        return str(weights[part])
    if part is not None:
        raise ConstructError(f"{{weights.{part}}} names a part, and its weights come whole: {{weights}}")
    return str(weights)


def build(cls: type, constructor: Any, *, base_dir: str, weights: Any = None, given: dict | None = None) -> Any:
    """The instance `constructor` (a PolicyConstructor) makes of `cls`: `cls.<make>(*args, **kwargs)`, the function
    make="package.module:function" names called so, or `cls(...)` - its arguments filled (expand), and `given` beside
    them, what is called handed those of it that it takes (taken)."""
    args = expand(list(constructor.args), base_dir=base_dir, weights=weights)
    kwargs = expand(dict(constructor.kwargs), base_dir=base_dir, weights=weights)
    call = maker(cls, constructor.make)
    return call(*args, **taken(call, given or {}, args, kwargs), **kwargs)


def taken(call: Any, given: dict, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None) -> dict:
    """Those of `given` that `call` has a parameter of the name for and its arguments do not say already - none for a
    name it would take in **kwargs alone, which may go on to a function that has no such parameter."""
    if not given:
        return {}
    try:
        signature = inspect.signature(call)
        said = signature.bind_partial(*args, **(kwargs or {})).arguments
    except (TypeError, ValueError):
        return {}
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return {n: v for n, v in given.items()
            if n in signature.parameters and signature.parameters[n].kind in named and n not in said}


def maker(cls: type, make: str | None) -> Any:
    """What builds the instance: `cls` for no make=, its classmethod or staticmethod `make`, or - make written
    "package.module:function" - that module's function, the module imported (as the policy's code imports it)."""
    if not make:
        return cls
    module, colon, name = make.rpartition(":")
    if not colon:
        return getattr(cls, make)
    found = getattr(importlib.import_module(module), name, None)
    if found is None:
        raise ConstructError(f"make={make!r}: {module} has no function {name!r}")
    if not callable(found):
        raise ConstructError(f"make={make!r}: {module}.{name} is not callable ({type(found).__name__})")
    return found
