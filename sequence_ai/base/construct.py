"""
How a class built by its constructor is built - a policy's or a planner's (PolicyRegistration.constructor), a benchmark's
(BenchmarkSpec.constructor): its constructor - or the factory it names, a classmethod of it or a module's function -
called with the arguments its decorator was given (init=), once the forms in them are filled in.

In one sentence: a value {"$config": path, "$set": {...}} becomes the YAML or JSON file at `path` - from the folder of
the class's file - read where the class runs, with `$set`'s keys laid over its top level → in every string, a policy's
"{weights}" becomes the weights directory and "{weights.<part>}" a named part's, a benchmark's "{num_worlds}" how many
worlds this eval builds and "{policy.<field>}" what the evaluated policy declares (POLICY_FIELDS) - a string that is one
form alone becomes its value as it is, an int or None, one among other text its value as text → `cls.<make>(*args,
**kwargs)`, or `function(*args, **kwargs)` for make="package.module:function" - the module imported where the class
runs - or `cls(*args, **kwargs)` without a factory.

WHY a config file is read where the policy runs: it is part of the project (XPolicyLab's deploy.yml beside its
model.py) and goes up with it, so one copy - the one the policy runs with - is read, and "{weights}" in it means the
worker's directory.

WHY a benchmark's too: its worlds are built after the machine's snapshot by the class's own constructor - a repository's
env as it is, handed how many worlds and the policy's rate where its own code takes them - where a method of the
platform's (@seq.setup) built them before.

"""
from __future__ import annotations

import importlib
import json
import os
import re
from typing import Any

__all__ = ["CONFIG_KEY", "FORMS", "POLICY_FIELDS", "SET_KEY", "ConstructError", "build", "config", "expand",
           "is_config", "maker", "read_config"]

CONFIG_KEY, SET_KEY = "$config", "$set"







POLICY_FIELDS = ("hz", "action_chunk_valid_len", "action_chunk_replan_at", "arm")


FORMS = re.compile(r"\{(?:weights(?:\.(?P<part>[A-Za-z_][A-Za-z0-9_-]*))?|(?P<worlds>num_worlds)"
                   r"|policy\.(?P<field>[A-Za-z_][A-Za-z0-9_]*))\}")


class ConstructError(ValueError):
    """Arguments that cannot be filled in: a config file missing, unreadable or of another kind, a weights placeholder
    with no weights - or no such part - to fill it, "{num_worlds}" where no worlds are built, or a policy field no policy
    declares."""


def config(path: str, **overrides: Any) -> dict:
    """A config file's contents with `overrides` laid over its top level, as the worker reads it (`seq.config`)."""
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


def expand(value: Any, *, base_dir: str, weights: Any = None, worlds: int | None = None, policy: Any = None) -> Any:
    """`value` with its config files read (from `base_dir`) and its forms filled: a policy's from `weights` - the
    weights directory, or {part: directory} for named parts, or None for a policy without weights - a benchmark's from
    `worlds`, how many worlds this eval builds, and `policy`, what the evaluated policy declares ({field: value}, or an
    object with them; None where none is evaluated, each field None). A string that is one form alone becomes its value
    as it is; one form among other text, its value as text."""
    forms = {"base_dir": base_dir, "weights": weights, "worlds": worlds, "policy": policy}
    if is_config(value):
        loaded = read_config(os.path.join(base_dir, value[CONFIG_KEY]))
        if value[SET_KEY] and not isinstance(loaded, dict):
            raise ConstructError(f"{value[CONFIG_KEY]} holds a {type(loaded).__name__}, which has no keys to set")
        merged = {**loaded, **value[SET_KEY]} if isinstance(loaded, dict) else loaded
        return expand(merged, **forms)
    if isinstance(value, dict):
        return {k: expand(v, **forms) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [expand(v, **forms) for v in value]
    if isinstance(value, str):
        alone = FORMS.fullmatch(value)
        if alone:
            return _filled(alone, weights, worlds, policy)
        return FORMS.sub(lambda m: str(_filled(m, weights, worlds, policy)), value)
    return value


def _filled(form: re.Match, weights: Any, worlds: int | None, policy: Any) -> Any:
    if form.group("worlds"):
        if worlds is None:
            raise ConstructError("{num_worlds} is how many worlds this eval builds, and none is handed: a benchmark of one "
                                 "world an instance takes none")
        return worlds
    field = form.group("field")
    if field is not None:
        if field == "robot":
            raise ConstructError("{policy.robot} is gone - a benchmark names the policy's arm as {policy.arm}")
        if field not in POLICY_FIELDS:
            raise ConstructError(f"{{policy.{field}}}: a policy declares {', '.join(POLICY_FIELDS)}")
        if policy is None:
            return None
        value = policy.get(field) if isinstance(policy, dict) else getattr(policy, field, None)
        if field == "arm" and isinstance(value, (list, tuple)):
            return value[0] if value else None
        return value
    return _weights_of(form.group("part"), weights)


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


def build(cls: type, constructor: Any, *, base_dir: str, weights: Any = None, worlds: int | None = None,
          policy: Any = None, params: dict | None = None) -> Any:
    """The instance `constructor` (a PolicyConstructor) makes of `cls`: `cls.<make>(*args, **kwargs)`, the function
    make="package.module:function" names called so, or `cls(...)` - its arguments filled (expand), and `params`, what
    an eval set of the constructor's other arguments (--param benchmark.NAME=VALUE), laid over them. A keyword argument
    that is "{policy.<field>}" alone is left out while that field is None - no policy evaluated, at a registration
    check, or one that declares none - so the constructor's own default holds, as a benchmark's own code did with what
    @seq.setup was handed before."""
    forms = {"base_dir": base_dir, "weights": weights, "worlds": worlds, "policy": policy}
    args = expand(list(constructor.args), **forms)
    kwargs = {}
    for name, value in dict(constructor.kwargs).items():
        filled = expand(value, **forms)
        alone = FORMS.fullmatch(value) if isinstance(value, str) else None
        if filled is None and alone is not None and alone.group("field") is not None:
            continue
        kwargs[name] = filled
    return maker(cls, constructor.make)(*args, **{**kwargs, **(params or {})})


def maker(cls: type, make: str | None) -> Any:
    """What builds the instance: `cls` for no make=, its classmethod or staticmethod `make`, or - make written
    "package.module:function" - that module's function, the module imported (as the policy's code imports it).
    """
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
