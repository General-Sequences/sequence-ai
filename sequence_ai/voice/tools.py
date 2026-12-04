"""A Python function as a tool the language model can call: the description chat() sends of it, and the call.

In one sentence: a function with a docstring and typed arguments (`def move_arm_user(step: str) -> str`) → schema()
writes the tool as chat(tools=[...]) takes one - its name, the docstring's first paragraph, each argument's type and
the line the docstring's "Args:" gives it → the model calls it by name with JSON arguments → call() runs the function
with them and returns what it returned, as the text the model reads next.
WHY from the function itself: the name, the arguments and what they mean are already written once, where the code is.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable
from typing import Any

__all__ = ["schema", "call"]

_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", "str": "string", "int": "integer",
          "float": "number", "bool": "boolean"}


def schema(function: Callable[..., Any]) -> dict[str, Any]:
    """`function` as one entry of chat()'s `tools`. An argument with no type, or one that is not str, int, float or
    bool, is described as a string; one with a default is optional."""
    doc = inspect.getdoc(function) or ""
    said, _, args = doc.partition("Args:")
    about: dict[str, str] = {}
    name, indent = None, None
    for line in args.splitlines():
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        starts = re.match(r"\s*(\w+)\s*:\s*(.*)", line)
        if starts and (indent is None or depth <= indent):
            name, indent = starts.group(1), depth
            about[name] = starts.group(2).strip()
        elif name is not None:
            about[name] = f"{about[name]} {line.strip()}".strip()
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        properties[name] = {"type": _TYPES.get(parameter.annotation, "string")}
        if name in about:
            properties[name]["description"] = about[name]
        if parameter.default is parameter.empty:
            required.append(name)
    return {"type": "function", "function": {
        "name": function.__name__, "description": " ".join(said.split()),
        "parameters": {"type": "object", "properties": properties, "required": required}}}


def call(function: Callable[..., Any], arguments: str | None) -> str:
    """Run `function` with the JSON arguments the model wrote; what it returned, as text. What it raises is told to the
    model in words, as a tool's failure is something the model can speak of or try again."""
    try:
        out = function(**(json.loads(arguments) if arguments else {}))
    except Exception as exc:
        return f"{function.__name__} failed: {exc}"
    return out if isinstance(out, str) else json.dumps(out)
