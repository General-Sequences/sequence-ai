"""
What a worker of the platform cannot hand its policy: an observation that holds it is refused on the robot, before
anything of it is sent (direct_observe.check).

In one sentence: a platform worker runs each copy of a policy in a process closed off from it, and hands it an
observation as JSON and its arrays' bytes → a dict key that is not a string does not cross, and a dict whose only key
is one of the two names that channel marks an array and a bytes value with ends the copy's process → refusal() says
which of them an observation holds and how to write it instead, None where it holds neither.
WHY on the robot: a worker running an earlier harness takes such an observation, fails to hand it over and answers every
later act of the episode from the one before it, each a 200, the robot moving by what it no longer sees. A robot that
updates its SDK sends none, whatever its policy was deployed with.




A server of your own (serve()) hands its policy an observation as it was read, so it takes all of these: nothing here is
asked for one.
"""
from __future__ import annotations

from typing import Any, Optional

from .msgpack_io import MAX_DEPTH



_MARKS = ("__nd__", "__bytes__")
_NESTS = (dict, list, tuple)


def refusal(value: Any) -> Optional[str]:
    """Why a worker of the platform cannot hand `value`, an observation, to its policy, and how to write it instead, in
    words - the first it comes to: None where it can. What nests deeper than msgpack carries is left to be refused as
    it is packed. Asked of every observation on its way out, so it keeps no place as it goes down: one of cameras,
    joints and a prompt takes 0.8 us of the 130 it takes to pack; 100,000 floats in a list, 2.8 ms of 10. {11-29, an M4
    Mac mini, numpy arrays and Python 3.11: medians of 200 and 15}"""
    found = _found(value, MAX_DEPTH) if isinstance(value, _NESTS) else None
    if found is None:
        return None
    at, wrong = found
    return f"{'/'.join(str(name) for name in at) or 'the observation'} {wrong}"


def _found(value: Any, deeper: int) -> Optional[tuple]:
    """The first dict in `value` - a dict, list or tuple - that is not handed on, looking `deeper` levels further down:
    where it is in `value`, by keys and indices, and what is wrong with it."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return (), f"has a key {_key(key)}"
            if key in _MARKS and len(value) == 1:
                return (), f'has "{key}" as its only key, a name the platform uses itself: use another'
            found = _found(item, deeper - 1) if deeper and isinstance(item, _NESTS) else None
            if found is not None:
                return (key, *found[0]), found[1]
        return None
    for item in value:
        if deeper and isinstance(item, _NESTS):
            found = _found(item, deeper - 1)
            if found is not None:
                return (next(i for i, v in enumerate(value) if v is item), *found[0]), found[1]
    return None


def _key(key: Any) -> str:
    """A key that is not a string, its type, and the string to write for it."""
    said = repr(key) if isinstance(key, bytes) else str(key)
    try:
        write = f': write "{key.decode() if isinstance(key, bytes) else said}"'
    except UnicodeDecodeError:
        write = ""
    return f"{said} ({type(key).__name__}); keys are strings{write}"
