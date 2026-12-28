# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What the engine has in front of a policy's own calls, and what it noted of them as they ran: whoever puts something
there or notes something says here how that goes again, so that a server has all of it gone by one call, whatever it is.

    in_front.add(self)                # by who puts it there, or notes it; `self.forget(wait_s)` says how it goes
    in_front.forget(wait_s=30.0)      # by a server whose policy's code is another now: each as before any call

Each says how it is taken out of the way too (cuda_graphs.Graphed.take_out), which goes by who put it there:
optimize.Optimized.take_out() takes out what its apply() put in place, and what the policy's author put there stays.

WHY each says it itself, and no list of what to clear is kept where it is asked for: a graph replays the kernels of the
code it was captured on, so a kind of graph, or a note of one, that such a list did not name went on answering by a code
that was there no more.

Standard library only.
"""
from __future__ import annotations

import gc
import sys
import threading
import weakref
from typing import Any

__all__ = ["add", "there", "forget", "give_back"]

_LOCK = threading.Lock()
_THERE: "weakref.WeakSet" = weakref.WeakSet()


def add(one: Any) -> None:
    """`one` is there for as long as somebody holds it. Its `forget(wait_s)` lets go of all that it captured or noted,
    and says whether it held a graph or a compiled function; it raises RuntimeError where a call of it on another thread
    has not ended after `wait_s` seconds."""
    with _LOCK:
        _THERE.add(one)


def there() -> list:
    """All of it, whoever put it there."""
    with _LOCK:
        return list(_THERE)


def forget(wait_s: float) -> bool:
    """Everything there as it was before the policy's first call: what was captured or compiled is let go of, with its
    GPU memory, and is captured again as the policy's calls ask for it. Called between two of them. Whether there was
    any."""
    if not any([one.forget(wait_s) for one in there()]):
        return False
    give_back()
    return True


def give_back() -> None:
    """The GPU memory of what was just let go of given back: once it is collected, since a graph and what it captured
    hold each other until then."""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 (torch 2.7.1, after a capture that failed: the memory stays torch's own)
        pass
