# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The calls waiting for a model, batched into one call to it.

    from sequence_ai.engine.batcher import Batcher

    batcher = Batcher(model_on_a_list, sizes=[1, 2, 4, 8], wait_ms=2.0)     # model_on_a_list(inputs: list) -> list
    output = await batcher(observation)                                      # in each request's handler

In one sentence: a call joins the open batch → the batch is dispatched to the model as soon as it reaches its largest
size, or `wait_ms` after its first call arrived while the model is free → the model is called ONCE with a list and
returns a list → each call gets its own element back. A batch in which the model raised is re-run call by call, so
only a call that fails by itself fails. A model that knows which of its calls failed returns Failed(error) in that
call's place: it fails alone, and the others keep their outputs. A caller that cancels before dispatch is removed from
the open batch.

How long a batch that is not full waits, and which of its calls go first, can be decided for each call instead:

    batcher = Batcher(model_on_a_list, sizes=[1, 2, 4], hold=hold, first=first)
    output = await batcher(observation, key="robot-1")

`hold(keys)` returns how many seconds the open batch may still wait for more calls - `keys` are its calls' keys, in the
order they arrived - and 0 to dispatch it now. It is asked as each call arrives while a runner is free, and as a
runner frees with calls waiting; `wait_ms` is not used. `first(keys, free)` returns the indexes of the open calls to
dispatch first, apart from the rest, or None to dispatch the open calls as one batch; it is asked as a batch is
dispatched, and `free` says whether another runner is free besides the one this batch takes. Indexes whose number is not
a listed size are ignored. serve() passes slack.Aligner's hold_s and split (engine/slack.py) with each robot's name as
its requests' key, so a request waits only as long as its own robot's chunk leaves it time.

WHY the open batch keeps accumulating while the model is busy, and is dispatched as soon as it is free: calls that
arrive during a forward pass would wait for it anyway, so they wait together and are served in one forward pass instead
of one each. When the batch was cut every `wait_ms` instead, calls that reached the server over tens of milliseconds
made a series of small batches queued behind each other.
WHY only the sizes listed: a model is traced, compiled or graphed for the shapes it has seen, and a batch of a size it
has not seen is a new shape. The waiting calls are dispatched in the largest listed size they fill, in arrival order,
and the remainder is dispatched the same way: 3 calls with sizes [1, 2, 4] are dispatched as 2, then 1. So 1 is always
listed.
WHY it helps: on one GPU a policy measured 68.1 ms at batch 1 and 39.6 ms per sample at batch 16 (1.72x), because the
GPU is already near its compute limit at batch 1.

An eval's calls can name their round - `await batcher(observation, round=("r12", 4))`, X-Seq-Round's id and how many
of that round's calls come: the open batch then goes the moment every call in it named its round and each of those
rounds has all its calls in, and else waits for them, at most `settle_ms` after it began gathering; a round some calls
of which never came is forgotten after a minute. A call that names no round is batched as above, as ever.

WHY a round: an eval sends its worlds' acts at once, and they reach the server a few milliseconds apart - guessed at,
a batch goes before the rest of its round; counted, it goes as one, as GS's platform batches an eval's rounds.

`run` may be a plain function or an async one. A plain one runs on a thread, so a forward pass never blocks the
server's event loop. `runners` is how many batches may run concurrently: one per replica of the model.

Standard library only. Written for this package after the batcher General Sequences serves with, which is bound to its
own router; the rules above are that one's.
"""
from __future__ import annotations

import asyncio
import collections
import inspect
import time
from typing import Any, Callable, Iterable, Optional

_ROUND_FORGOTTEN_S = 60.0          # a round some calls of which never came, forgotten after this


class Failed:
    """A call that has no output, in its place in the list the model returns: its caller is raised `error`, and the
    other calls keep their outputs. `together`: the model raised `error` while it ran this call with others, so whose
    error it is is not known, and Batcher re-runs it by itself."""

    __slots__ = ("error", "together")

    def __init__(self, error: BaseException, *, together: bool = False) -> None:
        self.error, self.together = error, together

    def __repr__(self) -> str:
        return f"Failed({self.error!r}{', together=True' if self.together else ''})"


def output_of(value: Any) -> Any:
    """A call's output as the model returned it; or, of one that failed (Failed), its error raised."""
    if isinstance(value, Failed):
        raise value.error
    return value


class Batcher:
    """Calls batched in the sizes a model lists (the module's docstring). `await batcher(item)` returns the item's own
    element of its batch's output, or raises what the model raised for it; `await batcher(item, key=...)` passes the
    call's key to `hold` and `first`.

    sent      how many batches were dispatched, by size
    reruns    how many batches the model raised in, and were re-run call by call"""

    def __init__(self, run: Callable[[list], Any], *, sizes: Iterable[int] = (1, 2, 4, 8), wait_ms: float = 2.0,
                 runners: int = 1, hold: Optional[Callable[[list], float]] = None,
                 first: Optional[Callable[[list, bool], Optional[list]]] = None, settle_ms: float = 250.0) -> None:
        self._sizes = sorted({int(n) for n in sizes})
        if not self._sizes or self._sizes[0] != 1:
            raise ValueError(f"sizes {sorted(self._sizes)} must include 1: a call that waits alone is a batch of 1, "
                             "and a batch in which the model raised is re-run call by call")
        self._run, self._is_async = run, inspect.iscoroutinefunction(run)
        self._max, self._wait_s, self._runners = self._sizes[-1], max(0.0, wait_ms) / 1000.0, max(1, int(runners))
        self._hold, self._first = hold, first
        self._open: list[tuple[Any, asyncio.Future, Any]] = []        # (item, its future, its key)
        self._running = 0
        self._timer: Optional[asyncio.TimerHandle] = None
        self._tasks: set[asyncio.Task] = set()
        self.sent: collections.Counter = collections.Counter()
        self.reruns = 0
        # rounds (an eval's): each round's calls still to come and when it was first seen, each open call's round,
        # and when the open batch of named calls began gathering
        self._settle_s = max(0.0, settle_ms) / 1000.0
        self._expect: dict[str, tuple[int, float]] = {}
        self._round_of: dict[int, str] = {}
        self._anchor: Optional[float] = None

    async def __call__(self, item: Any, key: Any = None, round: Optional[tuple] = None) -> Any:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        if self._running < self._runners:
            self._discard_cancelled()
        self._open.append((item, future, key))
        rid = self._count_off(round)
        if rid is not None:
            self._round_of[id(future)] = rid
        if len(self._open) >= self._max:
            self._send()                       # full: dispatched now, or as soon as the model is free
        elif self._round_of:
            if self._running < self._runners:
                self._settle()                 # asked again as each call arrives: a round in whole goes at once
        elif self._hold is not None:
            if self._running < self._runners:
                self._held()                   # asked again as each call arrives, which can end the wait
        elif self._timer is None:
            self._timer = loop.call_later(self._wait_s, self._due)
        try:
            return await future
        finally:
            if future.cancelled() and self._discard_cancelled() and self._running < self._runners:
                if self._round_of and self._complete():
                    self._send()

    def _discard_cancelled(self) -> bool:
        """Remove cancelled callers from the open batch and its round membership."""
        cancelled = [future for _, future, _ in self._open if future.cancelled()]
        if not cancelled:
            return False
        for future in cancelled:
            self._round_of.pop(id(future), None)
        self._open = [entry for entry in self._open if not entry[1].cancelled()]
        if not self._open:
            self._anchor = None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        return True

    def _keys(self) -> list:
        return [key for _, _, key in self._open]

    def _count_off(self, round: Optional[tuple]) -> Optional[str]:
        """One more call of `round` (its id, how many of its calls come) has arrived: its id; None for one that names
        none."""
        if not round:
            return None
        rid, n = str(round[0]), int(round[1])
        now = time.monotonic()
        for old in [r for r, (_, seen) in self._expect.items() if now - seen > _ROUND_FORGOTTEN_S]:
            self._expect.pop(old)              # a round some calls of which never came
        left, seen = self._expect.get(rid, (n, now))
        if left > 1:
            self._expect[rid] = (left - 1, seen)
        else:
            self._expect.pop(rid, None)
        return rid

    def _complete(self) -> bool:
        """Every open call named its round, and none of those rounds has a call still to come."""
        rids = [self._round_of.get(id(future)) for _, future, _ in self._open]
        return bool(rids) and all(r is not None for r in rids) and not any(r in self._expect for r in rids)

    def _settle(self, *, runner_freed: bool = False) -> None:
        """With rounds open: the open batch dispatched now when its rounds are whole, else a timer for when it may wait
        no longer - settle_ms after it began gathering, and for a call that named no round no later than it waits
        alone."""
        if self._complete():
            self._send()
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._anchor is None:
            self._anchor = now
        cap = max(0.0, self._anchor + self._settle_s - now)
        named = all(id(future) in self._round_of for _, future, _ in self._open)
        if runner_freed and not named and self._hold is None:
            # Ordinary calls accumulated behind a busy model go as soon as it frees.
            self._send()
            return
        alone = self._hold(self._keys()) if self._hold is not None else self._wait_s
        deadline = now + (cap if named else min(cap, max(0.0, alone)))
        if self._timer is not None:
            if not named and self._hold is None:
                # A round joining the batch cannot restart an ordinary call's fixed wait.
                deadline = min(deadline, self._timer.when())
            self._timer.cancel()
        self._timer = loop.call_at(deadline, self._due)

    def _held(self) -> None:
        """With `hold`: the open batch dispatched now, or a timer set for when it may wait no longer."""
        wait = self._hold(self._keys())
        if wait <= 0:
            self._send()
            return
        if self._timer is not None:
            self._timer.cancel()
        self._timer = asyncio.get_running_loop().call_later(wait, self._due)

    def _due(self) -> None:
        self._timer = None
        self._discard_cancelled()
        self._send()

    def _send(self) -> None:
        """Dispatch every batch the open calls make, while a runner is free: the calls `first` names, else the largest
        listed size they fill, in arrival order. What is left while none is free is dispatched as soon as one is free
        (_answer); what is left after calls went first, while a runner is free, waits on as `hold` says."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        while self._open and self._running < self._runners:
            batch, apart = self._take()
            self._anchor = None                # what is left gathers afresh
            for _, future, _ in batch:
                self._round_of.pop(id(future), None)
            self._running += 1
            self.sent[len(batch)] += 1
            task = asyncio.ensure_future(self._answer(batch))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            if (apart and self._hold is not None and self._open and len(self._open) < self._max
                    and self._running < self._runners):
                wait = self._hold(self._keys())
                if wait > 0:                   # the calls left are not due yet: they wait on, by their own keys
                    self._timer = asyncio.get_running_loop().call_later(wait, self._due)
                    return

    def _take(self) -> tuple[list, bool]:
        """The next batch of the open calls, and whether it went first, apart from the rest (`first`)."""
        if self._first is not None and not all(id(f) in self._round_of for _, f, _ in self._open):
            picked = self._first(self._keys(), self._running + 1 < self._runners)
            going = {i for i in picked or () if 0 <= i < len(self._open)}
            if going and len(going) in self._sizes and len(going) < len(self._open):
                batch = [entry for i, entry in enumerate(self._open) if i in going]
                self._open = [entry for i, entry in enumerate(self._open) if i not in going]
                return batch, True
        size = max(n for n in self._sizes if n <= len(self._open))
        batch, self._open = self._open[:size], self._open[size:]
        return batch, False

    async def _call(self, items: list) -> list:
        if self._is_async:
            out = await self._run(items)
        else:
            out = await asyncio.get_running_loop().run_in_executor(None, self._run, items)
        out = list(out)
        if len(out) != len(items):
            raise ValueError(f"the model returned {len(out)} outputs for a batch of {len(items)}")
        return out

    async def _answer(self, batch: list) -> None:
        try:
            try:
                outputs = await self._call([item for item, _, _ in batch])
            except Exception as exc:  # noqa: BLE001 (any error: re-running each call by itself shows whose it is)
                outputs = [Failed(exc, together=len(batch) > 1)] * len(batch)
            again = []
            for (item, future, _), value in zip(batch, outputs):
                if not isinstance(value, Failed):
                    _settle(future, value=value)
                elif value.together:
                    again.append((item, future))
                else:
                    _settle(future, error=value.error)
            self.reruns += bool(again)
            for item, future in again:
                try:
                    _settle(future, value=output_of((await self._call([item]))[0]))
                except Exception as own:  # noqa: BLE001
                    _settle(future, error=own)
        finally:
            self._running -= 1
            self._discard_cancelled()
            if self._open:
                if self._round_of and len(self._open) < self._max:
                    self._settle(runner_freed=self._running + 1 == self._runners)
                elif self._hold is not None and len(self._open) < self._max:
                    self._held()               # what accumulated meanwhile may still wait for the rest
                else:
                    self._send()               # the model is free again: dispatch what accumulated meanwhile, as one


def _settle(future: asyncio.Future, *, value: Any = None, error: Optional[BaseException] = None) -> None:
    """Set a call's result or its error, unless its caller has gone away (a request cancelled while its batch ran)."""
    if future.done():
        return
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(value)
