# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A `@seq.policy` class as the copy of the policy on serve(): its adapter (engine.adapter) handed each episode's frames in
order by the data plane (engine.data_plane), each act, each episode's end, and its plans on their clock
(engine.plan_clock) - what a deployment's worker does in the process that holds a copy, on a policy server of your own.

    adapter = RegisteredAdapter(cls, registered)      # engine.adapter: registered.registration, @seq.policy's
    adapter.load(weights_dir)
    copy = PolicyCopy(adapter)
    serve(copy.call, batch=copy.batch, copy=copy)        # engine.serve, as `sequence serve` runs it

In one sentence: the data plane hands an episode's frames in order (observe) → each goes to the adapter on the policy's
thread - kept as the episode's latest observation, handed to its observe function - and each it took tells the plan
clock (one holding a key of wake_on plans at once) → an act's latest() is a handle on its episode, which call() hands
the adapter on the policy's thread - infer, or infer_batch for a batch - so its act function reads what its episode
holds → an episode's end runs its on_episode there ("end") → the clock stops with the server.

What it does, and why:
    one thread         every call of the policy's code - its observe function, its act function, its on_episode - runs
                       on the server's policy thread, as in a worker's copy: CUDA and JAX keep state per thread
    an act's input     what latest() returns is the act's handle on its episode, not an observation: the adapter
                       hands the act function its episode's latest observation, or nothing beside an observe function
    no observation     an act of a policy that reads its latest observation, before any came, is refused as the data
                       plane refuses one (400, no_observation); after one that failed, it is refused with which, before
                       it waits for the policy or joins a batch
    an act of its own  an act that carries its observation (a robot that sends none apart, the warm-up's example) is an
                       episode of its own, "seq-once-<n>": begun, acted on and ended at once, on_episode run as for any
    the server's own   an episode whose id starts with "seq-" is the server's own, and nothing is planned for it
    each plan said     what each plan returned, or raised, is said in the server's log as frames and acts come (the
                       clock notes them; drain_events) - a plan that raises fails no act, and says so here

Needs Python 3.10 or later, where the contract sequence_ai.base comes with sequence-ai, as engine.adapter does.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import itertools
import logging
import time
from typing import Any, AsyncContextManager, Callable, Optional

from sequence_ai.base import SeqFlags

from . import frames as _frames
from . import obs_format, slack
from .convert import ConversionError
from .plan_clock import PlanClock, drain_events

__all__ = ["PLATFORM_EPISODES", "PolicyCopy"]

log = logging.getLogger("sequence_ai.serve")

# What the id of an episode of the server's own starts with: its warm-up's, an act of its own. None is planned for.
PLATFORM_EPISODES = "seq-"
# How long close() waits for the plans under way: a stopped server does not hang on a model's slow answer.
PLAN_STOP_S = 2.0
# How many frames its observe function is timed on, after a first that is not counted, and for how long at most
FRAMES_TIMED, FRAMES_TIMED_S = 12, 5.0


def _settled_ms() -> float:
    """On the policy's thread: how long the GPU was still at work, in ms - less what asking takes once it is not."""
    began = time.perf_counter()
    _frames.settle()
    done = time.perf_counter()
    _frames.settle()
    return max(0.0, (done - began) - (time.perf_counter() - done)) * 1000.0


class _Act:
    """What an act hands the policy on serve() when it carries no data: its episode, which the adapter acts on, and the
    seed its robot asked for (policy.act(seed=...)), None where it asked for none."""

    __slots__ = ("episode_id", "seed")

    def __init__(self, episode_id: str, seed: Any = None) -> None:
        self.episode_id, self.seed = episode_id, seed

    def seeded(self, seed: Any) -> "_Act":
        """This act, with the seed its robot asked for."""
        return _Act(self.episode_id, seed)

    def __deepcopy__(self, memo) -> "_Act":
        return self                          # it names its episode and holds nothing of it: nothing to copy (owned.own)

    def __repr__(self) -> str:
        return f"<act of {self.episode_id}>"


class PolicyCopy:
    """A loaded adapter as serve()'s copy of the policy (the module's docstring): the data plane's
    observe(episode_id, frames, handed), latest(episode_id), end(episode_id) and close(); call(), the function serve()
    calls on its policy thread; `batch`, the sizes it is called with; and `checked`, what serve() tries its speed-ups
    on.

    adapter    a loaded engine.adapter.RegisteredAdapter
    executor   the server's policy thread (serve() attaches it: attach); every call of the policy's code goes there
    checked    the call serve() tries its speed-ups on (engine.optimize), taking what `call` takes: the policy's act
               function called directly, as the platform tries a version's (sequence serve's:
               seq.serve_local.checked_call); None: `call`. engine.optimize looks for a policy's torch modules a few
               attributes down from what its call holds, and `call` holds this copy, which holds the adapter, which
               holds the policy: a model the policy keeps two attributes down (self.policy.model) is beyond its reach
               from `call`
    checked_on   the examples `checked` is tried on; None: serve()'s observations"""

    def __init__(self, adapter: Any, *, executor: Optional[concurrent.futures.Executor] = None,
                 checked: Optional[Callable[..., Any]] = None, checked_on: Optional[list] = None) -> None:
        self._adapter = adapter
        self._executor = executor
        # what serve()'s speed-ups are tried on, where not `call`; they change the policy's modules in place, so `call`
        # then runs what they kept
        self.checked: Optional[Callable[..., Any]] = checked
        self.checked_on: Optional[list] = checked_on
        self.on_frame: Optional[Callable[[str, int, Any], None]] = None   # each frame as sent, in order: a recorder
        # told of each frame its observe function read: when it was handed it, and how long that took in ms
        self.on_read: Optional[Callable[[float, float], None]] = None
        # entered for each frame of an episode that its observe function is handed: when it may be (serve._Fleet.turn)
        self.turn: Callable[[str], AsyncContextManager] = lambda episode_id: contextlib.nullcontext()
        # how long the frames its latest call observed ahead of its acts took, in ms (an act that carried its own)
        self.ahead_ms = 0.0
        self._going: dict[str, object] = {}       # each episode whose frames are being handed over, until it ends
        self._once = itertools.count()
        sizes = (adapter.batch or {}).get("sizes")
        # the sizes serve() times it at and seats its robots by; None: one act a call
        self.batch: Optional[list] = sorted({int(n) for n in sizes}) if sizes else None
        # its plans' clock, begun as it is made - after the adapter's load, as in a worker's copy
        self._clock: Optional[PlanClock] = None
        # how often each episode is planned for, in seconds start to start; None for a policy with no @seq.plan
        self.plan_every_s: Optional[float] = getattr(adapter, "plan_every_s", None) or None
        # what serve() calls - its start line and its ping's answer name it - by the policy's own class and act function
        self.call: Callable[[Any], Any] = self._named_call()
        if self.plan_every_s:
            self._clock = PlanClock(adapter, every_s=adapter.plan_every_s)
            adapter.clock = self._clock          # a plan asked for outside every clock runs on its loop
            self._clock.start()
            log.info("plans for each episode every %g s (%s)", adapter.plan_every_s,
                     "async" if adapter.plan_is_async else "a thread a plan")

    @property
    def takes_latest(self) -> bool:
        """Whether its act reads its episode's newest observation alone: its policy has no observe function, so a robot
        may leave out one a newer stands behind (serve.App's X-Seq-Act-Formats)."""
        return bool(getattr(self._adapter, "takes_latest", False))

    @property
    def keeps_state(self) -> bool:
        """Whether its policy keeps what it was handed of each episode (RegisteredAdapter.keeps_state): an episode this
        copy has none of is answered from nothing of it."""
        return bool(getattr(self._adapter, "keeps_state", False))

    def has(self, episode_id: str) -> bool:
        """Whether this copy holds `episode_id`: it began here, and has not ended."""
        has = getattr(self._adapter, "has", None)
        return bool(has(episode_id)) if has is not None else False

    @property
    def plays(self) -> dict:
        """How the policy declares its answers play (@seq.policy): its hz, action_chunk_valid_len,
        action_chunk_replan_at and max_wait_for_batch, those it declares - what serve() says on /ping where it seats no
        robot by them."""
        declared = getattr(self._adapter, "declared_plays", None) or {}
        return {k: v for k, v in declared.items() if v is not None}

    def attach(self, executor: concurrent.futures.Executor) -> None:
        """The server's policy thread, where every call of the policy's code runs."""
        self._executor = executor

    # ── one rank of several (engine.ranks) ────────────────────────────────────────────────────────────────────────────
    def mirrored(self) -> "dict[str, Callable]":
        """The calls of the policy's code, other than its acts, that rank 0 of a group sends every rank before it runs
        its own, by name: each episode's frames to its observe function, and each episode's end to its on_episode - so
        every rank's copy holds what rank 0's does. ValueError for a policy that plans: its plans run on a clock of
        their own, which the ranks do not share."""
        if self._clock is not None:
            raise ValueError("a policy with @plan plans on a clock of its own on each copy, and a group's ranks do "
                             "not share one: serve it as one process, or plan in its act function")
        return {"observe": self._observed, "end": self._adapter.episode_reset}

    @staticmethod
    def wire(items: Any) -> Any:
        """An act's input, or a batch's, as it is sent to the other ranks: an act's handle on its episode as
        {"seq.act": its episode}, with "seq.seed" where its robot asked for one, so that every rank draws the same
        noise; an observation an act carried as it is."""
        def one(item: Any) -> Any:
            if not isinstance(item, _Act):
                return item
            return {"seq.act": item.episode_id, **({} if item.seed is None else {"seq.seed": item.seed})}
        return [one(item) for item in items] if isinstance(items, list) else one(items)

    @staticmethod
    def unwire(items: Any) -> Any:
        """wire's, read back on a rank: each {"seq.act": episode} the act's handle on that episode again."""
        def one(item: Any) -> Any:
            if isinstance(item, dict) and "seq.act" in item and set(item) <= {"seq.act", "seq.seed"}:
                return _Act(item["seq.act"], item.get("seq.seed"))
            return item
        return [one(item) for item in items] if isinstance(items, list) else one(items)

    # ── the data plane's copy ────────────────────────────────────────────────────────────────────────────────────────
    async def observe(self, episode_id: str, frames: list, handed: Callable[[], None]) -> list:
        """An episode's frames, (seq, inputs) in order, each to the adapter on the policy's thread; their answers, in
        order ({"ok": True}, {"ok": True, "dropped": True} for a video frame after a gap, {"ok": False, "error"}). Each
        it took tells the plan clock - at once for one that holds a key of wake_on.
        One a call to an observe function, every episode's in turn: another robot's act waits for the one being read,
        not for all that this robot sent at once as its line came back. None of an episode that ended meanwhile."""
        if self.on_frame is not None:
            for seq, inputs in frames:
                self.on_frame(episode_id, seq, inputs)
        self._say_plans()
        if self.takes_latest:
            answers = await self._on_policy_thread(self._observed, episode_id, frames)
        else:
            answers, going = [], object()
            self._going[episode_id] = going
            try:
                for n, frame in enumerate(frames):
                    async with self.turn(episode_id):
                        if self._going.get(episode_id) is not going:
                            answers += [{"ok": True, "dropped": True}] * (len(frames) - n)
                            break
                        took, began, ms = await self._on_policy_thread(self._timed, self._observed, episode_id, [frame])
                    answers += took
                    if self.on_read is not None:
                        self.on_read(began, ms)
            finally:
                if self._going.get(episode_id) is going:
                    del self._going[episode_id]
        if not all(took.get("ok") for took in answers):
            from .data_plane import say_failed

            error = self._adapter.failure(episode_id)
            if error is not None:
                say_failed(episode_id, error)
        if self._clock is not None and not episode_id.startswith(PLATFORM_EPISODES):
            wake_on = getattr(self._adapter, "plan_wake_on", None)
            for (seq, inputs), took in zip(frames, answers):
                if took.get("ok") and not took.get("dropped"):
                    wake = bool(wake_on) and isinstance(inputs, dict) and not wake_on.isdisjoint(inputs)
                    self._clock.observe(episode_id, seq, wake=wake)
        return answers

    def latest(self, episode_id: str) -> Any:
        """An act's input: a handle on its episode, which call() hands the adapter. Raises, for a policy that reads its
        latest observation, where there is none to read: obs_format.NoObservation when none came yet, as the data plane
        refuses one, and what the adapter raises of one that failed, or of an on_episode that raised as it began."""
        self._say_plans()
        if getattr(self._adapter, "takes_latest", False):
            try:
                self._adapter.latest(episode_id)
            except ConversionError as exc:
                if exc.reason == "no_observation":
                    raise obs_format.NoObservation(episode_id) from None
                raise
        return _Act(episode_id)

    def end(self, episode_id: str) -> None:
        """The episode ended: its on_episode run with phase "end", on the policy's thread after any call of it already
        there, and the episode dropped; its plans end with it."""
        self._going.pop(episode_id, None)
        if self._executor is None:
            self._adapter.episode_reset(episode_id)
            return
        future = self._executor.submit(self._adapter.episode_reset, episode_id)
        future.add_done_callback(_said_if_raised)

    def close(self) -> None:
        """Its plans stop, PLAN_STOP_S at most for one under way."""
        if self._clock is not None:
            self._clock.stop(grace=PLAN_STOP_S)
            self._say_plans()

    async def time_a_frame(self, examples: list, frames: int = FRAMES_TIMED) -> Optional[float]:
        """What one frame takes its observe function, in ms: the middle of `frames` of `examples`, handed to it as a
        robot's are, in an episode of their own, each until the GPU is done with it (frames.settle) - an observe
        function mostly hands the GPU its work and returns. FRAMES_TIMED_S at most. None without an example, or where
        its function raises on them, which its act on the example then says."""
        if not examples:
            return None
        episode, took, until = f"{PLATFORM_EPISODES}frames", [], time.perf_counter() + FRAMES_TIMED_S
        try:
            for seq in range(frames + 1):
                (answer,), _, ms = await self._on_policy_thread(self._timed, self._observed, episode,
                                                                [(seq, examples[seq % len(examples)])])
                if not answer.get("ok"):
                    return None
                took.append(ms + await self._on_policy_thread(_settled_ms))
                if len(took) > 3 and time.perf_counter() > until:
                    break
        finally:
            self.end(episode)
        return slack.quantile(took[1:], 0.5)

    def _say_plans(self) -> None:
        """Each plan's outcome the clock noted since the last time, said in the server's log: a plan's answer at info,
        one that raised or handed its robot to a person - whom nobody takes here - as a warning."""
        if self._clock is None:
            return
        for ev in drain_events():
            kind, env = ev.get("ev"), ev.get("env")
            if kind == "plan.done":
                if ev.get("step") is None:
                    log.info("plan of episode %s returned None in %s ms: its plans are as they were", env, ev.get("ms"))
                else:
                    log.info("plan of episode %s in %s ms: %s", env, ev.get("ms"), ev.get("step"))
            elif kind == "plan.error":
                log.warning("plan of episode %s raised (%s): %s; it plans again at its next tick, its acts unchanged",
                            env, ev.get("kind"), ev.get("error"))

    # ── what serve() calls, on its policy thread ─────────────────────────────────────────────────────────────────────
    def _named_call(self) -> Callable[[Any], Any]:
        """call, named as the policy's own act function is - "MyModel_user.get_action_user" - where serve() names what
        it serves."""
        def call(handed: Any, seed: Any = None) -> Any:
            return self._call(handed, seed)

        cls = getattr(self._adapter, "_cls", None)
        act = (getattr(self._adapter, "_names", None) or {}).get(SeqFlags.INFER)
        call.__doc__ = self._call.__doc__
        if cls is not None and act:
            call.__name__, call.__qualname__ = act, f"{cls.__name__}.{act}"
        return call

    def _call(self, handed: Any, seed: Any = None) -> Any:
        """One act's answer - `handed` an act's handle on its episode, or an observation an act carried - or, with
        `batch`, a list of them, answered in order. `seed`: what the speed-ups' checks pass (engine.optimize), one or a
        list of them, so a policy's noise repeats from one run to the next; where they pass none, each act's own, the
        one its robot asked for."""
        self.ahead_ms = 0.0
        if self.batch is None:
            return self._one(handed, seed)
        items = list(handed)
        # one batch, as the adapter stacks it: an act of its episode handed nothing, one that carried its observation
        # (the warm-up's example) that observation observed in an episode of its own, begun here and ended once the
        # batch answered
        own = [None if isinstance(item, _Act) else f"{PLATFORM_EPISODES}once-{next(self._once)}" for item in items]
        try:
            for item, eid in zip(items, own):
                if eid is not None:
                    self._ahead(item, eid)
            return self._adapter.infer_batch(
                seeds=(list(seed) if seed is not None else
                       [item.seed if isinstance(item, _Act) else None for item in items]),
                episode_ids=[item.episode_id if isinstance(item, _Act) else eid for item, eid in zip(items, own)],
                params=[None] * len(items))
        finally:
            for eid in own:
                if eid is not None:
                    self._adapter.episode_reset(eid)

    def _one(self, handed: Any, seed: Any = None) -> Any:
        if isinstance(handed, _Act):
            return self._adapter.infer(seed=handed.seed if seed is None else seed, episode_id=handed.episode_id)
        # an act that carried its observation (the warm-up's example): an episode of its own, the observation observed,
        # then acted on, and ended
        episode_id = f"{PLATFORM_EPISODES}once-{next(self._once)}"
        try:
            self._ahead(handed, episode_id)
            return self._adapter.infer(seed=seed, episode_id=episode_id)
        finally:
            self._adapter.episode_reset(episode_id)

    def _ahead(self, observation: Any, episode_id: str) -> None:
        """The observation an act carried, observed in its own episode ahead of it, its time in ahead_ms."""
        began = time.perf_counter()
        self._observed(episode_id, [(0, observation)])
        self.ahead_ms += (time.perf_counter() - began) * 1000.0

    def _observed(self, episode_id: str, frames: list) -> list:
        return [self._adapter.observe(inputs, episode_id=episode_id, seq=seq) for seq, inputs in frames]

    def _timed(self, call: Callable, *args: Any) -> tuple:
        """On the policy's thread: (what call(*args) returns, when it began, how long it took in ms) - as every rank of
        a group runs it, what it takes to send them its arguments in it (ranks.Mirrored.run)."""
        run = getattr(self._executor, "run", None)
        began = time.perf_counter()
        answer = call(*args) if run is None else run(call, *args)
        return answer, began, (time.perf_counter() - began) * 1000.0

    async def _on_policy_thread(self, fn: Callable, *args: Any) -> Any:
        if self._executor is None:
            return fn(*args)
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn, *args)


def _said_if_raised(future: concurrent.futures.Future) -> None:
    """An episode's end that raised past its adapter, said in the log: the episode has ended whatever it raised."""
    exc = future.exception()
    if exc is not None:
        log.error("an episode's end raised %s: %s", type(exc).__name__, exc)
