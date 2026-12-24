"""
What a Policy waits for before an act or an observation goes - a worker that is starting, a place in line for a slot,
the connection to the worker - and how a stop ends the wait (`Interrupted`). A mixin `Policy` inherits
(sequence_ai/act/policy.py): act() waits out a starting worker on every call, observe() its first connect, and
wait_until_ready() opens the connection to the worker before the robot is told to go. When to ask for the next answer,
and how to play it, is the caller's own code.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as _wait_futures
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from .._core.capacity import queue_eta as _queue_eta
from .._core.reporting import CallMetrics
from .._core.rid import new_rid
from .._core.warn import warn
from ..errors import Unavailable

def _not_open_said(missed: Any) -> str:
    """The warning for a connection that was not open when the policy was ready (a DirectConnection NotOpen), in plain
    sentences: what was not done, then what the first act does about it. Where it stopped in its TCP connect to a
    worker port this machine never reached (`missed.port`), nothing is called ready, and the port and what to let
    through are said as what may stop it: one opening does not tell such a network from a worker gone before it
    answered, which the first act's reconnect replaces - the act says which (DirectConnection.post)."""
    port = getattr(missed, "port", None)
    if port is not None:
        met = missed.failed or f"its connection was still in its TCP connect after {missed.waited_s:.1f} s"
        return (f"The platform answered, but this machine did not reach its worker, on {missed.ports}: {met}. A "
                f"firewall or a proxy may stop this machine's connections to {missed.ports}: ask your network admin to "
                f"{missed.asks}, or run the robot on a network that reaches it. The first act connects again.")
    lead = "The policy is ready, but "
    if missed.stage == "connect":
        if missed.failed is None:
            return f"{lead}the connect was not done after {missed.waited_s:.1f} s. The first act waits for it."
        return f"{lead}connecting to it failed: {missed.failed}. The first act connects again."
    if missed.failed is None:
        return (f"{lead}the connection to its worker was still opening after {missed.waited_s:.1f} s. The first act "
                "waits for it.")
    return f"{lead}the connection to its worker did not open: {missed.failed}. The first act opens a new one."


def _span(seconds: float) -> str:
    """A wait in the words a person reads it in: "42 s", "9 min 2 s", "1 h 2 min"."""
    s = int(max(0.0, seconds))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def _gpu_said(gpu: Any, now: float | None = None) -> str | None:
    """Where a start stands on its GPU, as the platform said it - a ready poll's `gpu`, a warming answer's
    `details.gpu`: {"state": "held" | "waiting", "since": Unix seconds, "card"} - in the words a give-up says it in: "it
    has had its GPU (L4) since 03:40:51 EDT (9 min 2 s) and is still starting on it", or "it is still waiting for a GPU
    (L4), since … (…)", so a wait for a card is told apart from a start on one. None when it said nothing of it (a
    start not yet looked at)."""
    if not isinstance(gpu, dict) or gpu.get("state") not in ("held", "waiting"):
        return None
    card = gpu.get("card")
    named = f" ({card})" if isinstance(card, str) and card else ""
    since = ""
    try:
        at = float(gpu["since"])
    except (KeyError, TypeError, ValueError):
        at = None
    if at is not None:
        local = datetime.fromtimestamp(at, tz=timezone.utc).astimezone()
        took = (time.time() if now is None else now) - at
        face = local.strftime("%H:%M:%S %Z").strip()
        since = f" since {face if abs(took) < 86400 else f'{local:%Y-%m-%d} {face}'} ({_span(took)})"
    if gpu["state"] == "held":


        stage = gpu.get("stage")
        if isinstance(stage, str) and stage:
            try:
                began = float(gpu.get("stage_since", at))
            except (TypeError, ValueError):
                began = None
            during = f" for {_span((time.time() if now is None else now) - began)}" if began is not None else ""
            return f"it has had its GPU{named}{since} and has been {stage}{during}"
        return f"it has had its GPU{named}{since} and is still starting on it"
    return f"it is still waiting for a GPU{named}{',' if since else ''}{since}"








FRESH_S = 5.0





RUN_WAIT_S = 30.0



START_WAIT_S = 600.0
RUN_WAIT_NAMED = f"the {RUN_WAIT_S:.0f} s an act waits once its robot runs"


_OBSERVE_HINT = ("; or connect(..., observe=your_read_function): act() then reads the robot itself, and again after a "
                 "wait")


_EPISODE_STARTING = "is still starting episode "


def waited(waited_s: float, age_s: float, number: int, *, held_by: Optional[str] = None,
           said: Optional[str] = None, stopped: Optional[str] = None) -> Unavailable:
    """What an act raises where a wait for its worker left the newest observation it would go on older than FRESH_S: how
    long it waited, that neither that observation nor the act was sent, that the worker is up now - and, in its hint, how
    to go on in a loop and in a script. Unavailable, details.reason "waited": a loop that holds its arm and goes on at an
    Unavailable, as the docs' does, observes again and is answered.
    `held_by`: what held the act where it was no worker coming up (DirectConnection.post) - "network", this machine's
    network: its tries lost to it and the reconnects after them, or its answer held up on the way, past FRESH_S;
    "worker", its worker (busy with other robots, going away, a copy stuck, a secret rotated); "platform", its lease's
    renewal, which the act waited for; "away", its picture kept
    for it while the robot had no connection to its worker, older than FRESH_S as it goes. Said in those words; the same
    reason, so every loop that holds its arm at a "waited" observes again and asks afresh.
    WHY: an act on its way as the network drops would otherwise be answered, once the network is back, from the picture
    made before it - sent again on a connection made anew, or its answer arriving late - and move the robot by a scene
    long gone.
    `stopped`: what the copy of the policy the robot was on stopped of, where no act was answered since - said first,
    and details["cause"]: where copies stop one after another, how long each held an act says nothing of why.
    `said`: its worker's own answer where it did not take the act (429), said first, in its words. Where it had no room
    for it - every copy serving another robot, or none able to take a new episode - the hint is what to do where acting
    again meets the same; where it was still starting the act's episode (_EPISODE_STARTING), to act again.
    details["words"]: what held the robot, in words with no seconds in them - the seconds stay in details, for
    programs reading the structured error."""
    details = {"reason": "waited", "waited_s": round(waited_s, 1), "observation_age_s": round(age_s, 1),
               "observation": number}
    if stopped and (not said or _EPISODE_STARTING in said):
        why = ("a batch this robot's act was in failed" if stopped == "batch_failed" else
               f"the copy of the policy that held this episode stopped ({stopped})")
        return Unavailable(
            f"{why}, and this act waited {waited_s:.0f} s: the observation it would be answered from was made "
            f"{age_s:.0f} s ago, so it was not answered from it, and the robot is not moved by a scene that is gone",
            retryable=True,
            details={**details, **({"held_by": held_by} if held_by else {}), "cause": stopped,
                     "words": f"{why}, and the picture its act would be answered from grew too old to move by"},
            hint="hold the arm still, observe() again and act() on this same policy: it is answered from the new "
                 "observation" + _OBSERVE_HINT)
    if held_by is None:
        return Unavailable(
            f"waited {waited_s:.0f} s for its worker to come up, and the newest observation was made {age_s:.0f} s "
            "ago, before that wait: neither it nor this act was sent, so the robot is not moved by a scene that is "
            "gone - the worker is up now",
            retryable=True,
            details={**details, "words": "its worker came up after the picture its act would go on had grown too "
                                         "old to move by, so the act was not sent"},
            hint="in a loop, catch it, observe again and act(); in a script, call policy.wait_until_ready() before its "
                 "first observe(), or run it again now" + _OBSERVE_HINT)
    if held_by == "away":


        return Unavailable(
            f"the observation this act would go on was made {age_s:.0f} s ago, while this robot had no connection to "
            "its worker: neither it nor this act was sent, so the robot is not moved by a scene that is gone",
            retryable=True,
            details={**details, "held_by": held_by,
                     "words": "the picture its act would go on was made while it had no connection to its worker, "
                              "and grew too old to move by"},
            hint="observe() again and act() on this same policy: it is answered from the new observation"
                 + _OBSERVE_HINT)
    if said and _EPISODE_STARTING not in said:

        return Unavailable(
            f"{said}: its worker held this act {waited_s:.0f} s, and the observation it would be answered from was "
            f"made {age_s:.0f} s ago: it was not answered from it, so the robot is not moved by a scene that is gone",
            retryable=True,
            details={**details, "held_by": held_by,
                     "words": "its worker had no room for its act until the picture it would be answered from was too "
                              "old to move by"},
            hint="hold the arm still: with no room on its worker, acting again meets the same - wait for another "
                 "robot's episode there to end, or let the deployment start more workers (its max_gpus, which "
                 "`sequence policy set` raises)")
    who = {"network": "this machine's network", "platform": "the platform"}.get(held_by, "its worker")
    what, by = f"{who} held this act", f"{who} held its act"
    first = f"{said}: " if said else ""
    return Unavailable(
        f"{first}{what} {waited_s:.0f} s, and the observation it would be answered from was made {age_s:.0f} s ago: it "
        "was not answered from it, so the robot is not moved by a scene that is gone",
        retryable=True,
        details={**details, "held_by": held_by,
                 "words": f"{by} until the picture it would be answered from was too old to move by"},
        hint="hold the arm still, observe() again and act() on this same policy: it is answered from the new "
             "observation" + _OBSERVE_HINT)


def _network(exc: Unavailable) -> bool:
    """Whether `exc` is this machine's network not reaching the platform (or a server of the robot's own) - a read that
    timed out, a connection refused, reset or cut on the way (the transport's, its cause), or a worker that could not be
    reached through every reconnect (DirectConnection.post) - rather than an answer the other end gave."""
    if isinstance(exc.__cause__, httpx.TransportError):
        return True

    return (exc.message.startswith(("worker unreachable after", "worker unreachable:"))
            or " could not be reached after " in exc.message
            or (exc.message.startswith("the server at ") and " could not be reached:" in exc.message))


def _nothing_there(exc: Unavailable, server: str) -> bool:
    """Whether a server of the robot's own was not reached because none runs at its address, the network to it being
    fine: an address of this machine's own (127.0.0.1, localhost), which no network is on the way to, or a connection
    its machine refused - it answered that no program listens there."""
    host = (urlsplit(server).hostname or "").lower()
    return (host in ("localhost", "::1") or host.startswith("127.")
            or "refused" in f"{exc.message} {exc.__cause__ or ''}".lower())


def unreached(exc: Unavailable, tried_s: float, server: str | None = None) -> Unavailable:
    """What a call raises where this machine's network did not reach the platform - or `server`, a server of the robot's
    own, by its address - for the `tried_s` it tried (_network): that it is this machine's network, for how long, what
    to do with the arm, and that the same policy goes on once the network is back - it connects again by itself. Where
    no server runs at `server` (_nothing_there), that is said, and not the network's. Unavailable, details.reason
    "network" either way, the cause beside it: a loop holds its arm and goes on at both.
    WHY: a bare "request timed out after 30.0s" says neither whose network dropped nor that the same handle answers
    again, within seconds, once it is back.
    Where the platform answered the act's every reconnect and its worker it named was what this machine's network did
    not reach (exc.details["worker_port"], DirectConnection.post) - a firewall or a proxy that lets the platform through
    and not the worker - that is said, with the port to let through: never that the platform was not reached, nor the
    worker's host (a robot is never shown where its worker is: worker_transport._post_act). Where that network lets
    nothing through to the port at all (details["port_stopped"], DirectConnection._port_stopped), who lets it through
    is said too, and no word to act again, as acting again on that network meets the same.
    details["words"]: the same, with no seconds in them, for a loop that says why it holds its arm (waited())."""
    port =(exc.details or {}).get("worker_port")
    ports = " or ".join(f"port {p}" for p in (exc.details or {}).get("worker_ports", [port]))
    if server is not None and _nothing_there(exc, server):
        what, back = f"no server answered at {server}", "it runs again"
        words = f"no server answers at {server}"
    elif port is not None and (exc.details or {}).get("answered_before"):
        what = "the platform answered, but its worker no longer answered this machine"
        back = "it answers again or the platform places the robot on another"
        words = "the platform answered, but its worker no longer answers this machine"
    elif port is not None and exc.details.get("port_stopped"):

        words = f"the platform answered, but this machine's network does not let it reach its worker, on {ports}"
        took = f", for {tried_s:.0f} s" if tried_s >= 0.5 else ""
        return Unavailable(
            f"the platform answered, but this machine's network did not let it reach its worker, on {ports}{took} "
            f"({exc.message}): hold the arm still - on this network every act meets the same until it lets this "
            f"machine's connections out to {ports}",
            status=exc.status, retryable=True, request_id=exc.request_id,
            details={**exc.details, "reason": "network", "tried_s": round(tried_s, 1),
                     "words": f"{words}: {exc.hint}" if exc.hint else words},
            hint=exc.hint)
    elif port is not None:
        what = f"the platform answered, but this machine's network did not reach its worker, on {ports}"
        back = "it is reached"
        words = f"the platform answered, but this machine's network does not reach its worker, on {ports}"
    else:
        where = f"the server at {server}" if server else "the platform"
        what, back = f"this machine's network did not reach {where}", "the network is back"
        words = f"this machine's network does not reach {where}"

    retry = f"once {back}"
    if "again_in_s" in exc.details:
        retry = f"after the reconnect wait above and once {back},"
    return Unavailable(
        f"{what} for {tried_s:.0f} s ({exc.message}): hold the arm still, and {retry} call observe() and act() on "
        "this same policy again - it connects again by itself",
        status=exc.status, retryable=True, request_id=exc.request_id,
        details={**exc.details, "reason": "network", "tried_s": round(tried_s, 1),

                 "words": f"{words}: {exc.hint}" if exc.hint and (port is not None or server) else words},

        hint=(f"{exc.hint}; " if exc.hint else "") + "in the robot's loop, catch sequence_ai.errors.Unavailable, hold "
             "the arm and go on to the next step, as the docs' loop does")


def _not_up(model: str, body: dict, wait_for: _StartWait, gateway: Any) -> Unavailable:
    """What an act raises where a server of the robot's own was still not up for it at the act's bound (_until_up), by
    what its latest /ping found (OwnGateway.get, `body`): a 503 while it warms up - still not serving; a 503 with no
    seat for this robot - the server's own why; no connection at all (`stopped`: refused where it answered before;
    `unreached`: never answered, or no answer in time) - the server not reached, said as that: for how long, how its
    connections failed, that sequence serve there may have stopped or this machine's network may not let the connection
    through, and how to check. Unavailable, warming - a loop that holds its arm at it goes on.
    WHY apart: a server never reached, said as "still not serving", would be put down to the policy, with nothing of
    the network nor what to check."""
    bound = f"{wait_for.after():.0f}"
    status = body.get("status")
    if status == "no_seat":
        return Unavailable(f"{model} had no seat for this robot after {bound}s ({wait_for.why()}), giving up: "
                           f"{body.get('why')}", status=503, warming=True)
    if status not in ("stopped", "unreached"):
        return Unavailable(f"{model} was still not serving after {bound}s ({wait_for.why()}), giving up",
                           status=503, warming=True)
    address = body.get("address") or getattr(gateway, "base_url", None) or "its address"
    failed = body.get("failed")
    seen = ("it answered before, and now its connections were refused" if status == "stopped"
            else "its connections were refused" if failed == "refused"
            else "its connections had no answer" if failed == "no answer"
            else f"its connections failed ({failed})" if failed
            else "nothing answered there")
    why = body.get("why")
    return Unavailable(
        f"{model}: could not reach the server at {address} for {bound} s ({wait_for.why()}), giving up: {seen} - "
        "sequence serve there may have stopped, or this machine's network may not let the connection through",
        status=503, warming=True,
        hint=(f"{why}; " if why else "") + f"check that sequence serve still runs at {address} and that this machine's "
             f"network lets it through: from this machine, curl {address}/ping answers once both hold")






_UNSAID_WAIT_S = 1800.0


class _StartWait:
    """How long a wait for a worker to start may go on: the caller's own bound when given (`budget_s`:
    startup_timeout_s, wait_until_ready's timeout_s), else _UNSAID_WAIT_S from the robot's first ask - every unbounded
    wait's length, as the platform names no deadline for a start: its gateway sends no `start_deadline_in_s`, in a
    warming answer's details or a ready poll's body. A deadline it named would be followed - the seconds it still gives
    the start, counted on this machine's monotonic clock, so a robot's clock that is off (a Jetson before NTP) does not
    move it, the earliest said kept: the platform's for one start only ever stays or shrinks, and a start it ends is
    followed by another with a later one, which this wait does not follow - a robot is not held through start after
    start.
    WHY one it named would be followed: the platform gives a start a card's wait and then what its start takes - more
    than 1800 s for a slow one - so a wait of the SDK's own, counted from the robot's first ask, would give up on a
    start the platform still runs, and the machine it got would be ended for nothing.
    WHY the gateway is not made to name one: every sequence-ai already installed would then wait as long as it says, no
    longer 1800 s - a change, unasked, of how long the robots out there wait."""

    def __init__(self, budget_s: float | None, named: str = "startup_timeout_s") -> None:
        self.began = time.monotonic()
        self.budget_s = budget_s
        self.named = named
        self._platform: float | None = None

    def saw(self, said: Any) -> None:
        """Take the platform's deadline for the start from an answer: a ready poll's body, a warming answer's details."""
        try:
            in_s = float(said["start_deadline_in_s"])
        except (KeyError, TypeError, ValueError):
            return
        at = time.monotonic() + max(0.0, in_s)
        self._platform = at if self._platform is None else min(self._platform, at)

    @property
    def bounds_a_line(self) -> bool:
        """Whether a wait in line for a slot ends here: the caller's own bound does; without one the platform ends a line
        itself, at the deployment's queue_timeout_s (a 503 queue_timeout, raised with its sentence)."""
        return self.budget_s is not None

    @property
    def deadline(self) -> float:
        """When the wait ends, on the monotonic clock."""
        if self.budget_s is not None:
            return self.began + self.budget_s
        return self._platform if self._platform is not None else self.began + _UNSAID_WAIT_S

    def waited(self) -> float:
        return time.monotonic() - self.began

    def after(self) -> float:
        """The seconds a give-up says it waited: the caller's own bound as they set it, else how long it waited."""
        return self.budget_s if self.budget_s is not None else self.waited()

    def after_text(self) -> str:
        """For a worker wait error, keep the configured seconds exact and round measured time to whole seconds."""
        if self.budget_s is None:
            return f"{self.waited():.0f}"
        return str(self.budget_s).removesuffix(".0")

    def why(self) -> str:
        """What bounded the wait, as a give-up names it."""
        if self.budget_s is not None:
            return self.named
        return ("the platform's deadline for this start" if self._platform is not None
                else f"{_UNSAID_WAIT_S:.0f}s, the wait when the platform names no deadline")

    def until(self) -> str:
        """How long the wait may still go on, as a notice says it."""
        if self.budget_s is not None:
            return f"{self.named}={self.budget_s:.0f}"
        return f"{max(0.0, self.deadline - time.monotonic()):.0f}s left until {self.why()}"


class Interrupted(BaseException):
    """
    Raised out of a wait - act()'s for a starting worker or a slot, observe()'s first connect, wait_until_ready() - when
    `Policy.interrupt()` stops it.

    BaseException and not Exception on purpose: a caller's code around the wait is entitled to `except Exception` around
    its own hardware errors, and an interrupt that such a handler could swallow would leave the robot waiting after a stop
    was requested.
    """


class _Waits:
    """The waits under act(), observe() and wait_until_ready(), for `Policy`. Every attribute it reads is set by
    `Policy.__init__`."""

    def _open_connection(self, *, wait_s: float | None = None) -> None:
        """
        Connect, and open the connection to the worker, once the platform says the policy is ready (wait_until_ready),
        so the act the robot then sends at once waits for neither (DirectConnection.connect_ahead). Waited for at most
        the connection's own timeout, or `wait_s`. A connection that failed, or was still opening then, does not hold the
        robot: a warning says so and the first act connects, or opens its own. An interrupt() during the wait ends it
        (Interrupted), as it ends wait_until_ready()'s polling. A transport with no worker connection of its own (the
        gateway's) has none to open.
        """
        ahead = getattr(self._t, "connect_ahead", None)
        if ahead is None:
            return


        stop = None if self._interrupt.is_set() else self._interrupt
        missed = ahead(wait=True, wait_s=wait_s, stop=stop)
        if stop is not None and stop.is_set():
            raise Interrupted()
        if missed is not None:
            warn(_not_open_said(missed))

    def _own_wait_said(self, *, first: bool = False) -> Any:
        """A wait for a server of the robot's own, said while nothing answers there (OwnGateway.waited_for): what
        wait_until_ready() is in, with `with`. `first`: an act, or an observe()'s connect, which is such a wait only
        until something has answered there - a server that has the act is running it. Nothing is said of the platform,
        whose waits say what they wait for, nor to a program with an on_warming= of its own, which took the notices of
        a wait over."""
        gateway = getattr(self._t, "_gateway", None)
        waited_for = getattr(gateway, "waited_for", None)
        if waited_for is None:
            return nullcontext()
        from .policy import _default_warming_notice

        if self._on_warming is not _default_warming_notice:
            return nullcontext()
        if not first:
            return waited_for()
        if self._served_once or gateway.heard:
            return nullcontext()

        return waited_for(lambda: getattr(getattr(self._t, "_worker", None), "resumes", None) is not None)

    def _await_connect(self, budget_s: float | None, *, wait_for: _StartWait | None = None) -> None:
        """
        Connect - the handshake a first act makes - waiting out a worker that is starting, or a place in line, as an
        act does (_wait_out), for at most `budget_s` - or, None, _UNSAID_WAIT_S from its first ask, as the platform
        names no deadline for a start (_StartWait): what observe() does before its first observation, which needs the
        policy's declaration to be handed over. `wait_for`: a wait under way to go on with, to its own deadline - an
        act's, waiting for its worker with no act sent (_until_up).
        """
        wait_for = wait_for if wait_for is not None else _StartWait(budget_s)
        t_wait0 = wait_for.began
        while True:


            metrics, t0 = CallMetrics(rid=new_rid()), time.monotonic()
            try:
                with self._own_wait_said(first=True):
                    self._t.handshake()
                return
            except Unavailable as exc:
                metrics.total_ms = (time.monotonic() - t0) * 1000.0
                self._report_failed(metrics, exc)
                self._wait_out(exc, wait_for, t_wait0)
            except Exception as exc:
                metrics.total_ms = (time.monotonic() - t0) * 1000.0
                self._report_failed(metrics, exc)
                raise

    def _age(self, episode: Any) -> float | None:
        """How long ago the newest observation of `episode` was handed to observe() (Policy._handed_at, by the monotonic
        clock); None where none was."""
        handed = getattr(self, "_handed_at", {}).get(episode)
        return None if handed is None else time.monotonic() - handed

    def _fresh_after_wait(self, episode: Any, wait_for: _StartWait) -> None:
        """An act that waited for its worker (_wait_out): where the newest observation of its episode is now older than
        FRESH_S, its worker is waited for until it is up, with no act sent (_until_up) - and then, none newer handed over
        meanwhile from another thread, the act raises (waited) and so does every act of the episode until its next
        observation is sent (DirectConnection.refuse_after_wait): none is answered from one made before the wait. A wait
        that leaves it within FRESH_S - a worker changed, a connection made again - lets the act go on. A cold start and
        a wait mid-run are held alike."""
        age = self._age(episode)
        if age is None or age <= FRESH_S:
            return
        self._until_up(wait_for)
        age = self._age(episode)
        if age is None or age <= FRESH_S:
            return
        refuse = getattr(self._t, "refuse_after_wait", None)
        if refuse is None:
            raise waited(wait_for.waited(), age, 0)
        raise refuse(episode, wait_for.waited(), age)

    def _until_up(self, wait_for: _StartWait) -> None:
        """Wait until the worker an act waits for is up, sending no act: the platform's connect waited out as observe()'s
        first one is (_await_connect, to the act's own deadline) - it seats the robot on a running worker - and then a
        server of the robot's own asked its /ping (OwnGateway.get) every poll_s until it says it serves, as
        wait_until_ready() asks it. Past the act's deadline, Unavailable as a wait for a start gives up; interrupt()
        ends it (Interrupted). WHY no act: one that its worker took would be answered from the observation the wait made
        too old, and a policy that keeps an episode's state would have acted on it. (FRESH_S)"""
        self._await_connect(None, wait_for=wait_for)
        gateway = getattr(self._t, "_gateway", None)
        if not getattr(gateway, "own", False):
            return
        poll_s = float(getattr(gateway, "poll_s", 0.5))
        with self._own_wait_said():
            while not (body := self._ready_body()).get("ready"):
                if time.monotonic() >= wait_for.deadline:

                    raise self._gave_up(_not_up(self._model, body, wait_for, gateway))
                self._pause(min(poll_s, max(0.0, wait_for.deadline - time.monotonic())))

    def _wait_out(self, exc: Unavailable, wait_for: _StartWait, t_wait0: float) -> None:
        """One answer of a worker not ready for the robot yet, met while waiting for it (an act, _await_connect):
        `queued` - in line for a slot - asked again at the pace the key's rate limit allows, `warming` at the server's
        own retry_after_s, each said as it goes and within `wait_for`'s deadline; any other, or one past the deadline,
        raised. An interrupt() ends the wait (Interrupted)."""
        wait_for.saw(exc.details)
        if exc.queued:




            wait = self._queue_wait_for(exc)
            if wait_for.bounds_a_line and time.monotonic() + wait > wait_for.deadline:
                raise self._gave_up(Unavailable(
                    f"{exc.message}; still queued after {wait_for.after_text()}s ({wait_for.why()}), "
                    "giving up",
                    status=exc.status, code=exc.code, body=exc.body, details=exc.details,
                    retry_after_s=exc.retry_after_s, request_id=exc.request_id, hint=exc.hint,
                )) from exc


            self._say_queued(exc.queue_position, _queue_eta(exc), time.monotonic() - t_wait0,
                             exc.details.get("reason"), exc.hint, details=exc.details)
            if self._interrupt.wait(wait):
                raise self._gave_up(Interrupted())
            return
        if not exc.warming:
            if _network(exc):
                raise self._unreached(exc, wait_for.waited()) from exc
            raise exc

        wait = max(1.0, float(exc.retry_after_s or 5.0))
        left = wait_for.deadline - time.monotonic()
        if wait > left:

            gpu = _gpu_said(exc.details.get("gpu"))
            eta = exc.details.get("eta_s")

            gave_up = (f"ready in about {math.ceil(eta)} s, more than the {math.floor(left)} s left of {wait_for.why()}: "
                       "given up now"
                       if isinstance(eta, (int, float)) and eta > left > 1.0 else
                       f"still warming after {wait_for.after_text()}s ({wait_for.why()}), giving up")
            raise self._gave_up(Unavailable(
                f"{exc.message}; {gave_up}" + (f"; {gpu}" if gpu else ""),
                status=exc.status, body=exc.body, hint=exc.hint, details=exc.details,
                retry_after_s=exc.retry_after_s, warming=True, job_id=exc.job_id,
            )) from exc





        from .policy import _default_warming_notice

        if self._on_warming is _default_warming_notice:
            self._say_stage(exc.details, wait_for)
        else:
            self._on_warming(wait_for.waited(), wait)


        if self._interrupt.wait(wait):
            raise self._gave_up(Interrupted())

    def _unreached(self, exc: Unavailable, tried_s: float) -> Unavailable:
        """unreached(), naming where this robot's calls go: the platform, or a server of the robot's own at its
        address."""
        gateway = getattr(self._t, "_gateway", None)
        own = getattr(gateway, "own", False)
        return unreached(exc, tried_s, gateway.base_url if own else None)

    def _gave_up(self, exc: BaseException) -> BaseException:
        """`exc`, the end of a wait for a worker or a seat - given up, or stopped by interrupt() - said first to the
        connect it was in (DirectConnection.connect_stopped): failed in the stage it waited in, or dropped unsaid."""
        stopped = getattr(self._t, "connect_stopped", None)
        if stopped is not None:
            stopped(None if isinstance(exc, Interrupted) else exc)
        return exc


    def _ensure_pool(self) -> ThreadPoolExecutor:
        """The one thread an act's HTTP call runs on while its caller's thread watches for a stop
        (_post_interruptible), made on first use."""
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sequence-ai-act")
        return self._pool

    def _post_interruptible(self, payload: dict[str, Any], rid: str, metrics: Any, *,
                            waits_until: float | None = None, waits_named: str | None = None,
                            give_up: Any = None) -> Any:
        """One act - a call, or of your own inputs - that a stop can still cut through: its POST on the act's thread, the
        caller's watching for interrupt(), so a stop does not wait out a slow answer.
        `waits_until`: once its robot runs, when what its tries wait for - its worker reached again, room on it - ends
        (DirectConnection.post); `waits_named` is how an error names that limit. `give_up`: asked each turn whether
        to wait no more (_watched) - connect(observe=)'s, as its picture turns FRESH_S old
        (chained._Chained._overdue)."""
        more: dict[str, Any] = {} if waits_until is None else {"waits_until": waits_until}

        if waits_named is not None:
            more["waits_named"] = waits_named
        before = getattr(self, "_act_future", None)
        fut = self._ensure_pool().submit(lambda: self._t.post("/v1/act", payload, rid=rid, metrics=metrics, **more))
        self._act_future = fut
        with self._own_wait_said(first=True):
            try:
                return self._watched(fut, give_up)
            finally:
                if fut.cancelled():


                    self._act_future = before

    def _watched(self, fut: Any, give_up: Any = None) -> Any:
        """`fut`'s result, the caller's thread watching for interrupt() meanwhile (Interrupted) - and, `give_up` given,
        asking it each turn whether to wait no more: what it returns is raised. A request on its way is left to come: its
        answer goes to its own request, which no act reads again (each act posts its own, under its own request id). A
        stopped act's request not sent yet - waiting on the act's one thread behind a call still running, as an act with
        no observe= has it after one stopped - is never sent: sent later, it would spend the policy's time on an answer
        no act takes. An act given up on has none such: under observe= an act asks only once the call before it has
        ended (chained._Chained._after_the_call_before), so its own request is on its way as its time runs out."""
        while not fut.done():
            if self._interrupt.is_set():
                fut.cancel()
                raise Interrupted()
            stop = give_up() if give_up is not None else None
            if stop is not None:
                raise stop
            _wait_futures([fut], timeout=0.02)
        return fut.result()

    def _pause(self, seconds: float) -> None:
        """Wait `seconds` before asking again, an interrupt() ending the wait (Interrupted)."""
        if self._interrupt.wait(max(0.0, seconds)):
            raise Interrupted()
