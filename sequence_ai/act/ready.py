"""
What a Policy says of the policy it reaches before that can answer: ready(), wait_until_ready() and connect()'s own
wait as they are asked, and what a wait prints on stderr - its stage, the encoders loading. The waits themselves stay in
policy.py (_wait_ready, _poll_until_ready), beside the act path whose clock they share. A mixin `Policy` inherits.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any

from .._core import marked_observe as _marked
from .._core import told_to_stop as _stop
from .._core.names import name_or_id
from ..errors import Unavailable
from .types import Ready
from .waits import _about, _ConnectWait, _span, _StartWait



SAY_WAITED_S = 30.0


def _default_warming_notice(waited_s: float, retry_s: float) -> None:
    """Say that a wait is happening, in the caller's terms rather than the wire's.

    WHY this is not `warnings.warn`: a warning reads as "you did something questionable", and
    a cold start is neither the caller's fault nor a mistake. It is also emitted once per
    Python warning registry by default, so the second and later notices during a
    twenty-minute wait vanish -- exactly when a human most needs to see that something is
    still happening.

    It says that the machine is being started, and no time at all: not how long is left - the
    platform sends no estimate of a cold start, only when to ask again (`retry_s`, 2 s), and printed
    as "about 2s to go" that read as nearly done for the whole of a 139 s wait - nor how long it has
    been, a number of seconds the user's rule keeps off everything a user reads; each line again
    says it is still going. On stderr, because a robot's program writes its own data to stdout.


    """
    print(f"[sequences] {_NO_STAGE}", file=sys.stderr, flush=True)









_STAGE_WORDS = {"card": "getting the closest GPU available",
                "boot": "starting up the GPU",
                "files": "fetching the model's image and weights",
                "loading": "loading the model"}
_CPU_STAGE_WORDS = {"card": "getting the closest machine available",
                    "boot": "starting up the machine"}
_SLOW = ", slower than its start usually takes"



_NO_STAGE = "starting the machine for the model, which can take minutes"
_MINUTES = ", which can take minutes"

_UNREAD = frozenset({"database_busy", "seat_unwritten", "ban_list_unread"})
_BUSY = "the platform's database is busy: asking again"


def _stage_words(said: dict) -> str | None:
    """Where the start a ready poll's answer stands for is (its `stage`), in its words - a deployment on CPU's (`cpu`)
    without the word GPU -, slower than its start usually takes where the platform says it is past it; None where it
    names no stage."""
    stage = said.get("stage")
    if not isinstance(stage, str) or not stage:
        return None
    words = (_CPU_STAGE_WORDS if said.get("cpu") else {}).get(stage) or _STAGE_WORDS.get(stage, stage)
    return words + (_SLOW if said.get("eta_unknown") == "past_expected" else "")


class _Ready:
    """ready(), wait_until_ready() and what a wait says, for `Policy` (the module's docstring)."""

    @_stop.ours
    def ready(self) -> Ready:
        """
        Is the model loaded and able to serve? Returns `(ready, eta_seconds)` - a `Ready`, which also says, once a
        worker serves, the card it runs on (`card`) and what that card costs an hour (`gpu_usd_per_hour`; its CPU and
        memory are billed on top: `usd_per_hour` has them in).

        Does not block, does not need an observation, and the poll is not billed. Polling starts nothing: a poll only
        looks at what this robot holds. While it holds nothing - no seat, no worker starting for it, no place in line -
        `ready` is False and the answer says `cold` (its `status`), and `wait_until_ready()` then connects: that seats
        the robot on a running worker with room, or starts a worker for it on the closest GPU available - or puts
        it in line. A worker started for it is
        billed from the moment its machine has its GPU, its start included.

        Poll it every few seconds - as `wait_until_ready()` does (`poll_s`, 5 s). Each poll is one request, and a key
        makes up to 2,400 requests a minute, which every robot on it shares, with its connects and keepalives; acts go
        to the worker and do not count. All of an account's keys together make up to 24,000. A robot polling every
        0.5 s spends 120 of them a minute: twenty such robots spend all of a key's, and the key's requests are refused
        (429) until the minute rolls on.

        While a worker's start is getting its GPU it is (False, None), and the returned Ready's eta_unknown is
        "waiting_for_card", since how long that takes is not known in advance. Once it has its GPU, eta counts down to
        when the start should serve, and only ever down. A deployment on CPU does the same, with a machine in place of
        the GPU. Past what its start should take it is None and `eta_unknown` is "past_expected", or "no_history" for a
        deployment that has started fewer than three times; where the platform has no estimate it is a typical cold
        start, 120 s. The `stage` of GET /v1/act/ready's answer says where the start is: "card", "boot", "files" or
        "loading".

        The answer is for this robot: while it waits in line - put there by its connect, its deployment holding its
        `max_gpus` with every slot taken, or its `max_robots` connected - `ready` is False though a worker is up. The returned `Ready` then says where
        it stands: `queued` is True and `queue_position` its place; its body's `seat_note` says when the seats it waits
        for come back. A poll takes no seat: in line, the robot's connect asks for one at the line's pace (the answer's
        `retry_after_s`: 1 s at the head of the line, 5 s behind it), and says why it waits and about how long - as
        `wait_until_ready()` and `act()` do.

        A seat follows the Policy that holds it: given back the moment that Policy closes (`close()`, the end of a
        `with`) or its process exits or is told to end (SIGTERM, SIGHUP), and within 60 s of a crash; while the Policy
        is open it is kept by a background keepalive, and a seat holds its worker, billed as it runs, whether or not the
        robot acts, with no limit: a robot may stay connected to several policies and act on one at a time. A model the
        platform runs itself on a GPU ("system-pi05-droid") gives that GPU back after 30 minutes with no act:
        wait_until_ready() starts another. One of the platform's robot-use agents ends an episode its robot has sent
        nothing for in 60 s, as its model calls cost the account while it runs, and refuses the acts after it until
        end_episode() starts another. A worker's `idle_timeout` runs from when the robot goes. So is what its connect
        gives this robot before its first act - its seat, the worker started for it, its place in line, which its polls
        keep - so a robot that gives up waiting frees them at once, or within 60 s when it is killed. A robot whose seat
        went takes one again at its next act, or waits in line.
        """
        asked = time.monotonic()
        body = self._ready_body()
        if self._acted_on is None or threading.current_thread() in (self._observed_on, self._acted_on):


            self._robots_waits.asked(asked, bool(body.get("ready")))
        return Ready(bool(body.get("ready")), body.get("eta_s"), body.get("card"), body)

    def _ready_body(self) -> dict:
        """The raw `/v1/act/ready` answer: {ready, eta_s, status}, status being `building` (the image is
        still being built — no worker can start yet), `starting` (the worker it holds a place on is booting), `ready`
        (it holds a seat on a running worker), `queued` (this robot waits in line for a slot: `queue_position`, and
        `retry_after_s` for when its connect asks again), or `cold` (it holds nothing: its connect places it, which
        wait_until_ready() sends - a poll only looks, and starts nothing). A starting answer says how long a robot stays
        in line for its card (`start_wait_s`), which no start is held to. It names this robot's session, so the
        platform answers for this robot: a
        deployment that holds its max_gpus with every slot taken, or has its max_robots connected, is not ready for it
        though a worker is up.
        
"""
        self._assert_open()
        session = getattr(self._t, "session", None)

        query = f"model={name_or_id(self._model)}" + (f"&session={session}" if session else "")
        reaches = getattr(self._t, "reaches", None)
        query += f"&reaches={reaches}" if reaches else ""
        try:
            return self._t.get(f"/v1/act/ready?{query}")
        except Unavailable as exc:
            if exc.status != 429:
                raise


            raise Unavailable(
                f"{exc.message} - each ready() poll is a request, and so is each of your other robots': poll every few "
                "seconds, as wait_until_ready() does (every 5 s), or at the line's retry_after_s",
                status=exc.status, code=exc.code, body=exc.body, details=exc.details,
                retry_after_s=exc.retry_after_s, request_id=exc.request_id, hint=exc.hint) from exc

    def wait_until_ready(self, timeout_s: float | None = None, poll_s: float = 5.0) -> float:
        """
        Block until the model can serve. Returns the seconds spent waiting.

        **Call this before your control loop, not inside it.** Loading pi0.5 on an L4 takes
        117-125 s for a worker that reads its deployment's compile cache - what a robot waking a
        scaled-to-zero deployment waits for; the first worker, the build check `sequence deploy` waits
        for, compiles and takes 275-363 s - and a chunk's execution budget is 533 ms, so a cold
        first `act()` is hundreds of times the budget it lives in, and there is no way for the
        loop to tell that apart from a slow model, because both arrive as one long request.
        




        before — the loop's first iteration absorbs the cold start and the timing is unreadable
        after  — connecting is its own phase; every iteration after it measures the model

            policy.wait_until_ready()        # once, before the robot needs to move
            while running:
                policy.observe(observe())
                for step in policy.act().steps:
                    robot.step(step)

        Called in the middle of a run, after an act() that raised, observe() after it: an observation that this wait
        left more than 5 s old is not acted on (Unavailable, details.reason "waited").

        It places the robot itself: its polls only look, and while one says the robot holds nothing (`cold`) it
        connects - at most once every `poll_s` - which seats the robot on a running worker with room, starts a worker
        for it on the closest GPU available, or puts it in line. In line, its connect asks for a seat again at the
        line's pace (the answer's `retry_after_s`), saying where it stands and why (`on_queue`), until it is seated or
        the platform's queue_timeout_s ends the line; while a worker starts for it, or its version builds, it only
        polls, every `poll_s` - sooner while a worker starts, when the platform's answer says so (`retry_after_s`), as
        when it is nearly up.

        Once it is seated, the connection to the worker is opened before it returns - the TLS handshake done and the
        worker's certificate checked - so an act sent at once waits for neither, and from then on the robot holds its
        place on the worker as a first act would have given it. That takes at most 30 s, or connect(timeout_s=)
        where that is shorter. A connection that fails, or is still opening then, does not hold it: a
        warning says so, and the first act connects or opens its own. Where it stopped in its TCP connect to the
        worker's port, as a proxy or a firewall that lets port 443 alone out stops it, the warning calls nothing ready
        and says that port and what may stop it; an act that still does not reach it raises Unavailable saying so.

        With connect(pictures="keyframes") or "auto" - not "exact", the default, whose pictures go as they are, through
        no encoder - the encoders a camera picture may load - sequence_ai.base's
        codec, PyAV and its H.264 encoder - load meanwhile, on a thread of their own, and this returns once they have
        (within `timeout_s`; past it, the first picture waits for the rest): their first load after an install takes
        seconds - 10-21 s on a Mac, while macOS checks each library PyAV brings - which the robot's first act would
        wait for otherwise (marked_observe.warm). Not where a server of your own says its robots send no video (its
        /ping's "video": its policy's example holds no camera picture): nothing loaded, nothing waited for. Where it
        said nothing yet, they load at once, as before. A wait for them past a second is said on stderr, once.

        A server of your own (connect("http://...")) is asked its GET /ping every half second, naming this robot: one
        that seats its robots (sequence serve of a policy that declares hz) is not ready for it while it has no seat
        for it - a robot it seats gives its seat up as it closes, at the end of its `with` - and at the bound the wait
        raises Unavailable, reason not_seated, with the server's why. Its first act takes the seat. While nothing
        answers there, a line on stderr says so after 3 s, and again every 15 s: the address, and that Ctrl-C stops the
        wait. Not for a Policy opened with an on_warming= of its own, which hears a wait's notices in their place.

        Interruptible: `interrupt()` during the wait raises out of it rather than making the
        caller sit through the remaining poll interval — a cold start is long enough that a stop
        issued inside one has to take effect inside it too.

        `timeout_s` bounds the wait from its start. Unset, the policy's `startup_timeout_s` (connect()) bounds it, in
        line or not, as it bounds an act's. With neither - or startup_timeout_s=0, which has an act raise at once
        rather than wait, not this wait the robot asked for - it lasts 1800 s from its start, as the platform names no
        deadline for a start; a line lasts until the platform's queue_timeout_s ends it.
        """
        if getattr(self, "_acted_on", None) is None:


            self._arm_on = threading.current_thread()
        took = self._wait_ready(timeout_s, poll_s)
        self._robots_waits.end()
        return took

    def _connect_wait(self) -> float:
        """connect()'s own wait (wait=True, its default), before it hands the robot its Policy: wait_until_ready()'s,
        begun with the robot's connect where that one polls first, within the policy's startup_timeout_s where it set
        one, else START_WAIT_S - the platform's wait for a start's card - and longer for a start that gets nearer its end
        (_ConnectWait), saying every SAY_WAITED_S how long it has waited, how long it may and, once the platform counts
        it down, about how long is left; past it, Unavailable as wait_until_ready() gives up, its bound named. Ctrl-C
        stops it, and connect() closes the connection.
        WHY: a loop that never called wait_until_ready() met a cold start at its first act, and raised.

 """
        say = SAY_WAITED_S if self._on_warming is _default_warming_notice else None
        wait_for = _StartWait(self._startup_timeout_s) if self._startup_timeout_s else _ConnectWait()
        return self._wait_ready(wait_for.budget_s, wait_for=wait_for, say_every_s=say, new=True)

    def _say_waited(self, wait_for: _StartWait) -> None:
        """connect()'s wait on stderr, a line every SAY_WAITED_S: how long it has waited, how long it may, and about how
        long is left of its start where the platform counts it down."""
        left = f", about {_about(wait_for.left_s)} to go" if wait_for.left_s is not None else ""
        print(f"[sequences] {self._model}: waited {_span(wait_for.waited())} of at most "
              f"{_span(wait_for.deadline - wait_for.began)} for it to be ready{left} - Ctrl-C stops the wait, and "
              "connect(..., wait=False) returns at once", file=sys.stderr, flush=True)

    def _say_loading(self, loading: threading.Event, over: threading.Event) -> None:
        """A line on stderr once the encoders (marked_observe.warm) have loaded for marked_observe.SAY_LOADING_AFTER_S
        and are not loaded yet, unless the wait for them is `over` by then: what the robot waits for, and on a Mac why
        (marked_observe.loading_words). Not to a program with an on_warming= of its own, which took a wait's notices
        over, as the own server's are (waits._own_wait_said).
        WHY counted from the load's start, on a thread of its own: dlopen holds the GIL, so the robot's ready poll waits
        on the load behind it, and a second counted from the wait for the encoders alone came after most of the wait -
        a first run of the quickstart's robot.py waited 4.12 s and said nothing. And the first run after PyAV is
        installed waited 13-21 s with nothing on the screen, which a reader took for a hang.
 
"""
        if self._on_warming is not _default_warming_notice:
            return

        def say() -> None:
            if not loading.wait(_marked.SAY_LOADING_AFTER_S) and not over.is_set():
                print(f"[sequences] {_marked.loading_words()}", file=sys.stderr, flush=True)

        threading.Thread(target=say, daemon=True, name="seq-encoders-said").start()

    def _say_stage(self, said: Any, wait: Any = None) -> None:
        """Where a start this robot waits for is, said on stderr a line as it changes and no time in it: what the
        platform's answer says of it - its worker's own stage (gpu.stage: "loading", "warming up" ...), else the
        start's (stage), else that its version builds or its machine starts - the same words on an act's, an observe()'s
        and wait_until_ready()'s waits; a wait of its own (`wait`) says its first line again.


        A wait's first line that names a stage of its start says how long such a wait is, in words and with no
        number - ", which can take minutes" (_MINUTES) -, as its line with no stage always did; its next lines say the
        stage alone.
        WHY: once the platform named each stage on an act's wait too, its first line had no word of how long it is,
        where "starting the machine for the model, which can take minutes" had said it.

        

"""
        if getattr(self, "_stage_wait", None) is not wait:
            self._stage_wait, self._stage_said = wait, None
        d = said if isinstance(said, dict) else {}
        gpu = d.get("gpu") if isinstance(d.get("gpu"), dict) else {}
        own = gpu.get("stage")
        words = ("its version is building" if d.get("status") == "building"
                 else _STAGE_WORDS.get(own, own) if isinstance(own, str) and own
                 else _stage_words(d) or (_BUSY if d.get("reason") in _UNREAD else _NO_STAGE))
        if words != getattr(self, "_stage_said", None):

            first = (getattr(self, "_stage_said", None) in (None, _BUSY)
                     and words not in (_NO_STAGE, _BUSY, "its version is building") and not words.endswith(_SLOW))
            self._stage_said = words
            print(f"[sequences] {self._model}: {words}{_MINUTES if first else ''}", file=sys.stderr, flush=True)
