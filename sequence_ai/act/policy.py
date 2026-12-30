"""
`Policy` — one robot's session on one model: one open connection, and the two calls on it.

    observe(x)                an observation handed over as the robot makes it
    act()                     one request: the policy's act function called, and what it returned

When to ask for the next answer, and how to play it on the robot, is your own code: run() and the Player are
gone.
 An act is served as it comes; how long a robot can wait for an answer - from the step it
asks for the next to its last valid one - the platform reads from the control loop the policy declares:
@seq.policy(hz=, action_chunk_valid_len=, action_chunk_replan_at=). A robot counts action_chunk_replan_at steps from
when it sends an act, then asks for the next answer; how it joins the new rows to the old is its own.


━━━ Where this sits: the fast half of two brains ━━━

A VLM looks at a snapshot, decides *what* to do next, and says it in a sentence. This package
is the *how*: the sentence goes to the policy with the robot's cameras and joints, as any input
does - policy.observe({"instruction": ..., ...}) - and act() asks it for what to do next. The two
halves run at completely different speeds: the brain thinks between subtasks, the arm needs an
answer every second.

    slow brain   POST /v1/chat               messages in, one message out
    fast brain   this package                 observe({"instruction": "pick up the cup", ...}), act()

Wiring them together — retries, failure detection, choosing the next sub-goal — is the
caller's. This package provides inference, not orchestration.

`interrupt()` is the other half of being a tool: a brain that can start a subtask has to be
able to change its mind. It is thread-safe, and it cuts through an act waiting for a starting
worker or a slow answer — the stop latency is never the service's.
"""

from __future__ import annotations

import atexit
import sys
import math
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import wait as _wait_futures
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Callable

import httpx

from .._core.capacity import card_out_said as _card_out_said
from .._core.capacity import default_queue_notice as _default_queue_notice
from .._core.capacity import frames_said as _frames_said
from .._core.capacity import queue_phrase as _queue_phrase
from .._core.capacity import runs_too as _runs_too
from .._core.capacity import queue_wait as _queue_wait
from .._core import direct as _direct
from .._core import gil as _gil
from .._core import marked_observe as _marked
from .._core import seat as _seat
from .._core import told_to_stop as _stop
from .._core import which as _which
from .._core.daemons import Daemons
from .._core.worker_transport import _episode_ended
from .._core.late import WAIT, LateAnswers
from .._core.observe_stream import FRAMES_OVER_LIMIT
from .._core.pace import Pace, plays_of
from .._core.heartbeat import Heartbeat
from .._core.stale import Stale, StaleState, StaleWatch
from .._core.transport import Transport
from .._core.rid import new_rid
from .._core.warn import warn
from .._core.reporting import (
    OUTCOME_ERROR,
    OUTCOME_SERVED,
    OUTCOME_WARMING,
    CallMetrics,
    Reporter,
    error_of,
)
from .waits import (FRESH_S, RUN_WAIT_NAMED, RUN_WAIT_S, Interrupted, _about, _RobotsWaits, _StartWait, _Waits,
                    _gpu_said, _network)
from .chained import _Chained, _Overdue
from .cost import ModelCallsCost
from . import first_look
from .episodes import _NAMES_KEPT, _Episodes
from .gate import _Moving
from .oldest import _Oldest
from .ready import SAY_WAITED_S, _Ready, _default_warming_notice, _stage_words
from .stuck_camera import Cameras
from .._core.latency_stats import LatencyStats, now_us
from ..errors import NOT_THE_PLATFORM, InvalidRequest, SequencesError, Unavailable

if TYPE_CHECKING:
    from ..arms.robot import RobotArm



_SAID_ARMS: set = set()

_MOVE_HOW = ("take guards out of its arm.py and hand each step to policy.move(step), connecting with move= (the function "
             "that writes your motors) and limits=: each step is checked from the one written before it, and one that "
             "fails is not written")


def _unchecked(arm: Any) -> None:
    """Said once a process, at an arm's second act, where its arm.py lists guards and its loop sends act()'s steps with
    neither checked() nor move()."""
    if not arm.guarded or not arm.checks or "unchecked" in _SAID_ARMS:
        return
    _SAID_ARMS.add("unchecked")
    warn(f"{arm.name} lists guards, and act() holds an answer to them as it comes, from where the arm reads then: a "
         f"step your loop sends after skipping rows or holding still is not measured from the one before it - {_MOVE_HOW}")


def _old_arm(arm: Any) -> None:
    """Said once a process, where checked() is called on an arm whose guards cannot check a step as it is written."""
    if "old" in _SAID_ARMS:
        return
    _SAID_ARMS.add("old")
    warn(f"{arm.name} lists guards, and its urdf_arm.py checks no step as your loop writes it: checked() hands each "
         f"step back as it is - {_MOVE_HOW}")





_FIRST_ANSWER_S = 30.0


def _unanswered(exc: Unavailable) -> bool:
    """Whether a ready poll, or the connect wait_until_ready() sends, went unanswered for the moment - its read timed out
    or its connection was cut on the way (the transport's "could not reach"), or the gateway answered 502, 503 or 504,
    or something other than the platform answered in its place (errors.not_the_platform) - rather than answered for
    good: refused, out of credit, too many requests in a minute (said with how to poll, _ready_body), a line or a wait
    for its card the platform ended, a start its worker said will not serve."""
    reason = (exc.details or {}).get("reason")
    if reason == NOT_THE_PLATFORM:
        return True
    if reason == "queue_timeout" or (reason == "gpu_low_stock" and (exc.details or {}).get("waited_s") is not None):
        return False
    if reason == "worker_failed":



        return False
    return isinstance(exc.__cause__, httpx.TransportError) or exc.status in (502, 503, 504)




_OPEN: "weakref.WeakSet[Policy]" = weakref.WeakSet()


def _end_reports(reason: str) -> None:
    """The process is ending - a signal its manager sent (seat._on_end_signal calls this first, "signal:SIGTERM"), or
    its exit ("exit"): its open episodes end (seat.end_open), and what each open Policy has waiting to be reported is
    sent now, as the reporter's next batch will not come - its run under way first (late.py), as its close() would end
    it, under `reason`. Best effort, never raises. SIGKILL ends a process before any of this runs.
    WHY the run too: a robot whose script ended, or was stopped with Ctrl+C, without closing its Policy - run for less
    than RUN_REPORT_S, or ending no episode - had its acts reported and its run never, so `sequence usage --policy` said its
    on-time share as "—".

    """
    _seat.end_open()
    until = time.monotonic() + _seat._GIVE_BACK_WAIT_S if _seat.exits_by is None else _seat.exits_by
    for policy in list(_OPEN):
        try:
            late = getattr(policy, "_late", None)
            if late is not None:
                late.close(reason)
            rep = getattr(policy, "_act_reporter", None)
            if rep is not None:

                rep.close(_seat._END_OPEN_S if policy._closed else max(_seat._END_OPEN_S, until - time.monotonic()))
        except Exception:
            continue


_seat.on_ending(_end_reports)
atexit.register(_end_reports, "exit")


def _let_out() -> None:
    """ROS tells this program to end: a wait under way for a policy to start, up to 600 s of it, holds it no longer. A
    robot that moved acts on, and a policy opened since is waited for: either may bring its arm home."""
    for policy in list(_OPEN):
        if not policy._served_once and any(began < _stop.told for began in list(policy._inside)):
            policy._interrupt.set()


_stop.on_told(_let_out)


def _as_it_is(wait: Callable[..., None], *args: Any) -> None:
    """One of an act's waits for its worker, ended by its own bound alone (oldest._Age.waits ends it sooner)."""
    wait(*args)


class Policy(_Waits, _Chained, _Oldest, _Moving, _Episodes, _Ready):
    """
    A handle on one model, holding one live connection.

    Obtained from `sequence_ai.connect(...)`; not constructed directly. Use it as a context
    manager so the connection is closed even when your code raises —— that is the whole reason
    `connect()` returns something with `__enter__`.
    """

    def __init__(self, transport: Transport, model: str,
                 startup_timeout_s: float | None = None,
                 on_warming: Callable[[float, float], None] | None = None,
                 reporter: "Reporter | None" = None,
                 on_queue: Callable[[Any, Any, float, Any], None] | None = None,
                 on_stale: Callable[[Stale], None] | None = None,
                 on_resume: Callable[[Stale], None] | None = None,
                 arm: "RobotArm | None" = None) -> None:
        self._t = transport
        self._model = model



        self._arm = arm


        self._raw: OrderedDict[str, Any] = OrderedDict()


        self._handed_at: OrderedDict[str, float] = OrderedDict()
        self._robots_waits = _RobotsWaits()

        self._observed_on: threading.Thread | None = None
        self._acted_on: threading.Thread | None = None



        self._latency = LatencyStats(counters=["acts", "observations"], latencies=["act_us", "worker_us", "network_us"])
        self._cost = ModelCallsCost(transport)





        self._pace = Pace(clock=lambda: time.monotonic())



        self._arm_on = threading.current_thread()
        own = getattr(getattr(transport, "_gateway", None), "own", False) is True
        self._late = LateAnswers(on_run=self._report_run, pace=self._pace, policy=None if own else model)


        self._stale = StaleWatch(on_stale, on_resume, pace=self._pace)

        self._playing_ends: float | None = None

        self._playing_took: float | None = None


        self._playing_rows: tuple[float, float] | None = None

        self._goes_on = False

        self._playing_again: float | None = None

        self._asked_off = False


        self._left_shift: float | None = 0.0



        self._checks = False
        self._arm_acts = 0


        self._beat: Heartbeat | None = None


        self._act_reporter = reporter





        said = None if arm is None else arm.said


        if said is not None and hasattr(self._t, "arm"):
            self._t.arm, self._t.arm_sha256 = said["name"], said.get("sha256")
            self._t.arm_local = bool(said.get("local"))
        if reporter is not None and hasattr(self._t, "on_trace"):
            self._t.on_trace = lambda report: reporter.record({"connect": report if said is None else
                                                               {**report, "arm": said}})

















        self._startup_timeout_s = startup_timeout_s




        self._on_warming = on_warming or _default_warming_notice



        self._on_queue = on_queue or _default_queue_notice


        self._queue_said: tuple = (None, float("-inf"))

        self._seat_note_said = False


        self._card_out_cards: tuple | None = None

        self._frames_told: str | None = None


        self._served_once = False

        self._chain_init()
        self._cameras = Cameras()
        self._cameras_shown = False
        self._closed = False




        self._episode: str | None = None
        self._episode_lock = threading.Lock()


        self._named: dict[str, str] = {}
        self._names: OrderedDict[str, str] = OrderedDict()




        self._last_perf: dict = {}





        self._pool: Daemons | None = None




        self._interrupt = threading.Event()

        self._inside: list[float] = []


        _OPEN.add(self)


        _seat._guard_signals()

        _gil.shorten()




        self._drive_lock = threading.RLock()

        self._driver: tuple[int, threading.Event] | None = None

        self._ended_on: int | None = None



    @contextmanager
    def _driving(self, what: str):
        """
        Refuse a second thread trying to drive the same Policy.

        WHY this raises instead of serialising: a Policy is one robot's session - its episodes, their numbering, its
        seat on its worker - and two threads acting through it would interleave them, each believing it alone drives
        the robot. Serialising with a blocking lock would hide it differently: the second thread's acts would wait
        for the first's, at half the rate it thinks it runs at. observe() is not driving: it takes no part in this
        lock, so a robot observes on one thread while it acts on another.

        The right shape is one Policy per robot, and it costs nothing to follow: the handshake is paid once per
        Policy, not per call.
        """
        if not self._drive_lock.acquire(blocking=False):
            raise SequencesError(
                f"this Policy is already being driven by another thread; {what}() cannot run "
                "concurrently on the same handle. A Policy is one robot's session, and two "
                "threads acting through it interleave its episodes rather than take turns. Open one "
                "Policy per robot — sequence_ai.connect() is cheap, and the connection handshake "
                "is paid once per Policy rather than once per call."
            )
        before, self._driver = self._driver, (threading.get_ident(), threading.Event())
        over = self._driver[1]
        try:
            yield
        finally:
            self._driver = before
            self._drive_lock.release()
            over.set()



    def _report_failed(self, metrics: "CallMetrics", exc: Exception) -> None:
        """An attempt that ended without a chunk: reported as warming when it is waited out (_wait_out: a worker loading, or
        the robot's place in line, asked for again every few seconds), else as an error — whatever was raised, not only the platform's own errors, so a failure nobody expected
        still shows on the platform beside the acts that were served. Warming and errors are tagged apart so the
        extreme values land away from the served p50. Not an act its robot ended the episode of before it was sent."""
        if isinstance(exc, Unavailable) and exc.details.get("reason") == "episode_ended":
            return
        waits = isinstance(exc, Unavailable) and (exc.warming or exc.queued)
        metrics.outcome = OUTCOME_WARMING if waits else OUTCOME_ERROR
        if metrics.outcome == OUTCOME_ERROR:
            metrics.error = error_of(exc)
        metrics.finalize()
        self._report(metrics)

    def _report(self, metrics: "CallMetrics") -> None:
        """Hand one finalized CallMetrics to the reporter, if any. Best-effort and side-effect-free
        on the control loop: the reporter only buffers and never raises. getattr so a Policy built
        via __new__ in a unit test (no __init__) does not blow up here."""
        rep = getattr(self, "_act_reporter", None)
        if rep is not None:
            rep.record(metrics.to_report())

    @_stop.ours
    def observe(self, inputs: Any, *, episode_id: str | None = None) -> int:
        """Hand one observation to the policy as the robot makes it, and get its number in the episode at once. Every
        input goes through observe(); act() carries none. One whose episode another thread ended as it was made goes
        nowhere, and gets 0.

            for obs in camera.frames():
                policy.observe(obs)                 # every one, as it comes
                if time_to_act():
                    actions = policy.act()          # the act function, once every one before it has gone in

        On a policy that names its methods, each goes to its observe function: every one, in order, before the next
        act() calls its act function. It waits on nothing but its first connect, which waits out a worker that is
        starting as a first act() does - within the policy's startup_timeout_s (0: Unavailable at once) - and never a
        later one: the robot's own thread is never held up by a connection made again. What it makes while the network
        is out waits, and goes up once it is back, every one in order, where the observe function is handed each: 5 s of
        them, or as many as its server keeps of an episode, 960 of them or 60 MB, where that is more, past which this
        raises Unavailable (details.reason "backlog") and the observation takes no number. On a connection that carries
        fewer than the robot makes it raises so past 5 s of them, or past 2.5 s until its first act is answered; a robot
        that goes on observing after that, as its acts wait, is held to 1 s of them from then on, or fewer with
        connect(max_observation_age_s=), so that its acts are answered. With connect(catch_up=False) none of them goes
        up nor is refused once its network was out: its policy begins a new episode from the newest. Another worker in
        place of its own is handed those of the last half a second, or of the last 5 s where they come to 64 KB or less
        - and each one of an episode no act of which was answered yet, up to as many as its server keeps. An act is
        never answered from an observation that such a wait, or its first connect's, left more than 5 s old: it raises
        Unavailable (details.reason "waited") until the episode's next observation is sent. The one that waited for its
        first connect still goes to the observe function, ahead of that next one. With connect(arm=), what the arm's
        observation() raises is raised here as it raised it, and the episode's acts raise until its next observation is
        sent.

        One that cannot be sent is refused (InvalidRequest) and takes no number: a key that starts with "seq.", a value
        that is no plain value, bytes, numpy array or PIL image (its policy reads the array of its pixels), or - on the
        platform - a dict key that is not a string ({0: 0.1}: write {"0": 0.1}). After it, or one not sent for another
        reason, act() raises until the episode's next one is sent - of a robot held to 1 s of them (above) it waits for
        that one, 5 s at most - or the episode ends; after one its server refuses, until end_episode(). An act is never
        answered from an observation older than the newest your robot made.

        `episode_id`: a name of the robot's own for its episode, of 1 to 243 characters, else this handle's current one
        - opened by the first observe() or act() after none was, or after end_episode() - which the next act() goes
        under too. The episode opened under a name is its own: its id, and its policy's episode.id, begins with the name
        and goes on with characters of its own, so another program or robot of that name never acts on its observations.

        WHY: an act was the only upload, so every frame between two acts waited for the next one - 24 frames, 1.3 MB and
        a read p50 of 425 ms from a robot at home."""
        handed = time.monotonic()
        self._observe_begins()
        episode = self._episode_for(episode_id)
        observe = getattr(self._t, "observe", None)
        if observe is None:
            raise InvalidRequest("this connection takes no observations one by one: send them with the act")
        arm, raw = getattr(self, "_arm", None), inputs
        if arm is not None:



            try:
                converted = arm.observation(inputs)
            except BaseException as exc:
                raised = getattr(self._t, "arm_raised", None)
                if raised is not None:
                    raised(episode, exc)
                raise
            inputs = converted
            with self._episode_lock:
                if self._open_as(episode) is not None:
                    self._raw[episode] = raw
                    self._raw.move_to_end(episode)
                while len(self._raw) > _NAMES_KEPT:
                    self._raw.popitem(last=False)
        self._t.check(inputs, episode)
        if not self._cameras_shown:
            self._cameras_shown = True
            first_look.show(self._model, inputs)
        first = getattr(self._t, "contract", None) is None

        waited_s, more = 0.0, {} if self._oldest_s is None else {"handed": handed}
        if first and (self._startup_timeout_s is None or self._startup_timeout_s > 0):



            began = time.monotonic()
            self._await_connect(self._startup_timeout_s)
            waited_s, more = time.monotonic() - began, {"handed": handed}
            left = getattr(self._t, "left_after_wait", None)
            if time.monotonic() - handed > FRESH_S and left is not None:

                number = left(inputs, episode, handed, waited_s)
                self._latency.count("observations")
                return number
        self._beat_start()
        self._observed_beside = True
        if self._act_waits:
            self._t.observes_beside = True
        try:
            number = observe(inputs, episode, **more)
        except Unavailable as exc:

            if _network(exc):
                raise self._unreached(exc, time.monotonic() - handed) from exc
            raise
        with self._episode_lock:
            self._handed_at[episode] = handed
            self._handed_at.move_to_end(episode)
            while len(self._handed_at) > _NAMES_KEPT:
                self._handed_at.popitem(last=False)
        self._robots_waits.fresh(episode, handed, waited_s)
        self._observed_on = threading.current_thread()
        self._latency.count("observations")
        for said in self._cameras.seen(raw, handed):
            warn(said)
        self._handed_over(episode, inputs)
        return number

    def _say_queued(self, position: Any, eta_s: Any, waited_s: float, reason: Any, note: Any = None,
                    details: Any = None) -> None:
        """Tell on_queue where this robot stands - as its connect's line answer says it (_wait_out), never a ready
        poll's, which leaves out why it waits and for about how long. The default notice as its place or why it waits
        changes, and every SAY_WAITED_S else (the head of the line asks every second); one of the caller's own, on every
        ask. The default notice also says, once a Policy, when the seats this robot waits for come back (`note`, the
        line answer's hint) - so a line that stalls behind a robot that left without closing reads as what it is.
        

        Where its answer (`details`) says the platform has none of its card anywhere and names the cards this policy
        runs on too, the default notice says what to do about it in its own words (capacity.card_out_said) - in the
        note's place, and again whenever those cards change.


        Where its deployment is at its max_gpus and its robots' frames are what keeps one GPU to so few of them, that
        and what its owner may do (capacity.frames_said), beside the note: once, and again when it changes."""
        now = time.monotonic()
        if self._on_queue is _default_queue_notice:
            frames = _frames_said((details or {}).get("frames")) if reason == "deployment_full" else None
            if frames is not None and frames != self._frames_told:
                self._frames_told = frames
                print(f"[sequences] while in line: {frames[0].lower()}{frames[1:]}", file=sys.stderr, flush=True)


            cards = (str((details or {}).get("gpu")), tuple(_runs_too(details)))
            out = _card_out_said(details, when=False) if cards[1] else None
            if out is not None and cards != self._card_out_cards:

                self._card_out_cards, self._seat_note_said = cards, True
                print(f"[sequences] while in line: {out[0].lower()}{out[1:]} Nothing is billed while it waits.",
                      file=sys.stderr, flush=True)
            elif isinstance(note, str) and note and not self._seat_note_said:
                self._seat_note_said = True
                print(f"[sequences] while in line: {note}", file=sys.stderr, flush=True)

            said = (position, _queue_phrase(reason))
            if said == self._queue_said[0] and now - self._queue_said[1] < SAY_WAITED_S:
                return
            self._queue_said = (said, now)
            _default_queue_notice(position, eta_s, waited_s, reason, details=details)
            return
        self._on_queue(position, eta_s, waited_s, reason)

    @_stop.ours
    def _wait_ready(self, timeout_s: float | None, poll_s: float = 5.0, *, wait_for: _StartWait | None = None,
                    say_every_s: float | None = None, new: bool = False) -> float:
        """wait_until_ready()'s wait - and connect()'s (_connect_wait): `wait_for`, its bound, which may move as its start
        goes; `say_every_s`, how often a line on stderr says how long it has waited and how long it may; `new`, nothing
        was asked of the platform for this robot yet (_poll_until_ready) - a server of its own is asked its /ping
        first."""
        began = time.monotonic()


        keyframes = getattr(self._t, "pictures", None) in ("keyframes", "auto")
        gateway = getattr(self._t, "_gateway", None)
        own = getattr(gateway, "own", False) is True










        loading = _marked.warm() if keyframes and getattr(gateway, "video", None) is not False else None
        over = threading.Event()
        if loading is not None:
            self._say_loading(loading, over)
        try:


            with getattr(self._t, "waiting_ready", nullcontext)(), self._own_wait_said():



                poll_s = min(poll_s, getattr(gateway, "poll_s", poll_s))
                more = {k: v for k, v in (("wait_for", wait_for), ("say_every_s", say_every_s)) if v is not None}
                if new and not own:
                    more["new"] = True
                try:
                    self._poll_until_ready(timeout_s, poll_s, **more)
                except (SequencesError, Interrupted) as exc:


                    self._gave_up(exc)
                    raise
                if wait_for is not None:
                    timeout_s = wait_for.budget_s


                if loading is None and keyframes and own and getattr(gateway, "video", None) is True:
                    loading = _marked.warm()
                    self._say_loading(loading, over)
                if loading is not None:
                    self._wait_loaded(loading, None if timeout_s is None else began + timeout_s)
        finally:
            over.set()
        if self._recording is not None:
            if getattr(self._t, "contract", None) is None:
                self._await_connect(None if timeout_s is None else max(0.0, began + timeout_s - time.monotonic()))
            self._begin_recording()
        return time.monotonic() - began

    def _begin_recording(self) -> None:
        """connect(record=)'s folder opened, at the rate the policy declares: as the wait for the policy ends, or at
        the first move() of a robot that did not wait, before its motors are written. Once."""
        if getattr(self._t, "contract", None) is None:
            raise InvalidRequest("record= writes its dataset at the policy's hz, which the robot learns as it "
                                 "connects: call policy.wait_until_ready() before the first move()")
        self._recording.begin(self.hz, self.version["policy"], self.arm)

    def _wait_loaded(self, loading: threading.Event, deadline: float | None) -> None:
        """wait_until_ready()'s wait for the picture encoders (marked_observe.warm) once the model is ready, to the wait's
        own deadline at most - past it, the first picture waits for the rest - interrupt() raising out of it as out of
        the wait for the model. What the robot waits for is said by _say_loading."""
        while not loading.wait(0.05 if deadline is None else max(0.0, min(0.05, deadline - time.monotonic()))):
            if self._interrupt.is_set():
                raise self._stopped()
            if deadline is not None and time.monotonic() >= deadline:
                return

    def _nothing_of_ours_there(self, exc: Unavailable, started: float) -> bool:
        """Something other than the platform has answered this wait since it began, for _FIRST_ANSWER_S, and the
        platform never has on this connection: raised then, as a wrong base_url was at once."""
        return ((exc.details or {}).get("reason") == NOT_THE_PLATFORM
                and not getattr(self._t, "platform_answered", True)
                and time.monotonic() - started >= _FIRST_ANSWER_S)

    def _poll_until_ready(self, timeout_s: float | None, poll_s: float, *, wait_for: _StartWait | None = None,
                          say_every_s: float | None = None, new: bool = False) -> float:
        """wait_until_ready()'s wait, until this robot holds a seat on a running worker - its connection to it open - or
        its limit passes: the seconds that took. A poll only looks (GET /v1/act/ready): what places the robot is its
        connect (DirectConnection.place), sent from here - while it holds nothing (`cold`), at most once every `poll_s`,
        so again after a start that failed or a place that went; in line, as its ask for a seat, at the line's pace with
        no poll between, where it stands said in the connect's own words (_wait_out: its reason and its wait's estimate,
        which a poll's answer leaves out) and the line ended here by the caller's own `timeout_s` alone - the platform's
        queue_timeout_s ends it through the connect; never while a worker starts for it (`starting`) or its version
        builds (`building`). Seated by its connect, its connection opens as on a ready answer.
        `new`: the robot's session is, so all a first poll could say is that it holds nothing: its connect goes at once.
        One refused as its version still builds, or as its key is over its requests a minute, is a poll's to wait out.
        
"""


        if wait_for is None:
            wait_for = (_StartWait(timeout_s, "wait_until_ready timeout_s") if timeout_s is not None
                        else _StartWait(self._startup_timeout_s or None))
        self._waits_for = wait_for
        started = wait_for.began
        said_at = started
        missed = 0
        placed: float | None = None
        unplaced = 0
        line = False
        seat_said = False
        waits_since: float | None = None
        body: dict = {}
        while True:
            if say_every_s is not None and time.monotonic() - said_at >= say_every_s:
                said_at = time.monotonic()
                self._say_waited(wait_for)
            if line:
                status = "queued"
            elif new:
                status = "cold"
            else:
                try:
                    body = self._ready_body()
                except Unavailable as exc:






                    if (not _unanswered(exc) or time.monotonic() >= wait_for.deadline
                            or self._nothing_of_ours_there(exc, started)):
                        raise
                    wait_for.came_nearer({})
                    waits_since = started
                    self._robots_waits.begin(waits_since)
                    missed += 1
                    if missed == 1:
                        print(f"[sequences] {self._model}: the platform did not answer a ready poll ({exc.message}); "
                              f"asking again{f' - {exc.hint}' if exc.hint else ''}", file=sys.stderr, flush=True)
                    wait = max(0.5, min(poll_s, 2.0 ** (missed - 1), wait_for.deadline - time.monotonic()))
                    if self._interrupt.wait(wait):
                        raise self._stopped()
                    continue
                missed = 0
                wait_for.saw(body)
                wait_for.came_nearer(body)
                if not body.get("ready"):
                    waits_since = started
                self._robots_waits.begin(time.monotonic() if waits_since is None else waits_since)
                if body.get("ready"):




                    if not self._open_connection():
                        return time.monotonic() - started
                    placed = None
                    continue
                status = body.get("status")
                if status in ("starting", "building") and self._on_warming is _default_warming_notice:
                    self._say_stage(body, wait_for)
                if status == "no_seat" and not seat_said:


                    seat_said = True
                    print(f"[sequences] {self._model}: waiting for a seat: {body.get('why')}", file=sys.stderr,
                          flush=True)



            due = (0.0 if line else poll_s if status == "cold"
                   else float(body.get("retry_after_s") or poll_s) if status == "queued" else None)
            if due is not None and (placed is None or time.monotonic() - placed >= due):
                placed, first, new = time.monotonic(), new, False
                try:
                    self._t.place(first=True) if first else self._t.place()
                except SequencesError as exc:
                    if first and (exc.status == 429 or exc.details.get("reason") == "deployment_building"):

                        placed = None
                        continue
                    if not isinstance(exc, Unavailable):
                        raise
                    if not (exc.queued or exc.warming):





                        if (not _unanswered(exc) or self._nothing_of_ours_there(exc, started)
                                or (time.monotonic() >= wait_for.deadline
                                    and (not line or wait_for.bounds_a_line))):
                            raise
                        unplaced += 1
                        if first:
                            placed, missed = None, 1
                        if unplaced == 1:
                            print(f"[sequences] {self._model}: the platform did not answer a connect ({exc.message}); "
                                  f"asking again{f' - {exc.hint}' if first and exc.hint else ''}", file=sys.stderr,
                                  flush=True)
                        wait = max(0.5, min(poll_s, 2.0 ** (unplaced - 1), wait_for.deadline - time.monotonic()))
                        if self._interrupt.wait(wait):
                            raise self._stopped()
                        continue
                    unplaced = 0
                    line = exc.queued
                    if line:
                        self._wait_out(exc, wait_for, started)
                        continue

                    wait_for.saw(exc.details)
                    body, status = {**exc.details, "status": "starting"}, "starting"
                else:

                    if not self._open_connection():
                        return time.monotonic() - started
                    placed = None
                    continue
            queued = status == "queued"
            eta = body.get("eta_s")


            if time.monotonic() >= wait_for.deadline and (not queued or wait_for.bounds_a_line):



                doing = ("is still building" if status == "building"
                         else (f"had no slot for this robot: it is at position {body.get('queue_position')} in line"
                               + (f" ({body['seat_note']})" if body.get("seat_note") else ""))
                         if queued
                         else "still had no worker or place in line for this robot (cold)" if status == "cold"



                         else (f"had no answer from {body.get('address') or 'its address'} ("
                               + (body.get("why") or "nothing listens there, or this machine's network does not reach "
                                                     "it") + ")") if status == "unreached"

                         else f"had no answer from {body.get('address') or 'its address'}" if status == "stopped"

                         else "had no seat for this robot" if status == "no_seat"
                         else f"was still {_stage_words(body) or 'loading'}")

                left = f"; it reports about {_about(eta)} to go" if eta is not None and not queued else ""


                gpu = _gpu_said(body.get("gpu"))


                stopped = ": the server stopped: it answered, and now nothing listens there" if status == "stopped" else ""
                if status == "no_seat":


                    raise Unavailable(f"{self._model} {doing} after {wait_for.after():.0f}s ({wait_for.why()}): "
                                      f"{body.get('why')}", status=503, body={}, retryable=True,
                                      details={"reason": "not_seated"})
                raise Unavailable(
                    f"{self._model} {doing} after {wait_for.after():.0f}s ({wait_for.why()})" + stopped + left
                    + (f"; {gpu}" if gpu else ""),
                    status=503, body={}, retry_after_s=eta, warming=True,
                    details={"gpu": body["gpu"]} if gpu else None,
                )






            asked = body.get("retry_after_s") if status in ("queued", "starting") else None
            wait = max(0.5, min(poll_s, asked or poll_s, wait_for.deadline - time.monotonic()))
            if self._interrupt.wait(wait):
                raise self._stopped()

    @_stop.ours
    def act(self, *, episode_id: str | None = None, seed: int | None = None) -> Any:
        """
        One act: the policy's act function called, and what it returned - as it returned it.

            policy.observe(x)              # every input goes through observe()
            out = policy.act()             # the act function, once every observation before it has gone in

        act() carries no data. Every input goes through observe(x), and act() calls the policy's act function once
        every observation the episode's observe() handed over before it has gone in, in order (to its observe method, or
        kept as the latest for an act function that reads it), taking no step. What comes back is what the act
        function returned: an array as an array of its dtype and shape, bytes as bytes, a torch tensor as a numpy
        array.


        `episode_id`: the episode the act belongs to, by the name the robot gave it (observe) - a policy that keeps an
        episode's state keeps it under its id, which begins with that name; end it with `end_episode()`. With none named
        it goes under this handle's current episode, the one observe() goes under, so the observations handed over
        before the act reach the policy first.

        `seed`: the sampling seed the policy's act function is handed, for a reproducible answer; None, none. Nothing
        else goes with an act: how many steps of an answer are valid, when the next is asked for and at
        what rate is the policy's to declare (@sequence_ai.policy(hz=, action_chunk_valid_len=,
        action_chunk_replan_at=)), and what differs
        between robots goes in their observations.

        What the platform noted of an answer is said with warnings.warn, once for each kind.

        A step one of the platform's robot-use agents answers while its model is still thinking says so,
        "thinking": true: it holds the arm where it is, and is played as any step - nothing in this library reads,
        refuses or drops a key of an answer.


        ⚠️ What comes back is model output, not a safe robot command, and act() checks none of it. move(step) checks
        each step before your motors are written - every number finite, and what connect(limits=) declares: its shape,
        each value's low and high, how far it moves in one step - and nothing else: reachability, collisions and
        whether a step is safe at the robot's current velocity stay yours.

        A worker that is starting - the first, or one starting because the robot's last one ended - is waited out:
        within the policy's
        `startup_timeout_s` (by default 1800 s from its first ask, as the platform names no deadline for a start; 0
        raises `Unavailable` at once instead), and `interrupt()` from another thread ends the wait. Where that wait - a
        start, a place in line, a server of your own warming up - leaves the newest observation more than 5 s old, the
        act is not sent: once the worker is up it raises `Unavailable` (details.reason "waited"), and so does every act
        of the episode until its next observation is sent - observe again, then act(). One handed over meanwhile, from
        another thread, is acted on as ever. So with a wait of your own for the policy - wait_until_ready(), polling
        ready(), a pause after an act that raised: observe() after it, as an observation it left more than 5 s old is
        not acted on. So with an act no answer comes to for more than 5 s - its tries lost and sent again on a
        connection made anew, or its answer late: it is not answered from an observation more than 5 s old, the one it
        was asked with, but raises `Unavailable` (details.reason "waited", in words that say no answer came), and so
        does every act of the episode until its next observation. Where the robot goes on observing as it waits, and its
        observations go up slower than it makes them, it raises so as soon as no answer to come would be handed back,
        and each act after it within 5 s, until they are up. A policy that is slow by itself is answered as ever:
        its own time on an act is not counted. Nor is a robot's: its loop may take as long as it likes to act. Both are
        with connect(max_observation_age_s=), past which no act is answered, whatever took the time.
        """





        asked_at = time.monotonic()






        stale = self._interrupt.is_set()
        self._assert_open()
        said = _stop.goes_on_words()
        if said is not None:
            warn(said, line=False)
        self._beat_start()
        with self._driving("act"):


            if stale:
                self._interrupt.clear()
            options: dict[str, Any] = {} if seed is None else {"seed": seed}


            options["episode_id"] = self._episode_for(episode_id, acts=True)
            if not isinstance(self._t, _direct.DirectConnection):
                raise InvalidRequest("act() calls the policy's act function on its worker, which only a direct "
                                     "connection reaches")
            reads = getattr(self, "_capture", None) is not None
            if reads:


                asked_at = self._read_before_act(options["episode_id"], self._act_wait())
            arm = getattr(self, "_arm", None)
            state = None if arm is None else self._raw.get(options["episode_id"])
            answer = self._answer(options, asked_at=asked_at)
            if arm is None:
                if reads:
                    self._act_returns()
                return answer



            with self._episode_lock:
                state = self._raw.get(options["episode_id"], state)
            steps = arm.action(answer, state)
            self._arm_acts += 1
            if self._arm_acts == 2 and not self._checks and self._gate is None:
                _unchecked(arm)
            if reads:
                self._act_returns()
            return steps

    def _answer(self, options: dict[str, Any], *, asked_at: float | None = None) -> Any:
        """
        What one act returns: what the policy's act function returned, as it returned it
. A worker that is starting - or a slot this robot waits in line for - is waited out
        within `startup_timeout_s` rather than raised. `asked_at`: when act() was called (time.monotonic()), what the
        arm's watch counts its answer's valid steps from (_arm_watched).

        **act() waits on every call.** One call is one result. A first call can
        find the fleet switched off AND the model unloaded, and pays for both (~180 s for a worker plus 300-1650 s to
        provision and load); a later one can find that the robot's worker stopped `idle_timeout` after its last act,
        its slots with it, and that the one starting in its place is not up yet. Handing the caller the platform's 503
        to decode is what this absorbs: they get a line of English and an answer.
        

        Before, only a policy's first call waited; a later one raised. With 0.35.0, a policy left open had its
        worker stopped 72 s after its last act, and its next call raised Unavailable "the worker is still starting"
        after 7.8 s.
        """
        asked_us = now_us()

        recording = self._recording
        answered = recording.answered if recording is not None else None
        try:
            body, done = self._arm_watched(options, asked_at=asked_at)
        except Unavailable as exc:
            told = getattr(self._t, "robot_told", None)
            if told is not None:
                told(exc)
            raise
        if answered is not None:
            answered.by(self.version)
        self._latency.since("act_us", asked_us)
        self._latency.count("acts")
        self._served_once = True
        self._took(body)
        watch = getattr(self, "_stale", None)
        if watch is not None and done is not None:
            watch.resume(done)
        return body.get("outputs")

    def stats(self) -> dict:
        """The acts and observations so far, and each act's time from its call to its answer (latency_us.act_us) - and,
        where its worker says its own time, that time (latency_us.worker_us, its answer's handler_ms) and the rest of
        the act's latency (latency_us.network_us: the network both ways, and this machine) - each with its p50, p95 and p99
        once there are enough. A wait before an act's answered try - a worker starting, a line - is in act_us alone.
        Connected by lines (connect(lines=)), "lines" too: each line's interface,
        whether it is open, the acts sent on it, how many it answered first, its failed requests, and how much later
        than the first its other answers came (lines_stream.LinesStream.stats).
        Once it sent a sequence_ai.Video, gauges.video_crf gives its CRF (23 at full quality for all sizes); once it
        sent a camera picture not marked as a
        keyframe of its own, gauges.picture_qp: with "keyframes" 17 for one of 100,000 pixels or fewer, 28 from 640x480
        on (codec.marked.picture_qp), whatever the connection; with "auto" 17, 23 or 28 as the connection asks for, and
        none while they go as they are - as with "exact", the default.
        While its connection does not keep up with its cameras at full quality, gauges.upload_bytes_per_s: what the
        connection carries, or its busy server reads, as it was measured; none while it keeps up, nor where only its
        answers come late.
        On the platform, what this connection's model calls have cost the account so far, "cost_usd", of it the episode
        under way's, "episode_cost_usd", and the last ended one's, "last_episode_cost_usd" (act/cost.py). While the arm
        may be moving stats() waits for nothing - from an episode's first act() to its end_episode(), and for a second
        after a step through move() or checked() with no end_episode() since: they are what the platform last said, asked
        again behind the call at most every 2 s, and one it has not said yet is not there, never $0: .get("cost_usd") is
        None then, and stats()["cost_usd"] alone waits for it. Else they are the numbers of now, waited for 30 s at
        most, and not there where the platform does not say them: before an episode's first act() and after its end, a
        loop that writes its motors with neither move() nor checked() is not seen, and is held up. After close(), the
        last it said. On a server of the robot's own none is there.
        Connected with move= (connect(move=)), "steps": the steps move() wrote, refused and saw a write of raise; why
        it is stopped ("nan", "shape", "range", "max_step", "write"), None while steps go; the last step written; and
        the last refused, with its reason and its message. Kept on the robot alone: none of it goes to the platform.
        Connected with record= (connect(record=)), "recorded": the episodes this connection has put in its dataset, the
        frames in them, and the episodes it lost, each of which it said why. On the robot alone too."""
        out = self._cost.stats(self._latency.snapshot(), closed=self._closed)
        crf = _marked.video_crf(self._t)
        if crf is not None:
            out["gauges"]["video_crf"] = crf
        qp = _marked.pictures_qp(self._t)
        if qp is not None:
            out["gauges"]["picture_qp"] = qp
        carries = _marked.upload_rate(self._t)
        if carries is not None:
            out["gauges"]["upload_bytes_per_s"] = carries
        names = getattr(self._t, "_lines", None)
        if names:
            stream = getattr(getattr(self._t, "_worker", None), "_stream", None)
            each = getattr(stream, "stats", None)
            out["lines"] = each() if callable(each) else [{"line": name, "open": False} for name in names]
        gate = self._gate
        if gate is not None:
            out["steps"] = gate.stats()
        if self._recording is not None:
            out["recorded"] = self._recording.stats()
        return out

    def _arm_watched(self, options: dict[str, Any], *, asked_at: float | None = None) -> tuple:
        """_predict_raw, the arm watched while it is on its way (_core/stale.py): asked while the answer the robot plays
        still has valid steps, it is watched to when that answer runs out, and its own answer after it - (its answer,
        the stretch with nothing to play it ended: None for none), that stretch resumed - on_resume - by _answer before
        act() hands the answer back. Each at the policy's declared numbers from its act's send, whatever the robot's
        loop does (_core/pace.py only reads its asks, to say), and an answer asked for ahead never later than `asked_at`
        - act()'s call - plus its valid steps at hz: the send the transport counts from is its last try's, which a
        renewal, a reconnect or a retry can make later. A loop that goes on from the row its arm stopped at - the docs' -
        has rows for as long after that as the arm stood still for the answer: an ask that goes past that time, those
        rows still playing, is watched to their end (_playing_rows); one before it to that time as ever, as a loop that
        plays the row the clock says (_core/pace.py fix) has none after it. When the answer the robot plays runs out is
        this Policy's own
        (_playing_ends): what it handed back, never what reached its transport after (an act interrupt() gave up on),
        nor a connection's that has none yet (another worker), nor last episode's - one time, read once as act() is
        called, that whether it asks ahead and when on_stale is called both go by."""
        asked_at = time.monotonic() if asked_at is None else asked_at
        watch = getattr(self, "_stale", None)
        chunk_ends = getattr(self._t, "chunk_ends", None)
        if watch is None or not callable(chunk_ends):
            return self._predict_raw(options), None


        took, asks_s = getattr(self, "_playing_took", None), self._asks_ahead()
        dropped = took is not None and asks_s is not None and asked_at - took < 0.5 * asks_s
        if dropped:
            self._playing_ends, self._playing_took, took = took, None, None
        ends, rows = getattr(self, "_playing_ends", None), getattr(self, "_playing_rows", None)
        arm_on = getattr(getattr(self, "_gate", None), "thread", None) or getattr(self, "_arm_on", None)
        still = arm_on is threading.current_thread()


        off, self._asked_off = getattr(self, "_asked_off", False), arm_on is not None and not still
        if still and off and None not in (ends, asks_s) and ends <= asked_at:
            dropped = True
        plays = plays_of(getattr(self._t, "_plays", None))


        if still and off and None not in (ends, plays) and asked_at < ends - (plays[1] - plays[2] + 1) / plays[0]:
            dropped = True
        rows_end, since = rows or (None, 0.0)


        again = getattr(self, "_playing_again", None)
        if None not in (ends, again, plays) and again <= asked_at + (plays[1] - plays[2] + 0.5) / plays[0] < ends:
            ends = again
        stood = 0.0
        left_s = None if plays is None else (plays[1] - plays[2]) / plays[0]
        if None not in (ends, plays) and ends <= asked_at:
            step = 1.0 / plays[0]



            if rows_end is not None:
                if asked_at - since < 0.99 * step:
                    self._goes_on = False
                elif asked_at < rows_end - 0.5 * step:
                    self._goes_on = True
            if self._goes_on and not dropped:
                if rows_end is None:
                    rows_end = asked_at + left_s
                else:


                    row = plays[1] - (rows_end - since) / step
                    rows_end += max(0.0, asked_at - since - max(plays[2] - row, 1.0) * step)
                ends, stood = rows_end, rows_end - ends
        ahead = ends is not None and ends > asked_at


        by_send = chunk_ends()
        self._left_shift = None if ends is None else 0.0 if by_send is None else ends - by_send


        pace = getattr(self, "_pace", None)
        if pace is not None:
            pace.asked(ends is not None and not dropped, getattr(self._t, "_plays", None), stood, still=still)
        watch.asking(ends, self._name_of(options.get("episode_id")))
        try:
            body = self._predict_raw(options)
        except BaseException:
            self._asked_off = self._asked_off or off or dropped
            watch.failed()
            if pace is not None:
                pace.failed()
            raise
        came, before = time.monotonic(), ends
        ends = chunk_ends()


        chunk_s = getattr(self._t, "_chunk_s", None)
        chunk_s = chunk_s() if callable(chunk_s) else None
        whole = isinstance(chunk_s, (int, float)) and not isinstance(chunk_s, bool)
        if ahead and ends is not None and whole:
            ends = min(ends, asked_at + chunk_s)



        asks_s = self._asks_ahead() if asks_s is None else asks_s
        long = ends is not None and ends <= came
        began = ends is not None and whole and asks_s is not None and (long or dropped or before is None)
        if began:
            ends = came + chunk_s
        if pace is not None:
            pace.answered(began)


        ran_out = before if rows_end is None else rows_end
        stopped = ahead and not began and None not in (ends, asks_s) and came > ran_out
        self._playing_ends, self._playing_took = ends, came if began and long else None
        self._playing_again = asked_at + chunk_s if began and dropped and not long else None
        plays_to = ends + came - ran_out if stopped else ends
        self._playing_rows = (plays_to, came) if stopped else None
        if not (ahead or began) and None not in (ends, left_s) and came > asked_at + left_s:


            self._playing_rows = ends + came - asked_at - left_s, came


        return body, watch.answered(plays_to, ahead and not began and (took is None or came <= before))

    def _asks_ahead(self) -> float | None:
        """How long into an answer this Policy's policy asks for its next, s: its action_chunk_replan_at steps at hz,
        before its last valid one (_core/pace.py plays_of). None for one that asks at its last valid step, by whose
        declared numbers its robot waits for every answer."""
        plays = plays_of(getattr(self._t, "_plays", None))
        return None if plays is None else plays[2] / plays[0]

    def _left_ms(self, said: float | None) -> float | None:
        """What was left of the answer the robot plays as this act was asked, for late.py: `said` - what the act told
        its worker (X-Seq-Chunk-Left-Ms, counted from that answer's send) - moved to this Policy's own time for that
        answer (_arm_watched: an episode's first, and one that took as long as it plays, run out their valid steps after
        they came, and one its arm stopped for later by the stop, where the act went with those rows still playing);
        None where nothing played, an episode's first act. What the worker is told is not changed."""
        shift = getattr(self, "_left_shift", 0.0)
        if said is None or shift is None:
            return None
        return said + shift * 1000.0

    def _beat_start(self) -> None:
        """The heartbeat, from the first observe() or act() on: a robot heard from by its worker (_core/heartbeat.py),
        on a connection that holds one - a direct one."""
        send = getattr(self._t, "heartbeat", None)
        if getattr(self, "_beat", None) is None and callable(send) and not self._closed:
            self._beat = Heartbeat(self)

    @property
    def stale(self) -> StaleState:
        """Whether the arm has nothing valid to play now, and the stretches it had none (_core/stale.py): `.now` the one
        under way (None while it has an answer to play), `.events` how many there were, `.stale_s` how long the ended
        ones lasted together, `.last` the last that ended. connect(on_stale=, on_resume=) is told of each as it goes."""
        return self._stale.state

    def _took(self, body: dict) -> None:
        """An answer on its way to act()'s caller: its perf kept (_last_perf) - each try was reported as it went
        (_predict_raw)."""
        self._last_perf = body.get("perf") if isinstance(body.get("perf"), dict) else {}

    def _split(self, metrics: CallMetrics) -> None:
        """An answered act's time split for stats(): its worker's own (its answer's handler_ms, from the act's last byte
        to its answer) and the rest of that try's round trip - the network both ways, and this machine - where the
        worker says its time as a number of 0 or more; a try before it, and the wait for it, are in neither."""
        handler = metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None
        if (metrics.trip_ms is None or isinstance(handler, bool) or not isinstance(handler, (int, float))
                or not math.isfinite(handler) or handler < 0):
            return
        self._latency.sample("worker_us", handler * 1000.0)
        self._latency.sample("network_us", max(0.0, metrics.trip_ms - handler) * 1000.0)

    def _note_outside(self, metrics: CallMetrics) -> None:
        """What an act its worker answered spent outside the worker - its time here from the send it was answered on, less
        the worker's handler_ms - into its connection's window, which each next act tells the worker (X-Seq-Outside-Ms):
        the worker holds an act for other robots only within what is left of the robot's buffer after it. Not an act that
        waited for a starting worker, came first after a connect or opened its connection, nor what one waited out that
        its worker refused for a moment: none of that comes again on the next act. What it waited
        for the robot's line - that trip, and the observations before it that were on their way still - its video is fitted
        by too (marked_observe.acted)."""
        note = getattr(self._t, "note_outside", None)
        handler = metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None
        if (note is None or metrics.trip_ms is None or metrics.warmup_ms is not None or metrics.first_after_connect
                or metrics.tcp_ms is not None or metrics.tls_ms is not None
                or not isinstance(handler, (int, float)) or isinstance(handler, bool)):
            return
        note(metrics.trip_ms - float(handler))
        _marked.acted(self._t, metrics.trip_ms + metrics.line_ms, metrics.perf)

    def _predict_raw(self, options: dict[str, Any]) -> dict:
        """act() (a call, L0): one /act carrying {seed, episode_id, params} - no data: every input goes through
        observe() - and its worker's answer, its `outputs` untouched. A worker that is starting, or a
        slot this robot waits in line for, is waited out as observe()'s first connect waits it out (_wait_out): each
        retry said, within `startup_timeout_s` - 0 raises at once."""
        payload: dict[str, Any] = {"model": self._model}
        payload.update({k: v for k, v in options.items() if v is not None})
        wait_for = self._act_wait()
        self._acted_on = threading.current_thread()


        capture = getattr(self, "_capture", None)
        recaptured = False
        if capture is not None and self._captured_number is not None:
            payload["observed"] = self._captured_number


        waits_until = wait_for.deadline if getattr(self, "_served_once", False) else None

        age = self._age_of_act(payload.get("episode_id"))


        raised = getattr(self._t, "_unanswered", None)
        while True:
            if raised is not None:
                self._t._unanswered = raised


            rid = new_rid()
            metrics = CallMetrics(rid=rid)
            stale = getattr(self, "_stale", None)
            if stale is not None:
                stale.trying(rid)
            t0 = time.monotonic()
            try:


                more: dict[str, Any] = {} if waits_until is None else {
                    "waits_until": waits_until, "waits_named": wait_for.why(),
                }
                if capture is not None:


                    more["give_up"] = lambda again=recaptured: self._overdue(again)
                else:
                    episode = payload.get("episode_id")
                    more["give_up"] = lambda metrics=metrics, t0=t0: self._in_vain(metrics, t0, episode)
                if age is not None:
                    age.trying(metrics)
                    overdue = more.get("give_up", lambda: None)
                    more["give_up"] = lambda overdue=overdue: age.over() or overdue()
                body = self._post_interruptible(dict(payload), rid, metrics, **more)
                answered = time.monotonic()
                metrics.total_ms = (answered - t0) * 1000.0
                metrics.trip_ms = (answered - (t0 if metrics.sent_at is None else metrics.sent_at)) * 1000.0
                if isinstance(body, dict) and not isinstance(body.get("perf"), dict):
                    body["perf"] = {}
                metrics.perf = body["perf"] if isinstance(body, dict) else {}





                waited_ms = (t0 - wait_for.began) * 1000.0
                if waited_ms >= 250:
                    metrics.warmup_ms = metrics.perf["warmup_ms"] = round(waited_ms, 2)



                metrics.frames = getattr(self._t, "steps_played", None)
                metrics.outcome = OUTCOME_SERVED


                counted = not (metrics.first_after_connect or metrics.warmup_ms is not None
                               or metrics.tcp_ms is not None or metrics.tls_ms is not None)
                late = getattr(self, "_late", None)
                if late is not None:
                    metrics.due_ms, metrics.asked_late_ms = late.answered(
                        metrics.total_ms, getattr(self._t, "_plays", None), counted=counted,
                        worker_ms=metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None,
                        left_ms=self._left_ms(metrics.chunk_left_ms),
                        moved_ms=(getattr(self, "_left_shift", None) or 0.0) * 1000.0)
                metrics.finalize()
                self._note_outside(metrics)
                self._split(metrics)



                if metrics.rid_echo is not None and metrics.rid_echo != metrics.rid:
                    metrics.rid_mismatch = True
                    warn("the worker answered this act under another request id than the one it was sent, so "
                         "`sequence policy logs --rid` cannot join the worker's lines to it")


                beat = getattr(self, "_beat", None)
                batch_wait = (getattr(self._t, "_plays", None) or {}).get(WAIT)
                took_ms = metrics.trip_ms + metrics.line_ms
                if (beat is not None and metrics.rid_echo == rid and metrics.tcp_ms is None and metrics.tls_ms is None
                        and type(batch_wait) in (int, float) and 0 < batch_wait * 1000 < took_ms):
                    beat.note_act_wait(rid, took_ms)
                self._report(metrics)
                self._robots_waits.fresh(payload.get("episode_id"), time.monotonic())
                break
            except _Overdue as late:


                self._report_failed(metrics, late.error)
                raise late.taken() from None
            except Unavailable as exc:
                self._report_failed(metrics, exc)
                said = exc.details if isinstance(exc.details, dict) else {}
                reason, running = said.get("reason"), "running_s" in said
                held = reason == "waited" and not running
                if not held and not running and reason != FRAMES_OVER_LIMIT:
                    self._robots_waits.begin(wait_for.began, payload.get("episode_id"))
                if capture is not None and held and self._no_room() is not None:
                    raise

                within = wait_for if age is None or waits_until is None else age.bounds(wait_for)
                wait = _as_it_is if within is wait_for else age.waits
                up_since = getattr(self._t, "up_since", None)
                up = None if up_since is None else lambda since=t0: up_since(since)
                if capture is not None and not recaptured:


                    if not held:
                        wait(self._wait_out, exc, within, wait_for.began, up)




                    wait(self._until_up, within)
                    recaptured = True
                    payload["observed"] = self._read_robot(payload["episode_id"])
                    continue
                if capture is not None and held:
                    raise self._read_once(exc)
                try:
                    wait(self._wait_out, exc, within, wait_for.began, up)


                    wait(self._fresh_after_wait, payload.get("episode_id"), within)
                except Unavailable as raised:
                    waited_out = isinstance(raised.details, dict) and raised.details.get("reason") == "waited"
                    if capture is not None and waited_out:
                        raise self._read_once(raised) from None
                    raise
            except Exception as exc:
                if (isinstance(exc, InvalidRequest) and exc.details.get("reason") == "no_observation"
                        and getattr(self, "_ended_on", None) not in (None, threading.get_ident())):

                    raise _episode_ended() from None
                self._report_failed(metrics, exc)
                raise
        if age is not None:
            age.after(body.get("perf") if isinstance(body, dict) else None)
        if capture is not None:

            self._old_answer(recaptured, body.get("perf") if isinstance(body, dict) else None)

        return body

    def _act_wait(self) -> _StartWait:
        """How long an act may wait for its worker - one starting, a place in line, its connection made again: before
        its robot was answered once, the policy's startup_timeout_s (else the platform's deadline, else 1800 s - a
        robot that has not moved yet waits out a start); once it was, RUN_WAIT_S at most, or startup_timeout_s where
        that is less - past it the act raises, saying so, and the robot is not moved on after a stop no one confirmed.
        
"""
        if not getattr(self, "_served_once", False):
            return _StartWait(getattr(self, "_startup_timeout_s", None))
        own = self._startup_timeout_s

        named = f"the {own} s your startup_timeout_s gives" if own is not None and own < RUN_WAIT_S else RUN_WAIT_NAMED
        return _StartWait(RUN_WAIT_S if own is None else min(own, RUN_WAIT_S), named)

    def _queue_wait_for(self, exc: Unavailable) -> float:
        """How long to wait before asking again for a place in line; one place for act() and observe()'s first
        connect."""
        return _queue_wait(exc)

    def _assert_open(self) -> None:
        if self._closed:
            raise SequencesError("this policy is closed; open a new one with sequence_ai.connect()")

    @property
    def model(self) -> str:
        return self._model

    @property
    def arm(self) -> "RobotArm | None":
        """The arm this robot is (connect(arm=)), None without one: its name and sha256, and `.module`, the module of its
        arm.py this robot runs - whose classes are the ones it raises. The robot's own `from arm import ArmProbeError` is
        that module where its file is the running copy's, byte for byte; where it differs, catch
        `policy.arm.module.ArmProbeError`.
"""
        return getattr(self, "_arm", None)





    @property
    def hz(self) -> float | None:
        """The policy's control rate, in steps a second, as its server declared it."""
        return (getattr(self._t, "_plays", None) or {}).get("hz")

    @property
    def version(self) -> dict:
        """Which version of the policy answers this robot, read whenever you like: what an episode is recorded beside.

            {"policy": "towels", "version": 3, "code": "9f2c...", "weights": "vol://towels-v3",
             "weights_revision": "v1", "settings": "hz=15, action_chunk_valid_len=50"}

        `code` is the "tree sha256" `sequence deploy` printed of the files it sent, `version` a number that goes up each
        time a deploy builds it anew - one put in place keeps it, and has another `code` -, `weights` where the weights
        came from and `weights_revision` which ones those were, and `settings` how its answers play. None for what is
        not known: a server of your own has no `version`, a function given to serve() no `code`, and a policy of the
        platform's says its name and settings alone.

        connect(record=) keeps the same six with each episode, as does `sequence data export`."""
        return _which.version(getattr(self._t, "runs", None), getattr(self._t, "_plays", None), self._model)

    @property
    def action_chunk_valid_len(self) -> int | None:
        """How many steps of each answer may be played, as the policy's server declared it."""
        return (getattr(self._t, "_plays", None) or {}).get("action_chunk_valid_len")

    @property
    def action_chunk_replan_at(self) -> int | None:
        """The step of an answer at which the next one is asked for, as the policy's server declared it."""
        return (getattr(self._t, "_plays", None) or {}).get("action_chunk_replan_at")

    def checked(self, step: Any) -> Any:
        """
        One step as your robot writes it to its motors, held to its arm's guards again - from the step it wrote before:

            arm_user.move_to(policy_user.checked(rows_user[row_user]))

        act() holds each answer to the guards in arm.py as it comes, from where the robot reads then. A loop that goes on
        from the row the arm has reached writes a row they never measured from the one it wrote before - rules.max_step
        let its first step jump the rows it skipped - and a step they hold came back where the robot read, which an arm
        whose servos sag under its weight sank to at every answer. Through checked(), each step is measured from the one
        written before, a step held stays at the target written before, and none goes more than 0.5 rad from where it
        reads.
        With no arm, or one whose arm.py lists no guards, the step as it is. (sequence_ai.arms; urdf_arm.py's checked)



        """
        self._arm_on = threading.current_thread()
        self._cost.motion.stepped()
        arm = getattr(self, "_arm", None)
        if arm is None:
            return step
        if not arm.checks:
            if arm.guarded:
                _old_arm(arm)
            return step
        self._checks = True
        with self._episode_lock:
            episode = self._episode
            state = None if episode is None else self._raw.get(episode)
        return arm.checked(step, state, episode)

    def interrupt(self) -> None:
        """
        Stop what this Policy is waiting on now: an act's wait for a starting worker or a slot, or for its answer, an
        observe()'s first connect, wait_until_ready(). It raises `Interrupted` out of that call. Thread-safe, for a
        thread other than the one driving; so is close(), which stops them for good.

        Idempotent and safe to call when nothing is waiting: the flag is cleared at the start of each act, so an
        interrupt arriving between acts does not cancel the next one.
        """
        self._interrupt.set()

    def _report_run(self, run: dict) -> None:
        """A run of its acts as late.py ended it: one row with its reports, best-effort (reporting.run_record)."""
        rep = getattr(self, "_act_reporter", None)
        if rep is not None:
            rep.record({"run": {**run, "session": getattr(self._t, "_session", None)}})

    @_stop.ours
    def close(self) -> None:
        """Close the connection, as the end of its `with` does: the robot's seat given back, the act on its way waited
        for, the last reports sent, its episode ended. The network has 5 s for all of it together, however dead it is
        (seat._GIVE_BACK_WAIT_S): an act not answered by then is let go of, and raises `Interrupted` on the thread that
        waits in act(). What record= holds is written besides, its disk given as long as ever (record._END_S).
        Idempotent."""
        if self._closed:
            return
        self._closed = True
        until = time.monotonic() + _seat._GIVE_BACK_WAIT_S

        def left(after: int) -> float:
            """What is left of its time, a round trip of it kept for each of the `after` that come after this."""
            return max(0.0, until - after * _seat._END_OPEN_S - time.monotonic())

        closes_by = getattr(self._t, "closes_by", lambda until: None)
        closes_by(until)

        give_back = getattr(self._t, "_give_back", None)
        if callable(give_back):
            _seat.aside(give_back, left(2))
        if self._recording is not None:
            began = time.monotonic()
            self._recording.close()
            until += time.monotonic() - began
            closes_by(until)
        getattr(self._t, "end_waits", lambda: None)()
        on_its_way = getattr(self, "_act_future", None)
        acting = on_its_way is not None and not on_its_way.done()
        if acting and _wait_futures([on_its_way], timeout=left(2)).not_done:
            print(f"[sequences] closing without the answer to its last act: none came in {_seat._GIVE_BACK_WAIT_S:g} s",
                  file=sys.stderr, flush=True)
        if getattr(self, "_acted_on", None) is not threading.current_thread():
            self._interrupt.set()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        driven = getattr(self, "_drive_lock", None)
        if acting and driven is not None and driven.acquire(timeout=min(left(2), _seat._END_OPEN_S)):
            driven.release()

        late = getattr(self, "_late", None)
        if late is not None:
            late.close()
        stale = getattr(self, "_stale", None)
        if stale is not None:
            stale.close()
        beat = getattr(self, "_beat", None)
        if beat is not None:
            beat.close()


        rep = getattr(self, "_act_reporter", None)
        if rep is not None:
            rep.close(left(1))
        self._cost.close()
        self._t.close()

    def __enter__(self) -> "Policy":
        return self

    def __exit__(self, kind: Any, raised: Any, where: Any) -> None:
        try:
            self.close()
        except Exception as exc:
            if raised is None:
                raise
            print(f"[sequences] closing met {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
