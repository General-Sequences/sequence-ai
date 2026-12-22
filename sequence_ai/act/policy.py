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
import logging
import secrets
import string
import sys
import math
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Callable

import httpx

from .. import perception as _perception
from .._core.capacity import card_out_said as _card_out_said
from .._core.capacity import default_queue_notice as _default_queue_notice
from .._core.capacity import runs_too as _runs_too
from .._core.capacity import queue_wait as _queue_wait
from .._core import direct as _direct
from .._core import gil as _gil
from .._core import marked_observe as _marked
from .._core import seat as _seat
from .._core import line_share as _line
from .._core.late import LateAnswers, wait_steps
from .._core.pace import Pace
from .._core.heartbeat import Heartbeat
from .._core.stale import Stale, StaleState, StaleWatch
from .._core.transport import Transport
from .._core.rid import new_rid
from .._core.names import name_or_id
from .._core.warn import warn
from .._core.reporting import (
    OUTCOME_ERROR,
    OUTCOME_SERVED,
    OUTCOME_WARMING,
    CallMetrics,
    Reporter,
    error_of,
)
from .waits import (FRESH_S, RUN_WAIT_NAMED, RUN_WAIT_S, START_WAIT_S, Interrupted, _StartWait, _Waits, _gpu_said,
                    _network, _span)
from .chained import _Chained, _Overdue
from .._core.latency_stats import LatencyStats, now_us
from ..errors import NOT_THE_PLATFORM, InvalidRequest, SequencesError, Unavailable
from .types import Ready

if TYPE_CHECKING:
    from ..arms.robot import RobotArm



_OWN, _OWN_LEN = string.ascii_lowercase + string.digits, 12
_NAME_MOST = 256 - 1 - _OWN_LEN

_NAMES_KEPT = 256

_log = logging.getLogger("sequence_ai")


_FRAMES_KEPT = 256




_SAID_ARMS: set = set()
_GUARDS_DOC = "https://generalsequences.com/docs/arms/#arm-guards"


SAY_WAITED_S = 30.0


def _unchecked(arm: Any) -> None:
    """Said once a process, at an arm's second act, where its arm.py lists guards and its loop never called checked()."""
    if not arm.guarded or not arm.checks or "unchecked" in _SAID_ARMS:
        return
    _SAID_ARMS.add("unchecked")
    warn(f"{arm.name} lists guards: send each step through policy.checked(step) as your robot sends it - act() holds "
         "an answer to them as it comes, from where the arm reads then, and a step your loop sends after skipping rows "
         f"or holding still is not measured from the one before it ({_GUARDS_DOC})")


def _old_arm(arm: Any) -> None:
    """Said once a process, where checked() is called on an arm whose guards cannot check a step as it is sent."""
    if "old" in _SAID_ARMS:
        return
    _SAID_ARMS.add("old")
    how = ("copy urdf_arm.py and guards.py from a new `sequence init` of the arm it was made from into its folder"
           if arm.local is not None else f"`sequence arm pull {arm.name}` takes its newest")
    warn(f"{arm.name}'s urdf_arm.py is from before policy.checked(): its guards hold each answer as act() hands it back, "
         f"and each step goes as it is - {how} ({_GUARDS_DOC})")


_COST_FRESH_S = 2.0


def _id_for(name: Any) -> str:
    """The id of an episode opened under `name`, the robot's own: the name, "-" and random characters of its own.
    InvalidRequest for a name no worker would take with them - never cut, which could make two names one.
    WHY its own each time it is opened: a server keeps an episode by its id, each observation by its number, and one
    whose number it has is one sent again. Under the name alone, a program started again - one that ended without
    close(), or was killed - had its observations from 0 taken for the last program's, and its acts answered from the
    last one of those until its numbers passed them; a second robot of that name acted on the first one's; all 200.



    """
    if not isinstance(name, str) or not 1 <= len(name) <= _NAME_MOST:
        raise InvalidRequest(f"episode_id is a name of 1 to {_NAME_MOST} characters, not "
                             + (f"one of {len(name)}" if isinstance(name, str) else f"{name!r:.80}"))
    return f"{name}-{''.join(secrets.choice(_OWN) for _ in range(_OWN_LEN))}"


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





_FIRST_ANSWER_S = 30.0


def _unanswered(exc: Unavailable) -> bool:
    """Whether a ready poll, or the connect wait_until_ready() sends, went unanswered for the moment - its read timed out
    or its connection was cut on the way (the transport's "could not reach"), or the gateway answered 502, 503 or 504,
    or something other than the platform answered in its place (errors.not_the_platform) - rather than answered for
    good: refused, out of credit, the key's requests a minute (said with how to poll, _ready_body), a line or a wait for
    its card the platform ended, a start its worker said will not serve."""
    reason = (exc.details or {}).get("reason")
    if reason == NOT_THE_PLATFORM:
        return True
    if reason == "queue_timeout" or (reason == "gpu_low_stock" and (exc.details or {}).get("waited_s") is not None):
        return False
    if reason == "worker_failed":



        return False
    return isinstance(exc.__cause__, httpx.TransportError) or exc.status in (502, 503, 504)









_STAGE_WORDS = {"card": "getting the closest GPU available",
                "boot": "starting up the GPU",
                "files": "fetching the model's image and weights",
                "loading": "loading the model"}
_CPU_STAGE_WORDS = {"card": "getting the closest machine available",
                    "boot": "starting up the machine"}
_SLOW = ", slower than its start usually takes"



_NO_STAGE = "starting the machine for the model, which can take minutes"
_MINUTES = ", which can take minutes"


def _stage_words(said: dict) -> str | None:
    """Where the start a ready poll's answer stands for is (its `stage`), in its words - a deployment on CPU's (`cpu`)
    without the word GPU -, slower than its start usually takes where the platform says it is past it; None where it
    names no stage."""
    stage = said.get("stage")
    if not isinstance(stage, str) or not stage:
        return None
    words = (_CPU_STAGE_WORDS if said.get("cpu") else {}).get(stage) or _STAGE_WORDS.get(stage, stage)
    return words + (_SLOW if said.get("eta_unknown") == "past_expected" else "")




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
    for policy in list(_OPEN):
        try:
            late = getattr(policy, "_late", None)
            if late is not None:
                late.close(reason)
            rep = getattr(policy, "_act_reporter", None)
            if rep is not None:
                rep.close()
        except Exception:
            continue


_seat.on_ending(_end_reports)
atexit.register(_end_reports, "exit")


class Policy(_Waits, _Chained):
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


        self._frames: OrderedDict[str, OrderedDict[int, float]] = OrderedDict()
        self._delivered: OrderedDict[str, int] = OrderedDict()

        self._last_rid: str | None = None


        self._line_share = _line.LineShare()
        self._noted: tuple | None = None



        self._latency = LatencyStats(counters=["acts", "observations"], latencies=["act_us", "worker_us", "network_us"])





        self._pace = Pace(clock=lambda: time.monotonic())
        self._late = LateAnswers(on_run=self._report_run, pace=self._pace)


        self._stale = StaleWatch(on_stale, on_resume, pace=self._pace)

        self._playing_ends: float | None = None


        self._playing_shift = 0.0

        self._left_shift: float | None = 0.0


        self._checks = False
        self._arm_acts = 0


        self._beat: Heartbeat | None = None


        self._act_reporter = reporter





        said = None if arm is None else arm.said

        if said is not None and hasattr(self._t, "arm"):
            self._t.arm = said["name"]
        if reporter is not None and hasattr(self._t, "on_trace"):
            self._t.on_trace = lambda report: reporter.record({"connect": report if said is None else
                                                               {**report, "arm": said}})

















        self._startup_timeout_s = startup_timeout_s




        self._on_warming = on_warming or _default_warming_notice



        self._on_queue = on_queue or _default_queue_notice


        self._queue_said: tuple = (None, float("-inf"))

        self._seat_note_said = False


        self._card_out_cards: tuple | None = None


        self._served_once = False

        self._chain_init()
        self._closed = False




        self._episode: str | None = None
        self._episode_lock = threading.Lock()


        self._named: dict[str, str] = {}
        self._names: OrderedDict[str, str] = OrderedDict()




        self._last_perf: dict = {}





        self._pool: ThreadPoolExecutor | None = None




        self._interrupt = threading.Event()


        _OPEN.add(self)


        _seat._guard_signals()

        _gil.shorten()




        self._drive_lock = threading.RLock()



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
        try:
            yield
        finally:
            self._drive_lock.release()



    def _report_failed(self, metrics: "CallMetrics", exc: Exception) -> None:
        """An attempt that ended without a chunk: reported as warming when it is waited out (_wait_out: a worker loading, or
        the robot's place in line, asked for again every few seconds), else as an error — whatever was raised, not only the platform's own errors, so a failure nobody expected
        still shows on the platform beside the acts that were served. Warming and errors are tagged apart so the
        extreme values land away from the served p50."""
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

    def _episode_for(self, episode_id: str | None) -> str:
        """The id of the episode a call goes under (L0): the one open under the name `episode_id`, or whose id that is -
        opened now under the name where none is (_id_for), and this handle's current episode from now on - else the
        current one, opened now by the first observe() or act() after none was, or after end_episode(): so its
        observations reach the policy's observe method, in order, before the act that follows them, with no episode
        named."""
        with self._episode_lock:
            if episode_id is not None:
                opened = self._open_as(episode_id)
                if opened is None:
                    opened = _id_for(episode_id)
                    self._named[episode_id], self._names[opened] = opened, episode_id
                self._episode = opened
            elif self._episode is None:
                opened = self._episode = uuid.uuid4().hex
                self._named[opened] = self._names[opened] = opened
            return self._episode

    def _open_as(self, episode_id: Any) -> str | None:
        """Under _episode_lock: the id of the open episode the robot calls `episode_id`, or whose id that is - what
        label() returns and on_stale says, of one it did not name."""
        if not isinstance(episode_id, str):
            return None
        if episode_id in self._named:
            return self._named[episode_id]
        return episode_id if self._named.get(self._names.get(episode_id, "")) == episode_id else None

    def _id_of(self, episode_id: str) -> str:
        """The id of the episode the robot calls `episode_id`: the open one, else the last it called so, of those still
        known (_NAMES_KEPT) - else `episode_id` itself, an id."""
        with self._episode_lock:
            return (self._open_as(episode_id)
                    or next((i for i, name in reversed(self._names.items()) if name == episode_id), episode_id))

    def _name_of(self, episode: str | None) -> str | None:
        """What the robot calls the episode of id `episode`: the name it gave it, else the id."""
        with self._episode_lock:
            return self._names.get(episode, episode) if episode is not None else None

    def end_episode(self, episode_id: str | None = None) -> str | None:
        """End an episode on its worker now - this handle's current one (the one its observe() and act() calls go under
        when they name none, or the last they named), unless `episode_id` names another; the next call opens a new one -
        so a policy that keeps an episode's state frees it at once (its end runs) and its copy is free for the robot's
        next episode. close() ends the one left open.
        Returns the id it ended - its name first, where the robot gave it one; after a reset (its copy stopped, the
        robot moved) the new one it went on under - which its policy's episode.id begins with; None when none was open.
        Never raises.

            for episode in episodes:
                for obs in episode.observations():
                    policy.observe(obs)
                    if time_to_act():
                        robot.play(policy.act())
                policy.end_episode()

        WHY: a loop of act() calls had no way to end its episode, and a policy of one copy held it until the
        worker's idle time ran out: the next episode's first act waited for it.
"""
        with self._episode_lock:
            episode = ((self._open_as(episode_id) or episode_id) if episode_id
                       else self._episode or getattr(self._t, "open_episode", None))

            getattr(self, "_raw", {}).pop(episode, None)
            getattr(self, "_handed_at", {}).pop(episode, None)
            getattr(self, "_frames", {}).pop(episode, None)
            getattr(self, "_delivered", {}).pop(episode, None)
            if episode_id is None or episode == self._episode:

                self._episode = None

            name = self._names.get(episode) if episode else None
            if name is not None and self._named.get(name) == episode:
                del self._named[name]
            while len(self._names) > _NAMES_KEPT + len(self._named):
                self._names.pop(next(i for i, n in self._names.items() if self._named.get(n) != i))

        late = getattr(self, "_late", None)
        if late is not None:
            late.end_run("episode_end")
        stale = getattr(self, "_stale", None)
        if stale is not None:
            stale.ended()
        pace = getattr(self, "_pace", None)
        if pace is not None:
            pace.ended()



        self._playing_ends, self._playing_shift = None, 0.0
        end = getattr(self._t, "end_episode", None)
        if not episode or end is None:
            return None
        self._mark_episode_cost()
        return end(episode) or episode

    def observe(self, inputs: Any, *, episode_id: str | None = None, captured_at: Any = None) -> int:
        """Hand one observation to the policy as the robot makes it, and get its number in the episode at once. Every
        input goes through observe(); act() carries none.

            for obs in camera.frames():
                policy.observe(obs)                 # every one, as it comes
                if time_to_act():
                    actions = policy.act()          # the act function, once every one before it has gone in

        On a policy that names its methods (L0), each goes to its observe function - every one, in order, before the
        next act() calls its act function - on a connection of its own. It waits on nothing but its first connect,
        which waits out a worker that is starting as a first act() does - within the policy's startup_timeout_s (0:
        Unavailable at once) - and never a later one: one made while its worker restarts mid-episode, or while a connect
        to it is under way (an act's reconnect, on another thread), is kept for the episode's next act, which waits for
        the worker and sends it - and, kept until it is more than 5 s old, sends neither (Unavailable, details.reason
        "waited"): the robot's own thread is never held up by a connection made again. One that connect's wait leaves
        more than 5 s old is
        not sent - the robot would be moved by a scene that is gone: it keeps its number, and the act after it raises
        Unavailable (details.reason "waited") until the episode's next observation is sent. With connect(arm=), what
        the arm's observation() raises is raised here as it raised it, and the episode's acts raise until its next
        observation is sent.

        One that cannot be sent is refused (InvalidRequest) and takes no number: a key that starts with "seq.", a value
        that is no plain value, bytes or numpy array, or - on the platform - a dict key that is not a string ({0: 0.1}:
        write {"0": 0.1}). After it, or one not sent for another reason, act() raises until the episode's next one is
        sent or the episode ends; after one its server refuses, until end_episode(). An act is never answered from an
        observation older than the newest your robot made.

        `episode_id`: a name of the robot's own for its episode, of 1 to 243 characters, else this handle's current one
        - opened by the first observe() or act() after none was, or after end_episode() - which the next act() goes
        under too. The episode opened under a name is its own: its id, and its policy's episode.id, begins with the name
        and goes on with characters of its own, so another program or robot of that name never acts on its observations.

        `captured_at`: for a perception policy (sequence_ai.perception), the robot's own stamp of the frame, a number by
        any clock of the robot's; it comes back as given on the result of that frame (PerceptionResult.captured_at),
        and nothing in this library reads it. Refused (InvalidRequest) for any other policy and for inputs not a dict.

        WHY: an act was the only upload, so every frame between two acts waited for the next one - 24 frames, 1.3 MB and
        a read p50 of 425 ms from a robot at home."""
        handed = time.monotonic()
        self._loop_observed()
        episode = self._episode_for(episode_id)
        observe = getattr(self._t, "observe", None)
        if observe is None:
            raise InvalidRequest("this connection takes no observations one by one: send them with the act")
        arm = getattr(self, "_arm", None)
        if arm is not None:



            try:
                converted = arm.observation(inputs)
            except BaseException as exc:
                raised = getattr(self._t, "arm_raised", None)
                if raised is not None:
                    raised(episode, exc)
                raise
            raw, inputs = inputs, converted
            with self._episode_lock:
                self._raw[episode] = raw
                self._raw.move_to_end(episode)
                while len(self._raw) > _NAMES_KEPT:
                    self._raw.popitem(last=False)
        self._t.check(inputs, episode)
        first = getattr(self._t, "contract", None) is None
        if first and (self._startup_timeout_s is None or self._startup_timeout_s > 0):



            began = time.monotonic()
            self._await_connect(self._startup_timeout_s)
            left = getattr(self._t, "left_after_wait", None)
            if time.monotonic() - handed > FRESH_S and left is not None:

                return left(episode, time.monotonic() - began, time.monotonic() - handed)
        if captured_at is not None:


            inputs = self._stamped(inputs, captured_at)
        self._beat_start()
        try:
            number = observe(inputs, episode)
        except Unavailable as exc:

            if _network(exc):
                raise self._unreached(exc, time.monotonic() - handed) from exc
            raise
        with self._episode_lock:
            self._handed_at[episode] = handed
            self._handed_at.move_to_end(episode)
            while len(self._handed_at) > _NAMES_KEPT:
                self._handed_at.popitem(last=False)
            if isinstance(number, int) and self.perception:

                frames = self._frames.setdefault(episode, OrderedDict())
                frames[number] = handed
                while len(frames) > _FRAMES_KEPT:
                    frames.popitem(last=False)
                self._frames.move_to_end(episode)
                while len(self._frames) > _NAMES_KEPT:
                    self._frames.popitem(last=False)
        if self.perception:

            self._line_share.observed(inputs)
        self._latency.count("observations")
        return number

    def _stamped(self, inputs: Any, captured_at: Any) -> Any:
        """`inputs` with the robot's own stamp of the frame under perception.CAPTURED_KEY: a number, for a perception
        policy's inputs, which are a dict - InvalidRequest, in words, for anything else."""
        if not self.perception:
            raise InvalidRequest("observe(captured_at=...) goes to a perception policy (@seq.policy(perception=True)), "
                                 f"whose results carry it back; {self.model} is none")
        if isinstance(captured_at, bool) or not isinstance(captured_at, (int, float)):
            raise InvalidRequest(f"observe(captured_at=...) is the robot's own stamp of the frame, a number - not "
                                 f"{captured_at!r}")
        if not isinstance(inputs, dict):
            raise InvalidRequest(f"observe(captured_at=...) goes beside the keys of a dict, and these inputs are a "
                                 f"{type(inputs).__name__}")
        return {**inputs, _perception.CAPTURED_KEY: captured_at}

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

        Poll it every few seconds - as `wait_until_ready()` does (`poll_s`, 5 s). Each poll is one request on your key's
        requests a minute (600 on Starter; the other plans: https://generalsequences.com/pricing/), which every robot on
        the key shares, with its connects and keepalives; acts go to the worker and do not count. A robot polling every
        0.5 s spends 120 of them a minute: five such robots fill Starter's, and the key's requests are refused (429)
        until the minute rolls on.

        While a worker's start is getting its GPU it is (False, None), and the returned Ready's eta_unknown is
        "waiting_for_card", since how long that takes is not known in advance. Once it has its GPU, eta counts down to
        when the start should serve, and only ever down. A deployment on CPU does the same, with a machine in place of
        the GPU. Past what its start should take it is None and `eta_unknown` is "past_expected"; where the platform has
        no estimate it is a typical cold start, 120 s. The `stage` of GET /v1/act/ready's answer says where the start
        is: "card", "boot", "files" or "loading".

        The answer is for this robot: while it waits in line - put there by its connect, its deployment holding its
        `max_gpus` with every slot taken, or its `max_robots` connected - `ready` is False though a worker is up. The returned `Ready` then says where
        it stands: `queued` is True and `queue_position` its place; its body's `seat_note` says when the seats it waits
        for come back. A poll takes no seat: in line, the robot's connect asks for one at the line's pace (the answer's
        `retry_after_s`: 1 s at the head of the line, 5 s behind it), and says why it waits and about how long - as
        `wait_until_ready()` and `act()` do.

        A seat follows the Policy that holds it: given back the moment that Policy closes (`close()`, the end of a
        `with`) or its process exits or is told to end (SIGTERM, SIGHUP), and within 60 s of a crash; while the Policy
        is open it is kept by a background keepalive, and a seat holds its worker, billed as it runs, whether or not the
        robot acts, with no limit: a robot may stay connected to several policies and act on one at a time. One of the
        platform's robot-use agents ends an episode its robot has sent nothing for in 60 s, as its model calls cost the
        account while it runs, and refuses the acts after it until end_episode() starts another. Its worker's
        `idle_timeout` runs from when the robot goes. So is what its connect gives this robot before its first act - its
        seat, the worker started
        for it, its place in line, which its polls keep - so a robot that gives up waiting frees them at once, or within
        60 s when it is killed. A robot whose seat went takes one again at its next act, or waits in line.
        """
        body = self._ready_body()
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
        try:
            return self._t.get(f"/v1/act/ready?{query}")
        except Unavailable as exc:
            if exc.status != 429:
                raise


            raise Unavailable(
                f"{exc.message} - ready() polls count against the key's requests a minute, with every robot's on "
                "the key: poll every few seconds, as wait_until_ready() does (every 5 s), or at the line's "
                "retry_after_s", status=exc.status, code=exc.code, body=exc.body, details=exc.details,
                retry_after_s=exc.retry_after_s, request_id=exc.request_id, hint=exc.hint) from exc

    def _say_queued(self, position: Any, eta_s: Any, waited_s: float, reason: Any, note: Any = None,
                    details: Any = None) -> None:
        """Tell on_queue where this robot stands - as its connect's line answer says it (_wait_out), never a ready
        poll's, which leaves out why it waits and for about how long. The default notice at a new place or after 5 s
        (the head of the line asks every second); one of the caller's own, on every ask. The default notice also says,
        once a Policy, when the seats this robot waits for come back (`note`, the line answer's hint) - so a line that
        stalls behind a robot that left without closing reads as what it is.
        

        Where its answer (`details`) says the platform has none of its card anywhere and names the cards this policy
        runs on too, the default notice says what to do about it in its own words (capacity.card_out_said) - in the
        note's place, and again whenever those cards change.
        
"""
        now = time.monotonic()
        if self._on_queue is _default_queue_notice:


            cards = (str((details or {}).get("gpu")), tuple(_runs_too(details)))
            out = _card_out_said(details, when=False) if cards[1] else None
            if out is not None and cards != self._card_out_cards:

                self._card_out_cards, self._seat_note_said = cards, True
                print(f"[sequences] while in line: {out[0].lower()}{out[1:]}", file=sys.stderr, flush=True)
            elif isinstance(note, str) and note and not self._seat_note_said:
                self._seat_note_said = True
                print(f"[sequences] while in line: {note}", file=sys.stderr, flush=True)
            if position == self._queue_said[0] and now - self._queue_said[1] < 5.0:
                return
            self._queue_said = (position, now)
            _default_queue_notice(position, eta_s, waited_s, reason, details=details)
            return
        self._on_queue(position, eta_s, waited_s, reason)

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

        It places the robot itself: its polls only look, and while one says the robot holds nothing (`cold`) it
        connects - at most once every `poll_s` - which seats the robot on a running worker with room, starts a worker
        for it on the closest GPU available, or puts it in line. In line, its connect asks for a seat again at the
        line's pace (the answer's `retry_after_s`), saying where it stands and why (`on_queue`), until it is seated or
        the platform's queue_timeout_s ends the line; while a worker starts for it, or its version builds, it only
        polls, every `poll_s` - sooner while a worker starts, when the platform's answer says so (`retry_after_s`), as
        when it is nearly up.

        Once it is seated, the connection to the worker is opened before it returns - the TLS handshake done and the
        worker's certificate checked - so an act sent at once waits for neither, and from then on the robot holds its
        place on the worker as a first act would have given it. That takes at most the connection's own timeout
        (connect(timeout_s=), 30 s by default). A connection that fails, or is still opening then, does not hold it: a
        warning says so, and the first act connects or opens its own.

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
        return self._wait_ready(timeout_s, poll_s)

    def _connect_wait(self) -> float:
        """connect()'s own wait (wait=True, its default), before it hands the robot its Policy: wait_until_ready()'s,
        within the policy's startup_timeout_s where it set one, else START_WAIT_S - the platform's wait for a start's
        card - saying every SAY_WAITED_S how long it has waited and how long it may; past it, Unavailable as
        wait_until_ready() gives up, its bound named. Ctrl-C stops it, and connect() closes the connection.
        WHY: a loop that never called wait_until_ready() met a cold start at its first act, and raised.

 """
        say = SAY_WAITED_S if self._on_warming is _default_warming_notice else None
        if self._startup_timeout_s:
            return self._wait_ready(self._startup_timeout_s, named="startup_timeout_s", say_every_s=say)
        named = (f"connect's wait, {START_WAIT_S:.0f} s at most - startup_timeout_s= waits longer for a policy that "
                 "starts slower")
        return self._wait_ready(START_WAIT_S, named=named, say_every_s=say)

    def _wait_ready(self, timeout_s: float | None, poll_s: float = 5.0, *, named: str | None = None,
                    say_every_s: float | None = None) -> float:
        """wait_until_ready()'s wait - and connect()'s (_connect_wait): `named`, its bound as a give-up names it;
        `say_every_s`, how often a line on stderr says how long it has waited and how long it may."""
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
                more = {k: v for k, v in (("named", named), ("say_every_s", say_every_s)) if v is not None}
                self._poll_until_ready(timeout_s, poll_s, **more)


                if loading is None and keyframes and own and getattr(gateway, "video", None) is True:
                    loading = _marked.warm()
                    self._say_loading(loading, over)
                if loading is not None:
                    self._wait_loaded(loading, None if timeout_s is None else began + timeout_s)
        finally:
            over.set()
        return time.monotonic() - began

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

    def _wait_loaded(self, loading: threading.Event, deadline: float | None) -> None:
        """wait_until_ready()'s wait for the picture encoders (marked_observe.warm) once the model is ready, to the wait's
        own deadline at most - past it, the first picture waits for the rest - interrupt() raising out of it as out of
        the wait for the model. What the robot waits for is said by _say_loading."""
        while not loading.wait(0.05 if deadline is None else max(0.0, min(0.05, deadline - time.monotonic()))):
            if self._interrupt.is_set():
                raise Interrupted()
            if deadline is not None and time.monotonic() >= deadline:
                return

    def _nothing_of_ours_there(self, exc: Unavailable, started: float) -> bool:
        """Something other than the platform has answered this wait since it began, for _FIRST_ANSWER_S, and the
        platform never has on this connection: raised then, as a wrong base_url was at once."""
        return ((exc.details or {}).get("reason") == NOT_THE_PLATFORM
                and not getattr(self._t, "platform_answered", True)
                and time.monotonic() - started >= _FIRST_ANSWER_S)

    def _poll_until_ready(self, timeout_s: float | None, poll_s: float, *, named: str | None = None,
                          say_every_s: float | None = None) -> float:
        """wait_until_ready()'s wait, until this robot holds a seat on a running worker - its connection to it open - or
        its limit passes: the seconds that took. A poll only looks (GET /v1/act/ready): what places the robot is its
        connect (DirectConnection.place), sent from here - while it holds nothing (`cold`), at most once every `poll_s`,
        so again after a start that failed or a place that went; in line, as its ask for a seat, at the line's pace with
        no poll between, where it stands said in the connect's own words (_wait_out: its reason and its wait's estimate,
        which a poll's answer leaves out) and the line ended here by the caller's own `timeout_s` alone - the platform's
        queue_timeout_s ends it through the connect; never while a worker starts for it (`starting`) or its version
        builds (`building`). Seated by its connect, its connection opens as on a ready answer.
        
"""


        wait_for = (_StartWait(timeout_s, named or "wait_until_ready timeout_s") if timeout_s is not None
                    else _StartWait(self._startup_timeout_s or None))
        started = wait_for.began
        said_at = started
        missed = 0
        placed: float | None = None
        unplaced = 0
        line = False
        seat_said = False
        body: dict = {}
        while True:
            if say_every_s is not None and time.monotonic() - said_at >= say_every_s:

                said_at = time.monotonic()
                print(f"[sequences] {self._model}: waited {_span(said_at - started)} of at most "
                      f"{_span(wait_for.deadline - started)} for it to be ready - Ctrl-C stops the wait, and "
                      "connect(..., wait=False) returns at once", file=sys.stderr, flush=True)
            if line:
                status = "queued"
            else:
                try:
                    body = self._ready_body()
                except Unavailable as exc:






                    if (not _unanswered(exc) or time.monotonic() >= wait_for.deadline
                            or self._nothing_of_ours_there(exc, started)):
                        raise
                    missed += 1
                    if missed == 1:
                        print(f"[sequences] {self._model}: the platform did not answer a ready poll ({exc.message}); "
                              "asking again", file=sys.stderr, flush=True)
                    wait = max(0.5, min(poll_s, 2.0 ** (missed - 1), wait_for.deadline - time.monotonic()))
                    if self._interrupt.wait(wait):
                        raise Interrupted()
                    continue
                missed = 0
                wait_for.saw(body)
                if body.get("ready"):




                    self._open_connection()
                    return time.monotonic() - started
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
                placed = time.monotonic()
                try:
                    self._t.place()
                except Unavailable as exc:
                    if not (exc.queued or exc.warming):





                        if (not _unanswered(exc) or self._nothing_of_ours_there(exc, started)
                                or (time.monotonic() >= wait_for.deadline
                                    and (not line or wait_for.bounds_a_line))):
                            raise
                        unplaced += 1
                        if unplaced == 1:
                            print(f"[sequences] {self._model}: the platform did not answer a connect ({exc.message}); "
                                  "asking again", file=sys.stderr, flush=True)
                        wait = max(0.5, min(poll_s, 2.0 ** (unplaced - 1), wait_for.deadline - time.monotonic()))
                        if self._interrupt.wait(wait):
                            raise Interrupted()
                        continue
                    unplaced = 0
                    line = exc.queued
                    if line:
                        self._wait_out(exc, wait_for, started)
                        continue

                    wait_for.saw(exc.details)
                    body, status = {**exc.details, "status": "starting"}, "starting"
                else:

                    self._open_connection()
                    return time.monotonic() - started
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
                         else f"was still {_stage_words(body) or 'loading'}"

                              + (f"; it reports about {eta:.0f}s to go" if eta is not None else ""))


                gpu = _gpu_said(body.get("gpu"))


                stopped = ": the server stopped: it answered, and now nothing listens there" if status == "stopped" else ""
                if status == "no_seat":


                    raise Unavailable(f"{self._model} {doing} after {wait_for.after():.0f}s ({wait_for.why()}): "
                                      f"{body.get('why')}", status=503, body={}, retryable=True,
                                      details={"reason": "not_seated"})
                raise Unavailable(
                    f"{self._model} {doing} after {wait_for.after():.0f}s ({wait_for.why()})" + stopped
                    + (f"; {gpu}" if gpu else ""),
                    status=503, body={}, retry_after_s=eta, warming=True,
                    details={"gpu": body["gpu"]} if gpu else None,
                )






            asked = body.get("retry_after_s") if status in ("queued", "starting") else None
            wait = max(0.5, min(poll_s, asked or poll_s, wait_for.deadline - time.monotonic()))
            if self._interrupt.wait(wait):
                raise Interrupted()

    def act(self, *, episode_id: str | None = None, seed: int | None = None,
            max_age_s: float | None = None) -> Any:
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
        what rate is the policy's to declare (@seq.policy(hz=, action_chunk_valid_len=, action_chunk_replan_at=)), and
        what differs
        between robots goes in their observations.

        What the platform noted of an answer is said with warnings.warn, once for each kind.

        A step one of the platform's robot-use agents answers while its model is still thinking says so,
        "thinking": true: it holds the arm where it is, and is played as any step - nothing in this library reads,
        refuses or drops a key of an answer.


        A perception policy's answer (@seq.policy(perception=True), sequence_ai.perception) comes back read: a
        PerceptionResult, its items by name (a depth map a float32 array, decoded when first read), with `frame`, the
        number observe() gave the frame it answers, `observed_at` and `age_s` by this machine's monotonic clock, and
        `late`: whether that frame was older than `max_age_s` seconds when act() handed it over (None without
        max_age_s). A late result is still handed over, marked, as the newest the robot knows; a result of a frame older
        than one already handed over (a retry's, come back late) is None. A robot of a batch whose frame its policy did
        not answer raises PolicyError, in its policy's words; an answer this sequence-ai cannot read raises
        PerceptionDecodeError (UnsupportedEnvelopeVersionError for a newer version), with `.raw`, the answer as it came.
        Any other policy's answer is handed over as it came; max_age_s changes nothing of it.

        ⚠️ What comes back is model output, not a safe robot command. Nothing in this
        library checks joint limits, reachability, collisions, or whether the step is safe at
        the robot's current velocity. Validate before you actuate.

        A worker that is starting - the first, or one starting because the robot's last one ended - is waited out:
        within the policy's
        `startup_timeout_s` (by default 1800 s from its first ask, as the platform names no deadline for a start; 0
        raises `Unavailable` at once instead), and `interrupt()` from another thread ends the wait. Where that wait - a
        start, a place in line, a server of your own warming up - leaves the newest observation more than 5 s old, the
        act is not sent: once the worker is up it raises `Unavailable` (details.reason "waited"), and so does every act
        of the episode until its next observation is sent - observe again, then act(). One handed over meanwhile, from
        another thread, is acted on as ever. So with this machine's network: an act it holds on its way more than 5 s -
        its tries lost and sent again on a connection made anew, or its answer late - is not answered from an
        observation more than 5 s old, the one it was asked with: it raises `Unavailable` (details.reason "waited", in
        words that say the network held it) and so does every act of the episode until its next observation. A policy
        that is slow by itself is answered as ever: its own time on an act is not the network's.
        """





        asked_at = time.monotonic()






        stale = self._interrupt.is_set()
        self._assert_open()
        if max_age_s is not None and (isinstance(max_age_s, bool) or not isinstance(max_age_s, (int, float))
                                      or not max_age_s > 0):
            raise InvalidRequest(f"act(max_age_s=...) is how old a perception result's frame may be, in seconds above 0 "
                                 f"- not {max_age_s!r}")
        self._beat_start()
        with self._driving("act"):


            if stale:
                self._interrupt.clear()
            options: dict[str, Any] = {} if seed is None else {"seed": seed}


            options["episode_id"] = self._episode_for(episode_id)
            if not isinstance(self._t, _direct.DirectConnection):
                raise InvalidRequest("act() calls the policy's act function on its worker, which only a direct "
                                     "connection reaches")
            if getattr(self, "_capture", None) is not None:


                asked_at = self._read_before_act(options["episode_id"], self._act_wait())
            answer = self._answer(options, asked_at=asked_at)
            if _perception.is_answer(answer) and self.perception:

                return self._perceived(options["episode_id"], answer, max_age_s)
            arm = getattr(self, "_arm", None)
            if arm is None:
                return answer


            with self._episode_lock:
                state = self._raw.get(options["episode_id"])
            steps = arm.action(answer, state)
            self._arm_acts += 1
            if self._arm_acts == 2 and not self._checks:
                _unchecked(arm)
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
        body, done = self._arm_watched(options, asked_at=asked_at)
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
        the round trip (latency_us.network_us: the network both ways, and this machine) - each with its p50, p95 and p99
        once there are enough. A wait before an act's answered try - a worker starting, a line - is in act_us alone.
        Connected by lines (connect(lines=)), "lines" too: each line's interface,
        whether it is open, the acts sent on it, how many it answered first, its failed requests, and how much later
        than the first its other answers came (lines_stream.LinesStream.stats).
        Once it sent a sequence_ai.Video, gauges.video_crf gives its CRF (23 at full quality for all sizes); once it
        sent a camera picture not marked as a
        keyframe of its own, gauges.picture_qp: with "keyframes" 17 for one of 100,000 pixels or fewer, 28 from 640x480
        on (codec.marked.picture_qp), whatever the connection; with "auto" 17, 23 or 28 as the connection asks for, and
        none while they go as they are - as with "exact", the default.
        On the platform, what this connection's model calls have cost the account so far, "cost_usd" (GET
        /v1/act/model-calls, read again at most every 2 s), of it the episode under way's, "episode_cost_usd", and the
        last ended one's, "last_episode_cost_usd" (each end_episode() marks the number then) - none of them where the
        platform does not say it, as for a server of the robot's own.
"""
        out = self._latency.snapshot()
        usd = self._model_calls_usd()
        if usd is not None:
            marks = getattr(self, "_cost_marks", ())
            out["cost_usd"] = usd
            out["episode_cost_usd"] = round(max(0.0, usd - (marks[-1] if marks else 0.0)), 6)
            if marks:
                out["last_episode_cost_usd"] = round(marks[-1] - (marks[-2] if len(marks) > 1 else 0.0), 6)
        crf = _marked.video_crf(self._t)
        if crf is not None:
            out["gauges"]["video_crf"] = crf
        qp = _marked.pictures_qp(self._t)
        if qp is not None:
            out["gauges"]["picture_qp"] = qp
        names = getattr(self._t, "_lines", None)
        if names:
            stream = getattr(getattr(self._t, "_worker", None), "_stream", None)
            each = getattr(stream, "stats", None)
            out["lines"] = each() if callable(each) else [{"line": name, "open": False} for name in names]
        return out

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
                 else _stage_words(d) or _NO_STAGE)
        if words != getattr(self, "_stage_said", None):

            first = (getattr(self, "_stage_said", None) is None and words not in (_NO_STAGE, "its version is building")
                     and not words.endswith(_SLOW))
            self._stage_said = words
            print(f"[sequences] {self._model}: {words}{_MINUTES if first else ''}", file=sys.stderr, flush=True)

    def _model_calls_usd(self, *, fresh: bool = False) -> float | None:
        """What this connection's model calls have cost the account so far, as the platform says it (GET
        /v1/act/model-calls?session=: {"session", "calls", "usd"}), read again at most every _COST_FRESH_S unless
        `fresh` - None where the platform does not say it: a server of the robot's own (no session), a platform from
        before the route, a read it did not answer (503 model_calls_unread)."""
        now = time.monotonic()
        last = getattr(self, "_cost_read", None)
        if last is not None and not fresh and now - last[0] < _COST_FRESH_S:
            return last[1]
        session = getattr(self._t, "session", None)
        get = getattr(getattr(self._t, "_gateway", None), "get", None)
        if not isinstance(session, str) or not session or not callable(get):
            return None
        try:
            got = get(f"/v1/act/model-calls?session={session}")
        except SequencesError:
            got = None
        usd = got.get("usd") if isinstance(got, dict) else None
        usd = float(usd) if isinstance(usd, (int, float)) and not isinstance(usd, bool) else None
        self._cost_read = (now, usd)
        return usd

    def _mark_episode_cost(self) -> None:
        """What this connection's model calls had cost as an episode ended, marked on a thread of its own - the robot's
        end_episode() waits for no platform - so stats() says the last episode's share from the two marks around it."""
        if not getattr(self._t, "session", None) or not callable(getattr(getattr(self._t, "_gateway", None), "get",
                                                                         None)):
            return

        def mark() -> None:
            usd = self._model_calls_usd(fresh=True)
            if usd is not None:
                with self._episode_lock:
                    self._cost_marks = (tuple(getattr(self, "_cost_marks", ())) + (usd,))[-2:]

        threading.Thread(target=mark, name="sequence-ai-episode-cost", daemon=True).start()

    def _arm_watched(self, options: dict[str, Any], *, asked_at: float | None = None) -> tuple:
        """_predict_raw, the arm watched while it is on its way (_core/stale.py): asked while the answer the robot plays
        still has valid steps, it is watched to when that answer runs out, and its own answer after it - (its answer,
        the stretch with nothing to play it ended: None for none), that stretch resumed - on_resume - by _answer before
        act() hands the answer back. Each at the policy's declared numbers from its act's send, whatever the robot's
        loop does (_core/pace.py only reads its asks, to say), and an answer asked for ahead never later than `asked_at`
        - act()'s call - plus its valid steps at hz: the send the transport counts from is its last try's, which a
        renewal, a reconnect or a retry can make later. When the answer the robot plays runs out is this Policy's own
        (_playing_ends): what it handed back, never what reached its transport after (an act interrupt() gave up on),
        nor a connection's that has none yet (another worker), nor last episode's - one time, read once as act() is
        called, that whether it asks ahead and when on_stale is called both go by.

 
"""
        asked_at = time.monotonic() if asked_at is None else asked_at
        watch = getattr(self, "_stale", None)
        chunk_ends = getattr(self._t, "chunk_ends", None)
        if watch is None or not callable(chunk_ends):
            return self._predict_raw(options), None
        ends = getattr(self, "_playing_ends", None)
        ahead = ends is not None and ends > asked_at


        self._left_shift = None if ends is None else getattr(self, "_playing_shift", 0.0)


        pace = getattr(self, "_pace", None)
        if pace is not None:
            pace.asked(ends is not None, getattr(self._t, "_plays", None))
        watch.asking(ends, self._name_of(options.get("episode_id")))
        try:
            body = self._predict_raw(options)
        except BaseException:
            watch.failed()
            if pace is not None:
                pace.failed()
            raise
        came = time.monotonic()
        if pace is not None:
            pace.answered()
        ends = sent_ends = chunk_ends()



        chunk_s = getattr(self._t, "_chunk_s", None)
        chunk_s = chunk_s() if callable(chunk_s) else None
        whole = isinstance(chunk_s, (int, float)) and not isinstance(chunk_s, bool)
        if ahead and ends is not None and whole:
            ends = min(ends, asked_at + chunk_s)
        elif getattr(self, "_playing_ends", None) is None and ends is not None and whole and self._asks_ahead():






            ends = max(ends, came + chunk_s)

        self._playing_ends = ends
        self._playing_shift = ends - sent_ends if ends is not None and sent_ends is not None else 0.0
        return body, watch.answered(ends, ahead)

    def _asks_ahead(self) -> bool:
        """Whether this Policy's policy asks for its next answer before the one it plays runs out: an
        action_chunk_replan_at before its last valid step (_core/late.py wait_steps). One that asks at its last valid
        step has its robot wait for every answer, by its declared numbers."""
        plays = getattr(self._t, "_plays", None)
        plays = plays if isinstance(plays, dict) else {}
        return bool(wait_steps(plays.get("action_chunk_valid_len"), plays.get("action_chunk_replan_at")))

    def _left_ms(self, said: float | None) -> float | None:
        """What was left of the answer the robot plays as this act was asked, for late.py: `said` - what the act told
        its worker (X-Seq-Chunk-Left-Ms, counted from that answer's send) - moved to this Policy's own time for that
        answer (_arm_watched: an episode's first runs out its valid steps after it came); None where nothing played,
        an episode's first act. What the worker is told is not changed."""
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
        (_predict_raw) - and its request's id, which a perception result and its errors carry."""
        self._last_perf = body.get("perf") if isinstance(body.get("perf"), dict) else {}
        rid = body.get("request_id")
        self._last_rid = rid if isinstance(rid, str) else None

    def _perceived(self, episode: str, answer: dict, max_age_s: float | None) -> Any:
        """A perception policy's answer as act() hands it over: read (perception._received), its age from when observe()
        was handed its frame - or None where that frame is older than one a result was already handed over of (a
        retry's or a reconnect's answer, come back late)."""
        now = time.monotonic()
        with self._episode_lock:
            frames = dict(self._frames.get(episode) or {})
        result = _perception._received(answer, observed_at=frames.get, max_age_s=max_age_s, now=now,
                                       request_id=self._last_rid)
        self._said_line(answer)
        with self._episode_lock:
            last = self._delivered.get(episode)
            if result.frame is not None and last is not None and result.frame < last:
                behind = True
            else:
                behind = False
                if result.frame is not None:
                    self._delivered[episode] = result.frame
                    self._delivered.move_to_end(episode)
                    while len(self._delivered) > _NAMES_KEPT:
                        self._delivered.popitem(last=False)
        if behind:
            if not getattr(self, "_said_behind", False):
                self._said_behind = True
                warn(f"act() dropped a result of frame {result.frame}: one of frame {last}, a newer frame, was already "
                     "handed over (a retry's answer, come back late) - act() returns None for it", line=False)
            return None
        return result

    def _said_line(self, answer: dict) -> None:
        """This act's time on the line, its answer read: told to the session's LineShare with the bytes its
        observation went up as and its answer came down as, and what it says - once a session - warned and logged.
        Nothing for an act _note_outside did not count (the first after a connect, one that waited for its worker)."""
        noted, self._noted = self._noted, None
        if noted is None:
            return
        worker = getattr(self._t, "_worker", None)
        ping = getattr(getattr(worker, "outside", None), "ping_ms", None)
        up = getattr(getattr(self._t, "_observation_sizes", None), "last", None)
        said = self._line_share.acted(noted[0], noted[1], ping, up, _line.answer_bytes(answer), self.hz,
                                      _marked.picture_bytes_of(self._t))
        if said is not None:
            warn(said, line=False)
            _log.info("%s", said)

    @property
    def perception(self) -> bool:
        """Whether the policy is a perception policy, as its server declared it (@seq.policy(perception=True)): act()
        then hands back a PerceptionResult (sequence_ai.perception). False before this handle has connected."""
        return bool((getattr(self._t, "_plays", None) or {}).get("perception"))

    def _split(self, metrics: CallMetrics) -> None:
        """An answered act's time split for stats(): its worker's own (its answer's handler_ms, from the act's last byte
        to its answer) and the rest of that try's round trip - the network both ways, and this machine - where the
        worker says its time as a number of 0 or more; a try before it, and the wait for it, are in neither."""
        handler = metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None
        if (metrics.total_ms is None or isinstance(handler, bool) or not isinstance(handler, (int, float))
                or not math.isfinite(handler) or handler < 0):
            return
        self._latency.sample("worker_us", handler * 1000.0)
        self._latency.sample("network_us", max(0.0, metrics.total_ms - handler) * 1000.0)

    def _note_outside(self, metrics: CallMetrics) -> None:
        """What an act its worker answered spent outside the worker - its time here less the worker's handler_ms - into
        its connection's window, which each next act tells the worker (X-Seq-Outside-Ms): the worker holds an act for
        other robots only within what is left of the robot's buffer after it. Not an act that waited for a starting
        worker, came first after a connect (the connect is in its time) or opened its connection: none of that comes
        again on the next act. What it waited for the robot's line, its video is fitted by too
        (marked_observe.acted)."""
        note = getattr(self._t, "note_outside", None)
        handler = metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None
        if (note is None or metrics.total_ms is None or metrics.warmup_ms is not None or metrics.first_after_connect
                or metrics.tcp_ms is not None or metrics.tls_ms is not None
                or not isinstance(handler, (int, float)) or isinstance(handler, bool)):
            return
        note(metrics.total_ms - float(handler))
        _marked.acted(self._t, metrics.total_ms, metrics.perf)
        if self.perception:

            self._noted = (metrics.total_ms, metrics.perf)

    def _predict_raw(self, options: dict[str, Any]) -> dict:
        """act() (a call, L0): one /act carrying {seed, episode_id, params} - no data: every input goes through
        observe() - and its worker's answer, its `outputs` untouched. A worker that is starting, or a
        slot this robot waits in line for, is waited out as observe()'s first connect waits it out (_wait_out): each
        retry said, within `startup_timeout_s` - 0 raises at once."""
        payload: dict[str, Any] = {"model": self._model}
        payload.update({k: v for k, v in options.items() if v is not None})
        wait_for = self._act_wait()


        capture = getattr(self, "_capture", None)
        recaptured = False
        if capture is not None and self._captured_number is not None:
            payload["observed"] = self._captured_number


        waits_until = wait_for.deadline if getattr(self, "_served_once", False) else None
        while True:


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
                body = self._post_interruptible(dict(payload), rid, metrics, **more)
                metrics.total_ms = (time.monotonic() - t0) * 1000.0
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
                    late.answered(metrics.total_ms, getattr(self._t, "_plays", None), counted=counted,
                                  worker_ms=metrics.perf.get("handler_ms") if isinstance(metrics.perf, dict) else None,
                                  left_ms=self._left_ms(metrics.chunk_left_ms))
                metrics.finalize()
                self._note_outside(metrics)
                self._split(metrics)



                if metrics.rid_echo is not None and metrics.rid_echo != rid:
                    metrics.rid_mismatch = True
                    warn("the worker answered this act under another request id than the one it was sent, so "
                         "`sequence policy logs --rid` cannot join the worker's lines to it")
                self._report(metrics)
                break
            except _Overdue as late:


                self._report_failed(metrics, late.error)
                raise late.error from None
            except Unavailable as exc:
                self._report_failed(metrics, exc)
                held = isinstance(exc.details, dict) and exc.details.get("reason") == "waited"
                if capture is not None and not recaptured:


                    if not held:
                        self._wait_out(exc, wait_for, wait_for.began)




                    self._until_up(wait_for)
                    recaptured = True
                    payload["observed"] = self._read_robot(payload["episode_id"])
                    continue
                if capture is not None and held:
                    raise self._read_once(exc)
                try:
                    self._wait_out(exc, wait_for, wait_for.began)


                    self._fresh_after_wait(payload.get("episode_id"), wait_for)
                except Unavailable as raised:
                    waited_out = isinstance(raised.details, dict) and raised.details.get("reason") == "waited"
                    if capture is not None and waited_out:
                        raise self._read_once(raised) from None
                    raise
            except Exception as exc:
                self._report_failed(metrics, exc)
                raise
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
    def action_chunk_valid_len(self) -> int | None:
        """How many steps of each answer may be played, as the policy's server declared it."""
        return (getattr(self._t, "_plays", None) or {}).get("action_chunk_valid_len")

    @property
    def action_chunk_replan_at(self) -> int | None:
        """The step of an answer at which the next one is asked for, as the policy's server declared it."""
        return (getattr(self._t, "_plays", None) or {}).get("action_chunk_replan_at")

    def checked(self, step: Any) -> Any:
        """
        One step as your robot sends it to its motors, held to its arm's guards again - from the step it sent before:

            arm_user.move_to(policy_user.checked(rows_user[row_user]))

        act() holds each answer to the guards in arm.py as it comes, from where the robot reads then. A loop that goes on
        from the row the arm has reached sends a row they never measured from the one it sent before - rules.max_step
        let its first step jump the rows it skipped - and a step they hold came back where the robot read, which an arm
        whose servos sag under its weight sank to at every answer. Through checked(), each step is measured from the one
        sent before, a step held stays where the robot was sent, and none goes more than 0.5 rad from where it reads.
        With no arm, or one whose arm.py lists no guards, the step as it is. (sequence_ai.arms; urdf_arm.py's checked)



        """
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
        observe()'s first connect, wait_until_ready(). It raises `Interrupted` out of that call. Thread-safe, and the
        only method meant to be called from a thread other than the one driving.

        Idempotent and safe to call when nothing is waiting: the flag is cleared at the start of each act, so an
        interrupt arriving between acts does not cancel the next one.
        """
        self._interrupt.set()

    def _report_run(self, run: dict) -> None:
        """A run of its acts as late.py ended it: one row with its reports, best-effort (reporting.run_record)."""
        rep = getattr(self, "_act_reporter", None)
        if rep is not None:
            rep.record({"run": run})

    def close(self) -> None:
        """Close the connection. Idempotent."""
        if self._closed:
            return
        self._closed = True








        give_back = getattr(self._t, "_give_back", None)
        if callable(give_back):
            give_back()
        getattr(self._t, "end_waits", lambda: None)()
        if self._pool is not None:
            on_its_way = getattr(self, "_act_future", None)
            if on_its_way is not None and not on_its_way.done():
                print("[sequences] closing: its seat given back, it waits for the act on its way to be answered - at "
                      "most its request's timeout", file=sys.stderr, flush=True)
            self._pool.shutdown(wait=True)
            self._pool = None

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
            rep.close()
        self._t.close()

    def __enter__(self) -> "Policy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
