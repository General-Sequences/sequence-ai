"""
Answers that came after their robot played the one before: counted into the robot's on-time share, and said once a
process with what would let it keep moving.

In one sentence: each act answered beside what was left of the answer its robot played as it asked for it - that
answer's action_chunk_valid_len steps at hz from when it was asked for, less the time since: the X-Seq-Chunk-Left-Ms
its act told the worker (worker_transport.post_act; a robot asks at its action_chunk_replan_at step or, having one act
on its way at a time, when the answer before came, whichever is later) → an answer slower than that is late, the arm
standing still for the difference → each stretch of such acts a run: its answers held to the one before, the late
ones and the time stood still, reported as one row (reporting.run_record: what `sequence policy status`, `sequence usage
--policy` and the console say as its on-time share) as its episode ends, its Policy closes, its robot stops asking in
time (its loop's own pace) or RUN_REPORT_S goes by → and the first late answer starts a count, said SAY_AFTER_S on, or
as its Policy closes before then, once a process: how many came late, and the step to ask at that leaves time for the
slowest - its time split into the worker's own and the rest, on the way - or, where an answer and the one before it
took longer together than a step less than one plays, that asking earlier does not help: a longer valid length or a
shorter round trip does. Its answers are timed by the declared numbers whatever the robot's loop does; where its own
loop asked later than those numbers have it while they came late (pace.py), that is said in place of all of it - when it
asked, what that left each answer, the two things it can be - and never a step to ask at, which would only ask later.
That, and its asks found later than its policy's step at hz (asked_later), is the loop's: told in one warning a process
with what pace.py and stale.py have of it - by whichever saw it first (pace.explain_once) - else on the log at INFO;
the answers that came too late for any step beside it are their own time, warned of their own (rest_words).
Not held to anything: the first act on a new connection (it also opens it, and nothing was left to say), one that waited
for a starting worker, one sent after its robot had played the answer before, and a policy that declares no valid
length, no hz, or asks at its last valid step (its robot waits for every answer).
A policy that sets max_wait_for_batch (connect hands it over): its robot waits up to that long for an answer by its
author's choice, so an answer is late only past it - its time standing still reported all the same - and what is said is
that wait, never a step to ask at.

WHY: an answer that comes after the robot played its last valid step leaves the robot waiting, and on Wi-Fi a link
stalls now and then for a few hundred milliseconds - nothing else says why the robot stopped, nor what would let it
keep moving. Asking earlier makes room for an answer only while the one before it came by the step asked at: past that
a robot asks when the answer before comes, whatever step it names.
"""
from __future__ import annotations

import logging
import math
import shlex
import threading
import time
import uuid
from typing import Any, Callable, Optional

from .pace import Asks, Pace, cap, explain_once, held_back, held_up, lines, link
from .pace import ms as millis
from .warn import warn

_log = logging.getLogger("sequence_ai")

SAY_AFTER_S = 60.0

RUN_REPORT_S = 300.0

_SAID = threading.Event()
_LOCK = threading.Lock()
_REST = "a longer action_chunk_valid_len or a lower latency does"
WAIT = "max_wait_for_batch"


def wait_steps(valid_len: Any, replan_at: Any) -> Optional[int]:
    """The steps a robot plays between asking for an answer and needing it, as its policy declares them:
    action_chunk_valid_len less action_chunk_replan_at, its last valid step when unset. Over hz, the time the next
    answer must arrive in, and so the time a batch of its copy's robots' acts answers within. None when it declares no
    action_chunk_valid_len; 0 when it asks at its last valid step, its robot waiting for every answer."""
    def whole(n: Any) -> bool:
        return isinstance(n, int) and not isinstance(n, bool) and n > 0

    if not whole(valid_len):
        return None
    return max(0, valid_len - (replan_at if whole(replan_at) else valid_len))


def asked_later(ask: Optional[int], slowest: Optional[tuple], replan: Optional[int], held: int, judged: int) -> bool:
    """Whether what words() says of late answers is the robot's own loop asking later than its policy's step at hz: the
    step that would make room for them (`ask`) no earlier than the one its policy asks at (`replan`), and not each ask
    held back by the answer before it (`held` of the `judged`, pace.held_back) - that is the answers' time, not the
    loop's. The loop's is what pace.py and stale.py say of a loop too, told in one warning with theirs (_say)."""
    return (ask is not None and slowest is not None and replan is not None and ask >= replan
            and not (judged and held >= judged))


def asked_late_ms(left_ms: float, before_ms: float, before_ahead: bool, hz: float, valid_len: int, replan: int,
                  moved_ms: float = 0.0) -> float:
    """How much later than it could its robot's loop asked for an answer: past the step its policy asks at, or past the
    answer before where that came later - a robot has one act on its way at a time, and that time is the answer's. Its
    steps are counted from the act before's send, or from its answer where nothing played as that one was asked.
    `moved_ms`: how much later than that send `left_ms` counts the valid steps from - from when that answer came, or
    later by how long the arm stood for it (act/policy.py _arm_watched) - so its answer came that much sooner."""
    step, apart, came = replan / hz * 1000.0, valid_len / hz * 1000.0 - left_ms, before_ms - moved_ms
    return max(0.0, apart - (max(step, came) if before_ahead else came + step))


def steps(ms: float, hz: float) -> int:
    """The whole steps at `hz` an answer of `ms` takes a loop: it takes it at the first one after it came."""
    return math.ceil(ms / 1000.0 * hz - 1e-9)


def _split(ms: float, worker_ms: Optional[float]) -> str:
    """An answer's time, and its worker's part of it where the worker said it (handler_ms)."""
    if worker_ms is None or not 0 <= worker_ms <= ms:
        return f"{ms:.0f} ms"
    return f"{ms:.0f} ms: {worker_ms:.0f} ms in the worker, {ms - worker_ms:.0f} ms on the way"


def _to_ask_at(step: int, policy: Optional[str]) -> str:
    """What whoever runs the robot does for its answers to be asked for at `step`: `policy` as in LateAnswers."""
    number = f"action_chunk_replan_at={step}"
    if policy is None:
        return (f"To ask at step {step}, put {number} into your policy's @sequence_ai.policy(...), then start "
                f"sequence serve and your robot's program again.")
    if policy.startswith("system-") or "/" in policy:
        return f"This policy is one of ours: have your robot's program ask at step {step}."
    return lines(f"To ask at step {step}, run this, then start your robot's program again. Nothing is deployed again.",
                 f"    sequence policy set {shlex.quote(policy)} {number}")


def words(late: int, acts: int, hz: float, valid_len: int, *, ask: Optional[int] = None,
          slowest: Optional[tuple] = None, helped: int = 0, worst: Optional[tuple] = None,
          replan: Optional[int] = None, held: int = 0, judged: int = 0, policy: Optional[str] = None) -> str:
    """What is said: how many of the answers came late; then the step `ask` that leaves time for the `helped` of them
    a step makes room for, `slowest` the slowest of those (ms, its worker's ms), and what to do for it, by where its
    `policy` runs (_to_ask_at) - and, for the rest, `worst` the pair that took longest together (the answer before's ms,
    the answer's ms, its worker's ms), that no step does.
    `replan` the step its policy asks at now: a step no earlier than it is never said - asked at that step on time,
    these answers had room, so the robot asked later than the step at hz, and that is said instead, with why: where
    each of them whose act before was asked ahead (`judged`, one at least) was asked within two steps of the answer
    before, that answer past a step before that step (`held` of them, all - pace.held_back), the robot asked as it
    came - a robot has one act on its way at a time - and that is the answers' time, not its loop's; else its loop
    slower (pace.py), or its steps counted from elsewhere than its act's send. One whose act before was sent with
    nothing playing tells neither: the robot counted its steps from that act's answer."""
    whole = valid_len / hz * 1000.0
    lead = (f"{late} of {acts} answers came after this robot played the one before ({valid_len} valid steps, "
            f"{whole:.0f} ms at {hz:g} Hz from when it asked)")
    said = ""
    if ask is not None and slowest is not None:
        for_ = "the slowest" if helped == late else f"{helped} of them, the slowest"
        if replan is not None and ask >= replan and judged and held >= judged:


            room_ms = (valid_len - replan) / hz * 1000.0
            said = ".\n" + lines(
                f"Its policy asks at step {replan} already, which leaves {room_ms:.0f} ms.",
                f"That is enough for {for_} ({_split(*slowest)}).",
                f"But the answer before each came more than {(replan - 1) / hz * 1000.0:.0f} ms after its own act, a "
                f"step before step {replan}.",
                "A robot has one act on its way at a time, so this robot asked for them as it came.",
                f"Asking earlier does not help; {_REST}.")
        elif asked_later(ask, slowest, replan, held, judged):

            room_ms = (valid_len - replan) / hz * 1000.0
            said = ".\n" + lines(
                f"Its policy asks at step {replan} already, which leaves {room_ms:.0f} ms.",
                f"That is enough for {for_} ({_split(*slowest)}).",
                f"So this robot asked for them later than step {replan} at {hz:g} Hz.",
                f"Either its loop runs slower than {hz:g} Hz, or it counts its steps from elsewhere than its act's "
                f"send.",
                f"Count action_chunk_replan_at steps from when each act goes out, a step every {1000.0 / hz:.0f} ms.")
        else:
            said = ".\n" + lines(
                f"Asking at step {ask} or earlier leaves {(valid_len - ask) / hz * 1000.0:.0f} ms, enough for {for_} "
                f"({_split(*slowest)}).",
                _to_ask_at(ask, policy))
    if helped == late or worst is None:
        return lead + said
    before, ms, worker_ms = worst
    if not said:
        return lead + ".\n" + _no_room(before, ms, worker_ms, hz, valid_len)
    two, fit = steps(before, hz) + steps(ms, hz), _fit(valid_len)
    return lead + said + "\n" + lines(
        f"The other {late - helped} came with the answer before them past {fit}, the "
        f"slowest two {two}, each rounded up to a whole one.",
        f"A robot has one act on its way at a time, so no step makes room for them; {_REST}.")


def _fit(valid_len: int) -> str:
    """What an answer and the one before it have to come within: one step fewer than an answer plays."""
    return f"{valid_len - 1} step{'s' if valid_len > 2 else ''} together"


def _no_room(before: float, ms: float, worker_ms: Optional[float], hz: float, valid_len: int) -> str:
    """Why no step to ask at makes room for two answers, one of `before` ms and then one of `ms`, and what does."""
    return lines(
        "A robot has one act on its way at a time, and asks for the next at the step after it came.",
        f"So an answer and the one before it have to come within {_fit(valid_len)}.",
        f"The slowest two took {steps(before, hz) + steps(ms, hz)} steps, each rounded up to a whole one: {before:.0f} "
        f"ms, then {_split(ms, worker_ms)}.",
        f"Asking earlier does not help; {_REST}.")


def rest_words(rest: int, acts: int, hz: float, valid_len: int, worst: tuple) -> str:
    """What is said of the `rest` of the late answers no step makes room for, beside what is said of a loop that asked
    later than declared - warned, or on the log where the loop's one warning was said before: asked at the step after
    the answer before came, each would still have come past the answer's valid steps at hz (_count) - `worst` the
    slowest such pair (the answer before's ms, the answer's ms, its worker's ms). A loop on time would have waited for
    them too: their own time, not the loop's, so warned whatever is said of the loop."""
    before, ms, worker_ms = worst
    return lines(
        f"{rest} of {acts} answers came too late however early they were asked ({valid_len} valid steps, "
        f"{valid_len / hz * 1000.0:.0f} ms at {hz:g} Hz).",
        _no_room(before, ms, worker_ms, hz, valid_len))


def wait_words(late: int, acts: int, wait_ms: float, slowest: tuple) -> str:
    """What is said of a policy that sets max_wait_for_batch: how many of its answers took longer than that wait, the
    slowest of them (ms, its worker's ms), and what shortens the part of it that took most."""
    ms, worker_ms = slowest
    change = ("a GPU nearer the robot, smaller observations or a lighter loop on its computer shortens the way, and a "
              "longer max_wait_for_batch leaves room for it" if worker_ms is not None and ms > 2 * worker_ms else
              "its worker seats fewer robots as its batches take longer, and a longer max_wait_for_batch keeps more of "
              "them seated")
    return (f"{late} of {acts} answers took longer than the {wait_ms:.0f} ms this robot waits for one "
            f"(max_wait_for_batch), the slowest {_split(ms, worker_ms)}: {change}")


def slow_words(late: int, acts: int, asks: Asks, *, whole: bool = True) -> str:
    """What is said of a robot whose own loop asked later than the declared numbers have it while its answers came late
    (pace.py): how many came late by those numbers, when it asked against where they have it and what that left each
    answer, the two things it can be and how to ask on time - never a step to ask at, nor a rate. `whole` False: the
    loop's warning was said already (pace.explain_once), so this, for the log, says the count and its numbers alone."""
    runs = asks.valid / asks.hz
    lead = (f"{late} of {acts} answers came after this robot played the one before ({asks.valid} valid steps, "
            f"{millis(runs)} at {asks.hz:g} Hz from when it asked).")
    if not whole:
        return lines(lead, cap(asks.short()))
    left = (f"That left each answer {millis(runs - asks.interval_s)}, where "
            f"{millis((asks.valid - asks.replan) / asks.hz)} were planned." if asks.interval_s < runs else "")
    return lines(lead, cap(asks.measured()), left, held_up(asks.hz, asks.valid, asks.replan),
                 link("(said once a process)"))


class LateAnswers:
    """One Policy's answers, each held to what was left of the one before as it asked (see the module); `on_run` takes
    each run's row as it ends; `pace` (pace.py) when its robot asks, said in place of a step to ask at where its own
    loop asked later than the declared numbers have it while its answers came late - never what an answer is held to;
    `policy` the name its robot connected by, None for a policy server of its own."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, on_run: Optional[Callable[[dict], None]] = None,
                 pace: Optional[Pace] = None, policy: Optional[str] = None) -> None:
        self._policy = policy
        self._clock = clock
        self._on_run = on_run
        self._pace = pace
        self._lock = threading.Lock()
        self.acts = 0
        self.late = 0
        self._stood = self._stood_late = 0
        self.helped = 0
        self._judged = 0
        self._held = 0
        self._before_ahead = False
        self._ask: Optional[int] = None
        self._slowest: Optional[tuple] = None
        self._slow: Optional[Asks] = None
        self._replan: Optional[int] = None
        self._worst: Optional[tuple] = None
        self._before_ms: Optional[float] = None
        self._first_late: Optional[float] = None
        self._plays: Optional[tuple] = None
        self._wait_ms: Optional[float] = None
        self._run: Optional[dict] = None

    def answered(self, total_ms: Optional[float], plays: Any, *, counted: bool = True,
                 worker_ms: Optional[float] = None, left_ms: Optional[float] = None,
                 moved_ms: float = 0.0) -> tuple[Optional[float], Optional[float]]:
        """An act answered just now in `total_ms`, its worker's own part `worker_ms` where it said it (handler_ms), its
        policy playing as `plays` says (hz, action_chunk_valid_len, action_chunk_replan_at, as connect answered them);
        `left_ms` what was left of the answer its robot played as it asked (None: nothing said, a connection's first),
        `moved_ms` of it counted from later than that answer's send (asked_late_ms);
        `counted` False for one that waited for a starting worker or opened its connection - its time is no answer's.
        Said when SAY_AFTER_S went by since the first late answer. Returns the ms it was held to, late past them, and
        how much later than it could its robot asked for it (asked_late_ms); None where it was held to nothing, or to
        its policy's max_wait_for_batch, whenever it was asked."""
        if total_ms is None:
            return None, None
        now = self._clock()
        before_ms, self._before_ms = self._before_ms, float(total_ms)


        before_ahead, self._before_ahead = self._before_ahead, (isinstance(left_ms, (int, float))
                                                                and not isinstance(left_ms, bool) and left_ms > 0)
        plays = plays if isinstance(plays, dict) else {}
        hz, valid_len, wait = plays.get("hz"), plays.get("action_chunk_valid_len"), plays.get(WAIT)
        wait_ms = (float(wait) * 1000.0 if isinstance(wait, (int, float)) and not isinstance(wait, bool) and wait > 0
                   else None)
        rate = isinstance(hz, (int, float)) and not isinstance(hz, bool) and hz > 0
        if wait_ms is not None:

            held = (counted and before_ms is not None and rate and isinstance(valid_len, int)
                    and not isinstance(valid_len, bool) and valid_len >= 1)
        else:
            held = (counted and before_ms is not None and isinstance(left_ms, (int, float)) and left_ms > 0
                    and bool(wait_steps(valid_len, plays.get("action_chunk_replan_at"))) and rate)
        rows = []



        asks = self._pace.late() if self._pace is not None and held else None
        stands = self._pace is not None and self._pace.stands()
        with self._lock:
            if not held:
                rows.append(self._end_run("paused"))
            else:
                run = self._run
                if run is None:
                    run = self._run = {"began": now - total_ms / 1000.0, "chunks": 0, "underruns": 0,
                                       "underrun_s": 0.0, "chunk_s": round(valid_len / hz, 4)}
                self.acts += 1
                self._stood += stands and wait_ms is None
                run["chunks"] += 1
                run["last"] = now
                if wait_ms is not None:


                    left = (max(0.0, float(left_ms)) if isinstance(left_ms, (int, float))
                            and not isinstance(left_ms, bool) else 0.0)
                    if total_ms > left:
                        run["underrun_s"] += (total_ms - left) / 1000.0
                    if total_ms > wait_ms:
                        run["underruns"] += 1
                        worker = (float(worker_ms) if isinstance(worker_ms, (int, float))
                                  and not isinstance(worker_ms, bool) else None)
                        self._count_wait(float(total_ms), worker, wait_ms)
                elif total_ms > left_ms:


                    run["underruns"] += 1
                    run["underrun_s"] += (total_ms - left_ms) / 1000.0
                    worker = (float(worker_ms) if isinstance(worker_ms, (int, float))
                              and not isinstance(worker_ms, bool) else None)
                    self._count(float(total_ms), worker, before_ms, float(hz), valid_len,
                                plays.get("action_chunk_replan_at"), left_ms=float(left_ms),
                                before_ahead=before_ahead, stands=stands)
                    if asks is not None and not stands:
                        self._slow = asks
                if now - run["began"] >= RUN_REPORT_S:
                    rows.append(self._end_run("segment"))
            due = self._first_late is not None and self._clock() - self._first_late >= SAY_AFTER_S
        for row in rows:
            self._report(row)
        if due:
            self._say()
        if not held or wait_ms is not None:
            return (wait_ms if held else None), None
        return float(left_ms), asked_late_ms(float(left_ms), before_ms, before_ahead, float(hz), valid_len,
                                             plays["action_chunk_replan_at"], moved_ms)

    def _count_wait(self, ms: float, worker_ms: Optional[float], wait_ms: float) -> None:
        """A late answer of `ms` past the max_wait_for_batch `wait_ms` (under the lock): counted, the slowest kept."""
        self.late += 1
        self._wait_ms = wait_ms
        if self._first_late is None:
            self._first_late = self._clock()
        if self._slowest is None or ms > self._slowest[0]:
            self._slowest = (ms, worker_ms)

    def _count(self, ms: float, worker_ms: Optional[float], before_ms: float, hz: float, valid_len: int,
               replan: Any = None, *, left_ms: Optional[float] = None, before_ahead: bool = False,
               stands: bool = False) -> None:
        """A late answer of `ms`, after one of `before_ms` (under the lock): asked for at step k it comes in time when
        max(k, before + 1) + ms <= valid_len, both in whole steps - a loop takes an answer at the first step after it
        came and asks at the one after -, so room a step makes only while the two together fit. `replan` the step
        its policy asks at, as connect said it: what a step to say is held to (words). `left_ms` what was left of the
        answer before as it was asked for - its valid steps at hz less the time since its own act: the two acts' time
        apart, for whether the answer before held this ask back (pace.held_back), where `before_ahead`: the act before
        was asked with an answer playing, so the robot counted its steps from that act's send. One that came to an arm
        that `stands` still for each (pace.py stands) is counted and never said: its loop means to wait for it."""
        self.late += 1
        if stands:
            self._stood_late += 1
            return
        self._plays = (hz, valid_len)

        self._replan = replan if isinstance(replan, int) and not isinstance(replan, bool) and replan > 0 else None
        if self._first_late is None:
            self._first_late = self._clock()
        ask = valid_len - steps(ms, hz)
        if steps(before_ms, hz) + 1 <= ask:
            self.helped += 1
            if self._replan is not None and left_ms is not None and before_ahead:
                self._judged += 1
                apart_s = (valid_len / hz * 1000.0 - left_ms) / 1000.0
                if held_back(apart_s, before_ms / 1000.0, hz, self._replan):
                    self._held += 1
            self._ask = ask if self._ask is None else min(self._ask, ask)
            if self._slowest is None or ms > self._slowest[0]:
                self._slowest = (ms, worker_ms)
        elif self._worst is None or before_ms + ms > self._worst[0] + self._worst[1]:
            self._worst = (before_ms, ms, worker_ms)

    def _end_run(self, reason: str) -> Optional[dict]:
        """The run under way ended for `reason` (under the lock): its row, or None where no answer of it was held to the
        one before."""
        run, self._run = self._run, None
        if run is None or not run["chunks"]:
            return None
        return {"run_id": uuid.uuid4().hex, "chunks": run["chunks"], "underruns": run["underruns"],
                "underrun_s": round(run["underrun_s"], 3), "elapsed_s": round(run["last"] - run["began"], 3),
                "reason": reason, "chunk_s": run["chunk_s"]}

    def _report(self, row: Optional[dict]) -> None:
        if row is not None and self._on_run is not None:
            try:
                self._on_run(row)
            except Exception:
                pass

    def end_run(self, reason: str) -> None:
        """Its episode ended (or another reason the robot stops): the run under way is reported now."""
        with self._lock:
            row = self._end_run(reason)
        self._report(row)

    def close(self, reason: str = "closed") -> None:
        """Its Policy closes - or its process ends with it open (`reason`, act/policy._end_reports: "exit", or the signal
        that ends it) -: the run under way is reported, and a count not said yet is said now."""
        self.end_run(reason)
        if self._first_late is not None:
            self._say()

    def _say(self) -> None:
        """The late answers said, once a process: two late at least, or one past a max_wait_for_batch. One late answer
        alone is one stall - of the link, or of the worker - that its numbers say nothing more of: the step it would
        name moves every ask of the robot's for one sample, so it is not said.
        Late answers of a robot whose own loop asks later than the declared numbers (its pace late, or asked_later) are
        that loop's: said in the one warning of it where pace.py or stale.py did not say it first (pace.explain_once),
        else on the log at INFO alone. Those of them no step makes room for are not the loop's, and are warned of their
        own beside it (rest_words)."""
        if self.late - self._stood_late < 2 and self._wait_ms is None:
            return
        with _LOCK:
            if _SAID.is_set():
                return
            _SAID.set()


        now = self._pace.late() if self._pace is not None and not self._pace.stands() else None
        rest = None
        with self._lock:
            slow, late, acts = self._slow or now, self.late - self._stood_late, self.acts - self._stood


            alone = (rest_words(late - self.helped, acts, *self._plays, self._worst)
                     if self._worst is not None and late > self.helped else None)

            if self._wait_ms is not None:

                said, first = wait_words(late, acts, self._wait_ms, self._slowest), True
            elif slow is not None:


                first = explain_once()
                said = slow_words(late, acts, slow, whole=first)
                rest = alone
            else:
                hz, valid_len = self._plays
                said = words(late, acts, hz, valid_len, ask=self._ask, slowest=self._slowest,
                             helped=self.helped, worst=self._worst, replan=self._replan, held=self._held,
                             judged=self._judged, policy=self._policy)

                first = explain_once() if asked_later(self._ask, self._slowest, self._replan, self._held,
                                                      self._judged) else True

                rest = None if first else alone
        if first:
            warn(said, line=False)
        else:
            _log.info(said)
        if rest is not None:
            warn(rest, line=False)
