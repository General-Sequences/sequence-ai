

"""
An act waited for, and what holds its answer: a line that is only slow, a connection that died, or a worker that is gone.

In one sentence: the act goes on the robot's stream on a thread of its own (worker_transport.post_act) → while the line
passes on some of it, or of the pictures before it, it is waited for (climb.Climb) → a line that stands still has
the worker dialed beside it, and the act goes up both (worker_link.beside) → an act that is all there, or that its line
passed nothing of, unanswered for longer than its robot's acts take, is asked about on another connection
(worker_transport.stuck_probe) → a worker that answers nothing is gone: _WorkerGone, which the act's loop takes to the
standby at once where there is one, else through the gateway (direct.DirectConnection.post) - but not where that standby,
asked meanwhile, says nothing either: the robot's own line is out then, and the act stays.

Its line is looked at from a connection's first act to the answer: with too few answered to say what is long, and while
its worker runs it, a question would say nothing, and the line may die all the same.

WHY the line is looked at and not the time alone: on an upload that slowed down an act takes ten times as long as a moment
ago, its worker there all along. Taken for gone, its pictures went up a second time, from their first byte, on the same
slow line - and at 7 KB a second no act was ever answered again.
WHY no wait to tell slow from dead: on a line that died each second of it is one more without an answer, and an act's
picture is too old at 5 s. A dial beside a slow line costs a handshake, behind what the line brings.
"""
from __future__ import annotations

import concurrent.futures
import copy
import math
import threading
import time
from typing import Any, Callable, Optional

from .climb import GONE_S
from .direct_observe import _fresh_s
from .worker_link import SILENT_S
from .worker_transport import _RESENDS, _STUCK_MIN_S, _WorkerGone



LOOK_S, STAYS_LOOK_S = 0.05, 0.01

AGAIN_S = 1.0


def unless_stuck(worker: Any, stuck_s: Optional[float], leaves: Callable[[float], bool] = lambda stood_s: True,
                 standby: Callable[[], Any] = lambda: None) -> Callable[..., dict]:
    """worker.post_act, its answer waited for `stuck_s` (_WorkerTransport.stuck_after; None: for as long as any act may)
    on a thread of its own. Past that its worker is asked on another connection whether it runs the act (stuck_probe):
    - no answer in time: the worker is gone, _WorkerGone - but not while the act's line passes some of it on, nor within
      Climb.gone_s of the last it did, nor where the question is still behind what the line brings (Climb.mute): asked
      again then. And with much of it on its way (WorkerStream.loaded), not before `leaves()` says that its robot goes
      on elsewhere by now, asked at each look with how long nothing says that its worker is there: neither that line,
      nor another connection dialed beside it (StreamLink.there_at). Going on, or slower than it was, the line brings
      the rest, where another connection to the same worker has all of it to bring, from its first byte. Nor, however
      little is, while the robot's `standby`, up the same line, says nothing either (StreamLink.at_hand): it is asked
      once the question to the worker went a round trip unanswered, so that a worker that is gone is left as soon as ever;
    - it runs it: the act waits on for its answer, as long as any act may, on whatever connection - and once that is
      silent for SILENT_S, no other opened beside it, its worker is asked again: its machine may be gone;
    - it does not run it - the act's request, or its answer, still on its way or lost with its connection: the worker is
      there, so the act never goes elsewhere for that. Every worker runs an act once by its request id: an act that
      never reached it goes again under that id, and one it answered is waited for on its own - and goes again, answered
      once more, when the next question finds it answered still. At most _RESENDS times, the first answer taken.
    It is asked too once that connection is silent for SILENT_S, however long its robot's acts take - only then, with too
    few of them answered there to say what is long, and a server of the robot's own later (_not_its_policy).
    And where the line stands still, or a proxy on the way that had all of the act lost it (Climb.lost) or brings it on too
    slowly (Climb.late), or its answer was lost, or nothing comes down any more while its worker runs it (Climb.silent), up
    another connection too, dialed beside this one (StreamLink.beside).
    A try given up on is left to end by itself, never cut: its connection closes once it does (_WorkerTransport.close),
    and what it answers then is dropped, as what it filled in of its metrics is. Its thread is a daemon: a robot's program
    that ends is not held for that answer."""
    stuck_s = math.inf if stuck_s is None else stuck_s

    def send(payload: dict, timeout_s: Optional[float], *, metrics: Any = None, **kw: Any) -> dict:
        tries: list[tuple[concurrent.futures.Future, Callable[[], None]]] = []
        went: list[float] = []
        rid = kw.get("rid")

        def go() -> None:
            mine, was = copy.copy(metrics), dict(getattr(metrics, "__dict__", ()))

            def fills() -> None:
                if metrics is not None:
                    metrics.__dict__.update({k: v for k, v in vars(mine).items() if k not in was or v is not was[k]})

            fut: concurrent.futures.Future = concurrent.futures.Future()
            again = bool(tries)
            went.append(time.monotonic())

            def run(fut: concurrent.futures.Future) -> None:
                try:
                    fut.set_result(worker.post_act(payload, timeout_s, metrics=mine, again=again, **kw))
                except BaseException as exc:
                    fut.set_exception(exc)
                    del fut

            tries.append((fut, fills))
            threading.Thread(target=run, args=(fut,), daemon=True, name="seq-act").start()

        go()

        began = on = asked = time.monotonic()
        due = began + stuck_s
        question: Optional[concurrent.futures.Future] = None
        put: Optional[float] = None
        says: Optional[str] = None
        mute = False
        stays, stood = False, None

        climb: Any = None
        sounded, spare = None, None

        def gone() -> _WorkerGone:
            return _WorkerGone(f"its worker answered nothing in {(put - began) * 1000:.0f} ms, nor a question on "
                               "another connection")

        def stood_s() -> float:
            return time.monotonic() - max(moved or on, on, worker.there_at)
        try:
            while True:
                pending = [f for f, _ in tries if not f.done()]
                if pending:
                    left = LOOK_S if question is not None else min(LOOK_S, max(0.0, due - time.monotonic()))
                    concurrent.futures.wait(pending if question is None else [*pending, question], timeout=left,
                                            return_when=concurrent.futures.FIRST_COMPLETED)
                over = all(f.done() for f, _ in tries)
                for k, (fut, fills) in enumerate(tries):


                    if fut.done() and not isinstance(fut.exception(), _WorkerGone):
                        fills()
                        if metrics is not None and metrics.net_s is not None:


                            metrics.net_s += went[k] - went[0]
                        return fut.result()
                if over:
                    fut, fills = tries[0]
                    fills()
                    return fut.result()
                worker.looked_after()
                before, climb = climb, worker.climb(rid)
                if before is not None and climb != before and says != "running":

                    question, put, says, stays = None, None, None, False
                    on = asked = time.monotonic()
                moved = climb.moved() if climb is not None else None

                late = question is not None and time.monotonic() - put >= worker.network_probe_budget()
                if question is not None and sounded != put and time.monotonic() - put >= worker.network_probe_budget() / 3:
                    sounded, spare = put, standby()
                    if spare is not None:
                        spare.ask_if_there()
                in_vain = question is None and put is not None and says in (None, "missing")

                first = moved is None and says is None and stuck_s < AGAIN_S and not stays


                if climb is not None and (climb.still() and not first or says == "running" and climb.silent(GONE_S)
                                          or in_vain and climb.lost(moved is None or put >= moved)):
                    worker.beside(climb, rid)
                elif climb is not None and climb.alone and says in (None, "missing") and climb.late():
                    worker.beside(climb, rid, late=True)

                stays = stays and moved == stood and (question is None or not question.done())
                worker.act_stays = stays
                if stays:
                    if leaves(stood_s()):
                        raise gone()
                    due = time.monotonic() + STAYS_LOOK_S
                    continue
                if question is None:
                    due = _due(worker, climb, moved, says, on, asked, put, stuck_s, len(tries) > 1)
                    if time.monotonic() < due:
                        continue
                    if put is None or moved is None or says is not None or put < moved:
                        put = time.monotonic()
                        question = _asks(worker, put - began, rid)
                        continue
                elif not question.done():


                    if not late or moved is None or climb.taken() or (
                            time.monotonic() < max(_gone_at(worker, climb, moved), moved + GONE_S)):
                        continue
                    says = None
                else:
                    was, says, asked = says, question.result(), time.monotonic()
                    question = None
                    mute = says is None and climb is not None and climb.mute(put)
                    if says is None and climb is not None and climb.heard(put) and not mute:
                        says = "idle"
                if says is None:
                    if mute or time.monotonic() >= _gone_at(worker, climb, moved):
                        spare, stood = standby(), moved
                        stays = not mute and climb is not None and (
                            climb.loaded() or spare is not None and not spare.at_hand() and climb.alone)
                        if not stays or leaves(stood_s()):
                            raise gone()
                    due = time.monotonic() + (STAYS_LOOK_S if stays else LOOK_S)
                elif says == "missing" or says == "answered" and was == "answered":
                    if climb is not None and climb.brought() and says == "answered":
                        worker.beside(climb, rid)
                    if len(tries) <= _RESENDS and (moved is None or climb.brought() or climb.silent_s() >= SILENT_S):
                        go()
        finally:
            worker.act_stays = False

            tries.clear()
            pending = fut = fills = climb = before = question = spare = None
    return send


def _asks(worker: Any, waited_s: float, rid: Optional[str]) -> concurrent.futures.Future:
    """What `worker` says of the act of request id `rid`, not answered for `waited_s` (stuck_probe), to come."""
    said: concurrent.futures.Future = concurrent.futures.Future()

    def ask() -> None:
        try:
            said.set_result(worker.stuck_probe(waited_s, rid))
        except BaseException as exc:
            said.set_exception(exc)
    threading.Thread(target=ask, daemon=True, name="seq-asks").start()
    return said


def _gone_at(worker: Any, climb: Any, moved: Optional[float]) -> float:
    """When the worker of an act whose line last passed some of it on at `moved` is gone, answering nothing: not while a
    dial beside it that reached its machine may say more (StreamLink.given_beside), nor within GONE_S of what it said on
    one: the act has just gone on there, and the next question comes behind it. At once where none was passed on."""
    spoke = worker.there_at + GONE_S
    return spoke if moved is None else max(moved + climb.gone_s(), worker.given_beside(), spoke)


def _due(worker: Any, climb: Any, moved: Optional[float], says: Optional[str], on: float, asked: float,
         put: Optional[float], stuck_s: float, again: bool) -> float:
    """When the worker of an act is asked about it next: `stuck_s` after it went on the connection it is `on`, or after the
    last question - and, of one whose line passed some of it on, last at `moved`:
    - while some of it is on its way, for the question to have ended as the line's time is up (Climb.gone_s);
    - as all of it is there, _STUCK_MIN_S later, whatever pings its worker answers meanwhile (Climb.there), and so once
      more where its worker answered it already (not `again`);
    - one that its worker answered nothing about since is not asked about again: that time is all there is to wait for;
    - any once its connection is silent for SILENT_S, as one is given up at, however long its robot's acts take or few of
      them were answered (`stuck_s` inf) - on a server of the robot's own, as _not_its_policy says; one its worker runs,
      only then;
    - and any at once as the platform says that its robot's seat there is gone (unseated_at)."""
    if worker.unseated_at > asked and (says is not None or put is None):
        return asked
    if says == "running":
        return asked + AGAIN_S if climb is None or climb.silent(SILENT_S) else math.inf
    if (climb is not None and (put is None or moved is not None and put < moved) and climb.silent_s() >= SILENT_S
            and (not worker.own or climb.stream.silent_s() < SILENT_S or _not_its_policy(worker, climb, on))):



        return asked
    if moved is None:
        return asked + stuck_s
    since = climb.there() or moved
    if put is not None and put >= since:
        if says is None and put >= moved:
            return _gone_at(worker, climb, moved)
        return asked + (_STUCK_MIN_S if says == "answered" and not again else min(stuck_s, AGAIN_S))
    first = since + max(_STUCK_MIN_S, 0.0 if climb.taken() else climb.gone_s() - worker.network_probe_budget())
    return max(on + stuck_s, first)


def _not_its_policy(worker: Any, climb: Any, on: float) -> bool:
    """Of an act that went at `on` to a server of the robot's own, silent since: whether its picture is too old to move by
    now, and its policy is not what holds it. One that keeps Python to itself has its server answer no ping, but took the
    act off the line (Climb.still), and takes half as long again as its longest at most (paces_s).
    WHY not before: an act that reads the robot itself has its loop given its control back then (chained._overdue). Given
    up on sooner, it would wait for the server to come back, for as long as any act may."""
    waited_s = time.monotonic() - on
    return waited_s >= _fresh_s() and (climb.still() or waited_s >= worker.paces_s())
