"""
connect(max_observation_age_s=): the oldest observation an act may be answered from, which the robot's developer names,
for a robot that moving by an old picture could harm. At that age act() waits no longer, whatever took the time - its
connection, its policy or its own loop -, and an answer that comes after is handed to no act. A mixin `Policy` inherits
(sequence_ai/act/policy.py).

    policy_user = sequence_ai.connect(url_user, observe=read_sensors_user, max_observation_age_s=2.0)

In one sentence: an act goes on an observation, made as observe() was called or as act() began to read it → each turn of
its wait asks how old that is by now (_Age.over) → past the number, Unavailable, details.reason "waited", which says how
old, what took the time - by whether its server says it has the act - and what to do (too_old) → an answer that came in
the moment between is held to the same (_Age.after).

WHY a number of the developer's, and none by default: how old is too old is the robot's - how fast it moves, what is
beside it -, and one that moves by pictures seconds old today would stand still after an update.
WHY the policy's own time counts, as it does not without it (waits.FRESH_S): a picture does harm by its age, whatever
made it old.
WHY it only ever stops sooner: what stops an act without it stops it still.
"""
from __future__ import annotations

import math
import time
from typing import Any

from .._core import marked_observe as _marked
from .._core.reporting import CallMetrics
from ..errors import InvalidRequest, Unavailable
from . import waits as _waits
from .chained import _Overdue


def oldest_of(given: Any) -> float | None:
    """connect(max_observation_age_s=), checked: seconds, a finite number above 0, or None."""
    if given is None:
        return None
    try:
        seconds = float(given) if not isinstance(given, (bool, str, bytes)) else math.nan
    except (TypeError, ValueError):
        seconds = math.nan
    if not (math.isfinite(seconds) and seconds > 0):
        raise InvalidRequest("max_observation_age_s= is the oldest observation an act may be answered from, in "
                             f"seconds: a number above 0, as 2.0, not {given!r}")
    return seconds




ASKS_S, LONG_S = 0.1, 5.0


_KNOWN_S = 9.0


def _s(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds >= 0.95 else f"{seconds:.2f} s"


def too_old(age_s: float, most_s: float, held_by: str, *, reads: bool = False, answered: bool = False,
            own_s: float = 0.0, there_s: float = 0.0, behind: bool = False, waited_s: float = 0.0,
            took_s: float | None = None, why: str | None = None, up: tuple | None = None, auto: bool = False,
            twice: bool = False) -> Unavailable:
    """What an act raises whose observation, `age_s` old, is past the `most_s` its robot allows. `held_by`, what took
    the most of it: "network", its way up - or, `why`, observe() refused each since for what waits to go up already;
    "policy", its server has had it since; "worker", one that is starting, or has no place for it yet, which `why` says;
    "robot", its own loop, `own_s` of it before it asked - 0: nothing was asked; "answer", one that does not say.
    `reads`: act() reads the robot itself (connect(observe=)). `answered`: the answer came, and too late. `there_s`: for
    how long its server has had it, 0 where it has not - or the act before it, which it waits `behind`. `waited_s`: for
    how long it waited behind that one before it went itself, its observation there. `took_s`: how long the policy's
    last call took - this one's, where it was answered. `up`: why and for how long, where the connection was measured
    (marked_observe.up). `auto`: its pictures are compressed as its connection asks already (connect(pictures="auto")).
    `twice`: an act given up on went on that observation too, which waited so long - not its robot's own code.
    Unavailable, details.reason "waited", as every wait that left a picture too old is said: a loop that holds its arm
    at that goes on as ever."""
    allowed = f"past the {most_s:g} s max_observation_age_s allows"
    gone = "so the robot is not moved by a scene that is gone"
    again = "hold the arm still and act() again: it reads the robot anew" if reads else (
        "hold the arm still, observe() again and act()")
    code, for_what = (("the function given to connect(observe=)", "to read the robot") if reads else
                      ("this robot's own code", "between observe() and act()"))
    split = {}
    if held_by == "robot" and not own_s:
        said = (f"the observation this act would go on was made {_s(age_s)} ago, {allowed}: " + (
            "an act before this one went on it too, and this robot has not observed since" if twice else
            f"{code} took that time {for_what}") + ", and nothing was asked")
        words = ("its robot asked again with the observation an act was given up on with" if twice else
                 "its robot took longer to ask than max_observation_age_s allows its observation to be old")
        hint = again
    elif held_by == "network" and why is not None:
        said = (f"the observation this act would go on was made {_s(age_s)} ago, {allowed}, and observe() has refused "
                f"each one since: {why}")
        words = "observe() refused each newer observation, for what waited to go up, till that was too old"
        hint = again
    elif held_by == "worker":
        said = f"the observation this act goes on is {_s(age_s)} old, {allowed}: {why}"
        words = "its worker could not answer before its observation was older than max_observation_age_s allows"
        hint = again
    elif answered:
        first = f" - {code} took {_s(own_s)} of them {for_what}" if held_by == "robot" else ""
        if took_s is not None:
            other_s = max(0.0, age_s - took_s - (own_s if first else 0.0))
            first += (f", the policy's call {_s(took_s)}" if first else
                      f" - the policy's call took {_s(took_s)} of them") + f", the other {_s(other_s)}"
            split = {"policy_call_s": round(took_s, 2), "other_s": round(age_s - took_s, 2)}
        said = (f"this act's answer came back {_s(age_s)} after the observation it was asked with was made{first}, "
                f"{allowed}: it is not handed back, {gone}")
        words = "its answer came back after its observation was older than max_observation_age_s allows"
        hint = again
    else:
        waits = "it waits behind the act before it, which" if behind else "it"
        if held_by == "robot":
            where = f"{code} took {_s(own_s)} of that {for_what}"
            words = "its robot took most of what max_observation_age_s allows its observation to be old to ask"
        elif held_by == "policy":
            had = f"{waits} its server has had" if behind else "its server has had it"
            had += f" for over {_KNOWN_S:.0f} s" if there_s > _KNOWN_S else (
                f" for {_s(there_s)}" + ("" if behind else " since" if waited_s else " of that"))
            if waited_s:
                had = f"it waited {_s(waited_s)} of that behind the act before it" + (f", {had}" if there_s else "")
            where = f"{had}, and what takes the time is the policy, " + (
                f"whose last answer took {_s(took_s)}" if took_s is not None else "or another robot's act before it")
            words = "its policy had not answered as its observation grew older than max_observation_age_s allows"
        else:
            where = f"{waits} " + (f"was on its way up for {_s(age_s - there_s - waited_s)} of that" if there_s else
                                   "is on its way up still")
            where += ("" if up is not None else ", and what takes the time is this robot's connection, or a server too "
                                                "busy to read what it is sent")
            words = "its observation was on its way up as it grew older than max_observation_age_s allows"
        said = (f"the observation this act goes on is {_s(age_s)} old and no answer has come back, {allowed}: {where}. "
                f"It is waited for no longer, and should it come, it is not handed back, {gone}")
        hint = again
    if held_by == "policy":
        hint += ("; where this repeats, the policy takes longer than that: make it faster, or name a larger "
                 "max_observation_age_s if the robot may move by a picture that old")
    elif held_by == "robot":
        hint += "; have that function return sooner" if reads else " at once"
    elif held_by == "network" and up is None:
        hint += "; smaller pictures go up sooner" if auto else (
            '; connect(..., pictures="auto") or smaller pictures go up sooner')
    return _waits.told_of_line(Unavailable(
        said, retryable=True, hint=hint,
        details={"reason": "waited", "held_by": held_by, "observation_age_s": round(age_s, 2),
                 "max_observation_age_s": most_s, **split, "words": words}), up)


def _not_yet(met: str) -> str:
    return f"its worker cannot answer yet: {met}"


class _Age:
    """One act's: how old the observation it goes on is, against the most its robot allows, from when it was called."""

    def __init__(self, policy: Any, episode: str, most_s: float) -> None:
        self._policy, self._episode, self._most_s = policy, episode, most_s
        self._began, self._metrics, self._newest, self._asked_at = time.monotonic(), None, None, 0.0
        self._own_s = 0.0
        self._behind = 0.0, 0.0

    def _made(self) -> float | None:
        """When the observation it goes on was made: what act() read; else the one its transport numbered it by, or,
        till it did, the newest its robot had handed over as this try began. None: a robot that hands over none."""
        if self._policy._capture is not None:
            return self._policy._captured_at
        seen = getattr(self._metrics, "seen", None)
        return seen[1] if seen else self._newest

    def _error(self, age_s: float, held_by: str, **more: Any) -> Unavailable:
        return too_old(age_s, self._most_s, held_by, reads=self._policy._capture is not None,
                       auto=getattr(self._policy._t, "pictures", None) == "auto", **more)

    def trying(self, metrics: CallMetrics) -> None:
        """A try of it goes, `metrics` its own. Raised where its observation is too old by now: nothing is asked."""
        self._metrics, conn = metrics, self._policy._t

        self._newest = (time.monotonic() if conn.awaits_next(self._episode) else
                        conn.newest_at(self._episode) or self._policy._handed_at.get(self._episode))
        made = self._made()
        age_s = 0.0 if made is None else time.monotonic() - made

        waited_s = min(age_s, self._policy._robots_waits.since_made(self._episode))
        self._own_s, self._behind = age_s - waited_s, (0.0, 0.0)
        if age_s <= self._most_s:
            return
        refused = self._policy._t.newest_refused(self._episode)
        if refused is not None:
            raise _Overdue(self._error(age_s, "network", why=refused))
        if waited_s > age_s / 2:
            raise _Overdue(self._error(age_s, "worker", why=f"it waited {_s(waited_s)} for its policy first"))
        raise _Overdue(self._error(age_s, "robot", twice=made == self._policy._gave_up_on))

    def _waits_behind(self) -> bool:
        """Whether it waits for the call of the act before it to end, one given up on: its own request goes then."""
        waits = self._policy._act_future
        return waits is not None and not waits.running()

    def _behind_s(self, made: float) -> float:
        """For how long it waited so while its server had its observation, `made` then, already: the policy's time."""
        since, till = self._behind
        return max(0.0, till - max(since, made, self._began))

    def over(self) -> _Overdue | None:
        """For the wait on its answer (waits._Waits._watched), each turn of it: what to raise in its place once its
        observation is older than its robot allows, else None."""
        made, conn, now = self._made(), self._policy._t, time.monotonic()
        age_s = 0.0 if made is None else now - made
        if age_s <= self._most_s:
            if now - self._asked_at >= ASKS_S:
                self._asked_at = now
                there_s = conn.act_there_s(made) if self._waits_behind() else None
                if there_s:
                    self._behind = now - there_s, now
                conn.ask_there()
            return None
        self._metrics.let_go = True
        self._policy._gave_up_on = made
        stopped = conn.port_stopped()
        if stopped is not None:
            return _Overdue(self._policy._unreached(stopped, now - self._began))
        reads, seen = self._policy._capture is not None, self._metrics.seen
        refused = conn.newest_refused(self._episode) if seen is None and not reads else None
        if refused is not None:
            last = self._policy._handed_at.get(self._episode, made)
            return _Overdue(self._error(now - last, "network", why=refused))
        number = self._policy._captured_number if reads else seen[0] if seen else None
        full = None if number is None else conn.no_room_for(number)
        if full is not None:
            return _Overdue(self._error(age_s, "worker", why=_not_yet(full[1])))
        there_s, behind = conn.act_there_s(), self._waits_behind()
        waited_s = 0.0 if behind else self._behind_s(made)
        if there_s is None:
            return _Overdue(self._error(age_s, "worker", why="no connection to its worker is open now, and one is "
                                                             "opened again as soon as it answers"))
        if self._own_s > age_s / 2:
            return _Overdue(self._error(age_s, "robot", own_s=self._own_s))
        if (there_s or waited_s) and there_s + waited_s + ASKS_S >= min(age_s / 2, LONG_S):
            return _Overdue(self._error(age_s, "policy", there_s=there_s, behind=behind, waited_s=waited_s,
                                        took_s=self._policy._took_s))
        return _Overdue(self._error(age_s, "network", there_s=there_s, behind=behind, waited_s=waited_s,
                                    up=_marked.up(conn, self._began, self._most_s)))

    def after(self, perf: Any) -> None:
        """Its answer came, `perf` its worker's own times: raised where its observation is too old by now, in the moment
        between the last turn of its wait and its coming."""
        made = self._made()
        age_s = 0.0 if made is None else time.monotonic() - made
        if age_s > self._most_s:
            self._policy._gave_up_on = made
            took_s = _waits.policy_s(perf)
            held_by = "robot" if self._own_s > age_s / 2 else "answer" if took_s is None else (
                "policy" if took_s + self._behind_s(made) > age_s / 2 else "network")
            raise self._error(age_s, held_by, answered=True, own_s=self._own_s, took_s=took_s)

    def bounds(self, wait_for: _waits._StartWait) -> _waits._StartWait:
        """How long it may wait for its worker once its robot runs: `wait_for`, and no longer than its observation may
        be old."""
        made = self._made()
        left = math.inf if made is None else made + self._most_s - time.monotonic()
        if left >= wait_for.deadline - time.monotonic():
            return wait_for
        return _waits._StartWait(round(max(0.0, left), 1), "its max_observation_age_s")

    def waits(self, wait: Any, *args: Any) -> None:
        """`wait(*args)`, one of an act's waits for its worker outside its request: ended by what is left of its
        observation's age (bounds), that is said, once it is used up - its loop asks again then, never sooner."""
        try:
            wait(*args)
        except Unavailable as raised:
            made = self._made()
            if made is None or not (raised.warming or raised.queued):
                raise
            self._policy._pause(made + self._most_s - time.monotonic())
            why = _not_yet(getattr(raised.__cause__, "message", None) or raised.message)
            raise self._error(time.monotonic() - made, "worker", why=why) from None


class _Oldest:
    """connect(max_observation_age_s=) for `Policy` (the module's docstring)."""

    _oldest_s: float | None = None

    _took_s: float | None = None


    _gave_up_on: float | None = None

    def _no_older_than(self, seconds: float | None) -> None:
        """No act of this Policy answered from an observation older than `seconds` from now on; None: as ever."""
        self._oldest_s = seconds
        if self._t is not None:
            self._t.oldest_s = seconds

    def _in_vain(self, metrics: CallMetrics, asked: float, episode: str) -> _Overdue | None:
        """For the wait on the answer to an act asked for at `asked`, each turn of it (waits._Waits._watched): what to
        raise in its place once none is of use to its robot any more (DirectConnection.in_vain): as such an answer is
        refused, in its words. Its request goes on, and what its line took is learnt from it as from any. None else.
        WHY of a robot that observes as its acts wait alone: one that observes between them makes no more till this one
        is over, and all that waits goes up meanwhile. Told sooner it would make more on top of that, and none of its
        acts be answered."""
        if not self._observed_beside or not self._t.in_vain(metrics, asked):
            return None
        now, seen = time.monotonic(), metrics.seen
        age_s = now - (seen[1] if seen else asked)
        error = self._t.refuse_after_wait(episode, now - asked, age_s, held_by="answer", up=_marked.up(self._t, asked))
        metrics.let_go = metrics.in_vain = True
        return _Overdue(self._t.behind_what(error))

    def _age_of_act(self, episode: str) -> _Age | None:
        """The act of `episode` that begins now held to that; None where its robot names none."""
        return None if self._oldest_s is None else _Age(self, episode, self._oldest_s)
