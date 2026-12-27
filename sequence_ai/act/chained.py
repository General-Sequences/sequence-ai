"""
connect(observe=): act() reads the robot itself - the function the robot's code gave connect(), called on the thread that
calls act(), as each act goes - and asks with what it read, once more after a wait, and never hands back an answer to a
picture more than FRESH_S old. A mixin `Policy` inherits (sequence_ai/act/policy.py).

    policy_user = sequence_ai.connect(url_user, observe=read_sensors_user)
    actions_user = policy_user.act()        # read_sensors_user() called here, on this thread, and then asked

In one sentence: act() → its worker able to answer (a first act waits out its start before anything is read) →
observe=() called on act()'s own thread, stamped before the call → what it returned handed over as observe() hands one,
the act pinned to it by its number → after a wait - a worker starting, a line, a connection made again - read once more,
never a second time → the answer, by the robot's own clock as it comes back more than FRESH_S after its picture was read,
not handed back (Unavailable, details.reason "waited").

WHY: the robot's code says what its observation is and what to do with an answer; when to read it, whether to wait for
a worker and whether a picture is still fresh are the SDK's, with the robot never moved by an old one.



WHY on act()'s thread alone: camera and motor-bus libraries are seldom safe to call from two threads at once, and a loop
that asks ahead calls act() on a thread of its own while its main thread drives the arm - so the SDK's own threads never
call it.

WHY what it raises is raised as it is: a loop that catches Unavailable and acts again would try a broken camera
forever.

WHY once: every automatic behaviour has a ceiling, and past it the robot is not moved on an old picture and is told why.


"""
from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import wait as _wait_futures
from typing import Any, Callable

from .._core import marked_observe as _marked
from .._core import msgpack_io as _msgpack
from .._core import own_server as _own
from .._core.warn import warn
from ..errors import InvalidRequest, Unavailable
from . import waits as _waits


RECAPTURES = 1


_PICTURE_SIDE = 32

_PICTURE_SIZE = _PICTURE_SIDE ** 2




_NOTHING_BETWEEN_S = 0.001
_A_STEP_S = 0.005
_TWICE_IN_A_ROW = 3
_ACTS_LOOKED_AT = 30


def _pictures(value: Any) -> list:
    """The camera pictures in an observation: each numpy uint8 array of 2 or 3 dimensions whose sides are _PICTURE_SIDE
    or more, and each marked item's value (sequence_ai.Video, Depth, Tactile), in dicts, lists and tuples at any depth."""
    from ..markers import _Marked

    if isinstance(value, _Marked):
        return [value.value]
    if isinstance(value, dict):
        return [p for v in value.values() for p in _pictures(v)]
    if isinstance(value, (list, tuple)):
        return [p for v in value for p in _pictures(v)]
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    if (shape is not None and str(dtype) == "uint8" and len(shape) in (2, 3)
            and min(shape[:2]) >= _PICTURE_SIDE):
        return [value]
    return []


def _bytes_of(picture: Any) -> bytes | None:
    """A picture's bytes - a tensor's (torch's), which has no tobytes(), as numpy reads it; None for a marked list or
    dict, which has none, and for one that cannot be read: observe() says what is wrong with it."""
    try:
        if isinstance(picture, (str, bytes, bytearray)):
            return picture.encode() if isinstance(picture, str) else bytes(picture)
        if not hasattr(picture, "tobytes"):
            if not hasattr(picture, "__array__"):
                return None
            import numpy as np

            picture = np.asarray(picture)
        return picture.tobytes()
    except Exception:
        return None


def _digest(pictures: list) -> bytes | None:
    """One digest of the bytes of `pictures`, in order; None where none has any."""
    each = [raw for raw in map(_bytes_of, pictures) if raw is not None]
    if not each:
        return None
    h = hashlib.blake2b(digest_size=16)
    for raw in each:
        h.update(raw)
    return h.digest()


def _beside(value: Any, pictures: list) -> Any:
    """`value` without its pictures, each one's bytes put in `pictures`. A function of its own: one inside _apart would
    hold itself, and every picture, till the garbage collector came by, and a robot may run with it off."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {k: _beside(v, pictures) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_beside(v, pictures) for v in value]
    size = len(value) if isinstance(value, (str, bytes, bytearray, memoryview)) else getattr(value, "size", 0)
    found = [value] if size >= _PICTURE_SIZE else _pictures(value)
    pictures.extend(map(_bytes_of, found))
    return None if found else value


def _apart(sent: Any) -> tuple[bytes, list] | None:
    """An observation as it was sent, to tell from another: all it holds beside its pictures, packed as it was sent, and
    each picture's bytes. None where one has no bytes, and where it cannot be read: it was sent already, so that is no
    error of the robot's loop."""
    pictures: list = []
    try:
        rest = _msgpack.pack(_beside(_marked.as_arrays(sent), pictures))
    except Exception:
        return None
    return None if None in pictures else (rest, pictures)


def answer_too_old(age_s: float, recaptured: bool, perf: Any = None) -> Unavailable:
    """What act() raises where the answer came back more than FRESH_S after the picture it was asked with was read: not
    handed back, so the robot is not moved by a scene that is gone - and nothing tried again. Unavailable, details.reason
    "waited", as every wait that left a picture too old is said, so a loop that holds its arm at it goes on as ever.
    

    Where its worker says its policy's call (`perf`'s inference_ms), that is said apart: how long the call took, and the
    rest as the rest - never the network's, as the call's own time holds more than the model (its worker's hand-off, a
    language model a robot-use agent waits for).
    

"""
    again = " (read again once already, after a wait)" if recaptured else ""
    policy_s = _waits.policy_s(perf)
    split = ("" if policy_s is None else
             f" - the policy's call took {policy_s:.1f} s of them, the other {max(0.0, age_s - policy_s):.1f} s")
    return Unavailable(
        f"this act's answer came back {age_s:.1f} s after the picture it was asked with was read{again}{split}, "
        f"more than the {_waits.FRESH_S:.0f} s a picture may be: it is not handed back, so the robot is not moved by "
        "a scene that is gone - and it was not asked again",
        retryable=True,
        details={"reason": "waited", "held_by": "answer", "observation_age_s": round(age_s, 1),
                 **({} if policy_s is None else {"policy_call_s": round(policy_s, 1),
                                                  "other_s": round(max(0.0, age_s - policy_s), 1)}),
                 "words": "its answer came back after the picture it was asked with had grown too old to move by"},
        hint="hold the arm still and act() again: it reads the robot anew")


def previous_not_done(waited_s: float, server: str | None = None, up: tuple | None = None,
                      most_s: float | None = None) -> Unavailable:
    """What act() raises where, under connect(observe=), the call before it - one given up on, its seat and the act's
    one thread still held - has had no answer FRESH_S after the act began: the robot is not read and nothing is asked,
    so no picture ages waiting behind it and nothing another thread hands over meanwhile is what an act is answered
    from. Unavailable, details.reason "waited", as every wait that left an act no time is said, held_by "previous_call".


    What this machine knows of that call is only that no answer came back: its server may still be computing it, or the
    network may have let neither it nor its answer through - said as both, with what to check (`server`: the address of
    a server of the robot's own, which the check names - one on this machine, with no network on the way to it, may have
    stopped answering instead; None for the platform's worker, whose address a robot is never shown). WHY: "still
    running on its server" was said where a network dropped every packet and the server had nothing to run.


 """
    here = server is not None and _own.here(server)
    check = (f"check that sequence serve still runs at {server}: curl {server}/ping answers while it does" if here else
             f"check that sequence serve still runs at {server} and that this machine's network lets it through: from "
             f"this machine, curl {server}/ping answers once both hold" if server else
             "a robot reaches its worker on one WebSocket (wss): check that this machine's network lets it through")
    other = ("it may have stopped answering" if here else
             "this machine's network may not have let it or its answer through")
    why = "," if up is not None else f" - its server may still be computing it, or {other} -"
    return _waits.told_of_line(Unavailable(
        f"this act waited {waited_s:.1f} s for the call before it, given up on with no answer back{why} past the "
        + (f"{_waits.FRESH_S:.0f} s an act waits in all" if most_s is None else
           f"{most_s:g} s max_observation_age_s gives an act to wait")
        + ": the robot was not read and nothing was asked",
        retryable=True,
        details={"reason": "waited", "held_by": "previous_call", "waited_s": round(waited_s, 1),
                 **({} if most_s is None else {"max_observation_age_s": most_s}),
                 "words": "the call before it had no answer back as the act's time ran out"},
        hint="hold the arm still and act() again: it waits for that call again, then reads the robot; where this "
             f"repeats, {check}"), up)


def no_answer_in_time(age_s: float, recaptured: bool, waited_s: float = 0.0, act_s: float | None = None,
                      up: tuple | None = None) -> Unavailable:
    """What act() raises where its answer has not come back as the picture it was asked with turns FRESH_S old: it waits
    no longer, so the robot's loop has its control back now - not once an answer too old to move by comes, up to the
    act's own bound - and that answer, should it come, is handed to no act: it comes on its own request, which no act
    reads again. Unavailable, details.reason "waited", held_by "answer", as an answer that came back too old is said.
    



    An act that waited `waited_s` for the call before it to end (_Chained._after_the_call_before) has the one deadline
    for both waits - FRESH_S from when it began, `act_s` ago - and is said so: its picture younger than that.
    """
    again = " (read again once already, after a wait)" if recaptured else ""
    if waited_s > 0 and act_s is not None:
        return _waits.told_of_line(Unavailable(
            f"this act waited {waited_s:.1f} s for the call before it to end, read the robot {age_s:.1f} s ago, and its "
            f"answer has not come back {act_s:.1f} s after the act began, past the {_waits.FRESH_S:.0f} s an act waits in "
            "all: it is waited for no longer, so your loop has its control back, and should it come it is not handed back",
            retryable=True,
            details={"reason": "waited", "held_by": "answer", "observation_age_s": round(age_s, 1),
                     "waited_for_previous_s": round(waited_s, 1),
                     "words": "its answer had not come back as the act's time - the call before it waited for first - "
                              "ran out"},
            hint="hold the arm still and act() again: it reads the robot anew"), up)
    return _waits.told_of_line(Unavailable(
        f"the picture this act was asked with was read {age_s:.1f} s ago{again} and its answer has not come back, past "
        f"the {_waits.FRESH_S:.0f} s a picture may be: it is waited for no longer, and should it come it is not handed "
        "back, so the robot is not moved by a scene that is gone",
        retryable=True,
        details={"reason": "waited", "held_by": "answer", "observation_age_s": round(age_s, 1),
                 "words": "its answer had not come back as the picture it was asked with grew too old to move by"},
        hint="hold the arm still and act() again: it reads the robot anew"), up)


class _Overdue(Exception):
    """An act's answer not back as the picture it was asked with turns FRESH_S old (_Chained._overdue): `error`, what
    act() raises in its place. Not an Unavailable, so nothing that answers a wait with a read again (Policy._predict_raw)
    takes it for one."""

    def __init__(self, error: Unavailable) -> None:
        super().__init__(str(error))
        self.error: Unavailable | None = error

    def taken(self) -> Unavailable:
        """`error`, held here no more: raised as this one is handled it holds this one, and each would keep the other,
        with the act's frames, till the garbage collector came by."""
        error, self.error = self.error, None
        return error


class _Chained:
    """connect(observe=) for `Policy` (the module's docstring). Every attribute it reads is set by _chain_init, which
    Policy.__init__ calls."""

    def _chain_init(self) -> None:

        self._capture: Callable[[], Any] | None = None


        self._captured_at: float | None = None
        self._captured_number: int | None = None

        self._capture_digest: bytes | None = None

        self._chain_local = threading.local()





        self._returned_at: float | None = None
        self._read_s = 0.0
        self._loops_own: tuple[str, tuple | None, float] | None = None
        self._right_before: tuple | None = None
        self._read_beside: bytes | None = None
        self._twice = 0
        self._acts_looked_at = 0
        self._chain_said: set = set()


        self._act_began: float | None = None
        self._waited_before = 0.0

    @property
    def captures(self) -> bool:
        """Whether act() reads the robot itself through the function passed to connect(observe=)."""
        return self._capture is not None

    def _chain(self, observe: Callable[[], Any] | None) -> None:
        """connect(observe=): the function act() reads the robot with from now on. Anything but a function is refused,
        never dropped."""
        if observe is not None and not callable(observe):
            raise InvalidRequest(f"observe= is the function act() reads the robot with - one that returns the "
                                 f"observation, as observe() takes it - not {type(observe).__name__}")
        self._capture = observe

    def _looks(self) -> bool:
        """Whether a step sent twice is still looked for (_said_twice)."""
        return (self._capture is not None and self._acts_looked_at < _ACTS_LOOKED_AT
                and "twice" not in self._chain_said)

    def _observe_begins(self) -> None:
        """observe(), as it begins: how long the loop took since its last call returned, kept on its thread."""
        if self._looks():
            returned_at, self._returned_at = self._returned_at, None
            self._chain_local.took = 0.0 if returned_at is None else time.perf_counter() - returned_at

    def _handed_over(self, episode: str, sent: Any) -> None:
        """observe(), as it returns, with what it sent: what act() read through it is looked at (_said_twice), one of the
        loop's own kept for the act that may begin right after it - its bytes, taken here: a robot that fills one buffer
        again for each frame has another in it by then. Not of a loop that took no step's time before it, beside its
        read of the robot - as long as act()'s, or up to twice that: it has none to spare, and is not told."""
        if not self._looks():
            return
        if getattr(self._chain_local, "reading", False):
            self._said_twice(sent)
            return
        waited = getattr(self._chain_local, "took", 0.0) > _A_STEP_S + 2 * self._read_s
        apart = _apart(sent) if waited else None
        self._returned_at = returned_at = time.perf_counter()
        self._loops_own = (episode, apart, returned_at)

    def _act_begins(self, episode: str) -> None:
        """As an act that reads the robot begins: whether the loop's own observe() returned right before it, for this
        episode, with no time for a step between."""
        own, self._loops_own, self._returned_at = self._loops_own, None, None
        near = own is not None and own[0] == episode and time.perf_counter() - own[2] < _NOTHING_BETWEEN_S
        self._right_before = own[1] if near else None

    def _act_returns(self) -> None:
        """An act answered, as it returns: the loop's own time counts from here (_observe_begins)."""
        self._returned_at = time.perf_counter()

    def _said_twice(self, sent: Any) -> None:
        """An act that sent the very observation the loop had sent right before it, each of _TWICE_IN_A_ROW acts in a row
        with other joint positions, or other numbers beside its pictures, than the act before: the step sent by the
        loop, and again by act() - said once a Policy.
        WHY nothing less is said: a loop that observes the steps between acts, for a policy that reads every one, looks
        the same by its calls alone - an act every 2 steps, or an episode that ends one step after its last act -, and
        by its pictures too with a camera slower than its steps; and one told to leave its observe() out has a policy
        whose memory misses steps, which raises nothing. Two reads of one step that differ, as of a camera that makes a
        new picture for each, are not told from two steps. Nor are two steps with no wait between them from one, where
        the robot has nothing new to read by the second - a loop behind its time after each act, what it reads kept by
        a driver of the robot's: so nothing is said unless the loop took a step's time before its own observe()
        (_handed_over)."""
        self._acts_looked_at += 1
        own, self._right_before = self._right_before, None
        read = _apart(sent) if own is not None else None
        if read is None:
            self._read_beside, self._twice = None, 0
            return
        before, self._read_beside = self._read_beside, read[0]
        self._twice = self._twice + 1 if own == read and before not in (None, read[0]) else 0
        if self._twice == _TWICE_IN_A_ROW:
            self._chain_said.add("twice")
            warn("connect(observe=) has act() read the robot itself, and this loop's own observe() right before act() "
                 "hands over the same observation: the policy is sent that step twice. Leave out only the observe() "
                 "right before act(): every observe() at the steps between two acts stays, as act() does not read those")

    def _same_pictures(self, observation: Any) -> None:
        """A read whose pictures are the bytes of the read before, all of them - a camera stuck, or handing a frame it
        kept - said once a Policy.
        """
        digest = _digest(_pictures(observation))
        same = digest is not None and digest == self._capture_digest
        self._capture_digest = digest
        if same and "same" not in self._chain_said:
            self._chain_said.add("same")
            warn("connect(observe=)'s function handed act() the same picture twice in a row, byte for byte: a camera "
                 "that is stuck, or one that hands back a frame it kept, has the policy answer a scene that is gone - "
                 "have it return a frame made as it is called")

    def _read_robot(self, episode: str) -> int:
        """observe=() called on this thread - act()'s, never another - and what it returned handed over as observe()
        hands one: its number in the episode, which the act is pinned to. Stamped before the call, so the time the read
        takes counts in its picture's age. What the function raises is raised as it is."""
        began, reads = time.monotonic(), time.perf_counter()
        observation = _marked.as_arrays(self._capture())
        self._read_s = time.perf_counter() - reads
        self._same_pictures(observation)
        self._chain_local.reading = True
        try:
            number = self.observe(observation, episode_id=episode)
        finally:
            self._chain_local.reading = False
        self._captured_at, self._captured_number = began, number
        return number

    def _read_before_act(self, episode: str, wait_for: _waits._StartWait) -> float:
        """An act that reads the robot, before it asks: its worker able to answer first - a first act's connect waited
        out, and a server of the robot's own asked until it serves (_until_up), so a start does not age the picture -
        then the robot read on this thread (_read_robot). Returns when it was read, what the act's answer counts its
        valid steps from.
 """
        self._act_begins(episode)
        if getattr(self._t, "contract", None) is None:

            self._until_up(wait_for)

        self._act_began, self._waited_before = time.monotonic(), 0.0
        self._after_the_call_before()
        self._read_robot(episode)
        return self._captured_at

    def _after_the_call_before(self) -> None:
        """The call before this act, where it still runs - one given up on, holding its server's seat and the act's one
        thread, which this act's request would wait behind - waited for to end before the robot is read: within the
        act's one deadline, FRESH_S from when it began (_overdue counts its answer's wait in the same), past which the
        robot is not read and nothing is asked (previous_not_done); a stop (interrupt()) ends it as any wait of an act.
        Before, the act read the robot first and its request waited behind that call: its picture aged in the line, and
        an observation another thread handed over meanwhile reached the server before it and was what it was answered
        from (read x=1, answered x=99).
        

"""
        before = getattr(self, "_act_future", None)
        if before is None or before.done():
            return
        while not before.done():
            if self._interrupt.is_set():
                raise self._stopped()
            self._look_at_line(self._act_began)
            waited, most_s = time.monotonic() - self._act_began, self._oldest_s
            if most_s is not None and most_s >= _waits.FRESH_S:
                most_s = None
            if waited > (most_s or _waits.FRESH_S):
                gateway = getattr(self._t, "_gateway", None)
                raise previous_not_done(waited, gateway.base_url if getattr(gateway, "own", False) else None,
                                        _marked.up(self._t, self._act_began, most_s), most_s)
            _wait_futures([before], timeout=0.02)
        self._waited_before = time.monotonic() - self._act_began

    @staticmethod
    def _read_once(exc: Unavailable) -> Unavailable:
        """A wait that left the picture an act would go on too old, met by an act that read the robot again once
        already: raised in the same words - Unavailable, details.reason "waited" - with what was done, and a hint for
        this robot, which reads itself: act() again reads it anew. Never read a second time (RECAPTURES)."""
        return Unavailable(f"{exc.message}; act() read the robot again once after a wait already, and an act reads it "
                           "at most once more", status=exc.status, retryable=True, request_id=exc.request_id,
                           warming=exc.warming, details={**(exc.details or {}), "read_again": RECAPTURES},
                           hint="hold the arm still and act() again: it reads the robot anew")

    def _overdue(self, recaptured: bool) -> _Overdue | None:
        """For the wait on an act's answer (waits._Waits._watched), asked each turn of it: where the act is past its one
        deadline with no answer back - FRESH_S from when it began, its wait for the call before it counted in,
        or, read again after a wait, from that read - what to raise in its place (no_answer_in_time, or, where this
        machine's network does not let the robot reach its worker's port, that: DirectConnection.port_stopped; or that
        its server has no room for what it read: no_room_for); else None, and the wait goes on."""
        if self._captured_at is None:
            return None
        now = time.monotonic()
        began = self._captured_at if recaptured or self._act_began is None else min(self._act_began, self._captured_at)
        if now - began <= _waits.FRESH_S:
            return None

        stopped = getattr(self._t, "port_stopped", None)
        unreached = stopped() if stopped is not None else None
        if unreached is not None:
            return _Overdue(self._unreached(unreached, now - began))
        full = self._no_room()
        if full is not None:
            return _Overdue(_waits.waited(full[0], now - self._captured_at, self._captured_number, held_by="worker",
                                          said=full[1]))
        waited = 0.0 if recaptured else self._waited_before
        return _Overdue(no_answer_in_time(now - self._captured_at, recaptured, waited, now - began,
                                          _marked.up(self._t, began)))

    def _no_room(self) -> tuple[float, str] | None:
        """For how long its server has had no room for what act() last read of the robot, and what it said; None where
        it has (DirectConnection.no_room_for)."""
        no_room_for = getattr(self._t, "no_room_for", None)
        return no_room_for(self._captured_number) if no_room_for is not None else None

    def _old_answer(self, recaptured: bool, perf: Any = None) -> None:
        """An answer that came back more than FRESH_S after its picture was read - in the moment between the last turn
        of its wait and its coming: raised (answer_too_old, with its worker's `perf`), never handed back."""
        if self._captured_at is None:
            return
        age = time.monotonic() - self._captured_at
        if age > _waits.FRESH_S:
            raise answer_too_old(age, recaptured, perf)
