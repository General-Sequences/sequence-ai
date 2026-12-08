"""
A DirectConnection's observations between acts, mixed into it (_ObservationStream): what a robot hands over as it makes
it (observe) - posted on the robot's stream to its worker, every one, in order - and the act that follows them,
numbered by how many went before it. The connection they ride, its worker and its lock are DirectConnection's
(direct.py). A policy that declared what it read (observations=seq.Observations, a window kept here by step) is no
more: one that reads more than the newest keeps them in an @seq.observe method.

"""
from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Optional

from ..errors import Conflict, InvalidRequest, Unavailable
from . import act_size as _act_size
from . import blocks as _blocks
from . import compress as _compress
from . import hosted_frame as _hosted_frame
from . import marked_observe as _marked
from . import observe_stream as _observe
from .warn import warn
from .worker_transport import _WorkerTransport



_SETTLE_S = 1.0








_ROOM_ACT_S = 5.0


_LOOK_S, _NO_ANSWER_S = 0.02, 0.25


PROMPT_KEYS = ("instruction", "task", "prompt", "language_instruction")


def _reserved(inputs: Any) -> Optional[str]:
    """Why an observation with a top-level key that starts with "seq." is refused, in words, None for one with none:
    those are the platform's own ("seq.observations", "seq.actions", "seq.plans" in an episode's state), which the worker
    refuses too."""
    for key in inputs if isinstance(inputs, dict) else ():
        if isinstance(key, str) and key.startswith("seq."):
            return (f'"{key}" is the platform\'s: keys that start with "seq." cannot be observed, so name it something '
                    "else")
    return None


class _KeptBack:
    """An observation that waits for the robot's line (_keep_back): its number, it as it was made (marked_observe.Shown),
    the numbers before it left out for it, and whether its episode went on without it meanwhile (`dropped`)."""

    __slots__ = ("number", "shown", "left_out", "dropped")

    def __init__(self, number: int, shown: Any, left_out: list) -> None:
        self.number, self.shown, self.left_out, self.dropped = number, shown, left_out, False


class _ObservationStream:
    """DirectConnection's observe(), its episodes' windows and the act that reads them (the module's docstring)."""

    def check(self, inputs: Any, episode_id: str) -> None:
        """Refuse an observation that would not reach its policy, before anything is waited for, encoded or sent: one
        with a key of the platform's own (_reserved) and, on the platform, one its worker cannot hand on
        (hosted_frame.refusal). Which a connection is, its control plane says: a server of your own's is its OwnGateway
        (`own`), whose server takes what the platform's workers do not - on a GPU rented from the platform too; its
        address or name says nothing.
"""
        self._assert_open()
        why = said = _reserved(inputs)
        if why is None and not getattr(self._gateway, "own", False):
            why = _hosted_frame.refusal(inputs)
            said = f"observe(): this observation cannot be sent - {why}"
        if why is not None:
            self._refuse(episode_id, f"it cannot be sent: {why}", self._numbers.get(episode_id, 0), here=True)
            raise InvalidRequest(said)

    def observe(self, inputs: Any, episode_id: str) -> int:
        """One observation of the caller's episode `episode_id`, handed over as the robot makes it: its number in the
        episode, at once. Packed here, on the robot's own thread (what msgpack cannot carry is refused to this call), then
        posted on the robot's stream to its worker (observe_stream). The next act of the episode is the next number.
        Mid-episode, its worker gone and the one in its place starting (or the robot in line for one), the observation is
        kept for the episode's next act, which waits for that worker as an act does and sends it: never waited for here.
        One that fails any other way is not sent: its error is raised, and the episode's acts raise until its next one
        is sent (_refuse)."""
        self._assert_open()
        retry = True
        try:
            reachable = self._reachable()
            retry = False
            return self._hand_over(inputs, episode_id, reachable)
        except Exception as exc:
            why = str(exc).replace("observe(): ", "", 1).replace("this observation cannot be sent - ", "", 1)
            self._refuse(episode_id, why if retry else f"it cannot be sent: {why}", self._numbers.get(episode_id, 0),
                         here=True, retry=retry)
            raise

    def _reachable(self) -> bool:
        """Connected, connecting where nothing is - or False, mid-episode, with the worker it goes to still starting (or
        the robot in line for one)."""
        try:
            self._ensure_connected()
            return True
        except Unavailable as exc:
            if self.contract is None or not (exc.warming or exc.queued):
                raise


            return False

    def _hand_over(self, inputs: Any, episode_id: str, reachable: bool) -> int:
        """observe()'s own: the observation sent (_send) - but for one with video, made while the robot's line is behind,
        for a policy that reads each act's newest observation alone: kept back (_keep_back)."""
        line = _marked.line_of(self, inputs) if reachable else None
        if line is None:
            return self._send(inputs, episode_id, reachable)
        with self._lock:
            worker = self._worker
        newest = bool(getattr(worker, "latest_only", False))
        line.opened(getattr(worker, "_stream", None), getattr(getattr(worker, "outside", None), "ping_ms", None))
        waits, since = self._unwritten(worker)
        line.seen(waits, not newest)
        behind = line.behind(since)
        said = _marked.line_words(self, not newest)
        if said is not None:
            warn(said)
        if not newest:
            return self._send(inputs, episode_id, True)

        sending = self._sending_of(episode_id)
        if behind or not sending.acquire(blocking=False):
            return self._keep_back(inputs, episode_id, worker, line)
        try:
            return self._send(inputs, episode_id, True)
        finally:
            sending.release()

    def _sending_of(self, episode_id: str) -> threading.Lock:
        with self._lock:
            return self._sending.setdefault(episode_id, threading.Lock())

    @staticmethod
    def _fits(size: int) -> None:
        """ValueError for an observation of `size` bytes, more than a server takes of one."""
        if size > _observe.LARGEST_BYTES:
            raise ValueError(f"it is {_act_size.size_words(size)}, and a server takes at most "
                             f"{_act_size.size_words(_observe.LARGEST_BYTES)} of one")

    def _unwritten(self, worker: Any) -> "tuple[int, Optional[float]]":
        """The bytes of the observations not queued on the robot's stream yet, and when the oldest of all it has to write
        was handed over - None where nothing waits."""
        since = worker.unwritten_since() if hasattr(worker, "unwritten_since") else None
        with self._lock:
            stream = self._stream if self._stream_to is worker else None
        waits, at = stream.waiting() if stream is not None else (0, None)
        return waits, min((t for t in (since, at) if t is not None), default=None)

    def _keep_back(self, inputs: Any, episode_id: str, worker: Any, line: Any) -> int:
        """An observation the robot's line has no room for yet: its number, at once. It goes once the line is clear
        (_send_when_clear), or an act of its episode needs it (_kept_first) - and never where a newer one is made first,
        which its policy reads in its place: its number then goes as left out. None of its video is encoded before
        that, so what follows it needs no keyframe (video_line)."""
        try:
            shown = _marked.kept_back(self, inputs)
            self._fits(shown.size)
        except ValueError as exc:
            raise InvalidRequest(f"observe(): this observation cannot be sent - {exc}") from None
        with self._lock:
            self._unsent.pop(episode_id, None)
            n = self._numbers.get(episode_id, 0)
            self._numbers[episode_id] = n + 1
            self._kept_back[episode_id] = _KeptBack(n, shown, self._left_out_for(episode_id, line))
            self._last_seen[episode_id] = shown
            starts, self._keeps_back = not self._keeps_back, True
        said = line.asks_now()
        if said is not None:
            worker.ask_taken(said)
        if starts:
            threading.Thread(target=_send_when_clear, args=(weakref.ref(self),), daemon=True,
                             name="seq-video").start()
        return n

    def _left_out_for(self, episode_id: str, line: Any) -> list:
        """The numbers of `episode_id` left out for the observation made now: the one kept back, and those left out for
        it (under self._lock)."""
        before = self._kept_back.pop(episode_id, None)
        if before is None:
            return []
        line.left_out()
        return [*before.left_out, before.number]

    def _drop_kept_back(self, episode_id: str) -> None:
        """The episode ended, or goes on anew from the observation it last saw (_replayed): nothing of it kept back is
        sent, nor what is on its way to be (under self._lock)."""
        for kept in (self._kept_back.pop(episode_id, None), self._going.get(episode_id)):
            if kept is not None:
                kept.dropped = True
        sending = self._sending.get(episode_id)
        if sending is not None and not sending.locked():
            del self._sending[episode_id]

    def _send_kept(self, episode_id: str) -> None:
        """The observation of `episode_id` kept back, sent now - where there is one, and a worker to send it to. What
        its encoder or msgpack then refuses, its episode's acts say, as of one not sent (_refuse)."""
        with self._sending_of(episode_id):
            with self._lock:
                kept = self._kept_back.pop(episode_id, None) if self._worker is not None else None
                if kept is None:
                    return
                self._going[episode_id] = kept
            try:
                self._send(kept.shown.inputs(), episode_id, True, kept)
            except Exception as exc:
                self._refuse(episode_id, f"it cannot be sent: {exc}", kept.number, here=True)
                with self._lock:
                    if self._stream is not None and not kept.dropped:
                        self._stream.leave_out(_marked._worker_side(self, episode_id), [*kept.left_out, kept.number])
            finally:
                with self._lock:
                    self._going.pop(episode_id, None)

    def _kept_first(self, worker_episode: Optional[str]) -> None:
        """An act of `worker_episode` (its id as sent) goes: the observation of it kept back goes first, whatever else
        is on its way."""
        with self._lock:
            waiting = [e for e in self._kept_back if _marked._worker_side(self, e) == worker_episode]
        for episode_id in waiting:
            self._send_kept(episode_id)

    def _send(self, inputs: Any, episode_id: str, reachable: bool, kept: Optional[_KeptBack] = None) -> int:
        """The observation packed, numbered - one kept back has its number - and handed to the stream to its worker: or,
        none `reachable`, kept for the episode's next act."""



        squeeze = _compress.of(self)
        cut = _blocks.Cut(squeeze) if reachable else None
        try:

            packed, marks = _marked.packed(self, inputs, episode_id, cut)
            self._fits(len(packed) + (sum(len(c) for c in cut.last[1].values()) if cut is not None and cut.last else 0))
        except Exception as exc:

            _marked.unsent(self, episode_id)
            if isinstance(exc, ValueError):
                raise InvalidRequest(f"observe(): this observation cannot be sent - {exc}") from None
            raise
        line = marks.line if marks is not None else None
        with self._lock:
            if kept is None:
                self._unsent.pop(episode_id, None)
                n = self._numbers.get(episode_id, 0)
                self._numbers[episode_id] = n + 1
                left_out = self._left_out_for(episode_id, line) if line is not None else []
            elif kept.dropped or self._worker is None:


                _marked.unsent(self, episode_id)
                if not kept.dropped:
                    newer = self._kept_back.setdefault(episode_id, kept)
                    if newer is not kept:
                        newer.left_out[:0] = [*kept.left_out, kept.number]
                return kept.number
            else:
                n, left_out = kept.number, kept.left_out
            if marks is not None:
                packed = marks.settle(self, episode_id, n, packed)
            if kept is None:

                self._last_seen[episode_id] = _marked.Shown(packed, cut.last[1] if cut is not None and cut.last else {},
                                                            marks.pictures if marks is not None else {})
            worker = self._worker if reachable else None
            wid = self._worker_episode if episode_id == self._caller_episode and self._worker_episode else episode_id
            stream = self._stream_for(worker) if worker is not None else None
            held = self._held.pop(episode_id, []) if worker is not None else []


            goes_whole = (worker is not None and cut is not None and cut.last is not None
                          and not getattr(worker, "says_room", False)
                          and not self._tables.setdefault(episode_id, _blocks.Table()).takes(cut.last[1]))
            if worker is None:
                held_frame = _observe.frame(n, packed)
                if cut is not None and cut.last is not None:
                    held_frame = _blocks.inline(held_frame, cut.last[1])
                self._held.setdefault(episode_id, []).extend([*((s, None) for s in left_out), (n, held_frame)])
        size = len(packed)
        if goes_whole:
            size += sum(len(c) for c in cut.last[1].values())
            packed, cut.last = _blocks.whole(packed, cut.last[1], squeeze), None
        cut_out = cut.last[1] if cut is not None and cut.last is not None else {}
        if line is not None:

            line.made(marks.video, key=not marks.pictures, stills=marks.stills,
                      rest=max(0, len(packed) + sum(len(c) for c in cut_out.values()) - marks.video - marks.stills))
        if worker is not None:
            worker.keep_warm()



            worker.say_restart(len(packed) + sum(len(c) for c in cut_out.values()))
        if stream is not None:
            _put(stream, wid, held)
            stream.put(wid, n, _observe.frame(n, packed), blocks=cut.last if cut is not None else None, size=size,
                       left_out=left_out)
        return n

    def _open_episodes(self) -> list:
        """Under the lock: the worker-side ids of the episodes open here - the one acted in, and those observed and not
        ended -, what close() ends with the connection, and a program that ends without it (end_open); none once it is
        closed. An episode that reached its worker in observations alone - observed, never acted on - held its worker's
        copy from the next robot for up to its 300 s.
"""
        if self._closed:
            return []
        observed = [self._worker_episode if e == self._caller_episode and self._worker_episode else e
                    for e in self._numbers]
        return list(dict.fromkeys(e for e in [self._worker_episode if self._episode_open else None, *observed] if e))

    def _stream_for(self, worker: "_WorkerTransport") -> "_observe.ObserveStream":
        """The stream posting to `worker` - made the first time it is asked for, and anew for another worker, posting
        again what the one before kept since each episode's last served act. Called under self._lock."""
        if self._stream is None or self._stream_to is not worker:
            carried, carried_blocks, carried_sizes = {}, {}, {}
            if self._stream is not None:
                self._note_refusals()
                carried, carried_blocks = self._stream.carry(), self._stream.carry_blocks()
                carried_sizes = self._stream.carry_sizes()
                self._stream.close()
            self._tables.clear()
            squeeze = _compress.of(self)
            self._stream, self._stream_to = _observe.ObserveStream(
                worker.post_observe, carried, on_left_out=_marked.left_out_of(self), on_put=self._observation_sizes,
                keep=self._keep, on_posted=squeeze.uplink.note, content=squeeze.content,

                carried_blocks=carried_blocks, carried_sizes=carried_sizes,



                submit=_marked.counted(self, worker) if hasattr(worker, "submit_observe") else None,
                room=getattr(worker, "room", None),
                ask=getattr(worker, "ask_taken", None), ask_room=getattr(worker, "ask_room", None),
                whole=lambda packed, contents: _blocks.whole(packed, contents, squeeze),
                makes_room=lambda: getattr(worker, "says_room", False),
                streaming=(lambda: worker.streaming) if hasattr(worker, "streaming") else None,
                latest=(lambda: worker.latest_only) if hasattr(worker, "latest_only") else None,
                video=_marked.video_of(self)), worker
            if hasattr(worker, "frames_first"):
                worker.frames_first = _frames_first(weakref.ref(self), self._stream.picked)
        return self._stream

    def _own_act(self, episode_id: str) -> tuple:
        """For an act of an episode (L0): (the next number, which it takes none of, and the frames held for it): the
        observations before it are the episode's every one so far - and, the episode gone on anew since the robot's latest
        observation (its connect here reached another worker: _rotate_episode), that observation first, sent again as
        its step 0, as _own_anew sends it.
"""
        self._ensure_connected()
        return self._own_anew(episode_id)

    def _own_anew(self, episode_id: str) -> tuple:
        """_own_act's, of an act that goes on under a new episode (_rotate_episode, which numbered the observations held
        from 0): after those held, then those the robot made since - and, where there is none of either, after its
        latest observation, sent again as the new episode's step 0: its copy has none of the old episode's, and a call
        of nothing observed is refused (no_observation).


        WHY never numbered from 0 here: a camera on a thread of its own observes as the latest is made again, and what
        it made went under numbers given out once more - to what came after, of which the worker keeps the first that
        came with each: the older."""
        replay = self._replayed(episode_id) if self._unobserved(episode_id) else None
        with self._lock:


            n, held = self._numbers.get(episode_id, 0), self._held.pop(episode_id, [])
            if not n and not held and replay is not None:
                n = self._numbers[episode_id] = 1
                held = [(0, _observe.frame(0, replay))]
            return n, held

    def _unobserved(self, episode_id: str) -> bool:
        """Whether `episode_id` went on anew since the robot's latest observation of it: nothing numbered or held in it,
        and one seen (_last_seen) - a call of it would go with nothing observed."""
        with self._lock:
            return (not self._numbers.get(episode_id, 0) and not self._held.get(episode_id)
                    and episode_id in self._last_seen)

    def _replayed(self, episode_id: str) -> "Optional[bytes]":
        """The robot's latest observation of `episode_id`, as observe() took it, packed for the new episode it goes on in
        (Shown.again), outside the connection's lock. None when the episode has seen none."""
        shown = self._last_seen.get(episode_id)
        return shown.again() if shown is not None else None

    def _number_anew(self, episode_id: str) -> None:
        """An episode whose observations are numbered by the call begins again (called under self._lock): those held -
        sent to no worker yet - numbered from 0. Its worker holds no block of it yet."""
        self._tables.pop(episode_id, None)
        self._drop_kept_back(episode_id)
        held = [(n, f) for n, f in self._held.get(episode_id, []) if f is not None]
        if held:
            self._held[episode_id] = [(i, _observe.frame(i, f[len(_observe.frame(n, b"")):]))
                                      for i, (n, f) in enumerate(held)]
        self._numbers[episode_id] = len(held)

    def _observed_act(self, payload: dict, worker: "_WorkerTransport", own: tuple, asked: str, until: float, *,
                      again: bool = False) -> None:
        """The act's body, each try, in place: its number (`seq`), the frames held for it posted first. It carries no
        observation. Its first try goes at once; where the worker then had no room for each observation before it -
        those alone, not what the robot goes on handing over - the next (`again`) goes once it has, or _ROOM_ACT_S
        on, to learn what else is wrong; none past `until` (monotonic), where the worker still has none: Unavailable,
        busy, worth another try. Never where one was refused for good (_raise_refused: `asked`, the caller's
        episode)."""
        n, held = own
        with self._lock:
            stream = self._stream_for(worker)
        _put(stream, payload["episode_id"], held)
        held.clear()
        payload["seq"] = n
        self._raise_refused(asked)
        why = stream.no_room(payload["episode_id"]) if again else None
        left = max(0.0, until - time.monotonic())
        if why is not None and not self._room_comes(stream, payload["episode_id"], n, asked, min(left, _ROOM_ACT_S)) \
                and left <= _ROOM_ACT_S:
            raise self._no_room(worker, why)
        self._raise_refused(asked)

    @staticmethod
    def _no_room(worker: "_WorkerTransport", why: str) -> Unavailable:
        """An act whose time is up before its server had room for the observations before it, for `why`."""
        hint = "call act() again: none of them is lost"
        if not getattr(worker, "says_room", True):

            hint += ("; this server is an older one, which cannot say when it has room, so large observations may "
                     "wait up to 20 s longer than with a newer one")
        return Unavailable("this robot's newest observations are not with its policy yet, so its act is not answered: "
                           f"the server has no room for them until its policy reads those before ({why})",
                           status=429, code="busy", retryable=True, hint=hint,
                           details={"reason": _observe.FRAMES_OVER_LIMIT})

    def _room_comes(self, stream: "_observe.ObserveStream", wid: str, n: int, asked: str, wait_s: float) -> bool:
        """Wait until each of the act's `n` observations is in, `wait_s` at most. Raises as soon as its episode or its
        connection ends meanwhile - none of them is kept any more - or close() has begun, which waits for its act
        (end_waits): nothing more of it is sent."""
        end = time.monotonic() + wait_s
        while True:
            there = stream.settled(wid, n, min(0.5, max(0.0, end - time.monotonic())))
            self._assert_open()
            with self._lock:
                ended = n > 0 and asked not in self._numbers
            if ended or self._ending:
                what = "its connection was closed" if self._ending else "its episode ended"
                raise Conflict(f"this act was not sent: {what} as it waited for its server to have room for the "
                               "observations before it", status=409,
                               details={"reason": "closed" if self._ending else "episode_ended"})
            if there or time.monotonic() >= end:
                return there

    def end_waits(self) -> None:
        """Let go of an act that waits for room, as close() begins (Policy.close): it waits for that act first, as long
        as one may take. WHY: an act's answer is worth that wait, and one that has not gone has none to come."""
        self._ending = True

    def _refuse(self, episode_id: str, why: str, first: int, last: Optional[int] = None, *, here: bool = False,
                retry: bool = False) -> None:
        """Observation `first` of the caller's episode `episode_id` (to `last`) reaches no policy, for `why`: none of the
        episode's acts is answered from then on. The one record of it, whoever says so:

        refused for good by its worker, until the robot ends the episode (end_episode) - whatever ids it went on under,
        whatever worker it moved to (_raise_refused). Its first is kept, as its robot was not told as it made it.
        `here`: not sent, observe() itself raising, until the episode's next observation is sent as well, as its robot
        knows (_raise_unsent; the number is the one it would have had, the newest kept). `retry`: not for what it holds
        but for the connection, which may be back.
        WHY the act too, and not observe() alone: a robot's loop that catches observe()'s error and goes on to act() was
        answered from the observation before it, with no error, and moved by what it no longer saw.



 """
        with self._lock:
            if here:
                self._unsent[episode_id] = (first, why, retry)
            else:
                self._unread.setdefault(episode_id, (first, first if last is None else last, why))

    def _note_refusals(self) -> None:
        """What its worker refused for good of the robot's observations since this was last asked
        (ObserveStream.refusals), kept by the caller's episode (_refuse)."""
        with self._lock:
            refused = self._stream.refusals() if self._stream is not None else {}
            for wid, (first, last, why) in refused.items():
                caller = self._caller_episode if wid == self._worker_episode else \
                    next((e for e, ids in self._aliases.items() if wid in ids), wid)
                self._refuse(caller, why, first, last)

    def _raise_refused_by(self, episode_id: str, sent: dict) -> None:
        """_raise_refused once an act (its body as `sent`) is answered: each observation before it known to be taken or
        refused first, so none refused is told after the answer it came before. Their worker says so with that answer:
        an act takes no longer for it (p50 0.90 ms on a local server's policy that does nothing, before and after). Never
        for one not sent while the act was on its way (_raise_unsent): its robot made it after it asked."""
        stream = self._stream
        if stream is not None and sent.get("seq"):
            stream.settled(sent["episode_id"], sent["seq"], _SETTLE_S)
        self._raise_refused(episode_id)

    def _raise_refused(self, episode_id: Optional[str]) -> None:
        """InvalidRequest where the worker refused an observation of the caller's episode for good (_refuse): none of its
        acts is answered after, which would be from an older one, until end_episode(). Asked before an act is sent, and
        again once it is answered: a refusal may come between."""
        self._note_refusals()
        with self._lock:
            refused = self._unread.get(episode_id) if episode_id is not None else None
        if refused is not None:
            first, last, why = refused
            which = f"observation {first} of this episode was" if first == last else \
                f"observations {first} to {last} of this episode were"
            raise InvalidRequest(
                f"{which} refused ({why}), so its acts are not answered: each would be answered from an older observation",
                status=400, code="invalid_request", details={"reason": "observation", "observation": first},
                hint="end_episode() begins a new episode: change or leave out what was refused, and observe() again")

    def _raise_unsent(self, episode_id: Optional[str], *, connected: bool) -> None:
        """Raise where the newest observation of the caller's episode was not sent (_refuse's `here`), its act asked for:
        InvalidRequest for one refused for what it holds, before the act connects - no worker starts for an act that is
        not sent - and, once `connected`, Unavailable for one its connection kept back: a connect that still fails says
        why itself."""
        with self._lock:
            unsent = self._unsent.get(episode_id) if episode_id is not None else None
        if unsent is None or (unsent[2] and not connected):
            return
        n, why, retry = unsent
        said = (f"observation {n} of this episode was {'not sent' if retry else 'refused'} ({why}), so its acts are not "
                "answered: each would be answered from an older observation")
        details = {"reason": "observation", "observation": n}
        if retry:
            raise Unavailable(said, code="unavailable", retryable=True, details=details,
                              hint="observe() again, then act()")
        raise InvalidRequest(said, status=400, code="invalid_request", details=details,
                             hint="observe() one without what was refused, or end_episode()")


def _put(stream: Any, episode: str, held: list) -> None:
    """The observations held while no worker was there handed to the stream to one - (number, frame) -, and of those left
    out meanwhile - (number, None) - that they are."""
    for s, f in held:
        if f is None:
            stream.leave_out(episode, [s])
        else:
            stream.put(episode, s, f)


def _frames_first(ref: "weakref.ref", picked: Any) -> Any:
    """What an act waits for before it goes (worker_transport.frames_first): the observation of its episode kept back
    sent, then each of them queued on the robot's stream (ObserveStream.picked). The connection held weakly: its worker
    holds this."""
    def first(episode: Optional[str], timeout_s: float) -> bool:
        conn = ref()
        if conn is not None:
            conn._kept_first(episode)
        del conn
        return picked(episode, timeout_s)
    return first


def _send_when_clear(ref: "weakref.ref") -> None:
    """The thread of a connection that keeps observations back (_keep_back): each sent once the line is clear of those
    before it, until none is kept. The connection held weakly between, as a robot that drops it without close() must
    have its seat given back (seat._give_back)."""
    while True:
        conn = ref()
        if conn is None:
            return
        with conn._lock:
            episodes = [] if conn._closed else list(conn._kept_back)
            if not episodes:
                conn._keeps_back = False
                return
            worker = conn._worker
        line, (_, since) = _marked.of(conn).line, conn._unwritten(worker)
        if since is None and worker is not None and line.clear(0.0):
            for episode_id in episodes:
                conn._send_kept(episode_id)
            continue
        del conn
        if line.clear(0.0):
            time.sleep(_LOOK_S)
        else:
            line.clear(_NO_ANSWER_S)
