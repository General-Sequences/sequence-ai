"""
A DirectConnection's observations between acts, mixed into it (_ObservationStream): what a robot hands over as it makes
it (observe) - posted on the robot's stream to its worker, every one, in order - and the act that follows them,
numbered by how many went before it. The connection they ride, its worker and its lock are DirectConnection's
(direct.py). A policy that reads more than the newest keeps them in an @seq.observe method.
"""
from __future__ import annotations

import contextlib
import random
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
from . import seat as _seat
from . import told_to_stop as _stop
from .video_line import NOT_SENT
from .warn import warn
from .worker_transport import _WorkerTransport



_SETTLE_S = 1.0






_ROOM_ACT_S = 5.0


_LOOK_S, _NO_ANSWER_S = 0.02, 0.25

_BEHIND_S = 6.0





_CATCH_UP_S, _CATCH_UP_BYTES = 0.5, 64 * 1024


_SEEN_KEPT = 256


_NEXT_S = 2.0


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


class _Held(list):
    """An episode's observations held while it has no worker (DirectConnection._held): (number, frame) in the order they
    were made, a frame None for one left out - (their numbers, None) for those left out one right after another, a
    range - and when each frame was held (`made`), so that those its next act is never answered from are left out as
    newer ones come (trim), their frames let go. `kept_from`: where the first frame that may still go is; every one
    before it is left out.
    WHY: held whole, a camera at 30 Hz through its worker's two-minute start would keep some 3600 frames in the robot's
    memory, and send every one to the worker once it is up - frames no act is answered from (waits.FRESH_S). Not those
    whose episode may yet go on with each: they wait on the stream to the worker it was on (StreamLink.goes_on)."""

    __slots__ = ("made", "kept_from")

    def __init__(self, entries: Any = (), at: Optional[float] = None) -> None:
        super().__init__(entries)

        self.made: dict = {s: at for s, f in self if f is not None} if at is not None else {}
        self.kept_from = 0

    @classmethod
    def of(cls, entries: Any) -> "_Held":
        """`entries` as one: itself, or a list taken as held from now."""
        return entries if isinstance(entries, cls) else cls(entries or (), time.monotonic())

    def hold(self, n: int, frame: bytes, left_out: list, at: float) -> None:
        """Frame `n` held at `at` (monotonic), after the numbers left out for it."""
        self.extend((s, None) for s in left_out)
        self.append((n, frame))
        self.made[n] = at

    def whole(self) -> bool:
        """Whether each is held still, and they are no more than a worker keeps of an episode."""
        return (all(f is not None for _, f in self) and len(self) <= _observe.KEPT_FRAMES
                and sum(len(f) for _, f in self) <= _observe.KEPT_BYTES)

    def trim(self, newest_alone: bool, fresh_s: float) -> None:
        """Those of its frames the episode's next act is never answered from left out: every one before the newest where
        its policy reads each act's newest observation alone; else each held more than `fresh_s` before the newest - a
        policy that reads every one (an observe function) is handed the rest, in order, as it was before. Its policy's
        word is all it says of what it reads: how many it looks back on, it does not say."""
        newest = self[-1][0]
        at = self.made[newest]
        while self.kept_from < len(self) - 1:
            s, frame = self[self.kept_from]
            if frame is not None:
                if not newest_alone and at - self.made.get(s, at) <= fresh_s:
                    return
                self.made.pop(s, None)

            left_out, before = s if isinstance(s, range) else range(s, s + 1), self.kept_from - 1
            if before >= 0 and self[before][0].stop == left_out.start:
                self[before:before + 2] = [(range(self[before][0].start, left_out.stop), None)]
            else:
                self[self.kept_from] = (left_out, None)
                self.kept_from += 1


class _ObservationStream:
    """DirectConnection's observe(), its episodes' windows and the act that reads them (the module's docstring)."""

    def check(self, inputs: Any, episode_id: str) -> None:
        """Refuse an observation that would not reach its policy, before anything is waited for, encoded or sent: one
        with a key of the platform's own (_reserved) and, on the platform, one its worker cannot hand on
        (hosted_frame.refusal). Which a connection is, its control plane says: a server of your own's is its OwnGateway
        (`own`), whose server takes what the platform's workers do not - on a GPU rented from the platform too; its
        address or name says nothing."""
        self._assert_open()
        why = said = _reserved(inputs)
        if why is None and not getattr(self._gateway, "own", False):
            why = _hosted_frame.refusal(inputs)
            said = f"observe(): this observation cannot be sent - {why}"
        if why is not None:
            self._refuse(episode_id, f"it cannot be sent: {why}", self._numbers.get(episode_id, 0), here=True)
            raise InvalidRequest(said)

    def observe(self, inputs: Any, episode_id: str, handed: Optional[float] = None,
                waited_s: Optional[float] = None) -> int:
        """One observation of the caller's episode `episode_id`, handed over as the robot makes it: its number in the
        episode, at once. Packed here, on the robot's own thread (what msgpack cannot carry is refused to this call), then
        posted on the robot's stream to its worker (observe_stream). The next act of the episode is the next number.
        Mid-episode, its worker gone and the one in its place starting (or the robot in line for one), the observation is
        kept for the episode's next act, which waits for that worker as an act does and sends it: never waited for here.
        Its worker gone but its episode there, for all anyone said (StreamLink.goes_on), it waits on the stream to that
        worker with those before it, as on a server of the robot's own, and goes with them wherever the episode goes on.
        One that fails any other way is not sent: its error is raised, and the episode's acts raise until its next one
        is sent (_refuse).
        When it was handed over is kept (_seen_at): an act answered from it is judged by its age (DirectConnection.post,
        waits.FRESH_S). `handed`: that, where its first connect was waited for since (Policy.observe). `waited_s`: for
        how long, where that left it older than waits.FRESH_S: no act goes on it, and it goes ahead of the next one
        (left_after_wait)."""
        handed = time.monotonic() if handed is None else handed
        self._assert_open()
        self._outlived = self._outlived or self._told_at is not None
        retry = True
        away = self._away()
        try:
            reachable = self._reachable()
            retry, worker = False, self._worker

            sends = reachable or bool(getattr(worker, "goes_on", False)
                                      and (getattr(worker, "gone", False) or getattr(worker, "unanswered", False)))
            if sends and worker is not None:
                worker.keep_warm()
            if waited_s is None:
                n = self._hand_over(inputs, episode_id, sends)
            else:
                with self._sending_of(episode_id):
                    n = self._send(_marked.as_arrays(inputs), episode_id, False, late=(handed, waited_s))
        except Exception as exc:
            why = str(exc).replace("observe(): ", "", 1).replace("this observation cannot be sent - ", "", 1)


            details = (getattr(exc, "details", None) or {}) if isinstance(exc, Unavailable) else {}
            backlog = details.get("reason") == "backlog"
            retry = retry or backlog
            if backlog:
                self._told_at, self._paced = time.monotonic(), "waiting" not in details
            self._refuse(episode_id, why if retry else f"it cannot be sent: {why}", self._numbers.get(episode_id, 0),
                         here=True, retry="network" if retry else "")
            raise
        with self._lock:
            if episode_id in self._over:
                self._ended_turn(episode_id)
                return n


            at = min(n, self._numbers.get(episode_id, 0) - 1)
            kept = self._seen_at.get(episode_id)
            if kept is None or at >= kept[0]:
                self._seen_at[episode_id] = (at, handed, away and not reachable or waited_s is not None)
                self._seen_at.move_to_end(episode_id)
                while len(self._seen_at) > _SEEN_KEPT:
                    self._seen_at.popitem(last=False)
            self._connected.notify_all()
            if not reachable and at >= 0:
                first, since, _ = self._away_from.get(episode_id) or (None, None, at)
                if first is None:

                    first = self._waits_from(episode_id)
                self._away_from[episode_id] = (at if first is None else min(first, at), since, at)
        return n

    def _reachable(self) -> bool:
        """Connected, connecting where nothing is - or False, mid-episode, with the worker it goes to still starting (or
        the robot in line for one), a connect under way on another thread that may take it to another (an act's
        reconnect, or its move: DirectConnection._ask_connect), or its worker gone with none yet in its place - which the
        episode's next act connects to: an observation is kept for it, never waited for here, and observe() makes no
        connect of its own mid-episode."""
        with self._lock:
            if self.contract is not None:
                return not self._away()
        self._ensure_connected()
        return not self._away()

    def _away(self) -> bool:
        """Mid-episode - its first connect made - with a connect under way on another thread, but one that renews its
        lease where it is, or its worker gone with none yet in its place (_reachable)."""
        worker = self._worker
        return self.contract is not None and (self._connecting and not self._renews or worker is None or worker.gone)

    def _hand_over(self, inputs: Any, episode_id: str, reachable: bool) -> int:
        """observe()'s own: the observation sent (_send) in its episode's turn (_sending_of) - but for one with video,
        made while the robot's line is behind or another of its episode is being sent, for a policy that reads each
        act's newest observation alone: kept back (_keep_back).
        WHY in its turn whichever way it goes: its pictures and video are encoded by its episode's encoders, one libx264
        context a camera, which two threads at once break - a frame answered with no packet or two, bytes its worker
        cannot decode, or the robot's process ended by a signal - and the one kept back goes from seq-video's thread or
        the act's (_send_kept) as the robot's own hands over the next. That a worker reads the newest alone is not known
        till its stream opens (worker_link._learn_formats), nor of one there is none of yet (not `reachable`)."""
        inputs = _marked.as_arrays(inputs)
        line = _marked.line_of(self, inputs) if reachable else None
        sending = self._sending_of(episode_id)
        if reachable:
            self._note_out(episode_id)
            self._refuse_past_kept(episode_id)
        if line is None:


            with sending:
                return self._send(inputs, episode_id, reachable)
        with self._lock:
            worker = self._worker
        newest = bool(getattr(worker, "latest_only", False))


        stream = self._stream_on(worker)
        crowded, out = stream is not None and stream.crowded(), bool(getattr(worker, "out", False))
        _marked.opened(line, worker, crowded or out)
        waits, since = self._unwritten(worker)
        line.seen(waits, not newest, *(worker.unwritten() if hasattr(worker, "unwritten") else ()))
        behind = line.behind(since)
        said = _marked.line_words(self, not newest)
        if said is not None:
            warn(said)
        if not newest:














            asked = line.asks_now() if behind else None
            if asked is not None:
                worker.ask_taken(asked)

            said = _marked.backlog_words(self, waits, _fresh_s())
            unread = self._skips_from is not None or (
                stream is not None and stream.goes_nowhere(_marked._worker_side(self, episode_id)))
            if said is not None and not crowded and not out and not unread and not self._lost_on(worker):
                raise Unavailable(said, code="unavailable", retryable=True, details={"reason": "backlog"})
            with sending:
                return self._send(inputs, episode_id, True)

        if behind or not sending.acquire(blocking=False):
            return self._keep_back(inputs, episode_id, worker, line)
        try:
            return self._send(inputs, episode_id, True)
        finally:
            sending.release()

    def _note_out(self, episode_id: str) -> None:
        """connect(catch_up=False), as an observation comes: where nothing passes to its worker (StreamLink.out), and the
        first that waits for it has for waits.FRESH_S, what waits is not read once something passes again
        (_skip_waited): noted, from which on.
        WHY not told from what waits alone: on a line that is only slow it may wait as long, and an episode begun anew
        each time would never get past its first seconds."""
        with self._lock:
            worker, stream = self._worker, self._stream
            if self.catches_up or episode_id != self._caller_episode or stream is None:
                return
            if self._skips_from is None and getattr(worker, "out", False) and not getattr(worker, "latest_only", False):
                since = stream.waits_since(self._worker_episode)
                if since is not None and time.monotonic() - since > _fresh_s():
                    self._skips_from = stream.waits_from(self._worker_episode)
            stream.skip(None if self._skips_from is None else self._worker_episode)

    def _refuse_past_kept(self, episode_id: str) -> None:
        """Unavailable for an observation more than its server keeps of the episode, with those that wait here while none
        lands, or fewer than are made (ObserveStream.as_much_as_kept), where its policy reads every one: none is let go of
        for it, so the episode goes on once its network is back.
        WHY: past that the oldest were left out, for which the server ends the episode of a policy that reads them all -
        what it kept of it, and every picture made since, gone with no word. Refused for what the line would take alone
        (_hand_over), that came first on a slow line, and never on a quick one.
        Said with what the last connect met, where its worker is gone, or the platform answered of one that is silent
        (_ask_unacted)."""
        with self._lock:
            worker, away, last = self._worker, self._away(), self._no_worker
        stream = self._stream_on(worker)
        if stream is None or getattr(worker, "latest_only", False):
            return
        waits = stream.as_much_as_kept(_marked._worker_side(self, episode_id))
        if waits is not None:
            count, size, silent_s, lands = waits
            if lands:
                raise Unavailable(
                    f"observe(): {NOT_SENT}, and {count} wait here "
                    f"already, {_act_size.size_words(size)}, the first for {silent_s:.0f} s: its server keeps no more of an "
                    "episode", code="unavailable", retryable=True,
                    hint="its server, or this robot's connection, takes them slower than the robot makes them: smaller "
                         "ones, or fewer a second, would keep up",
                    details={"reason": "backlog", "waiting": count, "waiting_bytes": size})
            silent, why = getattr(worker, "out", False), ""
            if away:
                self._connect_behind()
            elif silent:
                self._ask_unacted()
            if last is not None and last.lost is worker and (away or silent and time.monotonic() - last.until < silent_s):
                why = f" ({getattr(last.met, 'message', last.met)})"
            raise Unavailable(
                f"observe(): {NOT_SENT}, none has reached it for "
                f"{silent_s:.0f} s{why}, and {count} wait here already, {_act_size.size_words(size)}: its server "
                "keeps no more of an episode", code="unavailable", retryable=True,
                hint="hold the arm still, then observe() again: those that wait go up first, once it can be reached, and "
                     "the episode goes on",
                details={"reason": "backlog", "waiting": count, "waiting_bytes": size})

    def _connect_behind(self) -> None:
        """A connect on a thread of its own as observe() refuses what the robot makes, its worker gone, where no act asks
        for one: a loop that goes on to no act() after a refused observation would have no worker for good, where the one
        it was on never comes back."""
        with self._lock:
            now = time.monotonic()
            if self._connecting or now - max(self._behind_at, self._posting_at) < _BEHIND_S:
                return
            self._behind_at = now
        self.connect_ahead()

    def _ask_unacted(self, every_s: Optional[float] = None) -> None:
        """The platform asked whether it has the robot on another worker by now, as observe() refuses what it makes and
        its own is silent: no act finds that one gone, each raised for the observation refused before it goes there
        (_raise_unsent) - or as an act stays with one (direct._leaves). Its worker is kept till another is named
        (_go_unacted) - where the robot's own network is out, it goes on there with the episode."""
        from .direct import _UNREACHED

        with self._lock:
            now, least_s = time.monotonic(), _BEHIND_S if every_s is None else every_s
            if self._closed or self._connecting or self._renewing or least_s and now - self._behind_at < least_s:
                return


            self._behind_at = now + (random.uniform(0.0, 0.2) * _BEHIND_S if every_s is None else 0.0)
            self._ask_behind(lost=_UNREACHED)

    def _begins_from_here(self) -> None:
        """The robot's worker found gone by an act: the next observation made is the first a new episode on another may
        begin with (_rotate_episode), its video read with none before it. Under _lock."""
        _marked.force(self)
        episode = self._caller_episode
        if episode is not None:
            n = self._numbers.get(episode, 0)
            first, since, last = self._away_from.get(episode) or (None, None, n - 1)
            self._away_from[episode] = (first, n if since is None else since, last)

    def _waits_from(self, episode_id: str) -> Optional[int]:
        """The first of the caller's `episode_id`'s observations that its worker did not say it has: on the stream to
        it, let go of there or not, or held for the episode's next act. Of one that went on elsewhere, no act of it
        answered there yet, the worker it left: that stream has those it read too. None for none. Under _lock."""
        if self._resumed is not None and episode_id == self._caller_episode:
            return self._resumed_from if self._resumed_from < self._numbers.get(episode_id, 0) else None
        firsts = [s.start if isinstance(s, range) else s for s, _ in self._held.get(episode_id, ())[:1]]
        if self._stream is not None:
            there = _marked._worker_side(self, episode_id)
            firsts += [self._stream.waits_from(there), *(self._stream.let_go(there) or ())[:1]]
        return min((n for n in firsts if n is not None), default=None)

    def _go_unacted(self) -> None:
        """The robot on the worker the platform named, if it did (_moved), and no act goes there itself (_leaves). What
        waits for the one it leaves was made while that was gone, for the episode that begins there (_rotate_episode),
        and stays whole while the other is asked whether it reads this one back (_carries_on). Under _lock."""
        stays = self._stays
        if self._moved is None or self._connecting or stays is not None and stays[0] is self._worker:
            return
        self._worker.unanswered = True
        self._take_moved()

    def _note_unacted(self, met: Exception) -> None:
        """What the platform said to _ask_unacted, for the refusals till its next answer; no act waits for it. Under
        _lock."""
        from .direct import _NoWorker

        self._no_worker = _NoWorker(self._worker, met, 0.0, time.monotonic())

    def _stream_on(self, worker: Any) -> Any:
        """The robot's stream to `worker`, where it has one."""
        with self._lock:
            return self._stream if self._stream_to is worker else None

    def _lost_on(self, worker: Any) -> bool:
        """Whether the robot's stream to `worker` had its last post not land, and none since (ObserveStream.lost)."""
        stream = self._stream_on(worker)
        return stream is not None and stream.lost()

    def up_since(self, at: float) -> bool:
        """Whether its worker, whose policy was starting, is up since `at` (ObserveStream.up_since)."""
        stream = self._stream
        return stream is not None and stream.up_since(at)

    def _sending_of(self, episode_id: str) -> _stop.Turn:
        with self._lock:
            return self._sending.setdefault(episode_id, _stop.Turn())

    def _holding(self, episode_id: str) -> _Held:
        """The episode's observations held while it has no worker, as _Held (under self._lock): what was held as a list
        - left out after a wait (refuse_after_wait) - taken as held from now."""
        held = self._held[episode_id] = _Held.of(self._held.get(episode_id))
        return held

    @staticmethod
    def _fits(size: int) -> None:
        """ValueError for an observation of `size` bytes, more than a server takes of one."""
        if size > _observe.LARGEST_BYTES:
            raise ValueError(f"it is {_act_size.size_words(size)}, and a server takes at most "
                             f"{_act_size.size_words(_observe.LARGEST_BYTES)} of one")

    @staticmethod
    def _fits_a_post(packed: bytes, contents: dict) -> None:
        """ValueError for an observation packed so that no post can carry it (observe_stream.MAX_POST_ITEMS,
        MAX_POST_BYTES): what its worker turns back - its own compressed items (observe_stream.items_in) and the
        contents of its blocks, each counted as one, as the stream counts them - past what a post holds or turns back
        into, or one item past what a worker turns back of one."""
        sizes = [len(c) for c in contents.values()]
        count, total, most = _observe.items_in(packed)
        count, total, most = count + len(sizes), total + sum(sizes), max([most, *sizes])
        if count > _observe.MAX_POST_ITEMS:
            raise ValueError(f"it holds {count} items that go compressed - each camera picture, and each large array, "
                             f"bytes or text - and a post takes at most {_observe.MAX_POST_ITEMS}: send fewer of them "
                             "in one observation")
        if total > _observe.MAX_POST_BYTES:
            raise ValueError(f"its items that go compressed come to {_act_size.size_words(total)} as they are, and a "
                             f"post takes at most {_act_size.size_words(_observe.MAX_POST_BYTES)}: send fewer or "
                             "smaller ones in one observation")
        if most > _observe.MAX_STREAM_BYTES:
            raise ValueError(f"one of its items that go compressed is {_act_size.size_words(most)} as it is, and a "
                             f"worker turns back at most {_act_size.size_words(_observe.MAX_STREAM_BYTES)} of one: "
                             "send it smaller")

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
            if episode_id in self._over:
                return 0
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
        sent, nor what is on its way to be (under self._lock). Its turn (_sending_of) stays while it goes on: a thread
        that took it and waits for it would otherwise encode beside one handed a new turn - its end lets it go
        (_ended_turn)."""
        for kept in (self._kept_back.pop(episode_id, None), self._going.get(episode_id)):
            if kept is not None:
                kept.dropped = True

    def _ended_turn(self, episode_id: str) -> None:
        """The episode ended (under self._lock): its turn let go, where nothing holds it - kept, a robot that goes on
        under the same name meets it as it was."""
        sending = self._sending.get(episode_id)
        if sending is not None and not sending.locked():
            del self._sending[episode_id]

    def _send_kept(self, episode_id: str, waits: bool = False) -> None:
        """The observation of `episode_id` kept back, sent now - where there is one, and a worker to send it to. What
        its encoder or msgpack then refuses, its episode's acts say, as of one not sent (_refuse). `waits`: none is
        sent, and the one that goes just now, from another thread, waited for."""
        with self._sending_of(episode_id):
            if not waits:
                self._send_kept_in_turn(episode_id)
        with self._lock:
            if episode_id in self._over:
                self._ended_turn(episode_id)

    def _send_kept_in_turn(self, episode_id: str) -> None:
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
        is on its way. One that _send_when_clear took to send just now is waited for alone: what is kept back meanwhile
        came after the act was numbered, and would be one more picture ahead of it."""
        with self._lock:
            mine = {e: e not in self._kept_back for e in (*self._kept_back, *self._going)
                    if _marked._worker_side(self, e) == worker_episode}
        for episode_id, waits in mine.items():
            self._send_kept(episode_id, waits)

    def _send(self, inputs: Any, episode_id: str, reachable: bool, kept: Optional[_KeptBack] = None,
              late: Optional[tuple] = None) -> int:
        """The observation packed, numbered - one kept back has its number - and handed to the stream to its worker: or,
        none `reachable`, kept for the episode's next act. `late`: (when it was handed over, how long its first connect
        was waited for), where no act is to go on it (left_after_wait) - from the moment it has its number, as an act on
        another thread may take that for its newest."""
        with self._lock:
            if kept is None and episode_id in self._over:
                return 0



        squeeze = _compress.of(self)
        short = getattr(self._worker, "takes_texts", False)
        cut = _blocks.Cut(squeeze, _blocks.MIN_TEXT_BYTES if short else _blocks.MIN_BLOCK_BYTES) if reachable else None
        if not reachable:


            _marked.unsent(self, episode_id)
        try:

            packed, marks = _marked.packed(self, inputs, episode_id, cut)
            contents = cut.last[1] if cut is not None and cut.last else {}
            self._fits(len(packed) + sum(len(c) for c in contents.values()))
            self._fits_a_post(packed, contents)
        except Exception as exc:

            _marked.unsent(self, episode_id)
            if isinstance(exc, ValueError):
                raise InvalidRequest(f"observe(): this observation cannot be sent - {exc}") from None
            raise
        line = marks.line if marks is not None else None
        with self._lock:
            if kept is None and episode_id in self._over:
                return 0
            if kept is None:
                self._unsent.pop(episode_id, None)
                if getattr(self._worker, "reads_each", False) and self._unobserved(episode_id):
                    self._own_anew(episode_id, fresh_at=time.monotonic())
                n = self._numbers.get(episode_id, 0)
                if not n:
                    self._say_anew(episode_id, False)
                self._numbers[episode_id] = n + 1
                left_out = self._left_out_for(episode_id, line) if line is not None else []
                if late is not None:
                    self._seen_at[episode_id] = (n, late[0], True)
                    self._unsent[episode_id] = (n, "waited", "waited", (late[1], time.monotonic() - late[0]))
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



            held = [] if worker is None or self._still_begins(episode_id) else self._held.pop(episode_id, [])


            goes_whole = (worker is not None and cut is not None and cut.last is not None
                          and not getattr(worker, "says_room", False)
                          and not self._tables.setdefault(episode_id, _blocks.Table()).takes(cut.last[1]))
            if worker is None:
                held_frame = _observe.frame(n, packed)
                if cut is not None and cut.last is not None:
                    held_frame = _blocks.inline(held_frame, cut.last[1])
                holding = self._holding(episode_id)
                holding.hold(n, held_frame, left_out, time.monotonic())


                if not (self._still_begins(episode_id) and holding.whole()):
                    holding.trim(bool(getattr(self._worker, "latest_only", False)), _fresh_s())
        size = len(packed)
        if goes_whole:
            size += sum(len(c) for c in cut.last[1].values())
            packed, cut.last = _blocks.whole(packed, cut.last[1], squeeze), None
        cut_out = cut.last[1] if cut is not None and cut.last is not None else {}

        goes = len(packed) + (stream.goes_with(wid, cut_out) if stream is not None else
                              sum(len(c) for c in cut_out.values()))
        if line is not None:

            line.made(marks.video, key=not marks.pictures, stills=marks.stills, as_is=_marked.as_is_size(self, worker),
                      rest=max(0, goes - marks.video - marks.stills))
        else:
            _marked.of(self).plain.made(goes)
        if stream is not None:
            with self._lock:



                if wid == _marked._worker_side(self, episode_id) and self._numbered_still(episode_id, n):
                    stream, held = self._stream, held or self._held.pop(episode_id, [])
                    with stream.together() if held else contextlib.nullcontext():
                        _put(stream, wid, held)
                        stream.put(wid, n, _observe.frame(n, packed), blocks=cut.last if cut is not None else None,
                                   size=size, left_out=left_out)
        if late is not None:
            _marked.unsent(self, episode_id)
        return n

    def _still_begins(self, episode_id: Optional[str]) -> bool:
        """Whether no act of the caller's episode `episode_id` was answered yet, but of a policy known to read each
        act's newest observation alone: whichever worker it goes on at is to have it from the first (_goes_whole;
        _goes_unsaid, before any said what its policy reads). Under _lock.
        WHY: what the robot is to do may be said in the first alone, and a policy begun without it moves the arm all the
        same."""
        return not getattr(self._worker, "latest_only", False) and episode_id not in self._answered

    def _numbered_still(self, episode_id: str, n: int) -> bool:
        """Whether observation `n` of the caller's `episode_id` is one of it still (under self._lock): the episode
        neither ended since it took that number, by itself or with its connection (close), nor was numbered anew
        (_rotate_episode), on another thread. Sent after that, it would begin the old one at its worker again, or go
        under a number of the new."""
        return not self._no_more and n < self._numbers.get(episode_id, 0)

    def _open_episodes(self) -> list:
        """Under the lock: the worker-side ids of the episodes open here - the one acted in, and those observed and not
        ended -, what close() ends with the connection, a program that ends without it (end_open), and a robot that goes
        on at another worker at the one it leaves (_over_there); none once it is closed. An episode that reached its
        worker in observations alone - observed, never acted on - would hold its worker's copy from the next robot for up
        to its 300 s."""
        if self._closed:
            return []
        observed = [self._worker_episode if e == self._caller_episode and self._worker_episode else e
                    for e in self._numbers]
        return list(dict.fromkeys(e for e in [self._worker_episode if self._episode_open else None, *observed] if e))

    def _stream_for(self, worker: "_WorkerTransport") -> "_observe.ObserveStream":
        """The stream posting to `worker` - made the first time it is asked for, and anew for another worker, or for one
        the robot left and is sent back to (_over_there), posting again what the one before kept since each episode's
        last served act - but, back on its worker as the robot's own line is, what that said it has (_go_back). Called
        under self._lock."""
        if self._stream is None or (not self._closed and (self._stream_to is not worker or self._stream.closed)):
            carried, carried_from, carried_blocks, carried_sizes, carried_handed = {}, {}, {}, {}, {}
            (back, has), self._has = self._has, (None, {})
            if self._stream is not None:
                self._note_refusals()
                carried, carried_from = self._stream.carry(), self._stream.carry_from()
                carried_blocks = self._stream.carry_blocks()
                carried_sizes, carried_handed = self._stream.carry_sizes(), self._stream.carry_handed()
                self._stream.close()





                if getattr(self._stream_to, "frames_first", None) is not None:
                    self._stream_to.frames_first = None
            self._tables.clear()
            squeeze = _compress.of(self)

            def posted(size: int, took: float) -> None:
                squeeze.uplink.note(size, took, worker.net_lately() if hasattr(worker, "net_lately") else 0.0)
            self._stream, self._stream_to = _observe.ObserveStream(
                worker.post_observe, carried, on_left_out=_marked.left_out_of(self), on_put=self._observation_sizes,
                keep=self._keep, on_posted=posted, content=squeeze.content,

                carried_blocks=carried_blocks, carried_sizes=carried_sizes, carried_handed=carried_handed,
                carried_from=carried_from, carried_got=has if back is worker else None,



                submit=_marked.counted(self, worker) if hasattr(worker, "submit_observe") else None,
                room=getattr(worker, "room", None),
                ask=getattr(worker, "ask_taken", None), ask_room=getattr(worker, "ask_room", None),
                by_lines=bool(getattr(worker, "_lines", None)),
                whole=lambda packed, contents: _blocks.whole(packed, contents, squeeze),
                makes_room=lambda: getattr(worker, "says_room", False),

                says_lost=lambda: getattr(worker, "says_lost", False) and getattr(worker, "switched", None) is None,
                streaming=(lambda: worker.streams_since) if hasattr(worker, "streams_since") else None,
                opens=getattr(worker, "open_for_observations", None),
                latest=(lambda: worker.latest_only) if hasattr(worker, "latest_only") else None,
                passed_by=_passed_by(weakref.ref(self), worker),
                video=_marked.video_of(self), begins=_marked.begins_of(self),
                takes_diffs=(lambda: worker.takes_diffs) if hasattr(worker, "takes_diffs") else None,
                takes_texts=lambda: getattr(worker, "takes_texts", False),
                stays=((lambda: worker.unanswered and worker.goes_on)
                       if hasattr(worker, "goes_on") and not getattr(self._gateway, "own", False) else None)), worker
            if hasattr(worker, "frames_first"):
                worker.frames_first = _frames_first(weakref.ref(self), self._stream.picked)
                worker.skips_first = _skips_first(weakref.ref(self))
        return self._stream

    def _own_act(self, episode_id: str, *, fresh_at: Optional[float] = None) -> int:
        """For an act of an episode: the next number, which it takes none of: the observations before it are the episode's
        every one so far - and, the episode gone on anew since the robot's latest observation (its connect here reached
        another worker: _rotate_episode), that observation first, sent again as its step 0, as _own_anew sends it:
        numbered 0 on a worker with no observation, the act would be refused."""
        self._ensure_connected()
        return self._own_anew(episode_id, fresh_at=fresh_at)

    def _own_anew(self, episode_id: str, *, fresh_at: Optional[float] = None) -> int:
        """_own_act's, of an act that goes on under a new episode (_rotate_episode, which numbered the observations held
        from 0): after those held, then those the robot made since - and, where there is none of either, after its
        latest observation, held as the new episode's step 0: its copy has none of the old episode's, and a call of
        nothing observed is refused (no_observation).
        WHY never numbered from 0 here: a camera on a thread of its own observes as the latest is made again, and what
        it made would go under numbers given out once more - to what came after, of which the worker keeps the first
        that came with each: the older.
        WHY those held stay held till they are put into a stream, by this act or by an observation made first
        (_observed_act, _send): taken out here, one made before the act put them back would go ahead of them, begin the
        new episode at its worker, and lose it there."""
        replay = self._replayed(episode_id) if self._unobserved(episode_id) else None
        with self._lock:


            n, seen = self._numbers.get(episode_id, 0), self._seen_at.get(episode_id)


            replay_is_old = fresh_at is not None and seen is not None and fresh_at - seen[1] > _fresh_s()
            if (not n and not self._held.get(episode_id) and replay is not None and not replay_is_old
                    and episode_id not in self._over):
                n = self._numbers[episode_id] = 1
                self._held[episode_id] = _Held([(0, _observe.frame(0, replay))], time.monotonic())
                self._say_anew(episode_id, True)




            self._numbered_seen = seen
            return n

    def _unobserved(self, episode_id: str) -> bool:
        """Whether `episode_id` went on anew since the robot's latest observation of it: nothing numbered or held in it,
        and one seen (_last_seen) - a call of it would go with nothing observed."""
        with self._lock:
            return (not self._numbers.get(episode_id, 0) and not self._held.get(episode_id)
                    and episode_id in self._last_seen)

    def _replayed(self, episode_id: str) -> "Optional[bytes]":
        """The robot's latest observation of `episode_id`, as observe() took it, packed for the new episode it goes on in
        (Shown.again). None when the episode has seen none."""
        shown = self._last_seen.get(episode_id)
        return shown.again() if shown is not None else None

    def _number_anew(self, episode_id: str, left: str = "", made: Any = ()) -> None:
        """An episode whose observations are numbered by the call begins again (called under self._lock): those `made`
        while its worker was gone and kept on the stream to it (ObserveStream.made_since; `left`, the episode's id there),
        then those held, the newest of them, which its arm may wait for (_CATCH_UP_S), numbered from 0 - from the first
        that is read with none before it, where they hold video. Its worker holds no block of it yet."""
        self._tables.pop(episode_id, None)
        self._drop_kept_back(episode_id)
        was = _Held.of(self._held.pop(episode_id, None))
        frames = [*made, *((n, f, {}, was.made.get(n, 0.0)) for n, f in was if f is not None)]
        newest, follow = max((at for *_, at in frames), default=0.0), _marked.following(self, left)
        first, size = len(frames), 0
        for _, f, contents, at in reversed(frames):
            size += len(f) + sum(map(len, contents.values()))
            if newest - at > (_CATCH_UP_S if size > _CATCH_UP_BYTES else _fresh_s()):
                break
            first -= 1
        while (0 < first < len(frames) and frames[first][0] in follow and frames[first - 1][0] == frames[first][0] - 1
               and newest - frames[first - 1][3] <= _fresh_s()):
            first -= 1
        held, last = _Held(), None
        for n, f, contents, at in frames[first:]:
            if n in follow and last != n - 1:
                continue
            last, f = n, _blocks.inline(f, contents) if contents else f
            held.hold(len(held), _observe.frame(len(held), f[len(_observe.frame(n, b"")):]), [], at)
        if held:
            self._held[episode_id], self._away_from[episode_id] = held, (0, None, len(held) - 1)
        self._numbers[episode_id] = len(held)
        seen = self._seen_at.get(episode_id)
        if seen is not None:


            self._seen_at[episode_id] = (len(held) - 1, *seen[1:])

    def _observed_act(self, payload: dict, worker: "_WorkerTransport", n: int, asked: str, until: float, *,
                      again: bool = False) -> None:
        """The act's body, each try, in place: its number (`seq`), the frames held for it posted first. It carries no
        observation. Its first try goes at once; where the worker then had no room for each observation before it -
        those alone, not what the robot goes on handing over - the next (`again`) goes once it has, or _ROOM_ACT_S
        on, to learn what else is wrong; none past `until` (monotonic), where the worker still has none: Unavailable,
        busy, worth another try. Never where one was refused for good (_raise_refused: `asked`, the caller's
        episode)."""
        with self._lock:
            stream = self._stream_for(worker)

            anew = asked == self._caller_episode and payload["episode_id"] != self._worker_episode
            if not anew and self._numbered_still(asked, n - 1):
                _put(stream, payload["episode_id"], self._held.pop(asked, []))
        payload["seq"] = n
        self._raise_refused(asked)
        if not again:
            stream.try_now(payload["episode_id"])
        why = stream.no_room(payload["episode_id"]) if again else None
        left = max(0.0, until - time.monotonic())
        if why is not None and not self._room_comes(stream, payload["episode_id"], n, min(left, _ROOM_ACT_S)) \
                and left <= _ROOM_ACT_S:
            raise self._no_room(worker, why)
        self._raise_refused(asked)

    def _nothing_to_go_on(self, asked: str, episode: str, number: int) -> bool:
        """Whether observation `number`, the latest of the caller's episode `asked` (`episode` to its worker), was left
        out there as too old for an act before this one (_passed_by), which ended for another reason. An act that asks
        for it waits at its worker for a newer one, and there is none.
        WHY of none left out for anything else: of an episode lost at its worker every one is, and the act is what
        begins the next (_skips_first). Refused here, it never did: a robot whose worker was started again while it
        only observed was refused each act after that, for good."""
        stream = self._stream
        return (stream is not None and self._numbers.get(asked, 0) <= number + 1 and stream.left_out(episode, number)
                and self._passed == (episode, number))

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

    def _until_let_in(self, payload: dict, asked: str, until: float, seen: float) -> None:
        """Before an act goes whose server has had no room yet for one of its observations (ObserveStream.turned_away):
        wait until each is in, till its picture is too old to move by at most - Unavailable, saying there was no room,
        where the act's own bound is up before that (`until`). WHY: sent now, it takes up what room there is, and waits
        at its server for what that turns away - past that too."""
        stream, wid, n, now = self._stream, payload["episode_id"], payload["seq"], time.monotonic()
        kept = stream.turned_away(wid, n, now) if stream is not None else None
        if kept is None or self._room_comes(stream, wid, n, max(0.0, until - now), fresh_till=seen + _fresh_s()):
            return
        now = time.monotonic()
        if stream.turned_away(wid, n, 0.0) is None:

            if now > seen + _fresh_s():
                raise self.refuse_after_wait(asked, now - kept[0], now - seen, held_by="answer")
        elif until <= now <= seen + _fresh_s() and stream.turned_away(wid, n, until) is not None:
            raise Unavailable(f"no room for this act's observations in the time it may wait ({kept[2]})",
                              status=429, code="busy", retryable=True,
                              hint="hold the arm still, then observe() again and act(): it is answered once there is "
                                   "room; where this goes on, send fewer or smaller pictures, or have fewer robots on "
                                   "it")

    def _room_comes(self, stream: "_observe.ObserveStream", wid: str, n: int, wait_s: float, *,
                    fresh_till: Optional[float] = None) -> bool:
        """Wait until each of the act's `n` observations is in, `wait_s` at most - none, once its episode has ended.
        Raises as soon as its connection ends meanwhile, or close() has begun, which waits for its act (end_waits):
        nothing more of it is sent. `fresh_till`: as ObserveStream.settled's - and for no longer than its server is
        known to have turned one away."""
        end, turned = time.monotonic() + wait_s, fresh_till is not None
        while True:
            there = stream.settled(wid, n, min(0.5, max(0.0, end - time.monotonic())), fresh_till=fresh_till,
                                   turned=turned)
            self._assert_open()
            if self._ending:
                raise _seat.Closed("connection was closed as its act waited for its server to have room")
            if there or stream.closed or time.monotonic() >= end or (turned and (
                    time.monotonic() > fresh_till or stream.turned_away(wid, n, 0.0) is None)):
                return there

    def end_waits(self) -> None:
        """Let go of an act that waits for room, as close() begins (Policy.close): it waits for that act first, within
        its time. WHY: an act's answer is worth that wait, and one that has not gone has none to come.
        And, on a server of the robot's own, of one that waits for a connection to it: a robot's program stopped with
        Ctrl-C while nothing answers there would go on for minutes, its act's tries run to their end first - where the
        line it had read says Ctrl-C stops it (OwnGateway.waited_for). The platform's are tried to their end."""
        self._ending = True
        worker = self._worker
        if worker is not None and getattr(self._gateway, "own", False):
            worker.give_up_opening()

    def closes_by(self, until: float) -> None:
        """close() has until `until` (monotonic) for all it asks the network: its seat's giving back a little less, for
        what comes after it."""
        self._close_by, self._hold.until = until, until - _seat.SPARE_S

    def _refuse(self, episode_id: str, why: str, first: int, last: Optional[int] = None, *, here: bool = False,
                retry: str = "") -> None:
        """Observation `first` of the caller's episode `episode_id` (to `last`) reaches no policy, for `why`: none of the
        episode's acts is answered from then on. The one record of it, whoever says so:

        refused for good by its worker, until the robot ends the episode (end_episode) - whatever ids it went on under,
        whatever worker it moved to (_raise_refused). Its first is kept, as its robot was not told as it made it.
        `here`: not sent, observe() itself raising, until the episode's next observation is sent as well, as its robot
        knows (_raise_unsent; the number is the one it would have had, the newest kept). `retry`: not for what it holds,
        so the next one may go, and what the act's error gives as its reason: "network", the connection, which may be
        back, or "observation", the robot's own arm (arm_raised).
        WHY the act too, and not observe() alone: a robot's loop that catches observe()'s error and goes on to act()
        would be answered from the observation before it, with no error, and move by what it no longer sees."""
        with self._lock:
            if here:
                self._unsent[episode_id] = (first, why, retry, None)
            else:
                self._unread.setdefault(episode_id, (first, first if last is None else last, why))

    def left_after_wait(self, inputs: Any, episode_id: str, handed: float, waited_s: float) -> int:
        """An observation of the caller's episode `episode_id`, `handed` to observe() before the first connect waited
        for its worker `waited_s` and older than waits.FRESH_S now: the episode's acts are refused (waits.waited) until
        its next one is sent. As an episode begins (_still_begins) it is held till then and goes ahead of that one, as
        those made while no worker was there do. Else it is never sent, nor encoded: its number is left out with that
        next one, as one kept back is when a newer one goes in its place. Its number, as observe() returns it.
        WHY held, not sent now: its worker says what its policy reads as the stream to it opens, about now - one that
        reads the newest alone is not sent it then (ObserveStream._newest)."""
        with self._lock:
            if not self._still_begins(episode_id):
                n = self._numbers.get(episode_id, 0)
                self._numbers[episode_id] = n + 1
                self._held.setdefault(episode_id, []).append((n, None))
                self._unsent[episode_id] = (n, "waited", "waited", (waited_s, time.monotonic() - handed))
                return n
        return self.observe(inputs, episode_id, handed, waited_s)

    def refuse_after_wait(self, episode_id: str, waited_s: float, age_s: float, *, held_by: Optional[str] = None,
                          raised: Optional[Unavailable] = None, said: Optional[str] = None,
                          up: Optional[tuple] = None) -> Unavailable:
        """An act of the caller's episode `episode_id` waited `waited_s` for its worker, and its newest observation is
        `age_s` old - past waits.FRESH_S: the episode's acts refused (waits.waited) until its next observation is sent,
        so none is answered from that one - and those held for the act while no worker was there are left out rather
        than sent behind it, but of an episode that goes on with each of them (StreamLink.goes_on), which one left out
        would end, and of one no act of which was answered yet (_still_begins). What the act raises:
        waited(), or `raised` where the act has a truer word for what held it (a worker this machine's network never
        reached), the acts after it told waited() all the same.
        `held_by`: what held it - None, a worker coming up; "answer", no answer came, or a late one; "network", this
        machine's network (its worker's port never reached); "worker", its worker (busy, going away, its copy stuck);
        "platform", its lease's renewal; "away", its picture kept for it while the robot had no connection to its worker
        (DirectConnection.post); "robot", the robot, which waited by its own code before it asked (waits._RobotsWaits) -
        said in its words. `said`: its worker's own answer where it did not take the act, or its observations
        (waits.waited). Held by its worker, or by one coming up, once a copy of the policy had stopped under the robot
        (_lose_episode), it is told that first: what it waited for. Of an act its robot let go of, nothing is kept: its
        episode's next act goes on an observation made since."""
        from ..act.waits import waited

        if getattr(self._acting, "let_go", False):
            return raised if raised is not None else waited(waited_s, age_s, 0, held_by=held_by, said=said, up=up)
        with self._lock:
            n = max(0, self._numbers.get(episode_id, 0) - 1)
            goes_on = getattr(self._worker, "goes_on", False) or self._still_begins(episode_id)
            held = None if goes_on else self._held.get(episode_id)
            if held:
                self._held[episode_id] = [(s, None) for s, _ in held]
            stopped = self._copy_stopped if held_by in (None, "worker") else None
            self._unsent[episode_id] = (n, "waited", "waited", (waited_s, age_s, held_by, stopped, said, up))
        if held:

            _marked.unsent(self, episode_id)
        return raised if raised is not None else waited(waited_s, age_s, n, held_by=held_by, said=said,
                                                        stopped=stopped, up=up)

    def arm_raised(self, episode_id: str, exc: BaseException) -> None:
        """The robot's arm raised converting what it handed observe() (connect(arm=): its observation(raw)), `exc`: the
        episode's acts refused (_raise_unsent) until its next observation is sent, as an observation that was not sent
        is - none is answered from the one before it, which the robot no longer sees."""
        why = f"the arm's observation() raised {type(exc).__name__}: {exc}"[:300]
        self._refuse(episode_id, why, self._numbers.get(episode_id, 0), here=True, retry="observation")

    def _note_refusals(self) -> None:
        """What its worker refused for good of the robot's observations since this was last asked
        (ObserveStream.refusals), kept by the caller's episode (_refuse)."""
        with self._lock:
            refused = self._stream.refusals() if self._stream is not None else {}
            for wid, (first, last, why) in refused.items():
                self._refuse(self._caller_of(wid), why, first, last)

    def _caller_of(self, wid: Optional[str]) -> Optional[str]:
        """The caller's id of the episode its worker knows as `wid` (under self._lock)."""
        if wid == self._worker_episode:
            return self._caller_episode
        return next((e for e, ids in self._aliases.items() if wid in ids), wid)

    def _raise_refused_by(self, episode_id: str, sent: dict) -> None:
        """_raise_refused once an act (its body as `sent`) is answered: each observation before it known to be taken or
        refused first, so none refused is told after the answer it came before. Their worker says so with that answer:
        an act takes no longer for it. Never for one not sent while the act was on its way (_raise_unsent): its robot
        made it after it asked."""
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

    def newest_refused(self, episode_id: str) -> Optional[str]:
        """Why observe() refused the newest observation of the caller's episode, where that is what waits to go up
        already (details.reason "backlog"); None else."""
        with self._lock:
            _, why, _, _ = self._unsent.get(episode_id) or (0, "", False, None)
        return why if why.startswith(NOT_SENT) else None

    def held_to(self) -> Optional[tuple]:
        """Of a robot that observes as its acts wait, each of which goes behind all that waits to go up, which is held
        to less for it (video_line.HELD_S): how old what an act goes on may be, as it says
        (connect(max_observation_age_s=)), None where it does not, and what its policy takes of that, by its last act.
        None of one that observes between its acts alone: each of those waits till all of it is up, and none is made
        meanwhile. None till its program went on observing after observe() refused it one.
        WHY not from the first: a program that catches nothing there ends with that one, or its camera's thread does and
        no act of it is answered any more - for a few seconds of slow Wi-Fi."""
        return (self.oldest_s, self._called_s) if self.observes_beside and self._outlived else None

    def awaits_next(self, episode_id: str) -> bool:
        """Whether an act of the caller's episode goes on the next observation observe() takes (_wait_for_next): the
        newest refused for what waits, of a robot held to less for it (held_to), its camera going on. Or on one that is
        taken just now, numbered with when it was handed over not kept yet (observe): judged by the time of the one before
        it, seconds old where all since were refused, the act would be told that its robot's own code took them.
        Not one refused for what its server keeps (_refuse_past_kept), of a robot that does not say how long an act may
        wait: that may be a network out, which the act says at once."""
        if (self.held_to() is None or time.monotonic() - self._told_at >= _NEXT_S
                or self.oldest_s is None and not self._paced):
            return False
        with self._lock:
            kept = (self._seen_at.get(episode_id) or (-1,))[0]
            return (self.newest_refused(episode_id) is not None
                    or episode_id not in self._unsent and self._numbers.get(episode_id, 0) - 1 > kept)

    def newest_at(self, episode_id: str) -> Optional[float]:
        """When the newest observation taken of the caller's episode was handed over: None for none."""
        with self._lock:
            seen = self._seen_at.get(episode_id)
        return seen[1] if seen is not None else None

    def _wait_for_next(self, episode_id: Optional[str], metrics: Any) -> None:
        """An act asked for as observe() had refused the newest observation of its episode for what waits, of a robot
        held to less (held_to): the next one taken, which that act then goes on, waited for - till its robot waits no
        longer (`metrics.let_go`: oldest._Age.over), or, of one that says nothing, as long as a picture may be old; and
        never longer than an act may take, where that says so (connect(timeout_s=)).
        WHY: on a line slower than its camera most are refused, one after another, and as many acts would raise that one
        was not sent, with the next going up a moment later."""
        if episode_id is None or metrics is None:
            return

        most_s = _fresh_s() if self.oldest_s is None else self.oldest_s + 1.0
        until = time.monotonic() + min(most_s, self._own_timeout_s or most_s)
        with self._lock:
            while (self.awaits_next(episode_id) and not (metrics.let_go or self._ending or self._closed)
                   and time.monotonic() < until):
                self._connected.wait(0.05)

    def _raise_unsent(self, episode_id: Optional[str], *, connected: bool) -> None:
        """Raise where the newest observation of the caller's episode was not sent (_refuse's `here`), its act asked for:
        InvalidRequest for one refused for what it holds, before the act connects - no worker starts for an act that is
        not sent - and, once `connected`, Unavailable for one its connection kept back: a connect that still fails says
        why itself."""
        with self._lock:
            unsent = self._unsent.get(episode_id) if episode_id is not None else None
        if unsent is None or (unsent[2] and not connected):
            return
        n, why, retry, after_wait = unsent
        if after_wait is not None:


            from ..act.waits import waited

            waited_s, age_s, held_by, stopped, said, up = (*after_wait, None, None, None, None)[:6]
            error = waited(waited_s, age_s, n, held_by=held_by, stopped=stopped, said=said, up=up)

            raise self.behind_what(error) if held_by == "answer" else error
        said = (f"observation {n} of this episode was {'not sent' if retry else 'refused'} ({why}), so its acts are not "
                "answered: each would be answered from an older observation")


        details = {"reason": retry or "observation", "observation": n}
        if retry:
            raise Unavailable(said, code="unavailable", retryable=True, details=details,
                              hint="observe() again, then act()")
        raise InvalidRequest(said, status=400, code="invalid_request", details=details,
                             hint="observe() one without what was refused, or end_episode()")


def _fresh_s(stands: bool = False) -> float:
    """waits.FRESH_S - or, of a robot whose loop `stands`, its last act not answered, waits.NEW_S - as it is now (a test
    sets it), read where it is used: sequence_ai.act imports this package."""
    from ..act import waits

    return min(waits.NEW_S, waits.FRESH_S) if stands else waits.FRESH_S


def _called_s(answer: Any) -> float:
    """How long its policy held the act `answer` is of, as its worker says: its call, and its wait for a copy or a
    batch."""
    perf = answer.get("perf") if isinstance(answer, dict) else None
    took = [perf.get(k) for k in ("inference_ms", "queue_wait_ms", "batch_wait_ms")] if isinstance(perf, dict) else ()
    return sum(ms for ms in took if isinstance(ms, (int, float))) / 1000.0


def _no_room_at_all(exc: Optional[BaseException]) -> bool:
    """Whether `exc` is a server's word that it has no room for any robot's more (429: waits._NO_ROOM_AT_ALL)."""
    from ..act import waits

    return getattr(exc, "status", None) == 429 and waits._NO_ROOM_AT_ALL in str(getattr(exc, "message", exc))


def _put(stream: Any, episode: str, held: list) -> None:
    """The observations held while no worker was there handed to the stream to one - (number, frame) -, and of those left
    out meanwhile - (number, None), or (numbers, None): _Held - that they are."""
    with stream.together():
        for s, f in held:
            if f is None:
                stream.leave_out(episode, s if isinstance(s, range) else [s])
            else:
                stream.put(episode, s, f)


def _skips_first(ref: "weakref.ref") -> Any:
    """What an act meets as it goes on a stream (worker_transport.skips_first), where what its robot made while the network
    was out is not read (_note_out), or its worker said that its episode is lost there (ObserveStream.lost_there): lost,
    as its worker would say of it once told what was left out, so it goes again at once in the one that begins from the
    newest observation (DirectConnection._lose_episode). None else.
    WHY not left for its worker to say again: one started again since then never heard of the episode, and waits for
    observations of it that go nowhere any more."""
    from .direct_episode import _EPISODE_LOST, _SKIPPED

    def first() -> Optional[Conflict]:
        conn = ref()
        stream = conn._stream if conn is not None else None
        why = _SKIPPED if conn is not None and conn._skips_from is not None else (
            stream.lost_there(conn._worker_episode) if stream is not None else None)
        return None if why is None else Conflict("what this robot made while it was away is not sent", status=409,
                                                 details={"reason": _EPISODE_LOST, "cause": why})
    return first


def _frames_first(ref: "weakref.ref", picked: Any) -> Any:
    """What an act waits for before it goes (worker_transport.frames_first): the observation of its episode kept back
    sent, then each of them queued on the robot's stream (ObserveStream.picked). Whether it still goes: not where its
    episode ended meanwhile. The connection held weakly: its worker holds this."""
    def first(episode: Optional[str], timeout_s: float) -> bool:
        conn, begins = ref(), False
        if conn is not None:
            conn._kept_first(episode)
            with conn._lock:
                begins = conn._still_begins(conn._caller_of(episode)) or conn.held_to() is not None
        del conn
        picked(episode, timeout_s, begins)
        conn = ref()
        if conn is None:
            return True
        with conn._lock:
            return conn._caller_of(episode) not in conn._over
    return first


def _passed_by(ref: "weakref.ref", worker: Any) -> Any:
    """Whether an observation of an episode (its worker's id of it), given to the robot's stream at `handed`, is no
    act's any more where each reads the latest alone: left out there with none newer behind it (ObserveStream._newest).
    - One that an act waits for (goes_till) - its own, or the latest handed over behind that - goes as long as its act
      does. It is left out where the connection to `worker` opened too late for that act (StreamLink.passed_by), and the
      next act that asks for it is told so (_nothing_to_go_on).
    - One that no act waits for goes all the same: a robot that a person moves asks for none for minutes, and is seen by
      its observations alone. It is left out for a newer one made since, where it is from before that connection opened:
      the newest its robot made always goes.
    WHY an act's own goes with a newer one made: that may be kept back till the line is clear (_keep_back). A server
    gone for 8.5 s, and there again a second before its robot's posts went on: the act's picture was left out for one
    kept back, and the act was told that none newer came (409 observation_left_out) - no error a robot's loop waits out.
    With no lock taken: the stream asks under its own."""
    def passed_by(episode: str, number: int, handed: float) -> bool:
        conn = ref()
        if conn is None:
            return False
        if getattr(worker, "passed_by", None) == (episode, number):
            conn._passed = (episode, number)
            return True
        since, goes = getattr(worker, "streams_since", 0.0), getattr(worker, "goes_till", None)
        if goes is not None and goes[1] == episode and goes[2] <= number and since <= goes[0]:
            return False
        newest = conn._numbers.get(conn._caller_episode if episode == conn._worker_episode else episode, 0) - 1
        return number < newest and handed < since
    return passed_by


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
