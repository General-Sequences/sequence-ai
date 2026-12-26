"""
A DirectConnection's episodes, mixed into it (_Episodes): the caller's episode id mapped to the one its worker sees
(_apply_episode) - a new one when a reconnect moved the robot or the copy that held it stopped (_rotate_episode,
_lose_episode) - its end told to the worker, where a move the platform asked for happens (end_episode), and to the one
the robot goes on from (_over_there), and the session's parameters taking effect at its boundaries. The connection, its
worker and its lock are DirectConnection's (direct.py), whose move-notice words these read.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from typing import Optional

from ..errors import Unavailable
from . import marked_observe as _marked
from .direct_observe import _SEEN_KEPT
from .notice_words import _ready
from .warn import warn
from .worker_transport import _EPISODE_END_S, _episode_ended, _WorkerTransport






_COPY_STOPPED = frozenset({"gpu_out_of_memory", "host_out_of_memory", "crashed", "hung"})
_EPISODE_LOST = "episode_lost"



_BATCH_FAILED = "batch_failed"
_STATE_GONE = _COPY_STOPPED | {_BATCH_FAILED}


_NOT_SAVED = "not_saved"


_OBSERVATION_LOST = "observation_lost"

_PLACE_GIVEN = {"idle": "it had no act for so long that its copy of the policy went to another episode",
                "replaced": "a newer episode of this robot took its copy of the policy, with no other free"}



_MOVE_HOLD_S = 15.0



_ONTO_STANDBY = "its standby copy: the copy it was on"
_ONTO_ANOTHER = "another worker: the one it was on"


_CARRY_ASK_S = 3.0




_CARRY_WAIT_S = 8.0
_CARRY_ASK_EVERY_S = 0.25
_MOVE_HOLD_GRACE_S = 5.0
_MOVE_HOLD_ASK_S = 1.0


def _hold_s(notice: Optional[dict]) -> Optional[float]:
    """How long a robot waits at its episode boundary for a worker with room coming up, as its move notice says how
    soon (`up_in_s`): that and _MOVE_HOLD_GRACE_S when it is within _MOVE_HOLD_S, else None - no hold."""
    up = notice.get("up_in_s") if isinstance(notice, dict) else None
    if not isinstance(up, (int, float)) or isinstance(up, bool) or not 0 <= up <= _MOVE_HOLD_S:
        return None
    return float(up) + _MOVE_HOLD_GRACE_S


class _Episodes:
    """DirectConnection's episodes (the module's docstring)."""

    def end_episode(self, episode_id: str) -> Optional[str]:
        """The robot's episode is over: the worker frees its state now (a stateful policy's @seq.on_episode runs
        and its replica returns to the pool) instead of after its TTL with no act. Never raises. Returns the id its
        worker ended: the one it went on under after a reset (_rotate_episode), its policy's episode.id. When the
        platform asked the robot to move (its worker is leaving), this boundary is where it does: the next episode
        starts on a worker already up - the one started beside the worker it leaves - and nothing is cut, nor waited for
        where the robot is connected there already (_move_ahead). The worker
        it leaves is told the episode ended while the move's connect goes, not before it; kept on that worker after
        all, its next episode starts once the worker has been told, as with no move."""
        with self._lock:
            worker = None if self._closed else self._worker
            wid = self._worker_episode if episode_id == self._caller_episode else episode_id
            self._episode_open = False
            if episode_id == self._caller_episode:
                self._drop_resumed()
            self._settle_params()
            self._over[episode_id] = None
            while len(self._over) > _SEEN_KEPT:
                self._over.popitem(last=False)

            self._numbers.pop(episode_id, None)
            self._held.pop(episode_id, None)
            self._away_from.pop(episode_id, None)
            self._last_seen.pop(episode_id, None)
            self._seen_at.pop(episode_id, None)
            self._tables.pop(episode_id, None)
            self._drop_kept_back(episode_id)
            self._ended_turn(episode_id)
            if self._stream is not None and wid:
                self._stream.end(wid)
            self._unread.pop(episode_id, None)
            self._unsent.pop(episode_id, None)
            moving = worker is not None and self._rotate is not None and _ready(self._rotate)
        told = None
        if worker is not None and wid:
            if moving:
                told = worker.end_episode_behind(wid)
            else:
                worker.post_episode_end(wid)
        try:
            if moving and self._move_ahead() is not None:
                return wid
            with self._lock:
                if self._rotate is None or self._closed or self._worker is None:
                    return wid
                hold = None if _ready(self._rotate) else _hold_s(self._rotate)
                if not _ready(self._rotate) and hold is None:



                    return wid
            if hold is not None and not self._room_within(hold):
                return wid
            with self._lock:
                self._await_connecting()
                if self._rotate is None or self._closed or self._worker is None or not _ready(self._rotate):
                    return wid

                self._caller_episode = self._worker_episode = None
                try:
                    self._connect(renew=False, move=True)
                except Unavailable:



                    if self._worker is not None:
                        self._worker.gone, self._dialable = True, None
                except Exception:
                    pass
        finally:
            if told is not None:
                with self._lock:
                    stays = self._worker is worker and not worker.gone
                if stays:



                    told.join(2 * _EPISODE_END_S)
        return wid

    def end_open(self, until: float) -> list:
        """Its program ends without close() (seat.end_open): the end of each episode it has open queued on the robot's
        stream, its observations not yet sent dropped - what is set as each is answered (worker_link.end_episodes). Never
        raises; none past `until` (monotonic) with its lock held elsewhere, with no stream open, or in a process forked
        from the one that connected, whose stream it is."""
        if os.getpid() != self._hold.pid or not self._lock.acquire(timeout=max(0.0, until - time.monotonic())):
            return []
        try:
            ending, worker, self._episode_open = self._open_episodes(), self._worker, False
            if worker is None or not ending:
                return []
            for episode in ending if self._stream is not None else ():
                self._stream.end(episode)
            return worker.end_episodes(ending)
        finally:
            self._lock.release()

    def _room_within(self, hold_s: float) -> bool:
        """At an episode boundary, told a worker with room for this robot is coming up soon (_hold_s): ask the platform
        every _MOVE_HOLD_ASK_S, for up to `hold_s`, whether a move would take it off its worker now - True once one would,
        and the move is made then. False when the hold runs out, its seat went or the connection closed: the next
        episode starts on the worker it is on, as with no hold, and it moves at a later boundary. Said once a hold, on
        stderr, as the move's notice is."""
        print(f"[sequences] {self._model}: the worker it moves to is coming up; the next episode waits up to "
              f"{hold_s:.0f} s for it", file=sys.stderr, flush=True)
        end = time.monotonic() + hold_s
        while True:
            said = self._keep_seat()
            with self._lock:
                if self._closed or said == "gone":
                    return False
                if _ready(self._rotate):
                    return True
            left = end - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(_MOVE_HOLD_ASK_S, left))

    def _told_ahead(self) -> bool:
        """Whether the robot is told to move by a platform that names the worker it goes to before it goes (its notice's
        `ahead`): asked for behind its acts, that worker is connected to as it is named (_take_standby)."""
        return _ready(self._rotate) and self._rotate.get("ahead") is True

    def _failover(self) -> Optional[_WorkerTransport]:
        """The standby an act goes to once the worker it was on fails: not one the robot is only to move to, between
        its episodes - where its worker is there still, the platform keeps its episode on it."""
        return self._standby if self._standby_spare else None

    def _move_ahead(self) -> Optional[bool]:
        """Between episodes, told to move and which worker to (_told_ahead): the robot goes there on the connection open
        already, the platform told behind its acts (_report_switch), and the one it leaves is closed once its seat
        followed (_left). True where it went. False where it plays its next episode where it is, with nothing waited
        for: that worker is not named or reached yet, or does not answer - asked as the robot would go, so it goes to
        none that stopped while it waited; another is asked for at the next beat - or its seat was moved already, and
        its next act goes there (_take_moved). None where the platform is to be asked for the move here, as ever: it
        names no worker ahead, or had none to name."""
        from .direct import _SWITCH_ASK_S

        with self._lock:
            if self._closed or self._worker is None or not self._told_ahead() or self._names_none:
                return None
            if self._moved is not None:
                return False
            standby = self._standby if self._standby_moves else None
            if standby is None:
                return False if self._renewing or self._standby_ask_at is not None else None
            if not standby._stream_opening.is_set():
                return False
        answers = standby.streaming and standby.alive(timeout_s=_SWITCH_ASK_S)
        with self._lock:
            if (self._closed or self._standby is not standby or self._episode_open or self._moved is not None
                    or not self._told_ahead()):
                return False
            if not answers:
                self._drop_standby()
                return False
            there, notice = self._open_episodes(), self._rotate
            left = self._onto_standby()
            self._caller_episode = self._worker_episode = None
            self._rotate = self._lost_why = None
            _marked.force(self)
            self._left = (left, notice, self._over_there(left, there))
        threading.Thread(target=self._report_switch, daemon=True, name="seq-moved").start()
        return True

    def _over_there(self, left: _WorkerTransport, episodes: list) -> list:
        """`left`, the worker the robot has just gone on from, told that `episodes` are over, the robot waiting for
        nothing of it: what it had open there (_open_episodes, read before it went), the next episode too where a camera
        that goes on between two sent its first pictures there. None of them is sent there any more, which would begin it
        there again: what the stream to `left` holds goes to the worker it goes on at - `left` anew, where it is sent
        back, behind their end (_stream_for). What is set as each end is answered. Not told: a worker not reached now;
        nor of an episode that goes on under its id where its state is saved, as the platform deletes all that is saved
        under it, the next worker's too, or where the robot goes by several lines, as each carries the end and the
        slowest may bring it once the robot is back. Under _lock.
        WHY: nobody else ends an episode there, and a copy that holds one takes no other robot's until it has had no act
        for 300 s: every robot seated there meanwhile is answered no_place."""
        if self._stream is not None and self._stream_to is left:
            self._stream.close()
        kept_by_id = True in (left.resumes, self._worker.resumes) or len(self._uplinks()) > 1
        goes_on = self._open_episodes() if kept_by_id else ()
        return left.end_episodes([episode for episode in episodes if episode not in goes_on], on_way=True)

    def _ended_first(self, told: list) -> None:
        """Sent back to the worker it left: until that one answered each end it was `told` (_over_there), waited for as
        long as an end's answer is (post_episode_end), the lock let go meanwhile (_aside), no act of the robot's goes
        there. Under _lock.
        WHY: a worker ends an episode once each act it has is answered, and the act's observations, begun anew there, come
        behind that end: each would wait for the other, 3 s, until the act is turned away."""
        until = time.monotonic() + _EPISODE_END_S
        if all(end.is_set() for end in told):
            return
        with self._aside():
            for end in told:
                while not (end.wait(0.1) or self._closing() or time.monotonic() >= until):
                    pass

    def _drop_left(self) -> None:
        """The worker the robot moved off by itself is gone back to no more: its connection closed. Under _lock."""
        left, self._left = self._left, None
        if left is not None and left[0] is not self._worker:
            left[0].close()

    def _take_params(self, answered: dict) -> None:
        """What the platform answered the session runs with: at once, or — while an episode runs and they differ —
        at its boundary, so one episode never runs on two sets of parameters."""
        if self._episode_open and (answered or None) != self._params:
            self._pending_params = answered
        else:
            self._params, self._pending_params = answered or None, None

    def _settle_params(self) -> None:
        """An episode boundary: parameters a renewal answered during the episode take effect now."""
        if self._pending_params is not None:
            self._params, self._pending_params = self._pending_params or None, None

    def _apply_episode(self, payload: dict) -> None:
        """Remap the caller's episode id to the current worker-side id (in place). Raises for one that has ended
        (_episode_ended)."""
        with self._lock:
            caller = payload.get("episode_id")
            if caller is None:
                return
            if caller in self._over:
                raise _episode_ended()
            if caller != self._caller_episode:

                self._drop_resumed()
                self._caller_episode = caller
                self._worker_episode = caller
                self._settle_params()
            self._episode_open = True
            payload["episode_id"] = self._worker_episode

    def _rotate_episode(self, notice: Optional[dict] = None, *, stopped: Optional[str] = None,
                        standby: Optional[str] = None, reached: bool = True) -> Optional[str]:
        """New worker → the episode restarts there; surface it, do not continue silently - with why, when the platform
        had said the robot was to move (`notice`, its `rotate`). `stopped`: the copy of the policy that held it stopped
        (its cause, _COPY_STOPPED), or ended it for a batch that raised (_BATCH_FAILED) or for another episode
        (_PLACE_GIVEN), on the same worker. The new episode is handed none of the old one's observations and counts its
        steps from 0 - the act on its way its first (Window.restart, post) - as the policy's Episode does; a run's counts
        go on. Returns the worker-side id it leaves, None on a stateless path. `standby`: where its act went when the
        worker the robot was on failed, and why, in words (_ONTO_STANDBY or _ONTO_ANOTHER, then why), said once a switch,
        an episode or none. `reached`: whether the robot ever reached the worker it leaves - one it did not kept nothing
        of the episode, and nothing is said."""
        self._drop_resumed()
        if self._caller_episode is None:
            if standby is not None:
                warn(f"this robot's act went to {standby}")
            return None
        self._note_refusals()
        left, begun = self._worker_episode, self._begun()
        self._worker_episode = uuid.uuid4().hex
        self._aliases.setdefault(self._caller_episode, []).append(self._worker_episode)
        self.episode_resets += 1
        let_go, made = None, ()




        first, last = self._away_from.pop(self._caller_episode, None) or (None, None)
        if first is None and stopped is None and self._stream is not None and left:
            first, last = self._stream.waits_from(left), self._numbers.get(self._caller_episode, 0) - 1
        if not getattr(self._worker, "reads_each", False):
            first = None
        if self._stream is not None and left:
            let_go = self._stream.let_go(left)
            if first is not None and stopped is None and not reached:
                made = self._stream.made_since(left, first)
            self._stream.end(left)
        if self._caller_episode in self._numbers:
            self._number_anew(self._caller_episode, left or "", made)

        out = 0 if first is None else last + 1 - first - max(1, self._numbers.get(self._caller_episode, 0))
        left_out = (f"; {out} observation{'s' if out > 1 else ''} made while its worker could not be reached "
                    f"{'are' if out > 1 else 'is'} left out, {first}{f' to {first + out - 1}' if out > 1 else ''} as "
                    "observe() numbered them" if out > 0 else "")
        if standby is not None:
            warn(f"this robot's act went to {standby}; its episode goes on there as a new one, and what the policy kept "
                 f"of the last one did not carry over{left_out}")
            return left
        if stopped == _NOT_SAVED:
            warn("episode was reset: the server it is on has none of what the policy kept of it - the server was "
                 "started again, or could not read the episode back - so the robot goes on in a new episode, its "
                 f"newest observation the first{left_out}")
            return left
        if stopped == _OBSERVATION_LOST:
            which = ("one of its observations did not reach its policy" if let_go is None else
                     f"{let_go[2]} of its observations, from {let_go[0]} to {let_go[1]}, were let go of while no server "
                     "took any")
            warn(f"episode was reset: {which}, and its policy reads every one; the robot goes on in a new episode, its "
                 f"newest observation the first{left_out}")
            return left
        if stopped == _BATCH_FAILED:
            warn("episode was reset: a batch it was in failed, so what the policy kept of it may be half changed and was "
                 f"given up; the robot goes on in a new episode{left_out}")
            return left
        if stopped is not None:
            why = _PLACE_GIVEN.get(stopped) or f"the copy of the policy that held it stopped ({stopped})"
            warn(f"episode was reset: {why}; its next act starts a new episode, and what the policy kept of this one did "
                 f"not carry over{left_out}")
            return left
        if not (begun and reached or left_out):
            return left
        from .direct import _moving_words
        why = f" ({_moving_words(notice, moved=True)})" if notice else ""
        warn("episode was reset after a reconnect to a new worker" + why + "; what the policy kept of this episode "
             f"on the previous worker did not carry over{left_out}")
        return left

    def _begun(self) -> bool:
        """Whether the worker the robot is on may keep something of its episode: an act of it was answered, or it was
        handed observations before the newest, which goes to the next worker again. Not one that is over, nor one whose
        first act is still on its way. Under _lock."""
        seen = self._numbers.get(self._caller_episode, 0)
        return seen > 1 or (self._acted_in == self._worker_episode if seen else self._episode_open)

    def _resumes_on(self, standby: "_WorkerTransport") -> bool:
        """Whether the robot's episode goes on under its id on `standby`: its worker said, on an answer, that it reads an
        episode's state back (RESUME_FORMAT) - one that has not, or reads none (a policy that takes no stream), starts
        it anew."""
        return standby.resumes is True and self._caller_episode is not None

    def _resume_episode(self, standby: "_WorkerTransport", why: str, onto: str = _ONTO_STANDBY) -> None:
        """The robot's act went to its standby copy (_switch) - or to another worker its reconnect reached (`onto`,
        _carries_on) - which reads its episode back from its state as saved, at most 2 s before: the episode goes on
        there under the same id. The observations kept go to it again first - a stream to it posts what this one kept -
        and it takes those after that state. Each post and act of it there says it switched (SWITCHED_HEADER) - read
        back even from its 0, its every frame kept - until one is answered, and then it is said, once
        (_resumed_answered): one that read back less than is kept starts the episode anew instead, said so
        (_rotate_episode) - one word a switch, and a true one. Under _lock."""
        standby.switched = self._worker_episode
        self._resumed = (f"{onto} {why}", standby)

    def _carries_on(self, old: "_WorkerTransport", new: "_WorkerTransport", why: Optional[str]) -> bool:
        """Whether the robot's episode may go on under its id on `new`, the worker its reconnect through the platform
        reached once the one it was on (`old`) failed mid-episode (`why`, _reconnect's words): `old` said it reads an
        episode back - a worker whose robots may carry their episodes on, a spot machine's or one beside it, which saves
        them as they go - and so does `new`, asked again until it says so for _CARRY_WAIT_S (its checkpoint form comes with
        its first log post's answer, a moment after it is up), before the robot is on it, the lock let go meanwhile
        (_aside). The robot's posts and act there then say it switched (_resume_episode), as on a standby; a worker that
        has nothing saved of it answers the act episode_lost, and it goes on as a new one then (_lose_episode). Else a
        new episode at once (_rotate_episode). Under _lock.
        WHY: a spot machine its cloud takes back leaves its robots no standby unless the deployment keeps spare workers -
        the worker each goes on to is one started cold."""
        def goes_on() -> bool:
            return self._begun() and self._worker is old and not self._closing()

        if why is None or old.resumes is not True:
            return False
        until = time.monotonic() + _CARRY_WAIT_S
        with self._aside():
            while new.resumes is not True and not new.gone and goes_on():

                if not new.alive(timeout_s=_CARRY_ASK_S) or new.resumes is True:
                    break
                left = until - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(_CARRY_ASK_EVERY_S, left))
        return goes_on() and self._resumes_on(new)

    def _resumed_answered(self) -> None:
        """An act answered on the worker the robot's episode went on on (_resume_episode): said once."""
        with self._lock:
            went = self._drop_resumed()
        if went is not None:
            warn(f"this robot's act went to {went}; its episode goes on there from its state as saved, at most 2 s "
                 "before")

    def _drop_resumed(self) -> Optional[str]:
        """The robot's episode is no longer one going on on a worker that reads it back (_resume_episode) - an act of it
        answered there, a new episode, its end: where it went and why its worker failed, in words, else None - and its
        posts and acts say nothing of a switch from here: a new episode under the same name ("ep-1" each time) is never
        read back as the last. Under _lock."""
        if self._resumed is None:
            return None
        (went, standby), self._resumed = self._resumed, None
        standby.switched = None
        return went

    def _lose_episode(self, worker: "_WorkerTransport", cause: Optional[str]) -> None:
        """The copy that held the caller's episode stopped, or ended it for a batch that raised (_STATE_GONE): a new
        worker-side episode, said with the cause (_rotate_episode), and the one it leaves ended on the worker - its lost
        mark cleared, nothing else to free - so the act goes again under the new id. Best effort: an end that does not
        arrive leaves the mark to run out."""
        with self._lock:

            self._copy_stopped = cause if cause in _STATE_GONE else None
            left = self._rotate_episode(stopped=cause or "unknown cause")
        if left:
            worker.post_episode_end(left)
