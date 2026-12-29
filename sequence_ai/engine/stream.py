# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Each episode's observation stream on the server: every observation a robot made, sent as it was made (POST /observe),
kept here until it goes on to its policy. The same code serves a robot on a GPU of your own (serve()) and on the hosted
platform.

    store = StreamStore()
    through = store.put(episode_id, [(seq, inputs), ...], skipped, size)       # a post: how far the episode is whole
    await store.forward(episode_id, observe)                                   # each whole frame on, in order
    await store.before(episode_id, n)                                          # an act after n observations

In one sentence: a post's frames are kept by episode, in order of their numbers, and answered with how far the episode
is whole (`through`) → each goes on to the copy of the policy that serves its episode in order as it comes (`forward`) →
an act, which says how many came before it (seq), waits until every one of them went, STREAM_WAIT_S at most (`before`) →
one that never comes refuses the act (409 frames_missing, details.from: the first missing, which the robot sends again
from), and counts as left out once its robot shows that it keeps it no more (_lost); where its robot left out the
newest, the act waits for a newer one (409 observation_left_out where none comes) - as one whose copy left the newest
out, its video following a gap in its stream, waits for the next it reads; one that failed - refused, unreadable, or
never handed over - refuses every act of its episode until its robot ends it (`fail`, EpisodeFailed), and where the
policy reads every observation (`every`: it has an observe function), so does one its robot left out, as its policy
never sees it; an episode past what a server keeps refuses the post (413 frames_over_limit) - but for a post that may
shed (`put`'s shed: a robot a person drives, whose policy is reading nothing), which lets the episode's oldest unread
observations go in its place, so the picture its operators watch and what its recorders keep go on.
An observation whose large arrays, bytes and text came as references to blocks (sequence_ai.base.codec.blocks: a post's
blocks, kept by episode) is turned back as its turn comes, in order, before anything reads it - what each episode holds
counted as its robot counts it (blocks.Retention) - and one naming a block this server does not hold refuses its
episode's next act at once, from it (409 frames_missing): its robot sends it again with every block.

WHY on the server's event loop: the act and the posts of one episode meet here whichever copy serves it, and the
server's requests all run on this one loop, so nothing here takes a lock.
WHY an episode is whole from the first frame it is sent: a robot moved to this server sends what it kept since its last
served act, not the episode from 0 - what came before went to its policy on the server it left.
WHY a failed episode answers no act: an act is answered from what its policy read, so one answered after an observation
it did not read is answered from what the robot saw before it - and the robot moves on what it no longer sees. WHY here,
where every act and every observation of an episode meets, whichever policy serves it, and WHY nothing but its robot's
end ends that (engine.failed): its record goes when the episode is idle, its copy or its server's place for it may go,
and none of those may let the same episode go on.
WHY a number its robot gave out may never come: sequence-ai to 0.78.0 lost an observation handed over as an act of
another thread's connected again, its number given out and the observation nowhere. A robot runs the version it was
built with, so its server goes past that number: each act of the episode would be refused for it, to its end. WHY by
what its robot sends and asks, never by how long it did not come: an observation held on a network that drops comes
late, and the episode of a policy that reads each would end for it.
WHY an act waits past its own number where its robot left out the newest observation before it: one a newer observation
stood behind is left out for that one, and one a server had no room for is left out with none to follow - either way
the copy's newest is from before what the robot saw. WHY a second at most, and then an error no client tries again: a
robot that observes while it acts has sent a newer one by then, and one that observes only between its acts sends none
while it waits - an older client tries a busy act (429) again for 30 s, and never the observation.

The robot's side is sequence_ai/_core/observe_stream.py: it numbers each observation, keeps several posts on their way,
and sends again from what an act's refusal names.
"""
from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable

from sequence_ai.base.codec import blocks as blocks_codec
from sequence_ai.base.constants.limits import (
    MAX_STREAM_BYTES,
    MAX_STREAM_FRAMES,
    MAX_WORKER_BLOCK_BYTES,
    MAX_WORKER_STREAM_BYTES,
    STREAM_WAIT_S,
)

from .failed import LET_GO, SAID, FailedEpisodes

__all__ = ["Deferred", "EpisodeFailed", "OBSERVATION_LEFT_OUT", "OBSERVATION_LOST", "StreamError", "StreamStore"]

_SAID_MOST = 1000          # the most kept of why an episode failed: what its acts are told, never what raised it
# how long an act whose robot left out the newest observation before it waits for a newer one, from its robot's latest
_NEWER_S = 1.0
# why that act is refused where none came (409, details.reason), details.observation naming the one left out
OBSERVATION_LEFT_OUT = "observation_left_out"
# why an episode was lost (409 episode_lost, details.cause) where one of its observations never reached its policy
OBSERVATION_LOST = "observation_lost"


class StreamError(Exception):
    """A post or an act the stream refuses: `missing` (409 frames_missing, from `first`), `busy` (every observation
    before the act is here and no copy has taken them yet - _busy says why - or this server has no room for its robot's
    newest yet), `left_out` (409 observation_left_out: its robot left out the newest before it, `first`, and sent none
    since) or over a limit (413)."""

    def __init__(self, message: str, *, missing: bool = False, first: int | None = None, busy: bool = False,
                 no_place: bool = False, left_out: bool = False) -> None:
        super().__init__(message)
        self.missing, self.first, self.busy, self.no_place = missing, first, busy, no_place
        self.left_out = left_out


class EpisodeFailed(Exception):
    """An act refused because an observation of its episode failed (StreamStore.fail), as each of its acts is until its
    robot ends the episode. Whose it is, `kind`, says what the act is answered: "inputs", its robot's to put right (400,
    `reason`); "policy", what the policy's own code raised on it (500); "lost", one that never reached the policy, whose
    copy would answer from before it (409 episode_lost, its `cause`: the robot's client starts another episode)."""

    def __init__(self, episode_id: str, message: str, *, kind: str = "lost", reason: str | None = None,
                 cause: str = OBSERVATION_LOST) -> None:
        super().__init__(message)
        self.episode_id, self.kind, self.reason, self.cause = episode_id, kind, reason, cause


def _busy(episode_id: str, ep: "_Episode") -> "StreamError":
    """An act whose observations are all here and not yet taken by its copy: busy, which its robot waits out - saying
    why: no copy here takes the episode yet (its frames deferred: Deferred's words), its first ones are still on their
    way to one, else its copy is still in an earlier call."""
    if ep.deferred:
        return StreamError(f"the observations before this act are here, but no copy of the policy here can take "
                           f"episode {episode_id} yet: {ep.deferred}", busy=True, no_place=ep.deferred_no_place)
    if ep.forwarding and ep.handed is None:
        # a server still finding it a copy and a copy reading its first observations look the same from here, and
        # "starting" is true of both. act/waits.py finds this case by these words (_EPISODE_STARTING)
        return StreamError("the observations before this act are here, and this server is still starting episode "
                           f"{episode_id} on a copy of the policy; try again in a moment", busy=True)
    return StreamError(f"the copy of the policy serving episode {episode_id} is still busy with an earlier call; the "
                       "observations before this act are here", busy=True)


class Deferred(Exception):
    """An episode's frames its copy cannot take yet - its server still starting, no copy with room for the episode yet:
    they stay, and go again in a moment (StreamStore.forward), never the end of the episode's stream. `no_place`: no
    copy here will take the episode at all (the server is full for it), not a copy busy for a moment - its act is
    answered no_place, which sends its robot to a server with room, not copy_busy, which waits."""

    def __init__(self, message: str, *, no_place: bool = False) -> None:
        super().__init__(message)
        self.no_place = no_place


# How soon frames a copy could not take yet go again (Deferred): soon, then less often, while their episode is here.
_DEFERRED_FIRST_S, _DEFERRED_MAX_S = 0.05, 0.5


class _Episode:
    __slots__ = ("frames", "skipped", "through", "began", "holds", "bytes", "used", "arrived", "asked", "forwarded",
                 "handed", "forwarding", "heard", "unkept", "gap", "deferred", "deferred_no_place", "blocks",
                 "block_bytes", "retention", "missing", "fresh", "pins", "told", "again", "passed", "turned",
                 "lost", "observe", "posted", "shed")

    def __init__(self, now: float) -> None:
        self.frames: dict[int, tuple[object, int]] = {}   # seq -> (inputs, the bytes counted for it)
        self.skipped: set[int] = set()
        self.through = -1                 # every number up to this one is here, or skipped
        # the number before the first this server was sent, kept or refused, as those before it went to the policy
        # elsewhere; None before any
        self.began: int | None = None
        # what the state its policy goes on from holds (holds): the newest observation in it, and what its acts are
        # told where this server was first sent one past the next - None: nothing is said of it
        self.holds: tuple[int, str | None, str | None] | None = None
        self.bytes = 0
        self.used = now
        self.arrived = asyncio.Event()    # set at each post, for the act that waits
        self.asked = asyncio.Event()      # set as an act of it comes, for its frames that wait for a copy (forward)
        self.forwarded: int | None = None  # the last number its copy has observed
        # ... or that is in its copy's queue, in order, ahead of any act of the episode that reaches the copy after
        # (forward's `handed`: a copy whose frames go with its batches); None while no copy here has any of the episode
        self.handed: int | None = None
        self.forwarding = False
        # when its robot last posted an observation, kept or not, and why this server had no room for the latest it
        # refused (put) - what an act whose newest observation was left out waits by, and is told (before)
        self.heard = now
        self.unkept: str | None = None
        # the first observation its copy left out, as its video follows a gap in its stream, since it last read one
        # (took): an act after it waits until it reads one again
        self.gap: int | None = None
        # why its frames wait for a copy (Deferred's words: no copy here with room for it yet, its server starting) -
        # None once one took them: what an act waiting for them is told first (_busy)
        self.deferred: str | None = None
        # whether that deferral said no copy here can take the episode at all (the server full for it), not a copy busy
        # for a moment: its act is answered no_place, so its robot goes to a server with room rather than wait out a
        # copy that will not free
        self.deferred_no_place = False
        # its blocks (codec.blocks): each content by id, their bytes, what it holds as its robot counts it, the first
        # observation that named one it does not hold, and the observations turned back since they were last read
        self.blocks: dict[bytes, bytes] = {}
        self.block_bytes = 0
        self.retention = blocks_codec.Retention()
        self.missing: int | None = None
        self.fresh: list[tuple[int, object]] = []
        # each block a post brought, by id: that post's last number, until which it is kept whatever the count says
        self.pins: dict[bytes, int] = {}
        # the next observation, where an act was told that it did not come, where its robot sent again from past it
        # then, and where it last asked for room for one past it; those there was no room for, which their robot keeps
        # and sends again; the last ones it keeps no more (_lost); and its copy's observe, for what waits behind them
        self.told: int | None = None
        self.again: int | None = None
        self.passed: int | None = None
        self.turned: set[int] = set()
        self.lost = range(0)
        self.observe: Callable[..., Awaitable[list]] | None = None
        self.posted = 0                   # its posts' bytes as they came, since an act of it last said them (posted)
        self.shed = 0                     # its observations let go unread, room made for newer ones (put's shed)


def _gone_to(ep: _Episode) -> int:
    """The last number of the episode that went to its copy - observed there, or in its copy's queue ahead of what comes
    after (handed) - a number before what this server began from counting as gone; -1 for none."""
    went = [s for s in (ep.forwarded, ep.handed, ep.began) if s is not None]
    return max(went, default=-1)


def _first_unobserved(ep: _Episode, n: int) -> int | None:
    """The first observation of the episode before `n` its copy has not observed yet (StreamStore.before), or None: the
    one after the last forwarded - a number before what this server began from counting as had. A number its robot said
    it left out (a post's `skipped`: refused 413, dropped from its buffer) is never sent, so counts as had either way -
    else the act would wait for it, and be refused, for good."""
    first = 1 + _gone_to(ep)
    while first < n and first in ep.skipped and first not in ep.frames:
        first += 1
    return first if first < n else None


def _reads_to(ep: _Episode, n: int) -> int:
    """The number an act at `n` waits for every observation before: `n` - or, where its robot left out the newest
    before it, one past the next observation it did not leave out, which the act is answered from."""
    newest = n - 1
    while newest in ep.skipped:
        newest += 1
    return newest + 1


class StreamStore:
    """
    The observations of the episodes a server serves, on their way to their policy (the module's docstring).

    max_frames, max_bytes  what one episode may hold unread: observations, and their bytes
    max_worker_bytes       what the whole server may hold unread
    wait_s                 how long an act waits for the observations before it
    max_worker_block_bytes what the whole server may hold of blocks' contents
    ttl_s                  how long an episode with no post and no act is kept
    every                  whether its policy reads every observation (it has an observe function), not each act's
                           newest alone: one its robot left out then fails its episode (forward)
    """

    def __init__(self, *, max_frames: int = MAX_STREAM_FRAMES, max_bytes: int = MAX_STREAM_BYTES,
                 max_worker_bytes: int = MAX_WORKER_STREAM_BYTES, wait_s: float = STREAM_WAIT_S,
                 max_worker_block_bytes: int = MAX_WORKER_BLOCK_BYTES,
                 ttl_s: float = 300.0, clock: Callable[[], float] = time.monotonic,
                 every: Callable[[], bool] = lambda: False) -> None:
        self._max_frames, self._max_bytes, self._max_worker = max_frames, max_bytes, max_worker_bytes
        self._wait_s, self._ttl_s, self._clock = wait_s, ttl_s, clock
        self._eps: dict[str, _Episode] = {}
        # the episodes an observation of which failed, until their robots end them, each with why as fail() takes it:
        # kept apart from the episodes' records, which go as they are idle
        self._failed = FailedEpisodes()
        self._bytes = 0
        self._block_bytes, self._max_blocks = 0, max_worker_block_bytes
        self._every = every

    def __len__(self) -> int:
        return len(self._eps)

    def __contains__(self, episode_id: object) -> bool:
        """Whether anything of `episode_id` is kept here: a frame or an act of it came, and it neither ended nor
        went."""
        return episode_id in self._eps

    @property
    def bytes(self) -> int:
        """The bytes of observations kept and not yet read, over every episode."""
        return self._bytes

    def put(self, episode_id: str, frames: list[tuple[int, object]], skipped: list[int], size: int,
            blocks: dict[bytes, bytes] | None = None, sent: int = 0, shed: bool = False) -> int:
        """Keep a post's frames - (seq, inputs), in the order the robot made them - the numbers it says it left out, and
        the contents of the blocks it carries (`blocks`, by id); `size`: the post's bytes, counted evenly over its
        frames; `sent`: its bytes as they came, which the episode's next act says (posted). Each frame is turned back as
        the episode is whole up to it (_advance). Returns how far the episode is whole. A number already had (sent
        again, or before what this server began from) is answered, never kept twice - but for one kept and not yet
        turned back, which the robot's sending again replaces (it sends from where its server lacked a block). Refused,
        keeping none of the post, when the episode or the server would hold more than it keeps (StreamError) - but for
        what the episode's policy is waiting for (_awaited) - no act of the episode is answered at all where one of them
        is more than an episode may hold (fail) - or, `shed`, the episode's oldest observations its policy has not read
        let go to make room (_shed): for a robot a person drives, whose policy reads none of them while its operators
        watch every one."""
        self._expire()
        ep = self._eps.get(episode_id)
        if ep is None:
            ep = self._eps[episode_id] = _Episode(self._clock())
        ep.used = self._clock()
        ep.posted += sent
        if frames:
            ep.heard = ep.used
        first = min([s for s, _ in frames] + list(skipped), default=None)
        if ep.began is None and first is not None:
            # whole from the first number this server is sent, though it has no room for it: its robot sends it again
            ep.began = ep.through = first - 1
            self._lacks(episode_id, ep)
        elif (first is not None and ep.told == ep.through + 1 < first and ep.told not in ep.turned
              and (first in ep.frames or first in ep.skipped)):
            # told of it, its robot sends again in order from past it. One there was no room for it keeps: the rest
            # comes right behind that one, before the robot heard. Where the policy reads each, whose episode ends for
            # it, told twice: one that came and was lost on this side is sent again each time
            if self._every() and ep.again != ep.told:
                ep.again, ep.told = ep.told, None
            else:
                self._lost(ep)
        each = size // max(1, len(frames)) if frames else 0
        new = [(s, v) for s, v in frames if s > ep.through and s not in ep.frames and s not in ep.skipped]
        again = [(s, v) for s, v in frames if s > ep.through and s in ep.frames]
        if shed:
            self._shed(ep, len(new), each * len(new))
        awaited = False
        try:
            awaited = self._admitted(episode_id, ep, new, each)
            if blocks:
                self._keep_blocks(episode_id, ep, blocks, [v for _, v in (*new, *again)], awaited)
        except StreamError as exc:
            if frames and each > self._max_bytes:
                # no wait makes room for it: the robot's to put right, as one that does not read is
                which = f"observation {frames[0][0]} was" if len(frames) == 1 else \
                    f"observations {frames[0][0]} to {frames[-1][0]} were"
                self.fail(episode_id, {"reason": "observation", "error":
                                       f"{which} refused: {each} bytes each, more than the {self._max_bytes} a server "
                                       "keeps of an episode's"})
            ep.unkept = str(exc)
            ep.turned = {s for s in (*ep.turned, *(s for s, _ in frames)) if s > ep.through}
            raise
        if blocks:
            # kept until the post's last frame is turned back: its robot carried one again for a later frame of it,
            # counting it no longer held there, which the count drops on the way (_advance)
            last = max((s for s, _ in frames), default=ep.through)
            for bid in blocks:
                ep.pins[bytes(bid)] = max(ep.pins.get(bytes(bid), last), last)
        for s, v in new:
            ep.frames[s] = (v, each)
        for s, v in again:
            ep.frames[s] = (v, ep.frames[s][1])           # the same observation, its bytes counted once
        ep.bytes += each * len(new)
        self._bytes += each * len(new)
        ep.skipped.update(s for s in skipped if s > ep.through and s not in ep.frames)
        if again or blocks:
            ep.missing = None                             # sent again, or blocks came: turned back once more
        self._advance(ep)
        if episode_id in self._failed:
            self._let_go(ep)
        ep.arrived.set()
        return ep.through

    def room(self, episode_id: str, seq: int, size: int) -> bool:
        """Whether `put` has room now for the episode's observation `seq`, one of `size` bytes with the blocks it brings
        (_admitted, the check put makes): what a robot whose post was refused for want of it asks, a few bytes, before
        it sends that observation again. Nothing is held for it, so what comes meanwhile may take the room; but that its
        robot asked keeps the episode here, as its posts do. An episode not here is one that would begin with it."""
        self._expire()
        ep = self._eps.get(episode_id)
        if ep is None:
            ep = _Episode(self._clock())
        ep.used = self._clock()
        began, through = ep.began, ep.through
        if began is not None:
            # it asks behind all it sent, for the first that is not on its way: the next is none it has, but where there
            # was no room for that one, which it may not have heard yet
            ep.passed = through + 1 if seq > through + 1 and through + 1 not in ep.turned else None
        if began is None:
            ep.began = ep.through = seq - 1           # as put begins one
        new = [(seq, None)] if seq > ep.through and seq not in ep.frames and seq not in ep.skipped else []
        try:
            self._admitted(episode_id, ep, new, size)
        except StreamError:
            return False
        finally:
            ep.began, ep.through = began, through
        return True

    def _admitted(self, episode_id: str, ep: _Episode, new: list, each: int) -> bool:
        """StreamError where there is no room for `new`, observations of `each` bytes the episode did not have - but for
        what its policy is waiting for (_awaited), let in whatever is kept: whether `new` holds it. None needs none."""
        awaited = self._awaited(ep, new, each * len(new))
        if new and not awaited:
            self._has_room(episode_id, ep, len(new), each)
        return awaited

    def _awaited(self, ep: _Episode, new: list, size: int) -> bool:
        """Whether `new`, observations of `size` bytes in all, hold the one the episode's policy is waiting for: it has
        taken every one before it, and can read none of those kept after it until it comes. Let in whatever is kept - a
        post, at most what an episode and a server keep, until the policy has taken it - as all the room may be held by
        observations that wait for it, here or of other episodes: refused then, it would be refused for good, and its
        policy read nothing more. None kept is let go of for it: its robot was told it is here, and may ask for no act,
        which would say that it is not, before this server has room for all it has sent."""
        return (any(s == ep.through + 1 for s, _ in new) and _gone_to(ep) >= ep.through
                and len(new) <= self._max_frames and size <= min(self._max_bytes, self._max_worker))

    def _has_room(self, episode_id: str, ep: _Episode, count: int, each: int) -> None:
        """StreamError where `count` more observations of `each` bytes are more than the episode, or this server, keeps
        unread."""
        if len(ep.frames) + count > self._max_frames:
            raise StreamError(f"episode {episode_id} would hold {len(ep.frames) + count} observations its policy "
                              f"has not read, more than the {self._max_frames} a server keeps")
        if ep.bytes + each * count > self._max_bytes:
            raise StreamError(f"episode {episode_id} would hold {ep.bytes + each * count} bytes of observations "
                              f"its policy has not read, more than the {self._max_bytes} a server keeps")
        if self._bytes + each * count > self._max_worker:
            raise StreamError(f"this server would hold {self._bytes + each * count} bytes of observations, more "
                              f"than the {self._max_worker} it keeps")

    def _shed(self, ep: _Episode, count: int, size: int) -> None:
        """Room in `ep`, and in this server, for `count` more observations of `size` bytes, made by letting go the
        episode's oldest kept here - never what the post brings. One let go is as good as its policy having had it: an
        act waits for none of them (each counted as gone, or left out: _first_unobserved), and what comes after goes
        on; a video's frames after one let go are decoded from its next keyframe, a second away at most."""
        for s in sorted(ep.frames):
            if (len(ep.frames) + count <= self._max_frames and ep.bytes + size <= self._max_bytes
                    and self._bytes + size <= self._max_worker):
                return
            kept = ep.frames.pop(s)
            ep.bytes -= kept[1]
            self._bytes -= kept[1]
            ep.shed += 1
            if s <= ep.through:
                ep.forwarded = s if ep.forwarded is None else max(ep.forwarded, s)
            else:
                ep.skipped.add(s)

    def shed(self, episode_id: str | None) -> int:
        """How many of the episode's observations were let go unread (put's shed): 0 for none, or for an episode
        gone."""
        ep = self._eps.get(episode_id) if episode_id else None
        return ep.shed if ep is not None else 0

    def posted(self, episode_id: str | None) -> int | None:
        """The bytes the episode's posts came in since this was last asked - what its robot sent for the act that asks,
        an act carrying no data of its own - or None for none."""
        ep = self._eps.get(episode_id) if episode_id else None
        if ep is None or not ep.posted:
            return None
        sent, ep.posted = ep.posted, 0
        return sent

    def resolved(self, episode_id: str) -> list[tuple[int, object]]:
        """The episode's observations turned back since this was last asked, (seq, inputs) in order: each as its robot
        built it - what a recorder and a standby's saves keep of each step."""
        ep = self._eps.get(episode_id)
        if ep is None or not ep.fresh:
            return []
        out, ep.fresh = ep.fresh, []
        return out

    def _advance(self, ep: _Episode) -> None:
        """The episode whole as far as it goes: each next number skipped, or kept and turned back (its blocks'
        references made what its robot built, what the episode holds then counted as its robot counts it) - stopping at
        the first that names a block this server does not hold, which its next act is refused from (ep.missing). A block
        the count lets go is kept while a later frame of the post that brought it is still to come (ep.pins), and goes
        once that post is turned back, if the count still lets it go."""
        while ep.missing is None:
            s = ep.through + 1
            if s in ep.frames:
                raw, size = ep.frames[s]
                ids = blocks_codec.ids_of(raw)
                if ids:
                    try:
                        value = blocks_codec.decode(raw, ep.blocks)
                    except blocks_codec.MissingBlock:
                        ep.missing = s
                        break
                    for bid in ep.retention.use(ids):
                        if ep.pins.get(bid, s) <= s:
                            self._drop_block(ep, bid)
                    for bid in ids:                       # used last: the last to make room for others (_keep_blocks)
                        ep.blocks[bid] = ep.blocks.pop(bid)
                    ep.frames[s] = (value, size)
                ep.fresh.append((s, ep.frames[s][0]))
            elif s not in ep.skipped:
                break
            ep.through = s
        for bid in [b for b, last in ep.pins.items() if last <= ep.through]:
            del ep.pins[bid]
            if not ep.retention.holds(bid):
                self._drop_block(ep, bid)

    def _keep_blocks(self, episode_id: str, ep: _Episode, blocks: dict[bytes, bytes], frames: list,
                     awaited: bool = False) -> None:
        """A post's block contents into its episode's table, those it holds already left as they are. Past what an
        episode keeps, the blocks its observations used longest ago make room - never one this post's `frames` use, nor
        one that those here are yet to be turned back from - and past max_worker_block_bytes, the table of the episode
        idle longest: its robot sends again what it then lacks. Refused (StreamError) where that is not enough - but
        for what the episode's policy is waiting for (`awaited`).
        WHY they make room, though its robot counts them as held (Retention: what the last 8 observations used): that
        many observations of 8 MB each are more than an episode keeps, and refused, no block would ever be let go of
        again, as only a newer observation lets one go. Its robot's client would leave that one out, and every one after
        - each of its acts answered from the last before - or send it again for good."""
        add = {bytes(bid): bytes(c) for bid, c in blocks.items() if bytes(bid) not in ep.blocks}
        grow = sum(len(c) for c in add.values())
        if ep.block_bytes + grow > self._max_bytes:
            waiting = [raw for s, (raw, _) in ep.frames.items() if s > ep.through]
            needed = {bid for raw in (*frames, *waiting) for bid in blocks_codec.ids_of(raw)}
            needed.update(bid for bid, last in ep.pins.items() if last > ep.through)
            for bid in [b for b in ep.blocks if b not in needed and b not in blocks]:
                if ep.block_bytes + grow <= self._max_bytes:
                    break
                self._drop_block(ep, bid)
        if ep.block_bytes + grow > self._max_bytes and not awaited:
            raise StreamError(f"episode {episode_id} would hold {ep.block_bytes + grow} bytes of blocks, more than the "
                              f"{self._max_bytes} a server keeps")
        for other in sorted((e for e in self._eps.values() if e is not ep and e.blocks), key=lambda e: e.used):
            if self._block_bytes + grow <= self._max_blocks:
                break
            for bid in list(other.blocks):
                self._drop_block(other, bid)
        if self._block_bytes + grow > self._max_blocks and not awaited:
            raise StreamError(f"this server would hold {self._block_bytes + grow} bytes of blocks, more than the "
                              f"{self._max_blocks} it keeps")
        ep.blocks.update(add)
        ep.block_bytes += grow
        self._block_bytes += grow

    def _drop_block(self, ep: _Episode, bid: bytes) -> None:
        content = ep.blocks.pop(bid, None)
        if content is not None:
            ep.block_bytes -= len(content)
            self._block_bytes -= len(content)

    async def forward(self, episode_id: str,
                      observe: Callable[[str, list, Callable[[], None]], Awaitable[list]]) -> None:
        """For a policy that takes its inputs by observe: the frames of the episode that are whole and not yet sent go
        to its copy in order, all there are at once (`observe(episode_id, [(seq, inputs), ...], handed)`, its answer
        to each in order) - `handed()` said once they are in its copy's queue ahead of any act of the episode that
        reaches the copy after, which an act waits for (before); a frame it answers {"ok": False} on, or does not
        answer, ends it - no frame of the episode goes to it any more, and no act of it is answered (fail) - as whatever
        it raises does, raised here after. Frames it cannot take yet (Deferred) stay and go again in a moment, while the
        episode is here - and at once as an act of it comes, which may be what makes room for it: its robot has left the
        episode that holds the copy. One forwarding at a time an episode: what a post brings while it runs goes in its
        next round."""
        ep = self._eps.get(episode_id)
        if ep is not None:
            ep.observe = observe
        if ep is None or ep.forwarding or episode_id in self._failed:
            return
        ep.forwarding = True
        wait = _DEFERRED_FIRST_S
        try:
            while episode_id not in self._failed and self._eps.get(episode_id) is ep:
                done = _gone_to(ep)
                if done >= ep.through:
                    break
                last, frames, taken, missed = ep.through, [], [], None
                for s in range(done + 1, last + 1):
                    kept = ep.frames.pop(s, None)
                    if kept is not None:
                        ep.bytes -= kept[1]
                        self._bytes -= kept[1]
                        frames.append((s, kept[0]))
                        taken.append((s, kept))
                    elif missed is None and s in ep.skipped:
                        missed = s
                if missed is not None and self._every():
                    why = f": {ep.unkept}" if ep.unkept else ""
                    self.fail(episode_id, f"observation {missed} never came, and its robot has it no more"
                              if missed in ep.lost else f"observation {missed} was left out{why}")
                    break
                queued = False             # whether its answers say its queue has them (handed), not that it read them

                def handed(last: int = last) -> None:
                    nonlocal queued
                    queued = True
                    ep.handed = last if ep.handed is None else max(ep.handed, last)
                    ep.arrived.set()

                ep.asked.clear()           # before they go: an act that comes while no copy takes them is not missed
                try:
                    answers = await observe(episode_id, frames, handed) if frames else []
                except Deferred as exc:
                    ep.deferred = str(exc) or "no copy here can take it yet"
                    ep.deferred_no_place = exc.no_place   # no copy here can take it, not one busy for a moment
                    for s, kept in taken:                 # kept as they were, to go again
                        ep.frames[s] = kept
                        ep.bytes += kept[1]
                        self._bytes += kept[1]
                    try:
                        await asyncio.wait_for(ep.asked.wait(), timeout=wait)
                        wait = _DEFERRED_FIRST_S
                    except asyncio.TimeoutError:
                        wait = min(2 * wait, _DEFERRED_MAX_S)
                    continue
                except Exception as exc:
                    self.fail(episode_id, f"{type(exc).__name__}: {exc}")      # nothing says which of them it read
                    raise
                wait = _DEFERRED_FIRST_S
                ep.deferred, ep.deferred_no_place = None, False  # a copy took them
                for (seq, _), answer in zip(frames, answers):
                    if not queued or not (isinstance(answer, dict) and answer.get("ok")):
                        self.took(episode_id, seq, answer)
                if len(answers) < len(frames):
                    self.fail(episode_id, "its policy's copy did not say it read it")
                ep.forwarded = last if ep.forwarded is None else max(ep.forwarded, last)
                if frames:
                    handed()               # numbers left out alone go to no copy
                ep.arrived.set()
        finally:
            ep.forwarding = False
            ep.arrived.set()

    async def before(self, episode_id: str, n: int, *, resends: bool = False) -> int:
        """For the act of a policy that takes its inputs by observe: once its copy observed, in order, every observation
        of the episode before `n` - or has it in its copy's queue ahead of the act (forward's `handed`: the act's batch
        takes them first) - how many its robot sent before the act, the number its next takes - STREAM_WAIT_S at most,
        else StreamError (missing) naming the first not yet observed, which the robot sends again from there. The act
        is no observation and takes no number, so nothing is consumed, and another act may come at the same `n`; a frame
        before `n` sent again is answered and not kept. Of an episode an observation of which failed, EpisodeFailed
        (check), at once.
        Where its robot left out the newest before `n`, the act waits as well for the next it did not leave out, and
        where its copy did (took's gap), for the next it reads - never answered from an older one: returns the number
        its copy has every observation before - `n`, or one past that. Where none newer comes in _NEWER_S, StreamError
        (left_out), as none is on its way; where they come and this server has room for none, or its copy reads none,
        it is busy. `resends`: its robot sends its newest again by itself once it is told (left_out), so at once. One
        its robot keeps no more is waited for no longer (_lost)."""
        self._expire()
        ep = self._eps.get(episode_id)
        if ep is None:
            ep = self._eps[episode_id] = _Episode(self._clock())
        ep.asked.set()
        came = self._clock()
        deadline = came + self._wait_s
        while True:
            self.check(episode_id)
            ep.used = self._clock()
            end = _reads_to(ep, n)
            first = _first_unobserved(ep, end)
            behind = ep.gap is not None and ep.gap < end
            if first is None and not behind:
                return end
            if ep.missing is not None and ep.missing < end:
                raise self._lacking(episode_id, ep)       # a block not held: no wait brings it
            left = deadline - self._clock()
            # whether none newer than what was left out is here for its copy to read: soon, or none is on its way
            if first is None:
                none_newer = not ep.frames and not ep.forwarding
            else:
                none_newer = end > n and end - 1 > ep.through and end - 1 not in ep.frames
            if none_newer:
                quiet = max(came, ep.heard) + (0.0 if resends else min(_NEWER_S, self._wait_s)) - self._clock()
                why = " (its video follows a gap in its stream, and is no keyframe)" if behind else \
                    f" ({ep.unkept})" if ep.unkept else ""
                if quiet <= 0:
                    if self._goes_on(episode_id, ep):
                        came = self._clock()
                        deadline = came + self._wait_s
                        continue
                    raise StreamError(f"observation {n - 1} of episode {episode_id} was not taken{why}, and no newer "
                                      "one came: observe() again, then act()", left_out=True, first=n - 1)
                if left <= 0:
                    raise StreamError(f"observation {n - 1} of episode {episode_id} was not taken, nor any newer "
                                      f"one{why}", busy=True)
                left = min(left, quiet)
            elif left <= 0:
                if ep.through >= end - 1:
                    # every one came, and no copy has taken them yet: busy, which its robot waits out, never "did not
                    # come", which would send them again for nothing
                    raise _busy(episode_id, ep)
                if self._goes_on(episode_id, ep):
                    came = self._clock()
                    deadline = came + self._wait_s
                    continue
                if first == ep.through + 1:
                    ep.told = first
                raise StreamError(f"the observations of episode {episode_id} from {first} to {end - 1} did not reach "
                                  f"its policy within {self._wait_s:.0f} s", missing=True, first=first)
            ep.arrived.clear()
            try:
                await asyncio.wait_for(ep.arrived.wait(), timeout=left)
            except asyncio.TimeoutError:
                pass

    def _goes_on(self, episode_id: str, ep: _Episode) -> bool:
        """Whether an act about to be refused goes on instead: its robot asked for room for an observation past the one
        it lacks (room), so keeps that one no more, and what is here after it is on its way to its copy. A robot that
        waits for room sends nothing again when it is told."""
        if ep.passed != ep.through + 1 or not self._lost(ep):
            return False
        if ep.observe is not None:
            asyncio.ensure_future(self.forward(episode_id, ep.observe))
        return True

    def _lost(self, ep: _Episode) -> bool:
        """Its robot keeps what did not come no more: up to the first observation here after it, it counts as left out.
        False where none came after it, to answer from, or where the next is here."""
        first = ep.through + 1
        later = min((s for s in (*ep.frames, *ep.skipped) if s > first), default=None)
        if later is None or first in ep.frames or first in ep.skipped:
            return False
        ep.lost = range(first, later)
        ep.skipped.update(ep.lost)
        self._advance(ep)
        return True

    async def caught_up(self, episode_id: str) -> None:
        """For a planner's read of the episode: every observation of it that came before the read handed to its copy
        first - the wait an act makes for the ones its robot sent before it (before) -, so the read is never of the copy
        as it was before the newest of them, nor of no copy at all for an episode whose first frames are still on their
        way to one. STREAM_WAIT_S at most; past it - a copy that cannot take them yet, one still in an earlier call -
        the read is of what its copy has."""
        ep = self._eps.get(episode_id)
        if ep is None or ep.through < 0:
            return
        try:
            await self.before(episode_id, ep.through + 1)
        except (StreamError, EpisodeFailed):
            pass

    def took(self, episode_id: str, seq: int, answer: object) -> None:
        """Its copy's answer to an observation it was handed, as it is known: one it did not take fails its episode
        (fail); one it left out ("gap": its video follows a gap in its stream, and is no keyframe) keeps the acts after
        it waiting for the next it reads (before)."""
        if not (isinstance(answer, dict) and answer.get("ok")):
            self.fail(episode_id, answer)
            return
        ep = self._eps.get(episode_id)
        if ep is None:
            return
        if answer.get("gap"):
            ep.gap = seq if ep.gap is None else ep.gap
        elif ep.gap is not None and not answer.get("dropped"):       # a frame with nothing for its policy reads nothing
            ep.gap = None
            ep.arrived.set()

    def holds(self, episode_id: str, through: int, *, said: str | None = None, cause: str | None = None) -> None:
        """The state the episode's policy goes on from here holds its observations up to `through` and no later one -
        one read back from what was saved of it, as it was after that observation, or none at all (-1): an episode its
        policy begins here with nothing of it. Where the first number this server is sent of it - kept, refused or left
        out - is past through + 1, the episode is lost (fail): its robot acted on those between, and the state is from
        before them. Its acts are told `said`, else which observations those are, and its loss's `cause`, else
        OBSERVATION_LOST. Called before its first post here; called after, said at once.
        WHY: a robot sends a server what it kept since its last answered act, a few seconds, not the episode from 0 (the
        module's docstring) - one past what the state holds is one whose state is from before what it did meanwhile,
        however its policy reads: a count of its acts, a plan, a conversation. An episode is saved every few seconds
        apart from its acts, so one whose saves were slow or failed is saved from before that; one a server never had,
        and whose policy holds a state of it, began elsewhere - another server, or this one before it started again."""
        self._expire()
        ep = self._eps.get(episode_id)
        if ep is None:
            ep = self._eps[episode_id] = _Episode(self._clock())
        ep.used, ep.holds = self._clock(), (int(through), said, cause)
        self._lacks(episode_id, ep)

    def _lacks(self, episode_id: str, ep: _Episode) -> None:
        """The episode failed where its first number here is past what its policy's state holds (holds)."""
        if ep.holds is None or ep.began is None or ep.began <= ep.holds[0]:
            return
        through, said, cause = ep.holds
        why = said or (f"observations {through + 1} to {ep.began} came after what its state holds, and its robot "
                       "keeps them no more")
        self.fail(episode_id, {"error": why, **({"cause": cause} if cause else {})})

    def fail(self, episode_id: str, why: object) -> None:
        """An observation of the episode failed, so no act of it is answered from now on (before, check), and no frame
        of it goes to its copy, until its robot ends it (end) - not its idling, its copy's end or its server's, nor any
        number of other episodes that fail. `why`: its copy's answer to it, {"error": what it says, "reason": what the
        act's refusal says it is - None for what the policy's own code raised} - or, of one that may not have reached
        its copy at all, {"error", "cause": why the episode is lost, where it is known} or what is said of it alone. The
        first failure of an episode is the one its acts are told."""
        said = why if isinstance(why, dict) else {"error": why}
        self._failed.add(episode_id, {"error": str(said.get("error") or "it was not read")[:_SAID_MOST],
                                      **{key: said[key] for key in ("reason", "cause") if key in said}})
        ep = self._eps.get(episode_id)
        if ep is not None:
            self._let_go(ep)
            ep.arrived.set()                              # an act that waits for its observations waits no more

    def _let_go(self, ep: _Episode) -> None:
        """Nothing is kept of an episode that failed: no copy reads any more of it. Kept, what its robot goes on sending
        would fill all the room the episode has, and an observation its robot was then refused for want of it hold back
        the act that says the episode failed: neither side would ever go on."""
        self._bytes -= ep.bytes
        ep.frames.clear()
        ep.bytes = 0

    def check(self, episode_id: str | None) -> None:
        """EpisodeFailed for an episode an observation of which failed (fail): no act of it is answered."""
        why = self.failure(episode_id)
        if why is None:
            return
        if "reason" in why:
            raise EpisodeFailed(episode_id, why["error"], reason=why["reason"],
                                kind="policy" if why["reason"] is None else "inputs")
        raise EpisodeFailed(episode_id, f"an observation of episode {episode_id} did not reach its policy "
                                        f"({why['error']}); start a new episode, with a new episode_id",
                            cause=why.get("cause") or OBSERVATION_LOST)

    def failure(self, episode_id: str | None) -> dict | None:
        """Why the episode failed, as fail() takes it - what is saved of it, so it is refused wherever it goes on - or
        None for one that has not."""
        why = self._failed.get(episode_id) if episode_id else None
        return {"error": SAID, "reason": "observation"} if why is LET_GO else why

    def stalled(self, episode_id: str) -> bool:
        """Whether the episode holds frames that never went on to its copy, with nothing forwarding them: they came
        while no copy here was ready to take them - its policy still loading - and forwarding starts on a post, while a
        robot that waits for a plan of its own posts nothing more. Its act or its planner's read forwards them then."""
        ep = self._eps.get(episode_id)
        return (ep is not None and episode_id not in self._failed and not ep.forwarding
                and _gone_to(ep) < ep.through)

    def waiting(self, episode_id: str) -> str | None:
        """Why the episode's frames wait for a copy here - its server still starting, no copy with room for it yet
        (forward's Deferred) -, None when they do not, or when no copy here will take it at all (no_place)."""
        ep = self._eps.get(episode_id)
        if ep is None or episode_id in self._failed or ep.deferred_no_place:
            return None
        return ep.deferred

    def resume(self, episode_id: str, through: int) -> None:
        """An episode read back on this copy from its saved state (a switch to its standby): its observations up to
        `through` went to its policy on the copy it left, and the state it was read back with holds them - so here it
        begins at through + 1: what was observed and taken is `through` - the next forward and act wait on the frames
        after it alone; and a frame at or before it, sent again by its robot from its last answered act, is answered and
        not kept. -1 where nothing of it was saved: it begins at its first, whichever comes first here, and no copy has
        any of it yet. Called once its state is read back, before its first call here."""
        self._expire()
        ep = self._eps.get(episode_id)
        if ep is None:
            ep = self._eps[episode_id] = _Episode(self._clock())
        ep.used = self._clock()
        through = int(through)
        # whole and observed through it - and on over the frames after it already here
        ep.through = max(ep.through, through)
        ep.began = through if ep.began is None else ep.began
        if through >= 0:
            ep.forwarded = through if ep.forwarded is None else max(ep.forwarded, through)
            ep.handed = through if ep.handed is None else max(ep.handed, through)
        # what this copy kept at or before it (frames sent before the state was read back): its policy has them
        for s in [s for s in ep.frames if s <= through]:
            kept = ep.frames.pop(s)
            ep.bytes -= kept[1]
            self._bytes -= kept[1]
        ep.skipped = {s for s in ep.skipped if s > through}
        self._advance(ep)
        ep.arrived.set()

    def _lacking(self, episode_id: str, ep: _Episode) -> StreamError:
        """The refusal of an act after an observation that names a block this server does not hold: from it, which its
        robot sends again with every block's content (409 frames_missing)."""
        return StreamError(f"observation {ep.missing} of episode {episode_id} names a block this server does not "
                           f"hold", missing=True, first=ep.missing)

    def end(self, episode_id: str) -> None:
        """Its robot ended the episode: everything kept of it goes, its blocks and why it failed too."""
        self._failed.end(episode_id)
        self._drop(episode_id)

    def _drop(self, episode_id: str) -> None:
        """Everything kept of the episode goes, but that it failed."""
        ep = self._eps.pop(episode_id, None)
        if ep is not None:
            self._bytes -= ep.bytes
            self._block_bytes -= ep.block_bytes
            ep.arrived.set()

    def _expire(self) -> None:
        """Drop an episode with no post or act for its TTL (a robot that went without ending it)."""
        now = self._clock()
        for eid in [e for e, ep in self._eps.items() if now - ep.used > self._ttl_s and not ep.forwarding]:
            self._drop(eid)
