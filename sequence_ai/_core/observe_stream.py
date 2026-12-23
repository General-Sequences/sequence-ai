"""
A robot's observations posted to its worker as it makes them (POST /observe), on the robot's stream (worker_stream.py),
so the act that reads them carries only the newest.

In one sentence: Policy.observe() packs each observation of its episode on the robot's own thread, numbers it and hands
it here, never waiting → up to IN_FLIGHT posts go on their way at once, each queued on the stream in the order picked
and each with what came and is not on its way yet, in one msgpack body (a slow upload still batches by itself) → the
worker keeps them by number and hands them on in order, whichever post brought them first, so only an episode's first
post here goes alone, and each of an episode whose frames hold video → an act carries the next number (DirectConnection)
and the worker gives the policy every observation before it → what an act was served with is forgotten here, and
everything since is kept, so a worker that is missing some (a post lost, another worker after a reconnect) is sent them
again from the first it names (resend) → ones its worker has no room for yet - more than it keeps before its policy
reads them - or that are too large together for one post go again, in their order, fewer at once (_goes_again), and an
act waits for them (no_room, settled) → ones the worker refuses for good are never posted again: their numbers go as left
out (`skipped`), so no act waits for them, and no act of their episode is answered until it ends (refusals,
direct_observe._raise_refused).

WHY nothing is left out for want of room: an act answered after one was read the newest its worker had kept - a robot's
newest 1799 of 60 s at 30 Hz, its act's 1024, with a warning alone - and a policy that keeps each observation had a gap
in its state. What waits is no more than was kept already: everything since the last served act is (below). WHY an
episode with one refused for good is answered no more: its acts would read the one before it, as long as no later one
was kept.
 
. Until then a refused frame was left out and its episode went on, its video from a forced
keyframe: that keyframe is still what a stream that lost frames for good goes on from.

WHY several posts on their way at once: one at a time, a frame made while a post is on its way waits for that post's
answer - a round trip - before it goes, and every frame does once the round trip passes the frame interval.

WHY an episode's first post goes alone: the worker counts an episode whole from the first number it is sent - a robot
moved to it sends what it kept since its last served act - so a later post of it that came first would have it count
from there and drop those before; once that first post is
answered the worker knows where the episode begins. A post that did not land, and a resend, make the next post of the
episode go alone again: the worker may be another one (restarted).
WHY an episode whose frames hold video posts as any other, several at once: its worker drops the frames after a refused
or missing one up to the next keyframe, its episode going on, and the robot forces that keyframe as the refusal comes back (marked_observe.left_out), so about one round trip of
frames goes.

WHY a frame handed again as it is goes once: a stream to another worker posts what the one before kept - the same
frames. Handed while the first went, the second
was dropped as the first was answered; handed after, it went again, saying the robot switched after an act there was
answered (tests/test_standby.py, 8 of 10 once that first post went on an open connection).

WHY everything since the last served act is kept, not only what the worker has not said it has: a worker that restarts,
or another one after a reconnect, has none of them, and the next act's frames must still be whole there.
WHY packed when handed over: what msgpack cannot carry is refused to the robot's own call, as an act's inputs are, and
the thread that posts never meets it - a post that can never be made would otherwise be tried for good, and hold back
every observation behind it.
"""
from __future__ import annotations

import struct
import threading
import time
from typing import Any, Callable, Optional, Sequence

from ..errors import AuthError, SequencesError, StreamRefused
from . import blocks as _blocks
from . import msgpack_io as _msgpack






RESUME_FORMAT = "x-seq-resume/1"





SWITCHED_HEADER = "X-Seq-Switched"




LATEST_FORMAT = "x-seq-latest/1"


ROOM_FORMAT, ROOM_PATH = "x-seq-room/1", "/observe/room"
FRAMES_MISSING = "frames_missing"


_LACKS_BLOCK = "names a block"
PATH = "/observe"




MAX_BATCH, VIDEO_POST_BYTES = 64, 64 * 1024





IN_FLIGHT = 8

_ROOM_WAIT_S = 0.05


RETRY_S, RETRY_CAP_S = 0.05, 2.0



ROOM_RETRY_CAP_S = 0.25






MOST_ON_THEIR_WAY = 512




ON_THEIR_WAY_BYTES = 16 * 1024 * 1024




UNSURE_BYTES = 2 * 1024 * 1024
KEPT_FRAMES, KEPT_BYTES = 960, 60 * 1024 * 1024


ROOM_ASK_S, ROOM_ANSWER_S, ASK_AGAIN_BYTES = 0.25, 5.0, 1024 * 1024



MAX_STREAM_BYTES = 64 * 1024 * 1024
LARGEST_BYTES = MAX_STREAM_BYTES - 64 * 1024





MAX_POST_ITEMS, MAX_POST_BYTES = 4096, 2 * MAX_STREAM_BYTES

ASK_GAP_S = 0.02
FRAMES_OVER_LIMIT = "frames_over_limit"



KEEP_SERVED_S = 5.0


class Keep:
    """How long more what a worker was served is kept - KEEP_SERVED_S once the robot has a standby, or its worker says it
    reads an episode back (RESUME_FORMAT: a worker whose robots may carry their episodes on to another, a spot machine's
    or one beside it), else 0: forgotten at once - shared by a connection with its streams, and holding nothing of the
    connection: a stream's thread holds it, and a connection the robot dropped must still be collected."""

    __slots__ = ("s",)

    def __init__(self) -> None:
        self.s = 0.0


def packed(inputs: Any) -> bytes:
    """One observation as msgpack, for frame(): msgpack_io.MsgpackError (a ValueError) for what msgpack cannot carry."""
    return _msgpack.pack(inputs)


def frame(seq: int, inputs: bytes) -> bytes:
    """One ObserveFrame, {"seq", "inputs"}, as msgpack - `inputs` already packed (packed())."""
    return b"\x82" + _msgpack.pack("seq") + _msgpack.pack(seq) + _msgpack.pack("inputs") + inputs


def items_in(packed_frame: bytes) -> "tuple[int, int, int]":
    """The compressed items a packed frame or observation holds as its worker counts them before it turns any back
    (sequence_ai.base codec.compressed.expand_post) - in maps and arrays at any depth, never inside a marked item: how
    many, the bytes their maps say they hold, and the most one does. Read off its msgpack: nothing of it is copied."""
    if _COMPRESSED_ITEM not in packed_frame:
        return 0, 0, 0
    found = [0, 0, 0]
    _skim(memoryview(packed_frame), 0, found)
    return found[0], found[1], found[2]




_SKIP = {0xC0: 0, 0xC2: 0, 0xC3: 0, 0xCA: 4, 0xCB: 8, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8, 0xD0: 1, 0xD1: 2, 0xD2: 4,
         0xD3: 8, 0xD4: 2, 0xD5: 3, 0xD6: 5, 0xD7: 9, 0xD8: 17}
_LENGTH = {0xC4: (">B", 0), 0xC5: (">H", 0), 0xC6: (">I", 0), 0xD9: (">B", 0), 0xDA: (">H", 0), 0xDB: (">I", 0),
           0xC7: (">B", 1), 0xC8: (">H", 1), 0xC9: (">I", 1)}
_COUNT = {0xDC: ">H", 0xDD: ">I", 0xDE: ">H", 0xDF: ">I"}
_UINT = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q"}


_MARK_KEY, _N_KEY, _COMPRESSED = b"\xa7__seq__", b"\xa1n", b"\xaacompressed"

_COMPRESSED_ITEM = _MARK_KEY + _COMPRESSED
_MARKED = (b"\xa5video", b"\xa5depth", b"\xa7tactile")


def _skim(data: memoryview, at: int, found: list) -> int:
    """Where the msgpack value at `at` of `data` ends, each compressed item in it counted into `found` (items_in)."""
    code = data[at]
    at += 1
    if code <= 0x7F or code >= 0xE0:
        return at
    if 0xA0 <= code <= 0xBF:
        return at + (code & 0x1F)
    if code in _SKIP:
        return at + _SKIP[code]
    if code in _LENGTH:
        fmt, extra = _LENGTH[code]
        return at + struct.calcsize(fmt) + extra + struct.unpack_from(fmt, data, at)[0]
    if code in _COUNT:
        n, at = struct.unpack_from(_COUNT[code], data, at)[0], at + struct.calcsize(_COUNT[code])
    else:
        n = code & 0x0F
    if 0x90 <= code <= 0x9F or code in (0xDC, 0xDD):
        for _ in range(n):
            at = _skim(data, at, found)
        return at
    inner, mark, said = [0, 0, 0], None, None
    for _ in range(n):
        key = at
        value = at = _skim(data, at, inner)
        at = _skim(data, at, inner)
        if data[key:value] == _MARK_KEY:
            mark = bytes(data[value:at])
        elif data[key:value] == _N_KEY:
            code = data[value]
            said = code if code <= 0x7F else (struct.unpack_from(_UINT[code], data, value + 1)[0]
                                              if code in _UINT else None)
    if mark == _COMPRESSED:
        found[0] += 1
        found[1] += said or 0
        found[2] = max(found[2], said or 0)
    elif mark not in _MARKED:
        found[0], found[1], found[2] = found[0] + inner[0], found[1] + inner[1], max(found[2], inner[2])
    return at


def _body(episode: str, batch: list[tuple[int, Optional[bytes]]], blocks: Optional[dict] = None) -> bytes:
    """One POST /observe body, ObserveRequest as msgpack: the batch's frames as they were packed when handed over (never
    packed again), its numbers left out, and - `blocks`, by id - the contents of the blocks its frames name that its
    worker does not hold (ObserveRequest.blocks)."""
    frames = [f for _, f in batch if f is not None]
    head = bytes((0x90 | len(frames),)) if len(frames) <= 15 else struct.pack(">BH", 0xDC, len(frames))
    tail = (_msgpack.pack("blocks"), _msgpack.pack(blocks)) if blocks else ()
    return b"".join((bytes((0x83 + bool(blocks),)), _msgpack.pack("episode_id"),
                     _msgpack.pack(episode), _msgpack.pack("frames"), head, *frames, _msgpack.pack("skipped"),
                     _msgpack.pack([s for s, f in batch if f is None]), *tail))


def _refused(exc: BaseException) -> bool:
    """Whether a post's failure is its worker's answer that it will not keep it - past what it keeps for an episode, a
    body it cannot read - which no later try changes, as opposed to one that did not land or a busy or restarting
    worker. Never what opening the stream to it met - a network that lets no WebSocket through, something else
    answering at its address, a certificate that is not its own: no worker has seen the post, which goes again, and the
    act that needs it meets and says the same.
"""
    return (isinstance(exc, SequencesError) and exc.status is not None and not exc.retryable
            and not isinstance(exc, (AuthError, StreamRefused)))


def lacks_block(exc: BaseException) -> bool:
    """Whether an act was refused (409 FRAMES_MISSING) as its server lacks a block that one of the observations before
    it names - at once, by every server that takes blocks, in these words - and not as one has not come, which it waits
    for first. It has that observation, and may have taken any after it: it reads none of them, and has room for no
    more than it keeps unread, until the block comes (ObserveStream.resend)."""
    details = getattr(exc, "details", None) or {}
    return details.get("reason") == FRAMES_MISSING and _LACKS_BLOCK in str(exc)


def _room_waits(size: int) -> tuple[float, float]:
    """How long a try of `size` bytes of what a worker had no room for waits after it refused the last, in seconds: at
    first, and at most, as that doubles each time it refuses again - of one that does not say whether it has room
    (ROOM_FORMAT). It goes up for nothing while the policy reads nothing - 60 to 100 s as it starts, or as long as its
    robot runs - and what it waits past the room coming, its robot waits too. At first, what it takes at 5 MB/s; at
    most, at 100 KB/s, 5 s at most, or at 500 KB/s where that is longer, 20 s at most.
    
"""
    return max(RETRY_S, size / 5e6), max(ROOM_RETRY_CAP_S, min(size / 100e3, 5.0), min(size / 500e3, 20.0))


class ObserveStream:
    """The observations one robot posts to one worker (module docstring). `post(body, episode)`: one POST /observe of a
    msgpack body of `episode`'s, called from up to `in_flight` threads at once; it raises when the post did not land or
    was refused. A post picked for the robot's stream (`submit`) while none was open goes by `post(body, episode)`.
    `carried`: what a stream to another worker kept (carry()), posted again here first."""

    def __init__(self, post: Callable[[bytes, str], Any],
                 carried: Optional[dict[str, dict[int, Optional[bytes]]]] = None,
                 on_left_out: Optional[Callable[[str, set], set]] = None,
                 on_put: Optional[Callable[[int], None]] = None, keep: Optional[Keep] = None,
                 in_flight: int = IN_FLIGHT,
                 on_posted: Optional[Callable[[int, float], None]] = None,
                 content: Optional[Callable[[tuple, bytes], Any]] = None,
                 carried_blocks: Optional[dict[str, dict[int, tuple]]] = None,
                 carried_sizes: Optional[dict[str, dict[int, int]]] = None,
                 submit: Optional[Callable[..., Optional[Callable[[], Any]]]] = None,
                 room: Optional[Callable[[float], bool]] = None, latest: Optional[Callable[[], bool]] = None,
                 video: Optional[Callable[[str], bool]] = None, ask: Optional[Callable[[], None]] = None,
                 ask_room: Optional[Callable[..., bool]] = None,
                 whole: Optional[Callable[[bytes, dict], bytes]] = None,
                 makes_room: Optional[Callable[[], bool]] = None,
                 streaming: Optional[Callable[[], bool]] = None,
                 carried_handed: Optional[dict[str, dict[int, float]]] = None) -> None:
        self._post = post








        self._submit, self._room, self._latest, self._video = submit, room, latest, video

        self._ask = ask


        self._ask_room = ask_room

        self._streaming = streaming



        self._as_whole, self._makes_room = whole, makes_room
        self._tickets = self._turn = 0
        self._asked = 0
        self.dropped = 0



        self._content = content


        self._infos: dict[str, dict[int, tuple]] = {}
        self._retention: dict[str, _blocks.Held] = {}
        self._counted: dict[str, set[int]] = {}

        self._on_posted = on_posted

        self._keep = keep if keep is not None else Keep()

        self._on_put = on_put


        self._on_left_out = on_left_out
        self._cv = threading.Condition()


        self._pending: dict[str, list[tuple[int, Optional[bytes]]]] = {}

        self._kept: dict[str, dict[int, Optional[bytes]]] = {}

        self._handed: dict[str, dict[int, float]] = {}


        self._flying: dict[str, set[int]] = {}
        self._flying_bytes: dict[str, dict[int, int]] = {}
        self._sizes: dict[str, dict[int, int]] = {}

        self._items: dict[str, dict[int, tuple[int, int, int]]] = {}


        self._got: dict[str, set[int]] = {}


        self._open: set[str] = set()
        self._busy = 0

        self._refused: dict[str, tuple[int, int, str]] = {}



        self._full: dict[str, tuple[str, int]] = {}
        self._window: dict[str, int] = {}
        self._fits: dict[str, int] = {}



        self._room_wait: dict[str, float] = {}
        self._try_at: dict[str, float] = {}
        self._has_room: set[str] = set()
        self._said_so: set[str] = set()
        self._later: dict[str, float] = {}


        self._whole: dict[str, Optional[set[int]]] = {}

        self._unreadable: dict[str, set[int]] = {}



        self._read_to: dict[str, int] = {}
        self._unread: dict[str, dict[int, int]] = {}
        self._unread_bytes: dict[str, int] = {}


        self._wait, self._hold = RETRY_S, 0.0


        self._lost, self._landed_at = False, time.monotonic()
        self._closed = False
        for episode, kept in (carried or {}).items():
            infos, sizes = (carried_blocks or {}).get(episode, {}), (carried_sizes or {}).get(episode, {})
            handed = (carried_handed or {}).get(episode, {})
            for seq, packed_frame in sorted(kept.items()):
                self._queue(episode, seq, packed_frame, infos.get(seq), sizes.get(seq))
                if seq in handed:
                    self._handed[episode][seq] = handed[seq]

                    self._landed_at = min(self._landed_at, handed[seq])
        self._threads = [threading.Thread(target=self._run, name="seq-observe", daemon=True)
                         for _ in range(max(1, in_flight))]
        for thread in self._threads:
            thread.start()

    def put(self, episode: str, seq: int, packed_frame: bytes, blocks: Optional[tuple] = None,
            size: Optional[int] = None, left_out: Sequence[int] = ()) -> None:
        """One observation of `episode`, its number `seq` and its frame packed (frame()), to be posted as soon as a post
        is free to take it - once: handed again as it is while it waits, is on its way or was answered (a stream after
        a switch posts what the one before kept), it is not posted again. `blocks`: what its frame's references name
        (blocks.Cut's used, contents, paths), its contents kept with it until it is forgotten. `size`: its frame's bytes
        as its worker counts them, its items not compressed - unset, its own. `left_out`: the numbers before it that
        never go, for this one (direct_observe._keep_back), said with it."""
        if self._on_put is not None:

            self._on_put(len(packed_frame) + (sum(len(c) for c in blocks[1].values()) if blocks else 0))
        items = items_in(packed_frame)
        with self._cv:
            if self._kept.get(episode, {}).get(seq) == packed_frame and (
                    seq in self._got.get(episode, ()) or any(s == seq for s, _ in self._pending.get(episode, ()))):
                return
            self._leave_out(episode, left_out)
            self._queue(episode, seq, packed_frame, blocks, size, items)
            self._trim(episode)
            self._cv.notify_all()

    def leave_out(self, episode: str, numbers: Sequence[int]) -> None:
        """Numbers of `episode` that never go, said to its worker: no act waits for them."""
        with self._cv:
            self._leave_out(episode, numbers)
            self._cv.notify_all()

    def _leave_out(self, episode: str, numbers: Sequence[int]) -> None:
        for s in numbers:
            self._queue(episode, s, None)
        self.dropped += len(numbers)

    def _queue(self, episode: str, seq: int, packed_frame: Optional[bytes], blocks: Optional[tuple] = None,
               size: Optional[int] = None, items: Optional[tuple] = None) -> None:
        self._kept.setdefault(episode, {})[seq] = packed_frame
        self._count_items(episode, seq, packed_frame, items)
        if size is not None:
            self._sizes.setdefault(episode, {})[seq] = size
        if blocks is not None:
            self._infos.setdefault(episode, {})[seq] = blocks
        self._handed.setdefault(episode, {})[seq] = time.monotonic()
        self._pending.setdefault(episode, []).append((seq, packed_frame))

    def _count_items(self, episode: str, seq: int, packed_frame: Optional[bytes],
                     items: Optional[tuple] = None) -> None:
        """What `packed_frame`, numbered `seq` of `episode`, holds compressed (items_in), kept while it does - `items`
        where it was counted already (under self._cv)."""
        found = (0, 0, 0) if packed_frame is None else items if items is not None else items_in(packed_frame)
        if found[0]:
            self._items.setdefault(episode, {})[seq] = found
        else:
            self._items.get(episode, {}).pop(seq, None)

    def served(self, episode: str, seq: int) -> None:
        """An act numbered `seq` was served: what came before it, and it, is the worker's to forget - and ours once it
        was handed over the Keep's seconds before this answer, for a standby that reads the episode back from a little
        before. Nothing is forgotten while no answer comes."""
        with self._cv:
            self._read_to[episode] = seq
            self._read(episode, lambda s: s <= seq)
            kept, handed = self._kept.get(episode), self._handed.get(episode, {})
            if kept:
                old = time.monotonic() - self._keep.s
                got = self._got.get(episode, set())
                infos, sizes = self._infos.get(episode, {}), self._sizes.get(episode, {})
                items = self._items.get(episode, {})
                for s in [s for s in kept if s <= seq and handed.get(s, 0.0) <= old]:
                    del kept[s]
                    handed.pop(s, None)
                    got.discard(s)
                    infos.pop(s, None)
                    sizes.pop(s, None)
                    items.pop(s, None)

    def resend(self, episode: str, first: int, timeout_s: float, before: int, *, block: bool = False) -> bool:
        """The worker named `first` the first observation it is missing: every one kept from there (from the oldest
        kept, when it names one already forgotten) goes again, ahead of what is waiting, its first post alone - the
        worker may begin the episode anew from it; returns once those under `before`, the act's own number, are posted,
        or False when that took past `timeout_s`, or the worker has no room for some (no_room), which the act's next try
        waits for. Never once all are: with a camera on a thread of its own there is always one more.


        `block`: the worker has `first`, and lacks a block that names (lacks_block) - a server started again since the
        robot last counted what it holds, or one that let the episode's blocks go for others'. Those it took whole are
        not sent again: the ones with blocks are, each block with the first of them, and none is left out for a newer
        one (_newest) - the worker has it already, as it cannot read it, and would go on refusing every act from it.
        WHY none of it waits for room: it may be that block alone the worker waits for, with all the room it has held by
        what came after.

"""
        with self._cv:
            kept, got = self._kept.get(episode, {}), self._got.get(episode, set())
            again = sorted((s, v) for s, v in kept.items() if s >= first) or sorted(kept.items())
            if block:
                infos = self._infos.get(episode, {})
                again = [(s, v) for s, v in again if s in infos or s not in got] or again
                self._unreadable.setdefault(episode, set()).update(s for s, _ in again if s in got)
            resent = {s for s, _ in again}
            waiting = [(s, v) for s, v in self._pending.get(episode, []) if s not in resent]
            self._pending[episode] = [*again, *waiting]
            got.difference_update(resent)




            self._open.discard(episode)
            self._forget_held(episode)
            self._read(episode, lambda s: s in resent)
            if episode in self._full:


                for state in (self._window, self._room_wait, self._try_at):
                    state.pop(episode, None)
                self._has_room.add(episode)
            self._later.pop(episode, None)
            self._hold = 0.0
            self._cv.notify_all()
        return self.settled(episode, before, timeout_s, or_full=True)

    def flush(self, timeout_s: float) -> bool:
        """Wait until everything handed here is posted and answered - or, on the robot's stream, taken: the worker asked
        which it took (`ask`), as no act may come to say it - again whenever more were queued since it was last asked,
        and every half second - `timeout_s` at most."""
        end, asked, at = time.monotonic() + timeout_s, None, 0.0
        with self._cv:
            while (self._busy or any(self._pending.values())) and not self._closed:
                if self._busy and self._ask is not None and (asked != self._tickets or time.monotonic() - at >= 0.5):
                    asked, at = self._tickets, time.monotonic()
                    self._ask()
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.5))
            return True

    def refusals(self) -> dict[str, tuple[int, int, str]]:
        """What the worker refused for good since this was last asked: (its first number, its last, why) by episode,
        which its connection keeps until the robot ends it (direct_observe._note_refusals)."""
        with self._cv:
            said, self._refused = self._refused, {}
            return said

    def no_room(self, episode: Optional[str]) -> Optional[str]:
        """Why the worker had no room for observations of `episode` that it has not taken since - None once it has
        taken each of those, whatever the robot has handed over after them: an act after them waits for them (settled),
        and none does once they are in.
"""
        with self._cv:
            return self._full.get(episode, (None, 0))[0]

    def settled(self, episode: Optional[str], before: int, timeout_s: float, *, or_full: bool = False) -> bool:
        """Wait until each number of `episode` under `before` was taken or refused, `timeout_s` at most - and, `or_full`,
        no longer than until its worker has no room for some (no_room) - whatever the robot hands over after them, which
        flush waits for too: a camera on a thread of its own never leaves that done. What an act waits for, and what an
        answered one needs known. The worker is asked which it took (`ask`) once it has not said for ASK_GAP_S, as its
        answer to an act does - by the clock, as each observation handed over wakes this - and again as flush asks, no
        sooner than that."""
        at = time.monotonic()
        end, asked = at + timeout_s, None
        with self._cv:
            while any(s < before for s, f in self._pending.get(episode, ()) if f is not None):
                now = time.monotonic()
                if now >= end or self._closed or (or_full and episode in self._full):
                    return False
                if self._ask is not None and (now - at >= 0.5 or (asked != self._tickets and now - at >= ASK_GAP_S)):
                    asked, at = self._tickets, now
                    self._ask()
                self._cv.wait(min(end - now, ASK_GAP_S))
            return True

    def move(self, old: str, new: str) -> None:
        """The robot's episode goes on under another id (a reconnect, a copy that stopped): what is kept and waiting of
        it is the new id's, posted under it - what the worker had under the old one is not there."""
        with self._cv:
            kept, pending = self._kept.pop(old, {}), self._pending.pop(old, [])
            self._handed.setdefault(new, {}).update(self._handed.pop(old, {}))


            self._flying.pop(old, None)
            self._flying_bytes.pop(old, None)
            self._sizes.setdefault(new, {}).update(self._sizes.pop(old, {}))
            self._items.setdefault(new, {}).update(self._items.pop(old, {}))
            self._got.pop(old, None)
            self._open.difference_update((old, new))

            self._infos.setdefault(new, {}).update(self._infos.pop(old, {}))
            self._forget_held(old)
            self._forget_held(new)
            self._no_longer_full(old)
            self._read(old, lambda s: True)
            for state in (self._read_to, self._unreadable, self._whole):
                state.pop(old, None)
            if old in self._fits:
                self._fits[new] = self._fits.pop(old)
            if kept or pending:
                self._kept.setdefault(new, {}).update(kept)
                self._pending[new] = sorted({**dict(self._pending.get(new, [])), **kept, **dict(pending)}.items())
                self._cv.notify_all()

    def waiting(self) -> "tuple[int, Optional[float]]":
        """The bytes of the observations handed over that no post has taken yet, and when the oldest of them was handed
        over - None for none (video_line)."""
        size, since = 0, None
        with self._cv:
            for episode, items in self._pending.items():
                flying = self._flying.get(episode, ())
                waits = [(s, f) for s, f in items if f is not None and s not in flying]
                if waits:
                    at = self._handed.get(episode, {}).get(waits[0][0], time.monotonic())
                    size, since = size + sum(len(f) for _, f in waits), at if since is None else min(since, at)
        return size, since

    def oldest(self, episode: str) -> Optional[int]:
        """The first number kept of `episode`: None when none is."""
        with self._cv:
            kept = self._kept.get(episode)
            return min(kept) if kept else None

    def carry(self) -> dict[str, dict[int, Optional[bytes]]]:
        """Everything kept, by episode, for a stream to another worker to post again (it has none of it)."""
        with self._cv:
            return {e: dict(k) for e, k in self._kept.items() if k}

    def carry_blocks(self) -> dict[str, dict[int, tuple]]:
        """What each kept frame's references name, by episode and number, carried with carry()."""
        with self._cv:
            return {e: {s: i for s, i in infos.items() if s in self._kept.get(e, {})}
                    for e, infos in self._infos.items() if infos}

    def carry_sizes(self) -> dict[str, dict[int, int]]:
        """What each kept frame's bytes are to a worker (put's `size`), by episode and number, carried with carry()."""
        with self._cv:
            return {e: dict(sizes) for e, sizes in self._sizes.items() if sizes}

    def carry_handed(self) -> dict[str, dict[int, float]]:
        """When each kept frame was handed over (monotonic), by episode and number, carried with carry(): the stream
        after it trims by those times (_trim), not by when it was made."""
        with self._cv:
            return {e: {s: t for s, t in handed.items() if s in self._kept.get(e, {})}
                    for e, handed in self._handed.items() if handed}

    def end(self, episode: str) -> None:
        """The episode ended (or moved to another id): nothing of it is posted or kept any more."""
        with self._cv:
            self._pending.pop(episode, None)
            self._kept.pop(episode, None)
            self._handed.pop(episode, None)
            self._flying.pop(episode, None)
            self._flying_bytes.pop(episode, None)
            self._sizes.pop(episode, None)
            self._items.pop(episode, None)
            self._got.pop(episode, None)
            self._open.discard(episode)
            self._no_longer_full(episode)
            self._read(episode, lambda s: True)
            for said in (self._refused, self._fits, self._read_to, self._unreadable, self._whole):
                said.pop(episode, None)
            self._infos.pop(episode, None)
            self._forget_held(episode)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def _read(self, episode: str, which: Callable[[int], bool]) -> None:
        """Its worker keeps the numbers of `episode` that are `which` unread no more (under self._cv): its policy had
        them before a served act, they go again, or the episode went."""
        unread = self._unread.get(episode, {})
        for s in [s for s in unread if which(s)]:
            self._unread_bytes[episode] -= unread.pop(s)
        if not unread:
            self._unread.pop(episode, None)
            self._unread_bytes.pop(episode, None)

    def _no_longer_full(self, episode: str) -> None:
        """Its worker took each of `episode` it had no room for, or nothing more of it goes there (under self._cv)."""
        for state in (self._full, self._window, self._room_wait, self._try_at, self._later):
            state.pop(episode, None)
        for said in (self._has_room, self._said_so):
            said.discard(episode)

    def _left_out(self, episode: str, batch: list[tuple[int, Optional[bytes]]], why: str) -> None:
        """The worker refused `batch` for good (under self._cv): its frames are never posted again - their numbers go as
        left out, ahead of what waits, so no act waits for them - and which and why are kept for its connection, which
        answers no act of the episode after (refusals). Numbers left out that are refused as well are dropped: nothing
        more can be said of them."""
        pending = self._pending.get(episode)
        if pending is None:
            return
        numbers = {s for s, _ in batch}
        rest = [(s, f) for s, f in pending if s not in numbers]
        self._forget_held(episode)
        if all(f is None for _, f in batch):
            self._pending[episode] = rest
            return
        if self._on_left_out is not None:
            more = set(self._on_left_out(episode, {s for s, f in batch if f is not None}))
            flying = self._flying.get(episode, set())
            more &= {s for s, f in rest if f is not None and s not in flying}
            numbers |= more
            rest = [(s, f) for s, f in rest if s not in more]
        kept = self._kept.get(episode, {})
        for s in numbers & kept.keys():
            kept[s] = None
        self._pending[episode] = [*((s, None) for s in sorted(numbers)), *rest]
        refused = [s for s, f in batch if f is not None]
        self._refused.setdefault(episode, (min(refused), max(refused), why))

    def _goes_again(self, episode: str, batch: list[tuple[int, Optional[bytes]]], exc: BaseException, size: int,
                    took: Optional[float]) -> bool:
        """Whether a post its worker refused, of `size` bytes that took `took` to send, goes again, all of it, in its
        place (under self._cv), with every block it names: one of several observations too large together, soon, in
        posts of half as many, so one that does not fit alone is refused alone, for good (_fits); and one the worker had
        no room for yet (FRAMES_OVER_LIMIT), its first observation alone and the rest once that is taken (_window) -
        once the worker says it has room (_asks_room), or, of one that does not say, after a wait (_room_waits), three
        times what it takes to send at least: on a slow line the tries are a quarter of what goes up at most. One
        refused though the worker said it had room waits as long before it is asked of again: its word is of its room
        alone, not of its blocks, and another robot may have taken it since. Those on their way as one is refused are of
        the same try. One refused for its blocks, more of them than the worker keeps, goes with none of them, its
        observations whole (_whole_of), and at once, as that takes none of the room they lacked: a worker that makes no
        room for blocks would refuse them for good, and the episode's go whole from then on; one that does may have none
        till it has read what waits for them.
        WHY one alone: as many went as the line took, so all that waited went up again each time and was refused - 205
        MB in 10 s of a robot that made 6.
"""
        if getattr(exc, "status", None) != 413 or episode not in self._pending:
            return False
        frames, now = sum(f is not None for _, f in batch), time.monotonic()
        full = exc.details.get("reason") == FRAMES_OVER_LIMIT
        if not full and frames < 2:
            return False
        self._forget_held(episode)
        if not full:
            self._fits[episode] = frames // 2
            self._later[episode] = now + RETRY_S
            return True
        last = max((s for s, f in batch if f is not None), default=-1)
        self._full[episode] = (str(exc), max(last, self._full.get(episode, ("", -1))[1]))
        self._window[episode] = 1
        on_its_word = episode in self._said_so
        for said in (self._has_room, self._said_so):
            said.discard(episode)
        if self._as_whole is not None and " of blocks" in str(exc):
            only = self._whole.setdefault(episode, set())
            if self._makes_room is None or not self._makes_room():
                self._whole[episode] = None
            elif only is not None:
                only.update(s for s, f in batch if f is not None)
            self._try_at[episode] = self._later[episode] = now
            return True
        least, most = _room_waits(size // max(1, frames))
        wait = min(max(self._room_wait.get(episode, 0.0), least), most)
        if not self._flying.get(episode):
            self._room_wait[episode] = 2 * wait
        self._try_at[episode] = now + max(wait, 3 * (took or 0.0) / max(1, frames))
        self._later[episode] = self._try_at[episode] if on_its_word else min(self._try_at[episode], now + ROOM_ASK_S)
        return True

    def _asks_room(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> bool:
        """Whether `batch`, of an episode its worker had no room for, waits (under self._cv): its worker asked whether
        it has room for the first of it now, and what it says waited for (_said_room) - or, of one that does not say,
        the wait for a try not over yet (_goes_again)."""
        if episode not in self._full or episode in self._has_room:
            return False
        now, first = time.monotonic(), [(s, f) for s, f in batch if f is not None][:1]
        if not first:
            return False
        if self._ask_room is not None and self._ask_room(
                episode, first[0][0], self._weigh(episode, first)[first[0][0]],
                lambda room: self._said_room(episode, room)):
            self._later[episode] = now + ROOM_ANSWER_S
            return True
        self._later[episode] = self._try_at.get(episode, 0.0)
        return self._later[episode] > now

    def _said_room(self, episode: str, room: Optional[bool]) -> None:
        """What its worker said of its room for the next of `episode` (from the stream's thread): that goes, or is asked
        of again in a moment. None - it gave no answer: that goes as a try, once its wait is over, as of one that does
        not say. Asked again instead, it never went at all."""
        with self._cv:
            if episode in self._full:
                if room is False:
                    self._later[episode] = time.monotonic() + ROOM_ASK_S
                else:
                    self._has_room.add(episode)
                    if room:
                        self._said_so.add(episode)
                    self._later[episode] = 0.0 if room else self._try_at.get(episode, 0.0)
                self._cv.notify_all()

    def _next(self) -> Optional[tuple[str, list[tuple[int, Optional[bytes]]], bool]]:
        """What a free post takes (under self._cv): of the first episode with numbers waiting that are not on their way,
        those, MAX_BATCH at most, and whether it goes alone - an episode not open goes one post at a time, and only once
        nothing of it is on its way (module docstring); None when no post may go - the worker asked which it took, where
        that is what one waits for and it was not asked since. Nothing of it counted yet: the blocks it carries are
        counted once it goes (_carries) - a pick the stream has no room for is picked again, and counted then."""
        behind = False
        now = time.monotonic()
        for episode, items in self._pending.items():
            flying = self._flying.get(episode)
            alone = episode not in self._open
            if (flying and alone) or now < self._later.get(episode, 0.0):
                continue



            first = alone and self._streaming is not None and self._streaming()
            most = min(1 if first else MAX_BATCH, self._fits.get(episode, MAX_BATCH),
                       self._window.get(episode, MOST_ON_THEIR_WAY) - len(flying or ()))
            waiting = [(s, f) for s, f in items if not flying or s not in flying]
            batch = waiting[:max(0, most)]
            if batch and self._latest is not None and not (self._video is not None and self._video(episode)) \
                    and self._latest():
                batch = self._newest(episode, batch)
            fitting = self._fitting(episode, batch)
            if not fitting:
                behind = behind or bool(flying and waiting)
            elif not self._asks_room(episode, fitting):
                return episode, fitting, alone
        if behind and self._ask is not None and self._asked < self._turn == self._tickets:
            self._asked = self._tickets
            self._ask()
        return None

    def _weigh(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> dict[int, int]:
        """Each of `batch`'s bytes as its worker counts them (under self._cv): its frame, and the contents of the blocks
        that go with it (_carries)."""
        return {s: own + sum(contents) for s, (own, contents) in self._going(episode, batch).items()}

    def _going(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> "dict[int, tuple[int, list[int]]]":
        """Each of `batch`'s frame's bytes as its worker counts them, and the bytes of each block's content that goes
        with it (_carries) - or in it, where it goes whole (_whole_of) (under self._cv)."""
        infos, sizes = self._infos.get(episode, {}), self._sizes.get(episode, {})
        count = self._retention[episode].copy() if episode in self._retention else _blocks.Held()
        counted, out = self._counted.get(episode, ()), {}
        for s, f in batch:
            out[s] = (0 if f is None else sizes.get(s, len(f)), [])
            if f is not None and s in infos:
                used, contents, _ = infos[s]
                whole = self._goes_whole(episode, s)
                held = () if whole or s in counted else count.held()
                out[s][1].extend(len(contents[b]) for b in used if b not in held)
                if not whole:
                    count.use({b: len(contents[b]) for b in used})
        return out

    def _goes_whole(self, episode: str, number: int) -> bool:
        """Whether `number` of `episode` goes with no blocks (under self._cv)."""
        only = self._whole.get(episode, ())
        return only is None or number in only

    def _whole_of(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> list[tuple[int, Optional[bytes]]]:
        """`batch` of an episode some of which goes with no blocks (_whole): each such frame with their contents in it,
        kept so from now on (under self._cv)."""
        infos, out = self._infos.get(episode, {}), []
        for s, f in batch:
            info = infos.pop(s, None) if self._goes_whole(episode, s) else None
            if f is not None and info is not None:
                head, contents = frame(s, b""), info[1]
                sizes = self._sizes.setdefault(episode, {})
                sizes[s] = sizes.get(s, len(f)) + sum(map(len, contents.values()))
                f = frame(s, self._as_whole(f[len(head):], contents))
                self._count_items(episode, s, f)
                if s in self._kept.get(episode, {}):
                    self._kept[episode][s] = f
            out.append((s, f))
        changed = dict(out)
        self._pending[episode] = [(s, changed.get(s, f)) for s, f in self._pending[episode]]
        return out

    def _fitting(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> list[tuple[int, Optional[bytes]]]:
        """The start of `batch` that may go now (under self._cv), with what is on its way of the episode
        (_most_on_way) - none where that has no room for its first - and an observation larger than that with nothing
        on its way, as one post; of one whose frames hold video, VIDEO_POST_BYTES of it, or one observation; and what
        one post may hold compressed (MAX_POST_ITEMS, MAX_POST_BYTES), each block that goes with it counted as a
        compressed item, as it is where that pays, or one observation (observe() refuses one past that alone)."""
        on_way = self._flying_bytes.get(episode, {})
        going, total, flying, size = self._going(episode, batch), sum(on_way.values()), bool(on_way), 0
        video = len(batch) > 1 and self._video is not None and self._video(episode)
        counted, items, held = self._items.get(episode, {}), 0, 0
        for n, (s, f) in enumerate(batch):
            own, contents = going[s]
            weight = own + sum(contents)
            total, size = total + weight, size + weight
            if (n or flying) and total > self._most_on_way(episode, total, len(on_way) + n + 1):
                return batch[:n]
            if video and size > VIDEO_POST_BYTES and size > weight:
                return batch[:n]
            many, turned, _ = counted.get(s, (0, 0, 0)) if f is not None else (0, 0, 0)
            items, held = items + many + len(contents), held + turned + sum(contents)
            if n and (items > MAX_POST_ITEMS or held > MAX_POST_BYTES):
                return batch[:n]
        return batch

    def _most_on_way(self, episode: str, size: int, numbers: int) -> int:
        """The most bytes of `episode` on their way at once, with `size` of it, and that many `numbers`, on their way
        (under self._cv): ON_THEIR_WAY_BYTES - or UNSURE_BYTES, where its worker may have no room for them."""
        unsure = (episode in self._full or len(self._unread.get(episode, ())) + numbers > KEPT_FRAMES
                  or self._unread_bytes.get(episode, 0) + size > KEPT_BYTES)
        return UNSURE_BYTES if unsure else ON_THEIR_WAY_BYTES

    def _asks(self, episode: str, on_way: int, more: int) -> bool:
        """Whether the worker is asked which it took behind a post of `more` numbers that makes `on_way` of `episode` on
        their way (under self._cv): it says so unasked of a refusal alone, and past the most on their way no other goes
        till it does. Behind each of a window; else from half the most on, each MAX_BATCH of them, so its word comes
        well before - and always behind the one that comes to the most, or none would ever go again - as from half the
        most bytes on (_run)."""
        return (episode in self._window or on_way >= MOST_ON_THEIR_WAY
                or (on_way >= MOST_ON_THEIR_WAY // 2 and on_way // MAX_BATCH > (on_way - more) // MAX_BATCH))

    def _newest(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> list[tuple[int, Optional[bytes]]]:
        """`batch` with every frame but its newest left out (under self._cv), for a worker whose policy reads each act's
        latest observation alone (latest): a frame a newer one stood behind before it was posted is none it reads - its
        number goes as left out, so no act waits for it, and it is kept as left out for a worker that asks for it again.
        Only frames not yet posted: one on its way, or posted, goes as it is - nor one its worker has and cannot read
        (_unreadable).
"""
        framed = [s for s, f in batch if f is not None]
        stale = set(framed[:-1]) - self._unreadable.get(episode, set())
        if not stale:
            return batch
        kept = self._kept.get(episode, {})
        for s in stale & kept.keys():
            kept[s] = None
        self._pending[episode] = [(s, None if s in stale else f) for s, f in self._pending[episode]]
        self.dropped += len(stale)
        return [(s, None if s in stale else f) for s, f in batch]

    def _trim(self, episode: str) -> None:
        """While posts do not land - the last that ended did not (_lost), or none did for waits.FRESH_S, as one to a
        server gone waits to open its stream - the frames of `episode` waiting here that its next act is never answered
        from left out as newer ones come, their bytes let go (under self._cv): every one before the newest where its
        worker's policy reads each act's newest alone (latest). Where it reads each one, none while what waits fits what
        its worker keeps of the episode (_worker_keeps): the worker it is on, there again, takes every one and the episode goes
        on. Past that no worker takes them whole, and each handed over more than waits.FRESH_S before the newest goes,
        as direct_observe._Held trims what is held while no worker is there. Not one on its way, nor one its worker
        cannot read, nor any of an episode whose frames hold video: the frames after one are decoded from it.
        WHY: its server gone with the connection to it still standing - an act that gave up does not end that - a robot's
        camera went on into this queue, posted to nothing: 30 Hz of 640x480 kept 1.3 GB after 50 s, and grew till the
        server was back.

        WHY none of a policy that reads each while they fit: it reads every frame, and the frames handed over while its
        line to the worker it was on was cut for longer than FRESH_S, left out, ended the episode the worker still held.
        


"""
        from ..act import waits

        if not self._lost and time.monotonic() - self._landed_at <= waits.FRESH_S:
            return
        handed, flying = self._handed.get(episode, {}), self._flying.get(episode, set())
        unreadable = self._unreadable.get(episode, set())
        framed = [s for s, f in self._pending.get(episode, ()) if f is not None and s not in flying]
        if self._video is not None and self._video(episode):







            if not framed or self._worker_keeps(episode):
                return
            gone = set(framed)
            self._drop(episode, gone)
            if self._on_left_out is not None:
                self._on_left_out(episode, gone)
            return
        if len(framed) < 2:
            return
        newest_alone = self._latest is not None and self._latest()
        if not newest_alone and self._worker_keeps(episode):
            return
        at = handed.get(framed[-1], 0.0)
        stale = {s for s in framed[:-1] if s not in unreadable
                 and (newest_alone or at - handed.get(s, at) > waits.FRESH_S)}
        if stale:
            self._drop(episode, stale)

    def _drop(self, episode: str, numbers: set[int]) -> None:
        """Frames `numbers` of `episode`, waiting here, left out and their bytes let go (under self._cv, _trim)."""
        kept, infos, sizes = self._kept.get(episode, {}), self._infos.get(episode, {}), self._sizes.get(episode, {})
        items = self._items.get(episode, {})
        for s in numbers:
            if s in kept:
                kept[s] = None
            infos.pop(s, None)
            sizes.pop(s, None)
            items.pop(s, None)
        self._pending[episode] = [(s, None if s in numbers else f) for s, f in self._pending[episode]]
        self.dropped += len(numbers)

    def lost(self) -> bool:
        """Whether the last of its posts that ended did not land - its worker not reached, its server gone - and none
        has landed since (_lost): what waits here then waits for no slow line (direct_observe._hand_over)."""
        with self._cv:
            return self._lost

    def _worker_keeps(self, episode: str) -> bool:
        """Whether the frames of `episode` here - waiting, or on their way - with those its worker took that its policy
        has not read (_unread) fit what a worker keeps of an episode, KEPT_FRAMES and KEPT_BYTES (under self._cv): each
        frame as its worker counts it, the blocks that go with it too (_weigh).
        WHY the blocks: a large array - a float32 depth picture, a point cloud, cameras stacked as (N, H, W, 3) - goes as
        blocks beside its frame, a few bytes; counted by the frame alone, KEPT_BYTES held nothing of it, and 953 frames
        of 240x320 float32 depth (293 MB) waited where FRESH_S kept 151 (46 MB)."""
        here = [(s, f) for s, f in self._pending.get(episode, ()) if f is not None]
        size = sum(self._weigh(episode, here).values())
        return (len(self._unread.get(episode, ())) + len(here) <= KEPT_FRAMES
                and self._unread_bytes.get(episode, 0) + size <= KEPT_BYTES)

    def picked(self, episode: Optional[str], timeout_s: float) -> bool:
        """Wait until every observation of `episode` handed over is queued on the robot's stream - behind what came
        before it, in the order handed over - `timeout_s` at most, so an act goes behind them on the same connection
        (worker_transport.post_act). Not while posts are held back after one did not land: the act goes, and meets what
        is wrong. True once none waits."""
        end = time.monotonic() + timeout_s
        with self._cv:
            while not self._closed:
                flying = self._flying.get(episode, set())
                waiting = any(s not in flying for s, _ in self._pending.get(episode, ()))
                if not waiting and self._turn == self._tickets:
                    return True
                left = end - time.monotonic()
                if left <= 0 or max(self._hold, self._later.get(episode, 0.0)) > time.monotonic():
                    return False
                self._cv.wait(left)
            return True

    def _carries(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> dict:
        """The blocks a batch of `episode` carries (under self._cv), id -> (content, path): of each frame posted here
        the first time, in order, those its worker is not counted on to hold (blocks.Held); of one posted before - sent
        again, or a post that did not land - every one: its worker may lack them."""
        infos = self._infos.get(episode)
        if not infos:
            return {}
        count = self._retention.setdefault(episode, _blocks.Held())
        counted = self._counted.setdefault(episode, set())
        out: dict = {}
        for s, f in batch:
            info = infos.get(s) if f is not None else None
            if info is None:
                continue
            used, contents, paths = info
            if s in counted:
                need = used
            else:
                counted.add(s)
                held = count.held()
                need = [b for b in used if b not in held]
                count.use({b: len(contents[b]) for b in used})
            for b in need:
                out.setdefault(b, (contents[b], paths.get(b, ())))
        return out

    def _forget_held(self, episode: str) -> None:
        """What `episode`'s worker holds, counted from nothing again (under self._cv): its next frames carry every
        block they name - a post that did not land or was refused, a worker that said it lacks some."""
        self._retention.pop(episode, None)
        self._counted.pop(episode, None)

    def _queue_in_turn(self, ticket: int, body: Optional[bytes], episode: str, alone: bool,
                       numbers: set[int], batch: list[tuple[int, Optional[bytes]]]) -> bool:
        """Queue a picked post on the robot's stream once every one picked before it was queued (its `ticket`), so the
        worker reads them in the order picked: True, the post done once taken or answered (_after, from the stream's
        thread) - False when no stream is open now, or there is no body: the post goes by `post`. An episode's first
        post queued there opens it at once where it is one observation's: the worker reads it first. One of several may
        be refused for its size, and go again as smaller ones: what went behind it meanwhile would begin the episode
        there, and those before it be dropped. So that is asked of at once (_run), and the next goes once it is taken,
        one round trip later."""
        with self._cv:
            while self._turn != ticket and not self._closed:
                self._cv.wait()
            queued = False
            if body is not None and not self._closed:
                size = len(body)

                def done(exc: Optional[BaseException], took: Optional[float]) -> None:
                    self._after(episode, batch, numbers, alone, size, exc, took)
                try:
                    queued = bool(self._submit(body, episode, done=done))
                except Exception:
                    queued = False
            if queued and alone and len(numbers) == 1:
                self._open.add(episode)
            self._turn += 1
            self._cv.notify_all()
            return queued

    def _landed(self, episode: str, numbers: set[int]) -> dict[int, int]:
        """A post came back, answered or not (under self._cv): its numbers are no longer on their way. The bytes of
        each, as its worker counts them."""
        self._busy -= 1
        flying, on_way = self._flying.get(episode), self._flying_bytes.get(episode, {})
        weights = {n: on_way.pop(n) for n in numbers if n in on_way}
        if flying is not None:
            flying -= numbers
            if not flying:
                del self._flying[episode]
        return weights

    def _run(self) -> None:
        """One of the stream's IN_FLIGHT threads: a post at a time."""
        while True:
            with self._cv:
                while True:
                    if self._closed:
                        return
                    held = self._hold - time.monotonic()
                    picked = self._next() if held <= 0 else None
                    if picked is not None:
                        break
                    if held <= 0:
                        now = time.monotonic()
                        held = min((at - now for e, at in self._later.items() if at > now and self._pending.get(e)),
                                   default=0.0)
                    self._cv.wait(held if held > 0 else None)


                full = self._room is not None and not self._room(0.0)
                if not full:
                    episode, batch, alone = picked



                    if episode in self._whole:
                        batch = self._whole_of(episode, batch)
                    on_way, weights = self._flying_bytes.setdefault(episode, {}), self._weigh(episode, batch)
                    on_way.update(weights)
                    carries = self._carries(episode, batch)
                    numbers = {s for s, _ in batch}
                    self._flying.setdefault(episode, set()).update(numbers)
                    self._busy += 1
                    if sum(weights.values()) >= ASK_AGAIN_BYTES:
                        self._has_room.discard(episode)
                    size = sum(on_way.values())
                    ask = self._ask is not None and (
                        (alone and len(numbers) > 1)
                        or 2 * size >= self._most_on_way(episode, size, len(on_way))
                        or self._asks(episode, len(self._flying[episode]), len(numbers)))
                    ticket = None
                    if self._submit is not None:
                        ticket, self._tickets = self._tickets, self._tickets + 1
            if full:
                self._room(_ROOM_WAIT_S)
                continue
            queued, body = False, None
            try:

                blocks = {b: (self._content(p, c) if self._content is not None else c)
                          for b, (c, p) in carries.items()} or None
                body = _body(episode, batch, blocks)
            finally:
                if ticket is not None:
                    queued = self._queue_in_turn(ticket, body, episode, alone, numbers, batch)
            if queued:
                if ask:
                    with self._cv:
                        self._asked = max(self._asked, ticket + 1)
                    self._ask()
                continue
            t0 = time.monotonic()
            try:
                self._post(body, episode)
            except Exception as exc:
                self._after(episode, batch, numbers, alone, len(body), exc, None)
                continue
            self._after(episode, batch, numbers, alone, len(body), None, time.monotonic() - t0)

    def _after(self, episode: str, batch: list[tuple[int, Optional[bytes]]], numbers: set[int], alone: bool,
               size: int, exc: Optional[BaseException], took: Optional[float]) -> None:
        """A post done - answered, or taken on the robot's stream (from its thread), its writing having taken `took` -
        or refused (`exc`: for good, left out; for want of room or too large as one, kept and sent again) or lost (kept,
        and tried again)."""
        if exc is None and took is not None and self._on_posted is not None:
            self._on_posted(size, took)
        with self._cv:
            weights = self._landed(episode, numbers)
            if exc is not None:
                if _refused(exc):
                    if not self._goes_again(episode, batch, exc, size, took):
                        self._left_out(episode, batch, str(exc))
                else:


                    self._open.discard(episode)
                    self._forget_held(episode)
                    self._hold = time.monotonic() + self._wait
                    self._wait = min(self._wait * 2, RETRY_CAP_S)
                    self._lost = True
                self._cv.notify_all()
                return
            self._wait, self._hold, self._lost, self._landed_at = RETRY_S, 0.0, False, time.monotonic()
            for state in (self._room_wait, self._try_at):
                state.pop(episode, None)
            self._said_so.discard(episode)
            kept = self._kept.get(episode)
            if kept:
                unread, read_to = self._unread.get(episode, {}), self._read_to.get(episode, -1)
                new = {s: w for s, w in weights.items() if w and s > read_to and s not in unread}
                if new and len(unread) <= KEPT_FRAMES:
                    self._unread.setdefault(episode, {}).update(new)
                    self._unread_bytes[episode] = self._unread_bytes.get(episode, 0) + sum(new.values())
                self._got.setdefault(episode, set()).update(s for s, f in batch if f is not None and s in kept)
            if episode in self._unreadable:
                self._unreadable[episode] -= numbers
            if episode in self._window:

                self._window[episode] = min(MOST_ON_THEIR_WAY, self._window[episode] + len(numbers))
            if episode in self._pending:
                self._pending[episode] = [(s, f) for s, f in self._pending[episode] if s not in numbers]
                last = self._full.get(episode, ("", -1))[1]
                if not any(s <= last for s, f in self._pending[episode] if f is not None):
                    self._no_longer_full(episode)
                if alone:


                    self._open.add(episode)
            self._cv.notify_all()
