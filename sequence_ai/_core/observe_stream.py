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
again from the first it names (resend), but where that one is on its way still, which an act waits for (on_its_way) →
ones its worker has no room for yet - more than it keeps before its policy reads them - or that are too large together
for one post go again, in their order, fewer at once (_goes_again), and what comes after those it had no room for goes
once it says it has room, till it takes one of them (_asks_room); an act waits for them all (no_room, settled) → ones
the worker refuses for good are never posted again: their numbers go as left out (`skipped`), so no act waits for them,
and no act of their episode is answered until it ends (refusals, direct_observe._raise_refused).

WHY nothing is left out for want of room: an act would then be answered from an observation older than the robot's
newest, with a warning alone, and a policy that keeps each observation would have a gap in its state. What waits is no
more than is kept anyway: everything since the last served act is (below). WHY an episode with one refused for good is
answered no more: its acts would read the one before it, as long as no later one was kept. A stream that lost frames for
good goes on from a forced keyframe.

WHY several posts on their way at once: one at a time, a frame made while a post is on its way waits for that post's
answer - a round trip - before it goes, and every frame does once the round trip passes the frame interval.
WHY an episode's first post goes alone: the worker counts an episode whole from the first number it is sent - a robot
moved to it sends what it kept since its last served act - so a later post of it that came first would have it count
from there and drop those before; once that first post is answered the worker knows where the episode begins. A post
that did not land, and a resend, make the next post of the episode go alone again: the worker may be another one
(restarted).
WHY an episode whose frames hold video posts as any other, several at once: its worker drops the frames after a refused
or missing one up to the next keyframe, its episode going on, and the robot forces that keyframe as the refusal comes
back (marked_observe.left_out), so about one round trip of frames goes.
WHY a frame handed again as it is goes once: a stream to another worker posts what the one before kept - the same
frames. Handed while the first is on its way, the second is dropped as the first is answered; handed after, it would go
again and say the robot switched after an act there was answered.
WHY everything since the last served act is kept, not only what the worker has not said it has: a worker that restarts,
or another one after a reconnect, has none of them, and the next act's frames must still be whole there. Of a robot that
asks for no action, as much as a worker keeps of an episode, and the last KEEP_SERVED_S of it (_forget_old).
WHY numbers left out one after another wait as one, and go in one post: a camera goes on while the robot's server is
gone, each picture left out for the next. An entry each, a quarter of an hour of 30 Hz is 27,000 of them, all gone
through at every observe() and every post: sent MAX_BATCH a post, they hold the first act after it back 20 s.
WHY packed when handed over: what msgpack cannot carry is refused to the robot's own call, as an act's inputs are, and
the thread that posts never meets it - a post that can never be made would otherwise be tried for good, and hold back
every observation behind it.
WHY a picture's differences are looked at once more as a post is made (_as_read): it was packed for the worker the robot
was on then, and goes to the one it is on now - carried there, or the same address started again - which may not turn
them back. What is kept stays as it was packed.
"""
from __future__ import annotations

import functools
import math
import struct
import threading
import time
from typing import Any, Callable, Optional, Sequence

from ..errors import AuthError, SequencesError, StreamRefused
from . import blocks as _blocks
from . import compress as _compress
from . import msgpack_io as _msgpack





RESUME_FORMAT = "x-seq-resume/1"




SWITCHED_HEADER = "X-Seq-Switched"


ACTED_HEADER = "X-Seq-Acted"



LATEST_FORMAT = "x-seq-latest/1"


ROOM_FORMAT, ROOM_PATH = "x-seq-room/1", "/observe/room"



TEXT_FORMAT = "x-seq-text/1"



LOST_FORMAT, ASKS_LOST_HEADER, EPISODE_LOST = "x-seq-lost/1", "X-Seq-Asks-Lost", "episode_lost"


READS_NONE = "reads_none"
FRAMES_MISSING = "frames_missing"


_LACKS_BLOCK = "names a block"




NO_PLACE = "no_place"
PATH = "/observe"



MAX_BATCH, VIDEO_POST_BYTES = 64, 64 * 1024



IN_FLIGHT = 8

_ROOM_WAIT_S = 0.05


RETRY_S, RETRY_CAP_S = 0.05, 2.0

STARTS_RETRY_S = 0.5



ROOM_RETRY_CAP_S = 0.25




MOST_ON_THEIR_WAY = 512




ON_THEIR_WAY_BYTES = 16 * 1024 * 1024




UNSURE_BYTES = 2 * 1024 * 1024
KEPT_FRAMES, KEPT_BYTES = 960, 60 * 1024 * 1024


ROOM_ASK_FIRST_S, ROOM_ASK_S, ROOM_ANSWER_S = 0.02, 0.25, 5.0



MAX_STREAM_BYTES = 64 * 1024 * 1024
LARGEST_BYTES = MAX_STREAM_BYTES - 64 * 1024





MAX_POST_ITEMS, MAX_POST_BYTES = 4096, 2 * MAX_STREAM_BYTES

ASK_GAP_S = 0.02
FRAMES_OVER_LIMIT = "frames_over_limit"


KEEP_SERVED_S = 5.0



KEEP_VIDEO_S = 2.0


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
    found = [0, 0, 0, []]
    _skim(memoryview(packed_frame), 0, found)
    return found[0], found[1], found[2]


def differences_in(packed_frame: bytes) -> "list[tuple[int, int]]":
    """Where each picture packed as its differences (compress.DIFF) begins and ends in a packed frame, in order."""
    if _COMPRESSED_ITEM not in packed_frame:
        return []
    found, data = [0, 0, 0, []], memoryview(packed_frame)
    _skim(data, 0, found)
    return [(begin, end) for begin, end in found[3] if _DIFF_CODEC in bytes(data[begin:begin + 48])]


def plain(packed_frame: bytes) -> bytes:
    """A packed frame as a worker that turns no picture's differences back reads it: each picture packed as those
    as it is instead, and not a byte of the rest changed - the same frame where it holds none."""
    data, parts, at = memoryview(packed_frame), [], 0
    for begin, end in differences_in(packed_frame):
        parts += [data[at:begin], _msgpack.pack(_compress.undiffed(_msgpack.unpack(bytes(data[begin:end]))))]
        at = end
    return b"".join([*parts, data[at:]]) if parts else packed_frame




_SKIP = {0xC0: 0, 0xC2: 0, 0xC3: 0, 0xCA: 4, 0xCB: 8, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8, 0xD0: 1, 0xD1: 2, 0xD2: 4,
         0xD3: 8, 0xD4: 2, 0xD5: 3, 0xD6: 5, 0xD7: 9, 0xD8: 17}
_LENGTH = {0xC4: (">B", 0), 0xC5: (">H", 0), 0xC6: (">I", 0), 0xD9: (">B", 0), 0xDA: (">H", 0), 0xDB: (">I", 0),
           0xC7: (">B", 1), 0xC8: (">H", 1), 0xC9: (">I", 1)}
_COUNT = {0xDC: ">H", 0xDD: ">I", 0xDE: ">H", 0xDF: ">I"}
_UINT = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q"}


_MARK_KEY, _N_KEY, _COMPRESSED = b"\xa7__seq__", b"\xa1n", b"\xaacompressed"

_COMPRESSED_ITEM = _MARK_KEY + _COMPRESSED

_DIFF_CODEC = _compress.DIFF.encode()
_MARKED = (b"\xa5video", b"\xa5depth", b"\xa7tactile")


def _skim(data: memoryview, at: int, found: list) -> int:
    """Where the msgpack value at `at` of `data` ends, each compressed item in it counted into `found` (items_in) - and
    where each begins and ends, in order, in its last."""
    begin, code = at, data[at]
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
    inner, mark, said = [0, 0, 0, []], None, None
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
        found[3].append((begin, at))
    elif mark not in _MARKED:
        found[0], found[1], found[2] = found[0] + inner[0], found[1] + inner[1], max(found[2], inner[2])
        found[3] += inner[3]
    return at


def _body(episode: str, batch: list[tuple[int, Optional[bytes]]], left_out: list[int],
          blocks: Optional[dict] = None) -> bytes:
    """One POST /observe body, ObserveRequest as msgpack: the batch's frames as they were packed when handed over (never
    packed again), its numbers left out - `left_out`, each of them -, and - `blocks`, by id - the contents of the blocks
    its frames name that its worker does not hold (ObserveRequest.blocks)."""
    frames = [f for _, f in batch if f is not None]
    head = bytes((0x90 | len(frames),)) if len(frames) <= 15 else struct.pack(">BH", 0xDC, len(frames))
    tail = (_msgpack.pack("blocks"), _msgpack.pack(blocks)) if blocks else ()
    return b"".join((bytes((0x83 + bool(blocks),)), _msgpack.pack("episode_id"),
                     _msgpack.pack(episode), _msgpack.pack("frames"), head, *frames, _msgpack.pack("skipped"),
                     _msgpack.pack(left_out), *tail))


def _runs(numbers: Sequence[int]) -> list[tuple[int, int]]:
    """`numbers`, in order, as those that follow one right after another: the first and the last of each."""
    if isinstance(numbers, range) and numbers.step == 1:
        return [(numbers[0], numbers[-1])] if numbers else []
    out: list[tuple[int, int]] = []
    for s in numbers:
        if out and out[-1][1] == s - 1:
            out[-1] = (out[-1][0], s)
        else:
            out.append((s, s))
    return out


def _refused(exc: BaseException) -> bool:
    """Whether a post's failure is its worker's answer that it will not keep it - past what it keeps for an episode, a
    body it cannot read - which no later try changes, as opposed to one that did not land or a busy or restarting
    worker. Never what opening the stream to it met - a network that lets no WebSocket through, something else
    answering at its address, a certificate that is not its own: no worker has seen the post, which goes again, and the
    act that needs it meets and says the same."""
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
    most, at 100 KB/s, 5 s at most, or at 500 KB/s where that is longer, 20 s at most. A fixed short wait would send
    large observations up several times over while the policy is busy."""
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
                 video: Optional[Callable[[str], bool]] = None,
                 begins: Optional[Callable[[str, int], bool]] = None, ask: Optional[Callable[[], None]] = None,
                 ask_room: Optional[Callable[..., bool]] = None,
                 whole: Optional[Callable[[bytes, dict], bytes]] = None,
                 makes_room: Optional[Callable[[], bool]] = None,
                 streaming: Optional[Callable[[], bool]] = None, opens: Optional[Callable[[], Any]] = None,
                 carried_handed: Optional[dict[str, dict[int, float]]] = None,
                 carried_from: Optional[dict[str, dict[int, int]]] = None,
                 carried_got: Optional[dict[str, set[int]]] = None,
                 takes_diffs: Optional[Callable[[], bool]] = None,
                 takes_texts: Optional[Callable[[], bool]] = None,
                 stays: Optional[Callable[[], bool]] = None, by_lines: bool = False,
                 says_lost: Optional[Callable[[], bool]] = None,
                 passed_by: Optional[Callable[[str, int, float], bool]] = None) -> None:
        self._post = post


        self._stays = stays










        self._submit, self._room, self._latest, self._video, self._begins = submit, room, latest, video, begins
        self._passed_by = passed_by

        self._ask = ask


        self._ask_room = ask_room


        self._says_lost = says_lost


        self._by_lines = by_lines


        self._streaming, self._opens = streaming, opens

        self._takes_diffs = takes_diffs

        self._takes_texts = takes_texts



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


        self.skips: Optional[str] = None


        self._lost_there: dict[str, str] = {}

        self._kept: dict[str, dict[int, Optional[bytes]]] = {}


        self._from: dict[str, dict[int, int]] = {}

        self._handed: dict[str, dict[int, float]] = {}
        self._forgot_at = 0.0


        self._flying: dict[str, set[int]] = {}
        self._flying_bytes: dict[str, dict[int, int]] = {}
        self._sizes: dict[str, dict[int, int]] = {}

        self._items: dict[str, dict[int, tuple[int, int, int]]] = {}


        self._got: dict[str, set[int]] = {}


        self._open: dict[str, Any] = {}
        self._busy = 0

        self._refused: dict[str, tuple[int, int, str]] = {}



        self._full: dict[str, tuple[str, int]] = {}
        self._window: dict[str, int] = {}
        self._fits: dict[str, int] = {}



        self._room_wait: dict[str, float] = {}
        self._try_at: dict[str, float] = {}
        self._ask_wait: dict[str, float] = {}
        self._has_room: dict[str, float] = {}
        self._said_so: set[str] = set()
        self._later: dict[str, float] = {}


        self._whole: dict[str, Optional[set[int]]] = {}

        self._unreadable: dict[str, set[int]] = {}



        self._read_to: dict[str, int] = {}
        self._unread: dict[str, dict[int, int]] = {}
        self._unread_bytes: dict[str, int] = {}




        self._turned: dict[str, dict[int, tuple[float, float, Optional[float], str]]] = {}
        self._let_in: dict[str, float] = {}
        self._crowd: dict[str, int] = {}


        self._wait, self._hold = RETRY_S, 0.0


        self._late: dict[str, int] = {}
        self._there: dict[str, int] = {}


        self._lost, self._landed_at, self._lost_at = False, time.monotonic(), 0.0

        self._starts, self._up_at = False, 0.0

        self._let_go: dict[str, tuple[int, int, int]] = {}
        self._closed = False
        for episode, kept in (carried or {}).items():
            infos, sizes = (carried_blocks or {}).get(episode, {}), (carried_sizes or {}).get(episode, {})
            handed = (carried_handed or {}).get(episode, {})
            got = (carried_got or {}).get(episode, set()) & kept.keys()
            if (carried_from or {}).get(episode):
                self._from[episode] = dict(carried_from[episode])
            for seq, packed_frame in sorted(kept.items()):
                self._queue(episode, seq, packed_frame, infos.get(seq), sizes.get(seq))
                if seq in handed:
                    self._handed[episode][seq] = handed[seq]
                    if seq not in got:

                        self._landed_at = min(self._landed_at, handed[seq])
            if got:
                self._got[episode] = got
                self._pending[episode] = [(s, f) for s, f in self._pending[episode] if s not in got]
            self._as_one(episode)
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

    def together(self) -> Any:
        """What is handed over within it (`with`) is there at once: a post that goes as it comes would take the first
        ones, of which a worker whose policy reads the newest alone needs none (_newest)."""
        return self._cv

    def leave_out(self, episode: str, numbers: Sequence[int]) -> None:
        """Numbers of `episode` that never go, said to its worker: no act waits for them."""
        with self._cv:
            self._leave_out(episode, numbers)
            self._cv.notify_all()

    def _leave_out(self, episode: str, numbers: Sequence[int]) -> None:
        for first, last in _runs(numbers):
            self._queue(episode, last, None)
            if first < last:
                self._from.setdefault(episode, {})[last] = first
        if numbers:
            self._as_one(episode)
        self.dropped += len(numbers)

    def _as_one(self, episode: str) -> None:
        """The numbers of `episode` left out that wait here one right after another made one, kept under the last of them
        (_from) - but those on their way, which land, or go again, as they went (under self._cv)."""
        flying, first = self._flying.get(episode, ()), self._from.get(episode, {})
        of_each = [of.get(episode, {}) for of in (self._kept, self._handed, self._infos, self._sizes, self._items)]
        out: list[tuple[int, Optional[bytes]]] = []
        for s, f in self._pending.get(episode, ()):
            if out and f is None and out[-1][1] is None and first.get(s, s) == out[-1][0] + 1 \
                    and s not in flying and out[-1][0] not in flying:
                before = out.pop()[0]
                first[s] = first.pop(before, before)
                for of in of_each:
                    of.pop(before, None)
            out.append((s, f))
        if out:
            self._pending[episode] = out
        if first:
            self._from[episode] = first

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
            turned = self._turned.get(episode, {})
            for s in [s for s in turned if s <= seq]:
                del turned[s]
            kept, handed = self._kept.get(episode), self._handed.get(episode, {})
            if kept:
                old = time.monotonic() - self._kept_for(episode, self._keep.s)
                self._forget(episode, [s for s in kept if s <= seq and handed.get(s, 0.0) <= old])

    def _kept_for(self, episode: str, seconds: float) -> float:
        """How long what was handed over of `episode` is kept: `seconds`, and KEEP_VIDEO_S more where its frames hold video
        and any of it is kept (under self._cv)."""
        return seconds + KEEP_VIDEO_S if seconds and self._video is not None and self._video(episode) else seconds

    def _forget(self, episode: str, numbers: list[int]) -> None:
        """Nothing more is kept of `numbers` of `episode`, which its worker has (under self._cv)."""
        self._got.get(episode, set()).difference_update(numbers)
        for of in (self._kept, self._from, self._handed, self._infos, self._sizes, self._items):
            its = of.get(episode, {})
            for s in numbers:
                its.pop(s, None)

    def _forget_old(self) -> None:
        """Once a second, the oldest of what its worker took of each episode since the last served act forgotten: past
        what a worker keeps of one (KEPT_FRAMES, KEPT_BYTES), and handed over more than KEEP_SERVED_S before the newest
        (under self._cv). A robot that asks for no action would keep every picture it made else, 80 MB a second of three
        cameras.
        WHY none is missed: they would only go again to the worker that has them, or to one that reads the episode back
        as saved 2 s before at most. Any other begins a new episode - as does, for want of them, a server of the robot's
        own started again before the episode's first act."""
        now = time.monotonic()
        if now - self._forgot_at < 1.0:
            return
        self._forgot_at = now
        for episode, kept in self._kept.items():
            handed, infos = self._handed.get(episode, {}), self._infos.get(episode, {})
            needed = {s for s, _ in self._pending.get(episode, ())} | self._unreadable.get(episode, set())
            old = max(handed.values(), default=now) - self._kept_for(episode, KEEP_SERVED_S)
            count, size, gone = 0, 0, []
            for s in sorted(kept, reverse=True):
                blocks = infos[s][1].values() if s in infos else ()
                count, size = count + 1, size + len(kept[s] or b"") + sum(map(len, blocks))
                if (count > KEPT_FRAMES or size > KEPT_BYTES) and s not in needed and handed.get(s, now) < old:
                    gone.append(s)
            self._forget(episode, gone)

    def resend(self, episode: str, first: int, timeout_s: float, before: int, *, block: bool = False,
               fresh_till: Optional[float] = None) -> bool:
        """The worker named `first` the first observation it is missing: every one kept from there (from the oldest
        kept, when it names one already forgotten) goes again, ahead of what is waiting, its first post alone - the
        worker may begin the episode anew from it; returns once those under `before`, the act's own number, are posted,
        or False when that took past `timeout_s`, or the worker has no room for some (no_room), which the act's next try
        waits for. Never once all are: with a camera on a thread of its own there is always one more, and the act would
        spend its whole bound here. `fresh_till`: settled's.
        `block`: the worker has `first`, and lacks a block that names (lacks_block) - a server started again since the
        robot last counted what it holds, or one that let the episode's blocks go for others'. Those it took whole are
        not sent again: the ones with blocks are, each block with the first of them, and none is left out for a newer
        one (_newest) - the worker has it already, as it cannot read it, and would go on refusing every act from it.
        WHY none of it waits for room: it may be that block alone the worker waits for, with all the room it has held by
        what came after."""
        with self._cv:
            kept, got = self._kept.get(episode, {}), self._got.get(episode, set())
            again = sorted((s, v) for s, v in kept.items() if s >= first) or sorted(kept.items())
            if block:
                infos = self._infos.get(episode, {})
                again = [(s, v) for s, v in again if s in infos or s not in got] or again
                self._unreadable.setdefault(episode, set()).update(s for s, _ in again if s in got)
            resent = {s for s, _ in again}
            has = resent & got
            waiting = [(s, v) for s, v in self._pending.get(episode, []) if s not in resent]
            self._pending[episode] = [*again, *waiting]
            got.difference_update(resent)



            self._open.pop(episode, None)
            self._forget_held(episode)
            self._read(episode, lambda s: s in resent)
            if episode in self._full and again:


                for state in (self._window, self._room_wait, self._try_at):
                    state.pop(episode, None)
                self._has_room[episode] = max(has, default=again[0][0])
            self._later.pop(episode, None)
            self._hold = 0.0
            self._cv.notify_all()
        return self.settled(episode, before, timeout_s, or_full=True, fresh_till=fresh_till)

    def on_its_way(self, episode: str, seq: int) -> bool:
        """Whether observation `seq` of `episode`, which an act's worker has just said it lacks, was never taken by it:
        waiting here, or on its way there. It comes without being sent again (settled waits for it) - at once where a
        post that did not land held it back, as its worker answers."""
        with self._cv:
            if not any(s == seq and f is not None for s, f in self._pending.get(episode, ())):
                return False
            self._later.pop(episode, None)
            self._hold = 0.0
            self._cv.notify_all()
            return True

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
        and none does once they are in. Told by everything waiting, which a camera on a thread of its own never leaves
        empty, each act after a backlog would wait for nothing."""
        with self._cv:
            return self._lacks_room(episode)

    def _lacks_room(self, episode: Optional[str]) -> Optional[str]:
        """no_room (under self._cv)."""
        if self.goes_nowhere(episode):
            return None
        (why, last), told = self._full.get(episode, (None, -1)), self._has_room.get(episode, -1)
        return why if any(told < s <= last for s, f in self._pending.get(episode, ()) if f is not None) else None

    def turned_away(self, episode: Optional[str], before: int, since: float) -> Optional[tuple[float, float, str]]:
        """From when and until when the worker had no room for `episode`'s numbers under `before` - until now, where it
        is not known to have any yet: one that went again may be on its way for seconds - and what it said. None where
        it turned none away, or had room for each it did before `since` (monotonic).
        WHY until it took the first again, not until it took each: a policy takes its observations at its own pace, and
        those behind them wait their turn, which is no wait for room.
        WHY until its last word at most, once that is waits.FRESH_S old: it may be gone, with no word of that, and what
        finds so is an act (DirectConnection.post) - which waits for room no longer then."""
        with self._cv:
            found = [one for one in self._kept_out(episode, before, time.monotonic()) if one[0] >= since]
        if not found:
            return None
        till, _, said = max(found)
        return min(first for _, first, _ in found), till, said

    def _kept_out(self, episode: Optional[str], before: int, now: float) -> list[tuple[float, float, str]]:
        """turned_away of each number, until when first (under self._cv)."""
        from ..act import waits

        if self.goes_nowhere(episode):
            return []
        turned, before = self._turned.get(episode, {}), self._reads_to(episode, before)
        word = max((last for _, last, _, _ in turned.values()), default=now)
        here = self._let_in.get(episode, now if now - word <= waits.FRESH_S else word)
        return [(here if room is None else room, first, said)
                for s, (first, _, room, said) in turned.items() if s < before]

    def _reads_to(self, episode: Optional[str], before: int) -> int:
        """An act numbered `before` reads its episode's observations under this (under self._cv): its own number - past
        it where, its worker turning them away, the newest before it were left out for newer ones: its worker has it
        wait for the first that was not (engine.stream before)."""
        if self._turned.get(episode):
            first = self._from.get(episode, {})
            for s, f in sorted(self._kept.get(episode, {}).items()):
                if f is None and first.get(s, s) < before <= s + 1:
                    before = s + 2
        return before

    def try_now(self, episode: str) -> None:
        """An act waits for `episode`'s observations: those its worker turned away go again at once - one on its way
        now, soon after it is turned away too - not once the wait after the last try (RETRY_CAP_S at most) is over,
        which may be long after there is room."""
        with self._cv:
            if self._turned.get(episode):
                self._wait, self._hold = RETRY_S, 0.0
                self._cv.notify_all()

    def settled(self, episode: Optional[str], before: int, timeout_s: float, *, or_full: bool = False,
                fresh_till: Optional[float] = None, turned: bool = False) -> bool:
        """Wait until each number of `episode` under `before` was taken or refused, `timeout_s` at most - and, `or_full`,
        no longer than until its worker has no room for some (no_room) - whatever the robot hands over after them, which
        flush waits for too: a camera on a thread of its own never leaves that done. What an act waits for, and what an
        answered one needs known. `fresh_till` (monotonic): when the act's picture is too old to move by - waited for no
        longer than that where the worker still has no room for one of them (turned_away). `turned`: nor longer than it
        is known to have turned any away - one that went since says nothing more of room, and an act finds that. The
        worker is asked which it took (`ask`) once it has not said for ASK_GAP_S, as its answer to an act does - by the
        clock, as each observation handed over wakes this - and again as flush asks, no sooner than that."""
        at = time.monotonic()
        end, asked = at + timeout_s, None
        with self._cv:
            while True:
                reads, now = self._reads_to(episode, before), time.monotonic()
                if not any(s < reads for s, f in self._pending.get(episode, ()) if f is not None):
                    return True
                if now >= end or self._closed or self.goes_nowhere(episode) or (
                        or_full and self._lacks_room(episode) is not None) or (
                        turned and not self._turned.get(episode)):
                    return False
                if fresh_till is not None and now > fresh_till and any(
                        till == now for till, _, _ in self._kept_out(episode, before, now)):
                    return False
                if self._ask is not None and (now - at >= 0.5 or (asked != self._tickets and now - at >= ASK_GAP_S)):
                    asked, at = self._tickets, now
                    self._ask()
                self._cv.wait(min(end - now, ASK_GAP_S))

    def move(self, old: str, new: str) -> None:
        """The robot's episode goes on under another id (a reconnect, a copy that stopped): what is kept and waiting of
        it is the new id's, posted under it - what the worker had under the old one is not there."""
        with self._cv:
            kept, pending = self._kept.pop(old, {}), self._pending.pop(old, [])
            self._handed.setdefault(new, {}).update(self._handed.pop(old, {}))
            self._from.setdefault(new, {}).update(self._from.pop(old, {}))


            self._flying.pop(old, None)
            self._flying_bytes.pop(old, None)
            self._sizes.setdefault(new, {}).update(self._sizes.pop(old, {}))
            self._items.setdefault(new, {}).update(self._items.pop(old, {}))
            self._got.pop(old, None)
            for begun in (old, new):
                self._open.pop(begun, None)

            self._infos.setdefault(new, {}).update(self._infos.pop(old, {}))
            self._forget_held(old)
            self._forget_held(new)
            self._no_longer_full(old)
            self._read(old, lambda s: True)
            for state in (self._read_to, self._unreadable, self._whole, self._turned, self._let_in, self._late,
                          self._there):
                state.pop(old, None)
            self._lost_there.pop(old, None)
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

    def waits_from(self, episode: str) -> Optional[int]:
        """The first of `episode`'s frames that its worker has not said it has: waiting here, or on its way. None for
        none."""
        with self._cv:
            return min((s for s, f in self._pending.get(episode, ()) if f is not None), default=None)

    def skip(self, episode: Optional[str]) -> None:
        """Nothing that waits here of `episode` is read any more (direct_observe._note_out): none of it goes, and no act
        waits for it to. None: of no episode."""
        with self._cv:
            if self.skips != episode:
                self.skips = episode
                self._cv.notify_all()

    def goes_nowhere(self, episode: Optional[str]) -> bool:
        """Whether nothing of `episode` that waits here is read any more, so none goes: skip()'s, or lost_there's."""
        return episode is not None and (episode == self.skips or episode in self._lost_there)

    def lost_there(self, episode: Optional[str]) -> Optional[str]:
        """Why `episode` is lost at its worker, as a post of it that asked was told: None where none was."""
        return self._lost_there.get(episode) if episode is not None else None

    def up_since(self, at: float) -> bool:
        """Whether its worker has taken a post since `at` (monotonic) after it turned one away as its policy started: an
        act it turned away for that is answered now."""
        return self._up_at > at

    def _told_of_lost(self) -> bool:
        """Whether its worker says of a post that asks that its episode is lost there."""
        return self._says_lost is not None and self._says_lost() and not self._by_lines

    def _on(self) -> Any:
        """The connection that the robot's stream goes on now, by what tells it from the next: nothing while none is
        open."""
        return self._streaming() if self._streaming is not None else None

    def _begun(self, episode: str) -> bool:
        """Whether its worker knows where `episode` begins (under self._cv): said so on this connection, where it can
        say that the episode is lost there - behind another may be one started again since, though each post landed.
        What is on its way failed with the last, or went on to this one, asking (WorkerStream.hands_over) - or waits for
        this one to open: the first queued on it asks then (_queue_in_turn)."""
        if episode not in self._open or not self._told_of_lost() or self._flying.get(episode):
            return episode in self._open
        on = self._on()
        return self._open[episode] == on or not on and not self._reads_each()

    def _asks_lost(self, episode: str, items: list) -> bool:
        """Whether a post of `items` of `episode`, the first on its connection (_begun), asks its worker whether the
        episode is lost there (under self._cv): of one that began before them, as its robot comes back."""
        return (bool(items) and self._told_of_lost()
                and self._from.get(episode, {}).get(items[0][0], items[0][0]) > 0)

    def _reads_each(self) -> bool:
        """Whether its worker's policy is sent every observation: behind a post that asks (_asks_lost) the rest waits
        till that is taken, one round trip. Of one that reads the newest alone, no more than that one waits."""
        return self._latest is None or not self._latest()

    def waits_since(self, episode: str) -> Optional[float]:
        """When the first of those was handed over (monotonic). None for none."""
        with self._cv:
            first = next((s for s, f in self._pending.get(episode, ()) if f is not None), None)
            return None if first is None else self._handed.get(episode, {}).get(first)

    def oldest(self, episode: str) -> Optional[int]:
        """The first number kept of `episode`: None when none is."""
        with self._cv:
            kept = self._kept.get(episode)
            if not kept:
                return None
            s = min(kept)
            return self._from.get(episode, {}).get(s, s)

    def carry(self) -> dict[str, dict[int, Optional[bytes]]]:
        """Everything kept, by episode, for a stream to another worker to post again (it has none of it)."""
        with self._cv:
            return {e: dict(k) for e, k in self._kept.items() if k}

    def carry_from(self) -> dict[str, dict[int, int]]:
        """Of each number kept that stands for those left out right before it too (_as_one), the first of them, by
        episode, carried with carry()."""
        with self._cv:
            return {e: dict(first) for e, first in self._from.items() if first}

    def carry_got(self) -> dict[str, set[int]]:
        """The numbers kept that its worker said it has, by episode, for a stream to that worker (carried_got)."""
        with self._cv:
            return {e: set(got) for e, got in self._got.items() if got}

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

    def made_since(self, episode: str, first: int) -> list[tuple[int, bytes, dict, float]]:
        """`episode`'s frames kept from number `first` on, for a new episode to begin with: each one's number, itself, the
        contents of its blocks, and when it was handed over (monotonic)."""
        with self._cv:
            infos, handed = self._infos.get(episode, {}), self._handed.get(episode, {})
            return [(s, f, infos[s][1] if s in infos else {}, handed.get(s, 0.0))
                    for s, f in sorted(self._kept.get(episode, {}).items()) if s >= first and f is not None]

    def end(self, episode: str) -> None:
        """The episode ended (or moved to another id): nothing of it is posted or kept any more."""
        with self._cv:
            self._pending.pop(episode, None)
            self._kept.pop(episode, None)
            self._from.pop(episode, None)
            self._handed.pop(episode, None)
            self._flying.pop(episode, None)
            self._flying_bytes.pop(episode, None)
            self._sizes.pop(episode, None)
            self._items.pop(episode, None)
            self._got.pop(episode, None)
            self._open.pop(episode, None)
            self._no_longer_full(episode)
            self._read(episode, lambda s: True)
            for said in (self._refused, self._fits, self._read_to, self._unreadable, self._whole, self._turned,
                         self._let_in, self._late, self._there, self._let_go):
                said.pop(episode, None)
            self._lost_there.pop(episode, None)
            self._infos.pop(episode, None)
            self._forget_held(episode)
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    def _read(self, episode: str, which: Callable[[int], bool]) -> None:
        """Its worker keeps the numbers of `episode` that are `which` unread no more (under self._cv): its policy had
        them before a served act, they go again, or the episode went."""
        unread = self._unread.get(episode, {})
        for s in [s for s in unread if which(s)]:
            self._unread_bytes[episode] -= unread.pop(s)
        if not unread:
            self._unread.pop(episode, None)
            self._unread_bytes.pop(episode, None)

    def _turn_away(self, episode: str, framed: list[int], said: str) -> None:
        """Its worker turned a post of `episode` away, `framed` the frames of it, with no room for any robot's more
        (under self._cv): what waits goes again one observation at a time, the rest once that is taken (_window).
        WHY: all of it in each try, a robot sends a server with no room more than it ever does one that has."""
        turned, kept, now = self._turned.setdefault(episode, {}), self._kept.get(episode, {}), time.monotonic()
        self._let_in.pop(episode, None)
        out = {s: first for s, (first, _, room, _) in turned.items() if room is None}
        if framed:

            gone = [s for s in out if kept.get(s) is None]
            first = min([now, *(turned.pop(s)[0] for s in gone)])
            turned.update((s, (min(first, out.get(s, now)), now, None, said)) for s in framed)
        self._window[episode] = 1
        self._crowd[episode] = max((s for s, f in self._pending[episode] if f is not None), default=-1)

    def _had_room(self, episode: str, framed: list[int]) -> None:
        """Its worker read a post of `episode` whole, `framed` the frames of it (under self._cv): it has room for a
        robot's more, for those it turned away before them too - whatever it then said of them."""
        turned = self._turned.get(episode, {})
        if framed and (turned or episode in self._crowd):
            room = self._let_in.setdefault(episode, time.monotonic())
            turned.update([(s, (first, last, room, said)) for s, (first, last, at, said) in turned.items()
                           if at is None and s <= framed[-1]])

    def as_full(self, left: str, episode: str) -> None:
        """Where the worker has no room for more of `left`, it has none for `episode`, begun in its place on that worker:
        all but its first observation, which its policy waits for and so has room, is asked of before it goes
        (_asks_room)."""
        with self._cv:
            if left in self._full:
                self._full[episode], self._window[episode], self._has_room[episode] = (self._full[left][0], 0), 1, 0

    def _no_longer_full(self, episode: str) -> None:
        """Its worker took each of `episode` it had no room for and one after them, or nothing more of it goes there
        (under self._cv)."""
        for state in (self._full, self._crowd, self._window, self._room_wait, self._try_at, self._ask_wait,
                      self._has_room, self._later):
            state.pop(episode, None)
        self._said_so.discard(episode)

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
        WHY one alone: with as many as the line takes, all that waits goes up again each time and is refused."""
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
        self._has_room.pop(episode, None)
        self._said_so.discard(episode)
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
        """Whether `batch`, of an episode its worker may have no room for (_full), waits (under self._cv): its worker
        asked whether it has room for all of it, behind those on their way, and what it says waited for (_said_room) -
        or, of one that does not say, those taken first, and the wait for a try over (_goes_again)."""
        now, framed, flying = time.monotonic(), [s for s, f in batch if f is not None], self._flying.get(episode)
        if not framed:
            return False
        if self._turn != self._tickets or flying and (
                self._by_lines or max(self._got.get(episode, ()), default=-1) > min(flying)):



            return True
        if self._ask_room is not None and self._ask_room(
                episode, framed[0], sum(self._weigh(episode, batch).values()),
                lambda room: self._said_room(episode, framed[-1], room)):
            self._later[episode] = now + ROOM_ANSWER_S
            return True
        self._later[episode] = self._try_at.get(episode, 0.0)
        return self._later[episode] > now or bool(flying)

    def _said_room(self, episode: str, last: int, room: Optional[bool]) -> None:
        """What its worker said of its room for the next of `episode`, up to `last` (from the stream's thread): they go,
        or, as if it had refused them, the first alone is asked of again in a moment. None - it gave no answer: they go
        as a try, once its wait is over, as of one that does not say; asked again instead, they might never go."""
        with self._cv:
            if episode in self._full:
                if room is False:
                    why, refused = self._full[episode]
                    self._full[episode], self._window[episode] = (why, max(refused, last)), 1
                    wait = self._ask_wait.get(episode, ROOM_ASK_FIRST_S)
                    self._ask_wait[episode] = min(2 * wait, ROOM_ASK_S)
                    self._later[episode] = time.monotonic() + wait
                else:
                    self._has_room[episode] = last if room else math.inf
                    self._ask_wait.pop(episode, None)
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
            alone = not self._begun(episode)
            if self.goes_nowhere(episode):
                continue
            if (flying and alone) or now < self._later.get(episode, 0.0):

                behind = behind or bool(flying and self._turned.get(episode))
                continue




            first = alone and (self._on() or self._asks_lost(episode, items) and self._reads_each())
            window, on_way = self._window.get(episode, MOST_ON_THEIR_WAY), len(flying or ())
            waiting, asks = [(s, f) for s, f in items if not flying or s not in flying], False
            if episode in self._full:


                told = [(s, f) for s, f in waiting if s <= self._has_room.get(episode, -1)]
                asks, waiting = not told, told or waiting
                if asks and episode not in self._ask_wait:
                    window += on_way
            most = min(1 if first else MAX_BATCH, self._fits.get(episode, MAX_BATCH),
                       window - (on_way if not asks else 0))
            batch = waiting[:max(0, most)]
            if batch and episode in self._crowd:
                batch = waiting
            newest = bool(batch) and self._latest is not None and self._latest()
            if newest:
                batch = self._newest(episode, waiting)
            if newest or episode in self._crowd:

                ends = [n for n, (_, f) in enumerate(batch, 1) if f is not None][:max(0, most)]
                batch = batch[:ends[-1]] if ends else batch[:max(0, most)]
            fitting = self._fitting(episode, batch, after=asks)
            if fitting and not (asks and self._asks_room(episode, fitting)):
                return episode, fitting, alone
            behind = behind or bool(flying and waiting)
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
        with it (_carries) - or in it (_in_frame) (under self._cv)."""
        infos, sizes = self._infos.get(episode, {}), self._sizes.get(episode, {})
        count = self._retention[episode].copy() if episode in self._retention else _blocks.Held()
        counted, out = self._counted.get(episode, ()), {}
        for s, f in batch:
            out[s] = (0 if f is None else sizes.get(s, len(f)), [])
            if f is not None and s in infos:
                used, contents, _ = infos[s]
                inside = self._in_frame(episode, s, contents)
                held = () if s in counted else count.held()
                out[s][1].extend(len(contents[b]) for b in used if b in inside or b not in held)
                count.use({b: len(contents[b]) for b in used if b not in inside})
        return out

    def _goes_whole(self, episode: str, number: int) -> bool:
        """Whether `number` of `episode` goes with no blocks (under self._cv)."""
        only = self._whole.get(episode, ())
        return only is None or number in only

    def _in_frame(self, episode: str, number: int, contents: dict) -> dict:
        """Of the blocks that `number` of `episode` names, their `contents`, those that go in the frame itself (under
        self._cv): each of one that goes with none, and the short texts to a worker that did not say it takes them."""
        if self._goes_whole(episode, number):
            return contents
        if self._takes_texts is None or self._takes_texts():
            return {}
        return {b: c for b, c in contents.items() if len(c) < _blocks.MIN_BLOCK_BYTES}

    def _whole_of(self, episode: str, batch: list[tuple[int, Optional[bytes]]]) -> list[tuple[int, Optional[bytes]]]:
        """`batch` with the contents of the blocks that go in their frames (_in_frame) in them, kept so from now on
        (under self._cv)."""
        infos, out = self._infos.get(episode, {}), []
        in_frame = {s: put for s, f in batch if f is not None and s in infos
                    for put in [self._in_frame(episode, s, infos[s][1])] if put}
        if not in_frame:
            return batch
        for s, f in batch:
            put = in_frame.get(s)
            if f is not None and put:
                head, (used, contents, paths) = frame(s, b""), infos.pop(s)
                left = [b for b in used if b not in put]
                if left:
                    infos[s] = left, {b: contents[b] for b in left}, paths
                sizes = self._sizes.setdefault(episode, {})
                sizes[s] = sizes.get(s, len(f)) + sum(map(len, put.values()))
                f = frame(s, self._as_whole(f[len(head):], put))
                self._count_items(episode, s, f)
                if s in self._kept.get(episode, {}):
                    self._kept[episode][s] = f
            out.append((s, f))
        changed = dict(out)
        self._pending[episode] = [(s, changed.get(s, f)) for s, f in self._pending[episode]]
        return out

    def _fitting(self, episode: str, batch: list[tuple[int, Optional[bytes]]],
                 after: bool = False) -> list[tuple[int, Optional[bytes]]]:
        """The start of `batch` that may go now (under self._cv), with what is on its way of the episode
        (_most_on_way) - or, `after`, once that is taken - none where that has no room for its first - and an
        observation larger than that with nothing on its way, as one post; of one whose frames hold video,
        VIDEO_POST_BYTES of it, or one observation; and what one post may hold compressed (MAX_POST_ITEMS,
        MAX_POST_BYTES), each block that goes with it counted as a compressed item, as it is where that pays, or one
        observation (observe() refuses one past that alone)."""
        on_way = {} if after else self._flying_bytes.get(episode, {})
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

    def _as_read(self, batch: list[tuple[int, Optional[bytes]]]) -> "tuple[list[tuple[int, Optional[bytes]]], bool]":
        """`batch` as the worker the robot's stream is open to now reads it, and whether any of it holds a picture's
        differences: one that did not say it turns them back - or none open yet, to say - is sent those pictures as they
        are (plain), whichever worker they were packed for."""
        if self._takes_diffs is not None and self._takes_diffs():
            return batch, any(f is not None and differences_in(f) for _, f in batch)
        return [(s, None if f is None else plain(f)) for s, f in batch], False

    def _asks(self, episode: str, on_way: int, more: int) -> bool:
        """Whether the worker is asked which it took behind a post of `more` numbers that makes `on_way` of `episode` on
        their way (under self._cv): it says so unasked of a refusal alone, and past the most on their way no other goes
        till it does. Behind each of a window; else from half the most on, each MAX_BATCH of them, so its word comes
        well before - and always behind the one that comes to the most, or none would ever go again - as from half the
        most bytes on (_run)."""
        return (episode in self._window or on_way >= MOST_ON_THEIR_WAY
                or (on_way >= MOST_ON_THEIR_WAY // 2 and on_way // MAX_BATCH > (on_way - more) // MAX_BATCH))

    def _newest(self, episode: str, waiting: list[tuple[int, Optional[bytes]]]) -> list[tuple[int, Optional[bytes]]]:
        """`waiting` with every frame but its newest left out (under self._cv), for a worker whose policy reads each
        act's latest observation alone (latest) - and but those the newest is decoded from, where they hold video: the
        last whose own needs none before it (`begins`), and each after it. A frame a newer one stood behind before it was
        posted is none it reads - its number goes as left out, so no act waits for it, and it is kept as left out for a
        worker that asks for it again. Nor does the newest here go where it is no act's any more (_passed): up a line
        slow as it comes back, the one that moves the robot would wait behind it. Only frames not yet posted: one on its
        way, or posted, goes as it is - nor one its worker has and cannot read (_unreadable)."""
        framed = [s for s, f in waiting if f is not None]
        first = framed[-1] if framed else 0
        if len(framed) > 1 and self._video is not None and self._video(episode):
            begins = self._begins
            first = next((s for s in reversed(framed) if begins is not None and begins(episode, s)), framed[0])
        elif framed and self._passed(episode, first):
            first += 1
        stale = {s for s in framed if s < first} - self._unreadable.get(episode, set())
        if not stale:
            return waiting
        self._left(episode, stale)
        flying, last = self._flying.get(episode, ()), waiting[-1][0]
        return [(s, f) for s, f in self._pending[episode] if s <= last and s not in flying]

    def _passed(self, episode: str, seq: int) -> bool:
        """Whether `seq` of `episode` is no act's any more (passed_by), for a policy that reads each act's latest alone:
        never where its frames hold video, which those after it are decoded from, nor while its worker has no room for
        its frames - what that has room for by then goes."""
        if (self._passed_by is None or self._latest is None or not self._latest() or episode in self._full
                or episode in self._crowd or self._video is not None and self._video(episode)):
            return False
        return self._passed_by(episode, seq, self._handed.get(episode, {}).get(seq, math.inf))

    def left_out(self, episode: str, seq: int) -> bool:
        """Whether `seq` of `episode` was handed over here and goes to its worker as left out."""
        with self._cv:
            return self._kept.get(episode, {}).get(seq, b"") is None

    def _put_back(self, episode: str, batch: list[tuple[int, Optional[bytes]]], numbers: set[int], on: Any) -> bool:
        """Whether a post picked while no stream was open - `on` what was then - waits again, not posted, as one opened
        since: its last frame is no act's any more (_passed), and the one that moves the robot would wait behind it."""
        with self._cv:
            framed = [s for s, f in batch if f is not None]
            if self._on() == on or episode not in self._flying or not framed or not self._passed(episode, framed[-1]):
                return False
            self._landed(episode, numbers)
            self._forget_held(episode)
            self._cv.notify_all()
            return True

    def _trim(self, episode: str) -> None:
        """While posts do not land - the last that ended did not (_lost), or none did for waits.FRESH_S, as one to a
        server gone waits to open its stream - the frames of `episode` waiting here that its next act is never answered
        from left out as newer ones come, their bytes let go (under self._cv): every one before the newest where its
        worker's policy reads each act's newest alone (latest). Where it reads each one, none while what waits fits what
        its worker keeps of the episode (_worker_keeps), nor before its server is gone (_server_gone): the worker it is
        on, there again, takes every one and the episode goes on - past what it keeps, observe() refuses the next instead
        (as_much_as_kept). Past that, and where none of them is read any more (skips), no worker takes them whole, and each
        handed over more than waits.FRESH_S before the newest goes, as direct_observe._Held trims what is held while no
        worker is there. Not one on its way, nor one its worker cannot read, nor any of an episode whose frames hold video:
        the frames after one are decoded from it.
        WHY: with a server gone and the connection to it still standing - an act that gave up does not end that - a
        robot's camera goes on into this queue, posted to nothing: 30 Hz of 640x480 is 1.3 GB after 50 s, and grows till
        the server is back.
        WHY none of a policy that reads each while they fit: it reads every frame, and leaving out the frames handed
        over while its line to the worker was cut for longer than FRESH_S would end the episode the worker still
        holds."""
        from ..act import waits

        if not self._lost and time.monotonic() - self._landed_at <= waits.FRESH_S:
            return
        handed, flying = self._handed.get(episode, {}), self._flying.get(episode, set())
        unreadable = self._unreadable.get(episode, set())
        framed = [s for s, f in self._pending.get(episode, ()) if f is not None and s not in flying]
        newest_alone = self._latest is not None and self._latest()
        if self._video is not None and self._video(episode):





            if not framed or not self.goes_nowhere(episode) and (
                    self._worker_keeps(episode) or not (newest_alone or self._server_gone())):
                return
            gone = set(framed)
            self._drop(episode, gone)
            if self._on_left_out is not None:
                self._on_left_out(episode, gone)
            return
        if len(framed) < 2:
            return
        if not newest_alone and not self.goes_nowhere(episode) and (
                self._worker_keeps(episode) or not self._server_gone()):
            return
        at = handed.get(framed[-1], 0.0)
        stale = {s for s in framed[:-1] if s not in unreadable
                 and (newest_alone or at - handed.get(s, at) > waits.FRESH_S)}
        if stale:
            self._drop(episode, stale)

    def _server_gone(self) -> bool:
        """Whether no post has landed since one was lost waits.FRESH_S ago or more (under self._cv): its server is gone,
        with what it kept of its episodes. One lost sooner may be a connection given up for another to the same server,
        which every post on its way goes on again. Nor a worker of the platform's that an act of its robot's looks for
        and the platform has not said is gone (`stays`): that act finds it, or another."""
        from ..act import waits

        return (self._lost and time.monotonic() - self._lost_at > waits.FRESH_S
                and not (self._stays is not None and self._stays()))

    def _drop(self, episode: str, numbers: set[int]) -> None:
        """Frames `numbers` of `episode`, waiting here, let go of while no post landed (under self._cv; let_go)."""
        self._left(episode, numbers)
        first, last, count = self._let_go.get(episode, (min(numbers), max(numbers), 0))
        self._let_go[episode] = (min(first, *numbers), max(last, *numbers), count + len(numbers))

    def _left(self, episode: str, numbers: set[int]) -> None:
        """Frames `numbers` of `episode`, waiting here, left out and their bytes let go (under self._cv)."""
        kept, infos, sizes = self._kept.get(episode, {}), self._infos.get(episode, {}), self._sizes.get(episode, {})
        items = self._items.get(episode, {})
        for s in numbers:
            if s in kept:
                kept[s] = None
            infos.pop(s, None)
            sizes.pop(s, None)
            items.pop(s, None)
        self._pending[episode] = [(s, None if s in numbers else f) for s, f in self._pending[episode]]
        self._as_one(episode)
        self.dropped += len(numbers)

    def let_go(self, episode: str) -> Optional[tuple[int, int, int]]:
        """The first and the last of `episode`'s observations left out here while no post landed (_trim), and how many
        were: None for none."""
        with self._cv:
            return self._let_go.get(episode)

    def crowded(self) -> bool:
        """Whether its worker had no room for one of its posts, and has taken no picture of its episode since (_turn_away,
        _had_room): what waits here meanwhile waits for no slow line (direct_observe._hand_over).
        WHY not till all that was made meanwhile is up: a line with little to spare is seconds over it, and judged by
        none of them its pictures were compressed no harder and nothing was refused, so each act behind was, on and on."""
        with self._cv:
            return any(episode not in self._let_in for episode in self._crowd)

    def late(self, episode: Optional[str], seq: int) -> bool:
        """Whether observation `seq` of `episode` was still not with its worker waits.FRESH_S after it was made, as each
        post of it failed: its robot may have waited for its server with no word to this library, by a pause alone."""
        with self._cv:
            return self._late.get(episode, -1) == seq

    def lost(self) -> bool:
        """Whether the last of its posts that ended did not land - its worker not reached, its server gone - and none
        has landed since (_lost): what waits here then waits for no slow line (direct_observe._hand_over)."""
        with self._cv:
            return self._lost

    def _worker_keeps(self, episode: str) -> bool:
        """Whether the frames of `episode` here - waiting, or on their way - fit what a worker keeps of an episode,
        KEPT_FRAMES and KEPT_BYTES (under self._cv): each frame as its worker counts it, the blocks that go with it too
        (_weigh).
        WHY not those its worker took besides: a policy that reads each reads them as they come, act or none, and one
        that has not yet says it has no room, and they go again (_goes_again) - none of them lost.
        WHY the blocks: a large array - a float32 depth picture, a point cloud, cameras stacked as (N, H, W, 3) - goes as
        blocks beside its frame, a few bytes: counted by the frame alone, KEPT_BYTES would hold nothing of it."""
        here = [(s, f) for s, f in self._pending.get(episode, ()) if f is not None]
        return len(here) <= KEPT_FRAMES and sum(self._weigh(episode, here).values()) <= KEPT_BYTES

    def as_much_as_kept(self, episode: str) -> "Optional[tuple[int, int, float, bool]]":
        """Where the first of the frames of `episode` that wait here has for waits.FRESH_S, and one more would be past what
        its worker keeps of it (_worker_keeps): how many they are, their bytes, how long it has, or none has landed since,
        and whether some did. None else, and once its server is gone (_server_gone): what waits is trimmed then. Asked
        before one is taken for a policy that reads every one, which its worker takes no more than that of: past it, the
        oldest would have to go, and its worker ends the episode for one left out.
        WHY though they land: where nothing measured what the line carries (video_line), or no camera's are they, a robot
        that makes more than its server takes would keep them all - three cameras' pictures as they are, 40 MB a second."""
        from ..act import waits

        with self._cv:
            here = [(s, f) for s, f in self._pending.get(episode, ()) if f is not None]
            if not here or self.goes_nowhere(episode) or self._server_gone():
                return None
            now, handed = time.monotonic(), self._handed.get(episode, {}).get(here[0][0], 0.0)
            if now - handed <= waits.FRESH_S:
                return None

            silent_s = now - max(self._landed_at, handed)
            lands = silent_s <= waits.FRESH_S
            weights = self._weigh(episode, here)
            size = sum(weights.values())
            fits = len(here) < KEPT_FRAMES and size + weights[here[-1][0]] <= KEPT_BYTES
            return None if fits else (len(here), size, now - handed if lands else silent_s, lands)

    def picked(self, episode: Optional[str], timeout_s: float, begins: bool = False) -> bool:
        """Wait until every observation of `episode` handed over is queued on the robot's stream - behind what came
        before it, in the order handed over - `timeout_s` at most, so an act goes behind them on the same connection
        (worker_transport.post_act). Not while posts are held back after one did not land: the act goes, and meets what
        is wrong. True once none waits. `begins`: no act of it was answered yet - those handed over by now alone.
        WHY not for those made meanwhile then: a camera on a thread of its own goes on, and on a line slower than it a
        newer one waits here at any time. On one of 5 MB/s and more each first act went 5 s late, its picture too old."""
        end = time.monotonic() + timeout_s
        with self._cv:
            newest = max((s for s, _ in self._pending.get(episode, ())), default=-1) if begins else math.inf
            while not self._closed and not self.goes_nowhere(episode):
                flying = self._flying.get(episode, set())
                waiting = any(s <= newest and s not in flying for s, _ in self._pending.get(episode, ()))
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

    def goes_with(self, episode: str, contents: dict) -> int:
        """The bytes of `contents`, the blocks an observation of `episode` names, that go up with it: those of each its
        worker is not counted on to hold (blocks.Held)."""
        with self._cv:
            count = self._retention.get(episode)
            held = count.held() if count is not None else ()
            return sum(len(c) for b, c in contents.items() if b not in held)

    def _forget_held(self, episode: str) -> None:
        """What `episode`'s worker holds, counted from nothing again (under self._cv): its next frames carry every
        block they name - a post that did not land or was refused, a worker that said it lacks some."""
        self._retention.pop(episode, None)
        self._counted.pop(episode, None)

    def _made(self, episode: str, batch: list[tuple[int, Optional[bytes]]], left_out: list[int], carries: dict) -> bytes:
        """The body of a post: each block's content as it goes, compressed where that pays, by its place in its
        observation."""
        blocks = {b: (self._content(p, c) if self._content is not None else c) for b, (c, p) in carries.items()} or None
        sent, diffed = self._as_read(batch)
        body = _body(episode, sent, left_out, blocks)
        return _compress.Diffed(body) if diffed else body

    def _made_again(self, episode: str, batch: list[tuple[int, Optional[bytes]]], left_out: list[int],
                    carries: dict) -> bytes:
        """_made, for another connection that the post goes on too (WorkerStream.hands_over). For a policy that reads
        each act's latest observation alone, those that a newer one was made after are left out, as one not posted yet
        is (_newest) - but for the blocks that the newest names."""
        with self._cv:
            if self._latest is not None and not (self._video is not None and self._video(episode)) and self._latest():
                goes = {max((s for s, f in self._pending.get(episode, ()) if f is not None), default=-1),
                        *self._unreadable.get(episode, ())}
                stale = {s for s, f in batch if f is not None and s < max(goes) and s not in goes}
                batch = [(s, None if s in stale else f) for s, f in batch]
                if stale:
                    named = {b for s, (used, _, _) in self._infos.get(episode, {}).items() if s in goes for b in used}
                    left_out, carries = sorted({*left_out, *stale}), {b: c for b, c in carries.items() if b in named}
        return self._made(episode, batch, left_out, carries)

    def _queue_in_turn(self, ticket: int, body: Optional[bytes], episode: str, alone: bool, numbers: set[int],
                       batch: list[tuple[int, Optional[bytes]]], make: Optional[Callable[[], bytes]] = None,
                       waits: bool = False, asks: Optional[dict] = None, was_on: Any = None) -> bool:
        """Queue a picked post on the robot's stream once every one picked before it was queued (its `ticket`), so the
        worker reads them in the order picked: True, the post done once taken or answered (_after, from the stream's
        thread), or put back, a stream opened since it was picked on `was_on` (_put_back) - False when no stream is open
        now, or there is no body: the post goes by `post`. An episode's first post queued there opens it at once where
        it is one observation's: the worker reads it first. One of several may be refused for its size, and go again as
        smaller ones: what went behind it meanwhile would begin the episode there, and those before it be dropped. So
        that is asked of at once (_run), and the next goes once it is taken, one round trip later - as behind one that
        asks whether its episode is lost there (`asks`), where it `waits`. Of a policy that reads the newest alone the
        first queued on a stream asks, whatever it was picked as: one from before that opened may still be on its way,
        and wait again (_put_back). Where none asked, nothing told an act that its worker, whose policy was loading,
        was up."""
        with self._cv:
            while self._turn != ticket and not self._closed:
                self._cv.wait()
            queued, on = False, self._on()
            back = body is not None and self._put_back(episode, batch, numbers, was_on)
            if (not asks and not self._reads_each() and self._open.get(episode) != on
                    and self._asks_lost(episode, batch)):
                asks, alone = {"asks": True}, True
            if body is not None and not back and not self._closed and episode in self._flying:
                size = len(body)

                def done(exc: Optional[BaseException], took: Optional[float]) -> None:
                    self._after(episode, batch, numbers, alone, size, exc, took, on)
                try:
                    queued = bool(self._submit(body, episode, done=done, again=make, **(asks or {})))
                except Exception:
                    queued = False
            if queued and alone and not waits and sum(f is not None for _, f in batch) <= 1:
                self._open[episode] = on
            self._turn += 1
            self._cv.notify_all()
            return queued or back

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
        while self._send_one():
            pass

    def _send_one(self) -> bool:
        """The next post, waited for and sent: False once the stream is closed. A call to each, so that a thread that
        waits holds nothing of its last - its pictures and the body made of them, up to 3 copies of 16 MB."""
        with self._cv:
            while True:
                if self._closed:
                    return False
                held, was_on = self._hold - time.monotonic(), self._on()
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


                if self._as_whole is not None:
                    batch = self._whole_of(episode, batch)
                on_way, weights = self._flying_bytes.setdefault(episode, {}), self._weigh(episode, batch)
                on_way.update(weights)
                carries = self._carries(episode, batch)
                numbers, first = {s for s, _ in batch}, self._from.get(episode, {})
                left_out = [n for s, f in batch if f is None for n in range(first.get(s, s), s + 1)]
                if alone:
                    self._open.pop(episode, None)
                self._flying.setdefault(episode, set()).update(numbers)
                self._busy += 1
                size = sum(on_way.values())
                asks = {"asks": True} if alone and self._asks_lost(episode, batch) else {}
                waits = bool(asks) and self._reads_each()
                ask = self._ask is not None and (
                    waits or (alone and len(numbers) > 1) or self._starts
                    or 2 * size >= self._most_on_way(episode, size, len(on_way))
                    or self._asks(episode, len(self._flying[episode]), len(numbers)))
                ticket = None
                if self._submit is not None:
                    ticket, self._tickets = self._tickets, self._tickets + 1
                opens = self._opens if self._lost else None
        if full:
            self._room(_ROOM_WAIT_S)
            return True
        queued, body = False, None
        if opens is not None:


            try:
                opens()
            except Exception as exc:
                if ticket is not None:
                    self._queue_in_turn(ticket, None, episode, alone, numbers, batch)
                self._after(episode, batch, numbers, alone, sum(weights.values()), exc, None)
                exc.__traceback__ = None
                return True
        try:
            body = self._made(episode, batch, left_out, carries)
        finally:
            if ticket is not None:
                queued = self._queue_in_turn(ticket, body, episode, alone, numbers, batch,
                                             functools.partial(self._made_again, episode, batch, left_out, carries),
                                             waits, asks, was_on)
        if queued:
            if ask:
                with self._cv:
                    self._asked = max(self._asked, ticket + 1)
                self._ask()
            return True
        try:
            if ticket is not None and self._opens is not None:
                self._opens()
                if self._put_back(episode, batch, numbers, was_on):
                    return True
            with self._cv:
                on = self._on()

                over = self._closed or episode not in self._flying
                if over:
                    self._busy -= 1
                    self._cv.notify_all()
                elif self._asks_lost(episode, batch):
                    asks = {"asks": True}
                    if self._reads_each():
                        alone = True
                        self._open.pop(episode, None)
                    else:
                        self._open[episode] = on
            if over:
                return True
            t0 = time.monotonic()
            self._post(body, episode, **asks)
        except Exception as exc:
            self._after(episode, batch, numbers, alone, len(body), exc, None)
            exc.__traceback__ = None
            return True
        self._after(episode, batch, numbers, alone, len(body), None, time.monotonic() - t0, on)
        return True

    def _after(self, episode: str, batch: list[tuple[int, Optional[bytes]]], numbers: set[int], alone: bool,
               size: int, exc: Optional[BaseException], took: Optional[float], on: Any = None) -> None:
        """A post done - answered, or taken on the robot's stream (from its thread), its writing having taken `took` -
        or refused (`exc`: for good, left out; for want of room or too large as one, kept and sent again) or lost (kept,
        and tried again). `on`: the connection it went on (_on)."""
        from ..act import waits

        if exc is None and took is not None and self._on_posted is not None:
            self._on_posted(size, took)
        with self._cv:
            weights, now = self._landed(episode, numbers), time.monotonic()
            framed = [s for s, f in batch if f is not None]
            if (why := getattr(exc, "details", None) or {}).get("reason") == EPISODE_LOST:
                exc = None
                if episode in self._pending:
                    self._lost_there[episode] = str(why.get("cause"))


            busy = (getattr(exc, "status", None) == 429
                    and (getattr(exc, "details", None) or {}).get("reason") != NO_PLACE)
            if busy and episode in self._pending:
                self._turn_away(episode, framed, str(getattr(exc, "message", exc)))
            if getattr(exc, "warming", False):
                self._starts, self._wait = True, min(self._wait, STARTS_RETRY_S)
            elif exc is None and self._starts:
                self._starts, self._up_at = False, now
            if exc is None or took is not None:
                self._there[episode] = max([self._there.get(episode, -1), *numbers])
            if exc is not None:
                if _refused(exc):
                    self._had_room(episode, framed)
                    self._crowd.pop(episode, None)
                    if not self._goes_again(episode, batch, exc, size, took):
                        self._left_out(episode, batch, str(exc))
                else:


                    self._open.pop(episode, None)
                    self._forget_held(episode)
                    if not busy:
                        for state in (self._turned, self._let_in, self._crowd):
                            state.pop(episode, None)
                    if now >= self._hold:
                        cap = STARTS_RETRY_S if self._starts else RETRY_CAP_S
                        self._hold = now + self._wait
                        most = (getattr(exc, "retry_after_s", None) if busy else None) or cap
                        self._wait = min(self._wait * 2, most, cap)
                    if not self._lost:
                        self._lost, self._lost_at = True, now
                    if not busy:
                        made, there = self._handed.get(episode, {}), self._there.get(episode, -1)
                        self._late[episode] = max([self._late.get(episode, -1), *(
                            s for s in numbers if s > there and self._hold - made.get(s, self._hold) > waits.FRESH_S)])
                self._cv.notify_all()
                return
            if framed or episode not in self._crowd:
                self._wait, self._hold, self._lost, self._landed_at = RETRY_S, 0.0, False, now
            self._had_room(episode, framed)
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
                self._forget_old()
            if episode in self._unreadable:
                self._unreadable[episode] -= numbers
            if episode in self._window and episode not in self._ask_wait:

                self._window[episode] = min(MOST_ON_THEIR_WAY, self._window[episode] + len(numbers))
            if episode in self._pending:
                self._pending[episode] = [(s, f) for s, f in self._pending[episode] if s not in numbers]
                last = max(self._full.get(episode, ("", -1))[1], self._crowd.get(episode, -1))
                waiting = [s for s, f in self._pending[episode] if f is not None]


                if (framed or episode not in self._crowd or not waiting) and not any(s <= last for s in waiting) and (
                        episode not in self._full or max(framed, default=-1) > last):
                    window = self._window.get(episode, MAX_BATCH) if episode not in self._crowd else MAX_BATCH
                    self._no_longer_full(episode)
                    if waiting and window < MAX_BATCH:

                        self._window[episode] = window
                if alone:


                    self._open[episode] = on
            self._cv.notify_all()
