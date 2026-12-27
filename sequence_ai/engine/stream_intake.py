# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A robot's requests on one WebSocket (GET /stream): its observations as it makes them, its acts and whatever else it
asks, written in the order the robot made them on one connection and each served by the server's app as that request is
served over HTTP - its acts answered first. What serve() runs in front of its app (engine.serve).

    app = StreamIntake(App(policy), headers=lambda: [(b"x-seq-act-formats", FORMAT.encode())])

In one sentence: an authorized upgrade to GET /stream is accepted with the headers every answer carries → each request
comes in pieces of at most PIECE_BYTES, msgpack {"i": its number, "m", "p", "h" (in its first piece), "b": a part of its
body, "more": true (on all but its last)} → once whole, the app serves it as that request - the same route, the same
answer - the connection's own Authorization on it: an act on a task of its own, every other request in turn on the
stream's one queue, while the next pieces are read → each answer goes back in pieces {"i", "s", "h" (its first), "b",
"more"}, an act's ahead of any other, so at most a piece of another answer is written before it - and a message the
server pushes to the robot, whole, {"t": ...}, ahead of them all → an observation post
the app answered 2xx is answered nothing: every answer names, in X-Seq-Stream-Through, the last such post served, each
refusal of one before it gone first - every post up to it is the robot's to count as taken. A message with no number,
{"t": ...}, is no request and has no answer (a heartbeat).

WHY one connection: an act and the observations before it, sent on connections of their own, reached the server in any
order, and an act that came first waited for a frame still on its way. On one connection what the robot sent first
arrives first.
WHY each request served as HTTP's: the app serves it as it serves every request - the same routes, the same checks, the
same answers - so a request over HTTP and one over the stream cannot drift apart.
WHY in pieces, an act's first: a camera frame of hundreds of KB on the one connection would hold every act behind it; in
pieces, an act waits for one piece at most.
WHY no answer to a post that went well: a tunnel in front of a server can hold a small piece of data back until the
robot has acknowledged the one before it, so an act answered within a round trip of a post's answer would wait for that
acknowledgment; one number on each answer says the same of every post before it.
WHY a post's number alone, never that of a request answered: a robot asks GET /ping ahead of the posts that wait to be
written, under a number after theirs; named, it had the robot count as taken what had not come, and send none of it
again as its connection broke.
WHY each piece counted before it is kept (`admission`): a stream holds as many as QUEUED requests behind the one served,
each as large as a request may be, in the memory of a server other robots share - and the app, which sees one at its
turn, would count it once all of them are held.

The robot's side is sequence_ai/_core/worker_stream.py, the same protocol; network.stream puts it on connect().
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
from collections import deque
from typing import Any, Callable, Optional

from ..network import msgpack_io

__all__ = ["Admission", "FORMAT", "HELD", "PATH", "PIECE_BYTES", "THROUGH_HEADER", "StreamIntake"]

log = logging.getLogger("sequence_ai.serve")     # the log of the server it runs in (engine.serve)

PATH = "/stream"
# What the upgrade's answer names in X-Seq-Act-Formats: the robot's side opens a stream only to a server that names it.
FORMAT = "x-seq-stream/3"
# The most of a body one piece carries, either way: what an act's answer waits behind at most.
PIECE_BYTES = 16 * 1024
# What each answer names: the last request of the stream's queue served, every answer it had gone before.
THROUGH_HEADER = "x-seq-stream-through"
# The requests the stream's queue holds served or waiting before it reads no more: the robot's side waits then. As many
# acts running at once, too: the next is read once one of them is answered.
QUEUED = 64
# The requests begun and not yet whole a stream holds: a robot's side begins one act and one other at most, each sent
# whole before the next of its kind (worker_stream._piece_of) - one that begins more ends its stream.
MOST_BEGUN = 8
# The most a counted request's head - its method, path and headers - may be: what an HTTP/1.1 request's is held to
# (h11's 16 KiB).
HEAD_BYTES = 16 * 1024
MOST_HEADERS = 100
# The bytes a server holds of its robots' requests at once, where its Admission names no other: what a worker of the
# platform does - constants.limits.MAX_WORKER_STREAM_BYTES restated, as this module is read on Python 3.9, where the
# contract is not (tests/test_stream_intake_admission.py).
INFLIGHT_BYTES = 1 << 30
# The scope key of a request its stream holds on `admission` until it is answered: a layer of the app that counts bodies
# there counts nothing more for it. A scope key, which no request can set.
HELD = "sequence_ai.stream_held"
# The connection's headers each request on it carries, as a request over HTTP would (StreamIntake's `carried`).
CARRIED = (b"authorization", b"user-agent", b"host", b"x-seq-robot")
# What frames a body over HTTP/1.1, which a message's own body length takes the place of.
_FRAMING = (b"content-length", b"transfer-encoding", b"connection", b"upgrade")
# What a message never says over its connection: the credential its stream was let in by and the address it reached.
# A message's own would be served in their place - a credential the stream was never let in by, and a Host that a
# server judging a request by its URL can read as another path. A robot's side sends neither
# (_core/worker_stream.py _NOT_SENT); tests/test_stream_intake_connection_headers.py holds it.
_CONNECTIONS_OWN = (b"authorization", b"host")
# Requests served on a task of their own, their answers first: what comes while one runs is taken meanwhile.
_ON_A_TASK = {("POST", "/act")}
_END = "/act/episode_end"
# Requests whose 2xx answer is none: the robot counts each taken from X-Seq-Stream-Through.
_SILENT = {("POST", "/observe")}
_UNREAD = "a message on the stream is a piece of a request: msgpack {i, m, p, h, b, more}"
# What no robot's side sends in one that reads, said of the part of it that is wrong (_unlike_a_robots, _Request.add).
_UNLIKE = {
    "text": "a request's head on the stream is text, in characters latin-1 has: its method m, its path p, and in h its "
            "headers, each a pair of a name and a value",
    "bytes": "a request's body on the stream, b, is bytes"}
# What is read of a piece that begins more requests than any robot's side does: its stream ends.
_OVERRUN = object()
_RID, _RID_MOST = "x-seq-request-id", 128


class Admission:
    """The bytes a server holds of what its robots send, under a budget. One for a whole server: every robot's stream on
    it (StreamIntake's `admission`), and whatever else reads what robots send."""

    def __init__(self, budget: int = INFLIGHT_BYTES) -> None:
        self.budget = budget
        self._held = 0
        self._lock = threading.RLock()             # taken again where a request collected meanwhile gives back its own

    def reserve(self, n: int) -> bool:
        """Take room for `n` more bytes, before they are kept: False, and none taken, where they do not fit."""
        with self._lock:
            if self._held + n > self.budget:
                return False
            self._held += n
            return True

    def release(self, n: int) -> None:
        """Give back the room of `n` bytes, once they are let go of."""
        with self._lock:
            # no call from this read to its write: what one collected within it gave back would be written over
            self._held -= n
            if self._held < 0:
                self._held = 0

    @property
    def in_flight(self) -> int:
        """The bytes held now."""
        with self._lock:
            return self._held


class _Request:
    """One request of a stream, from its first piece until it is answered: its head, its body - its pieces written into
    the one buffer that becomes it, never held beside it - and what both take of `admission` (None: not counted), taken
    before they are kept and given back once they are let go of. A counted one may be `refused`, nothing of it kept from
    then on: "busy", no room for a piece of it; "head", its head past HEAD_BYTES or MOST_HEADERS; one of _UNLIKE, a
    piece as no robot's side sends one."""

    __slots__ = ("number", "method", "path", "route", "headers", "body", "length", "refused", "rid", "acts",
                 "_admission", "_held", "_head")

    def __init__(self, number: int, piece: dict, head: int, admission: Any) -> None:
        method, path, self.headers = piece["m"], piece["p"], piece.get("h") or ()
        self.body: Any = b""                             # an io.BytesIO from its second piece until it is whole
        self.number, self.length = number, 0             # the length of its body so far, held or not
        self.refused: Optional[str] = None
        self.rid: Optional[str] = None                   # one refused busy: its request id
        self.acts: set = set()                           # an episode's end's: the acts running as it came
        self._admission, self._held, self._head = admission, 0, head
        why = None if admission is None else _unlike_a_robots(piece, head)
        if why is not None:                              # cut before anything is made of them
            method, path = (one[:256] if isinstance(one, str) else "" for one in (method, path))
        self.method, self.path = str(method).upper(), str(path)
        self.route = (self.method, self.path.split("?", 1)[0])
        if why is not None:
            self._refuse(why)
        elif admission is not None:
            # their strings alone: what paired them may carry more than its bytes on the accounts say
            self.headers = [(name, value) for name, value in self.headers]

    def add(self, part: Any, most: Optional[int]) -> None:
        """A part of its body, kept if there is room for it. Of a body past `most` none is kept: it is answered by its
        length, as over HTTP."""
        if self._admission is None:
            part = bytes(part or b"")
        elif part is None:
            part = b""
        elif not isinstance(part, bytes):                # bytes() would make as many zeros of an integer
            return self._refuse("bytes")
        self.length += len(part)
        if self.refused is not None:
            return
        joined = self.length > len(part)
        if most is not None and self.length > most:
            self.body, room = b"", 0
        else:
            # a buffer that grows takes up to an eighth more than what is written into it (io.BytesIO's)
            room = self.length + (self.length >> 3 if joined else 0)
        if not self._hold(self._head + room):
            return self._refuse("busy")
        if not room:
            return
        if not joined:
            self.body = part
            return
        if isinstance(self.body, bytes):
            first, self.body = self.body, io.BytesIO()
            self.body.write(first)
        self.body.write(part)

    def whole(self) -> None:
        """Its last piece came: its body is the buffer's own bytes, cut to their length and not copied."""
        if isinstance(self.body, io.BytesIO):
            self.body = self.body.getvalue()
        self._hold(self._head + len(self.body))

    def let_go(self) -> None:
        """Of a counted one, nothing kept from here, whatever still names it, and what it took given back."""
        if self._admission is None:
            return
        self.method, self.path, self.route = "", "", ("", "")
        self.headers, self.body, self._head = (), None, 0
        self._hold(0)

    def _refuse(self, why: str) -> None:
        """Answered `why` and never served: nothing of it kept but which answer it is, and how that goes back."""
        if self.refused is not None:
            return
        self.refused = why
        if why == "busy":
            self.rid = next((v for k, v in self.headers if k.lower() == _RID and len(v) <= _RID_MOST), None)
        method, path = self.method[:16], self.route[1][:256]
        self.let_go()
        self.method, self.path, self.route, self.body = method, path, (method, path), b""

    def _hold(self, n: int) -> bool:
        """What it takes of `admission` made `n` bytes: whether there was room."""
        more = n - self._held
        if self._admission is not None:
            if more > 0 and not self._admission.reserve(more):
                return False
            if more < 0:
                self._admission.release(-more)
        self._held = n
        return True


def _unlike_a_robots(piece: dict, head: int) -> Optional[str]:
    """Why a counted request is refused by its first piece, `head` bytes of it its head: "bytes", its body none; "text",
    its method, path or a header no string latin-1 carries, or its headers no pairs; "head", a head past what one may
    be; None: it is not."""
    if not isinstance(piece.get("b", b""), (bytes, type(None))):
        return "bytes"
    if head > HEAD_BYTES:                                # before each of its headers is looked at
        return "head"
    headers = piece.get("h") or ()
    try:
        for one, other in [(piece["m"], piece["p"]), *headers]:
            one.encode("latin-1"), other.encode("latin-1")
    except (AttributeError, TypeError, ValueError):
        return "text"
    return "head" if len(headers) > MOST_HEADERS else None


class _Outbox:
    """What goes back on one stream, in pieces of PIECE_BYTES at most: what the server pushes to the robot first (whole
    messages {"t": ...}), acts' answers next, the rest in the order the stream's queue served it - and, for each request
    of that queue answered nothing, the mark that it was served, the last of which every answer after it carries
    (through)."""

    def __init__(self) -> None:
        self.pushed: deque = deque()           # packed messages pushed to the robot, each one whole
        self.control: deque = deque()          # [number, status, headers, body, at] of acts' answers
        self.bulk: deque = deque()             # the same of the queue's - status None: served, answered nothing
        self.through = 0
        self.ready = asyncio.Event()
        self.loop = asyncio.get_running_loop()

    def push(self, message: dict) -> None:
        """A message to the robot ahead of every answer - from any thread."""
        data = msgpack_io.pack(message)
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if here is self.loop:
            self._pushed(data)
        elif not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._pushed, data)

    def _pushed(self, data: bytes) -> None:
        self.pushed.append(data)
        self.ready.set()

    def answer(self, number: int, reply: dict, *, control: bool) -> None:
        (self.control if control else self.bulk).append(
            [number, int(reply.get("s") or 500), list(reply.get("h") or ()), memoryview(bytes(reply.get("b") or b"")),
             0])
        self.ready.set()

    def served(self, number: int) -> None:
        self.bulk.append([number, None, None, None, 0])
        self.ready.set()

    def _next(self) -> Optional[bytes]:
        """The next piece to write - a pushed message, else an act's answer's if one waits - or None for none."""
        if self.pushed:
            return self.pushed.popleft()
        while self.bulk and self.bulk[0][1] is None:
            self.through = self.bulk.popleft()[0]          # served, answered nothing: counted, and the next
        queue = self.control if self.control else self.bulk
        if not queue:
            return None
        entry = queue[0]
        number, status, headers, body, at = entry
        part = body[at:at + PIECE_BYTES]
        piece: dict = {"i": number, "b": bytes(part)}
        if at == 0:
            piece.update(s=status, h=[*headers, [THROUGH_HEADER, str(self.through)]])
        entry[4] = at + len(part)
        if entry[4] < len(body):
            piece["more"] = True
        else:
            queue.popleft()
        return msgpack_io.pack(piece)

    async def run(self, send: Callable, closed: asyncio.Event) -> None:
        """Write what is put here, a piece at a time, until the stream is closed."""
        while not closed.is_set():
            data = self._next()
            if data is None:
                self.ready.clear()
                await self.ready.wait()
                continue
            try:
                await send({"type": "websocket.send", "bytes": data})
            except Exception:  # noqa: BLE001 - the robot went: nothing more goes back
                closed.set()
                return


class StreamIntake:
    """
    ASGI middleware: a WebSocket to GET /stream, its messages served as requests by `app`, the rest of the server's app
    (the module's docstring); every other request passed on to `app` as it is.

    app         the server's ASGI app, which serves each request of the stream as it serves one over HTTP
    headers     what the upgrade's answer carries, as (name, value) bytes - or what returns them, read as each stream is
                accepted: FORMAT in X-Seq-Act-Formats among them
    authorized  given the upgrade's scope, whether it may open: False answers the upgrade 403. None: every one may (each
                request it carries is still checked by the app, the connection's Authorization on it)
    carried     the connection's headers each request on it carries, lowercased bytes: CARRIED unless given
    opened      called with the scope once a stream is accepted
    told        called with (the scope, the message, its size) for each message of the robot's that is no request,
                {"t": ...} - a heartbeat - as it comes; nothing answers it
    on_stream   called with (the scope, push) once a stream is accepted - push(message) sends the robot a message of
                its own, whole, ahead of every answer, from any thread - and returning what to call as the stream ends,
                or None
    most        the most bytes of a request's body held while it comes: past them the rest is not held, and the request
                is served with its length alone - the app refuses a body over its limit by its Content-Length, as over
                HTTP, where no more of it is read either (engine.serve passes its limit). None: no bound
    admission   the server's accounts of what it holds of its robots' requests, an Admission or anything with its
                reserve(n) and release(n): each request on a stream is on them from its first piece until it is answered
                - its head, its body as it comes, whole and queued, and while it is served, whether or not its stream
                has ended - and HELD is on its scope. A piece there is no room for is not kept, nor the rest of its
                request, which is answered 429 busy at its turn; a head past HEAD_BYTES or MOST_HEADERS, or a piece as
                no robot's side sends one, 400. None: nothing is counted, and nothing refused for it
    None of them may hold the stream up.
    """

    def __init__(self, app: Any, *, headers: Any = (), authorized: Optional[Callable[[dict], bool]] = None,
                 carried: tuple = CARRIED, opened: Optional[Callable[[dict], None]] = None,
                 told: Optional[Callable[[dict, dict, int], None]] = None,
                 on_stream: Optional[Callable[[dict, Callable[[dict], None]], Any]] = None,
                 most: Optional[int] = None, admission: Any = None) -> None:
        self.app, self.headers, self.authorized, self.most = app, headers, authorized, most
        self.carried, self.opened, self.told, self.on_stream = tuple(carried), opened, told, on_stream
        self.admission = admission

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope.get("type") != "websocket" or scope.get("path") != PATH:
            return await self.app(scope, receive, send)
        if (await receive()).get("type") != "websocket.connect":
            return
        if self.authorized is not None and not self.authorized(scope):
            await send({"type": "websocket.close", "code": 1008})          # refused: the upgrade answered 403
            return
        said = self.headers() if callable(self.headers) else self.headers
        await send({"type": "websocket.accept", "headers": list(said)})
        if self.opened is not None:
            self.opened(scope)
        carried = [(k, v) for k, v in scope.get("headers") or [] if k in self.carried]
        closed, stopped, acting, outbox = asyncio.Event(), asyncio.Event(), set(), _Outbox()
        ends_alone = asyncio.Event()   # its stream ended with an episode's end to serve still: nothing else is
        queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUED)
        ended = self.on_stream(scope, outbox.push) if self.on_stream is not None else None

        begun: dict = {}               # its requests with more to come, by number
        waiting: set = set()           # its requests whole and not being served yet
        ending: set = set()            # its episodes' ends, from when each came to when it is served

        async def serve(request: _Request) -> dict:
            try:
                if request.refused is not None:
                    return self._refusal(request)
                return await self._serve(scope, carried, request, closed)
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - the app's own error, answered as a 500
                # over HTTP would be and said in the server's log, as an HTTP server says one: its robot is told no more
                # than the status. Not the app's: this task itself cancelled, as its stream or its server ends - which
                # a task says from Python 3.11 on, and `stopped` of the queue's before
                if isinstance(exc, asyncio.CancelledError) and getattr(asyncio.current_task(), "cancelling",
                                                                       stopped.is_set)():
                    raise
                log.error("%s %s failed", request.method, request.path, exc_info=exc)
                return {"s": 500, "h": [], "b": f"{type(exc).__name__}: {exc}"[:500].encode()}

        async def act(request: _Request) -> None:
            try:
                outbox.answer(request.number, await serve(request), control=True)
            finally:
                request.let_go()

        async def in_turn() -> None:
            """The stream's queue: every request but an act, served one after another in the order it came - its
            episodes' ends alone (`ending`) where its stream ended with one to serve."""
            while not (closed.is_set() and queue.empty()):     # over once its stream is, whatever its app made of that
                request = await queue.get()
                waiting.discard(request)
                try:
                    if ends_alone.is_set() and request not in ending:
                        continue
                    if request.acts:
                        # its act first, as over HTTP - never one that came after it: the next episode's, read with it,
                        # waits for an observation that waits behind the end here
                        await asyncio.wait(request.acts)
                    reply = await serve(request)
                    if request.route in _SILENT and 200 <= int(reply.get("s") or 500) < 300:
                        outbox.served(request.number)
                    else:
                        outbox.answer(request.number, reply, control=False)
                finally:
                    request.let_go()
                    ending.discard(request)
            for request in ending:                 # one that waited for a place in the queue, which nothing reads now
                request.let_go()

        def read(message: dict) -> Any:
            """The request `message` is the last piece of, whole; None where it has more to come, or none is meant;
            _OVERRUN where the stream is to end."""
            data = message.get("bytes")
            try:
                piece = msgpack_io.unpack(data) if data is not None else None
                if isinstance(piece, dict) and "i" not in piece and "t" in piece:
                    if self.told is not None:  # no request (a heartbeat): nothing answers it, no number goes by
                        self.told(scope, piece, len(data))
                    return None
                number = int(piece["i"])
                if self.admission is not None and not -(1 << 63) <= number < 1 << 64:
                    raise ValueError("a number no answer could name")
                part = piece.get("b")
                if number not in begun:
                    if len(begun) >= MOST_BEGUN:
                        return _OVERRUN
                    head = len(data) - (len(part) if isinstance(part, bytes) else 0)
                    begun[number] = _Request(number, piece, head, self.admission)
                begun[number].add(part, self.most)
            except Exception:  # noqa: BLE001 - one that does not read is answered so, and the next is read
                outbox.answer(-1, {"s": 400, "h": [], "b": _UNREAD.encode()}, control=True)
                return None
            if piece.get("more"):
                return None
            begun[number].whole()
            return begun.pop(number)

        writer = asyncio.ensure_future(outbox.run(send, closed))
        server = asyncio.ensure_future(in_turn())
        try:
            while not closed.is_set():
                message = await receive()
                if message.get("type") == "websocket.disconnect":
                    break
                request = read(message)
                del message                      # its bytes let go of before anything is waited for
                if request is _OVERRUN:          # what no robot's side does: the stream ends, as one whose robot went
                    await send({"type": "websocket.close", "code": 1008})
                    break
                if request is None:
                    continue
                waiting.add(request)
                if request.route[1] == _END:
                    ending.add(request)
                    request.acts = set(acting)
                if request.route in _ON_A_TASK:
                    if len(acting) >= QUEUED:
                        # as many acts running as the queue holds requests: the next is read once one is answered, and
                        # the robot's side waits meanwhile, as it does for the queue
                        await asyncio.wait(set(acting), return_when=asyncio.FIRST_COMPLETED)
                    waiting.discard(request)
                    task = asyncio.ensure_future(act(request))
                    acting.add(task)
                    task.add_done_callback(acting.discard)
                    # a task cancelled before it began runs none of act()
                    task.add_done_callback(lambda _, its=request: its.let_go())
                    continue
                await queue.put(request)
        finally:
            closed.set()
            outbox.ready.set()
            stopped.set()
            if ending:
                # an episode's end that came is served though its robot has gone, its act first: dropped, the episode
                # would be kept, and a copy of its policy with it, until it had been idle for as long as one may be.
                # Held by the act it waits for, as that act is by what it waits for: one that can never end holds
                # neither.
                ends_alone.set()
            else:
                server.cancel()
            if self.admission is not None:
                # what else is not being served is let go of with the stream, and never served from here, though the app
                # outlives being cancelled; an act running, once it is answered
                while not ending and not queue.empty():
                    queue.get_nowait()
                for request in {*begun.values(), *waiting} - ending:
                    request.let_go()
            if ended is not None:
                ended()
            await asyncio.gather(writer, *(() if ending else (server,)), return_exceptions=True)

    def _refusal(self, request: _Request) -> dict:
        """What a request refused is answered, never served: the platform's ErrorBody, with the headers every answer
        carries - 413 where its body is past `most` too, which no later try changes."""
        # imported here: this module is read on Python 3.9, where the contract is not
        from sequence_ai.base.contract.errors import ERRORS, ErrorBody, ErrorCode
        from sequence_ai.base.presets.robot_arm import PAYLOAD_HINT

        wait = hint = None
        if request.refused in _UNLIKE:
            code, detail, details = ErrorCode.INVALID_REQUEST, _UNLIKE[request.refused], {"reason": "stream"}
        elif request.refused == "head":
            code, detail = ErrorCode.INVALID_REQUEST, (f"a request's head is at most {HEAD_BYTES} bytes, its method, "
                                                       f"path and up to {MOST_HEADERS} headers")
            details = {"reason": "head", "limit_bytes": HEAD_BYTES, "limit_headers": MOST_HEADERS}
        elif self.most is not None and request.length > self.most:
            code, hint, details = ErrorCode.PAYLOAD_TOO_LARGE, PAYLOAD_HINT, {"limit_bytes": self.most}
            detail = f"the request body is {request.length} bytes; the limit is {self.most}"
        else:
            code, wait = ErrorCode.BUSY, 1.0
            detail = "the server is reading as much as it holds room for; retry in a moment"
            details = {name: value for name, value in (
                ("in_flight_bytes", getattr(self.admission, "in_flight", None)),
                ("budget_bytes", getattr(self.admission, "budget", None))) if value is not None}
        body = json.dumps(ErrorBody(detail=detail, code=code, retry_after_s=wait, request_id=request.rid, hint=hint,
                                    details=details).model_dump(mode="json")).encode()
        said = self.headers() if callable(self.headers) else self.headers
        headers = [*([k.decode("latin-1"), v.decode("latin-1")] for k, v in said),
                   ["content-type", "application/json"], ["content-length", str(len(body))]]
        if request.rid is not None:
            headers.append([_RID, request.rid])
        if wait is not None:
            headers.append(["retry-after", str(int(wait))])
        return {"s": ERRORS[code].status, "h": headers, "b": body}

    async def _serve(self, ws_scope: dict, carried: list, request: _Request, closed: asyncio.Event) -> dict:
        """One request of the stream served by the app as it comes over HTTP/1.1, its answer whole."""
        path, _, query = request.path.partition("?")
        own = [(str(k).lower().encode("latin-1"), str(v).encode("latin-1")) for k, v in request.headers]
        own = [(k, v) for k, v in own if k not in _FRAMING and k not in _CONNECTIONS_OWN]
        named = {k for k, _ in own}
        # its body's length, whether or not all of it was held (`most`)
        length = (b"content-length", str(request.length).encode())
        headers = [*own, *((k, v) for k, v in carried if k not in named), length]
        scope = {k: v for k, v in ws_scope.items() if k not in ("subprotocols", "extensions", "state")}
        scope.update({"type": "http", "http_version": "1.1", "method": request.method,
                      "scheme": "https" if ws_scope.get("scheme") == "wss" else "http", "path": path,
                      "raw_path": path.encode(), "query_string": query.encode(), "headers": headers})
        if "state" in ws_scope:
            scope["state"] = dict(ws_scope["state"])
        if self.admission is not None:
            scope[HELD] = True
        handed = False

        async def receive() -> dict:
            nonlocal handed
            if request.body is None:            # answered, and let go of: its client is gone, as over HTTP
                return {"type": "http.disconnect"}
            if not handed:
                handed = True
                return {"type": "http.request", "body": request.body, "more_body": False}
            await closed.wait()                 # the request's client is there until the connection ends
            return {"type": "http.disconnect"}

        status, answered, chunks = 500, [], []

        async def respond(message: dict) -> None:
            nonlocal status, answered
            if message["type"] == "http.response.start":
                status, answered = int(message["status"]), list(message.get("headers") or ())
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, respond)
        return {"s": status, "h": [[k.decode("latin-1"), v.decode("latin-1")] for k, v in answered],
                "b": b"".join(chunks)}
