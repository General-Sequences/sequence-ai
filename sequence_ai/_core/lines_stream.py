"""
The robot's stream over each of its uplinks - a Starlink terminal and a cellular modem, say (connect(..., lines=[...])):
a WorkerStream by each line, its connection bound to the line's interface; each request goes on every line that is
open, and its first answer is the one used.

In one sentence: each line opens a stream of its own (worker_stream.open_stream, bind=) → an observation post goes on
every open line, at once where it has room, else as soon as it has (_keep_up), and counts as taken once the first line's
server took it (a server keeps a number once: StreamStore.put); one that another line has not begun by then never goes
there → an act goes on every open line, on one still carrying the act before once it does not, under its one request
id, which the server runs once and answers on each line → the first answer is returned, the others read as they come and
how much later counted → a line that ended opens again in the background while the others carry everything; the stream
ends only when every line has.

WHY every observation on every line: an act waits at the server for the observations before it, so posted on one line
alone, an act that went on another would wait for that line.
WHY an act is never given a line still carrying the act before: a line that stopped answering would collect a queue of
acts behind it.

WHY one that a line had no room for goes on it still: that line may be the fast one, full for a moment, and an act would
wait for the slow one to bring it.

The cost: every act is sent on each line, and every observation but one that another line brought before this one began
it - two lines, up to twice the upload.
"""
from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Sequence

import httpx

from . import worker_stream as _stream
from .daemons import Daemons


REOPEN_S = 1.0



NEW_FIRST_S, MADE_S = 0.02, 1.0


STILL_S = 0.3

LATER_KEPT = 64

LATELY_S = 2.0


class _Line:
    """One uplink: its name (a network interface), its stream while it is open, and what it carried."""

    __slots__ = ("name", "stream", "opening", "acts", "first", "errors", "busy", "later_ms", "why", "passed",
                 "moved_at")

    def __init__(self, name: str) -> None:
        self.name = name
        self.stream: Optional[_stream.WorkerStream] = None
        self.opening = False
        self.acts = 0
        self.first = 0
        self.errors = 0
        self.busy = 0
        self.later_ms: deque = deque(maxlen=LATER_KEPT)
        self.why: Optional[str] = None
        self.passed: Any = None
        self.moved_at = 0.0

    @property
    def alive(self) -> bool:
        stream = self.stream
        return stream is not None and stream.alive

    def stands(self) -> bool:
        """Whether it has some of what it was given yet to pass on, and passed none on for STILL_S - or twice its round
        trip, where that is longer."""
        stream, now = self.stream, time.monotonic()
        passed = stream, stream.passed_on()
        if passed != self.passed or not stream.to_bring():
            self.passed, self.moved_at = passed, now
        return now - self.moved_at >= max(STILL_S, 2 * stream.trip_s())


class _Shared:
    """One request, `merged`, on the streams it was given to - `on`: each one's own of it, None while it is queued
    there; `left`: how many still carry it -, each given `asks` and the body `again` makes (WorkerStream.submit).
    `done` with the first that brings it (LinesStream._over)."""

    __slots__ = ("merged", "on", "left", "asks", "refused", "error", "done")

    def __init__(self, merged: Any, streams: list, **asks: Any) -> None:
        self.merged, self.asks, self.done = merged, asks, False
        self.on, self.left = dict.fromkeys(streams), len(streams)
        self.refused: Any = None
        self.error: Optional[BaseException] = None


class _Climbs:
    """An act on its way up every open line (climb.Climb of each): its worker's to answer once one has brought
    it."""

    alone = False

    def __init__(self, stream: "LinesStream", each: list) -> None:
        self.stream, self._each = stream, each

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Climbs) and self._each == other._each

    def moved(self) -> Optional[float]:
        return max((at for at in [climb.moved() for climb in self._each] if at is not None), default=None)

    def there(self) -> Optional[float]:
        return min((at for at in [climb.there() for climb in self._each] if at is not None), default=None)

    def begun(self) -> bool:
        return any(climb.begun() for climb in self._each)

    def may_be_there(self) -> bool:
        return any(climb.may_be_there() for climb in self._each)

    def brought(self) -> bool:
        return any(climb.brought() for climb in self._each)

    def taken(self) -> bool:
        return any(climb.taken() for climb in self._each)

    def still(self) -> bool:
        return all(climb.still() for climb in self._each)

    def lost(self, since: bool) -> bool:
        return self.brought() and all(climb.lost(since) or not climb.brought() for climb in self._each)

    def heard(self, since: float) -> bool:
        return any(climb.heard(since) for climb in self._each)

    def mute(self, since: float) -> bool:
        return any(climb.mute(since) for climb in self._each)

    def silent_s(self) -> float:
        """... of those it went up: one still at the act before it, or opened since, says nothing of this one."""
        return min((climb.silent_s() for climb in self._each if climb.pending is not None), default=0.0)

    def silent(self, for_s: float) -> bool:
        return self.brought() and all(climb.silent(for_s) or not climb.brought() for climb in self._each)

    def gone_s(self) -> float:
        return max(climb.gone_s() for climb in self._each)

    def loaded(self) -> bool:
        """Never: an act stays with a worker that answers nothing as that is dialed beside its line meanwhile, and none
        is beside several lines (StreamLink.beside)."""
        return False


class LinesStream:
    """
    The robot's stream over two or more lines (the module's docstring), as one WorkerStream to the transport that keeps
    it (worker_link.StreamLink): `said`, `alive`, `why_closed`, `submit`, `handle`, `room`, `unwritten_since`,
    `unwritten`, `unsaid_s`, `silent_s` and what goes with it, `ping`, `send_message`, `close`, and each line's numbers
    in `stats()`.

    names       the lines, by their network interface, in order: the first one's opening answer is `said`
    open_line   open_line(name, timeout_s, on_quiet) -> the WorkerStream of the line `name`, its connection bound to
                it; `on_quiet` is what the line's stream calls when it went silent
    timeout_s   how long the lines have to open: the first that does makes the stream; the others open meanwhile and
                after it. What the first line met is raised when none did
    """

    left = False

    def __init__(self, names: Sequence[str], open_line: Callable[[str, float, Callable[[], None]], Any], *,
                 timeout_s: float, reopen_s: float = REOPEN_S) -> None:
        if len(names) < 2:
            raise ValueError(f"lines are two or more, and {list(names)} is {len(names)}")
        self._lines = [_Line(name) for name in names]
        self._open_line, self._reopen_s, self._timeout_s = open_line, reopen_s, timeout_s
        self._lock = threading.Lock()
        self._closed: Optional[str] = None

        self._posts: list[_Shared] = []
        self._told_room = 0.0
        self._lacks = threading.Condition(self._lock)
        self._turn = threading.Condition(self._lock)
        self._pool = Daemons(4 * len(names), "seq-line")


        self.measures = True
        self._on: list = []
        self._measured: list = []
        self._measured_at = 0.0
        self.said: dict = {}
        opened, left, first_error = threading.Event(), [len(self._lines)], []

        def tried(line: _Line, error: Optional[BaseException]) -> None:
            with self._lock:
                left[0] -= 1
                if error is not None and not first_error:
                    first_error.append(error)
                if line.alive or left[0] == 0:
                    opened.set()

        for line in self._lines:
            self._open(line, timeout_s, then=tried)
        opened.wait(timeout_s)
        if not any(line.alive for line in self._lines):
            self._end("no line opened")
            if first_error:
                raise first_error.pop()
            raise _stream.NotOpened(f"no line of {self.names} opened in {timeout_s:.1f} s")
        self.opened_at = time.monotonic()
        threading.Thread(target=self._keep, daemon=True, name="seq-lines").start()
        for line in self._lines:
            threading.Thread(target=self._keep_up, args=(line,), daemon=True, name=f"seq-line-{line.name}-up").start()

    @property
    def names(self) -> list:
        return [line.name for line in self._lines]


    def _open(self, line: _Line, timeout_s: float, *,
              then: Optional[Callable[[_Line, Optional[BaseException]], None]] = None) -> None:
        """Open `line` on a thread of its own; `then(line, error)` once it opened (error None) or failed."""
        with self._lock:
            if self._closed is not None or line.opening:
                return
            line.opening = True

        def run() -> None:
            error: Optional[BaseException] = None
            try:
                stream = self._open_line(line.name, timeout_s, lambda: self._silent(line))
            except Exception as exc:
                error = exc
                line.why = f"{type(exc).__name__}: {exc}"[:200]
            else:
                with self._lock:
                    closed = self._closed
                    if closed is None:
                        line.stream, line.why = stream, None
                        if not self.said:
                            self.said = stream.said
                        self._lacks.notify_all()
                        self._turn.notify_all()
                if closed is not None:
                    stream.close(closed)
            finally:
                with self._lock:
                    line.opening = False
                if then is not None:
                    then(line, error)
                error = None

        threading.Thread(target=run, daemon=True, name=f"seq-line-{line.name}").start()

    def _keep(self) -> None:
        """Every REOPEN_S: each line that ended, or did not open, opened again - until the stream ends."""
        while self._closed is None:
            time.sleep(self._reopen_s)
            if not self.alive:
                return
            for line in self._lines:
                if not line.opening and not line.alive:
                    if line.stream is not None and line.why is None:
                        line.why = line.stream.why_closed
                    self._open(line, self._timeout_s)

    def _silent(self, line: _Line) -> None:
        """A line's stream that went silent: closed, so it opens again (_keep), the others carrying meanwhile."""
        stream = line.stream
        if stream is not None:
            stream.close(f"line {line.name} went silent")

    def _open_lines(self) -> list:
        return [line for line in self._lines if line.alive]


    @property
    def alive(self) -> bool:
        """Whether a line is open. Once none is, the stream has ended, its lines closed - a line opening again included:
        the transport opens it anew, as a stream that ended, and what was on its way goes again as after any."""
        if self._closed is not None:
            return False
        if any(line.alive for line in self._lines):
            return True
        self._end("every line ended: " + "; ".join(
            f"{line.name}: {line.why or (line.stream.why_closed if line.stream is not None else None) or 'ended'}"
            for line in self._lines))
        return False

    @property
    def why_closed(self) -> Optional[str]:
        return self._closed

    def takes(self, name: str) -> bool:
        """Whether the server behind each open line named `name` as that line's stream opened: a post goes on every one,
        and a line opened again may reach a server started again since."""
        lines = self._open_lines()
        return bool(lines) and all(_stream.named(line.stream.said, name) for line in lines)

    @property
    def dialled(self) -> Optional[tuple]:
        """Where the first of its open lines was dialled (worker_stream.WorkerStream.dialled)."""
        return next((line.stream.dialled for line in self._open_lines()), None)

    def submit(self, method: str, path: str, headers: list, body: bytes, trace: Any = None, *, control: bool = False,
               silent: bool = False, on_done: Optional[Callable[[Any], None]] = None, key: Optional[str] = None,
               after: Optional[str] = None, again: Optional[Callable[[], bytes]] = None) -> Any:
        """One request queued on every open line - an observation post on those with room, where any has, and on the
        others once they have (_keep_up) -, never waiting: a pending done as the first line's is done well - an
        observation post its server took, an answer - or, once every line's is done and none was, with the first line's
        refusal, else its error; one its server had no room for, at once. StreamClosed with no line open, or none whose
        server a post was made for (worker_stream._refuse_untaken).
        WHY not once each line's was refused for want of room: a slow line brings its own seconds later, and all that
        while nothing more would go up the fast one."""
        lines = self._open_lines()
        if not lines:
            raise _stream.StreamClosed(self._closed or "no line is open")
        post = silent and bool(body)
        if post:
            self._told_room = 0.0
            lines = self._roomy(lines) or lines
            measured, self.measures = self.measures, False
            self._on = [line.stream for line in lines]
            if measured:
                self._measured, self._measured_at = self._on, time.monotonic()
            for stream in self._on:
                stream.measures = measured
        elif key is not None:
            self._ends(key)
        merged = _stream._Pending(0, trace, control, silent, on_done)
        merged.begun = True
        one = _Shared(merged, [line.stream for line in lines], method=method, path=path, headers=headers,
                      control=control, silent=silent, key=key, after=after, again=again or (lambda: body))
        failed = [(line, self._give(one, line, stream, body)) for line, stream in zip(lines, list(one.on))]
        failed = [(line, exc) for line, exc in failed if exc is not None]
        if len(failed) == len(lines):
            raise _stream.StreamClosed(self._closed or "no line took it")
        for line, exc in failed:
            self._failed(one, line, exc)
        if post:
            with self._lock:
                if not one.done:
                    self._posts.append(one)
                    self._lacks.notify_all()
        return merged

    def _give(self, one: _Shared, line: _Line, stream: Any, body: bytes) -> Optional[_stream.StreamClosed]:
        """`one` queued on `stream`, that of `line`: why not, where that takes it no more."""
        try:
            one.on[stream] = stream.submit(body=body, on_done=lambda own: self._over(one, own, line), **one.asks)
        except _stream.StreamClosed as exc:
            return exc
        return None

    def _failed(self, one: _Shared, line: _Line, exc: BaseException) -> None:
        own = _stream._Pending(0, None, False, True, None)
        own.error = exc
        self._over(one, own, line)

    def _over(self, one: _Shared, own: Any, line: _Line) -> None:
        """`one` is over on `line`, as `own` says: and so it is, where that ends it (submit)."""
        post = one.asks["silent"]
        with self._lock:
            if one.done:
                return
            if own.error is not None or post and own.answer is not None:
                line.errors += own.error is not None
                if own.error is None and one.refused is None:
                    one.refused = own
                elif own.error is not None and one.error is None:
                    one.error = own.error
                one.left -= 1
                if one.left > 0 and not (own.error is None and own.answer[0] == 413):
                    return
                own = one.refused
            one.done = True
            self._posts = [other for other in self._posts if other is not one]
            others = [(stream, its) for stream, its in one.on.items() if post and its is not None and its is not own]
        one.merged.answer = own.answer if own is not None else None
        one.merged.error = one.error if own is None else None
        if own is not None:
            one.merged.began_at, one.merged.sent_at = own.began_at, own.sent_at
        for stream, its in others:
            stream.drop(its)
        one.merged.sent.set()
        one.merged._finish()


    def _ends(self, episode: str) -> None:
        """None of the episode's observation posts goes on another line from here on, behind its end: its server would
        begin it again."""
        with self._lock:
            self._posts = [one for one in self._posts if one.asks["key"] != episode]

    def _next_of(self, line: _Line) -> Optional[_Shared]:
        """The first observation post on its way that `line`, open, was not given (under self._lock)."""
        stream = line.stream
        return next((one for one in self._posts if stream not in one.on), None) if line.alive else None

    def _roomy(self, lines: list) -> list:
        """Those of the open `lines` that a new observation post goes on: with room, that pass on what they have - or
        where none does -, and lack none that only a line which does not carries: that goes there first."""
        moving = [line for line in lines if not line.stands()] or lines
        streams = {line.stream for line in moving}
        with self._lock:
            lacks = [(line, self._next_of(line)) for line in moving]
        return [line for line, one in lacks if (one is None or streams & one.on.keys()) and line.stream.room(0.0)]

    def _keep_up(self, line: _Line) -> None:
        """`line` given what it lacks, in order, as it has room for it that no new one takes, until the stream ends."""
        while self._closed is None:
            with self._lock:
                if self._next_of(line) is None:
                    self._lacks.wait()
                    continue
                stream = line.stream
            if not stream.room(self._reopen_s):
                continue
            time.sleep(NEW_FIRST_S)
            if time.monotonic() - self._told_room < MADE_S:
                continue
            with self._lock:
                one = self._next_of(line)
            if one is None or line.stream is not stream or not stream.room(0.0):
                continue
            body = one.asks["again"]()
            with self._lock:
                if one not in self._posts:
                    continue
                one.on[stream] = None
                one.left += 1
                stream.measures = False
                exc = self._give(one, line, stream, body)
            if exc is not None:
                self._failed(one, line, exc)

    def handle(self, request: httpx.Request) -> httpx.Response:
        """One httpx request on every open line, each on a thread of its own - an act on one still carrying the act
        before once it does not, where none answered it by then -: the first answer, the others read as they come and
        how much later counted. What the first line met once every open line failed, or once those it went on at first
        did and its time is up (its read bound, which one that it goes on later has what is left of)."""
        act = request.method == "POST" and request.url.path == "/act"
        request.read()
        if (ended := request.extensions.get(_stream.ENDS)) is not None:
            self._ends(ended)
        bounds, began = request.extensions.get("timeout") or {}, time.monotonic()
        until = math.inf if bounds.get("read") is None else began + bounds["read"]
        asked: dict = {}
        at_first = 0
        while True:
            with self._lock:
                lines = [line for line in self._open_lines() if all(line.stream is not on for _, on in asked.values())]
                lines = [line for line in lines if not act or not line.busy] or ([] if asked else lines)
                given = [(line, line.stream) for line in lines]
                for line in lines if act else ():
                    line.busy += 1
                    line.acts += 1
            for line, stream in given:
                try:
                    own = self._pool.submit(self._one, line, stream, request, act)
                except RuntimeError:
                    if act:
                        with self._lock:
                            line.busy -= 1
                    continue
                asked[own] = line, stream
                own.add_done_callback(self._told)
            if not asked:
                raise _stream.Unwritten(self._closed or "no line is open")
            at_first = at_first or len(asked)
            answered = self._first_of(asked, act, at_first, until)
            if answered is not None:
                return answered
            took = time.monotonic() - began
            request = httpx.Request(request.method, request.url, headers=request.headers, content=request.content,
                                    extensions={**request.extensions, "timeout": {
                                        k: v if v is None else max(0.05, v - took) for k, v in bounds.items()}})

    def _first_of(self, asked: dict, act: bool, at_first: int, until: float) -> Optional[httpx.Response]:
        """The first answer to a request that went on the lines of `asked`, waited for: None where another line is there
        for it before one came. Raises what the first of them met once each failed, with no line there or to come, or,
        past `until`, once the `at_first` ones did."""
        with self._turn:
            while True:
                over = [own for own in asked if own.done()]
                first = next((own for own in over if own.exception() is None), None)
                if first is not None:
                    break
                left, waits = until - time.monotonic(), any(own not in over for own in list(asked)[:at_first])
                others = [line for line in self._open_lines() if act and left > 0
                          and all(line.stream is not on for _, on in asked.values())]
                if any(not line.busy for line in others):
                    return None
                if len(over) == len(asked) and not others or left <= 0 and not waits:
                    raise next(iter(asked)).exception()
                self._turn.wait(None if waits or left == math.inf else left)
            came = time.monotonic()
            asked[first][0].first += act
        for own, (line, _) in asked.items():
            if own is not first:
                own.add_done_callback(lambda f, line=line: self._later(line, came, f))
        return first.result()

    def _told(self, _: Any = None) -> None:
        with self._turn:
            self._turn.notify_all()

    def _one(self, line: _Line, stream: Any, request: httpx.Request, act: bool) -> httpx.Response:
        try:
            return stream.handle(request)
        except Exception:
            with self._lock:
                line.errors += 1
            raise
        finally:
            if act:
                with self._lock:
                    line.busy -= 1

    def _later(self, line: _Line, came: float, future: Any) -> None:
        if future.exception() is None:
            with self._lock:
                line.later_ms.append((time.monotonic() - came) * 1000.0)

    def room(self, timeout_s: float = 0.0) -> bool:
        """Whether an open line has room for another observation post, waited for up to `timeout_s`; True with none
        open, so a caller goes on to meet that."""
        end = time.monotonic() + timeout_s
        while True:
            lines = self._open_lines()
            if not lines or self._roomy(lines):
                self._told_room = time.monotonic()
                return True
            left = end - time.monotonic()
            if left <= 0:
                return False
            lines[0].stream.room(min(left, 0.005))

    def unwritten_since(self) -> Optional[float]:
        """WorkerStream.unwritten_since of the line the least behind: an observation is taken as the first line brings
        it."""
        each = [line.stream.unwritten_since() for line in self._open_lines()]
        return None if not each or None in each else max(each)

    @property
    def answers_pings(self) -> bool:
        return any(line.stream.answers_pings for line in self._open_lines())

    def unsaid_s(self) -> float:
        """WorkerStream.unsaid_s, unheard_s and silent_s, of the line the least behind: its worker is there while one
        line says so."""
        return min((line.stream.unsaid_s() for line in self._open_lines()), default=0.0)

    def act_there_s(self, made: float) -> float:
        return max((line.stream.act_there_s(made) for line in self._open_lines()), default=0.0)

    def passed_on(self) -> int:
        """WorkerStream.passed_on, of the line that brought the most: each carries the same."""
        return max((line.stream.passed_on() for line in self._open_lines()), default=0)

    def line_has(self) -> Optional[tuple]:
        """WorkerStream.line_has, of its one line: None while it has another open, which may bring the same sooner."""
        each = self._open_lines()
        return each[0].stream.line_has() if len(each) == 1 else None

    def to_bring(self) -> int:
        """WorkerStream.to_bring, of the line the least behind."""
        return min((line.stream.to_bring() for line in self._open_lines()), default=0)

    def unheard_s(self) -> float:
        return min((line.stream.unheard_s() for line in self._open_lines()), default=0.0)

    def silent_s(self) -> float:
        return min((line.stream.silent_s() for line in self._open_lines()), default=0.0)

    def trip_s(self) -> float:
        """WorkerStream.trip_s, of the quickest line."""
        return min((line.stream.trip_s() for line in self._open_lines()), default=0.0)

    def line_takes(self) -> float:
        """WorkerStream.line_takes, of the line that takes the most: 0 where one of them does not say."""
        each = [line.stream.line_takes() for line in self._open_lines()]
        return max(each, default=0.0) if all(each) else 0.0

    def measure(self) -> None:
        """WorkerStream.measure, on each line alike that the last observation went on: what is left of one that a line
        has written whole is no measure of them, as that one may have brought it."""
        self.measures = True
        if all(stream.unwritten_since() is not None for stream in self._on):
            self._measured = self._on
            for stream in self._measured:
                stream.measure()

    def coming(self) -> Optional[list]:
        """WorkerStream.coming, of the line that brought the most lately: an observation is taken as the first line
        brings it - of one that began since, where there is one, as nothing compares with it yet. [] once one brought
        all of it."""
        each = [came for stream in self._measured if stream.alive and (came := stream.coming()) is not None]
        if not each or [] in each:
            return [] if each else None
        since, last = time.monotonic() - LATELY_S, max(each, key=lambda came: came[0][0])
        if last[0][0] > since:
            return last
        return max(each, key=lambda came: came[-1][1] - next((had for at, had in reversed(came) if at <= since),
                                                             came[0][1]))

    @property
    def brought(self) -> list:
        """WorkerStream.brought, of the line that had the last measured one there first; [] while none has."""
        each = [stream.brought for stream in self._measured]
        return min((came for came in each if came and came[0][0] >= self._measured_at),
                   key=lambda came: came[-1][0], default=[])

    def unwritten(self) -> tuple[int, int, float]:
        """WorkerStream.unwritten of the line the least behind - and nothing of what its socket took: that line may have
        been another a moment ago."""
        return min((line.stream.unwritten()[0] for line in self._open_lines()), default=0), 0, 0.0

    def expects_act(self, rid: str) -> None:
        for line in self._open_lines():
            line.stream.expects_act(rid)

    def forgets_act(self, rid: str) -> None:
        for line in self._open_lines():
            line.stream.forgets_act(rid)

    def climb(self, rid: Optional[str]) -> Optional["_Climbs"]:
        """WorkerStream.climb, over every line it goes up."""
        each = [climb for climb in [line.stream.climb(rid) for line in self._open_lines()] if climb is not None]
        return _Climbs(self, each) if each else None

    def ping(self) -> None:
        for line in self._open_lines():
            line.stream.ping()

    def send_message(self, message: dict) -> None:
        """`message` on every open line. StreamClosed when no line took it."""
        sent = False
        for line in self._open_lines():
            try:
                line.stream.send_message(message)
                sent = True
            except _stream.StreamClosed:
                pass
        if not sent:
            raise _stream.StreamClosed(self._closed or "no line is open")

    def close(self, why: str = "the robot's side closed the stream", *, cut: bool = False) -> None:
        """WorkerStream.close, of each line."""
        self._end(why, cut=cut)

    def _end(self, why: str, *, cut: bool = False) -> None:
        with self._lock:
            if self._closed is not None:
                return
            self._closed = why
            streams = [line.stream for line in self._lines if line.stream is not None]
            self._lacks.notify_all()
        for stream in streams:
            stream.close(why, cut=cut)
        self._pool.shutdown()

    def stats(self) -> list:
        """Each line's numbers, in order: its interface, whether it is open (and why not), the acts sent on it, how
        many it answered first, its failed requests, and how much later than the first its other answers came."""
        with self._lock:
            return [{"line": line.name, "open": line.alive, **({} if line.alive else {"why": line.why}),
                     "acts": line.acts, "first": line.first, "errors": line.errors,
                     "later_ms_p50": round(statistics.median(line.later_ms), 1) if line.later_ms else None}
                    for line in self._lines]
