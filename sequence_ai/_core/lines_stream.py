"""
The robot's stream over each of its uplinks - a Starlink terminal and a cellular modem, say (connect(..., lines=[...])):
a WorkerStream by each line, its connection bound to the line's interface; each request goes on every line that is
open, and its first answer is the one used.

In one sentence: each line opens a stream of its own (worker_stream.open_stream, bind=) → an observation post goes on
every open line with room, and counts as taken once the first line's server took it (a server keeps a number once:
StreamStore.put) → an act goes on every open line not still carrying the act before, under its one request id, which
the server runs once and answers on each line → the first answer is returned, the others read as they come and how much
later counted → a line that ended opens again in the background while the others carry everything; the stream ends
only when every line has.

WHY every observation on every line: an act waits at the server for the observations before it, so posted on one line
alone, an act that went on another would wait for that line.
WHY an act is never given a line still carrying the act before: a line that stopped answering would collect a queue of
acts behind it.

The cost: every observation and every act is sent on each line - two lines, twice the upload.
"""
from __future__ import annotations

import concurrent.futures
import statistics
import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Sequence

import httpx

from . import worker_stream as _stream
from .daemons import Daemons


REOPEN_S = 1.0

LATER_KEPT = 64

LATELY_S = 2.0


class _Line:
    """One uplink: its name (a network interface), its stream while it is open, and what it carried."""

    __slots__ = ("name", "stream", "opening", "acts", "first", "errors", "busy", "later_ms", "why")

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

    @property
    def alive(self) -> bool:
        stream = self.stream
        return stream is not None and stream.alive


class _Climbs:
    """An act on its way up every open line (climb.Climb of each): its worker's to answer once one has brought
    it."""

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

    def silent(self, for_s: float) -> bool:
        return self.brought() and all(climb.silent(for_s) or not climb.brought() for climb in self._each)

    def gone_s(self) -> float:
        return max(climb.gone_s() for climb in self._each)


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
        threading.Thread(target=self._keep, daemon=True, name="seq-lines").start()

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
                if not line.alive and not line.opening:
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
        """One request queued on every open line (an observation post on those with room, where any has), never
        waiting: a pending done as the first line's is done well - an observation post its server took, an answer -
        or, once every line's is done and none was, with the first line's refusal, else its error. StreamClosed with no
        line open, or none whose server a post was made for (worker_stream._refuse_untaken)."""
        lines = self._open_lines()
        if not lines:
            raise _stream.StreamClosed(self._closed or "no line is open")
        if not control:
            lines = [line for line in lines if line.stream.room(0.0)] or lines
        if silent and body:
            measured, self.measures = self.measures, False
            self._on = [line.stream for line in lines]
            if measured:
                self._measured, self._measured_at = self._on, time.monotonic()
            for stream in self._on:
                stream.measures = measured
        merged = _stream._Pending(0, trace, control, silent, on_done)
        merged.begun = True
        state = {"left": len(lines), "refused": None, "error": None, "done": False}

        def done(pending: Any, line: _Line) -> None:
            well = pending.error is None and (pending.answer is None or not silent)
            with self._lock:
                if state["done"]:
                    return
                if not well:
                    line.errors += pending.error is not None
                    if pending.error is None and state["refused"] is None:
                        state["refused"] = pending
                    elif pending.error is not None and state["error"] is None:
                        state["error"] = pending.error
                    state["left"] -= 1
                    if state["left"] > 0:
                        return
                    pending = state["refused"]
                state["done"] = True
                merged.answer = pending.answer if pending is not None else None
                merged.error = state["error"] if pending is None else None
                if pending is not None:
                    merged.began_at, merged.sent_at = pending.began_at, pending.sent_at
            merged.sent.set()
            merged._finish()

        taken, closed = 0, []
        for line in lines:
            try:
                line.stream.submit(method, path, headers, body, None, control=control, silent=silent,
                                   on_done=lambda pending, line=line: done(pending, line), key=key, after=after,
                                   again=again)
                taken += 1
            except _stream.StreamClosed as exc:
                closed.append((line, exc))
        if not taken:
            raise _stream.StreamClosed(self._closed or "no line took it")
        for line, exc in closed:
            failed = _stream._Pending(0, None, control, silent, None)
            failed.error = exc
            done(failed, line)
        return merged

    def handle(self, request: httpx.Request) -> httpx.Response:
        """One httpx request on every open line - an act on those not still carrying the act before -, each on a thread
        of its own: the first answer, the others read as they come and how much later counted. What the first line met
        when every line failed."""
        act = request.method == "POST" and request.url.path == "/act"
        with self._lock:
            lines = self._open_lines()
            if act:
                lines = [line for line in lines if not line.busy] or lines
                for line in lines:
                    line.busy += 1
                    line.acts += 1
        if not lines:
            raise _stream.Unwritten(self._closed or "no line is open")
        request.read()
        asked: dict = {}
        for line in lines:
            try:
                asked[self._pool.submit(self._one, line, request, act)] = line
            except RuntimeError:
                if act:
                    with self._lock:
                        line.busy -= 1
        if not asked:
            raise _stream.Unwritten(self._closed or "the stream ended")
        first_error: Optional[BaseException] = None
        for future in concurrent.futures.as_completed(asked):
            try:
                response = future.result()
            except Exception as exc:
                first_error = first_error or exc
                continue
            line, came = asked[future], time.monotonic()
            if act:
                with self._lock:
                    line.first += 1
            for other, behind in asked.items():
                if other is not future:
                    other.add_done_callback(lambda f, behind=behind, came=came: self._later(behind, came, f))
            return response
        assert first_error is not None
        raise first_error

    def _one(self, line: _Line, request: httpx.Request, act: bool) -> httpx.Response:
        stream = line.stream
        try:
            if stream is None:
                raise _stream.Unwritten(f"line {line.name} is not open")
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
            if not lines or any(line.stream.room(0.0) for line in lines):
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

    def to_bring(self) -> int:
        """WorkerStream.to_bring, of the line the least behind."""
        return min((line.stream.to_bring() for line in self._open_lines()), default=0)

    def unheard_s(self) -> float:
        return min((line.stream.unheard_s() for line in self._open_lines()), default=0.0)

    def silent_s(self) -> float:
        return min((line.stream.silent_s() for line in self._open_lines()), default=0.0)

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

    def close(self, why: str = "the robot's side closed the stream") -> None:
        self._end(why)

    def _end(self, why: str) -> None:
        with self._lock:
            if self._closed is not None:
                return
            self._closed = why
            streams = [line.stream for line in self._lines if line.stream is not None]
        for stream in streams:
            stream.close(why)
        self._pool.shutdown()

    def stats(self) -> list:
        """Each line's numbers, in order: its interface, whether it is open (and why not), the acts sent on it, how
        many it answered first, its failed requests, and how much later than the first its other answers came."""
        with self._lock:
            return [{"line": line.name, "open": line.alive, **({} if line.alive else {"why": line.why}),
                     "acts": line.acts, "first": line.first, "errors": line.errors,
                     "later_ms_p50": round(statistics.median(line.later_ms), 1) if line.later_ms else None}
                    for line in self._lines]
