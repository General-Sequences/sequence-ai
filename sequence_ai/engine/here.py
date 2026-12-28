# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The two threads of serve(): the policy's code on the one that called it - a program's main thread, where the policy was
built - and its HTTP server on one beside it.

In one sentence: each call the server makes of the policy waits in a Here → the thread that called serve() runs them,
one at a time, until the server has stopped → a Ctrl-C or a SIGTERM stops the server as uvicorn stops on one, heard at
once, though the policy is in one long call, by a thread that waits for it and alone decides what follows (_Signals) → a
call that nobody waits for any more has CALL_S to end, then gets a KeyboardInterrupt → after a SIGTERM the policy's
@shutdown runs there too, as serve()'s caller runs it after a Ctrl-C, and in ENDS_S all of it is done or cut → a call
that hears nothing, a single one in C, is ended with the process: then, or by a second signal.

WHY the policy there: what its constructor set that Python, PyTorch and CUDA keep for each thread
(torch.set_default_device, torch.set_grad_enabled and, from PyTorch 2.13, torch._dynamo.config) holds as it answers, and
it may call what Python takes on the main thread alone, signal.signal(): as in a worker of the platform.
WHY a signal is heard by a byte (signal.set_wakeup_fd): Python runs its handlers on the main thread, between two steps
of the policy's code, and a model that JAX compiles is one step, of a minute.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import functools
import logging
import math
import os
import queue
import signal
import socket
import sys
import threading
import time
import types
from typing import Any, Callable, Iterator, Optional

from .._core.daemons import _HEARD_S, Daemons

__all__ = ["CALL_S", "ENDS_S", "Here", "NoThread", "beside", "following", "serving"]

log = logging.getLogger("sequence_ai.serve")

# How long a call nobody waits for has to end, and again once it got its KeyboardInterrupt: docker stop kills a server
# not ended in 10 s.
CALL_S = 2.0
# How long after a SIGTERM a server whose policy has a @shutdown has ended: what the platform gives a copy for the act
# it is in and its @shutdown, 10 s, less one, for docker stop kills it then. The requests in hand have REQUESTS_S of it.
ENDS_S, REQUESTS_S = 9.0, 4.0
# How long a second Ctrl-C leaves a server to end in.
FORCED_S = 1.5
# Sooner than this after a signal, the same one is that one still: systemd sends a SIGTERM to every process of a
# service, and what started this one there, as uv run, sends it on; so do a terminal and torchrun a Ctrl-C.
AGAIN_S, CTRL_C_S = 1.0, 0.2
# What stops a server: a Ctrl-C, a SIGTERM and, on Windows, a Ctrl-Break, as uvicorn has them.
_STOPS = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name)]


class NoThread(RuntimeError):
    """A thread of a server's own that the system would not start - its event loop's, the seats' count's, an executor's
    of that loop: Thread.start raised "can't start new thread", the system starting no more threads for this process.
    Nothing the policy did, and nothing that passes: the server stops, saying so, and serve() raises it.
    WHY: in a container run with --pids-limit 5, `sequence serve` said "the policy failed on the example (RuntimeError:
    can't start new thread)" - the policy blamed for the container's limit - and never stopped."""

    def __str__(self) -> str:
        return (f"this server could not start a thread of its own ({self.__cause__}): the system starts no more "
                "threads for this process - a container's --pids-limit, ulimit -u or its memory limits them; raise "
                "that limit")


class _Cut(KeyboardInterrupt):
    """Raised in the call a Here is in, to end it there (Here.cut)."""


class _Over(Exception):
    """No signal is a server's any more (_Signals.heard has ended)."""


class Here(concurrent.futures.Executor):
    """An executor whose calls run on the thread that calls work(), one at a time, in the order they were asked. No
    method of it is named run: what has one is a group's thread to a policy's copy (ranks.Mirrored)."""

    def __init__(self) -> None:
        self._asked: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._lock, self._pid = threading.Lock(), os.getpid()
        self._over = self._calling = self._cut = False
        self.left = threading.Event()                 # work() has returned
        self.after: Optional[Callable[[], Any]] = None                        # called there after each call

    @property
    def over(self) -> bool:
        """Whether it takes no more: what asked it has no more to ask."""
        return self._over

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> "concurrent.futures.Future[Any]":
        """`fn(*args, **kwargs)` on the thread that calls work(), its answer to come. RuntimeError once shut down."""
        future: "concurrent.futures.Future[Any]" = concurrent.futures.Future()
        with self._lock:
            # refused in ThreadPoolExecutor's words: shut down, or the program over but for the thread serve() runs on
            if self._over or not threading.main_thread().is_alive():
                raise RuntimeError(f"cannot schedule new futures after {'' if self._over else 'interpreter '}shutdown")
            self._asked.put((future, functools.partial(fn, *args, **kwargs)))
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """No more taken: work() returns once it has run what was asked - with `cancel_futures`, the call it is in
        alone. That is for its own thread to wait for, so `wait` waits for nothing."""
        with self._lock:
            while cancel_futures:
                try:
                    asked = self._asked.get_nowait()
                except queue.Empty:
                    break
                if asked is not None:
                    asked[0].cancel()
            self._asked.put(None)
            self._over = True                         # said once nothing asked is left to begin

    def finish(self) -> None:
        """No more taken, and the call it is in waited for: a program that ends while this runs on a daemon thread waits
        for it, as Python does for a ThreadPoolExecutor's - one cut there could take the whole program down with it."""
        if os.getpid() == self._pid:                  # not in a process forked from it, which has not that thread
            self.shutdown(cancel_futures=True)
            self.left.wait()

    def work(self) -> None:
        """Run each call asked, on this thread, until it is shut down."""
        try:
            while True:
                try:
                    # a wait with an end: a signal that comes just before one starts is heard only once it is over
                    asked = self._asked.get(timeout=_HEARD_S)
                except queue.Empty:
                    continue
                if asked is None:
                    return
                future, call = asked
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(self._called(call))
                    except _Cut:
                        future.set_exception(concurrent.futures.CancelledError())
                    except BaseException as exc:  # noqa: BLE001 - its caller's, who reads the future
                        future.set_exception(exc)
                del asked, future, call          # kept, they would hold what it was asked with until the next one
        finally:
            self.left.set()

    def _called(self, call: Callable[[], Any]) -> Any:
        self._calling = True
        try:
            if self._cut:
                raise _Cut
            return call()
        finally:
            self._calling = False
            if self.after is not None:
                self.after()

    def cut(self) -> None:
        """The call work() is in, if any, ended by a KeyboardInterrupt, and none begun after: called on its thread, by a
        signal's handler."""
        self._cut = True
        if self._calling:
            self._calling = False
            raise _Cut


def beside(run: Callable[[], Any], here: Here) -> Any:
    """What `run()` returns, or raises, run on a thread beside this one, which runs what `here` is asked until it has
    ended."""
    def ran() -> Any:
        try:
            return run()
        finally:
            here.shutdown(cancel_futures=True)

    try:
        running = Daemons(1, "sequence_ai-serve").submit(ran)
    except RuntimeError as refused:                   # Thread.start's
        here.left.set()
        raise NoThread() from refused
    here.work()
    return running.result()


def serving(server: Any, sockets: list, here: Here, shutdown: Optional[Callable[[], Any]] = None) -> None:
    """`server`, uvicorn's, run beside this thread until it has stopped, while this one runs what `here` is asked. On a
    program's main thread a Ctrl-C or a SIGTERM stops it, and is then raised again here, as uvicorn does there: a Ctrl-C
    a KeyboardInterrupt, a SIGTERM the end of the process - `shutdown` run before that."""
    run = functools.partial(server.run, sockets=sockets)
    if threading.current_thread() is not threading.main_thread():
        atexit.register(here.finish)
        try:
            beside(run, here)
        finally:
            atexit.unregister(here.finish)
        return
    signals = _Signals(server, here, shutdown)
    with signals.heard():
        beside(run, here)
        signals.ended()


def following(run: Callable[[], Any], shutdown: Optional[Callable[[], Any]] = None) -> None:
    """`run()` on this thread: what another process's server asks of this one's policy, until that says it has stopped
    (engine.ranks). A signal that stops a server has gone to that one too, which may still answer what it has in hand:
    REQUESTS_S for that, and `run()` ends as a call that nobody waits for."""
    here = Here()
    ran = here.submit(run)
    here.shutdown()
    if threading.current_thread() is not threading.main_thread():
        here.work()
    else:
        signals = _Signals(types.SimpleNamespace(handle_exit=lambda sig, frame: None), here, shutdown,
                           call_s=REQUESTS_S)
        with signals.heard():
            here.work()
            signals.ended()
    with contextlib.suppress(concurrent.futures.CancelledError):           # ended by a signal
        ran.result()


class _Signals:
    """What a Ctrl-C or a SIGTERM does to `server`, which runs beside the main thread, the one Python gives them to. The
    main thread notes each (_on_main); what follows, a thread of its own decides, whatever that one is in (_watch):

    a Ctrl-C    the requests in hand are answered, however long that takes; then the call the policy is in, which nobody
                waits for, has `call_s`, then a KeyboardInterrupt; one that hears none is waited for
    a SIGTERM   the same, but one that hears none has CALL_S more. Then `shutdown`, the policy's: where there is one,
                the requests in hand have REQUESTS_S, and all of it ENDS_S
    a second    no request is waited for, and the call gets its KeyboardInterrupt at once: a second Ctrl-C leaves
                FORCED_S for that, and any other signal ends the process there and then"""

    def __init__(self, server: Any, here: Here, shutdown: Optional[Callable[[], Any]], call_s: float = CALL_S) -> None:
        self._server, self._here, self._shutdown, self._call_s = server, here, shutdown, call_s
        self._by: Optional[int] = None                # the signal that stopped it
        self._noted: Optional[int] = None             # the last the main thread got to: all that is left of a late one
        self._cuts = self._own = False                # the call was told to end (_cut), by a signal whose byte is due
        self._shutting, self._done = False, threading.Event()                 # what ended() runs, and has run
        self._were: dict = {}
        self._fd_was = -1

    @contextlib.contextmanager
    def heard(self) -> Iterator[None]:
        self._reads, self._writes = socket.socketpair()
        self._writes.setblocking(False)
        watch = threading.Thread(target=self._watch, name="sequence_ai-serve-signals", daemon=True)
        try:
            watch.start()
        except RuntimeError as refused:
            self._reads.close()
            self._writes.close()
            raise NoThread() from refused
        _LISTENING.append(self)
        try:
            self._fd_was = self._listen()
            for sig in _STOPS:
                self._were[sig] = signal.signal(sig, self._on_main)
            self._here.after = self._listen           # an event loop the policy ran there leaves no place for the byte
            yield
        finally:
            self._writes.send(b"\0")                  # no signal's number: the watch is over, and sends no more itself
            watch.join()
            _LISTENING.remove(self)
            self.put_back()
            self._reads.close()
            self._writes.close()
        by = self._by or self._noted
        if self._noted not in (None, signal.SIGINT):  # a SIGTERM that came as a Ctrl-C had just stopped the server
            by = self._noted
        if by is not None:
            signal.raise_signal(by)

    def _listen(self) -> int:
        return signal.set_wakeup_fd(self._writes.fileno(), warn_on_full_buffer=False)

    def put_back(self) -> None:
        """Each signal as it was before this server, but for one that something else has taken since."""
        self._here.after = None
        for sig, handler in self._were.items():                    # before the byte's place, which _on_main takes
            if signal.getsignal(sig) == self._on_main:
                signal.signal(sig, handler or signal.SIG_DFL)      # None: a handler set in C, which Python cannot set
        signal.set_wakeup_fd(self._fd_was)

    def ended(self) -> None:
        """On the main thread, the server stopped and no call left: the policy's @shutdown, by a SIGTERM - after a
        Ctrl-C serve() returns, and its caller runs it."""
        if self._by not in (None, signal.SIGINT):
            if self._shutdown is not None:
                self._shutting = True
                try:
                    self._shutdown()
                except Exception:  # noqa: BLE001 - said, and the signal ends the process all the same
                    log.exception("the policy's @shutdown raised")
            for stream in (sys.stdout, sys.stderr):   # what was printed: a signal ends the process with it unwritten
                with contextlib.suppress(Exception):
                    stream.flush()
        self._done.set()

    def _on_main(self, sig: int, frame: Any) -> None:
        """On the main thread, between two steps of the policy's code."""
        if self._listen() != self._writes.fileno():
            self._writes.send(bytes([sig]))           # an event loop the policy runs here had taken the byte's place
        self._noted = sig
        if self._cuts and sig == signal.SIGINT:
            self._here.cut()

    def _watch(self) -> None:
        with contextlib.suppress(_Over):
            self._by = by = self._told()
            self._server.handle_exit(by, None)
            first, whole = time.monotonic(), self._shutdown is not None and by != signal.SIGINT
            until = first + ENDS_S if whole else math.inf
            again = forced = said = False
            alone = None                              # since when nobody waits for the call the policy is in
            while not self._done.is_set():
                sig, now = self._told(0.05), time.monotonic()
                if sig is not None and (sig != by or now - first > (CTRL_C_S if by == signal.SIGINT else AGAIN_S)):
                    again, until = True, min(until, now + (FORCED_S if sig == by == signal.SIGINT else 0.0))
                    by = sig if by == signal.SIGINT else by
                if self._here.over:
                    alone = alone or now
                    left, deaf = self._here.left.is_set(), now - alone > self._call_s + CALL_S
                    if not left and not self._cuts and (again or forced or now - alone > self._call_s):
                        self._cut()
                    elif deaf and by != signal.SIGINT and not whole:
                        until = now
                    elif deaf and by == signal.SIGINT and not left and not said:
                        said = True
                        log.info("Waiting for the call the policy is in to end. (CTRL+C to force quit)")
                elif not forced and (again or whole and now - first > REQUESTS_S):
                    forced = True
                    self._server.handle_exit(signal.SIGINT, None)               # uvicorn's word to wait for none
                    if not again:
                        log.warning("%.0f s after it was told to stop, this server has a request still in hand: it "
                                    "goes unanswered, so that the policy's @shutdown can run", now - first)
                if now >= until:
                    _end(by, ("Told to stop again" if again else f"{now - first:.0f} s after it was told to stop")
                         + f", this server ends with {self._undone()}")

    def _undone(self) -> str:
        if self._here.left.is_set():
            return "the policy's @shutdown not finished" if self._shutting else "its event loop not closed"
        what, whose = (("the call the policy is in not ended", "its") if self._here.over else
                       ("a request still in hand", "the policy's"))
        return what if self._shutdown is None else f"{what}, and {whose} @shutdown not run"

    def _told(self, wait_s: Optional[float] = None) -> Optional[int]:
        """The next signal that stops a server, None where none comes in `wait_s`; _Over once the main one is done."""
        until = None if wait_s is None else time.monotonic() + wait_s
        while True:
            # what is left of it: each byte of a timer of the policy's own would else begin the wait anew
            self._reads.settimeout(None if until is None else max(0.0, until - time.monotonic()))
            try:
                sig = self._reads.recv(1)[0]
            except OSError:                           # TimeoutError, socket.timeout before Python 3.10
                return None
            if not sig:
                raise _Over
            if sig == signal.SIGINT and self._own:
                self._own = False
            elif sig in _STOPS:
                return sig

    def _cut(self) -> None:
        """The call the main thread is in ended by a KeyboardInterrupt, though it waits: by a signal to that thread."""
        self._cuts = self._own = True
        if hasattr(signal, "pthread_kill"):
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        else:
            signal.raise_signal(signal.SIGINT)


def _end(sig: int, why: str) -> None:
    """This process ended, from another thread than its main one, as `sig` ends it where that one is free: a Ctrl-C with
    0, as `sequence serve` returns, any other by its default action, which signal.signal() sets on that one alone."""
    log.warning(why)
    if sig == signal.SIGINT:
        os._exit(0)
    try:
        import ctypes

        ctypes.CDLL(None).signal(int(sig), None)
        os.kill(os.getpid(), sig)
        time.sleep(0.2)
    finally:                                      # no libc to ask, or a container's first process, which stays
        os._exit(128 + sig)


# The server whose signals this process hears, if any; and, by the thread that forks, the signals it had blocked.
_LISTENING: "list[_Signals]" = []
_FORKS = threading.local()


def _forking() -> None:
    """Before the policy forks: a signal sent to the new process before its own are put back waits until they are. Taken
    as this one's, its byte would go into the socket that both hold, and stop this one's server."""
    _FORKS.blocked = signal.pthread_sigmask(signal.SIG_BLOCK, _STOPS if _LISTENING else ())


def _forked() -> None:
    """In the new process: a signal it gets, its parent ending it, is its own."""
    for signals in _LISTENING:
        signals.put_back()
    _LISTENING.clear()
    _fork_over()


def _fork_over() -> None:
    signal.pthread_sigmask(signal.SIG_SETMASK, _FORKS.blocked)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_forking, after_in_parent=_fork_over, after_in_child=_forked)
