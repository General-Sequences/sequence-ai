

"""
An executor whose threads hold up no program that ends: what an act's request waits on (act/waits.py, lines_stream.py),
what a download runs on (seq/hub.py, seq/weights_get.py), and serve()'s server, beside its policy (engine/here.py), and
its counts of seats (engine/serve.py).

WHY not concurrent.futures' own: Python waits, as it ends, for every thread of every ThreadPoolExecutor, and from 3.13
on a second Ctrl+C does not end that wait. A robot's program on a network that was gone stood there, stopped, for as
long as one act's answer may take.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future, wait
from typing import Any, Callable, Iterable


_HEARD_S = 0.5


class Daemons:
    """`submit()` as ThreadPoolExecutor's, on `most` daemon threads at most, one made where none is free. They end once
    it is shut down, or collected."""

    def __init__(self, most: int, name: str) -> None:
        self._most, self._name = most, name
        self._asked: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._free = threading.Semaphore(0)
        self._lock = threading.Lock()
        self._threads: "list[threading.Thread]" = []
        self._over = False

    def submit(self, call: Callable[..., Any], *args: Any) -> "Future[Any]":
        future: "Future[Any]" = Future()
        with self._lock:
            if self._over:
                raise RuntimeError("cannot schedule new futures after shutdown")
            if not self._free.acquire(blocking=False) and len(self._threads) < self._most:
                thread = threading.Thread(target=_run, args=(self._asked, self._free), daemon=True,
                                          name=f"{self._name}_{len(self._threads)}")
                thread.start()
                self._threads.append(thread)
            self._asked.put((future, call, args))
        return future

    def shutdown(self, wait_s: float = 0.0) -> None:
        """No more taken, and each thread ends with what it runs now and what was asked already: waited for `wait_s` at
        most, but for the one that calls this."""
        with self._lock:
            self._over, until = True, time.monotonic() + wait_s
            for _ in self._threads:
                self._asked.put(None)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(max(0.0, until - time.monotonic()))

    def __del__(self) -> None:
        for _ in self._threads:
            self._asked.put(None)


def finished(futures: "Iterable[Future[Any]]", meanwhile: Callable[[], Any] = lambda: None) -> None:
    """Returns once each of `futures` is done, or raises the KeyboardInterrupt of a Ctrl-C meanwhile. `meanwhile` is
    called every _HEARD_S until then."""
    while wait(futures, timeout=_HEARD_S).not_done:
        meanwhile()


def _run(asked: "queue.SimpleQueue[Any]", free: threading.Semaphore) -> None:
    """A thread of a Daemons, which it holds nothing of: one dropped is collected, and its threads end."""
    while True:
        got = asked.get()
        if got is None:
            return
        future, call, args = got
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(call(*args))
            except BaseException as exc:
                future.set_exception(exc)
        del got, future, call, args
        free.release()
