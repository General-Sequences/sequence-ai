"""
Structured logging — one line per event: `seq ev=<what> rid=<which> k=v ...`, greppable, flushed.
Deliberately stdout (not `logging`): in a container and in a bare worker, stdout IS the log.
{from general-sequences obs.py}
"""
from __future__ import annotations

import os
import sys
import threading
import time

from sequence_ai.base.obs.rid import clean, clean_text









TEXT_FIELDS = frozenset({"error", "warning", "line"})




_WRITING = threading.Lock()


def enabled() -> bool:
    """On by default — a fleet that can't be debugged is worse than a noisy one. SEQ_LOG=0 quiets it."""
    return os.environ.get("SEQ_LOG", "1") != "0"


def log(ev: str, rid: str | None = None, **fields: object) -> None:
    """Write one event as one line. `seq` first so a grep finds our lines among a vendor's; `ev` a
    dotted noun.verb that narrows by prefix; `rid` threads the call. Flushed so a line isn't lost when a
    worker is killed before its 30 s log-tail ships; whole, so two threads' lines never share one."""
    parts = [f"seq ev={clean(ev)}"]
    if rid:
        parts.append(f"rid={clean(rid)}")
    parts.extend(f"{k}={clean_text(v) if k in TEXT_FIELDS else clean(v)}" for k, v in fields.items() if v is not None)
    line = " ".join(parts) + "\n"
    with _WRITING:
        sys.stdout.write(line)
        sys.stdout.flush()


class Timer:
    """Measure a phase and log it as one line when it ends — including when it raises, so every
    start has an end and a gap in the log is real rather than a missing print.

        with Timer("act.upstream", rid, model=m) as t:
            ...
            t.add(status=200)
    """

    def __init__(self, ev: str, rid: str | None = None, **fields: object) -> None:
        self.ev, self.rid, self.fields = ev, rid, dict(fields)
        self.t0 = 0.0

    def add(self, **fields: object) -> None:
        self.fields.update(fields)

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        ms = (time.perf_counter() - self.t0) * 1000
        if exc_type is not None:
            self.fields["ok"] = 0
            self.fields["err"] = exc_type.__name__
        log(self.ev, self.rid, ms=round(ms, 1), **self.fields)
        return False
