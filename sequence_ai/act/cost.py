"""
What a connection's model calls have cost its account so far, as the platform says it (GET /v1/act/model-calls): what
stats() says of money - the connection's, the episode under way's, and the last ended one's.

WHY behind its caller while the arm may be moving: stats() is called in control loops, and an arm stands still for as
long as its loop waits. Where it stands still already, a program that reads what an episode cost as it ended is told the
number of then.
"""
from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Callable

from .._core.daemons import Daemons
from .._core.transport import DEFAULT_TIMEOUT_S


FRESH_S = 2.0


_BEGINS_S = 2.0

_STILL_S = 1.0

_KEPT = 256

NAMES = ("cost_usd", "episode_cost_usd", "last_episode_cost_usd")


class Motion:
    """Whether a robot's arm may be moving, as far as the SDK sees. From an episode's first act until it ends, as the
    robot's own loop writes the rows of an answer. And for _STILL_S after a step through move() or checked(), whoever
    drives, in an episode or out of one: a person before the first act, a loop that brings the arm home. Not for the
    steps before an episode's end: a loop done with one asks right after it what it cost. One for all the handles of one
    connect(), which drive one robot."""

    def __init__(self) -> None:
        self.acting: dict[str, None] = {}
        self._stepped_at = float("-inf")

    def stepped(self) -> None:
        self._stepped_at = time.monotonic()

    def rests(self) -> None:
        self._stepped_at = float("-inf")

    def __bool__(self) -> bool:
        return bool(self.acting) or time.monotonic() - self._stepped_at < _STILL_S


class Unwaited(dict):
    """What stats() says while the arm may be moving and a cost is not known yet. Read by its name, stats()["cost_usd"],
    that cost is waited for: the loop that moves the arm would end in a KeyError. .get(), `in` and a copy wait for
    nothing."""

    def __init__(self, said: dict, now: Callable[[], dict]) -> None:
        super().__init__(said)
        self._now = weakref.WeakMethod(now)

    def __missing__(self, name: Any) -> Any:
        now = self._now() if name in NAMES else None
        if now is not None:
            self.update(now())
            if name in self:
                return self[name]
        raise KeyError(name)

    def __reduce__(self) -> tuple:
        return dict, (dict(self),)


class ModelCallsCost:
    """One read at a time, let go of where the platform does not say the number."""

    def __init__(self, transport: Any) -> None:
        self._t = transport
        self.motion = Motion()

        self._behind = Daemons(1, "seq-cost")
        self._lock = threading.Lock()
        self._read_over = threading.Condition(self._lock)
        self._acting: dict[str, None] = {}
        self._since = float("-inf")
        self._usd: float | None = None


        self._of_now = False


        self._began: float | None = 0.0
        self._last_began: float | None = None
        self._last: float | None = None
        self._ended = False
        self._reading = self._missed = False
        self._read_at = float("-inf")

    def acts(self, episode: str) -> None:
        """An act goes under `episode`: till it ends, stats() waits for nothing."""
        with self._lock:
            if not self._acting:
                self._since, self._of_now = time.monotonic(), False
            self._acting[episode] = self.motion.acting[episode] = None
            if len(self._acting) > _KEPT:
                self._over(next(iter(self._acting)))

    def ended(self, episode: str) -> None:
        """Has the number read as `episode` ends, where its share ends and the next one's begins."""
        with self._lock:
            self._over(episode)
            self.motion.rests()
            self._last_began, self._began, self._last = self._began, None, None
            self._ended = True
            if not self._acting:
                self._since, self._of_now = time.monotonic(), False
        self._ask(now=True)

    def _over(self, episode: str) -> None:
        self._acting.pop(episode, None)
        self.motion.acting.pop(episode, None)

    def close(self) -> None:
        """No more is asked, and no read under way waited for."""
        self._leaves()
        self._behind.shutdown()

    def _leaves(self) -> None:
        """Closed, or dropped: the robot's other handles go on without it."""
        for episode in list(self._acting):
            self.motion.acting.pop(episode, None)

    __del__ = _leaves

    def stats(self, said: dict | None = None, *, closed: bool = False) -> dict[str, Any]:
        """`said`, what stats() says besides, with the cost. While the arm may be moving, the last number the platform
        said, had read again behind it where that is old: none before the first, never $0 for one not known (Unwaited).
        Else the number of now, waited for as long as a request may take: none where it did not come. Once closed, the
        last one: the connection it is asked over is gone. None always on a server of the robot's own."""
        said = {} if said is None else said
        waits = not closed and not self.motion
        if not closed:
            self._ask(here=waits)
        with self._lock:
            if waits and (not self._read_over.wait_for(lambda: not self._reading, DEFAULT_TIMEOUT_S) or self._missed):
                return said
            said.update(self._known())
            all_there = waits or closed or self._of_now
        return said if all_there or self._asks() is None else Unwaited(said, self.now)

    def now(self) -> dict[str, float]:
        """The numbers of now, waited for as long as a request may take whatever the arm does: {} where they did not
        come, asked for again as seldom as stats() asks."""
        until = time.monotonic() + DEFAULT_TIMEOUT_S
        while not self._of_now and time.monotonic() < until:
            self._ask(now=not self._missed, here=True)
            with self._lock:
                left = until - time.monotonic()
                if not self._read_over.wait_for(lambda: not self._reading, left) or self._missed:
                    return {}
        with self._lock:
            return self._known()

    def _known(self) -> dict[str, float]:
        usd, began, last, of_now = self._usd, self._began, self._last, self._of_now
        if usd is None or not (usd or of_now):
            return {}
        return {"cost_usd": usd,
                **({"episode_cost_usd": round(max(0.0, usd - began), 6)} if of_now and began is not None else {}),
                **({"last_episode_cost_usd": round(max(0.0, last), 6)} if last is not None else {})}

    def _asks(self) -> tuple[Callable[[str], Any], str] | None:
        """What the platform is asked by; None on a server of the robot's own."""
        gateway, session = getattr(self._t, "_gateway", None), getattr(self._t, "session", None)
        get = getattr(gateway, "get", None)
        if getattr(gateway, "own", False) is True or not isinstance(session, str) or not session or not callable(get):
            return None
        return get, session

    def _ask(self, *, now: bool = False, here: bool = False) -> None:
        """Has the number read behind the caller, where it is old or `now` - `here`, on its own thread, where there is
        no other and it waits for it."""
        by = self._asks()
        if by is None:
            return
        with self._lock:
            if self._reading or not (now or time.monotonic() - self._read_at >= FRESH_S):
                return
            self._reading = True
        try:
            self._behind.submit(self._reads, *by)
        except RuntimeError:
            if here:
                self._reads(*by)
            else:
                self._let_go()
        except BaseException:
            self._let_go()
            raise

    def _let_go(self) -> None:
        with self._lock:
            self._reading, self._missed, self._read_at = False, True, float("-inf")
            self._read_over.notify_all()

    def _reads(self, get: Callable[[str], Any], session: str) -> None:
        try:
            while not self._read(get, session):
                pass
        except BaseException:
            self._let_go()
            raise

    def _read(self, get: Callable[[str], Any], session: str) -> bool:
        """One read. False: an episode ended meanwhile, and its end is to be read too."""
        with self._lock:
            sent = self._read_at = time.monotonic()
            self._ended = False
        try:
            got = get(f"/v1/act/model-calls?session={session}")
        except Exception:
            got = None
        usd = got.get("usd") if isinstance(got, dict) else None
        with self._lock:
            self._missed = not isinstance(usd, (int, float)) or isinstance(usd, bool)
            if not self._missed:
                self._usd = float(usd)
                begins = self._began is None and not self._ended and (
                    not self._acting or time.monotonic() - self._since < _BEGINS_S)
                if begins:
                    self._began = self._usd
                    self._last = None if self._last_began is None else self._usd - self._last_began
                self._of_now = sent >= self._since and not (begins and self._acting)
            if self._ended:
                return False
            self._reading = False
            self._read_over.notify_all()
            return True
