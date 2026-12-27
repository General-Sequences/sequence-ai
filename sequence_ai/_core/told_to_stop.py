

"""
A robot's program told to stop by SIGTERM or SIGHUP where ROS is in it: ROS is told, and the program has 3 s to end by
itself. With no ROS in it, or one that is over, it ends at once (seat._on_end_signal, whose handler asks here first).

In one sentence: the signal's handler writes a byte and returns → a thread made as ROS is first seen (_Watch) has ROS 2
end, on a thread of its own, and lets out what waits for its policy to start → the program's loop sees it, what stops
its arm runs, its exit gives its seat back → one still here ENDS_S after the signal has its seat given back and is ended
as the signal would have (seat.end_now).
WHY no more than a byte in the handler: it runs between two lines of whatever the main thread is at, and a lock held
there is never let go of to one that asks for it in the handler. The thread hears of the signal also where the main one
runs no Python - in rclpy.spin(), with no message to wake it: by the byte Python itself writes (signal.set_wakeup_fd).

rospy runs its on_shutdown() hooks in the signal's handler itself, on the main thread, and one that acts asks for the
same locks: so its handler, SIGINT's too, waits for a call of ours that is under way there to be over (_after_ours).
Where rospy.init_node() came before the policy, nothing of ours took the signal, and the program is not ended for it:
one that brings its arm home with act() looks the same from here as a loop that never looks. It is said to go on, once.
"""
from __future__ import annotations

import os
import signal
import socket
import sys
import threading
import time
from functools import wraps
from typing import Any, Callable, Optional, TypeVar



ENDS_S = 3.0


_LOOKS_S, _JUST_S = 0.25, 1.0


_HELD_S = 0.5

_TOLD, _HELD = 128, 192



told: Optional[float] = None
_ending = over = False

_watch: "Optional[_Watch]" = None
_making = threading.Lock()
_calls = _turns = 0
_THEIRS: dict[int, Any] = {}
_waiting: list[int] = []
_goes_on: Optional[float] = None
_LET_OUT: list[Callable[[], None]] = []

_Call = TypeVar("_Call", bound=Callable[..., Any])


def on_told(hook: Callable[[], None]) -> None:
    """Have `hook()` called, on a thread of ours, as a signal tells this program to end."""
    _LET_OUT.append(hook)


def _begin(call: Callable[..., None], *args: Any) -> None:
    threading.Thread(target=call, args=args, daemon=True, name="seq-told").start()


def _sees_to(call: Callable[[int], None], signum: int) -> None:
    """On a thread of its own; where no more are to be had, on the watch's, without which nothing ends the program."""
    try:
        _begin(call, signum)
    except RuntimeError:
        call(signum)


def _main() -> bool:
    return threading.get_ident() == threading.main_thread().ident


def _up() -> bool:
    """Whether ROS is up in this program: ROS 2's default context, or ROS 1's node. Read past the locks of rclpy's that
    rclpy.ok() takes: rclpy.try_shutdown() holds them while it waits for the program's own threads."""
    ros_2, ros_1 = sys.modules.get("rclpy.utilities"), sys.modules.get("rospy.core")
    try:
        context = None if ros_2 is None else ros_2.g_default_context
        if context is not None and context.handle is not None and context.handle.ok():
            return True
        return ros_1 is not None and bool(ros_1.is_initialized() and not ros_1.is_shutdown())
    except Exception:
        return False


def _shut_down(signum: int) -> None:
    """Each ROS here told to end, on a thread of its own and waited for by nobody: ROS 2's shutdown takes rclpy's locks
    and waits for the program's threads."""
    def ros_2() -> None:
        rclpy = sys.modules["rclpy"]
        if hasattr(rclpy, "try_shutdown"):
            rclpy.try_shutdown()
        elif rclpy.ok():
            rclpy.shutdown()

    def ros_1() -> None:
        sys.modules["rospy"].signal_shutdown(f"signal-{signum}")

    for name, shut in (("rclpy", ros_2), ("rospy", ros_1)):
        if name in sys.modules:
            _begin(shut)


class _Watch:
    """The thread that hears of the signals, for as long as the process lives."""

    def __init__(self) -> None:
        self._hears, self._tells = socket.socketpair()
        self._hears.settimeout(_LOOKS_S)
        self._tells.setblocking(False)
        self.up_at: Optional[float] = None
        self.came_at: dict[int, float] = {}
        self.sees()
        self.wakes = False
        _begin(self._hear)

    def sees(self) -> None:
        if _up():
            self.up_at = time.monotonic()

    def wake(self, on: bool = True) -> None:
        """Have Python write each signal it takes here as it comes, before any handler of it runs. The main thread's
        alone to ask, and there is one place for it: where asyncio's loop has it, that keeps it."""
        self.wakes, ours = True, self._tells.fileno()
        try:
            was = signal.set_wakeup_fd(ours if on else -1, warn_on_full_buffer=False)
            if was not in (-1, ours):
                signal.set_wakeup_fd(was)
        except ValueError:
            pass

    def tell(self, what: int) -> bool:
        """Safe in a signal's handler: no lock, and nothing waited for."""
        try:
            return bool(self._tells.send(bytes((what,))))
        except OSError:
            return False

    def ends(self, signum: int) -> bool:
        """Whether ROS was up as `signum` came, or till just before: a signal came to a program that hears of it. rospy
        hands it on once it has shut down, which takes seconds where its master does not answer."""
        return _up() or self.up_at is not None and self.came_at.get(signum, time.monotonic()) - self.up_at < _JUST_S

    def _hear(self) -> None:
        from . import seat

        counts = False
        while True:
            try:
                came = self._hears.recv(64)
            except socket.timeout:
                self.sees()
                continue
            for what in came:
                signum = what - (_HELD if what > _HELD else _TOLD if what > _TOLD else 0)
                self.came_at.setdefault(signum, time.monotonic())
                if what > _HELD:
                    _let_out()
                    _sees_to(self._let_go, signum)
                elif what > _TOLD:
                    if not counts:
                        counts = True
                        _sees_to(self._end, signum)
                elif seat.is_ours(what) and not seat.heard_otherwise(what):
                    takes(what)

    def _end(self, signum: int) -> None:
        from . import seat

        began = time.monotonic()
        try:
            _let_out()
            _shut_down(signum)
            time.sleep(max(0.0, began + ENDS_S - time.monotonic()))
        finally:
            seat.end_now(signum)

    def _let_go(self, signum: int) -> None:
        """rospy's handler of `signum` waits still, _HELD_S later: run now, on the main thread as ever."""
        time.sleep(_HELD_S)
        if signum in _waiting:
            signal.pthread_kill(threading.main_thread().ident or 0, signum)


def _let_out() -> None:
    for hook in _LET_OUT:
        try:
            hook()
        except Exception:
            continue


def _made() -> "Optional[_Watch]":
    """The watch, made now where there is none yet."""
    global _watch
    if _watch is None and _making.acquire(blocking=False):
        try:
            _watch = _watch or _Watch()
        finally:
            _making.release()
    return _watch


def takes(signum: int) -> bool:
    """Whether the program that `signum` came to is given its time: its handler has no more to do then. Asked in that
    handler, and by the watch that Python wrote the signal to, whichever is first."""
    global _ending, told
    if _watch is None and _up():
        _made()
    if not _ending:
        if _watch is None or not _watch.ends(signum):
            return False
        told = told or time.monotonic()
        if not _watch.tell(_TOLD + signum):
            return False
        _ending = True
    return True



def is_rospys(module: Any) -> bool:
    return str(module).partition(".")[0] == "rospy"


def rospy_has(signum: int) -> bool:
    handler = signal.getsignal(signum)
    return handler is _after_ours or is_rospys(getattr(handler, "__module__", ""))


def look() -> None:
    """What a call of ours sees to as it begins: a watch, where ROS came into the program since, that knows it is up;
    and, on the main thread, that rospy's handlers wait for it."""
    if _watch is None and not ("rclpy" in sys.modules or "rospy" in sys.modules):
        return
    watch = _watch or _made()
    if watch is not None:
        watch.sees()
        if not watch.wakes and _main():
            watch.wake()
    if "rospy" in sys.modules and _main() and hasattr(signal, "pthread_kill"):
        for signum in (signal.SIGTERM, signal.SIGINT):
            handler = signal.getsignal(signum)
            if handler is not _after_ours and rospy_has(signum):
                _THEIRS[signum] = handler
                signal.signal(signum, _after_ours)


def _after_ours(signum: int, frame: Any) -> None:
    """rospy's handler of `signum` as it is, once no call of ours is under way on the main thread: at its end, or where
    it waits for an answer with nothing held (let_through), or _HELD_S later."""
    global told
    told = told or time.monotonic()
    if _watch is not None:
        _watch.tell(_HELD + signum)
    if _turns or _calls and signum not in _waiting:
        if signum not in _waiting:
            _waiting.append(signum)
        return
    if signum in _waiting:
        _waiting.remove(signum)
    _pass_on(signum, frame)


def _pass_on(signum: int, frame: Any) -> None:
    global _goes_on
    _THEIRS[signum](signum, frame)
    if signum == signal.SIGTERM and not _ending:
        _goes_on = time.monotonic()


def let_through() -> None:
    """On the main thread, in a call of ours that holds nothing now: the signals that waited for that."""
    if _waiting and not _turns and _main():
        while _waiting:
            _pass_on(_waiting.pop(0), None)


def goes_on_words() -> Optional[str]:
    """At an act ENDS_S and more after rospy told a program to end that nothing here ends: what it is told, once."""
    global _goes_on
    since = _goes_on
    if since is None or time.monotonic() - since < ENDS_S:
        return None
    _goes_on = None
    return (f"this program was told to stop (SIGTERM) {time.monotonic() - since:.0f} s ago and still asks for acts: "
            "where its loop does not look at rospy.is_shutdown(), the robot moves on until the program is killed. End "
            "the loop there")


def ours(call: _Call) -> _Call:
    """A method of a Policy's that the robot's program calls: rospy's handlers wait for it, a wait in it for the policy
    to start may be let out (Policy._inside), and once the program is being ended it does not come back."""
    @wraps(call)
    def held(self: Any, *args: Any, **options: Any) -> Any:
        global _calls
        stay()
        look()
        main, inside, began = _main(), getattr(self, "_inside", []), time.monotonic()
        inside.append(began)
        if main:
            _calls += 1
        try:
            return call(self, *args, **options)
        finally:
            if main:
                _calls -= 1
            inside.remove(began)
            stay()
            if _waiting and not _calls:
                let_through()
    return held


def stay() -> None:
    """Not come back, once the program is being ended."""
    while over:
        time.sleep(1.0)


class Turn:
    """threading.Lock(), its thread known to be at it where that is the main one: no handler of rospy's runs there."""

    __slots__ = ("_lock",)

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True) -> bool:
        global _turns
        main = _main()
        if main:
            _turns += 1
        got = self._lock.acquire(blocking)
        if main and not got:
            _turns -= 1
        return got

    def release(self) -> None:
        global _turns
        self._lock.release()
        if _main():
            _turns -= 1

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *raised: Any) -> None:
        self.release()



_held_back: dict[int, Any] = {}


def _forks() -> None:
    """Until a process made of this one has let go of what is this one's, a signal that ends it is held back: Python
    drops one that comes sooner, and would write of it to the watch here, which ends this program."""
    from . import seat

    held = seat.guarded()
    if held:
        _held_back[threading.get_ident()] = signal.pthread_sigmask(signal.SIG_BLOCK, held)


def _has_forked() -> None:
    before = _held_back.pop(threading.get_ident(), None)
    if before is not None:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def _forked() -> None:
    """In the one made, which has no thread of ours and no seat."""
    global _watch, _calls, _turns, _goes_on, told, _ending, over
    from . import seat

    if _watch is not None:
        _watch.wake(False)
    seat.unguard()
    _watch, _calls, _turns, _goes_on = None, 0, 0, None
    told, _ending, over = None, False, False
    _waiting.clear()
    _has_forked()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_forks, after_in_parent=_has_forked, after_in_child=_forked)
