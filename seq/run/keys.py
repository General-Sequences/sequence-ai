"""
The keyboard and the screen of the terminal `sequence run` is typed in.

In one sentence: the terminal hands over each key as it is pressed and shows none of them → fresh() drops what was typed
before a question and ask() waits for one of its answers → pressed() says at once whether any key came, which is what
stops an arm → settle() waits out a hand that hits the keyboard more than once.

WHY a line is no answer (ask): it was meant for a shell, by whoever takes this window for one, and an Enter ends it:
that Enter set off the arm.

WHY every key is only a key while an arm is up (no_signals): Ctrl-C would end the program there and then, and leave an
arm in the air with nobody told how to bring it down; Ctrl-S would freeze the screen, and Ctrl-Z the program itself.

WHY the screen is kept from locking, and watched for it (stay): a locked one takes every key for itself, and nobody
touches the keyboard of an arm that works by itself. A Mac locks after 2 to 10 minutes of that, Ubuntu after 5.

WHY this program asks to go first (ahead): on a Mac that exported a video beside it, whatever moved the arm waited 0.3 s
at a time, and stopped it. Once it had asked, 4 ms.
"""
from __future__ import annotations

import contextlib
import ctypes
import io
import os
import plistlib
import re
import select
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple

from seq.run.robot import Halt
from sequence_ai._core.printable import printable

ENTER = "\n"
CTRL_C = "\x03"
LINE = "a line"
_NO_LETTER = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z~]|O[A-Za-z])?")
_INTERACTIVE = 0x21
_AGAIN_S, _SLEPT_S = 0.05, 1.0
_WIDEST = 120
_PASTED = re.compile(r"(?: {4}){1,2}(?! )")
_BESIDE = re.compile(r" *(?:[^ :](?:[^:]{0,14}?[^ :])? {2,})?")


def ahead() -> None:
    """The threads of this program before all else that runs on a Mac: this one, and each that is begun from now on, as
    one that waits for its turn may hold what the arm's needs next. Elsewhere it takes a right that nobody has."""
    if sys.platform != "darwin":
        return
    asks = ctypes.CDLL(None).pthread_set_qos_class_self_np

    def first(*_: object) -> None:
        sys.setprofile(None)
        asks(_INTERACTIVE, 0)

    threading.setprofile(first)
    asks(_INTERACTIVE, 0)


class Keys:
    """The keyboard, from `with` to its end, whatever ends it: the terminal is then as it was."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            raise Halt("sequence run does not drive an arm from Windows yet: use a Linux computer or a Mac.")
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise Halt("A key stops the arm, and there is no keyboard here: run this in a terminal of its own.")
        self._fd = sys.stdin.fileno()
        self._was: List[Any] = []
        self._handlers: List[Tuple[int, Any]] = []
        self._stays: Optional[List[str]] = None
        self._locked, self._over = False, threading.Event()
        self._line = ""

    def __enter__(self) -> "Keys":
        import termios

        self._was = termios.tcgetattr(self._fd)
        self._set(signals=True)

        for name in (signal.SIGTERM, signal.SIGHUP):
            self._handlers.append((name, signal.signal(name, _end)))
        return self

    def __exit__(self, *exc: Any) -> None:
        import termios

        self._over.set()
        for name, handler in self._handlers:
            signal.signal(name, handler)
        with contextlib.suppress(termios.error, OSError):
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._was)

    def no_signals(self, on: bool = True) -> None:
        """While `on`, Ctrl-C, Ctrl-Z and Ctrl-S are keys like any other."""
        self._set(signals=not on)

    def stay(self) -> List[str]:
        """Before an arm is up: the screen kept from locking by itself for as long as this process lives, and looked at
        every second, as a person can lock it too. What to say first, where a key may still not reach the arm."""
        if self._stays is None:
            self._stays = self._stay()
        return self._stays

    def locked(self) -> bool:
        """Whether a key pressed now goes to a lock screen instead."""
        return self._locked

    def _stay(self) -> List[str]:
        if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
            return ["You are on another computer. If the connection to this one drops, no key reaches the arm: have "
                    "somebody stay at the arm's plug."]
        if sys.platform != "darwin" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return []
        known = _is_locked()
        if known is not None:
            self._locked = known
            threading.Thread(target=self._watch, daemon=True, name="seq-run-lock").start()
        if _keep_on() and known is not None:
            return []
        return ["This screen may lock by itself, and then no key reaches the arm. Turn that off in this computer's "
                "settings first, and stay within reach of the arm's plug."]

    def _watch(self) -> None:
        while not self._over.wait(1.0):
            known = _is_locked()
            if known is not None:
                self._locked = known

    def _set(self, *, signals: bool) -> None:
        import termios

        now = termios.tcgetattr(self._fd)
        now[0] = now[0] & ~termios.IXON | (termios.IXON if signals and self._was[0] & termios.IXON else 0)
        now[3] = now[3] & ~(termios.ICANON | termios.ECHO | termios.ISIG) | (termios.ISIG if signals else 0)
        now[6][termios.VMIN], now[6][termios.VTIME] = 1, 0
        termios.tcsetattr(self._fd, termios.TCSANOW, now)

    def came(self) -> str:
        """The keys pressed since it was last asked. Never waits. Ctrl-C for a terminal that is gone: nobody is left to
        press one."""
        came = ""
        while self._waits(0):
            keys = self._read()
            if not keys:
                return came + CTRL_C
            came += keys
        return came

    def pressed(self) -> bool:
        return bool(self.came())

    def settle(self, seconds: float = 1.0) -> None:
        """Until no key has come for `seconds`, none of them kept."""
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            if self._waits(left) and self._read():
                until = time.monotonic() + seconds

    def fresh(self) -> None:
        """Before a question: what was typed until now answers nothing."""
        self.pressed()
        self._line = ""

    def ask(self, wanted: str, seconds: Optional[float] = None) -> Optional[str]:
        """The first key of `wanted` pressed since it was last fresh(), a key that is none of them passed over; None
        after `seconds` with no key at all. LINE for a line, whatever is in it: one that was pasted, as no hand presses
        two keys at once, or typed, and this Enter ends it - however long after the rest of it."""
        since = time.monotonic()
        while True:
            left = None if seconds is None else since + seconds - time.monotonic()
            if left is not None and left <= 0:
                return None
            if not self._waits(left):
                continue
            line, came = self._line.strip(), self._read()
            if not came:
                raise SystemExit(129)
            since = time.monotonic()
            if line and came[0] == ENTER or len(set(came)) > 1 and _NO_LETTER.sub("", came):
                return LINE
            if came[0] in wanted:
                return came[0]

    def line(self, shows: Callable[[str], None] = lambda line: None) -> str:
        """A line typed or pasted, shown nowhere: a key. `shows` is told each change of one that is no secret."""
        self.pressed()
        line = ""
        while True:
            self._waits(None)
            came = self._read()
            if not came:
                raise SystemExit(129)
            for key in _NO_LETTER.sub("", came):
                if key == ENTER:
                    return line
                line = line[:-1] if key in "\x7f\b" else "" if key == "\x15" else line + key
            shows(line)

    def _waits(self, seconds: Optional[float]) -> bool:
        return bool(select.select([self._fd], [], [], seconds)[0])

    def _read(self) -> str:
        try:
            came = os.read(self._fd, 1024).decode("utf-8", "replace").replace("\r", ENTER)
        except OSError:
            return ""
        self._line = (self._line + came).rpartition(ENTER)[2]
        return came


def _keep_on() -> bool:
    """The screen on and the computer awake until this process is gone, however it goes. Whether that is so."""
    me = str(os.getpid())
    if sys.platform == "darwin":
        words = ["caffeinate", "-d", "-i", "-w", me]
    elif "GNOME" in os.environ.get("XDG_CURRENT_DESKTOP", ""):
        words = ["gnome-session-inhibit", "--inhibit", "idle", "--reason", "an arm is up",
                 "tail", "-f", "--pid", me, "/dev/null"]
    else:
        return False
    try:
        subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True).wait(0.5)
    except subprocess.TimeoutExpired:
        return True
    except OSError:
        pass
    return False


def _is_locked() -> Optional[bool]:
    """Whether the screen of who runs this is locked, or shows somebody else's session. None: this computer does not
    say."""
    try:
        if sys.platform == "darwin":
            users = plistlib.loads(_said("ioreg", "-a", "-n", "Root", "-d1"))["IOConsoleUsers"]
            mine = [user for user in users if user["kCGSSessionUserIDKey"] == os.getuid()]
            return None if not mine else not any(
                user["kCGSSessionOnConsoleKey"] and not user.get("CGSSessionScreenIsLocked") for user in mine)
        session = _said("loginctl", "show-user", str(os.getuid()), "--property=Display", "--value").decode().strip()
        hint = _said("loginctl", "show-session", session, "--property=LockedHint", "--value").decode().strip()
        return {"yes": True, "no": False}.get(hint)
    except Exception:
        return None


def _said(program: str, *words: str) -> bytes:
    return subprocess.run([shutil.which(program) or program, *words], stdin=subprocess.DEVNULL, capture_output=True,
                          check=True, timeout=5, close_fds=False).stdout


class Screen:
    """What is printed, and one line that changes in its place. A terminal that is gone is written to no more: what is
    left to do for the arm is done all the same."""

    def __init__(self) -> None:
        self._live = 0
        self._gone = False

    def say(self, *lines: str) -> None:
        """Each of `lines` in as many rows as this window needs (fold)."""
        width = max(40, min(_width() - 1, _WIDEST))
        self._write(self._clear() + "".join(f"{row}\n" for line in lines for row in fold(printable(line), width)))

    def live(self, line: str) -> None:
        """`line` in place of the changing line there was: one row, and what does not fit in it is not seen."""
        line = printable(line)[:max(20, _width() - 1)]
        self._write(self._clear() + line)
        self._live = len(line)

    def ring(self) -> None:
        """The terminal's bell, for who looks elsewhere."""
        self._write("\a")

    def _clear(self) -> str:
        was, self._live = self._live, 0
        return "\r\x1b[K" if was else ""

    def _write(self, text: str) -> None:
        if self._gone:
            return
        try:
            sys.stdout.write(text)
            sys.stdout.flush()
        except OSError:
            self._gone = True

    @contextlib.contextmanager
    def aside(self, log: Path) -> Iterator[None]:
        """What is printed to stderr meanwhile - the library's notices, LeRobot's, a camera driver's - in `log`, off the
        screen whose line it would break."""
        log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        sys.stderr.flush()
        kept, there = os.dup(2), os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(there, 2)
        said, sys.stderr = sys.stderr, _Log()
        try:
            yield
        finally:
            sys.stderr = said
            os.dup2(kept, 2)
            os.close(kept)
            os.close(there)


class _Log(io.TextIOBase):
    """sys.stderr while it is on a file. What a full disk does not take is lost, and never an error: what is said there is
    said of an arm in the air, and an error would end the program over it."""

    def write(self, text: str) -> int:
        with contextlib.suppress(OSError):
            os.write(2, text.encode("utf-8", "replace"))
        return len(text)

    def fileno(self) -> int:
        return 2


def drift() -> float:
    """How far this computer's clock is ahead of time.monotonic(), which stands still while it sleeps."""
    return time.time() - time.monotonic()


def counts_down(keys: Keys, screen: Screen, seconds: float, says: Callable[[int], str], rings: bool = False) -> Optional[str]:
    """`seconds` counted on the screen, which `says` what it is with so many left, and rung where it is to be: for who
    pressed a key to get from the keys to the arm, or out of its reach, before it moves. "" once they are over; the keys that
    ended it before; None where this computer slept meanwhile: who pressed that key is long elsewhere."""
    until, clocks, told = time.monotonic() + seconds, drift(), None
    while drift() - clocks <= _SLEPT_S:
        if (left := until - time.monotonic()) <= 0:
            return ""
        if int(left) != told:
            told = int(left)
            if rings:
                screen.ring()
            screen.live(says(told + 1))
        if came := keys.came():
            return came
        time.sleep(_AGAIN_S)
    return None


def fold(line: str, width: int) -> List[str]:
    """`line` in rows broken between two words, the next ones under its first. What is there to be pasted stays in one:
    a line four spaces in or eight, and what follows a colon and two spaces."""
    if len(line) <= width or _PASTED.match(line):
        return [line]
    words, colon, pasted = line.partition(":  ")
    beside = _BESIDE.match(line)
    rows = textwrap.wrap(words + colon + pasted.replace(" ", "\u00a0"), width, break_long_words=False,
                         break_on_hyphens=False, subsequent_indent=" " * (beside.end() if beside else 0))
    return [row.replace("\u00a0", " ") for row in rows]


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def long(seconds: float) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def about(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} seconds"
    return f"{round(seconds / 60)} minutes" if seconds < 7200 else f"{seconds / 3600:.1f}".removesuffix(".0") + " hours"


def _width() -> int:
    try:
        return os.get_terminal_size(sys.stdout.fileno()).columns or 80
    except OSError:
        return 80


def _end(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)
