"""
The keyboard and the screen of the terminal `sequence run` is typed in.

In one sentence: the terminal hands over each key as it is pressed and shows none of them → ask() drops what was typed
before its question and waits for one of its answers → pressed() says at once whether any key came, which is what stops
an arm → settle() waits out a hand that hits the keyboard more than once.

WHY every key is only a key while an arm is up (no_signals): Ctrl-C would end the program there and then, and leave an
arm in the air with nobody told how to bring it down; Ctrl-S would freeze the screen, and Ctrl-Z the program itself.

WHY the screen is kept from locking, and watched for it (stay): a locked one takes every key for itself, and nobody
touches the keyboard of an arm that works by itself. A Mac locks after 2 to 10 minutes of that, Ubuntu after 5.
"""
from __future__ import annotations

import contextlib
import os
import plistlib
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

from seq.run.robot import Halt

ENTER = "\n"
CTRL_C = "\x03"
_NO_LETTER = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z~]|O[A-Za-z])?")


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
            return ["You are on another computer. If the connection to this one drops, no key reaches the arm: have",
                    "somebody stay at the arm's plug."]
        if sys.platform != "darwin" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return []
        known = _is_locked()
        if known is not None:
            self._locked = known
            threading.Thread(target=self._watch, daemon=True, name="seq-run-lock").start()
        if _keep_on() and known is not None:
            return []
        return ["This screen may lock by itself, and then no key reaches the arm. Turn that off in this computer's",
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

    def ask(self, wanted: str, seconds: Optional[float] = None) -> Optional[str]:
        """The first key of `wanted` pressed from now on, a key that is none of them passed over; None after `seconds`
        with no key at all."""
        self.pressed()
        since = time.monotonic()
        while True:
            left = None if seconds is None else since + seconds - time.monotonic()
            if left is not None and left <= 0:
                return None
            if not self._waits(left):
                continue
            came = self._read()
            if not came:
                raise SystemExit(129)
            since = time.monotonic()
            if came.startswith("\x1b"):
                continue
            for key in came.replace("\r", ENTER):
                if key in wanted:
                    return key

    def line(self) -> str:
        """A line typed or pasted, shown nowhere: a key."""
        self.pressed()
        line = ""
        while True:
            self._waits(None)
            came = self._read()
            if not came:
                raise SystemExit(129)
            for key in _NO_LETTER.sub("", came).replace("\r", ENTER):
                if key == ENTER:
                    return line
                line = line[:-1] if key in "\x7f\b" else "" if key == "\x15" else line + key

    def _waits(self, seconds: Optional[float]) -> bool:
        return bool(select.select([self._fd], [], [], seconds)[0])

    def _read(self) -> str:
        try:
            return os.read(self._fd, 1024).decode("utf-8", "replace")
        except OSError:
            return ""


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
        self._write(self._clear() + "".join(f"{line}\n" for line in lines))

    def live(self, line: str) -> None:
        """`line` in place of the changing line there was."""
        line = line[:max(20, _width() - 1)]
        self._write(self._clear() + line)
        self._live = len(line)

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
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(kept, 2)
            os.close(kept)
            os.close(there)


def _width() -> int:
    try:
        return os.get_terminal_size(sys.stdout.fileno()).columns or 80
    except OSError:
        return 80


def _end(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)
