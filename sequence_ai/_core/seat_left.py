

"""
The seat a robot's program held as it died, given back by the next one on its machine.

In one sentence: a session that may hold a seat keeps a small file, locked for as long as its process lives (Kept) →
the system lets that lock go however the process ends → the next program to ask for a seat on the machine finds a file
nothing locks, gives that session's seat back (POST /v1/act/release), and only then asks for its own (give_back).
WHY: a program killed, crashed, or ended past its exit hooks gives nothing back, and its seat runs out seat_ttl_s (60 s)
after its last word. Started again sooner, its robot was one more to the platform: in line behind itself, or on another
worker, started and billed for it.
WHY a lock: it is the system's own word that a process is gone. A process's number may be another's by then, and a
connection that closed may be a network that dropped. It is that word on one machine alone, so a file says which, by
the start of its system: another's is left as it is, though nothing seems to lock it. And of one file alone, so it says
its own number too: a copy - of a container saved as an image while its robot moves, say - is locked by nobody.
Whose seat goes back is not in doubt either: the platform takes a session's release from the account whose policy it is
on alone, and the session's name - 128 random bits, one connection's - was written by the program that held it.
Whatever cannot be told - a file that does not read, a lock that cannot be asked for, a folder that is not to be had -
is taken for a program at work: nothing is given back, nothing is said, and the robot connects.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

try:
    import fcntl
except ImportError:
    fcntl = None

from ..errors import NotFound

if TYPE_CHECKING:
    from .transport import Transport


WITHIN_S = 3.0


_OLD_S = 7 * 86400.0


_RUN_OUT_S = 120.0


def _folder() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "sequence-ai" / "seats"


def _boot() -> Optional[str]:
    """This machine's system since it started last, by the name its kernel gives that; None where it gives none."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        pass
    try:
        import ctypes

        name, size = ctypes.create_string_buffer(64), ctypes.c_size_t(64)

        if ctypes.CDLL(None).sysctlbyname(b"kern.bootsessionuuid", name, ctypes.byref(size), None, 0) == 0:
            return name.value.decode() or None
    except Exception:
        pass
    return None



_HELD: set[int] = set()


def _forked() -> None:
    for fd in list(_HELD):
        os.close(fd)
    _HELD.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forked)


class Kept:
    """One session's file, there and locked from here on: until it holds no seat (gone), or for the next program to find
    unlocked once this one let it go, or died."""

    __slots__ = ("_fd", "_path")

    def __init__(self, at: str, model: str, session: str, boot: str) -> None:
        folder = _folder()
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._path, made = folder / f"{session}.json", folder / f"{session}.new"
        self._fd = os.open(made, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(self._fd, json.dumps({"at": at, "model": model, "session": session, "boot": boot,
                                           "file": os.fstat(self._fd).st_ino}).encode())
            os.rename(made, self._path)
        except BaseException:
            os.close(self._fd)
            made.unlink(missing_ok=True)
            raise
        _HELD.add(self._fd)

    def let_go(self) -> None:
        """Left to the next program: its seat was not given back, and this one asks no more."""
        try:
            _HELD.remove(self._fd)
        except KeyError:
            return
        os.close(self._fd)

    def gone(self) -> None:
        """Its session holds no seat any more."""
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass
        self.let_go()


def keep(at: str, model: str, session: str) -> Optional[Kept]:
    """The file of a session that is about to ask the platform at `at` for a seat of `model`. None where none can be
    kept - no lock to take, no folder of the user's to write in: that seat, left, runs out."""
    boot = _boot() if fcntl is not None else None
    if boot is None:
        return None
    try:
        return Kept(at, model, session, boot)
    except Exception:
        return None


def give_back(gateway: Transport) -> None:
    """Every seat a program of this machine died holding given back through `gateway`, WITHIN_S at most for all of them;
    never raises. A seat of another platform's address is left to a program that connects there, and one not answered
    just now to the next connect."""
    if fcntl is None:
        return
    until = time.monotonic() + WITHIN_S
    try:
        folder = _folder()
        names = [name for name in os.listdir(folder) if name.endswith(".json")]
    except Exception:
        return
    boot = _boot() if names else None
    for name in names:
        if time.monotonic() >= until:
            return
        try:
            fd = os.open(folder / name, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            left, itself = json.loads(os.read(fd, 65536)), os.fstat(fd)
            ours = left["boot"] == boot and left["file"] == itself.st_ino and left["at"] == gateway.base_url
            if time.time() - itself.st_mtime > _OLD_S or ours and _released(gateway, left, until, fd):
                os.unlink(folder / name)
        except Exception:
            continue
        finally:
            os.close(fd)


def _released(gateway: Transport, left: dict[str, Any], until: float, fd: int) -> bool:
    """Whether the platform took the seat of a dead program's session back. Not where it knows no such policy, or none
    that holds this session's: it says so of another account's too, whether this one has none by that name or one of
    its own. That account's own next program gives the seat back, while it may be held still - its file, open at `fd`,
    is as good as old _RUN_OUT_S on.
    WHY no longer: each connect of this machine waits for this ask before its own."""
    try:
        took = gateway.post("/v1/act/release", {"model": left["model"], "session": left["session"]},
                            timeout_s=max(0.1, until - time.monotonic())).get("released", True)
    except NotFound:
        took = False
    except Exception:
        return False
    if not took:
        out = min(os.fstat(fd).st_mtime, time.time() - _OLD_S + _RUN_OUT_S)
        os.utime(fd, (out, out))
    return bool(took)
