"""
The platform's notices to a robot in words, its times on this machine's clock: why a robot moves to another worker and
by when (a renewal's `rotate`), said by DirectConnection as it waits, and whether a move asked for now takes it; and
that its arm has a newer version (a connect's `newer_arm`).
"""
from __future__ import annotations

import sys
import threading
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from .printable import shell_word



_SAY_BY_WITHIN_S = 2 * 3600.0


_DATED_FROM_S = 24 * 3600.0


def _now() -> datetime:
    """This machine's clock, in UTC: the one every time said here is measured from."""
    return datetime.now(timezone.utc)


def _moving_words(notice: dict, *, moved: bool = False) -> str:
    """Why a robot moves to another worker, as the platform said it at a renewal (`rotate`: its reason, and by when it
    is moved whatever it is doing): its worker has served its hours - replaced by one started beside it, at a
    deployment's cap too -, a newer version serves, or its worker cannot answer it in time beside the robots nearer it -
    and stays, for them -, as it does where one nearer the robot has a seat, or the robot itself moved, or another
    robot of its deployment may not go where it is reached, or the platform hears nothing from its machine. The latest it
    is moved by only when that is near."""
    reason = str(notice.get("reason"))

    why = {"rotate": "its worker has served its hours and is being replaced",
           "version": "the deployment now serves another version",
           "over": "its worker cannot answer it in time beside the robots nearer it",

           "more robots than seats": "its worker now seats fewer robots than it holds",
           "nearer": "a worker nearer the robot has a seat for it",
           "moved": "the robot is far from its worker now",
           "port": "its worker cannot be reached on port 443, which another robot of its deployment may need",
           "lost": "its worker's machine no longer answers the platform",

           "credit": "its account has nothing left to spend",
           "budget": "its policy's monthly budget is reached"}.get(reason, "its worker is leaving")
    if moved:
        return why.replace("is being replaced", "was replaced") + ", and the robot had not reached an episode boundary"
    by = notice.get("by")
    latest = f", by {_clock_face(by)} at the latest" if by and _soon(by) else ""
    if reason in ("credit", "budget"):
        return f"{why}; the robot stops at the end of its episode{latest}"
    to = "to it" if reason in ("version", "nearer") else "to a new worker"
    return f"{why}; the robot moves {to} at an episode boundary{latest}"


def _soon(stamp: Any) -> bool:
    """Whether an instant the platform said is within _SAY_BY_WITHIN_S from now (False when it does not read as one)."""
    try:
        at = datetime.fromisoformat(str(stamp).strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return (at - _now()).total_seconds() <= _SAY_BY_WITHIN_S


def _clock_face(stamp: Any) -> str:
    """An instant the platform said (ISO; UTC when it has no offset) as this machine's clock shows it, to the minute -
    "10:12 EDT", after its date only when it is a day or more from now (_DATED_FROM_S) - rounded down, so a deadline
    said so is never later than the platform's. As said when it does not read as one."""
    try:
        at = datetime.fromisoformat(str(stamp).strip().replace("Z", "+00:00"))
    except ValueError:
        return str(stamp)
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    local = at.astimezone()
    face = local.strftime("%H:%M %Z").strip()
    return face if abs((at - _now()).total_seconds()) < _DATED_FROM_S else f"{local:%Y-%m-%d} {face}"


def _ready(notice: Optional[dict]) -> bool:
    """Whether a move the robot asks for now would take it off the leaving worker, as the platform said it (`ready`)."""
    return isinstance(notice, dict) and notice["ready"] is True



_newer_said: set = set()
_newer_lock = threading.Lock()


def _newer_arm_words(arm: Optional[str], new: Any, local: bool, base_url: str) -> Optional[str]:
    """That the copy of the platform's arm `arm` this robot runs is an older one: `new`, what is new since, in the
    platform's words, and the line that gets it - never run by itself, as a hand would go elsewhere than it did.
    `local`: the copy is a folder of the robot's, which no pull changes. None where the platform says nothing new, and
    where this process was told already, by whichever of its robots. The copy is named as the robot's code names it:
    "piper has a newer version" was read as of the arm's firmware."""
    if not arm or not isinstance(new, str) or not new:
        return None
    with _newer_lock:
        if (arm, new) in _newer_said:
            return None
        _newer_said.add((arm, new))
    source = ("the folder this robot runs as its arm is an older copy of" if local
              else "this computer runs an older copy of the files for")
    words = f'{source} arm="{arm}". A newer one is out. {new}'
    if sys.executable:

        python = ("& '" + sys.executable.replace("'", "''") + "'" if sys.platform == "win32"
                  else shell_word(sys.executable))
        pull = f"arm pull {shell_word(arm)}"
        address = urlsplit(base_url)
        if (address.scheme in ("http", "https") and address.hostname and address.username is None
                and address.path in ("", "/") and not address.query and not address.fragment):
            words += f" For your next connect, run `{python} -m seq --base-url {shell_word(base_url)} {pull}`."
        else:
            words += f" Set SEQUENCES_BASE_URL to this robot's platform address, then run `{python} -m seq {pull}`."
    if local:
        words += f' Then use `connect(arm="{arm}")` in place of the folder.'
    return words
