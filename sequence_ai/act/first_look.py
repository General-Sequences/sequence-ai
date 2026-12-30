"""
What a policy's cameras see, kept as one picture the first time a robot of this machine hands it two of them, and its
person asked to look, told which camera each name means: two swapped raise no error anywhere - each picture is a good
one - and the arm only misses.

In one sentence: the first observation of a Policy, before its first connect is waited for → its cameras' pictures
copied on the robot's own thread → on another, camera_sheet() of them, each beside its sample where the program runs
a template's client.py (_samples) → written where there is none yet, ~/.local/state/sequence-ai/cameras/<policy>.png →
one line on stderr (_which). Nothing is said of a policy whose picture is there, of one camera, or where it cannot be
made or kept: nothing here raises, or is waited for.
"""
from __future__ import annotations

import io
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from .._core.camera_sheet import _items, _seen, camera_sheet
from ..markers import Depth, Tactile, _Marked

_log = logging.getLogger("sequence_ai")

_WRIST = re.compile(r"wrist|gripper|hand", re.IGNORECASE)


def show(policy: str, observation: Any) -> None:
    """Have a person look once at what the cameras of `policy` see in `observation`."""
    try:
        folder = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "sequence-ai" / "cameras"
        path = folder / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', policy)[-100:]}.png"
        if path.exists():
            return
        pictures = _pictures(observation)
        if not pictures:
            return
        threading.Thread(target=_draw, args=(policy, pictures, path), name="seq-cameras", daemon=True).start()
    except Exception:
        _log.debug("the cameras of %s were not shown", policy, exc_info=True)


def _pictures(observation: Any) -> dict:
    """The current frame of each candidate camera, copied only when there are at least two."""
    out = {}
    for name, value in _items(observation):
        if isinstance(value, (Depth, Tactile)):
            continue
        value = value.value if isinstance(value, _Marked) else value
        if isinstance(value, str) and not value.lstrip().startswith(("data:", "/9j/", "iVBORw0KGgo")):
            continue
        if isinstance(value, (str, bytes, bytearray)) or _colours(value):
            out[re.sub(r"(?<=.)(\.\d+)+$", "", name)] = value
    if len(out) < 2:
        return {}

    return {name: value if isinstance(value, (str, bytes)) else value.copy() for name, value in out.items()}


def _colours(value: Any) -> bool:
    """Whether an array or a PIL image may be what a camera sees, and not the depth that comes with it, or another table
    of numbers: it has colours, or is uint8."""
    if hasattr(value, "save"):
        return value.mode[0] not in "IF"
    sides = [n for n in getattr(value, "shape", ()) if n != 1]
    return len(sides) > 2 or (len(sides) == 2 and str(value.dtype) == "uint8")


def _draw(policy: str, pictures: dict, path: Path) -> None:
    try:
        seen = {name: value for name, value in pictures.items() if re.search("[A-Za-z]", name) and _camera(value)}
        if len(seen) < 2:
            return
        out, samples = io.BytesIO(), _samples()
        camera_sheet(seen, samples).save(out, "PNG")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        file = open(path, "xb")
        try:
            with file:
                file.write(out.getvalue())
        except OSError:
            path.unlink()
            raise
        print(f"[sequences] {policy}: check your cameras once. {_which(list(seen))}: "
              f"swapped, the arm misses and no error says so. What each sees now"
              f"{', beside a sample' if samples else ''}: {path}", file=sys.stderr, flush=True)
    except Exception:
        _log.debug("the cameras of %s were not shown", policy, exc_info=True)


def _camera(value: Any) -> bool:
    """Whether `value` is a picture, and not a camera's depth encoded as one: that is of other numbers than uint8."""
    seen = _seen(value)
    return seen is not None and not (isinstance(value, (str, bytes, bytearray)) and "," in seen[1])


def _samples() -> Optional[Path]:
    """The samples/ of the template whose client.py this program imported, as the loop in its README does."""
    client = getattr(sys.modules.get("client"), "__file__", None)
    folder = Path(client).parent / "samples" if client else None
    return folder if folder and folder.is_dir() else None


def _which(names: list) -> str:
    """Which camera each of `names` means, as far as it says so."""
    def all_of(these: list) -> str:
        return " and ".join([", ".join(these[:-1]), these[-1]] if these[1:] else these)

    last = [re.split(r"[./]", name)[-1] for name in names]
    names = last if len(set(last)) == len(last) else names
    wrist = [name for name in names if _WRIST.search(name)]
    fixed = [name for name in names if name not in wrist]
    if not wrist or not fixed:
        return f"{all_of(names)} must each be the camera the policy knows by that name"
    on = (f"{wrist[0]} must be the camera on the gripper" if len(wrist) == 1 else
          f"{all_of(wrist)} must be the cameras on the grippers, each on its own side")
    return f"{on}, {all_of(fixed)} the fixed {'one' if len(fixed) == 1 else 'ones'}"
