"""
What `sequence run` keeps on the robot's computer, so that the second day is one line: the keys that worked, how each
arm lay, and for each policy what its owner answered about the arm and the cameras here.

In one sentence: files only their owner reads, in the folder sequence-ai has already (its certificates' one) → keys(),
those that worked with this platform → rest(), how an arm lay before it was held up, whichever policy did → Answers, a
policy's, read once and written whole each time one changes.

WHY a key kept for this command alone: it is typed again every day by who runs the arm, on a computer that has no other
use for it. Every other command reads SEQUENCES_API_KEY and nothing else.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import numpy as np


def folder() -> Path:
    from sequence_ai.engine.tls import folder as certificates

    return certificates().parent / "run"


def keys(policy: str, base_url: Optional[str]) -> List[str]:
    """The keys kept here for this platform, the one `policy` last ran with first, then the newest: a key may be made to
    run one policy alone. Never an error: one that cannot be read is asked for again."""
    found = []
    with contextlib.suppress(OSError):
        own = quote(policy, safe="")
        found = sorted(_keys(base_url).iterdir(), key=lambda f: (f.name != own, -f.stat().st_mtime))
    kept = []
    for file in found[:5]:
        with contextlib.suppress(OSError, UnicodeDecodeError):
            kept.append(file.read_text(encoding="utf-8").strip())
    return [key for key in kept if key]


def keep_key(key: str, policy: str, base_url: Optional[str]) -> None:
    _write(_keys(base_url) / quote(policy, safe=""), key.encode() + b"\n")


def _keys(base_url: Optional[str]) -> Path:
    from sequence_ai._core.transport import platform_address

    return folder() / "keys" / quote(platform_address(base_url)[0].partition("://")[2], safe="")


def rest(arm: str) -> Optional[np.ndarray]:
    """How `arm` (find.Here.which) lay before a policy of any name last had it held up; None: not known here."""
    try:
        return np.array(json.loads(_rest_file(arm).read_text(encoding="utf-8")), np.float64).reshape(-1)
    except (OSError, ValueError, TypeError):
        return None


def keep_rest(arm: str, pose: np.ndarray) -> None:
    _write(_rest_file(arm), json.dumps([float(n) for n in pose]).encode())


def _rest_file(arm: str) -> Path:
    return folder() / "arms" / f"{hashlib.sha256(arm.encode()).hexdigest()[:32]}.json"


class Answers:
    """What is known here of one policy's arm and cameras. `said` is JSON alone; a picture is a file beside it."""

    def __init__(self, policy: str) -> None:
        self._at = folder() / quote(policy, safe="")
        self.log = self._at / "log.txt"
        self.said: Dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            said = json.loads((self._at / "answers.json").read_text(encoding="utf-8"))
            self.said = said if isinstance(said, dict) else {}

    def keep(self, **said: Any) -> None:
        self.said.update(said)
        _write(self._at / "answers.json", json.dumps(self.said, indent=1).encode())

    def picture(self, name: str) -> Optional[np.ndarray]:
        from PIL import Image

        try:
            with Image.open(self._at / f"{quote(name, safe='')}.png") as image:
                return np.asarray(image.convert("RGB"))
        except (OSError, ValueError):
            return None

    def keep_picture(self, name: str, image: np.ndarray) -> None:
        import io

        from PIL import Image

        out = io.BytesIO()
        Image.fromarray(image).save(out, "PNG")
        _write(self._at / f"{quote(name, safe='')}.png", out.getvalue())


def _write(path: Path, content: bytes) -> None:
    """`content` in `path`, whole or not at all, read by its owner alone."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, part = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise
