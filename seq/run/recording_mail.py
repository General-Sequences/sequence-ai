"""Report a locally saved recording without waiting for the network in the arm's loop."""
from __future__ import annotations

import re
from datetime import timezone
from typing import TYPE_CHECKING, Literal, Optional
from uuid import UUID

if TYPE_CHECKING:
    from seq.run.by_itself import _Mail
    from seq.run.platform import Platform
    from seq.run.records import Told

_FOLDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*-by-itself(-[1-9][0-9]*)?")

_MODEL = re.compile(r"(SO-10[01]|UR[1-9][0-9]{0,2}(?:e| Long)?)(?![A-Za-z0-9])")


def notice(platform: Platform, name: str, told: Told, *,
           upload: Literal["local", "manual", "auto", "few"] = "local") -> Optional[_Mail]:
    """Hand a pause to the sender now, or a completion after its upload result is known."""
    from seq.run.by_itself import _Mail

    if told.why == "key" or not platform.mails_to:
        return None
    offset = told.at.utcoffset()
    if offset is None:
        return None

    folder = told.folder
    if not folder or len(folder) > 128 or not _FOLDER.fullmatch(folder):
        return None
    model = _MODEL.match(told.arm or "")
    body = {
        "id": UUID(told.event_id).hex, "recording_id": UUID(told.recording_id).hex, "kept": told.kept, "of": told.of,
        "why": told.why, "holding": told.holding, "arm": model and model[1], "at": told.at.astimezone(timezone.utc).isoformat(),
        "offset_minutes": int(offset.total_seconds() / 60), "folder": folder, "upload": upload,
    }
    return _Mail(platform, name, body, send=platform.recording_ended)
