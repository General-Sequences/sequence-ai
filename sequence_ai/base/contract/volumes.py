"""
contract 7 — volumes: a user's named, versioned files on the platform (an uploaded checkpoint, a dataset).

In one sentence: `seq volume put <name> <dir>` lists the local files with their sizes and md5s → POST
/v1/volumes/{name}/uploads answers one signed, resumable upload target per file → the client sends each file
straight to its target → POST /v1/volumes/{name}/uploads/{upload_id}/commit checks every object's size and md5
and makes that version ready (and billed) → a deploy names it `weights="vol://<name>"` (or `@v<n>` to pin).

WHY direct-to-storage targets rather than streaming through the API: a checkpoint is gigabytes, and the API
host caps a request body at 32 MiB and would carry every byte twice. WHY the md5 list up front: the commit can
then prove the platform holds exactly the bytes the client had — a truncated or corrupted upload is refused
instead of becoming the weights a robot runs on.
"""
from __future__ import annotations

import base64
import binascii
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VOL_SCHEME = "vol://"

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_VERSION = re.compile(r"v([1-9][0-9]{0,8})")




MAX_FILES = 10_000


def parse_vol(uri: str) -> tuple[str, int | None]:
    """`vol://<name>[@v<n>]` → (name, n or None). Raises ValueError naming the problem."""
    if not uri.startswith(VOL_SCHEME):
        raise ValueError(f"{uri!r} is not a vol:// reference")
    name, _, ver = uri[len(VOL_SCHEME):].strip().rstrip("/").partition("@")
    if not _NAME.fullmatch(name):
        raise ValueError(f"{uri!r}: a volume name is 1-64 letters, digits, '.', '_' or '-', starting with a "
                         "letter or digit")
    if not ver:
        return name, None
    m = _VERSION.fullmatch(ver)
    if not m:
        raise ValueError(f"{uri!r}: pin a version as vol://{name}@v<n>, e.g. @v2")
    return name, int(m.group(1))


def check_volume_name(name: str) -> str:
    """The slug rule for a volume name, raised as ValueError — for path parameters and model fields alike."""
    if not _NAME.fullmatch(name or ""):
        raise ValueError("a volume name is 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit")
    return name


class VolumeFile(BaseModel):
    """One file of an upload: its path inside the volume, its size, and the base64 md5 of its bytes (the form
    the storage layer reports back, so the commit compares like with like)."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, max_length=1024)
    size: int = Field(..., ge=0)
    md5: str

    @field_validator("path")
    @classmethod
    def _relative_and_clean(cls, v: str) -> str:


        parts = v.split("/")
        if v.startswith("/") or "\\" in v or any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"file path {v!r} must be relative, use '/', and have no empty, '.' or '..' part")
        return v

    @field_validator("md5")
    @classmethod
    def _md5_is_16_bytes(cls, v: str) -> str:
        try:
            raw = base64.b64decode(v, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("md5 must be the base64 of the 16-byte digest") from None
        if len(raw) != 16:
            raise ValueError("md5 must be the base64 of the 16-byte digest")
        return v


class VolumeUploadRequest(BaseModel):
    """POST /v1/volumes/{name}/uploads — the files of one new version."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["checkpoint", "dataset"] = "checkpoint"
    files: list[VolumeFile] = Field(..., min_length=1, max_length=MAX_FILES)

    @model_validator(mode="after")
    def _unique(self) -> "VolumeUploadRequest":
        paths = [f.path for f in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("each file path may appear only once")
        return self


class UploadTarget(BaseModel):
    """Where one file goes: POST `url` with `headers` to open a resumable session, then send the bytes to the
    session address that answer returns. Valid only for this file's object and only until the upload expires."""

    model_config = ConfigDict(extra="forbid")

    path: str
    url: str
    headers: dict[str, str] = Field(default_factory=dict)


class VolumeUploadResponse(BaseModel):
    """201 — one target per file; the version becomes ready only at commit."""

    model_config = ConfigDict(extra="forbid")

    upload_id: str
    name: str
    version: int = Field(..., ge=1)
    targets: list[UploadTarget]
    expires_at: str


class VolumeInfo(BaseModel):
    """One volume as its owner sees it — never where it is stored."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str
    state: Literal["uploading", "active", "deleted"]
    version: int | None = None
    size_bytes: int = 0
    created_at: str | None = None
    updated_at: str | None = None
