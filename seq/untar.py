"""
An archive the platform sends - a template's code, a large upstream's package - unpacked into a folder: files and
folders alone, every one inside it, the same on every Python the CLI runs on.

In one sentence: every member checked before anything is written (why_refused: a file or a folder, by a name that stays
inside the folder) → the first that is not, refused with its name and why (Refused) → the rest unpacked by the stdlib
with its "data" filter where the interpreter has one → where it has none, by this module (_write), each file's mode
cleaned as that filter cleans it.

WHY a way of its own: the filter came with PEP 706, in Python 3.12 and the patch releases 3.10.12 and 3.11.4, and the
CLI runs on the releases before those too - 3.10.0 to 3.10.11 and 3.11.0 to 3.11.3, which a pinned conda or pyenv
interpreter still is - where `sequence init` of any template ended in a TypeError before it wrote a file.



WHY no link at all, where the filter lets one that stays inside the folder through: none of the platform's templates
has one, and a link is what lets a later member reach outside a folder its own name stays in.


"""
from __future__ import annotations

import contextlib
import os
import shutil
import tarfile
from pathlib import Path

from seq import safe_path


_KINDS = {tarfile.SYMTYPE: "a symbolic link", tarfile.LNKTYPE: "a hard link", tarfile.CHRTYPE: "a character device",
          tarfile.BLKTYPE: "a block device", tarfile.FIFOTYPE: "a FIFO"}


class Refused(ValueError):
    """A member of an archive that is not unpacked - its name, and why - refused before anything of it is written."""

    def __init__(self, name: str, why: str) -> None:
        super().__init__(f"{name!r}: {why}")
        self.name, self.why = name, why


def why_refused(member: tarfile.TarInfo, root: Path) -> str | None:
    """Why `member` is never unpacked into the folder `root` (resolved), or None: it is a file or a folder, by a name
    that is neither absolute nor holds a ".." (safe_path.parts_of), and no link already there takes it outside."""

    if not (member.isreg() or member.isdir()):
        kind = _KINDS.get(member.type, f"a member of type {member.type!r}")
        to = f" to {member.linkname!r}" if member.issym() or member.islnk() else ""
        return f"it is {kind}{to}, and only files and folders are unpacked"

    if member.isdir() and member.name == ".":
        return None
    if safe_path.parts_of(member.name) is None:

        if ".." in member.name.replace("\\", "/").split("/"):
            return "its name holds '..'"
        if member.name.startswith(("/", "\\")):
            return "its name is absolute"
        return "its name is empty, names a drive or holds a control character"

    if not (root / member.name).resolve().is_relative_to(root):
        return f"it would land outside {root}"
    return None


def extract(tf: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """Every member of `tf` unpacked into the folder `dest`, each checked first (why_refused): Refused for the first
    that may not be, with nothing written. Its members, in the archive's order.

    WHY checked here as well where the interpreter has the filter: the filter takes an absolute name in by dropping its
    "/", and lets through a link that stays inside; checked here, both ways refuse the same members, in the same
    words, before anything is written."""
    members = tf.getmembers()
    root = Path(dest).resolve()
    for member in members:
        why = why_refused(member, root)
        if why:
            raise Refused(member.name, why)



    if hasattr(tarfile, "data_filter"):
        tf.extractall(dest, members=members, filter="data")
    else:
        _write(tf, members, Path(dest))
    return members


def _write(tf: tarfile.TarFile, members: list[tarfile.TarInfo], dest: Path) -> None:
    """The members, each already checked (why_refused), written into `dest` as the stdlib's extraction writes them
    through its "data" filter, on an interpreter without one: a folder with the system's default mode, a file with its
    bytes, its time and its mode cleaned (_data_mode), and never an owner the archive names.
    

"""
    for member in members:


        path = os.path.join(dest, member.name.rstrip("/"))
        if member.isdir():
            os.makedirs(path, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with tf.extractfile(member) as src, open(path, "wb") as out:
            shutil.copyfileobj(src, out)




        with contextlib.suppress(OSError):
            os.chmod(path, _data_mode(member.mode))
            os.utime(path, (member.mtime, member.mtime))

    for member in sorted((m for m in members if m.isdir()), key=lambda m: m.name, reverse=True):
        with contextlib.suppress(OSError):
            os.utime(os.path.join(dest, member.name), (member.mtime, member.mtime))


def _data_mode(mode: int) -> int:
    """A file's mode as the "data" filter leaves it: no setuid, setgid or sticky bit and no write bit for its group or
    others; readable and writable by its owner; executable by nobody where its owner may not execute it.
    
"""
    mode &= 0o755
    if not mode & 0o100:
        mode &= ~0o111
    return mode | 0o600
