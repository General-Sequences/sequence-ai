"""
A name a file arrives by - a member of an archive, a file the platform lists - as the parts of a path under the folder
it is written into, never outside it, on any system: the one check every unpacking and download of the package makes
(a template's code and an upstream's package with `sequence init`, a volume's files, an arm's package on a robot).

In one sentence: the name split at "/" and at "\\" (a separator to Windows) → refused, saying why, when a part steps up
(".."), it is absolute, holds a control character, names a drive (a character and a colon: "C:", "1:") or is empty →
else its parts, which the folder is joined with; and a member of an archive refused before its name is read when it is
anything but a file - or a folder, where the archive's folders are written too: a link above all, whatever it points
to.

WHY Windows' rules on every system: a robot or a laptop may run Windows, and a name is refused alike on every one.
There "\\" is a separator, so "..\\x" steps up as "../x" does, and a part "D:" takes the path to drive D's own current
folder whenever the folder it is joined to is on another drive - a package's folder on drive E: joined with "D:x" is
"D:x" - so a name with a drive is refused whatever drive the folder is on. Python 3.12's pathlib reads any character
before a colon as a drive there ("1:x" is drive "1:"), as ntpath.splitdrive does on 3.9 too; a colon further into a
part ("ab:c") is a name POSIX holds, and is let through.
Where a caller joins the parts - an arm's package, a file the platform lists - "a\\b" is a/b on every system. seq's
untar checks a member by these rules and leaves writing it to tarfile, which on POSIX writes "a\\b" as one file of that
name.
WHY a control character: NUL ends a name to the system, so the file written would be another than the one named; and
no file is named with the others - an escape sequence, a line break - which say something else on the screen a name is
printed to than the file it names.
WHY no link: a link is what lets a later member reach outside a folder its own name stays in.

Python 3.9 and the standard library alone: a robot on 3.9 unpacks its arm with it.
"""
from __future__ import annotations

import re
import tarfile
from typing import List, Optional

__all__ = ["parts_of", "why_refused"]

_SEPARATOR = re.compile(r"[/\\]")

_DRIVE = re.compile(r".:", re.S)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

_KINDS = {tarfile.DIRTYPE: "a folder", tarfile.SYMTYPE: "a symbolic link", tarfile.LNKTYPE: "a hard link",
          tarfile.CHRTYPE: "a character device", tarfile.BLKTYPE: "a block device", tarfile.FIFOTYPE: "a FIFO"}


def _why_not(name: object) -> Optional[str]:
    """Why a file named `name` is never written under the folder it arrives for, or None."""
    if not isinstance(name, str):
        return "its name is no text"
    parts = _SEPARATOR.split(name)
    if ".." in parts:
        return "its name holds '..'"
    if name.startswith(("/", "\\")):
        return "its name is absolute"
    if _CONTROL.search(name):
        return "its name holds a control character"
    if any(_DRIVE.match(part) for part in parts):
        return "its name names a drive"
    if all(part in ("", ".") for part in parts):
        return "its name is empty"
    return None


def parts_of(name: object) -> Optional[List[str]]:
    """The parts of `name`, a file's name relative to the folder it is written into - without its empty and "." parts:
    "./a//b" is ["a", "b"] - or None for a name that would leave that folder on some system, or names no file."""
    if _why_not(name):
        return None
    return [part for part in _SEPARATOR.split(name) if part not in ("", ".")]


def why_refused(member: tarfile.TarInfo, folders: bool = True) -> Optional[str]:
    """Why the archive member `member` is never unpacked, or None: it is a file - or a folder, where `folders` - by a
    name that stays inside the folder it is unpacked into (parts_of). Says nothing of what is there already: a link
    a folder on its way already is, which the caller unpacking into an existing folder checks."""
    if not (member.isreg() or (folders and member.isdir())):
        kind = _KINDS.get(member.type, f"a member of type {member.type!r}")
        to = f" to {member.linkname!r}" if member.issym() or member.islnk() else ""
        return f"it is {kind}{to}, and only files {'and folders ' if folders else ''}are unpacked"

    if member.isdir() and member.name == ".":
        return None
    return _why_not(member.name)
