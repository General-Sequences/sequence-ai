# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An arm package: an arm is its folder - arm.py, its URDF and meshes, the files they read - as one .tar.gz whose bytes
are the same whenever the files are, and the sha256 of those bytes.

In one sentence: `sequence arm push <folder>` → pack(folder) makes arm.tar.gz and its sha256 → the platform keeps those
bytes as what the arm's name holds, under that sha256 → a robot's connect(arm="name") downloads them → unpack(data,
sha256, into) checks the sha256 before a byte is written, so what runs on the robot is what was pushed.

WHY one implementation: the CLI that pushes, the publisher of the platform's own arms and the robot that runs an arm all
compute the same sha256 here, so two copies of the rules can never disagree about what an arm's content is.
WHY the sha256 of the .tar.gz bytes and not of the files: it is the one artifact uploaded, kept and downloaded, so the
robot checks exactly the bytes it was handed. A zlib other than CPython's may compress the same files to other bytes -
a new version of the same files, which is the price of one hash.

Python 3.9 and the standard library alone: a robot on 3.9 unpacks what a 3.12 machine packed.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import shutil
import stat
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import List, Tuple, Union

__all__ = ["PACKAGE", "pack", "unpack", "files_of"]

# The one file a pushed arm's volume holds, and its media type as the platform serves it.
PACKAGE = "arm.tar.gz"
# Folders never packed: a checkout's history, caches and environments are no part of an arm.
_SKIP_DIRS = frozenset((".git", "__pycache__", ".venv", ".ipynb_checkpoints"))
# Files never packed: macOS's folder notes, and compiled Python a robot makes again from the source.
_SKIP_FILES = frozenset((".DS_Store",))
_SKIP_SUFFIXES = (".pyc",)

PathLike = Union[str, "os.PathLike[str]"]


def files_of(folder: PathLike) -> List[str]:
    """Every file `pack` puts in the package: the regular files under `folder`, at any depth, as POSIX paths from it,
    sorted by their UTF-8 bytes - the order of the package's members. ValueError for a symlink or any other file that is
    not a regular one (a socket, a pipe, a device): never followed, never left out unsaid.
    WHY sorted by bytes: str order and the file system's listing order differ between machines; bytes do not."""
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"{folder}: no such folder")
    found: List[str] = []
    for here, dirs, files in os.walk(root, followlinks=False):
        # a symlink to a folder is listed among the folders and never walked into: refused, as a symlinked file is
        for name in dirs:
            if os.path.islink(os.path.join(here, name)):
                raise ValueError(f"{Path(here, name)} is a symlink: an arm's folder holds its files themselves")
        # the folders skipped are taken out in place, so os.walk never goes into them
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in files:
            if name in _SKIP_FILES or name.endswith(_SKIP_SUFFIXES):
                continue
            path = os.path.join(here, name)
            mode = os.lstat(path).st_mode
            # lstat, not stat: a symlink is seen as one and refused rather than followed
            if stat.S_ISLNK(mode):
                raise ValueError(f"{path} is a symlink: an arm's folder holds its files themselves")
            if not stat.S_ISREG(mode):
                raise ValueError(f"{path} is not a regular file")
            found.append(PurePosixPath(Path(path).relative_to(root).as_posix()).as_posix())
    return sorted(found, key=str.encode)


def pack(folder: PathLike) -> Tuple[bytes, str]:
    """(arm.tar.gz's bytes, their sha256 as 64 lowercase hex) of the arm in `folder`: each file of files_of, in its
    order, as a regular member with no owner, no time and a mode of 0o755 where its owner may run it and 0o644 else,
    in a PAX tar gzipped at level 9 with no name and no time in its header - so the same files always make the same
    bytes, on any machine and at any time. Checks nothing of the arm itself: sequence_ai.arms.check does."""
    root = Path(folder)
    names = files_of(root)
    raw = io.BytesIO()
    # gzip's own header holds a file name and a time: both empty, so neither the folder's name nor the clock shows
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name in names:
                path = root / name
                data = path.read_bytes()
                info = tarfile.TarInfo(name)
                info.type = tarfile.REGTYPE
                info.size = len(data)
                # no time, no owner: what differs between two machines' copies of one file
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                # two modes alone, by whether the owner may run it: the rest of a file's mode differs by umask
                info.mode = 0o755 if os.stat(path).st_mode & stat.S_IXUSR else 0o644
                tar.addfile(info, io.BytesIO(data))
    data = raw.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def _member_path(name: str) -> PurePosixPath:
    """A member's name as a path under the folder it unpacks into: ValueError for one that is absolute, empty, or
    climbs out of it (`..`) - a package is checked by its sha256, and this keeps one made by hand inside its folder
    all the same."""
    path = PurePosixPath(name)
    if not name or path.is_absolute() or "\\" in name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"an arm package holds files under its folder alone, not {name!r}")
    return path


def unpack(data: bytes, sha256: str, into: PathLike) -> Path:
    """`data`, an arm package, unpacked into the folder `into`, which is made whole or not at all: its sha256 checked
    against `sha256` first - ValueError where they differ, nothing written - then each member, regular files alone, in
    a folder beside `into` that takes its name last (os.replace). A folder `into` that is there already - another
    process unpacked the same package first - is kept, and this one's copy dropped: its name is the sha256 both
    checked. Returns `into`.
    WHY checked first: an arm is code the robot runs, so bytes that are not what was pushed never reach the disk."""
    got = hashlib.sha256(data).hexdigest()
    if got != str(sha256).lower():
        raise ValueError(f"the arm package's sha256 is {got}, not the {sha256} it was named by: not unpacked")
    dest = Path(into)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # made beside the destination, so the last step is a rename within one file system
    work = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar:
                # regular files alone: a link or a device in a package is never made on the robot
                if not member.isreg():
                    raise ValueError(f"an arm package holds regular files alone, and {member.name!r} is not one")
                path = work.joinpath(*_member_path(member.name).parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                path.write_bytes(source.read() if source is not None else b"")
                # the two modes pack writes, whatever else a member says
                os.chmod(path, 0o755 if member.mode & stat.S_IXUSR else 0o644)
        try:
            os.replace(work, dest)
        except OSError:
            # another process put the same package there first: its copy is the same bytes, checked the same way
            if not dest.is_dir():
                raise
            shutil.rmtree(work, ignore_errors=True)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return dest
