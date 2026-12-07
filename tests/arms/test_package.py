"""
sequence_ai.arms.package: an arm's folder as one .tar.gz whose bytes are the same whenever its files are - whatever
their times, owners, group and other modes or the order the disk lists them in - its sha256 that of those bytes, and
unpack, which writes nothing of a package that is not the bytes its sha256 says.

    python -m pytest -q tests/arms/test_package.py
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import tarfile

import pytest

from sequence_ai.arms.package import files_of, pack, unpack
from tests.arms.robots import write_arm


def _members(data: bytes) -> list:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        return tar.getmembers()


def test_the_same_files_make_the_same_bytes_whatever_their_times_and_modes(tmp_path):
    a = write_arm(tmp_path / "a")
    data, sha = pack(a)
    assert sha == hashlib.sha256(data).hexdigest() and len(sha) == 64
    # another copy of the same files, written in another order, at another time, with another group and other modes
    b = tmp_path / "elsewhere" / "b"
    for name in reversed(files_of(a)):
        (b / name).parent.mkdir(parents=True, exist_ok=True)
        (b / name).write_bytes((a / name).read_bytes())
    os.utime(b / "arm.py", (1_000_000_000, 1_000_000_000))
    os.chmod(b / "robot.urdf", 0o600)
    os.chmod(b / "helpers.py", 0o664)
    assert pack(b) == (data, sha)
    # a byte changed is another package
    (b / "helpers.py").write_text("def scale(v):\n    return 3 * v\n")
    assert pack(b)[1] != sha


def test_its_members_are_its_files_alone_in_byte_order_with_no_owner_time_or_name(tmp_path):
    folder = write_arm(tmp_path / "arm")
    (folder / "calibration").mkdir()
    (folder / "calibration" / "zero.json").write_text("{}")
    (folder / "calibration" / "Zed.json").write_text("{}")
    (folder / "run.sh").write_text("#!/bin/sh\n")
    os.chmod(folder / "run.sh", 0o700)
    (folder / "empty").mkdir()                                   # an empty folder: nothing of it goes
    for skipped in (".git/HEAD", "__pycache__/arm.cpython-311.pyc", ".venv/bin/python", ".ipynb_checkpoints/a.json",
                    ".DS_Store", "calibration/.DS_Store", "old.pyc"):
        (folder / skipped).parent.mkdir(parents=True, exist_ok=True)
        (folder / skipped).write_bytes(b"x")
    data, _ = pack(folder)
    members = _members(data)
    names = [m.name for m in members]
    assert names == sorted(names, key=str.encode) == files_of(folder)
    assert names == ["arm.py", "calibration/Zed.json", "calibration/zero.json", "helpers.py", "meshes/chassis.stl",
                     "meshes/torso.obj", "robot.urdf", "run.sh"]
    assert all(m.isreg() and m.mtime == 0 and m.uid == m.gid == 0 and m.uname == m.gname == "" for m in members)
    assert {m.name: m.mode for m in members}["run.sh"] == 0o755
    assert {m.mode for m in members if m.name != "run.sh"} == {0o644}
    # gzip's own header: no time (bytes 4-8) and no file name (flag 0x08)
    assert data[:2] == b"\x1f\x8b" and data[4:8] == b"\x00\x00\x00\x00" and not data[3] & 0x08
    assert gzip.decompress(data)                                  # one gzip member, whole


@pytest.mark.parametrize("kind", ["file", "folder"])
def test_a_symlink_is_refused_and_never_followed(tmp_path, kind):
    folder = write_arm(tmp_path / "arm")
    target = tmp_path / ("outside.txt" if kind == "file" else "outside")
    if kind == "file":
        target.write_text("secret")
    else:
        target.mkdir()
        (target / "x.txt").write_text("secret")
    (folder / "link").symlink_to(target)
    with pytest.raises(ValueError, match="is a symlink"):
        pack(folder)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_file_that_is_not_a_regular_one_is_refused(tmp_path):
    folder = write_arm(tmp_path / "arm")
    os.mkfifo(folder / "pipe")
    with pytest.raises(ValueError, match="not a regular file"):
        pack(folder)


def test_unpack_writes_the_package_once_its_sha256_is_the_one_named(tmp_path):
    folder = write_arm(tmp_path / "arm")
    os.chmod(folder / "helpers.py", 0o755)
    data, sha = pack(folder)
    into = unpack(data, sha, tmp_path / "cache" / sha)
    assert into == tmp_path / "cache" / sha
    assert files_of(into) == files_of(folder)
    assert all((into / n).read_bytes() == (folder / n).read_bytes() for n in files_of(folder))
    assert os.stat(into / "helpers.py").st_mode & 0o777 == 0o755
    assert os.stat(into / "arm.py").st_mode & 0o777 == 0o644
    assert pack(into) == (data, sha)                            # unpacked and packed again: the same version
    # another process put it there first: kept, and this copy dropped
    (into / "arm.py").write_text("# kept")
    assert unpack(data, sha, into) == into and (into / "arm.py").read_text() == "# kept"
    assert [p.name for p in into.parent.iterdir()] == [sha]


def test_unpack_writes_nothing_of_bytes_its_sha256_is_not(tmp_path):
    data, sha = pack(write_arm(tmp_path / "arm"))
    wrong = data[:-1] + bytes([data[-1] ^ 1])
    with pytest.raises(ValueError, match="not the .* it was named by"):
        unpack(wrong, sha, tmp_path / "cache" / sha)
    with pytest.raises(ValueError, match="not the .* it was named by"):
        unpack(data, "0" * 64, tmp_path / "cache" / ("0" * 64))
    assert not (tmp_path / "cache").exists() or list((tmp_path / "cache").iterdir()) == []


def _made(*members: tuple) -> bytes:
    """A .tar.gz made by hand: each (name, type, bytes)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for name, kind, data in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.size = len(data)
            if kind == tarfile.SYMTYPE:
                info.linkname, info.size = "/etc/passwd", 0
            tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    return raw.getvalue()


@pytest.mark.parametrize("member", [("../escape.py", tarfile.REGTYPE, b"x"), ("/abs.py", tarfile.REGTYPE, b"x"),
                                    ("a/../../b.py", tarfile.REGTYPE, b"x"), ("link", tarfile.SYMTYPE, b""),
                                    ("dir", tarfile.DIRTYPE, b"")])
def test_a_package_made_by_hand_unpacks_inside_its_folder_with_regular_files_alone(tmp_path, member):
    data = _made(("arm.py", tarfile.REGTYPE, b"# arm"), member)
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match="arm package holds"):
        unpack(data, sha, tmp_path / "cache" / sha)
    assert not (tmp_path / "escape.py").exists() and not (tmp_path / "cache" / sha).exists()
    assert [p for p in (tmp_path / "cache").iterdir()] == []       # its work folder gone too
