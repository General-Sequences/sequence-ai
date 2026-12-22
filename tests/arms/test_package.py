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
from pathlib import PureWindowsPath

import pytest

from sequence_ai.arms.package import files_of, pack, unpack
from tests.arms.robots import listed_apart, write_arm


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
    """A .tar.gz made by hand: each (name, type, bytes), the name in a PAX record, so that any character of it - NUL
    too, which ends a name in a tar header's own field - is read back as written."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for name, kind, data in members:
            info = tarfile.TarInfo(name)
            info.pax_headers = {"path": name}
            info.type = kind
            info.size = len(data)
            if kind == tarfile.SYMTYPE:
                info.linkname, info.size = "/etc/passwd", 0
            tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    return raw.getvalue()


@pytest.mark.parametrize("member", [("../escape.py", tarfile.REGTYPE, b"x"), ("/abs.py", tarfile.REGTYPE, b"x"),
                                    ("a/../../b.py", tarfile.REGTYPE, b"x"), ("link", tarfile.SYMTYPE, b""),
                                    ("dir", tarfile.DIRTYPE, b""), ("Icon\r", tarfile.SYMTYPE, b"")])
def test_a_package_made_by_hand_unpacks_inside_its_folder_with_regular_files_alone(tmp_path, member):
    data = _made(("arm.py", tarfile.REGTYPE, b"# arm"), member)
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match="arm package holds"):
        unpack(data, sha, tmp_path / "cache" / sha)
    assert not (tmp_path / "escape.py").exists() and not (tmp_path / "cache" / sha).exists()
    assert [p for p in (tmp_path / "cache").iterdir()] == []       # its work folder gone too


def _refused(tmp_path, name: str, why: str) -> None:
    """A package made by hand holding a file named `name` beside its arm.py: refused, saying `why`, with nothing of it
    written - neither its folder nor the work folder beside it."""
    data = _made(("arm.py", tarfile.REGTYPE, b"# arm"), (name, tarfile.REGTYPE, b"x"))
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match=f"arm package holds .*: {why}"):
        unpack(data, sha, tmp_path / "cache" / sha)
    assert [p for p in (tmp_path / "cache").iterdir()] == []


@pytest.mark.parametrize("name", ["D:x", "C:x", "meshes/D:x"])
def test_a_name_with_a_drive_is_refused_on_every_system_as_windows_writes_it_outside_the_folder(tmp_path, name):
    # Windows joins a part with a drive to that drive's own current folder, not to the folder before it, whenever the
    # package's folder is on another drive: where this file would be written on a robot running Windows
    folder = PureWindowsPath(r"E:\robot\.cache\arms\work")
    assert not folder.joinpath(*name.split("/")).is_relative_to(folder)
    _refused(tmp_path, name, "its name names a drive")


@pytest.mark.parametrize("name", ["a\x00b.py", "a\x01b.py", "notes\x1b[2J.txt", "a\nb.py", "a\x7fb.py",
                                  "Icon\r.png", "meshes/Icon\r/x.stl"])
def test_a_name_with_a_control_character_is_refused(tmp_path, name):
    # NUL among them: it ends a name to the system, so the file written would be another than the one named. A folder's
    # icon on macOS ("Icon\r") is left out by that exact name alone, never by one that only holds it.
    _refused(tmp_path, name, "its name holds a control character")


@pytest.mark.parametrize("name", ["C:x.json", "meshes/D:part.stl", "1:x.json", "notes\x1b[2J.txt",
                                  "meshes\\chassis.stl"])
def test_a_file_no_robot_would_write_where_it_is_here_is_refused_before_it_is_packed(tmp_path, name):
    # what unpack refuses, or writes elsewhere - a "\\" is a separator to Windows and to unpack, a character of the
    # name here - never goes into a package
    folder = write_arm(tmp_path / "arm")
    (folder / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="no robot would write it where it is here"):
        pack(folder)


def test_a_folders_icon_on_macos_is_left_out_as_its_ds_store_is(tmp_path):
    # macOS keeps a folder's custom icon in a hidden file named "Icon\r": the folder is packed as though it had none
    folder = write_arm(tmp_path / "arm")
    data, sha = pack(folder)
    for icon in ("Icon\r", "meshes/Icon\r"):
        (folder / icon).write_bytes(b"")
    assert pack(folder) == (data, sha)


def test_a_package_packed_with_a_folders_icon_before_unpacks_without_it(tmp_path):
    # an older SDK packs "Icon\r" as any other file: such a package still unpacks, the icon left out
    data = _made(("Icon\r", tarfile.REGTYPE, b""), ("arm.py", tarfile.REGTYPE, b"# arm"),
                 ("meshes/Icon\r", tarfile.REGTYPE, b""), ("meshes/chassis.stl", tarfile.REGTYPE, b"solid mesh\n"))
    sha = hashlib.sha256(data).hexdigest()
    into = unpack(data, sha, tmp_path / "cache" / sha)
    assert sorted(p.relative_to(into).as_posix() for p in into.rglob("*") if p.is_file()) == [
        "arm.py", "meshes/chassis.stl"]


@pytest.mark.parametrize("first, second", [("arm.py", "Arm.py"), ("café.txt", "café.txt")])
def test_two_names_one_file_on_macos_or_windows_are_refused_before_they_are_packed(tmp_path, monkeypatch, first,
                                                                                    second):
    # two names that differ by case alone are one file on macOS and on Windows, and two that differ in how an accent
    # is written alone are one on macOS: one would be lost in the other there
    folder = write_arm(tmp_path / "arm")
    listed_apart(monkeypatch, folder, first, second)
    with pytest.raises(ValueError, match="are one file on macOS") as refused:
        pack(folder)
    assert repr(first) in str(refused.value) and repr(second) in str(refused.value)
