"""
The arm a template's policy is made for, as `sequence init` writes it beside the policy: the platform's own arm named
after the template, <template>-arm, every file of its package in <folder>/arm/, its @seq.arm named after the folder
(my_pi05_user -> my-pi05-user), so that a push of it is the account's own and never takes the official arm's name.

In one sentence: sequence init <template> <folder> → GET /v1/arms/<template>-arm with no key (the platform's own arms are
read with none) → 404: the template has no arm of its own, nothing written, nothing said → else its package downloaded,
checked by its sha256 and unpacked into <folder>/arm/ → its arm.py's @seq.arm(name=...) the folder's name, every other
byte as the package holds it → the two ways a robot connects, said apart (cli._init_official): the official arm by its
name as it is, or - changed - the folder itself, or pushed under the folder's name.

WHY in one command: the platform already keeps the arm, so a second command after `sequence init` would only fetch
what it has.
WHY <template>-arm: policies and arms share one table of names in the template repository, so an arm cannot take its
template's own. WHY the folder's name in arm.py alone: its README and docstring name the official arm, which a robot
that changed nothing connects with; the folder's name is for a push of a changed one.
WHY the policy is written whatever comes of its arm: it deploys without one, and a robot connects with the official arm
by its name all the same. WHY never in the deployment: seq.project_files.ARM_DIR.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from seq.project_files import ARM_DIR


SUFFIX = "-arm"

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{1,39}")


def arm_of(template: str) -> str:
    """The name of the arm the platform keeps for `template`'s policy: pi05-droid -> pi05-droid-arm."""
    return f"{template}{SUFFIX}"


def arm_name(folder: str) -> Optional[str]:
    """The name a folder's arm takes: the folder's name lowercased, each run of anything but a-z and 0-9 one dash, none
    at either end - my_pi05_user -> my-pi05-user; None where that is no arm's name (2 to 40 of them, never a dash first)."""
    name = re.sub(r"[^a-z0-9]+", "-", folder.lower()).strip("-")[:40].rstrip("-")
    return name if _NAME.fullmatch(name) else None


def _read_named(name: str, base_url: Optional[str]) -> Optional[Tuple[str, bytes, str]]:
    """(name, package, sha256) of the platform's arm `name`, read with no key - the platform's own arms are - and the key
    where there is one; None where it keeps none (404). The platform's other refusals are raised."""
    from sequence_ai._core.names import segment
    from sequence_ai._core.transport import Transport
    from sequence_ai.arms.robot import _download, _key
    from sequence_ai.errors import AuthError, NotFound

    transport = Transport(base_url=base_url, require_key=False)
    try:
        try:
            said = transport.get(f"/v1/arms/{segment(name, 'arm')}")
        except NotFound:
            return None
        except AuthError as exc:


            if (getattr(exc, "details", None) or {}).get("reason") == "arm_needs_key":
                return None
            raise
        data = _download(transport.base_url, _key(None), said["package_url"], said.get("bytes"), None)
    finally:
        transport.close()
    return name, data, said["sha256"]


def _read(template: str, base_url: Optional[str]) -> Optional[Tuple[str, bytes, str]]:
    """The arm the platform keeps for `template`'s policy (_read_named of its name)."""
    return _read_named(arm_of(template), base_url)


def _names(base_url: Optional[str]) -> List[str]:
    """The platform's arms by name, which `sequence init <arm>` writes: none where the platform does not list them to a
    request with no key, or could not now - the templates are listed all the same. A key set that no key
    could be (a quote at an end, a space inside: account_key) is one such could-not: the list needs no key, and the
    next call that does says what is wrong with it."""
    from sequence_ai._core.transport import Transport
    from sequence_ai.errors import SequencesError

    try:


        transport = Transport(base_url=base_url, require_key=False)
        try:
            said = transport.get("/v1/arms")
        finally:
            transport.close()
    except SequencesError:
        return []
    return sorted(a["name"] for a in said.get("arms") or [] if a.get("owner") == "platform")




read = _read
read_named = _read_named
names = _names


def write(template: str, dest: Path, base_url: Optional[str]) -> Optional[Tuple[str, Optional[str]]]:
    """The arm the platform keeps for `template` in dest/arm/, its @seq.arm named after dest: (its official name, the
    name it takes here - None where dest's name is no arm's, the official one kept). None where the platform keeps no
    arm for it, or could not hand it now - said on stderr, the policy written all the same."""
    from sequence_ai.arms.package import unpack
    from sequence_ai.errors import SequencesError

    folder = Path(dest) / ARM_DIR
    official = arm_of(template)
    if folder.exists():
        print(f"note: {folder}/ is there already, the template's own: {official} is not written over it",
              file=sys.stderr)
        return None
    try:
        got = read(template, base_url)
        if got is None:
            return None
        name, data, sha = got
        unpack(data, sha, folder)
    except (SequencesError, ValueError, OSError, KeyError) as exc:
        print(f"note: {official}, the arm {template} is made for, was not written: {exc} - a robot connects with it by "
              f"its name all the same (arm=\"{official}\"); with SEQUENCES_API_KEY set, `sequence init {template}` into "
              "another folder writes it", file=sys.stderr)
        return None
    return name, _named_after(Path(dest), folder / "arm.py", name)


def write_own(name: str, dest: Path, base_url: Optional[str]) -> Optional[Tuple[str, Optional[str]]]:
    """`sequence init so101 my_so101_user`: the platform's arm `name`, every file of its package, as the folder dest - where
    an arm of one's own starts - its @seq.arm named after dest: (the official name, the name it takes here, None where
    dest's name is no arm's). None where the platform has no arm by that name; the platform's refusals are raised."""
    from sequence_ai.arms.package import unpack

    got = read_named(name, base_url) if _NAME.fullmatch(name) else None
    if got is None:
        return None
    _, data, sha = got
    dest = Path(dest)
    if dest.exists():
        dest.rmdir()
    unpack(data, sha, dest)
    return name, _named_after(dest, dest / "arm.py", name)


def _named_after(dest: Path, entry: Path, name: str) -> Optional[str]:
    """`entry`'s @seq.arm(name=...) named after the folder dest, where that is an arm's name: the name it takes, None where
    the official `name` is kept. That line alone: the docstring and README keep the official name a robot that changed
    nothing uses."""
    mine = arm_name(dest.resolve().name)
    text = entry.read_text(encoding="utf-8")

    named = re.compile(r'(@(?:seq|sequence_ai)\.arm\(\s*name\s*=\s*)(["\'])' + re.escape(name) + r"\2")
    if mine is None or mine == name or not named.search(text):
        return None
    entry.write_text(named.sub(lambda m: f"{m.group(1)}{m.group(2)}{mine}{m.group(2)}", text, count=1), encoding="utf-8")
    return mine
