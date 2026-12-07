# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The arm a robot is, run in the robot's own process: connect(policy, arm="name[@vN]") loads one version of an arm from
the platform's arms, and the robot's every observation and every answer of its policy go through it.

In one sentence: load("my-panda-user@v3") → GET /v1/arms/my-panda-user?version=3 says the version and its sha256 → its
package downloaded, checked by that sha256 and kept in ~/.cache/sequence-ai/arms/<sha256>/ (a version kept there is not
downloaded again), and its files' own sha256s noted under refs/ → its arm.py imported and its @seq.arm class made with
no arguments → policy.observe(raw) sends arm.observation(raw), and policy.act() returns arm.action(<what the policy
answered>, <the raw it last observed>).

A pinned version kept here - "name@vN", its files as the version's, file by file - is made with nothing asked of the
platform: no key and no network, as a robot of `sequence serve` connects. Anything else is asked of the platform, with
the account's key where there is one; with none the platform answers its own arms alone.

WHY on the robot and from the platform alone: the arm is the robot's half - a new robot is a new arm, and its policy is
never deployed again for it - and an arm by its name is the one pushed under that name and version, never a class this
machine happens to have by that name, which would run other code on another robot and step around a pinned version.
WHY nothing caught: what an arm's own code raises is the robot's to see, where it called.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urljoin, urlsplit

from ..errors import AuthError, InternalError, InvalidRequest, MissingPackage, PermissionDenied, from_response

__all__ = ["REF", "RobotArm", "cache_dir", "load", "parse"]

# An arm as a robot names it: its name - lowercase letters, digits and dashes, 2 to 40, never a dash first, as the
# platform's arms are named - and, to pin one version, "@v" and its number.
REF = re.compile(r"([a-z0-9][a-z0-9-]{1,39})(?:@v([1-9][0-9]{0,8}))?")
# A version's sha256 as the platform says it: it names a folder here, so nothing else is taken - never a path.
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The most bytes one package is downloaded to where the platform says no size: past it the download stops.
_MOST_BYTES = 1 << 30
# How long the package's download may go without a byte, in seconds.
_READ_S = 120.0
# Redirects followed to a package's bytes: the platform's own arms are served from where its templates are.
_REDIRECTS = 5


def parse(ref: Any) -> Tuple[str, Optional[int]]:
    """("my-panda-user", 3) of "my-panda-user@v3", ("my-panda-user", None) of "my-panda-user" - the latest version as
    connect() is called. InvalidRequest, before any request, for anything else: an arm is named by a string alone."""
    if not isinstance(ref, str):
        raise InvalidRequest(f"arm= names an arm by its name, a string - 'my-panda-user', or 'my-panda-user@v3' for "
                             f"one version - not {type(ref).__name__}")
    got = REF.fullmatch(ref)
    if got is None and ":" in ref:
        # A pair's name of sequence-ai 0.70.0 and before, "<id>:2" - one arm twice, which the docs of then taught:
        # refused as any other name is, but saying what took its place, since the rule for a name alone left a robot
        # with two arms nothing to do next. Any robot is one URDF, so two arms are one arm of the robot's own.
        raise InvalidRequest(f"arm={ref!r}: a pair's name, <id>:2, is gone since sequence-ai 0.71.0 - any robot is "
                             "one URDF: two arms are two in its robot_description. A robot with two arms is one arm, "
                             "its URDF holding both: push its folder (sequence arm push <folder>) and connect with "
                             "its name, arm=\"<its name>\"")
    if got is None:
        raise InvalidRequest(f"arm={ref!r}: an arm is named by its name - lowercase letters, digits and dashes, 2 to "
                             "40 of them, never a dash first - and @v<N> for one version: my-panda-user, "
                             "my-panda-user@v3")
    return got[1], int(got[2]) if got[2] else None


def cache_dir() -> Path:
    """Where a robot keeps the arm packages it downloaded, each version in a folder named by its sha256:
    ~/.cache/sequence-ai/arms, beside the SDK's weights, templates and compile caches, so one folder holds them all."""
    return Path.home() / ".cache" / "sequence-ai" / "arms"


def _record(name: str, version: int) -> Path:
    """Where a version this machine downloaded is noted - refs/<name>@v<N>.json under cache_dir: its sha256 and each of
    its files' sha256 - so a pinned connect finds it again with nothing asked of the platform."""
    return cache_dir() / "refs" / f"{name}@v{version}.json"


def _files(folder: Path) -> Dict[str, str]:
    """Each file a package of `folder` holds (package.files_of: no caches, no compiled Python), by its path, with the
    sha256 of its bytes."""
    from .package import files_of

    return {rel: hashlib.sha256((folder / rel).read_bytes()).hexdigest() for rel in files_of(folder)}


def _note(name: str, version: int, sha: str, folder: Path) -> None:
    """`name`@v`version` noted as the package `sha` kept in `folder`, each file's sha256 with it - written whole or not
    at all (one rename). Called once the folder is that package's: just unpacked from bytes of that sha256, or packed
    again to it."""
    record = _record(name, version)
    record.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{record.name}.", dir=record.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"name": name, "version": version, "sha256": sha, "files": _files(folder)}, f)
        os.replace(tmp, record)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _kept(name: str, version: int) -> Optional[Tuple[str, Path]]:
    """(sha256, folder) of `name`@v`version` where this machine keeps it: noted (_note), its folder there, and its files
    those the note names, each with its sha256 - else None, and a version whose files changed since is never run."""
    try:
        said = json.loads(_record(name, version).read_text())
    except (OSError, ValueError):
        return None
    sha = said.get("sha256") if isinstance(said, dict) else None
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha) or not isinstance(said.get("files"), dict):
        return None
    folder = cache_dir() / sha
    try:
        same = folder.is_dir() and _files(folder) == said["files"]
    except (OSError, ValueError):
        same = False
    return (sha, folder) if same else None


def _whole(folder: Path, sha: str) -> bool:
    """Whether `folder`, kept under the name `sha`, holds that package's files as they were: noted file by file under
    any version of it, or packed again to the same sha256 (package.pack makes the same bytes of the same files) - a
    folder of 0.71.2 or before, which noted none."""
    from .package import pack

    if not folder.is_dir():
        return False
    try:
        for record in (cache_dir() / "refs").glob("*.json"):
            said = json.loads(record.read_text())
            if isinstance(said, dict) and said.get("sha256") == sha:
                return _files(folder) == said.get("files")
        return pack(folder)[1] == sha
    except (OSError, ValueError):
        return False


def _no_key(ref: str, name: str, version: Optional[int], exc: Exception) -> AuthError:
    """What a robot with no key is told of an arm the platform answers it no keyless read of: an arm of the account's is
    read with its key, once; a pinned version is kept on this machine after, and connects with no key and no network;
    and the latest version, asked at every connect, always takes the key."""
    latest = (f", and arm={name!r} - its latest version - is asked of the platform at every connect: pin one, "
              f"arm=\"{name}@vN\"" if version is None else "")
    said = getattr(exc, "message", None) or str(exc)
    return AuthError(f"arm={ref!r}: with no key the platform hands a robot its own arms alone, and it did not hand "
                     f"this one ({said}) - set SEQUENCES_API_KEY (or pass api_key=) for one connect: a pinned version "
                     f"is then kept on this machine, and connects after it need no key and no network{latest}",
                     status=getattr(exc, "status", None), code=getattr(exc, "code", None), retryable=False,
                     hint="set SEQUENCES_API_KEY for one connect, then connect with arm=\"<name>@vN\" and no key")


class RobotArm:
    """One version of an arm, loaded on the robot: `name`, `version` and `sha256` - the version its connect ran, `said`
    as its connect's report carries them - its folder here, and its @seq.arm class made with no arguments, whose
    observation and action the robot's Policy calls. What they raise is raised to the robot's code as they raised it."""

    def __init__(self, name: str, version: int, sha256: str, folder: Path, instance: Any,
                 module: Any = None) -> None:
        self.name = name
        self.version = version
        self.sha256 = sha256
        self.folder = folder
        self.instance = instance
        # the module of arm.py this robot runs: the classes it raises are its own - the ones the robot's code imports
        # of a copy of the version, byte for byte (sequence_ai.arms.shared)
        self.module = module if module is not None else sys.modules.get(type(instance).__module__)

    @property
    def said(self) -> Dict[str, Any]:
        """{"name", "version", "sha256"}: which arm ran, as a connect's report says it - for finding out later, never
        checked against anything."""
        return {"name": self.name, "version": self.version, "sha256": self.sha256}

    def observation(self, raw: Any) -> Any:
        """What the robot observed, `raw`, as its policy takes it: the arm's observation(raw), as it returned it."""
        return self.instance.observation(raw)

    def action(self, native: Any, state: Any) -> Any:
        """What the policy answered, `native`, as the robot's command: the arm's action(native, state), `state` the raw
        observation the robot last handed its episode (None where it handed none)."""
        return self.instance.action(native, state)

    def __repr__(self) -> str:
        return f"RobotArm('{self.name}@v{self.version}', sha256='{self.sha256[:12]}')"


def _key(api_key: Optional[str]) -> Optional[str]:
    """The account's key a robot's arm is read with: the one given, else $SEQUENCES_API_KEY - never a sign-in, as a
    robot's calls never are (sequence_ai._core.transport.Transport)."""
    return api_key or os.environ.get("SEQUENCES_API_KEY") or None


def _download(base: str, key: Optional[str], url: str, size: Optional[int], timeout_s: Optional[float]) -> bytes:
    """The package at `url` - a path on the platform's address `base`, or an address of its own - read whole: at most
    `size` bytes (the version's size as the platform says it), the download stopped past it. Redirects followed -
    never from https down to http - the key sent to the platform's own host alone, never to where it redirects. The
    platform's refusal is its typed error."""
    import httpx

    from .._core.transport import _version

    most = size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else _MOST_BYTES
    host = urlsplit(base).netloc
    # a path on the platform's address is appended to it, as the platform's transport appends a request's path (a base
    # of its own path keeps it); an address of its own is taken as it is
    at = base.rstrip("/") + url if url.startswith("/") else urljoin(base + "/", url)
    timeout = httpx.Timeout(timeout_s or 30.0, read=_READ_S)
    for _ in range(_REDIRECTS + 1):
        headers = {"User-Agent": f"sequence-ai-python/{_version()}"}
        if key and urlsplit(at).netloc == host:
            headers["Authorization"] = f"Bearer {key}"
        try:
            with httpx.stream("GET", at, headers=headers, timeout=timeout, follow_redirects=False) as r:
                if r.is_redirect and r.headers.get("location"):
                    to = urljoin(at, r.headers["location"])
                    # never down from https, nor to anything but http(s): the bytes are checked by their sha256, and
                    # what the robot asks for and from where is not sent in the clear where it was asked over TLS
                    if urlsplit(to).scheme not in ("https", "http") or (urlsplit(at).scheme == "https"
                                                                         and urlsplit(to).scheme != "https"):
                        raise InternalError(f"the arm package was redirected from {urlsplit(at).scheme}:// to "
                                            f"{urlsplit(to).scheme}://: not followed")
                    at = to
                    continue
                if r.status_code >= 300:
                    r.read()
                    try:
                        body = r.json()
                    except ValueError:
                        body = None
                    raise from_response(r.status_code, body, text=r.text, headers=r.headers)
                got = bytearray()
                for chunk in r.iter_bytes():
                    got += chunk
                    # past the size the platform said: never read to the end of whatever answered
                    if len(got) > most:
                        raise InternalError(f"the arm package at {urlsplit(at).path} is more than the {most} bytes "
                                            "the platform said it is: not read on")
                return bytes(got)
        except httpx.TransportError as exc:
            raise InternalError(f"the arm package could not be downloaded: {exc}") from exc
    raise InternalError(f"the arm package was redirected more than {_REDIRECTS} times: not read on")


def _version_said(said: Any, name: str, version: Optional[int]) -> Tuple[int, str, Optional[str], Optional[int]]:
    """(version, sha256, package_url, bytes) of the platform's answer for `name`: each read at this boundary, the
    version the one asked for where one was, the sha256 64 lowercase hex - InternalError where the answer is not one,
    and InvalidRequest where the version has no package, as one pushed before arm packages."""
    if not isinstance(said, dict) or said.get("name", name) != name:
        raise InternalError(f"the platform's answer for arm {name} is not that arm's")
    got = said.get("version")
    if isinstance(got, bool) or not isinstance(got, int) or got < 1 or (version is not None and got != version):
        raise InternalError(f"the platform answered arm {name} with version {got!r}"
                            + (f", where v{version} was asked for" if version is not None else ""))
    sha = said.get("sha256")
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise InternalError(f"the platform answered {name}@v{got} with no sha256 of its package")
    url = said.get("package_url")
    if url is None:
        raise InvalidRequest(f"{name}@v{got} has no package - it was pushed before an arm was a package of its own: "
                             "push its folder again (sequence arm push <folder>) and connect to the version that makes")
    if not isinstance(url, str) or not url:
        raise InternalError(f"the platform answered {name}@v{got} with no address of its package")
    size = said.get("bytes")
    return got, sha, url, size if isinstance(size, int) and not isinstance(size, bool) else None


def load(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
         timeout_s: Optional[float] = None) -> RobotArm:
    """The arm `ref` names - "name", its latest version as this is called, or "name@vN" - loaded on this machine and
    made: asked of the platform (GET /v1/arms/{name}[?version=N], the account's own arm first, then the platform's),
    its package downloaded and unpacked once its sha256 checked, or read from where an earlier load kept that sha256's
    (cache_dir), its arm.py imported and its one @seq.arm class - whose name must be `name` - made with no arguments.
    Called once a connect(): the version it loads is every episode's of that connect.
    Raises InvalidRequest for a name that is no arm's before anything is asked, and MissingPackage on Python 3.9, where
    an arm's arm.py cannot import seq (pydantic and the contract are for 3.10 and later); the platform's own errors
    (AuthError without a key, NotFound for an arm or version it does not have); ValueError where the package is not
    the bytes its sha256 says; SeqAuthoringError where its arm.py does not import or names another arm; and whatever its
    class raises as it is made."""
    name, version = parse(ref)
    # an arm's arm.py imports seq, the authoring half, which installs on Python 3.10 and later alone: said before
    # anything is downloaded, as a 3.9 robot's other platform features say it
    if sys.version_info < (3, 10):
        raise MissingPackage(f"arm={ref!r} runs the arm's own code on this machine, and an arm imports seq, which "
                             f"needs Python 3.10 or later (this is {sys.version_info[0]}.{sys.version_info[1]})",
                             hint="run the robot on Python 3.10 or later: pip install -U sequence-ai there")
    # a pinned version this machine keeps, file by file as it was: nothing asked of the platform - a version is never
    # changed once pushed, so no key and no network are needed for it
    kept = _kept(name, version) if version is not None else None
    if kept is not None:
        return _made(name, version, *kept)
    from .._core.names import segment
    from .._core.transport import Transport
    from .package import unpack

    key = _key(api_key)
    # with no key the platform answers its own arms alone: asked all the same, with no Authorization
    transport = Transport(api_key=api_key, base_url=base_url, timeout_s=timeout_s, require_key=False)
    try:
        try:
            said = transport.get(f"/v1/arms/{segment(name, 'arm')}" + (f"?version={version}" if version else ""))
        except (AuthError, PermissionDenied) as exc:
            if key:
                raise
            raise _no_key(ref, name, version, exc) from exc
        got, sha, url, size = _version_said(said, name, version)
        folder = cache_dir() / sha
        # a folder named by its sha256 is used where its files are still that package's; one changed since is
        # downloaded again in its place, never run
        if not _whole(folder, sha):
            shutil.rmtree(folder, ignore_errors=True)
            unpack(_download(transport.base_url, key, url, size, timeout_s), sha, folder)
        _note(name, got, sha, folder)
    finally:
        transport.close()
    return _made(name, got, sha, folder)


def _made(name: str, version: int, sha: str, folder: Path) -> RobotArm:
    """The arm in `folder` - `name`@v`version`, the package `sha` - imported and its @seq.arm class made with no
    arguments. InvalidRequest where its arm.py names another arm."""
    from seq.arm import ARM_ATTR

    from .check import _imported
    from .shared import adopted, share

    # the robot's own copy of this version, imported before its connect, byte for byte: the arm, never imported again,
    # so the classes the robot's code imported are the ones it raises
    local = adopted(name, version, folder)
    found = [v for v in vars(local).values() if isinstance(v, type) and ARM_ATTR in v.__dict__] if local else []
    if found:
        cls, module, home, own = found[0], local, Path(local.__file__).parent, {}
    else:
        cls, own = _imported(folder)
        module, home = sys.modules.get(cls.__module__), folder
    named = cls.__dict__[ARM_ATTR].name
    if named != name:
        raise InvalidRequest(f"{name}@v{version}'s arm.py names its arm {named}: it was pushed under another name than "
                             "its class says")
    # from now on the robot's import of this version's files, or of a copy of them, is handed these modules
    share(name, version, folder, module, home, own)
    return RobotArm(name, version, sha, folder, cls(), module=module)
