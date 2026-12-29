# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The arm a robot is, run in the robot's own process: connect(policy, arm="name") runs the copy of that arm this machine
keeps - the one it downloaded, never changed by what is pushed after - and the robot's every observation and every
answer of its policy go through it.

In one sentence: load("my-panda-user") → this machine's copy of it, kept under the platform it came from and whose
the arm is (kept/<platform>/<scope>/my-panda-user.json: its package's sha256 and each file's) → there, its files the
same: made, nothing asked of the platform, no key, no network → not there: GET /v1/arms/my-panda-user says its newest
content (its sha256, where its package is, whose it is) → its package downloaded, checked by that sha256 and kept in
~/.cache/sequence-ai/arms/<sha256>/ → its arm.py imported and its @seq.arm class made with no arguments →
policy.observe(raw) sends arm.observation(raw), and policy.act() returns arm.action(<what the policy answered>, <the
raw it last observed>). pull() moves this machine to the newest; keep() - `sequence arm push` - to what it pushed.
load("./my_policy_user/arm") - a folder of this machine, written as a path (folder_of) → checked as `sequence arm
push` checks it → the package a push would make of it kept by its sha256, as a download is, and that copy made: no
key, nothing asked, nothing noted for a name → said once at the robot's line, its report {name, sha256, local: true}
(_local).

WHY on the robot and from the platform alone: the arm is the robot's half - a new robot is a new arm, and its policy is
never deployed again for it - and an arm by its name is the one pushed under that name, never a class this machine
happens to have by that name, which would run other code on another robot.
WHY a machine keeps its copy: a robot keeps doing what it did until its owner moves it (pull, or a push from it), not
because someone pushed somewhere else; and a robot of `sequence serve` connects with no account and no network.
WHY each copy under its platform and its owner: the platform's arm and an account's, two accounts' arms of one name,
dev's and production's are different code, and a machine may run any of them.
WHY nothing caught: what an arm's own code raises is the robot's to see, where it called.
WHY a folder of this machine too: `sequence init` writes a template's arm beside its policy, and its robot's owner
changes a calibration number in it and runs it with no push between.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import urljoin, urlsplit

from ..errors import (
    AuthError,
    InternalError,
    InvalidRequest,
    MissingPackage,
    NotFound,
    PermissionDenied,
    SequencesError,
    from_response,
)

__all__ = ["REF", "Kept", "RobotArm", "cache_dir", "folder_of", "keep", "load", "parse", "pull", "read_ref"]

# An arm as a robot names it: its name - lowercase letters, digits and dashes, 2 to 40, never a dash first, as the
# platform's arms are named.
REF = re.compile(r"[a-z0-9][a-z0-9-]{1,39}")
# A package's sha256 as the platform says it: it names a folder here, so nothing else is taken - never a path.
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Whose an arm is, as the platform says it ("platform", or "account-" and 20 hex) or as this machine marks an account's
# arm a gateway that says none answered ("key-" and 16 hex of the key's sha256): it names a folder here, so nothing
# else.
_SCOPE = re.compile(r"platform|account-[0-9a-f]{20}|key-[0-9a-f]{16}")
# A platform's address as it names a folder: its host and port, nothing else.
_ENV = re.compile(r"[a-z0-9][a-z0-9._-]{0,252}")
# The most bytes one package is downloaded to where the platform says no size: past it the download stops.
_MOST_BYTES = 1 << 30
# How long the package's download may go without a byte, in seconds.
_READ_S = 120.0
# Redirects followed to a package's bytes: the platform's own arms are served from where its templates are.
_REDIRECTS = 5


def parse(ref: Any) -> str:
    """The arm `ref` names - "my-panda-user" - or InvalidRequest, before any request: an arm is named by a string, its
    name alone."""
    if not isinstance(ref, str):
        raise InvalidRequest(f"arm= names an arm by its name, a string - 'my-panda-user' - not {type(ref).__name__}")
    if REF.fullmatch(ref):
        return ref
    if ":" in ref:
        # A pair's name of sequence-ai 0.70.0 and before, "<id>:2" - one arm twice, which the docs of then taught:
        # refused as any other name is, but saying what took its place, since the rule for a name alone left a robot
        # with two arms nothing to do next. Any robot is one URDF, so two arms are one arm of the robot's own.
        raise InvalidRequest(f"arm={ref!r}: a pair's name, <id>:2, is gone since sequence-ai 0.71.0 - any robot is "
                             "one URDF: two arms are two in its robot_description. A robot with two arms is one arm, "
                             "its URDF holding both: push its folder (sequence arm push <folder>) and connect with "
                             "its name, arm=\"<its name>\"")
    head = ref.split("@", 1)[0]
    alone = f": arm={head!r}" if REF.fullmatch(head) else ""
    raise InvalidRequest(f"arm={ref!r}: an arm is named by its name alone - lowercase letters, digits and dashes, 2 to "
                         f"40 of them, never a dash first{alone}")


def folder_of(ref: Any) -> Optional[Path]:
    """The folder of this machine `ref` is written as, made absolute - an os.PathLike, or a string holding a "/" (or
    this system's own separator) or with a "." or "~" first, which no arm's name holds (REF) - else None: a name's.
    WHY marked and never guessed: a bare "arm" stays a name of the platform's even where a folder of that name is
    here, so the same line runs the same arm on every machine; a backslash marks a path only where it separates one."""
    if isinstance(ref, os.PathLike):
        written = os.fsdecode(os.fspath(ref))
    elif isinstance(ref, str) and ("/" in ref or os.sep in ref or ref.startswith((".", "~"))):
        written = ref
    else:
        return None
    return Path(os.path.abspath(os.path.expanduser(written)))


def read_ref(ref: Any) -> Union[str, Path]:
    """What connect(arm=ref) names, read before anything is asked: the folder it is written as (folder_of), else the
    arm's name (parse). InvalidRequest for anything else - a class or an object of one said apart: an arm runs from its
    folder, which is checked and whose sha256 its report says, never from a class handed over."""
    folder = folder_of(ref)
    if folder is not None:
        return folder
    if isinstance(ref, str):
        return parse(ref)
    what = f"the class {ref.__name__}" if isinstance(ref, type) else f"a {type(ref).__name__}"
    raise InvalidRequest(f"arm= takes an arm's name - 'my-panda-user' - or its folder, written as a path - "
                         f"'./my_policy_user/arm' -, not {what}: an arm runs from its folder, checked and its sha256 "
                         "said, never from a class or an object handed over")


def cache_dir() -> Path:
    """Where a robot keeps the arm packages it downloaded, each in a folder named by its sha256, and which of them it
    runs (kept/): ~/.cache/sequence-ai/arms, beside the SDK's weights, templates and compile caches."""
    return Path.home() / ".cache" / "sequence-ai" / "arms"


def _env(base_url: Optional[str]) -> str:
    """The platform an arm comes from, as it names the folder its copies are kept under: its address's host and port
    (api.generalsequences.com, a dev gateway's own) - so dev's and production's copies never mix."""
    from .._core.transport import DEFAULT_BASE_URL

    base = (base_url or os.environ.get("SEQUENCES_BASE_URL") or DEFAULT_BASE_URL).strip()
    host = (urlsplit(base).netloc or base).lower().replace(":", "_")
    return host if _ENV.fullmatch(host) else hashlib.sha256(host.encode()).hexdigest()[:32]


def _kept_dir(env: str) -> Path:
    return cache_dir() / "kept" / env


def _record(env: str, scope: str, name: str) -> Path:
    """Where the copy of `name` this machine runs, from the platform `env`, whose `scope` says, is noted."""
    return _kept_dir(env) / scope / f"{name}.json"


def _files(folder: Path) -> Dict[str, str]:
    """Each file a package of `folder` holds (package.files_of: no caches, no compiled Python), by its path, with the
    sha256 of its bytes."""
    from .package import files_of

    return {rel: hashlib.sha256((folder / rel).read_bytes()).hexdigest() for rel in files_of(folder)}


def _write(path: Path, said: Any) -> None:
    """`said` as JSON at `path`, written whole or not at all (one rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(said, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _note(env: str, scope: str, name: str, sha: str, folder: Path) -> None:
    """The copy of `name` this machine runs from now on: the package `sha` kept in `folder`, each file's sha256 with it.
    Called once the folder is that package's: just unpacked from bytes of that sha256, or checked to be."""
    _write(_record(env, scope, name), {"name": name, "sha256": sha, "scope": scope, "files": _files(folder)})


def _noted_copy(env: str, scope: str, name: str) -> Optional[Tuple[str, Path, Dict[str, str]]]:
    """(sha256, folder, files) of the copy of `name` this machine keeps under `scope` from `env`, as its note says them,
    whatever is in the folder now; None where it keeps none."""
    try:
        said = json.loads(_record(env, scope, name).read_text())
    except (OSError, ValueError):
        return None
    sha = said.get("sha256") if isinstance(said, dict) else None
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha) or not isinstance(said.get("files"), dict):
        return None
    return sha, cache_dir() / sha, said["files"]


def _copy(env: str, scope: str, name: str) -> Optional[Tuple[str, Path]]:
    """(sha256, folder) of the copy of `name` this machine keeps under `scope` from `env`, its files those its note
    names, each with its sha256 - else None: none kept, or one whose files changed, which is never run."""
    sha, folder, files = _noted_copy(env, scope, name) or (None, None, None)
    if sha is None:
        return None
    try:
        same = folder.is_dir() and _files(folder) == files
    except (OSError, ValueError):
        same = False
    return (sha, folder) if same else None


# How many times what was changed in an arm's copy is kept, the newest: an arm that writes into its own folder changes
# it at each run, and must not fill its robot's disk.
_CHANGES_KEPT = 20


def _made_again(name: str, sha: str, data: bytes, folder: Path, to_run: str) -> None:
    """The package `sha` (`data`) unpacked in `folder`, in place of a copy of it that is not whole. What was changed or
    added in there by hand - a calibration.json beside arm.py, an arm.py opened from a traceback - is moved to
    changed/<name>/<when> beside the copies first, and said with `to_run`, how its owner runs it.
    WHY not run where it is: a robot reports the content it runs, which is what was pushed."""
    from .._core.warn import warn
    from .package import not_of, sums, unpack

    mine = not_of(folder, sums(data, sha)) if folder.is_dir() else []
    if mine:
        kept = cache_dir() / "changed" / name / time.strftime("%Y%m%d-%H%M%S")
        for rel in mine:
            (kept / rel).parent.mkdir(parents=True, exist_ok=True)
            # gone where another robot's program here, connecting at the same moment, moved it first
            with contextlib.suppress(FileNotFoundError):
                os.replace(folder / rel, kept / rel)
        for old in sorted(kept.parent.iterdir())[:-_CHANGES_KEPT]:
            shutil.rmtree(old, ignore_errors=True)
        warn(f"arm {name}: {_listed(mine)} changed in {folder}, this machine's copy of it, and a changed copy is never "
             f"run. What was changed is kept in {kept}. To run it, {to_run}")
    shutil.rmtree(folder, ignore_errors=True)
    unpack(data, sha, folder)


def _say_changed(exc: SequencesError, env: str, name: str, scopes: Set[Optional[str]]) -> None:
    """`exc`, why arm `name` could not be downloaded, said with what keeps the copy this machine has of it, under one of
    `scopes`, from running: the files changed in it by hand."""
    from .package import not_of

    for scope in filter(None, scopes):
        _, folder, files = _noted_copy(env, scope, name) or ("", None, {})
        mine = not_of(folder, files) if folder is not None and folder.is_dir() else []
        if mine:
            said = (f"{_listed(mine)} changed in {folder}, this machine's copy of it, and a changed copy is never run: "
                    f"undo that, or {_own_folder(name, scope == 'platform')}")
            exc.hint = f"{said}; {exc.hint}" if exc.hint else said
            return


def _listed(files: List[str]) -> str:
    """"a", "a and b", "a, b and 3 more"."""
    said = files if len(files) <= 3 else files[:2] + [f"{len(files) - 2} more"]
    return " and ".join(filter(None, (", ".join(said[:-1]), said[-1])))


def _own_folder(name: str, official: bool) -> str:
    """How an owner runs an arm `name` with files of their own, `official` one of the platform's."""
    if official:
        own = f"my_{name.replace('-', '_')}_user"
        return f"`sequence init {name} {own}`, put it there and connect with arm=\"./{own}\""
    return "put it in the folder the arm is pushed from and push that, or connect with the folder: arm=\"./my_arm\""


def _held(env: str, name: str) -> List[str]:
    """The scopes this machine keeps a copy of `name` under, from `env`."""
    where = _kept_dir(env)
    if not where.is_dir():
        return []
    return sorted(d.name for d in where.iterdir() if _SCOPE.fullmatch(d.name) and (d / f"{name}.json").is_file())


def _mark(key: str) -> str:
    """A key as this machine marks it, never the key: "key-" and 16 hex of its sha256."""
    return "key-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def _scope_of(env: str, key: str) -> Optional[str]:
    """Whose arms `key` reads from `env`, as the platform said it to this machine before (_remember); None where it has
    not."""
    try:
        said = json.loads((_kept_dir(env) / "keys.json").read_text())
    except (OSError, ValueError):
        return None
    scope = said.get(_mark(key)) if isinstance(said, dict) else None
    return scope if isinstance(scope, str) and _SCOPE.fullmatch(scope) else None


def _remember(env: str, key: str, scope: str) -> None:
    """`key` reads the arms of `scope` from `env`: what a later connect with it finds its copies by, with nothing
    asked. The copies kept by the key's own mark - a gateway of before said no scope - are that account's from then on,
    kept under its scope where it keeps none of that name, so one account's arm is never kept as two."""
    path = _kept_dir(env) / "keys.json"
    try:
        said = json.loads(path.read_text())
    except (OSError, ValueError):
        said = {}
    if not isinstance(said, dict) or said.get(_mark(key)) == scope:
        return
    _write(path, {**said, _mark(key): scope})
    marked = _kept_dir(env) / _mark(key)
    if scope == _mark(key) or not marked.is_dir():
        return
    for record in marked.glob("*.json"):
        moved = _record(env, scope, record.stem)
        if not moved.exists():
            try:
                _write(moved, {**json.loads(record.read_text()), "scope": scope})
            except (OSError, ValueError):
                continue
        record.unlink(missing_ok=True)
    shutil.rmtree(marked, ignore_errors=True)


def _keyless(env: str, name: str) -> Optional[str]:
    """The scope a robot with no key runs `name` from: the platform's own copy, else the one account's this machine
    keeps it for (a robot that downloaded it once with a key runs with none after); InvalidRequest where it keeps it for
    more than one account, which no key says; None where it keeps none."""
    held = _held(env, name)
    if "platform" in held:
        return "platform"
    accounts = [s for s in held if s != "platform"]
    if len(accounts) > 1:
        raise InvalidRequest(f"arm={name!r}: this machine keeps arm {name!r} for more than one account - set "
                             "SEQUENCES_API_KEY (or pass api_key=) to say whose to run")
    return accounts[0] if accounts else None


def _whole(folder: Path, sha: str) -> bool:
    """Whether `folder`, kept under the name `sha`, holds that package's files as they were: noted file by file under
    any arm, or packed again to the same sha256 (package.pack makes the same bytes of the same files)."""
    from .package import pack

    if not folder.is_dir():
        return False
    try:
        for record in (cache_dir() / "kept").glob("*/*/*.json"):
            said = json.loads(record.read_text())
            if isinstance(said, dict) and said.get("sha256") == sha:
                return _files(folder) == said.get("files")
        return pack(folder)[1] == sha
    except (OSError, ValueError):
        return False


# The reasons the platform gives a name it has no arm by (its details' "reason"): asked with no key, none of its own
# arms; asked with one, none of the account's either.
_NOT_THE_PLATFORMS = "arm_needs_key"
NO_ARM = (_NOT_THE_PLATFORMS, "unknown_arm")
_LISTED = "`sequence arm ls` lists them all"
# What a robot with no key is told of its account's own arm, by what was asked (no_arm's `doing`): what the key is set
# for, and the hint where no name is close.
_WITH_KEY = {
    "connect": ("for its first download: this machine keeps it then, and its robots run it with no key and no network",
                "set SEQUENCES_API_KEY once, connect, and connect after it with no key"),
    "train": ("for its first download: this machine keeps it then", "set SEQUENCES_API_KEY, then train again"),
    "pull": ("to pull it", "set SEQUENCES_API_KEY, then pull it again"),
    "show": ("to show it", "set SEQUENCES_API_KEY, then show it again")}


def kept_of(sha: Any) -> Optional[Path]:
    """The folder of the package `sha` where this machine keeps it as it was - to run it again: arm= and --arm take a
    folder - else None. `sha` is what a file said: never a path."""
    folder = cache_dir() / sha if isinstance(sha, str) and _SHA256.fullmatch(sha) else None
    return folder if folder is not None and _whole(folder, sha) else None


def _platform_arms(get: Callable[[str], Any]) -> list:
    """The names of the arms a robot may be handed (GET /v1/arms, read by `get`): with no key the platform's own alone,
    and with a key its account's beside them - for a "did you mean" only, never to refuse a name: an arm the platform
    adds after this SDK is one it hands all the same. Empty when they cannot be read: no suggestion then."""
    try:
        said = get("/v1/arms")
    except Exception:  # noqa: BLE001 - a suggestion that cannot be had is no error of the robot's
        return []
    arms = said.get("arms") if isinstance(said, dict) else None
    # each listed arm by its name, as GET /v1/arms says it
    return [a["name"] for a in arms or [] if isinstance(a, dict) and isinstance(a.get("name"), str)]


def no_arm(name: str, exc: Exception, get: Callable[[str], Any], doing: str) -> SequencesError:
    """What is told of an arm the platform did not hand over, the same words wherever its name was typed - `doing`:
    "connect" (connect(arm=)), "train" (`sequence train --arm`), "pull", "show" (`sequence arm <doing>`). First what is
    wrong with the name: where the platform said it has no arm by it (NO_ARM), the closest of the names its refusal
    lists, else of those `get` lists (_platform_arms), as "did you mean" - a typo is the likelier cause -, and `sequence
    arm ls`, which lists them all.
    Asked with no key, then the key: an arm of the account's is read with it - by a robot once, kept on this machine
    then. The platform's status, request id and reason go with it.
    A NotFound where the platform has no arm by the name, asked with a key or with none: no key makes one; an AuthError
    for any other refusal of a request with no key."""
    import difflib

    said = getattr(exc, "message", None) or str(exc)
    details = getattr(exc, "details", None) or {}
    given = {"status": getattr(exc, "status", None), "request_id": getattr(exc, "request_id", None), "details": details}
    none = details.get("reason") in NO_ARM
    names: list = []
    if none:
        # the refusal's own first: a key that runs policies alone, as a robot's often does, is refused the list
        listed = details.get("arms")
        names = listed if isinstance(listed, list) else _platform_arms(get)
    # the closest names, as a mistyped command's are found (seq/cli_parser.py _meant) - never the name refused, which a
    # list read after the refusal may hold
    close = difflib.get_close_matches(name, [n for n in names if isinstance(n, str) and n != name], n=2, cutoff=0.6)
    meant = f" - did you mean {' or '.join(f'arm={m!r}' for m in close)}?" if close else ""
    if isinstance(exc, NotFound):                           # asked with a key: the platform's own words list the names
        return NotFound(f"arm={name!r} is none of your account's arms or the platform's{meant}" if meant else said,
                        hint=_LISTED, **given)
    lead = (f"arm={name!r} is not one of the platform's arms{meant or ' (`sequence arm ls` lists them).'}" if none else
            f"arm={name!r}: the platform did not hand this arm to a robot with no key ({said}).")
    # how the key fixes it, in the words it always had: code and docs that quote them still find them
    then, again = _WITH_KEY[doing]
    # a NotFound's own code too (not_found): `sequence`'s exit code is the code's row, 4 as with a key, where the
    # platform's unauthenticated made it 3 - the status stays the platform's
    said_as, code = (NotFound, None) if none else (AuthError, getattr(exc, "code", None))
    return said_as(f"{lead} With no key a robot is handed the platform's own arms alone, and an arm of your account's "
                   f"is read with its key: set SEQUENCES_API_KEY (or pass api_key=) {then}",
                   code=code, retryable=False, hint=_LISTED if meant else again, **given)


class RobotArm:
    """The arm this robot is, loaded on the robot: `name` and `sha256` - its package's, as its connect's report carries
    them (`said`) - its folder here, the module of its arm.py it runs (`module`, whose classes are the ones it raises)
    and its @seq.arm class made with no arguments, whose observation and action the robot's Policy calls. What they
    raise is raised to the robot's code as they raised it."""

    def __init__(self, name: str, sha256: str, folder: Path, instance: Any, module: Any = None,
                 local: Optional[Path] = None, official: bool = False) -> None:
        self.name = name
        self.sha256 = sha256
        self.folder = folder
        self.instance = instance
        # the folder of this machine it was made from, as that folder was at its connect (connect(arm="./...")): None
        # for an arm by its name
        self.local = local
        # whether it is one of the platform's own arms, not an account's
        self.official = official
        # the module of arm.py this robot runs: the classes it raises are its own - the ones the robot's code imports
        # of a copy of it, byte for byte (sequence_ai.arms.shared)
        self.module = module if module is not None else sys.modules.get(type(instance).__module__)

    @property
    def said(self) -> Dict[str, Any]:
        """{"name", "sha256"}, and "local": true for a folder of this machine (never its path): which arm ran, as a
        connect's report says it - for finding out later, never checked against anything."""
        return {"name": self.name, "sha256": self.sha256, **({"local": True} if self.local is not None else {})}

    def observation(self, raw: Any) -> Any:
        """What the robot observed, `raw`, as its policy takes it: the arm's observation(raw), as it returned it."""
        return self.instance.observation(raw)

    def action(self, native: Any, state: Any) -> Any:
        """What the policy answered, `native`, as the robot's command: the arm's action(native, state), `state` the raw
        observation the robot last handed its episode (None where it handed none)."""
        return self.instance.action(native, state)

    @property
    def guarded(self) -> bool:
        """Whether its arm.py lists guards: rules each step is held to (urdf_arm.py's UrdfArm.guards)."""
        return bool(getattr(self.instance, "guards", None))

    @property
    def checks(self) -> bool:
        """Whether its class holds a step to its guards as the robot sends it: checked(step, state, episode=...), which
        urdf_arm.py's UrdfArm has from sequence-ai 0.73.0."""
        return callable(getattr(self.instance, "checked", None))

    def checked(self, step: Any, state: Any, episode: Any = None) -> Any:
        """One step as the robot sends it, `step`: the arm's checked(step, state, episode=episode), `state` the raw
        observation the robot last handed `episode` - its guards from the step it wrote before in that episode."""
        return self.instance.checked(step, state, episode=episode)

    def __repr__(self) -> str:
        where = f", local='{self.local}'" if self.local is not None else ""
        return f"RobotArm('{self.name}', sha256='{self.sha256[:12]}'{where})"


class Kept:
    """The copy of an arm this machine runs from now on, as pull() and keep() leave it: its `name`, its package's
    `sha256` and the `folder` it is kept in; `was`, the sha256 of the copy it ran before (None where it kept none)."""

    def __init__(self, name: str, sha256: str, folder: Path, was: Optional[str] = None) -> None:
        self.name, self.sha256, self.folder, self.was = name, sha256, folder, was

    def __repr__(self) -> str:
        return f"Kept('{self.name}', sha256='{self.sha256[:12]}')"


def _key(api_key: Optional[str]) -> Optional[str]:
    """The account's key a robot's arm is read with: the one given, else $SEQUENCES_API_KEY - never a sign-in, as a
    robot's calls never are (sequence_ai._core.transport.Transport) - and read as they read it (account_key)."""
    from .._core.transport import account_key

    return account_key(api_key)


@contextlib.contextmanager
def _ask(at: str, headers: dict, timeout: Any) -> Any:
    """GET `at`, its answer streamed, not followed where it redirects (_download follows each itself): through the proxy
    its address has, by the package's one rule (proxy.client) - each redirect's address finding its own way."""
    from .._core import proxy

    with proxy.client(timeout=timeout, follow_redirects=False) as asking, \
            asking.stream("GET", at, headers=headers) as answer:
        yield answer


def _download(base: str, key: Optional[str], url: str, size: Optional[int], timeout_s: Optional[float]) -> bytes:
    """The package at `url` - a path on the platform's address `base`, or an address of its own - read whole: at most
    `size` bytes (the version's size as the platform says it), the download stopped past it. Redirects followed -
    never from https down to http - the key sent to the platform's own host alone, never to where it redirects. The
    platform's refusal is its typed error."""
    import httpx

    from .._core.transport import _version, error_text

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
            with _ask(at, headers, timeout) as r:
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
                    # past the size the platform said: never read to the end of whatever answered. No address raised
                    # (it is the platform's storage), nor a push as the remedy: the same folder is the same version
                    if len(got) > most and most != size:
                        raise InternalError(f"the arm package is more than {most} bytes, the most read of one whose "
                                            "size the platform does not say: not read on",
                                            hint="report this error to General Sequences")
                    if len(got) > most:
                        raise InternalError(f"the arm package is more than the {most} bytes the platform recorded for "
                                            "this version: it is not the package that was pushed, and is not read on",
                                            hint="report this error to General Sequences")
                return bytes(got)
        except httpx.TransportError as exc:
            raise InternalError(f"the arm package could not be downloaded: {error_text(exc)}") from exc
    raise InternalError(f"the arm package was redirected more than {_REDIRECTS} times: not read on")


def _said_of(said: Any, name: str) -> Tuple[str, str, Optional[int], Optional[str], Any]:
    """(sha256, package_url, bytes, scope, owner) of the platform's answer for `name`, each read at this boundary - the
    sha256 64 lowercase hex, the scope where it says one (a gateway of before says none) - InternalError where the
    answer is not one, and InvalidRequest where the arm has no package, as one pushed before arm packages."""
    if not isinstance(said, dict) or said.get("name", name) != name:
        raise InternalError(f"the platform's answer for arm {name} is not that arm's")
    sha = said.get("sha256")
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise InternalError(f"the platform answered arm {name} with no sha256 of its package")
    url = said.get("package_url")
    if url is None:
        raise InvalidRequest(f"arm {name} has no files to download - it was pushed before an arm was a folder of its "
                             "own: push its folder again (sequence arm push <folder>)")
    if not isinstance(url, str) or not url:
        raise InternalError(f"the platform answered arm {name} with no address of its package")
    size = said.get("bytes")
    scope = said.get("scope")
    scope = scope if isinstance(scope, str) and _SCOPE.fullmatch(scope) and not scope.startswith("key-") else None
    return sha, url, size if isinstance(size, int) and not isinstance(size, bool) else None, scope, said.get("owner")


def _unreached(exc: BaseException) -> bool:
    """Whether a request to the platform found nothing answering - no network, an address nothing listens at - rather
    than an answer."""
    import httpx

    cause: Optional[BaseException] = exc
    for _ in range(8):
        if cause is None:
            return False
        if isinstance(cause, httpx.TransportError):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _newest(ref: str, name: str, key: Optional[str], base_url: Optional[str], timeout_s: Optional[float],
            env: str, doing: str = "connect") -> Tuple[str, Path, str]:
    """(sha256, folder, scope) of the newest content of `name` the platform holds for this robot - asked with its key
    where there is one, with none otherwise, the platform answering its own arms alone - its package downloaded and
    checked by its sha256 where this machine keeps no whole copy of it. Nothing noted: the caller says which copy
    runs."""
    from .._core.names import segment
    from .._core.transport import Transport

    transport = Transport(api_key=key, base_url=base_url, timeout_s=timeout_s, require_key=False)
    try:
        try:
            said = transport.get(f"/v1/arms/{segment(name, 'arm')}")
        except (AuthError, PermissionDenied) as exc:
            if key:
                raise
            raise no_arm(name, exc, transport.get, doing) from exc
        except NotFound as exc:
            # a 404 that is not of the arm's name, an address that is no platform's: as it came
            if (exc.details or {}).get("reason") not in NO_ARM:
                raise
            raise no_arm(name, exc, transport.get, doing) from exc
        sha, url, size, scope, owner = _said_of(said, name)
        # none said, a gateway of before: the platform's own, else the key's account as the platform said it to this
        # machine before, else the key's mark
        scope = scope or ("platform" if owner == "platform" or not key else _scope_of(env, key) or _mark(key))
        folder = cache_dir() / sha
        # a folder named by its sha256 is used where its files are still that package's; one changed since is
        # downloaded again in its place - only once the download is checked, never run in between
        if not _whole(folder, sha):
            data = _download(transport.base_url, key, url, size, timeout_s)
            if hashlib.sha256(data).hexdigest() != sha:
                raise InternalError("the arm package's bytes differ from those the platform recorded for this version: "
                                    "it is not the package that was pushed, and is not unpacked",
                                    hint="report this error to General Sequences")
            _made_again(name, sha, data, folder, _own_folder(name, scope == "platform"))
        return sha, folder, scope
    finally:
        transport.close()


def load(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
         timeout_s: Optional[float] = None, doing: str = "connect") -> RobotArm:
    """The arm `ref` names - "name" - as this machine runs it, made: the copy it keeps of it, from the platform
    `base_url` names and whose the arm is - the robot's key's account's first, then the platform's own; with no key, the
    platform's own, else the one account's it keeps it for - its files the same as when it was kept: nothing asked of
    the platform, no key, no network. Else its newest content, asked of the platform (_newest), downloaded, checked and
    kept for every connect after. Its arm.py imported and its one @seq.arm class - whose name must be `name` - made
    with no arguments. Called once a connect(), and once a `sequence train --arm` (`doing`: "train").
    Raises InvalidRequest for a name that is no arm's before anything is asked, and where this machine keeps the arm
    for more than one account and no key says whose; MissingPackage on Python 3.9, where an arm's arm.py cannot import
    seq; NotFound for an arm the platform does not have - with no key, any name that is none of the platform's own
    arms, an account's arm before its first download with its key among them; AuthError where the platform refuses a
    robot with no key otherwise; the platform's other errors, InternalError where the package is not the bytes its
    sha256 says among them; SeqAuthoringError where its arm.py does not import or names another arm; and whatever its
    class raises as it is made.
    A folder of this machine, written as a path (folder_of), is run as it is at this connect (_local): InvalidRequest
    where it is no folder - never taken for a name - and SeqAuthoringError where the push's check refuses it."""
    named = read_ref(ref)
    # an arm's arm.py imports seq, the authoring half, which installs on Python 3.10 and later alone: said before
    # anything is downloaded, as a 3.9 robot's other platform features say it
    if sys.version_info < (3, 10):
        raise MissingPackage(f"arm={ref!r} runs the arm's own code on this machine, and an arm imports seq, which "
                             f"needs Python 3.10 or later (this is {sys.version_info[0]}.{sys.version_info[1]})",
                             hint="run the robot on Python 3.10 or later: pip install -U sequence-ai there")
    if isinstance(named, Path):
        return _local(ref, named, doing)
    name = named
    env, key = _env(base_url), _key(api_key)
    known = _scope_of(env, key) if key else _keyless(env, name)
    # the copy this machine keeps: its key's account's, then the platform's own - with no key, the one _keyless says
    for scope in ([known, "platform"] if key and known else [] if key else [known]):
        kept = _copy(env, scope, name) if scope else None
        if kept is not None:
            return _made(name, *kept, official=scope == "platform")
    try:
        sha, folder, scope = _newest(ref, name, key, base_url, timeout_s, env, doing)
    except SequencesError as exc:
        # a key this machine has not seen, and a platform that does not answer: the copy a robot with no key runs here
        scope = _keyless(env, name) if key and not known and _unreached(exc) else None
        kept = _copy(env, scope, name) if scope else None
        if kept is None:
            _say_changed(exc, env, name, {known, scope, "platform"})
            raise
        return _made(name, *kept, official=scope == "platform")
    if key and scope != "platform":
        _remember(env, key, scope)
    # a copy this machine keeps under that scope (a key it had not seen, of an account it keeps the arm for): that
    # copy runs, never the newest in its place
    kept = _copy(env, scope, name)
    if kept is None:
        _note(env, scope, name, sha, folder)
        kept = sha, folder
    return _made(name, *kept, official=scope == "platform")


def pull(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
         timeout_s: Optional[float] = None) -> Kept:
    """This machine moved to the newest content of the arm `ref` names: asked of the platform (with the key where there
    is one, the platform's own arms with none), downloaded and checked, and kept as the copy every connect here runs
    from now on - the one it ran before left as it is until then. Runs nothing of the arm: `sequence arm pull <name>`.
    Raises as load() asks the platform."""
    name = parse(ref)
    env, key = _env(base_url), _key(api_key)
    sha, folder, scope = _newest(ref, name, key, base_url, timeout_s, env, "pull")
    if key and scope != "platform":
        _remember(env, key, scope)
    was = _copy(env, scope, name)
    _note(env, scope, name, sha, folder)
    return Kept(name, sha, folder, was=was[0] if was else None)


def keep(ref: Any, data: bytes, sha256: str, *, scope: Optional[str], api_key: Optional[str] = None,
         base_url: Optional[str] = None) -> Kept:
    """This machine moved to the package `data` (`sha256`) of the arm `ref` names, whose `scope` the platform said -
    None where it said none, a gateway of before: the key's account as the platform said it before, else the key's
    mark, as load() keeps what such a gateway hands it - checked by its sha256, unpacked and kept as the copy every
    connect here runs from now on: what `sequence arm push` calls once the platform holds what it pushed, so the
    machine it was pushed from runs it next. ValueError where the bytes are not `sha256`'s, the scope is none the
    platform says, or it is None and there is no key to mark."""
    name = parse(ref)
    env, key = _env(base_url), _key(api_key)
    if scope is None and key:
        scope = _scope_of(env, key) or _mark(key)        # as _newest reads a gateway of before
    if not isinstance(scope, str) or not _SCOPE.fullmatch(scope):
        raise ValueError(f"{scope!r} is no scope the platform says of an arm" if scope is not None else
                         "no scope said and no key to keep the arm by")
    folder = cache_dir() / sha256
    if not _whole(folder, sha256):
        _made_again(name, sha256, data, folder, _own_folder(name, scope == "platform"))
    if key and scope != "platform":
        _remember(env, key, scope)
    was = _copy(env, scope, name)
    _note(env, scope, name, sha256, folder)
    return Kept(name, sha256, folder, was=was[0] if was else None)


def drop(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> Optional[str]:
    """This machine's copy of the arm `ref` names, the key's account's from the platform `base_url` names, deleted: its
    note, and its files where no other copy kept here is of them - what `sequence arm rm` calls. Returns the sha256 of
    the copy deleted, None where this machine keeps none for that account. The platform's own copies are never
    deleted here."""
    name = parse(ref)
    env, key = _env(base_url), _key(api_key)
    if not key:
        return None
    gone = None
    for scope in _accounts(env, key):
        record = _record(env, scope, name)
        try:
            said = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        record.unlink(missing_ok=True)
        sha = said.get("sha256") if isinstance(said, dict) else None
        gone = sha if isinstance(sha, str) and _SHA256.fullmatch(sha) else gone
    if gone is not None and not any(_noted(r) == gone for r in (cache_dir() / "kept").glob("*/*/*.json")):
        shutil.rmtree(cache_dir() / gone, ignore_errors=True)
    return gone


def kept(ref: Any, *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> Optional[str]:
    """The sha256 of this machine's copy of the arm `ref` names, the key's account's from the platform `base_url` names;
    None where it keeps none, or there is no key. Deletes nothing: what `sequence arm rm` reads before it asks."""
    name = parse(ref)
    env, key = _env(base_url), _key(api_key)
    if not key:
        return None
    return next((sha for sha in (_noted(_record(env, s, name)) for s in sorted(_accounts(env, key))) if sha), None)


def _accounts(env: str, key: str) -> set:
    """The scopes this machine keeps `key`'s account's arms under from `env`: its account as the platform said it, and
    the key's own mark (a gateway of before) - never the platform's."""
    return {s for s in (_scope_of(env, key), _mark(key)) if s and s != "platform"}


def _noted(record: Path) -> Optional[str]:
    """The sha256 a copy's note says, None where it says none."""
    try:
        said = json.loads(record.read_text())
    except (OSError, ValueError):
        return None
    sha = said.get("sha256") if isinstance(said, dict) else None
    return sha if isinstance(sha, str) and _SHA256.fullmatch(sha) else None


def _local_copy(folder: Path, name: str) -> Tuple[str, Path]:
    """(sha256, folder) of the copy this machine keeps of the package of `folder`, arm `name`'s (package.pack): packed
    where no folder of the same files was before - each file's path, its bytes and whether its owner may run it, all
    that a package holds - or where the copy's files changed since.
    WHY known by its files: gzip of an arm's meshes takes seconds - 2.2 s of so101's 49 MB on a laptop, and twice that
    with the copy packed again to check it - where a robot may connect for every episode; reading them takes tens of
    ms."""
    from .package import files_of, pack

    files, runs = _files(folder), []
    for rel in files_of(folder):
        if os.stat(folder / rel).st_mode & stat.S_IXUSR:
            runs.append(rel)
    record = cache_dir() / "local" / (hashlib.sha256(json.dumps([files, runs]).encode()).hexdigest() + ".json")
    try:
        sha = json.loads(record.read_text())["sha256"]
        copy = cache_dir() / sha
        if _SHA256.fullmatch(sha) and copy.is_dir() and _files(copy) == files:
            return sha, copy
    except (OSError, ValueError, KeyError, TypeError):      # none noted, or a note that cannot be read: packed
        pass
    data, sha = pack(folder)
    copy = cache_dir() / sha
    if not _whole(copy, sha):
        _made_again(name, sha, data, copy, f"make the change in {folder}")
    if _files(copy) == files:                               # else one was saved as it was packed: known at no connect
        _write(record, {"sha256": sha})
    return sha, copy


def _local(ref: Any, folder: Path, doing: str) -> RobotArm:
    """connect(arm="./my_policy_user/arm"): the arm in `folder`, a folder of this machine, as it is at this connect -
    checked as `sequence arm push` checks it, every problem raised at once (SeqAuthoringError); the package a push would
    make of it kept by its sha256, as a download is (_local_copy), and that copy made (_made), so an edit after this
    connect runs at the next one, never mixed into this one. Nothing asked of the platform, no key, nothing noted as the
    copy a name runs. Said once at the robot's line as it connects; its report {name, sha256, local: true}
    (RobotArm.said).
    WHY a copy and not the folder itself: what the report says ran is what runs - a file the arm imports as it runs is
    read from the copy, never from the folder edited since."""
    from .._core.warn import warn
    from .check import _checked

    shown = os.fsdecode(os.fspath(ref)) if isinstance(ref, os.PathLike) else ref
    if not folder.is_dir():
        raise InvalidRequest(f"arm={shown!r}: {folder} is no folder - an arm written as a path is the folder its "
                             "arm.py is in, and one of the platform's is written by its name alone: "
                             "arm=\"my-panda-user\"")
    name = _checked(folder, to="run")[0].name
    sha, copy = _local_copy(folder, name)
    arm = _made(name, sha, copy, source=folder)
    # said without its sha256, so a folder is said once at a line however often it connects, as Python says a warning
    # (policy.arm.sha256 and the report say which content ran)
    if doing == "connect":
        warn(f"arm={shown!r}: running the local folder {folder} as it is at this connect, not an arm pushed to the "
             "platform")
    return arm


def _made(name: str, sha: str, folder: Path, source: Optional[Path] = None, official: bool = False) -> RobotArm:
    """The arm in `folder` - `name`, the package `sha` - imported and its @seq.arm class made with no arguments;
    `source`, the folder of this machine it was copied from at its connect (_local); `official`, one of the platform's
    own. InvalidRequest where its arm.py names another arm."""
    from seq.arm import ARM_ATTR

    from .check import _imported
    from .description import shapes_known
    from .handed_out import mended
    from .shared import adopted, share

    # the robot's own copy of this arm, imported before its connect, byte for byte: the arm, never imported again,
    # so the classes the robot's code imported are the ones it raises
    local = adopted(name, sha, folder)
    found = [v for v in vars(local).values() if isinstance(v, type) and ARM_ATTR in v.__dict__] if local else []
    if found:
        cls, module, home, own = mended(found[0]), local, Path(local.__file__).parent, {}
    else:
        cls, own = _imported(folder)
        module, home = sys.modules.get(cls.__module__), folder
    named = cls.__dict__[ARM_ATTR].name
    if named != name:
        raise InvalidRequest(f"arm {name}'s arm.py names its arm {named}: it was pushed under another name than its "
                             "class says")
    # from now on the robot's import of this arm's files, or of a copy of them, is handed these modules
    share(name, sha, folder, module, home, own)
    with shapes_known(official):
        made = cls()
    return RobotArm(name, sha, folder, made, module=module, local=source, official=official)
