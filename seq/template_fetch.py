"""
`sequence init` for the official templates: fetch one's code from the platform and unpack it into a directory.

In one sentence: `sequence init pi05-droid my_pi05_user` asks the platform for that template's code (GET
/v1/templates/{name}/code, no key needed) → unpacks the archive into ./my_pi05_user → writes the user's own
deployment name into its policy.py → `sequence deploy my_pi05_user` deploys it. The template repo is the source:
a new version there reaches users without an SDK release.

The platform is the only source: the SDK carries no copies of any template, so one that cannot be fetched is an error
that says why, never an older copy written instead.

A template has one version, the newest, so it is named by its name alone (template_name). With sequence-cloud
installed, `sequence init` says when this sequence-ai cannot deploy the version it wrote (deploy_check).
"""
from __future__ import annotations

import ast
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path

import httpx

from sequence_ai._core.transport import platform_address
from seq import untar
from seq.errors import raise_for, unreachable
from sequence_ai._core.mock_gate import is_mock
from sequence_ai._core.names import segment
from sequence_ai._core.printable import shell_word
from sequence_ai._core.transport import _version
from sequence_ai.errors import Conflict, Gone, InternalError, InvalidRequest, SequencesError



_NAMED = re.compile(r"([a-z0-9][a-z0-9-]*)(@[A-Za-z0-9][A-Za-z0-9._-]*)?")


_FOLDER_VERSION = re.compile(r"v[0-9]+")


_CHECK_TIMEOUT_S = 300.0


KINDS = ("policy",)
ENTRIES = {"policy": "policy.py"}


def lines_by_kind(rows: list[dict]) -> list[str]:
    """The templates of GET /v1/templates (its `data`), one heading per kind — policy, then any kind the platform
    names that this SDK does not know — each template's name on a line of its own: it has one version, the newest, which is
    not said. What `sequence init --list` prints."""
    kind_of = lambda r: r.get("kind") or "other"
    kinds = list(KINDS) + sorted({kind_of(r) for r in rows} - set(KINDS))
    out: list[str] = []
    for kind in kinds:
        mine = sorted((r for r in rows if kind_of(r) == kind), key=lambda r: r["name"])
        out.append(f"{kind} templates:")
        out += [f"  {r['name']}" for r in mine] or ["  (none)"]
    return out





DEPLOY_FILE = "deploy.toml"
_DEPLOY_KEYS = ("gpu", "cpu", "memory")


def deploy_items(dest: Path) -> dict:
    """The card and worker size the template at `dest` deploys with (DEPLOY_FILE's gpu, cpu, memory); {} where it names
    none, or the file cannot be read here (Python 3.10 without tomli)."""
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            return {}
    try:
        data = tomllib.loads((dest / DEPLOY_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return {k: data[k] for k in _DEPLOY_KEYS if k in data}


def deploy_flags(items: dict) -> list[str]:
    """deploy_items as `sequence deploy`'s flags: {"gpu": "L4", "cpu": 4} → ["--gpu", "L4", "--cpu", "4"]."""
    return [a for k in _DEPLOY_KEYS if k in items
            for a in (f"--{k}", f"{items[k]:g}" if isinstance(items[k], float) else str(items[k]))]


def weights_from_gs(dest: Path, entry: str) -> bool:
    """Whether the class in `entry` declares weights GS keeps (seq.Weights.template(...)): `sequence serve` downloads them
    with a General Sequences key. Read from the file's syntax, never by running it."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "template"
               and (getattr(n.func.value, "attr", None) or getattr(n.func.value, "id", None)) == "Weights"
               for n in ast.walk(_syntax(dest / entry)))


def takes_lerobots(dest: Path, entry: str) -> bool:
    """Whether the class in `entry` is deployed with a policy that LeRobot trained, as its LEROBOT_CHECKPOINT says
    (seq.lerobot_checkpoint). Read as weights_from_gs reads it."""
    return any(isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "LEROBOT_CHECKPOINT" for t in n.targets)
               for n in _syntax(dest / entry).body)


def _syntax(file: Path) -> ast.Module:
    """What `file` says; nothing where it cannot be read."""
    try:
        return ast.parse(file.read_text())
    except (OSError, SyntaxError, ValueError):
        return ast.Module(body=[], type_ignores=[])


def entry_of(dest: Path) -> str | None:
    """The entry file an unpacked template has: policy.py (None: it has none)."""
    return next((f for f in ENTRIES.values() if (dest / f).exists()), None)


def entry_name(dest: Path, entry: str) -> str | None:
    """The name `sequence deploy <dest> --name` picks the template's entry by, when its folder holds more than one class to
    deploy (seq.discover, reading its files); None when there is one, or none is found here."""
    from seq import discover

    found, _ = discover.find(discover.files_of(dest.resolve()))
    if len(found) < 2:
        return None
    return next((f.name for f in found if f.path == entry), None)


def names_a_template(spec: str) -> bool:
    """Whether `spec` reads as a template's name, one with an `@` and a word after it too: template_name refuses that."""
    return bool(_NAMED.fullmatch(spec or ""))


def template_name(spec: str, command: str, *after: str) -> str:
    """`spec`, where it is a template's name; InvalidRequest otherwise. A template has one version, the newest, and no
    channel, so NAME@vN (or NAME@stable) is refused - for what it is: a version asked for, which cannot be chosen, with
    the command that gets the template as its hint, the @ part dropped: `command` (init, serve, weights get: the one
    refused), the name, and what else it was given (`after`: init's directory and --no-source, weights get's --dir).
    The version the template has now is not said: no command shows an official version."""
    named = _NAMED.fullmatch(spec or "")
    if named and not named[2]:
        return spec
    if named:


        retry = " ".join([command, named[1], *map(shell_word, after)])
        raise InvalidRequest(f"{spec!r} asks for a version, and a template has only one, its newest: no other version "
                             "can be chosen", hint=f"drop {named[2]}: {retry}")

    raise InvalidRequest(f"{spec!r} is not a template's name", hint="sequence init --list names them, e.g. pi05-droid")


def _base(base_url: str | None) -> str:
    if is_mock(base_url or os.environ.get("SEQUENCES_BASE_URL")):
        raise InvalidRequest("official templates come from the platform; unset SEQUENCES_BASE_URL=mock")
    return platform_address(base_url)[0]


def _headers() -> dict[str, str]:
    """Which sequence-ai asks, as the SDK's own transport says it: the platform answers a `sequence init` of a template
    version this SDK is too old to read with the version it needs ("toy-policy v4 needs sequence-ai 0.34.17 or later:
    pip install -U sequence-ai"), not with files it would fail to import without saying why."""
    return {"User-Agent": f"sequence-ai-python/{_version()}"}


def list_remote(base_url: str | None = None) -> list[dict]:
    """The official templates, as GET /v1/templates lists them."""
    from seq._http import RetryReads

    base = _base(base_url)
    try:
        with httpx.Client(headers=_headers(), timeout=30, transport=RetryReads()) as client:
            r = client.get(f"{base}/v1/templates")
    except httpx.TransportError as exc:
        raise unreachable(base, exc) from None
    raise_for(r)
    return r.json()["data"]


def train_first(name: str, base_url: str | None = None) -> str | None:
    """What the platform says to do with template `name` where it is to be trained before it is served or deployed, the
    command that trains it at the end; None for any other, and where the platform does not answer now: the policy says so
    itself, as it answers its first act."""
    try:
        its = next((row.get("train_first") for row in list_remote(base_url) if row.get("name") == name), None)
    except SequencesError:
        return None
    return its and f"{its['said'].rstrip('.')}: {its['command']}"


def fetch(name: str, base_url: str | None = None) -> tuple[bytes, str] | None:
    """(archive bytes, version) of template `name` as the platform publishes it now; None when the platform has no such
    template."""
    from seq._http import RetryReads
    from sequence_ai._core.transport import another_sites

    base = _base(base_url)
    try:
        with httpx.Client(headers=_headers(), timeout=60, transport=RetryReads()) as client:
            r = client.get(f"{base}/v1/templates/{segment(name)}/code")
    except httpx.TransportError as exc:
        raise unreachable(base, exc) from None
    if r.status_code == 404:
        detail = (r.json() if r.headers.get("content-type", "").startswith("application/json") else {}).get("detail", "")
        if "no template" in str(detail):
            another_sites(r)
            return None
    raise_for(r)
    version = r.headers.get("X-Template-Version")
    if not version:
        raise InternalError(f"the platform sent {name}'s code without saying which version it is")
    if not _FOLDER_VERSION.fullmatch(version):
        raise InternalError(f"the platform sent {name}'s code as version {version[:40]!r}, which is not v<N>")
    return r.content, version


def weights_of(name: str, base_url: str | None = None) -> dict[str | None, str]:
    """Where each of template `name`'s weights is - {its name, None for weights with no name: its template:// or hf://
    URI} - in the version of it `fetch` gives this sequence-ai: the deploy request of that version says what its class
    declares, and the class's own packages need not be here to read it. {} for a template with none. A name the platform
    gives no code of may still be one of weights it keeps - a template taken off, which who copied it before serves on;
    a part of another's -: those of that name, or the platform's own refusal as they are asked for."""
    from sequence_ai.base.contract.templates import TEMPLATE_SCHEME

    from seq._http import RetryReads

    try:
        got = fetch(name, base_url)
    except Gone:
        got = None
    if got is None:
        return {None: TEMPLATE_SCHEME + name}
    base = _base(base_url)
    try:
        with httpx.Client(headers=_headers(), timeout=60, transport=RetryReads()) as client:
            r = client.get(f"{base}/v1/templates/{segment(name)}/request", params={"ref": got[1]})
    except httpx.TransportError as exc:
        raise unreachable(base, exc) from None
    raise_for(r)
    asks = r.json()
    own = {asks.get("weights_name"): asks["weights"]} if asks.get("weights") else {}
    return {part: ref["uri"] for part, ref in {**own, **(asks.get("extra_weights") or {})}.items()}


@contextlib.contextmanager
def source_stream(name: str, version: str, upstream: str, base_url: str | None = None):
    """The official package of one large upstream a template version installs (third_party/SOURCES.json), streamed:
    GET /v1/templates/{name}/source answers with where the platform keeps it, and the download follows there (no key;
    the platform's address for it is never printed)."""
    from sequence_ai._core import proxy

    base = _base(base_url)
    try:


        with proxy.client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=300.0)) as asking, \
                asking.stream("GET", f"{base}/v1/templates/{segment(name)}/source",
                              params={"ref": version, "upstream": upstream}, headers=_headers()) as r:
            if r.status_code >= 400:
                r.read()
                raise_for(r)
            yield r
    except httpx.TransportError as exc:
        raise unreachable(base, exc) from None


def refuse_occupied(dest: Path) -> None:
    """A directory that exists and holds anything is refused: `sequence init` writes into an empty one only."""
    if dest.exists() and any(dest.iterdir()):
        raise Conflict(f"{dest} already exists and is not empty",
                       hint="name another directory: sequence init <template> <dir>")


def unpack(archive: bytes, dest: Path, *, template: str, deploy_name: str) -> list[Path]:
    """Unpack into `dest` (which must not exist or be empty) and name the deployment in policy.py. Refuses, before
    anything is written, any member that is no file or folder or would land outside `dest` (untar.extract), on every
    Python the CLI runs on: 3.10.9's tarfile has no "data" filter."""
    refuse_occupied(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
        try:
            members = untar.extract(tf, dest)
        except untar.Refused as exc:

            raise InternalError(f"refusing archive member {exc}") from None
    written = [dest / m.name for m in members if m.isfile()]
    policy = dest / "policy.py"
    if policy.exists():
        text = policy.read_text()
        policy.write_text(text.replace(f'name="{template}"', f'name="{deploy_name}"', 1))
    return written




def cache_dir() -> Path:
    """Where `sequence serve <template>` keeps a template's code, a folder a version (<template>/v<N>), beside the weights
    `sequence serve` keeps (weights_get.cache_dir)."""
    return Path.home() / ".cache" / "sequence-ai" / "templates"


def held(name: str, version: str) -> Path | None:
    """The folder of version `version` of template `name` kept here, or None: a folder there is always whole (keep)."""
    folder = cache_dir() / name / version
    return folder if folder.is_dir() else None


def keep(archive: bytes, name: str, version: str) -> Path:
    """
    One version of template `name` unpacked into the cache as `sequence init` writes it under the template's own name: the
    folder `sequence serve <template>` serves.

    In one sentence: the version's folder already there → it, untouched → else the archive unpacked (unpack, with its
    own checks) into a folder of its own beside the version's → moved into place in one rename → a rename another `sequence
    serve` beat to it leaves that one's folder, and this one is removed.

    WHY one rename: a serve stopped mid-unpack, or two started at once, never leaves a folder there that holds part of a
    version, which held() would hand the next serve as whole.
    """
    folder = cache_dir() / name / version
    if folder.is_dir():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=folder.parent))
    try:
        unpack(archive, staging / name, template=name, deploy_name=name)
        try:
            os.rename(staging / name, folder)
        except OSError:

            if not folder.is_dir():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return folder




def deploy_check(dest: Path) -> str | None:
    """
    Why this sequence-ai cannot deploy the template unpacked at `dest` - the refusal `sequence deploy` would end with, in its
    own words - or None when it can.

    In one sentence: `sequence --json deploy --dry-run <folder> [--name <its entry's name>]` - the folder's class found and
    loaded and the request `sequence deploy` sends assembled and checked, offline (--json: before anything is asked of the
    platform), nothing built or sent - run by this interpreter in a process of its own, from the folder's parent as a
    person runs `sequence deploy <folder>`, with the environment less its keys and credentials (_without_secrets) →
    exit 0 is None, a refusal is its `error[<code>]: <message>`.

    WHY the SDK's own reading, and not the template's metadata: what a version needs is published as the OLDEST
    sequence-ai it works with; nothing says which newer one stops reading it.
    A process of its own, because the loader puts the file's folder on sys.path and keeps its modules: a second version
    checked in this process would import the first one's.

    A check that cannot be run (the interpreter does not start, or it takes past _CHECK_TIMEOUT_S) says nothing: the
    version is written unchecked.
    """
    entry = entry_of(dest)
    if entry is None:
        return None
    return _deploy_check(dest, entry)











_SECRET_WORD = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|CRED|AUTH|COOKIE|SESSION|JWT|"
                          r"WEBHOOK|CONNECTION_STRING)S?(?:[_.-]|$)", re.IGNORECASE)


_SECRET_SHORT = re.compile(r"_(?:PAT|PWD|PASS|PW|DSN)(?:[_.-]|$)", re.IGNORECASE)


_ADDRESS_WITH_USER = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#\s@]*@")


def _secret(name: str, value: str) -> bool:
    """Whether the variable `name`=`value` is one the check never hands a template's code: its name says it holds a key,
    a token, a password or credentials (_SECRET_WORD, _SECRET_SHORT), or its value is an address with a user in it
    (_ADDRESS_WITH_USER)."""
    return bool(_SECRET_WORD.search(name) or _SECRET_SHORT.search(name) or _ADDRESS_WITH_USER.search(value))


def _without_secrets(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` less every variable _secret names: the environment the check runs a template's code in.

    WHY a rule on names and values, not a list of the few variables kept: the check reads the template as
    `sequence deploy` reads it, which imports what the template imports - a library may look at its own variables as
    it loads (where its caches are, which device it uses) - so everything that is no secret stays, and an official
    template reads the same. No sign-in file stands in for the key it leaves out, as a call is signed with the key
    alone: the check runs with none, and its verdict on a template's code needs none."""
    return {k: v for k, v in environ.items() if not _secret(k, v)}


def _deploy_check(dest: Path, entry: str) -> str | None:
    """deploy_check of the class the file `entry` holds, run with the environment less its keys and credentials
    (_without_secrets)."""

    name = entry_name(dest, entry)


    root = str(Path(__file__).resolve().parent.parent)
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)
    try:

        flags = deploy_flags({"gpu": "cpu", **deploy_items(dest)}) if entry == ENTRIES["policy"] else []
        done = subprocess.run([sys.executable, "-m", "seq", "--json", "deploy", "--dry-run", dest.name,
                               *(["--name", name] if name else []), *flags],
                              cwd=dest.parent, capture_output=True, text=True, timeout=_CHECK_TIMEOUT_S,

                              env={**_without_secrets(os.environ), "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode == 0:
        return None

    lines = [ln.strip() for ln in done.stderr.splitlines() if ln.strip()]
    said = next((ln.split("]: ", 1)[1] for ln in lines if ln.startswith("error[") and "]: " in ln), None)
    return said or (lines[-1] if lines else f"`sequence deploy --dry-run` ended with exit code {done.returncode}")


def check_archive(archive: bytes, name: str) -> str | None:
    """deploy_check on one version's archive of template `name`, unpacked into a folder of its own that is removed
    after: None when this sequence-ai deploys it, else why not."""
    with tempfile.TemporaryDirectory(prefix="seq-init-") as tmp:
        dest = Path(tmp) / name
        unpack(archive, dest, template=name, deploy_name=name)
        return deploy_check(dest)
