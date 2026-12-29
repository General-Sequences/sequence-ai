"""
`sequence weights get` and `sequence serve`'s weights: an official template's weights on this machine - one version's files, each
checked by its sha256, kept under ~/.cache/sequence-ai/weights/<template>/v<N> ($SEQ_WEIGHTS_DIR, or a folder named).

In one sentence: GET /v1/templates/{name}/weights with your key → each file's size, sha256 and a URL signed for an hour
→ each file this machine does not hold already is read from its URL into `<file>.part`, written and hashed as it
arrives, the rest asked for from the byte it reached where its link fails on the way (_read), and put in place only
when its size and sha256 are the listed ones → a file whose URL ran out is asked for again → `.complete` is written
last, so a folder that has it holds every file.

WHY each file as it arrives, and not through seq._http's RetryReads, which reads an answer whole before it hands on its
first byte: that would hold every file of a download in memory, four at a time - a model's files of 5 GB each would
fill a 16 GB machine.
WHY by sha256: they are the bytes a deployment of the template reads, so a policy served here answers as it does on the
platform. WHY kept: pi05-libero's are 12.4 GB, and a second `sequence serve` reads none of them again.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

import httpx

from seq.errors import raise_for, transport_said, unreachable
from sequence_ai._core.daemons import Daemons, finished

CACHE_ENV = "SEQ_WEIGHTS_DIR"
COMPLETE = ".complete"
VERIFIED = ".verified.json"
_CHUNK = 1024 * 1024
_EXPIRED = (401, 403, 410)
TRIES = 6
PAUSES_S = (0.5, 1.0, 2.0, 4.0, 8.0)
SAID_EVERY_S = 30.0


class _Expired(Exception):
    """A file's URL ran out before it was read: ask for the list again."""


class _Stopped(Exception):
    """Whoever asked for the files is gone: what is here of them stays for the next to go on from."""


def cache_dir() -> Path:
    """Where weights are kept when no folder is named: $SEQ_WEIGHTS_DIR, else ~/.cache/sequence-ai/weights."""
    return Path(os.environ.get(CACHE_ENV) or Path.home() / ".cache" / "sequence-ai" / "weights")


def listing(name: str, version: str | None = None, *, api_key: str | None = None,
            base_url: str | None = None) -> dict[str, Any]:
    """The platform's list of one version of template `name`'s weights (the latest when `version` is None): each file's
    path, size, sha256 and URL, and the license and source they come with."""
    from seq import template_fetch
    from seq._account import auth_headers, credential
    from seq._http import RetryReads

    base = template_fetch._base(base_url)
    try:
        with httpx.Client(headers=auth_headers(credential(api_key)), timeout=60,
                          transport=RetryReads()) as client:
            r = client.get(f"{base}/v1/templates/{template_fetch.segment(name)}/weights",
                           params={"version": version} if version else None)
    except httpx.TransportError as exc:
        raise unreachable(base, exc) from None
    raise_for(r)
    return r.json()


def _version(version: int | str | None) -> str | None:
    """v<N> for a version given as N, "N" or "vN"; None for the latest."""
    if version is None:
        return None
    text = str(version)
    return text if text.startswith("v") else f"v{text}"


def fetch(name: str, version: int | str | None = None, *, dest: str | os.PathLike | None = None,
          api_key: str | None = None, base_url: str | None = None, say: Callable[[str], Any] = print,
          workers: int = 4) -> Path:
    """One version of template `name`'s weights in a folder of this machine (the latest when `version` is None), every
    file checked by its sha256: the folder. Files already there and checked are not read again; a version a folder holds
    whole (`.complete`) asks the platform nothing."""
    pinned = _version(version)
    if pinned and dest is None:
        held = cache_dir() / name / pinned
        if (held / COMPLETE).is_file():
            return held
    listed = listing(name, pinned, api_key=api_key, base_url=base_url)
    from seq import template_fetch

    if not template_fetch._FOLDER_VERSION.fullmatch(str(listed.get("version"))):
        raise _unavailable(f"the platform named {name}'s weights version {str(listed.get('version'))[:40]!r}, "
                           "which is not v<N>")
    folder = Path(dest) if dest is not None else cache_dir() / name / str(listed["version"])
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / COMPLETE
    files = list(listed.get("files") or [])
    if complete.is_file() and _complete_of(complete) == _ids(files):
        return folder
    verified = _Verified(folder)
    todo = [f for f in files if not verified.holds(f)]
    coming, size, said = todo, sum(int(f["size"]) for f in todo), time.monotonic()

    def tell() -> None:
        nonlocal said
        if time.monotonic() - said >= SAID_EVERY_S:
            said = time.monotonic()
            say(f"{name}: {_here(folder, coming, verified) / 1e9:.2f} of {size / 1e9:.2f} GB")

    if todo:
        say(f"{name}: {len(todo)} of {len(files)} files to download, {size / 1e9:.2f} GB, "
            f"into {folder}")
    for attempt in range(2):
        urls = {f["path"]: f.get("url") for f in (listed.get("files") or [])}
        expired: list[dict] = []


        pool, jobs = Daemons(max(1, workers), "seq-weights"), {}
        try:
            for f in todo:
                jobs[pool.submit(_download, folder, f, urls.get(f["path"]), verified)] = f
            finished(jobs, tell)
        except BaseException:
            verified.stop()
            raise
        finally:
            pool.shutdown()
        for job, f in jobs.items():
            try:
                job.result()
            except _Expired:
                expired.append(f)
        if not expired:
            break
        if attempt:
            raise _unavailable(f"{len(expired)} files of {name} could not be read before their "
                               "links ran out: run the command again, and the files already here are kept")
        listed = listing(name, str(listed["version"]), api_key=api_key, base_url=base_url)
        todo = expired
    complete.write_text(json.dumps({"template": name, "version": listed["version"], "files": _ids(files),
                                    "license": listed.get("license"), "source": listed.get("source")}, indent=1))
    if listed.get("license"):
        say(f"{name}: weights under {listed['license']} - the template's LICENSE and NOTICE say "
            "its terms")
    return folder


def _ids(files: list[dict]) -> list[list[str]]:
    return sorted([str(f["path"]), str(f.get("sha256") or "")] for f in files)


def _complete_of(path: Path) -> list | None:
    try:
        return json.loads(path.read_text()).get("files")
    except (OSError, ValueError, AttributeError):
        return None


class _Verified:
    """The files of a folder already checked in place, by path and sha256: a run again hashes none of them."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / VERIFIED
        self.folder = folder
        self.lock = threading.Lock()
        self.begun: set[str] = set()
        self.stopped = threading.Event()
        try:
            self.seen: dict[str, str] = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.seen = {}

    def holds(self, f: dict) -> bool:
        target = self.folder / f["path"]
        return (target.is_file() and target.stat().st_size == int(f["size"])
                and self.seen.get(str(f["path"])) == f.get("sha256"))

    def go_on(self) -> None:
        if self.stopped.is_set():
            raise _Stopped

    @contextlib.contextmanager
    def ours(self) -> Iterator[None]:
        """Held by a download for as long as it is at a file, which it is no more once this run was stopped: the next may
        be at the same one by then, or be done with it."""
        with self.lock:
            self.go_on()
            yield

    def stop(self) -> None:
        """Returns once no download of this run touches a file any more."""
        self.stopped.set()
        with self.lock:
            pass

    def place(self, f: dict, part: Path, target: Path) -> None:
        """A file that was checked, into its place and the record, both under the lock _here looks with."""
        with self.ours():
            os.replace(part, target)
            self.seen[str(f["path"])] = str(f.get("sha256"))
            tmp = self.path.with_name(self.path.name + ".part")
            tmp.write_text(json.dumps(self.seen, indent=0, sort_keys=True))
            os.replace(tmp, self.path)


def _here(folder: Path, files: list[dict], verified: _Verified) -> int:
    """How many bytes of `files` are here, by the disk: a file's own once it is in place, and those of one still coming, or
    that a download which stopped left for the next to go on from (_download) - as long as the file, once that is checked:
    of other bytes, it is read from its first again."""
    n = 0
    for f in files:
        size = int(f["size"])
        with verified.lock, contextlib.suppress(OSError):
            if verified.holds(f):
                n += size
                continue
            had = (folder / f"{f['path']}.part").stat().st_size
            n += had if had < size or had == size and f["path"] in verified.begun else 0
    return n


def _download(folder: Path, f: dict, url: str | None, verified: _Verified) -> None:
    """Read one file from its URL into place, checked by its size and sha256 before it takes its place."""
    verified.go_on()
    target = folder / f["path"]
    if folder.resolve() not in target.resolve().parents:
        raise _unavailable(f"{f['path']}: a path outside the weights folder")
    part = target.with_name(target.name + ".part")
    digest, have = hashlib.sha256(), 0
    if part.is_file() and part.stat().st_size <= int(f["size"]):
        with part.open("rb") as had:
            while chunk := had.read(_CHUNK):
                verified.go_on()
                digest.update(chunk)
                have += len(chunk)
        if have == int(f["size"]) and digest.hexdigest() != f.get("sha256"):
            digest, have = hashlib.sha256(), 0

    with verified.ours():
        target.parent.mkdir(parents=True, exist_ok=True)

        out = part.open("r+b" if have else "wb", buffering=0)
        verified.begun.add(f["path"])
    with out:
        out.seek(have)
        size, got = _read(f, url, out, have, digest, verified)
    if size != int(f["size"]) or (f.get("sha256") and got != f["sha256"]):
        with verified.ours():
            part.unlink(missing_ok=True)
        raise _unavailable(f"{f['path']}: {size} bytes with sha256 {got[:12]}, where the template lists "
                           f"{f['size']} bytes and {str(f.get('sha256'))[:12]}: run the command again")
    verified.place(f, part, target)


def _read(f: dict, url: str | None, out: BinaryIO, n: int, digest: Any, verified: _Verified) -> tuple[int, str]:
    """A file's bytes after its first `n`, which `out` and `digest` hold, read from its URL and written to `out` as they
    arrive: how many it has then - past the listed size, nothing more is read, so a body without end never fills the
    disk - and the sha256 of them all. A link that fails on the way is asked for the rest, from the byte it reached,
    until TRIES answers in a row bring nothing more."""
    from seq import _http, template_fetch

    path, size, stuck, side = f["path"], int(f["size"]), 0, None
    if size and not url:
        raise _unavailable(f"{path}: the platform gave no link to read it from")
    while n < size:
        reached, met = n, "its link ended early"
        try:


            with httpx.Client(headers={**template_fetch._headers(), "Accept-Encoding": "identity",
                                       **({"Range": f"bytes={n}-"} if n else {})},
                              timeout=httpx.Timeout(30.0, connect=_http.CONNECT_S),
                              transport=_http._transport(**({"local_address": side} if side else {})),
                              follow_redirects=True) as client, client.stream("GET", url) as r:
                if r.status_code in _EXPIRED:
                    raise _Expired(path)
                if r.status_code in (200, 206):
                    if n and r.status_code == 200:
                        n, digest = 0, hashlib.sha256()
                        with verified.ours():
                            out.seek(0)
                            out.truncate()
                    for chunk in r.iter_bytes(_CHUNK):
                        digest.update(chunk)
                        n += len(chunk)
                        if n > size:
                            break
                        with verified.ours():
                            if out.write(chunk) != len(chunk):
                                raise OSError(f"only part of {path} could be written")
                elif r.status_code == 429 or r.status_code >= 500:
                    met = f"its link answered {r.status_code}"
                else:
                    raise _unavailable(f"{path}: its link answered {r.status_code}")
        except httpx.TransportError as exc:
            met = transport_said(exc)
            if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                side = _http._FROM[1] if side == _http._FROM[0] else _http._FROM[0]
        if n >= size:
            break
        verified.go_on()
        stuck = 0 if n > reached else stuck + 1
        if stuck >= TRIES:
            raise _unavailable(f"{path}: its download stopped at {n:,} of {size:,} bytes, {TRIES} tries in a row bringing "
                               f"nothing more, the last: {met} - run the command again, and it goes on from there")
        pause = PAUSES_S[stuck - 1] if stuck else 0.0
        _http._say(f"{path}: {met}, at {n:,} of {size:,} bytes; asking for the rest" + (f" in {pause:g} s" if pause else ""))
        if verified.stopped.wait(pause):
            raise _Stopped
    return n, digest.hexdigest()


def _unavailable(message: str) -> Exception:
    from sequence_ai.errors import Unavailable

    return Unavailable(message)
