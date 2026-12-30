"""
What the arm recorded, into the account by the key that is on its computer.

In one sentence: the folder's files with their sizes and md5s → POST /v1/deployments/{policy}/recordings, which answers an address for each
that the account does not hold yet → each sent there in parts, a few files at a time, a part that the line cut off asked about and gone on
with → POST .../recordings/{upload_id}, and they are in, beside what this policy learned from.

WHY it goes on for as long as the line is out: nobody is there to begin it again, and nothing that costs waits for it.
WHY no address is ever said: whoever has one can write there.
"""
from __future__ import annotations

import base64
import hashlib
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import httpx

from sequence_ai._core import proxy
from sequence_ai._core.names import segment
from sequence_ai._core.transport import Transport
from sequence_ai.errors import Conflict, Gone, Unavailable, from_response

_OF, _ENDS = ("meta", "data", "videos"), (".json", ".jsonl", ".parquet", ".mp4")
_PART = 8 * 1024 * 1024
_AT_ONCE = 4
_TICK_S, _AGAIN_S, _MOST_S = 0.5, 2.0, 30.0
_OPENS_S = 600.0
_ANEW = 2

Said = Tuple[float, bool]


def adds(ask: Transport, policy: str, folder: Path) -> Iterator[Said]:
    """`folder` into the account of `ask`'s key, for `policy`: ends once it is in. A refusal raises its SequencesError. Closed, it stops."""
    yield 0.0, True
    files = _files(folder)
    route = f"/v1/deployments/{segment(policy)}/recordings"
    body = {"files": [{"path": path, "size": size, "md5": md5} for path, size, md5 in files]}
    for left in range(_ANEW, -1, -1):
        try:
            opened = yield from _asked(lambda: ask.post(route, body, timeout_s=_OPENS_S), 0.0)
            if not opened.get("unchanged"):
                yield from _Sending(folder, dict((path, size) for path, size, _ in files), opened["targets"]).goes()
                yield from _asked(lambda: ask.post(f"{route}/{segment(opened['upload_id'])}", {}, timeout_s=_OPENS_S), 1.0)
            yield 1.0, True
            return
        except (Conflict, Gone) as exc:
            if not left or isinstance(exc, Conflict) and exc.details.get("reason") not in ("files_not_intact", "volume_changed"):
                raise


def _files(folder: Path) -> List[Tuple[str, int, str]]:
    """Each of the dataset's own files: its path in it, its size, its md5 as the platform compares it."""
    found = []
    for path in sorted(each for top in _OF for each in (folder / top).rglob("*")):
        if path.is_file() and path.suffix in _ENDS and not path.name.startswith(".") and path.stat().st_size:
            digest = hashlib.md5()
            with open(path, "rb") as file:
                for block in iter(lambda: file.read(1 << 20), b""):
                    digest.update(block)
            found.append((path.relative_to(folder).as_posix(), path.stat().st_size, base64.b64encode(digest.digest()).decode()))
    return found


def _asked(call: Callable[[], Dict[str, Any]], share: float) -> Any:
    """What `call` answers, asked again for as long as the platform is not reached, or says to come again."""
    wait, over = _AGAIN_S, threading.Event()
    while True:
        try:
            return call()
        except Unavailable as exc:
            if exc.details.get("reason") == "too_many_today":
                raise
            for _ in range(max(1, round(wait / _TICK_S))):
                yield share, exc.status is not None
                over.wait(_TICK_S)
            wait = min(_MOST_S, 2 * wait)


class _Sending:
    """The files of one upload on their way, a few at a time, on threads of their own: closed, they end with the part they are at."""

    def __init__(self, folder: Path, sizes: Dict[str, int], targets: List[Dict[str, Any]]) -> None:
        self._folder, self._sizes, self._left = folder, sizes, deque(targets)
        self._all = sum(sizes[target["path"]] for target in targets) or 1
        self._there: Dict[str, int] = {}
        self._over, self._out, self._failed = threading.Event(), set(), []

    def goes(self) -> Iterator[Said]:
        threads = [threading.Thread(target=self._works, daemon=True, name=f"seq-run-adds-{n}")
                   for n in range(min(_AT_ONCE, len(self._left)))]
        try:
            for thread in threads:
                thread.start()
            while any(thread.is_alive() for thread in threads):
                yield min(1.0, sum(self._there.values()) / self._all), not self._out
                self._over.wait(_TICK_S)
        finally:
            self._over.set()
        if self._failed:
            raise self._failed[0]

    def _works(self) -> None:
        try:
            with proxy.client(timeout=httpx.Timeout(60.0, write=300.0)) as client:
                while not self._over.is_set() and not self._failed:
                    try:
                        target = self._left.popleft()
                    except IndexError:
                        return
                    self._sends(client, target["path"], target["url"], target.get("headers") or {})
        except BaseException as exc:
            self._failed.append(exc)

    def _sends(self, client: httpx.Client, path: str, url: str, headers: Dict[str, str]) -> None:
        size, wait = self._sizes[path], _AGAIN_S
        at: Optional[int] = None
        to: Optional[str] = None
        with open(self._folder / path, "rb") as file:
            while not self._over.is_set():
                try:
                    if to is None:
                        to = self._told(client.post(url, headers={**headers, "Content-Length": "0"}), path).headers["Location"]
                        at = 0
                    elif at is None:
                        at = self._holds(client.put(to, headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"}), path, size)
                    else:
                        file.seek(at)
                        part = file.read(_PART)
                        at = self._holds(client.put(to, content=part, headers={
                            "Content-Range": f"bytes {at}-{at + len(part) - 1}/{size}"}), path, size)
                    self._there[path], wait = at, _AGAIN_S
                    self._out.discard(path)
                    if at >= size:
                        return
                except (httpx.TransportError, Unavailable) as exc:
                    at = None
                    if not isinstance(exc, Unavailable):
                        self._out.add(path)
                    self._over.wait(wait)
                    wait = min(_MOST_S, 2 * wait)

    def _holds(self, answer: httpx.Response, path: str, size: int) -> int:
        """How much of the file is there, by the answer to a part of it."""
        if answer.status_code != 308:
            self._told(answer, path)
            return size
        there = answer.headers.get("Range")
        return int(there.rpartition("-")[2]) + 1 if there else 0

    @staticmethod
    def _told(answer: httpx.Response, path: str) -> httpx.Response:
        if answer.is_success:
            return answer
        raise from_response(answer.status_code, {"detail": f"{path} was refused"}, headers=answer.headers)
