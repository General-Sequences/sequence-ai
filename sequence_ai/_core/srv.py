"""
Where a GPU rented on the platform is reached with nothing in between, as DNS says it: its port 8000 may have another
number outside, and `_8000._tcp.<its name>` is then an SRV record that names that number and the address it is at, while
<its name>:8000 reaches it through one machine more.

In one sentence: a host under .gpu.generalsequences.com, and no other → one SRV question (RFC 2782), written as RFC
1035 has it, sent over UDP to each of this machine's resolvers at once → the first answer to that very question that
settles it → its record of the lowest priority, as (address, port) - None where there is none, where nothing settles it
in time, or where the answer is not one this module can read: whoever asked then goes by the name.

WHY written here: the standard library looks up addresses alone, and a DNS package would be one more thing for a robot's
install to carry, for one question.
"""
from __future__ import annotations

import os
import re
import selectors
import socket
import struct
import time
from typing import List, Optional, Tuple


_GPUS = ".gpu.generalsequences.com"


_WORKERS = ".w."
_SRV, _IN = 33, 1
_RESOLV_CONF = "/etc/resolv.conf"

_HOST = re.compile(r"[A-Za-z0-9_.-]+")


def ours(host: Optional[str]) -> bool:
    """Whether `host` is the name of a GPU on the platform - the only ones asked about."""
    name = (host or "").rstrip(".").lower()
    return name.endswith(_GPUS) and _WORKERS not in name


def resolvers() -> List[Tuple[str, int]]:
    """This machine's resolvers, (address, port) each: the first three its resolver configuration names, as its own
    lookups take them. None on a system that keeps no such file (Windows)."""
    try:
        with open(_RESOLV_CONF, encoding="utf-8", errors="replace") as conf:
            lines = [line.split() for line in conf]
    except OSError:
        return []
    return [(words[1], 53) for words in lines if len(words) > 1 and words[0] == "nameserver"][:3]


def direct(host: str, port: int, timeout_s: float = 1.0) -> Optional[Tuple[str, int]]:
    """The address and port `host`:`port` has with nothing in between, as its SRV record says them. None for a host that
    is no GPU's of the platform's - nothing is sent - and where no resolver names one within `timeout_s`. Never raises:
    the name itself is there to go by."""
    if not ours(host):
        return None
    try:
        labels = f"_{port}._tcp.{host.rstrip('.').lower()}".encode("ascii").split(b".")
        if not all(0 < len(label) < 64 for label in labels):
            return None
        question = b"".join(bytes([len(label)]) + label for label in labels) + b"\0" + struct.pack(">HH", _SRV, _IN)
        said = _asked(question, timeout_s)
        return _first(said, 12 + len(question)) if said is not None else None
    except Exception:
        return None


def _asked(question: bytes, timeout_s: float) -> Optional[bytes]:
    """The first answer that settles `question`, of all of this machine's resolvers asked at once: its records, or that
    there are none. A resolver that failed (SERVFAIL, REFUSED), or that nothing listens at, leaves it to the others."""
    query = os.urandom(2) + struct.pack(">HHHHH", 0x0100, 1, 0, 0, 0) + question
    until = time.monotonic() + timeout_s
    with selectors.DefaultSelector() as waiting:
        try:
            for sock in filter(None, [_sent(query, *resolver) for resolver in resolvers()]):
                waiting.register(sock, selectors.EVENT_READ)
            while waiting.get_map() and time.monotonic() < until:
                for ready, _ in waiting.select(max(0.0, until - time.monotonic())):
                    try:
                        said = ready.fileobj.recv(65535)
                    except BlockingIOError:
                        continue
                    except OSError:
                        said = None
                    if said is not None and not _answers(said, query):
                        continue
                    if said is not None and said[3] & 0x0F in (0, 3):
                        return said
                    waiting.unregister(ready.fileobj)
                    ready.fileobj.close()
            return None
        finally:
            for held in list(waiting.get_map().values()):
                held.fileobj.close()


def _sent(query: bytes, server: str, port: int) -> Optional[socket.socket]:
    """The socket `query` went to one resolver on, connected to it: the kernel hands over that resolver's datagrams and
    nobody else's. None where this machine has no way to it."""
    sock = None
    try:
        family, kind, proto, _, address = socket.getaddrinfo(server, port, type=socket.SOCK_DGRAM,
                                                             flags=socket.AI_NUMERICHOST)[0]
        sock = socket.socket(family, kind, proto)
        sock.setblocking(False)
        sock.connect(address)
        sock.send(query)
        return sock
    except OSError:
        if sock is not None:
            sock.close()
        return None


def _answers(said: bytes, query: bytes) -> bool:
    """Whether `said` answers `query`: its number, and its one question - letters in either case, as DNS has them."""
    return (len(said) >= len(query) and said[:2] == query[:2] and said[2] & 0xF8 == 0x80 and said[4:6] == query[4:6]
            and said[12:len(query)].lower() == query[12:].lower())


def _first(said: bytes, at: int) -> Optional[Tuple[str, int]]:
    """Of the SRV records an answer holds from `at` on, where the one of the lowest priority points, the first of
    equals: weights share many clients out, and this is one."""
    if said[2] & 0x02:
        return None
    found = []
    for _ in range(struct.unpack_from(">H", said, 6)[0]):
        _, at = _name(said, at)
        kind, group, _, size = struct.unpack_from(">HHIH", said, at)
        at += 10
        if (kind, group) == (_SRV, _IN):
            priority, _, port = struct.unpack_from(">HHH", said, at)
            found.append((priority, _name(said, at + 6)[0], port))
        at += size
    if not found:
        return None
    _, target, port = min(found, key=lambda record: record[0])
    return (target, port) if port and _HOST.fullmatch(target) else None


def _name(said: bytes, at: int) -> Tuple[str, int]:
    """The name at `at`, and where what follows it begins: its labels, and maybe a pointer to the rest of it, earlier in
    the message (RFC 1035 4.1.4)."""
    labels, after, least = [], 0, at
    while said[at]:
        size = said[at]
        if size >= 0xC0:
            after = after or at + 2
            at = (size & 0x3F) << 8 | said[at + 1]
            if at >= least:
                raise ValueError("a name that points ahead of itself, or at itself, has no end")
            least = at
            continue
        label = said[at + 1:at + 1 + size]
        if size > 63 or len(label) < size:
            raise ValueError("a label no name has, or one cut short")
        labels.append(label.decode("ascii"))
        at += 1 + size
    return ".".join(labels), after or at + 1
