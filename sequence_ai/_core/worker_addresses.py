"""
The addresses one worker answers on, and which of them its robot goes by. The platform names the worker's own first
(connect's worker_url, port 8080) and, for a network that stops that port, the same worker at a name of its own on port
443 (worker_urls: the certificate and the secret are the same on each).

In one sentence: an opening tries the first → the next at once where that one failed, beside it where it got no further
for BESIDE_S → the first to open whole - TLS, the pinned certificate, the stream's upgrade answered - is the robot's,
and one that opens after it is closed → from then on this process tries that one's port first → where it is not the
platform's first, that one's port is said to be stopped, once a process.
WHY beside, never one after another: an act waits for its stream no longer than it waited for one address - a try's
bound is the addresses' together.
WHY the process, by uplink: a network stops a port for every connection of the machine's that leaves by it; learned by
each, every reconnect would wait for it again. Another uplink (lines_stream) is another network.
WHY a port gone by before is taken at its word: refused where the network let the robot through, its worker is gone,
and an act must leave it at once - for its standby, for another worker - as fast as where the platform names one
address: the other address may be one the network drops without a word.
WHY ask for more (`more`): a machine just started has its name a moment after its robot's first connect. A robot whose
network stops the one address it was given asks the platform again before it is told so; one it lets through never asks.
Only openings are here: no act is sent, or sent again, because of an address.
"""
from __future__ import annotations

import contextlib
import queue
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from ..errors import CertPinError
from . import proxy as _proxy
from . import worker_stream as _stream






BESIDE_S = 1.5

ASK_EVERY_S = 1.0

_lock = threading.Lock()

_goes_by: Dict[Optional[str], int] = {}
_said: set = set()


class NoneOpened(_stream.StreamClosed):
    """None of a worker's addresses opened: `met`, what stopped each, in the order they were tried. `ran_out`: not one
    was answered before the try's time ran out - another try, on new connections, may be."""

    def __init__(self, met: Sequence[Tuple[str, Exception]], ran_out: bool = False) -> None:
        super().__init__("none of the worker's addresses opened")
        self.met, self.ran_out = tuple(met), ran_out


def port_of(address: str) -> int:
    parts = urlsplit(address)
    return parts.port or (80 if parts.scheme == "http" else 443)


def ports_said(addresses: Sequence[str]) -> str:
    """The ports of `addresses`, in words: "port 8080", "port 8080 or port 443"."""
    return " or ".join(f"port {port_of(address)}" for address in addresses)


def domain_said(address: str) -> str:
    """What a network's rules let through for `address`: the domain every worker's name is under, and its port - never
    the name, which says where one worker is."""
    return f"*.{(urlsplit(address).hostname or '').partition('.')[2]} on port {port_of(address)}"


def asks(addresses: Sequence[str]) -> str:
    """What a network admin is asked for a robot to reach the worker at `addresses`, in words: its port, or - where it
    has a name too - the domain, a rule that stands for every worker."""
    first, *others = addresses
    if not others:
        return f"let WebSocket (wss) connections out to port {port_of(first)}"
    return (f"let WebSocket (wss) connections out to {domain_said(others[0])}, with no TLS inspection, or to port "
            f"{port_of(first)}")


def let_through(address: str, uplink: Optional[str] = None) -> bool:
    """Whether this process went by `address`'s port last, by `uplink`."""
    return port_of(address) == _goes_by.get(uplink)


def in_order(addresses: Sequence[str], uplink: Optional[str] = None) -> list:
    """`addresses` as an opening by `uplink` tries them: the one on the port this process went by last there first, else
    as named."""
    return sorted(addresses, key=lambda address: not let_through(address, uplink))


def _timed_out(why: Exception) -> bool:
    return isinstance(why, (TimeoutError, socket.timeout))


def first_open(addresses: Sequence[str],
               open_one: Callable[[str, float, threading.Event, Callable[[], None]], Any], timeout_s: float,
               failed: Callable[[str, Exception, str], None], *, uplink: Optional[str] = None, again: bool = False,
               more: Optional[Callable[[], Optional[list]]] = None,
               stopped: Callable[[str], bool] = lambda address: True) -> Tuple[str, Any]:
    """The first of `addresses` (in_order) to open within `timeout_s` in all, and what `open_one(address, bound_s,
    over, further)` made of it: each on a thread of its own, so one that waits - for DNS, past any bound - holds
    nothing. It calls `further()` as the address gets further; `over` is set once the opening ended: an address still
    being tried stops there, and what it opened is closed. `failed(address, why, by)`: each address that failed where
    `by` opened, once it has. NoneOpened when none did - what stopped it, as it is, of one tried alone; StreamRefused as
    it comes: the worker was reached, and says the same at each address.
    `again`: the stream was open at the first before. The first refused where the network let the robot through before,
    its worker is gone: the opening ends there (`again`), or once the others got no further for the head start - but for
    another certificate than its worker's, which only a network shows.
    `more()`: the addresses the platform names since - none yet, or None: it is asked no more -, asked once every one
    is `stopped(address)` by this machine's network, ASK_EVERY_S apart, where this process never went by the first's
    port."""
    known = again or let_through(addresses[0], uplink)
    more = None if known else more
    deadline = time.monotonic() + timeout_s

    head_start_s = min(BESIDE_S, timeout_s / 3)
    over, deciding, came = threading.Event(), threading.Lock(), queue.SimpleQueue()
    won: list = []
    met: Dict[str, Exception] = {}
    moved = [0.0]

    def further() -> None:
        moved[0] = time.monotonic()

    def run(address: str) -> None:
        opened, why = None, None
        try:
            opened = open_one(address, max(0.001, deadline - time.monotonic()), over, further)
        except Exception as exc:
            why = exc
        with deciding:
            late = over.is_set()
            if why is None and not late:
                won.append(address)
                over.set()
        if not late:
            came.put((address, opened, why))
        elif why is None:
            opened.close("another of its worker's addresses opened first")
        elif won:
            failed(address, why, won[0])

    def ask() -> None:
        came.put((None, more(), None))

    def start(what: Callable[..., None], *args: Any) -> None:
        threading.Thread(target=what, args=args, daemon=True, name="seq-stream-address").start()

    left, begun, under_way = list(addresses), [], set()
    gone = asking = False
    ask_at = time.monotonic() + ASK_EVERY_S

    while left or under_way or asking or (more is not None and ask_at < deadline):
        now = time.monotonic()

        turn_at = moved[0] + head_start_s if under_way else now
        next_at = min(deadline, turn_at if left or gone else
                      max(turn_at, ask_at) if more is not None and not asking else deadline)
        if now < next_at:
            try:
                address, opened, why = came.get(timeout=next_at - now)
            except queue.Empty:
                continue
        elif now < deadline and left:
            begun.append(left.pop(0))
            under_way.add(begun[-1])
            further()
            start(run, begun[-1])
            continue
        elif now < deadline and not gone:
            asking = True
            start(ask)
            continue
        else:
            with deciding:
                if not won:
                    over.set()
            if not won:
                met.update({address: TimeoutError("not opened in time") for address in under_way})
                break
            address, opened, why = came.get()
        if address is None:
            asking, ask_at = False, time.monotonic() + ASK_EVERY_S
            left += opened or []
            more = more if opened == [] else None
        elif why is None:
            _goes_by[uplink] = port_of(address)
            for other, its_why in met.items():
                failed(other, its_why, address)
            return address, opened
        else:
            under_way.discard(address)
            met[address] = why
            if isinstance(why, _stream.StreamRefused):
                with deciding:
                    if not won:
                        over.set()
                        _goes_by[uplink] = port_of(address)
                        raise why
            if known and address == addresses[0] and not _timed_out(why) and not isinstance(why, CertPinError):
                gone, left = True, [] if again else left
            if not stopped(address):
                more = None
    if len(met) < 2:
        raise next(iter(met.values()), TimeoutError("not opened in time"))
    raise NoneOpened([(address, met[address]) for address in begun if address in met],
                     all(map(_timed_out, met.values())))


def say_stopped(address: str, why: Exception, by: str, known: bool) -> None:
    """Say, once a process, that the robot goes by `by`'s port, not `address`'s: that this machine's network did not
    let it through there, with what to ask for where that port is wanted - or, of a port it went by before (`known`),
    no more than that it did not open again: a network that dropped out for a moment stops no port."""
    port, instead = port_of(address), port_of(by)
    with _lock:
        if port in _said:
            return
        _said.add(port)
    through = why.proxy if isinstance(why, _proxy.ProxyFailed) else None
    who = f"the proxy {through.shown} ({through.said})" if through is not None else "this machine's network"
    said = (f"the robot's stream to its worker did not open again on port {port}, so it goes by port {instead}: "
            "nothing to change." if known else
            f"{who} did not let the robot through to its worker on port {port}, so it goes by port {instead}: "
            f"nothing to change. To use port {port}, ask your network admin to let it through.")
    with contextlib.suppress(OSError, ValueError):
        print(f"[sequences] {said}", file=sys.stderr, flush=True)
