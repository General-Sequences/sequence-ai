"""
The addresses one worker answers on, and which of them its robot goes by. The platform names the worker's own first
(connect's worker_url: port 8080, or one it was given as it started) and, for a network that stops that port, the same
worker at a name of its own on port 443, where it has one (worker_urls: the certificate and the secret are the same on
each).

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
WHY a port a worker was given as it started is as good as every port (lets_out): the next worker's is another, so what
was learned of the number would never be used; and no rule lets that one out and stops the rest.
WHY ask for more (`more`): a machine just started has its name a moment after its robot's first connect. A robot whose
network stops the one address it was given asks the platform again before it is told so; one it lets through never asks.
WHY the platform is told (`reaches`): a worker at a port it was given as it started may have no name on 443, and a robot
on a network that lets out 443 alone never reaches it. It learns so once - of a worker at such a port that the platform
sees and it does not, or of one that opened at 443 and not at its own port (lets_443_alone) -, and its connects say it
from then on: the platform gives it a worker it reaches, and no act of it tries such a port again.
WHY the port is tried again all the same (look_again): one out for a moment, as a machine just started may have it,
reads as such a network, and a robot that goes by 443 alone would never find out. Beside what the robot does, ever less
often: no act waits for it, and a network that does let out 443 alone is taken for one as long as it is.
Only openings are here: no act is sent, or sent again, because of an address.
"""
from __future__ import annotations

import contextlib
import queue
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from ..errors import CertPinError
from . import proxy as _proxy
from . import worker_stream as _stream






BESIDE_S = 1.5

ASK_EVERY_S = 1.0



LOOK_S, LOOK_MOST_S = 10.0, 3600.0
_LOOK_FOR_S = 5.0


NAMED_PORTS = frozenset((443, 8080))

_now = time.monotonic
_lock = threading.Lock()

_goes_by: Dict[Optional[str], int] = {}

_let_out: Dict[Optional[str], set] = {}

_only_443: Dict[Optional[str], "_Stopped"] = {}
_said: set = set()


class _Stopped:
    """A port a network stopped: the address of the worker that is there at it and what checks its certificate, when it
    is tried again, and how long after that the next time (look_again)."""

    def __init__(self, address: Optional[str], verify: Any) -> None:
        self.address, self.verify, self.due, self.wait_s = address, verify, _now() + LOOK_S, 2 * LOOK_S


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


def rules_said(ports: Iterable[int]) -> str:
    """What a network lets out for a robot to reach a worker at `ports`, in words: those a rule may name - "port 8080",
    "port 8080 or port 443" -, else "any port", as a rule for the one it was given would not reach the next worker."""
    return " or ".join(f"port {port}" for port in ports if port in NAMED_PORTS) or "any port"


def domain_said(address: str) -> str:
    """What a network's rules let through for `address`: the domain every worker's name is under, and its port - never
    the name, which says where one worker is."""
    return f"*.{(urlsplit(address).hostname or '').partition('.')[2]} on port {port_of(address)}"


def asks(addresses: Sequence[str]) -> str:
    """What a network admin is asked for a robot to reach the worker at `addresses`, in words: its port, or - where it
    has a name too - the domain, a rule that stands for every worker; of one with a port it was given and no name, every
    port."""
    first, *others = addresses
    port, out = port_of(first), "let WebSocket (wss) connections out to"
    if others:
        by_name = f"{out} {domain_said(others[0])}, with no TLS inspection"
        return f"{by_name}, or to port {port}" if port in NAMED_PORTS else by_name
    return (f"{out} port {port}" if port in NAMED_PORTS else
            f"{out} any port, as a worker's port can change each time one starts")


def lets_out(port: Optional[int], reached: Iterable[Optional[int]]) -> bool:
    """Whether a network that let the robot through to the ports `reached` lets it through to `port`: one of them - or
    any, once one of them was no port a rule names (NAMED_PORTS)."""
    return any(one is not None and (one == port or one not in NAMED_PORTS) for one in reached)


def reaches(uplinks: Iterable[Optional[str]]) -> str:
    """The ports a robot's connect says it goes to (its `reaches`): "any" - whichever its worker has -, or "443" once
    the network behind each of its `uplinks` lets out that one alone."""
    return "443" if all(uplink in _only_443 for uplink in uplinks) else "any"


def lets_443_alone(uplink: Optional[str], address: Optional[str] = None, verify: Any = None) -> None:
    """The network behind `uplink` stopped a worker that is there at `address`, its own port, which is tried again
    (look_again) - with none said, never."""
    _only_443[uplink] = _Stopped(address, verify)


def look_again(uplink: Optional[str], own: Optional[str], verify: Any) -> None:
    """The port the network behind `uplink` stopped tried again, once that is due, on a thread of its own: let through
    now, it was out for a moment, and nothing is learned of that network (lets_any). At `own`, the address of the worker
    a robot is on by now (None: on none), where that one says as much of the port (lets_out), else at the one it was
    stopped at."""
    was = _only_443.get(uplink)
    if was is None or was.address is None:
        return
    with _lock:
        if _now() < was.due:
            return
        was.due, was.wait_s = _now() + was.wait_s, min(2 * was.wait_s, LOOK_MOST_S)
        if own is not None and lets_out(port_of(was.address), (port_of(own),)):
            was.address, was.verify = own, verify
    with contextlib.suppress(RuntimeError):
        threading.Thread(target=_look, args=(uplink, was), daemon=True, name="seq-port-again").start()


def _look(uplink: Optional[str], was: _Stopped) -> None:
    """A connection to the worker at `was`'s address as far as its certificate, which only the worker itself shows: one
    that a firewall takes and cuts, or answers itself, is let through no more than one it drops."""
    address, verify = was.address, was.verify
    host = urlsplit(address).hostname or ""
    try:
        raw = _proxy.connect(host, port_of(address), _LOOK_FOR_S, bind=uplink)
        try:
            verify.wrap_socket(raw, server_hostname=host).close()
        finally:
            raw.close()
    except Exception:
        return
    if _only_443.get(uplink) is was:
        lets_any((uplink,))


def lets_any(uplinks: Iterable[Optional[str]]) -> None:
    """Nothing is learned of the networks behind `uplinks`: a robot's next connect goes to any port again, as theirs may
    let it out by now."""
    for uplink in uplinks:
        _only_443.pop(uplink, None)


def let_through(address: str, uplink: Optional[str] = None) -> bool:
    """Whether the network behind `uplink` lets the robot through to `address`'s port, by the one this process went by
    last there (lets_out)."""
    return lets_out(port_of(address), (_goes_by.get(uplink),))


def let_through_once(address: str, uplink: Optional[str] = None) -> bool:
    """... by any that this process ever went by there."""
    return let_through(address, uplink) or lets_out(port_of(address), _let_out.get(uplink, ()))


def _went(uplink: Optional[str], address: str) -> None:
    _goes_by[uplink] = port_of(address)
    _let_out.setdefault(uplink, set()).add(port_of(address))


def in_order(addresses: Sequence[str], uplink: Optional[str] = None) -> list:
    """`addresses` as an opening by `uplink` tries them: the one on the port this process went by last there first - on
    443 where its network lets out that one alone -, else as named."""
    if uplink in _only_443:
        return sorted(addresses, key=lambda address: port_of(address) != 443)
    return sorted(addresses, key=lambda address: not let_through(address, uplink))


def _timed_out(why: Exception) -> bool:
    return isinstance(why, (TimeoutError, socket.timeout))


def first_open(addresses: Sequence[str],
               open_one: Callable[[str, float, threading.Event, Callable[[], None]], Any], timeout_s: float,
               failed: Callable[[str, Exception, str], None], *, uplink: Optional[str] = None, again: bool = False,
               more: Optional[Callable[[bool], Tuple[list, Optional[float]]]] = None,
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
    `more(silent)`: the addresses the platform names since, and in how long it is asked again - None: no more -, asked
    once nothing answered at any (`stopped(address)`), where the stream was never open at the first; `silent`: one said
    nothing at all, not even no. A worker of one address alone, refused there, is asked about all the same: it may have
    a name by now."""
    known = again or let_through(addresses[0], uplink)
    more = None if again else more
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
        why = None

    def ask(silent: bool) -> None:
        came.put((None, more(silent), None))

    def start(what: Callable[..., None], *args: Any) -> None:
        threading.Thread(target=what, args=args, daemon=True, name="seq-stream-address").start()

    left, begun, under_way = list(addresses), [], set()
    gone = asking = False
    ask_at = time.monotonic() + ASK_EVERY_S

    while left or under_way or asking or (more is not None and len(addresses) == 1 and ask_at < deadline):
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
            start(ask, bool(under_way))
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
            named, again_s = opened
            asking, ask_at = False, time.monotonic() + (again_s or 0.0)
            left += named
            more = more if not named and again_s is not None else None
        elif why is None:
            _went(uplink, address)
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
                        _went(uplink, address)
                        met = {address: why}
                        break
            if known and address == addresses[0] and not _timed_out(why) and not isinstance(why, CertPinError):
                gone, left = True, [] if again else left
            if not stopped(address):
                more = None
    why = None
    if len(met) < 2:

        raise met.popitem()[1] if met else TimeoutError("not opened in time")
    raise NoneOpened([(address, met[address]) for address in begun if address in met],
                     all(map(_timed_out, met.values())))


def say_elsewhere(address: str) -> None:
    """Say, once a process, that the platform gives the robot a worker its network lets it reach, in place of the one at
    `address`."""
    with _lock:
        if "elsewhere" in _said:
            return
        _said.add("elsewhere")
    with contextlib.suppress(OSError, ValueError):
        print(f"[sequences] this machine's network did not let the robot through to its worker on port {port_of(address)}, "
              "so the platform gives it another, reached on port 443: nothing to change.", file=sys.stderr, flush=True)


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
            "nothing to change." + (f" To use port {port}, ask your network admin to let it through."
                                    if port in NAMED_PORTS else ""))
    with contextlib.suppress(OSError, ValueError):
        print(f"[sequences] {said}", file=sys.stderr, flush=True)
