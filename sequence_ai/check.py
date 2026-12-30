

"""
What is on, and what is not, between this machine and a policy server: run it on the robot.

    python -m sequence_ai.check http://<gpu>:8000
    python -m sequence_ai.check http://<gpu>:8000 --token "$TOKEN" --observation observation.npz
    python -m sequence_ai.check https://<gpu>:8000 --token "$TOKEN" --fingerprint <its SHA-256>   # sequence serve --tls
    python -m sequence_ai.check my_policy_user                                    # a deployment on GS's platform
    sequence check http://<gpu>:8000                                                    # the same, as a command

It reaches the server as a robot does - sequence_ai.connect(url, token=...), then wait_until_ready() - and each line is
one thing that changes how long the robot waits for its answers, marked `ok` (on), `no` (off: the line says how to turn
it on), `slow` (it works, and takes longer than the policy leaves for an answer: the line says what to do) or `--` (not
something this machine or this server has, or nothing to measure it with):

    server              the server answers its ping with 200; what it says it is (its ping's JSON: version, process
                        id, how long it has run, policy, the speed-ups it kept) - a server that says nothing of it
                        may be another program at that address; and whether it takes the robot's stream
                        (x-seq-stream/3 in X-Seq-Act-Formats), which connect() sends observations and acts on
    ports               a deployment alone, its worker reached on two ports, or on none: which of them this machine's
                        network lets through, which the robot's stream goes by, and what to ask for where it stops them
    network             pings on a kept connection, and a TCP connect, timed: the network's own part, which the
                        pings in inference are held to; slow where a ping alone takes longer than the steps the policy
                        leaves for an answer
    send window         whether the robot's connection keeps its send window through its pauses between acts, so an
                        observation after a pause goes up as fast as one right after the last: macOS keeps it; on Linux
                        connect()'s pings do (pings when idle) for 60 s after the robot's last observation or act, and
                        BBR or net.ipv4.tcp_slow_start_after_idle 0 past that too
    BBR                 whether this machine's connections use BBR (Linux)
    Wi-Fi power saving  whether the Wi-Fi this machine uses saves power, which holds its packets back (read on Linux;
                        on macOS the line says it was not checked, and whether the machine is on Wi-Fi)
    pings when idle     the robot's stream pings after each 100 ms it has sent nothing, from its first observation
                        until 60 s after its last observation or act, which keeps the connection, and the Wi-Fi radio,
                        from going idle; on where the server takes the robot's stream
    pings in inference  whether the server answers its ping while its model runs: the robot asks it whether an act
                        much slower than its usual ones still runs, and takes a server that does not answer for
                        gone, sending the act again on another connection
    server time         whether the server says how long it took (handler_ms in each act's answer) of an act, the
                        rest of which was outside it: the network, and this machine
    first act           how long the first act took, against the next ones: a model compiled on its first inference
    answers in time     whether the acts after the first came back within the steps the policy leaves for one, as its
                        hz, action_chunk_valid_len and action_chunk_replan_at declare them, so the arm keeps moving;
                        where they did not, whether the network or the policy took the most of it
    act                 in place of those four where an act failed: why, and the policy's traceback where it raised

The lines that send an act - pings in inference, server time, first act, answers in time - send it as a robot does, on
its stream: the observation handed over (policy.observe), then the act (policy.act). They need an observation -
`--observation` (a file of msgpack as msgpack_io.pack writes it, a .npz of arrays, or .json), else the deployment's
saved sample or an example from the server's GET /example (serve(example=...) does) - and a server that takes the
robot's stream. If no observation is available, they say so.

A deployment on GS's platform is checked by its name, as connect("my_policy_user") reaches it - sequence-cloud's, with
the platform's key (--api-key, else $SEQUENCES_API_KEY) - on the worker the platform seats the robot on. That worker's
address is never said: the lines name the deployment, and an act's time is said as its worker's own alone, the network's
part of it in no number. Omit --observation to build an input from the sample the platform saved at build time.

Exit status: 0 when no line is `no`, 1 when one is, 2 when the server cannot be reached, is not ready within --wait, or
refuses this machine. A line that is `slow` leaves it 0: a script that starts a robot after its check starts it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
from typing import Any, List, NamedTuple, Optional
from urllib.parse import urlsplit

from .network import msgpack_io, wifi_power, window

__all__ = ["DESCRIPTION", "Row", "add_arguments", "main", "report", "run"]



PING = "/ping"


_NO_STREAM = "needs a server that takes the robot's stream"
_NO_OBSERVATION = object()


class Row(NamedTuple):
    """One line: `status` "ok", "no" or "--", the thing checked, and what was found - under it, the traceback of a
    policy that raised."""
    status: str
    name: str
    detail: str


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.1f} ms"


def _identity(response: Any) -> Optional[str]:
    """What the server says it is, from its ping's JSON alone - serve() names its server, version, up_s, pid and policy
    there: "sequence-ai 0.63.0, pid 4242, up 3.2 min, policy pi05"; None when the ping holds no JSON that names a
    server."""
    said: dict = {}
    if "json" in response.headers.get("content-type", ""):
        try:
            body = response.json()
            said = body if isinstance(body, dict) and body.get("server") else {}
        except ValueError:
            said = {}
    if not said:
        return None
    parts = [f"{said.get('server')} {said.get('version') or ''}".strip()]
    if said.get("pid") is not None:
        parts.append(f"pid {said['pid']}")
    up = said.get("up_s")
    if isinstance(up, (int, float)):
        parts.append(f"up {up / 3600:.1f} h" if up >= 3600 else f"up {up / 60:.1f} min" if up >= 60 else f"up {up:.0f} s")
    if said.get("policy"):
        parts.append(f"policy {said['policy']}")
    if isinstance(said.get("optimized"), list):
        on = [str(name) for name in said["optimized"]]
        parts.append(f"speed-ups on: {' and '.join(on)}" if on else "no speed-up on")
    return ", ".join(parts)


def _observation_from(path: str) -> Any:
    """An observation from a file: .npz (its arrays, by name), .json, or anything else as msgpack."""
    if path.endswith(".npz"):
        import numpy as np

        with np.load(path, allow_pickle=False) as held:
            return {name: held[name] for name in held.files}
    with open(path, "rb") as f:
        raw = f.read()
    if path.endswith(".json"):
        return json.loads(raw)
    return msgpack_io.unpack(raw)


def _sample_value(description: Any) -> Any:
    """An observation as the deployment's build check described its own: pictures grey, numbers nought."""
    import numpy as np

    from ._core.observe_stream import LARGEST_BYTES

    remaining = LARGEST_BYTES

    def value_of(spec: Any) -> Any:
        nonlocal remaining
        if not isinstance(spec, dict):
            raise ValueError("no sample value described")
        if isinstance(spec.get("dict"), dict):
            return {key: value_of(value) for key, value in spec["dict"].items()}
        shape, type_name = spec.get("array"), spec.get("dtype")
        if isinstance(shape, list) and isinstance(type_name, str):
            if not all(type(size) is int and size >= 0 for size in shape):
                raise ValueError("invalid sample array shape")
            dtype = np.dtype(type_name)
            if dtype.hasobject or dtype.kind == "V" or dtype.itemsize == 0:
                raise ValueError("unsupported sample array dtype")
            remaining -= math.prod(shape) * dtype.itemsize
            if remaining < 0:
                raise ValueError("sample arrays exceed the observation size limit")
            return np.full(shape, 128, dtype=dtype) if dtype == np.uint8 else np.zeros(shape, dtype=dtype)
        if isinstance(spec.get("str"), str):
            return spec["str"]
        if spec.get("number") == "int":
            return 0
        if spec.get("number") == "float":
            return 0.0
        if isinstance(spec.get("bool"), bool):
            return spec["bool"]
        if spec.get("none") is True:
            return None
        items = spec.get("list")
        if isinstance(items, list) and len(items) == spec.get("len"):
            return [value_of(item) for item in items]
        raise ValueError("unsupported sample value")

    return value_of(description)


def _saved_observation(policy: Any, name: str) -> Any:
    """Read the sample with the connection's existing gateway and credentials."""
    from ._core.names import segment
    from .errors import SequencesError

    try:
        arms = policy._t.get(f"/v1/deployments/{segment(name)}/arms")
        sample = arms.get("sample") if isinstance(arms, dict) else None
        if isinstance(sample, dict):
            return _sample_value(sample.get("observation"))
    except (SequencesError, ValueError, TypeError, OverflowError):
        pass
    return None


def _tcp_connect_s(url: str, n: int = 3) -> Optional[float]:
    """The median time of `n` TCP connects to the server's host and port: one network round trip, with nothing of
    the server's in it - or, where the robot's stream goes through a proxy, of `n` connections opened through it
    (to the proxy, and its CONNECT answered: the proxy's round trip and its own connect to the server), as the stream's
    are (proxy.connect). None when it cannot connect."""
    from ._core import proxy

    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    took = []
    for _ in range(n):
        began = time.perf_counter()
        try:
            with proxy.connect(parts.hostname or "", port, 5.0, scheme=parts.scheme or "https"):
                took.append(time.perf_counter() - began)
        except OSError:
            return None
    return statistics.median(took)


def _window_rows() -> List[Row]:
    """The send window and BBR, from this machine's own settings."""
    bbr = window.bbr_options() is not None
    if sys.platform == "darwin":
        return [Row("ok", "send window", "macOS keeps a connection's send window through pauses"),
                Row("--", "BBR", "macOS has no BBR, and needs none for the window")]
    if not sys.platform.startswith("linux"):
        return [Row("--", "send window", f"not read on {sys.platform}"), Row("--", "BBR", f"not read on {sys.platform}")]


    restarts = window.restarts_after_idle()
    if bbr:
        rows = [Row("ok", "send window", "kept through pauses: BBR is on this machine's connections")]
    elif not restarts:
        rows = [Row("ok", "send window", "kept through pauses: net.ipv4.tcp_slow_start_after_idle is 0")]
    else:
        rows = [Row("ok", "send window", "kept through the robot's pauses by connect()'s pings, for 60 s after its "
                                         "last observation or act; after a longer pause Linux restarts it "
                                         "(net.ipv4.tcp_slow_start_after_idle is 1) and the next observation takes "
                                         "longer to go up, which `sudo sysctl -w "
                                         "net.ipv4.tcp_slow_start_after_idle=0` saves")]
    if bbr:
        rows.append(Row("ok", "BBR", "on this machine's connections"))
    else:
        rows.append(Row("--", "BBR", "not available: the tcp_bbr module is not loaded (`sudo modprobe tcp_bbr`)"))
    return rows


def _wifi_row() -> Row:
    if sys.platform == "darwin":
        iface = wifi_power.mac_wifi_iface()
        return Row("--", "Wi-Fi power saving", "not checked: macOS gives nothing to read it from"
                   + (f"; this machine's requests go over Wi-Fi ({iface}), and a wired connection takes the question "
                      "away" if iface else "; this machine is not on Wi-Fi"))
    if not sys.platform.startswith("linux"):
        return Row("--", "Wi-Fi power saving", f"not checked on {sys.platform}")
    iface = wifi_power.default_iface()
    if iface is None or not os.path.isdir(os.path.join("/sys/class/net", iface, "wireless")):
        return Row("ok", "Wi-Fi power saving", "this machine is not on Wi-Fi" + (f" ({iface})" if iface else ""))
    on = wifi_power.power_save_on(iface)
    if on is None:
        return Row("--", "Wi-Fi power saving", f"{iface} is Wi-Fi, and neither iw nor iwconfig reports its power saving")
    return Row("no", "Wi-Fi power saving", wifi_power.words(iface)) if on else \
        Row("ok", "Wi-Fi power saving", f"off for {iface}")


def _room(policy: Any) -> "tuple[Optional[int], str]":
    """The steps an answer may take with the arm still moving, and how a line names them: those from the step the policy
    asks at to its last valid one, and no more than half of an answer's, as a robot has one act on its way at a time and
    plays the answer before meanwhile. (None, why) where what it declares holds its answers to no time."""
    from ._core.late import wait_steps

    hz, valid = policy.hz, policy.action_chunk_valid_len
    after_asking = wait_steps(valid, policy.action_chunk_replan_at)
    if not hz or after_asking is None:
        return None, ("this policy does not declare both hz and action_chunk_valid_len, which say how long an answer "
                      "may take")
    room = min(after_asking, (valid - 1) // 2)
    if not room:
        return None, "this policy asks at its last valid step, so its robot waits for every answer"
    return room, f"the {room} step{'s' if room > 1 else ''} at {hz:g} Hz this policy leaves for"


def _more_steps(policy: Any) -> str:
    """What leaves an answer of the policy's more steps than _room() counts."""
    from ._core.late import wait_steps

    valid = policy.action_chunk_valid_len
    earlier = wait_steps(valid, policy.action_chunk_replan_at) < (valid - 1) // 2
    return ("a longer action_chunk_valid_len" + (" or a lower action_chunk_replan_at" if earlier else "")
            + " leaves more steps")


def _network_row(policy: Any, pings: int, idle_s: float, connected: bool) -> Row:
    """The network's own part, its pings' middle time `idle_s` held to the steps the policy leaves for an answer: said
    with no number of its own."""
    from ._core.late import steps

    room, said = _room(policy)
    if room is not None and steps(idle_s * 1000.0, policy.hz) > room:
        return Row("slow", "network", f"a ping alone takes longer than {said} an answer, so the arm stands still at "
                                      "each one, however fast the policy is. Wire the robot in place of Wi-Fi, and "
                                      f"have nothing else send on its connection; {_more_steps(policy)}")
    return Row("ok", "network", f"{pings} pings answered on a kept connection"
                                + (f", the middle one within {said} an answer" if room is not None else "")
                                + (", and a TCP connect" if connected else ""))


def _in_time_row(policy: Any, totals: list, whose: str = "its worker") -> Row:
    """Whether the acts of `totals` - each act's time and its worker's, in seconds (None: not said) - came back within
    the steps the policy leaves for an answer; where most did not, whose time the most of it was, with no number."""
    from ._core.late import steps

    room, said = _room(policy)
    if room is None:
        return Row("--", "answers in time", said)
    late = sorted((act for act in totals if steps(act[0] * 1000.0, policy.hz) > room), key=lambda act: act[0])
    if 2 * len(late) <= len(totals):
        return Row("ok", "answers in time", f"{len(totals) - len(late)} of {len(totals)} acts were answered within "
                                            f"{said} one: the arm keeps moving")
    took, own = late[len(late) // 2]
    if own is None:
        because = "; "
    elif 2 * own >= took:
        because = f"; most of their time was in {whose}. A faster GPU or model shortens it; "
    else:
        because = (f"; most of their time was outside {whose}, on the network or in this machine. A wire in place of "
                   "Wi-Fi, nothing else sending on the connection and pictures no larger than the policy reads shorten "
                   "it; ")
    return Row("slow", "answers in time", f"{len(late)} of {len(totals)} acts took longer than {said} an answer, so "
                                          f"the arm stands still between them{because}{_more_steps(policy)}")


def _pings_in_inference(url: str, headers: dict, ping_path: str, act: Any, idle_s: float,
                        acts: int = 3, every_s: float = 0.01, verify: Any = True) -> "tuple[Row, list]":
    """Pings on a connection of their own while acts run on the robot's. A server that answers none while its model runs
    holds one of them for most of the inference: an act whose slowest ping took half of what the act took past the idle
    round trip (and 20 ms more than that round trip) had its pings held, and the server holds them when most acts did.
    A ping answered before the act's request reached the server says nothing either way, so the median would not do.
    `act()` returns the time its server says it took (None where it says none); one ping each `every_s` at most, so a
    server on this machine is not kept busy answering them. Returns the row and each act's (time, server's time).
    `verify`: how the server's certificate is checked (a deployment's worker: the fingerprint the platform pinned)."""
    from ._core import proxy

    slowest, held, during, totals = [], 0, [], []

    with proxy.client(base_url=url, headers=headers, timeout=30.0, verify=verify) as probe:
        probe.get(ping_path)
        for _ in range(acts):
            finished, box = threading.Event(), {}

            def run() -> None:
                try:
                    box["began"] = time.perf_counter()
                    box["server"] = act()
                except Exception as e:
                    box["error"] = e
                finally:
                    box["ended"] = time.perf_counter()
                    finished.set()

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            pings = []
            while not finished.is_set():
                began = time.perf_counter()
                probe.get(ping_path)
                pings.append((began, time.perf_counter()))
                finished.wait(max(0.0, began + every_s - time.perf_counter()))
            thread.join()
            if "server" not in box:
                raise box.get("error") or RuntimeError("the act did not end")
            total = box["ended"] - box["began"]
            totals.append((total, box["server"]))

            these = [end - began for began, end in pings if began + 2 * idle_s < box["ended"]]
            if these:
                during += these
                slowest.append(max(these))
                held += max(these) >= max(idle_s + 0.02, 0.5 * (total - idle_s))
    if not slowest:
        return Row("--", "pings in inference", "each act was answered before a ping sent during it could be, so none "
                                               "says whether the server holds them"), totals
    if 2 * held <= len(slowest):
        return Row("ok", "pings in inference", f"answered while the model ran ({len(during)} pings in "
                                               f"{len(slowest)} acts)"), totals
    return Row("no", "pings in inference", f"held while the model ran: the slowest ping of {held} of {len(slowest)} "
                                           "acts waited for the act - the robot asks this ping whether an act much "
                                           "slower than its usual ones still runs, and with no answer takes the server "
                                           "for gone, sending the act again on another connection; serve() runs the "
                                           "model on a thread of its own"), totals


def _ping_status(url: str, headers: dict, verify: Any = True) -> int | None:
    """The status the server answers one ping with now, as this machine asks it (its token, where given; over HTTPS
    on the certificate `verify` pins); None when nothing answers: what a server that was not ready by the end of the
    wait says."""
    import httpx

    from ._core import proxy

    try:
        with proxy.client(timeout=5.0, verify=verify) as asking:
            return asking.get(url.rstrip("/") + PING, headers=headers).status_code
    except httpx.HTTPError:
        return None


def _verify(fingerprint: Optional[str]) -> Any:
    """How a server of your own's certificate is checked: pinned to `fingerprint` over HTTPS, else as httpx does."""
    from ._core.pinned_tls import build_pinned_ssl_context

    return build_pinned_ssl_context(fingerprint) if fingerprint else True


def _not_ready(url: str, wait_s: float, status: int | None, token: str | None) -> Row:
    """The server's line when the robot cannot act on it: its ping refused (401, 403: the token, with how to give one
    where none was), else not ready within `wait_s` - what its ping answered then, or that nothing did."""
    if status in (401, 403):
        hint = ": give it with --token" if not token else ""
        return Row("no", "server", f"refused this machine's ping ({status}){hint}")
    return Row("no", "server", f"{url} was not ready in {wait_s:g} s: "
                               + (f"its ping's answer is {status}" if status is not None else "nothing answered"))


def _worker_of(policy: Any) -> "tuple[Optional[str], Any, tuple]":
    """Where the robot's connection reaches its worker once wait_until_ready() opened it: the address it goes by, how
    the worker's certificate is checked (the fingerprint the platform pinned), and every address the worker answers on -
    (None, True, ()) while it holds none. Never said: a deployment's worker is named by its deployment alone."""
    worker = getattr(getattr(policy, "_t", None), "_worker", None)
    return getattr(worker, "_at", None), (getattr(worker, "_verify", None) or True), getattr(worker, "_addresses", ())


def _ports_row(goes_by: str, addresses: tuple, verify: Any) -> Row:
    """Each of a deployment's worker's ports, opened from here as the robot's stream opens it - its TCP connect, through
    the proxy its address has, then TLS and the pinned certificate: what this machine's network lets through."""
    from ._core import proxy, worker_addresses
    from ._core.worker_link import why_none_opened

    met = []
    for address in addresses:
        host = urlsplit(address).hostname or ""
        try:
            with proxy.connect(host, worker_addresses.port_of(address), 5.0) as raw:
                if urlsplit(address).scheme == "https":
                    verify.wrap_socket(raw, server_hostname=host).close()
        except Exception as e:
            met.append((address, e))
    why = why_none_opened(met)
    if len(met) == len(addresses):
        return Row("no", "ports", f"its worker was not reached from here: {why} - ask your network admin to "
                                  f"{worker_addresses.asks(addresses)}")
    said = f"the robot's stream goes by port {worker_addresses.port_of(goes_by)}"
    if met:
        return Row("ok", "ports", f"{said}: {why}")
    return Row("ok", "ports", f"{said}; this machine's network lets "
                              + " and ".join(f"port {worker_addresses.port_of(a)}" for a in addresses) + " through")


def _act_failed(e: Exception, source: str, name: Optional[str]) -> str:
    """What the robot's client raised for an act, in words for whoever reads a line of it, not the error itself: a
    policy's traceback, there an attribute, is put under the line; and where the hint is to read the logs of the
    deployment `name`, the command that does."""

    said = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
    hint, under = getattr(e, "hint", None), getattr(e, "remote_traceback", None)
    if name is not None and getattr(e, "code", None) == "policy_error" and "logs" in (hint or ""):
        said = said.replace(hint, f"{hint}: sequence policy logs {name}")
    if under:
        said = said.replace("this error's remote_traceback", "below") + "\n" + under.rstrip()
    return f"an act on the observation from {source} failed: {said}"


def _unsaid(text: str, url: Optional[str]) -> str:
    """`text` with a deployment's worker's address taken out of it, "its worker" in its place."""
    if not url:
        return text
    parts = urlsplit(url)
    for said in (url, parts.netloc, parts.hostname):
        if said:
            text = text.replace(said, "its worker")
    return text


def run(target: str, *, token: Optional[str] = None, api_key: Optional[str] = None, observation: Any = _NO_OBSERVATION,
        pings: int = 10, wait_s: float = 60.0, fingerprint: Optional[str] = None) -> "tuple[List[Row], int]":
    """Check the server at `target` - its address, or a deployment's name on GS's platform (the module's docstring):
    its rows, and the exit status they give. The server is reached as a robot reaches it - connect(), then
    wait_until_ready(), each act an observe() and the act() after it on the robot's stream - so what is measured is
    what the robot's own loop meets. `fingerprint`: an https:// server's certificate, which every request here
    accepts alone, as connect(fingerprint=) does."""
    import httpx

    from . import _SCHEMELESS, connect
    from ._core import proxy
    from ._core.server_token import token_of
    from ._core.transport import error_text
    from ._core.worker_stream import FORMAT as STREAM_FORMAT
    from ._core.worker_transport import FORMATS_HEADER
    from .errors import AuthError, CertPinError, InvalidRequest, PermissionDenied, SequencesError, Unavailable

    name = None if "://" in target else target
    if name is not None and _SCHEMELESS.fullmatch(name.strip()):

        return [Row("no", "server", f"{target} is not an address: give it as http://<host>:<port>")], 2
    if name is not None and token:
        return [Row("no", "server", "--token is a server of your own's: a deployment on GS's platform is reached by "
                                    "its name with the platform's key, --api-key")], 2
    if name is not None and fingerprint:
        return [Row("no", "server", "--fingerprint is an https:// server of your own's: a deployment on GS's platform "
                                    "is reached by its name, its connection pinned by the platform")], 2
    if name is None and api_key:
        return [Row("no", "server", f"--api-key is the platform's, and {target} is a server of your own: it is reached "
                                    "with its --token")], 2
    url: Optional[str] = target if name is None else None
    token = token_of(token) if name is None else None
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rows: List[Row] = []
    if name is None:
        try:

            policy = connect(target, token=token, fingerprint=fingerprint, wait=False)
        except (InvalidRequest, CertPinError) as e:
            return [Row("no", "server", str(e))], 2
    else:
        try:
            policy = connect(name, api_key=api_key, wait=False)
        except SequencesError as e:
            return [Row("no", "server", str(e))], 2
    policy._cameras_shown = True
    try:
        try:
            policy.wait_until_ready(timeout_s=wait_s)
        except SequencesError as e:
            if name is not None:

                said = f"{name} was not ready in {wait_s:g} s: {e}" if isinstance(e, Unavailable) else str(e)
                return [Row("no", "server", said)], 2
            if isinstance(e, (AuthError, PermissionDenied)):
                return [_not_ready(url, wait_s, e.status, token)], 2
            if isinstance(e, InvalidRequest):
                return [Row("no", "server", str(e))], 2
            if isinstance(e, Unavailable):

                return [_not_ready(url, wait_s, _ping_status(url, headers, _verify(fingerprint)), token)], 2
            raise

        verify: Any = _verify(fingerprint)
        if name is not None:


            url, verify, addresses = _worker_of(policy)
            if url is None:
                return [Row("no", "server", f"{name} is ready, and its connection holds no worker")], 2
            ports = _ports_row(url, addresses, verify)
            if ports.status == "no":
                return [ports], 2
            if len(addresses) > 1:
                rows.append(ports)



        with httpx.Client(base_url=url, headers=headers, timeout=10.0,
                          transport=proxy.transport(verify=verify, socket_options=window.socket_options())) as client:
            answered = []
            for _ in range(max(1, pings)):
                began = time.perf_counter()
                response = client.get(PING)
                answered.append(time.perf_counter() - began)
        idle, status, identity = statistics.median(answered), response.status_code, _identity(response)


        named = {part.strip().lower() for part in response.headers.get(FORMATS_HEADER, "").split(",")}
        streams = STREAM_FORMAT in named
        stream = (f"takes the robot's stream ({STREAM_FORMAT})" if streams else
                  f"does not take the robot's stream (no {STREAM_FORMAT} in {FORMATS_HEADER}), which connect() sends "
                  "observations and acts on: serve() takes it on Python 3.10 or later, where its contract, "
                  "sequence_ai.base, comes with sequence-ai")
        if name is not None:
            rows.append(Row("ok" if status == 200 and streams else "no", "server",
                            f"{name}, a deployment on GS's platform: its worker answers {PING} with {status} and "
                            f"{stream}"))
        elif identity:
            rows.append(Row("ok" if status == 200 and streams else "no", "server",
                            f"{identity}; it answers {PING} with {status} and {stream}"))
        else:
            rows.append(Row("no", "server", f"answers {PING} with {status} but does not say it is serve() (no server "
                                            "named in its JSON): if serve() was started there, another program answers "
                                            f"at this address; it {stream}"))
        tcp = _tcp_connect_s(url)
        rows.append(_network_row(policy, len(answered), idle, tcp is not None))


        rows.append(Row("ok", "route", f"the robot's stream goes {_unsaid(proxy.route(url), url)}"))
        rows += _window_rows()
        rows.append(_wifi_row())
        rows.append(Row("ok", "pings when idle", f"connect() pings on the robot's stream after each {_ms(0.1)} of idle "
                                                 "time, from its first observation until 60 s after its last "
                                                 "observation or act, which keeps the connection, and the Wi-Fi radio, "
                                                 "from going idle")
                    if streams else
                    Row("--", "pings when idle", _NO_STREAM))
        source = "--observation"
        if observation is _NO_OBSERVATION:
            observation = None
            if name is not None and streams:
                observation = _saved_observation(policy, name)
                source = "the deployment's saved sample"
        if observation is None and name is None:
            try:
                with proxy.client(base_url=url, headers=headers, timeout=10.0, verify=verify) as client:
                    response = client.get("/example")
                if response.status_code == 200:
                    observation, source = msgpack_io.unpack(response.content), "GET /example"
            except (httpx.HTTPError, msgpack_io.MsgpackError):
                observation = None

        if observation is None or not streams:
            needs = ("--observation FILE (a deployment's worker hands out none)" if name is not None else
                     "--observation FILE, or a server that hands one out at GET /example")
            why = f"needs an observation: {needs}" if observation is None else _NO_STREAM
            rows += [Row("--", line, why) for line in ("pings in inference", "server time", "first act",
                                                       "answers in time")]
        else:
            def act() -> float | None:
                """One act, and the seconds its worker says it took - stats()'s worker_us: its answer's handler_ms, from
                the act's last byte to its answer - or None where it says none."""
                before = policy.stats()["latency_us"]["worker_us"]["total"]
                policy.observe(observation)
                policy.act()
                worker = policy.stats()["latency_us"]["worker_us"]
                return worker["last"] / 1e6 if worker["total"] > before else None

            try:
                began = time.perf_counter()
                first_server = act()
                first = time.perf_counter() - began
                row, totals = _pings_in_inference(url, headers, PING, act, idle, verify=verify)
            except Exception as e:


                if not isinstance(e, SequencesError) and getattr(e, "code", None) != "policy_error":
                    raise
                rows.append(Row("no", "act", _unsaid(_act_failed(e, source, name), url if name is not None else None)))
                return rows, 1
            rows.append(row)
            took = statistics.median(t for t, _ in totals)
            said = sorted((t, server) for t, server in totals if server is not None)
            if not said:
                rows.append(Row("no", "server time", "the server does not say how long it took (no handler_ms in "
                                                     "its answers' perf): the robot cannot tell its time from the "
                                                     "network's"))
            elif name is None:
                t, server = said[len(said) // 2]
                rows.append(Row("ok", "server time", f"the server says it took {_ms(server)} of a {_ms(t)} act; "
                                                     "the rest was outside it, on the network and in this machine"))
            else:

                server = said[len(said) // 2][1]
                rows.append(Row("ok", "server time", f"its worker says it took {_ms(server)} of an act; the rest was "
                                                     "outside it, on the network and in this machine"))
            if name is None:
                rows.append(Row("ok", "first act", f"{_ms(first)}, the next ones {_ms(took)} (observation from "
                                                   f"{source})"))
            elif first_server is not None and said:
                rows.append(Row("ok", "first act", f"its worker took {_ms(first_server)} on the first act, "
                                                   f"{_ms(statistics.median(s for _, s in said))} on the next ones "
                                                   f"(observation from {source})"))
            else:
                rows.append(Row("--", "first act", "its worker says nothing of its time, and an act's whole time "
                                                   "holds the network's"))
            rows.append(_in_time_row(policy, totals, "its worker" if name is not None else "the server"))
    except httpx.HTTPError as e:
        rows.append(Row("no", "server", _unsaid(f"{type(e).__name__}: {error_text(e)}",
                                                url if name is not None else None)))
        return rows, 2
    finally:
        policy.close()
    return rows, (1 if any(row.status == "no" for row in rows) else 0)



DESCRIPTION = ("What is on, and what is not, between this machine and a policy server - or a deployment on GS's "
               "platform, by its name.")


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The check's arguments on `parser`: the same on `sequence check` as on `python -m sequence_ai.check`."""
    parser.add_argument("target", metavar="URL|NAME",
                        help="the server, e.g. http://<gpu>:8000, or a deployment's name on GS's platform")
    parser.add_argument("--token", help="the server's token (none given: $SEQ_SERVE_TOKEN): sent to the address given, "
                                        "and nowhere else")
    parser.add_argument("--fingerprint", help="an https:// server's certificate fingerprint, the SHA-256 it printed "
                                              "as it started (sequence serve --tls): the only certificate accepted")
    parser.add_argument("--api-key", help="the platform's key, for a deployment by its name (else $SEQUENCES_API_KEY)")
    parser.add_argument("--observation", help="an observation to send: msgpack, .npz or .json (by default, use the "
                                              "deployment's saved sample or the server's example)")
    parser.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the server to be ready")
    return parser


def report(args: argparse.Namespace) -> int:
    """The check of `args` (add_arguments'), its lines printed: the exit status - what `sequence check` and `python -m
    sequence_ai.check` both end with."""
    from ._core.printable import printable

    observation = _observation_from(args.observation) if args.observation else _NO_OBSERVATION
    rows, status = run(args.target, token=args.token, api_key=args.api_key, observation=observation, wait_s=args.wait,
                       fingerprint=args.fingerprint)
    width, mark = max(len(row.name) for row in rows), max(3, *(len(row.status) for row in rows))
    print(f"sequence-ai check: {args.target}\n")
    for row in rows:

        print(printable(f"  {row.status:<{mark}} {row.name:<{width}}  {row.detail}"))
    return status


def main(argv: Optional[List[str]] = None) -> None:
    """`python -m sequence_ai.check URL|NAME [--token TOKEN [--fingerprint SHA256] | --api-key KEY] [--observation
    FILE]`, which `sequence check` is too: the module's docstring."""
    parser = add_arguments(argparse.ArgumentParser(prog="python -m sequence_ai.check", description=DESCRIPTION))
    raise SystemExit(report(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
