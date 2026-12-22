# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A Linux robot whose window restarts after a pause (tcp_slow_start_after_idle 1, no BBR) still sends a 24 KB
observation after one in one round trip, because the stream pings within each retransmission timeout, whether or not
its server answers them. Measured on this machine's loopback with a 1500-byte MTU and a 40 ms round trip (tc netem);
Linux as root only, skipped elsewhere:

    sudo python -m pytest -q tests/network/test_window_kept_linux.py
"""
from __future__ import annotations

import os
import shutil
import socket
import statistics
import subprocess
import sys
import time

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("sequence_ai.base")

import sequence_ai  # noqa: E402
from sequence_ai._core import worker_transport  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from tests.network.test_check import Silent  # noqa: E402
from tests.network.test_stream import _serving  # noqa: E402

ONE_WAY_MS = 20                     # netem on the loopback delays each packet once: a 40 ms round trip
RTT_MS = 2 * ONE_WAY_MS
MTU = 1500                          # a 24 KB observation is 17 packets, past a restarted window of 10
OBSERVATION = 24_000
PAUSE_S = 1.0                       # four retransmission timeouts of 240 ms: a restarted window is down to 10 packets
TRIES = 7


def _run(*cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=10)


def _lo_mtu() -> int:
    with open("/sys/class/net/lo/mtu") as f:
        return int(f.read())


@pytest.fixture(scope="module")
def link():
    """The loopback as a robot's link: a 1500-byte MTU and a 40 ms round trip, put back after. It shapes this machine's
    loopback while the module runs, so run it where nothing else needs it: a container."""
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux's send window: this machine is not Linux")
    if shutil.which("tc") is None or shutil.which("ip") is None:
        pytest.skip("needs ip and tc (iproute2)")
    try:
        with open("/proc/sys/net/ipv4/tcp_slow_start_after_idle") as f:
            restarts = f.read().strip() == "1"
        with open("/proc/sys/net/ipv4/tcp_congestion_control") as f:
            congestion = f.read().strip()
    except OSError:
        pytest.skip("this machine hides its TCP settings (/proc/sys/net/ipv4)")
    if not restarts:
        pytest.skip("net.ipv4.tcp_slow_start_after_idle is 0 here: no window restarts after a pause")
    if congestion not in ("cubic", "reno"):
        pytest.skip(f"this machine's connections use {congestion}, which keeps the window through a pause by itself")
    if "noqueue" not in _run("tc", "qdisc", "show", "dev", "lo").stdout:
        pytest.skip("the loopback has a queueing discipline of its own, left as it is")
    mtu = _lo_mtu()
    try:
        if _run("ip", "link", "set", "lo", "mtu", str(MTU)).returncode != 0:
            pytest.skip("needs CAP_NET_ADMIN to shape the loopback (run as root)")
        netem = _run("tc", "qdisc", "replace", "dev", "lo", "root", "netem", "delay", f"{ONE_WAY_MS}ms")
        if netem.returncode != 0:
            pytest.skip(f"tc netem refused: {netem.stderr.strip()}")
        yield
    finally:
        _run("tc", "qdisc", "del", "dev", "lo", "root")
        _run("ip", "link", "set", "lo", "mtu", str(mtu))


@pytest.fixture
def cubic(monkeypatch):
    """No BBR on the robot's connection: as root the SDK's setsockopt would load tcp_bbr, which keeps the window by
    itself."""
    monkeypatch.setattr(worker_transport, "_bbr_options", lambda: None)


def _quick(observation):
    return {"n": len(observation)}


SLOW_S = 0.6                        # past two retransmission timeouts of 240 ms: alone it restarts the window to 10


def _slow(observation):
    time.sleep(SLOW_S)
    return {"n": len(observation)}


def _congestion(policy) -> str:
    sock = policy._t._worker._stream._sock
    return sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, 16).split(b"\0", 1)[0].decode()


def _times(policy, pause_s: float) -> list:
    """Each try: the pause, then an observation of OBSERVATION random bytes and the act after it, timed in ms."""
    took = []
    for _ in range(TRIES):
        if pause_s:
            time.sleep(pause_s)
        began = time.perf_counter()
        policy.observe({"pad": os.urandom(OBSERVATION)})
        policy.act()
        took.append((time.perf_counter() - began) * 1000.0)
    return took


def _cost(policy_fn, pauses=(0.0, PAUSE_S), app=serving.App) -> list:
    """The median observation and act after each pause in `pauses` (0: right after the last), on one connection."""
    with _serving(app(policy_fn)) as url:
        policy = sequence_ai.connect(url)
        try:
            _times(policy, 0.0)                         # the window grown as a robot's is, acting
            assert _congestion(policy) != "bbr"
            return [statistics.median(_times(policy, pause_s)) for pause_s in pauses]
        finally:
            policy.close()


def test_an_observation_after_a_pause_goes_up_in_one_round_trip(link, cubic):
    hot, paused = _cost(_quick)
    assert paused - hot < RTT_MS / 2, (f"after a {PAUSE_S} s pause an observation and act took {paused:.1f} ms, "
                                       f"{hot:.1f} ms right after the last: a round trip more ({RTT_MS} ms)")


def test_so_it_does_while_the_policy_takes_longer_than_a_retransmission_timeout(link, cubic):
    """The pings go on while an act waits for its answer: 0.6 s of inference alone would restart the window. Held to
    a quick policy's act plus the inference: without the pings every act to this policy pays the round trip."""
    hot, = _cost(_quick, (0.0,))
    paused, = _cost(_slow, (PAUSE_S,))
    took = paused - SLOW_S * 1000.0
    assert took - hot < RTT_MS / 2, (f"after a {PAUSE_S} s pause an observation and act to a policy of {SLOW_S} s took "
                                     f"{took:.1f} ms besides it, a quick policy's {hot:.1f} ms right after the last: a "
                                     f"round trip more ({RTT_MS} ms)")


def test_so_it_does_where_the_server_answers_no_ping_while_its_model_runs(link, cubic):
    """The pings wait for no answer: a server whose model holds its event loop answers none till it is done, its kernel
    acknowledges each all the same, and the observation right after the act goes up in one round trip."""
    hot, = _cost(_quick, (0.0,))
    held, = _cost(_slow, (0.0,), app=Silent)
    took = held - SLOW_S * 1000.0
    assert took - hot < RTT_MS / 2, (f"right after an act of {SLOW_S} s whose server answered no ping while it ran, an "
                                     f"observation and act took {took:.1f} ms besides it, a quick policy's {hot:.1f} "
                                     f"ms: a round trip more ({RTT_MS} ms)")


def test_without_the_pings_that_inference_alone_costs_the_round_trip(link, cubic, monkeypatch):
    """What the test above would see if the robot fell silent while the server answers nothing."""
    monkeypatch.setattr(worker_transport, "_WARM_EVERY_S", 0)
    hot, = _cost(_quick, (0.0,))
    held, = _cost(_slow, (0.0,), app=Silent)
    took = held - SLOW_S * 1000.0
    assert took - hot > RTT_MS * 3 / 4, (f"without pings, right after an act of {SLOW_S} s an observation and act took "
                                         f"{took:.1f} ms besides it, against {hot:.1f} ms")


def test_without_the_pings_the_same_observation_takes_a_round_trip_more(link, cubic, monkeypatch):
    """Without the pings Linux restarts the window after the pause: the round trip the tests above would see."""
    monkeypatch.setattr(worker_transport, "_WARM_EVERY_S", 0)
    hot, paused = _cost(_quick)
    assert paused - hot > RTT_MS * 3 / 4, (f"without pings, an observation and act after a {PAUSE_S} s pause took "
                                           f"{paused:.1f} ms against {hot:.1f} ms right after the last")
