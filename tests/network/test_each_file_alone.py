# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Each network component is one file that works by itself, as the README, docs/components.md and
docs/parts-for-a-server-you-already-run.md say: copied alone into an empty folder, with sequence-ai not importable, it
imports and does what it is for.

    python -m pytest -q tests/network/test_each_file_alone.py
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import textwrap

import pytest

import sequence_ai

HERE = pathlib.Path(sequence_ai.__file__).parent / "network"
# what is run of each past its import: each part that needed another file of the package
RUN = {
    "window": "window.warn('said')",
    "wifi_power": "wifi_power.warn('said')",
    "ping": """
        import asyncio
        import websockets
        async def go():
            async def echo(connection):
                await connection.send(await connection.recv())
            async with ping.serve(echo, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                async with websockets.connect(f"ws://127.0.0.1:{port}") as robot:
                    await robot.send("x")
                    assert await robot.recv() == "x"
        asyncio.run(go())
    """,
    "one_write": """
        import asyncio, http.client, threading, time, uvicorn
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
            await send({"type": "http.response.body", "body": b"ok"})
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, http=one_write.one_write_http(),
                                               lifespan="off", log_level="error"))
        thread = threading.Thread(target=server.run)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        robot = http.client.HTTPConnection("127.0.0.1", server.servers[0].sockets[0].getsockname()[1], timeout=10)
        robot.request("GET", "/")
        assert robot.getresponse().read() == b"ok"
        server.should_exit = True
        thread.join(10)
    """,
}


@pytest.mark.parametrize("name", ["bind", "frames", "latency_stats", "msgpack_io", "one_write", "ping", "tcp_link",
                                  "websocket", "wifi_power", "window"])
def test_a_component_copied_alone_works(name, tmp_path):
    if name in ("ping", "one_write"):
        pytest.importorskip("websockets" if name == "ping" else "uvicorn")
    shutil.copy(HERE / f"{name}.py", tmp_path / f"{name}.py")
    (tmp_path / "use.py").write_text(
        "import sys\nsys.modules['sequence_ai'] = None            # as where it is not installed\n"
        f"import {name}\n" + textwrap.dedent(RUN.get(name, "")))
    ran = subprocess.run([sys.executable, "use.py"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
