# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What the tests of a robot that is recorded share: a policy's folder on a real server of this machine, and a camera's
picture.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time

import numpy as np

from seq import serve_local
from sequence_ai.engine import serve as serving

HZ = 50
POLICY = """
import numpy as np
import seq

HANDED = []


@seq.policy(name="towels-user", hz=@HZ@)
class TowelsUser(seq.Policy):
    '''Eight steps on from where the joints are.'''

    @seq.infer
    def infer(self, obs: dict):
        HANDED.append(obs)
        return np.asarray(obs["state"], np.float32) + 0.01 * np.arange(1, 9, dtype=np.float32)[:, None]
"""


@contextlib.contextmanager
def served(folder, hz=HZ, policy=POLICY):
    """A policy's folder on a real server of this machine, as `sequence serve` serves it - or, with no `hz`, a function
    as serve() does: its address."""
    if hz is None:
        app = serving.App(lambda obs: np.zeros((8, 3), np.float32))
    else:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "policy.py").write_text(policy.replace("@HZ@", str(hz)))
        sys.modules.pop("policy", None)
        built = serve_local.build(folder)
        app = serving.App(built.call, copy=built.copy)
    server, sockets = serving._uvicorn(app, "warning"), serving._listen("127.0.0.1", 0)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield serving._url(sockets[0])
    finally:
        server.should_exit = True
        thread.join(10)
        app.close()


def scene(i, h=96, w=128):
    """A picture that moves with i, by more than a video codec moves it."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([(20 + 5 * i + 0 * xx) % 230, 40 + xx, 200 - yy], -1).astype(np.uint8)
