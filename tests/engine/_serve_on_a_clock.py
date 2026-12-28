# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
`sequence serve` with a fleet of robots in front of it, on a clock of its own: the policy built from its folder and
served by the App itself - its warm-up, its seats, its batches and its data plane - with every second of the policy's
work and of its robots' taken at once. tests/engine/test_serve_frames.py runs it as a process of its own, for the clock
is the whole process's: the time module is given it before anything else reads one.

    echo '[{"frame_ms": 8.0}]' | python tests/engine/_serve_on_a_clock.py        # a line of JSON a fleet

Each fleet: {"frame_ms": what one frame takes, None: a policy with no observe function, "robots_ms": what one of the
robots' takes, where not as long as its sample's (None: as long), "acts_ms": {batch size: ms},
"hz", "valid", "replan": how its answers play, "lazy": its observe function hands its GPU the work and returns after
1 ms, "robots": how many come (None: as many as the server says it seats), "camera_hz": how many frames a second each
sends (None: hz), "stays": one refused keeps its camera on and asks again a second later, "first_leaves_s": when the
first robot stops for good (None: with the others), "says_trip": each act says how far its robot is, "seconds"}.
"""
import threading
import time

NOW, WORKED = [1000.0], [0.0]                    # the clock, and how far the call that runs on the policy's thread is
_really_sleep, _main = time.sleep, threading.get_ident()


def _sleep(seconds: float) -> None:
    if threading.get_ident() != _main:
        return _really_sleep(seconds)            # a thread that waits for something of this machine
    WORKED[0] += max(0.0, seconds)


time.perf_counter = time.monotonic = lambda: NOW[0] + WORKED[0]
time.sleep = _sleep

import asyncio  # noqa: E402
import concurrent.futures  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

FLEET = {"frame_ms": 8.0, "robots_ms": None, "acts_ms": {"1": 30.0, "2": 34.0, "4": 42.0}, "hz": 30.0, "valid": 50,
         "replan": 25, "lazy": False, "robots": None, "camera_hz": None, "stays": False, "first_leaves_s": None,
         "says_trip": True, "seconds": 30.0}
CODE = '''
import time
import numpy as np
import seq
import _serve_on_a_clock as clock


@seq.policy(name="fleet_user", hz={hz}, action_chunk_valid_len={valid}, action_chunk_replan_at={replan})
class FleetUser(seq.Policy):
    @seq.sample
    def sample(self) -> list:
        return [("observe", {{"state": np.zeros(7)}}), ("act",)]
{observe}
    def _acts(self, n: int) -> list:
        clock.GPU.settle()
        clock.GPU.works(next(ms for size, ms in {acts} if size >= n))
        return [{{"actions": [[0.0] * 7] * {valid}}} for _ in range(n)]
'''
OBSERVE = '''
    @seq.observe
    def see(self, obs, episode) -> None:
        clock.GPU.{how}({robots_ms} if obs["state"][0] else {frame_ms})

    @seq.concurrent(sizes={sizes})
    @seq.infer
    def infer(self, episode: list) -> list:
        return self._acts(len(episode))
'''
NEWEST = '''
    @seq.concurrent(sizes={sizes}, collate=False)
    @seq.infer
    def infer(self, obs: list) -> list:
        return self._acts(len(obs))
'''


class Gpu:
    """The one GPU: what it was handed and is not done with, and all it worked, in seconds."""

    def __init__(self) -> None:
        self.free_at = self.worked = 0.0

    def works(self, ms: float) -> None:
        self.worked += ms / 1000.0
        time.sleep(ms / 1000.0)

    def is_handed(self, ms: float) -> None:
        self.free_at = max(self.free_at, time.perf_counter()) + ms / 1000.0
        self.worked += ms / 1000.0
        time.sleep(0.001)

    def settle(self) -> None:
        time.sleep(self.free_at - time.perf_counter())


GPU = Gpu()


class Thread(concurrent.futures.Executor):
    """The policy's thread on the clock: a call at a time, in order, each as long as it says it works."""

    def __init__(self) -> None:
        self._waiting, self._busy = [], False

    def submit(self, call, *args):
        done = concurrent.futures.Future()
        self._waiting.append((done, call, args))
        self._next()
        return done

    def _next(self) -> None:
        while self._waiting and not self._busy:
            done, call, args = self._waiting.pop(0)
            if not done.set_running_or_notify_cancel():
                continue
            self._busy, raised, answer = True, None, None
            try:
                answer = call(*args)
            except Exception as e:  # noqa: BLE001 - the server's to say
                raised = e
            took, WORKED[0] = WORKED[0], 0.0
            asyncio.get_running_loop().call_later(took, self._ended, done, answer, raised)

    def _ended(self, done, answer, raised) -> None:
        self._busy = False
        done.set_exception(raised) if raised is not None else done.set_result(answer)
        self._next()

    def shutdown(self, wait=True, *, cancel_futures=False) -> None:
        pass


class AtOnce(concurrent.futures.Executor):
    """The thread counts run on: a count takes none of the clock."""

    def submit(self, call, *args):
        done = concurrent.futures.Future()
        try:
            done.set_result(call(*args))
        except Exception as e:  # noqa: BLE001
            done.set_exception(e)
        return done


def on_the_clock(main) -> None:
    loop = asyncio.SelectorEventLoop()
    select = loop._selector.select

    def waits(timeout=None):
        NOW[0] += timeout or 0.0
        return select(0 if timeout is not None else 10.0)

    loop._selector.select = waits
    asyncio.set_event_loop(loop)
    loop.run_until_complete(main)


async def request(app, method: str, path: str, body: bytes = b"", headers=()) -> tuple:
    parts, sent = [body], []

    async def receive():
        if parts:
            return {"type": "http.request", "body": parts.pop(0), "more_body": False}
        await asyncio.sleep(3600.0)

    async def send(message) -> None:
        sent.append(message)

    given = [(k.lower().encode(), str(v).encode()) for k, v in (*headers, ("Content-Length", len(body)))]
    await app({"type": "http", "method": method, "path": path, "headers": given, "query_string": b""}, receive, send)
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:])


async def robot(app, n: int, of: dict, begins: float, ends: float, out: dict) -> None:
    """One robot 20 ms away, as the platform's client sends for it: its camera's frames as they are made, and an act
    every `replan` steps, or as soon as the last is answered - one the server is too busy for asked again after a
    second. out[n]: how many it was answered, how long it stood still in seconds, past its first three, and why it had
    no seat."""
    who, sent, stands, runs_out, over, first, acts = f"r{n}", [0], 0.0, None, False, None, 0
    named = [("X-Seq-Session", who), ("Content-Type", "application/json")]
    trip = [("X-Seq-Outside-Ms", 20)] if of["says_trip"] else []

    async def post(seq: int) -> None:
        await asyncio.sleep(0.01)
        await request(app, "POST", "/observe", json.dumps(
            {"episode_id": f"e{n}", "frames": [{"seq": seq, "inputs": {"state": [1.0] * 7}}]}).encode(), named)

    async def camera() -> None:
        posts = set()
        while not over:
            posts.add(asyncio.ensure_future(post(sent[0])))
            sent[0] += 1
            await asyncio.sleep(max(0.0, begins + sent[0] / (of["camera_hz"] or of["hz"]) - time.perf_counter()))
        await asyncio.gather(*posts)

    await asyncio.sleep(max(0.0, begins - time.perf_counter()))
    films, asks, refused = asyncio.ensure_future(camera()), begins, None
    while asks < ends:
        await asyncio.sleep(max(0.0, asks - time.perf_counter()))
        asked = time.perf_counter()
        left = [] if runs_out is None else [("X-Seq-Chunk-Left-Ms", int(max(0.0, runs_out - asked) * 1000.0))]
        await asyncio.sleep(0.01)
        status, body = await request(app, "POST", "/act", json.dumps(
            {"call": "act", "episode_id": f"e{n}", "seq": sent[0]}).encode(),
            [*named, *trip, ("Accept", "application/msgpack"), *left])
        await asyncio.sleep(0.01)
        now = time.perf_counter()
        first = asked if first is None else first
        if status != 200:
            said = json.loads(body)
            if (said.get("details") or {}).get("reason") == "not_seated":
                refused = said["detail"]
                if not of["stays"]:
                    break
            asks = now + 1.0
            continue
        if runs_out is not None and first > ends - of["seconds"] + 3.0:
            stands += max(0.0, now - max(runs_out, first))
        runs_out, asks, first = asked + of["valid"] / of["hz"], max(asked + of["replan"] / of["hz"], now), None
        acts += 1
    if first is not None and refused is None:               # it asked, and was not answered to the end
        stands += max(0.0, ends - max(runs_out or first, first))
    over = True
    await films
    out[n] = {"stood_s": round(stands, 3), "refused": refused, "acts": acts}


class Said(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list = []

    def emit(self, record) -> None:
        self.lines.append([record.levelname, record.getMessage()])


async def fleet(given: dict, out: dict) -> None:
    from seq import serve_local
    from sequence_ai.engine import frames, slack
    from sequence_ai.engine.serve import App

    of, said, frames.settle = {**FLEET, **given}, Said(), GPU.settle
    log = logging.getLogger("sequence_ai.serve")
    log.setLevel(logging.INFO)
    log.handlers, log.propagate = [said], False
    acts = sorted((int(size), ms) for size, ms in of["acts_ms"].items())
    sizes = [size for size, _ in acts]
    observe = NEWEST.format(sizes=sizes) if of["frame_ms"] is None else OBSERVE.format(
        sizes=sizes, frame_ms=of["frame_ms"], robots_ms=of["robots_ms"] or of["frame_ms"],
        how="is_handed" if of["lazy"] else "works")
    folder = pathlib.Path(tempfile.mkdtemp())
    (folder / "policy.py").write_text(CODE.format(hz=of["hz"], valid=of["valid"], replan=of["replan"], acts=acts,
                                                  observe=observe))
    served = serve_local.build(folder)
    app = App(served.call, batch=served.batch, example=served.example, examples=served.examples, copy=served.copy,
              cuda_graphs=False, whole_graph=False, **served.plays)
    app._thread, app._fleet._counter = Thread(), AtOnce()
    app._plane.copy.attach(app._thread)
    await request(app, "GET", "/ping")
    while not app.ready:
        if app.failure is not None:
            raise app.failure
        await asyncio.sleep(0.01)
    seats = json.loads((await request(app, "GET", "/ping"))[1])["seats"]
    robots = seats if of["robots"] is None else of["robots"]
    begins, GPU.worked, ended = time.perf_counter() + 0.1, 0.0, {}
    ends = begins + of["seconds"]
    await asyncio.gather(*(robot(app, n, of, begins + of["replan"] / of["hz"] * (n * 0.618 % 1.0),
                                 ends if n or of["first_leaves_s"] is None else begins + of["first_leaves_s"], ended)
                           for n in range(robots)))
    busy = GPU.worked / (time.perf_counter() - begins)
    of_acts = {size: app._fleet._acts.post_ms(size, slack.Table()) for size, _ in acts}
    out.update(seats=seats, robots=robots, counts_frames=app._fleet.frames is not None,
               stood_s=[ended[n]["stood_s"] for n in range(robots)],
               acts=[ended[n]["acts"] for n in range(robots)],
               refused=[ended[n]["refused"] for n in range(robots) if ended[n]["refused"]], busy=round(busy, 3),
               seats_after=json.loads((await request(app, "GET", "/ping"))[1])["seats"], said=said.lines,
               acts_ms={size: round(ms, 1) for size, ms in of_acts.items() if ms is not None})
    app.close()


if __name__ == "__main__":
    sys.modules["_serve_on_a_clock"] = sys.modules["__main__"]
    for each in json.load(sys.stdin):
        came_out: dict = {}
        on_the_clock(fleet(each, came_out))
        print(json.dumps(came_out), flush=True)
