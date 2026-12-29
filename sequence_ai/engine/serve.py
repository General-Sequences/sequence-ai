# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy server in one call: your model as a function, served to robots elsewhere - what `sequence serve` runs a
@seq.policy class on.

    from sequence_ai.engine.serve import serve

    def policy(observation):                     # your model: one observation in, what the robot needs out
        return model(observation["image"], observation["state"])   # its actions, one a step

    serve(policy, port=8000, example=observation)

On the robot, sequence_ai.connect("http://127.0.0.1:8000", token="...") - this machine's address on your network in
place of 127.0.0.1 from another machine, and the token serve() prints as it starts - gives the same Policy a deployed
policy's name gives: observe(observation) as the robot makes each, act() when it wants an answer.

In one sentence: serve() listens on every address of this machine → a robot opens its stream (GET /stream, a
WebSocket) → each observation goes on it as it is made (POST /observe: a sequence_ai.Video item as video), kept in order
by episode and turned back on a thread of its own (engine.data_plane) → each act names how many observations of its
episode came before it (POST /act, {"call": "act", "episode_id", "seq"}) → once those are in, the policy is called with
the newest on the thread that called serve(), one call at a time (with `batch`, on a list of the observations waiting) →
its output goes back in msgpack, numpy arrays as arrays, with how long the server took ({"outputs", "perf"}) - in JSON,
its arrays as lists, to a request whose Accept does not name msgpack.

What each part does by default, and how to change it:

    one call at a time   the policy runs on the thread that called serve(), one call at a time; acts     -
                         that arrive meanwhile wait their turn, in order
    batching             off; with batch, the acts that wait while the policy runs go in one call,    batch=[1, 2, 4, 8]
                         none held back for more
    addresses            every address of this machine: 0.0.0.0, and :: where it has IPv6             host="127.0.0.1"
    the robot's stream   each robot's observations and acts on one WebSocket (GET /stream), each        -
                         message answered as a request; the robot pinged every 60 s, let go 20 s after
                         a ping it did not answer; X-Seq-Act-Formats names it on every answer
    an act sent twice    run once: the same act under its request id (X-Seq-Request-Id) - on another     -
                         of the robot's lines, or sent again after its answer was lost - is handed
                         the first's answer, while it runs and for KEPT_S after
    observations         kept by episode, in order, the robot's Video, Depth and Tactile items turned    -
                         back into the arrays they were; one that is missing is asked for again, an
                         act waiting for it (engine.data_plane, engine.stream)
    ping                 GET /ping is answered at once, even while the policy runs: 503 with          -
                         Retry-After until the warm-up is done, then 200 with what it is, as JSON
                         (server, version, up_s, pid, policy, and the speed-ups on: optimized; with
                         `example`, whether its robots may send video: video); with hz, a ping that
                         names a robot with no seat, and none free for it, 503 not_seated with why
    identity             X-Seq-Server: sequence-ai/<version> on every response                        -
    warm-up              with `example`, the policy runs on it twice at each batch size before        example=None
                         /ping says ready, and GET /example hands it out; with hz, a warning where
                         its answer holds fewer steps than a robot plays of each; where it holds a
                         camera's picture, PyAV loaded once ready, on a thread of its own
    speed-ups            during the warm-up, those that keep the policy's outputs exactly as they     cuda_graphs=False
                         are - CUDA graphs of its modules, and of its whole run - each checked on     whole_graph=False
                         `example` (or `examples`) and kept where it is faster (engine.optimize);
                         /ping says which are on. Those that change the outputs are yours to turn     torch_compile=True
                         on, each with the difference you accept                                      tolerance=1e-3
    inputs               numpy arrays as arrays, each the policy's own to write into                  -
    outputs              torch tensors and JAX arrays come back as numpy arrays (bfloat16 as          -
                         float32), copied on the policy's thread
    one write            each response leaves in one write (one_write)                                -
    server time          each answer's perf: handler_ms, from the act's last byte to its answer, and  -
                         inference_ms, the policy call's
    recording            the last minute of the robots' steps in memory, for a recorder to read as     record=False
                         they come (GET /record: engine.recorder, network.record)
    token                $SEQ_SERVE_TOKEN where it is set, else one made as it starts and printed      token="...",
                         whole; none where serve() listens on this machine's loopback alone,           token=""
                         where `sequence serve` makes one all the same
    TLS                  off: plain HTTP. With tls=True, HTTPS on a certificate made once for this     tls=True
                         user and kept (engine.tls), whose SHA-256 fingerprint it prints: a robot
                         pins it, connect("https://...", fingerprint=...), and accepts no other
    keep-alive           an idle connection is kept open 5 minutes                                    -
    each robot's time    off: no act waits for another. Told how a robot plays an answer, an act      hz=20, ...
                         waits for others only as long as its own robot's answer leaves it time, and
                         a far robot's act goes first, apart, where a batch with the others would make
                         it late (engine.slack.Aligner)
    seats                with hz: a robot is let in at its first act only where every robot let in    -
                         is still answered in time however their acts fall, each by its own round
                         trip, none put out for it (engine.slack.Seating); any other is refused 503,
                         saying why
    several processes    one; started by a launcher as several (torchrun: WORLD_SIZE, RANK,            torchrun
                         MASTER_ADDR, MASTER_PORT), rank 0 serves the robots and every call of the
                         policy goes to every rank first, each running it on its part of the model;
                         a rank that leaves halts them all, each act after refused, saying why
                         (engine.ranks)

Each robot's time and its seat (`hz`, with `action_chunk_valid_len` or `action_chunk_replan_at`, as @seq.policy declares
them; `example` times the batches): the warm-up times each listed batch size, from the smallest up to the first that no
robot could wait for (engine.slack.measure's rules: one untimed run, then slack.RUNS) → a robot's Policy takes them from
/ping and names its robot on each request (X-Seq-Session: a robot's episodes are its own by it, data_plane.kept_id),
with, on each act, the network latency its acts spend outside the server (X-Seq-Outside-Ms) and what is left of the
answer it plays as it asks (X-Seq-Chunk-Left-Ms) → at a robot's
first act it is seated if the robots seated and it are all answered in time
however their acts fall, each by its own network latency (slack.Seating, which runs them on a clock from every start),
none of them put out for it; else that act is refused 503, unavailable, reason not_seated, with why, and so is each next
one until there is room (before the warm-up has timed the batches, each is answered 503, warming, and asked again) →
each act of a seated robot waits for the others' only as long as its own answer leaves it time
(slack.Aligner.hold_s), and goes first, apart, where one batch with them would make it late (Aligner.split) → each
forward pass and each answer's time goes into the times its seats and waits are counted by (slack.Table, slack.Served).
A robot gives its seat up as the last of its streams closes (the end of its Policy's `with`), or as its act in flight
then ends; a robot that keeps no stream open, once it has no act in flight and has sent none for slack.GONE_PERIODS of
its answers' N steps. Its ready poll (GET /ping naming it) says 503 not_seated, with why, while it has no seat and none
is free for it, so its wait_until_ready() waits for one; the poll only looks, and its first act takes the seat.
A policy with an observe function reads every frame its robots send, on the thread that answers their acts: the
warm-up times one too, until the GPU is done with it, and a robot is seated only where the frames of all of them, as
many as they are counted to send, and their batches leave that thread time (engine.frames); where they do not, that is
the why. The frames of a robot that waits for a seat are read as that thread has nothing else to do (_Fleet.turn).
An act that names no robot is served as without `hz`: not seated, and not held. Without `hz` no act waits for another:
what goes in one batch is what waited while the policy ran. The platform's workers seat and hold robots by these rules;
engine/slack.py has the measurements behind them.

WHY the policy and the event loop each have a thread: a model's forward pass blocks for tens of milliseconds, and on the
event loop it would hold every ping and every upload in progress for as long: with a 200 ms stand-in model, a ping's p50
was 153 ms with the model on the event loop and 1.0 ms with it on another thread. It makes no act faster: with one
policy, acts wait their turn either way (316 ms against 320 ms there), and what serves several robots sooner is `batch`.
CUDA, JAX and PyTorch keep state per thread (the current device and stream, a trace's context), so the policy always
runs on the same one, its warm-up included: the one it was built on, where serve() is called on that (engine.here).
WHY /ping answers from the event loop: a robot asks it while it waits for the server to be ready
(wait_until_ready()), and a ping queued behind the model would tell it nothing until the model is done.
WHY torch and JAX outputs are copied to numpy on the policy's thread: copying a GPU tensor waits for the GPU to finish
it, which must not happen on the event loop; msgpack carries numpy arrays.

`App` is the ASGI app serve() runs, for an ASGI server of your own: uvicorn.run(WholeResponse(App(policy)),
http=one_write_http(), ws=network.websocket.protocol()) is serve() without its listening sockets, logging, limits and
how it stops (engine.stopping), the policy on a thread of the App's own.

Needs Python 3.10 or later, where the contract it reads a robot's stream with, sequence_ai.base, comes with sequence-ai;
uvicorn, which sequence-ai installs, is imported when serve() starts.
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import errno
import hmac
import inspect
import json
import logging
import os
import secrets
import socket
import sys
import time
import urllib.parse
from typing import Any, AsyncIterator, Callable, Iterable, Iterator, Optional

from .._core import which as _which
from .._core.capacity import frames_said
from .._core.daemons import Daemons
from .._core.observe_stream import MAX_POST_BYTES
from .._core.outside import HEADER as OUTSIDE_HEADER
from .._core.outside import LEFT_HEADER
from .._core.server_token import TOKEN_ENV, token_of
from ..network import msgpack_io
from ..network.loop import steps as _steps
from . import frames as _frames
from . import ranks as _ranks
from . import recorder as _record
from . import slack, split_trials
from . import stopping as _stopping
from . import tls as _tls

try:                                    # the platform's data plane, on Python 3.10+: it reads sequence_ai.base
    from .data_plane import Refused as _Refused
except ImportError:                     # none: App() says what to install (_data_plane), and nothing raises this
    class _Refused(Exception):          # type: ignore[no-redef]
        """Never raised: with no data plane there is no App to refuse anything."""
from .batcher import Batcher, Failed, output_of
from .here import Here, beside, following, serving
from .here import NoThread as _NoThread
from .owned import own
from .stream_intake import FORMAT as STREAM_FORMAT
from .stream_intake import INFLIGHT_BYTES, Admission, StreamIntake

__all__ = ["App", "serve", "time_policy", "TOKEN_ENV", "LIMIT", "KEEP_ALIVE_S"]

log = logging.getLogger("sequence_ai.serve")
# Said once a server starts with no example: what it leaves out, and what gives one
NO_EXAMPLE = ("no example observation, so the policy is not warmed up and no speed-up is tried: add a @sample "
              "method to the policy")
# Said once of a policy that answered None, which reaches the robot as it is: it may mean to
ANSWERED_NONE = ("the policy returned None, and act() hands your robot that None: if it was to answer with actions, "
                 "its act function lacks a return")

# The most bytes a request's body may hold, and a post's compressed items turned back (engine.data_plane): what a worker
# of the platform takes, so a robot meets the same here - limits.MAX_POST_BYTES as the robot's stream restates it, as
# this module is read on Python 3.9, where the contract is not (tests/engine/test_observe_post_bounds.py)
LIMIT = MAX_POST_BYTES
KEEP_ALIVE_S = 300                # how long an idle connection is kept open: a robot paused for minutes resumes on it
RETRY_AFTER_S = 1                 # what a ping during the warm-up says to wait
FAILED_SAID_S = 3.0               # how long a server whose warm-up failed answers /ping 500, why, before it stops
# How long an act's answer is kept for the same act sent again under its request id, and the most answers and bytes of
# them kept at once - the oldest go first past either: a robot sends an act again within its own deadline
KEPT_S, KEPT_MOST, KEPT_BYTES = 40.0, 1024, 64 * 2**20
# The codes of a refusal the policy itself gave - it ran, and raised or ran out of time: kept as the act's answer
_RAN = frozenset({"policy_error", "timeout"})
# The most numbers of its arrays an answer goes back with in JSON. Written on the event loop, which no other robot of
# this server is served meanwhile: as many take 25 ms, one picture of 1920x1080 takes 1.7 s.
LISTED_MOST = 100_000
# A robot's stream (GET /stream): how often the server pings the robot, and how long it waits for the pong before it
# lets the stream go - a robot whose network went holds it no longer than that. The robot's own pings, every 0.1 s
# while it is idle, keep it warm.
WS_PING_S = 60.0
WS_PONG_S = 20.0

SERVER_HEADER = "X-Seq-Server"    # what the server says it is, on every response: sequence-ai/<version>
_TEXT = b"text/plain; charset=utf-8"
_JSON = b"application/json"
_SESSION = b"x-seq-session"
_RID = b"x-seq-request-id"
_SERVER = SERVER_HEADER.lower().encode()
# What X-Seq-Act-Formats names on every answer - the platform's own words: the stream's format, that a robot may ask
# whether there is room for an observation (GET /observe/room), that a camera's picture may come as its differences
# (contract.dataplane), that a text may come as a block however short it is, and that the policy reads each act's newest
# observation alone, so a robot leaves out a frame a newer one stood behind before it was sent (never a video's).
ROOM_FORMAT, PICTURE_DIFF_FORMAT, LATEST_FORMAT = "x-seq-room/1", "x-seq-picture-diff/1", "x-seq-latest/1"
TEXT_FORMAT = "x-seq-text/1"
# ... and that an observation post that asks (ASKS_LOST) is refused where its episode is lost here, as the episode's act
# would be: a robot back at a server that was started again sends none of the rest it held.
LOST_FORMAT, ASKS_LOST = "x-seq-lost/1", b"x-seq-asks-lost"
# Each path answered, and the methods it is answered by.
_METHODS = {"/act": "POST", "/ping": "GET, HEAD", "/observe": "POST", "/observe/room": "GET",
            "/act/episode_end": "POST", "/example": "GET"}
_OUTSIDE, _LEFT = (name.lower().encode() for name in (OUTSIDE_HEADER, LEFT_HEADER))
SESSION_MAX = 128          # the longest robot name X-Seq-Session is read as; a longer one names no robot
NOT_SEATED_REASON = "not_seated"   # why a robot with no seat is refused, as the platform's refusal (ErrorBody) names it
# A count of seats runs on a thread of its own, and the interpreter passes from it to the event loop every
# COUNT_SWITCH_S while it runs (_count), where Python's own switch interval (5 ms) is set.
# WHY: a count's questions take from about 5 ms for 2 robots to 90 for 16 (engine/slack.py, in_time). In the serving
# stack these rules were taken from, a count on the event loop held every robot's request for as long (33 ms for a
# server that seated 3, 161 ms for 8); on a thread at Python's own interval, the loop's steps were 16 ms apart while it
# ran, and 1.9 ms at 0.2 ms, against 1.3 ms idle.
_PYTHON_SWITCH_S = 0.005
COUNT_SWITCH_S = 0.0002
# How long after a robot was told there is a seat for it, or took one, the seats are not counted: its first act follows
# its ready poll, and a fleet's robots start one after another.
COMING_S = 2.0
# How many frames are timed again after each batch size of the warm-up, the least of the times standing (App._warm_up):
# a machine busy for a moment makes a frame look slower, never quicker
FRAMES_AGAIN = 5
# How much the part of the policy's time one robot's frames take moves before the seats are counted again (_Fleet.read)
FRAMES_MOVED = 0.05


class _Seat:
    """A robot seated (_Fleet): the round trip its acts last reported (None: none yet), its acts in flight (each from
    its admission to its end: _Fleet.admit, done), when it was last heard - seated, or its latest act's end - and
    whether its last stream closed while an act of it ran, which gives the seat up as that act ends."""

    __slots__ = ("outside", "acting", "heard", "left", "episode")

    def __init__(self, outside: Optional[float], now: float) -> None:
        self.outside, self.acting, self.heard, self.left = outside, 0, now, False
        self.episode: Optional[str] = None


class _Fleet:
    """The robots App schedules by the slack their chunks leave (engine.slack), told how they play an answer: the time
    each batch size takes, as the warm-up timed it and then as served (slack.Table, slack.Served); each robot's
    requests as they arrive and its answers as they leave (slack.Aligner); and the robots seated, each by the round trip
    it reports (slack.Seating), with why a robot is not. Where the policy reads every frame a robot sends (an observe
    function), what those take of its thread is no batch's (engine.frames): how long one takes and how many a robot
    sends (came, read), and the acts' own times, less what they waited for frames."""

    def __init__(self, play: "slack.Playback", plays: dict, sizes: list) -> None:
        self.play, self.plays, self.sizes = play, plays, sizes
        self.table, self.served = slack.Table(), slack.Served()
        self.seats: "dict[str, _Seat]" = {}
        self.streams: "dict[str, int]" = {}                # each robot's streams open (GET /stream), by its name
        self.aligner = slack.Aligner(self.table, play, seated=self.seats.keys, served=self.served,
                                     seats=lambda: self.capacity)
        self.seating: Optional[slack.Seating] = None       # once the warm-up has timed each size (timed)
        self.capacity: Optional[int] = None                # the seats the latest count gave
        self.frames: Optional[_frames.FrameTime] = None    # once the warm-up has timed one; None: it reads the newest
        self._left, self._acts = _frames.LeftToGpu(), slack.Served()
        self._waited = (0.0, 0.0, 0.0)                     # the latest batch: when dispatched, behind frames, for them
        self._share = 0.0                                  # one robot's frames' part, as the seats were last counted by
        self._said_over = 0                                # the robots past its seats that its log last said
        self.untimed: list = []                            # the listed sizes its warm-up left out (no_larger)
        self._at_work = 0                                  # the calls on the policy's thread, or in line for it
        self._came_back: Optional[asyncio.Event] = None    # one of them is back: who waits for a turn looks again
        self.gone_s = slack.GONE_PERIODS * play["play_s"]  # how long a robot with no act in flight keeps its seat
        self._lock: Optional[asyncio.Lock] = None
        self._counting: Optional[asyncio.Task] = None      # the seats being counted again (_recount)
        self._moved = False                                # since they were: who is seated, or what their frames take
        self._asking, self._came = 0, 0.0                  # robots asking for a seat now, and when one last had one
        self._counter = Daemons(1, "sequence_ai-seats")    # no program that ends waits for a count

    def no_larger(self, size: int) -> list:
        """The listed sizes past `size` that would seat no robot more, timed or not: all of them where no robot could
        wait even for a batch of `size` (slack.too_slow), else none."""
        return [n for n in self.sizes if n > size] if slack.too_slow(self.table, size, self.play) else []

    def batch_ms(self) -> dict:
        """What a batch of each size takes here once dispatched, in ms, as /ping and a refusal say it: of the listed
        sizes, those that ran."""
        ran = set(self.table.sizes())
        return {n: ms for n in self.sizes if n in ran and (ms := self.served.post_ms(n, self.table)) is not None}

    def timed(self, frame_ms: Optional[float] = None, ahead_ms: Optional[dict] = None) -> None:
        """The seating, once the warm-up has timed the listed sizes it runs: the capacity of this one policy by the
        rules the platform's workers seat robots by, its largest listed size the most robots it seats. `frame_ms`: what
        one frame takes its observe function, `ahead_ms` of each size's time the frames of its acts; None: it reads the
        newest."""
        if frame_ms is not None:
            self.frames = _frames.FrameTime(frame_ms, ahead_ms)
        self.seating = slack.Seating(self.table, most=self.sizes[-1], sizes=self.sizes, **self._how(),
                                     served=self.served if self.frames is None else self._acts)

    def _how(self) -> dict:
        """How its robots play an answer, as a seating is told it."""
        play = self.play
        return {"buffer_ms": play["buffer_s"] * 1000.0, "cycle_ms": (play["play_s"] - play["buffer_s"]) * 1000.0,
                "wait_ms": play["wait_s"] * 1000.0 if "wait_s" in play else None, "step_ms": play["step_s"] * 1000.0}

    def _with_frames(self, share: float, most: float = _frames.FRAMES_MOST) -> "slack.Seating":
        """The seating with `share` of the policy's time taken by each robot's frames, `most` of it by them and its
        batches."""
        if self.frames is None:
            return self.seating
        return _frames.seating(self.seating, share, _frames.acts_alone(self.table, self.frames.acts_ms), most=most,
                               sizes=self.sizes, **self._how())

    def _share_now(self) -> float:
        return 0.0 if self.frames is None else self.frames.share(self.plays["hz"], time.perf_counter())

    async def count(self, robots: list, seating: "Optional[slack.Seating]" = None) -> tuple:
        """A seating's seat(robots) - (seats, the robots over them) - on the thread counts run on: `seating`'s, or by
        what its robots' frames take now (_with_frames), which its seats are then counted by."""
        if seating is None:
            self._share = self._share_now()
            seating = self._with_frames(self._share)
        return await _taken(self._counter, _count, seating, robots)

    async def _over(self, robots: list, seating: "Optional[slack.Seating]" = None) -> set:
        """Which of `robots` this server would not answer in time beside the others, none to come asked about: by
        `seating`, or by what their frames take now."""
        _, over = await self.count(robots, (seating or self._with_frames(self._share_now())).at_most(len(robots)))
        return set(over)

    async def admit(self, robot: str, outside: Optional[float], *, look: bool = False) -> Optional[str]:
        """None once `robot` is seated - now, or at an earlier act - its act in flight from here until it ends (done),
        a look none; else why it is not, in words its robot is shown. A robot is seated where fewer robots are seated
        than its largest batch holds and, beside them, it is not over and none of them is put over for it: each by its
        own round trip (Seating.seat, which takes one that reported none at slack.ROUND_TRIP_MS), in every start their
        requests can fall in (slack.in_time). With `look`, whether it would be, and nothing seated: a robot's ping
        (App._ping) only looks, as the platform's ready poll does - its first act takes the seat.
        WHY each by its own round trip and not first by the seats: the seats count each robot to come at ROUND_TRIP_MS,
        and a robot nearer than that may fit where they leave none. The platform's workers ask the seats as well, as its
        gateway sends robots to them by the seats; a robot reaches serve() by itself.
        WHY in flight from its admission: the act waits for its observation before it arrives (arrived), and a seat
        given up meanwhile - let go, or its stream closed - would leave the act no seat to arrive at.
        WHY the seats are not counted here, but after (_recount): a robot is seated by whether it and those seated fit,
        and the first whatever fits beside it. How many more there is room for took 6 s to count at each robot's first
        act where the largest batch holds 16, and again as soon as a batch's time had moved. Where the policy sets how
        long a robot waits, that count runs no clock, and a first act's batch waits by it (Aligner): counted here."""
        if robot in self.seats:
            self._admitted(robot, look)
            return None
        if self._lock is None:
            self._lock = asyncio.Lock()        # made on the loop that serves: Python 3.9 binds a lock to a loop as made
        self._asking += 1
        try:
            why = await self._seat(robot, outside, look)
            if why is None:
                self._came = asyncio.get_running_loop().time()
                if self._moved and "wait_s" not in self.play:
                    self._count_again()
            return why
        finally:
            self._asking -= 1

    async def _seat(self, robot: str, outside: Optional[float], look: bool) -> Optional[str]:
        """admit's answer for a robot with no seat."""
        async with self._lock:                 # one robot's count at a time: two counted at once would both be seated
            if robot in self.seats:
                self._admitted(robot, look)
                return None
            self.let_go(time.perf_counter())
            robots = self._seated()
            if "wait_s" in self.play:
                self.capacity, _ = await self.count(robots)
            if len(robots) >= self.sizes[-1]:
                return self._full(robots)
            others = robots + [(robot, outside)]
            beside = await self._over(others)
            over = await self._over(robots) if beside else set()
            put_out = beside - over - {robot}
            if robot in beside or put_out:
                await self._free_beside(robots)
                if self.frames is not None and not await self._over(others, self.seating) - over:
                    return self._no_time(robots, self.capacity)
                return self._late(outside, robots, sorted(put_out))
            if look:
                return None
            self.seats[robot] = _Seat(outside, time.perf_counter())
            self._admitted(robot, look)
            log.info("seated a robot %s (%d seated)",
                     "that has reported no network latency yet" if outside is None else
                     "by the network latency it reported",
                     len(self.seats))
            self._moved = True
            if not beside and "wait_s" not in self.play:
                self.capacity = max(self.capacity or 0, len(self.seats))
            return None

    def _seated(self) -> list:
        """The robots seated, each with the network latency it last reported, as a count takes them."""
        return [(name, seat.outside) for name, seat in self.seats.items()]

    async def _free_beside(self, robots: list) -> None:
        """Whether one more robot, at a default network latency, has a seat beside `robots`, asked as another is
        refused and kept in `capacity`: that one asks again and again, and its frames wait for the others' while there
        is none (_waits)."""
        seats, _ = await self.count(robots, self._with_frames(self._share_now()).at_most(len(robots) + 1))
        self.capacity = seats if seats <= len(robots) else max(seats, self.capacity or 0)

    def _count_again(self) -> None:
        """The seats counted again (_recount) - or, where they are being counted, that begun again."""
        self._moved = True
        if self._counting is None or self._counting.done():
            self._counting = asyncio.get_running_loop().create_task(self._recount())

    async def _recount(self) -> None:
        """`capacity` counted again, while no robot is coming (COMING_S): the robots seated and as many more as fit,
        asked about one more at a time on the one thread counts run on, so one that comes waits for one question of this
        at most. By the batches' times and what the robots' frames take as it began, which move as robots act; begun
        again where a robot is seated or gives its seat up meanwhile, or its frames come to take more or less (_moved).
        Then said once where those are too much for the robots seated (FRAMES_OVER): none of them is sent away, and its
        owner is told why they stand still."""
        loop = asyncio.get_running_loop()

        async def asked(seating: "slack.Seating", most: int) -> tuple:
            while self._asking or loop.time() < self._came + COMING_S:
                await asyncio.sleep(max(0.05, self._came + COMING_S - loop.time()))
            return await self.count(robots, seating.at_most(most))

        try:
            while True:
                self._moved, self._share, robots, seats = False, self._share_now(), self._seated(), 0
                now, stay, alone = (seating.slower(1.0) for seating in (
                    self._with_frames(self._share), self._with_frames(self._share, _frames.FRAMES_OVER), self.seating))
                # all at once where the policy sets a wait: that runs no clock, and more may fit where fewer do not
                fewest = self.sizes[-1] if "wait_s" in self.play else max(1, len(robots))
                for most in range(fewest, self.sizes[-1] + 1):
                    seats, _ = await asked(now, most)
                    if seats < most or self._moved:
                        break
                if self._moved:
                    continue
                if seats != self.capacity:
                    log.info("%d seated, %d seats", len(robots), seats)
                self.capacity = seats
                if self.frames is not None:
                    _, over = await asked(stay, len(robots))
                    _, late = await asked(alone, len(robots))
                    past = len(over) - len(late)            # those its batches alone would answer in time
                    if past > self._said_over:
                        log.warning("this server serves %s, more than it keeps up with. %s", _robots(len(robots)),
                                    self._why(seats))
                    self._said_over = past
                if not self._moved:
                    return
        except (_Closed, _NoThread):
            pass                       # the server is closing, or has no thread to count on: the seats as last counted

    def _admitted(self, robot: str, look: bool) -> None:
        """An act of seated `robot` admitted, a look aside: in flight until it ends (done)."""
        if not look:
            self.seats[robot].acting += 1

    def let_go(self, now: float) -> None:
        """The seats of the robots gone: no act of theirs in flight, and none heard for gone_s. No batch waits for them
        from now on (Aligner.left)."""
        for name in [n for n, seat in self.seats.items() if not seat.acting and now - seat.heard > self.gone_s]:
            self._leave(name)

    def opened(self, robot: str) -> None:
        """A stream of `robot`'s opened (GET /stream): its seat, if it holds one, is kept while it is open."""
        self.streams[robot] = self.streams.get(robot, 0) + 1
        seat = self.seats.get(robot)
        if seat is not None:
            seat.left = False

    def closed(self, robot: str) -> None:
        """A stream of `robot`'s closed: with no other of its streams open, its seat goes - at once with no act of it in
        flight, else as the last of them ends (done) - rather than gone_s after its last act, so the next robot is
        seated as soon as this one has closed its connection."""
        open_ = self.streams.get(robot, 0) - 1
        if open_ > 0:
            self.streams[robot] = open_
            return
        self.streams.pop(robot, None)
        if self.frames is not None:
            self.frames.left(robot)
        seat = self.seats.get(robot)
        if seat is None:
            return
        if seat.acting:
            seat.left = True
        else:
            self._leave(robot)

    def _leave(self, robot: str) -> None:
        """`robot`'s seat given up: no batch waits for it from now on (Aligner.left)."""
        del self.seats[robot]
        self._moved = True
        self.aligner.left(robot)
        log.info("a robot gave its seat up (%d seated)", len(self.seats))

    def arrived(self, robot: str, entered: float, outside: Optional[float], left: Optional[float],
                *, episode: Optional[str] = None) -> None:
        """An act of seated `robot` that entered the server at `entered` (its last byte), its robot reporting a round
        trip of `outside` ms and `left` ms of the answer it plays. The Aligner is told the round trip its seat keeps:
        this act's, else the last its robot reported, which the Aligner no longer has once the robot's episode ended
        (ended) or it was silent for slack.GONE_PERIODS - so the next act's batch is held by the robot's own round trip,
        not by slack.ROUND_TRIP_MS, where that act reports none."""
        seat, now = self.seats[robot], time.perf_counter()
        # A new episode starts with no previous timing even when its predecessor's end arrives later.
        if seat.episode is not None and seat.episode != episode:
            self.aligner.left(robot)
        seat.episode = episode
        if outside is not None:
            seat.outside = outside
        self.aligner.arrived(robot, now, entered=entered, outside_ms=seat.outside, left_ms=left)

    def ended(self, robot: str, episode: str) -> None:
        """`robot`'s episode ended (POST /act/episode_end): its timing goes from the Aligner - when its actions run out,
        the time between its requests - and its seat stays, with the round trip it last reported. No batch waits for
        it while it resets, and its next act is a first request, as its first act was (Aligner.hold_s).
        WHY: kept, the ended episode's timing scheduled the next one. A robot back after a pause shorter than
        slack.GONE_PERIODS chunks had its first act judged by when the last episode's actions ran out - too late to
        share a batch, so sent apart, or held as though it still played them - and the pause counted as the time
        between its requests. Meanwhile the other robots' batches were held for a request it was not sending
        (sequence-ai issue 4 on GitHub)."""
        seat = self.seats.get(robot)
        if seat is not None and seat.episode == episode:
            # A duplicate end can arrive after the next episode has started.
            seat.episode = None
            self.aligner.pause(robot)

    def _waits(self, robot: str) -> bool:
        """Whether `robot` waits for a seat, with none free: never one that names itself on none of its requests, which
        is served unseated."""
        return (bool(robot) and robot not in self.seats
                and self.capacity is not None and len(self.seats) >= self.capacity)

    @contextlib.asynccontextmanager
    async def turn(self, robot: str) -> AsyncIterator[None]:
        """Entered as a frame of `robot` may be read: at once - but of one that waits for a seat with its camera on
        (_waits), once the policy has nothing of the seated robots' to do.
        WHY then: read as they come, the fourth robot's frames beside three that take 77% of a GPU had all three stand
        still. WHY not once it is seated: all that came as it waited would be read first, and its own arm wait."""
        while self._waits(robot):
            if not self._at_work:
                left_s = self._left.over_in(time.perf_counter())
                if not left_s:
                    break
                await asyncio.sleep(left_s)
                continue
            if self._came_back is None:
                self._came_back = asyncio.Event()          # made on the loop that serves, as _lock is
            self._came_back.clear()
            await self._came_back.wait()
        with self.at_work():
            yield

    @contextlib.contextmanager
    def at_work(self) -> Iterator[None]:
        """A call on the policy's thread, from its being handed over until it is back: who waits for a turn then looks
        again."""
        self._at_work += 1
        try:
            yield
        finally:
            self._at_work -= 1
            if self._came_back is not None:
                self._came_back.set()

    def came(self, robot: str, n: int) -> None:
        """`robot` sent `n` frames."""
        if self.frames is not None:
            self.frames.came(robot, n, time.perf_counter())

    def read(self, began: float, ms: float) -> None:
        """The observe function read a frame in `ms`, from `began` on. The seats counted again once that, or how many
        come, has moved what one robot's frames take."""
        if self.frames is None:
            return
        now = time.perf_counter()
        self.frames.ran(1, ms, now)
        self._left.read(began, self.frames.taken(1, ms))
        if abs(self._share_now() - self._share) > FRAMES_MOVED * self._share:
            self._count_again()

    def ran(self, acts: int, forward_ms: float, dispatched: float, began: float) -> None:
        """A batch of `acts` acts, dispatched at `dispatched` and begun on the policy's thread at `began`, took
        `forward_ms` there: into the times robots are held and seated by - and what it waited for frames, those before
        it on the thread and those they left to the GPU, into none that the acts alone take."""
        size = self.size_of(acts)
        self.table.ran(size, forward_ms)
        if self.frames is not None:
            left = self._left.ms(began)
            self.frames.batch(size, forward_ms, left)
            self._waited = (dispatched, (began - dispatched) * 1000.0, left)

    def size_of(self, acts: int) -> int:
        """The batch size a call for `acts` acts is timed as: theirs, or the one size alone its policy lists, which its
        copy fills fewer acts up to (engine.adapter)."""
        return max(acts, self.sizes[0])

    def answered(self, robot: Optional[str], size: int, dispatched: float, model_s: float,
                 *, episode: Optional[str] = None) -> None:
        """An act answered, its batch of `size` dispatched at `dispatched` and the policy's call `model_s`: its time in
        the server once dispatched into slack.Served, and its robot's answer, leaving now, into the Aligner."""
        now = time.perf_counter()
        self.served.add(self.size_of(size), (now - dispatched) * 1000.0, model_s * 1000.0)
        of, behind, left = self._waited
        if self.frames is not None and of == dispatched:
            self._acts.add(self.size_of(size), max(0.0, (now - dispatched) * 1000.0 - behind - left),
                           max(0.0, model_s * 1000.0 - left))
        seat = self.seats.get(robot) if robot is not None else None
        # An answer still in flight when its episode ended must not mark the next episode as playing.
        if seat is not None and seat.episode == episode:
            self.aligner.answered([robot], now)

    def done(self, robot: str) -> None:
        """An act of `robot` admitted (admit) ended - answered, refused or failed: no longer in flight - and its seat
        given up with the last of them, where its last stream closed meanwhile (closed)."""
        seat = self.seats.get(robot)
        if seat is not None:
            seat.acting, seat.heard = max(0, seat.acting - 1), time.perf_counter()
            if seat.left and not seat.acting:
                self._leave(robot)

    def close(self) -> None:
        if self._counting is not None and not self._counting.done():
            self._counting.cancel()
        self._counter.shutdown()

    def _chunk(self) -> str:
        """What a robot's answers must come within, for a refusal."""
        if "wait_s" in self.play:
            return f"the {self.play['wait_s'] * 1000:.0f} ms a robot waits for an answer"
        plays = self.plays
        return (f"the {self.play['buffer_s'] * 1000:.0f} ms left of each answer as a robot asks for the next "
                f"({plays['action_chunk_valid_len'] - plays['action_chunk_replan_at']} of "
                f"{plays['action_chunk_valid_len']} steps at {plays['hz']:g} Hz)")

    def _batches(self) -> str:
        """What each listed batch size takes here, for a refusal."""
        said = ", ".join(f"{n}: {ms:.0f} ms" for n, ms in self.batch_ms().items())
        return f"a batch takes {said} here" + (
            ", and no larger one was timed: if the server's machine was busy with something else as it started, "
            "restart the server once its robots have stopped" if self.untimed else "")

    def _again(self) -> str:
        return f"a robot gives its place up as its connection closes, or {self.gone_s:.0f} s after its last act"

    def _keeps_up(self) -> bool:
        """Whether it keeps up with one robot, its frames and its acts: it seats one whether it does or not."""
        seating = self._with_frames(self._share_now())
        return not isinstance(seating, _frames.Framed) or seating.keeps_up(1)

    def _why(self, seats: int) -> str:
        """Why its robots' frames keep it to `seats` of them, and what may be done about it: the platform's words
        (_core/capacity.py)."""
        now = time.perf_counter()
        ms, per_s = self.frames.ms(now), self.frames.per_s(self.plays["hz"], now)
        facts = {"ms": max(0.1, round(ms, 1)), "per_s": max(0.1, round(per_s, 1)), "robots": seats}
        return frames_said(facts, max_gpus=False, keeps_up=self._keeps_up())

    async def say_frames(self, seats: int) -> None:
        """Said in its log where its robots' frames keep it to `seats`, counted with no robot on it: why (_why)."""
        if self.frames is None:
            return
        if not self._keeps_up():
            log.warning("%s", self._why(seats))
        elif seats < (await self.count([], self.seating))[0]:
            log.info("%s", self._why(seats))

    def _no_time(self, robots: list, seats: int) -> str:
        return (f"this server has no time for another robot beside the {_robots(len(robots))} it serves. "
                f"{self._why(seats)} Or serve this robot from another machine, or act again once one of them has "
                f"stopped: {self._again()}")

    def _full(self, robots: list) -> str:
        return (f"this server already serves {_robots(len(robots))}, as many as its largest batch holds "
                f"({self.sizes[-1]}). Serve this robot from another machine, or act again once one of them has "
                f"stopped: {self._again()}")

    def _late(self, outside: Optional[float], robots: list, put_out: list) -> str:
        """Why a robot is not seated, in words its robot is shown: by the network latency it reports, or a default one
        where it reported none, each said without a number."""
        away = ("at the network latency it reports" if outside is not None else
                "at a default network latency, having reported none")
        if put_out:
            n = len(put_out)
            why = (f"seated beside the {_robots(len(robots))} it serves, this robot, {away}, would leave "
                   f"{'one of them' if n == 1 else f'{n} of them'} without {'its' if n == 1 else 'their'} answers "
                   f"within {self._chunk()}")
        else:
            why = (f"this server cannot answer this robot within {self._chunk()} beside the {_robots(len(robots))} it "
                   f"serves, however their requests fall, with this robot {away}")
        return (f"{why} ({self._batches()}). Serve it from a GPU nearer it, or from this one once the others have "
                f"stopped: {self._again()}")


def _robots(n: int) -> str:
    return f"{n} robot" if n == 1 else f"{n} robots"


def _count(seating: "slack.Seating", robots: list) -> tuple:
    """seating.seat(robots), on the thread counts run on, the interpreter passing to the event loop every COUNT_SWITCH_S
    while it runs - where Python's own interval is set; one something else set stays as it set it."""
    was = sys.getswitchinterval()
    ours = abs(was - _PYTHON_SWITCH_S) < 1e-9
    if ours:
        sys.setswitchinterval(COUNT_SWITCH_S)
    try:
        return seating.seat(robots)
    finally:
        if ours:
            sys.setswitchinterval(was)


def _plays(hz: Any, valid: Any, replan_at: Any, wait_s: Any) -> Optional[tuple]:
    """(slack.playback's playback, the numbers it times a seat by) for how a robot plays an answer, which serve() holds
    and seats its robots by: its hz, action_chunk_valid_len, action_chunk_replan_at and max_wait_for_batch; None when
    none is given. One chunk number alone, the other is taken as slack.playback takes it - what a refusal and the
    warm-up's check count an answer's steps by, never said as the policy's: /ping and the log say the numbers given and
    no other (_declared). ValueError for numbers that do not say it - a seat is timed by an answer's valid steps, so hz
    alone is refused here, and said on /ping all the same where a copy's policy declares it (App, _declared)."""
    if hz is None and valid is None and replan_at is None and wait_s is None:
        return None
    whole = [n for n in (valid, replan_at) if n is not None]
    play = slack.playback(hz, valid, replan_at, wait_s)
    if (play is None or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in whole)
            or (wait_s is not None and "wait_s" not in play)):
        raise ValueError(f"serve() times each robot by how it plays an answer: hz, the steps it plays a second "
                         f"(above 0, up to 1000), and action_chunk_valid_len, the steps of an answer it may play, or "
                         f"action_chunk_replan_at, the step at which it asks for the next (whole numbers, 1 or more); "
                         f"max_wait_for_batch, if given, how long it waits for an answer (above 0, up to "
                         f"{slack.WAIT_MAX_S:g} s). It was given hz={hz!r}, action_chunk_valid_len={valid!r}, "
                         f"action_chunk_replan_at={replan_at!r}, max_wait_for_batch={wait_s!r}")
    # one chunk number alone, the other as slack.playback plays it: its valid steps those it asks again at, or its
    # next answer asked at its last valid step
    steps = valid if valid is not None else replan_at
    timed = {"hz": float(hz), "action_chunk_valid_len": steps,
             "action_chunk_replan_at": min(replan_at, steps) if replan_at else steps}
    if wait_s is not None:
        timed["max_wait_for_batch"] = float(wait_s)
    return play, timed


def _declared(hz: Any, valid: Any, replan_at: Any, wait_s: Any) -> dict:
    """What /ping says under "play" of how a robot plays an answer, which the robot's Policy.hz, .action_chunk_valid_len
    and .action_chunk_replan_at read: @seq.policy's declarations by their names, those given and no other - hz,
    action_chunk_valid_len, action_chunk_replan_at, max_wait_for_batch - as the platform's connect says them for the
    same policy. A number not given is not said: its robot reads None for it.
    WHY: /ping said these only where slack.playback could time a seat by them, so a policy that declares hz alone - all
    @seq.policy needs - was said nothing at all. Its robot read hz None, and the docs' loop, which steps a row every
    1 / hz, stopped at its first row with a TypeError.
    WHY no number filled in: a policy that declares action_chunk_replan_at alone was said to have as many valid steps -
    the number slack.playback times a seat by, not one the policy declared. Its robot read it as its
    action_chunk_valid_len, and the docs' loop, which plays every row of an answer where none is declared, played that
    many rows of each and dropped the rest."""
    said = {} if hz is None else {"hz": float(hz)}
    if valid is not None:
        said["action_chunk_valid_len"] = valid
    if replan_at is not None:
        # asked for at its last valid step at the latest, as slack.playback plays it
        said["action_chunk_replan_at"] = replan_at if valid is None else min(replan_at, valid)
    if wait_s is not None:
        said["max_wait_for_batch"] = float(wait_s)
    return said


def _refused_for(e: BaseException) -> "_Refused":
    """The refusal of an act that raised `e` (Refused.of), and the log's word of it: a line where the robot's
    observations are not what the policy reads, else what was raised, with its traceback, which no robot is sent."""
    refused = _Refused.of(e)
    if refused.status < 500:
        log.warning("refused an act: %s", refused)
    else:
        log.error("the policy raised on an observation", exc_info=e)
    return refused


def _refusal(refused: Any, robot: str = "") -> tuple:
    """A refusal as an answer to `robot`: (status, its ErrorBody, JSON, Retry-After where it says when to ask again)."""
    extra = [(b"retry-after", str(max(1, int(-(-refused.retry_after_s // 1)))).encode())] \
        if refused.retry_after_s is not None else []
    return refused.status, refused.body(robot), _JSON, extra


def _in_json(answer: dict) -> bytes:
    """`answer` in JSON, each numpy array or scalar in it as the list or number its tolist() gives, as a worker of the
    platform answers. ValueError for arrays of more than LISTED_MOST numbers, or a number JSON has no word for."""
    import numpy as np

    numbers = 0

    def listed(value: Any) -> Any:
        nonlocal numbers
        if not isinstance(value, (np.ndarray, np.generic)):
            raise TypeError(f"{type(value).__name__} is no JSON value")
        numbers += value.size
        if numbers > LISTED_MOST:
            raise ValueError(f"its arrays hold more than {LISTED_MOST:,} numbers")
        return value.tolist()

    try:
        return json.dumps(answer, default=listed, allow_nan=False).encode()
    except ValueError as e:
        if str(e).startswith("Out of range float"):    # json's own words for one, of an array or of the policy's list
            raise ValueError("NaN and infinity are no JSON values") from None
        raise


def _unsent(answer: dict, why: Exception, binary: bool) -> "_Refused":
    """An act's answer that does not go back as it was asked for: the request's to put right where that was JSON and
    msgpack carries it, else the policy's."""
    if not binary:
        try:
            msgpack_io.pack(answer)
        except (msgpack_io.MsgpackError, TypeError, ValueError) as e:
            why = e
        else:
            return _Refused("INVALID_REQUEST", f"the policy's answer cannot go back as JSON ({why}): ask for it in "
                            f"msgpack, with the header Accept: {msgpack_io.MEDIA_TYPE}", details={"reason": "msgpack"})
    kind = "msgpack" if binary else "JSON or msgpack"
    return _Refused("POLICY_ERROR", f"the policy's answer cannot go back as {kind}: {why}"[:1000],
                    details={"reason": "msgpack"})


def _sender(scope) -> Optional[tuple]:
    """Who sent an act, as its answer is kept for: its request id (X-Seq-Request-Id), its robot (X-Seq-Session) and
    what it was authorized with - None for an act that names no request id, which runs each time it is sent."""
    rid = _header(scope, _RID).decode("latin-1").strip()
    if not rid or len(rid) > SESSION_MAX:
        return None
    return rid, _header(scope, _SESSION).decode("latin-1").strip(), _header(scope, b"authorization")


def _policy_gave(answer: tuple) -> bool:
    """Whether an act's answer is the policy's own - an answer, or its failure (_RAN) - and not a refusal before it ran,
    which the robot acts on and sends the act again after."""
    status, payload, content_type = answer[:3]
    if 200 <= status < 300:
        return True
    try:
        return content_type == _JSON and json.loads(payload).get("code") in _RAN
    except (ValueError, AttributeError):
        return False


class _Kept:
    """The answers acts were given, by who sent each (_sender), kept KEPT_S after each - the oldest go first past
    KEPT_MOST answers or KEPT_BYTES of them."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._answers: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()   # sender -> (until, answer)
        self._bytes = 0

    def keep(self, sender: tuple, answer: tuple) -> None:
        self._expire()
        old = self._answers.pop(sender, None)
        if old is not None:
            self._bytes -= len(old[1][1])
        self._answers[sender] = (self._clock() + KEPT_S, answer)
        self._bytes += len(answer[1])
        while self._answers and (len(self._answers) > KEPT_MOST or self._bytes > KEPT_BYTES):
            self._bytes -= len(self._answers.popitem(last=False)[1][1][1])

    def get(self, sender: tuple) -> Optional[tuple]:
        self._expire()
        kept = self._answers.get(sender)
        return None if kept is None else kept[1]

    def answered(self, rid: str) -> bool:
        """Whether an act sent under request id `rid` was answered, its answer still kept."""
        self._expire()
        return any(sender[0] == rid for sender in self._answers)

    def _expire(self) -> None:
        now = self._clock()
        while self._answers and next(iter(self._answers.values()))[0] <= now:
            self._bytes -= len(self._answers.popitem(last=False)[1][1][1])


def _act_asked(scope) -> Optional[str]:
    """The request id a /ping asks after (/ping?act=<id>, worker_transport.act_running): None where it asks after none,
    or names one longer than SESSION_MAX."""
    asked = urllib.parse.parse_qs((scope.get("query_string") or b"").decode("latin-1")).get("act")
    rid = asked[0].strip() if asked else ""
    return rid if 0 < len(rid) <= SESSION_MAX else None


def _robot(scope) -> Optional[str]:
    """The robot an act names (SESSION_HEADER): None for none, or for a name longer than SESSION_MAX."""
    name = _header(scope, _SESSION).decode("latin-1").strip()
    return name if 0 < len(name) <= SESSION_MAX else None


class _Closed(Exception):
    """A call an executor of this server's did not take - its submit refused it, so no call ran: Python is exiting, as
    a Ctrl+C makes it, and shut every executor down, or the server shut that one down. Nothing the policy did: the
    warm-up stops on one and says so (App._fail), where it said the policy failed on the example.
    WHY: a script that ran serve() on a thread, stopped by Ctrl+C while its server warmed up, was told "the policy
    failed on the example (RuntimeError: cannot schedule new futures after interpreter shutdown): stopping" - the
    policy blamed for Python's own exit."""

    def __str__(self) -> str:
        return (f"this server's threads take no more calls ({self.__cause__}): it is closing, or Python is exiting, as "
                "a Ctrl+C makes it")


async def _taken(executor: Optional[concurrent.futures.Executor], call: Callable[..., Any], *args: Any) -> Any:
    """`call(*args)` run on `executor` (None: the event loop's own) and awaited, what it raises raised, as
    loop.run_in_executor runs it - but one the executor does not take raises _Closed, and one it could not start a
    thread for _NoThread."""
    try:
        pending = asyncio.get_running_loop().run_in_executor(executor, call, *args)
    except RuntimeError as e:
        # its submit refused it for being shut down, the executor's own words: no call ran; or the thread it started for
        # it was refused, Thread.start's words (ThreadPoolExecutor._adjust_thread_count). Any other RuntimeError of its
        # submit is what it is.
        if str(e).startswith("cannot schedule new futures after"):
            raise _Closed() from e
        if str(e).startswith("can't start new thread"):
            raise _NoThread() from e
        raise
    return await pending


class App:
    """
    The ASGI app serve() runs (the module's docstring has what each part does): GET /stream, GET /record and each of
    _METHODS. The policy is warmed up when the server starts (its lifespan) or, with no lifespan, at the first request.
    ImportError on Python 3.9, where the contract it reads a robot's stream with (sequence_ai.base) is not.

    policy     a function: an observation in, the response's value out. With `batch`, a function from a list of
               observations to a list of outputs, one for each, in order
    batch      None: one observation per call. A list of sizes, 1 among them: the observations waiting are passed as
               a list of the largest listed size they fill (engine.batcher), none held back for more unless `hz` says
               how long each robot can wait
    token      requests must carry Authorization: Bearer <token>; None or "": no token is asked for
    example    an observation: the warm-up runs the policy on it, and GET /example hands it out
    limit      the most bytes a request's body, or a message of a robot's stream, may hold, and a post's compressed
               items turned back
    record     whether it keeps the last minute of the robots' steps in memory for a recorder to read as they come
               (GET /record: engine.recorder)
    examples   observations the speed-ups are checked on during the warm-up (engine.optimize); `example` alone when
               none are given, and the first of them is `example` when it is not
    cuda_graphs, whole_graph   None: tried on a PyTorch policy, not a JAX one; True: tried; False: not
               (engine.optimize)
    torch_compile, fused_kernels, tensorrt, precision, tolerance   the speed-ups that change the outputs, tried with
               the `tolerance` given (engine.optimize); ValueError at once when one is on without it
    copy       the copy of the policy each episode's frames go to (engine.episodes.PolicyCopy, a @seq.policy class's:
               its episodes, observe function, on_episode and plans), handed this server's policy thread; None: one
               that keeps each episode's newest observation
    hz, action_chunk_valid_len, action_chunk_replan_at, max_wait_for_batch
               how a robot plays an answer, as @seq.policy declares it: each robot's acts are held and its robots
               seated by it (the module's docstring), with `example` to time the batches. max_wait_for_batch: how long
               a robot waits for an answer at most, in seconds from when it sent its act, which it is held and seated
               by instead
    thread     an executor of one thread, which every call of the policy's code runs on: serve()'s, the thread that
               called it (engine.here.Here); None: one of the App's own
    """

    def __init__(self, policy: Callable[[Any], Any], *, batch: Optional[Iterable[int]] = None,
                 token: Optional[str] = None, example: Any = None, limit: int = LIMIT, record: bool = True,
                 copy: Any = None, hz: Optional[float] = None, action_chunk_valid_len: Optional[int] = None,
                 action_chunk_replan_at: Optional[int] = None, max_wait_for_batch: Optional[float] = None,
                 examples: Optional[list] = None, cuda_graphs: Optional[bool] = None,
                 whole_graph: Optional[bool] = None, torch_compile: bool = False, fused_kernels: bool = False,
                 tensorrt: bool = False, precision: Optional[str] = None, tolerance: Any = None,
                 cfg_parallel: bool = False, pipeline_parallel: bool = False,
                 thread: Optional[concurrent.futures.Executor] = None) -> None:
        if not callable(policy):
            hint = ": an object with an infer method is served as policy.infer" if hasattr(policy, "infer") else ""
            raise TypeError(f"serve() takes the policy as a function, an observation in and its output out; it was "
                            f"given a {type(policy).__name__}{hint}")
        if inspect.iscoroutinefunction(policy) or inspect.iscoroutinefunction(type(policy).__call__):
            raise TypeError("the policy is an async function: serve() calls it on no event loop, so pass a plain "
                            "function")
        self._policy = policy
        self._sizes = None if batch is None else sorted({int(n) for n in batch})
        if self._sizes is not None and self._sizes[0] < 1:
            raise ValueError(f"batch sizes {self._sizes}: each is a number of observations, 1 or more")
        played = _plays(hz, action_chunk_valid_len, action_chunk_replan_at, max_wait_for_batch)
        if played is not None and example is None:
            raise ValueError("serve() holds and seats robots by the time a batch of each size takes, which its warm-up "
                             "times on the example: pass example=, an observation as a robot sends it")
        # the robots it schedules by their answers' slack: with hz (and action_chunk_valid_len or _replan_at), else None
        self._fleet = None if played is None else _Fleet(*played, sizes=list(self._sizes or (1,)))
        # how its robots play an answer, said on /ping and in the log, which its robots' Policy reads its hz and chunk
        # from: the declarations it seats them by, as given; where it seats none by it, what its copy's policy declares
        # (sequence serve of a policy with no @seq.sample to time its batches on, or one that declares hz alone) -
        # each declaration given (_declared), checked where @seq.policy took it (PolicySpec), and none where none is
        self._play_said: Optional[dict] = None
        if self._fleet is not None:
            self._play_said = _declared(hz, action_chunk_valid_len, action_chunk_replan_at, max_wait_for_batch)
        elif copy is not None:
            declared = getattr(copy, "plays", None) or {}
            self._play_said = _declared(declared.get("hz"), declared.get("action_chunk_valid_len"),
                                        declared.get("action_chunk_replan_at"),
                                        declared.get("max_wait_for_batch")) or None
        # which of the two said how many steps of an answer a robot plays, for the warm-up's check of the answer
        self._steps_named = "action_chunk_valid_len" if action_chunk_valid_len is not None else "action_chunk_replan_at"
        hold = first = None
        if self._fleet is not None:
            aligner, sizes = self._fleet.aligner, list(self._sizes or (1,))
            hold = lambda keys: aligner.hold_s(keys, time.perf_counter())                       # noqa: E731
            first = lambda keys, free: aligner.split(keys, time.perf_counter(), sizes, free)    # noqa: E731
        takes = self._sizes or (1,)
        if copy is not None and len(takes) == 1:
            takes = range(1, takes[0] + 1)         # its copy fills any fewer acts up to its one size (engine.adapter)
        # without a robot's time no act waits for another: the batch is what waited while the policy ran
        self._batcher = Batcher(self._run, sizes=takes, wait_ms=0.0, runners=1, hold=hold, first=first)
        self._token = token.encode() if token else None
        self._limit = int(limit)
        if example is None and examples:
            example = examples[0]
        self._example_body = None if example is None else msgpack_io.pack(example)
        # whether its robots may send video, as any of its examples says (marked_observe.may_send_video): said on
        # /ping, so a robot that sends none loads no encoder for it, and PyAV loaded ahead once the server is ready
        # (video_check.ahead); None with no example, as a server said nothing of it before
        if example is None:
            self._video: Optional[bool] = None
        else:
            from .._core.marked_observe import may_send_video

            self._video = may_send_video([example, *(examples or [])])
        # what the warm-up checks the speed-ups on, and which it tries (engine.optimize); what it kept, for /ping
        self._examples = [example] if example is not None and not examples else list(examples or [])
        from .optimize import check_switches  # a switch that changes the outputs, without a tolerance: said now

        self._speedups = check_switches(cuda_graphs=cuda_graphs, whole_graph=whole_graph, torch_compile=torch_compile,
                                        fused_kernels=fused_kernels, tensorrt=tensorrt, precision=precision,
                                        tolerance=tolerance, cfg_parallel=cfg_parallel,
                                        pipeline_parallel=pipeline_parallel)
        self._cfg_patches: list = []       # cfg_parallel's, put in place on this rank (engine.cfg_parallel)
        # pipeline_parallel's split of this rank's policy and what it was made from (engine.pipeline_parallel)
        self._pp_split: Any = None
        self._pp_spec: Optional[dict] = None
        self._trying = self._speedups["precision"] is not None or any(
            self._speedups[name] or self._speedups[name] is None
            for name in ("cuda_graphs", "whole_graph", "torch_compile", "fused_kernels", "tensorrt"))
        self.optimized: dict = {"on": []}
        # where optimize()'s lines go as the speed-ups are tried: the server's log; `sequence serve --time`'s output
        # (time_policy), which runs no server and gives that log no handler
        self.said: Callable[[str], Any] = lambda line: log.info("%s", line)
        # each robot's observations as they are made and its acts after them, on its stream - the platform's data
        # plane (engine.data_plane); the robots' steps for whoever records them, the last minute in memory
        # (engine.recorder)
        self._plane = _data_plane(copy, most=self._limit)
        # a policy that reads every frame its robots send (its observe function): what those take of its thread, told as
        # they come and are read
        self._reads_frames = (self._fleet is not None and hasattr(self._plane.copy, "time_a_frame")
                              and not self._plane.copy.takes_latest)
        if self._reads_frames:
            self._plane.on_came, self._plane.copy.on_read = self._fleet.came, self._fleet.read
            self._plane.copy.turn = lambda episode: self._fleet.turn(self._plane.whose(episode)[0])
        self._called = 0.0                       # when the policy's latest call began, on its thread
        self._window = _record.Window() if record else None
        if self._window is not None:
            self._plane.copy.on_frame = lambda episode, seq, frame: self._window.observe(
                *self._plane.whose(episode), seq, frame)
        # each act running by who sent it (_sender), and the answers acts were given (_Kept): an act runs once
        self._running: dict = {}
        self._running_began: dict = {}           # when each began, for a robot that asks after it (/ping?act=)
        self._kept = _Kept()
        # how a robot sends to it: on its stream - and that each act reads its episode's latest observation alone, so a
        # robot behind may leave one out, only where it does: a policy with an observe function is sent every one
        latest = getattr(self._plane.copy, "takes_latest", False)
        self._formats = ", ".join([STREAM_FORMAT, ROOM_FORMAT, PICTURE_DIFF_FORMAT, TEXT_FORMAT, LOST_FORMAT,
                                   *([LATEST_FORMAT] if latest else [])]).encode()
        # what all its robots' streams hold at once: eight times its limit where that is more, so that a server given a
        # larger one has room for a request that large
        self._intake = StreamIntake(self._http, headers=self._stream_headers, authorized=self._may_open,
                                    carried=(b"authorization", b"x-seq-session", b"user-agent", b"host"),
                                    on_stream=self._on_stream, most=self._limit,
                                    admission=Admission(max(INFLIGHT_BYTES, 8 * self._limit)))
        # what it says it is, on every response (SERVER_HEADER) and, at more length, in its ping's answer
        self._version, self._began = _version(), time.monotonic()
        self._name = getattr(policy, "__qualname__", None) or type(policy).__name__
        # its name, and what `sequence serve` says of its copy: the name its class gives it, its code and its weights
        self._runs = {"policy": _which.name_of(self._name), **(getattr(copy, "runs", None) or {})}
        self._identity = f"sequence-ai/{self._version}".encode()
        self._thread = thread or concurrent.futures.ThreadPoolExecutor(max_workers=1,
                                                                       thread_name_prefix="sequence_ai-policy")
        # one rank of several, where a launcher started this process so (engine.ranks: WORLD_SIZE, RANK): every call of
        # the policy goes to every rank; rank 0 serves robots, each other rank follows it (serve()). None: alone
        self._group = _ranks.from_env()
        # a copy of the policy's own (engine.episodes.PolicyCopy) runs every call of the policy's code on this thread
        if hasattr(self._plane.copy, "attach"):
            self._plane.copy.attach(self._thread)
        # what a copy of the policy's own runs of its code beside its acts (its observe function, on_episode): on rank
        # 0, sent to every rank before it runs (engine.ranks.Mirrored); on any other rank, run as rank 0 sends it
        self._mirrored: dict = {}
        self._wire = self._unwire = lambda items: items
        if self._group is not None and copy is not None:
            self._mirrored = copy.mirrored()
            self._wire, self._unwire = copy.wire, copy.unwire
            if self._group.leads:
                copy.attach(_ranks.Mirrored(self._thread, self._group, self._mirrored))
        # "starting" until the server starts, "warming" while the policy runs on the example, then "ready" or "failed"
        self._state = "starting"
        self._warming: Optional[asyncio.Future] = None
        # what the policy raised on the example, if it did - or the thread the system would not start (_NoThread)
        self.failure: Optional[BaseException] = None
        self._none_said = False                  # ANSWERED_NONE, once
        self.on_failure: Optional[Callable[[], None]] = None

    @property
    def ready(self) -> bool:
        """Whether /ping says 200: the server has started and the warm-up, if any, is done."""
        return self._state == "ready"

    # ── the policy, on its thread ────────────────────────────────────────────────────────────────────────────────────
    def _call(self, items: list) -> list:
        """On the policy's thread: the policy's outputs for `items`, each with arrays of other libraries as numpy
        arrays, and how long that took, as [(output, seconds)] - on rank 0 of a group, `items` sent to every rank first,
        each rank's policy called on them, and rank 0's outputs (engine.ranks: GroupHalted where a rank failed it). An
        act of the batch the policy failed alone is Failed in its output's place (engine.batcher)."""
        self._called = time.perf_counter()
        if self._group is None:
            return self._call_here(items)
        try:
            return self._group.run("call", [self._wire(items)], lambda: _ranks.whole(self._call_here(items)))
        except _ranks.PartlyFailed as e:
            return e.answered

    def _call_here(self, items: list) -> list:
        """_call, on this process's policy alone - rank 0's own part, and each other rank's when rank 0 sends it."""
        started = time.perf_counter()
        items = [own(item) for item in items]  # this call's own, its run again's too: what is kept is never handed out
        if self._pp_split is not None:
            self._pp_split.begin()             # a new act: its first call of the blocks runs whole, on every rank
        if self._sizes is None:
            outputs = [self._policy(items[0])]
        else:
            got = self._policy(items)
            if isinstance(got, dict) or not hasattr(got, "__len__"):
                raise TypeError(f"the batch function returned a {type(got).__name__} for a batch of {len(items)}: it "
                                "returns a list, one output for each observation, in order")
            outputs = list(got)
            if len(outputs) != len(items):
                raise ValueError(f"the batch function returned {len(outputs)} outputs for a batch of {len(items)}: "
                                 "one output for each observation, in order")
        outputs = [_numpy(output) for output in outputs]
        took = time.perf_counter() - started
        if not self._none_said and any(output is None for output in outputs):
            self._none_said = True
            log.warning(ANSWERED_NONE)
        return [(output, took) for output in outputs]

    async def _run(self, items: list) -> list:
        """The batcher's call: each item's (output, the policy's seconds, when its batch was dispatched, its size) - or
        Failed - the forward pass into the times robots are held and seated by, where it ran every item."""
        dispatched = time.perf_counter()
        with self._fleet.at_work() if self._fleet is not None else contextlib.nullcontext():
            answered = await asyncio.get_running_loop().run_in_executor(self._thread, self._call, items)
        got = [output if isinstance(output, Failed) else (output, took, dispatched, len(items))
               for output, took in answered]
        if self._fleet is not None and not any(isinstance(one, Failed) for one in got):
            self._fleet.ran(len(items), answered[0][1] * 1000.0, dispatched, self._called)
        return got

    def _start(self) -> None:
        if self._state != "starting":
            return
        if self._example_body is None:
            log.warning(NO_EXAMPLE)
        if self._group is not None:
            self._group.listen()                         # rank 0: the other ranks join it as they come up
        elif self._example_body is None:
            self._state = "ready"
            log.info("ready")
            return
        self._state = "warming"
        self._warming = asyncio.ensure_future(self._warm_up())

    async def _warm_up(self) -> None:
        """Every rank of a group joined first, where this is rank 0 of one; then the policy on the example, twice at
        each batch size: the first call compiles what it compiles, the second shows the time it settles at. The example
        reaches it as a robot's observation does: read back from msgpack.

        Where it seats robots, as it serves (not for time_acts), it goes from the smallest size up and no further than
        the first that no robot could wait for (_Fleet.no_larger): a larger one is never quicker and would seat none
        more, so it is neither compiled nor timed, nor any batch run in it later (Batcher.at_most).
        WHY: cosmos-droid, whose robot asks for its next answer at the last step of this one, seats one robot on any
        GPU. On an L4 each start ran batches of 2 and 4 for 120 of the 143 s before its robot had an answer."""
        if self._group is not None:
            try:
                await _taken(None, self._group.wait_joined)
            except (_ranks.GroupHalted, _Closed, _NoThread) as e:
                self._fail(e)
                return
            log.info("every rank joined: %d of %d", self._group.joined(), self._group.size)
        if self._example_body is None:
            self._state = "ready"
            log.info("ready")
            return
        example = msgpack_io.unpack(self._example_body)
        if self._trying and self._group is None:   # a group's ranks serve the policy as it is: a trial
            # runs it on rank 0 alone, where a model that exchanges with its other ranks would wait for them
            try:   # the speed-ups first, so the warm-up below runs, and times, what the robots will be served
                tried_on = getattr(self._plane.copy, "checked_on", None) or self._examples
                examples = [own(msgpack_io.unpack(msgpack_io.pack(example))) for example in tried_on]
                self.optimized = await _taken(self._thread, self._optimize, examples)
            except Exception as e:  # noqa: BLE001 (the policy raised on an example in eager mode, as it would below)
                self._fail(e)
                return
        if self._speedups["cfg_parallel"]:         # its trial runs every call and every toggle on every rank
            try:
                examples = [own(msgpack_io.unpack(msgpack_io.pack(observation))) for observation in self._examples]
                tried = await _taken(self._thread, split_trials.cfg_trial, self, examples)
            except Exception as e:  # noqa: BLE001 (the policy raised on an example in eager mode, or a rank left)
                self._fail(e)
                return
            self.optimized = _with_tried(self.optimized, tried)
        if self._speedups["pipeline_parallel"]:    # its trial too: every call and every toggle on every rank
            try:
                examples = [own(msgpack_io.unpack(msgpack_io.pack(observation))) for observation in self._examples]
                tried = await _taken(self._thread, split_trials.pp_trial, self, examples)
            except Exception as e:  # noqa: BLE001 (the policy raised on an example in eager mode, or a rank left)
                self._fail(e)
                return
            self.optimized = _with_tried(self.optimized, tried)
        runs = 2 if self._fleet is None else 1 + slack.RUNS       # timed as slack.measure times a size
        copy, frame_ms, ahead = self._plane.copy, None, {}
        try:
            if self._reads_frames:
                frames = [own(msgpack_io.unpack(msgpack_io.pack(observation))) for observation in self._examples]
                frame_ms = await copy.time_a_frame(frames)
            for n in self._sizes or [1]:
                took, forward = [], []
                for _ in range(runs):
                    started = time.perf_counter()
                    answered = await _taken(self._thread, self._call, [example] * n)
                    for output, _ in answered:
                        msgpack_io.pack(output_of(output))   # one that cannot be sent fails here, not at a robot
                    took.append(time.perf_counter() - started)
                    forward.append(answered[0][1])
                    if frame_ms is not None:
                        ahead.setdefault(n, []).append(copy.ahead_ms)
                if frame_ms is not None:
                    frame_ms = min(frame_ms, await copy.time_a_frame(frames, FRAMES_AGAIN) or frame_ms)
                what = "one observation" if self._sizes is None else f"a batch of {n}"
                if self._fleet is None:
                    log.info("warm-up: %s took %s, then %s", what, _duration(took[0]), _duration(took[1]))
                else:
                    self._fleet.table.first_ms[n] = forward[0] * 1000.0
                    for seconds in forward[1:]:
                        self._fleet.table.add(n, seconds * 1000.0)
                    log.info("warm-up: %s took %s, then %s at the median of %d", what, _duration(took[0]),
                             _duration(sorted(took[1:])[len(took[1:]) // 2]), len(took) - 1)
                    left_out = self._fleet.no_larger(n) if self._warming is not None else []
                    if left_out:
                        self._fleet.untimed = left_out
                        log.info("warm-up: a batch of %d already takes up %s, so none of %s is run", n,
                                 self._fleet._chunk(), " or ".join(str(size) for size in left_out))
                        self._batcher.at_most(n)
                        break
            if self._fleet is not None:
                self._say_short(answered[0][0])
                self._fleet.timed(frame_ms, {n: slack.quantile((_frames.taken_ms(n, ms, frame_ms) for ms in read[1:]),
                                                               0.5) for n, read in ahead.items()})
                seats, _ = await self._fleet.count([])
                self._fleet.capacity = seats
                # an estimate, and said to be one: count([]) has no robot on it, so it reads a default round trip and
                # the warm-up's batch times, and it changes as robots connect and report theirs
                log.info("seats about %d robot%s (an estimate: a default network latency, the warm-up's batch times); "
                         "it changes as robots connect, each seated by the network latency it reports",
                         seats, "" if seats == 1 else "s")
                await self._fleet.say_frames(seats)
        except Exception as e:  # noqa: BLE001 (whatever the policy raised: serve() raises it once the server stops)
            self._fail(e)
            return
        self._state = "ready"
        log.info("ready")
        # PyAV checked ahead, the server ready and said so, where its robots may send video - as it serves, not as
        # `sequence serve --time` times the policy with nothing beside it (time_acts runs this warm-up with no _start,
        # so no _warming)
        if self._video and self._warming is not None:
            from .._core import video_check

            video_check.ahead()

    def time_acts(self, runs: int = 100) -> dict:
        """`sequence serve --time`: the warm-up as the server runs it - every rank joined, the speed-ups tried on the
        examples and kept where they are as fast and as exact (a capture or a compile in it), each batch size called on
        the example - then `runs` more calls of each size on the policy's thread, this one where its `thread` is a Here,
        nothing served: {"warm_s": the warm-up's seconds, "sizes": {n: {"ms": the runs' times, in order}}, "on": the
        speed-ups kept, "card_bytes", "torch_bytes": _gpu_memory's}. The policy's error, or a rank's, is raised."""
        if self._example_body is None:
            raise ValueError("timing a policy takes an observation to time it on: example=, or its @sample")
        began, on_this_one = time.perf_counter(), isinstance(self._thread, Here)
        if on_this_one:
            beside(lambda: asyncio.run(self._warm_up()), self._thread)
        else:
            asyncio.run(self._warm_up())
        warm_s = time.perf_counter() - began
        if self._state == "failed":
            raise self.failure
        example = own(msgpack_io.unpack(self._example_body))
        sizes = {}
        for n in self._sizes or [1]:
            ms = []
            for _ in range(runs):
                started = time.perf_counter()
                if on_this_one:
                    self._call([example] * n)
                else:
                    self._thread.submit(self._call, [example] * n).result()
                ms.append((time.perf_counter() - started) * 1000.0)
            sizes[n] = {"ms": sorted(ms)}
        card_bytes, torch_bytes = _gpu_memory()
        return {"warm_s": warm_s, "sizes": sizes, "on": list(self.optimized.get("on") or []),
                "card_bytes": card_bytes, "torch_bytes": torch_bytes}

    def _say_short(self, output: Any) -> None:
        """A warning where the policy's answer to the example holds fewer steps than its robots are timed to play of
        each answer (action_chunk_valid_len, else action_chunk_replan_at): each robot would run out of steps before its
        next answer comes, and the warm-up would say ready all the same. Its steps are as network.loop.steps reads them;
        an answer it cannot read them from is not checked."""
        try:
            rows = len(_steps(output))
        except (TypeError, ValueError):
            return
        steps = self._fleet.plays["action_chunk_valid_len"]
        if rows >= steps:
            return
        declared = (f"the {steps} it declares valid (action_chunk_valid_len)"
                    if self._steps_named == "action_chunk_valid_len"
                    else f"the {steps} it plays before asking for the next (action_chunk_replan_at)")
        log.warning("the policy answers %d step%s, fewer than %s: its robots run out of steps before the next answer "
                    "comes", rows, "" if rows == 1 else "s", declared)

    def _optimize(self, examples: list) -> dict:
        """On the policy's thread: the speed-ups tried on `examples`, each read back from msgpack as a robot's
        observation is (engine.optimize), and its report. A copy of a @seq.policy class's (engine.episodes.PolicyCopy)
        names the call they are tried on, `checked`: its policy's act function called directly, as the platform tries
        a version's, and may name what it is tried on (`checked_on`: the observations before each act, for a policy
        that keeps its episodes). Its own call holds the policy further down than optimize looks for the policy's
        modules; they are changed in place, so that call then serves what was kept. Checked once for the policy on this
        machine: a later start puts in place what the check turned on (engine.kept.checked_once)."""
        from .kept import checked_once

        speedups = {name: value for name, value in self._speedups.items()
                    if name not in ("cfg_parallel", "pipeline_parallel")}
        said = checked_once(self._checked(), examples, batch=self._sizes, say=self.said, **speedups)
        return said.report

    def _checked(self) -> Any:
        """What the speed-ups look for the policy's modules in: the copy's call where it names one (`checked`), and a
        policy served with no copy of a class's: the policy itself."""
        return getattr(self._plane.copy, "checked", None) or self._policy

    def _fail(self, e: BaseException) -> None:
        if isinstance(e, _Closed):                       # not the policy's: the warm-up stops, and says why
            log.info("warm-up stopped: %s", e)
            # and the server with it, as on a failure - serve() returns once it stops, a thread running it ending - with
            # no failure of the policy's to raise
            if self.on_failure is not None:
                self.on_failure()
            return
        self.failure = e
        self._state = "failed"
        if isinstance(e, _ranks.GroupHalted):
            log.error("the ranks of this server did not come together (%s): stopping", e)
        elif isinstance(e, _NoThread):
            log.error("%s: stopping", e)
        else:
            log.error("the policy failed on the example (%s): stopping", _said(e))
        if self.on_failure is not None:
            self.on_failure()

    def _failed_said(self) -> str:
        """Why the warm-up failed, as /ping and a robot's act are told it while the server stops: what the policy raised
        on the example - or a thread of the server's the system would not start (_NoThread), no error of the policy."""
        if isinstance(self.failure, _NoThread):
            return str(self.failure)
        return f"the policy failed on the example: {_said(self.failure)}"

    def close(self) -> None:
        """Stop the warm-up and the policy's thread; a call in progress finishes on it."""
        if self._warming is not None and not self._warming.done():
            self._warming.cancel()
        self._plane.close()
        self._thread.shutdown(wait=False, cancel_futures=True)
        if self._fleet is not None:
            self._fleet.close()
        if self._group is not None and self._group.leads:
            self._group.close()                          # each rank told the server stopped: it returns from serve()

    # ── HTTP ──────────────────────────────────────────────────────────────────────────────────────────────────────────
    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] == "websocket" and self._window is not None and scope.get("path") == _record.PATH:
            await _record.serve_recorder(scope, receive, send, self._window, self._may_open)
            return
        if scope["type"] == "websocket":
            self._start()
            await self._intake(scope, receive, send)     # GET /stream: each message served as a request (_http)
            return
        await self._http(scope, receive, send)

    def _may_open(self, scope) -> bool:
        """Whether a WebSocket's upgrade carries the token, where the server asks for one."""
        return self._token is None or self._authorized(scope)

    def _on_stream(self, scope, push) -> Optional[Callable[[], None]]:
        """A robot's stream opened, where robots are seated: counted for the robot it names (X-Seq-Session), whose seat
        goes as the last of its streams closes (_Fleet.closed) - what to call then; None for a stream that names no
        robot, or a server that seats none."""
        robot = _robot(scope) if self._fleet is not None else None
        if robot is None:
            return None
        fleet = self._fleet
        fleet.opened(robot)
        return lambda: fleet.closed(robot)

    def _stream_headers(self) -> list:
        """What the answer that opens a robot's stream carries: the stream's format - and that the policy reads each
        act's newest observation alone, so a robot leaves out a frame a newer one stood behind - beside what every
        answer carries."""
        return [(b"x-seq-act-formats", self._formats), (_SERVER, self._identity),
                (_which.HEADER.encode(), json.dumps(self._runs).encode())]

    async def _http(self, scope, receive, send) -> None:
        """Every request - over HTTP, or carried by a robot's stream (StreamIntake) - by its path."""
        if scope["type"] == "websocket":                 # a WebSocket at any other path: refused (403)
            if (await receive()).get("type") == "websocket.connect":
                await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            return
        self._start()
        path, method = scope["path"], scope["method"]
        if self._token is not None and not self._authorized(scope):
            await self._respond(send, 401, b"this server needs its token: Authorization: Bearer <token>",
                                extra=[(b"www-authenticate", b"Bearer")])
        elif path in _METHODS and method not in _METHODS[path].split(", "):
            await self._respond(send, 405, f"{_METHODS[path].split(',')[0]} {path}".encode(),
                                extra=[(b"allow", _METHODS[path].encode())])
        elif path == "/act":
            await self._act(scope, receive, send)
        elif path == "/ping":
            await self._ping(scope, send)
        elif path == "/observe":
            await self._observe(scope, receive, send)
        elif path == "/observe/room":
            await self._room(scope, send)
        elif path == "/act/episode_end":
            await self._episode_end(scope, receive, send)
        elif path == "/example":
            if self._example_body is None:
                await self._respond(send, 404, b"no example: this server was started without one (serve(example=...))")
            else:
                await self._respond(send, 200, self._example_body, content_type=msgpack_io.MEDIA_TYPE.encode())
        else:
            await self._respond(send, 404, b"this server answers GET /stream, POST /observe, POST /act, "
                                           b"POST /act/episode_end, GET /ping and GET /example")

    async def _lifespan(self, receive, send) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                self._start()
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                self.close()
                await send({"type": "lifespan.shutdown.complete"})
                return

    def _authorized(self, scope) -> bool:
        scheme, _, credential = _header(scope, b"authorization").partition(b" ")
        return scheme.lower() == b"bearer" and hmac.compare_digest(credential.strip(), self._token or b"")

    async def _ping(self, scope, send) -> None:
        if self._group is not None and self._group.halted is not None and self._state == "ready":
            await self._respond(send, 500, f"this server's ranks serve no more: {self._group.halted}".encode())
        elif self._state == "ready" and (why := await self._no_seat(scope)) is not None:
            # a robot's ready poll (wait_until_ready) where it has no seat and none is free for it: not ready for it,
            # in the words its first act would be refused with - asked again after Retry-After
            await self._refuse(send, _Refused("UNAVAILABLE", why, details={"reason": NOT_SEATED_REASON},
                                              retry_after_s=RETRY_AFTER_S))
        elif self._state == "ready":
            said = {"server": "sequence-ai", "version": self._version, "up_s": round(time.monotonic() - self._began, 1),
                    "pid": os.getpid(), "policy": self._name,
                    "optimized": list(self.optimized.get("on") or []),
                    "runs": self._runs}                          # as its robots' Policy.version says it
            if self._video is not None:
                # whether its robots may send video: a robot told False loads no video encoder (OwnGateway.video)
                said["video"] = self._video
            if self._fleet is not None:
                # how its robots play an answer, which a robot's Policy counts what is left of one by; the robots
                # seated against the seats the latest count gave; and what a batch of each size takes here, which
                # robots are seated and held by
                fleet = self._fleet
                fleet.let_go(time.perf_counter())
                said.update(play=dict(self._play_said), robots=len(fleet.seats), seats=fleet.capacity,
                            batch_ms={str(n): round(ms, 1) for n, ms in fleet.batch_ms().items()})
            elif self._play_said:
                # how its robots play an answer where it seats none by it: its policy's declarations, which a robot's
                # Policy reads its hz and chunk from and holds its answers to (late.py)
                said["play"] = dict(self._play_said)
            asked = _act_asked(scope)
            if asked is not None:
                said["act"] = self._act_said(asked)
            await self._respond(send, 200, json.dumps(said).encode(), content_type=b"application/json")
        elif self._state == "failed":
            await self._respond(send, 500, self._failed_said().encode())
        elif self._group is not None and self._group.joined() < self._group.size:
            await self._respond(send, 503, f"waiting for its ranks: {self._group.joined()} of {self._group.size} "
                                           f"joined".encode(), extra=[(b"retry-after", str(RETRY_AFTER_S).encode())])
        else:
            await self._respond(send, 503, b"warming up: the policy is running on the example",
                                extra=[(b"retry-after", str(RETRY_AFTER_S).encode())])

    async def _no_seat(self, scope) -> Optional[str]:
        """Why the robot a ping names (X-Seq-Session) would not be seated now - none, for a robot seated, one a seat is
        free for, a ping that names no robot, or a server that seats none. It only looks (_Fleet.admit's `look`): the
        robot's first act takes the seat. It looks by the round trip the ping says (X-Seq-Outside-Ms, read as an act's
        is: _said), at slack.ROUND_TRIP_MS where it says none: the robot's first act is seated by its own, and a robot
        nearer than the default may fit where one at it would not."""
        robot = _robot(scope) if self._fleet is not None and self._fleet.seating is not None else None
        if robot is None:
            return None
        outside = slack.outside_ms(_header(scope, _OUTSIDE).decode("latin-1"))
        return await self._fleet.admit(robot, outside, look=True)

    async def _act(self, scope, receive, send) -> None:
        declared = _header(scope, b"content-length")
        if declared.isdigit() and int(declared) > self._limit:
            await self._too_large(send)
            return
        body = await _body(receive, self._limit)
        if body is None:
            await self._too_large(send)
            return
        await self._act_call(scope, send, body, time.perf_counter(), self._said(scope))

    def _said(self, scope) -> Optional[tuple]:
        """What an act says of its robot, where robots are scheduled: (its name, its round trip in ms, what is left of
        the answer it plays in ms), each None where it says none; None for an act that names no robot."""
        if self._fleet is None:
            return None
        robot = _robot(scope)
        if robot is None:
            return None
        return (robot, slack.outside_ms(_header(scope, _OUTSIDE).decode("latin-1")),
                slack.left_ms(_header(scope, _LEFT).decode("latin-1")))

    # ── a robot's stream: its observations as they are made, and the acts after them ─────────────────────────────────
    async def _observe(self, scope, receive, send) -> None:
        """POST /observe: a post of one episode's observations kept and forwarded (engine.data_plane), answered
        {"through": how far its episode is whole} - or the platform's refusal (ErrorBody)."""
        declared = _header(scope, b"content-length")
        if declared.isdigit() and int(declared) > self._limit:
            await self._too_large(send)
            return
        body = await _body(receive, self._limit)
        if body is None:
            await self._too_large(send)
            return
        kind = _header(scope, b"content-type").split(b";")[0].strip().lower().decode("latin-1")
        robot = _robot(scope) or ""
        try:
            through = await self._plane.observe(body, kind, robot=robot, asks=bool(_header(scope, ASKS_LOST)))
        except _Refused as e:
            await self._refuse(send, e, robot)
            return
        await self._respond(send, 200, json.dumps({"through": through}).encode(), content_type=_JSON)

    async def _room(self, scope, send) -> None:
        """GET /observe/room: {"room": whether an observation its robot was refused for want of it would be taken}."""
        robot = _robot(scope) or ""
        try:
            room = self._plane.room(scope.get("query_string") or b"", robot=robot)
        except _Refused as e:
            await self._refuse(send, e, robot)
            return
        await self._respond(send, 200, json.dumps({"room": room}).encode(), content_type=_JSON)

    async def _act_call(self, scope, send, body: bytes, began: float, said: Optional[tuple] = None) -> None:
        """The platform's act (POST /act, JSON): {"call": "act", "episode_id", "seq"} - the policy on its episode's
        newest observation once the `seq` before it are in; answered {"outputs": what the policy returned}, in msgpack
        where the robot asks for it (Accept), else JSON - or the platform's refusal (ErrorBody). `said`: what the act
        says of its robot (_said), which is seated - or refused unavailable for NOT_SEATED_REASON, with why - before the
        act waits for its observation, and keeps its seat until the act ends. An act that names its request id runs
        once (_sender): the same act again - on another of the robot's lines, or sent again after its answer was lost -
        is handed the first's answer, waiting for it while it runs, and for KEPT_S after (_Kept)."""
        sender = _sender(scope)
        if sender is None:
            await self._send_answer(send, await self._act_answer(scope, body, began, said))
            return
        run = self._running.get(sender)
        if run is None:
            kept = self._kept.get(sender)
            if kept is not None:
                await self._send_answer(send, kept)
                return
            # a task of its own: it runs on - and the same act sent again is still handed its answer - when this
            # request's client goes before it ends
            run = asyncio.ensure_future(self._act_answer(scope, body, began, said))
            self._running[sender] = run
            self._running_began[sender] = time.monotonic()
            run.add_done_callback(lambda done: self._ran(sender, done))
        await self._send_answer(send, await asyncio.shield(run))

    def _act_said(self, rid: str) -> dict:
        """What /ping?act=<rid> says of the act sent under that request id (X-Seq-Request-Id), as a platform worker
        says it: running, and for how long; else not running, and whether it was answered - so a robot whose act
        outlived its bound is told it still runs here, rather than sending it again (worker_transport.act_running)."""
        began = [at for sender, at in list(self._running_began.items()) if sender[0] == rid]
        if began:
            return {"running": True, "for_s": round(time.monotonic() - min(began), 1)}
        return {"running": False, "answered": self._kept.answered(rid)}

    def _ran(self, sender: tuple, run: "asyncio.Future") -> None:
        """An act's run ended: no longer running, and its answer kept for the same act sent again where the policy gave
        it (_policy_gave)."""
        if self._running.get(sender) is run:
            del self._running[sender]
            self._running_began.pop(sender, None)
        if not run.cancelled() and run.exception() is None and _policy_gave(run.result()):
            self._kept.keep(sender, run.result())

    async def _send_answer(self, send, answer: tuple) -> None:
        status, payload, content_type, extra = answer
        await self._respond(send, status, payload, content_type=content_type, extra=extra)

    async def _act_answer(self, scope, body: bytes, began: float, said: Optional[tuple]) -> tuple:
        """_act_call's answer to one act, as (status, body, its content type, the headers it adds)."""
        try:
            call = json.loads(body)
            if not isinstance(call, dict):
                raise ValueError("an act's body is a JSON object")
        except ValueError as e:
            return _refusal(_Refused("INVALID_REQUEST", f"the act does not read: {e}", details={"reason": "body"}))
        if self._group is not None and self._group.halted is not None:   # no rank answers alone: said before it waits
            return _refusal(_Refused("UNAVAILABLE", f"this server's ranks serve no more: {self._group.halted}",
                                     details={"reason": "crashed"}))
        if said is None:
            return await self._act_on(scope, call, began, None)
        if self._fleet.seating is None:          # no batch timed yet to seat its robot by: said before it waits
            return _refusal(self._not_ready())
        refused = await self._fleet.admit(said[0], said[1])
        if refused is not None:
            return _refusal(_Refused("UNAVAILABLE", refused, details={"reason": NOT_SEATED_REASON}))
        try:
            return await self._act_on(scope, call, began, said)
        finally:
            self._fleet.done(said[0])

    async def _act_on(self, scope, call: dict, began: float, said: Optional[tuple]) -> tuple:
        """_act_answer's answer to an act that reads, its robot seated where `said` names one: the policy on the act's
        observation, once that came."""
        episode = call.get("episode_id")
        robot = _robot(scope) or ""
        try:
            if call.get("call") == "act" and "inputs" not in call:     # the call alone, as the platform's worker
                observation = await self._plane.act(episode, call.get("seq"), robot=robot,
                                                    resends=call.get("resends") is True)
                # its seed (policy.act(seed=...)) goes with it to a policy that takes one, as a platform's worker hands
                # it on: on the act's handle (episodes._Act), which a plain function, handed its observation, lacks
                if call.get("seed") is not None and hasattr(observation, "seeded"):
                    observation = observation.seeded(call["seed"])
            else:
                raise _Refused("INVALID_REQUEST", 'an act\'s body is {"call": "act", "episode_id", "seq"}: it '
                               "carries no data, which goes by POST /observe", details={"reason": "call"})
        except Exception as e:  # noqa: BLE001 (refused, or an observation of its episode failed: each act says which)
            return _refusal(e if isinstance(e, _Refused) else _refused_for(e), robot)
        wants = msgpack_io.MEDIA_TYPE.encode() in _header(scope, b"accept").lower()
        status, payload, content_type = await self._policy_on(
            observation, robot=robot, episode=episode if isinstance(episode, str) else None, step=call.get("seq"),
            binary=wants, began=began, said=said)
        return status, payload, content_type, ()

    def _not_ready(self) -> "_Refused":
        """Why an act's robot cannot be seated yet: the warm-up, which times the batches, still runs - the robot says
        so and asks again after RETRY_AFTER_S, as while a platform's worker starts (warming) - or it failed, and this
        server stops."""
        if self._state == "failed":
            return _Refused("UNAVAILABLE", self._failed_said(), details={"reason": "crashed"})
        return _Refused("WARMING", "warming up: the policy is running on the example",
                        details={"stage": "warming up"}, retry_after_s=RETRY_AFTER_S)

    async def _episode_end(self, scope, receive, send) -> None:
        """POST /act/episode_end {"episode_id"}: everything kept of the episode goes - {"ok": true, "episode_id"} -
        and, where robots are scheduled, its robot's timing with it (_Fleet.ended): its seat and round trip stay."""
        body = await _body(receive, self._limit)
        try:
            episode = json.loads(body or b"{}").get("episode_id")
        except (ValueError, AttributeError):
            episode = None
        robot = _robot(scope)
        try:
            whose = self._plane.end(episode, robot=robot or "")
        except _Refused as e:
            await self._refuse(send, e)
            return
        if self._fleet is not None and whose:
            # its next act starts an episode: scheduled as a first request, not by the one that ended - the robot's
            # whose episode it was, where the end names none too (DataPlane._unnamed)
            self._fleet.ended(whose, episode)
        await self._respond(send, 200, json.dumps({"ok": True, "episode_id": episode}).encode(), content_type=_JSON)

    async def _refuse(self, send, refused: Any, robot: str = "") -> None:
        await self._send_answer(send, _refusal(refused, robot))

    async def _policy_on(self, observation: Any, *, robot: str = "", episode: Optional[str] = None,
                         step: Optional[int] = None, binary: bool = True,
                         began: Optional[float] = None, said: Optional[tuple] = None) -> tuple:
        """The platform's answer to one act, (status, body, its content type): {"outputs": what the policy returned,
        "perf": {"handler_ms" - from the act's last byte (`began`) to its answer, which the robot takes off its round
        trip -, "inference_ms"}}, in msgpack with `binary`, else JSON - or the platform's refusal (ErrorBody). Kept for
        the recorders (engine.recorder) as an act of `robot`'s answered from the observation `step` of `episode` (None:
        one it carried). `said`: what the act says of a robot seated (_said): its act held for others only as long as
        the answer it plays leaves it (slack.Aligner), from `began`."""
        name = None if said is None else said[0]
        if name is not None:
            entered = time.perf_counter() if began is None else began
            self._fleet.arrived(name, entered, said[1], said[2], episode=episode)
        return await self._answered(observation, robot, episode, step, binary, began, name)

    async def _answered(self, observation: Any, robot: str, episode: Optional[str], step: Optional[int],
                        binary: bool, began: Optional[float], name: Optional[str]) -> tuple:
        """_policy_on's answer, the policy run on `observation` in its batch (the robot it is held for: `name`)."""
        try:
            output, model_s, dispatched, size = await self._batcher(observation, key=name)
            self._plane.check(episode, robot=robot)    # an observation of it failed meanwhile: not answered
        except _ranks.GroupHalted as e:          # a rank left, or failed a call: no rank can answer alone
            refused = _Refused("UNAVAILABLE", f"this server's ranks serve no more: {e}", details={"reason": "crashed"})
            return refused.status, refused.body(), _JSON
        except Exception as e:  # noqa: BLE001 (whatever the policy raised: the robot is told, and the log has where)
            refused = _refused_for(e)
            return refused.status, refused.body(robot), _JSON
        perf = {"inference_ms": round(model_s * 1000, 3)}
        if began is not None:
            perf["handler_ms"] = round((time.perf_counter() - began) * 1000, 3)
        answer = {"outputs": output, "perf": perf}
        try:
            payload = msgpack_io.pack(answer) if binary else _in_json(answer)
        except (msgpack_io.MsgpackError, TypeError, ValueError) as e:
            refused = _unsent(answer, e, binary)
            log.log(logging.WARNING if refused.status < 500 else logging.ERROR, "%s", refused)
            return refused.status, refused.body(), _JSON
        if self._fleet is not None:
            self._fleet.answered(name, size, dispatched, model_s, episode=episode)
        if self._window is not None:
            self._window.act(robot, episode, step, output, _which.version(self._runs, self._play_said))
        return 200, payload, msgpack_io.MEDIA_TYPE.encode() if binary else _JSON

    async def _too_large(self, send) -> None:
        refused = _Refused("PAYLOAD_TOO_LARGE", f"the body is over this server's limit of {self._limit} bytes")
        await self._respond(send, refused.status, refused.body(), content_type=_JSON, close=True)

    async def _respond(self, send, status: int, body: bytes, *, content_type: bytes = _TEXT, close: bool = False,
                       extra: Iterable = ()) -> None:
        headers = [(b"content-type", content_type), (b"content-length", str(len(body)).encode()),
                   (_SERVER, self._identity), (b"x-seq-act-formats", self._formats), *extra]
        if close:
            headers.append((b"connection", b"close"))  # the rest of a body over the limit is not read
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def _data_plane(copy: Any = None, *, most: int = LIMIT) -> Any:
    """The robots' data plane (engine.data_plane), its frames going to `copy` (engine.episodes.PolicyCopy) where one is
    given, a post's compressed items turned back into `most` bytes at most. ImportError on Python 3.9, where the
    contract sequence_ai.base is not: a robot's stream is the one way a robot reaches the server."""
    try:
        from .data_plane import DataPlane
    except ImportError as missing:
        # what it takes since sequence-ai 0.70.0: the contract is sequence-ai's own (sequence_ai.base), built on
        # pydantic, which sequence-ai installs on Python 3.10 or later; sequence-base, the contract's package until
        # then, is installed with it on no Python, so a reader sent to install it would hold two contracts
        raise ImportError(f"serve() takes each robot's stream, which needs sequence-ai's contract "
                          f"(sequence_ai.base): Python 3.10 or later, where pip install sequence-ai installs pydantic, "
                          f"which the contract is built on ({missing})") from missing
    return DataPlane(copy=copy, most=most)


def _header(scope, name: bytes) -> bytes:
    for key, value in scope.get("headers", ()):
        if key.lower() == name:
            return value
    return b""


async def _body(receive, limit: int) -> Optional[bytes]:
    """The request's body, or None once it is over `limit` bytes (what is left of it is not read)."""
    chunks, size = [], 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
        if not message.get("more_body"):
            break
    return b"".join(chunks)


def _with_tried(optimized: dict, tried: dict) -> dict:
    """What the warm-up kept, with a trial's report added (cfg_parallel's, pipeline_parallel's): its switches and what
    it turned on after the ones before it."""
    return {**optimized, **{k: v for k, v in tried.items() if k not in ("on", "switches")},
            "on": list(optimized.get("on") or []) + list(tried["on"]),
            "switches": {**(optimized.get("switches") or {}), **tried["switches"]}}


def _numpy(value: Any) -> Any:
    """`value` with each torch tensor and JAX array in it - in dicts, lists and tuples - as a numpy array, a dtype numpy
    or msgpack does not carry (bfloat16) as float32. Everything else is returned as it is: msgpack_io.pack names what it
    cannot send."""
    if isinstance(value, dict):
        return {key: _numpy(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_numpy(item) for item in value)
    if value is None or isinstance(value, (str, bytes, bytearray, bool, int, float)):
        return value
    import numpy as np

    if isinstance(value, np.generic):
        return value
    if not isinstance(value, np.ndarray):
        if callable(getattr(value, "detach", None)) and callable(getattr(value, "cpu", None)):   # a torch tensor
            tensor = value.detach().cpu()
            try:
                return tensor.numpy()
            except TypeError:                         # a dtype numpy has no counterpart for: bfloat16, float8
                return tensor.float().numpy()
        if not hasattr(value, "__array__"):
            return value
        value = np.asarray(value)                     # a JAX array, or another library's that numpy can read
    if value.dtype.kind == "V" and value.dtype.fields is None:
        try:
            return value.astype(np.float32)           # ml_dtypes' bfloat16, as a JAX array reads into numpy
        except (TypeError, ValueError):
            return value                              # raw bytes: msgpack_io.pack names the dtype it cannot send
    return value


def _version() -> str:
    """sequence-ai's version as installed; "dev" in a source checkout that was never installed."""
    try:
        from importlib.metadata import version

        return version("sequence-ai")
    except Exception:  # noqa: BLE001 (no installed metadata: a checkout run as it is)
        return "dev"


def _said(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds * 1000:.1f} ms"


def _gpu_memory() -> tuple:
    """(bytes in use on the cards torch used - as nvidia-smi counts them, the CUDA context and libraries with what is
    held - and the most of them torch's allocator held, its cache included), over the cards torch put memory on alone:
    asking another would open a context there. (None, None) where the policy never loaded torch or torch put nothing
    on a GPU."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None, None
    used = [d for d in range(torch.cuda.device_count()) if torch.cuda.max_memory_reserved(d)]
    if not used:
        return None, None
    card = sum(total - free for free, total in (torch.cuda.mem_get_info(d) for d in used))
    return card, sum(torch.cuda.max_memory_reserved(d) for d in used)


def time_policy(policy: Callable[[Any], Any], *, runs: int = 100, say: Callable[[str], Any] = print,
                **options: Any) -> dict:
    """`sequence serve --time`'s measure (App.time_acts) of `policy` as serve() would serve it with `options` - batch,
    example, examples, copy, how its answers play and the speed-ups: no port opened, no robot taken. Its speed-ups'
    lines go to `say` as they are tried (print: before its times), the words `sequence serve` logs them in.
    WHY: those lines went to this module's logger, which only a server gives a handler, so up to 0.71.11 `--time` said
    none of them - not why a speed-up stayed off, nor which line of the policy's kept it so."""
    app = App(policy, record=False, thread=Here(), **options)
    app.said = lambda line: say(line)            # optimize()'s lines, where the server's log would take them
    try:
        return app.time_acts(runs)
    finally:
        app.close()


# ── serve() ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def serve(policy: Callable[[Any], Any], *, host: Optional[str] = None, port: int = 8000,
          batch: Optional[Iterable[int]] = None, token: Optional[str] = None, tls: Any = False, example: Any = None,
          limit: int = LIMIT, log_level: str = "info", record: bool = True, copy: Any = None,
          hz: Optional[float] = None, action_chunk_valid_len: Optional[int] = None,
          action_chunk_replan_at: Optional[int] = None, max_wait_for_batch: Optional[float] = None,
          examples: Optional[list] = None, cuda_graphs: Optional[bool] = None, whole_graph: Optional[bool] = None,
          torch_compile: bool = False, fused_kernels: bool = False, tensorrt: bool = False,
          precision: Optional[str] = None, tolerance: Any = None, cfg_parallel: bool = False,
          pipeline_parallel: bool = False, shutdown: Optional[Callable[[], Any]] = None) -> None:
    """
    Serve `policy` to robots elsewhere until the process is stopped (Ctrl-C), the module's docstring having what each
    part does by default:

        serve(policy, port=8000, example=observation)                                    # one observation per call
        serve(policy_on_a_list, batch=[1, 2, 4, 8], example=observation)                 # a list per call
        serve(policy_on_a_list, batch=[1, 2, 4], example=observation,                    # each robot by its own time
              hz=20, action_chunk_valid_len=15, action_chunk_replan_at=8)

    policy     a function: an observation in - a dict, as the robot sent it, numpy arrays as arrays, each its own to
               write into - and what the robot gets back out: a dict, an array, a list; torch tensors and JAX arrays
               are sent as numpy. It is called on the thread that calls serve(), so what PyTorch keeps for each thread,
               such as torch.set_grad_enabled, is as that thread set it
    host       None: every address of this machine (0.0.0.0, and :: where it has IPv6). "127.0.0.1": this machine only
    port       the port, 8000
    batch      None: one observation per call. A list of batch sizes, 1 among them: `policy` takes a list of
               observations and returns a list of outputs, one for each, in order, and is called with the largest
               listed number of the observations waiting; examples/openpi_fast.py's infer_batch is one
    token      a robot must send Authorization: Bearer <token> (connect(url, token=...)); None: $SEQ_SERVE_TOKEN if
               it is set, else one made as it starts and printed whole - none where `host` is this machine's
               loopback alone (127.0.0.1, ::1), which only this machine reaches, where `sequence serve` makes one
               all the same (its --token "" asks for none); "": no token
    tls        True: robots reach it over HTTPS (https://), on a certificate made for this user the first time and
               kept (engine.tls), whose SHA-256 fingerprint it prints as it starts: a robot passes it as
               connect(url, fingerprint=...) and accepts no other certificate. (certfile, keyfile): a certificate of
               your own, pinned the same way. False, the default: plain HTTP, nothing encrypted
    example    an observation the policy is run on before /ping says ready, at each batch size, and that GET /example
               hands out (the check command uses it)
    limit      the most bytes a request's body, or a message of a robot's stream, may hold, and a post's compressed
               items turned back: 128 MiB. Its robots' streams hold eight times that at once between them, or 1 GiB if
               that is more: an observation or act past it is answered 429 busy, and its robot sends it again
    log_level  uvicorn's and this module's: "info" says where it listens and how the warm-up went
    record     False: the server keeps nothing of the robots' steps for a recorder (GET /record, engine.recorder); else
               the last minute of them, in memory, for network.record to read as they come
    examples   observations the speed-ups are checked on before /ping says ready (engine.optimize): 32 or more of
               your robot's own check more than `example` alone, which is used when none are given
    cuda_graphs   False: no module of the policy is replayed from CUDA graphs (engine.optimize)
    whole_graph   False: no run's whole call into the model is replayed as one graph
    torch_compile, fused_kernels, tensorrt   True: tried during the warm-up, each kept where its outputs stay within
               `tolerance` of eager mode's and acts are faster (engine.optimize)
    precision  "fp16", "fp32" or "fp8": tried the same way; None, the default: the model's own dtype
    tolerance  the difference you accept from eager mode's outputs for the switches above: a number (the largest
               absolute difference), or {"max_abs": ..., "mean_abs": ..., "cosine": ...}; one of them on without it
               is refused (ValueError) before the server starts
    cfg_parallel  True, on a server of two processes (torchrun --nproc-per-node 2): the policy's model called with its
               guidance's two halves in one batch runs one half in each, tried during rank 0's warm-up and kept where
               its outputs stay within `tolerance` and acts are faster (engine.cfg_parallel)
    pipeline_parallel  True, on a server of two processes or more (torchrun --nproc-per-node N): the run of blocks the
               policy's model calls one after another split into one stage a process, each call of it passed through
               the stages in parts - a diffusion transformer's tokens in patches, or rows of its batch - tried during
               rank 0's warm-up and kept where its outputs stay within `tolerance` and acts are faster
               (engine.pipeline_parallel)
    copy       the copy of the policy each episode's frames go to (engine.episodes.PolicyCopy: a @seq.policy class's
               episodes, observe function, on_episode and plans, as a deployment's worker runs them); `policy` is then
               its call - `sequence serve` gives both
    hz, action_chunk_valid_len, action_chunk_replan_at
               how a robot plays an answer, as @seq.policy declares it: how many of an answer's steps it plays a second,
               how many of them it may play (N; None: action_chunk_replan_at) and the step, counted from when an act was
               sent, at which it sends the next (k; None: N, a robot asking once an answer is played out, which leaves
               its acts no time to wait for others). Given, each robot's acts wait for a batch only as long as its own
               answer leaves it time, and only the robots it answers in time are seated, each by its own network
               latency (the module's docstring). Needs `example`, to time the batches
    max_wait_for_batch
               how long a robot waits for an answer at most, in seconds from when it sent its act: its acts are held and
               its robots seated by that instead of what is left of the answer it plays (its actions may run out)
    shutdown   run on this thread once a SIGTERM has stopped the server, before the process ends by it, all of that in
               9 s (engine.here.ENDS_S): a @seq.policy class's @shutdown, which `sequence serve` gives it. After a
               Ctrl-C serve() returns, and its caller runs it - as it may where the SIGTERM ends no process, a
               container's first: give one that does its work once, however often it is called

    Raises what the policy raised on the example, once the server has stopped - a RuntimeError that says so where the
    system would not start a thread of the server's; OSError when the port is taken;
    ImportError on Python 3.9, where the contract sequence_ai.base is not, or where tls=True has neither the
    cryptography package nor the openssl command to make its certificate with; ValueError for hz,
    action_chunk_valid_len, action_chunk_replan_at or max_wait_for_batch that do not say how a robot plays an answer,
    or given with no example, and for a tls= that does not hold a certificate and its key.
    """
    # A robot's token unless told not to: none given, none in $SEQ_SERVE_TOKEN and a port beyond this machine's
    # loopback - one made here, by the rank that serves the robots, and printed whole below to be pasted. Without one,
    # whoever reaches the port runs the policy, reads the robots' steps on GET /record and posts observations into
    # their episodes. A server on loopback alone is reached from this machine only: none, as before - `sequence serve`
    # makes one there all the same, and hands it in as token= (seq/serve_local.py).
    group = _ranks.from_env()
    leads = group is None or group.leads
    made = secrets.token_urlsafe(16) if token is None and token_of(None) is None and leads and \
        not _here_only(host, port) else None
    token = made or token_of(token)
    # HTTPS where asked for, by the rank that serves the robots: its certificate, made the first time (engine.tls), and
    # the fingerprint robots pin - had before anything is built, so a certificate that cannot be had is said first
    certificate = _tls.files(tls) if tls is not False and tls is not None and leads else None
    pin = _tls.fingerprint(certificate[0]) if certificate else None
    here = Here()
    app = App(policy, batch=batch, token=token, example=example, limit=limit, record=record, copy=copy, hz=hz,
              action_chunk_valid_len=action_chunk_valid_len, action_chunk_replan_at=action_chunk_replan_at,
              max_wait_for_batch=max_wait_for_batch, examples=examples, cuda_graphs=cuda_graphs,
              whole_graph=whole_graph, torch_compile=torch_compile, fused_kernels=fused_kernels, tensorrt=tensorrt,
              precision=precision, tolerance=tolerance, cfg_parallel=cfg_parallel,
              pipeline_parallel=pipeline_parallel, thread=here)
    if app._group is not None and not app._group.leads:
        _follow(app, log_level, shutdown)             # a rank other than 0: no port of robots', rank 0's calls alone
        return
    server = _uvicorn(app, log_level, limit=limit, certificate=certificate)
    sockets = _listen(host, port)
    # the policy failed on the example: /ping says so with why for FAILED_SAID_S - a robot waiting on it hears the
    # reason, where a server gone at once left it waiting out its whole bound - then the server stops. Timed on the
    # server's own event loop, which the warm-up fails on (App._fail): stopping it starts no thread.
    # WHY: a threading.Timer stopped it, and where the failure was the system starting no more threads (a container's
    # --pids-limit), the Timer's own thread was refused too - the server never stopped.
    app.on_failure = lambda: asyncio.get_running_loop().call_later(FAILED_SAID_S, setattr, server, "should_exit", True)
    _log_with(log_level)

    where = " and ".join(_url(sock, tls=pin is not None) for sock in sockets)
    paths = ("GET /stream, POST /observe, POST /act, GET /ping"
             + (", GET /example" if example is not None or examples else "")
             + (", GET /record" if record else ""))
    calls = "one observation per call" if batch is None else \
        f"batches of {', '.join(str(n) for n in sorted({int(n) for n in batch}))}"
    log.info("serving %s on %s (%s); %s", getattr(policy, "__qualname__", type(policy).__name__), where, paths, calls)
    if app._fleet is not None:
        # the numbers the policy declares and none it does not, as /ping says them (_declared)
        plays = app._play_said
        said = [f"{plays['hz']:g} Hz"]
        if "action_chunk_valid_len" in plays:
            said.append(f"{plays['action_chunk_valid_len']} valid steps")
        if "action_chunk_replan_at" in plays:
            said.append(f"the next asked for at step {plays['action_chunk_replan_at']}")
        if "max_wait_for_batch" in plays:
            said.append(f"answers waited for {plays['max_wait_for_batch']:g} s at most")
        log.info("holds and seats each robot by its own time: %s", ", ".join(said))
    # what a robot must be told to connect, printed at once and whole, whatever the log level hides: the token made here
    # and, over HTTPS, the fingerprint it pins. A token of its own the robot has already: never printed.
    pinned = f', fingerprint="{pin}"' if pin else ""
    if made:
        # an address a robot reaches, never a placeholder: the line is pasted as it is (robot_url) - and, where the
        # server listens on every address, a second line for a robot on another machine
        url, elsewhere = robot_url(host, sockets[0].getsockname()[1], tls=pin is not None)
        who = "a robot on this machine" if elsewhere else "a robot"
        print(f'{who} connects with sequence_ai.connect("{url}", token="{made}"{pinned})', flush=True)
        if elsewhere:
            print(elsewhere, flush=True)
    elif pin:
        print(f"serving HTTPS: its certificate's SHA-256 fingerprint is {pin}, which a robot passes as "
              "connect(url, fingerprint=...)", flush=True)
    if token and not made:
        log.info("a robot needs the token: connect(url, token=...)")
    elif not token and not all(_loopback(sock) for sock in sockets):
        log.warning("no token: anyone who can reach port %d can run the policy (a token given, or $%s, asks for one)",
                    sockets[0].getsockname()[1], TOKEN_ENV)
    try:
        serving(server, sockets, here, shutdown)
    except KeyboardInterrupt:
        pass                                          # Ctrl-C: uvicorn has shut down, and says so; as uvicorn.run()
    finally:
        app.close()
        for sock in sockets:
            sock.close()
    if app.failure is not None:
        raise app.failure


def _follow(app: App, log_level: Optional[str], shutdown: Optional[Callable[[], Any]]) -> None:
    """A rank other than 0 of a group (engine.ranks): rank 0 joined, then each call of the policy it sends run on this
    thread - as rank 0 runs its own on the one that called serve() - until rank 0 stops."""
    group = app._group
    _log_with(log_level)
    log.info("%s: following rank 0 at %s:%d - it serves the robots, and sends this rank each call of the policy",
             group, group.host, group.port)

    def run_one(op: str, args: list) -> Any:
        if op == "call":                              # a batch of acts, or the warm-up's
            return _ranks.whole(app._call_here(app._unwire(args[0])))
        if op == "cfg_parallel":                      # the split put in place, or taken out, as on rank 0
            return split_trials.cfg_toggle(app, *args)
        if op == "pipeline_parallel":                 # the blocks' stages put in place, or taken out, as on rank 0
            split_trials.pp_toggle(app, *args)
            return None
        fn = app._mirrored.get(op)                    # an episode's frames to its observe function, its end, ...
        if fn is None:
            raise ValueError(f"rank 0 sent a call this rank does not know: {op!r}")
        return fn(*args)

    try:
        following(lambda: group.follow(run_one), shutdown)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
    log.info("%s: rank 0 stopped, and so does this rank", group)


def _uvicorn(app: App, log_level: Optional[str], *, limit: int = LIMIT,
             certificate: Optional[tuple] = None) -> Any:
    """The uvicorn server serve() runs `app` on: each response in one write, the app's lifespan for its warm-up, a
    robot's stream on the WebSocket network.websocket serves - a message as large as a request may be, the robot pinged
    every WS_PING_S -, no line per request, idle connections kept KEEP_ALIVE_S or until it is told to stop
    (engine.stopping). `certificate`, (certfile, keyfile) as engine.tls.files gives it: HTTPS on it, else plain HTTP."""
    try:
        import uvicorn
    except ImportError as missing:
        raise ImportError("serve() runs uvicorn, which sequence-ai installs and this environment lacks: "
                          "pip install sequence-ai") from missing
    from ..network import websocket
    from ..network.one_write import WholeResponse, one_write_http

    # HTTPS: the certificate and its key, and the forward-secret AEAD suites alone for TLS 1.2 (TLS 1.3's are its own) -
    # the "TLSv1" uvicorn sets by default in the releases this package takes up to 0.39 leaves TLS 1.2 to CBC suites
    # with SHA-1 (0.54 sets none, and Python's own list stands)
    secure = {} if certificate is None else {"ssl_certfile": certificate[0], "ssl_keyfile": certificate[1],
                                             "ssl_ciphers": "ECDHE+AESGCM:ECDHE+CHACHA20"}
    config = uvicorn.Config(WholeResponse(app), http=one_write_http(), lifespan="on",
                            ws=websocket.protocol(), ws_max_size=limit + (1 << 20),
                            ws_ping_interval=WS_PING_S, ws_ping_timeout=WS_PONG_S, log_level=log_level,
                            access_log=False, timeout_keep_alive=KEEP_ALIVE_S, server_header=False, **secure)
    return _stopping.server(config)


def _resolve(host: Optional[str], port: int) -> tuple:
    """The one (family, address) serve() binds for `host`, and the addresses to probe for a server already there. For
    `host` None the bind is None - the caller's dual 0.0.0.0/:: bind - and the probe is this machine's loopback; for a
    wildcard host, the probe is loopback of that family (macOS lets 0.0.0.0 bind over a port held on 127.0.0.1); for a
    concrete host, both are that address."""
    loopbacks = [(socket.AF_INET, "127.0.0.1")] + ([(socket.AF_INET6, "::1")] if socket.has_ipv6 else [])
    if host is None:
        return None, loopbacks
    family, _, _, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    if address[0] in ("0.0.0.0", "::"):
        return (family, address[0]), [(f, a) for f, a in loopbacks if f == family]
    return (family, address[0]), [(family, address[0])]


def answered_at(host: Optional[str], port: int) -> None:
    """Raise OSError(EADDRINUSE), worded, when a server already answers at `host`:`port` on this machine; return when
    nothing does. `sequence serve` calls this before it prints that it is serving, so a taken port is one line, not a
    bind traceback after the "serving ..." line. `host` is as serve() takes it: None is this machine's loopback."""
    _unanswered(port, _resolve(host, port)[1])


def _listen(host: Optional[str], port: int) -> list:
    """The bound sockets serve() listens on: for `host` None, 0.0.0.0 and, where this machine has IPv6, :: (IPv6 only,
    beside the first, on the same port); else the one address `host` resolves to. OSError when the port is taken - a
    concrete host is probed too, not only a wildcard, so a second server on 127.0.0.1 over one already on 0.0.0.0 is
    refused rather than left to split this machine's robots between the two (macOS)."""
    bind_to, probe = _resolve(host, port)
    _unanswered(port, probe)
    if bind_to is not None:
        family, address = bind_to
        return [_bind(family, address, port)]
    sockets = [_bind(socket.AF_INET, "0.0.0.0", port)]
    if socket.has_ipv6:
        try:
            sockets.append(_bind(socket.AF_INET6, "::", sockets[0].getsockname()[1], v6only=True))
        except OSError as e:
            if e.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.EPROTONOSUPPORT):
                sockets[0].close()
                raise
            log.debug("no IPv6 address to listen on: %s", e)
    return sockets


# What to do where a port is taken. Another port moves the server alone: a robot's program names the address it connects
# to, as the quickstart's robot.py names 8000.
_ANOTHER_PORT = ("stop it, with Ctrl+C in its terminal, or give sequence serve another --port, and your robot the "
                 "address it then prints")


def _unanswered(port: int, loopbacks: list) -> None:
    """OSError when a server already answers at `port` on this machine's loopback.
    WHY: macOS lets a socket bind every address (0.0.0.0) at a port another program holds on 127.0.0.1, and a robot on
    this machine then reaches the other program; a server that started all the same would never see its requests."""
    if not port:
        return
    for family, address in loopbacks:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex((address, port)) != 0:
                continue                              # refused, or no such address here: nothing answers there
        where = f"[{address}]:{port}" if family == socket.AF_INET6 else f"{address}:{port}"
        raise OSError(errno.EADDRINUSE, f"port {port} is taken: a server already answers at {where} on this machine "
                                        f"(an earlier sequence serve still running?); {_ANOTHER_PORT}")


def _bind(family: int, address: str, port: int, *, v6only: Optional[bool] = None) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # a restarted server takes its port at once
        if v6only is not None:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, int(v6only))
        sock.bind((address, port))
    except OSError as e:
        sock.close()
        if e.errno == errno.EADDRINUSE:
            raise OSError(e.errno, f"port {port} on {address} is taken: another server listens there (an earlier "
                                   f"sequence serve still running?); {_ANOTHER_PORT}") from e
        raise
    return sock


def _url(sock: socket.socket, *, tls: bool = False) -> str:
    """The address `sock` listens at, as a URL: https:// where the server serves HTTPS on it."""
    address, port = sock.getsockname()[:2]
    scheme = "https" if tls else "http"
    return f"{scheme}://[{address}]:{port}" if sock.family == socket.AF_INET6 else f"{scheme}://{address}:{port}"


# An address kept for documentation (TEST-NET-1): a UDP socket connected to it makes the kernel pick the route a packet
# off this machine would take, and so the source address of this machine's default route - nothing is sent.
_ROUTE_PROBE = ("192.0.2.1", 9)
# The wildcard hosts: a server bound to one listens on every address of this machine (None and "" as serve() takes
# them, 0.0.0.0 and :: as written).
_EVERY_ADDRESS = (None, "", "0.0.0.0", "::")


def robot_url(host: Optional[str], port: int, *, tls: bool = False) -> tuple:
    """How a robot connects to a server listening at `host`:`port`, as serve() and `sequence serve` print it: (the URL
    a robot on this machine connects to, to be pasted as it is printed; and, where the server listens on every address
    of this machine - so robots on other machines reach it too - the sentence that says how they do, else None).

    The URL holds an address, never a placeholder: the line is pasted into a robot's script as it is printed, and an
    address left for the reader to fill in gets pasted unfilled, which a robot can only fail to reach. The address a
    robot on this machine uses is known for certain - the one the server listens on, or this machine's loopback where
    it listens on every address - while which of this machine's addresses another machine reaches depends on the
    network between them, so that one is said rather than guessed: the address this machine's traffic leaves from, and
    how to list the others."""
    scheme = "https" if tls else "http"
    everywhere = host in _EVERY_ADDRESS
    if everywhere:
        # every address: this machine's loopback reaches it from here (IPv6's where it listens on IPv6's wildcard)
        here = "[::1]" if host == "::" else "127.0.0.1"
    else:
        # the one address it listens on, as it was given: a name stays a name, an IPv6 address goes in brackets
        here = f"[{host}]" if ":" in host else host
    url = f"{scheme}://{here}:{port}"
    if not everywhere:
        return url, None
    outward = _outward_address()
    # the one address this machine's traffic leaves from, said as exactly that - another network may reach another
    found = f"{outward} is the one this machine's traffic leaves from; " if outward else ""
    return url, (f"a robot on another machine connects with this machine's address on your network in place of {here}: "
                 f"{found}ifconfig on a Mac, ip addr on Linux and ipconfig on Windows list them all")


def _outward_address() -> Optional[str]:
    """The address this machine's default route leaves from - the source address its kernel picks for an address off
    this machine - or None where it has no such route, or that address is its loopback. Nothing is sent: connecting a
    UDP socket only picks the route."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(_ROUTE_PROBE)
            address = probe.getsockname()[0]
    except OSError:
        return None                                   # no route off this machine: nothing to say of one
    return None if _loopback_address(address) or address == "0.0.0.0" else address


def _loopback(sock: socket.socket) -> bool:
    return _loopback_address(sock.getsockname()[0])


def _loopback_address(address: str) -> bool:
    """Whether `address` is this machine's loopback: 127.0.0.0/8, or ::1."""
    return address == "::1" or address.startswith("127.")


def _here_only(host: Optional[str], port: int) -> bool:
    """Whether serve() will listen on this machine's loopback alone, by the one address `host` binds (_resolve) - known
    before it binds, as the token it makes is. None, every address of this machine, is not."""
    bind_to = _resolve(host, port)[0]
    return bind_to is not None and _loopback_address(bind_to[1])


def _log_with(level: Optional[str]) -> None:
    """This module's lines through uvicorn's own handler, at its level, where nothing else is set up to show them. A
    root logger that would drop them counts as nothing: one a library set up at WARNING on import, as absl does for a
    JAX policy, would hide the warm-up and "ready" lines."""
    if level is None or log.handlers or logging.getLogger("sequence_ai").handlers:
        return
    wanted = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    root = logging.getLogger()
    if root.handlers and root.isEnabledFor(wanted):
        return
    for handler in logging.getLogger("uvicorn").handlers:
        log.addHandler(handler)
    log.setLevel(wanted)
    log.propagate = False
