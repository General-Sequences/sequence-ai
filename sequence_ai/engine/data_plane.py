# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The robot's data plane on serve(): its observations as it makes them (POST /observe), its acts after them (POST /act
{"call": "act", "episode_id", "seq"}) and its episodes' ends (POST /act/episode_end), on its stream (GET /stream,
engine.stream_intake) - the same messages, answers and refusals as a worker of the hosted platform's, from the same
modules: engine.stream keeps each episode's observations in order, engine.obs_format turns each sequence_ai.Video, Depth
and Tactile back. A robot's client is the same either way; only the address it connects to differs.

    plane = DataPlane()
    status, body, kind = await plane.observe(raw, content_type)          # a post: {"through": n}, or a refusal
    observation = await plane.act(call)                                   # the newest, once the ones before are in

In one sentence: a post's frames - msgpack or JSON, sequence_ai.base.contract.observe.ObserveRequest - have what the
robot compressed turned back and are kept by episode, in order (StreamStore.put), answered {"through": how far the
episode is whole} → each whole frame goes on, in order, to the copy here (StreamStore.forward → _Copy.observe), which
turns its marked items back on a thread of its own and keeps it as the episode's newest → an act, which names its
episode and how many observations came before it, waits until each of them reached the copy, STREAM_WAIT_S at most
(StreamStore.before) → the policy is called on the newest → one that never comes refuses the act 409 conflict,
details.reason frames_missing and details.from the first missing, which the robot sends again from there; one that did
not read is named by every act of the episode until it ends, as none after it is taken. One there was no room for (413)
is asked after before it goes again (GET /observe/room, DataPlane.room): what its post would meet, for a few bytes.

Every refusal is the platform's ErrorBody (sequence_ai.base.contract.errors): {detail, code, retryable, retry_after_s,
request_id, hint, details}, with its code's status, as a robot's client reads any worker's. What an act that raised is
refused with, in one place (Refused.of): an observation that is not what the policy reads is its robot's to put right,
400 with its reason; anything else the policy raised is 500 with its type, its message and its traceback - the
policy's own frames, none of this package's that called it - which a robot's client puts on `.remote_traceback`.

Needs Python 3.10 or later, where the contract it reads, sequence_ai.base, comes with sequence-ai; a marked item needs
its codecs too (sequence-ai installs them on Python 3.10 or later).
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import sysconfig
import traceback
import urllib.parse
from typing import Any, Callable, Optional

from sequence_ai.base.codec import compressed as _compressed
from sequence_ai.base.constants.limits import MAX_POST_BYTES
from sequence_ai.base.contract.errors import ERRORS, ErrorBody, ErrorCode
from sequence_ai.base.contract.observe import FRAMES_MISSING, FRAMES_OVER_LIMIT, POST_TOO_LARGE, ObserveRequest

from ..network import msgpack_io
from . import obs_format, record
from .adapter import _unread
from .convert import ConversionError, InputsRejected, picture_refused, refusal
from .failed import LET_GO, SAID, FailedEpisodes
from .stream import OBSERVATION_LEFT_OUT, EpisodeFailed, StreamError, StreamStore

__all__ = ["DataPlane", "Refused", "say_failed"]

log = logging.getLogger("sequence_ai.serve")

# The most of an exception's message, and of a refusal's words, an answer carries: the rest is in the server's log.
_MESSAGE_MOST, _DETAIL_MOST = 4000, 1000
# The most of a policy's traceback an answer carries, its last characters - where it raised - kept: the whole is in
# the server's log. A recursion's is cut short by Python itself ("[Previous line repeated N more times]").
_TRACEBACK_MOST = 16000
# The frames that are none of the policy's: sequence-ai's own (sequence_ai, and seq beside it in one distribution),
# which serve and call the policy, and the standard library's between them (a thread pool's, asyncio's) - less the
# site-packages an interpreter keeps inside its standard library's folder (uv's and a system Python's), where a
# policy's own package may be installed. A policy's traceback starts at the first frame past them (_policy_traceback).
# Each path matched both as named and resolved: Homebrew names its stdlib by an opt/ link and runs it from Cellar/;
# conda and stow keep a real stdlib folder of a link to each file, whose frames match only as named.
_SPELLINGS = (os.path.abspath, os.path.realpath)
_ROOTS = {os.path.dirname(os.path.dirname(os.path.dirname(spelled(__file__)))) for spelled in _SPELLINGS}
_OURS = tuple(os.path.join(root, package) + os.sep for root in _ROOTS for package in ("sequence_ai", "seq"))
_STDLIB = tuple({spelled(sysconfig.get_paths()[key]) + os.sep
                 for key in ("stdlib", "platstdlib") for spelled in _SPELLINGS})
_INSTALLED = tuple(f"{os.sep}{folder}{os.sep}" for folder in ("site-packages", "dist-packages"))
# What a question of room names (DataPlane.room): an episode by its id, as long as a post's may be, and numbers.
_EPISODE_ID_MOST, _NUMBER = 256, re.compile(r"[0-9]{1,18}")
# Why an episode of a policy that keeps its episodes is lost on a server whose copy of it has none of the episode, and
# its first observation here is not its first (StreamStore.holds): it began elsewhere - this server before it started
# again, or another - and an act answered here would be from a state that began part way, its robot told nothing.
# {sequence-ai 0.67.0, a server on this machine started again before act 3: "{'seen': [3]}" where [0, 1, 2, 3] was
# kept, "'act number': 1" for its 4th, no warning}
_BEGUN_ELSEWHERE = ("this server has none of what its policy kept of the episode before its first observation here: "
                    "the server was started again since, or the episode began on another")
_NOT_SAVED = "not_saved"
# This package's modules whose own exceptions a policy's call may raise, which no robot's code can catch by name: said
# by their message alone.
_OWN = frozenset(f"{__package__}.{name}" for name in ("adapter", "convert", "plan_clock", "stack"))


def _mark(robot: str) -> str:
    """What a robot's episodes are told apart by: 128 bits of a hash of its session."""
    return "." + hashlib.sha256(json.dumps([robot]).encode()).hexdigest()[:32]


def kept_id(episode_id: str, robot: str) -> str:
    """What an episode is kept under here, its policy's episode.id too: its robot's id for it and the robot's mark -
    the id alone for a robot that names no session (`robot`, its X-Seq-Session, which a client makes anew for each
    connection).
    WHY: a robot may name its episodes itself, and an observation whose number is already here is one sent again. Under
    the name alone, two robots of one name acted on the first one's observations, and a program started again acted on
    its last run's. No boundary for security: a robot says its session itself."""
    return episode_id + _mark(robot) if robot else episode_id


class Refused(Exception):
    """A post, an act or an episode's end the data plane refuses: the ErrorBody it is answered with, and its status."""

    def __init__(self, code: "ErrorCode | str", detail: str, *, details: Optional[dict] = None,
                 retry_after_s: Optional[float] = None) -> None:
        super().__init__(detail)
        self.code = code if isinstance(code, ErrorCode) else ErrorCode[code]
        self.details, self.retry_after_s = details or {}, retry_after_s

    @classmethod
    def of(cls, e: BaseException) -> "Refused":
        """The refusal of an act that raised `e`, as the hosted platform's worker answers it: 400 invalid_request and
        its reason where the observations are not what the policy reads (convert.InputsRejected), a picture the policy
        refused among them (convert.picture_refused), the robot's to put right; 500 policy_error for anything else,
        which the policy raised, naming its type - by its name alone for a built-in, with its module for any other, and
        none for one of this package's own - its message and its traceback from the policy's first frame on
        (_policy_traceback), as the docs say a local server's error carries it. An episode whose observation failed
        (EpisodeFailed) is refused as it says: as either of those, or, of an observation that never reached the policy,
        409 episode_lost, which a robot's client starts another episode on."""
        if isinstance(e, EpisodeFailed):
            if e.kind == "lost":
                return cls(ErrorCode.CONFLICT, str(e)[:_DETAIL_MOST],
                           details={"reason": "episode_lost", "episode_id": e.episode_id, "cause": e.cause})
            e = ConversionError(str(e), e.reason) if e.kind == "inputs" else RuntimeError(str(e))
        e = picture_refused(e) or e
        if isinstance(e, InputsRejected):
            return cls(ErrorCode.INVALID_REQUEST, str(e)[:_DETAIL_MOST], details={"reason": e.reason})
        kind, message = type(e), str(e)
        if kind.__module__ in _OWN:
            name, said = None, message or kind.__name__
        else:
            name = kind.__name__ if kind.__module__ in ("builtins", "__main__") \
                else f"{kind.__module__}.{kind.__qualname__}"
            said = f"{kind.__name__}: {message}" if message else kind.__name__
        exception = {"type": name, "message": message[:_MESSAGE_MOST]}
        # the policy's traceback beside them, where it raised in a frame of the policy's: a robot's client puts it on
        # the error it raises, `.remote_traceback` (sequence_ai.errors) - one of this package's own is said by its
        # message
        tb = _policy_traceback(e) if name is not None else None
        if tb:
            exception["traceback"] = tb
        return cls(ErrorCode.POLICY_ERROR, f"the policy raised {said}"[:_DETAIL_MOST], details={"exception": exception})

    @property
    def status(self) -> int:
        return ERRORS[self.code].status

    def body(self, robot: str = "") -> bytes:
        """The ErrorBody, as JSON, as `robot` reads it: its episodes under the ids it gave them (kept_id)."""
        said = ErrorBody(detail=str(self), code=self.code, retry_after_s=self.retry_after_s, details=self.details)
        body = json.dumps(said.model_dump(mode="json"))
        return (body.replace(_mark(robot), "") if robot else body).encode()


def _policy_traceback(e: BaseException) -> Optional[str]:
    """`e`'s traceback as the policy's own: from its first frame past sequence-ai's and the standard library's that
    called it (_none_of_the_policys) on - every frame after that one kept, a library's or this package's that the policy
    called among them - its last _TRACEBACK_MOST characters; None where no frame of it is the policy's.
    WHY sent: the docs say a policy's exception from a server of the user's own carries its traceback, and serve() sent
    its type and message alone - a robot's program read `.remote_traceback` as None. The platform's workers send theirs
    alike, the frames of the deployed files alone. The test that holds it: tests/test_policy_error_said.py."""
    tb = e.__traceback__
    while tb is not None and _none_of_the_policys(tb.tb_frame.f_code.co_filename):
        tb = tb.tb_next
    if tb is None:
        return None
    text = "".join(traceback.format_exception(type(e), e, tb))
    if len(text) > _TRACEBACK_MOST:
        # its end kept, from a line's start: where it raised, and what it raised
        text = "Traceback (most recent call last):\n  ...\n" + text[-_TRACEBACK_MOST:].split("\n", 1)[-1]
    return text


def _none_of_the_policys(filename: str) -> bool:
    """Whether a frame's file is none of the policy's: sequence-ai's own, the standard library's but what is installed
    in its folder, or no file (<string>, <frozen importlib._bootstrap>)."""
    if not filename or filename.startswith("<"):
        return True
    return any(path.startswith(_OURS) or (path.startswith(_STDLIB) and not any(folder in path for folder in _INSTALLED))
               for path in {spelled(filename) for spelled in _SPELLINGS})

def say_failed(episode_id: str, error: BaseException) -> None:
    """An episode's observation that failed, said once in the server's log as it fails, `error` being what each act of
    the episode is refused with: a line where it is its robot's to put right, else with what raised it."""
    if isinstance(error, InputsRejected):
        log.warning("episode %s: %s; no act of it is answered until it ends", episode_id, error)
    else:
        log.error("episode %s: %s; no act of it is answered until it ends", episode_id, error, exc_info=error)


class _Copy:
    """The copy of the policy on serve(): each episode's frames, as they come in order, turned back (obs_format) on a
    thread of its own - one a frame, every episode's in turn - and the newest kept for its act. `on_frame(episode, seq,
    frame)`: told of each frame as the robot sent it - its marked items still encoded - in order (a recorder).
    A frame that does not read, or holds a key of the platform's, is raised by every act of its episode until it ends,
    as a @seq.policy class's adapter raises it: ConversionError where it is the robot's, RuntimeError where reading it
    broke.
    WHY raised and not passed over: no frame after it is taken, so an act answered from the newest one kept would be
    answered from the one before it, and so would every act after - the robot moved on what it no longer sees."""

    takes_latest = True          # its act reads its episode's newest frame alone (serve.App's X-Seq-Act-Formats)

    def __init__(self, on_frame: Optional[Callable[[str, int, Any], None]] = None) -> None:
        self.on_frame = on_frame
        self._observed = obs_format.Observed()
        self._failed = FailedEpisodes(obs_format.EPISODES_KEPT)       # episode -> (its frame that failed, why)
        self._thread = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sequence_ai-decode")

    async def observe(self, episode_id: str, frames: list, handed: Callable[[], None]) -> list:
        """StreamStore.forward's: each of `frames` - (seq, inputs), in order - turned back and kept, its answer
        {"ok": True}, with "gap" where its video follows one in its stream (obs_format DROPPED); one that does not read
        ends the episode's frames here (convert.refusal), and is raised by its acts (latest)."""
        if episode_id in self._failed:
            return [refusal(self._failure(episode_id))]
        answers = []
        loop = asyncio.get_running_loop()
        for seq, inputs in frames:
            if self.on_frame is not None:
                self.on_frame(episode_id, seq, inputs)
            try:
                reserved = record.reserved_refused(inputs)
                if reserved:
                    raise ConversionError(reserved, "reserved_key")
                read = await loop.run_in_executor(self._thread, self._observed.take, episode_id, seq, inputs)
            except Exception as e:  # noqa: BLE001 - a frame that does not read: every act of the episode says which
                for gone in self._failed.add(episode_id, (seq, e)):
                    self._observed.end(gone)     # what it last saw goes with why it failed
                error = self._failure(episode_id)
                say_failed(episode_id, error)
                answers.append(refusal(error))
                break
            answers.append({"ok": True, "dropped": True, "gap": True} if read is obs_format.DROPPED else {"ok": True})
        return answers

    def _failure(self, episode_id: str) -> BaseException:
        """What each act of a failed episode is raised: a new exception, as one raised again keeps every traceback."""
        why = self._failed.get(episode_id)
        if why is LET_GO:
            return ConversionError(SAID)
        seq, e = why
        error = ConversionError(_unread(seq, e), getattr(e, "reason", None)) if isinstance(e, ValueError) \
            else RuntimeError(_unread(seq, e))
        error.__cause__ = e
        return error

    def latest(self, episode_id: str) -> Any:
        if episode_id in self._failed:
            raise self._failure(episode_id)
        return self._observed.latest(episode_id)

    def end(self, episode_id: str) -> None:
        self._failed.end(episode_id)
        self._observed.end(episode_id)

    def close(self) -> None:
        self._thread.shutdown(wait=False, cancel_futures=True)


class DataPlane:
    """
    serve()'s side of a robot's data plane (the module's docstring).

    store     the episodes' observations in order (StreamStore unless given)
    copy      the copy of the policy the frames go to, in order: observe(episode_id, frames, handed) -> answers, as
              StreamStore.forward hands them; latest(episode_id); end(episode_id) - one that keeps each episode's newest
              observation unless given (a policy with an observe function of its own brings its own)
    on_frame  told (episode, seq, frame) of each frame as the robot sent it, in order: the recorder's
    most      what a post's compressed items may turn back into in all (compressed.expand_post): serve()'s limit, what
              it takes as a body, so compressed a post holds no more than sent as it is

    Each robot's episodes are its own, whatever it names them: `robot`, the session its request names, "" for none, and
    what its episode is kept under (kept_id) - `whose` says the robot and its id for each of those kept.
    """

    _WHOSE_MOST = 4096           # episodes `whose` knows

    def __init__(self, *, store: Optional[StreamStore] = None, copy: Any = None,
                 on_frame: Optional[Callable[[str, int, Any], None]] = None, most: int = MAX_POST_BYTES) -> None:
        self._known: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
        self._most = most
        self.copy = copy if copy is not None else _Copy(on_frame=on_frame)
        # told of each post's observations as it comes: whose they are - its robot, or its episode where it names none -
        # and how many
        self.on_came: Optional[Callable[[str, int], None]] = None
        self.store = store if store is not None else StreamStore(
            every=lambda: not getattr(self.copy, "takes_latest", True))

    def whose(self, kept: str) -> tuple:
        """(the robot, its id) of the episode kept under `kept`."""
        return self._known.get(kept, ("", kept))

    def _kept(self, episode_id: str, robot: str) -> str:
        """kept_id, which `whose` knows from now on."""
        kept = kept_id(episode_id, robot)
        self._known[kept] = (robot, episode_id)
        self._known.move_to_end(kept)
        if len(self._known) > self._WHOSE_MOST:
            self._known.popitem(last=False)
        return kept

    async def observe(self, raw: bytes, content_type: str, *, robot: str = "", asks: bool = False) -> int:
        """POST /observe: a post of one episode's observations kept and forwarded; how far its episode is whole.
        Refused 400 (invalid_request) for a body that does not read, whose episode, where the body says which,
        answers no act until it ends; 413 (payload_too_large) post_too_large for one holding more compressed than a
        post may (compressed.past_post_limits), its episode whole, and frames_over_limit for an episode or a server
        past what it keeps. One that `asks` (serve.ASKS_LOST) is refused as its episode's act would be where the episode
        is lost here: 409 episode_lost."""
        body = post = None
        try:
            body = msgpack_io.unpack(raw) if content_type == msgpack_io.MEDIA_TYPE else json.loads(raw)
            post = ObserveRequest.model_validate(body)
            frames, contents, grew = _compressed.expand_post(post, most=self._most)
        except Exception as e:  # noqa: BLE001 - MsgpackError, JSON's, pydantic's, CompressedError: it does not read
            if isinstance(e, _compressed.CompressedError) and post is not None and \
                    _compressed.past_post_limits(post, most=self._most):
                # nothing of it kept: an SDK sends its observations again in posts of half as many
                raise Refused(ErrorCode.PAYLOAD_TOO_LARGE, str(e)[:500], details={"reason": POST_TOO_LARGE}) from None
            why = f"the observations do not read: {e}"[:500]
            episode = body.get("episode_id") if isinstance(body, dict) else None
            if episode and isinstance(episode, str):
                self.store.fail(kept_id(episode, robot), {"error": why, "reason": "observation"})
            raise Refused(ErrorCode.INVALID_REQUEST, why, details={"reason": "observe"}) from None
        if post.params:
            raise Refused(ErrorCode.INVALID_REQUEST, "a robot's observations carry no inference parameters",
                          details={"reason": "params"})
        episode = self._kept(post.episode_id, robot)
        if getattr(self.copy, "keeps_state", False) and not self.copy.has(episode):
            # its policy holds nothing of it here: one whose first observation here is past its first is lost
            self.store.holds(episode, -1, said=_BEGUN_ELSEWHERE, cause=_NOT_SAVED)
        try:
            through = self.store.put(episode, frames, post.skipped, len(raw) + grew, blocks=contents, sent=len(raw))
        except StreamError as e:
            raise Refused(ErrorCode.PAYLOAD_TOO_LARGE, str(e), details={"reason": FRAMES_OVER_LIMIT}) from None
        if frames and self.on_came is not None:
            self.on_came(robot or episode, len(frames))
        if asks:
            try:
                self.store.check(episode)
            except EpisodeFailed as e:
                if e.kind == "lost":
                    raise Refused.of(e) from None
        if post.frames or post.skipped:
            asyncio.ensure_future(self.store.forward(episode, self.copy.observe))
        return through

    def room(self, query: bytes, *, robot: str = "") -> bool:
        """GET /observe/room?episode_id=&seq=&bytes=: whether there is room now for the observation `seq` of the
        robot's episode, of `bytes` with the blocks it brings - what its post would meet (StreamStore.room). Another
        robot's episode reads as one not here. Refused 400 (invalid_request, room) for a question that does not say
        each of them once, or reads as none."""
        asked = urllib.parse.parse_qs(query.decode("latin-1"), keep_blank_values=True)
        episode, *numbers = (asked.get(name, []) for name in ("episode_id", "seq", "bytes"))
        if len(episode) != 1 or not 0 < len(episode[0]) <= _EPISODE_ID_MOST or not all(
                len(said) == 1 and _NUMBER.fullmatch(said[0]) for said in numbers):
            raise Refused(ErrorCode.INVALID_REQUEST, "what there may be room for is asked by its episode_id, its "
                          "number (seq) and its size in bytes (bytes)", details={"reason": "room"})
        return self.store.room(kept_id(episode[0], robot), *(int(said[0]) for said in numbers))

    async def act(self, episode_id: Any, seq: Any, *, robot: str = "", resends: bool = False) -> Any:
        """An act's observation: once every observation of `episode_id` before `seq` reached the copy, the newest.
        `resends`: its robot sends its newest again by itself where it is told that was left out (StreamStore.before).
        Refused 400 for an act that names no episode or no `seq`, 409 (conflict, frames_missing, from) for observations
        that did not come, 409 (conflict, observation_left_out) where its robot left out the newest and sent none
        since, 400 (no_observation) for an episode none came for yet, 429 while the copy has not taken observations
        that are here, or this server has no room for the newest; an episode an observation of which failed
        (EpisodeFailed), and what the copy raises of one that did not read, raised as they are (Refused.of)."""
        if not isinstance(episode_id, str) or not episode_id:
            raise Refused(ErrorCode.INVALID_REQUEST, "an act names its episode_id", details={"reason": "episode_id"})
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise Refused(ErrorCode.INVALID_REQUEST, "`seq` is how many observations the act's episode sent before it, "
                          "from 0", details={"reason": "seq"})
        said, episode_id = episode_id, self._kept(episode_id, robot)
        if self.store.stalled(episode_id):
            asyncio.ensure_future(self.store.forward(episode_id, self.copy.observe))
        try:
            await self.store.before(episode_id, seq, resends=resends)
        except StreamError as e:
            if e.busy:
                raise Refused(ErrorCode.BUSY, str(e), retry_after_s=1.0, details={"reason": "copy_busy"}) from None
            if e.left_out:
                raise Refused(ErrorCode.CONFLICT, str(e), details={"reason": OBSERVATION_LEFT_OUT,
                                                                   "observation": e.first}) from None
            why = str(e)
            if robot and said in self.store:
                why += (". Observations of this id came from a client that names no session (X-Seq-Session), and this "
                        "act names one: a robot's client sends it with each of its requests, or with none")
            raise Refused(ErrorCode.CONFLICT, why, details={"reason": FRAMES_MISSING, "from": e.first}) from None
        try:
            return self.copy.latest(episode_id)
        except obs_format.NoObservation as e:
            raise Refused(ErrorCode.INVALID_REQUEST, str(e), details={"reason": "no_observation"}) from None

    def check(self, episode_id: Optional[str], *, robot: str = "") -> None:
        """Raise what an observation of the episode failed for while its act ran (StreamStore.check)."""
        self.store.check(kept_id(episode_id, robot) if episode_id is not None else None)

    def end(self, episode_id: Any, *, robot: str = "") -> str:
        """POST /act/episode_end: everything kept of the robot's episode goes; the robot whose it was, "" for one that
        names none. An end that names no robot ends the episode its robot's id names (_unnamed). Refused 400 for no
        episode_id, and for an end that names no robot where robots of more than one name keep one of that id."""
        if not isinstance(episode_id, str) or not episode_id:
            raise Refused(ErrorCode.INVALID_REQUEST, "episode_id is required", details={"reason": "episode_id"})
        kept = kept_id(episode_id, robot) if robot else self._unnamed(episode_id)
        self.store.end(kept)
        self.copy.end(kept)
        return self._known.pop(kept, (robot, episode_id))[0]

    def _unnamed(self, episode_id: str) -> str:
        """What an end that names no robot (X-Seq-Session) ends: the episode of a robot that names none, under the id
        alone; where there is none, the episode of the one robot that keeps one of that id - a client that names its
        robot on its posts and acts and not on the end. Refused 400 where robots of more than one name keep one: which
        of theirs it ends is not said.
        WHY: the end ended the episode under the id alone, which no robot that names itself has (kept_id), and answered
        200 all the same: the robot's next episode of that id acted on the last one's observations, and its timing
        stayed with the scheduler (sequence-ai issue 4 on GitHub). Held by tests/engine/test_robots_apart.py and
        test_serve_slack.py, which fail on the end as it was."""
        if episode_id in self._known:
            return episode_id
        theirs = [kept for kept, (robot, given) in self._known.items() if robot and given == episode_id]
        if len(theirs) > 1:
            raise Refused(ErrorCode.INVALID_REQUEST,
                          f"robots of {len(theirs)} names here have an episode {episode_id!r}, and this end names "
                          "none: send it with the X-Seq-Session its robot's acts sent - a robot's client sends it "
                          "with each of its requests", details={"reason": "session"})
        return theirs[0] if theirs else episode_id

    def close(self) -> None:
        """Stop the copy's decoding thread."""
        closing = getattr(self.copy, "close", None)
        if closing is not None:
            closing()
