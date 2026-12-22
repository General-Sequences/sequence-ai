# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The observation format on the copy of a policy that serves an episode: each observed frame's marked items - the robot's
sequence_ai.Video, Depth and Tactile, and a perception depth item (version 2, float32 metres) under any key - turned
back into the arrays the robot marked before the policy's observe function reads the frame; and each episode's latest
observation, which an act of a policy with no observe function of its own is handed (an act carries no data: every
observation comes by observe). The same code serves a robot on a GPU of your own (serve()) and on the hosted platform.

    observed = Observed()
    value = observed.take(episode_id, seq, frame)      # the frame as the robot built it, or DROPPED
    latest = observed.latest(episode_id)               # what an act is handed

In one sentence: a frame comes in (its episode and its step) → take() turns its marked items back with the episode's
decoders (sequence_ai.base.codec.marked.Streams) - the rest of it untouched, the same objects - and keeps it as the
episode's latest observation → latest() is that observation, for the act function; end() drops both. A frame one of
whose video items follows a gap in its stream and is no keyframe is left out (DROPPED) until that stream's next
keyframe: nothing before it to decode it from - frames the robot left out, a post the server refused. Until then the
episode's latest is from before the gap (behind): its acts wait for that keyframe, never answered from before it
(engine.stream), and an episode whose policy has an observe function, which would never see those frames, is lost.

WHY the latest alone: the server keeps the one observation an act needs and nothing more - what a policy wants of the
ones before it, it keeps itself (episode.state).
WHY a gap is left out, not the episode's end: a robot sends an episode's video several posts at a time, and a later
post's frames can be kept before an earlier one is refused; it then forces a keyframe, so about a round trip's frames
are left out, where ending the episode would stop the robot.

Needs the contract's codecs (sequence_ai.base) where a frame holds a marked item: Python 3.10 or later, where
sequence-ai installs them.
"""
from __future__ import annotations

import collections
import logging
import subprocess
import sys
import threading
from typing import Any, Callable, Optional

from sequence_ai.base.codec import marked
from sequence_ai.base.contract.dataplane import FRAME_KEY

__all__ = ["DROPPED", "EPISODES_KEPT", "NO_FRAME", "NoObservation", "Observed", "holds_mark", "load_video", "no_frame"]

log = logging.getLogger("sequence_ai.serve")

EPISODES_KEPT = 64            # episodes a copy keeps decoders and a latest observation for, the least recently observed
                              # dropped (an episode's end drops them at once)


def load_video() -> None:
    """PyAV, which a robot's first video frame is decoded with, loaded once on a Mac now - the server ready and saying
    so first - in a process of its own, so that this server's own import at that frame finds each of its libraries
    checked. Elsewhere, nothing: the wait it spares is macOS's alone.
    WHY: the first process to load PyAV after it is installed waits while macOS checks each library PyAV brings, one
    after another, and every process after it loads them at once: 9 to 28 s, then 0.07 to 0.4 s, on an Apple silicon
    Mac mini with macOS 26.1, in eight new virtual environments. Loaded while the server waits for robots, that wait is
    spent where no one waits for it: a robot started beside it a little later loads its encoder at once, and the first
    frame of a robot on another machine is not held up here.
    WHY a process of its own: a library is loaded holding the interpreter's lock, and the first of PyAV's loads 17
    more with it, so a thread of this server's that loaded it held every ping and act for seconds at a time. The check
    is made for the machine, whichever process asks.
    A daemon thread waits for it: a server that stops does not. One that cannot run it says nothing here: its first
    video frame says why, as it did."""
    if sys.platform != "darwin" or not sys.executable:
        return

    def load() -> None:
        try:
            subprocess.run([sys.executable, "-c", "import av"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=300, check=False)
        except (OSError, subprocess.SubprocessError):     # no process to start, or one that never ends: nothing more
            pass

    threading.Thread(target=load, daemon=True, name="seq-video-load").start()


def holds_mark(value: Any) -> bool:
    """Whether `value` holds a marked item's map, in dicts and lists at any depth."""
    if isinstance(value, dict):
        return marked.is_marked(value) or any(holds_mark(v) for v in value.values())
    if isinstance(value, list):
        return any(holds_mark(v) for v in value)
    return False


# What take() returns for a frame it left out: its policy is handed nothing of it, and the episode's latest stays.
DROPPED = object()
# A frame of a robot connected through a planner that held nothing but what its planner reads, in place of its inputs:
# its copy makes the episode, which a plan needs to land in, and hands its policy nothing.
NO_FRAME = {"__seq_no_frame__": True}


def no_frame(value: Any) -> bool:
    """Whether a frame is NO_FRAME, as it comes over the copy's channel: by its shape, never `==`, which an array the
    robot observed would answer element by element."""
    return isinstance(value, dict) and len(value) == 1 and value.get("__seq_no_frame__") is True


class NoObservation(LookupError):
    """An act of an episode no observation has come for: there is nothing for its act function yet."""

    def __init__(self, episode_id: Optional[str]) -> None:
        self.episode_id = episode_id
        super().__init__(f"episode {episode_id} has no observation yet: observe(x) before act()")


class Observed:
    """One copy's episodes: their decoders and their latest observation. `say(line)`: where a gap in an episode's video
    is told, where it began and where it was whole again (the server's log unless given). `numbered`: a perception
    policy's copy, each frame it keeps carrying the number observe() gave it under FRAME_KEY ("seq.frame"), which the
    policy's answer names. Written as the frame is kept, so whatever reads the latest reads the number of the frame it
    holds: a frame that comes while an act waits would make "the newest frame before the act" another one."""

    def __init__(self, say: Optional[Callable[[str], None]] = None, *, numbered: bool = False) -> None:
        # episode -> [its Streams, its latest, the frames left out since its video was last whole]
        self._episodes: collections.OrderedDict = collections.OrderedDict()
        self._say = say if say is not None else log.info
        self._numbered = numbered

    def take(self, episode_id: Optional[str], step: Optional[int], frame: Any) -> Any:
        """`frame` with its marked items turned back into their arrays - the same objects where nothing is marked -
        kept as the episode's latest observation; DROPPED, the latest as it was, for one with a video item that follows
        a gap in its stream and is no keyframe (marked.NeedsKeyframe). Raises marked.MarkedError for an item that does
        not read. Each gap is told twice, where it began and where its video was whole again."""
        ep = self._episodes.get(episode_id)
        if ep is None:
            ep = self._episodes[episode_id] = [marked.Streams(), _NONE, 0]
            while len(self._episodes) > EPISODES_KEPT:
                self._episodes.popitem(last=False)
        else:
            self._episodes.move_to_end(episode_id)
        if holds_mark(frame):
            gaps: list = []
            out = _decoded(frame, ep[0], (), gaps)
            if gaps:
                if not ep[2]:
                    named = ", ".join(".".join(str(k) for k in path) or "the frame" for path in gaps)
                    self._say(f"episode {episode_id}: frame {step}'s {named} follows a gap in its stream and is no "
                              "keyframe - frames left out until its next keyframe")
                ep[2] += 1
                return DROPPED
            if ep[2]:
                self._say(f"episode {episode_id}: whole again at frame {step}, {ep[2]} left out")
                ep[2] = 0
        else:
            out = frame
        if self._numbered and step is not None and isinstance(out, dict):
            # a dict of its own: the robot's frame, which a recorder may hold, is left as it came
            out = {**out, FRAME_KEY: int(step)}
        ep[1] = out
        return out

    def behind(self, episode_id: Optional[str]) -> bool:
        """Whether the episode's newest frame was left out (DROPPED), its latest being from before the gap."""
        ep = self._episodes.get(episode_id)
        return ep is not None and ep[2] > 0

    def latest(self, episode_id: Optional[str]) -> Any:
        """The episode's newest observation, as its observe function would be handed it. NoObservation for an episode
        none has come for."""
        ep = self._episodes.get(episode_id)
        if ep is None or ep[1] is _NONE:
            raise NoObservation(episode_id)
        return ep[1]

    def end(self, episode_id: Optional[str]) -> None:
        """The episode ended: its decoders and its latest observation go."""
        self._episodes.pop(episode_id, None)


_NONE = object()             # an episode no observation has come for


def _decoded(value: Any, streams: marked.Streams, path: tuple, gaps: list) -> Any:
    """marked.decode, each marked item on its own: one that follows a gap in its stream and is no keyframe noted in
    `gaps` (its path), and the others decoded all the same - a stream with no gap of its own fed every frame, so it goes
    on without a keyframe. Decoded only up to the first item that needs one, another camera of the same frame would
    have had a gap of its own, and waited for its own keyframe, up to a second of the robot's clock."""
    if isinstance(value, dict):
        if marked.is_marked(value):
            try:
                return streams.decoder(path, value).decode(value)
            except marked.NeedsKeyframe:
                gaps.append(path)
                return None
        if not holds_mark(value):
            return value
        return {k: _decoded(v, streams, path + (k,), gaps) for k, v in value.items()}
    if isinstance(value, list):
        if not holds_mark(value):
            return value
        return [_decoded(v, streams, path + (i,), gaps) for i, v in enumerate(value)]
    return value
