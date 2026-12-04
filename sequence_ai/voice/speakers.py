"""Who is speaking to the robot, among the voices one thing said holds: the person near the microphone, and whoever
else was heard behind them.

In one sentence: one thing said - its audio, and transcribe(diarize=True)'s answer for it, each word with its
speaker (Speakers.heard) → the words are gathered into turns, a speaker at a time → how loud each speaker is, from
the audio under their turns → the loudest is the primary speaker, the one the robot is being spoken to by, unless
they are under half the level the primary speaker has been heard at before; every other voice is background → the
text that counts as said: all of it, as the model wrote it, by default; with `suppress_background_speaker` the
background's words left out, "" where none is left; with a format, each turn as its format writes it.
WHY: a robot in a room hears more than the person speaking to it - someone across the room, a television. A session
that answers every voice answers those too.
WHY nothing is left out unless asked: a voice taken for background by mistake is an instruction the robot did not
hear. LiveKit's default is the same: find the primary speaker, suppress no one.

Adapted from livekit/agents livekit-agents/livekit/agents/stt/multi_speaker_adapter.py (Apache-2.0) - LiveKit Agents
1.6.0, Copyright 2023 LiveKit, Inc.: MultiSpeakerAdapter's arguments and their defaults (lines 20-57);
PrimarySpeakerDetectionOptions' numbers (lines 143-162); how loud a stretch of speech is - _compute_rms (lines
259-265) and _get_rms_for_timerange (lines 267-283): the median of the levels of its 100 ms frames, three at least;
a speaker's level smoothed by half with each stretch of theirs (lines 296-300); the two formats, and the background
left out when it is suppressed (on_stt_event, lines 244-257).
What is not LiveKit's, and why. LiveKit's adapter sits on one stream of speech-to-text: a speaker's id is the same
from the session's first word to its last, so it can remember who the primary speaker is and let another id take
their place only by being 1.3 times louder (less as the primary stays silent: lines 311-347). Here each thing said
is one call of transcribe(), and a speaker's number is that call's alone - `speaker_0` of the next thing said is
whoever spoke first in it. So:
  - within one thing said, where the numbers do tell voices apart, the primary speaker is the loudest - with no
    primary speaker of this call's before them, there is no one to be 1.3 times louder than;
  - from one thing said to the next, the primary speaker is known by their level alone: a voice at half that level
    or over is taken for them again, and their level moves half the way to it (LiveKit's smoothing of one speaker);
    a voice under half is background. Half is LiveKit's `threshold_min_multiplier`, the least it ever asks of a
    voice that would be primary. Its `threshold_multiplier`, `decay_to_equal_time` and `rms_buffer_duration` have
    nothing to act on here and are not options;
  - a turn too short to judge (under three frames, 0.3 s) is not judged, and what is not judged is never left out:
    LiveKit suppresses such a turn of an id that is not the primary's; here there is no id to go by, and the word
    lost could be "stop";
  - there are no interim results, and so no empty one sent to clear them; and suppression asked for with detection
    turned off is refused, where LiveKit warns and suppresses nothing.




"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PrimarySpeakerDetectionOptions:
    """How the primary speaker is told. `frame_size_ms`: the frames a stretch's level is read from; `min_rms_samples`:
    the fewest of them a stretch can be judged by; `rms_smoothing_factor`: how much of a speaker's level each new
    stretch leaves standing (rms = rms * factor + new_rms * (1 - factor)); `threshold_min_multiplier`: the part of
    the primary speaker's level a voice must reach to be taken for them.
    
"""

    frame_size_ms: int = 100
    min_rms_samples: int = 3
    rms_smoothing_factor: float = 0.5
    threshold_min_multiplier: float = 0.5


@dataclass
class Said:
    """One speaker's turn in a thing said: `speaker`, as the model named them ("speaker_0"); the `text` of the words
    they spoke until another did; its `start` and `end` in the audio, in seconds; `level`, how loud it was (None
    where it could not be judged); `primary`: True the primary speaker's, False background, None not judged."""

    speaker: str
    text: str
    start: float | None
    end: float | None
    level: float | None = None
    primary: bool | None = None


class Speakers:
    """One for a conversation: it remembers how loud the primary speaker has been heard. The arguments and their
    defaults are LiveKit's: `detect_primary_speaker` (True), `suppress_background_speaker` (False),
    `primary_detection_options` (PrimarySpeakerDetectionOptions()), and `primary_format` and `background_format`
    ("{text}"), which may hold {text} and {speaker_id}.
    

"""

    def __init__(self, *, detect_primary_speaker: bool = True, suppress_background_speaker: bool = False,
                 primary_detection_options: PrimarySpeakerDetectionOptions | None = None,
                 primary_format: str = "{text}", background_format: str = "{text}") -> None:
        if suppress_background_speaker and not detect_primary_speaker:
            raise ValueError("suppress_background_speaker needs detect_primary_speaker: with no primary speaker "
                             "found there is no background to leave out")
        self.detect_primary_speaker = detect_primary_speaker
        self.suppress_background_speaker = suppress_background_speaker
        self.options = primary_detection_options or PrimarySpeakerDetectionOptions()
        self.primary_format = primary_format
        self.background_format = background_format
        self.level: float | None = None

    def reset(self) -> None:
        """Forget how loud the primary speaker was: between conversations."""
        self.level = None

    def judge(self, pcm: bytes | np.ndarray, sample_rate: int, result: Any) -> list[Said]:
        """Each speaker's turn in one thing said, in order, with how loud it was and whose it was. `pcm` is the audio
        that was transcribed - 16-bit mono PCM, bytes or an int16 array - at `sample_rate`; `result` is what
        transcribe(..., diarize=True) returned for it: its `words` are read, each word's `word`, `start`, `end` and
        `speaker` (a number) or `speaker_label`. [] where the answer names no speaker."""
        turns = _turns(getattr(result, "words", None))
        if not turns or not self.detect_primary_speaker:
            return turns
        opt = self.options
        frames, frame_s = _frames(pcm, sample_rate, opt.frame_size_ms)
        levels: dict[str, float] = {}
        for turn in turns:
            turn.level = _level(frames, frame_s, turn.start, turn.end, opt.min_rms_samples)
            if turn.level is None:
                continue


            before = levels.get(turn.speaker)
            levels[turn.speaker] = turn.level if before is None else (
                before * opt.rms_smoothing_factor + turn.level * (1 - opt.rms_smoothing_factor))
        if not levels:
            return turns
        loudest = max(levels, key=lambda who: levels[who])
        primary: str | None = None
        if self.level is None:
            primary, self.level = loudest, levels[loudest]
        elif levels[loudest] >= self.level * opt.threshold_min_multiplier:
            primary = loudest
            self.level = (self.level * opt.rms_smoothing_factor
                          + levels[loudest] * (1 - opt.rms_smoothing_factor))
        for turn in turns:
            if turn.speaker in levels:
                turn.primary = turn.speaker == primary
        return turns

    def heard(self, pcm: bytes | np.ndarray, sample_rate: int, result: Any) -> str:
        """The text that counts as said in one thing said (see judge() for the arguments). The model's own text where
        nothing is left out and no format changes it; else the turns that are kept, each as its format writes it,
        a space between them."""
        text = getattr(result, "text", "") or ""
        turns = self.judge(pcm, sample_rate, result)
        if all(turn.primary is None for turn in turns):
            return text
        kept = [turn for turn in turns if not (self.suppress_background_speaker and turn.primary is False)]
        if len(kept) == len(turns) and self.primary_format == self.background_format == "{text}":
            return text
        written = []
        for turn in kept:


            form = "{text}" if turn.primary is None else self.primary_format if turn.primary else self.background_format
            written.append(form.format(text=turn.text, speaker_id=turn.speaker))
        return " ".join(part for part in written if part)


def _turns(words: Any) -> list[Said]:
    """A verbose answer's words as turns: a speaker's words until another speaks, with the turn's start and end. A
    word's speaker is its `speaker_label` where the model gives one ("speaker_0"), else that label made of its
    `speaker` number; words that name neither are not in any turn."""
    out: list[Said] = []
    for word in words or ():
        if not isinstance(word, dict):
            continue
        label, number = word.get("speaker_label"), word.get("speaker")
        if isinstance(label, str) and label:
            who = label
        elif number is None or isinstance(number, bool):
            continue
        else:
            who = f"speaker_{number}"
        said = str(word.get("word") or "").strip()
        if out and out[-1].speaker == who:
            out[-1].text = f"{out[-1].text} {said}".strip()
            out[-1].end = word.get("end", out[-1].end)
        else:
            out.append(Said(who, said, word.get("start"), word.get("end")))
    return out


def _frames(pcm: bytes | np.ndarray, sample_rate: int, frame_ms: int) -> tuple[np.ndarray, float]:
    """The level (root mean square) of each whole frame of the audio, and a frame's seconds.
    
"""
    samples = pcm.reshape(-1) if isinstance(pcm, np.ndarray) else np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], "<i2")
    size = int(sample_rate * frame_ms / 1000)
    whole = samples[: len(samples) - len(samples) % size].astype(np.float32).reshape(-1, size)
    return np.sqrt(np.mean(whole ** 2, axis=1)), size / sample_rate


def _level(frames: np.ndarray, frame_s: float, start: Any, end: Any, fewest: int) -> float | None:
    """How loud the audio between two of its seconds is: the median of the frames it touches; None where the times
    are not numbers, lie outside the audio, or touch fewer than `fewest` frames.
    

"""
    if not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (start, end)) or not len(frames):
        return None
    first, last = math.ceil(start / frame_s) - 1, math.ceil(end / frame_s)
    if last < 0 or first >= len(frames):
        return None
    first = max(first, 0)
    if last - first < fewest:
        return None
    return float(np.median(frames[first:last]))
