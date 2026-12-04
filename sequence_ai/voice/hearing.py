"""A voice session's ears: the microphone's audio in, and out of it what a session acts on - someone began to speak,
this is the audio of what they said, their turn is over and here is its text, stop the reply, carry on with it, drop it.

In one sentence: 16-bit mono PCM at 16 kHz as it comes (Hearing.hear), with what the loudspeaker was playing beside
it where there is an echo canceller (echo.py) → the reply's own sound taken out of it → a Vad finds the speech in it
(vad.py) → each thing said is handed out as an UTTERANCE with its audio, for the session to have transcribed → the text comes back
(Hearing.transcript) → a Turn says when the person is done (endpointing.py: TURN_ENDED, with all they said) and an
Interruption what becomes of a reply they spoke over (interruption.py: PAUSE, then RESUME or INTERRUPT) → the session
says when its reply starts, plays and ends (reply_started, reply_playing, reply_done).
WHY one class over the three: a session's loop has one place where audio arrives and one where text does; the order
the three are told in matters (the interruption before the turn, as LiveKit's hooks run), and is kept here.
Time is the clock's (time.monotonic): every call also returns what time alone has brought, so a session that only
calls hear() with each frame of the microphone needs no timer of its own; due() says when poll() next has something.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/audio_recognition.py (Apache-2.0) - LiveKit Agents
1.6.0, Copyright 2023 LiveKit, Inc.: the order the three are told in is its _on_vad_event's (lines 1058-1100) and its
final transcript's (lines 907-952), the session's hooks first, then the turn; and what the endpointing is told of the
agent's own speech is what LiveKit's session tells it - the reply's audio starting (agent_activity.py lines 2404-2411,
3759-3760), its stopping (lines 2298-2303), the pause a person's speech brings (lines 1751-1771) and the same on a
final transcript (lines 1921-1930), audio_recognition.py's on_start_of_agent_speech, on_end_of_agent_speech and
on_start_of_speech (lines 299-301, 315-319, 357-365). The three themselves say in their own files where each is from.
One thing is not LiveKit's. While a reply plays inside the echo canceller's warm-up, LiveKit hears silence in the
microphone's place (agent_activity.py's push_audio, lines 1072-1090), so nothing is heard at all. Here the speech is
still found - SPEECH_STARTED comes, a robot's arm can stop on it - but the reply is neither paused nor dropped, and
what was said is handed to no transcriber: where it ends, a TURN_ENDED with no text says that nothing was made out.
WHY: the warm-up is there because an echo canceller that has not settled lets the reply's own sound through. Taken for
speech, that sound costs an arm a short stop; a person's "stop" not heard for the length of the robot's first sentence
costs more. And the reply's own words, transcribed, would come back as something the person said.





"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .echo import EchoCanceller
from .endpointing import Turn, create_endpointing
from .interruption import INTERRUPT, PAUSE, RESUME, Interruption
from .vad import END_OF_SPEECH, START_OF_SPEECH, Model, Vad

SPEECH_STARTED = "speech_started"
UTTERANCE = "utterance"
TURN_ENDED = "turn_ended"

__all__ = ["Heard", "Hearing", "SPEECH_STARTED", "UTTERANCE", "TURN_ENDED", "PAUSE", "RESUME", "INTERRUPT"]


@dataclass
class Heard:
    """One thing a Hearing says. `kind` is SPEECH_STARTED, UTTERANCE, TURN_ENDED, PAUSE, RESUME or INTERRUPT.
    An UTTERANCE's `audio` is 16-bit mono PCM at the Hearing's rate - what was said, with half a second of what came
    before it - and `duration` its seconds; a TURN_ENDED's `text` is the turn's - empty where something was heard
    over a reply's first seconds and is taken for no words (the echo canceller's warm-up): there is nothing to answer."""

    kind: str
    audio: bytes = b""
    duration: float = 0.0
    text: str = ""


class Hearing:
    """`model` is the voice activity model (vad.SileroModel, or a stand-in that answers as vad.Model). The options are
    LiveKit's defaults, each said where it is used: the Vad's (vad.Vad), the wait before a turn ends (`min_delay`,
    `max_delay`, and `endpointing_mode`: "fixed", the same wait every time, or "dynamic", the wait learnt from the
    person's own pauses, `endpointing_alpha` of what was learnt left standing by each new one:
    endpointing.create_endpointing) and what becomes of a reply spoken over (`min_interruption_duration`,
    `false_interruption_timeout`, `resume_false_interruption`, `aec_warmup_duration`: interruption.Interruption).
    `echo` is an echo canceller (echo.WebRtcEchoCanceller, or anything that answers as echo.EchoCanceller); None where
    the microphone does not hear the loudspeaker, or the audio hardware cancels echo itself."""

    def __init__(self, model: Model, *, min_speech_duration: float = 0.05, min_silence_duration: float = 0.55,
                 prefix_padding_duration: float = 0.5, max_buffered_speech: float = 60.0,
                 activation_threshold: float = 0.5, deactivation_threshold: float | None = None,
                 min_delay: float = 0.5, max_delay: float = 3.0, endpointing_mode: str = "fixed",
                 endpointing_alpha: float = 0.9, min_interruption_duration: float = 0.5,
                 false_interruption_timeout: float | None = 2.0, resume_false_interruption: bool = True,
                 aec_warmup_duration: float | None = 3.0, echo: EchoCanceller | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.echo = echo
        self.vad = Vad(model, min_speech_duration=min_speech_duration, min_silence_duration=min_silence_duration,
                       prefix_padding_duration=prefix_padding_duration, max_buffered_speech=max_buffered_speech,
                       activation_threshold=activation_threshold, deactivation_threshold=deactivation_threshold)
        self.turn = Turn(create_endpointing(endpointing_mode, min_delay=min_delay, max_delay=max_delay,
                                            alpha=endpointing_alpha), clock=clock)
        self.interruption = Interruption(min_duration=min_interruption_duration,
                                         false_interruption_timeout=false_interruption_timeout,
                                         resume_false_interruption=resume_false_interruption,
                                         aec_warmup_duration=aec_warmup_duration, clock=clock)
        self.sample_rate = self.vad.sample_rate
        self._clock = clock
        self._agent_speaking = False
        self._echoed = False

    @property
    def speaking(self) -> bool:
        """Whether a person is speaking now."""
        return self.vad.speaking

    @property
    def turn_text(self) -> str:
        """What the person has said in this turn so far - the text of each thing said, as it came back - before the
        turn is over: what a reply made ahead of the turn's end is made from. Empty between turns."""
        return self.turn.text

    def hear(self, pcm: bytes | np.ndarray, far: bytes | np.ndarray | None = None) -> list[Heard]:
        """More of the microphone's audio, any length; what it brings, in order. `far` is what the loudspeaker was
        playing over the same time, the same length - read only where there is an echo canceller, and silence where
        it is left out."""
        near = _samples(pcm)
        if self.echo is not None:
            played = np.zeros(len(near), dtype=np.int16) if far is None else _samples(far)
            if len(played) != len(near):
                raise ValueError("far is what the loudspeaker played over the same time: the same length as the "
                                 "microphone's audio")
            near = self.echo.process(near, played)
        echoing = self.interruption.echoing()
        out: list[Heard] = []
        for event in self.vad.push(near):
            actions = self.interruption.on_vad(event)
            out += [Heard(action) for action in actions]
            self._spoken_over(actions)
            self.turn.on_vad(event, agent_speaking=self._agent_speaking)
            if echoing and (event.type == START_OF_SPEECH or event.speaking):
                self._echoed = True
            if event.type == START_OF_SPEECH:
                out.append(Heard(SPEECH_STARTED))
            elif event.type == END_OF_SPEECH:
                if self._echoed:
                    out.append(Heard(TURN_ENDED))
                else:
                    out.append(Heard(UTTERANCE, audio=event.audio, duration=len(event.audio) / (2 * self.sample_rate)))
                self._echoed = False
        return out + self.poll()

    def transcript(self, text: str) -> list[Heard]:
        """The text of an UTTERANCE has come back - empty where nothing was made out; what it brings."""
        actions = self.interruption.on_transcript(text)
        out = [Heard(action) for action in actions]
        self._spoken_over(actions)
        self.turn.on_transcript(text)
        return out + self.poll()

    def _spoken_over(self, actions: list[str]) -> None:
        """A person's speech, or their words, just paused or dropped a reply whose audio was coming out: the
        endpointing is told that their speech is over the agent's - from now, where it began before the reply played -
        and that the agent's speech has stopped.


"""
        if not self._agent_speaking or not (PAUSE in actions or INTERRUPT in actions):
            return
        now = self._clock()
        if not self.turn.endpointing.overlapping:
            self.turn.endpointing.on_start_of_speech(now, overlapping=True)
        self._agent_stopped(now)

    def _agent_stopped(self, now: float) -> None:
        """The reply's audio is no longer coming out; said to the endpointing once.
"""
        if self._agent_speaking:
            self._agent_speaking = False
            self.turn.endpointing.on_end_of_agent_speech(now)

    def reply_started(self) -> None:
        """The session began making a reply: from here a person speaking can stop it."""
        self.interruption.reply_started()

    def reply_playing(self, playing: bool) -> None:
        """The reply's audio started, or stopped, coming out of the loudspeaker."""
        self.interruption.reply_playing(playing)
        now = self._clock()
        if not playing:
            self._agent_stopped(now)
        elif not self._agent_speaking:


            self._agent_speaking = True
            self.turn.endpointing.on_start_of_agent_speech(now)

    def reply_done(self) -> list[Heard]:
        """The reply is over: all of it played, or dropped."""
        self._agent_stopped(self._clock())
        return [Heard(action) for action in self.interruption.reply_done()]

    def reset(self) -> None:
        """Forget what was heard and what the echo canceller has learnt: between conversations."""
        self.vad.reset()
        self._echoed = False
        if self.echo is not None:
            self.echo.reset()

    def due(self) -> float | None:
        """When poll() next has something if nothing more is heard, on the clock's scale; None while nothing waits."""
        waits = [at for at in (self.turn.due(), self.interruption.due()) if at is not None]
        return min(waits) if waits else None

    def poll(self, now: float | None = None) -> list[Heard]:
        """What time alone has brought: a paused reply playing on, a turn ended."""
        now = self._clock() if now is None else now
        out = [Heard(action) for action in self.interruption.poll(now)]
        text = self.turn.poll(now)
        if text is not None:
            out.append(Heard(TURN_ENDED, text=text))
        return out


def _samples(pcm: bytes | np.ndarray) -> np.ndarray:
    """Audio as int16 samples: bytes of 16-bit PCM, or an int16 array as it is."""
    if isinstance(pcm, np.ndarray):
        if pcm.dtype != np.int16:
            raise ValueError("audio is 16-bit PCM: bytes, or an int16 array")
        return pcm.reshape(-1)
    return np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")
