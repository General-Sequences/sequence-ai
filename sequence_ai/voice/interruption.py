"""When a person speaks over a reply: stop playing it at once, drop it if they really said something, carry on if they
did not.

In one sentence: a Vad's events, the text heard, and whether a reply is in the making or being played, as each comes
(on_vad, on_transcript, reply_started, reply_playing, reply_done) → once the person has spoken for `min_duration` over
a reply, PAUSE: its playing stops where it is → text of what they said comes back: INTERRUPT, the reply is dropped →
none comes within `false_interruption_timeout` of their falling silent - a cough, a door, the reply's own echo - RESUME:
it plays on from where it stopped.
WHY pause before interrupting: whether the sound was speech worth answering is known only when its text is back, a
second or so later. Stopping the audio at once is what makes a robot feel it listens; throwing the reply away on
every noise would make it never finish a sentence.
WHY actions returned, and no player here: the session owns the audio going out; this only says what to do with it.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/agent_activity.py (Apache-2.0), with two more of its
files - LiveKit Agents 1.6.0, Copyright 2023 LiveKit, Inc.:
  livekit-agents/livekit/agents/voice/agent_activity.py - on_vad_inference_done (lines 1843-1858),
    _interrupt_by_audio_activity (lines 1741-1780), on_start_of_speech (lines 1798-1816), on_end_of_speech (lines
    1840-1841), on_final_transcript (lines 1927-1944), _update_paused_speech (lines 3711-3725),
    _start_false_interruption_timer (lines 3736-3776), _cancel_speech_pause (lines 3790-3814), a reply ending while
    paused (lines 1443-1450)
  livekit-agents/livekit/agents/voice/turn.py - the defaults (lines 119-123)
  livekit-agents/livekit/agents/voice/agent_session.py - the echo canceller's warm-up (lines 243, 315-317, 431-432,
    1588-1595, 1631-1641), and agent_activity.py's use of it (lines 1072-1076, 1718-1720)
What is not carried over: interrupting only after a number of words (min_words, 0 by default), the adaptive mode that
asks LiveKit's own model whether an overlap is a real interruption, and realtime models.

"""

from __future__ import annotations

import time
from collections.abc import Callable

from .vad import END_OF_SPEECH, INFERENCE_DONE, START_OF_SPEECH, VadEvent

PAUSE = "pause"
RESUME = "resume"
INTERRUPT = "interrupt"


class Interruption:
    """What to do with a reply while a person may be speaking over it.

    The defaults are LiveKit's: `min_duration` 0.5 s of speech before a reply is touched, `false_interruption_timeout`
    2 s of silence with no text before it plays on, and `resume_false_interruption` on - off, or with no timeout
    (None), a reply is dropped as soon as the person has spoken for min_duration, with no pause to come back from.
    
"""

    def __init__(self, *, min_duration: float = 0.5, false_interruption_timeout: float | None = 2.0,
                 resume_false_interruption: bool = True, aec_warmup_duration: float | None = 3.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.min_duration = min_duration
        self.false_interruption_timeout = false_interruption_timeout
        self.resume_false_interruption = resume_false_interruption
        self._clock = clock







        self._warmup = aec_warmup_duration or 0.0
        self._warm_at: float | None = None
        self._reply = False
        self._playing = False
        self._user_speaking = False
        self._paused: float | None = None
        self._resume_at: float | None = None

    @property
    def paused(self) -> bool:
        return self._paused is not None

    def _can_pause(self) -> bool:
        return self.resume_false_interruption and self.false_interruption_timeout is not None



    def reply_started(self) -> None:
        """A reply is being made: from here a person speaking can stop it."""
        self._reply, self._playing = True, False
        self._paused = self._resume_at = None

    def reply_playing(self, playing: bool) -> None:
        """Its audio started, or stopped, coming out of the loudspeaker."""
        self._playing = playing
        if playing and self._warmup > 0 and self._warm_at is None:
            self._warm_at = self._clock() + self._warmup

    def warming(self, now: float | None = None) -> bool:
        """Whether the echo canceller's warm-up is on: begun, and not yet over.
        
"""
        if self._warm_at is None or self._warmup <= 0:
            return False
        if (self._clock() if now is None else now) >= self._warm_at:
            self._warmup = 0.0
            return False
        return True

    def echoing(self) -> bool:
        """Whether what the microphone hears just now may be the reply itself: a reply is playing inside the warm-up.
        LiveKit hears silence in its place; here it is heard, and not taken for words (hearing.Hearing.hear).
        
"""
        return self._playing and self.warming()

    def reply_done(self) -> list[str]:
        """The reply is over - all of it played, or dropped. One that ended while paused lets the player go, for the
        next reply.
"""
        was_paused = self.paused
        self._reply = self._playing = False
        self._paused = self._resume_at = None
        return [RESUME] if was_paused else []



    def on_vad(self, event: VadEvent) -> list[str]:
        """One event of the Vad; what to do with the reply because of it."""
        if event.type == INFERENCE_DONE:

            return self._heard_speaking() if event.speech_duration >= self.min_duration else []
        if event.type == START_OF_SPEECH:
            self._user_speaking = True
            self._resume_at = None



            if self._reply and not self._playing and self._can_pause() and not self.paused:
                self._paused = 0.0
                return [PAUSE]
            return []
        if event.type == END_OF_SPEECH:
            self._user_speaking = False


            if self._paused is not None:
                self._resume_at = self._clock() + self._paused
        return []

    def _heard_speaking(self) -> list[str]:
        """The person has been speaking long enough to count.

"""
        if not self._reply or self.warming():
            return []
        self._resume_at = None
        if not self._can_pause():
            self._reply = self._playing = False
            return [INTERRUPT]
        already = self.paused
        self._paused = self.false_interruption_timeout
        return [] if already else [PAUSE]

    def on_transcript(self, text: str) -> list[str]:
        """The text of something the person said has come back. With words in it, a reply still there is dropped: one
        that was paused, and one their speech was too short to have paused. Empty, nothing: a paused reply plays on
        when its wait is over.


"""
        if not text or not text.strip() or not self._reply or self.warming():
            return []
        self._reply = self._playing = False
        self._paused = self._resume_at = None
        return [INTERRUPT]



    def due(self) -> float | None:
        """When a paused reply plays on if nothing more is heard, on the clock's own scale; None while none waits."""
        return self._resume_at

    def poll(self, now: float | None = None) -> list[str]:
        """What time alone brings: a paused reply whose wait is over plays on.
"""
        if self._resume_at is None or (self._clock() if now is None else now) < self._resume_at:
            return []
        self._paused = self._resume_at = None
        return [RESUME] if self._reply else []
