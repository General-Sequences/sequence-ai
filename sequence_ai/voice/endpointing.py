"""When a person has finished saying something: the wait after their last word before a reply may begin.

In one sentence: a Vad's events and the text of what was heard, as each comes (Turn.on_vad, Turn.on_transcript) → the
turn is over once the person is silent, the text of what they said has come back, and the endpointing's `min_delay`
has passed since they were last heard speaking → until then anything more they say joins the same turn, its text after
the text before it → Turn.poll gives the turn's text once, when it is over.
WHY a wait at all: a person pauses inside a sentence. A reply that starts at the first silence talks over the rest of
it; one that waits too long feels slow.
The wait is set in one of LiveKit's two modes (create_endpointing). Fixed, the default (Endpointing): `min_delay`, half
a second, the same every time. Dynamic (DynamicEndpointing): learnt from the person - each pause they make between
two things they say, with no reply between them, moves the wait a tenth of the way towards that pause's length
(`alpha` 0.9 of what it was), never under `min_delay` nor over `max_delay`. Someone who stops to think is waited for
longer; when their pauses are short again the wait comes back down. A silence the robot spoke in teaches the wait
nothing.
WHY due() and poll(), and no timer of its own: the session that owns this has the loop, or the thread; it sleeps until
due() and asks.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/endpointing.py (Apache-2.0), with three more of its
files - LiveKit Agents 1.6.0, Copyright 2023 LiveKit, Inc.:
  livekit-agents/livekit/agents/voice/endpointing.py - BaseEndpointing (lines 10-46), DynamicEndpointing (lines
    49-307) and create_endpointing (lines 310-322), each as it stands there
  livekit-agents/livekit/agents/utils/exp_filter.py - ExpFilter (lines 5-61)
  livekit-agents/livekit/agents/voice/turn.py - the defaults (lines 69-74)
  livekit-agents/livekit/agents/voice/audio_recognition.py - _on_vad_event (lines 1058-1100), the final transcript
    joined to the turn's text (lines 903-906, 920-922, 950-952), _run_eou_detection and _bounce_eou_task's wait (lines
    1112-1114, 1131, 1184-1192, 1244-1255)
What is not carried over: the turn-detector model that lengthens the wait to `max_delay` when a sentence looks
unfinished - its model has a licence of its own and is not used - and LiveKit's log lines. So no turn here waits
`max_delay`. In the fixed mode it is kept as LiveKit's class keeps it; in the dynamic mode it is the most the learnt
wait may grow to, and DynamicEndpointing.max_delay - the learnt time between a person's last word and the reply to
it, which LiveKit's turn detector would wait - is kept up as LiveKit keeps it and read by nothing.
`should_ignore`, by which LiveKit's adaptive interruption model says a sound over a reply was no interruption, is
carried with the class and never passed by a Turn: that model is not used either.
create_endpointing refuses a mode it does not know, where LiveKit's takes any other word for "fixed".


"""

from __future__ import annotations

import time
from collections.abc import Callable

from .vad import END_OF_SPEECH, INFERENCE_DONE, START_OF_SPEECH, VadEvent




_AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD = 0.25


class ExpFilter:
    """An exponential moving average kept between two bounds: each sample moves the value `1 - alpha` of the way
    towards it.
"""

    def __init__(self, alpha: float, max_val: float | None = None, min_val: float | None = None,
                 initial: float | None = None) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        self._alpha = alpha
        self._filtered = initial
        self._max_val = max_val
        self._min_val = min_val

    def reset(self, alpha: float | None = None, initial: float | None = None, min_val: float | None = None,
              max_val: float | None = None) -> None:
        """Change what is given; what is left out stays as it is."""
        if alpha is not None:
            if not 0 < alpha <= 1:
                raise ValueError("alpha must be in (0, 1].")
            self._alpha = alpha
        if initial is not None:
            self._filtered = initial
        if min_val is not None:
            self._min_val = min_val
        if max_val is not None:
            self._max_val = max_val

    def apply(self, exp: float, sample: float | None = None) -> float:
        if sample is None:
            sample = self._filtered

        if sample is not None and self._filtered is None:
            self._filtered = sample
        elif sample is not None and self._filtered is not None:
            a = self._alpha**exp
            self._filtered = a * self._filtered + (1 - a) * sample

        if self._filtered is None:
            raise ValueError("sample or initial value must be given.")

        if self._max_val is not None and self._filtered > self._max_val:
            self._filtered = self._max_val

        if self._min_val is not None and self._filtered < self._min_val:
            self._filtered = self._min_val

        return self._filtered

    @property
    def value(self) -> float | None:
        return self._filtered


class Endpointing:
    """The wait before a turn ends, the same every time: `min_delay` after the person was last heard speaking.
    `overlapping` says whether their speech began while a reply was being spoken.
    

"""

    def __init__(self, min_delay: float = 0.5, max_delay: float = 3.0) -> None:
        self._min_delay = min_delay
        self._max_delay = max_delay
        self._overlapping = False

    def update_options(self, *, min_delay: float | None = None, max_delay: float | None = None) -> None:
        if min_delay is not None:
            self._min_delay = min_delay
        if max_delay is not None:
            self._max_delay = max_delay

    @property
    def min_delay(self) -> float:
        return self._min_delay

    @property
    def max_delay(self) -> float:
        return self._max_delay

    @property
    def overlapping(self) -> bool:
        return self._overlapping

    def on_start_of_speech(self, started_at: float, overlapping: bool = False) -> None:
        self._overlapping = overlapping

    def on_end_of_speech(self, ended_at: float, should_ignore: bool = False) -> None:
        self._overlapping = False

    def on_start_of_agent_speech(self, started_at: float) -> None:
        pass

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        pass


class DynamicEndpointing(Endpointing):
    """The wait before a turn ends, learnt from the speech it hears. `alpha` is how much of what was learnt each new
    pause leaves standing: the higher, the more the history weighs (LiveKit's default 0.9).

    What it learns from, in LiveKit's words:

    1. Pauses between utterances:

    [utterance] [pause] [utterance] [pause] [utterance] (<- min delay should cover this)

    2. Pauses between an utterance and next immediate interruption:

    [utterance] [   pause   ] [immediate interruption] (<- this should be a false EOT, and min delay should cover this)
                    [agent speech interrupted]

    3. Pauses between a user utterance and agent speech:

    [utterance] [pause]                  (<- max delay should cover this)
                       [agent speech]    (this could be interrupted later, but that would be the next turn)

    The times are whatever clock the caller reads them from; only their differences are used.
    """

    def __init__(self, min_delay: float = 0.5, max_delay: float = 3.0, alpha: float = 0.9) -> None:
        super().__init__(min_delay=min_delay, max_delay=max_delay)

        self._utterance_pause = ExpFilter(alpha=alpha, initial=min_delay, min_val=min_delay, max_val=max_delay)
        self._turn_pause = ExpFilter(alpha=alpha, initial=max_delay, min_val=min_delay, max_val=max_delay)

        self._utterance_started_at: float | None = None
        self._utterance_ended_at: float | None = None
        self._agent_speech_started_at: float | None = None
        self._agent_speech_ended_at: float | None = None
        self._speaking = False

    @property
    def min_delay(self) -> float:
        """The wait as it now stands: what a turn waits."""
        return self._utterance_pause.value if self._utterance_pause.value is not None else self._min_delay

    @property
    def max_delay(self) -> float:
        turn_val = self._turn_pause.value if self._turn_pause.value is not None else self._max_delay
        return max(turn_val, self.min_delay)

    @property
    def between_utterance_delay(self) -> float:
        if self._utterance_ended_at is None:
            return 0.0
        if self._utterance_started_at is None:
            return 0.0

        return max(0, self._utterance_started_at - self._utterance_ended_at)

    @property
    def between_turn_delay(self) -> float:
        if self._agent_speech_started_at is None:
            return 0.0
        if self._utterance_ended_at is None:
            return 0.0

        return max(0, self._agent_speech_started_at - self._utterance_ended_at)

    @property
    def immediate_interruption_delay(self) -> tuple[float, float]:
        """
        Returns the two pauses in the following case:
        [utterance] [first val] [immediate interruption]
                               [agent speech interrupted]
        """
        if self._utterance_started_at is None:
            return 0.0, 0.0
        if self._agent_speech_started_at is None:
            return 0.0, 0.0

        return (
            self.between_turn_delay,
            abs(self.between_utterance_delay - self.between_turn_delay),
        )

    def on_start_of_agent_speech(self, started_at: float) -> None:
        self._agent_speech_started_at = started_at
        self._agent_speech_ended_at = None
        self._overlapping = False

    def on_end_of_agent_speech(self, ended_at: float) -> None:



        if self._agent_speech_started_at is not None and (
            self._agent_speech_ended_at is None
            or self._agent_speech_ended_at < self._agent_speech_started_at
        ):
            self._agent_speech_ended_at = ended_at
        self._overlapping = False

    def on_start_of_speech(self, started_at: float, overlapping: bool = False) -> None:
        if self._overlapping:

            return



        if (
            self._utterance_started_at is not None
            and self._utterance_ended_at is not None
            and self._agent_speech_started_at is not None
            and self._utterance_ended_at < self._utterance_started_at
            and overlapping
        ):
            self._utterance_ended_at = self._agent_speech_started_at - 1e-3

        self._utterance_started_at = started_at
        self._overlapping = overlapping
        self._speaking = True

    def on_end_of_speech(self, ended_at: float, should_ignore: bool = False) -> None:
        if should_ignore and self._overlapping:




            if not (
                self._utterance_started_at is not None
                and self._agent_speech_started_at is not None
                and abs(self._utterance_started_at - self._agent_speech_started_at)
                < _AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD
            ):

                self._overlapping = False
                self._speaking = False
                self._utterance_started_at = None
                self._utterance_ended_at = None
                return

        if self._overlapping or (
            self._agent_speech_started_at is not None and self._agent_speech_ended_at is None
        ):

            turn_delay, interruption_delay = self.immediate_interruption_delay
            if (
                (0 < interruption_delay <= self.min_delay)
                and (0 < turn_delay <= self.max_delay)
                and (pause := self.between_utterance_delay) > 0
            ):
                self._utterance_pause.apply(1.0, pause)

            elif (pause := self.between_turn_delay) > 0:
                self._turn_pause.apply(1.0, pause)

        else:
            if (pause := self.between_turn_delay) > 0:
                self._turn_pause.apply(1.0, pause)
            elif (
                (pause := self.between_utterance_delay) > 0
                and self._agent_speech_ended_at is None
                and self._agent_speech_started_at is None
            ):
                self._utterance_pause.apply(1.0, pause)

        self._utterance_ended_at = ended_at
        self._agent_speech_started_at = None
        self._agent_speech_ended_at = None
        self._speaking = False
        self._overlapping = False

    def update_options(self, *, min_delay: float | None = None, max_delay: float | None = None,
                       alpha: float | None = None) -> None:
        if min_delay is not None:
            self._min_delay = min_delay
            self._utterance_pause.reset(initial=self._min_delay, min_val=self._min_delay)
            self._turn_pause.reset(min_val=self._min_delay)

        if max_delay is not None:
            self._max_delay = max_delay
            self._turn_pause.reset(initial=self._max_delay, max_val=self._max_delay)
            self._utterance_pause.reset(max_val=self._max_delay)

        if alpha is not None:
            self._utterance_pause.reset(alpha=alpha)
            self._turn_pause.reset(alpha=alpha)


def create_endpointing(mode: str = "fixed", *, min_delay: float = 0.5, max_delay: float = 3.0,
                       alpha: float = 0.9) -> Endpointing:
    """The endpointing of a mode: "fixed", LiveKit's default, or "dynamic". `alpha` is the dynamic one's alone.
    
"""
    if mode == "dynamic":
        return DynamicEndpointing(min_delay=min_delay, max_delay=max_delay, alpha=alpha)
    if mode == "fixed":
        return Endpointing(min_delay=min_delay, max_delay=max_delay)
    raise ValueError(f'the endpointing mode is "fixed" or "dynamic", not {mode!r}')


class Turn:
    """One person's turn, from their first word to the moment a reply may begin. `clock` is what "now" is read from
    (time.monotonic), a test's own where it wants to move time."""

    def __init__(self, endpointing: Endpointing | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.endpointing = endpointing or Endpointing()
        self._clock = clock
        self.speaking = False
        self.text = ""
        self._last_spoke: float | None = None
        self._ends: float | None = None

    def on_vad(self, event: VadEvent, *, agent_speaking: bool = False) -> None:
        """One event of the Vad. Speech starting holds the turn open; speech ending, with text already back, starts
        the wait.

"""
        now = self._clock()
        if event.type == START_OF_SPEECH:
            self.endpointing.on_start_of_speech(now - event.speech_duration - event.inference_duration,
                                                overlapping=agent_speaking)
            self.speaking = True
            self._ends = None
        elif event.type == INFERENCE_DONE:
            if event.raw_accumulated_speech > 0.0:
                self._last_spoke = now
        elif event.type == END_OF_SPEECH:
            self.endpointing.on_end_of_speech(now - event.silence_duration - event.inference_duration)
            self.speaking = False
            self._wait()

    def on_transcript(self, text: str) -> None:
        """The text of something the person said has come back. Text that is empty changes nothing: there is nothing to
        reply to.

"""
        if not text or not text.strip():
            return
        self.text = f"{self.text} {text.strip()}".lstrip()
        if self._last_spoke is None:
            self._last_spoke = self._clock()
        if not self.speaking:
            self._wait()

    def _wait(self) -> None:
        """Start the wait, or start it again: min_delay from when the person was last heard, and not before their text
        is back.


"""
        if not self.text:
            return
        now = self._clock()
        self._ends = max(now, (self._last_spoke if self._last_spoke is not None else now) + self.endpointing.min_delay)

    def due(self) -> float | None:
        """When the turn ends if nothing more is said, on the clock's own scale; None while no end is waited for."""
        return self._ends

    def poll(self, now: float | None = None) -> str | None:
        """The turn's text, once: when its wait is over and the person has not spoken again. None until then. A new turn
        begins with the next thing said."""
        if self._ends is None or self.speaking or (self._clock() if now is None else now) < self._ends:
            return None
        text, self.text = self.text, ""
        self._ends = self._last_spoke = None
        return text
