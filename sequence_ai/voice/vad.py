"""Voice activity detection: which of the microphone's audio is someone speaking, with Silero's VAD model - when a
person starts, when they stop, and the audio of what they said.

In one sentence: 16-bit mono PCM at the model's rate, pushed as it comes (Vad.push) → cut into the model's windows (512
samples at 16 kHz, 32 ms) → each window's probability that it holds speech, smoothed → a start of speech once speech has
lasted min_speech_duration, an end once silence has lasted min_silence_duration, and after every window an
inference_done that says how long the speech or the silence has run → the end of speech carries the audio of all that
was said, with prefix_padding_duration of what came before it.
WHY a push that returns its events, and no thread or loop of its own: whoever holds the microphone - a session's loop,
a robot's own audio thread - decides where the model runs; a window takes about a millisecond of one core.

Adapted from livekit/agents livekit-plugins/livekit-plugins-silero/livekit/plugins/silero/vad.py (Apache-2.0), with
two more of its files - LiveKit Agents 1.6.0, Copyright 2023 LiveKit, Inc.:
  livekit-plugins-silero/livekit/plugins/silero/vad.py - VADStream._main_task (lines 290-595): the windows, the two
    thresholds, the speech buffer and its prefix padding, each event's fields; VAD.load's defaults (lines 63-68, 138)
  livekit-agents/livekit/agents/vad.py - VADEventType and VADEvent (lines 21-71): the events and their fields
  livekit-agents/livekit/agents/utils/exp_filter.py - ExpFilter.apply (lines 39-58): the smoothing
What is not carried over: resampling (LiveKit's is its native rtc library's; audio here comes at the model's rate, a
frame at another is refused), LiveKit's event loop, its metrics events, and its way of running the model, on
onnxruntime from a copy of the model in its own wheel (onnx_model.py): here the model is Silero's
(https://github.com/snakers4/silero-vad, MIT) as the package pysilero-vad carries and runs it, with no onnxruntime -
this package holds no copy of the model.










"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..errors import MissingPackage

START_OF_SPEECH = "start_of_speech"
INFERENCE_DONE = "inference_done"
END_OF_SPEECH = "end_of_speech"


@dataclass
class VadEvent:
    """One event of a Vad. `type` is START_OF_SPEECH, INFERENCE_DONE or END_OF_SPEECH.

    `timestamp` is seconds of audio pushed so far, and `samples_index` the same in samples. `speech_duration` and
    `silence_duration` are how long the current speech, or the silence since it, has run. `audio` is 16-bit mono PCM:
    a start's is what set it off, with its padding; an end's is everything that was said; an inference_done's is the
    window it read. `probability` is the window's, smoothed. `speaking` says whether a person is speaking as of this
    event. `raw_accumulated_speech` and `raw_accumulated_silence` are the unbroken run of speech or silence windows,
    which the thresholds are held against.
    """

    type: str
    samples_index: int
    timestamp: float
    speech_duration: float
    silence_duration: float
    audio: bytes = b""
    probability: float = 0.0
    inference_duration: float = 0.0
    speaking: bool = False
    raw_accumulated_silence: float = 0.0
    raw_accumulated_speech: float = 0.0


class Model(Protocol):
    """What a Vad asks of its model: the rate it hears at, the samples of one window, the probability that a window -
    int16 samples, as they came - holds speech, and a reset of what it remembers between windows."""

    sample_rate: int
    window_size_samples: int

    def reset(self) -> None: ...

    def __call__(self, window: np.ndarray) -> float: ...


class SileroModel:
    """Silero's VAD model, as the package pysilero-vad carries and runs it (MIT; the model and what runs it are in its
    wheel, and it asks for nothing else): 16 kHz, a window of 512 samples.


    

"""

    sample_rate = 16000

    def __init__(self) -> None:
        try:
            from pysilero_vad import SileroVoiceActivityDetector
        except ImportError:
            raise MissingPackage("Silero's voice activity model comes with pysilero-vad, which is not installed",
                                 hint="pip install pysilero-vad") from None
        self._make = SileroVoiceActivityDetector
        self._detector: Any = self._make()
        self.window_size_samples = int(self._detector.chunk_samples())

    def reset(self) -> None:

        reset = getattr(self._detector, "reset", None)
        if callable(reset):
            reset()
        else:
            self._detector = self._make()

    def __call__(self, window: np.ndarray) -> float:
        return float(self._detector(window.astype("<i2", copy=False).tobytes()))


class Vad:
    """Speech found in audio as it is pushed. `model` is a SileroModel, or anything that answers as Model does.

    The defaults are LiveKit's for Silero: speech starts once it has lasted `min_speech_duration` (0.05 s), ends once
    silence has lasted `min_silence_duration` (0.55 s); a window counts as speech at `activation_threshold` (0.5) and,
    once someone is speaking, down to `deactivation_threshold` (the activation's less 0.15); an end's audio begins
    `prefix_padding_duration` (0.5 s) before the speech; at most `max_buffered_speech` (60 s) of one speech is kept.
    

"""

    def __init__(self, model: Model, *, min_speech_duration: float = 0.05, min_silence_duration: float = 0.55,
                 prefix_padding_duration: float = 0.5, max_buffered_speech: float = 60.0,
                 activation_threshold: float = 0.5, deactivation_threshold: float | None = None) -> None:
        if deactivation_threshold is not None and deactivation_threshold <= 0:
            raise ValueError("deactivation_threshold must be greater than 0")
        self.model = model
        self.sample_rate = model.sample_rate
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration
        self.activation_threshold = activation_threshold
        self.deactivation_threshold = deactivation_threshold or max(activation_threshold - 0.15, 0.01)
        self._window = model.window_size_samples
        self._prefix = int(prefix_padding_duration * self.sample_rate)
        self._buffer = np.empty(int(max_buffered_speech * self.sample_rate) + self._prefix, dtype=np.int16)
        self._pending = np.empty(0, dtype=np.int16)
        self.reset()

    def reset(self) -> None:
        """Forget everything heard: the model's memory, the speech so far, the audio not yet read.
        """
        self.model.reset()
        self._filtered: float | None = None
        self._index = 0
        self._full = False
        self._buffer.fill(0)
        self._pending = np.empty(0, dtype=np.int16)
        self.speaking = False
        self._speech = self._silence = 0.0
        self._sample = 0
        self._time = 0.0
        self._speech_run = self._silence_run = 0.0

    def push(self, pcm: bytes | np.ndarray) -> list[VadEvent]:
        """Hear more audio - 16-bit mono PCM at the model's rate, as bytes or an int16 array, any length - and say what
        happened in it: an inference_done for each window read, and a start or an end of speech where one fell."""
        samples = pcm if isinstance(pcm, np.ndarray) else np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")
        if samples.dtype != np.int16:
            raise ValueError("audio is 16-bit PCM: bytes, or an int16 array")
        self._pending = np.concatenate((self._pending, samples.reshape(-1)))
        events: list[VadEvent] = []
        while len(self._pending) >= self._window:
            window, self._pending = self._pending[: self._window], self._pending[self._window:]
            self._read(window, events)
        return events

    def _smoothed(self, p: float) -> float:
        """The probability, smoothed over the windows before it.
"""
        self._filtered = p if self._filtered is None else 0.35 * self._filtered + 0.65 * p
        return self._filtered

    def _said(self) -> bytes:
        return self._buffer[: self._index].tobytes()

    def _keep_padding(self) -> None:
        """Between speeches the buffer holds only the last prefix_padding_duration, which the next speech begins with.
        """
        if self._index <= self._prefix:
            return
        self._buffer[: self._prefix] = self._buffer[self._index - self._prefix: self._index].copy()
        self._full = False
        self._index = self._prefix

    def _read(self, window: np.ndarray, events: list[VadEvent]) -> None:
        """One window: its probability, its place in the speech buffer, and the events it brings.
        """
        began = time.perf_counter()
        p = self._smoothed(self.model(window))
        seconds = self._window / self.sample_rate
        self._sample += self._window
        self._time += seconds

        room = min(self._window, len(self._buffer) - self._index)
        if room > 0:
            self._buffer[self._index: self._index + room] = window[:room]
            self._index += room
        else:
            self._full = True
        took = time.perf_counter() - began
        if self.speaking:
            self._speech += seconds
        else:
            self._silence += seconds
        events.append(VadEvent(INFERENCE_DONE, self._sample, self._time, self._speech, self._silence,
                               audio=window.tobytes(), probability=p, inference_duration=took, speaking=self.speaking,
                               raw_accumulated_silence=self._silence_run, raw_accumulated_speech=self._speech_run))
        if p >= self.activation_threshold or (self.speaking and p > self.deactivation_threshold):
            self._speech_run += seconds
            self._silence_run = 0.0
            if not self.speaking and self._speech_run >= self.min_speech_duration:
                self.speaking = True
                self._silence = 0.0
                self._speech = self._speech_run
                events.append(VadEvent(START_OF_SPEECH, self._sample, self._time, self._speech, self._silence,
                                       audio=self._said(), speaking=True))
            return
        self._silence_run += seconds
        self._speech_run = 0.0
        if not self.speaking:
            self._keep_padding()
        elif self._silence_run >= self.min_silence_duration:
            self.speaking = False
            self._silence = self._silence_run
            events.append(VadEvent(END_OF_SPEECH, self._sample, self._time,
                                   max(0.0, self._speech - self._silence_run), self._silence, audio=self._said(),
                                   speaking=False))
            self._speech = 0.0
            self._keep_padding()
