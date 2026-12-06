"""Echo cancellation: the reply's own sound, out of the loudspeaker and back into the microphone, taken out of what the
microphone heard - so that a robot does not hear itself speak and take it for a person.

In one sentence: the microphone's audio and, beside it, what the loudspeaker was playing over the same time
(EchoCanceller.process) → the microphone's audio with the loudspeaker's part of it removed - as much of it as is
ready: WebRtcEchoCanceller works in frames of 10 ms and keeps what does not fill one for its next call.
WHY an interface: a robot with audio hardware of its own may cancel echo there, or have none to cancel (a headset);
hearing.Hearing takes anything that answers as EchoCanceller does, or nothing.
WebRtcEchoCanceller is WebRTC's canceller (AEC3), as the package pywebrtc-audio carries it (Apache-2.0; numpy is all
it asks for) - the algorithm LiveKit's own canceller is, there from its native library.











"""

from __future__ import annotations

import sys
from typing import Any, Protocol

import numpy as np

from ..errors import MissingPackage


class EchoCanceller(Protocol):
    """What a Hearing asks of an echo canceller: the microphone's int16 samples (`near`) and the loudspeaker's over the
    same time (`far`, the same length) in, the microphone's with the echo removed out - all of it, or all but an end
    it gives with its next call; and a reset of what it has learnt of the room."""

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...


class WebRtcEchoCanceller:
    """WebRTC's echo canceller, by pywebrtc-audio. `stream_delay_ms` is the time between audio being handed to the
    loudspeaker and its echo reaching the microphone, where the audio device says it; 0 leaves the canceller to find
    it. One per thread: it is not safe to share.



    The package works on frames of 10 ms and fills a last, short one with zeros - inside the stream, when more audio
    follows: handed 512 samples at a time, a voice came back 1.6 dB down and unlike itself. So audio is handed over in
    whole frames, and what does not fill one waits for the next call: process() gives back up to 10 ms less than it
    was given, or more, and over time every sample.



    The package installs on Python 3.10 or later: without it, the hint on Python 3.9 is the Python that takes it,
    where "pip install" could not be followed.
    {https://pypi.org/pypi/pywebrtc-audio/0.2.0/json 12-05: "REQUIRES_PYTHON": ">=3.10"}"""

    def __init__(self, *, sample_rate: int = 16000, stream_delay_ms: int = 0) -> None:
        try:
            from pywebrtc_audio import EchoCanceller as Canceller
        except ImportError:
            raise MissingPackage("echo cancellation is WebRTC's, which comes with pywebrtc-audio, and it is not "
                                 "installed",
                                 hint="pip install pywebrtc-audio" if sys.version_info >= (3, 10) else
                                 "use Python 3.10 or later: pywebrtc-audio does not install on this one") from None
        self._canceller: Any = Canceller(sample_rate=sample_rate, num_channels=1, stream_delay_ms=stream_delay_ms)
        self._frame = sample_rate // 100
        self._near = self._far = np.empty(0, dtype=np.int16)

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        near, far = np.concatenate((self._near, near)), np.concatenate((self._far, far))
        whole = len(near) - len(near) % self._frame
        self._near, self._far = near[whole:], far[whole:]
        if not whole:
            return np.empty(0, dtype=np.int16)
        return np.asarray(self._canceller.process(near[:whole], far[:whole]), dtype=np.int16)

    def reset(self) -> None:
        self._near = self._far = np.empty(0, dtype=np.int16)
        self._canceller.reset()
