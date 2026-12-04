"""This computer's microphone and loudspeaker for a voice Session.

    from sequence_ai.voice import device

    device.run(session_user)                    # until Ctrl-C

In one sentence: the microphone's audio, in blocks as the sound card gives them → session.hear() on this thread →
the loudspeaker's callback asks session.read() for each block it plays.
WHY its own module: a robot with audio of its own - a microphone array, a sound card driven by its own loop - calls
hear() and read() itself and needs none of this; and the one package this needs, sounddevice, is asked for only here.

A session given an echo canceller (`echo=`) is handed, with each block of the microphone, what the loudspeaker was
given over the same time, brought to the microphone's rate. Without one the microphone hears the session's own voice
as a person speaking, which holds each reply half a second in: use a headset, or a sound card that cancels echo.
A part that cannot be opened - a computer with no microphone - is refused with which part it was, what the computer
has, and what to do.




"""

from __future__ import annotations

import queue
import threading
from typing import Any

import numpy as np

from ..errors import InvalidRequest, MissingPackage

__all__ = ["run"]

BLOCK_S = 0.02


def _open(sounddevice: Any, stream: Any, part: str, device: Any, **how: Any) -> Any:
    """One stream of the sound card's - `part` is "microphone" or "loudspeaker". One that cannot be opened is refused
    in words of this module's: sounddevice's own, for a computer with no microphone, are "Error querying device -1"."""
    try:
        return stream(device=device, **how)
    except sounddevice.PortAudioError as exc:
        try:
            has = "; ".join(f"{one['name']} ({one['max_input_channels']} in, {one['max_output_channels']} out)"
                            for one in sounddevice.query_devices())
        except Exception:
            has = ""
        which = f"this computer has no {part} to open" if device is None else f"the {part} {device!r} could not be opened"
        raise InvalidRequest(
            f"{which}: sounddevice lists {has or 'no devices'} [PortAudio: {exc}]",
            hint=f"plug one in, or name one of those - device.run(session, {part}=...); a session whose audio comes "
                 f"from somewhere else calls hear() and read() itself") from None


def run(session: Any, *, microphone: Any = None, loudspeaker: Any = None, stop: threading.Event | None = None) -> None:
    """Run `session` on a microphone and a loudspeaker of this computer until `stop` is set or Ctrl-C. `microphone`
    and `loudspeaker` are sounddevice's device names or indexes; left out, the system's defaults."""
    try:
        import sounddevice
    except ModuleNotFoundError:
        raise MissingPackage("sequence_ai.voice.device opens the microphone and the loudspeaker with sounddevice, "
                             "which is not installed here", hint="pip install sounddevice") from None
    stop = stop or threading.Event()
    heard: queue.Queue[bytes] = queue.Queue()
    cancels = getattr(getattr(session, "hearing", None), "echo", None) is not None
    played = bytearray()
    guard = threading.Lock()

    def record(data: Any, frames: int, when: Any, status: Any) -> None:
        heard.put(bytes(data))

    def play(data: Any, frames: int, when: Any, status: Any) -> None:
        data[:] = out = session.read(frames)
        if cancels:
            with guard:
                played.extend(out)

    def far(block: bytes) -> bytes:
        """What the loudspeaker was given over this block of the microphone's time, at the microphone's rate."""
        samples = len(block) // 2
        want = 2 * round(samples * session.sample_rate / session.input_rate)
        with guard:
            given = bytes(played[:want])
            del played[:want]
        given = np.frombuffer(given + bytes(want - len(given)), dtype=np.int16)
        at = np.linspace(0, len(given) - 1, samples)
        return np.interp(at, np.arange(len(given)), given).astype(np.int16).tobytes()

    ears = _open(sounddevice, sounddevice.RawInputStream, "microphone", microphone, samplerate=session.input_rate,
                 channels=1, dtype="int16", blocksize=int(session.input_rate * BLOCK_S), callback=record)
    try:
        mouth = _open(sounddevice, sounddevice.RawOutputStream, "loudspeaker", loudspeaker,
                      samplerate=session.sample_rate, channels=1, dtype="int16",
                      blocksize=int(session.sample_rate * BLOCK_S), callback=play)
    except InvalidRequest:
        ears.close()
        raise
    try:
        with ears, mouth:
            while not stop.is_set():
                try:
                    block = heard.get(timeout=0.1)
                except queue.Empty:
                    continue
                session.hear(block, far(block)) if cancels else session.hear(block)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
