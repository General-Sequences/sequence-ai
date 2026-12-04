"""voice: a conversation by voice with a language model that can use your tools - for a robot you talk to.

    from sequence_ai import voice

    session_user = voice.Session(vad=model_user, stt=["universal-3-6-pro", "nova-3"], llm="claude-haiku-5-5",
                                 tts="aura-2", voice="aura-2-thalia-en", tools=[move_arm_user],
                                 on_speech_started=hold_user, on_heard=heard_user)
    session_user.hear(pcm_user)                # the microphone's audio in
    out_user = session_user.read(480)          # the loudspeaker's audio out

In one sentence: audio in → where speech is, where a turn ends and what becomes of a reply spoken over (hearing.py,
over vad.py, endpointing.py and interruption.py) → Session has each thing said written as text, calls the language
model, speaks its answer sentence by sentence and runs its tools (session.py, with sentences.py, playout.py and
tools.py) → audio out. device.py is a microphone and a loudspeaker for it on this computer; a robot with audio of its
own calls hear() and read() itself.

All of it is this package's code. Its shape and several of its rules are LiveKit Agents' (Apache-2.0), each file
saying which and from where, and the repository's third-party notices naming them; no package of LiveKit's is
imported or installed. Nothing here is loaded by `import sequence_ai`: the parts load as they are asked for.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["Session"]

_WHERE = {"Session": "session"}


def __getattr__(name: str) -> Any:
    """Session, imported when first asked for; the modules beside it (hearing, vad, playout, ...) by their own names."""
    if name in _WHERE:
        return getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)
    try:
        return importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
