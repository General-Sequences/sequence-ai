"""Pacing: when the next sentences of a reply are sent to be spoken, and how many of them in one call.

In one sentence: the first sentence of a reply is sent to be spoken at once → each later one waits until the audio
already made has no more than `min_remaining_audio` seconds left to play (Pacing.due) → what is sent then is every
sentence written meanwhile, up to `max_text_length` characters of them, as one text (Pacing.full).
WHY: unpaced, each sentence is its own speech(), begun as soon as the one before it has been made; a voice is made
faster than it plays, so what is made runs ahead of what is heard - further the longer the answer and the faster the
voice model - and a person who speaks over it has paid for what they did not hear. Paced, nothing more is sent while
more than `min_remaining_audio` seconds are left to play, or while the reply is held, and a voice reads several
sentences as one text, with more of what comes before and after each. Spoken over, a paced answer has made at most
those seconds and one batch more than was heard: less than unpaced where the voice is made much faster than it
plays, and it can be more where it is made only a little faster, a batch being several sentences.


Adapted from livekit/agents livekit-agents/livekit/agents/tts/stream_pacer.py (Apache-2.0): SentenceStreamPacer's two
numbers and their defaults (line 20) and the rule of StreamPacerWrapper._send_task, lines 134-155: the first sentence
at once, then a batch when no audio is being made and what remains is within the first number, sentences added to it
until their length reaches the second. Off unless asked for, as there (tts/stream_adapter.py:31). Copyright 2023
LiveKit, Inc. Not LiveKit's: what remains is the seconds the session's own playout has yet to play, where LiveKit
counts on from the clock time its audio began (lines 131-133) - so here the count stands still while a reply is held
- and nothing is sent while a reply is held, which LiveKit's pacer, not knowing of the hold, does not rule on.


"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Pacing"]


@dataclass(frozen=True)
class Pacing:
    """`min_remaining_audio`: the seconds of audio left to play at or under which more is sent to be spoken.
    `max_text_length`: the characters at which a batch of sentences is long enough to send."""

    min_remaining_audio: float = 5.0
    max_text_length: int = 300

    def due(self, remaining_s: float, held: bool) -> bool:
        """Whether more may be sent now: the reply is not held, and little enough of it is left to play."""
        return not held and remaining_s <= self.min_remaining_audio

    def full(self, batch: list[str]) -> bool:
        """Whether `batch` takes no more sentences.
"""
        return sum(len(sentence) for sentence in batch) >= self.max_text_length
