"""Session: a conversation by voice - a person speaks, a language model answers aloud and uses your tools, and the
person can speak over it.

    session_user = voice.Session(
        vad=model_user,                                   # the voice activity model (sequence_ai.voice.vad)
        stt=["universal-3-6-pro", "nova-3"], llm="claude-haiku-5-5", tts="aura-2", voice="aura-2-thalia-en",
        instructions="You direct a robot arm.", tools=[move_arm_user],
        on_speech_started=hold_user, on_heard=heard_user)
    session_user.hear(pcm_user)                            # the microphone's audio, as it comes
    pcm_out_user = session_user.read(480)                  # the loudspeaker's next samples, when it needs them

In one sentence: the microphone's audio (hear) → Hearing says someone began to speak, cuts out what they said, and
later that their turn is over (hearing.py) → each thing said is written as text by transcribe(), the first model of
`stt` that answers → the language model is called with the conversation as soon as there is text, before the turn is
known to be over, and again if they go on → once the turn is over its answer is spoken sentence by sentence, each one
speech(stream=True), into a Playout the loudspeaker reads (read) → its tool calls are run and it is called again with
what they returned → a person speaking over it holds the audio, and their words drop the reply.
WHY the model is called early: the wait for a turn to be over is time the answer can be made in; nothing of an early
answer is spoken and none of its tools run until the turn is over, so one that is dropped moved nothing.

The calls are chat() - sequence-cloud's with a model of the platform's, this package's own with `server` - and the
platform's transcribe() and speech(), each on a thread of the session's, so hear() and read() never wait for the
network. Two hooks tell a robot what a person's voice means before any reply does: `on_speech_started()` the moment they begin to speak, and `on_heard(text)` when what they said is
known - its words, or "" when it was none, or no model could say, or it was said over the session's own voice in the
echo canceller's warm-up (hearing.py), where a sound is not written as text.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/agent_activity.py (Apache-2.0): the early call of the
language model (on_preemptive_generation, lines 1946-1992; its use or its drop when the turn ends, lines 2159-2185;
the defaults at voice/turn.py:149-154), a reply's tools run only once it may speak (line 2821) and at most
max_tool_steps rounds of them (lines 2987-2997; voice/agent_session.py:235), and an interrupted reply kept in the
conversation as what was heard of it (lines 2927-2952; how far it was heard is sentences.heard(), after
voice/transcription/synchronizer.py), and a reply the session begins by itself, its instructions one more system
message of its first call alone (reply(): generate_reply, lines 2608-2609); and from
livekit-agents/livekit/agents/tts/stream_adapter.py, lines 109-137: one synthesis for each sentence, in order. Also
LiveKit's: what is sent to be spoken passed through text transforms, markdown and emoji taken out unless told
otherwise (voice/agent_session.py:204; voice/generation.py:263-264, applied to the speech's text alone, the
conversation keeping the model's own - agent_activity.py:2504-2521); say() (agent_session.py:1161,
agent_activity.py:1109) and interrupt() (agent_session.py:1261, agent_activity.py:1322-1329); a line said with audio
of the caller's own, played in place of a synthesis (agent_session.py:1165, agent_activity.py:2418-2440); and
sentences paced (pacing.py).
Copyright 2023 LiveKit, Inc. Not LiveKit's: the threads in place of its event loop, what happens when no model
can hear - reported, and counted as nothing heard, where LiveKit closes its session - a sound that was no words not
counted as the beginning of the next turn (_no_words) - and one rule: a turn is not
over while something the person said is still being written as text. LiveKit ends the turn on the text it has, so
with models that hear whole utterances a person who pauses and goes on is answered - and the answer's tools begun -
on the first half, then interrupted by the second; here the turn waits for that text, and is all they said.
Also not LiveKit's: a call of the language model that is dropped is seen at its next piece of text and closed by the
reply's own thread, where LiveKit cancels its task at once; say() takes a line's audio whole - what speech()
returned, a file's bytes, samples - where LiveKit takes frames as they come; and more arguments for the three calls
are three dicts (tts_options, llm_options, stt_options), where LiveKit's are objects of each provider's plugin.
Speakers told apart (diarize) are speakers.py's; the session's own rule there is which models hear: only those the
model table says tell speakers apart, and none of them is a refusal when the session is made.
Not carried over: a turn ended by the program (commit_user_turn), a reply that may not be interrupted and a line not
kept in the conversation (say()'s allow_interruptions and add_to_chat_ctx), the away timer, usage counted per
session, the hand-off from one agent to another, and tools from an MCP server.











"""

from __future__ import annotations

import copy
import io
import logging
import queue
import re
import threading
import time
import wave
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import sequence_ai

from ..chat import Conversation, chat
from ..errors import InvalidRequest, SequencesError
from . import tools as _tools
from .pacing import Pacing
from .hearing import INTERRUPT, PAUSE, RESUME, SPEECH_STARTED, TURN_ENDED, UTTERANCE, Heard, Hearing
from .playout import Playout, decode, require
from .sentences import Sentences
from .sentences import heard as words_heard

__all__ = ["Session"]

_log = logging.getLogger("sequence_ai.voice")
_EARLY_MAX_SPEECH_S = 10.0
_EARLY_MAX = 3


def _more(given: dict[str, Any] | None, name: str, own: Sequence[str], sets: dict[str, Any]) -> dict[str, Any]:
    """`sets`, what the session gives a call, with the reader's `given` beside it; an argument that is the session's
    own to give is refused."""
    given = dict(given or {})
    theirs = sorted(set(given) & set(own))
    if theirs:
        raise ValueError(f"{name} names {', '.join(theirs)}: the session sets that itself - see Session's arguments")
    return {**given, **sets}


def _names(row: Any) -> tuple[str, str]:
    """The two names a row of the model table is found by: its whole id, as the platform lists it
    ("accounts/sequences/models/nova-3"), and its short one, as the docs and most programs write it ("nova-3") -
    chat() and decide() find a model by either (_core/catalogue.py)."""
    return row.id, row.short_id


def _given(audio: Any, format: str) -> tuple[list[bytes], str]:
    """say()'s audio as the pieces to decode and the format they are in."""
    if isinstance(audio, (bytes, bytearray)):
        return [bytes(audio)], format
    if isinstance(getattr(audio, "audio", None), (bytes, bytearray)):
        return [bytes(audio.audio)], getattr(audio, "format", None) or format
    if str(getattr(audio, "dtype", "")) == "int16" and hasattr(audio, "tobytes"):
        return [audio.tobytes()], "pcm"
    raise ValueError("say()'s audio is what speech() returned, a file's bytes in the session's format, or a numpy "
                     "array of 16-bit samples")


class Session:
    """A voice conversation.

    Args:
        vad: the voice activity model (sequence_ai.voice.vad.Model): what says where speech is in the audio.
        stt: a speech-to-text model's id, or several: each thing said goes to the first, and to the next when one
            fails or gives no answer in `stt_timeout_s`.
        llm: the language model's id; `server` as chat(server=) takes it, for a server of your own.
        tts, voice, format: the text-to-speech model, its voice and the format it is asked for, as speech() takes
            them. Any format but "pcm" is decoded; "pcm" must be the voice's raw samples at `sample_rate`. Decoding
            is PyAV's, which sequence-ai installs on Python 3.10 or later: where it is not installed, as on Python
            3.9, a session in any format but "pcm" is refused when it is made.
        instructions: what the language model is told it is.
        tools: Python functions the model may call (sequence_ai.voice.tools.schema says how each is described).
        language, keyterms: as transcribe() takes them. `keyterms` are sent only to the models of `stt` whose row of
            the model table says they take them.
        on_speech_started, on_heard: the two hooks, above. Each is called on a thread of the session's and should
            return at once.
        text_transforms: what the language model writes is passed through these on its way to be spoken:
            "filter_markdown" and "filter_emoji" (sequence_ai.voice.filters), and functions of your own that take
            the text as it comes, piece by piece, and give it back changed. Left out, the two named; () for none.
            The conversation keeps what the model wrote.
        text_pacing: True, or a pacing.Pacing: a reply's first sentence is sent to be spoken at once, and the next
            ones only when no more than five seconds of what was made are left to play, several in one speech() -
            and none while the reply is held. Left out, each sentence is its own speech(), begun when the one
            before it has been made. A voice is made faster than it plays, so either way what is made runs ahead of
            what is heard: paced, by no more than those seconds and one batch.
        tts_options, llm_options, stt_options: more arguments for each speech(), each chat() and each transcribe()
            the session makes, as those functions take them: tts_options={"reference": "my_voice_user.wav",
            "reference_text": "..."} speaks in a voice cloned from a recording, llm_options={"max_tokens": 300},
            stt_options={"prompt": "..."}. An argument the session sets itself is refused.
        diarize: True, or a speakers.Speakers: each transcribe() is asked who spoke, and what was said is the
            primary speaker's words by the Speakers' rules - by its defaults all of it, as written; with
            suppress_background_speaker, without what background voices said, and "" when they alone spoke. It
            goes by loudness alone: with suppress_background_speaker anyone less than half as loud as the primary
            speaker has been - the primary speaker too, speaking that much more quietly - is background, and what
            they said does not count; a stretch under 0.3 s, too short to measure, is never left out. Only the
            models of `stt` that tell speakers apart hear then (the model table's raw["diarize"]), in the order
            given; with none, the session is refused when it is made.
        before_llm: called with the messages of each call of the language model, just before it; what it returns is
            sent in their place, for that call alone - a camera's picture of this moment, added as chat() takes an
            image. Nothing it adds is kept in the conversation.
        on_error: called with the error when a call fails for good; without it the error is logged.
        early: whether the language model is called before the turn is known to be over.
        sample_rate: the rate of what read() gives, 16-bit mono PCM.
        api_key, base_url: as the three functions take them.
        **hearing: Hearing's own options (min_delay, false_interruption_timeout, aec_warmup_duration, echo, ...).
    """

    def __init__(self, *, vad: Any, stt: str | Sequence[str], llm: str, tts: str, voice: str | None = None,
                 format: str = "mp3", instructions: str | None = None,
                 tools: Sequence[Callable[..., Any]] = (), language: str | None = None,
                 keyterms: Sequence[str] | None = None, server: str | None = None,
                 on_speech_started: Callable[[], None] | None = None, on_heard: Callable[[str], None] | None = None,
                 before_llm: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
                 on_error: Callable[[Exception], None] | None = None, early: bool = True, max_tool_steps: int = 3,
                 text_transforms: Sequence[Any] = ("filter_markdown", "filter_emoji"),
                 text_pacing: bool | Pacing = False, tts_options: dict[str, Any] | None = None,
                 llm_options: dict[str, Any] | None = None, stt_options: dict[str, Any] | None = None,
                 diarize: Any = False,
                 stt_timeout_s: float = 10.0, sample_rate: int = 24000, api_key: str | None = None,
                 base_url: str | None = None, clock: Callable[[], float] = time.monotonic, **hearing: Any) -> None:
        require(format)
        self.hearing = Hearing(vad, clock=clock, **hearing)
        self.playout = Playout(sample_rate)
        self.sample_rate = sample_rate
        self.input_rate = self.hearing.sample_rate
        to = {"api_key": api_key, "base_url": base_url}
        self.conversation = Conversation(llm, system=instructions, server=server, **to)
        self._llm = llm
        self._chat = _more(llm_options, "llm_options", ("tools", "tool_choice", "stream", "server", "api_key",
                                                         "base_url"),
                           {**to, **({"server": server} if server is not None else {})})
        self._tools = {function.__name__: function for function in tools}
        self._schemas = [_tools.schema(function) for function in tools]
        self._stt = [stt] if isinstance(stt, str) else list(stt)
        self._hear = _more(stt_options, "stt_options", ("language", "keyterms", "diarize", "timeout_s", "api_key",
                                                         "base_url"),
                           {**to, "language": language, "timeout_s": stt_timeout_s})
        self._keyterms = list(keyterms) if keyterms else None
        self._takes_keyterms: set[str] = set()
        self._speakers: Any = None
        if self._keyterms or diarize:
            table = sequence_ai.models(endpoint="transcription", **{k: v for k, v in to.items() if v is not None})
            takes = {name for row in table if row.raw.get("keyterms") for name in _names(row)}
            self._takes_keyterms = takes & set(self._stt) if self._keyterms else set()
        if diarize:


            tell = [_names(row) for row in table if row.raw.get("diarize")]
            named, self._stt = self._stt, [model for model in self._stt if any(model in names for names in tell)]
            if not self._stt:
                raise InvalidRequest(
                    f"diarize needs a speech-to-text model that tells speakers apart, and of those named "
                    f"({', '.join(named)}) none does",
                    hint=f"name one of these in stt: {', '.join(sorted(short for _, short in tell))}",
                    details={"field": "stt"})
            if diarize is True:
                from .speakers import Speakers

                diarize = Speakers()
            self._speakers = diarize
        self._tts, self._format = tts, format
        self._speech = _more(tts_options, "tts_options", ("voice", "format", "stream", "api_key", "base_url"),
                             {**to, "voice": voice, "format": format})
        self._pacing = Pacing() if text_pacing is True else (text_pacing or None)
        self._on_speech_started, self._on_heard, self._on_error = on_speech_started, on_heard, on_error
        self._before_llm = before_llm
        self._transforms = tuple(text_transforms)
        self._early_on, self._max_tool_steps, self._clock = early, max_tool_steps, clock

        self._lock = threading.RLock()
        self._ears = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sequence_ai.voice.stt")
        self._reply: _Reply | None = None
        self._last: _Reply | None = None
        self._early: _Reply | None = None
        self._waiting: list[_Reply] = []
        self._early_count = 0
        self._spoke_at: float | None = None
        self._out = 0
        self._held: str | None = None
        self._playing = False
        self._closed = False



    def hear(self, pcm: bytes, far: bytes | None = None) -> None:
        """More of the microphone's audio: 16-bit mono PCM at `input_rate`, any length, as it comes. Call it steadily,
        with silence too: time passes for the session as audio does. `far` is what the loudspeaker played over the
        same time, at the same rate and length, for a session given an echo canceller (`echo=`)."""
        with self._lock:
            if self._closed:
                return
            playing = self.playout.playing
            if playing != self._playing:
                self._playing = playing
                self.hearing.reply_playing(playing)
            self._act(self.hearing.hear(pcm, far))

    def read(self, samples: int) -> bytes:
        """The loudspeaker's next `samples` samples, 16-bit mono PCM at `sample_rate`: the reply, or silence."""
        return self.playout.read(samples)

    def reply(self, instructions: str | None = None) -> None:
        """Have the language model speak a turn without waiting for a person: an opening line, a word on something
        the robot noticed. `instructions` is told to the model for this turn alone, after the conversation; the
        conversation keeps the answer and not the instructions. The turn is one as any other - before_llm, the tools,
        being spoken over - and begins after a reply that is going on."""
        with self._lock:
            if self._closed:
                return
            reply = _Reply(self, None, after=self._last, instructions=instructions)
            self._last = reply
            if self._reply is None:
                self._begin(reply)
            else:
                self._waiting.append(reply)

    def say(self, text: str, *, audio: Any = None) -> None:
        """Speak `text` as it is given, with no call of the language model: a fixed line, a word from the robot's own
        code. It is the session's turn as a reply is - kept in the conversation, behind a reply that is going on,
        dropped when a person speaks over it.

        `audio` is the line's sound, made before: what speech() returned for it, the bytes of a file in the session's
        `format`, or its samples - a numpy array of 16-bit mono PCM at the session's `sample_rate`. It is played as
        it is, with no speech(); `text` is what it says, for the conversation."""
        if audio is not None:
            audio = _given(audio, self._format)
        with self._lock:
            if self._closed:
                return
            reply = _Reply(self, None, after=self._last, say=text, audio=audio)
            self._last = reply
            if self._reply is None:
                self._begin(reply)
            else:
                self._waiting.append(reply)

    def interrupt(self) -> None:
        """Drop what the session is saying and what waits to be said, from the program: a stop button. What was heard
        stays in the conversation; a tool that has not begun does not run, and one that is running finishes. No hook
        is called for it.
"""
        with self._lock:
            if self._early is not None:
                self._early.cancelled.set()
                self._early = None
            self._interrupt()

    def _spoken(self, pieces: Any) -> Any:
        """`pieces`, the text as it is written, as it is to be spoken: through each transform in turn.
        """
        for transform in self._transforms:
            if isinstance(transform, str):
                from . import filters

                if transform not in ("filter_markdown", "filter_emoji"):
                    raise ValueError(f"no text transform is named {transform!r}: filter_markdown, filter_emoji")
                transform = getattr(filters, transform)
            pieces = transform(pieces)
        return pieces

    def close(self) -> None:
        """End the session: what is being said is dropped, and no call is begun after this."""
        with self._lock:
            self._closed = True
            for reply in (self._early, self._reply, *self._waiting):
                if reply is not None:
                    reply.cancelled.set()
            self._early = self._reply = None
            self._waiting.clear()
            self.playout.clear()
        self._ears.shutdown(wait=False, cancel_futures=True)



    def _act(self, heard: list[Heard]) -> None:
        for one in heard:
            if one.kind == SPEECH_STARTED:
                if self._spoke_at is None:
                    self._spoke_at = self._clock()
                self._tell(self._on_speech_started)
            elif one.kind == UTTERANCE:
                self._out += 1
                self._ears.submit(self._transcribe, one.audio)
            elif one.kind == TURN_ENDED and not one.text:


                self._tell(self._on_heard, "")
                self._end_held()
                self._no_words()
            elif one.kind == TURN_ENDED:
                text, self._held = " ".join(part for part in (self._held, one.text) if part), None
                if self._out:
                    self._held = text
                else:
                    self._turn_ended(text)
            elif one.kind == PAUSE:
                self.playout.pause()
            elif one.kind == RESUME:
                self.playout.resume()
            elif one.kind == INTERRUPT:
                self._interrupt()

    def _transcribe(self, audio: bytes) -> None:
        """One thing said, written as text: by the first model that answers. On the session's one hearing thread."""
        packed = io.BytesIO()
        with wave.open(packed, "wb") as out:
            out.setnchannels(1), out.setsampwidth(2), out.setframerate(self.input_rate)
            out.writeframes(audio)
        text, failed = "", None
        for model in self._stt:
            more: dict[str, Any] = {"keyterms": self._keyterms} if model in self._takes_keyterms else {}
            if self._speakers is not None:
                more["diarize"] = True
            try:
                result = sequence_ai.transcribe(model, packed.getvalue(), **self._hear, **more)

                text = (self._speakers.heard(audio, self.input_rate, result) if self._speakers is not None
                        else result.text) or ""
                failed = None
                break
            except SequencesError as exc:
                failed = exc
                _log.warning("%s could not hear what was said: %s", model, exc)
        text = text.strip()
        if failed is not None:
            self._failed(failed)
        self._tell(self._on_heard, text)
        with self._lock:
            if self._closed:
                return
            self._out -= 1
            heard = self.hearing.transcript(text)
            self._act([one for one in heard if one.kind != TURN_ENDED])
            if text:
                self._answer_early()
            self._act([one for one in heard if one.kind == TURN_ENDED])
            self._end_held()
            if not text:
                self._no_words()

    def _no_words(self) -> None:
        """Something heard was no words. If no turn is open - nothing said in it so far, nothing still being written
        as text, no one speaking - when the person began and the early calls made are forgotten: the next thing they
        say begins a turn of its own. LiveKit forgets them only when a turn is answered (audio_recognition.py:1253,
        agent_activity.py:2059), so there a cough keeps its time, and a sentence said ten seconds after it gets no
        early call.
        """
        if self._held is None and not self._out and not self.hearing.turn_text and not self.hearing.speaking:
            self._spoke_at, self._early_count = None, 0

    def _end_held(self) -> None:
        """A turn that waited for text still on its way is over once none is, nothing was added to it and no one is
        speaking."""
        if self._held is not None and not self._out and not self.hearing.turn_text and not self.hearing.speaking:
            text, self._held = self._held, None
            self._turn_ended(text)

    def _answer_early(self) -> None:
        """Begin an answer to the turn so far, before the turn is known to be over; the one begun before it, if any,
        is dropped.
"""
        if not self._early_on or self._reply is not None:
            return
        if self._early is not None:
            self._early.cancelled.set()
            self._early = None
        text = " ".join(part for part in (self._held, self.hearing.turn_text) if part)
        if not text or self._early_count >= _EARLY_MAX:
            return
        if self._spoke_at is not None and self._clock() - self._spoke_at > _EARLY_MAX_SPEECH_S:
            return
        self._early_count += 1
        self._early = _Reply(self, text, after=self._last)

    def _turn_ended(self, text: str) -> None:
        """The person is done: the answer begun early is the reply if it answers all they said, else it is dropped and
        one is begun now."""
        early, self._early = self._early, None
        self._early_count, self._spoke_at = 0, None
        if self._reply is not None:
            self._interrupt()
        if early is not None and early.text == text and not early.cancelled.is_set():
            reply = early
        else:
            if early is not None:
                early.cancelled.set()
            reply = _Reply(self, text, after=self._last)
        self._last = reply
        self._begin(reply)

    def _begin(self, reply: _Reply) -> None:
        """`reply` is the one being made now: it may speak, and use its tools."""
        self._reply = reply
        self.playout.clear()
        self.hearing.reply_started()
        reply.allowed.set()

    def _interrupt(self) -> None:
        """The person's words dropped the reply: what is left of its audio is not played, and it begins nothing more.
        Replies of the session's own that waited behind it are dropped with it.
        
"""
        for waiting in self._waiting:
            waiting.cancelled.set()
        self._waiting.clear()
        reply, self._reply = self._reply, None
        if reply is None:
            return
        reply.cancelled.set()
        reply.heard_s = self.playout.clear()
        self._playing = False
        self._act(self.hearing.reply_done())

    def _over(self, reply: _Reply) -> None:
        """`reply` ended by itself: all of it was played."""
        with self._lock:
            if self._reply is reply:
                self._reply = None
                self._playing = False
                self._act(self.hearing.reply_done())
                if self._waiting and self._reply is None:
                    self._begin(self._waiting.pop(0))

    def _tell(self, hook: Callable[..., None] | None, *said: Any) -> None:
        if hook is not None:
            try:
                hook(*said)
            except Exception:
                _log.exception("a voice session's hook raised")

    def _failed(self, exc: Exception) -> None:
        if self._on_error is None:
            _log.error("a voice session's call failed: %s", exc)
        else:
            self._tell(self._on_error, exc)


class _Reply:
    """One answer of the language model to what a person said, on two threads of its own: one calls the model and
    runs its tools, one speaks. It may be begun before the person's turn is known to be over; until `allowed` is set
    it speaks nothing, runs no tool and writes nothing into the conversation."""

    def __init__(self, session: Session, text: str | None, *, after: _Reply | None,
                 instructions: str | None = None, say: str | None = None,
                 audio: tuple[list[bytes], str] | None = None) -> None:
        self.text = text
        self._instructions = instructions
        self._words = say
        self._audio = audio
        self._step = 0
        self._raw = ""
        self._committed = text is None
        self.allowed = threading.Event()
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.heard_s: float | None = None
        self._session, self._after = session, after

        self._sentences: queue.Queue[tuple[int, str, Any] | None] = queue.Queue()


        self._begun: list[list[Any]] = []
        self._said = threading.Event()
        threading.Thread(target=self._run, name="sequence_ai.voice.reply", daemon=True).start()

    def _wait(self, event: threading.Event) -> bool:
        """Wait for `event`; False if the reply was dropped first."""
        while not event.wait(0.02):
            if self.cancelled.is_set():
                return False
        return not self.cancelled.is_set()

    def _pieces(self, stream: Any) -> Any:
        """The model's text as it writes it, kept as written (`_raw`); over when the reply is dropped."""
        for piece in stream:
            if self.cancelled.is_set():
                return
            self._raw += piece
            yield piece

    def _cut(self, pieces: Any) -> Any:
        """`pieces` as the sentences to speak: through the session's text transforms, then cut where sentences end.
        """
        cut = Sentences()
        for piece in self._session._spoken(pieces):
            yield from cut.push(piece)
        yield from cut.flush()

    def _commit(self) -> None:
        """The person's words into the conversation, once: from the moment this is their turn's reply."""
        with self._session._lock:
            if not self._committed:
                self._session.conversation.messages.append({"role": "user", "content": self.text})
                self._committed = True

    def _dropped(self) -> None:
        """The reply was dropped before it was over. One that had not been let speak leaves nothing; one that had
        leaves the person's turn and what was heard of this call's answer."""
        if self.allowed.is_set():
            self._commit()
            with self._session._lock:
                self._keep_what_was_heard()

    def _run(self) -> None:
        session = self._session
        speaker = threading.Thread(target=self._speak, name="sequence_ai.voice.speech", daemon=True)
        speaker.start()
        try:
            if self._after is not None and not self._wait(self._after.done):
                return
            if self._words is not None:
                self._raw = self._words
                if self._audio is not None:
                    self._sentences.put((0, "".join(session._spoken(iter([self._words]))).strip(), self._audio))
                for sentence in () if self._audio is not None else self._cut(iter([self._words])):
                    self._sentences.put((0, sentence, None))
                self._sentences.put(None)
                if self._wait(self.allowed) and self._wait(self._said) and self._played_out():
                    with session._lock:
                        session.conversation.messages.append({"role": "assistant", "content": self._words})
                else:
                    self._dropped()
                return
            with session._lock:
                messages = list(session.conversation.messages)
            if self.text is not None:
                messages.append({"role": "user", "content": self.text})
            if self._instructions:
                messages.append({"role": "system", "content": self._instructions})
            for step in range(session._max_tool_steps + 1):
                self._step, self._raw = step, ""


                last = {"tool_choice": "none"} if session._schemas and step == session._max_tool_steps else {}
                if session._before_llm is not None:
                    messages = session._before_llm(copy.deepcopy(messages))
                stream = chat(session._llm, messages, tools=session._schemas or None, stream=True, **session._chat,
                              **last)
                try:
                    for sentence in self._cut(self._pieces(stream)):
                        self._sentences.put((step, sentence, None))
                finally:
                    stream.close()
                if self.cancelled.is_set() or not self._wait(self.allowed):
                    self._dropped()
                    return
                result = stream.result
                self._commit()
                if not result.tool_calls:
                    self._sentences.put(None)
                    if self._wait(self._said) and self._played_out():
                        with session._lock:
                            session.conversation._record(result)
                    else:
                        self._dropped()
                    return
                if self.cancelled.is_set():
                    self._dropped()
                    return
                with session._lock:
                    session.conversation._record(result)
                for call in result.tool_calls:
                    function = session._tools.get(call["function"]["name"])
                    out = (_tools.call(function, call["function"].get("arguments")) if function is not None
                           else f"there is no tool named {call['function']['name']}")
                    with session._lock:
                        session.conversation.tool_result(call["id"], out)
                if self.cancelled.is_set():
                    return
                with session._lock:
                    messages = list(session.conversation.messages)
        except Exception as exc:
            session._failed(exc)
        finally:
            self._sentences.put(None)
            self.cancelled.is_set() or self._wait(self._said)
            if self.allowed.is_set():
                session._over(self)
            self.done.set()

    def _played_out(self) -> bool:
        """Wait until all the audio written has been read; False if the reply was dropped first."""
        while not self._session.playout.wait_empty(0.02):
            if self.cancelled.is_set():
                return False
        return not self.cancelled.is_set()

    def _keep_what_was_heard(self) -> None:
        """An interrupted reply stays in the conversation up to where its sound stopped: the sentences heard to their
        end, and of the one it stopped in, the words heard (sentences.heard). None of it heard, nothing is kept.
        
"""
        heard_s = self.heard_s or 0.0
        kept: list[str] = []
        for began, sentence, seconds, cut, step in self._begun:
            if step != self._step:
                continue
            if began >= heard_s:
                break
            if seconds is not None and heard_s >= began + seconds:
                kept.append(sentence)
                continue

            kept.append(words_heard(sentence, min(heard_s - began, cut if cut is not None else heard_s), seconds))
            if cut is None or heard_s < began + cut:
                break
        heard = self._as_written(" ".join(part for part in kept if part))
        if heard:
            self._session.conversation.messages.append({"role": "assistant", "content": heard})

    def _as_written(self, heard: str) -> str:
        """`heard`, words of what was spoken, as the model wrote them: the start of its own text that speaks as that
        many words. With no text transforms the two are the same.
"""
        session, count = self._session, len(heard.split())
        if not session._transforms or not count:
            return heard
        for word in re.finditer(r"\S+", self._raw):
            written = self._raw[:word.end()]
            if len("".join(session._spoken(iter([written]))).split()) >= count:
                return written
        return self._raw

    def _due(self, pacing: Pacing) -> bool:
        """Whether more of this reply may be sent to be spoken now. Read under the session's lock, as an interruption
        is made under it: a playout just emptied by one is not little left to play."""
        session = self._session
        with session._lock:
            return not self.cancelled.is_set() and pacing.due(session.playout.remaining, session.playout.held)

    def _speak(self) -> None:
        """Each sentence, in order, one speech(stream=True), its audio written to the playout as it is made - from the
        moment the reply may speak."""
        session = self._session
        try:
            if not self._wait(self.allowed):
                return
            written, spoke, ahead = 0.0, None, None
            pacing = session._pacing
            while not self.cancelled.is_set():
                if ahead is not None:
                    item, ahead = ahead[0], None
                else:
                    try:
                        item = self._sentences.get(timeout=0.02)
                    except queue.Empty:
                        continue
                if item is None:
                    return
                step, sentence, audio = item
                if pacing is not None and audio is None and spoke == step:


                    while not self._due(pacing):
                        if self.cancelled.wait(0.02):
                            return
                    batch = [sentence]
                    while not pacing.full(batch):
                        try:
                            more = self._sentences.get_nowait()
                        except queue.Empty:
                            break
                        if more is None or more[0] != step or more[2] is not None:
                            ahead = (more,)
                            break
                        batch.append(more[1])
                    sentence = " ".join(batch)
                spoke = step
                began = written
                self._begun.append([began, sentence, None, None, step])
                stream = None
                try:
                    if audio is None:
                        stream = sequence_ai.speech(session._tts, sentence, stream=True, **session._speech)
                        pieces, made_as = stream, session._format
                    else:
                        pieces, made_as = audio
                    for pcm in decode(pieces, format=made_as, sample_rate=session.sample_rate):
                        with session._lock:
                            if self.cancelled.is_set():
                                return
                            session.playout.write(pcm)
                        written += len(pcm) / (2 * session.sample_rate)
                    self._begun[-1][2] = written - began
                except SequencesError as exc:
                    if written == began:
                        self._begun.pop()
                    else:
                        self._begun[-1][3] = written - began
                    session._failed(exc)
                finally:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        close()
        finally:
            self._said.set()
