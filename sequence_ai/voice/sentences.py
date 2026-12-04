"""A reply cut into sentences as the language model writes it, so each can be spoken while the next is still written.

In one sentence: the model's text, a piece at a time (Sentences.push) → the text so far is split where a sentence
ends, by rule → every sentence but the last, which may not be whole yet, is handed out → Sentences.flush() hands out
what is left when the reply is over.
WHY by rule and not by a model: the split runs on every piece of a streamed reply, on the robot's computer, and a
sentence spoken a fraction early or late is heard as the same speech.

Adapted from livekit/agents livekit-agents/livekit/agents/tokenize/_basic_sent.py (Apache-2.0): split_sentences,
lines 5-79, as it is; and from livekit-agents/livekit/agents/tokenize/token_stream.py, BufferedTokenStream.push_text
and flush, lines 35-91, here without its channel and its segment ids: push() and flush() return the sentences.
Copyright 2023 LiveKit, Inc. The defaults are LiveKit 1.6.0's (tokenize/basic.py:38-41).

heard() says how much of a sentence a person had heard when its sound stopped, after
livekit-agents/livekit/agents/voice/transcription/synchronizer.py: a sentence is spoken at its syllables over its
seconds (lines 260-267), at 3.83 syllables a second while its length is not known (line 21), and each word counts as
heard from the middle of its own time (lines 344-380: half of its delay is waited before the word is handed on and
half after). Not LiveKit's there: a word's syllables are counted as its groups of vowels, where LiveKit hyphenates
the word with Liang's patterns for English (tokenize/_basic_hyphenator.py, a table of some five hundred lines); and
the rate is each sentence's own, where LiveKit's is one reply's.




"""

from __future__ import annotations

import re

__all__ = ["Sentences", "split_sentences", "heard"]

STANDARD_SPEECH_RATE = 3.83


def heard(sentence: str, elapsed_s: float, duration_s: float | None = None) -> str:
    """The words of `sentence` a person had heard `elapsed_s` seconds into its sound, which lasts `duration_s` in all -
    None while that is not known. A word is heard from the middle of its time on."""
    words = sentence.split()
    syllables = [len(re.findall(r"[aeiouy]+", word.lower())) or 1 for word in words]
    speed = sum(syllables) / duration_s if duration_s else STANDARD_SPEECH_RATE
    at, kept = 0.0, []
    for word, count in zip(words, syllables):
        takes = count / speed
        if at + takes / 2 > elapsed_s:
            break
        kept.append(word)
        at += takes
    return " ".join(kept)


def split_sentences(text: str, min_sentence_len: int = 20) -> list[tuple[str, int, int]]:
    """`text` as (sentence, where it starts, where it ends), a sentence shorter than `min_sentence_len` joined to the
    next. The text may not contain "<prd>" or "<stop>". Rule based, after https://stackoverflow.com/a/31505798."""
    alphabets = r"([A-Za-z])"
    prefixes = r"(Mr|St|Mrs|Ms|Dr)[.]"
    suffixes = r"(Inc|Ltd|Jr|Sr|Co)"
    starters = (r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s"
                r"|This\s|Wherever)")
    acronyms = r"([A-Z][.][A-Z][.](?:[A-Z][.])?)"
    websites = r"[.](com|net|org|io|gov|edu|me)"
    digits = r"([0-9])"
    multiple_dots = r"\.{2,}"

    text = text.replace("\n", " ")
    text = re.sub(prefixes, "\\1<prd>", text)
    text = re.sub(websites, "<prd>\\1", text)
    text = re.sub(digits + "[.]" + digits, "\\1<prd>\\2", text)
    text = re.sub(multiple_dots, lambda match: "<prd>" * len(match.group(0)), text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + alphabets + "[.] ", " \\1<prd> ", text)
    text = re.sub(acronyms + " " + starters, "\\1<stop> \\2", text)
    text = re.sub(alphabets + "[.]" + alphabets + "[.]" + alphabets + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(alphabets + "[.]" + alphabets + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(r" " + suffixes + "[.] " + starters, " \\1<stop> \\2", text)
    text = re.sub(r" " + suffixes + "[.]", " \\1<prd>", text)
    text = re.sub(r" " + alphabets + "[.]", " \\1<prd>", text)



    text = re.sub(r"([.!?\u3002\uff01\uff1f])([\"”])", "\\1\\2<stop>", text)
    text = re.sub(r"([.!?\u3002\uff01\uff1f])(?![\"”])", "\\1<stop>", text)
    text = text.replace("<prd>", ".")

    parts = text.split("<stop>")
    text = text.replace("<stop>", "")
    sentences: list[tuple[str, int, int]] = []
    buff, start, end = "", 0, 0
    for part in parts:
        sentence = part.strip()
        if not sentence:
            continue
        buff += " " + sentence
        end += len(part)
        if len(buff) > min_sentence_len:
            sentences.append((buff[1:], start, end))
            start, buff = end, ""
    if buff:
        sentences.append((buff[1:], start, len(text) - 1))
    return sentences


class Sentences:
    """A streamed text's sentences. push() takes the next piece and returns the sentences now known to be whole;
    flush() returns the rest."""

    def __init__(self, *, min_sentence_len: int = 20, context_len: int = 10) -> None:
        self._min_len, self._context_len = min_sentence_len, context_len
        self._in = ""
        self._out = ""

    def push(self, text: str) -> list[str]:
        self._in += text
        if len(self._in) < self._context_len:
            return []
        whole: list[str] = []
        while True:
            found = split_sentences(self._in, self._min_len)
            if len(found) <= 1:
                break
            sentence, _, end = found[0]
            self._out += (" " if self._out else "") + sentence
            if len(self._out) >= self._min_len:
                whole.append(self._out)
                self._out = ""
            self._in = self._in[end:]
        return whole

    def flush(self) -> list[str]:
        found = split_sentences(self._in, self._min_len) if self._in else []
        if found:
            self._out += (" " if self._out else "") + " ".join(sentence for sentence, _, _ in found)
        rest, self._in, self._out = self._out, "", ""
        return [rest] if rest.strip() else []
