"""What a model writes, made fit to be spoken: its markdown marks and its emoji taken out of the text on its way to
a voice, as the text comes.

In one sentence: a model's reply, piece by piece as it is written (an iterable of strings) → filter_markdown holds
back what may still be the first half of a mark - an asterisk waiting for its pair, a link's bracket, a line not yet
ended - and gives the rest with its marks gone: a heading's hashes, a list's dash, a quote's angle, the asterisks and
underscores of bold and italic, a code span's backticks, a link down to its words, struck-out text and its tildes
together → filter_emoji takes the emoji out of each piece → what is left is what a voice reads aloud.
WHY: a voice reads "**fourteen**" as "asterisk asterisk fourteen", or stumbles; a model asked to answer plainly still
writes a list now and then.
WHY pieces in and pieces out: the reply is spoken while it is still being written; a filter that waited for all of it
would hold the first word back until the last was there. Each is a plain generator: iterate it where the text is read.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/transcription/filters.py (Apache-2.0) - LiveKit Agents
1.6.0, Copyright 2023 LiveKit, Inc.: its patterns (lines 4-36), filter_markdown with has_incomplete_pattern and
process_complete_text (lines 39-131), EMOJI_PATTERN (lines 134-145) and filter_emoji (lines 148-155), each as it
stands there. Changed in one thing: LiveKit's two are asynchronous generators over an asynchronous iterable, these are
plain ones over a plain iterable - the text here is read on a thread, not on an event loop.


"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

LINE_PATTERNS = [

    (re.compile(r"^#{1,6}\s+", re.MULTILINE), ""),

    (re.compile(r"^\s*[-+*]\s+", re.MULTILINE), ""),

    (re.compile(r"^\s*>\s+", re.MULTILINE), ""),
]

INLINE_PATTERNS = [

    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),

    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),

    (re.compile(r"(?<![\w*])\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*(?![\w*])"), r"\1"),

    (re.compile(r"(?<![\w*])\*(?!\s|\*)([^*\n]+?)(?<!\s)\*(?![\w*])"), r"\1"),

    (re.compile(r"(?<!\w)__([^_]+?)__(?!\w)"), r"\1"),

    (re.compile(r"(?<!\w)_([^_]+?)_(?!\w)"), r"\1"),

    (re.compile(r"`{3,4}[\S]*"), ""),

    (re.compile(r"`([^`]+?)`"), r"\1"),

    (re.compile(r"~~(?!\s)([^~]*?)(?<!\s)~~"), ""),
]


INLINE_SPLIT_TOKENS = " ,.?!;\uff0c\u3002\uff1f\uff01\uff1b"

COMPLETE_LINKS_PATTERN = re.compile(r"\[[^\]]*\]\([^)]*\)")
COMPLETE_IMAGES_PATTERN = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _has_incomplete_pattern(buffer: str) -> bool:
    """Whether the text may hold the first half of a mark whose second half is still to come."""
    if buffer.endswith(("#", "-", "+", "*", ">", "!", "`", "~", " ")):
        return True


    double_asterisks = buffer.count("**")
    if double_asterisks % 2 == 1:
        return True

    single_asterisks = buffer.count("*") - (double_asterisks * 2)
    if single_asterisks % 2 == 1:
        return True


    double_underscores = buffer.count("__")
    if double_underscores % 2 == 1:
        return True
    single_underscores = buffer.count("_") - (double_underscores * 2)
    if single_underscores % 2 == 1:
        return True


    backticks = buffer.count("`")
    if backticks % 2 == 1:
        return True


    double_tildes = buffer.count("~~")
    if double_tildes % 2 == 1:
        return True


    open_brackets = buffer.count("[")
    complete_links = len(COMPLETE_LINKS_PATTERN.findall(buffer))
    complete_images = len(COMPLETE_IMAGES_PATTERN.findall(buffer))

    remaining_brackets = open_brackets - complete_links - complete_images
    if remaining_brackets > 0:
        return True

    return False


def _process_complete_text(text: str, is_newline: bool = False) -> str:
    """The text with its marks gone; a line's own marks (heading, list, quote) only where it begins a line."""
    if is_newline:
        for pattern, replacement in LINE_PATTERNS:
            text = pattern.sub(replacement, text)

    for pattern, replacement in INLINE_PATTERNS:
        text = pattern.sub(replacement, text)

    return text


def filter_markdown(text: Iterable[str]) -> Iterator[str]:
    """The text's pieces with their markdown marks taken out. What may still be half a mark is held until the rest of
    it comes, or the text ends; whole lines go as soon as their end is seen."""
    buffer = ""
    buffer_is_newline = True

    for chunk in text:
        buffer += chunk

        if "\n" in buffer:
            lines = buffer.split("\n")
            buffer = lines[-1]

            for i, line in enumerate(lines[:-1]):
                is_newline = buffer_is_newline if i == 0 else True
                processed_line = _process_complete_text(line, is_newline=is_newline)
                yield processed_line + "\n"

            buffer_is_newline = True
            continue


        last_split_pos = 0
        for token in INLINE_SPLIT_TOKENS:
            last_split_pos = max(last_split_pos, buffer.rfind(token, last_split_pos))
            if last_split_pos >= len(buffer) - 1:
                break

        if last_split_pos >= 1:
            processable = buffer[:last_split_pos]
            rest = buffer[last_split_pos:]
            if not _has_incomplete_pattern(processable):
                yield _process_complete_text(processable, is_newline=buffer_is_newline)
                buffer = rest
                buffer_is_newline = False

    if buffer:
        yield _process_complete_text(buffer, is_newline=buffer_is_newline)



EMOJI_PATTERN = re.compile(
    r"[\U0001F000-\U0001FBFF]"
    r"|[\U00002600-\U000026FF]"
    r"|[\U00002700-\U000027BF]"
    r"|[\U00002B00-\U00002BFF]"
    r"|[\U0000FE00-\U0000FE0F]"
    r"|\U0000200D"
    r"|\U000020E3"
    r"+",
    re.UNICODE,
)


def filter_emoji(text: Iterable[str]) -> Iterator[str]:
    """The text's pieces with their emoji taken out, each piece as it comes."""
    for chunk in text:
        yield EMOJI_PATTERN.sub("", chunk)
