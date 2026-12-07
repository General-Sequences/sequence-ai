"""
Correlation id — one value threads a call through sdk → gateway → worker, so "what happened to that
call" is one grep instead of three log stores and a stopwatch. {from general-sequences obs.py}
"""
from __future__ import annotations

import re
import uuid



HEADER = "X-Seq-Request-Id"

_UNSAFE = re.compile(r"\s+")
_BREAK = re.compile(r"\r\n|\r|\n")
_SPACE = re.compile(r"\s")
_ESCAPED = re.compile(r"\\(.)|_")


FIELD_MAX = 200


TEXT_MAX = 4000


def new_rid() -> str:
    """Short (read off a terminal, quoted in bug reports) + random (gateway instances don't
    coordinate, so it must not collide)."""
    return "r-" + uuid.uuid4().hex[:8]


def clean(v: object, limit: int = FIELD_MAX) -> str:
    """Collapse whitespace and cap length. A value with a space would split into two log fields and
    let anything user-supplied forge keys into the line; 200 chars keeps a real error readable."""
    s = _UNSAFE.sub("_", str(v))
    return s if len(s) <= limit else s[:limit - 3] + "..."


def clean_text(v: object, limit: int = TEXT_MAX) -> str:
    """A long text - an error with its traceback - as one log field that reads back as it was (unescape_text): a
    backslash written `\\\\`, an underscore `\\_`, a line break `\\n`, every other whitespace character `_` (read
    back as a space, so a traceback keeps its indentation), cut at `limit`. It holds no whitespace, so like clean() it
    can neither split the line nor forge a field into it.

    WHY escaped and not collapsed: clean() writes a traceback's line breaks and spaces both as `_`, and a reader that
    turns `_` back into spaces breaks every name with one in it (infer_chunk); a traceback is read for those names."""
    s = "\\n".join(_SPACE.sub("_", line.replace("\\", "\\\\").replace("_", "\\_")) for line in _BREAK.split(str(v)))
    if len(s) <= limit:
        return s
    s = s[:limit - 3]
    if (len(s) - len(s.rstrip("\\"))) % 2:
        s = s[:-1]
    return s + "..."


def unescape_text(s: str) -> str:
    """clean_text's field as the text it was: `\\n` a line break, `\\\\` a backslash, `\\_` an underscore, `_` a
    space; any other backslash as written. One pass, left to right."""
    def one(m: re.Match) -> str:
        if m.group(1) is None:
            return " "
        return {"n": "\n", "\\": "\\", "_": "_"}.get(m.group(1), m.group(0))

    return _ESCAPED.sub(one, s)
