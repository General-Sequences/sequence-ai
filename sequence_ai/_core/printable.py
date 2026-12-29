"""What a terminal may be handed of a text a policy, a build or a machine wrote, and a shell of a name in a command that
somebody is told to type."""
from __future__ import annotations

import re
import shlex
from typing import Any, Callable




_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """`text` with those left out."""
    return _CONTROL.sub("", text)


def printed(say: Callable[[str], Any]) -> Callable[[str], Any]:
    """`say`, handed each line as a terminal may be."""
    return lambda line: say(printable(line))


def shell_word(value: object) -> str:
    """`value` as one word of a command that is said to be typed: itself, or in quotes where a shell would make more of it.
    Whoever recorded a dataset, trained a checkpoint or wrote an arm named what is in it, and `$(...)` in a name that is
    pasted runs."""
    return shlex.quote(printable(str(value)))
