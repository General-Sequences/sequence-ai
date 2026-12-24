"""What a terminal may be handed of a text a policy, a build or a machine wrote."""
from __future__ import annotations

import re




_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """`text` with those left out."""
    return _CONTROL.sub("", text)
