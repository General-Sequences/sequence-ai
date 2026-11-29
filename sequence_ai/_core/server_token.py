"""The token a policy server of your own asks its robots for, as both sides read it: the server's `sequence serve` and
serve(), and the robot's connect(), check and network.record, so $SEQ_SERVE_TOKEN set on each is the one they share.
"""
from __future__ import annotations

import os
from typing import Optional

TOKEN_ENV = "SEQ_SERVE_TOKEN"


def token_of(given: Optional[str]) -> Optional[str]:
    """`given`, or $SEQ_SERVE_TOKEN where it is None; None for none at all - the environment empty, or `given` "".

    On the robot's side it is sent to a server's address alone, over the connection connect() checks as the stream's,
    and never to the platform, whose names take an api_key.
 
"""
    return (os.environ.get(TOKEN_ENV) if given is None else given) or None


def asked_for(given: Optional[str]) -> str:
    """What one refused for its token is told: it gave none, or - `given` - another than the server's."""
    return f"it asks for {'another' if given else 'its'} token, the one it printed as it started or was given"
