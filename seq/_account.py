"""
The headers every `seq` gateway call carries: the key - SEQUENCES_API_KEY, the one credential there is - and which
sequence-ai asks.

No call sends an account header: every command acts for the key's own account, and the gateway reads none.

WHY the User-Agent: the gateway reads the sequence-ai version from it and answers one older than the oldest it serves
with what to install; " (seq)" tells the CLI apart from the SDK's own transport, which sends the bare name.
"""
from __future__ import annotations

from sequence_ai._core.transport import _version


def user_agent() -> str:
    """This sequence-ai as the CLI says it: `sequence-ai-python/<version> (seq)`."""
    return f"sequence-ai-python/{_version()} (seq)"


def auth_headers(key: str) -> dict:
    """The key as a bearer token, and the User-Agent saying which sequence-ai asks (user_agent)."""
    return {"Authorization": f"Bearer {key}", "User-Agent": user_agent()}


def credential(api_key: str | None = None) -> str:
    """What a call is sent with: the key given, else $SEQUENCES_API_KEY; with neither it is refused before anything is
    sent. The key is the only credential: there is no sign-in to fall back to."""
    from sequence_ai._core.transport import account_key
    from seq.errors import no_api_key


    key = account_key(api_key)
    if not key:
        raise no_api_key()
    return key
