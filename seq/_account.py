"""
The headers every `seq` gateway call carries: the key - SEQUENCES_API_KEY, the one credential there is - and which
sequence-ai asks.

No call sends an account header: every command acts for the key's own account, the only one there is since
organizations were removed, and the gateway reads none.

WHY the User-Agent: the gateway answers a sequence-ai older than the oldest it serves with what to install, before any
route runs - it reads `sequence-ai-python/X.Y.Z` from this header - and every
`seq` command reached it saying only httpx's own `python-httpx/0.28.1`: whatever version sent them, they passed that
check, and the platform's log could not tell them from a user's own script. " (seq)" tells the CLI apart from the SDK's
own transport, which says the bare name (sequence_ai/_core/transport.py); the gateway reads the version either way.



"""
from __future__ import annotations

from sequence_ai._core.transport import _version


def user_agent() -> str:
    """This sequence-ai as the CLI says it: `sequence-ai-python/<version> (seq)`."""
    return f"sequence-ai-python/{_version()} (seq)"


def public_headers() -> dict:
    """What a call no one signs carries: which sequence-ai asks."""
    return {"User-Agent": user_agent()}


def auth_headers(key: str) -> dict:
    """The key as a bearer token, and the User-Agent saying which sequence-ai asks (user_agent)."""
    return {"Authorization": f"Bearer {key}", "User-Agent": user_agent()}


def credential(api_key: str | None = None) -> str:
    """What a call is sent with: the key given, else $SEQUENCES_API_KEY; with neither it is refused before anything is
    sent. The key is all there is: the sign-in the platform's own calls fell back to went with `sequence login`, and
    with it the platform it was kept for (the base_url this took) and the calls that took the sign-in alone (person=).
    
"""
    from sequence_ai._core.transport import account_key
    from seq.errors import no_api_key


    key = account_key(api_key)
    if not key:
        raise no_api_key()
    return key
