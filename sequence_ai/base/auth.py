"""
Bearer-token auth helpers — one implementation of the direct-connect / internal secret check.

Three consumers, one rule: the container's inbound guard on a directly-exposed pod's /act, the
gateway's issuance of that secret and its check of a worker's own reports, and the worker's emit() which
builds the outbound header. compare_digest, not `==`, everywhere — a wrong secret must
not be recoverable from response timing.
"""
from __future__ import annotations

import hmac

from sequence_ai.base.contract.headers import AUTH_SCHEME


def bearer(secret: str) -> str:
    """The `Authorization` header value carrying `secret` (`"Bearer <secret>"`)."""
    return f"{AUTH_SCHEME} {secret}"


def verify(header_value: str | None, secret: str) -> bool:
    """Constant-time check that an incoming `Authorization` header carries `secret`.

    `compare_digest`, not `==`, so a wrong secret cannot be recovered from response timing. A missing
    header compares against the expected value and fails, without a length-based early-out.
    """
    return hmac.compare_digest(header_value or "", bearer(secret))


def parse_bearer(header_value: str | None) -> str | None:
    """The token from a `Bearer <token>` header, or None if the scheme prefix is absent."""
    prefix = AUTH_SCHEME + " "
    if header_value and header_value.startswith(prefix):
        return header_value[len(prefix):]
    return None
