"""
Shared transport status taxonomy — the infrastructure outcomes all three sides must speak the same
way, so a caller can tell "retry in 2 min" from "stop and page someone" from "your payload is wrong".
"""
from __future__ import annotations


class TransportUnavailable(RuntimeError):
    """Endpoint unreachable / not configured / worker failed → 503. Retrying is meaningful (says
    "this upstream is down now", not "we are broken")."""


class TransportWarming(RuntimeError):
    """Model loading, not ready yet → 503 + Retry-After. Distinct from Unavailable: it WILL succeed
    shortly and the only useful action is to wait `eta_s`."""

    def __init__(self, message: str, eta_s: float) -> None:
        super().__init__(message)
        self.eta_s = eta_s


class TransportRejected(RuntimeError):
    """The worker ran and refused the payload → 400, not 503. Never mislabel as a crash — a caller
    must not retry a request that can never succeed."""


class TransportOverloaded(RuntimeError):
    """The admission queue is full → 429 + Retry-After. Refuse here rather than pile onto the worker
    (an unbounded pile starves /ping and turns one burst into a 503-storm)."""

    def __init__(self, message: str, retry_after_s: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
