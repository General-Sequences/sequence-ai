"""
Contract 3 — a worker's lease, and the cold-start answer of a connect (control plane).

A connect's own body and answer are not here: the gateway reads the one by its model
and sequence-ai sends and reads a dict, and the classes kept here matched neither - no `session`, which it requires - and
were read by nothing. A lease is read by the worker's bootstrap (contract/accounts.py). The cold-start fallback is a
defined wire body, not an HTTP header alone — a 503 returns `WarmingError` (contract/errors.py), so `503 + Retry-After`
and the warming ETA are typed and checkable.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


from sequence_ai.base.contract.errors import WarmingError

__all__ = ["Lease", "WarmingError"]


class Lease(BaseModel):
    """A time-boxed grant of the direct coordinates. Renewed before `expires_at`; `epoch` is the
    worker/secret generation — a client holding a stale epoch against a new worker gets 401 and must
    re-connect."""

    model_config = ConfigDict(extra="forbid")

    ttl_s: int
    expires_at: datetime
    epoch: int = Field(..., description="Worker/secret generation counter; rolls on worker change")
