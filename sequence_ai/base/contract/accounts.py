"""
Contract 6 — accounts / secret / billing wire types.

Secret-leak rule, mechanically checkable (goal 15). Two kinds of secret:
  (a) platform-minted — `direct_secret`, TLS private key. May appear in the DOWN direction only:
      a connect's answer, BootstrapResponse.direct_secret + tls_key.
  (b) user Secret-Manager values. May appear in the WRITE direction only:
      SecretCreateRequest.env, BootstrapResponse.env (injected into the worker subprocess).
These four fields are the entire allow-list for carrying a plaintext secret value. Everything returned
to a client or written to a report/log (SecretRef, SecretInfo, eval report, /act response) exposes only names / env_keys — never a value-bearing field.
"""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from sequence_ai.base.contract.connect import Lease

__all__ = [
    "SecretRef",
    "SecretCreateRequest",
    "SecretInfo",
    "BootstrapResponse",
]


class SecretRef(BaseModel):
    """A by-name reference to a secret (PolicySpec.secrets / BenchmarkSpec.secrets). Name only — the
    platform keeps the value and injects it when a worker starts. Never carries a value."""

    model_config = ConfigDict(extra="forbid")

    name: str


class SecretCreateRequest(BaseModel):
    """POST /v1/secrets — one name = one group of env values (e.g. planner = {PLANNER_API_KEY}).
    `env` carries plaintext values; this is the WRITE-direction allow-list field (goal 15)."""



    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    env: dict[str, str] = Field(..., description="ENV_KEY → value; write-only, never echoed back")


class SecretInfo(BaseModel):
    """GET /v1/secrets element — metadata only, NO values. Exposes `env_keys`, not `env`."""





    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    env_keys: list[str] = Field(..., description="The env var names in this secret — values withheld")
    created_at: datetime
    last_used_at: datetime | None = None


class BootstrapResponse(BaseModel):
    """What a worker receives when it starts — everything it needs to serve direct TLS `/act`. `direct_secret` + `tls_key` are DOWN-direction platform secrets; `env` is the
    WRITE-direction injection of the policy's declared user secrets into its subprocess (goal 15)."""





    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    direct_secret: str = Field(..., repr=False, description="Platform-minted bearer the worker's guard checks")
    tls_key: str = Field(..., repr=False, description="Self-signed TLS private key (down-direction platform secret)")
    tls_cert: str = Field(..., description="Self-signed TLS certificate (public)")
    env: dict[str, str] = Field(..., repr=False, description="Policy's user secrets, expanded ENV_KEY → value")

    weights_uri: str | None = None
    lease: Lease
