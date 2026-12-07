"""
Shared error wire types: one definition for every non-2xx response the platform sends.

Every error the gateway or a worker returns is an `ErrorBody`. `ERRORS` is the single table that
gives each `ErrorCode` its HTTP status, whether a retry can help, the SDK exception it becomes and
the `seq` CLI exit code. The gateway and the worker harness import it; the SDK, which cannot import
this package on a robot, carries a generated copy that a test compares against `ErrorCodes.json`.
That is what makes the same situation surface the same way at every entry point.


Distinct from `sequence_ai.base.errors.transport`, which is the internal exception taxonomy the gateway
and harness raise before a response is built.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticUndefined


class ErrorCode(str, Enum):
    """What a caller switches on. The wording of `detail` may change; a code does not."""

    INVALID_REQUEST = "invalid_request"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    UNAUTHENTICATED = "unauthenticated"
    FORBIDDEN = "forbidden"
    INSUFFICIENT_CREDIT = "insufficient_credit"


    CARD_REQUIRED = "card_required"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    GONE = "gone"
    BUSY = "busy"
    WARMING = "warming"
    UNAVAILABLE = "unavailable"
    UPSTREAM_ERROR = "upstream_error"
    TIMEOUT = "timeout"
    POLICY_ERROR = "policy_error"
    INTERNAL = "internal"
    DEPENDENCY_MISSING = "dependency_missing"


class ErrorSpec(NamedTuple):
    status: int
    retryable: bool
    sdk_class: str
    exit_code: int




ERRORS: dict[ErrorCode, ErrorSpec] = {
    ErrorCode.INVALID_REQUEST: ErrorSpec(400, False, "InvalidRequest", 2),
    ErrorCode.PAYLOAD_TOO_LARGE: ErrorSpec(413, False, "InvalidRequest", 2),
    ErrorCode.UNAUTHENTICATED: ErrorSpec(401, False, "AuthError", 3),
    ErrorCode.FORBIDDEN: ErrorSpec(403, False, "PermissionDenied", 3),
    ErrorCode.INSUFFICIENT_CREDIT: ErrorSpec(402, False, "OutOfCredit", 6),
    ErrorCode.CARD_REQUIRED: ErrorSpec(402, False, "CardRequired", 6),
    ErrorCode.BUDGET_EXHAUSTED: ErrorSpec(402, False, "OutOfCredit", 6),
    ErrorCode.NOT_FOUND: ErrorSpec(404, False, "NotFound", 4),
    ErrorCode.CONFLICT: ErrorSpec(409, False, "Conflict", 5),
    ErrorCode.GONE: ErrorSpec(410, False, "Gone", 4),
    ErrorCode.BUSY: ErrorSpec(429, True, "Unavailable", 7),
    ErrorCode.WARMING: ErrorSpec(503, True, "Unavailable", 7),
    ErrorCode.UNAVAILABLE: ErrorSpec(503, True, "Unavailable", 7),
    ErrorCode.UPSTREAM_ERROR: ErrorSpec(502, True, "Unavailable", 7),
    ErrorCode.TIMEOUT: ErrorSpec(504, True, "Unavailable", 7),
    ErrorCode.POLICY_ERROR: ErrorSpec(500, False, "PolicyError", 1),
    ErrorCode.INTERNAL: ErrorSpec(500, False, "InternalError", 1),
    ErrorCode.DEPENDENCY_MISSING: ErrorSpec(424, False, "InternalError", 1),
}


_CODE_FOR_STATUS: dict[int, ErrorCode] = {
    400: ErrorCode.INVALID_REQUEST, 401: ErrorCode.UNAUTHENTICATED, 402: ErrorCode.INSUFFICIENT_CREDIT,
    403: ErrorCode.FORBIDDEN, 404: ErrorCode.NOT_FOUND, 405: ErrorCode.INVALID_REQUEST,
    409: ErrorCode.CONFLICT, 410: ErrorCode.GONE, 413: ErrorCode.PAYLOAD_TOO_LARGE,
    422: ErrorCode.INVALID_REQUEST, 424: ErrorCode.DEPENDENCY_MISSING, 429: ErrorCode.BUSY,
    500: ErrorCode.INTERNAL, 502: ErrorCode.UPSTREAM_ERROR, 503: ErrorCode.UNAVAILABLE,
    504: ErrorCode.TIMEOUT,
}


def code_for_status(status: int) -> ErrorCode:
    """The code a bare status stands for: the table's own entry, else invalid_request for any other 4xx
    and internal for any other 5xx."""
    if status in _CODE_FOR_STATUS:
        return _CODE_FOR_STATUS[status]
    return ErrorCode.INVALID_REQUEST if 400 <= status < 500 else ErrorCode.INTERNAL


class ErrorBody(BaseModel):
    """The body of every non-2xx response. `detail` stays a plain sentence (the console already reads
    that field); everything a program needs is in `code` and `details`."""

    model_config = ConfigDict(extra="forbid")

    detail: str = Field(..., description="One sentence for a person. Its wording may change; switch on `code`.")
    code: ErrorCode
    retryable: bool = Field(..., description="Whether the identical request can succeed later. Always ERRORS[code].retryable")
    retry_after_s: float | None = Field(default=None, description="Seconds to wait before retrying; sent with 429 and 503, mirrored in Retry-After")
    request_id: str | None = Field(default=None, description="Quote it when reporting a problem")
    hint: str | None = Field(default=None, description="The next step, e.g. a command to run")
    details: dict[str, Any] = Field(default_factory=dict, description="Fields specific to the code: resource, name, reason, since, replacement, state, exception, ...")

    @model_validator(mode="before")
    @classmethod
    def _retryable_from_table(cls, data: Any) -> Any:


        if not isinstance(data, dict):
            return data
        code = data.get("code")
        if code is None:
            default = cls.model_fields["code"].default
            code = None if default is PydanticUndefined else default
        if code is not None:
            want = ERRORS[ErrorCode(code)].retryable
            if data.get("retryable") is None:
                data = {**data, "retryable": want}
            elif data["retryable"] != want:
                raise ValueError(f"retryable for {ErrorCode(code).value} is {want}")
        return data

    @property
    def status(self) -> int:
        return ERRORS[self.code].status


class WarmingError(ErrorBody):
    """503 while a worker loads: the one error whose remedy is purely to wait `retry_after_s`. A known
    time-to-ready goes in `details["eta_s"]`."""

    code: ErrorCode = ErrorCode.WARMING
    retry_after_s: float


def error_codes_json_schema(contract_version: str) -> dict:
    """`ERRORS` as data, so a consumer that cannot import this package (the SDK on a robot) can check its
    own copy against it: the code is a string enum, `x-errors` gives each code its status, retryability,
    SDK class and CLI exit code."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ErrorCode",
        "description": "Every error code the platform sends, with what each one means for the caller.",
        "type": "string",
        "enum": [c.value for c in ErrorCode],
        "x-errors": {c.value: spec._asdict() for c, spec in ERRORS.items()},
        "x-contract-version": contract_version,
    }
