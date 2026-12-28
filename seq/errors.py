"""
The errors `seq` raises, of two kinds kept apart on purpose.

What is wrong with how a policy was written — `SeqAuthoringError` and its subclasses — is found here, before
anything is sent, and is never a server's answer.

What the platform answered, or could not be asked, is the one hierarchy the client raises (`sequence_ai.errors`:
InvalidRequest, AuthError, PermissionDenied, OutOfCredit, NotFound, Conflict, Gone, Unavailable, InternalError …),
built by its one mapping, `from_response`. So a refusal reads the same from `sequence deploy`, `seq.deploy(...)` and
`connect()`: switch on `.code`, show `.hint`, quote `.request_id`. The helpers at the bottom are how every `seq` module
gets there.

WHY a single readable exception class for authoring: every authoring failure is a *registration-time* rejection that
must surface a message the robot engineer can act on, not a stack trace that blows up when the harness
later tries to load the class.
"""
from __future__ import annotations

from typing import Any, Iterable

from sequence_ai.errors import AuthError, Unavailable, from_response, not_the_platform

from sequence_ai.errors import MissingPackage


class SeqAuthoringError(Exception):
    """Base for anything wrong with how a policy, or an arm, is written."""


class PolicyDefinitionError(SeqAuthoringError):
    """A decorated policy class (or a decorator argument) is malformed and cannot be registered."""



def raise_for(r: Any, *, redact: Iterable[str] = ()) -> None:
    """Nothing for a 2xx response; otherwise raise the exception `from_response` maps it to.

    `redact` lists values the request carried that the answer must not repeat — a secret write, whose refusal may
    echo the body. They are masked in every field of the answer, and its raw text is dropped. An answer that is not the
    platform's, at an address SEQUENCES_BASE_URL set, names that variable in its hint."""
    from sequence_ai._core.transport import another_sites

    address = another_sites(r)
    if r.status_code // 100 == 2:
        return
    try:
        body = r.json()
    except ValueError:
        body = None
    values = sorted((v for v in redact if v), key=len, reverse=True)
    said = (from_response(r.status_code, _masked(body, values), headers=r.headers) if values
            else from_response(r.status_code, body, text=r.text[:500], headers=r.headers))
    if address:
        whose = not_the_platform(r.status_code, address=address)
        said.message, said.hint = whose.message, whose.hint
    raise said


def _masked(v: Any, values: list[str]) -> Any:
    if isinstance(v, str):
        for s in values:
            v = v.replace(s, "***")
        return v
    if isinstance(v, dict):
        return {k: _masked(x, values) for k, x in v.items()}
    if isinstance(v, list):
        return [_masked(x, values) for x in v]
    return v


def unreachable(base: str, why: object) -> Unavailable:
    """A request that never got an answer (`why`: the transport's error, or its text - a read asked again on every
    try, seq._http's sentence) - an error said as error_text says it, and what set the address where something did.
    Retryable, like every 5xx: nothing was done, so nothing was billed."""
    from sequence_ai._core.transport import address_said, command_hint, error_text

    said = error_text(why) if isinstance(why, BaseException) else why
    return Unavailable(f"could not reach the platform at {address_said(base)}: {said}",
                       hint=command_hint(base, why))


def transport_said(exc: Exception) -> str:
    """A failed connection in a reader's words, where the transport's own said it in its terms ("[Errno 54] Connection
    reset by peer", "Server disconnected without sending a response", "The read operation timed out"): seq._http says
    each retry and its last failure so."""
    import httpx

    from sequence_ai._core.transport import error_text

    if getattr(exc, "through", None) is not None:

        return str(exc)
    if isinstance(exc, httpx.ConnectTimeout):
        return "no connection within the time allowed"
    if isinstance(exc, httpx.TimeoutException):
        return "no answer within the time allowed"
    if isinstance(exc, httpx.RemoteProtocolError):
        return "the connection closed before the answer came"
    text = error_text(exc)
    if "reset" in text.lower():
        return "the connection was reset"
    if isinstance(exc, httpx.ReadError):
        return "the connection dropped while the answer came"
    return text or type(exc).__name__


def no_api_key() -> AuthError:
    """Refused before any request: nothing is ever sent without a key."""
    return AuthError("no API key: set SEQUENCES_API_KEY (keys are made at https://app.generalsequences.com/keys/)")



