"""
Whether a server speaks the data plane as contract.dataplane writes it, asked from outside: checks run against its URL,
each saying what it sent, what came back and what the contract says.

    from sequence_ai.base import conformance

    server = conformance.Server("https://127.0.0.1:8443", secret=its_own_secret, verify="cert.pem", inputs=inputs)
    for result in conformance.run(server):
        print(result.outcome, result.name, result.said)

It asks over plain HTTP with the server's own secret, as an eval or the platform's own acts reach a worker. A robot's
stream (GET /stream), and so its heartbeat, is not asked here yet. `inputs`: one observation, as the server's policy
reads it; without it the checks that need an act are skipped. `verify`: httpx's - a certificate file to trust, True
for the system's, False for any. Needs httpx, which `pip install sequence-ai` brings. tools/conformance.py in this
repository runs it from a shell.

The checks, in order (CHECKS):
    ping           GET /ping with no token: 200, a PingAnswer
    no_token       POST /act with no token: 401, an ErrorBody of code unauthenticated that names no request
    formats        an answer of a route behind the token names X-Seq-Act-Formats, with STREAM_FORMAT
    refusals       POST /act with a body that is no object, a call that is not "act", a `seq` with no episode, and a
                   call that carries inputs: 400, each with its details.reason - "call" for the last, as for any body
                   that is not the call alone
    episode_end    POST /act/episode_end for an episode the server never saw: 200, an EpisodeEndAnswer; with no
                   episode_id: 400 "episode_id"
    episode_label  POST /act/episode_label: 410, an ErrorBody of code gone saying so - labelling went with recording,
                   and a feature removed is answered 410 with a sentence, never a silent 200 or a 404
    act            the observation posted (POST /observe, 200, an ObserveResponse), then its act - {"call": "act",
                   its episode, "seq": 1} under a session and a request id: 200, an ActResponse, X-Seq-Request-Id the
                   id sent, its perf a Perf whose handler_ms is a number
    act_again      the same act once more, the same session and id: the same status and the same body - its act
                   function ran once, and its answer was kept
    ping_act       GET /ping?act=<that id>: not running, answered; ?act=<an id never sent>: not answered
    reserved_key   an observation with a top-level key that starts with RESERVED_PREFIX, then its episode's act: 400
                   "reserved_key", or "observation" where a preset types the policy's inputs

"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import ValidationError

from sequence_ai.base.contract import headers
from sequence_ai.base.contract import dataplane
from sequence_ai.base.contract.errors import ErrorBody
from sequence_ai.base.contract.observe import ObserveResponse
from sequence_ai.base.contract.wire import ActResponse

__all__ = ["CHECKS", "Failed", "Result", "Server", "run"]


class Failed(AssertionError):
    """A check's finding: what differs from the contract, in words."""


class Skipped(Exception):
    """A check that cannot be asked: what it needs."""


@dataclass
class Result:
    name: str
    outcome: str
    said: str = ""


@dataclass
class Server:
    """The server checked: its URL, its own secret, how its certificate is trusted (`verify`, httpx's), an act's inputs
    for its policy, and `transport`, an httpx transport in place of the network (tests)."""
    url: str
    secret: Optional[str] = None
    verify: Any = True
    inputs: Any = None
    timeout_s: float = 30.0
    transport: Any = None
    session: str = field(default_factory=lambda: "conformance-" + uuid.uuid4().hex[:12])
    _client: Any = None
    _act: dict = field(default_factory=dict)

    def client(self) -> Any:
        if self._client is None:
            try:
                import httpx
            except ImportError as missing:
                raise ImportError("the conformance checks ask over httpx, which sequence-ai installs: pip install httpx") \
                    from missing
            options = {"transport": self.transport} if self.transport is not None else {"verify": self.verify}
            self._client = httpx.Client(base_url=self.url.rstrip("/"), timeout=self.timeout_s, **options)
        return self._client

    def guarded(self, extra: Optional[dict] = None) -> dict:
        """The headers of a request behind the token: its secret, and this run's session."""
        if not self.secret:
            raise Skipped("the server's own secret")
        return {"Authorization": f"{headers.AUTH_SCHEME} {self.secret}", headers.SESSION: self.session,
                **(extra or {})}

    def close(self) -> None:
        if self._client is not None:
            self._client.close()



def _said(response: Any) -> str:
    """An answer in a line: its status and the start of its body."""
    text = response.content[:300].decode("utf-8", "replace") if response.content else ""
    return f"{response.status_code} {text}".strip()


def _json(response: Any) -> Any:
    try:
        return response.json()
    except ValueError as e:
        raise Failed(f"the answer is not JSON ({e}): {_said(response)}") from e


def _refused(response: Any, status: int, reason: Optional[str]) -> ErrorBody:
    """The ErrorBody of a refusal of `status` whose details.reason is `reason` (None: any)."""
    if response.status_code != status:
        raise Failed(f"expected {status}, got {_said(response)}")
    try:
        body = ErrorBody.model_validate(_json(response))
    except ValidationError as e:
        raise Failed(f"a {status} is an ErrorBody (contract.errors): {e.errors()[:3]}") from e
    if reason is not None and (body.details or {}).get("reason") != reason:
        raise Failed(f"expected details.reason {reason!r}, got {(body.details or {}).get('reason')!r}: {_said(response)}")
    return body


def _model(model: Any, response: Any, status: int = 200) -> Any:
    if response.status_code != status:
        raise Failed(f"expected {status}, got {_said(response)}")
    try:
        return model.model_validate(_json(response))
    except ValidationError as e:
        raise Failed(f"the answer is no {model.__name__}: {e.errors()[:3]}") from e



def check_ping(server: Server) -> str:
    answer = _model(dataplane.PingAnswer, server.client().get(dataplane.PING_PATH))
    return f"status {answer.status}"


def check_no_token(server: Server) -> str:
    response = server.client().post(dataplane.ACT_PATH, json={"call": dataplane.CALL_ACT})
    body = _refused(response, 401, None)
    if body.code != "unauthenticated" or body.request_id is not None:
        raise Failed(f"a refusal of no token is code unauthenticated and names no request: {_said(response)}")
    return "401 unauthenticated"


def check_formats(server: Server) -> str:
    response = server.client().post(dataplane.EPISODE_END_PATH, json={"episode_id": _new("formats")},
                                    headers=server.guarded())
    said = response.headers.get(headers.ACT_FORMATS)
    if said is None:
        raise Failed(f"no {headers.ACT_FORMATS} on the answer: {_said(response)}")
    formats = [part.strip().lower() for part in said.split(",") if part.strip()]
    if dataplane.STREAM_FORMAT not in formats:
        raise Failed(f"{headers.ACT_FORMATS}: {said!r} does not name {dataplane.STREAM_FORMAT}")
    return said


def check_refusals(server: Server) -> str:
    client, asked = server.client(), server.guarded({"Content-Type": "application/json"})
    for body, reason in ((b"[1, 2]", "body"), (json.dumps({"call": "jump"}).encode(), "call"),
                         (json.dumps({"call": dataplane.CALL_ACT, "seq": 2}).encode(), "seq"),
                         (json.dumps({"call": dataplane.CALL_ACT, "inputs": {}}).encode(), "call")):
        _refused(client.post(dataplane.ACT_PATH, content=body, headers=asked), 400, reason)
    return "body, call, seq, inputs"


def check_episode_end(server: Server) -> str:
    client, episode = server.client(), _new("never-seen")
    answer = _model(dataplane.EpisodeEndAnswer, client.post(dataplane.EPISODE_END_PATH, json={"episode_id": episode},
                                                            headers=server.guarded()))
    if answer.episode_id != episode:
        raise Failed(f"the answer names episode {answer.episode_id!r}, not {episode!r}")
    _refused(client.post(dataplane.EPISODE_END_PATH, json={}, headers=server.guarded()), 400, "episode_id")
    return "ended; refused without episode_id"


def check_episode_label(server: Server) -> str:
    """Labelling went with recording: a label is answered 410 gone, its sentence saying so.
"""
    response = server.client().post(dataplane.EPISODE_LABEL_PATH, headers=server.guarded(),
                                    json={"episode_id": _new("label"), "success": True})
    body = _refused(response, 410, None)
    if body.code != "gone" or not body.detail.strip():
        raise Failed(f"a label is answered 410 of code gone, saying so: {_said(response)}")
    return f"410 gone: {body.detail}"


def check_act(server: Server) -> str:
    if server.inputs is None:
        raise Skipped("an observation for its policy")
    rid, episode = "r-" + uuid.uuid4().hex[:8], _new("act")
    _observe(server, episode, server.inputs)
    body = {"call": dataplane.CALL_ACT, "episode_id": episode, "seq": 1, "seed": 7}
    response = server.client().post(dataplane.ACT_PATH, json=body, headers=server.guarded({headers.REQUEST_ID: rid}))
    answer = _model(ActResponse, response)
    if response.headers.get(headers.REQUEST_ID) != rid:
        raise Failed(f"{headers.REQUEST_ID} on the answer is {response.headers.get(headers.REQUEST_ID)!r}, not {rid!r}")
    try:
        perf = dataplane.Perf.model_validate(answer.perf or {})
    except ValidationError as e:
        raise Failed(f"the answer's perf is no Perf (contract.dataplane): {e.errors()[:3]}") from e
    if not isinstance(perf.handler_ms, (int, float)):
        raise Failed(f"perf.handler_ms is {perf.handler_ms!r}, not a number of ms: {_said(response)}")
    server._act.update(rid=rid, body=body, status=response.status_code, content=response.content)
    return f"handler_ms {perf.handler_ms}"


def check_act_again(server: Server) -> str:
    first = _first_act(server)
    response = server.client().post(dataplane.ACT_PATH, json=first["body"],
                                    headers=server.guarded({headers.REQUEST_ID: first["rid"]}))
    if response.status_code != first["status"] or response.content != first["content"]:
        raise Failed(f"a second send of act {first['rid']} is answered as the first was, byte for byte (its answer "
                     f"kept): got {_said(response)}")
    return f"act {first['rid']} answered again as the first"


def check_ping_act(server: Server) -> str:
    first = _first_act(server)
    client = server.client()
    asked = _model(dataplane.PingAnswer, client.get(dataplane.PING_PATH, params={"act": first["rid"]})).act
    if asked is None or asked.running or asked.answered is not True:
        raise Failed(f"GET /ping?act={first['rid']} says it was answered, not running: {asked}")
    never = "r-" + uuid.uuid4().hex[:8]
    unknown = _model(dataplane.PingAnswer, client.get(dataplane.PING_PATH, params={"act": never})).act
    if unknown is None or unknown.running or unknown.answered is not False:
        raise Failed(f"GET /ping?act={never}, an id never sent, says it was not answered: {unknown}")
    return "answered; an unknown id not"


def check_reserved_key(server: Server) -> str:
    if not isinstance(server.inputs, dict):
        raise Skipped("an observation that is an object")
    episode = _new("reserved")
    _observe(server, episode, {**server.inputs, dataplane.RESERVED_PREFIX + "conformance": 1})
    response = server.client().post(dataplane.ACT_PATH, headers=server.guarded(),
                                    json={"call": dataplane.CALL_ACT, "episode_id": episode, "seq": 1})
    reason = (_refused(response, 400, None).details or {}).get("reason")
    if reason not in ("reserved_key", "observation"):
        raise Failed(f"expected details.reason 'reserved_key' - or 'observation', from a policy whose inputs a preset "
                     f"types - got {reason!r}: {_said(response)}")
    return f"{dataplane.RESERVED_PREFIX}conformance refused: {reason}"


def _observe(server: Server, episode: str, inputs: Any) -> None:
    """One observation of `episode`, its first, posted as a robot's code builds it (POST /observe): 200, an
    ObserveResponse."""
    _model(ObserveResponse, server.client().post(dataplane.OBSERVE_PATH, headers=server.guarded(),
                                                 json={"episode_id": episode, "frames": [{"seq": 0, "inputs": inputs}]}))


def _first_act(server: Server) -> dict:
    if not server._act:
        raise Skipped("the act check's answer")
    return server._act


def _new(what: str) -> str:
    return f"conformance-{what}-{uuid.uuid4().hex[:8]}"


CHECKS: dict[str, Callable[[Server], str]] = {
    "ping": check_ping, "no_token": check_no_token, "formats": check_formats, "refusals": check_refusals,
    "episode_end": check_episode_end, "episode_label": check_episode_label, "act": check_act,
    "act_again": check_act_again, "ping_act": check_ping_act, "reserved_key": check_reserved_key,
}


def run(server: Server, names: Optional[list[str]] = None) -> list[Result]:
    """Each check of `names` (all of CHECKS by default) against `server`, in order."""
    results = []
    try:
        for name in names or list(CHECKS):
            try:
                results.append(Result(name, "passed", CHECKS[name](server)))
            except Skipped as e:
                results.append(Result(name, "skipped", f"needs {e}"))
            except Failed as e:
                results.append(Result(name, "failed", str(e)))
    finally:
        server.close()
    return results
