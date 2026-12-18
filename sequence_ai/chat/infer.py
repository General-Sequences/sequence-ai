"""
chat: one chat turn, as a one-shot call — or a stream of it.

In one sentence:
`chat()` sends OpenAI-shaped messages and returns one message (or, with `stream=True`, a ChatStream that yields the
text as it is generated): with `server=`, from a language-model server of your choosing (servers.py) -
`server="openrouter"` with your own OpenRouter key, or a server of your own with the OpenAI chat completions API - and
with a model of GS's platform, from sequence-cloud, GS's client for its platform, which this hands the turn to.

Upstream trigger  - a caller, once per request (unlike act, there is no loop here)
Downstream effect - POST `<server>/chat/completions`; sequence-cloud's chat (POST /v1/chat) for a model of the
                    platform's, or MissingPackage saying what this machine lacks for it; or a local InvalidRequest

WHY a model of the platform's goes to sequence-cloud: a name of the platform's - connect("name"), models(), cv - is
sequence-cloud's, an address of your own the open package's, and chat() with a model of the platform's goes as they go,
sequence-cloud carrying it and sequence_ai saying it.




WHY this is a function and not a Policy: act keeps a connection open and a buffer full because a
robot consumes actions continuously. Chat is request/response — a message in, a message out. A
class with a lifecycle would be ceremony over a single POST. (Conversation, in conversation.py,
is the optional multi-turn helper on top of this function, for agents.)
"""

from __future__ import annotations

from typing import Any

from .._core.plugins import first, needs_cloud
from ..errors import InvalidRequest, MissingPackage
from .types import ChatResult, ChatStream


def chat(
    model: Any,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    cache: bool = True,
    stream: bool = False,
    reasoning: dict[str, Any] | None = None,
    include_reasoning: bool | None = None,
    reasoning_effort: str | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    stop: str | list[str] | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    top_a: float | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    logit_bias: dict[str, float] | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    parallel_tool_calls: bool | None = None,
    verbosity: str | None = None,
    annotation_format: str | None = None,
    options: list[str] | dict[str, str] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
    server: str | None = None,
) -> ChatResult | ChatStream:
    """
    One chat turn: messages in, one message out.

    `messages` is the OpenAI-shaped list — `[{"role": "user", "content": "..."}]`. For a model that
    takes images, use a content block list and build the image block with `sequence_ai.image(...)`
    (a file path, bytes, a PIL image or numpy array): `content=[{"type": "text", "text": "..."},
    sequence_ai.image("frame.jpg")]`. That produces the `{"type": "image_url", ...}` block with an
    inline data URI. A file link of the platform's - `cv.upload_file()`'s, or a picture a vision model's
    output links to - goes in the block as it is (`sequence_ai.image(link)`): the platform reads it and
    sends the model the picture. Any other URL is not fetched, and is refused. Which models accept
    images is the provider's business, so the SDK does not gate it.

    - `tools` / `tool_choice` — functions the model may call; `tool_choice` is "auto" | "none" |
      "required" or `{"type": "function", "function": {"name": ...}}` to force one. The model
      returns the call; you run it (see `ChatResult.tool_calls`).
    - `response_format` — structured output: `{"type": "json_object"}` or
      `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}`.
    - `cache` — on by default: your system prompt (and tool definitions) is cached so later turns
      read it at a fraction of the input price; `ChatResult.cached_tokens` shows the hit. Mark more
      with `sequence_ai.cached(text)`. `cache=False` opts out. A model caches only a prefix of at
      least its own minimum length (each model's minimum: https://generalsequences.com/docs/python/#chat);
      a shorter one is processed with nothing cached, and `ChatResult.warnings` says so.
    - `stream=True` returns a ChatStream: iterate it for text pieces; `.result` afterwards is the
      full ChatResult, `cost_usd` included.
    - `reasoning` — how much the model thinks before it answers:
      `{"effort": "max"|"xhigh"|"high"|"medium"|"low"|"minimal"|"none", "max_tokens": n,
      "exclude": bool, "enabled": bool}`. Reasoning tokens are output tokens: they are billed and
      count against `max_tokens`, so a small `max_tokens` can be spent before the model answers —
      the result then has empty content, `finish_reason="length"` and a warning. Raise `max_tokens`
      or use `{"effort": "minimal"}`; "none" works only on a model that lets reasoning be turned off
      (most reasoning models refuse it). Not set: the model's own default. The reply's
      `.reasoning` / `.reasoning_details` carry what it thought; a Conversation sends them back.
    - `timeout_s` — how long to wait for the answer, or with `stream=True` for its next piece: 400 s when not
      given, past the 330 s the platform gives a call, so that it says when one is over; 120 s with `server`.
    - The other model parameters — `include_reasoning`, `reasoning_effort`,
      `max_completion_tokens`, `seed`, `stop`, `top_p`, `top_k`, `min_p`, `top_a`, `frequency_penalty`,
      `presence_penalty`, `repetition_penalty`, `logit_bias`, `logprobs` (returned on
      `.logprobs`), `top_logprobs`, `parallel_tool_calls`, `verbosity`, `annotation_format` — are sent
      as given, under their usual names and meanings; which ones a model takes is its
      `supported_parameters` in `models()`. Left as None they are not sent. `annotation_format` is
      "point", "box" or "polygon" in an image, "clip" in a video: what perceptron-mk1-5 marks, inline
      in its text.

    Every result carries `cost_usd`, what the call was charged. Chat answers with no cold start. A
    refused call is not billed: a request the provider rejects (a value
    out of range, an image it cannot read, a prompt longer than the model's context) raises
    InvalidRequest with the provider's own words; Unavailable means the provider returned an error
    (502 — retry once, then report) or is rate limited or unreachable (503 — `retry_after_s` when
    known). Neither is retried for you. Every call opens its own connection.

    A decision model (one whose endpoint is "decide") answers here too: the whole conversation is what it
    decides about, its last message - the user's - the question. It answers yes or no (`result.content` "yes" or
    "no"), or, given `options` - a list of option names, or {option: description} - the one it picks;
    `result.decision` holds its answer with its probabilities. It takes no stream, tools, temperature or other
    generation parameter, and no image, and is billed at its own price, input tokens only. For several typed
    questions at once, or a score on a rubric, use decide().

    `server` — the turn goes to a language-model server you choose instead of General Sequences:
    `server="openrouter"` with your own OpenRouter key (`api_key`, else $OPENROUTER_API_KEY), or the
    address of a server of your own with the OpenAI chat completions API
    (`server="http://localhost:8000/v1"`), `api_key` sent to it only as given. `model` is that
    server's own name for the model (`"qwen/qwen3-next-80b-a3b-instruct"`), and `cost_usd` what the server reports the
    turn cost, else 0. Your General Sequences key is never sent there. With `cache`, a named server's
    system prompt is marked for the models that need a mark, as on General Sequences; `base_url` is
    General Sequences' own. Without `server`, the turn goes to General Sequences with
    $SEQUENCES_API_KEY.

    A model of General Sequences is asked through sequence-cloud, GS's client for its platform, which
    `pip install sequence-ai` brings with it on every machine one of its wheels installs on (`sequence doctor`
    says whether this is one). Where it is not installed, chat() raises MissingPackage saying what this machine
    lacks for it; `server=` asks a server of your choosing on any machine.
    """
    if server is not None:
        if options is not None:
            raise InvalidRequest("options is for a decision model on General Sequences; a server of your own takes none")
        return _at_server(server, model, messages, api_key=api_key, timeout_s=timeout_s, stream=stream, cache=cache,
                            max_tokens=max_tokens, temperature=temperature, tools=tools, tool_choice=tool_choice,
                            response_format=response_format, reasoning=reasoning,
                            include_reasoning=include_reasoning, reasoning_effort=reasoning_effort,
                            max_completion_tokens=max_completion_tokens, seed=seed, stop=stop, top_p=top_p,
                            top_k=top_k, min_p=min_p, top_a=top_a, frequency_penalty=frequency_penalty,
                            presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                            logit_bias=logit_bias, logprobs=logprobs, top_logprobs=top_logprobs,
                            parallel_tool_calls=parallel_tool_calls, verbosity=verbosity,
                            annotation_format=annotation_format)





    api = first("sequence_ai.api")
    if api is None:
        raise MissingPackage(needs_cloud("chat() with a model of GS's platform"),
                             hint="chat(server=...) asks a language-model server of your choosing instead, on any "
                                  "machine")
    return api.chat(model, messages, max_tokens=max_tokens, temperature=temperature, tools=tools,
                    tool_choice=tool_choice, response_format=response_format, cache=cache, stream=stream,
                    reasoning=reasoning, include_reasoning=include_reasoning, reasoning_effort=reasoning_effort,
                    max_completion_tokens=max_completion_tokens, seed=seed, stop=stop, top_p=top_p, top_k=top_k,
                    min_p=min_p, top_a=top_a, frequency_penalty=frequency_penalty, presence_penalty=presence_penalty,
                    repetition_penalty=repetition_penalty, logit_bias=logit_bias, logprobs=logprobs,
                    top_logprobs=top_logprobs, parallel_tool_calls=parallel_tool_calls, verbosity=verbosity,
                    annotation_format=annotation_format, options=options, api_key=api_key, base_url=base_url,
                    timeout_s=timeout_s)


def _at_server(server: str, model: Any, messages: list[dict[str, Any]], *, api_key: str | None,
               timeout_s: float | None, stream: bool, cache: bool, max_tokens: int,
               **params: Any) -> ChatResult | ChatStream:
    """chat(server=...): the turn at a server of your choosing (chat/servers.py), the request under the API's own
    names - `model` as that server names it, each other parameter only when it was given."""
    from . import servers

    if not messages:
        raise InvalidRequest("chat() needs at least one message")
    if not isinstance(model, str) or not model:
        raise InvalidRequest(f"chat(server={server!r}) takes the model as that server names it, a str")
    address, key = servers.target(server, api_key)
    if cache and servers.is_named(server):
        messages = servers.with_cache_breakpoint(messages, model)
    body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    body.update({name: value for name, value in params.items() if value is not None})
    if stream:
        return servers.stream(address, body, key, timeout_s)
    return servers.post(address, body, key, timeout_s)
