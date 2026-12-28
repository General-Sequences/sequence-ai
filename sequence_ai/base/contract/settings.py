"""
Contract 9 — a deployment's settings: what its owner changes without a redeploy, a dev policy's and a production one's
alike, with `seq policy set`, the SDK or the console.

In one sentence: SETTINGS names each setting once - its key, its type and bounds, who reads it and so when a change to it
takes effect, and what the policy's code calls it → the gateway's GET / PATCH /v1/deployments/{name}/settings hold a
change to it (`check`) and answer what took effect where (SettingsView, SettingsChanged), the SDK reads a command line's
`key=value` by it (`parse`), and the console draws one field for each → so a setting's name, its bounds and when it takes
effect are written in one place.

WHY one table: before it, a setting's name, bounds and effect were written again in the CLI, the SDK's checks, the
gateway's routes and the console (max_gpus's 1 to 256 in three places), and each setting had a route of its own.

What a change reaches (`Reads`): "gateway" - the platform reads it on its next look; "workers" - every running worker
takes it with its next log post and says so (SettingState.applied); "new_workers" - the workers started from then on;
"episodes" - every running worker takes it with its next log post, for each episode begun after it (one episode never
runs on two values); "new_version" - the platform builds a new version from the serving one's image and code, which
takes over once its check passes, the old one kept for rollback.
"""
from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sequence_ai.base.constants.serving import IDLE_S, MAX_ROBOTS, MAX_WARM_WORKERS
from sequence_ai.base.contract.changes import SPEEDUPS_OFF

__all__ = [
    "Reads",
    "Setting",
    "SETTINGS",
    "MOVED_TO_ROBOT",
    "PARAMS_PREFIX",
    "setting",
    "param_setting",
    "check",
    "parse",
    "SettingValue",
    "SettingsChange",
    "Applied",
    "SettingState",
    "SettingsView",
    "SettingChanged",
    "SettingsChanged",
]

Reads = Literal["gateway", "workers", "new_workers", "episodes", "new_version"]
Kind = Literal["int", "float", "bool", "str", "list", "param"]


SettingValue = int | float | bool | str | list[str] | list[float] | None

Choice = int | float | bool | str



PARAMS_PREFIX = "params."


MOVED_TO_ROBOT = ("capture", "capture.retention_days", "teleop.keep", "record")
_PARAM_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


class Setting(BaseModel):
    """One setting: its key, what it holds and its bounds (inclusive, `above` exclusive), who reads it, its unit, what
    the policy's code calls it (None: it is set live alone), the platform's own value when neither the code nor a change
    says (None: none), its group on the page and one sentence of what it is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    kind: Kind
    reads: Reads
    group: Literal["scaling", "inference", "spend", "planner", "machine", "about"]
    about: str
    minimum: float | None = None
    maximum: float | None = None
    above: float | None = None
    choices: tuple[Choice, ...] | None = None
    max_length: int | None = None
    unit: str | None = None
    code: str | None = None
    default: SettingValue = None


def _s(key: str, kind: Kind, reads: Reads, group: str, about: str, **bounds) -> Setting:
    return Setting(key=key, kind=kind, reads=reads, group=group, about=about, **bounds)


SETTINGS: tuple[Setting, ...] = (

    _s("max_gpus", "int", "gateway", "scaling", "The most GPUs it holds at once, counted in cards.",
       minimum=1, maximum=256, unit="GPUs", code="max_gpus"),

    _s("max_robots", "int", "gateway", "scaling", "The most robots connected to it at once.",
       minimum=1, maximum=MAX_ROBOTS, unit="robots", code="max_robots"),
    _s("min_workers", "int", "gateway", "scaling", "Workers kept running, and billed, whether or not a robot is "
       "connected.",
       minimum=0, maximum=MAX_WARM_WORKERS, unit="workers", code="min_workers", default=0),
    _s("buffer_workers", "int", "gateway", "scaling", "Spare running workers, billed, beside the busy ones, so a robot "
       "that connects or loses its worker starts at once.", minimum=0, maximum=MAX_WARM_WORKERS, unit="workers",
       code="buffer_workers",
       default=0),



    _s("idle_timeout", "int", "gateway", "scaling", "How long a worker stays up with no robot connected to it "
       "before it stops: billed, as it runs, all the while it waits.", minimum=2, maximum=1200, unit="s",
       default=int(IDLE_S)),
    _s("schedule.hours", "str", "gateway", "scaling", "Days and hours it keeps schedule.min_workers running, as "
       "'Mon-Fri 08:00-18:00': they start before the hours by the time its workers take to come up, so they serve as "
       "the hours open.", max_length=80),
    _s("schedule.min_workers", "int", "gateway", "scaling", "Workers kept running in schedule.hours, and billed from "
       "their start before them.",
       minimum=0, maximum=MAX_WARM_WORKERS, unit="workers"),
    _s("schedule.tz", "str", "gateway", "scaling", "The time zone of schedule.hours, as 'America/Los_Angeles'.",
       max_length=64, default="UTC"),

    _s(PARAMS_PREFIX + "*", "param", "episodes", "inference", "An inference parameter, by its name: what every robot "
       "runs with, each episode from its start."),



    _s("action_chunk_valid_len", "int", "episodes", "inference", "The steps of an answer that are valid: those a robot "
       "plays of it.", minimum=1, maximum=100_000, unit="steps", code="action_chunk_valid_len"),
    _s("action_chunk_replan_at", "int", "episodes", "inference", "The step, counted from when its act is sent, at which "
       "the next answer is asked for: at most action_chunk_valid_len.", minimum=1, maximum=100_000, unit="steps",
       code="action_chunk_replan_at"),


    _s("max_wait_for_batch", "float", "episodes", "inference", "How long a robot waits for an answer, from when its "
       "act is sent, so that its act can share a batch with other robots': more robots a worker, each waiting up to "
       "this long. Unset, robots are seated by the steps left of the answer each plays when it asks.", above=0,
       maximum=60, unit="s", code="max_wait_for_batch"),

    _s("budget.monthly_usd", "float", "gateway", "spend", "The month's spend at which it stops.",
       above=0, maximum=1_000_000, unit="USD"),
    _s("alerts.webhook", "str", "gateway", "spend", "The https address an alert is posted to - when the month's spend "
       "reaches 80% and all of its budget, a build fails, or an hour's errors or latency go well past its last 7 days'.",
       max_length=2000),


    _s("plan.every_s", "float", "workers", "planner", "Seconds between calls of its @plan method.",
       above=0, unit="s", code="@plan(every_s=)"),

    _s("gpu", "str", "new_version", "machine", "The card a worker runs on: 'L4', 'H100:2' for two of one type, or "
       "'cpu'.", max_length=32, code="gpu"),
    _s("weights", "str", "new_version", "machine", "Its checkpoint: template://, hf:// or vol://.", max_length=512,
       code="weights"),
    _s("cpu", "float", "new_version", "machine", "CPU cores a worker requests.", minimum=0.125, maximum=64,
       unit="cores", code="cpu"),
    _s("cpu_limit", "float", "new_version", "machine", "CPU cores a worker may use at most.", minimum=0.125,
       maximum=128, unit="cores", code="cpu=(request, limit)"),
    _s("memory", "float", "new_version", "machine", "Memory a worker requests.", minimum=0.125, maximum=1024,
       unit="GiB", code="memory"),
    _s("memory_limit", "float", "new_version", "machine", "Memory a worker may use at most.", minimum=0.125,
       maximum=1024, unit="GiB", code="memory=(request, limit)"),
    _s("replica_start", "str", "new_version", "machine", "Whether a worker's copies of the model load together or one "
       "after another.", choices=("together", "one_by_one"), code="replica_start", default="together"),

    _s("models", "list", "gateway", "about", "The platform models its robots' key may call.", maximum=16,
       max_length=200, code="models"),


    _s("speedups.idle", "bool", "workers", "about", "While no robot is connected, try the speed-ups that keep its "
       "answers bit for bit and run them where faster - set true, on its robots' latest episode too, kept in that "
       "worker's memory alone; false puts back what its deploy's check found."),
    _s("speedups", "str", "workers", "about", "off: it runs with none of the speed-ups its deploy's check found, from "
       "its robots' next acts and in every later version; empty puts them back once no robot is connected.",
       choices=(SPEEDUPS_OFF,)),
    _s("updates", "bool", "gateway", "about", "Whether the platform's own updates reach it without a redeploy; false "
       "keeps what runs now until its next deploy, a security fix aside.", default=True),
)

_BY_KEY = {s.key: s for s in SETTINGS}


def setting(key: str) -> Setting | None:
    """The table's row for `key` - one of an inference parameter's for `params.<name>` - or None for no setting."""
    if key.startswith(PARAMS_PREFIX):
        return _BY_KEY[PARAMS_PREFIX + "*"] if _PARAM_NAME.fullmatch(key[len(PARAMS_PREFIX):]) else None
    return _BY_KEY.get(key)


def param_setting(name: str, declared: dict | None) -> Setting:
    """The row of the inference parameter `name` as the serving version declares it (deployments.InferParam, as a dict:
    its type, default and bounds) - what a page draws its field by and the platform holds its value to. The table's own
    params.* row when the version declares no such parameter."""
    row = _BY_KEY[PARAMS_PREFIX + "*"]
    if not isinstance(declared, dict):
        return row
    kind = declared.get("type") if declared.get("type") in ("int", "float", "bool", "str") else "param"
    choices = declared.get("choices")
    return Setting(key=PARAMS_PREFIX + name, kind=kind, reads=row.reads, group=row.group, about=row.about,
                   minimum=declared.get("min"), maximum=declared.get("max"),
                   choices=tuple(choices) if isinstance(choices, list) and choices else None,
                   default=declared.get("default"))


def _allowed(s: Setting) -> str:
    """What a setting takes, in words, for the refusal of a value outside it."""
    if s.choices:
        return " or ".join(repr(c) for c in s.choices)
    what = {"int": "a whole number", "float": "a number", "bool": "true or false", "str": "text",
            "list": "a list of names", "param": "a value"}[s.kind]
    low = (f"above {s.above:g}" if s.above is not None else f"from {s.minimum:g}" if s.minimum is not None else "")
    high = f"to {s.maximum:g}" if s.maximum is not None and s.kind != "list" else ""
    unit = f" {s.unit}" if s.unit and (low or high) else ""
    return " ".join(p for p in (what, low, high) if p) + unit


def check(key: str, value: SettingValue) -> SettingValue:
    """`value` as `key` holds it - a whole number as an int, a number as a float - or ValueError saying what the key
    takes. None (back to the code's, else the platform's) is always taken. The rules only a deployment can tell - an
    inference parameter's type, the account's GPU limit, a card's name - are the platform's, after this."""
    s = setting(key)
    if s is None:
        raise ValueError(f"{key!r} is not a setting")
    if value is None or s.kind == "param":
        return value
    bad = ValueError(f"{key} takes {_allowed(s)}; got {value!r}")
    if s.kind == "bool":
        if not isinstance(value, bool):
            raise bad
        return value
    if s.kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise bad
        if s.kind == "int":
            if value != int(value):
                raise bad
            value = int(value)
        else:
            value = float(value)
        if ((s.minimum is not None and value < s.minimum) or (s.maximum is not None and value > s.maximum)
                or (s.above is not None and value <= s.above)):
            raise bad
        return value
    if s.kind == "list":
        if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
            raise bad
        if (s.maximum is not None and len(value) > s.maximum) or any(len(v) > (s.max_length or 200) for v in value):
            raise bad
        if len(set(value)) != len(value):
            raise ValueError(f"{key} names one of them twice: {value!r}")
        return value
    if not isinstance(value, str) or (s.max_length is not None and len(value) > s.max_length):
        raise bad
    if s.choices is not None and value not in s.choices:
        raise bad
    return value


def parse(key: str, text: str) -> SettingValue:
    """A command line's `key=value` as the key holds it: an empty value is None (back to the code's, else the
    platform's); a number, a list as names separated by commas; then `check`. An inference parameter's
    value is a number, true or false when it reads as one, else its text - the platform casts it to its declared type."""
    s = setting(key)
    if s is None:
        raise ValueError(f"{key!r} is not a setting")
    text = text.strip()
    if text == "":
        return None
    if s.kind == "bool":
        if text.lower() not in ("true", "false"):
            raise ValueError(f"{key} takes {_allowed(s)}; got {text!r}")
        return text.lower() == "true"
    if s.kind == "param":
        low = text.lower()
        if low in ("true", "false"):
            return low == "true"
        for cast in (int, float):
            try:
                return cast(text)
            except ValueError:
                pass
        return text
    if s.kind in ("int", "float"):
        try:

            number = int(text) if s.kind == "int" and text.lstrip("+-").isdigit() else float(text)
        except ValueError:
            raise ValueError(f"{key} takes {_allowed(s)}; got {text!r}") from None
        return check(key, number)
    if s.kind == "list":
        return check(key, [part.strip() for part in text.split(",") if part.strip()])
    if s.choices is not None and text.lower() in s.choices:
        text = text.lower()
    return check(key, text)


class SettingsChange(BaseModel):
    """PATCH /v1/deployments/{name}/settings: each key to its new value, None for back to what the code says (else the
    platform's default) - all taken or none. `rev` is the deployment's settings as the change was made from them: a
    change since is refused (409) with the settings as they are now, so two pages never write over each other."""

    model_config = ConfigDict(extra="forbid")

    changes: dict[str, SettingValue] = Field(..., min_length=1, max_length=64)
    rev: int | None = Field(default=None, ge=0)


class Applied(BaseModel):
    """How far a change workers read has reached: the running workers that took it, of how many, and when the last of
    them took it (None until every one has)."""

    model_config = ConfigDict(extra="forbid")

    workers: int = Field(..., ge=0)
    of: int = Field(..., ge=0)
    at: str | None = None


class SettingState(BaseModel):
    """One setting of a deployment as it is: the value in effect, what the serving version's code says (None: it says
    nothing), where the value comes from, who reads it, the last change to it and by whom, - for one workers read - how
    far that change has reached, or - for one a new version reads - the version building with it, and its row of the
    table.

    `source`: "set" - changed since its deploy (`seq policy set`, the SDK, the console); "code" - the serving version's
    code; "deploy" - what a deploy carried, a policy's code or a flag of `seq deploy`, which the deployment keeps
    across its versions as its own (its scaling: a later version's code says nothing of it); "platform" - the
    platform's own."""

    model_config = ConfigDict(extra="forbid")

    key: str
    value: SettingValue = None
    code: SettingValue = None

    source: Literal["platform", "code", "set", "deploy"]
    reads: Reads
    changed_at: str | None = None
    changed_by: str | None = None
    applied: Applied | None = None
    version: int | None = None



    setting: Setting | None = None


class SettingsView(BaseModel):
    """GET /v1/deployments/{name}/settings: every setting, in the table's order, with its inference parameters by name,
    and `rev`, the change the settings are at."""

    model_config = ConfigDict(extra="forbid")

    deployment: str
    rev: int = Field(..., ge=0)
    settings: list[SettingState]


class SettingChanged(BaseModel):
    """One key a change set: its value before and after, and who reads it - when it takes effect."""

    model_config = ConfigDict(extra="forbid")

    key: str
    before: SettingValue = None
    after: SettingValue = None
    reads: Reads


class SettingsChanged(BaseModel):
    """What a PATCH did: the keys it changed, the settings' new `rev`, the version it started building when a key it
    set takes a new version, and the alerts' signing secret when it set their webhook - said this once."""

    model_config = ConfigDict(extra="forbid")

    deployment: str
    rev: int = Field(..., ge=0)
    changed: list[SettingChanged]
    version: int | None = None
    signing_secret: str | None = Field(default=None, repr=False)
