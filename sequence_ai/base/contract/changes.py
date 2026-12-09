"""
A deployment deployed again by `sequence deploy` - built anew, or with --dev changed in place while it watches its
folder - and what each side is told.

In one sentence: the CLI sends the deployment as its folder has it now (DeploymentChange: the whole DeploymentRequest it
deploys with) → the gateway tells what differs from the state it keeps (ChangeKind) → one asked `rebuild` (a deploy of
the name again, `sequence deploy`) is built whole, anew from scratch beside what serves, its workers moving to it once
no robot is on them; one that is not (`sequence deploy --dev`, and each save it watches) is taken
only while no robot is on the deployment's workers, kept and handed to them (WorkerOrder: POST /change on an up worker,
SEQ_LIVE on one starting) → each worker puts it in place with no robot on it, plays its sample, and goes back to what it
ran when that fails → DeploymentChangeState says where each of them is.



WHY the whole request and not a diff: the gateway holds what the deployment runs, so it alone can tell what differs, and
the CLI sends the body it deploys with. WHY no list of the changes: GS keeps no versions - the gateway keeps the latest
state and the last one a worker ran, the latter only to go back to when the next one fails, never a rollback.




A refusal is an ErrorBody of the platform's own codes, its reason in `details["reason"]` (ChangeRefusal), as a deploy
under a name in use is a conflict whose reason is name_exists: REFUSAL_CODES gives each reason its code.
"""
from __future__ import annotations

import posixpath
import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sequence_ai.base.contract.deployments import Concurrency, DeploymentPolicy, DeploymentRequest
from sequence_ai.base.contract.errors import ErrorCode


class ChangeKind(str, Enum):
    """What differs between a deployment's state and a DeploymentChange's request, as the gateway reads it.
    A change can be of several kinds; one with REBUILD is built whole, the rest of it riding with the new image."""

    CODE = "code"
    RESTART = "restart"
    WEIGHTS = "weights"
    PACKAGES = "packages"
    SETTINGS = "settings"
    REBUILD = "rebuild"



class ChangeRefusal(str, Enum):
    """`details["reason"]` of the ErrorBody a change is refused with; REFUSAL_CODES gives each its code."""

    ROBOTS_CONNECTED = "robots_connected"
    ROBOTS_UNKNOWN = "robots_unknown"
    STALE_BASE = "stale_base"
    NOT_CHANGEABLE = "not_changeable"

    APPLYING = "applying"
    RELOADING = "reloading"






    SETTINGS_CONFLICT = "settings_conflict"


REFUSAL_CODES: dict[ChangeRefusal, ErrorCode] = {
    ChangeRefusal.ROBOTS_CONNECTED: ErrorCode.CONFLICT,
    ChangeRefusal.ROBOTS_UNKNOWN: ErrorCode.UNAVAILABLE,
    ChangeRefusal.STALE_BASE: ErrorCode.CONFLICT,
    ChangeRefusal.NOT_CHANGEABLE: ErrorCode.CONFLICT,
    ChangeRefusal.APPLYING: ErrorCode.CONFLICT,
    ChangeRefusal.RELOADING: ErrorCode.WARMING,

    ChangeRefusal.SETTINGS_CONFLICT: ErrorCode.CONFLICT,
}








SPEEDUPS_TRIAL = "trial"
SpeedupsAsk = Literal["trial"]


class DeploymentChange(BaseModel):
    """`POST /v1/deployments/{name}/changes`, its owner's key: the deployment as its folder has it now - built anew
    (`rebuild`, what `sequence deploy` of a name deployed already asks), or what differs put in place (`sequence deploy
    --dev`, and each save it watches)."""

    model_config = ConfigDict(extra="forbid")

    request: DeploymentRequest

    hot: bool = False


    base: str | None = None

    dry_run: bool = False






    rebuild: bool = False


    speedups: SpeedupsAsk | None = None

    @model_validator(mode="after")
    def _trial_with_a_check(self) -> "DeploymentChange":
        """`speedups` asks the check of a change built anew: a change put in place - `--dev`'s, `hot` or not - opens
        none, so a trial asked of it is refused, never passed over nor taken as a rebuild. {Codex and Antigravity,
        consult c-20261208-222658-cd491f: "Refuse it with --dev / hot=True", "do not imply rebuild"}
        """
        if self.speedups is not None and not self.rebuild:
            raise ValueError("speedups asks a new build's check to try the speed-ups again, and a change put in place "
                             "(rebuild False) opens no check: send speedups with rebuild True")
        return self

    @model_validator(mode="after")
    def _hot_in_place_alone(self) -> "DeploymentChange":
        """`hot` swaps changed functions' bodies into the running policy's process: a change built anew has none to
        swap into, so the two together are refused, never `hot` passed over.


        """
        if self.hot and self.rebuild:
            raise ValueError("hot swaps code into the running policy's process, and a change built anew (rebuild) has "
                             "none to swap into: send hot with rebuild False")
        return self


_DIGEST = re.compile(r"(sha256:[0-9a-f]{64}|md5:[0-9a-f]{32})")


class LiveFile(BaseModel):
    """One file a worker fetches itself: where it goes, relative to the root its field names (/data for weights; the
    code bundle is "code.tar.gz"), a GET URL signed when it is handed, its size, and its digest - "<algorithm>:<hex>",
    sha256 or md5, as its source gives it - checked once it is fetched."""

    model_config = ConfigDict(extra="forbid")

    path: str
    url: str
    digest: str
    size: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def _under_its_root(cls, path: str) -> str:
        """A path the worker writes under its root: relative, normal, and never stepping out of it."""
        if not path or path.startswith("/") or "\\" in path or "\x00" in path:
            raise ValueError(f"a live file's path is relative to its root: {path!r}")
        if posixpath.normpath(path) != path or path == "." or path.split("/")[0] == "..":
            raise ValueError(f"a live file's path is a normal one under its root: {path!r}")
        return path

    @field_validator("digest")
    @classmethod
    def _algorithm_and_hex(cls, digest: str) -> str:
        if not _DIGEST.fullmatch(digest):
            raise ValueError(f"a live file's digest is sha256:<64 hex> or md5:<32 hex>, not {digest!r}")
        return digest


class LiveState(BaseModel):
    """A deployment's state past its image, as a worker is handed it; a field that is None is the image's own."""

    model_config = ConfigDict(extra="forbid")

    digest: str
    code: LiveFile | None = None
    weights: list[LiveFile] | None = None
    pip: list[str] | None = None
    env: dict[str, str] | None = None
    policy: DeploymentPolicy | None = None
    concurrency: Concurrency | None = None


class WorkerOrder(BaseModel):
    """What a worker puts in place: the body of `POST /change` on an up worker (behind its version's secret), and SEQ_LIVE
    (its JSON) on one starting. `fallback` is what it goes back to when `next` fails: None on an up worker, which goes
    back to what it runs; on a starting one the last state a worker ran, None there being the image's own."""

    model_config = ConfigDict(extra="forbid")

    next: LiveState
    fallback: LiveState | None = None
    hot: bool = False


class WorkerChange(BaseModel):
    """One worker's part of a change: `GET /change` on the worker, and each of DeploymentChangeState.workers."""

    model_config = ConfigDict(extra="forbid")

    worker: str
    digest: str | None = None
    state: Literal["starting", "applying", "ready", "failed", "behind"]
    how: Literal["hot", "restart"] | None = None
    why: str | None = None
    seconds: float | None = Field(default=None, ge=0)
    error: str | None = None


class RebuildState(BaseModel):
    """A REBUILD's new image: building; built, its workers moving to it once no robot is on them; or failed, the old
    image serving on."""

    model_config = ConfigDict(extra="forbid")

    state: Literal["building", "built", "failed"]
    seconds: float | None = Field(default=None, ge=0)
    error: str | None = None


class DeploymentChangeState(BaseModel):
    """`GET /v1/deployments/{name}/changes`, and the answer to its POST."""

    model_config = ConfigDict(extra="forbid")

    name: str
    digest: str
    kinds: list[ChangeKind] = Field(default_factory=list)
    robots: int | None = Field(default=None, ge=0)
    workers: list[WorkerChange] = Field(default_factory=list)
    rebuild: RebuildState | None = None
    weights_stale: bool = False
