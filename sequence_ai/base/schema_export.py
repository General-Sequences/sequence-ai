"""
JSON Schema export for every wire type.

Each pydantic model is exported via `model_json_schema()`; `SeqFlags` (an IntFlag, for which
`model_json_schema()` does not apply) is exported as an integer with a named-member enum. Every schema
carries `x-contract-version` (constants.version.CONTRACT_VERSION) as a schema-level version stamp.

Determinism is the contract: `render(...)` serializes with sorted keys + fixed indent, so the bytes are a
pure function of the Python definitions. `export_all()` writes them under `sequence_ai/base/schemas/`; a test
regenerates in memory and asserts byte-for-byte equality with what is on disk (no drift), and that every
instance serialized round-trips through its own exported schema.

Regenerate after any shape change:  `python -m sequence_ai.base.schema_export`
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from sequence_ai.base.constants.version import CONTRACT_VERSION
from sequence_ai.base.contract.accounts import (
    BootstrapResponse,
    SecretCreateRequest,
    SecretInfo,
    SecretRef,
)
from sequence_ai.base.contract.benchmarks import (
    BenchmarkRegisterRequest,
    BenchmarkStatusResponse,
    BenchmarkSpec,
    ReplaySpec,
)
from sequence_ai.base.contract.connect import Lease
from sequence_ai.base.contract.observe import ObserveRequest, ObserveResponse
from sequence_ai.base.contract.dataplane import (EpisodeEndAnswer, EpisodeEndRequest, EpisodeLabelAnswer,
                                             EpisodeLabelRequest, Heartbeat, Perf, PingAnswer)
from sequence_ai.base.contract.wire import ActArm, ActRequest, ActResponse
from sequence_ai.base.contract.deployments import (
    Autoscaler,
    CodeBundle,
    ContainerSpec,
    DeploymentAccepted,
    DeploymentPolicy,
    InferParam,
    DeploymentRequest,
    DeploymentStatusResponse,
    Resources,
)
from sequence_ai.base.contract.changes import (DeploymentChange, DeploymentChangeState, LiveFile, LiveState, RebuildState,
                                            WorkerChange, WorkerOrder)
from sequence_ai.base.contract.settings import SettingsChange, SettingsChanged, SettingsView
from sequence_ai.base.contract.planner import (
    PlannerSpec,
)
from sequence_ai.base.contract.errors import ErrorBody, WarmingError, error_codes_json_schema
from sequence_ai.base.contract.volumes import (
    UploadTarget,
    VolumeFile,
    VolumeInfo,
    VolumeUploadRequest,
    VolumeUploadResponse,
)
from sequence_ai.base.contract.eval import (
    Estimate,
    EvalDryRunResponse,
    EvalReport,
    EvalRequest,
    EvalResponse,
    MetricAgg,
    RolloutResult,
    TaskAgg,
)


from sequence_ai.base.contract.adapters import AdapterPair
from sequence_ai.base.contract.flags import seqflags_json_schema
from sequence_ai.base.contract.policy import (
    Concurrency,
    ImageSpec,
    ImageStepApt,
    ImageStepEnv,
    AddLocal,
    ImageStepAddLocal,
    ImageStepRun,
    ImageStepTemplateFiles,
    ImageStepProject,
    Project,
    TemplateFiles,
    ImageStepUvPip,
    PolicyRegistration,
    PolicySpec,
    VolumeMount,
    VolumeRef,
)
from sequence_ai.base.presets.arm import ArmCard
from sequence_ai.base.presets.robot_arm import (
    ActionChunk,
    ActionStep,
    Camera,
    ImageFrame,
    Observation,
    Proprioception,
)

SCHEMA_DIR = Path(__file__).parent / "schemas"



WIRE_MODELS: dict[str, type[BaseModel]] = {

    "ImageFrame": ImageFrame,
    "Proprioception": Proprioception,
    "Observation": Observation,
    "ActionStep": ActionStep,
    "ActionChunk": ActionChunk,

    "ArmCard": ArmCard,

    "ActRequest": ActRequest,

    "ActArm": ActArm,
    "ObserveRequest": ObserveRequest,
    "ObserveResponse": ObserveResponse,
    "ActResponse": ActResponse,

    "Perf": Perf,
    "EpisodeEndRequest": EpisodeEndRequest,
    "EpisodeEndAnswer": EpisodeEndAnswer,
    "EpisodeLabelRequest": EpisodeLabelRequest,
    "EpisodeLabelAnswer": EpisodeLabelAnswer,
    "PingAnswer": PingAnswer,
    "Heartbeat": Heartbeat,

    "ImageStepUvPip": ImageStepUvPip,
    "ImageStepApt": ImageStepApt,
    "ImageStepEnv": ImageStepEnv,
    "ImageStepRun": ImageStepRun,
    "AddLocal": AddLocal,
    "ImageStepAddLocal": ImageStepAddLocal,
    "TemplateFiles": TemplateFiles,
    "ImageStepTemplateFiles": ImageStepTemplateFiles,
    "Project": Project,
    "ImageStepProject": ImageStepProject,
    "ImageSpec": ImageSpec,
    "VolumeMount": VolumeMount,
    "VolumeRef": VolumeRef,
    "Concurrency": Concurrency,
    "Camera": Camera,
    "PolicySpec": PolicySpec,
    "PolicyRegistration": PolicyRegistration,


    "Resources": Resources,
    "Autoscaler": Autoscaler,
    "CodeBundle": CodeBundle,
    "DeploymentPolicy": DeploymentPolicy,
    "ContainerSpec": ContainerSpec,
    "InferParam": InferParam,
    "DeploymentRequest": DeploymentRequest,
    "DeploymentAccepted": DeploymentAccepted,
    "DeploymentStatusResponse": DeploymentStatusResponse,

    "DeploymentChange": DeploymentChange,
    "LiveFile": LiveFile,
    "LiveState": LiveState,
    "WorkerOrder": WorkerOrder,
    "WorkerChange": WorkerChange,
    "RebuildState": RebuildState,
    "DeploymentChangeState": DeploymentChangeState,

    "SettingsChange": SettingsChange,
    "SettingsView": SettingsView,
    "SettingsChanged": SettingsChanged,

    "Lease": Lease,

    "ReplaySpec": ReplaySpec,
    "BenchmarkSpec": BenchmarkSpec,
    "BenchmarkRegisterRequest": BenchmarkRegisterRequest,
    "BenchmarkStatusResponse": BenchmarkStatusResponse,

    "EvalRequest": EvalRequest,
    "Estimate": Estimate,
    "EvalResponse": EvalResponse,
    "EvalDryRunResponse": EvalDryRunResponse,
    "RolloutResult": RolloutResult,
    "TaskAgg": TaskAgg,
    "MetricAgg": MetricAgg,
    "EvalReport": EvalReport,

    "SecretRef": SecretRef,
    "SecretCreateRequest": SecretCreateRequest,
    "SecretInfo": SecretInfo,
    "BootstrapResponse": BootstrapResponse,

    "VolumeFile": VolumeFile,
    "VolumeUploadRequest": VolumeUploadRequest,
    "UploadTarget": UploadTarget,
    "VolumeUploadResponse": VolumeUploadResponse,
    "VolumeInfo": VolumeInfo,

    "PlannerSpec": PlannerSpec,

    "ErrorBody": ErrorBody,
    "WarmingError": WarmingError,
}


def _stringify_int_property_names(schema: dict) -> None:
    """JSON object keys are always strings, but pydantic renders an int-keyed dict (e.g.
    dict[SeqFlags, str]) with integer `propertyNames` — inline or `$ref`-ed to an integer `$defs` enum —
    which no serialized instance can satisfy (its keys are the strings "2", "16", …). Walk the schema and
    rewrite any such `propertyNames` to the string form, so the exported schema accurately describes the
    wire JSON. The referenced `$def` (the SeqFlags value form) is left untouched; only the key constraint
    is inlined and string-encoded."""
    defs = schema.get("$defs", {})

    def resolve(pn: dict) -> dict | None:
        if "$ref" in pn:
            return defs.get(pn["$ref"].split("/")[-1])
        return pn

    def walk(node: object) -> None:
        if isinstance(node, dict):
            pn = node.get("propertyNames")
            if isinstance(pn, dict):
                target = resolve(pn)
                if isinstance(target, dict) and target.get("type") == "integer":
                    fixed: dict = {"type": "string"}
                    if isinstance(target.get("enum"), list):
                        fixed["enum"] = [str(v) for v in target["enum"]]
                    node["propertyNames"] = fixed
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)


def _reconcile_embedded_seqflags(schema: dict) -> None:
    """`SeqFlags` is an IntFlag whose every member is its own distinct bit. pydantic's default
    `model_json_schema()` emits an embedded `$defs.SeqFlags` (present whenever a model has a
    dict[SeqFlags, ...] field, e.g. PolicyRegistration.bindings / BenchmarkSpec.bindings) as a plain
    integer enum with NO `x-flag-names` — which diverges from the canonical standalone
    `seqflags_json_schema()` (same values, plus the name→value map).

    Route the embedded def through the single source: overwrite `$defs.SeqFlags` with the canonical
    schema so it is byte-identical to standalone SeqFlags.json. This runs BEFORE
    `_stringify_int_property_names`, so any `propertyNames: {$ref: #/$defs/SeqFlags}` that resolves against
    this def also inherits the canonical value list — the key constraint stays in lockstep."""
    defs = schema.get("$defs")
    if isinstance(defs, dict) and "SeqFlags" in defs:
        defs["SeqFlags"] = seqflags_json_schema(CONTRACT_VERSION)


def build_schema(model: type[BaseModel]) -> dict:
    """A model's JSON Schema, with the contract version stamped in."""
    schema = model.model_json_schema()
    _reconcile_embedded_seqflags(schema)
    _stringify_int_property_names(schema)
    schema["x-contract-version"] = CONTRACT_VERSION
    return schema


def all_schemas() -> dict[str, dict]:
    """Every exported schema, by filename stem — pydantic models, the SeqFlags IntFlag and the error table."""
    out: dict[str, dict] = {name: build_schema(m) for name, m in WIRE_MODELS.items()}
    out["SeqFlags"] = seqflags_json_schema(CONTRACT_VERSION)
    out["ErrorCodes"] = error_codes_json_schema(CONTRACT_VERSION)
    return out


def render(schema: dict) -> str:
    """Deterministic bytes: sorted keys, fixed indent, trailing newline. A pure function of the schema."""
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_all(out_dir: Path = SCHEMA_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, schema in all_schemas().items():
        path = out_dir / f"{name}.json"
        path.write_text(render(schema), encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    paths = export_all()
    print(f"wrote {len(paths)} schemas to {SCHEMA_DIR} (contract_version={CONTRACT_VERSION})")
