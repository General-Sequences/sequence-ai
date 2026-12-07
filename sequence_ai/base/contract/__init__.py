"""
The shared wire contract — one definition per shape, imported (never redeclared) by the SDK, gateway,
and container harness. Grouped by contract number.
"""

from sequence_ai.base.presets.robot_arm import (
    ActionChunk,
    ActionSpace,
    ActionStep,
    Camera,
    ImageFrame,
    Observation,
    Proprioception,
)


from sequence_ai.base.contract.wire import ActArm, ActRequest, ActResponse

from sequence_ai.base.contract.observe import ObserveFrame, ObserveRequest, ObserveResponse


from sequence_ai.base.contract.flags import SeqFlags
from sequence_ai.base.contract.policy import (
    CHUNK_NAMES,
    Concurrency,
    ImageSpec,
    ImageStep,
    ImageStepApt,
    ImageStepEnv,
    ImageStepRun,
    ImageStepUvPip,
    AddLocal,
    ImageStepAddLocal,
    FROZEN_PATH,
    TemplateFiles,
    ImageStepTemplateFiles,
    ImageStepProject,
    Project,
    PolicyConstructor,
    PolicyRegistration,
    PolicySpec,
    VolumeMount,
    VolumeRef,
)




from sequence_ai.base.contract.deployments import (
    MAX_CODE_BUNDLE_BYTES,
    Autoscaler,
    CodeBundle,
    ContainerSpec,
    DeploymentAccepted,
    DeploymentPolicy,
    InferParam,
    DeploymentRequest,
    DeploymentState,
    DeploymentStatusResponse,
    Resources,
)


from sequence_ai.base.contract.changes import (
    REFUSAL_CODES,
    ChangeKind,
    ChangeRefusal,
    DeploymentChange,
    DeploymentChangeState,
    LiveFile,
    LiveState,
    RebuildState,
    WorkerChange,
    WorkerOrder,
)


from sequence_ai.base.contract.connect import Lease


from sequence_ai.base.contract.benchmarks import (
    BenchmarkRegisterRequest,
    BenchmarkStatusResponse,
    BenchmarkSpec,
    ReplaySpec,
)
from sequence_ai.base.contract.eval import (
    Estimate,
    EvalDryRunResponse,
    EvalReport,
    ModelCalls,
    PlannerReport,
    PlanReport,
    EvalRequest,
    EvalResponse,
    EvalStatus,
    MetricAgg,
    RolloutResult,
    TaskAgg,
)


from sequence_ai.base.contract.accounts import (
    BootstrapResponse,
    SecretCreateRequest,
    SecretInfo,
    SecretRef,
)


from sequence_ai.base.contract.templates import TEMPLATE_SCHEME, parse_template


from sequence_ai.base.contract.volumes import (
    MAX_FILES,
    UploadTarget,
    VolumeFile,
    VolumeInfo,
    VolumeUploadRequest,
    VolumeUploadResponse,
    check_volume_name,
    parse_vol,
)


from sequence_ai.base.contract.settings import (
    SETTINGS,
    Applied,
    Setting,
    SettingChanged,
    SettingState,
    SettingsChange,
    SettingsChanged,
    SettingsView,
)


from sequence_ai.base.contract.planner import (
    MOST_LAYERS,
    PLANNERS_GONE,
    PlannerSpec,
)


from sequence_ai.base.contract.errors import ERRORS, ErrorBody, ErrorCode, ErrorSpec, WarmingError, code_for_status


from sequence_ai.base.contract.adapters import AdapterPair, parse_pairs

__all__ = [

    "ImageFrame", "Proprioception", "Observation", "ActionSpace", "ActionStep", "ActionChunk",
    "ActArm", "ActRequest", "ActResponse",
    "ObserveFrame", "ObserveRequest", "ObserveResponse",

    "SeqFlags",
    "ImageStepUvPip", "ImageStepApt", "ImageStepEnv", "ImageStepRun", "AddLocal", "ImageStepAddLocal",
    "TemplateFiles", "ImageStepTemplateFiles", "Project", "ImageStepProject", "FROZEN_PATH", "ImageStep", "ImageSpec",
    "VolumeMount", "VolumeRef", "Concurrency", "Camera",
    "PolicySpec", "PolicyRegistration", "PolicyConstructor", "CHUNK_NAMES",

    "MAX_CODE_BUNDLE_BYTES", "CodeBundle",
    "Resources", "Autoscaler", "DeploymentPolicy", "ContainerSpec", "InferParam", "DeploymentRequest",
    "DeploymentAccepted", "DeploymentState", "DeploymentStatusResponse",

    "ChangeKind", "ChangeRefusal", "REFUSAL_CODES", "DeploymentChange", "LiveFile", "LiveState", "WorkerOrder",
    "WorkerChange", "RebuildState", "DeploymentChangeState",

    "Lease",

    "ReplaySpec", "BenchmarkSpec", "BenchmarkRegisterRequest", "BenchmarkStatusResponse",
    "EvalRequest", "Estimate", "EvalResponse", "EvalDryRunResponse", "RolloutResult",
    "EvalStatus", "TaskAgg", "MetricAgg", "EvalReport", "PlannerReport", "PlanReport", "ModelCalls",

    "SecretRef", "SecretCreateRequest", "SecretInfo", "BootstrapResponse",

    "MAX_FILES", "VolumeFile", "VolumeUploadRequest", "UploadTarget", "VolumeUploadResponse",
    "VolumeInfo", "check_volume_name", "parse_vol",

    "SETTINGS", "Setting", "SettingsChange", "Applied", "SettingState", "SettingsView", "SettingChanged",
    "SettingsChanged",

    "MOST_LAYERS", "PLANNERS_GONE", "PlannerSpec",

    "TEMPLATE_SCHEME", "parse_template",

    "ErrorCode", "ErrorBody", "WarmingError", "ERRORS", "ErrorSpec", "code_for_status",
]
