"""
sequence_ai.base — the shared foundation for the Sequences platform.

The wire protocol + primitives that the robot SDK, the gateway, and the container harness ALL use,
defined once so they cannot drift. Import from here; never redefine. It ships in sequence-ai since 0.70.0; until then
it was the package sequence-base (`sequence_ai.base`), which stays on PyPI at 0.8.x for the releases that need it.

    from sequence_ai.base import Observation, ActionChunk               # contract
    from sequence_ai.base import log, new_rid, HEADER                   # correlation
    from sequence_ai.base import TransportWarming, TransportOverloaded  # error taxonomy

Only shared-by-≥2-and-drifts-if-duplicated things live here. Model-specific, provider-specific, and
catalogue values stay in container / gateway / spec.py.
"""
import sys as _sys







if _sys.version_info < (3, 10):
    raise ModuleNotFoundError("sequence_ai.base, the contract, needs Python 3.10 or later: on this Python sequence-ai "
                              "is the robot's client alone", name="sequence_ai.base")


from sequence_ai.base.contract import (
    ActArm,
    ActRequest,
    ActResponse,
    AddLocal,
    ImageStepAddLocal,
    FROZEN_PATH,
    TemplateFiles,
    ImageStepTemplateFiles,
    Project,
    ImageStepProject,
    Camera,
    ObserveFrame,
    ObserveRequest,
    ObserveResponse,
    MAX_CODE_BUNDLE_BYTES,
    UploadTarget,
    VolumeFile,
    VolumeInfo,
    VolumeUploadRequest,
    VolumeUploadResponse,
    parse_vol,
    TEMPLATE_SCHEME,
    parse_template,
    SETTINGS,
    Setting,
    SettingsChange,
    SettingsView,
    SettingsChanged,
    ActionChunk,
    ActionSpace,
    ActionStep,
    Autoscaler,
    BenchmarkRegisterRequest,
    BenchmarkStatusResponse,
    BenchmarkSpec,
    BootstrapResponse,
    CodeBundle,
    Concurrency,
    ContainerSpec,
    DeploymentAccepted,
    DeploymentPolicy,
    InferParam,
    DeploymentRequest,
    DeploymentState,
    DeploymentStatusResponse,
    ERRORS,
    ErrorBody,
    ErrorCode,
    ErrorSpec,
    Estimate,
    EvalDryRunResponse,
    EvalReport,
    EvalRequest,
    EvalResponse,
    EvalStatus,
    ImageFrame,
    ImageSpec,
    ImageStep,
    ImageStepApt,
    ImageStepEnv,
    ImageStepRun,
    ImageStepUvPip,
    Lease,
    MetricAgg,
    Observation,
    PolicyConstructor,
    PolicyRegistration,
    PolicySpec,
    Proprioception,
    ReplaySpec,
    Resources,
    RolloutResult,
    SecretCreateRequest,
    SecretInfo,
    SecretRef,
    SeqFlags,
    TaskAgg,
    VolumeMount,
    VolumeRef,
    WarmingError,
    code_for_status,
)


from sequence_ai.base.constants.version import CONTRACT_VERSION



from sequence_ai.base.constants.limits import DEFAULT_CPU_CORES, MAX_CPU_CORES, MAX_ENVS, MAX_USD, TASK_DESCRIPTION_MAX


from sequence_ai.base.obs.log import Timer, enabled, log
from sequence_ai.base.obs.rid import HEADER, clean, clean_text, new_rid, unescape_text


from sequence_ai.base.errors.transport import (
    TransportOverloaded,
    TransportRejected,
    TransportUnavailable,
    TransportWarming,
)


from sequence_ai.base.episode import Episode


from sequence_ai.base import auth




from sequence_ai.base.contract.adapters import AdapterPair, parse_pairs





__all__ = [

    "ImageFrame", "Proprioception", "Observation", "ActionSpace", "ActionStep", "ActionChunk",
    "ActArm", "ActRequest", "ActResponse",
    "ObserveFrame", "ObserveRequest", "ObserveResponse",

    "SeqFlags", "ImageStepUvPip", "ImageStepApt", "ImageStepEnv", "ImageStepRun", "AddLocal", "ImageStepAddLocal",
    "FROZEN_PATH", "TemplateFiles", "ImageStepTemplateFiles", "Project", "ImageStepProject", "ImageStep", "ImageSpec",
    "VolumeMount", "VolumeRef", "Concurrency", "Camera",
    "PolicySpec", "PolicyRegistration", "PolicyConstructor",

    "MAX_CODE_BUNDLE_BYTES", "CodeBundle",
    "Resources", "Autoscaler", "DeploymentPolicy", "ContainerSpec", "InferParam", "DeploymentRequest",
    "DeploymentAccepted", "DeploymentState", "DeploymentStatusResponse",

    "Lease",

    "ReplaySpec", "BenchmarkSpec", "BenchmarkRegisterRequest", "BenchmarkStatusResponse",
    "EvalRequest", "Estimate", "EvalResponse", "EvalDryRunResponse", "RolloutResult",
    "EvalStatus", "TaskAgg", "MetricAgg", "EvalReport",

    "SecretRef", "SecretCreateRequest", "SecretInfo", "BootstrapResponse",

    "VolumeFile", "VolumeUploadRequest", "UploadTarget", "VolumeUploadResponse", "VolumeInfo", "parse_vol",

    "SETTINGS", "Setting", "SettingsChange", "SettingsView", "SettingsChanged",

    "TEMPLATE_SCHEME", "parse_template",

    "ErrorCode", "ErrorBody", "WarmingError", "ERRORS", "ErrorSpec", "code_for_status", "CONTRACT_VERSION",
    "DEFAULT_CPU_CORES", "MAX_CPU_CORES", "MAX_ENVS", "MAX_USD", "TASK_DESCRIPTION_MAX",

    "HEADER", "new_rid", "clean", "clean_text", "unescape_text", "log", "Timer", "enabled",

    "TransportUnavailable", "TransportWarming", "TransportRejected", "TransportOverloaded",

    "Episode",

    "auth",
]

try:



    from importlib.metadata import PackageNotFoundError, version as _version

    __version__ = _version("sequence-ai")
except PackageNotFoundError:
    __version__ = "dev"
