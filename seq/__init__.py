"""
`seq` — write a robot policy, then deploy it.

In one sentence: you decorate a class (`@sequence_ai.policy`) with what it needs — image, weights; its card is the
deploy's, `sequence deploy --gpu L4` — → `sequence deploy [folder]` (or `sequence_ai.deploy(Cls)`) sends that
declaration and the folder its code is in to the platform, which builds and serves it. Nothing is built or run on this
machine.

WHY this is a separate package from the `sequence_ai` client: the client is deliberately httpx-only and installs on a
Python 3.9 robot, while authoring needs pydantic (through `sequence_ai.base`) and Python 3.10+. Both ship in the one
`sequence-ai` distribution; on 3.9 only the client is installed.

Usage::

    import sequence_ai

    @sequence_ai.policy(name="my_policy_user", hz=15, weights="hf://org/checkpoint",
                        init={"weights_dir": "{weights}"})
    class MyPolicy_user:
        def __init__(self, weights_dir): ...              # loads the model: init= hands it the weights directory
        @sequence_ai.infer
        def infer_user(self, inputs, *, seed=None): ...   # takes and returns whatever the robot's own code sends

    reg_user = sequence_ai.registration(MyPolicy_user)    # -> sequence_ai.base.PolicyRegistration

The registration is a `sequence_ai.base.PolicyRegistration` — a harness importing ONLY `sequence_ai.base` reads it
back without importing `seq`.
"""
from __future__ import annotations

from seq._partial import (
    infer,
    observe,
    on_episode,
    plan,
    reset,
    sample,
    shutdown,
)


from seq.arm import arm
from sequence_ai.arms.description import robot_description
from seq.base import Policy

from seq.container import container_policy
from seq.data_local import data_label, data_show
from seq.errors import (
    PolicyDefinitionError,
    SeqAuthoringError,
)
from seq.image import Image
from seq.policy import concurrent, policy
from seq.params import OneOf, Range
from seq.registry import registration
from seq.secret import Secret
from seq.train_local import train
from seq.training import lora, loss, merged, optimizer, stats, step, trained
from sequence_ai.base.construct import config
from sequence_ai.base.episode import Episode
from seq.volume import Volume
from seq.weights import Weights



from sequence_ai.base.contract import (
    Camera,
    DeploymentAccepted,
    DeploymentRequest,
    DeploymentState,
    DeploymentStatusResponse,
    PolicyRegistration,
    PolicySpec,
    SeqFlags,
)

__all__ = [
    "PolicyDefinitionError",
    "SeqAuthoringError",
    "Camera",
    "Episode",
    "policy",
    "container_policy",
    "concurrent",
    "infer",
    "observe",
    "on_episode",
    "sample",
    "shutdown",
    "plan",
    "reset",
    "loss",
    "optimizer",
    "step",
    "lora",
    "stats",
    "trained",
    "merged",
    "train",
    "data_show",
    "data_label",
    "Policy",
    "arm",
    "robot_description",
    "Image",
    "Volume",
    "Weights",
    "Secret",
    "config",
    "Range",
    "OneOf",
    "DeploymentRequest",
    "DeploymentAccepted",
    "DeploymentState",
    "DeploymentStatusResponse",
    "registration",
    "PolicyRegistration",
    "PolicySpec",
    "SeqFlags",
]






_CLOUD_NAMES = frozenset({
    "DeploymentHandle",
    "audit",
    "deploy",
    "deployment_request",
    "gpu_add",
    "gpu_allow",
    "gpu_history",
    "gpu_list",
    "gpu_places",
    "gpu_remove",
    "gpu_save",
    "gpu_saved",
    "gpu_saved_remove",
    "gpu_ssh",
    "gpu_usage",
    "policy_fork",
    "policy_list",
    "policy_logs",
    "policy_metrics",
    "policy_rm",
    "policy_set",
    "policy_settings",
    "policy_source",
    "policy_start",
    "policy_status",
    "policy_stop",
    "storage",
    "training_auto",
    "training_deploy",
    "training_gpu",
    "training_list",
    "training_logs",
    "training_rm",
    "training_start",
    "training_status",
    "training_stop",
    "volume_files",
    "volume_get",
    "volume_list",
    "volume_put",
    "volume_rm",
    "volume_show",
})


def __getattr__(name: str):
    """The names sequence-cloud adds to `seq` (its `seq.api` entry point's __all__: seq.deploy, seq.policy_list, ...),
    and the sentence each of the platform's says without it. A submodule's name is never looked up: `from seq import
    columns` asks this before it imports seq.columns, and loading sequence-cloud from inside one of its own modules'
    imports would import that module again, half made."""
    import importlib.util

    from sequence_ai._core.plugins import first, needs_cloud




    if name in _CLOUD_NAMES:
        api = first("seq.api")
        if api is not None and name in getattr(api, "__all__", ()):
            return getattr(api, name)
        raise AttributeError(needs_cloud(f"seq.{name}"))

    spec = None if name.startswith("__") else importlib.util.find_spec(f"{__name__}.{name}")
    if name.startswith("__") or (spec is not None and spec.origin is not None):
        raise AttributeError(f"module 'seq' has no attribute {name!r}")
    api = first("seq.api")
    if api is not None and name in getattr(api, "__all__", ()):
        return getattr(api, name)
    raise AttributeError(f"module 'seq' has no attribute {name!r}")


def __dir__() -> list[str]:
    from sequence_ai._core.plugins import first

    api = first("seq.api")
    return sorted(set(globals()) | set(getattr(api, "__all__", ()) if api is not None else ()))
