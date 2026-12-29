"""
sequence_ai: SequenceLink, open source. Serve a robot policy from a GPU, and connect a robot to it.

A policy is a class with @sequence_ai.policy, @sequence_ai.sample and @sequence_ai.infer, which `sequence serve` serves
from a GPU. On the robot, connect() opens one connection to it and hands back a Policy: your robot hands it what it
observes (observe), asks for the next action chunk when your own code says so (act), and plays the chunk its own way, at
its own rate - each step checked before it is written to the motors (move).

    import sequence_ai

    # returns once the policy can answer, before the robot moves
    with sequence_ai.connect("http://your-gpu:8000", token="...", move=robot_user.apply) as policy_user:
        policy_user.observe(observation_user)                          # as the robot makes it; never blocks
        actions_user = policy_user.act()["actions"]                    # the next chunk; its first dimension is time
        for step_user in actions_user:                                 # played by your code, at your rate
            policy_user.move(step_user)                                # checked, then robot_user.apply(step_user)

Two brains, one string between them
A VLM looks at a snapshot, decides *what* to do next, and says it in a sentence. This package is
the *how*. The two halves run at completely different speeds (the brain thinks between
subtasks, the arm needs a chunk of motion every second), and that sentence is their entire
interface: the robot hands it to its policy with what it observes, as any input,
policy.observe({"instruction": ..., ...}), so the brain's clock never holds the arm's, and
`interrupt()` lets the brain change its mind mid-wait.

    slow brain   sequence_ai.chat()          messages in, one message out
    fast brain   this package                policy.observe(x); policy.act()

Wiring the two together (retries, failure detection, choosing the next sub-goal) is yours. This
package provides inference, not orchestration.

What it does for you
Three things, each of them work a loop written straight against the HTTP endpoints has to get
right before it behaves properly on a robot:

    keeps the connection open      a TCP and TLS handshake otherwise paid on every call:
                                   round trips before the request itself
    classifies errors              `warming` with a retry_after_s is "wait 118 s"; a plain
                                   Unavailable is "stop": opposite instructions (see errors)
    one driver per Policy          two threads acting through one handle interleave its
                                   episodes (see Policy._driving)

And `interrupt()` cuts through an act waiting on a starting worker or a slow answer, so stop
latency is never a property of the service (see Policy.interrupt).

Safety
An action returned by any model is model output, not a safe robot command. move(step) checks each step before it is
written to the motors - every number finite, and what connect(limits=) declares: its shape, each value's low and high,
how far it moves in one step - writes nothing it refuses, and nothing after it until reset(at). Reachability,
collisions and velocity are not checked, and an e-stop stays physical. connect(on_stale=) is told the moment the arm
runs out of answer, so that you can hold it.

── On GS's platform ──────────────────────────────────────────────────
A deployment by its name - connect("my_policy_user") - models - chat() with one of them - your account, GPUs,
billing and usage are sequence-cloud's, GS's client for its platform, which `pip install sequence-ai` installs with it
on every machine one of its wheels installs on (`sequence doctor` says whether this is one), your key in
SEQUENCES_API_KEY. A server of your own - connect("http://..."), chat(server=...) - is this package's, on any machine.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Iterator















from ._core.plugins import connect_install, first, needs_cloud




from .chat import ChatResult, ChatStream, Conversation, cached, chat, image


from .errors import (
    AuthError,
    CertPinError,
    Conflict,
    NewVersion,
    Gone,
    InternalError,
    InvalidRequest,
    MissingPackage,
    NotFound,
    OutOfCredit,
    CardRequired,
    PermissionDenied,
    PolicyError,
    SequencesError,
    StepRefused,
    StreamRefused,
    Unavailable,
    from_response,
)



if TYPE_CHECKING:
    from ._core.camera_sheet import camera_sheet
    from ._core.encode import DEFAULT_JPEG_QUALITY, encode, image_size, resize_image
    from ._core.stale import Stale
    from .act import Interrupted, Policy, Ready


    from .markers import Depth, Tactile, Video









    if sys.version_info >= (3, 10):
        from seq import Camera as Camera
        from seq import DeploymentAccepted as DeploymentAccepted
        from seq import DeploymentRequest as DeploymentRequest
        from seq import DeploymentState as DeploymentState
        from seq import DeploymentStatusResponse as DeploymentStatusResponse
        from seq import Episode as Episode
        from seq import Image as Image
        from seq import OneOf as OneOf
        from seq import PolicyDefinitionError as PolicyDefinitionError
        from seq import PolicyRegistration as PolicyRegistration
        from seq import PolicySpec as PolicySpec
        from seq import Range as Range
        from seq import Secret as Secret
        from seq import SeqAuthoringError as SeqAuthoringError
        from seq import SeqFlags as SeqFlags
        from seq import Volume as Volume
        from seq import Weights as Weights
        from seq import arm as arm
        from seq import concurrent as concurrent
        from seq import config as config
        from seq import container_policy as container_policy
        from seq import data_label as data_label
        from seq import data_show as data_show
        from seq import infer as infer
        from seq import lora as lora
        from seq import loss as loss
        from seq import merged as merged
        from seq import observe as observe
        from seq import on_episode as on_episode
        from seq import optimizer as optimizer
        from seq import plan as plan
        from seq import policy as policy
        from seq import registration as registration
        from seq import reset as reset
        from seq import robot_description as robot_description
        from seq import sample as sample
        from seq import shutdown as shutdown
        from seq import stats as stats
        from seq import step as step
        from seq import train as train
        from seq import trained as trained





_LAZY = {
    **dict.fromkeys(("Policy", "Interrupted", "Ready"), ".act"),
    "DirectConnection": "._core.direct",
    **dict.fromkeys(("encode", "resize_image", "image_size", "DEFAULT_JPEG_QUALITY"), "._core.encode"),
    "camera_sheet": "._core.camera_sheet",
    "Stale": "._core.stale",
    **dict.fromkeys(("Video", "Depth", "Tactile"), ".markers"),
}

__all__ = [
    "connect",
    "read_record",
    "Video",
    "Depth",
    "Tactile",
    "chat",
    "Conversation",
    "image",
    "cached",
    "encode",
    "resize_image",
    "image_size",
    "DEFAULT_JPEG_QUALITY",
    "camera_sheet",
    "Policy",
    "Interrupted",
    "Ready",
    "Stale",
    "ChatResult",
    "ChatStream",
    "SequencesError",
    "InvalidRequest",
    "AuthError",
    "PermissionDenied",
    "OutOfCredit",
    "CardRequired",
    "NotFound",
    "Conflict",
    "NewVersion",
    "Gone",
    "Unavailable",
    "PolicyError",
    "InternalError",
    "CertPinError",
    "StreamRefused",
    "StepRefused",
    "MissingPackage",
    "from_response",
]


_CLOUD_NAMES = frozenset((
        "models", "account", "gpu", "gpus", "billing", "usage", "fleet", "decide", "DecideResult", "Model",
        "GpuBadRequest", "GpuOverLimit", "GpuNoCard", "DEFAULT_BASE_URL", "Transport",
))









_SEQ_NAMES = frozenset((
    "PolicyDefinitionError", "SeqAuthoringError", "Camera", "Episode", "policy", "container_policy",
    "concurrent", "infer", "observe", "on_episode", "sample", "shutdown", "plan", "reset", "loss", "optimizer", "step",
    "lora", "stats", "trained", "merged", "train", "data_show", "data_label", "arm", "robot_description", "Image", "Volume",
    "Weights", "Secret", "config", "Range", "OneOf", "DeploymentRequest", "DeploymentAccepted", "DeploymentState",
    "DeploymentStatusResponse", "registration", "PolicyRegistration", "PolicySpec", "SeqFlags",
))


_SEQ_CLOUD_NAMES = frozenset((
    "DeploymentHandle", "audit", "deploy", "deployment_request", "gpu_add", "gpu_allow", "gpu_history", "gpu_list",
    "gpu_places", "gpu_remove", "gpu_save", "gpu_saved", "gpu_saved_remove", "gpu_ssh", "gpu_usage", "policy_fork",
    "policy_list", "policy_logs", "policy_metrics", "policy_rm", "policy_set", "policy_settings", "policy_source",
    "policy_start", "policy_status", "policy_stop", "storage", "training_auto", "training_deploy", "training_gpu",
    "training_list", "training_logs", "training_rm", "training_start", "training_status", "training_stop", "volume_files",
    "volume_get", "volume_list", "volume_put", "volume_rm", "volume_show",
))


_SEQ_NEEDS = ("pydantic", "pydantic_core")

_ASK_S = 3.0











try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("sequence-ai")
except Exception:


    __version__ = "dev"


def connect(
    model: str,
    *more: str,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
    startup_timeout_s: float | None = None,
    token: str | None = None,
    fingerprint: str | None = None,
    on_warming: Callable[[float, float], None] | None = None,
    on_queue: Callable[[Any, Any, float, Any], None] | None = None,
    on_stale: Callable[[Stale], None] | None = None,
    on_resume: Callable[[Stale], None] | None = None,
    lines: list[str] | dict[str, str] | None = None,
    pictures: str = "exact",
    arm: str | os.PathLike[str] | None = None,
    language_model: str | None = None,
    observe: Callable[[], Any] | None = None,
    max_observation_age_s: float | None = None,
    catch_up: bool = True,
    move: Callable[[Any], Any] | None = None,
    limits: dict[str, Any] | None = None,
    record: str | os.PathLike[str] | None = None,
    wait: bool = True,
) -> Policy | Any:
    """
    Open the robot's connection to a policy server of your own - `sequence serve` - by its address:
    connect("http://your-gpu:8000"). What comes back is a Policy: observe() hands it what the robot observes as it makes
    it, a sequence_ai.Video item as video, and act() asks what to do when your code says so - on one stream straight to
    that server, nothing in between: no key, no account, nothing billed.

    What act() returns is what the policy's own act function returned: nothing converts it. What it means - joint
    velocities, deltas, absolute targets - is the policy's own, and the robot's code turns it into commands.


    model       the server's address, http:// or https:// (an address written without it is refused: as a name, it would
                go to GS's platform) - a policy server's (sequence serve), asked the policy it serves as connect() is
                called (its GET /ping, 3 s at most)
    token       the server's token, sent with each request to it: the one `sequence serve` prints as it starts, or its
                --token. None: $SEQ_SERVE_TOKEN, the one a server reads too; "": none. Sent to an address alone, never
                with a name of the platform's
    fingerprint the SHA-256 fingerprint of the certificate an https:// server of your own serves, as it prints it
                (`sequence serve --tls`, serve(tls=True)): the connection accepts that certificate alone, and everything
                on it is encrypted. Needed for an https:// address; refused for an http:// one, which is not
                encrypted (a public address over http:// is warned of), and for a name of the platform's
    timeout_s   how long an act may take, in seconds, and a connect it needs first; everything else a robot asks for
                waits 30 s at most
    startup_timeout_s, on_warming, on_stale, on_resume
                how long an act waits for a server that is starting, and what it is told as it waits or as the answer the
                robot plays runs out and the next comes. An answer runs out its valid steps at the policy's hz after
                its act was sent, whatever the robot's loop does; a loop that asks later than the policy's numbers
                have it is told so, once a process, with the times it was measured at
    lines       the robot's uplinks, two or more, by network interface - a satellite terminal's and a cellular modem's,
                say: lines=["eth0", "wwan0"]. Its stream goes over each, each observation and act on every one, and
                an act's first answer is the one used; a line that drops leaves everything to the others while it
                opens again. Every line carries the whole upload. To a server of your own, a dict gives each line its
                own address of it: {"eth0": "http://[2001:db8::7]:8000", "wwan0": "http://203.0.113.7:8000"}. Each
                line's numbers are in stats()["lines"]. Linux 5.7 or later, or macOS
    pictures    what observe() does with a camera picture you did not mark (an HxWx3 uint8 array, each side 32 pixels
                or more): "exact", the default - as it is, every pixel: the policy is handed the very bytes observe()
                was, compressed losslessly on the way (zstd level 1, zlib where this machine has none) - about 111-132
                KB a 224x224 picture of a real camera and 492-662 KB a 640x480 one, and 0.5-0.6 of that where the
                server reads the differences between a picture's pixels and sending those saves time, as it does on any
                line but a fast wired one; sequence-ai 0.72 sent about 4 and 15 KB. Never compressed harder by the
                SDK: where the connection does not carry them, the robot is told once - what its cameras need, what
                the connection carried, what that costs each act, and what would keep up - and a policy that reads
                each act's newest observation alone is sent the newest, those before it left out. Or "auto": as they
                are where the connection carries that, else each one a video
                keyframe of its own at QP 17, 23 or 28 as the connection asks for, never coarser than 28 - as coarse as
                0.72 sent a picture - its tries back to as they are made only as an episode begins
                (stats()["gauges"]["picture_qp"] says the QP, absent as they are). Or "keyframes", lossy by your own
                choice: each a video keyframe of its own at the QP its size sets - 17 up to 100,000 pixels, a policy's
                224x224 among them (40-42 dB PSNR on LIBERO's, DROID's and a SO-101's cameras); 28 from 640x480 on
                (36-42 dB); between them in step - whatever the connection. A policy can answer a lossy picture
                differently, on some frames by a lot. How they go is written in the log of
                "sequence_ai" as connect() is called. A marked item goes as its marker says (sequence_ai.Video, Depth,
                Tactile); a marked Video stays at CRF 23 in all picture modes. Sending a picture as
                video needs Python 3.10 or later (3.11 on Windows ARM64), and without it it goes as it is, said once
    arm         the arm this robot is, by its name on GS's platform: "my-panda-user". This machine runs the copy of it
                it keeps - the one it downloaded, whatever is pushed after, with no key and nothing asked of the
                platform - and a machine that keeps none downloads the newest, checked by its sha256: with your key
                (api_key=, else SEQUENCES_API_KEY), even for a server of your own, or with none for the platform's own
                arms. `sequence arm pull <name>` moves this machine to the newest, and `sequence arm push` from it to
                what it pushed; a robot on an older copy of one of the platform's arms is told once, as it connects,
                what a newer one has it do otherwise. It runs in this process: each observe(raw) sends its
                observation(raw), and each act() returns its action(<the policy's answer>, <the raw this episode last
                observed>); what either raises is raised here, and `except` with a class the robot's code imports from
                the arm's files catches it where those files are the copy this robot runs (policy.arm.module holds its
                classes). Or its folder on this machine, written as a path - "./my_policy_user/arm": a "/", or a "." or
                "~" first, or a Path - run as it is at this connect with no push and no key: checked as `sequence arm
                push` checks it, a copy of it made then is what runs, and the robot is told once that it runs a local
                folder; its connect's report says {name, sha256, "local": true}. A class is never taken: its folder is.
                One of the platform's arms changes no step and checks none: limits= is the check, and a robot that gives
                none is told so once. None: what the robot hands over goes as it is
    language_model
                which language model one of the platform's robot-use agents runs on for this robot: "claude-opus-5-5"
                (Claude Opus 5.5) - its default, where None - "gemini-4-carbon" (Gemini 4 Carbon), "gpt-6-2-astra"
                (GPT-6.2 Astra) or "claude-fable-5-2" (Claude Fable 5.2), by that short name or its catalogue id
                ("accounts/sequences/models/gpt-6-2-astra"), in any case. Named on every connect the robot's
                connection sends, its renewals too, and the robot's time of use is billed at that one's hour: each
                one's is in the agent's row of models(endpoint="act"), raw["pricing"]["by_language_model"], and
                `sequence models` lists them under each agent. One that is none of the agent's is refused: connect()
                raises InvalidRequest (a 400), the ones there are in its details["choices"] - or, with wait=False,
                wait_until_ready() or the first act() does. A robot-use agent's alone: refused for a server of your own,
                and by the platform for a deployment of your own





    observe     the function act() reads the robot with: one that returns the observation, as observe() takes it -
                read_sensors_user. With it, each act() calls it on the thread that calls act() - and, with record=, each
                move() on its own - never on another and never two at once, so a camera or a motor bus that is not safe
                from two threads needs nothing more - and asks with what it
                returned, pinned to it; after a wait in the act - a worker starting, a line, its connection made again
                - it calls it once more, never twice. Where the call before an act still runs (one it gave up on), the
                act waits for that call to end before it calls the function, and it waits for that and for its answer
                5 s at most from when it began, raising then - Unavailable, details.reason "waited" - so your loop has
                its control back: an answer that comes after is handed to no act. What it raises is raised as it is. A loop may still observe()
                between acts, for a policy that reads every step. None: act() goes on what observe() handed over, as
                ever
    max_observation_age_s
                the oldest observation an act may be answered from, in seconds: 2.0, say. For a robot that moving by an
                old picture could harm - one that moves fast, next to people or to what breaks. Its age counts from
                observe() called, or act() begun to read the robot, to when act() hands the answer back, whatever takes
                the time: the connection, the policy, your own loop. A frame your code kept before that is older by as
                long, and so is each step of an answer by when your loop plays it. At that age act() waits no longer:
                it raises Unavailable, details.reason "waited", which says how old the observation is, what took the
                time and what to do, and an answer that comes after is handed to no act. Where the policy reads every
                observation and the connection carries fewer than the cameras make, each act waits for all those not up
                yet, several seconds of them, and raises past this number - until observe() has refused one for them
                (Unavailable, details.reason "backlog") and a camera on a thread of its own goes on: from then on it
                refuses as many as it takes for the acts to be answered within this number. Smaller pictures, or fewer,
                keep up. It only ever stops an act sooner: with observe=, 5 s stops it still. None, the default: a loop
                that calls observe() itself is answered however long its policy takes, and, on a connection that takes
                seconds to carry each observation, from one that is seconds old, where it is answered at all
    catch_up    what comes first once a network that was out for more than 5 s is back, for a policy that reads every
                observation. True, the default: its episode goes on, and it reads each one your robot made meanwhile, in
                order; your robot stands still until they are up. False: your robot acts at once. What it made meanwhile
                is left out, which a warning says, and its policy begins a new episode from the newest observation: what
                it remembered is gone, an instruction that came with the first alone too. A policy that reads each act's
                newest observation acts at once either way
    move        the function that writes one step to your motors - arm_user.move_to - which policy.move(step) calls,
                once, on the thread that called it, with the step as it was handed, after checking it: every number
                finite, and what limits= declares. A step that fails is not written: move() raises StepRefused saying
                which number is off and by how much, and every move() after it raises StepRefused until
                policy.reset(at). What the function raises is raised as it is, never tried again, and stops move() the
                same way. Nothing calls it but move(): no thread of the SDK's, no timer. With arm=, a step is what the
                arm's action() hands back; without, a row of the policy's answer. None: no move()
    limits      what the motors take, for move() to check each step against, kept on this machine: a dict of "unit"
                ("rad", "deg", ... - one for every number, or one for each), "low" and "high" - one number for each
                number of a step, shaped as a step - and, where a value may move only so far from one step to the next,
                "max_step" - one number, or one for each. Each step then holds one number at each cell low declares,
                each within its low and high, and within its max_step of the step written before it - or of
                policy.reset(at), which says where the arm reads now and is called before the first move() where
                max_step is declared. A key of a step that holds no number ("thinking") goes as it is. With one of the
                platform's arms, nothing else holds a step to its joints' limits. Needs move=; None: only that every
                number is finite
    record      a folder of this machine to record the robot in, "./towels-runs": a LeRobot v3.0 dataset, which
                `sequence train` reads, at the policy's hz, which it declares. Each policy.move(step) then reads the
                robot once more, with observe='s function on the thread that called it, before the step is checked -
                hold no lock around move() that this function takes - and a step that was written is a frame: what the
                robot saw, and what its motors took. policy.end_episode(success=) ends an episode and labels it;
                policy.move(step, intervention=True) is a step a person drove. An episode begins with its first act() or
                observe(), or with the first step a person drove: those that bring the arm home before it are moved, not
                recorded, and need no label. Each episode says which version of the policy answered it, as
                policy.version does. No step waits for the disk: an episode written slower than the robot makes
                it is not kept, which a warning says. A folder recorded in before is gone on with. With arm=, the frames
                are in the robot's own units, which `sequence train --arm` turns into the policy's. Nothing of it leaves
                this machine. Needs observe=, move=, pyarrow (pip install 'sequence-ai[data]') and Python 3.10 or later;
                None: nothing is recorded
    wait        whether connect() waits for the policy to be ready before it returns, as wait_until_ready() does: True,
                the default - within startup_timeout_s where it is set, else 600 s, and on for a start that the platform
                says gets nearer, 1800 s at most; a line on stderr every 30 s says how long it has waited, how long it
                may and about how long is left, and Ctrl-C stops it.
                False returns at once - for a program that connects several robots before it waits for each. Given
                several names it returns their handles at once, whatever wait= says: call wait_until_ready() on each
    base_url    the platform's address (sequence-cloud's), for a policy by its name or an arm by its name
    *more, api_key, on_queue
                a deployment on GS's platform by its name, connect("my_policy_user"), and its options: sequence-cloud's,
                which `pip install sequence-ai` installs with it on every machine one of its wheels installs on
                (`sequence doctor` says whether this is one; sequence_cloud.api.by_name says them all)

    Use it as a context manager: a Policy that is never closed leaks a socket.

        with sequence_ai.connect("http://my-gpu_user:8000", token="...") as policy_user:   # the one it printed
            policy_user.observe(frame_user)
            actions_user = policy_user.act()

    connect() asks the address what it serves and waits until it is ready (wait=); the first observe() or act() opens
    the stream. A robot names nothing of the policy's: its control
    rate, how many steps of an answer are valid and when the next is asked for are the policy's to declare
    (@sequence_ai.policy(hz=, action_chunk_valid_len=, action_chunk_replan_at=)), and what differs between robots goes
    in their observations.
    """
    for name in (model, *more):
        _not_an_address(name)
    if observe is not None and not callable(observe):

        raise InvalidRequest(f"observe= is the function act() reads the robot with - one that returns the observation, "
                             f"as observe() takes it - not {type(observe).__name__}")
    from .act.oldest import oldest_of

    oldest_s = oldest_of(max_observation_age_s)
    if not isinstance(catch_up, bool):
        raise InvalidRequest("catch_up= is True or False - whether a policy that reads every observation reads what "
                             f"your robot made while its network was out before your robot acts again - not {catch_up!r}")
    gate = None
    if move is not None or limits is not None:
        from .act.gate import gate_of

        gate = gate_of(move, limits)
    recording = None
    if record is not None:
        from .act.record import recording_of

        recording = recording_of(record, observe, move)
        observe = recording.observe
    if arm is not None:


        from .arms.robot import read_ref

        read_ref(arm)

    unlimited = (arm, (model, *more), move is not None) if arm is not None and limits is None else None
    if lines is not None:
        lines = _lines_of(lines, address="://" in model)
    from ._core import video_check
    from ._core.marked_observe import PICTURES, say_pictures
    from ._core.server_token import token_of

    if pictures not in PICTURES:
        raise InvalidRequest(f"pictures= is one of {', '.join(map(repr, PICTURES))}, not {pictures!r}")
    say_pictures(pictures)
    video_check.ahead()
    if "://" in model:


        unused = [name for name, given in (("api_key", api_key if arm is None else None), ("on_queue", on_queue))
                  if given is not None]
        if unused:
            raise InvalidRequest(f"{unused[0]}= is the platform's, and {model} is a server of your own: it is reached "
                                 "with its token= (sequence serve --token), and it has no line to wait in")
        if language_model is not None:





            raise InvalidRequest(f"language_model= is the platform's, and {model} is a server of your own: it runs the "
                                 "policy it serves - a language model is chosen for one of the platform's robot-use "
                                 "agents, connected to by its name")
        return _ready(_own_server(model, more, timeout_s, token_of(token), fingerprint=fingerprint, lines=lines,
                                  pictures=pictures, startup_timeout_s=startup_timeout_s, on_warming=on_warming,
                                  on_stale=on_stale, on_resume=on_resume,
                                  arm=_loaded(arm, api_key=api_key, base_url=base_url, timeout_s=timeout_s)),
                      observe, wait, gate, unlimited, recording, oldest_s, catch_up)
    if fingerprint is not None:

        raise InvalidRequest(f"fingerprint= pins the certificate of a server of your own, reached at its https:// "
                             f"address; {model!r} is a name of the platform's, whose connection the platform pins")
    api = first("sequence_ai.api")
    if api is None:
        raise MissingPackage(f"connect({model!r}) names a deployment on GS's platform: an address of a server of your "
                             "own is http://... - a name is sequence-cloud's, GS's client for its platform",
                             hint=connect_install())
    from ._core.direct import placed_at_once



    with placed_at_once(wait and not more):
        policy = api.by_name(model, *more, api_key=api_key, base_url=base_url, timeout_s=timeout_s,
                             startup_timeout_s=startup_timeout_s, token=token, on_warming=on_warming,
                             on_queue=on_queue, on_stale=on_stale, on_resume=on_resume, lines=lines,
                             pictures=pictures, **({"arm": arm} if arm is not None else {}),


                             **({"language_model": language_model} if language_model is not None else {}))
    return _ready(policy, observe, wait, gate, unlimited, recording, oldest_s, catch_up)


def _ready(policy: Any, observe: Callable[[], Any] | None, wait: bool, gate: Any = None,
           unlimited: tuple | None = None, recording: Any = None, oldest_s: float | None = None,
           catch_up: bool = True) -> Any:
    """connect()'s handle, made either way - a server of your own's, a deployment's (sequence-cloud's by_name, which
    takes none of these): act() reading the robot with `observe`; move() writing through `gate` - the one gate of each
    handle one connect() made, as they drive one robot's motors; `unlimited`, (arm=, the policies, whether move= was
    given) as the robot wrote them where it gave no limits=: told where nothing checks that arm's steps (arms.unlimited);
    `recording`, connect(record=)'s, where the steps move() writes go; `oldest_s`, connect(max_observation_age_s=)'s,
    which each handle holds its acts to; `catch_up`, connect(catch_up=)'s; and, `wait`, the policy waited for until it is
    ready (Policy._connect_wait). Whatever ends that wait - its bound, Ctrl-C, an error - closes the connection first,
    then is raised: nothing is left open for a handle the robot never got but the report of how its connect ended, on its
    way (Reporter.close_behind)."""
    handles = policy if isinstance(policy, tuple) else (policy,)
    costs = [cost for cost in (getattr(handle, "_cost", None) for handle in handles) if cost is not None]
    for cost in costs[1:]:
        cost.motion = costs[0].motion
    try:
        if observe is not None:
            chain = getattr(policy, "_chain", None)
            if chain is None:
                raise InvalidRequest(f"observe= is act()'s, and this connection's handle ({type(policy).__name__}) "
                                     "has no act() that reads the robot")
            chain(observe)
        if oldest_s is not None:
            for handle in handles:
                holds = getattr(handle, "_no_older_than", None)
                if holds is None:
                    raise InvalidRequest(f"max_observation_age_s= is act()'s, and this connection's handle "
                                         f"({type(handle).__name__}) has no act() that holds to it")
                holds(oldest_s)
        if not catch_up:
            for handle in handles:
                catches_up = getattr(handle, "_catches_up", None)
                if catches_up is None:
                    raise InvalidRequest(f"catch_up= is observe()'s, and this connection's handle "
                                         f"({type(handle).__name__}) has no observe()")
                catches_up(False)
        if gate is not None:
            for handle in handles:
                through = getattr(handle, "_move_through", None)
                if through is None:
                    raise InvalidRequest(f"move= is move()'s, and this connection's handle ({type(handle).__name__}) "
                                         "has no move()")
                through(gate, recording)
            if getattr(handles[0], "arm", None) is not None:
                from .arms.unlimited import guards_too

                guards_too(handles[0].arm)
        if unlimited is not None:
            from .arms.unlimited import say

            say(getattr(handles[0], "arm", None), *unlimited)
        if wait:
            waits = getattr(policy, "_connect_wait", None) or getattr(policy, "wait_until_ready", None)
            if waits is not None:
                waits()
    except BaseException:
        for handle in handles:
            behind = getattr(getattr(handle, "_act_reporter", None), "close_behind", None)
            if behind is not None:
                behind()
            close = getattr(handle, "close", None)
            if close is not None:
                close()
        raise
    return policy


def _loaded(arm: Any, *, api_key: str | None, base_url: str | None, timeout_s: float | None) -> Any:
    """connect(arm=) for a server of your own: the arm named (sequence_ai.arms.robot.load) - the copy this machine
    keeps, with no key and nothing asked, else the newest, read from the platform's arms with the account's key, or with
    none for the platform's own; a folder of this machine as it is at this connect - the robot's arm, whatever server
    its policy is on - or None for none."""
    if arm is None:
        return None
    from ._core.transport import DEFAULT_TIMEOUT_S
    from .arms.robot import load

    return load(arm, api_key=api_key, base_url=base_url, timeout_s=None if timeout_s is None else min(timeout_s, DEFAULT_TIMEOUT_S))


def _own_server(url: str, more: tuple, timeout_s: float | None, token: str | None = None, *,
                fingerprint: str | None = None,
                lines: list[str] | dict[str, str] | None = None, pictures: str = "exact",
                startup_timeout_s: float | None = None, on_warming: Callable[[float, float], None] | None = None,
                on_stale: Callable[[Stale], None] | None = None,
                on_resume: Callable[[Stale], None] | None = None, arm: Any = None) -> Policy:
    """connect()'s way to a policy server of your own: the platform's own Policy on its address - the same robot's
    stream, its control plane answered here (_core/own_server.OwnGateway) - and nothing of the platform asked or told:
    `fingerprint`: an https:// server's certificate, the one its ping, stream and acts accept (_pinned) - pinned as the
    platform's workers are, by the SHA-256 of its DER bytes, never by a CA.
    `token`, given, is sent to it (serve(token=...)), never an api_key - a script whose address is changed to another's
    server would hand that server the account's key. (A GPU's follow token, which let a robot into a rented GPU's allow
    list, went with GPU follow.)"""
    if more:
        raise InvalidRequest(f"a policy server of your own is connected to alone: connect({url!r}) takes no other name")
    from urllib.parse import urlsplit, urlunsplit

    from ._core.warn import warn

    from ._core.own_server import PUT_IN, address_wrong, placeholder

    for address in (url, *(lines.values() if isinstance(lines, dict) else ())):
        wrong = address_wrong(address)
        if wrong is not None:
            raise InvalidRequest(f"{address} is no address: {wrong}. Put in the address sequence serve prints as it "
                                 "starts, such as http://127.0.0.1:8000")
    parts = urlsplit(url)
    if placeholder(parts.hostname):





        raise InvalidRequest(f"{url} has a placeholder where its address goes: {PUT_IN}")
    if parts.path not in ("", "/") or parts.query or parts.fragment:

        bare = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        warn(f"connect(): {url} has a path, which a server's address does not take: connecting to {bare}")
        url = bare


    fingerprint = _pinned(url, fingerprint)
    pinged = _pinged(url, token, timeout_s, fingerprint)
    if fingerprint is None:
        _warn_public([url, *(lines.values() if isinstance(lines, dict) else ())])

    from ._core.direct import DirectConnection
    from ._core.own_server import OwnGateway
    from .act import Policy

    name = _named(pinged) or _name_of(url)
    gateway = OwnGateway(url, token=token, fingerprint=fingerprint, pinged=pinged)
    return Policy(DirectConnection(gateway, model=name, timeout_s=timeout_s, lines=lines, pictures=pictures),
                  model=name, startup_timeout_s=startup_timeout_s, on_warming=on_warming, on_stale=on_stale,
                  on_resume=on_resume, arm=arm)


def _pinged(url: str, token: str | None, timeout_s: float | None, fingerprint: str | None = None) -> Any:
    """The answer of the server at `url` to its GET /ping within _ASK_S - the policy it names (_named), what its
    OwnGateway reads of it - or None where nothing answered: taken for a policy server that is starting, as connect()
    always took an address. Over HTTPS the token goes only on a connection to the certificate `fingerprint` pins:
    another certificate raises CertPinError, at once."""
    import httpx

    from ._core.own_server import ask
    from ._core.pinned_tls import build_pinned_ssl_context

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    verify: Any = build_pinned_ssl_context(fingerprint) if fingerprint else True
    try:
        return ask(url.rstrip("/"), headers, verify=verify, timeout_s=min(_ASK_S, timeout_s or _ASK_S), initial=True)
    except httpx.HTTPError:
        return None
    except CertPinError as refused:


        raise CertPinError(f"the server at {url} presented another certificate than fingerprint= pins, and nothing "
                           "was sent to it: a machine between the robot and it may be answering in its place, or the "
                           "server's certificate was made again - it prints its fingerprint as it starts",
                           retryable=False) from refused


def _pinned(url: str, fingerprint: str | None) -> str | None:
    """connect()'s fingerprint= for a server of your own at `url`: needed for https://, which is reached on that
    certificate alone, and given as 64 hex digits (pinned_tls.normalize_fingerprint: colons or spaces as openssl prints
    them, any case); refused for http://, which nothing encrypts. InvalidRequest for either refusal, CertPinError for
    one that is no SHA-256."""
    from urllib.parse import urlsplit

    from ._core.pinned_tls import normalize_fingerprint

    if urlsplit(url).scheme.lower() == "https":
        if fingerprint is None:
            raise InvalidRequest(f"{url} is reached over HTTPS on its own certificate: give its SHA-256 fingerprint, "
                                 f"the one the server printed as it started - connect({url!r}, fingerprint=...). One "
                                 "that printed none was started without --tls: start it with --tls, or give its "
                                 "http:// address where the network between is your own")
        return normalize_fingerprint(fingerprint)
    if fingerprint is not None:
        raise InvalidRequest(f"fingerprint= pins the certificate of an https:// server, and {url} is http://, which "
                             "nothing encrypts: connect to its https:// address (serve(tls=True), sequence serve "
                             "--tls)")
    return None


def _warn_public(urls: list[str]) -> None:
    """One warning naming each of `urls` that is http:// to a public address (_public): what is sent there - the
    token, the observations, the actions - crosses the internet as it is, for any network on the way to read or
    change."""
    plain = [url for url in urls if _public(url)]
    if not plain:
        return
    from ._core.warn import warn

    warn(f"connect(): {', '.join(plain)} {'is a public address' if len(plain) == 1 else 'are public addresses'}, and "
         "nothing sent over http:// is encrypted - the token, the observations and the actions cross the internet as "
         "they are. Start the server with tls=True (sequence serve --tls) and connect to its https:// address with "
         "the fingerprint it prints: connect(url, token=..., fingerprint=...)")


def _public(url: str) -> bool:
    """Whether `url` is http:// to an address reached across the internet: one globally routable (ipaddress's
    is_global) - its host's IP, or any address its name resolves to. Not this machine's loopback, a private network
    (10/8, 172.16/12, 192.168/16, fc00::/7), link-local, shared (100.64/10, a carrier's or a VPN's) or a range kept for
    documentation; a name that does not resolve says nothing either way."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme.lower() != "http" or not parts.hostname:
        return False
    try:
        return ipaddress.ip_address(parts.hostname).is_global
    except ValueError:
        pass
    try:
        found = socket.getaddrinfo(parts.hostname, parts.port or 80, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return False
    return any(ipaddress.ip_address(info[4][0]).is_global for info in found)



_SCHEMELESS = re.compile(r"[^/]*:\d{1,5}|\d{1,3}(\.\d{1,3}){3}|localhost|\[[0-9a-fA-F:.]+\](:\d{1,5})?")


def _not_an_address(name: Any) -> None:
    """InvalidRequest for a name that is an address written without http://, before anything is asked of the
    platform: taken for a policy's name, it would go to the platform's gateway with the account's key."""
    if isinstance(name, str) and "://" not in name and _SCHEMELESS.fullmatch(name.strip()):
        raise InvalidRequest(f"{name!r} is an address, not a policy's name: did you mean "
                             f"connect(\"http://{name.strip()}\")? A policy server of your own is reached by its URL")


def _lines_of(lines: Any, *, address: bool) -> list[str] | dict[str, str]:
    """connect()'s `lines`, checked before anything opens: two or more network interfaces this machine has - a list, or,
    to a server of your own (`address`), a dict of each one's own address of it. InvalidRequest naming what is wrong."""
    from .network import bind as _bind

    if isinstance(lines, dict) and not address:
        raise InvalidRequest("lines= as a dict gives each line its own address of a server of your own; a policy "
                             "reached by its name is reached at the address the platform gives: "
                             "lines=[\"eth0\", \"wwan0\"]")
    names = list(lines)
    if len(names) < 2 or not all(isinstance(n, str) and n for n in names):
        raise InvalidRequest(f"lines= names two or more of this machine's network interfaces, and {lines!r} does not")
    for name in names:
        try:
            _bind.check(name)
        except OSError as e:
            raise InvalidRequest(f"lines=: {e}") from None
    if isinstance(lines, dict):
        bad = [n for n, to in lines.items() if not isinstance(to, str) or "://" not in to]
        if bad:
            raise InvalidRequest(f"lines=: each line's address is a URL, as connect()'s is; {bad[0]!r} has "
                                 f"{lines[bad[0]]!r}")
        return {n: to.rstrip("/") for n, to in lines.items()}
    return names


def _named(pinged: Any) -> str | None:
    """The policy a server of one's own names on its /ping (serve()'s "policy": sequence serve's class and act function), as a
    name is written - the name its Policy goes by; None where its /ping did not answer 200, or named none."""
    from ._core import which

    try:
        said = pinged.json() if pinged is not None and pinged.status_code == 200 else None
    except ValueError:
        return None
    return which.name_of(said.get("policy")) if isinstance(said, dict) else None


def _name_of(url: str) -> str:
    """The name a Policy on a server of one's own goes by where its /ping names no policy: its host and port, as a name
    is written ("10.0.0.5-8000")."""
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{parts.hostname or 'server'}-{parts.port or ''}").strip("-._")
    return (name or "server")[:64]


def read_record(path: str) -> Iterator[dict[str, Any]]:
    """
    The items a recording file holds - what a policy server of your own's recorder saved
    (sequence_ai.network.record.save) - in order: one msgpack map after another, which any msgpack reader reads too (its
    first map the file's header, "kind" "recording"). Read a chunk at a time, so a file of hours is never held whole.
    """
    from ._core import recorder as _recorder

    return _recorder.read(path)


def __getattr__(name: str) -> Any:
    """`sequence_ai.network` and `sequence_ai.engine` are imported when first used, so a robot that
    only connects loads none of them; and the platform's names (models, account, gpu, ...) are sequence-cloud's, there
    once it is installed - as chat() with a model of the platform's is sequence-cloud's to answer (chat/infer.py hands
    it over), chat(server=...) staying this package's own.

    `serve` is none of them: `sequence serve` serves a @seq.policy class, and runs sequence_ai.engine.serve to do it.

    The names re-exported flat that this file does not import itself (_LAZY: Policy, Video, encode, ...) are read from
    their modules here, the first time each is asked for, and bound in the module, so the package imports none of the
    robot's client with it: what reads the contract alone (sequence_ai.base) loads pydantic and no httpx.
    And the names a policy is written with (_SEQ_NAMES, _SEQ_CLOUD_NAMES: policy, infer, Image, deploy, ...) are seq's,
    read from seq as each is asked for (_from_seq), so seq is imported by the first of them and never by a robot."""


    where = _LAZY.get(name)
    if where is not None:
        value = getattr(importlib.import_module(where, __name__), name)
        globals()[name] = value
        return value


    if name in ("network", "engine", "act", "markers"):
        return importlib.import_module(f".{name}", __name__)


    if name in _CLOUD_NAMES:
        api = first("sequence_ai.api")
        if api is not None and name in getattr(api, "__all__", ()):
            return getattr(api, name)
        raise AttributeError(needs_cloud(f"sequence_ai.{name}"))


    if name in _SEQ_NAMES or name in _SEQ_CLOUD_NAMES:
        return _from_seq(name)



    spec = None if name.startswith("__") else importlib.util.find_spec(f"{__name__}.{name}")
    if name.startswith("__") or (spec is not None and spec.origin is not None):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    api = first("sequence_ai.api")
    if api is not None and name in getattr(api, "__all__", ()):
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _from_seq(name: str) -> Any:
    """seq's `name`, a name a policy is written with (_SEQ_NAMES, _SEQ_CLOUD_NAMES), read from seq as it is asked for:
    the same object, so `@sequence_ai.policy` is `@seq.policy`.

    Where seq cannot load, one sentence says why and what works, as seq_launch says it for the command line, never a
    traceback out of seq's imports: Python 3.9 - a robot's, where the client works - or an environment without pydantic,
    which `pip install sequence-ai` installs on 3.10 or later. An ImportError, not an AttributeError: `from sequence_ai
    import policy` would turn an AttributeError into "cannot import name 'policy'", its sentence lost. With seq loaded,
    a name of sequence-cloud's it lacks says where it is by the name it was asked by, as this package's own platform
    names say it (needs_cloud).
    

"""
    asked = f"sequence_ai.{name} is for writing a policy"
    if sys.version_info < (3, 10):

        raise ImportError(f"{asked}, which needs Python 3.10+ (this is {sys.version_info[0]}.{sys.version_info[1]}). "
                          "The robot client works here: sequence_ai.connect(...). To write a policy, use a Python "
                          "3.10+ environment and pip install sequence-ai there.", name="seq")
    try:
        import seq
    except ModuleNotFoundError as exc:

        missing = (exc.name or "").split(".")[0]
        if missing not in _SEQ_NEEDS:
            raise
        raise ImportError(f"{asked}, which imports {missing}: pip install sequence-ai installs it on Python 3.10+, and "
                          "it cannot be imported here. Reinstall it: pip install --force-reinstall sequence-ai",
                          name=missing) from None
    try:
        return getattr(seq, name)
    except AttributeError:

        if name in _SEQ_CLOUD_NAMES:
            raise AttributeError(needs_cloud(f"sequence_ai.{name}")) from None
        raise


def _seq_loads() -> bool:
    """Whether seq can be imported here, found without importing it (dir() imports nothing): Python 3.10 or later, and
    pydantic installed with pydantic_core, the one version 2 imports - found by their specs alone: none where an
    environment has one blocked, and no pydantic_core beside a pydantic 1 or what an uninstall left of one, where help()
    and inspect.getmembers() would meet the ImportError of each name listed.
    """
    try:
        return sys.version_info >= (3, 10) and all(importlib.util.find_spec(n) is not None for n in _SEQ_NEEDS)
    except ValueError:
        return True


def __dir__() -> list[str]:
    """What `dir(sequence_ai)` lists - what a shell completes after `sequence_ai.`: the names it exports and its
    subpackages; with sequence-cloud installed, the platform's names it adds; and, where this Python can load seq
    (_seq_loads), the names a policy is written with (_SEQ_NAMES), with sequence-cloud's on seq beside its own."""
    api = first("sequence_ai.api")
    modules = {n for n, v in globals().items() if isinstance(v, types.ModuleType) and not n.startswith("_")}
    added = set(getattr(api, "__all__", ())) if api is not None else set()

    seqs = (_SEQ_NAMES | (_SEQ_CLOUD_NAMES if api is not None else frozenset())) if _seq_loads() else frozenset()
    return sorted(set(__all__) | modules | {"__version__"} | added | seqs)
