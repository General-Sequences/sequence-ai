"""
`seq.container_policy` - an image from a public registry, run as it is on a GPU of the platform's, its port reached from
the robot's machine: any program that serves over TCP, in any protocol, nothing of the image read or rebuilt.

In one sentence: a module assigns `seq.container_policy(seq.Image.from_registry(ref), start=..., port=..., ready=...)`
to a name at its top → `sequence deploy policy.py --gpu L4` finds it by reading the file (seq.discover: kind
"container", the deployment named by that name unless --name gives another) and imports it → the platform pulls the
image, runs `start` (else the image's own ENTRYPOINT and CMD) and calls it ready once `ready` answers a GET with 200, or
once `port` takes a connection → `sequence connect <name>` opens that port on the robot's machine, and the robot's own
client connects to it there.
WHY a call and not a decorator: there is no class of the author's to decorate - the image is the whole of it, and nothing
of the platform's goes into it. WHY no gpu=: where it runs is the deploy's, on its command line, as a @seq.policy's is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

from seq.errors import PolicyDefinitionError
from seq.image import Image


DEFAULT_PORT = 8000


@dataclass(frozen=True)
class ContainerPolicy:
    """What `seq.container_policy` declares: the image, the command it starts with (None: the image's own), the port it
    serves on and the path that answers once it serves (None: its port taking a connection). `name` is the deployment's,
    set from the name the module assigns it to when a deploy loads it (seq.loading.load_folder)."""

    image: Image
    start: Optional[tuple[str, ...]]
    port: int
    ready: Optional[str]
    name: Optional[str] = None

    @property
    def ref(self) -> str:
        """The registry reference the platform pulls, as it was written."""
        return str(self.image._base)

    def image_spec(self) -> Any:
        """The deployment's image: the reference alone - nothing built over it, nothing added to it."""
        from sequence_ai.base.contract import ImageSpec

        return ImageSpec(base=self.ref)

    def container_spec(self) -> Any:
        """The deployment's container block (sequence_ai.base.ContainerSpec)."""
        from sequence_ai.base.contract import ContainerSpec

        return ContainerSpec(start=list(self.start) if self.start is not None else None, port=self.port,
                             ready=self.ready)


def container_policy(image: Image, *, start: Union[str, Sequence[str], None] = None, port: int = DEFAULT_PORT,
                     ready: Optional[str] = None) -> ContainerPolicy:
    """A container policy, assigned to a name at the top of a module: `pi05_user =
    sequence_ai.container_policy(sequence_ai.Image.from_registry("ghcr.io/acme/pi05-server:2026-12"),
    ready="/healthz")`, deployed with `sequence deploy policy.py --gpu L4` and reached with
    `sequence connect pi05-user` - the deployment named by the name, in lower case with hyphens.

    `image`: `sequence_ai.Image.from_registry(ref)` with nothing added - a public image, pulled and run as it is.
    `start`: the command it runs, a list of its arguments, or a string run by /bin/sh -c; None runs the image's own
    ENTRYPOINT and CMD.
    `port`: the port it serves on inside the container, 1-65535 (default 8000).
    `ready`: a path that answers a GET with 200 once it serves (`/healthz`); None calls it ready once its port takes a
    connection.

    Raises PolicyDefinitionError where any of them is not one it can run."""
    return ContainerPolicy(image=_as_is(image), start=_command(start), port=_port(port), ready=_ready(ready, port))


def _as_is(image: Any) -> Image:
    """`image` when it is a registry reference with nothing added: the platform pulls it and runs it as it is, so a step,
    a Dockerfile or a Python of the SDK's would be built by nothing."""
    if not isinstance(image, Image):
        raise PolicyDefinitionError(f"container_policy takes the image as Image.from_registry(ref) makes it, not "
                                    f"{type(image).__name__}")
    added = [what for what, has in (("a Dockerfile", image._dockerfile is not None), ("steps", bool(image._steps)),
                                    ("python=", image._python is not None),
                                    ("clear_entrypoint=", bool(image._clear_entrypoint)),
                                    ("a build context", image._context is not None),
                                    ("local files", bool(image._locals or image._pysources))) if has]
    if added or image._base is None:
        raise PolicyDefinitionError("a container policy runs its image as it is: give Image.from_registry(ref) with "
                                    "nothing added - this image has " + (", ".join(added) or "no registry reference"))
    return image


def _command(start: Any) -> Optional[tuple[str, ...]]:
    """`start` as the arguments the container runs: a string run by /bin/sh -c, a list as it is, None the image's
    own."""
    if start is None:
        return None
    if isinstance(start, str):
        if not start.strip():
            raise PolicyDefinitionError("start is the command the container runs: an empty one runs nothing - leave "
                                        "start out to run the image's own")
        return ("/bin/sh", "-c", start)
    if isinstance(start, (list, tuple)) and start and all(isinstance(arg, str) for arg in start):
        return tuple(start)
    raise PolicyDefinitionError(f"start is the command the container runs: a string, or a list of its arguments as "
                                f"strings - not {start!r}")


def _port(port: Any) -> int:
    """`port` when the container may serve on it: any port a process listens on, nothing kept out."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise PolicyDefinitionError(f"port is the port the container serves on, a whole number from 1 to 65535 - not "
                                    f"{port!r}")
    return port


def _ready(ready: Any, port: int) -> Optional[str]:
    """`ready` when it is a path the platform's check can ask: the contract's own rule (sequence_ai.base.ContainerSpec),
    its words said as this call's."""
    if ready is None:
        return None
    if not isinstance(ready, str):
        raise PolicyDefinitionError(f"ready is a path that answers a GET with 200 once the container serves, as "
                                    f"/healthz - not {ready!r}")
    from pydantic import ValidationError
    from sequence_ai.base.contract import ContainerSpec

    try:
        ContainerSpec(port=port, ready=ready)
    except ValidationError as exc:
        said = exc.errors()[0]
        raise PolicyDefinitionError(str((said.get("ctx") or {}).get("error") or said.get("msg"))) from None
    return ready
