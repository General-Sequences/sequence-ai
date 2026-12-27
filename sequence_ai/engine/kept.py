# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a policy server keeps on disk so that the next one starts sooner: the programs JAX compiled, what the policy's own
code compiled, and which speed-ups optimize()'s checks turned on.

    from sequence_ai.engine import kept

    kept.jax_cache()                                # before jax is imported: JAX keeps what it compiles on disk
    kept.leave_out_cpu_programs()                   # before the policy's file is: but what jaxlib reads back wrong
    kept.compiled_dir("towels", [code, weights])    # before the policy is built: SEQ_COMPILED_DIR, for what it compiles
    fast = kept.checked_once(policy, examples)      # optimize(), its checks run once for this policy on this machine

`sequence serve` does all of it by default, and serve() the last. Everything is under ~/.cache/sequence-ai:

    jax        the programs JAX compiled where it has a GPU, in JAX's own format and under its own keys (the
               computation, the GPU, jaxlib): at most 4 GiB, what was unused longest removed first as a server starts.
               Where JAX_COMPILATION_CACHE_DIR is set, JAX keeps them there, and nothing here is touched.
    compiled   what a policy compiled itself - a TensorRT engine its constructor builds where it finds none - and put in
               the folder SEQ_COMPILED_DIR names, as on the platform: one for each policy and what it is built from, at
               most 4 GiB of the ones it had before, what was unused longest removed first. Where SEQ_COMPILED_DIR is
               set, it is that folder, and nothing here is touched.
    optimize   a small file for each policy checked, with the switches its checks turned on: at most 8 MiB.

Delete any of them to clear it; the next start compiles, or checks, again.

In one sentence: JAX_COMPILATION_CACHE_DIR is set to a folder here that can be written, held to its size, before the
policy's code imports jax → a PyTorch policy's modules, their code, weights, the observations, batch sizes, switches,
GPU, driver and versions name a file (_fingerprint) → where it is there, optimize.apply() puts in place what it says,
with no check run; where it is not, is damaged, or cannot be put in place, whatever it put in place is taken out,
optimize() checks the policy as it always does, and the file is written.

WHY only the switches that keep the outputs exactly the same: apply() still captures each new shape beside eager mode
and keeps it only when its output is the same, byte for byte, so a file that says too much can cost time and never an
answer. One that changes the outputs is held to your tolerance on your observations, so it is checked at every start;
what it builds is kept already (compiled.py, fp8.py).
WHY a check that turned nothing on is kept for a week, and one that failed (no memory, a capture refused) not at all:
both can come from what else ran on the GPU then, and a speed-up should not stay off for that.
WHY a GPU's own graphs are captured again at each start: a CUDA graph lives in the process that captured it.

Standard library only at import; torch is imported where it is used, and jax never.
"""
from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping, Optional

from .compiled import CACHE

__all__ = ["jax_cache", "jax_on_a_cpu", "leave_out_cpu_programs", "compiled_dir", "compiled_apart", "checked_once",
           "trim"]

JAX_MOST = 4 << 30                # the most bytes of JAX's compiled programs kept
JAX_ASKS = "jax._src.compilation_cache"    # JAX's module it asks, of each program it compiles, whether that is kept
COMPILED_ENV = "SEQ_COMPILED_DIR"
COMPILED_MOST = 4 << 30           # the most bytes kept of what a policy compiled itself before it changed
VERDICTS_MOST = 8 << 20           # the most bytes of checks' files kept: thousands of them
OFF_FOR_S = 7 * 24 * 3600.0       # how long a check that turned nothing on is kept
FORMAT = 1                        # what a file holds, and how its name is made: a change of either is a new number
PIECE = 16 << 20                  # the most numbers of a weight copied at once to measure it: 64 MB in float32
_FAILED = re.compile(r"raised|failed|could not")      # a switch left off by a failure, not by what its check found


# ── JAX's compiled programs ──────────────────────────────────────────────────────────────────────────────────────────
def jax_cache(environ: Optional[MutableMapping[str, str]] = None, *, folder: Optional[Path] = None,
              most: Optional[int] = None, say: Callable[[str], Any] = print) -> Optional[Path]:
    """
    Have JAX keep the programs it compiles in `folder` (~/.cache/sequence-ai/jax), for the next start to read instead of
    compiling them again. Set in `environ` (this process's), which JAX reads as it is imported: call it before anything
    imports jax. The folder is first held to `most` bytes (4 GiB).

    Returns the folder; None, and nothing changed, where JAX was told its own folder (JAX_COMPILATION_CACHE_DIR; empty,
    none) or to keep nothing (JAX_ENABLE_COMPILATION_CACHE=false), where it runs on a CPU (jax_on_a_cpu), or where the
    folder cannot be written, which is said: the policy then compiles as it would have.

    WHY nothing on a CPU: some releases of jaxlib read back other numbers there (leave_out_cpu_programs).

    WHY the folder is written to first: JAX makes it as it compiles the first program, and one it cannot make fails
    that compile.
    WHY a folder made here is its owner's alone: JAX runs the programs it reads there, so no one else may write one.
    WHY no cache of XLA's own beside JAX's (JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none, where it is not set): XLA puts
    its folder's path in each program's options and so in its key, and a program kept under one folder would not be
    found under another.
    WHY not JAX's own limit (JAX_COMPILATION_CACHE_MAX_SIZE): it needs a package of its own, and fails without it.
    """
    environ = os.environ if environ is None else environ
    if "JAX_COMPILATION_CACHE_DIR" in environ or jax_on_a_cpu(environ) or \
            environ.get("JAX_ENABLE_COMPILATION_CACHE", "").strip().lower() in ("0", "false", "f", "no", "n", "off"):
        return None
    folder = CACHE / "jax" if folder is None else Path(folder)
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    except OSError as exc:
        say(f"{folder} cannot be written ({exc.strerror or exc}): what JAX compiles is not kept for the next start - "
            "set JAX_COMPILATION_CACHE_DIR to a folder that can be")
        return None
    trim(folder, JAX_MOST if most is None else most)
    environ["JAX_COMPILATION_CACHE_DIR"] = str(folder)
    environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "none")
    return folder


def jax_on_a_cpu(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether JAX runs on this machine's CPU, known before jax is imported: it is told to (JAX_PLATFORMS=cpu), there is
    no NVIDIA GPU here or it is shown none (CUDA_VISIBLE_DEVICES empty), or the jax installed cannot use one:
    `pip install jax` alone brings no jax-cuda12-plugin."""
    from importlib import metadata

    environ = os.environ if environ is None else environ
    first = (environ.get(name, "").split(",")[0].strip().lower() for name in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"))
    if "cpu" in first or environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1") or not _driver():
        return True
    held = ((dist.metadata["Name"] or "", dist.version or "") for dist in metadata.distributions())
    return not any(re.fullmatch(r"jax[-_.]cuda\d+[-_.]plugin", name, re.I) or (name.lower() == "jaxlib" and
                   "cuda" in version) for name, version in held)


def leave_out_cpu_programs() -> None:
    """
    From here on this process's JAX neither keeps nor reads back a program it compiled for a CPU, whatever folder it was
    told, where the jaxlib installed reads one back wrong (0.5.1 to 0.6.0): what a policy computes on the CPU of a
    machine with a GPU (`jax.jit(f, backend="cpu")`, jax.default_device), or all of it where its code sets JAX to the
    CPU. A GPU's are kept as they were. Call it before the policy's file is imported; called again, it changes nothing.

    WHY: a loop whose number of turns is not known as it compiles is read back as one of no turns: the program answers
    with where the loop began, and nothing says so (jax-ml/jax#31733).
    WHY in JAX's own code: it asks there of each program, by the backend it is for, whether it is kept, and has no
    setting for a CPU's alone.
    WHY as JAX imports that code, and jax is not imported here: JAX reads its settings as it is imported, and a
    policy's own code may set them first.
    """
    try:
        jaxlib = tuple(map(int, re.findall(r"\d+", importlib.metadata.version("jaxlib"))[:3]))
    except Exception:  # noqa: BLE001 (none installed, or one that does not say which it is)
        return
    if not (0, 5, 1) <= jaxlib < (0, 6, 1):
        return
    if JAX_ASKS in sys.modules:                  # imported to its end first, where another thread is still at it
        _without_a_cpus(importlib.import_module(JAX_ASKS))
    elif not any(isinstance(finder, _JaxAsks) for finder in sys.meta_path):
        sys.meta_path.insert(0, _JaxAsks())


def _without_a_cpus(asks: Any) -> None:
    """JAX's module, whose word on whether a program is kept is no for a CPU's from here on."""
    used = asks.is_cache_used
    if hasattr(used, "leaves_out_a_cpus"):
        return

    def is_cache_used(backend: Any) -> bool:
        return backend.platform != "cpu" and used(backend)

    is_cache_used.leaves_out_a_cpus = True
    asks.is_cache_used = is_cache_used


class _JaxAsks(importlib.abc.MetaPathFinder):
    """On sys.meta_path: JAX_ASKS is found where it is, and once it ran, leaves out a CPU's programs (_without_a_cpus);
    any other import is the next finder's."""

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001 - importlib's signature
        spec = importlib.machinery.PathFinder.find_spec(fullname, path) if fullname == JAX_ASKS else None
        if spec is not None and spec.loader is not None:
            loader = spec.loader

            def exec_module(module: Any) -> None:
                del loader.exec_module                 # its own again, which every module of a zip shares
                loader.exec_module(module)
                _without_a_cpus(module)

            loader.exec_module = exec_module
        return spec


def trim(folder: Path, most: int) -> None:
    """`folder`'s files held to `most` bytes in all: while they are more, the one unused longest is removed (last read
    or written: on a file system that records no reads, last written). One that cannot be removed is left."""
    found = []
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue                          # removed meanwhile, by another server
            found.append((max(st.st_atime, st.st_mtime), st.st_size, path))
    total = sum(size for _, size, _ in found)
    for _, size, path in sorted(found):
        if total <= most:
            return
        try:
            os.unlink(path)
        except OSError:
            continue
        total -= size


# ── what the policy compiles itself ──────────────────────────────────────────────────────────────────────────────────
_named: Optional[str] = None      # the folder compiled_dir last named in the environment: any other there is yours


def compiled_dir(policy: str, built_from: Any = None, environ: Optional[MutableMapping[str, str]] = None,
                 *, folder: Optional[Path] = None, most: Optional[int] = None,
                 say: Callable[[str], Any] = print) -> Path:
    """
    The folder `policy`'s own code keeps what it compiles in, named by SEQ_COMPILED_DIR in `environ` (this process's)
    as it is on the platform's workers: call it before the policy is built. Where SEQ_COMPILED_DIR is set, it is the
    folder you named, and nothing is changed.

    There is one in `folder` (~/.cache/sequence-ai/compiled) for each policy, what it is `built_from` (its code and its
    weights, as JSON), what is installed here and the GPUs: changed in any of them, it starts with an empty folder, as
    a deployment does. Those it had before are held to `most` bytes (4 GiB). It is a new folder, gone as this process
    ends, for a policy no later start may read (`built_from` None: a training's, whose weights change, and one's whose
    file is only being imported), and where the folder cannot be written, which is said.

    WHY one for each: a policy builds its engine where it finds none, and one built from other weights loads all the
    same, and acts as they did.
    """
    global _named
    environ = os.environ if environ is None else environ
    if environ.get(COMPILED_ENV) and environ[COMPILED_ENV] != _named:
        return Path(environ[COMPILED_ENV])
    here = None
    if built_from is not None:
        of = json.dumps([built_from, _installed(), _gpus()]).encode()
        each = (CACHE / "compiled" if folder is None else Path(folder)) / policy
        here = each / hashlib.sha256(of).hexdigest()[:16]
        try:
            here.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=here):
                pass
            os.utime(here)
            _hold(each, COMPILED_MOST if most is None else most, but=here)
        except OSError as exc:
            say(f"{here} cannot be written ({exc.strerror or exc}): what {policy} compiles itself is not kept for the "
                f"next start - set {COMPILED_ENV} to a folder that can be")
            here = None
    if here is None:
        here = Path(tempfile.mkdtemp(prefix="sequence-ai-compiled-"))
        atexit.register(shutil.rmtree, here, ignore_errors=True)
    _named = environ[COMPILED_ENV] = str(here)
    return here


@contextlib.contextmanager
def compiled_apart(environ: Optional[MutableMapping[str, str]] = None) -> Iterator[None]:
    """SEQ_COMPILED_DIR an empty folder until this ends, and then what it was, one you named too: for a policy that one
    process builds of several weights, one after the other, each of which would act by the engine of the first."""
    global _named
    environ = os.environ if environ is None else environ
    was, named = environ.get(COMPILED_ENV), _named
    with tempfile.TemporaryDirectory(prefix="sequence-ai-compiled-") as here:
        _named = environ[COMPILED_ENV] = here
        try:
            yield
        finally:
            _named = named
            if was is None:
                environ.pop(COMPILED_ENV, None)
            else:
                environ[COMPILED_ENV] = was


def _installed() -> list[str]:
    """Each package installed here with its version: an engine loads in the version it was built by alone."""
    return sorted({f"{d.metadata['Name']} {d.version}" for d in importlib.metadata.distributions()})


def _gpus() -> list[str]:
    """The machine's NVIDIA GPUs by name, as the kernel says them, or none where it does not: an engine loads on the
    generation it was built on alone."""
    try:
        return sorted(line.strip() for card in Path("/proc/driver/nvidia/gpus").glob("*/information")
                      for line in card.read_text().splitlines() if line.startswith("Model"))
    except OSError:
        return []


def _hold(folder: Path, most: int, *, but: Path) -> None:
    """`folder`'s folders held to `most` bytes in all, `but` left out: while they are more, the one used longest ago is
    removed, whole, as half an engine is found by its policy and does not load. An empty one goes a day after it was
    named, not before: another server may be building what it is to hold."""
    found = []
    for old in folder.iterdir():
        try:
            if old != but and old.is_dir():
                size = sum(path.stat().st_size for path in old.rglob("*") if path.is_file())
                found.append((old.stat().st_mtime, size, old))
        except OSError:
            continue                              # removed meanwhile, by another server
    total = sum(size for _, size, _ in found)
    for used, size, old in sorted(found):
        if total > most or (not size and used < _now() - 24 * 3600):
            shutil.rmtree(old, ignore_errors=True)
            total -= size


# ── what optimize()'s checks turned on ───────────────────────────────────────────────────────────────────────────────
def checked_once(policy: Callable[..., Any], examples: Any = None, *, batch: Optional[Iterable[int]] = None,
                 folder: Optional[Path] = None, say: Callable[[str], Any] = print,
                 capture: Optional[Callable[..., Any]] = None, **switches: Any) -> Any:
    """
    optimize(policy, examples, batch=..., **switches), its checks run once: what they turned on is kept in `folder`
    (~/.cache/sequence-ai/optimize), and the next call for the same policy - its modules, their code and weights - with
    the same observations, batch sizes and switches, on the same GPU, driver and versions, puts it in place without
    them (optimize.apply). Returns the Optimized either gives.

    Only a PyTorch policy whose checks have something to try (a CUDA GPU, an observation), with no switch on that
    changes its outputs; any other goes to optimize() as it is. A check that turned nothing on is kept for a week, and
    one that failed is not kept. A file never stops a start: one that cannot be read, or whose switches cannot be put
    in place, is checked again, and one that cannot be written only means checking again next time.
    """
    from .optimize import optimize

    batch = None if batch is None else list(batch)
    try:
        place, names = _place(policy, examples, batch, folder, capture, switches)
    except Exception:  # noqa: BLE001 (a policy whose files or weights cannot be read is checked, as it always was)
        place, names = None, {}
    found = None if place is None else _read(place)
    if found is not None:
        fast = _put_in_place(policy, names, found, say, capture)
        if fast is not None:
            return fast
    fast = optimize(policy, examples, batch=batch, say=say, **({} if capture is None else {"capture": capture}),
                    **switches)
    if place is not None and _worth_keeping(fast.report):
        _write(place, {"format": FORMAT, "checked": _now(), "report": fast.report})
    return fast


def _place(policy: Any, examples: Any, batch: Optional[list], folder: Optional[Path], capture: Any,
           switches: dict) -> tuple[Optional[Path], dict]:
    """The file this check is kept in, and what the policy reaches by name (optimize._namespace); None for a check
    that is not kept."""
    from . import cuda_graphs as graphs
    from .optimize import CHANGING, EXACT, Optimized, _digest, _examples, _namespace, check_switches

    if isinstance(policy, Optimized) or "torch" not in sys.modules:
        return None, {}
    asked = check_switches(**switches)
    on = {name: asked[name] is not False for name in EXACT}          # None, the default: tried on a PyTorch policy
    if any(asked[name] for name in CHANGING) or not any(on.values()):
        return None, {}
    import torch

    observations = _examples(examples)
    if not observations or not (capture is not None or torch.cuda.is_available()):
        return None, {}
    names = _namespace(policy)
    roots = graphs.modules_of(names)
    if not roots:
        return None, {}
    sizes = None if batch is None else sorted({int(n) for n in batch})
    named = _fingerprint(policy, names, roots, {"switches": on, "batch": sizes, "observations": _digest(observations)})
    return (CACHE / "optimize" if folder is None else Path(folder)) / f"{named}.json", names


def _fingerprint(policy: Any, names: dict, roots: dict, asked: dict) -> str:
    """What a check holds for: the machine (_machine), what was asked of it, each of the policy's modules by its place
    and class, its weights (each tensor's place, shape and dtype, and its measures: _measured), what it compiled itself,
    and the code of the modules' classes, of the policy's own class and of its function - each one's file, and its
    package's version.
    WHY what it compiled: a setting that no file of its code holds may turn torch.compile on or off, and the graphs one
    check kept, put in front of what is compiled now, end the server as it warms up."""
    from .cuda_graphs import compiled_in

    h = hashlib.sha256()

    def feed(*parts: Any) -> None:
        h.update(json.dumps([str(part) for part in parts]).encode())

    feed(FORMAT, *sorted(_machine(roots).items()), *sorted(asked.items()))
    code = {type(value).__module__ for value in names.values()} | {_function_module(policy)}
    for place, root in sorted(roots.items()):
        for name, module in root.named_modules():
            feed("module", place, name, type(module).__module__, type(module).__qualname__)
            code.add(type(module).__module__)
        for name, tensor in [*root.named_parameters(), *root.named_buffers()]:
            t = tensor.detach()
            feed("tensor", place, name, tuple(t.shape), t.dtype, _measured(t))
    for place, part in sorted(compiled_in(names).items()):
        feed("compiled", place, part.graphs)
    for package in sorted({name.partition(".")[0] for name in code - {None}}):
        feed("package", package, getattr(sys.modules.get(package), "__version__", None))
    for name in sorted(code - {None}):
        if name.partition(".")[0] == "torch":
            continue                              # torch's version says which code it is
        path = getattr(sys.modules.get(name), "__file__", None)
        if path and os.path.isfile(path):
            feed("code", name, hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return h.hexdigest()[:32]


def _measured(tensor: Any) -> list[float]:
    """A tensor's sum, its sum of squares and its largest magnitude, in float32, PIECE numbers at a time."""
    import torch

    pieces = []
    for piece in tensor.reshape(-1).split(PIECE) if tensor.numel() else ():
        values = piece.float()
        pieces.append(torch.stack([values.sum(), values.square().sum(), values.abs().amax()]))
    if not pieces:
        return []
    measures = torch.stack(pieces)
    return [*measures[:, :2].sum(dim=0).tolist(), measures[:, 2].amax().item()]


def _function_module(policy: Any) -> Optional[str]:
    """The module the policy's function is written in, behind a partial or a bound method."""
    while isinstance(policy, functools.partial):
        policy = policy.func
    function = inspect.unwrap(getattr(policy, "__func__", policy))
    return getattr(function, "__module__", None)


def _machine(roots: dict) -> dict:
    """The GPUs the policy's weights are on (any GPU, where none are), the driver, and the versions a check runs on."""
    import torch

    from sequence_ai import __version__

    gpus: list = []
    if torch.cuda.is_available():
        devices = sorted({t.device.index or 0 for root in roots.values() for t in [*root.parameters(), *root.buffers()]
                          if t.device.type == "cuda"}) or [torch.cuda.current_device()]
        for device in devices:
            p = torch.cuda.get_device_properties(device)
            gpus.append(f"{p.name}, compute capability {p.major}.{p.minor}, {p.total_memory} bytes")
    return {"gpus": gpus, "driver": _driver(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "sequence-ai": __version__}


def _driver() -> str:
    """The NVIDIA driver's version, as the kernel says it, or nvidia-smi where it does not; "" where neither does."""
    try:
        return Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    except (OSError, IndexError):
        pass
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _put_in_place(policy: Any, names: dict, found: dict, say: Callable[[str], Any], capture: Any) -> Any:
    """What a file's check turned on, put in place (optimize.apply): its Optimized. None where it is not all in place,
    with what is taken out again and why said, or where its check turned nothing on longer than a week ago."""
    from . import cuda_graphs as graphs
    from .optimize import Optimized, apply

    report = found["report"]
    if not report["on"]:
        until = found["checked"] + OFF_FOR_S
        if _now() >= until:
            return None
        say(f"optimize: nothing turned on, as a check on {_day(found['checked'])} found; it is checked again from "
            f"{_day(until)}")
        return Optimized(policy, {**report, "applied": True})
    lines: list[str] = []
    told: list[Callable[[str], Any]] = [lines.append]

    def tell(line: str) -> None:                  # held until all of it is in place, then said as it comes: a graph
        told[0](line)                             # put in place says through this for as long as it serves

    try:
        fast = apply(policy, report, say=tell, capture=capture)
        missing = [name for name in report["on"] if name not in fast.on]
        why = "; ".join(f"{name}: {fast.report['switches'][name]['why']}" for name in missing)
    except Exception as exc:  # noqa: BLE001 (whatever went wrong, the policy is checked again)
        fast, missing, why = None, True, graphs._error(exc, 160)          # on one line, cut where a word ends
    if not missing:
        told[0] = say
        for line in lines:
            say(line)
        return fast
    modules = (report["switches"].get("cuda_graphs") or {}).get("modules") or []
    whole = (report["switches"].get("whole_graph") or {}).get("call")
    try:
        graphs.uninstall(names, [path for path in [*modules, whole] if path])
    except Exception as exc:  # noqa: BLE001
        why = f"{why}; taking it out again: {graphs._error(exc, 160)}"
    say(f"optimize: what an earlier check turned on could not be put in place ({why}): checked again")
    return None


def _worth_keeping(report: dict) -> bool:
    """A check that turned something on that apply() can put in place again, or one that turned nothing on by what it
    found, not by a failure."""
    from .optimize import EXACT

    if report["on"]:
        return set(report["on"]) <= set(EXACT)
    return not any(_FAILED.search(str((report["switches"].get(name) or {}).get("why"))) for name in EXACT)


def _read(path: Path) -> Optional[dict]:
    """A kept check, or None where there is none or its file does not read as one."""
    from .optimize import EXACT

    try:
        found = json.loads(path.read_text())
        report = found["report"]
        whole = (found["format"] == FORMAT and isinstance(found["checked"], (int, float))
                 and isinstance(report["on"], list) and set(report["on"]) <= set(EXACT)
                 and isinstance(report["switches"], dict)
                 and all(isinstance(report["switches"][name], dict) for name in report["on"]))
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None
    return found if whole else None


def _write(path: Path, found: dict) -> None:
    """A check kept: written beside its place and moved there whole, then the folder held to its size."""
    part = path.parent / f".{path.name}.{os.getpid()}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(found, sort_keys=True))
        os.replace(part, path)
        trim(path.parent, VERDICTS_MOST)
    except (OSError, TypeError, ValueError):
        pass                                      # a check that cannot be kept only means checking again next time


def _now() -> float:
    return time.time()


def _day(at: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(at))
