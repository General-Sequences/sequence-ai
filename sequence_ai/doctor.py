

"""
What this machine has for sequence-ai, and what it lacks: run it where a policy or a robot's program runs, and paste its
lines into a question about a machine where something does not work.

    sequence doctor
    python -m sequence_ai.doctor          # where `seq` does not run (a robot's Python 3.9)

Each line is one thing a policy or a robot here may need, marked `ok`, `no` (the line says how to get it) or `--` (not
something this machine needs, or nothing to read it with):

    sequence-ai      its version, and this Python's
    sequence-cloud   GS's client for its platform, which comes with sequence-ai where one of its wheels installs: its
                     version, of sequence-ai's own release
    pydantic         what the policy contract and the observation format stand on, on Python 3.10 or later
    GPU              the cards nvidia-smi lists, and whether torch reaches them: a CPU build of torch on a machine with
                     cards runs a policy on the CPU
    torch            its version, and the CUDA it was built for
    speed-ups        which of serve()'s speed-ups this machine can run (sequence_ai.engine.optimize)
    flash-attn       installed or not: many policies' attention kernels, which sequence-ai leaves to them
    PyAV             what observe() encodes a Video, Depth or Tactile item with
    zstd             what large arrays are compressed with: Python 3.14's own, else zstandard; zlib without either
    GS's platform    whether this machine reaches GS's API (its /v1/health): said in no time, and named
                     "(SEQUENCES_BASE_URL)" when that variable chose the address rather than the package's default

It changes nothing here, and times nothing: `sequence check` says what is on between this machine and a server, and `sequence
serve --time` how fast a policy runs here. Exit status: 0 when no line is `no`, 1 when one is.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from typing import Any, List, NamedTuple, Optional

__all__ = ["DESCRIPTION", "Row", "main", "report", "run"]


DESCRIPTION = ("What this machine has for sequence-ai, and what it lacks: its versions, its GPU and torch, the "
               "speed-ups it can run, the packages a policy or a robot uses, and whether it reaches GS's platform.")


class Row(NamedTuple):
    """One line: `status` "ok", "no" or "--", the thing read, and what was found."""
    status: str
    name: str
    detail: str


def _version(dist: str) -> Optional[str]:
    """`dist`'s installed version, None where it is not installed."""
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _cloud_made_here() -> bool:
    """Whether one of sequence-cloud's compiled wheels installs here - CPython 3.10 or later on macOS, Linux x86_64 and
    aarch64, Windows AMD64 today - read off sequence-ai's own requirement on it as a name of the platform's reads it
    (_core/plugins.py), where this kept a copy of the list that could say otherwise (tests/test_doctor.py).
    
"""
    from ._core.plugins import lacks

    return not lacks()


def _packages() -> List[Row]:
    sdk = _version("sequence-ai") or "dev"
    python = f"Python {platform.python_version()} ({platform.python_implementation()})"
    rows = [Row("ok", "sequence-ai", f"{sdk}, {python}")]
    cloud = _version("sequence-cloud")
    if cloud is None:
        rows.append(Row("no", "sequence-cloud", "not installed: pip install -U sequence-ai brings it here")
                    if _cloud_made_here() else
                    Row("--", "sequence-cloud", "not made for this machine: sequence-ai's own parts are all there is"))
    elif cloud.split(".")[:2] == sdk.split(".")[:2] or sdk == "dev":
        rows.append(Row("ok", "sequence-cloud", cloud))
    else:
        rows.append(Row("no", "sequence-cloud", f"{cloud}, of another release than sequence-ai {sdk}: pip install -U "
                                                "sequence-ai"))


    pydantic = _version("pydantic")
    if pydantic is not None:
        rows.append(Row("ok", "pydantic", pydantic))
    elif sys.version_info < (3, 10):
        rows.append(Row("--", "pydantic", "Python 3.10 or later: a robot's connection does without it"))
    else:
        rows.append(Row("no", "pydantic", "not installed: pip install -U sequence-ai"))
    return rows


def _nvidia_smi() -> Optional[List[str]]:
    """The cards nvidia-smi lists, by name; None where there is no nvidia-smi, or it answers nothing."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in out.splitlines() if line.strip()]


def _torch() -> Any:
    """torch, imported, where it is installed; else None."""
    if importlib.util.find_spec("torch") is None:
        return None
    import torch

    return torch


def _counted(cards: List[str]) -> str:
    """Each kind of card once, in order, with how many where there are more: "8 x NVIDIA H100 80GB HBM3"."""
    return ", ".join((f"{cards.count(card)} x " if cards.count(card) > 1 else "") + card
                     for card in dict.fromkeys(cards))


def _gpu() -> List[Row]:
    cards, torch = _nvidia_smi(), _torch()
    cuda = torch is not None and torch.cuda.is_available()
    them = "it" if len(cards or ()) == 1 else "them"
    if cuda:
        each = []
        for d in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(d)
            each.append(f"{torch.cuda.get_device_name(d)} (compute capability {major}.{minor})")
        gpu = Row("ok", "GPU", f"{_counted(each)}: torch reaches {'it' if len(each) == 1 else 'them'}")
    elif cards and torch is not None:
        gpu = Row("no", "GPU", f"{_counted(cards)} here, and torch reaches none of {them}: torch {torch.__version__} "
                               "is a build without CUDA - install the CUDA build for this machine (pytorch.org says "
                               "the command)")
    elif cards:
        gpu = Row("--", "GPU", f"{_counted(cards)} here; torch is not installed to reach {them}")
    elif torch is not None and getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)():
        gpu = Row("--", "GPU", "no NVIDIA card here: torch reaches this Mac's GPU (MPS), which serve()'s speed-ups "
                               "do not use")
    else:
        gpu = Row("--", "GPU", "no NVIDIA card here: a policy runs on the CPU")
    if torch is None:
        return [gpu, Row("--", "torch", "not installed: a policy written with torch needs it"),
                Row("--", "speed-ups", "serve()'s speed-ups are torch's, on a CUDA GPU")]
    built = f"built for CUDA {torch.version.cuda}" if torch.version.cuda else "a build without CUDA"
    rows = [gpu, Row("ok", "torch", f"{torch.__version__}, {built}")]
    if not cuda:
        return rows + [Row("--", "speed-ups", "serve()'s speed-ups run on a CUDA GPU")]
    from sequence_ai.engine.compiled import tensorrt_install

    here = ["cuda_graphs", "whole_graph"]
    if importlib.util.find_spec("triton") is not None:
        here.append("torch_compile")
    if importlib.util.find_spec("torch_tensorrt") is not None:
        here.append("tensorrt")
    if any(torch.cuda.get_device_capability(d) >= (8, 9) for d in range(torch.cuda.device_count())):
        here.append("precision fp8")
    lacks = [*(["torch_compile: pip install triton"] if "torch_compile" not in here else []),
             *([f"tensorrt: {tensorrt_install()}"] if "tensorrt" not in here else []),
             *(["fp8: a GPU of compute capability 8.9 or later"] if "precision fp8" not in here else [])]
    return rows + [Row("ok", "speed-ups", ", ".join(here) + (f" (not: {'; '.join(lacks)})" if lacks else ""))]


def _kernels_and_codecs() -> List[Row]:
    rows = []
    flash = _version("flash-attn")
    rows.append(Row("ok", "flash-attn", flash) if flash else
                Row("--", "flash-attn", "not installed: only a policy that uses it needs it"))
    av = _version("av")
    if av:
        rows.append(Row("ok", "PyAV", av))
    elif sys.version_info < (3, 10):
        rows.append(Row("--", "PyAV", "Python 3.10 or later: a robot on 3.9 sends no Video item"))
    else:
        rows.append(Row("no", "PyAV", "not installed, and observe() of a Video, Depth or Tactile item needs it: pip "
                                      "install -U sequence-ai"))
    zstandard = _version("zstandard")
    if sys.version_info >= (3, 14):
        rows.append(Row("ok", "zstd", "Python's own compression.zstd"))
    elif zstandard:
        rows.append(Row("ok", "zstd", f"zstandard {zstandard}"))
    else:
        rows.append(Row("--", "zstd", "neither Python 3.14's own nor zstandard: large arrays go as zlib"))
    return rows


def _health(url: str) -> int:
    """The status GS's API answers its /v1/health with, asked the way every command and a robot's REST ask it: through
    the proxy its address has, by the package's one rule (proxy.client). Before, this alone read the proxy variables
    (httpx.get), and said the platform answered while every command went around the proxy. {dev loop #70: sys3-186
    12-10, 18 of 19 commands sent the proxy nothing, `sequence doctor` alone went through it}
"""
    from sequence_ai._core import proxy

    with proxy.client(timeout=10.0) as asking:
        return asking.get(url).status_code


def _platform() -> Row:
    """Whether GS's API answers its /v1/health from here - at SEQUENCES_BASE_URL where it is set - said in no time, the
    host named with "(SEQUENCES_BASE_URL)" when that variable chose it, so a line says which API a key is checked by.

    WHY the variable is named: a key is good on the API that made it alone, and a key made on another of GS's APIs was
    refused 401 "invalid or revoked api key" by the default one with nothing in the line to say which answered (dev loop
    item #21, USER LEAD 12-09: dev's key, no SEQUENCES_BASE_URL, this line "api.generalsequences.com answers"). With
    the variable unset the line is as it was.
"""
    import httpx

    from sequence_ai._core.transport import DEFAULT_BASE_URL

    named = os.environ.get("SEQUENCES_BASE_URL")
    base = (named or DEFAULT_BASE_URL).rstrip("/")

    host = httpx.URL(base).host + (" (SEQUENCES_BASE_URL)" if named else "")
    try:
        status = _health(base + "/v1/health")
    except httpx.HTTPError as e:
        if getattr(e, "through", None) is not None:
            return Row("no", "GS's platform", f"{host} not reached: {e}")
        return Row("no", "GS's platform", f"{host} not reached ({type(e).__name__}): this machine's network or proxy "
                                          "stops it")
    if status == 200:
        return Row("ok", "GS's platform", f"{host} answers")
    return Row("no", "GS's platform", f"{host} answered {status}")


def _proxy() -> Row:
    """The way a connection to GS's platform goes from here - directly, or through which proxy, named by which variable
    (proxy.route: this machine's own proxy settings are never gone by) - and that a robot's stream goes the same way
    to its worker's port 8080, which many company proxies refuse: `sequence check <deployment>` opens one. A proxy
    this package does not use (SOCKS) is a "no".

 """
    from sequence_ai._core import proxy
    from sequence_ai._core.transport import DEFAULT_BASE_URL

    base = (os.environ.get("SEQUENCES_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    try:
        through = proxy.proxy_for(base)
    except proxy.ProxyFailed as exc:
        return Row("no", "proxy", str(exc))
    if through is None:
        return Row("--", "proxy", "none for GS's platform: this machine connects to it directly")
    return Row("ok", "proxy", f"GS's platform is reached {proxy.route(base)}; a robot's stream goes through it to its "
                              "worker's port 8080, which many company proxies refuse - `sequence check <deployment>` "
                              "opens one")


def run() -> "tuple[List[Row], int]":
    """This machine read (the module's docstring): its rows, and the exit status they give."""
    rows = [*_packages(), *_gpu(), *_kernels_and_codecs(), _proxy(), _platform()]
    return rows, (1 if any(row.status == "no" for row in rows) else 0)


def report(args: Optional[argparse.Namespace] = None) -> int:
    """This machine's lines, printed: the exit status - what `sequence doctor` and `python -m sequence_ai.doctor` both end
    with."""
    rows, status = run()
    width = max(len(row.name) for row in rows)
    print("sequence-ai doctor: this machine\n")
    for row in rows:
        print(f"  {row.status:<3} {row.name:<{width}}  {row.detail}")
    return status


def main(argv: Optional[List[str]] = None) -> None:
    """`python -m sequence_ai.doctor`, which `sequence doctor` is too: the module's docstring."""
    argparse.ArgumentParser(prog="python -m sequence_ai.doctor", description=DESCRIPTION).parse_args(argv)
    raise SystemExit(report())


if __name__ == "__main__":
    main()
