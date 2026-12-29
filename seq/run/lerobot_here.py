"""
The LeRobot of this computer: the one this Python has, where it keeps its calibrations, and the other Pythons here that
have one.

Nothing of LeRobot is imported here and no other Python is run: it takes seconds to import, and what an environment that
is not this one would do is not known.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from sequence_ai._core.printable import shell_word


_CONDAS = ("~/miniconda3", "~/anaconda3", "~/miniforge3", "~/mambaforge", "~/micromamba", "/opt/miniconda3",
           "/opt/anaconda3", "/opt/homebrew/Caskroom/miniforge/base", "/opt/homebrew/Caskroom/miniconda/base")
_VENVS = (".venv", "venv", "~/lerobot/.venv", "~/lerobot/venv", "~/.venv")


@dataclass(frozen=True)
class LeRobot:
    version: str
    calibration: Path
    drives: bool

    @property
    def release(self) -> Tuple[int, ...]:
        return tuple(int(n) for n in re.findall(r"\d+", self.version)[:3])


@dataclass(frozen=True)
class Elsewhere:
    """An environment of this computer, not the one this runs in, that has LeRobot."""

    name: str
    path: Path
    conda: bool
    version: str


def here() -> Optional[LeRobot]:
    """The LeRobot of this Python, None without one."""
    try:
        version = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        return None

    drivers = {name: importlib.util.find_spec(name) is not None for name in ("rustypot", "scservo_sdk")}
    ours = LeRobot(version, _calibration(), False)
    return replace(ours, drives=drivers["rustypot" if ours.release >= (0, 7) else "scservo_sdk"])


def elsewhere() -> List[Elsewhere]:
    """Every other environment here with a LeRobot, those of conda first."""
    seen, found = {Path(sys.prefix).resolve()}, []
    for conda, path in _environments():
        real = path.resolve()
        if real in seen:
            continue
        seen.add(real)
        if version := _lerobot_in(path):
            found.append(Elsewhere(_name(path, conda), path, conda, version))
    return found


def installs(env: Path) -> str:
    """What installs a package into `env`: one made by `uv venv`, as LeRobot's guide has it now, has no pip."""
    return next((f"{pip} install" for pip in ("pip", "pip3") if (env / "bin" / pip).exists()), "uv pip install")


def updates(env: Path) -> str:
    """What puts the newest sequence-ai into `env`: one that is there already may be from before `sequence run`. uv is
    not told -U, which moves numpy as well, and LeRobot does not work with the newest."""
    uv = "uv pip install -P sequence-ai sequence-ai"
    return uv if installs(env).startswith("uv") else f"python -m pip install -U sequence-ai || {uv}"


def updates_this() -> str:
    """What puts the newest sequence-ai into the Python that runs this, whichever one this terminal takes for `python`."""
    python = shell_word(sys.executable or "python3")
    if importlib.util.find_spec("pip") is None:
        return f"uv pip install --python {python} -P sequence-ai sequence-ai"
    return f"{python} -m pip install -U sequence-ai"


def home() -> Path:
    """The folder it keeps what it records in, worked out as every release of LeRobot does."""
    hub = os.path.expandvars(os.path.expanduser(
        os.getenv("HF_HOME", os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "huggingface"))))
    return Path(os.getenv("HF_LEROBOT_HOME", os.path.join(hub, "lerobot"))).expanduser()


def _calibration() -> Path:
    return Path(os.getenv("HF_LEROBOT_CALIBRATION", home() / "calibration")).expanduser()


def _environments() -> Iterator[Tuple[bool, Path]]:
    """Whether it is conda's, and where it is."""
    if active := os.getenv("CONDA_PREFIX"):
        yield True, Path(active)
    try:
        listed = Path("~/.conda/environments.txt").expanduser().read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        listed = []
    yield from ((True, Path(line.strip())) for line in listed if line.strip())
    for root in (Path(c).expanduser() for c in _CONDAS):
        yield True, root
        yield from ((True, env) for env in _under(root / "envs"))
    if active := os.getenv("VIRTUAL_ENV"):
        yield False, Path(active)
    yield from ((False, Path(v).expanduser().absolute()) for v in _VENVS)


def _under(folder: Path) -> List[Path]:
    try:
        return sorted(folder.iterdir())
    except OSError:
        return []


def _lerobot_in(env: Path) -> Optional[str]:
    """The version of the LeRobot installed in `env`, by the folder pip names after it."""
    try:
        for site in (*env.glob("lib/python3.*/site-packages"), env / "Lib" / "site-packages"):
            for info in site.glob("lerobot-*.dist-info"):
                return info.name[len("lerobot-"):-len(".dist-info")]
    except OSError:
        pass
    return None


def _name(path: Path, conda: bool) -> str:
    if conda:
        if path.parent.name == "envs":
            return path.name
        return "base" if (path / "envs").is_dir() else str(path)
    return path.parent.name if path.name.lstrip(".") in ("venv", "env") else path.name
