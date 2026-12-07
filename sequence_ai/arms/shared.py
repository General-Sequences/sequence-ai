# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An arm's modules shared with the robot's own code: what the robot imports of the arm it connected to is the module that
arm runs, wherever the file's bytes are that version's - so `from arm import ArmProbeError` and `except ArmProbeError:`
catch what the arm raises, imported before the connect or after it.

In one sentence: robot.load(...) has a version's folder → adopted(): a module the robot imported before its connect
from a copy of that version - its arm.py of the same bytes, in a folder that holds every file of the version, each of
the same bytes - is the arm, imported once → else the version's own arm.py, imported from its folder (check.arm_class) →
share(): from then on an import whose file is the version's arm.py, or a file of a copy of it, byte for byte, is handed
the module the arm runs → a local copy that differs is said once and imported as it is: its classes are not the
version's, which the RobotArm's module holds.

WHY by bytes: the robot runs the version it connected to, checked by its sha256. A module of the same bytes is the same
code, so either copy may be the one both use; one that differs is never run in the version's place.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import threading
import warnings
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Set, Tuple

__all__ = ["adopted", "quiet", "share"]

ENTRY = "arm.py"


def _sha(path: Path) -> Optional[str]:
    """The sha256 of the file at `path`, or None where there is none."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _real(path: str) -> Path:
    return Path(os.path.realpath(path))


def _declares(path: Path, name: str) -> bool:
    """Whether the arm.py at `path` names its @seq.arm class `name` - read, never run."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(k.arg == "name" and isinstance(k.value, ast.Constant)
                                              and k.value.value == name for k in node.keywords):
            return True
    return False


class _Version:
    """One version a robot runs: its name and number, its folder, the sha256 of each .py file at the top of it, its
    arm module and the modules of its own files it imported (`own`, by file), and `home`, the folder its modules were
    imported from - its own, or the robot's copy it adopted."""

    def __init__(self, name: str, version: int, folder: Path, module: ModuleType, home: Path,
                 own: Dict[str, ModuleType]) -> None:
        self.name, self.version = name, version
        self.folder, self.home = _real(str(folder)), _real(str(home))
        self.module, self.own = module, dict(own)
        self.py = {p.name: _sha(p) for p in self.folder.glob("*.py")}
        self.entry = self.py.get(ENTRY)

    def module_of(self, rel: str) -> Optional[ModuleType]:
        """The module the arm runs for its file `rel`: its arm module for arm.py, else the one it imported of that
        file - kept as it was imported, or found by its file in sys.modules."""
        if rel == ENTRY:
            return self.module
        if rel in self.own:
            return self.own[rel]
        want = self.home / rel
        for mod in list(sys.modules.values()):
            file = getattr(mod, "__file__", None)
            if isinstance(file, str) and file.endswith(rel) and _real(file) == want:
                return mod
        return None


class _Alias(importlib.abc.Loader):
    """A loader that hands the import the module the arm runs, as it is: never executed again, its own spec kept."""

    def __init__(self, module: ModuleType) -> None:
        self.module = module
        self.spec = getattr(module, "__spec__", None)

    def create_module(self, spec):  # noqa: ANN001 - importlib's signature
        return self.module

    def exec_module(self, module: ModuleType) -> None:
        # the import machinery set the alias's spec on it: the module keeps the one it was imported with
        if self.spec is not None:
            module.__spec__ = self.spec


class _Finder(importlib.abc.MetaPathFinder):
    """On sys.meta_path once a robot runs an arm: an import whose file is a .py file of a version the robot runs - or of
    a copy of it, whose arm.py is the version's bytes - and the same bytes as the version's, is handed the module the
    arm runs (_Alias); any other import is the next finder's. A local copy that differs is said once (say)."""

    def __init__(self) -> None:
        self.versions: List[_Version] = []
        self.said: Set[Tuple[str, str, str]] = set()
        self.lock = threading.RLock()
        self.local = threading.local()

    def say(self, path: Path, name: str, version: int) -> None:
        """Said once a file, a version: the local copy at `path` differs from the version the robot runs, whose classes
        are what it raises."""
        key = (str(path), name, str(version))
        with self.lock:
            if key in self.said:
                return
            self.said.add(key)
        warnings.warn(f"{path} differs from {name}@v{version}, which this robot runs: what the arm raises is of that "
                      f"version's classes, so `except` with one of this file's does not catch it - push {path.parent} "
                      "(sequence arm push) and connect to the version it makes, or catch the running version's own: "
                      "policy.arm.module.<its class>", UserWarning, stacklevel=3)

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001 - importlib's signature
        rel = fullname.rpartition(".")[2] + ".py"
        with self.lock:
            # the newest connect first: a version connected to again runs the module that connect made
            versions = [v for v in reversed(self.versions) if rel in v.py]
        if not versions or getattr(self.local, "asking", False):
            return None
        self.local.asking = True            # the path finder below never asks this one again meanwhile
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self.local.asking = False
        if spec is None or not isinstance(spec.origin, str) or not spec.origin.endswith(".py"):
            return None
        origin = _real(spec.origin)
        if origin.name != rel:
            return None
        home = origin.parent
        for v in versions:
            if home in (v.folder, v.home):
                module = v.module_of(rel)       # its own file by another name: the module the arm runs
            else:
                anchor = _sha(home / ENTRY)
                if anchor != v.entry:
                    if rel == ENTRY and anchor is not None and _declares(home / ENTRY, v.name):
                        self.say(home / ENTRY, v.name, v.version)
                    continue
                if _sha(origin) != v.py.get(rel):
                    self.say(origin, v.name, v.version)
                    continue
                module = v.module_of(rel)
            if module is not None:
                return importlib.util.spec_from_loader(fullname, _Alias(module), origin=str(origin))
        return None


_FINDER = _Finder()


class quiet:
    """While a version's own arm.py runs (check._imported), its imports are its own: the finder hands them nothing -
    another version of the same bytes is not the one it is importing for."""

    def __enter__(self) -> None:
        self.was = getattr(_FINDER.local, "asking", False)
        _FINDER.local.asking = True

    def __exit__(self, *exc: object) -> None:
        _FINDER.local.asking = self.was


def adopted(name: str, version: int, folder: Path) -> Optional[ModuleType]:
    """The module the robot imported before its connect of a copy of `name`@v`version`, whose files are in `folder`:
    one whose file is an arm.py of the same bytes, in a folder that holds every file of the version with the same
    bytes - None where there is none. A copy whose arm.py names the same arm and differs, or whose other files do, is
    said (its classes are not the version's) and never run."""
    from .package import files_of

    folder = _real(str(folder))
    entry = _sha(folder / ENTRY)
    files: Optional[Dict[str, Optional[str]]] = None
    same: List[ModuleType] = []
    for key, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        # the robot's own imports alone: never an arm this SDK imported from its downloads (check.arm_class's names)
        if not isinstance(file, str) or os.path.basename(file) != ENTRY or key.startswith("_seq_arm_"):
            continue
        path = _real(file)
        if path.parent == folder:
            continue
        if _sha(path) != entry:
            if _declares(path, name):
                _FINDER.say(path, name, version)
            continue
        if files is None:
            files = {rel: _sha(folder / rel) for rel in files_of(folder)}
        # what the arm runs and reads: every file but a .py file of the copy this process never imported - the
        # robot's own program pushed beside the arm is no part of it
        home = path.parent
        imported = {_real(f).relative_to(home).as_posix() for k, m in list(sys.modules.items()) if k != "__main__"
                    for f in [getattr(m, "__file__", None)] if isinstance(f, str) and _real(f).is_relative_to(home)}
        differ = [rel for rel, sha in files.items()
                  if (not rel.endswith(".py") or rel in imported) and _sha(home / rel) != sha]
        if differ:
            _FINDER.say(path.parent / differ[0], name, version)
            continue
        same.append(mod)
    return same[0] if same else None


def share(name: str, version: int, folder: Path, module: ModuleType, home: Path,
          own: Optional[Dict[str, ModuleType]] = None) -> None:
    """From now on an import of `name`@v`version`'s files - `module` its arm, `own` the modules of its other files it
    imported, `home` where they were imported from - or of a copy of them, byte for byte, is handed those modules
    (_Finder)."""
    v = _Version(name, version, folder, module, home, own or {})
    with _FINDER.lock:
        _FINDER.versions = [w for w in _FINDER.versions if (w.folder, w.home) != (v.folder, v.home)] + [v]
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)
