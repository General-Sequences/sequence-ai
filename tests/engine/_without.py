# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""Python as a machine that lacks a package has it, for the tests of what is said and done there."""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def without(package: str, code: str, *args: str) -> str:
    """What `code` prints in a Python of its own, started at the repository's root, that finds no `package`, as where it
    is not installed.
    WHY a process: one looks for a package once and keeps the answer - pyarrow for pandas at its first array, the client
    for zstandard at its first picture - so a package hidden in the tests' own stays hidden from the tests after it, and
    is not from what had looked before. And never None in sys.modules: a compiled module takes that for the package."""
    hidden = ("from importlib.machinery import PathFinder\n_find = PathFinder.find_spec\n"
              "PathFinder.find_spec = lambda name, path=None, target=None: "
              f"None if name == {package!r} else _find(name, path, target)\n")
    ran = subprocess.run([sys.executable, "-c", hidden + code, *args], cwd=ROOT, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout
