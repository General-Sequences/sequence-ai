"""
The open sequence-ai's few doors for a package that adds to it - sequence-cloud, GS's own client for its platform: its
commands on `seq`, its names on `seq.*` and `sequence_ai.*`, and connect() and chat() by a name of the platform's. Each
door is a group of entry points, read once, the first that loads answering; with none installed the open package is all
there is, and a name of the platform's says what this machine lacks for it, or how to get it. No door is a sign-in: a
call is sent with the key alone.

    seq.commands       a module with register(ap, sub), split(argv), json_ok(args), prepare(args), dispatch(args) and
                       report(exc, command): its `seq` subcommands (seq/cli.py, seq/cli_parser.py)
    seq.api            a module whose __all__ are its names on `seq` (seq.deploy, seq.policy_list, ...)
    sequence_ai.api    a module whose __all__ are its names on `sequence_ai` (sequence_ai.models, ...), with
                       by_name(name, *more, **options) for connect() by a name - the connection after it the open
                       Policy - and chat(model, messages, **options) for chat() with a model of the platform's

What a machine lacks for sequence-cloud is read off sequence-ai's own requirement on it - pyproject.toml's line, its
marker as the installed metadata keeps it - with the marker's own grammar (PEP 508), so the machines named here are the
ones pip brings sequence-cloud to, and no list of them is kept anywhere else (tests/test_dependency_markers.py). But for
a free-threaded Python, which no marker names: sequence-cloud's compiled modules load on none.
"""
from __future__ import annotations

import functools
import operator
import os
import platform
import re
import shlex
import sys
import sysconfig
from importlib import metadata
from typing import Any


INSTALLS = "pip install -U sequence-ai brings it here"


@functools.lru_cache(maxsize=None)
def loaded(group: str) -> tuple[Any, ...]:
    """Every entry point of `group` loaded, in their names' order; one that does not load is said once and passed by."""
    out = []
    for ep in sorted(_points(group), key=lambda e: e.name):
        try:
            out.append(ep.load())
        except Exception as exc:
            from .warn import warn

            warn(f"{ep.value} did not load ({type(exc).__name__}: {exc}); sequence-ai goes on without it")
    return tuple(out)


def _points(group: str) -> tuple[Any, ...]:
    """The entry points of `group` on every Python the package runs on: 3.10 and later select them by group; 3.9's
    entry_points() takes no group and answers a dict of every group's, read here by its name."""
    every = _every(metadata.entry_points)
    return tuple(every.select(group=group)) if hasattr(every, "select") else tuple(every.get(group, ()))


@functools.lru_cache(maxsize=None)
def _every(read: Any) -> Any:
    """Every installed distribution's entry points, read once a process by `read` (importlib.metadata.entry_points),
    not again for each door: the same points, by the same reader - a reader put in its place is read anew."""
    return read()


def first(group: str) -> Any | None:
    """The first of `group` that loaded, or None with none installed."""
    got = loaded(group)
    return got[0] if got else None


def needs_cloud(what: str) -> str:
    """The sentence a name of the platform's says with sequence-cloud not installed: what this machine lacks for it, or
    how to get it."""
    return f"{what} is part of sequence-cloud, GS's client for its platform: {install()}"


def install() -> str:
    """What this machine lacks for sequence-cloud, each thing it lacks said, or - where its wheels install - that
    `pip install -U sequence-ai` brings it: what a name of the platform's, and sequence doctor, say of it."""
    lacking = lacks()
    return "; ".join(lacking) if lacking else INSTALLS



_UV = {
    "win32": ('$env:UV_UNMANAGED_INSTALL = "$HOME\\sequence-try"; irm https://astral.sh/uv/install.ps1 | iex',
              '& "$HOME\\sequence-try\\uv.exe"'),
    None: ("(curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh) "
           "| UV_UNMANAGED_INSTALL=~/sequence-try sh -s -- -q", "~/sequence-try/uv"),
}


def connect_install() -> str:
    """install(), and where an older Python is all that this machine lacks, the two lines that run the program on another."""
    here, marker = _here(), _marker()
    newer = dict(here, python_version="3.12", python_full_version="3.12.0", implementation_version="3.12.0")
    if _numbers(here["python_version"]) >= (3, 10) or not marker or not _holds(_Marker(marker).parse(), newer):
        return install()
    get, uv = _UV.get(here["sys_platform"], _UV[None])
    ran = os.path.basename(sys.argv[0] or "")
    program = shlex.quote(ran) if ran.endswith(".py") else "your_program.py"
    return (f"{install()}. These two lines run it on a Python of their own, beside yours:\n\n  {get}\n"
            f"  {uv} run --no-project --python 3.12 --with sequence-ai {program}\n\n"
            "Whatever else your program imports, add in the second line, a --with <package> for each")


def lacks() -> list[str]:
    """Each thing sequence-cloud needs that this machine does not have, said; [] where pip brings it. A Python with the
    GIL, in the words its install stops with (sequence-cloud's tools/wheels/assemble.py); and each part of sequence-ai's
    requirement on it - its Python, its implementation, or the machine itself -, none where no marker limits it."""
    here, marker = _here(), _marker()
    python = f"python{here['python_version']}"
    lacking = [f"it needs a Python with the GIL: {python}, not {python}t"] if here.get("free_threaded") else []
    if marker is None:
        return lacking
    tree = _Marker(marker).parse()

    parts = tree[1] if tree[0] == "and" else [tree]
    return lacking + [_said(part, here) for part in parts if not _holds(part, here)]


def _marker() -> str | None:
    """The marker on sequence-ai's own requirement on sequence-cloud, as the installed metadata keeps pyproject.toml's
    line - or None: no sequence-ai installed (a checkout run as it is), or no marker on the line."""
    try:
        lines = metadata.requires("sequence-ai") or []
    except metadata.PackageNotFoundError:
        return None
    for line in lines:

        name = re.match(r"[A-Za-z0-9._-]*", line).group()
        if re.sub(r"[-_.]+", "-", name).lower() == "sequence-cloud":
            return line.partition(";")[2].strip() or None
    return None


def _here() -> dict[str, Any]:
    """What a marker reads of this machine, by PEP 508's names, as pip reads them when it chooses what to install - and
    `free_threaded`, whether its Python was built without the GIL, which none reads."""
    v = sys.implementation.version

    tail = "" if v.releaselevel == "final" else f"{v.releaselevel[0]}{v.serial}"
    return {"python_version": ".".join(platform.python_version_tuple()[:2]),
            "python_full_version": platform.python_version(),
            "platform_python_implementation": platform.python_implementation(),
            "implementation_name": sys.implementation.name,
            "implementation_version": f"{v.major}.{v.minor}.{v.micro}{tail}",
            "sys_platform": sys.platform, "platform_machine": platform.machine(), "platform_system": platform.system(),
            "platform_release": platform.release(), "platform_version": platform.version(), "os_name": os.name,
            "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED"))}



_COMPARE = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt,
            ">=": operator.ge, "in": lambda a, b: a in b, "not in": lambda a, b: a not in b}
_VERSIONS = ("python_version", "python_full_version", "implementation_version")

_WORD = re.compile(r"""\s*(?:('[^']*'|"[^"]*")|(==|!=|<=|>=|<|>|\(|\))|([A-Za-z_][A-Za-z0-9_.]*))""")


class _Marker:
    """A marker read as a tree, by PEP 508's grammar - `or` of `and`s of comparisons and bracketed markers:
    ("or", [...]), ("and", [...]) or ("compare", left, op, right), a side ("var", name) or ("str", text)."""

    def __init__(self, text: str) -> None:
        self.words: list[str] = []
        at, end = 0, len(text.rstrip())
        while at < end:
            m = _WORD.match(text, at)
            if m is None or m.end() == at:
                raise ValueError(f"a marker sequence-ai does not read, at {text[at:]!r}: {text!r}")
            self.words.append(m.group(m.lastindex))
            at = m.end()
        self.at = 0

    def parse(self) -> tuple:
        tree = self._either("or")
        if self.at != len(self.words):
            raise ValueError(f"a marker sequence-ai does not read, at {' '.join(self.words[self.at:])!r}")
        return tree

    def _take(self) -> str:
        if self.at == len(self.words):
            raise ValueError("a marker sequence-ai does not read: it ends mid-comparison")
        self.at += 1
        return self.words[self.at - 1]

    def _either(self, word: str) -> tuple:
        """One or more of what is below `word` - an `and` below an `or`, a comparison below an `and` - joined by it."""
        below = (lambda: self._either("and")) if word == "or" else self._one
        parts = [below()]
        while self.at < len(self.words) and self.words[self.at] == word:
            self.at += 1
            parts.append(below())
        return parts[0] if len(parts) == 1 else (word, parts)

    def _one(self) -> tuple:
        """A bracketed marker, or a comparison: a side, its operator (`not in` two words), a side."""
        if self.words[self.at] == "(":
            self.at += 1
            inside = self._either("or")
            if self._take() != ")":
                raise ValueError("a marker sequence-ai does not read: a bracket is not closed")
            return inside
        left, op = self._side(), self._take()
        if op == "not":
            op = f"not {self._take()}"
        if op not in _COMPARE:
            raise ValueError(f"a marker sequence-ai does not read: the operator {op!r}")
        return ("compare", left, op, self._side())

    def _side(self) -> tuple:
        word = self._take()
        return ("str", word[1:-1]) if word[0] in "'\"" else ("var", word)


def _holds(node: tuple, here: dict[str, str]) -> bool:
    """Whether this machine meets `node` of a marker's tree."""
    if node[0] == "or":
        return any(_holds(part, here) for part in node[1])
    if node[0] == "and":
        return all(_holds(part, here) for part in node[1])
    _, left, op, right = node
    a, b = (here.get(side[1], "") if side[0] == "var" else side[1] for side in (left, right))

    if op not in ("in", "not in") and any(side == ("var", name) for side in (left, right) for name in _VERSIONS):
        x, y = _numbers(a), _numbers(b)
        width = max(len(x), len(y))
        a, b = x + (0,) * (width - len(x)), y + (0,) * (width - len(y))
    return _COMPARE[op](a, b)


def _numbers(version: str) -> tuple[int, ...]:
    """A version's release numbers, each part's leading digits: 3.14.0b2 is (3, 14, 0)."""
    return tuple(int(re.match(r"\d*", part).group() or 0) for part in version.split("."))



_WANTED = {">=": "{} or later", ">": "later than {}", "<=": "{} or earlier", "<": "earlier than {}", "==": "{}",
           "!=": "other than {}"}

_TURNED = {">=": "<=", ">": "<", "<=": ">=", "<": ">", "==": "==", "!=": "!="}


def _said(node: tuple, here: dict[str, str]) -> str:
    """What this machine lacks, as `node` (a part of the marker it does not meet) names it: a Python version, an
    implementation, else the machine itself - as sequence doctor says it, "not made for this machine"."""
    if node[0] == "compare":
        _, left, op, right = node
        if right[0] == "var" and left[0] == "str":
            left, op, right = right, _TURNED.get(op, op), left
        name, value = left[1], right[1]
        if left[0] == "var" and right[0] == "str" and name in ("python_version", "python_full_version"):
            return (f"it needs Python {_WANTED.get(op, op + ' {}').format(value)}, and this machine has Python "
                    f"{here.get('python_full_version', '')}")
        if left[0] == "var" and right[0] == "str" and op == "==" and name in ("platform_python_implementation",
                                                                              "implementation_name"):
            return f"it needs {value}, and this machine runs {here.get('platform_python_implementation', '')}"
    return f"it is not made for this machine ({here.get('platform_system', '')} {here.get('platform_machine', '')})"
