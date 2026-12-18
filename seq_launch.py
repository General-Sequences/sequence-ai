"""
Console-script entry for `seq`, kept OUTSIDE the `seq` package on purpose.

WHY a separate top-level module: `seq.cli:main` cannot be the entry point if `seq` is to answer a Python too old for it,
because importing `seq.cli` first imports the `seq` package, whose modules import the contract (`sequence_ai.base`,
built on pydantic) at load. On Python 3.9 — a robot's interpreter — `pip install sequence-ai` installs the httpx-only
client and not pydantic (that dependency is marked for 3.10+), so the import would surface as a raw
`ModuleNotFoundError` traceback before any of our code runs. This launcher imports nothing heavy: it says what `seq` needs and what works on this interpreter instead.


The console script is installed by every `pip install sequence-ai`, so `seq` exists on PATH on the robot too — which
is who reaches the version check.

"""
from __future__ import annotations

import os
import re
import sys






_SEQ_DEPS = {"pydantic", "pydantic_core"}


_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _counts(args: list[str]) -> bool:
    """Whether `args` are those of the machine's own `seq` (`seq 1 10`, `seq -w 1 9`, `seq -s , 3`): its options, then
    one to three numbers. No command of ours starts with a number."""
    rest = list(args)
    while rest and rest[0].startswith("-") and not _NUMBER.fullmatch(rest[0]):
        option = rest.pop(0)
        if option == "--":
            break
        if option in ("-f", "-s", "-t", "--format", "--separator"):
            if not rest:
                return False
            rest.pop(0)
        elif option not in ("-w", "--equal-width") and not re.match(r"-[fst].|--(format|separator)=", option):
            return False
    return 1 <= len(rest) <= 3 and all(_NUMBER.fullmatch(n) for n in rest)


def _own_seq() -> str | None:
    """The machine's own `seq`: the first on PATH that is a program. An install's `seq` is a script ("#!"), this one or
    another environment's, so none of them is ever started in this one's place."""
    for folder in os.environ.get("PATH", os.defpath).split(os.pathsep):
        path = os.path.join(folder, "seq")
        if os.path.isabs(folder) and os.path.isfile(path) and os.access(path, os.X_OK):
            with open(path, "rb") as f:
                if f.read(2) != b"#!":
                    return path
    return None


def main(argv: list[str] | None = None) -> int:


    if argv is None and "#" in sys.argv:
        del sys.argv[sys.argv.index("#"):]


    if argv is None and os.path.basename(sys.argv[0]) == "seq" and _counts(sys.argv[1:]):
        own = _own_seq()
        if own is not None:
            os.execv(own, [own, *sys.argv[1:]])
    if sys.version_info < (3, 10):
        sys.stderr.write(
            "error: the `seq` CLI needs Python 3.10+ (this is %d.%d).\n" % tuple(sys.version_info[:2])
            + "The robot client works here: `import sequence_ai`, then `sequence_ai.connect(...)`.\n"
            + "For `seq`, use a Python 3.10+ environment and `pip install sequence-ai` there.\n"
        )
        return 1
    try:
        from seq.cli import main as _cli
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").split(".")[0]
        if missing in _SEQ_DEPS:
            sys.stderr.write(
                f"error: `seq` cannot import {missing}, which `pip install sequence-ai` installs on Python 3.10+. "
                "Reinstall it:\n    pip install --force-reinstall sequence-ai\n"
            )
            return 1
        raise
    return _cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
