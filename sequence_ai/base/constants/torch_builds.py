"""Which CUDA build of torch a policy's machine gets where its lines name none, and which builds each card runs: what
`sequence deploy` says before a build, what it, its --dry-run and the platform refuse before any machine opens, and what
the build does read one list.

In one sentence: a deploy's requirement lines and its card → each of torch, torchvision and torchaudio read as the build
installs it - a build written after its version (+cu121) or in a wheel's file name, PyTorch's own index of one build, or
the newest build of its release the driver runs where none is written, the machine's pick - → a build for an older CUDA
than the card holds kernels for (CARD_OLDEST), or a newer one than the driver runs (DRIVER_CUDA), refused in one sentence
naming the package, its build, the CUDA it was made for, the card's oldest, and a line that runs (refusal) → `sequence
deploy` refuses it before it sends anything, and the gateway before it holds a card, opens a machine or builds.
WHY: a build no kernel of which is the card's installs and imports, and fails at the policy's first CUDA call, after its
build and its check were billed.
What the lines do not say for certain - which file a hash locks, what an index other than PyTorch's holds, a uv.lock's
version with no build after it (PyPI's own) - is not refused here: the build reads the torch it installed, and stops
there.
This module reads the standard library alone: the gateway vendors sequence_ai/base whole, with pydantic and nothing
more.
"""
from __future__ import annotations

import re




CUDA_BUILDS = ("cu132", "cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118", "cu117", "cu116", "cu113")


DRIVER_CUDA = 13


CARD_OLDEST = {"RTX-PRO-6000": 128, "B300": 128, "H100": 118}


_ALIKE = {9: "H100", 10: "B300", 12: "RTX-PRO-6000"}


NOT_OFFERED = frozenset({"B300"})

TORCH = ("torch", "torchvision", "torchaudio")






_RELEASES = {
    "torch": (
        ("1.11.0", (115, 113, 102)),
        ("1.12.0 1.12.1", (116, 113, 102)),
        ("1.13.0 1.13.1", (117, 116)),
        ("2.0.0 2.0.1", (118, 117)),
        ("2.1.0 2.1.1 2.1.2 2.2.0 2.2.1 2.2.2 2.3.0 2.3.1", (121, 118)),
        ("2.4.0 2.4.1 2.5.0 2.5.1", (124, 121, 118)),
        ("2.6.0", (126, 124, 118)),
        ("2.7.0 2.7.1", (128, 126, 118)),
        ("2.8.0", (129, 128, 126)),
        ("2.9.0 2.9.1 2.10.0 2.11.0", (130, 129, 128, 126)),
        ("2.12.0", (132, 130, 126)),
        ("2.12.1 2.13.0", (132, 130, 129, 126)),
        ("2.14.0 2.14.1", (132, 130, 126)),
        ("2.15.0", (134, 132)),
    ),
    "torchvision": (
        ("0.12.0", (115, 113, 102)),
        ("0.13.0 0.13.1", (116, 113, 102)),
        ("0.14.0 0.14.1", (117, 116)),
        ("0.15.0 0.15.1 0.15.2", (118, 117)),
        ("0.16.0 0.16.1 0.16.2 0.17.0 0.17.1 0.17.2 0.18.0 0.18.1", (121, 118)),
        ("0.19.0 0.19.1 0.20.0 0.20.1", (124, 121, 118)),
        ("0.21.0", (126, 124, 118)),
        ("0.22.0 0.22.1", (128, 126, 118)),
        ("0.23.0", (129, 128, 126)),
        ("0.24.0 0.24.1 0.25.0 0.26.0", (130, 129, 128, 126)),
        ("0.27.0", (132, 130, 126)),
        ("0.27.1 0.28.0", (132, 130, 129, 126)),
        ("0.29.0 0.29.1", (132, 130, 126)),
        ("0.29.2", (134, 132)),
    ),
    "torchaudio": (
        ("0.11.0", (115, 113, 102)),
        ("0.12.0 0.12.1", (116, 113, 102)),
        ("0.13.0 0.13.1", (117, 116)),
        ("2.0.0 2.0.1 2.0.2", (118, 117)),
        ("2.1.0 2.1.1 2.1.2 2.2.0 2.2.1 2.2.2 2.3.0 2.3.1", (121, 118)),
        ("2.4.0 2.4.1 2.5.0 2.5.1", (124, 121, 118)),
        ("2.6.0", (126, 124, 118)),
        ("2.7.0 2.7.1", (128, 126, 118)),
        ("2.8.0", (129, 128, 126)),
        ("2.9.0 2.9.1 2.10.0 2.11.0", (130, 129, 128, 126)),
        ("2.11.1", (134, 132)),
    ),
}

RELEASES: dict[str, dict[str, tuple[int, ...]]] = {
    name: {version: builds for versions, builds in rows for version in versions.split()}
    for name, rows in _RELEASES.items()}

_NO_GPU = ("", "CPU", "NONE")

_REQ = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*)$")
_EXACT = re.compile(r"^===?\s*([A-Za-z0-9.+!_-]+)$")



_INDEX = re.compile(r"^-{1,2}(index-url|i|default-index|extra-index-url|index|find-links|f)(?:\s*=\s*|\s+)(\S+)")
_IN_PYPIS_PLACE = ("i", "index-url", "default-index")

_PYTORCH = re.compile(r"//(?:[^/\s@]+@)?download\.pytorch\.org/whl/cu(\d+)(?=/|$)")

_WHEEL = re.compile(r"/(torch|torchvision|torchaudio)-(\d+(?:\.\d+)*)(?:\+|%2[Bb])cu(\d+)-[^/]*\.whl")


_NOT_LINUX = re.compile(r"(?:sys_platform|platform_system)\s*==\s*['\"](?:darwin|win32|cygwin|Darwin|Windows)['\"]|"
                        r"(?:sys_platform|platform_system)\s*!=\s*['\"](?:linux|Linux)['\"]")
_LINUX = re.compile(r"(?:sys_platform|platform_system)\s*==\s*['\"](?:linux|Linux)['\"]")


def masked(text: str) -> str:
    """`text` with the user name and password of every URL in it hidden."""
    return re.sub(r"(?<=//)[^/\s@'\"]+@", "****@", text)


def _release(version: str) -> tuple[int, ...]:
    """A version's release numbers, its build after + left out, three at least as the table names a release:
    "2.5.1+cu121" is (2, 5, 1), "2.5" (2, 5, 0) - PEP 440's ==2.5 is 2.5.0; () for no version."""
    m = re.match(r"^v?(\d+(?:\.\d+)*)", version.strip())
    numbers = tuple(int(x) for x in m.group(1).split(".")) if m else ()
    return numbers + (0,) * (3 - len(numbers)) if numbers else ()


def cuda_number(said: str) -> int:
    """The build of a CUDA as CUDA names it: "12.1" is 121."""
    major, _, minor = said.partition(".")
    return int(major) * 10 + int(minor or 0)


def _dotted(cuda: int) -> str:
    """A CUDA build as CUDA names it: 121 is 12.1, 13 (a major alone) is 13."""
    return str(cuda) if cuda < 20 else f"{cuda // 10}.{cuda % 10}"


def _fits(spec: str, version: str) -> bool:
    """Whether `version` meets a requirement's range (">=2.4,<2.6", "~=2.5.0", "==2.5.*", "!=2.7.0"), by release numbers.
    A clause it cannot read lets the version in: a refusal is for what the lines say for certain."""
    have = _release(version)
    for clause in (c.strip() for c in spec.split(",") if c.strip()):
        m = re.match(r"^(~=|===|==|!=|>=|<=|>|<)\s*v?([0-9]+(?:\.[0-9]+)*)(\.\*)?$", clause)
        if not m or not have:
            continue
        op, raw, star = m.groups()
        want = tuple(int(x) for x in raw.split("."))
        n = max(len(have), len(want))
        a, b = have + (0,) * (n - len(have)), want + (0,) * (n - len(want))
        if star:
            ok = (have[:len(want)] == want) == (op == "==")
        elif op == "~=":
            ok = a >= b and have[:len(want) - 1] == want[:-1]
        else:
            ok = {"==": a == b, "===": a == b, "!=": a != b, ">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]
        if not ok:
            return False
    return True


def _norm(name: str) -> str:
    """A distribution's name as indexes compare them (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


class _Read:
    """What requirement lines say of torch, torchvision and torchaudio, read as the build reads them
: each one's exact version - the last line's that names one, its build after + among it
    - or its range; which are locked by a hash; PyTorch's own indexes the lines name, each by its build, and whether
    another index takes PyPI's place. A comment, an option of another kind and a line whose marker keeps it off Linux
    say nothing."""

    def __init__(self, lines: list[str]) -> None:
        self.exact: dict[str, str] = {}
        self.spec: dict[str, str] = {}
        self.named: set[str] = set()
        self.hashed: set[str] = set()
        self.indexes: list[tuple[str, int]] = []
        self.other_index = False
        for raw in lines:
            line = re.split(r"(?:^|\s)#", str(raw), maxsplit=1)[0].strip()
            body, _, marker = line.partition(";")
            if not line or (_NOT_LINUX.search(marker) and not _LINUX.search(marker)):
                continue
            option = _INDEX.match(line)
            if option:
                found = _PYTORCH.search(option.group(2))
                if found:
                    self.indexes.append((option.group(2), int(found.group(1))))
                elif option.group(1) in _IN_PYPIS_PLACE and "//pypi.org/" not in option.group(2):
                    self.other_index = True
                continue
            wheel = _WHEEL.search(body)
            if wheel:
                self.named.add(wheel.group(1))
                self.exact[wheel.group(1)] = f"{wheel.group(2)}+cu{wheel.group(3)}"
                continue

            parts = re.split(r"\s+(?=-)", body.strip(), maxsplit=1)
            requirement, options = parts[0], (parts[1] if len(parts) > 1 else "")
            m = None if body.startswith(("-", ".", "/")) else _REQ.match(requirement)
            name = _norm(m.group(1)) if m else None
            if name not in TORCH or "@" in m.group(3):
                continue
            self.named.add(name)
            if options.lstrip("-").startswith("hash"):
                self.hashed.add(name)
            rest = m.group(3).strip()
            exact = _EXACT.match(rest)
            if exact:
                self.exact[name] = exact.group(1)
            elif rest:
                self.spec[name] = rest


def _fit(builds: tuple[int, ...], oldest: int) -> list[int]:
    """Of a release's builds, those a card that holds kernels from CUDA `oldest` on runs, on the platform's driver."""
    return [b for b in builds if b >= oldest and b // 10 <= DRIVER_CUDA]


def _build_for(fit: list[int], oldest: int) -> int:
    """The build a line that runs names: the lowest the card runs where it has an oldest - the CUDA nearest the one
    written -, else the newest the driver runs, as the machine picks."""
    return min(fit) if oldest else max(fit)


def _first(name: str, oldest: int, after: tuple[int, ...] = ()) -> str | None:
    """The first release of `name` past `after` with a build the card runs - None for none in the table."""
    return next((v for v in sorted(RELEASES[name], key=_release)
                 if _release(v) > after and _fit(RELEASES[name][v], oldest)), None)


def _moved(index: str, build: int) -> str:
    """PyTorch's index as the lines write it, of `build` in place of its own."""
    return re.sub(r"(?<=/whl/)cu\d+", f"cu{build}", index)


def _line_that_runs(name: str, release: str | None, oldest: int, index: tuple[str, int] | None = None, *,
                    none_said: bool = False) -> str:
    """The sentence naming a line the card runs: `release`'s own build the card runs, else the first release after it
    that has one (said as having none, unless `none_said`), else - a release after the table - `release` with no build
    written, which the machine picks one of; and where the lines name PyTorch's index of a build the card does not run,
    the same index of the one named in its place."""
    builds = RELEASES[name].get(release) if release else None
    if release and builds is None:
        return f"Write {name}=={release} with no build after it, and the machine picks the newest it runs."
    fit = _fit(builds, oldest) if builds else []
    if fit:
        build = _build_for(fit, oldest)
        line = f"Write {name}=={release}+cu{build}"
    else:
        later = _first(name, oldest, _release(release) if release else ())
        if later is None:
            return f"Write {name} with no version, and the machine picks the newest it runs."
        build = _build_for(_fit(RELEASES[name][later], oldest), oldest)
        which = "the first" if later == _first(name, oldest) else "the next"
        lead = "Write " if none_said or not release else f"{name} {release} has none: write "
        line = f"{lead}{name}=={later}+cu{build}, {which} {name} with one"
    if index and not _fit((index[1],), oldest):
        line += f", and {masked(_moved(index[0], build))} in place of {masked(index[0])}"
    return line + "."


def _index_build(oldest: int) -> int:
    """The CUDA build of PyTorch's index a line that names one should name for the card: the lowest it runs, or - a
    card with no oldest - the newest the driver runs."""
    return _build_for(_fit(tuple(int(b[2:]) for b in CUDA_BUILDS), oldest), oldest)


def _of(name: str, read: _Read, held: dict[str, str], card: str, oldest: int) -> str | None:
    """Why `name`, as the lines install it on `card`, will not run there - None where it runs, or where the lines do
    not say for certain which build it is. In the build's own order: a
    build written after its version, PyTorch's index of one build, then - none written - the machine's pick, the newest
    build of its release the driver runs, or of the releases its range allows."""
    exact = read.exact.get(name)
    tag = exact.partition("+")[2] if exact else ""
    if tag and not re.fullmatch(r"cu\d+", tag):
        return None
    release = ".".join(map(str, _release(exact or held.get(name) or ""))) or None
    index = read.indexes[0] if read.indexes and (name in read.named or name in held) else None
    if tag or index:

        cuda = int(tag[2:]) if tag else index[1]
        what = f"{name} {exact}" if tag else f"{name}{' ' + release if release else ''} from {masked(index[0])}"
        made = "it is built" if tag else "that index's builds are"
        if cuda // 10 > DRIVER_CUDA:
            said = (f"{what} will not run on a GPU here: {made} for CUDA {_dotted(cuda)}, and the platform's GPUs run "
                    f"builds for CUDA {DRIVER_CUDA} and before.")
        elif cuda < oldest:
            said = (f"{what} will not run on the {card}: {made} for CUDA {_dotted(cuda)}, and the {card} runs builds "
                    f"for CUDA {_dotted(oldest)} and later.")
        else:
            return None
        if not release:
            return f"{said} Name {masked(_moved(index[0], _index_build(oldest)))} in its place."
        return f"{said} {_line_that_runs(name, release, oldest, index)}"
    if name in read.hashed or read.other_index:
        return None
    if release:

        builds = RELEASES[name].get(release)
        if not builds or _fit(builds, oldest):
            return None
        newest = max(b for b in builds if b // 10 <= DRIVER_CUDA)
        return (f"{name} {release} has no build the {card} runs: its newest is for CUDA {_dotted(newest)}, and the "
                f"{card} runs builds for CUDA {_dotted(oldest)} and later. "
                + _line_that_runs(name, release, oldest, none_said=True))
    spec = read.spec.get(name)
    if not spec:
        return None
    top = max(_release(v) for v in RELEASES[name])
    if any(_fits(spec, ".".join(map(str, v))) for v in (top[:2] + (top[2] + 1,), (top[0], top[1] + 1, 0),
                                                         (top[0] + 1, 0, 0))):
        return None
    allowed = [v for v in RELEASES[name] if _fits(spec, v)]
    if not allowed or any(_fit(RELEASES[name][v], oldest) for v in allowed):
        return None
    newest_allowed = max(allowed, key=_release)
    newest = max(b for b in RELEASES[name][newest_allowed] if b // 10 <= DRIVER_CUDA)
    return (f"{name}{spec} allows no {name} the {card} runs: the newest it allows, {newest_allowed}, has builds for "
            f"CUDA {_dotted(newest)} and before, and the {card} runs builds for CUDA {_dotted(oldest)} and later. "
            + _line_that_runs(name, None, oldest))


def refusal(lines: list[str], card: str | None, held: dict[str, str] | None = None) -> str | None:
    """Why a deployment on `card` ("RTX-PRO-6000", "H100:2", "cpu") is refused for a PyTorch build its requirement lines
    install that the card does not run - a sentence or two for each of torch, torchvision and torchaudio that will not
    run - or None. `lines`: one uv_pip_install step's, or a project's as the deploy reads its files; `held`: the
    versions a project's pins hold, each a release the machine picks a build of. What the lines do not say for certain
    is not refused, as the module's docstring says. Read by `sequence deploy`, its --dry-run and seq.deploy()
    and by the gateway as it takes a deploy or a change: one table, one sentence, wherever a deploy is refused for it."""
    name = str(card or "").split(":")[0].strip().upper()
    if name in _NO_GPU:
        return None
    if name in NOT_OFFERED:
        return None
    oldest = CARD_OLDEST.get(name, 0)
    read = _Read(list(lines or []))
    held = {_norm(n): v for n, v in (held or {}).items() if _norm(n) in TORCH}

    if any(_release(read.exact[n]) != _release(held[n]) for n in TORCH if n in read.exact and n in held):
        held = {}
    said = [why for n in TORCH if (why := _of(n, read, held, name, oldest))]
    return " ".join(said) or None


def installed_unfit(version: str, cuda: str, gpus: list[tuple[str, str]]) -> tuple[str, str, tuple[str, str] | None] | None:
    """Whether the torch installed on a machine - its version and the CUDA it was built for, "2.7.1+cu126" and "12.6" -
    has no kernels for its GPUs, each by its name and compute capability, ("NVIDIA GeForce RTX 5090", "12.0"): the GPU
    that asks for the least, the oldest CUDA it runs, "12.8", and the release and build of torch to have there,
    ("2.7.1", "cu128"), where the table knows one. None where it runs on one of them, or none is here - and of a torch that is
    none of PyTorch's own wheels, whose versions end in their CUDA: another's may hold PTX, which a newer GPU's driver
    compiles as it runs."""
    if not re.search(r"\+cu\d+$", version):
        return None
    needs = [(CARD_OLDEST.get(_ALIKE.get(int(capability.partition(".")[0]), ""), 0), name)
             for name, capability in gpus]
    if not needs or cuda_number(cuda) >= min(needs)[0]:
        return None
    oldest, name = min(needs)
    release = ".".join(map(str, _release(version)))
    if not _fit(RELEASES["torch"].get(release, ()), oldest):
        release = _first("torch", oldest, _release(version)) or ""
    fit = _fit(RELEASES["torch"].get(release, ()), oldest)
    return name, _dotted(oldest), (release, f"cu{_build_for(fit, oldest)}") if fit else None
