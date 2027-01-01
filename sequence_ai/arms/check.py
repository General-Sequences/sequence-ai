# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What an arm's folder must be before it is pushed, and how its class is imported - here and on a robot.

In one sentence: `sequence arm check <folder>` and `sequence arm push <folder>` → check(folder): its arm.py imports,
names exactly one @seq.arm class with its two methods, what those methods - and the methods and functions of arm.py
they call - read is defined (a name nothing defines, a name imported from a file of the folder that has none: each
raises when it runs), its package can be made, and its URDF (hardware=) passes the four checks any URDF is held to →
with a sample() on the class, observation(raw) and action(native, raw) run once on it, and with a recorded(row) and a
sample_recorded(), how far a recorded frame's command comes back from its native → every problem said at once, or the
class's declaration handed back → a robot's connect(arm=) imports the same arm.py from its download with arm_class.

What is read without running it is read as Python reads it when the method runs: a module imported inside a method
that is not installed here - a robot's own driver, on the robot alone - is a note, never a problem, and nothing else is
guessed. Without a sample() nothing of the arm is run, and the report says so.

The four checks are the ones that hold for any robot - a URDF that reads, one tree, finite limits on the joints that
need them, the meshes it names on disk - and nothing of how its links and joints are named, how many arms it has or
which side is which: the platform does not check an arm against a policy, nor an arm against a naming scheme. Whether
an arm suits a policy is for its robot to find out.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import symtable
import sys
import traceback
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

from seq.errors import SeqAuthoringError

if TYPE_CHECKING:
    from seq.arm import ArmDeclaration

__all__ = ["ENTRY", "NOT_RUN", "RAN", "arm_class", "check", "check_urdf", "checked"]

# The file an arm's folder is entered by: the one its @seq.arm class is named in.
ENTRY = "arm.py"
# What the name of an arm's own module begins with: arm.py's, and before a dot, each of its folder's.
_OWN = "_seq_arm_"
# What the report says of running the arm: once on its sample(), or not, and how to have it run.
RAN = "observation(raw) and action(native, raw) ran once on sample()"
NOT_RUN = ("not run: its class has no sample() - give it one that returns (raw, native) and the check runs "
           "observation(raw) and action(native, raw) once")
# The same of recorded(row), said after it where the class has one.
BACK = "recorded(row) ran once on sample_recorded(), and action(native, raw) gave its command back"
NOT_BACK = ("recorded(row) not run: its class has no sample_recorded() - give it one that returns (row, command), a "
            "frame as a dataset holds it and what the robot was sent then")
# What is called of an arm: made with no arguments, observation and action by its robot, recorded and answered by
# training - and sample and sample_recorded, which the check runs.
_CALLED = ("__init__", "observation", "action", "recorded", "answered", "sample", "sample_recorded")

PathLike = Union[str, "os.PathLike[str]"]


def _finite(value: Optional[float]) -> bool:
    """Whether a URDF limit is a number a robot can hold: said, and neither infinite nor NaN."""
    return value is not None and math.isfinite(value)


def _within(path: str, folder: Path) -> bool:
    """Whether the file `path` lies under `folder`, so its package carries it."""
    try:
        Path(path).resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def check_urdf(path: PathLike, folder: Optional[PathLike] = None) -> List[str]:
    """What keeps the URDF at `path` from being a robot's, one sentence each - none, an empty list - by the four checks
    any URDF is held to: it reads; its links make one tree (each joint between two links of the file, each link moved
    by one joint at most, one root, every link reached from it); each revolute and prismatic joint has a finite lower
    and upper limit, the lower not above the upper - a continuous joint turns without end, as URDF defines it, and
    needs none; each mesh it names is a file on disk - and, with `folder` the arm's folder, a file in it, which its
    package carries. Raises nothing for a file it can read; one it cannot is its one problem.
    WHY none for a continuous joint: URDF gives it no position limit, and asking for one would refuse every wheel and
    every wrist that turns without end."""
    # imported here: arm_urdf needs numpy, which `import seq` never loads
    from sequence_ai.arms.arm_urdf import MOVING, read_urdf

    shown = os.fspath(path)
    try:
        robot = read_urdf(shown)
        tree = ET.parse(shown).getroot()
    except Exception as exc:  # noqa: BLE001 - a file that does not read is one problem to say, whatever its reason
        return [f"{shown} does not read as a URDF: {exc}"]
    problems: List[str] = []
    # names read twice are one link or joint to the reader, which keeps the last: said, as no tree has them
    for tag in ("link", "joint"):
        names = [el.get("name") for el in tree.findall(tag)]
        twice = sorted({n for n in names if names.count(n) > 1}, key=str)
        if twice:
            problems.append(f"{shown} names more than one {tag} {', '.join(map(str, twice))}: each {tag} has a name "
                            f"of its own")
    # one tree: each joint between two links the file has, each link moved by one joint at most
    moved_by: dict = {}
    for joint in robot.joints.values():
        unknown = [link for link in (joint.parent, joint.child) if link not in robot.links]
        if unknown:
            problems.append(f"joint {joint.name} joins {', '.join(unknown)}, which is no link of {shown}")
        moved_by.setdefault(joint.child, []).append(joint.name)
    for child, joints in moved_by.items():
        if len(joints) > 1:
            problems.append(f"link {child} is moved by {len(joints)} joints ({', '.join(joints)}): a link of a tree "
                            "hangs from one")
    roots = [link for link in robot.links if link not in moved_by]
    if len(roots) != 1:
        problems.append(f"{shown} has {len(roots)} root links ({', '.join(roots[:5]) or 'none'}): a tree has one, the "
                        "link no joint moves")
    else:
        # every link reached from the root, down its joints: one left out is in a loop, or in a tree of its own
        below: dict = {}
        for joint in robot.joints.values():
            below.setdefault(joint.parent, []).append(joint.child)
        reached, todo = {roots[0]}, [roots[0]]
        while todo:
            for child in below.get(todo.pop(), ()):
                if child not in reached:
                    reached.add(child)
                    todo.append(child)
        apart = [link for link in robot.links if link not in reached]
        if apart:
            problems.append(f"links {', '.join(apart[:5])} are not reached from the root link {roots[0]}: its links "
                            "make more than one tree, or a loop")
    # finite limits where URDF asks for them: a revolute or prismatic joint's travel; a continuous joint has none
    for joint in robot.joints.values():
        if joint.kind not in MOVING or joint.kind == "continuous":
            continue
        if not (_finite(joint.lower) and _finite(joint.upper)):
            problems.append(f"joint {joint.name} ({joint.kind}) has no finite lower and upper limit")
        elif joint.lower > joint.upper:
            problems.append(f"joint {joint.name} has its lower limit {joint.lower} above its upper {joint.upper}")
    # each mesh on disk - and in the arm's folder, which is all its package holds
    within = Path(folder) if folder is not None else None
    for link in robot.links.values():
        for kind, geoms in (("visual", link.visuals), ("collision", link.collisions)):
            for geom in geoms:
                if geom.kind != "mesh":
                    continue
                if not os.path.isfile(geom.filename):
                    problems.append(f"link {link.name}'s {kind} mesh {geom.filename} is not there")
                elif within is not None and not _within(geom.filename, within):
                    problems.append(f"link {link.name}'s {kind} mesh {geom.filename} is outside the arm's folder "
                                    f"{within}, so its package would not carry it")
    return problems


def arm_class(folder: PathLike) -> type:
    """The one @seq.arm class `folder`'s arm.py names, imported from that file - the files beside it imported by their
    names as running it imports them, each under the arm's own name (_Beside), sys.path left as it is. SeqAuthoringError
    where arm.py is not there, does not import, or names no @seq.arm class or more than one; what arm.py raises as it
    imports, said with its file.
    WHY a module name of the folder's own: two arms' arm.py are two modules, never the one `arm` the first import left
    in sys.modules."""
    return _imported(folder)[0]


class _Beside:
    """The `__import__` of an arm's own modules - arm.py and each file of its folder it imports: a module of its folder
    by its name, `from errors import X` at the top of arm.py or inside one of its methods, loaded from the folder under
    a name of the arm's own (<arm module>.<name>), once; any other import, Python's own. Never sys.path, nor a name of
    the process's: the robot's own `config` stays the robot's, two arms' `errors.py` stay two, and what an arm imports
    of its folder is what it was pushed with."""

    def __init__(self, root: Path, prefix: str) -> None:
        self.root, self.prefix = root, prefix
        self.own: Dict[str, Any] = {}           # each module of the folder, by its file under it
        self.builtins = dict(vars(builtins))
        self.builtins["__import__"] = self

    def __call__(self, name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if level == 0 and name:
            head, _, rest = name.partition(".")
            if not rest and (self.root / f"{head}.py").is_file():
                return self._load(head, f"{head}.py", None)
            if (self.root / head / "__init__.py").is_file():
                top = self._load(head, f"{head}/__init__.py", [str(self.root / head)])
                # a module of a package of its folder: the package's own path, under the arm's name (_Packages)
                if fromlist:
                    return builtins.__import__(f"{self.prefix}.{name}", None, None, fromlist)
                if rest:
                    importlib.import_module(f"{self.prefix}.{name}")
                return top
        return builtins.__import__(name, globals, locals, fromlist, level)

    def _load(self, head: str, rel: str, search: Optional[List[str]]) -> Any:
        if rel in self.own:
            return self.own[rel]
        full = f"{self.prefix}.{head}"
        spec = importlib.util.spec_from_file_location(full, self.root / rel, submodule_search_locations=search)
        if spec is None or spec.loader is None:  # pragma: no cover - a .py file always has a loader
            raise ImportError(f"{self.root / rel} cannot be imported")
        module = importlib.util.module_from_spec(spec)
        module.__dict__["__builtins__"] = self.builtins     # its own imports of the folder go the same way
        self.own[rel] = module
        sys.modules[full] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            self.own.pop(rel, None)
            sys.modules.pop(full, None)
            raise
        return module


class _Inside(importlib.machinery.SourceFileLoader):
    """Loads a module inside a package of an arm's folder, whose imports are then its arm.py's (_Beside)."""

    def exec_module(self, module: Any) -> None:
        arm = sys.modules[module.__name__.partition(".")[0]]
        module.__dict__["__builtins__"] = arm.__dict__["__builtins__"]
        super().exec_module(module)


class _Packages(importlib.abc.MetaPathFinder):
    """On sys.meta_path once an arm is imported: finds the modules inside the packages of an arm's folder, by the arm's
    own name, for _Inside; any other import is the next finder's.
    WHY: Python finds these too, and gives each its own `__import__`: `from config import LIMITS` in one did not find
    the arm's config.py, and was handed the robot's `config` where the robot had one."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if not fullname.startswith(_OWN) or path is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = _Inside(spec.loader.name, spec.loader.path)
        return spec


_PACKAGES = _Packages()


def _imported(folder: PathLike) -> Tuple[type, Dict[str, Any]]:
    """(arm_class's class, the modules of the folder's other .py files arm.py imported as it ran, by file name - each
    under a name of the arm's own, _Beside). sys.path is left as it is.
    WHY its own __import__ and not its folder on sys.path: on sys.path a robot's own `config` was the arm's config.py
    once the arm loaded, and an arm's `from errors import ...` was handed the robot's `errors` where the robot had
    one."""
    from seq.arm import ARM_ATTR

    root = Path(folder).resolve()
    entry = root / ENTRY
    if not entry.is_file():
        raise SeqAuthoringError(f"{root} has no {ENTRY}: an arm's folder names its @arm class in {ENTRY}")
    name = f"{_OWN}{hashlib.sha256(str(root).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, entry)
    if spec is None or spec.loader is None:  # pragma: no cover - a .py file always has a loader
        raise SeqAuthoringError(f"{entry} cannot be imported")
    module = importlib.util.module_from_spec(spec)
    beside = _Beside(root, name)
    module.__dict__["__builtins__"] = beside.builtins
    sys.modules[name] = module
    if _PACKAGES not in sys.meta_path:
        sys.meta_path.insert(0, _PACKAGES)
    from .handed_out import mended
    from .shared import quiet

    try:
        with quiet():
            spec.loader.exec_module(module)
    except SeqAuthoringError as exc:
        sys.modules.pop(name, None)
        raise SeqAuthoringError(f"{entry}: {exc}") from exc
    except Exception as exc:
        sys.modules.pop(name, None)
        raise SeqAuthoringError(f"{entry} does not import: {type(exc).__name__}: {exc}") from exc
    # each class arm.py names that @seq.arm decorated - its own mark, not one a base class passed down - once each
    found = list({id(v): v for v in vars(module).values()
                  if isinstance(v, type) and ARM_ATTR in v.__dict__}.values())
    if len(found) != 1:
        names = ", ".join(sorted(c.__name__ for c in found)) or "none"
        raise SeqAuthoringError(f"{entry} names {len(found)} @arm classes ({names}): an arm's {ENTRY} names one")
    return mended(found[0]), beside.own


def _annotations(node: ast.AST) -> Set[int]:
    """The ids of every node inside an annotation under `node` - a variable's, an argument's, a return's - which Python
    never evaluates as a function runs."""
    out: Set[int] = set()
    for sub in ast.walk(node):
        for ann in ([sub.annotation] if isinstance(sub, (ast.AnnAssign, ast.arg)) else []) + \
                ([sub.returns] if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) else []):
            if ann is not None:
                out.update(id(n) for n in ast.walk(ann))
    return out


def _read_at(node: ast.AST, name: str) -> Optional[int]:
    """The first line where `node`'s code reads `name` as it runs - an annotation is never read - or None."""
    skip = _annotations(node)
    lines = [sub.lineno for sub in ast.walk(node)
             if isinstance(sub, ast.Name) and sub.id == name and isinstance(sub.ctx, ast.Load) and id(sub) not in skip]
    return min(lines) if lines else None


def _globals_read(table: "symtable.SymbolTable") -> Set[str]:
    """The names a function's code reads from its module - its own and those of the functions, lambdas and classes
    inside it - leaving out a name it declares global and assigns, which it makes itself."""
    out: Set[str] = set()
    for sym in table.get_symbols():
        if sym.is_global() and sym.is_referenced() and not (sym.is_declared_global() and sym.is_assigned()):
            out.add(sym.get_name())
    for child in table.get_children():
        out |= _globals_read(child)
    return out


def _defines(path: Path) -> Optional[Set[str]]:
    """The names a module file defines at its top - functions, classes, what it assigns or imports, its __all__ - or
    None where any name may be had of it (a module __getattr__) or it does not read."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    except (OSError, SyntaxError, ValueError):
        return None
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.If, ast.Try)):
            return None                         # names made under a condition: any may be there
    return names


def _imports(node: ast.AST, where: str, root: Path) -> Tuple[List[str], List[str]]:
    """(problems, notes) of the imports `node`'s code runs: a relative import, which arm.py - a module of its own -
    cannot make; a name imported from a file of the folder that has none; a module not installed here, noted alone -
    a robot's driver is installed on the robot."""
    problems: List[str] = []
    notes: List[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.ImportFrom) and sub.level:
            problems.append(f"{ENTRY}:{sub.lineno}: {where} imports relatively (from {'.' * sub.level}"
                            f"{sub.module or ''} import ...), and arm.py runs as a module of its own: import the "
                            "files of its folder by their names")
            continue
        if isinstance(sub, ast.Import):
            modules = [(alias.name, []) for alias in sub.names]
        elif isinstance(sub, ast.ImportFrom) and sub.module:
            modules = [(sub.module, [a.name for a in sub.names if a.name != "*"])]
        else:
            continue
        for module, names in modules:
            top = module.split(".")[0]
            # a file of the arm's folder, by its name - as arm.py imports it on the robot, its folder first - and
            # never whatever module of that name this process imported before
            local = next((f for f in (root / f"{top}.py", root / top / "__init__.py") if f.is_file()), None)
            if local is None:
                try:
                    spec = importlib.util.find_spec(top)
                except (ImportError, ValueError):
                    spec = None
                if spec is None:
                    notes.append(f"{ENTRY}:{sub.lineno}: {where} imports {module}, which is not installed here: it is "
                                 f"not checked, and is imported when {where} runs")
                continue                        # installed: imported as it is
            if "." in module:
                continue                        # a module of a package of the folder's: imported as it is
            defined = _defines(local)
            places = [local.parent] if local.name == "__init__.py" else []
            for name in names:
                if defined is None or name in defined or any((d / f"{name}.py").is_file() or (d / name).is_dir()
                                                              for d in places):
                    continue
                problems.append(f"{ENTRY}:{sub.lineno}: {where} imports {name!r} from {module}, which has none: it "
                                "raises ImportError when it runs")
    return problems, notes


def _read(cls: type, root: Path) -> Tuple[List[str], List[str]]:
    """(problems, notes) of the code that runs of the arm `cls` in `root`'s arm.py: its methods others call
    (_CALLED) and each method of the class and function of arm.py they call, by what they read - each name read as
    a module's that the module does not define and that is no builtin, with its line - and import (_imports). Nothing
    where the class is not arm.py's own top-level class, whose code is read here."""
    module = sys.modules.get(cls.__module__)
    entry = root / ENTRY
    try:
        source = entry.read_text(encoding="utf-8")
        tree = ast.parse(source, str(entry))
        table = symtable.symtable(source, str(entry), "exec")
    except (OSError, SyntaxError, ValueError):
        return [], []
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__), None)
    if module is None or node is None:
        return [], []
    methods = {n.name: n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    classes = [t for t in table.get_children() if t.get_type() == "class" and t.get_name() == cls.__name__]
    method_tables: Dict[str, Any] = {t.get_name(): t for t in (classes[-1].get_children() if classes else [])
                                     if t.get_type() == "function"}
    function_tables: Dict[str, Any] = {t.get_name(): t for t in table.get_children() if t.get_type() == "function"}
    defined = vars(module)
    problems: List[str] = []
    notes: List[str] = []
    todo = [("method", name) for name in _CALLED if name in methods]
    seen: Set[Tuple[str, str]] = set()
    while todo:
        kind, name = todo.pop(0)
        if (kind, name) in seen:
            continue
        seen.add((kind, name))
        code = methods[name] if kind == "method" else functions[name]
        own = method_tables.get(name) if kind == "method" else function_tables.get(name)
        for sub in ast.walk(code):
            # what it calls of its own: self.<method>(...), and arm.py's functions by their names
            if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self"
                    and sub.attr in methods):
                todo.append(("method", sub.attr))
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in functions:
                todo.append(("function", sub.id))
        for read in sorted(_globals_read(own) if own is not None else ()):
            line = _read_at(code, read)
            if read in defined or hasattr(builtins, read) or line is None:
                continue
            problems.append(f"{ENTRY}:{line}: {name} uses {read!r}, which nothing defines: it raises NameError when "
                            "it runs")
        found, noted = _imports(code, name, root)
        problems += found
        notes += noted
    return problems, notes


def _raised(exc: BaseException, root: Path) -> str:
    """What `exc` says, with the line of the arm's folder it was raised at last: "KeyError: 'joints' (arm.py:12)"."""
    at = [frame for frame in traceback.extract_tb(exc.__traceback__) if _within(frame.filename, root)]
    where = f" ({Path(at[-1].filename).resolve().relative_to(root.resolve()).as_posix()}:{at[-1].lineno})" if at else ""
    return f"{type(exc).__name__}: {exc}{where}"


def _run(cls: type, root: Path) -> Tuple[List[str], str]:
    """(problems, what the report says of running it): with a sample() on `cls`, the arm made with no arguments and
    observation(raw) and action(native, raw) run once on what sample() returns - each one's exception a problem, with
    its line; else nothing run (NOT_RUN)."""
    if not callable(getattr(cls, "sample", None)):
        return [], NOT_RUN
    steps = (("made with no arguments", lambda arm, _: None), ("sample()", None),
             ("observation(raw) on sample()", lambda arm, got: arm.observation(got[0])),
             ("action(native, raw) on sample()", lambda arm, got: arm.action(got[1], got[0])))
    try:
        arm = cls()
    except Exception as exc:  # noqa: BLE001 - whatever the arm's own code raises is said, with its line
        return [f"{cls.__name__}() raised {_raised(exc, root)}"], "not run: the arm could not be made"
    try:
        got = arm.sample()
    except Exception as exc:  # noqa: BLE001
        return [f"sample() raised {_raised(exc, root)}"], "not run: sample() raised"
    if not (isinstance(got, tuple) and len(got) == 2):
        return [f"sample() returns (raw, native), a pair, and it returned {type(got).__name__}"], \
            "not run: sample() returned no pair"
    for said, step in steps[2:]:
        try:
            step(arm, got)
        except Exception as exc:  # noqa: BLE001
            return [f"{said} raised {_raised(exc, root)}"], f"not run through: {said} raised"
    return [], RAN


def _run_back(cls: type, root: Path, recording_reads: bool) -> Tuple[List[str], str, Optional[list[dict]], List[str]]:
    """(problems, what the report says of it) of recorded(row): run once on the frame sample_recorded() returns, what
    it made of it through observation(raw) and action(native, raw), and the command that gave beside the one the
    sample says the robot was sent - how far apart, said and never judged: an arm may close a gripper part way, or
    keep a joint's speed under its most."""
    # imported here: it needs numpy, which `import seq` never loads
    from .recorded import Row, Unfit, apart, one_step

    if not callable(getattr(cls, "sample_recorded", None)):
        return [], NOT_BACK, None, []
    arm, doing = cls(), "sample_recorded()"
    try:
        got = arm.sample_recorded()
        if not (isinstance(got, tuple) and len(got) == 2):
            raise Unfit(f"sample_recorded() returns (row, command), a pair, and it returned {type(got).__name__}")
        row, command = got
        doing = "recorded(row) on sample_recorded()"
        raw, native, _ = one_step(arm.recorded(Row.of(row)))
        doing = "observation(raw) on what recorded(row) made"
        arm.observation(raw)
        doing = "action(native, raw) on what recorded(row) made"
        off, where = apart(arm.action(native, raw), command)
    except Unfit as exc:
        return [str(exc)], NOT_BACK, None, []
    except Exception as exc:  # noqa: BLE001 - whatever the arm's own code raises is said, with its line
        return [f"{doing} raised {_raised(exc, root)}"], NOT_BACK, None, []
    # under a billionth is a double's rounding, there and back
    back = f"{BACK} {'exactly' if off < 1e-9 else f'{off:.3g} off at {where}'}"
    if not recording_reads:
        return [], back, None, []
    from .recording_layouts import layouts

    try:
        return [], back, layouts(cls, row), []
    except Exception as exc:  # noqa: BLE001 - the real sample passed, but its synthetic layouts cannot be inferred
        return [], back, None, [f"could not list the training columns recorded(row) reads: {_raised(exc, root)}"]


def checked(folder: PathLike, name: Optional[str] = None, *,
            recording_reads: bool = False) -> Tuple[ArmDeclaration, List[str], str]:
    """check(folder, name), with what the report says beside it: (the declaration, its notes - each module a method
    imports that is not installed here -, and what running it came to: RAN, or NOT_RUN without a sample(), and after
    it, where it has a recorded, BACK or NOT_BACK). With `recording_reads`, also describe the input columns of the
    reported recording layouts, where its `sample_recorded()` allows that."""
    return _checked(folder, name, recording_reads=recording_reads)


def check(folder: PathLike, name: Optional[str] = None) -> ArmDeclaration:
    """The declaration of the arm in `folder` - its `name`, its `hardware` and its folder - once the folder is one an
    arm is pushed as: its arm.py imports and names one @seq.arm class (with `name`, that name), whose observation and
    action are there, and what they and what they call read is defined (_read); its package can be made (pack's
    files: no symlink, nothing but regular files); its URDF, where it says one (hardware=), is a file of the folder and
    passes the four checks of check_urdf; with a sample(), observation and action run once on it (_run), and with a
    recorded and a sample_recorded(), it as well (_run_back).
    SeqAuthoringError saying every problem at once, a line each, where there is any. Imports arm.py: runs its code, as
    a robot will."""
    return _checked(folder, name)[0]


def _checked(folder: PathLike, name: Optional[str] = None, to: str = "push", *,
             recording_reads: bool = False) -> Tuple[ArmDeclaration, List[str], str]:
    """check()'s work, and its notes and what running it came to (checked); `to`, what the folder is checked to be - an
    arm to push, or to run (robot._local: a folder of the robot's connected to as it is)."""
    from seq.arm import ARM_ATTR, reads_rows
    from sequence_ai.arms.package import _one_file_each, files_of

    root = Path(folder)
    if not root.is_dir():
        raise SeqAuthoringError(f"{folder}: no such folder")
    # its class first: without it there is no hardware to check, and its import's problem is the one to say
    cls = arm_class(root)
    decl = cls.__dict__[ARM_ATTR]
    problems: List[str] = []
    if name is not None and decl.name != name:
        problems.append(f"its @arm class {cls.__name__} is named {decl.name}, not {name}")
    for method in ("observation", "action"):
        if not callable(getattr(cls, method, None)):
            problems.append(f"{cls.__name__} has no {method} method")
    found, notes = _read(cls, root)
    problems += found
    ran, recording_layouts = NOT_RUN, None
    if not problems:
        # run once on its sample, where it has one: what static reading cannot see raises here
        found, ran = _run(cls, root)
        problems += found
        if not problems and reads_rows(cls):
            found, back, recording_layouts, recording_notes = _run_back(cls, root, recording_reads)
            problems, ran = found, f"{ran}; {back}"
            notes += recording_notes
    try:
        # its files as pack takes them: two that are one file on macOS or Windows said here, before a push
        _one_file_each(files_of(root))
    except ValueError as exc:
        problems.append(str(exc))
    if decl.hardware is not None:
        urdf = root.joinpath(*decl.hardware.split("/"))
        if not urdf.is_file():
            problems.append(f"hardware={decl.hardware!r}: {urdf} is not there")
        else:
            problems += check_urdf(urdf, folder=root)
    if problems:
        raise SeqAuthoringError(f"{root} is not an arm to {to} yet:\n" + "\n".join(f"- {p}" for p in problems))
    return replace(decl, folder=root.resolve(), recording_layouts=recording_layouts), notes, ran
