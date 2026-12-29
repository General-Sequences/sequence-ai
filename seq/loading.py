"""
Loading what a command names — a file, file.py:Class, pkg.module:Class, or -m pkg.module[:Class] — and what the class
it finds is: a @seq.policy. `sequence deploy` (its --dry-run too) loads through here.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from seq._partial import refusals_kept
from seq.errors import MissingPackage, SeqAuthoringError


def load_deployable(ref: str) -> tuple[str, type]:
    """The decorated class `ref` names, and what it is: "policy".

    `ref` is `path/to/file.py`, `file.py:Class`, `pkg.module` or `pkg.module:Class` (`-m` passes the module forms).
    Without a class name the module must define exactly one decorated class. A file is imported under its own module
    name with its directory on `sys.path` — the name `handler_ref` records — so a file that loads here also loads on
    the worker."""
    from seq.registry import _REG_ATTR

    def kind_of(obj: Any) -> str | None:
        own = getattr(obj, "__dict__", {}) if isinstance(obj, type) else {}
        return "policy" if _REG_ATTR in own else None

    target, _, cls_name = ref.partition(":")
    module = import_target(target)
    if cls_name:
        cls = getattr(module, cls_name, None)
        if cls is None:
            raise SeqAuthoringError(f"{ref}: no attribute {cls_name!r} in {target}")
        kind = kind_of(cls)
        if kind is None:
            raise SeqAuthoringError(f"{ref}: {cls_name} is not a @policy class")
        return kind, cls
    found = {id(obj): obj for obj in vars(module).values() if kind_of(obj)}
    if not found:
        raise SeqAuthoringError(f"{target} defines no @policy class; decorate one, or name it with "
                                f"'{target}:ClassName'")
    if len(found) > 1:
        names = ", ".join(sorted(c.__name__ for c in found.values()))
        raise SeqAuthoringError(f"{target} defines {len(found)} policies ({names}); name one with "
                                f"'{target}:ClassName'")
    cls = next(iter(found.values()))
    return kind_of(cls), cls




_OWN_DISTS = {"seq": "sequence-ai", "sequence_ai": "sequence-ai"}


_MOVED = {"sequence_base": "sequence_ai.base"}




_PACKAGES = {
    "attr": "attrs", "bs4": "beautifulsoup4", "cv2": "opencv-python", "dateutil": "python-dateutil",
    "dotenv": "python-dotenv", "git": "GitPython", "PIL": "pillow", "serial": "pyserial", "skimage": "scikit-image",
    "sklearn": "scikit-learn", "usb": "pyusb", "yaml": "PyYAML", "zmq": "pyzmq",
    **{name: name for name in (
        "accelerate", "av", "diffusers", "einops", "flax", "gymnasium", "h5py", "imageio", "jax", "lerobot",
        "matplotlib", "mujoco", "numpy", "onnxruntime", "pandas", "peft", "pyrealsense2", "requests", "safetensors",
        "scipy", "tensorflow", "timm", "torch", "torchaudio", "torchvision", "tqdm", "transformers")},
}


def _version_of(dist: str) -> str:
    """' 0.55.0', the installed release of `dist`, or '' where its metadata cannot be read."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f" {version(dist)}"
    except PackageNotFoundError:
        return ""


def _missing_dependency(exc: ModuleNotFoundError, own: str, verb: str = "deploy") -> str | None:
    """A package the policy file imports that is not installed here, when that - not the policy module itself - is why
    its import failed: ModuleNotFoundError.name is the missing top-level module, and here it differs from the policy's
    own name. sequence deploy imports the file on this machine to build the deployment, so what it imports at the top must
    be installed here too; naming the package and the fix beats re-raising "No module named 'numpy'" - the package by
    the name pip knows it by, where that is known (_PACKAGES), else the import alone, and where to list its package.
    None when the policy module itself was not found (a different problem, with its own words)."""
    missing = getattr(exc, "name", None)
    if not missing:
        return None
    top = own.split(".", 1)[0]
    if missing == own or missing == top or own.startswith(missing + "."):
        return None


    moved = _MOVED.get(missing.split(".", 1)[0])
    if moved:

        return f"imports {missing!r}: since sequence-ai 0.70.0 that is {moved} - import from there"
    dist = _OWN_DISTS.get(missing.split(".", 1)[0]) if "." in missing else None
    if dist:
        return f"imports {missing!r}, which this {dist}{_version_of(dist)} does not have: a module of its own, not a " \
               "package to install"
    package = _PACKAGES.get(missing)
    unknown = "check the import's spelling, and install the package it comes from, which pip may know by another name"
    if verb != "deploy":
        return f"imports {missing!r}, which is not installed here: {f'pip install {package}' if package else unknown}"
    fix = (f" - pip install {package}" if package else
           f": {unknown}. List that package in your project's pyproject.toml or requirements.txt, or in the image your "
           "policy declares, so the deployment has it too")
    return (f"imports {missing!r}, which is not installed here. sequence deploy reads your policy file on this machine to "
            f"build the deployment, so a package it imports at the top must be installed here too{fix} (or move a "
            "heavy import into the method that uses it)")



INSTALL_HERE = ("https://generalsequences.com/docs/open-source/how-do-i-run-a-template-on-my-own-gpu/"
                "#install-what-the-image-installs")
_HOW = f"to install what its image installs, see {INSTALL_HERE}"


def installed(folder: str | os.PathLike, say: Callable[[str], Any]) -> None:
    """What the image of `folder`'s policy installs (requirements-policy.lock) and this machine lacks, all of it named at
    once and before anything is downloaded: a policy imports its torch as it is built, by when its weights are down.
    MissingPackage where torch or JAX is missing: the policy runs on them. Anything else is only named, and it goes on:
    the lock pins all the image has, and which of it the policy never imports, only its code knows."""
    from sequence_ai.engine.lerobot_check import _and

    from seq import discover
    from seq.image import _on_platform

    place = Path(folder)
    place = place.parent if place.is_file() else place
    lock = place / "requirements-policy.lock"


    if _on_platform() or not lock.is_file() or not any(
            lock.name in code.read_text("utf-8", "replace") for code in place.glob("*.py") if code.is_file()):
        return

    pins = re.findall(r"^([\w.-]+)==[^;\n]*$", lock.read_text("utf-8"), re.M)
    runs_on = [name for name in ("torch", "jax") if name in pins]
    if not runs_on:
        return
    stops = [name for name in runs_on if not importlib.util.find_spec(name)]
    lacks = stops + [name for name in pins if name not in runs_on and not _version_of(name)]
    if importlib.util.find_spec("cv2"):
        lacks = [name for name in lacks if not name.startswith("opencv-")]
    if not sys.platform.startswith("linux"):
        lacks = [name for name in lacks if not re.match(r"nvidia-|cuda-|triton$", name)]
    if not lacks:
        return
    named = lacks[:8] + [f"{len(lacks) - 8} more"] * (len(lacks) > 8)
    said = f"not installed here: {_and(named)}, which {discover.shown(lock.parent, lock.name)} pins"
    if stops:
        raise MissingPackage(said, hint=_HOW)
    say(f"{said} - {_HOW}")


def inside(folder: str | os.PathLike) -> bool:
    """Whether `folder` is the name of the folder the command runs in, a policy in it: typed again after `cd` there."""
    from seq import discover

    return Path(folder).parts == (Path.cwd().name,) and bool(discover.find(discover.files_of(Path.cwd()))[0])


@contextmanager
def its_packages(folder: str | os.PathLike) -> Iterator[None]:
    """The policy in `folder` built, or trained, on this machine: a package that its own methods import, as an official
    template's do, and that is not installed here is said in a line, with what installs it. A template's folder names
    all that its image installs (requirements-policy.lock), which is what it needs here too; on the platform, where the
    image is the machine, what it lacks goes into that. As it was raised where neither that nor _PACKAGES has the name:
    it may be a file of the folder's own."""
    from seq.image import _on_platform

    try:
        yield
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").split(".", 1)[0]
        package, lock = _PACKAGES.get(missing, missing), Path(folder) / "requirements-policy.lock"
        named = missing and missing not in (*_OWN_DISTS, *_MOVED) and lock.is_file() and re.search(
            rf"^{re.escape(package).replace('_', '[-_]')}[\w-]*==[^\s;+]+", lock.read_text(encoding="utf-8"), re.M | re.I)
        if not named and missing not in _PACKAGES:
            raise
        if _on_platform():


            adds = named.group() if named else package
            raise MissingPackage(f"{folder} imports {missing!r}, which its image does not install",
                                 hint=f'add .uv_pip_install("{adds}") to the image= in your policy, then train again'
                                 ) from exc
        raise MissingPackage(f"{folder} imports {missing!r}, which is not installed here",
                             hint=_HOW if named else f"pip install {package}") from exc


def load_folder(folder: str | os.PathLike, name: str | None = None, *, verb: str = "deploy") -> tuple[str, Any]:
    """The class `sequence deploy [folder]` deploys, or `sequence serve` serves (`verb`), and what it is: found by reading the
    folder's files (seq.discover) and imported by its path in the folder - the folder first on sys.path and the class's
    own folder second, as running that file would put it - so what imports here imports on the worker, where the folder
    is the code's top. A container policy (kind "container") comes back as the seq.container.ContainerPolicy its name
    holds, named as its deployment; a deploy takes the one file that declares it as well as its folder."""
    from seq import discover

    path = Path(folder)
    alone = path.suffix == ".py" or path.is_file()
    if alone:
        place = path.parent if str(path.parent) not in ("", ".") else Path(".")

        takes_a_folder = SeqAuthoringError(f"sequence {verb} takes a folder, all of whose files are its code: "
                                           f"sequence {verb} {place} - the folder {path.name} is in (add --name "
                                           f"<name> when it holds several)")
        if verb in ("serve", "train") and not path.exists():
            raise SeqAuthoringError(f"{folder}: no such file")
        if verb not in ("serve", "train", "deploy") or not path.is_file():
            raise takes_a_folder


        root, files = path.parent.resolve(), [(path.resolve(), path.name)]
    else:
        if not path.is_dir():
            from seq.template_fetch import names_a_template

            if inside(folder):
                raise SeqAuthoringError(f"{folder}: no such folder - you are in it: leave its name out, "
                                        f"`sequence {verb}`")
            named = str(folder).partition("@")[0] if verb == "deploy" and names_a_template(str(folder)) else None
            raise SeqAuthoringError(f"{folder}: no such folder" + (
                f" - if it is a template, `sequence init {named}` writes its code here first" if named else ""))
        root = path.resolve()
        files = discover.files_of(root)
    found, read = discover.find(files)
    if alone and verb == "deploy" and not any(f.kind == "container" for f in found):

        raise takes_a_folder


    chosen = discover.choose(found, name, str(folder), read, verb=verb, root=None if alone else root, files=files)
    top = chosen.module.split(".", 1)[0]
    held = sys.modules.get(top)
    held_at = getattr(held, "__file__", None) or next(iter(getattr(held, "__path__", []) or []), None)
    if held is not None and top in _LOADED:



        brought = [m for m in _IMPORTED_WITH.get(chosen.module, ()) if _within(sys.modules.get(m), root)]
        for loaded in [m for m in sys.modules if m == top or m.startswith(top + ".")] + brought:
            sys.modules.pop(loaded, None)
    elif held is not None and held_at and root not in Path(held_at).resolve().parents:
        raise SeqAuthoringError(f"{discover.shown(root, chosen.path)}: rename it or its folder - {top!r} is already a "
                                f"module here ({held_at}), so the platform would import that instead of your code")
    _LOADED.add(top)



    own = root.joinpath(*chosen.module.split(".")[:-1])
    for at, place in ((0, root), (1, own)):
        if str(place) not in sys.path:
            sys.path.insert(at, str(place))
    from sequence_ai.engine.kept import compiled_dir, leave_out_cpu_programs

    compiled_dir(chosen.deploys_as)
    leave_out_cpu_programs()
    before = set(sys.modules)
    try:
        with refusals_kept():
            module = importlib.import_module(chosen.module)
    except SeqAuthoringError:
        raise
    except ModuleNotFoundError as exc:
        dep = _missing_dependency(exc, chosen.module, verb)
        raise SeqAuthoringError(f"{discover.shown(root, chosen.path)}: {dep}" if dep else
                                f"{discover.shown(root, chosen.path)}: failed to import — {exc}"
                                f"{_newer_contract(exc)}") from exc
    except Exception as exc:
        raise SeqAuthoringError(f"{discover.shown(root, chosen.path)}: failed to import — {exc}"
                                f"{_newer_contract(exc)}") from exc
    _record(chosen.module, before, fresh=chosen.module not in before)
    cls = getattr(module, chosen.qualname, None)
    if chosen.kind == "container":
        return chosen.deploys_as, _container_of(cls, chosen)
    if cls is None:
        raise SeqAuthoringError(f"{chosen.ref}: no class {chosen.qualname!r} after importing {chosen.module}")
    return chosen.deploys_as, cls


def _container_of(held: Any, chosen: Any) -> Any:
    """The container policy the module's name holds once it ran, named as the deployment it makes (chosen.name): read
    from its file, the name may hold another thing by the end of it."""
    from dataclasses import replace

    from seq.container import ContainerPolicy

    if not isinstance(held, ContainerPolicy):
        raise SeqAuthoringError(f"{chosen.ref}: {chosen.qualname} is no container_policy(...) after importing "
                                f"{chosen.module}")
    return replace(held, name=chosen.name)


def _within(module: Any, root: Path) -> bool:
    """Whether `module` was loaded from a file under the folder `root`."""
    where = getattr(module, "__file__", None)
    return bool(where) and root in Path(where).resolve().parents


def load_kind(ref: str, kind: str) -> type:
    got, cls = load_deployable(ref)
    if got != kind:
        raise SeqAuthoringError(f"{ref}: {cls.__name__} is a @{got}, not a @{kind}")
    return cls



_LOADED: set[str] = set()


_IMPORTED_WITH: dict[str, tuple[str, ...]] = {}


def imported_with(module_name: str) -> tuple[str, ...] | None:
    """The modules first loaded while `module_name` was imported through here; None when it was not."""
    return _IMPORTED_WITH.get(module_name)


def _record(name: str, before: set[str], *, fresh: bool = False) -> None:
    """Keep what importing `name` loaded: a fresh import's replaces the record (a folder loaded again in this process,
    its module of the same name), an import that found the module loaded keeps the first."""
    got = tuple(sorted(set(sys.modules) - before))
    if fresh:
        _IMPORTED_WITH[name] = got
    else:
        _IMPORTED_WITH.setdefault(name, got)


def _newer_contract(exc: Exception) -> str:
    """What to add when a policy file declares a contract field this machine's sequence-ai does not know - a file
    written for a newer SDK, as a template's next version is: pydantic's own words ("Extra inputs are not permitted")
    do not say to upgrade. "" for any other failure. The contract is sequence-ai's own (sequence_ai.base), so its
    release is the one to name."""
    errors = getattr(exc, "errors", None)
    try:
        extra = [e for e in errors() if e.get("type") == "extra_forbidden"] if callable(errors) else []
    except Exception:
        extra = []
    if not extra:
        return ""
    try:
        from importlib.metadata import version

        have = version("sequence-ai")
    except Exception:
        have = "here"
    names = ", ".join(sorted({".".join(str(p) for p in e.get("loc", ())) for e in extra}))
    return (f"\n{names}: this sequence-ai ({have}) does not know that field, so the file was written for a newer "
            f"one: pip install -U sequence-ai")


def import_target(target: str) -> Any:
    """Import `target`, which is either a dotted module path or a path to a `.py` file."""
    before = set(sys.modules)
    if target.endswith(".py") or os.sep in target or (os.altsep and os.altsep in target):
        path = Path(target).resolve()
        if not path.is_file():
            raise SeqAuthoringError(f"{target}: no such file")
        mod_name = path.stem


        taken = ("the standard library's" if mod_name in sys.stdlib_module_names
                 else "an installed" if mod_name in sys.modules and mod_name not in _LOADED else None)
        if taken:
            raise SeqAuthoringError(f"{target}: rename the file — {mod_name!r} is {taken} module, so the platform "
                                    "would import that instead of your code")
        _LOADED.add(mod_name)
        parent = str(path.parent)

        if parent not in sys.path:
            sys.path.insert(0, parent)
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise SeqAuthoringError(f"{target}: could not load as a module")
        module = importlib.util.module_from_spec(spec)


        sys.modules[mod_name] = module
        try:

            with refusals_kept():
                spec.loader.exec_module(module)
        except SeqAuthoringError:
            raise
        except ModuleNotFoundError as exc:
            dep = _missing_dependency(exc, mod_name)
            raise SeqAuthoringError(f"{target}: {dep}" if dep else
                                    f"{target}: failed to import — {exc}{_newer_contract(exc)}") from exc
        except Exception as exc:
            raise SeqAuthoringError(f"{target}: failed to import — {exc}{_newer_contract(exc)}") from exc
        _record(mod_name, before)
        return module




    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.append(cwd)
    try:
        with refusals_kept():
            module = importlib.import_module(target)
        _record(target, before)
        return module
    except SeqAuthoringError:
        raise
    except ModuleNotFoundError as exc:
        dep = _missing_dependency(exc, target)
        raise SeqAuthoringError(f"{target}: {dep}" if dep else
                                f"{target}: no module named {target!r} (run from the policy's directory, or pass "
                                f"the path as {target}.py:ClassName)") from exc
    except Exception as exc:
        raise SeqAuthoringError(f"{target}: could not import module — {exc}{_newer_contract(exc)}") from exc
