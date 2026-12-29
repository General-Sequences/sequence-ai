# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A JAX policy's counterparts of optimize()'s switches, for a policy whose model jax.jit compiles:

    cuda_graphs      XLA's command buffers - its CUDA graphs - for the straight-line work of each jitted function,
                     down to the smallest stretch of it: XLA's own defaults already put its fusions, cuBLAS and cuDNN
                     calls and custom calls in them, from a few operations up
    whole_graph      its loops in command buffers too (a denoising loop), so a run is about one graph
                     (both tried on a JAX policy only when turned on: optimize.JAX_GRAPHS)
    precision        the floating-point parameters its jitted functions are given, in that dtype ("fp16", "fp32")
    torch_compile, fused_kernels    XLA compiles each jitted function whole and fuses its kernels already
    tensorrt         none: TensorRT builds torch modules

In one sentence: walk what the policy reaches (find) → the functions jax.jit made, in an attribute, a closure, a class
or at the top of a file of the policy's own; the typed random keys it holds in attributes, which optimize() sets from
each run's seed so that two runs draw alike; the parameter trees its jitted functions close over → a command-buffer
switch puts in each jitted function's place one that compiles it, for each new input signature, with XLA's
command-buffer options added to its existing settings (Buffered) → precision puts in each parameter tree's place its
floating-point arrays cast → optimize() judges each as it judges a torch switch.

WHY each jitted function recompiled with options of its own, never a flag set for the process: XLA reads its flags once,
when its backend starts, which is before any policy is loaded; options given to one compilation take effect there
alone, can be tried, and taken back.
WHY a key set from each run's seed: a JAX policy draws its noise from a key it holds and splits on every call, so its
second run of an observation draws other noise than its first; set from the run's seed before each call, eager mode and
each switch begin from the same key.
WHY options added to XLA's defaults, one kind at a time: a compilation's options set XLA's list of kinds of work it puts
in command buffers by adding one kind to its defaults, never by replacing the list; so cuda_graphs keeps the defaults
and lowers the smallest graph to one operation, and whole_graph adds loops.
WHY whole() compiles a small loop with each way of naming loops' kind, and looks for the loop inside a command buffer:
an XLA that reads the kinds' names takes WHILE; an earlier one reads only their numbers and refuses every name (jax
0.5.3's, where loops are 6); and one kind's number is another's in another version. What was compiled says which
works here.

jax is imported where it is used: importing this costs nothing.
"""
from __future__ import annotations

import dis
import functools
import inspect
import sys
import sysconfig
import types
from typing import Any, Callable, NamedTuple

from . import in_front

__all__ = ["find", "Found", "Place", "Buffered", "GRAPHS", "JIT_NOT_FOUND", "JIT_WHERE", "names_of", "whole", "gpu",
           "cast"]

# cuda_graphs' options, added to XLA's defaults: straight-line work in command buffers down to one operation
GRAPHS = {"xla_gpu_graph_min_graph_size": 1}
LOOPS = ("WHILE", "6")   # loops' kind of command-buffer work: by name, and by number for an XLA that reads only numbers
MIN_TREE = 1024          # a parameter tree holds at least this many floating-point numbers
JIT_NOT_FOUND = ("no function made by jax.jit was found in the policy's attributes, closures, methods, or module-level "
                 "calls it makes by name")
JIT_WHERE = "Keep the jitted function on the policy or call it by name at module level."   # to one who asked for graphs
_WHOLE: list = []        # whole()'s answer, once asked
_LIBRARY = ("<frozen ", sysconfig.get_paths()["stdlib"])   # how the files of Python's own library begin


def whole() -> dict | None:
    """whole_graph's options for this XLA: GRAPHS, and loops in command buffers too, by the first way of naming their
    kind that puts a small loop in a command buffer here; None where none does (no GPU, or an XLA that cannot)."""
    if not _WHOLE:
        _WHOLE.append(next((options for options in ({"xla_gpu_enable_command_buffer": kind, **GRAPHS} for kind in LOOPS)
                            if _buffers_loops(options)), None))
    return _WHOLE[0]


def _buffers_loops(options: dict) -> bool:
    """Whether a loop of ten steps, compiled with `options`, runs inside a command buffer: a while among the operations
    of one in the compiled program; False where XLA refuses the options."""
    import re

    import jax
    import jax.numpy as jnp

    def loop(w, x):
        return jax.lax.fori_loop(0, 10, lambda i, h: jnp.tanh(h @ w + 0.01 * i), x)

    try:
        lowered = jax.jit(loop, compiler_options=options).lower(jnp.ones((256, 256)), jnp.ones((1, 256)))
        text = lowered.compile().as_text()
    except Exception as exc:  # noqa: BLE001 (XLA says which option it refuses in its message alone)
        if "is not a valid enum value" in str(exc) or "argument 'compiler_options'" in str(exc):    # an older jax.jit's
            return False
        raise
    return any(" while(" in part for part in re.split(r"\n(?=\S)", text) if "command_buffer" in part.split("\n", 1)[0])


class Place(NamedTuple):
    """Where a value is held, so it can be put back: an object's or a class's attribute ("attr"), a closure's cell
    ("cell"), or a dict's item, a file's names among them ("item"); `value` what was there."""
    holder: Any
    kind: str
    key: Any
    value: Any
    descriptor: staticmethod | classmethod | None = None

    def get(self) -> Any:
        """What is there now."""
        if self.kind == "attr":
            held = vars(self.holder)[self.key]
            return held if self.descriptor is None else held.__func__
        if self.kind == "cell":
            return self.holder.cell_contents
        return self.holder[self.key]

    def set(self, value: Any) -> None:
        """Put `value` there."""
        if self.kind == "attr" and isinstance(self.holder, type):
            if self.descriptor is not None:
                value = self.descriptor if value is self.value else type(self.descriptor)(value)
            setattr(self.holder, self.key, value)
        elif self.kind == "attr":
            vars(self.holder)[self.key] = value         # never its setattr: a frozen object's, as equinox's are, raises
        elif self.kind == "cell":
            self.holder.cell_contents = value
        else:
            self.holder[self.key] = value

    def put_back(self) -> None:
        """Put back what was there."""
        self.set(self.value)


class Found(NamedTuple):
    """What a JAX policy holds: its jitted functions, its typed random keys, and the parameter trees its jitted
    functions close over, each where it is held."""
    jitted: list
    keys: list
    trees: list

    def seed(self, seed: int) -> None:
        """Each random key the policy holds, from its first value and `seed`: two runs with one seed draw alike."""
        import jax

        for place in self.keys:
            place.set(jax.random.fold_in(place.value, seed))

    def put_back_keys(self) -> None:
        """Each random key as it was found."""
        for place in self.keys:
            place.put_back()


def gpu() -> bool:
    """Whether JAX runs on a GPU here."""
    try:
        import jax

        return any(device.platform == "gpu" for device in jax.devices())
    except Exception:  # noqa: BLE001 (a JAX that cannot start its backend runs nothing)
        return False


def _jitted(value: Any) -> bool:
    """Whether jax.jit itself returned this, or a switch put it there (Buffered).

    WHY by its type: a wrapper of a jitted function has a lower() too, and does more than what it jitted - it may keep
    the actions within limits -, so it stays, and what it holds is looked into; and an object of the policy's may raise
    whatever it is asked (a web request outside of one), which would stop a server that asks for no switch."""
    return callable(value) and (type(value) is Buffered or _of_jax(type(value)) and hasattr(value, "lower")
                                and hasattr(value, "eval_shape"))


def _of_jax(value: Any) -> bool:
    """Whether a module, a function, a class or an object of one is JAX's own."""
    home = value.__name__ if isinstance(value, types.ModuleType) else getattr(value, "__module__", None)
    return str(home).partition(".")[0] in ("jax", "jaxlib")


def _installed(value: Any) -> bool:
    """Whether a function or a class is written in an installed package or in Python's library, not in a file of the
    policy's."""
    path = (value.__code__.co_filename if isinstance(value, types.FunctionType)
            else getattr(sys.modules.get(value.__module__), "__file__", None) or "")
    return "site-packages" in path or "dist-packages" in path or path.startswith(_LIBRARY)


def _references(code: types.CodeType) -> set[tuple[str, ...]]:
    """The global reads in this code, including qualified reads such as `other.run`."""
    found = set()
    path: tuple[str, ...] = ()
    for op in dis.get_instructions(code):
        if op.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            path = (op.argval,)
        elif path and op.opname in ("LOAD_ATTR", "LOAD_METHOD"):
            path = (*path, op.argval)
        else:
            path = ()
        if path:
            found.add(path)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            found.update(_references(const))
    return found


def names_of(code: types.CodeType) -> set[str]:
    """The global names the function reads, including in a comprehension or a lambda inside it."""
    return {path[0] for path in _references(code)}


def _key(value: Any) -> bool:
    try:
        import jax

        return isinstance(value, jax.Array) and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
    except Exception:  # noqa: BLE001 (an array that cannot say its dtype is no key)
        return False


def _floats(value: Any) -> int:
    """How many floating-point numbers the jax arrays of a tree hold (0 for anything else)."""
    import jax
    import jax.numpy as jnp

    try:
        leaves = jax.tree_util.tree_leaves(value)
    except Exception:  # noqa: BLE001 (not a tree)
        return 0
    return sum(int(leaf.size) for leaf in leaves
               if isinstance(leaf, jax.Array) and not _key(leaf) and jnp.issubdtype(leaf.dtype, jnp.floating))


def find(names: dict, policy: Any = None, *, depth: int = 3) -> Found:
    """The jitted functions, typed random keys and parameter trees reachable from `names` (what the policy reaches, by
    name) and from `policy` itself: through objects' attributes, dicts' items and functions' closures, `depth` levels
    down; then the jitted functions among the methods of those objects' classes, and those the policy's own code names
    at the top of a file - its functions' and methods', and what they name there in turn, `depth` levels down again.
    A parameter tree is a closure's value beside a jitted function in that closure - jax.jit's function of a model's
    state - holding at least MIN_TREE floating-point numbers.

    WHY only what the policy's own code names, and none of JAX's own: a file's other functions, and those an installed
    package keeps to itself, are not the policy's act; and one function a switch cannot run turns it off for all.
    WHY the code is read once everything is walked: what an object holds is found as deep as it was, whoever else
    names the object."""
    jitted, keys, trees = [], [], []
    seen: set = set()
    code: list = []          # the functions and classes met, with the levels left below each

    def walk(value: Any, left: int) -> None:
        if id(value) in seen or left < 0 or value is None or isinstance(value, (str, bytes, int, float, bool, type,
                                                                                 types.ModuleType)):
            return
        seen.add(id(value))
        if isinstance(value, functools.partial):
            for held in (value.func, *value.args, *value.keywords.values()):
                if not _jitted(held):
                    walk(held, left)
            return
        if isinstance(value, types.FunctionType):
            code.append((value, left))
            cells = list(zip(value.__code__.co_freevars, value.__closure__ or ()))
            held = []
            for _, cell in cells:
                try:
                    held.append((cell, cell.cell_contents))
                except ValueError:
                    continue
            has_jitted = any(_jitted(contents) for _, contents in held)
            for cell, contents in held:
                if _jitted(contents):
                    jitted.append(Place(cell, "cell", None, contents))
                elif has_jitted and _floats(contents) >= MIN_TREE:
                    trees.append(Place(cell, "cell", None, contents))
                else:
                    walk(contents, left - 1)
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None:
                walk(wrapped, left - 1)
            return
        if isinstance(value, types.MethodType):
            walk(value.__func__, left)
            walk(value.__self__, left - 1)
            return
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if _jitted(item):
                    jitted.append(Place(value, "item", key, item))
                elif _key(item):
                    keys.append(Place(value, "item", key, item))
                else:
                    walk(item, left - 1)
            return
        code.append((type(value), left))
        attrs = getattr(value, "__dict__", None)
        if not isinstance(attrs, dict):
            return
        for name, item in list(attrs.items()):
            if name.startswith("__"):
                continue
            if _jitted(item):
                jitted.append(Place(value, "attr", name, item))
            elif _key(item):
                keys.append(Place(value, "attr", name, item))
            else:
                walk(item, left - 1)

    placed: set = set()

    def place(holder: Any, kind: str, name: str, value: Any, descriptor=None) -> None:
        """A jitted function a class or a file holds by name: once, whoever names it."""
        if not _of_jax(value) and (id(holder), name) not in placed:
            placed.add((id(holder), name))
            jitted.append(Place(holder, kind, name, value, descriptor))

    def methods(cls: type, left: int) -> None:
        for held_by in cls.__mro__:
            for name, item in list(vars(held_by).items()):
                descriptor = item if isinstance(item, (staticmethod, classmethod)) else None
                item = descriptor.__func__ if descriptor is not None else item
                if _jitted(item):
                    place(held_by, "attr", name, item, descriptor)
                if isinstance(item, property):
                    item = item.fget
                if isinstance(item, types.FunctionType) and not _installed(held_by):
                    walk(item, left)

    def named(fn: types.FunctionType, left: int) -> None:
        for *modules, name in sorted(_references(fn.__code__)):
            file = fn.__globals__
            for parent in modules:
                module = file.get(parent)
                if not isinstance(module, types.ModuleType) or _of_jax(module):
                    break
                file = vars(module)
            else:
                item = file.get(name)
                if _of_jax(item):
                    continue
                if _jitted(item):
                    place(file, "item", name, item)
                elif isinstance(item, type):
                    code.append((item, left - 1))
                else:
                    walk(item, left - 1)

    for value in (*names.values(), policy):
        if not _jitted(value) and not _key(value):      # one itself is held by the policy's code: found there, below
            walk(value, depth)
    code[:] = [(one, depth) for one, _ in code]
    read: set = set()
    for one, left in code:                              # grows with what that code names
        if left < 0 or id(one) in read or _of_jax(one):
            continue
        read.add(id(one))
        if isinstance(one, type):
            methods(one, left)
        elif not _installed(one):
            named(one, left)
    return Found(jitted, keys, trees)


class JitConfigurationUnavailable(RuntimeError):
    """A jitted function that cannot be compiled again with options added to its own, and why."""


def _compile_like(fn: Callable, options: dict) -> Callable:
    """Add compiler options to the existing JIT configuration, preserving how the policy calls and places it."""
    import jax

    why = f"JAX {jax.__version__} gives no way to compile a jitted function again with more options"
    try:
        from jax._src import pjit
    except ImportError as exc:
        raise JitConfigurationUnavailable(why) from exc

    config = getattr(fn, "_jit_info", None)
    build = getattr(pjit, "_make_jit_wrapper", None) or getattr(pjit, "_cpp_pjit", None)
    if config is None:
        # Older JAX keeps the same configuration in the trace closure.
        trace = inspect.unwrap(getattr(fn, "trace", fn))
        if inspect.isfunction(trace):
            config = inspect.getclosurevars(trace).nonlocals.get("jit_info")
    original = getattr(fn, "_fun", None)
    if (not callable(original) or not callable(build) or not isinstance(config, getattr(pjit, "PjitInfo", ()))
            or not hasattr(config, "compiler_options_kvs")):
        raise JitConfigurationUnavailable(why)
    compiled_with = {**options, **dict(config.compiler_options_kvs)}
    return build(original, config._replace(compiler_options_kvs=tuple(compiled_with.items())))


class Buffered:
    """A jitted function compiled with XLA `options` added to its defaults (GRAPHS, whole()), called in its place, as a
    class's method too: the function jax.jit was given, jitted again with its configuration and the added compiler
    options, so it still honors each argument, device and sharding the original was given.

    WHY jitted again, not lowered and compiled by hand: a lowering unflattens the arguments' tree outside jax's own
    tree functions, where a model's typed dataclass checks what it is given and refuses the placeholders it gets;
    jitted again, the calls take jax's own path. A function whose original is not to be had (no __wrapped__) is
    lowered and compiled for each signature, with jaxtyping's checks off while it is."""

    def __init__(self, fn: Callable, options: dict) -> None:
        self.fn, self.options = fn, dict(options)
        self.compiled: dict = {}
        original = getattr(fn, "__wrapped__", None)
        self.jitted = _compile_like(fn, self.options) if callable(original) else None
        in_front.add(self)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        return self if instance is None else types.MethodType(self, instance)

    def __call__(self, *args, **kwargs):
        if self.jitted is not None:
            return self.jitted(*args, **kwargs)
        import jax

        leaves, tree = jax.tree_util.tree_flatten((args, kwargs))
        signature = (tree, tuple((tuple(getattr(x, "shape", ())), str(getattr(x, "dtype", type(x).__name__)))
                                 for x in leaves))
        executable = self.compiled.get(signature)
        if executable is None:
            with _unchecked():
                executable = self.fn.lower(*args, **kwargs).compile(compiler_options=self.options)
            self.compiled[signature] = executable
        return executable(*args, **kwargs)

    def forget(self, wait_s: float) -> bool:
        """What it compiled itself let go of (in_front.forget): jax.clear_caches() clears jax.jit's alone."""
        held = bool(self.compiled)
        self.compiled.clear()
        return held

    def take_out(self) -> bool:
        """Never, while its policy serves: the function itself was not called since, and would compile at its next
        call, which holds a robot for as long as the policy's first act took."""
        return False

    def lower(self, *args, **kwargs) -> Any:
        """The function's own lowering, so a Buffered is found as a jitted function too."""
        return self.fn.lower(*args, **kwargs)

    def eval_shape(self, *args, **kwargs) -> Any:
        """The function's own output shapes."""
        return self.fn.eval_shape(*args, **kwargs)


class _unchecked:
    """jaxtyping's runtime checks off while a lowering runs, where they would check placeholders, not arrays."""

    def __enter__(self):
        import sys

        self.config = getattr(sys.modules.get("jaxtyping"), "config", None)
        if self.config is not None:
            self.before = self.config.jaxtyping_disable
            self.config.update("jaxtyping_disable", True)
        return self

    def __exit__(self, *exc):
        if self.config is not None:
            self.config.update("jaxtyping_disable", self.before)
        return False


def cast(tree: Any, dtype: Any) -> Any:
    """`tree` with each floating-point jax array in it as `dtype`; everything else as it is."""
    import jax
    import jax.numpy as jnp

    def one(leaf):
        if isinstance(leaf, jax.Array) and not _key(leaf) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(dtype)
        return leaf

    return jax.tree_util.tree_map(one, tree)
