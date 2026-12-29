# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A JAX policy's switches (xla.py, and optimize()'s path for it), on jax's CPU backend. Each test pins one guarantee:
  the functions jax.jit made are found where an openpi policy holds them - in a closure beside its frozen parameters -
  with the typed random key it splits on every call, and put back as they were;
  one jitted at the top of a file of the policy's own is found where its code names it, whoever holds that code, and
  a policy with none is told where they were looked for;
  a function compiled with XLA's command-buffer options answers as the function itself does;
  with its key set from each run's seed, two eager runs of an observation draw alike, so the graphs can be checked;
  the command buffers stay on where they are faster and the outputs the same, with what each asked for named;
  precision casts the parameters the jitted function is given, judged within the tolerance, and put back when off;
  torch_compile, fused_kernels and tensorrt say what XLA does already, or that it has no counterpart.
Every act is timed on the stand-ins' own time (tests/engine/_clock.py), so command buffers that save nothing are judged
no faster however busy the machine.

    python -m pytest -q tests/engine/test_xla.py
"""
from __future__ import annotations

import functools
import importlib
import sys
import threading

import pytest

jax = pytest.importorskip("jax")
np = pytest.importorskip("numpy")
import jax.numpy as jnp  # noqa: E402

from sequence_ai.engine import xla  # noqa: E402
from sequence_ai.engine.optimize import apply, optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402

FAST = threading.local()
NET_MODULE = MODEL = DECORATED = None  # Each test supplies the name its policy actually calls.


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The acts each test times, on the stand-ins' own time (_clock): the same work is the same time on every run."""
    return _clock.install(monkeypatch)


def _module_jit(fn, state):
    """openpi's module_jit, as far as it matters here: jax.jit of a function of the model's state, the state frozen in
    the closure of the wrapper the policy calls."""
    jitted_fn = jax.jit(fn)

    def wrapper(*args):
        return jitted_fn(state, *args)

    return wrapper


def _sample(state, key, x):
    noise = jax.random.normal(key, x.shape)
    for _ in range(4):
        noise = noise + 0.1 * jnp.tanh(noise @ state["w"] + x)
    return noise


class Policy:
    """openpi's Policy, as far as optimize() sees it: its jitted sampling and a typed key split on every call."""

    def __init__(self) -> None:
        state = {"w": jax.random.normal(jax.random.key(1), (64, 64)) * 0.1}
        self._sample_actions = _module_jit(_sample, state)
        self._rng = jax.random.key(0)

    def infer(self, observation):
        self._rng, key = jax.random.split(self._rng)
        return {"actions": np.asarray(self._sample_actions(key, jnp.asarray(observation["state"])))}


def _examples(n=3):
    return [{"state": np.full((1, 64), i / 10, dtype=np.float32)} for i in range(n)]


def test_the_jitted_function_its_parameters_and_its_key_are_found_where_the_policy_holds_them():
    policy = Policy()
    found = xla.find({"self": policy})
    assert len(found.jitted) == 1 and found.jitted[0].kind == "cell"
    assert len(found.trees) == 1 and found.trees[0].kind == "cell"
    assert [(p.kind, p.key) for p in found.keys] == [("attr", "_rng")]
    first = policy._rng
    found.seed(5)
    assert not bool(jnp.all(jax.random.key_data(policy._rng) == jax.random.key_data(first)))
    found.put_back_keys()
    assert policy._rng is first


NET = """
import functools

import jax
import jax.numpy as jnp


@jax.jit
def next_steps(params, x):
    return jnp.tanh(x @ params["w"])


@functools.partial(jax.jit, static_argnames="times")
def scaled(x, times=2):
    for _ in range(times):
        x = x * 2
    return x


def through(params, x):
    return next_steps(params, x)


@jax.jit
def inside(x):
    return x + 1


@jax.jit
def outside(x):
    return inside(x) * 2


def never(params, x):
    return x


def compiled(method):             # a decorator of the policy's own: what jax.jit made is in its closure alone
    jitted = jax.jit(method, static_argnums=0)

    @functools.wraps(method)
    def call(self, x):
        return jitted(self, x)
    return call


class Decorated:
    @compiled
    def __call__(self, x):
        return jnp.tanh(x)


class Net:
    def __init__(self):
        self.params = {"w": jnp.eye(64) * 0.5}

    def __call__(self, x):
        return next_steps(self.params, x)


class Methods:                    # jitted in its class, as JAX's own guide writes a method: `self` a static argument
    @functools.partial(jax.jit, static_argnums=0)
    def __call__(self, x):
        return jnp.tanh(x)
"""


@pytest.fixture
def net(tmp_path, monkeypatch):
    """A policy's own file, its functions jitted at the top of it (`@jax.jit` over a def), imported as a policy's is."""
    (tmp_path / "net_of_a_policy.py").write_text(NET)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("net_of_a_policy", None)
    yield importlib.import_module("net_of_a_policy")
    sys.modules.pop("net_of_a_policy", None)


class _Holds:
    """A policy that holds its network, whose class's code names the jitted function."""

    def __init__(self, net) -> None:
        self.net = net.Net()

    def infer(self, observation):
        return {"actions": np.asarray(self.net(jnp.asarray(observation["state"])))}


def _by_itself(net):
    """A policy that is one function, naming the jitted function in its own file."""
    space = {"next_steps": net.next_steps, "params": net.Net().params, "np": np, "jnp": jnp}
    exec("def infer(observation):\n"
         "    return {'actions': np.asarray(next_steps(params, jnp.asarray(observation['state'])))}", space)
    return space["infer"]


def _by_its_module(net):
    params = net.Net().params
    return lambda observation: {"actions": np.asarray(NET_MODULE.next_steps(params, jnp.asarray(observation["state"])))}


def _through_a_helper(net):
    params, through = net.Net().params, net.through
    return lambda observation: {"actions": np.asarray(through(params, jnp.asarray(observation["state"])))}


@pytest.mark.parametrize("policy_of", [lambda net: _Holds(net).infer, _by_itself, _by_its_module, _through_a_helper])
def test_a_function_jitted_at_the_top_of_a_file_is_found_where_the_policys_code_names_it(net, monkeypatch, policy_of):
    monkeypatch.setitem(globals(), "NET_MODULE", net)
    policy, original = policy_of(net), net.next_steps
    expected = policy(_examples()[2])["actions"]
    report = {"switches": {"cuda_graphs": {"on": True, "xla_options": dict(xla.GRAPHS)}}}
    applied = apply(policy, report, say=lambda line: None)
    assert applied.on == ["cuda_graphs"], applied.report["switches"]["cuda_graphs"]
    # what the policy calls now is the function compiled with those options, and it answers as it did
    called = []
    monkeypatch.setattr(xla.Buffered, "__call__", lambda self, *args: called.append(self.fn) or self.fn(*args))
    assert np.array_equal(policy(_examples()[2])["actions"], expected)
    assert called == [original]


@pytest.mark.parametrize("policy_of, names", [
    (lambda net: (lambda observation: {"actions": np.asarray(NET_MODULE.scaled(observation["state"], times=3))}),
     ["scaled"]),
    (lambda net: (lambda observation: {"actions": np.asarray(MODEL(observation["state"]))}),
     ["__call__"]),
    (lambda net: (lambda observation: {"actions": np.asarray(DECORATED(observation["state"]))}),
     [None]),
])
def test_a_function_is_compiled_again_with_the_arguments_it_was_told_are_static(net, monkeypatch, policy_of, names):
    monkeypatch.setitem(globals(), "NET_MODULE", net)
    monkeypatch.setitem(globals(), "MODEL", net.Methods())
    monkeypatch.setitem(globals(), "DECORATED", net.Decorated())
    policy = policy_of(net)
    expected = policy(_examples()[1])["actions"]
    found = xla.find({}, policy)
    assert [place.key for place in found.jitted] == names
    for place in found.jitted:
        place.set(xla.Buffered(place.value, {}))
    try:
        # a loop count, or the object a method is bound to: no array, so compiled again without that, the call raises
        assert np.array_equal(policy(_examples()[1])["actions"], expected)
    finally:
        for place in found.jitted:
            place.put_back()
    assert [place.get() for place in found.jitted] == [place.value for place in found.jitted]


def test_class_and_static_jits_keep_their_binding_and_are_restored():
    class Methods:
        @staticmethod
        @jax.jit
        def from_input(value):
            return value + 2

        @classmethod
        @functools.partial(jax.jit, static_argnums=0)
        def from_class(cls, value):
            return value + cls.bias

        bias = 3

        def infer(self, value):
            return self.from_input(value), self.from_class(value)

    policy = Methods()
    before = vars(Methods).copy()
    found = xla.find({}, policy.infer)
    assert [place.key for place in found.jitted] == ["from_input", "from_class"]
    try:
        for place in found.jitted:
            place.set(xla.Buffered(place.value, {}))
        assert tuple(map(int, policy.infer(jnp.asarray(5)))) == (7, 8)
    finally:
        for place in found.jitted:
            place.put_back()
    assert all(vars(Methods)[name] is before[name] for name in ("from_input", "from_class"))


def test_a_module_attribute_does_not_select_an_unused_global_with_the_same_name():
    scope = {"jnp": jnp, "squeeze": jax.jit(lambda value: value + 10)}
    exec("def infer(value):\n    return jnp.squeeze(value)", scope)
    assert xla.find({}, scope["infer"]).jitted == []


def test_replaying_an_xla_report_keeps_a_top_level_jits_explicit_device():
    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("requires two CPU devices")
    scope = {"selected": jax.jit(lambda value: value * 2, device=devices[1])}
    exec("def infer(value):\n    return selected(value)", scope)
    sample = jax.device_put(jnp.asarray(2), devices[0])
    assert scope["infer"](sample).device == devices[1]

    graph = {"on": True, "xla_options": dict(xla.GRAPHS)}
    restored = apply(scope["infer"], {"switches": {"cuda_graphs": graph}}, say=lambda line: None)
    assert restored.on == ["cuda_graphs"]
    actual = restored.policy(sample)
    assert int(actual) == 4 and actual.device == devices[1]


def test_replaying_a_report_leaves_all_jits_in_place_if_one_configuration_is_unavailable():
    class Two:
        def __init__(self):
            self.first = jax.jit(lambda value: value + 1)
            self.second = jax.jit(lambda value: value * 2)
            self.second._jit_info = "kept some other way"

        def infer(self, value):
            return self.second(self.first(value))

    policy = Two()
    before = policy.first, policy.second
    graph = {"on": True, "xla_options": dict(xla.GRAPHS)}
    restored = apply(policy.infer, {"switches": {"cuda_graphs": graph}}, say=lambda line: None)
    assert restored.on == []
    assert f"JAX {jax.__version__} " in restored.report["switches"]["cuda_graphs"]["why"]
    assert (policy.first, policy.second) == before
    assert int(restored.policy(jnp.asarray(2))) == 6


def test_what_an_installed_package_keeps_to_itself_is_not_the_policys(tmp_path, monkeypatch):
    """A package's own functions name its jitted ones: none is the policy's, but one that the policy's code names is."""
    (tmp_path / "site-packages").mkdir()
    (tmp_path / "site-packages" / "a_package.py").write_text(NET)
    monkeypatch.syspath_prepend(str(tmp_path / "site-packages"))
    sys.modules.pop("a_package", None)
    package = importlib.import_module("a_package")
    try:
        monkeypatch.setitem(globals(), "NET_MODULE", package)
        assert xla.find({}, lambda observation: NET_MODULE.through(None, observation)).jitted == []
        named = xla.find({}, lambda observation: NET_MODULE.next_steps(None, observation)).jitted
        assert [(place.holder is vars(package), place.key) for place in named] == [(True, "next_steps")]
    finally:
        sys.modules.pop("a_package", None)


def test_what_was_at_the_top_of_a_file_is_put_back(net):
    policy, original = _Holds(net), net.next_steps
    found = xla.find({"self": policy}, policy.infer)
    assert [(place.holder is vars(net), place.key) for place in found.jitted] == [(True, "next_steps")]
    found.jitted[0].set("another")
    assert net.next_steps == "another"
    found.jitted[0].put_back()
    assert net.next_steps is original


def test_a_function_only_jitted_code_calls_is_part_of_what_calls_it_and_jaxs_own_are_not_the_policys(net):
    softmax = next(f for f in (jax.nn.log_sigmoid, jax.nn.softmax, jax.numpy.linalg.norm, jax.scipy.special.logsumexp,
                               jax.jit(lambda x: x)) if xla._jitted(f))
    space = {"outside": net.outside, "of_jax": softmax}
    exec("def infer(observation):\n    of_jax\n    return outside(observation)", space)
    found = xla.find({}, space["infer"]).jitted
    # `inside` is compiled within `outside`: named by jitted code alone, it is not one to replace
    assert "outside" in [place.key for place in found] and "inside" not in [place.key for place in found]
    assert all(not str(place.value.__module__).startswith("jax") for place in found)


def test_a_policy_whose_jitted_functions_are_not_found_is_told_where_they_were_looked_for(net):
    said = []
    for name in ("cuda_graphs", "whole_graph"):
        why = optimize(lambda observation: net.never(None, observation), _examples(),
                       say=said.append).report["switches"][name]["why"]
        # its beginning is what the platform's check knows it by
        assert why.startswith("the policy holds no torch module")
        assert "jax.jit" in why and "by name" in why and "module-level" in why
        assert "Keep" not in why                             # no graphs asked for: nothing for its author to change
    assert said[0] == f"optimize: nothing turned on - {why}"
    asked = optimize(lambda observation: net.never(None, observation), _examples(), cuda_graphs=True, say=said.append)
    assert "Keep the jitted function on the policy" in asked.report["switches"]["cuda_graphs"]["why"]


class _TooEarly:
    """What raises whatever it is asked: a web request outside of one."""

    def __call__(self):
        raise RuntimeError("asked outside of a request")

    def __getattr__(self, name):
        raise RuntimeError(f"asked outside of a request for {name}")


class _NotInstalled(type):
    """The class of transformers' stand-ins for a class whose package is missing: an ImportError for any public name."""

    def __getattribute__(cls, name):
        if name.startswith("_"):
            return super().__getattribute__(name)
        raise ImportError(f"{cls.__name__} requires a package that is not installed")


@pytest.mark.parametrize("held", [_TooEarly, lambda: _NotInstalled("Tokenizer", (), {})])
@pytest.mark.parametrize("place", ["class", "file"])
def test_what_raises_whatever_it_is_asked_does_not_stop_a_policy_that_reaches_it(net, monkeypatch, held, place):
    from sequence_ai.engine.optimize import JAX_GRAPHS

    monkeypatch.setattr(xla, "gpu", lambda: True)
    policy = _Holds(net)
    if place == "class":
        net.Net.request = held()
    else:
        net.request, made = held(), {}
        exec("def __call__(self, x):\n    return next_steps(self.params, x) if x is not request else x",
             vars(net), made)
        net.Net.__call__ = made["__call__"]
    fast = optimize(policy.infer, _examples(), say=lambda line: None)             # every switch as it is by default
    assert fast.report["switches"]["cuda_graphs"]["why"] == JAX_GRAPHS        # the jitted function found all the same


class _Within:
    """A policy's own wrapper of its jitted function, keeping the actions within limits: frozen, as equinox's are."""

    def __init__(self, fn):
        vars(self).update(fn=fn, lower=fn.lower, eval_shape=fn.eval_shape, __wrapped__=fn)

    def __setattr__(self, name, value):
        raise AttributeError(f"cannot assign to field {name!r}")

    def __call__(self, *args):
        return jnp.clip(self.fn(*args), -0.5, 0.5)


def test_a_wrapper_of_a_jitted_function_still_does_what_it_does_around_it(net, monkeypatch):
    monkeypatch.setattr(net, "next_steps", _Within(net.next_steps))              # at the top of a file
    policy = _Holds(net)
    policy.last = _Within(jax.jit(lambda x: x * 3))                               # and in an attribute
    infer = lambda observation: policy.last(policy.infer(observation)["actions"])  # noqa: E731
    beyond = {"state": np.full((1, 64), 9, dtype=np.float32)}                     # no observation of the check's is
    before = net.next_steps, policy.last, np.asarray(infer(beyond)).tobytes()
    applied = apply(infer, {"switches": {"cuda_graphs": {"on": True, "xla_options": dict(xla.GRAPHS)}}},
                    say=lambda line: None)
    assert applied.on == ["cuda_graphs"]
    assert (net.next_steps, policy.last, np.asarray(infer(beyond)).tobytes()) == before
    assert isinstance(net.next_steps.fn, xla.Buffered) and isinstance(policy.last.fn, xla.Buffered)


def test_a_jitted_function_whose_answers_part_is_put_back_where_it_was(net, monkeypatch):
    class Apart(xla.Buffered):                    # faster, and its answers the next number up
        def __call__(self, *args, **kwargs):
            FAST.on = True
            try:
                return jnp.nextafter(super().__call__(*args, **kwargs), jnp.inf)
            finally:
                FAST.on = False

    class Policy:
        def __init__(self):
            self.net, self.methods = net.Net(), net.Methods()

        def infer(self, observation):
            return {"actions": np.asarray(self.methods(self.net(jnp.asarray(observation["state"]))))}

    monkeypatch.setattr(xla, "gpu", lambda: True)
    monkeypatch.setattr(xla, "Buffered", Apart)
    monkeypatch.setattr(xla, "whole", lambda: dict(xla.GRAPHS))
    monkeypatch.setattr(net, "next_steps", _Launches(net.next_steps))
    policy = Policy()
    before = net.next_steps, vars(net.Methods)["__call__"], policy.infer(_examples()[1])["actions"].tobytes()
    fast = optimize(policy.infer, _examples(), cuda_graphs=True, whole_graph=True, say=lambda line: None)
    assert fast.on == []
    for name in ("cuda_graphs", "whole_graph"):
        assert "its outputs differed from eager mode's" in fast.report["switches"][name]["why"]
    assert (net.next_steps, vars(net.Methods)["__call__"], fast(_examples()[1])["actions"].tobytes()) == before


def test_a_jax_that_compiles_no_function_again_with_more_options_leaves_the_policy_as_it_is(monkeypatch):
    """JAX 0.4.31's: jax.jit takes no compiler options, and what it keeps of a function names none."""
    from jax._src import pjit

    class Older(pjit.PjitInfo):
        @property
        def compiler_options_kvs(self):
            raise AttributeError("'PjitInfo' object has no attribute 'compiler_options_kvs'")

    def jit(fn, **options):
        if "compiler_options" in options:
            raise TypeError("jit() got an unexpected keyword argument 'compiler_options'")
        return jitted(fn, **options)

    jitted = jax.jit
    policy = Policy()
    fn = xla.find({"self": policy}).jitted[0].value
    monkeypatch.setattr(fn, "_jit_info", Older(*[None] * len(pjit.PjitInfo._fields)), raising=False)
    monkeypatch.setattr(xla, "gpu", lambda: True)
    monkeypatch.setattr(jax, "jit", jit)
    xla._WHOLE.clear()
    try:
        fast = optimize(policy.infer, _examples(), cuda_graphs=True, whole_graph=True, say=lambda line: None)
    finally:
        xla._WHOLE.clear()
    whys = [fast.report["switches"][name]["why"] for name in ("cuda_graphs", "whole_graph")]
    assert f"JAX {jax.__version__} " in whys[0] and "this version of XLA" in whys[1]
    assert xla.find({"self": policy}).jitted[0].value is fn and fast(_examples()[1])["actions"].shape == (1, 64)


@pytest.mark.parametrize("request_graphs", [None, True])
def test_a_jit_on_cpu_says_that_graphs_need_a_gpu(monkeypatch, request_graphs):
    monkeypatch.setattr(xla, "gpu", lambda: False)
    lines = []
    fast = optimize(Policy().infer, _examples(), cuda_graphs=request_graphs, whole_graph=False, say=lines.append)
    assert fast.on == []
    assert "no GPU" in fast.report["switches"]["cuda_graphs"]["why"]
    assert any("no GPU" in line for line in lines)
    assert not any("--cuda-graphs" in line for line in lines)


def test_a_function_compiled_with_command_buffer_options_answers_as_the_function_does():
    policy = Policy()
    place = xla.find({"self": policy}).jitted[0]
    buffered = xla.Buffered(place.value, xla.GRAPHS)
    state = xla.find({"self": policy}).trees[0].value
    key, x = jax.random.key(3), jnp.ones((1, 64))
    assert np.array_equal(np.asarray(buffered(state, key, x)), np.asarray(place.value(state, key, x)))
    assert buffered.jitted is not None                       # jitted again from the function jax.jit was given
    unwrapped = xla.Buffered(_Opaque(place.value), xla.GRAPHS)             # one whose original is not to be had
    assert np.array_equal(np.asarray(unwrapped(state, key, x)), np.asarray(place.value(state, key, x)))
    unwrapped(state, key, x)
    assert len(unwrapped.compiled) == 1                      # lowered and compiled once for one signature


def test_whole_graph_takes_the_first_way_of_naming_loops_that_puts_a_loop_in_a_command_buffer(monkeypatch):
    tried = []

    def buffers(options):
        tried.append(options["xla_gpu_enable_command_buffer"])
        return options["xla_gpu_enable_command_buffer"] == "6"              # an XLA that reads only numbers

    xla._WHOLE.clear()
    monkeypatch.setattr(xla, "_buffers_loops", buffers)
    assert xla.whole() == {"xla_gpu_enable_command_buffer": "6", "xla_gpu_graph_min_graph_size": 1}
    assert xla.whole() is xla.whole() and tried == ["WHILE", "6"]           # asked once
    xla._WHOLE.clear()
    monkeypatch.setattr(xla, "_buffers_loops", lambda options: False)
    assert xla.whole() is None                                               # no GPU, or an XLA that cannot
    xla._WHOLE.clear()


def test_a_loop_is_in_no_command_buffer_on_a_cpu_and_a_kind_xla_refuses_is_no_error():
    assert not xla._buffers_loops({"xla_gpu_enable_command_buffer": "WHILE", **xla.GRAPHS})
    assert not xla._buffers_loops({"xla_gpu_enable_command_buffer": "NO_SUCH_KIND", **xla.GRAPHS})


class _Opaque:
    """A jitted function that does not say what it jitted."""

    def __init__(self, fn) -> None:
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self.fn.lower(*args, **kwargs)

    def eval_shape(self, *args, **kwargs):
        return self.fn.eval_shape(*args, **kwargs)


class _Quick:
    """A stand-in for Buffered: the same function without the time its launches take (FAST)."""

    def __init__(self, fn, options) -> None:
        self.fn, self.options = fn, dict(options)

    def __call__(self, *args, **kwargs):
        FAST.on = True
        try:
            return self.fn(*args, **kwargs)
        finally:
            FAST.on = False

    def lower(self, *args, **kwargs):
        return self.fn.lower(*args, **kwargs)

    def eval_shape(self, *args, **kwargs):
        return self.fn.eval_shape(*args, **kwargs)


class _Launches:
    """A jitted function that waits as its launches would, unless replayed from a command buffer (FAST): of a type of
    JAX's and of the module that wrote it, as what jax.jit returns is."""
    __module__ = "jaxlib"

    def __init__(self, fn) -> None:
        self.fn, self.__module__ = fn, fn.__module__

    def __call__(self, *args, **kwargs):
        # its launches: 4 ms of the clock's time, unless a command buffer replays them
        if not getattr(FAST, "on", False):
            _clock.CLOCK.wait(0.004)
        return self.fn(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self.fn.lower(*args, **kwargs)

    def eval_shape(self, *args, **kwargs):
        return self.fn.eval_shape(*args, **kwargs)


def _slow_policy():
    policy = Policy()
    place = xla.find({"self": policy}).jitted[0]
    place.set(_Launches(place.value))
    return policy


def test_command_buffers_stay_on_where_they_are_faster_and_the_outputs_the_same(monkeypatch):
    monkeypatch.setattr(xla, "gpu", lambda: True)
    monkeypatch.setattr(xla, "Buffered", _Quick)
    monkeypatch.setattr(xla, "whole", lambda: {"xla_gpu_enable_command_buffer": "WHILE", **xla.GRAPHS})
    policy = _slow_policy()
    fast = optimize(policy.infer, _examples(), cuda_graphs=True, whole_graph=True, say=lambda line: None)
    switch = fast.report["switches"]["cuda_graphs"]
    assert switch["on"] and switch["xla_options"] == {"xla_gpu_graph_min_graph_size": 1}
    # its while loops add nothing here: judged, and no faster than the straight-line buffers
    whole = fast.report["switches"]["whole_graph"]
    assert not whole["on"] and "faster" in whole["why"]
    assert "not_compared" not in fast.report                  # the key set from each seed: two eager runs drew alike


def test_precision_casts_the_parameters_judged_within_the_tolerance_and_put_back_when_off():
    policy = Policy()
    tree = xla.find({"self": policy}).trees[0]
    fast = optimize(policy.infer, _examples(), precision="fp16", tolerance=0.05, cuda_graphs=False,
                    whole_graph=False, say=lambda line: None)
    switch = fast.report["switches"]["precision"]
    assert switch["precision"] == "fp16" and switch["trees"] == 1 and 0 < switch["differences"]["max_abs"] < 0.05
    if not switch["on"]:
        assert tree.get() is tree.value and tree.get()["w"].dtype == jnp.float32


def test_the_switches_without_a_counterpart_in_xla_say_so():
    fast = optimize(Policy().infer, _examples(), torch_compile=True, fused_kernels=True, tensorrt=True, tolerance=0.1,
                    cuda_graphs=False, whole_graph=False, say=lambda line: None)
    whys = {name: fast.report["switches"][name]["why"] for name in ("torch_compile", "fused_kernels", "tensorrt")}
    assert whys == {"torch_compile": "a JAX model: XLA compiles each jitted function whole already",
                    "fused_kernels": "a JAX model: XLA fuses its kernels already",
                    "tensorrt": "a JAX model: TensorRT builds torch modules, and has no counterpart for JAX"}
    fp8 = optimize(Policy().infer, _examples(), precision="fp8", tolerance=0.1, cuda_graphs=False, whole_graph=False,
                   say=lambda line: None)
    assert fp8.report["switches"]["precision"]["why"].startswith("a JAX model: fp8 needs scaled multiplies")


def test_apply_compiles_a_jax_policys_functions_with_the_options_a_check_kept():
    report = {"switches": {"cuda_graphs": {"on": True, "xla_options": dict(xla.GRAPHS)},
                           "whole_graph": {"on": False, "why": "no faster with it"}}}
    policy, other = Policy(), Policy()
    applied = apply(policy.infer, report, say=lambda line: None)
    assert applied.on == ["cuda_graphs"] and applied.report["switches"]["cuda_graphs"]["xla_options"] == xla.GRAPHS
    assert isinstance(xla.find({"self": policy}).jitted[0].value, xla.Buffered)
    assert np.array_equal(policy.infer(_examples()[1])["actions"], other.infer(_examples()[1])["actions"])


def test_a_jax_policys_functions_stay_where_taking_them_out_would_compile_each_again_at_its_next_act():
    report = {"switches": {"cuda_graphs": {"on": True, "xla_options": dict(xla.GRAPHS)}}}
    policy, other = Policy(), Policy()
    applied = apply(policy.infer, report, say=lambda line: None)
    there = xla.find({"self": policy}).jitted[0].value
    assert applied.take_out() is False
    assert xla.find({"self": policy}).jitted[0].value is there and applied.on == ["cuda_graphs"]
    assert np.array_equal(policy.infer(_examples()[1])["actions"], other.infer(_examples()[1])["actions"])


def test_a_jax_policys_command_buffers_are_tried_only_when_asked_and_nothing_is_run_or_compiled_for_them(monkeypatch):
    from sequence_ai.engine.optimize import JAX_GRAPHS

    monkeypatch.setattr(xla, "gpu", lambda: True)
    monkeypatch.setattr(xla, "Buffered", lambda *a, **k: (_ for _ in ()).throw(AssertionError("compiled")))
    policy, said = Policy(), []
    calls = []
    infer = policy.infer
    fast = optimize(lambda observation: calls.append(1) or infer(observation), _examples(), say=said.append)
    assert fast.on == [] and calls == []                                       # nothing run, nothing compiled
    for name in ("cuda_graphs", "whole_graph"):
        assert fast.report["switches"][name]["why"] == JAX_GRAPHS
    assert said == [f"optimize: {name} off - {JAX_GRAPHS}; turn it on to try it: {name}=True, sequence serve --{flag}"
                    for name, flag in (("cuda_graphs", "cuda-graphs"), ("whole_graph", "whole-graph"))]
    assert "(True)" not in JAX_GRAPHS and "asked" not in JAX_GRAPHS     # its words, which a platform shows as they are
