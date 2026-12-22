# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A torch model's repeated module replayed from graphs of its own kernels (cuda_graphs.py). Each test pins one
guarantee, with the graph itself replaced by a fake (`capture`), so they run with no GPU:
  a shape's first call runs in eager mode, its graph is kept only when its output for that call is the same, byte for
  byte, and it is replayed for that shape afterwards;
  a shape whose graph's output differs, or whose capture fails, runs in eager mode permanently, reported once, and the
  random state is as it would be had nothing been captured;
  each shape is captured separately; a call with an argument no graph can be keyed on runs in eager mode;
  a call judges MOST_GRAPHS shapes at the most, graphed or not - one whose capture fails or differs counts too, and one
  never captured: each new shape past them runs in eager mode, neither captured nor checked, said once for them all;
  the census finds the outermost module called more than once per run with one shape, never one called once or with
  shapes that change;
  a module is graphed in place: the same object of the same class, its state_dict, parameters and other methods its
  own, its hooks run on each call; a forward that calls itself runs those calls within its own;
  a module called while the policy captures a graph of its own on the current stream runs its original forward there,
  neither captured nor replayed, and its shape is captured once that capture is over;
  a graph captured inside torch.autocast reads the weights themselves, never autocast's copies of them, which are freed
  as the autocast exits, and one captured for fp16 never answers for bf16;
  a graph shares the memory of its module's kept graphs alone, never that of one that is gone, which torch refuses;
  a capture that fails leaves the stream the process was on and torch's allocator as they were;
  nothing that runs on the CPU is graphed: a module or a method that computes nothing on the GPU is no candidate, a call
  given a tensor on the CPU is not captured, a capture that records nothing is not kept;
  an input expand() made is captured with its own strides over one slice of storage, which alone is copied, and
  answered as eager mode answers - a module that reads its strides too - where a dense one of its size is as before;

    python -m pytest -q tests/engine/test_cuda_graphs.py
"""
from __future__ import annotations

import contextlib
import threading
import time
import warnings
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402


class _Fake:
    """A graph whose output is `answers` (eager mode's own output by default), and which counts its replays."""

    made: list = []

    def __init__(self, inner, args, kwargs, pool, *, answer=None, fail=None) -> None:
        if fail is not None:
            torch.rand(4)                                 # a capture that draws from the generator before it fails
            raise fail
        self.inner, self.answer, self.replays = inner, answer, 0
        _Fake.made.append(self)

    def replay(self, args, kwargs):
        self.replays += 1
        return self.answer if self.answer is not None else self.inner(*args, **kwargs)


class _Double(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x, *, scale=1.0):
        self.calls += 1
        return x * 2 * scale


class _Same:
    """A value no graph can be keyed on, which a module can still use."""

    def __rmul__(self, other):
        return other


def _graphed(capture, said):
    return cuda_graphs.Graphed(_Double(), "head", say=said.append, capture=capture)


def test_a_shapes_first_call_runs_in_eager_mode_and_its_kept_graph_serves_later_calls():
    said: list = []
    _Fake.made = []
    g = _graphed(lambda inner, a, k, pool: _Fake(inner, a, k, pool), said)
    x = torch.ones(3)
    assert torch.equal(g(x), x * 2) and g.inner.calls == 2                # eager run, then the graph's check of it
    assert torch.equal(g(x + 1), (x + 1) * 2)
    assert len(_Fake.made) == 1 and _Fake.made[0].replays == 2 and g.inner.calls == 3
    assert said == ["cuda graphs: captured head for a new shape in 0.0 s"]


def test_a_graph_whose_output_differs_leaves_its_shape_in_eager_mode_reported_once():
    said: list = []
    g = _graphed(lambda inner, a, k, pool: _Fake(inner, a, k, pool, answer=torch.zeros(3)), said)
    x = torch.ones(3)
    for _ in range(3):
        assert torch.equal(g(x), x * 2)
    assert said == ["cuda graphs: head runs in eager mode for one of its shapes: "
                    "its graph's output differed from eager mode's"]
    assert len(g.eager) == 1 and not g.graphs


def test_a_capture_that_fails_leaves_its_shape_in_eager_mode_and_the_random_state_unchanged():
    said: list = []
    g = _graphed(lambda inner, a, k, pool: _Fake(inner, a, k, pool, fail=RuntimeError("operation not permitted")), said)
    torch.manual_seed(7)
    want = (torch.rand(2), torch.rand(2))
    torch.manual_seed(7)
    got_first = torch.rand(2)
    assert torch.equal(g(torch.ones(3)), torch.full((3,), 2.0))
    assert torch.equal(got_first, want[0]) and torch.equal(torch.rand(2), want[1])   # its draws undone
    assert said == ["cuda graphs: head runs in eager mode for one of its shapes: its capture failed "
                    "(RuntimeError: operation not permitted)"]
    g(torch.ones(3))
    assert len(said) == 1                                                    # reported once


def test_each_shape_is_captured_separately_and_an_argument_no_graph_is_keyed_on_runs_in_eager_mode():
    said: list = []
    _Fake.made = []
    g = _graphed(lambda inner, a, k, pool: _Fake(inner, a, k, pool), said)
    g(torch.ones(3))
    g(torch.ones(4))
    g(torch.ones(3), scale=2.0)                                              # a different value: a different shape
    assert len(_Fake.made) == 3
    calls = g.inner.calls
    assert torch.equal(g(torch.ones(3), scale=_Same()), torch.full((3,), 2.0))
    assert g.inner.calls == calls + 1 and len(_Fake.made) == 3               # eager mode, nothing captured


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_keeps_its_most_graphs_and_each_new_shape_past_them_runs_in_eager_mode_said_once(whole):
    """A call given more shapes than the graphs it keeps (MOST_GRAPHS): each new one past them runs in eager mode,
    neither captured nor checked, said once for them all; the graphs it kept go on answering their shapes.
    [fails before: every new shape was captured and kept, without end]"""
    said: list = []
    _Fake.made = []
    g = cuda_graphs.Graphed(_Double(), "head", say=said.append, capture=_fake, bound=whole)
    most = cuda_graphs.MOST_GRAPHS
    for n in range(1, most + 1):
        g(torch.ones(n))
    assert len(g.graphs) == most
    assert all(line.startswith("cuda graphs: captured head for a new shape in ") for line in said)
    made, calls = len(_Fake.made), g.inner.calls
    for n in (most + 1, most + 1, most + 2):                  # a shape past them, again, and another
        x = torch.ones(n)
        assert torch.equal(g(x), x * 2)
    assert len(g.graphs) == most and len(_Fake.made) == made  # nothing captured
    assert not g.eager                                         # nor kept in eager, which they would grow without end
    assert g.inner.calls == calls + 3                          # each call run once, in eager mode: nothing checked
    assert said[most:] == [f"cuda graphs: head runs in eager mode for its new shapes: it keeps {most} graphs "
                           "already, the most one call keeps"]
    kept = _Fake.made[-1]                                      # the graph kept for the last shape it captured
    replays = kept.replays
    assert torch.equal(g(torch.ones(most)), torch.full((most,), 2.0)) and kept.replays == replays + 1
    assert g.report()["shapes"] == most and g.report()["eager"] == [["full", str(most)]]


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("kind", ["failed", "differs", "unreturnable"])
def test_a_shape_whose_capture_fails_or_differs_counts_toward_its_calls_most_graphs(kind, whole):
    """A call whose captures fail, or whose graphs answer otherwise than eager mode, tries MOST_GRAPHS shapes at the
    most, as a call that keeps their graphs does: each new shape past them runs in eager mode, never captured, said
    once for them all, and none of them is kept in `eager`. Its report says the shapes' own reason first, which
    optimize gives for keeping no graph.
    [fails before: only the graphs kept counted, so a call whose captures all failed tried each new shape, without
    end]"""
    said: list = []
    tried: list = []

    def capture(inner, args, kwargs, pool):
        tried.append(tuple(args[0].shape))
        if kind == "failed":
            raise RuntimeError("operation not permitted")
        graph = _Fake(inner, args, kwargs, pool, answer=torch.zeros(1))     # an output that is not eager mode's
        if kind == "unreturnable":
            graph.replay = lambda args, kwargs: None                        # one a graph cannot copy out
        return graph

    g = cuda_graphs.Graphed(_Double(), "head", say=said.append, capture=capture, bound=whole)
    most = cuda_graphs.MOST_GRAPHS
    for n in range(1, most + 1):
        g(torch.ones(n))
    assert not g.graphs and len(g.eager) == most and len(said) == most
    calls = g.inner.calls
    for n in (most + 1, most + 1, most + 2):                  # a shape past them, again, and another
        x = torch.ones(n)
        assert torch.equal(g(x), x * 2)
    assert sorted(set(tried)) == [(n,) for n in range(1, most + 1)]     # none past them tried
    assert len(g.eager) == most                                # nor kept in eager, which they would grow without end
    assert g.inner.calls == calls + 3                          # each call run once, in eager mode
    assert said[most:] == [f"cuda graphs: head runs in eager mode for its new shapes: it saw {most} shapes already, "
                           "graphed or not, the most one call takes"]
    report = g.report()
    assert report["shapes"] == 0 and report["eager"][0][0] == kind and report["eager"][-1] == ["tried", str(most)]


class _ReadsBack(_Double):
    """A module that reads its input back to the CPU each call, as one that tests its mask does."""

    def forward(self, x):
        self.calls += 1
        return x * 2 if x.isfinite().all() else x


@pytest.mark.parametrize("kind", ["cpu", "syncs"])
def test_a_shape_refused_before_its_capture_counts_toward_its_calls_most_graphs(kind, monkeypatch):
    """A call given new shapes it never captures - a tensor on the CPU among its inputs, or a read of the GPU back that
    the checks' sync check finds - judges MOST_GRAPHS of them at the most, as a call whose captures fail does: each new
    shape past them runs in eager mode, said once for them all, and none of them is kept in `eager`.
    [fails before: a refused shape was not counted, so a call given new shapes on the CPU kept each in `eager` and
    said each, without end]"""
    said: list = []
    if kind == "syncs":
        from tests.engine.test_graph_syncs import _syncs_checked

        monkeypatch.setattr(cuda_graphs, "SYNC_CHECK", True)
        monkeypatch.setattr(cuda_graphs, "_sync_checked", _syncs_checked)
        g = cuda_graphs.Graphed(_ReadsBack(), "head", say=said.append, capture=_fake)   # no refuses: any call taken
    else:
        g = cuda_graphs.Graphed(_Double(), "head", say=said.append)                    # _Graph's refuses
    most = cuda_graphs.MOST_GRAPHS
    for n in range(1, most + 1):
        x = torch.ones(n)
        assert torch.equal(g(x), x * 2)
    own = "cuda graphs: head runs in eager mode for one of its shapes: "
    assert not g.graphs and len(g.eager) == most and [line.startswith(own) for line in said] == [True] * most
    calls = g.inner.calls
    for n in (most + 1, most + 1, most + 2):                  # a shape past them, again, and another
        x = torch.ones(n)
        assert torch.equal(g(x), x * 2)
    assert len(g.eager) == most                                # nor kept in eager, which they would grow without end
    assert g.inner.calls == calls + 3                          # each call run once, in eager mode: nothing checked
    assert said[most:] == [f"cuda graphs: head runs in eager mode for its new shapes: it saw {most} shapes already, "
                           "graphed or not, the most one call takes"]
    report = g.report()
    assert [why[0] for why in report["eager"]] == [kind, "tried"] and report["eager"][-1] == ["tried", str(most)]


class _KernelReads(torch.utils._python_dispatch.TorchDispatchMode):
    """Every tensor the kernels it is on for read that is neither `known` (by its storage) nor made by one of them."""

    def __init__(self, known) -> None:
        super().__init__()
        self.known, self.made, self.others, self.kept = known, set(), set(), []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        from torch.utils._pytree import tree_leaves

        def storage(t):
            return t.untyped_storage()._cdata
        read = [t for t in tree_leaves((args, kwargs or {})) if isinstance(t, torch.Tensor)]
        self.others |= {storage(t) for t in read} - self.known - self.made
        out = func(*args, **(kwargs or {}))
        self.kept.extend(t for t in tree_leaves(out) if isinstance(t, torch.Tensor))   # kept, so no storage is reused
        self.made |= {storage(t) for t in self.kept}
        return out


@pytest.fixture
def cuda_names(monkeypatch):
    """torch.cuda's names that _Graph captures a graph with, replaced by ones that do nothing but run `capture` around
    the kernels captured: _Graph itself, whole, on the CPU."""
    class Nothing:
        def wait_stream(self, other):
            """Nothing to wait for."""

        def replay(self):
            """Nothing to replay."""

    state = SimpleNamespace(capture=contextlib.nullcontext)
    monkeypatch.setattr(torch.cuda, "Stream", Nothing)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Nothing)
    monkeypatch.setattr(torch.cuda, "current_stream", Nothing)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, pool=None: state.capture())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool")
    return state


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_a_graph_captured_inside_autocast_reads_the_weights_never_autocasts_copies_of_them(cuda_names, mode):
    """Under torch.autocast a float32 weight is cast once and its copy kept until the autocast exits, which frees it: a
    graph that read the copies would replay whatever came to hold that memory. _Graph, inside an autocast whose copies
    the eager run before it made, reads the weights and its own inputs alone, and leaves autocast's cache as it was -
    after a capture that fails too. [fails before the cache was turned off: under no_grad on every torch, under
    inference_mode before 2.11]"""
    model = torch.nn.Sequential(*(torch.nn.Linear(16, 16) for _ in range(4)))
    x = torch.randn(2, 16)
    storages = {t.untyped_storage()._cdata for t in model.parameters()}
    captured = {}

    @contextlib.contextmanager
    def capture():
        known = storages | {t.untyped_storage()._cdata for t in captured["graph"].args}
        with _KernelReads(known) as reads:
            yield
        captured["reads"] = reads

    class Graph(cuda_graphs._Graph):
        def __init__(self, *args) -> None:
            captured["graph"] = self
            super().__init__(*args)

    cuda_names.capture = capture
    with mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        model(x)                                                       # eager mode first, as _try runs it: copies made
        Graph(model, (x,), {}, None)
        assert torch.is_autocast_cache_enabled()
        assert not captured["reads"].others
        with pytest.raises(RuntimeError, match="its first run"):
            Graph(lambda *args: (_ for _ in ()).throw(RuntimeError("its first run")), (x,), {}, None)
        assert torch.is_autocast_cache_enabled()


def test_a_graph_captured_in_one_autocast_precision_never_answers_in_another():
    """The key holds the precision CUDA's autocast casts to, or that it is off: one shape in bf16, in fp16 and without
    autocast is three shapes. [fails before the key held it: bf16's graph answered for fp16]"""
    if not hasattr(torch, "get_autocast_dtype"):
        pytest.skip("this torch names no autocast by its device (before 2.4)")
    on, dtype = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    keys = []
    try:
        for enabled, cast_to in ((False, torch.bfloat16), (True, torch.bfloat16), (True, torch.float16)):
            torch.set_autocast_enabled("cuda", enabled)
            torch.set_autocast_dtype("cuda", cast_to)
            keys.append(cuda_graphs.signature((torch.zeros(2, 4),), {}))
    finally:
        torch.set_autocast_enabled("cuda", on)
        torch.set_autocast_dtype("cuda", dtype)
    assert len(set(keys)) == 3


class _Pooled(_Fake):
    """A graph that says which memory pool it was captured into: the one it was given, else a new one."""

    given: list = []

    def __init__(self, inner, args, kwargs, pool, **how) -> None:
        _Pooled.given.append(pool)
        self.pool = pool if pool is not None else f"pool {len(_Pooled.given)}"
        super().__init__(inner, args, kwargs, pool, **how)


@pytest.mark.parametrize("whole", [False, True])
def test_a_graph_is_captured_into_the_memory_of_its_modules_kept_graphs_and_never_of_one_that_is_gone(whole):
    """torch refuses a pool whose graphs are gone. A whole call's first graph is gone before its second is captured,
    and one that differed or failed is gone too: none of them hands its pool on, a kept one does - but not after a
    capture into it failed, which torch 2.11 and 2.12 go on recording into. [fails before: a whole call's second
    capture was given the first one's pool, and any next one a dropped graph's]"""
    _Pooled.given, fails = [], {"differs": set(), "raises": set()}

    def capture(inner, args, kwargs, pool):
        n = args[0].shape[0]
        return _Pooled(inner, args, kwargs, pool, answer=torch.zeros(1) if n in fails["differs"] else None,
                       fail=RuntimeError("reads a value back") if n in fails["raises"] else None)

    g = cuda_graphs.Graphed(_Double(), "head", say=lambda line: None, capture=capture, bound=whole)
    tries = 2 if whole else 1                                # a whole call's captures of a shape
    fails["differs"].add(1)
    g(torch.ones(1))                                         # dropped
    g(torch.ones(2))                                         # kept, in a pool of its own
    kept = next(iter(g.graphs.values())).pool
    assert _Pooled.given == [None] * 2 * tries and kept == f"pool {2 * tries}"
    g(torch.ones(3))
    assert _Pooled.given[2 * tries:] == [kept] * tries and len(g.graphs) == 2
    fails["raises"].add(4)
    g(torch.ones(4))                                         # fails at once, in the kept graphs' pool
    g(torch.ones(5))
    assert _Pooled.given[3 * tries:] == [kept] + [None] * tries and len(g.graphs) == 3
    for n in (2, 3, 5):                                      # what was kept still answers
        assert torch.equal(g(torch.full((n,), 2.0)), torch.full((n,), 4.0))


@pytest.mark.parametrize("ended", [False, True])
def test_a_capture_that_fails_leaves_the_process_as_it_was(cuda_names, monkeypatch, ended):
    """Where a capture fails, torch raises as the capture ends: before it returns to the stream the process was on, and
    before its allocator stops recording (torch 2.12 and earlier; `ended`: a later torch, whose allocator is not
    recording). Both are put back, the graph kept, the capture's own error raised, and another captured after it.
    [fails before: nothing was put back]"""
    done: list = []

    class Stream:
        def wait_stream(self, other):
            """Nothing to wait for."""

    default = Stream()

    def end(device, pool):
        done.append(("end", device, pool))
        if ended:
            raise RuntimeError("endAllocatePool: not currently recording to mempool_id")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: default)
    monkeypatch.setattr(torch.cuda, "set_stream", lambda stream: done.append(("stream", stream)))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", end, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_releasePool", lambda device, pool: done.append(("release", device, pool)),
                        raising=False)
    monkeypatch.setattr(cuda_graphs, "_FAILED", [], raising=False)

    @contextlib.contextmanager
    def capture():
        yield
        raise RuntimeError("operation failed due to a previous error during capture")

    cuda_names.capture = capture
    with pytest.raises(RuntimeError, match="a previous error during capture"):
        cuda_graphs._Graph(lambda x: x * 2, (torch.ones(2),), {}, None)
    put_back = [("stream", default), ("end", 3, "pool")] + ([] if ended else [("release", 3, "pool")])
    assert done == put_back and len(cuda_graphs._FAILED) == 1
    cuda_names.capture = contextlib.nullcontext
    cuda_graphs._Graph(lambda x: x * 2, (torch.ones(2),), {}, None)
    assert done == put_back                                  # one that does not fail changes nothing


class _Cuda:
    """torch.cuda's state as a capture that fails leaves it: each thread's stream, and the pools its allocator records
    into, which no other capture can begin beside (torch 2.7.1)."""

    def __init__(self) -> None:
        self.thread, self.recording, self.lock = threading.local(), set(), threading.Lock()

    def current_stream(self):
        return getattr(self.thread, "stream", "default")

    def set_stream(self, stream) -> None:
        self.thread.stream = stream

    def read_back(self) -> None:
        """A value read back from the GPU: what a capture cannot record."""
        self.thread.failed = True

    @contextlib.contextmanager
    def graph(self, graph, pool=None):
        with self.lock:
            if self.recording:
                raise RuntimeError("captures_underway.empty() INTERNAL ASSERT FAILED")
            self.recording.add(pool)
        before, self.thread.failed = self.current_stream(), False
        self.set_stream("the capture's")
        yield
        if self.thread.failed:                   # as torch raises here: before it ends the recording, or goes back
            raise RuntimeError("operation failed due to a previous error during capture")
        self.end(0, pool)
        self.set_stream(before)

    def end(self, device, pool) -> None:
        with self.lock:
            if pool not in self.recording:
                raise RuntimeError("endAllocatePool: not currently recording to mempool_id")
            self.recording.remove(pool)


class _Recorded(_Fake):
    """A graph recorded as _Graph records one, replayed by running its call again."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        self.pool = pool if pool is not None else object()
        recording = getattr(cuda_graphs, "_recording", None) or torch.cuda.graph
        with recording(self, self.pool):
            inner(*args, **kwargs)
        super().__init__(inner, args, kwargs, pool)


@pytest.mark.parametrize("threads", [1, 4])
def test_after_a_capture_that_fails_every_call_is_eager_modes_and_other_modules_are_captured(monkeypatch, threads):
    """A module whose every capture fails, beside one whose do not, called from one thread or several at once: each
    call answers as eager mode does, on the stream its thread was on, and the other module's shapes are captured.
    [fails before: the first capture that failed left its thread on the capture's stream and the allocator recording,
    so nothing was captured after it]"""
    cuda = _Cuda()
    for name in ("current_stream", "set_stream", "graph"):
        monkeypatch.setattr(torch.cuda, name, getattr(cuda, name))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", cuda.end, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_releasePool", lambda device, pool: None, raising=False)
    monkeypatch.setattr(cuda_graphs, "_FAILED", [], raising=False)

    class Reads(torch.nn.Module):
        def forward(self, x):
            cuda.read_back()
            return x * 2

    class Plain(torch.nn.Module):
        def forward(self, x):
            return x + 1

    holder = SimpleNamespace(reads=Reads(), plain=Plain())
    got = cuda_graphs.install(holder, ["reads", "plain"], say=lambda line: None, capture=_Recorded)
    right: list = []

    def acts(k: int) -> None:
        for n in range(8):
            x = torch.full((1 + (n + k) % 3,), float(10 * k + n))
            right.append(torch.equal(holder.reads(x), x * 2) and torch.equal(holder.plain(x), x + 1)
                         and cuda.current_stream() == "default")

    workers = [threading.Thread(target=acts, args=(k,)) for k in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert right == [True] * 8 * threads and not cuda.recording
    assert not got["reads"].graphs and len(got["reads"].eager) == 3
    holder.plain(torch.ones(9))                              # a shape of its own, after every failure
    assert cuda_graphs.signature((torch.ones(9),), {}) in got["plain"].graphs
    if threads == 1:                                         # several at once may find another's capture under way
        assert len(got["plain"].graphs) == 4


def test_outputs_are_the_same_only_byte_for_byte():
    nan = torch.tensor([float("nan"), 1.0])
    assert cuda_graphs.same(nan, nan.clone())
    assert not cuda_graphs.same(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not cuda_graphs.same(torch.ones(2), torch.ones(2, dtype=torch.float64))
    assert cuda_graphs.same({"a": (torch.ones(1), 3)}, {"a": (torch.ones(1), 3)})


class _Head(torch.nn.Module):
    """A denoising head: its step called `steps` times per run with one shape, its encoder once."""

    def __init__(self, steps: int = 4) -> None:
        super().__init__()
        self.encoder, self.step, self.steps = torch.nn.Linear(8, 8), torch.nn.Sequential(torch.nn.Linear(8, 8)), steps

    def forward(self, x):
        x = self.encoder(x)
        for _ in range(self.steps):
            x = x + self.step(x)
        return x


class _Changing(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inner = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.inner(x) + self.inner(torch.cat([x, x]))[:1]


def test_the_census_finds_the_outermost_module_called_again_with_one_shape():
    head, changing = _Head(), _Changing()
    census = cuda_graphs.Census({"head": head, "changing": changing})
    for _ in range(3):
        head(torch.ones(1, 8))
        changing(torch.ones(1, 4))
        census.end_act()
    census.close()
    found = [c["path"] for c in census.candidates(min_ms=0.0)]
    assert found == ["head.step"]                     # not head.step.0 inside it, nor the encoder, nor changing.inner
    assert census.candidates(min_ms=0.0)[0]["calls"] == 4
    assert not head._forward_pre_hooks and not head.step._forward_hooks       # its hooks removed


class _Policy:
    """A policy that holds its model inside its own object, as GR00T's template holds Isaac-GR00T's policy."""

    def __init__(self) -> None:
        self._policy = type("Inner", (), {})()
        self._policy.model = _Head()
        self.name = "toy"

    def act(self, x):
        return self._policy.model(x)


def _fake(inner, args, kwargs, pool):
    return _Fake(inner, args, kwargs, pool)


def test_a_module_is_graphed_where_the_policy_holds_it_the_same_object_of_its_own_class():
    """[fails before: the module was replaced by a wrapper of another class: `type(model.step)` was GraphedModule,
    its state_dict's keys under `inner.`]"""
    policy, said, fired = _Policy(), [], []
    assert list(cuda_graphs.modules_of(policy)) == ["_policy.model"]
    model = policy._policy.model
    step, encoder = model.step, model.encoder
    keys, params = list(model.state_dict()), list(model.parameters())
    step.register_forward_hook(lambda module, args, out: fired.append(module))
    want = policy.act(torch.ones(1, 8))
    _Fake.made = []
    got = cuda_graphs.install(policy, ["_policy.model.step", "_policy.model.encoder", "_policy.model.nothing"],
                              say=said.append, capture=_fake)
    assert list(got) == ["_policy.model.step", "_policy.model.encoder"]
    assert said == ["cuda graphs: _policy.model.nothing is not in this model: not captured"]
    assert model.step is step and type(model.step) is torch.nn.Sequential and model.encoder is encoder
    assert list(model.state_dict()) == keys and [id(p) for p in model.parameters()] == [id(p) for p in params]
    fired.clear()
    assert torch.equal(policy.act(torch.ones(1, 8)), want) and len(_Fake.made) == 2   # one shape each through the call
    assert fired == [step] * 4                          # its hook around each of its 4 calls, the replayed ones too
    assert cuda_graphs.install(policy, ["_policy.model.step"], capture=_fake)["_policy.model.step"] \
        is got["_policy.model.step"]                    # named again: graphed once


class _Prepared(torch.nn.Module):
    """A module whose policy also calls one of its own methods on it, besides its forward."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.lin(x)

    def forward_prepared(self, x):
        return self.lin(x) * 2


def test_a_method_the_policy_calls_on_the_module_is_its_own():
    holder = SimpleNamespace(dit=_Prepared())
    _Fake.made = []
    cuda_graphs.install(holder, ["dit"], capture=_fake)
    x = torch.ones(1, 8)
    assert torch.equal(holder.dit.forward_prepared(x), holder.dit.lin(x) * 2) and not _Fake.made
    assert torch.equal(holder.dit(x), holder.dit.lin(x)) and len(_Fake.made) == 1        # its calls alone graphed


class _Halves(torch.nn.Module):
    """A module whose forward calls its own forward again, on each half of its input."""

    def forward(self, x):
        if x.shape[0] > 1:
            return torch.cat([self.forward(x[:1]), self.forward(x[1:])])
        return x * 3


def test_a_forward_that_calls_itself_runs_those_calls_within_its_own():
    holder = SimpleNamespace(net=_Halves())
    _Fake.made = []
    got = cuda_graphs.install(holder, ["net"], capture=_fake)
    done: list = []
    called = threading.Thread(target=lambda: done.append(holder.net(torch.ones(2, 4))), daemon=True)
    called.start()
    called.join(10)
    assert done and torch.equal(done[0], torch.full((2, 4), 3.0))        # never waiting on itself
    assert len(_Fake.made) == 1 and got["net"].report()["shapes"] == 1     # the call it received, its halves within


class _Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        return x + self.lin(x)


class _Checking:
    """A policy that checks what it holds before it runs, as a flow policy's reference path does (FLUX's
    `assert isinstance(self.dit, JointSingleSeq), "call prepare_inference before prediction"`, and its type itself),
    then draws its noise from the random state passed to its call and calls its net 4 times on it."""

    def __init__(self) -> None:
        self.net = _Net()

    def act(self):
        assert isinstance(self.net, _Net) and type(self.net) is _Net, "call prepare_inference before prediction"
        y = torch.randn(1, 8)
        for _ in range(4):
            y = self.net(y)
        return y


class _Denoiser(torch.nn.Module):
    """A small flow model's denoiser: 12 blocks of a norm, a 256-wide linear layer and a GELU, which is many small
    kernels per step that a graph replays without launching each."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.LayerNorm(256), torch.nn.Linear(256, 256), torch.nn.GELU()) for _ in range(12))

    def forward(self, x):
        for block in self.blocks:
            x = x + 0.1 * block(x)
        return x


class _Flow:
    """A policy on the GPU that checks what it holds before it runs, as FLUX's reference path does, then denoises the
    noise its call draws in 10 steps."""

    def __init__(self) -> None:
        self.dit = _Denoiser().cuda().eval()

    def act(self):
        assert isinstance(self.dit, _Denoiser), "call prepare_inference before prediction"
        with torch.no_grad():
            x = torch.randn(1, 256, device="cuda")
            for _ in range(10):
                x = self.dit(x)
            return x.cpu()


class _Strict(_Checking):
    """A policy whose own code rejects a net whose forward is not its class's, as code that inspects or swaps its
    modules' forward may."""

    def act(self):
        if "forward" in vars(self.net):
            raise RuntimeError("this net's forward is not its own")
        return super().act()


def test_a_model_that_is_itself_a_module_is_counted_by_its_own_paths():
    """modules_of(a module) is {"": it}; its census names each module by its path from it, which install takes."""
    model = torch.nn.Sequential(_Double(), _Double())
    assert list(cuda_graphs.modules_of(model)) == [""]
    census = cuda_graphs.Census(cuda_graphs.modules_of(model))
    for _ in range(2):
        model(torch.ones(2))
        model[0](torch.ones(2))                                       # module "0" twice per run, "1" once
        census.end_act()
    census.close()
    assert [row["path"] for row in census.candidates(min_ms=0.0)] == ["0"]
    assert list(cuda_graphs.install(model, ["0"], say=lambda line: None, capture=_Fake)) == ["0"]


def test_with_no_gpu_a_model_is_left_unchanged_and_that_is_reported():
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    model, said = torch.nn.Sequential(_Double()), []
    assert cuda_graphs.install(model, ["0"], say=said.append) == {}
    assert "forward" not in vars(model[0]) and said == ["cuda graphs: no CUDA GPU available: nothing captured"]


def test_with_no_gpu_a_mistyped_path_is_still_reported():
    import torch

    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU: the path is reported as it is graphed")
    said = []
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert cuda_graphs.install(model, ["0", "action_head.denoiser"], say=said.append) == {}
    assert said == ["cuda graphs: action_head.denoiser is not in this model: not captured",
                    "cuda graphs: no CUDA GPU available: nothing captured"]
    assert "forward" not in vars(model[0])


def test_uninstall_puts_back_a_modules_forward_and_a_method_graphed_by_its_path():
    holder = SimpleNamespace(dit=_Prepared())
    got = cuda_graphs.install(holder, ["dit", "dit.forward_prepared"], capture=_fake)
    assert list(got) == ["dit", "dit.forward_prepared"]
    assert isinstance(vars(holder.dit)["forward_prepared"], cuda_graphs.Graphed)
    x = torch.ones(1, 8)
    assert torch.equal(holder.dit.forward_prepared(x), holder.dit.lin(x) * 2)
    assert cuda_graphs.uninstall(holder, ["dit", "dit.forward_prepared", "dit.nothing"]) == \
        ["dit", "dit.forward_prepared"]
    assert "forward" not in vars(holder.dit) and "forward_prepared" not in vars(holder.dit)
    assert torch.equal(holder.dit(x), holder.dit.lin(x))


def test_a_path_that_names_neither_a_module_nor_a_method_of_one_is_reported():
    said: list = []
    holder = SimpleNamespace(dit=_Prepared(), name="toy")
    assert cuda_graphs.install(holder, ["name"], say=said.append, capture=_fake) == {}
    assert said == ["cuda graphs: name is not a torch module or a method of one: not captured"]


class _Sampler(torch.nn.Module):
    """A flow model whose run is a method: its noise drawn in it, its denoiser called 3 times."""

    def __init__(self) -> None:
        super().__init__()
        self.dit = _Net()

    def sample(self, c):
        x = torch.randn(1, 8)
        for _ in range(3):
            x = self.dit(x + c)
        return x


class _Cached(_Fake):
    """A graph that returns what it computed when it was made, drawing nothing when replayed."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        super().__init__(inner, args, kwargs, pool)
        self.out = inner(*args, **kwargs)

    def replay(self, args, kwargs):
        self.replays += 1
        return self.out.clone()


def test_a_whole_call_is_kept_when_its_replay_draws_what_eager_mode_drew_and_never_otherwise():
    model, said = _Sampler(), []
    graphed = cuda_graphs.install(model, ["sample"], say=said.append, capture=_fake, whole=True)["sample"]
    assert graphed.bound
    c = torch.ones(1, 8)
    torch.manual_seed(5)
    eager = _Sampler.sample(model, c)                        # the class's own method: eager mode
    torch.manual_seed(5)
    assert torch.equal(model.sample(c), eager) and graphed.report()["shapes"] == 1
    torch.manual_seed(5)
    assert torch.equal(model.sample(c), eager)               # replayed, from the same random state: the same noise
    stale = _Sampler()
    stale.dit = model.dit
    graphed = cuda_graphs.install(stale, ["sample"], say=said.append, capture=_Cached, whole=True)["sample"]
    torch.manual_seed(5)
    stale.sample(c)
    assert graphed.report()["shapes"] == 0 and graphed.report()["eager"] == [["differs", ""]]


def test_a_module_called_inside_another_graphs_capture_runs_in_eager_mode():
    model = _Sampler()
    _Fake.made = []
    inner = cuda_graphs.install(model, ["dit"], capture=_fake)["dit"]
    outer = cuda_graphs.install(model, ["sample"], capture=_fake, whole=True)["sample"]
    model.sample(torch.ones(1, 8))
    assert outer.report()["shapes"] == 1 and inner.report()["shapes"] == 0     # inside the whole call's capture
    assert len(_Fake.made) == 2                                  # the whole call's two captures, and nothing else
    cuda_graphs.uninstall(model, ["sample"])
    model.sample(torch.ones(1, 8))
    assert inner.report()["shapes"] == 1                       # alone again, the module captured on its own


class _PolicysCapture:
    """A capture of the policy's own (torch.cuda.graph, the first time it sees a shape), on a machine with no GPU: what
    torch.cuda says of it - a GPU (is_available), and a capture under way on the current stream
    (is_current_stream_capturing) while `under()` runs. The graphed module itself runs as it is."""

    def __init__(self, monkeypatch) -> None:
        self.on = False
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: self.on)

    @contextlib.contextmanager
    def under(self):
        self.on = True
        try:
            yield
        finally:
            self.on = False


@pytest.mark.parametrize("whole", [False, True])
def test_a_shape_first_called_inside_the_policys_own_capture_runs_its_forward_and_is_captured_after(monkeypatch,
                                                                                                     whole):
    """A shape a graphed module is first called with while the policy captures a graph of its own: its original forward
    runs once, its kernels that capture's own, answering as the module with nothing graphed does; nothing is captured
    or judged there, and the shape is captured as ever once that capture is over.
    [fails before: a graph of its own was captured inside the policy's capture]"""
    policy, said = _PolicysCapture(monkeypatch), []
    _Fake.made = []
    g = cuda_graphs.Graphed(_Double(), "head", say=said.append, capture=_fake, bound=whole)
    x = torch.ones(3)
    with policy.under():
        got = g(x)
    assert said == [] and not _Fake.made and not g.graphs and not g.eager      # nothing captured, nothing judged
    assert torch.equal(got, _Double()(x)) and g.inner.calls == 1
    g(x)                                                                       # that capture over: captured as ever
    assert len(g.graphs) == 1 and said == ["cuda graphs: captured head for a new shape in 0.0 s"]


@pytest.mark.parametrize("whole", [False, True])
def test_a_kept_graph_is_never_replayed_inside_the_policys_own_capture(monkeypatch, whole):
    """A shape whose graph is kept, called while the policy captures a graph of its own: its original forward runs, and
    its graph is not replayed there; outside that capture it is replayed as ever.
    [fails before: its graph was replayed inside the policy's capture]"""
    policy = _PolicysCapture(monkeypatch)
    _Fake.made = []
    g = cuda_graphs.Graphed(_Double(), "head", say=lambda line: None, capture=_fake, bound=whole)
    x = torch.ones(3)
    g(x)
    kept = _Fake.made[-1]                                                      # the graph kept for this shape
    replays, calls = kept.replays, g.inner.calls
    with policy.under():
        got = g(x)
    assert kept.replays == replays                                             # not replayed inside that capture
    assert torch.equal(got, _Double()(x)) and g.inner.calls == calls + 1       # its forward, once
    assert torch.equal(g(x), x * 2) and kept.replays == replays + 1            # outside it: replayed


class _Features(dict):
    """A model's feature dict: a dict of another class, its fields read as attributes too."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _Reads(torch.nn.Module):
    def forward(self, features):
        assert isinstance(features, _Features), "features must be the model's own class"
        return {"out": features.x * 2}


def test_a_mapping_of_another_class_is_keyed_on_and_given_back_as_its_own_class():
    holder = SimpleNamespace(net=_Reads())
    _Fake.made = []
    got = cuda_graphs.install(holder, ["net"], capture=_fake)["net"]
    out = holder.net(_Features(x=torch.ones(2)))
    assert torch.equal(out["out"], torch.full((2,), 2.0)) and got.report()["shapes"] == 1 and got.unkeyed == 0
    assert isinstance(cuda_graphs._static(_Features(x=torch.ones(2))), _Features)


def test_calls_finds_the_outermost_method_first_then_the_calls_within_it():
    model = _Sampler()
    calls = cuda_graphs.Calls(cuda_graphs.modules_of({"model": model}))
    for _ in range(2):
        with calls.run():
            model.sample(torch.ones(1, 8))
    found = [row["path"] for row in calls.outermost()]
    assert found == ["model.sample", "model.dit"]
    assert calls.outermost()[1]["calls"] == 3


def test_the_census_takes_every_candidate_when_asked_for_all():
    heads = torch.nn.ModuleDict({f"h{i}": _Head() for i in range(6)})
    census = cuda_graphs.Census({"heads": heads})
    for _ in range(2):
        for head in heads.values():
            head(torch.ones(1, 8))
        census.end_act()
    census.close()
    assert len(census.candidates(min_ms=0.0)) == 4 and len(census.candidates(min_ms=0.0, most=None)) == 6


# ── what runs on the CPU ─────────────────────────────────────────────────────────────────────────────────────────────
class _Resize(torch.nn.Module):
    """A camera frame prepared on the CPU before the model runs, as torchvision's transforms are: 2 ms a frame."""

    def forward(self, frame):
        time.sleep(0.002)
        return frame.float().mean()


class _Prepares:
    """A policy that prepares its two cameras' frames with one module of its own: the same shapes, twice a run."""

    def __init__(self) -> None:
        self.prepare = _Resize()

    def __call__(self, obs):
        return {"actions": torch.stack([self.prepare(obs["left"]), self.prepare(obs["right"])])}


@contextlib.contextmanager
def _empty():
    """torch's own end of a capture nothing was recorded in: it warns, and raises nothing."""
    yield
    warnings.warn("The CUDA Graph is empty. This usually means that the graph was attempted to be captured on wrong "
                  "device or stream.", stacklevel=2)


def test_a_module_that_runs_on_the_cpu_goes_on_answering_each_frame_by_its_own(cuda_names):
    """Its sample's frames are zeros, as most samples' are: every run checked answers alike, whatever a graph replays.
    [fails before: cuda_graphs on, "the same outputs, bit for bit, on 8 runs", and frames of ones and fives answered
    [0.0, 0.0] as the zeros were]"""
    from sequence_ai.engine import optimize

    def frames(left, right):
        return {"left": torch.full((4, 4), left), "right": torch.full((4, 4), right)}

    cuda_names.capture, said = _empty, []
    recorder = lambda inner, args, kwargs, pool: cuda_graphs._Graph(inner, args, kwargs, pool)   # noqa: E731
    for capture in (cuda_graphs._Graph, recorder):       # refused for its tensor on the CPU; and, were it taken, empty
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            fast = optimize(_Prepares(), [frames(0.0, 0.0)], capture=capture, say=said.append)
        assert fast(frames(1.0, 5.0))["actions"].tolist() == [1.0, 5.0]
        assert fast.report["on"] == [] and not [w for w in shown if "CUDA Graph" in str(w.message)]
    whys = [line for line in said if line.startswith("optimize: cuda_graphs off")]
    assert whys == ["optimize: cuda_graphs off - self.prepare: it is given a tensor on the CPU, and a graph replays "
                    "the GPU's work alone",
                    "optimize: cuda_graphs off - self.prepare: it runs nothing on the GPU for a graph to replay"]


@pytest.mark.parametrize("whole", [False, True])
def test_a_capture_that_records_nothing_is_not_kept_and_the_next_is_captured_into_the_same_memory(cuda_names, whole):
    """Reported once, in eager mode from then on, torch's warning of a wrong device or stream never shown; the process
    is left as any capture leaves it, so no pool is given up and another shape is captured after it."""
    said, cuda_names.capture = [], _empty
    g = cuda_graphs.Graphed(_Double(), "norm", say=said.append, bound=whole,
                            capture=lambda inner, args, kwargs, pool: cuda_graphs._Graph(inner, args, kwargs, pool))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for x in (torch.ones(3), torch.zeros(3), torch.ones(3)):
            assert torch.equal(g(x), x * 2)
    assert said == ["cuda graphs: norm runs in eager mode for one of its shapes: it runs nothing on the GPU for a "
                    "graph to replay"]
    assert not g.graphs and not g._spoiled and g.report()["eager"] == [["idle", ""]]
    cuda_names.capture = contextlib.nullcontext
    g(torch.ones(4))
    assert len(g.graphs) == 1


def test_another_warning_as_a_capture_ends_is_given_as_it_was(cuda_names):
    @contextlib.contextmanager
    def ends():
        yield
        warnings.warn("graph_ will not be freed until debug_dump is called", RuntimeWarning, stacklevel=2)

    cuda_names.capture = ends
    with pytest.warns(RuntimeWarning, match="debug_dump"):
        cuda_graphs._Graph(lambda x: x * 2, (torch.ones(2),), {}, None)


def test_a_call_given_a_tensor_on_the_cpu_is_never_captured():
    """Its values are read on the CPU, into a kernel's constants or through the CPU's own work, which no replay reads
    again; a tensor with no elements, a plain value (its graph's key holds it) and the GPU's tensors are no reason."""
    refuses, meta = cuda_graphs._Graph.refuses, torch.ones(2, device="meta")        # "meta" in a GPU's place
    assert refuses((meta, 0.5, None, "left"), {"mask": [meta], "none": torch.empty(0)}) is None
    for args, kwargs in [((meta, torch.tensor(0.5)), {}), ((), {"batch": {"state": (meta, torch.ones(3))}})]:
        assert refuses(args, kwargs) == "cpu"
    said: list = []
    g = cuda_graphs.Graphed(_Double(), "step", say=said.append)                 # torch's own capture: never begun
    for value in (1.0, 5.0):
        assert torch.equal(g(torch.full((3,), value)), torch.full((3,), 2 * value))
    assert said == ["cuda graphs: step runs in eager mode for one of its shapes: it is given a tensor on the CPU, and "
                    "a graph replays the GPU's work alone"]


class _Parts(torch.nn.Module):
    """A run of a model with every kind of call beside the one worth a graph (`step`): a module that runs on the CPU,
    one called with no elements (an expert given no tokens), one that hands its input on (a dropout, in eval mode)."""

    def __init__(self) -> None:
        super().__init__()
        self.scale, self.step = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4, device="meta")
        self.expert, self.drop = torch.nn.Linear(4, 4, device="meta"), torch.nn.Dropout().eval()

    def normalize(self, state):
        """A method that works on the CPU: what a whole call's graph was once tried on."""
        return self.scale(state) + self.scale(state)

    def denoise(self, x):
        for _ in range(3):
            x = self.drop(self.step(x))
            self.expert(x[:0])
        return x


def test_what_computes_nothing_on_the_gpu_is_no_candidate():
    """On a machine with a GPU ("meta" in its place): of a run's modules and methods, those that return something
    computed there alone. [fails before: the module on the CPU, the expert with no tokens and the dropout were
    candidates, and the method on the CPU a whole call to try]"""
    model = _Parts()

    def run():
        model.normalize(torch.ones(1, 4))
        model.denoise(torch.ones(1, 4, device="meta"))

    for gpu, modules, methods in (("meta", ["step"], ["denoise"]),
                                  ("", ["drop", "expert", "scale", "step"], ["denoise", "normalize"])):
        census, calls = cuda_graphs.Census({"": model}, gpu=gpu), cuda_graphs.Calls({"": model}, gpu=gpu)
        for _ in range(2):
            with census.act():
                run()
        census.close()
        for _ in range(2):
            with calls.run():
                run()
        assert sorted(row["path"] for row in census.candidates(min_ms=0.0)) == modules and not census.idle
        assert sorted(row["path"] for row in calls.outermost()) == methods


def test_a_model_left_on_the_cpu_of_a_machine_with_a_gpu_is_told_so(monkeypatch):
    """Neither graph switch is tried, and why is said: what its user who meant it to run on the GPU reads."""
    from sequence_ai.engine import optimize

    monkeypatch.setattr(cuda_graphs, "_gpu_counted", lambda gpu: "cuda")
    said: list = []
    fast = optimize(_Prepares(), [{"left": torch.zeros(4, 4), "right": torch.zeros(4, 4)}], capture=_Fake,
                    say=said.append)
    why = ("the policy's modules compute nothing on the GPU: they run on the CPU, and a graph replays the GPU's work "
           "alone")
    assert said == [f"optimize: cuda_graphs off - {why}", f"optimize: whole_graph off - {why}"]
    assert fast.report["on"] == []


# ── an input expand() made (sequence-ai issue 5 on GitHub) ────────────────────────────────────────────────────────────
# Its strides are 0 along each expanded axis, its elements there one memory location: a graph's buffer for it keeps
# those strides over one slice of storage, which alone each replay copies. Before, the buffer took those strides over
# storage of its full size, and the copy into it failed - the issue's report printed "(0, 1) 0 failed", in either way
# of capturing.

def _replays_on_cpu(inner, args, kwargs, pool):
    """_Graph itself on the CPU (cuda_names), its replay doing what a CUDA graph's does: its call's kernels run again
    on its own buffers, the output written where the capture's was. Its replays are counted."""
    graph = cuda_graphs._Graph(inner, args, kwargs, pool)
    graph.replays = 0

    def replay() -> None:
        graph.replays += 1
        graph.out.copy_(inner(*graph.args, **graph.kwargs))
    graph.graph.replay = replay
    return graph


class _AddOne(torch.nn.Module):
    """The issue's module."""

    def forward(self, mask):
        return mask + 1


class _ReadsStrides(torch.nn.Module):
    """The issue's module that reads its input's strides: times 1 where its first axis is expanded, else times 2."""

    def forward(self, x):
        return x * (1 if x.stride(0) == 0 else 2)


@pytest.mark.parametrize("whole", [False, True])
def test_an_expanded_input_is_captured_with_its_strides_and_replayed_as_eager_mode_answers(cuda_names, whole):
    """The issue's input, (1, 4) expanded to (3, 4): captured - its buffer the input's strides, (0, 1), over one slice
    of storage, 4 values - and each later call replayed, answering as eager mode does, byte for byte, in either way of
    capturing. [fails before: its capture failed - "more than one element of the written-to tensor refers to a single
    memory location" - and its shape ran in eager mode for good]"""
    said: list = []
    graphed = cuda_graphs.Graphed(_AddOne(), "step", say=said.append, capture=_replays_on_cpu, bound=whole)
    with torch.inference_mode():
        for value in (0.0, 5.0, -3.5):
            mask = torch.full((1, 4), value).expand(3, 4)
            assert cuda_graphs.same(graphed(mask), mask + 1)
    report = graphed.report()
    assert report["shapes"] == 1 and report["eager"] == [], (report, said)
    (graph,) = graphed.graphs.values()
    (buffer,) = graph.args
    assert buffer.shape == (3, 4) and buffer.stride() == (0, 1) and buffer.untyped_storage().nbytes() == 4 * 4
    assert graph.replays == 3                                # its check against eager mode, then the two calls after


@pytest.mark.parametrize("whole", [False, True])
def test_a_module_that_reads_its_inputs_strides_answers_on_replay_as_in_eager_mode(cuda_names, whole):
    """The issue's module that reads its input's strides, captured on expanded zeros and replayed on expanded ones:
    ones, as eager mode answers, in either way of capturing - it was captured on the strides eager mode reads. A dense
    copy of the input (clone) captures it reading other strides: zeros alike, so kept, then twos. [fails before: its
    capture failed; fails with a dense copy: 2 instead of 1]"""
    graphed = cuda_graphs.Graphed(_ReadsStrides(), "step", say=lambda line: None, capture=_replays_on_cpu, bound=whole)
    zeros, ones = (torch.full((1, 4), value).expand(3, 4) for value in (0.0, 1.0))
    with torch.inference_mode():
        assert torch.equal(graphed(zeros), zeros)            # in eager mode, then captured on it
        replayed = graphed(ones)
    assert graphed.report()["shapes"] == 1 and torch.equal(replayed, torch.ones(3, 4)), replayed


def test_a_dense_input_of_an_expanded_ones_size_is_a_shape_of_its_own_as_before(cuda_names):
    """A dense input the size of the expanded one: a shape of its own, as before (its key holds its strides), its buffer
    its own strides over storage of its own size, and each answered as eager mode answers. [fails before: the expanded
    one's capture failed, so one shape]"""
    graphed = cuda_graphs.Graphed(_AddOne(), "step", say=lambda line: None, capture=_replays_on_cpu)
    with torch.inference_mode():
        for value in (0.0, 5.0):
            dense, expanded = torch.full((3, 4), value), torch.full((1, 4), value).expand(3, 4)
            assert cuda_graphs.same(graphed(dense), dense + 1)
            assert cuda_graphs.same(graphed(expanded), expanded + 1)
    assert graphed.report()["shapes"] == 2 and graphed.report()["eager"] == []
    buffers = sorted((graph.args[0] for graph in graphed.graphs.values()), key=lambda b: b.stride())
    assert [(b.stride(), b.untyped_storage().nbytes()) for b in buffers] == [((0, 1), 16), ((4, 1), 48)]


@pytest.mark.parametrize("make, axes", [
    (lambda add: (torch.arange(4.0) + add).expand(2, 3, 4), (0, 1)),                 # along two leading axes
    (lambda add: (torch.arange(8.0).reshape(2, 1, 4) + add).expand(2, 3, 4), (1,)),  # along a middle one
    (lambda add: torch.arange(12.0).reshape(3, 4) + add, ()),                        # dense
    (lambda add: (torch.arange(12.0).reshape(3, 4) + add).t(), ()),                  # transposed
    (lambda add: (torch.arange(4.0) + add).expand(1, 4), ()),                        # stride 0 on an axis of one
], ids=["leading", "middle", "dense", "transposed", "size-one"])
def test_a_buffer_keeps_its_inputs_strides_and_copies_what_it_holds(make, axes):
    """A graph's buffer (_static) has its input's shape and strides: along each expanded axis (`axes`) one slice of
    storage, and otherwise storage of its own size, as before; a replay's input of the same key, the same strides, is
    copied into it (_copy_into) whole. [fails before: the leading and the middle one - the copy into the buffer refused;
    the dense, the transposed and the size-one pass before as after]"""
    value = make(0.0)
    buffer = cuda_graphs._static(value)
    assert buffer.shape == value.shape and buffer.stride() == value.stride() and torch.equal(buffer, value)
    one = 1
    for d, n in enumerate(value.shape):
        one *= 1 if d in axes else n
    assert buffer.untyped_storage().nbytes() == one * value.element_size()
    later = make(7.0)
    assert later.stride() == value.stride()
    cuda_graphs._copy_into(buffer, later)
    assert torch.equal(buffer, later)
