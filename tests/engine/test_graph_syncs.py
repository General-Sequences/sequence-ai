"""
A module whose call reads a value on the GPU back to the CPU - `if mask.all():` - is never captured as a CUDA graph by
the checks, and says the file, the line and the code it reads it at; a capture that fails is said in the check's report,
so a check whose process it left dirty starts its worker anew and no other.

torch's sync check (torch.cuda.set_sync_debug_mode("error")) raises at such a read on a GPU; a machine with none has no
such check, so these tests stand one in (Syncs: a torch function mode raising as torch does, at a tensor's bool and
item) and a graph's capture (_Replay).

    python -m pytest -q tests/engine/test_graph_syncs.py
"""
from __future__ import annotations

import contextlib
import linecache

import pytest

torch = pytest.importorskip("torch")

from torch.overrides import TorchFunctionMode  # noqa: E402

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402
from tests.engine.test_optimize import _Replay, _slow  # noqa: E402

CHECKLIST = "https://generalsequences.com/docs/policy/#cuda-graph-checklist"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    return _clock.install(monkeypatch)


class Syncs(TorchFunctionMode):
    """torch's sync check as a GPU's torch raises it: at a tensor's bool or item, "called a synchronizing CUDA
    operation"."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.__bool__, torch.Tensor.item):
            raise RuntimeError("called a synchronizing CUDA operation")
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def _syncs_checked():
    with Syncs():
        yield


class _Reads(torch.nn.Module):
    """A denoiser that reads its input back to the CPU each call, as a transformer that tests its mask does."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        _slow()
        mask = None if x.isfinite().all() else x                      # READS: the line the check names
        return x + 0.1 * torch.tanh(self.lin(x)) + (0 if mask is None else 0)


class _Policy:
    """A policy handed an observation alone, its model a denoiser it calls 4 times an act."""

    def __init__(self, dit) -> None:
        torch.manual_seed(0)
        self.dit = dit.eval()

    def __call__(self, obs: dict) -> dict:
        x = torch.as_tensor(obs["x"])[None]
        with torch.no_grad():
            for _ in range(4):
                x = self.dit(x)
        return {"actions": x}


def _examples() -> list:
    return [{"x": [0.1 * (i + 1)] * 8} for i in range(3)]


def _line_of(mark: str) -> int:
    """The line of this file that holds `mark`."""
    lines = open(__file__, encoding="utf-8").read().splitlines()
    return next(i + 1 for i, line in enumerate(lines) if mark in line and "_line_of" not in line)


def test_a_module_that_reads_the_gpu_back_is_never_captured_and_its_file_line_and_code_are_said(monkeypatch):
    """Each new shape is run once under torch's sync check before any capture: a read of the GPU back to the CPU stops
    it there, the shape is never captured - the process keeps a clean CUDA context, where a capture of it would fail
    half-way and leave its context failing every call after ("operation failed due to a previous error during
    capture") - and cuda_graphs is off saying the module, the file, the line and the code it reads at, and where the
    checklist is."""
    captured = []

    class Counted(_Replay):
        def __init__(self, inner, args, kwargs, pool) -> None:
            captured.append(1)
            super().__init__(inner, args, kwargs, pool)

    monkeypatch.setattr(cuda_graphs, "_sync_checked", _syncs_checked)
    said: list = []
    fast = optimize(_Policy(_Reads()), _examples(), capture=Counted, whole_graph=False, say=said.append)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    line = _line_of("# READS: the line the check names")
    source = linecache.getline(__file__, line).strip()
    assert source.startswith("mask = None if x.isfinite().all() else x")
    assert fast.on == [] and why.startswith("self.dit: it reads a value on the GPU back to the CPU at "), why
    assert f"test_graph_syncs.py:{line} (" in why, why
    assert why.endswith(f", which a CUDA graph cannot capture - see {CHECKLIST}"), why
    # the code the read is at, as this Python names it (cuda_graphs._read_back_at): the expression it raised in where it
    # says one - the conditional whole on 3.11, its test alone from 3.12 on - and the line where it says none (3.9,
    # 3.10, which have no columns for a frame): each a part of the line that holds the read
    code = why.split(f"test_graph_syncs.py:{line} (", 1)[1].split("), which a CUDA graph", 1)[0]
    assert "x.isfinite().all()" in code and code in source, why
    assert captured == [] and fast.report["capture_failed"] is None
    assert f"optimize: cuda_graphs off - {why}" in said


def test_a_module_that_reads_nothing_back_is_captured_as_before(monkeypatch):
    """The sync check finds nothing in a module that never reads the GPU back: its graphs are captured and kept."""
    from tests.engine.test_optimize import _Denoiser

    monkeypatch.setattr(cuda_graphs, "_sync_checked", _syncs_checked)
    fast = optimize(_Policy(_Denoiser()), _examples(), capture=_Replay, whole_graph=False, say=lambda line: None)
    assert fast.on == ["cuda_graphs"] and fast.report["capture_failed"] is None


class _Broken(_Replay):
    """A capture that fails half-way, as one of a read back fails on a GPU."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        raise RuntimeError("CUDA error: operation not permitted when stream is capturing")


def test_a_capture_that_fails_is_said_in_the_report(monkeypatch):
    """A capture that failed - its process's CUDA context no longer one to serve from - is the report's
    `capture_failed`: the module and why, the first that failed. None where none did."""
    from tests.engine.test_optimize import _Denoiser

    fast = optimize(_Policy(_Denoiser()), _examples(), capture=_Broken, whole_graph=False, say=lambda line: None)
    assert fast.on == []
    assert fast.report["capture_failed"] == ("self.dit: its capture failed (RuntimeError: CUDA error: operation not "
                                             "permitted when stream is capturing)")


def test_a_whole_call_s_capture_that_fails_and_takes_its_act_with_it_is_said_too():
    """Its graph is taken out as the policy raises, and what failed is on the report all the same."""
    from tests.engine.test_optimize import _Denoiser

    broke: list = []

    class Breaks(_Broken):
        def __init__(self, *args) -> None:
            broke.append(True)
            super().__init__(*args)

    class Raises(_Policy):
        def __call__(self, obs: dict) -> dict:
            out = super().__call__(obs)
            if broke and broke.pop():
                broke.clear()
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            return out

    fast = optimize(Raises(_Denoiser()), _examples(), capture=Breaks, cuda_graphs=False, say=lambda line: None)
    assert fast.on == [] and "the policy raised with it on" in str(fast.report)
    assert fast.report["capture_failed"].startswith("self.dit: its capture failed (RuntimeError: CUDA error")


def test_the_sync_check_says_no_warning_of_its_own_on_the_policy_s_log(monkeypatch):
    """torch 2.15 warns, each time its sync check is turned on, "Synchronization debug mode is a prototype feature and
    does not detect all synchronizing operations" - a line in the policy's log for every shape checked; the check keeps
    that warning to itself, and any other warning is said."""
    import warnings

    modes: list = []

    def set_mode(mode):
        warnings.warn("Synchronization debug mode is a prototype feature and does not detect all synchronizing "
                      "operations", UserWarning, stacklevel=2)
        modes.append(mode)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", set_mode)
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        with cuda_graphs._sync_checked():
            warnings.warn("the policy's own", UserWarning, stacklevel=2)
    assert modes == ["error", 0]
    assert [str(w.message) for w in given] == ["the policy's own"]
