# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Why CUDA graphs are off, where it is an error - a capture's, or the policy's own - is said on one line: each run of
whitespace in the error, its line breaks among them, one space, and past its length the error is cut where a word ends,
"…" after it. That reason is a line of a policy's status ("CUDA graphs: off - ..."), of its build's log and of its own
log. The other speed-ups say an error they give as a reason the same way: a switch that cannot be put in place, a
module TensorRT cannot build, a policy that raises with cfg_parallel or pipeline_parallel on, and what an earlier check
kept that cannot be put in place at a start.

Before, the error's first 120 characters (160 or 200 for the others) were said as they were, cut mid-word with nothing
to say so and its line breaks kept: a status printed "CUDA graphs: off - infer._policy.model: its capture failed
(AcceleratorError: CUDA error: operation failed due to a previous error during capture" and, on a line of its own,
"Search for `cudaErrorStreamCaptureInvalidated' in ht)".

    python -m pytest -q tests/engine/test_reason_on_one_line.py
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402
from tests.engine.test_graph_syncs import _examples, _Policy  # noqa: E402
from tests.engine.test_optimize import _Denoiser, _Flow, _policy_of, _Replay  # noqa: E402

# torch's error at a call after a capture failed on a GPU: its first 120 characters as that status printed them (the
# module's docstring), then lines of the kind torch adds after a CUDA error
CAPTURE_ERROR = ("CUDA error: operation failed due to a previous error during capture\n"
                 "Search for `cudaErrorStreamCaptureInvalidated' in "
                 "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.\n"
                 "CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below "
                 "might be incorrect.\n"
                 "For debugging consider passing CUDA_LAUNCH_BLOCKING=1\n")
# The same error on one line, as the status says it now: without the help torch adds after every CUDA error, the
# error's name kept (cuda_graphs._without_help)
CAPTURE_SAID = ("AcceleratorError: CUDA error: operation failed due to a previous error during capture "
                "(cudaErrorStreamCaptureInvalidated)")
# A policy's own error of several lines, as torch's load_state_dict raises one at a state dict that misses keys and has
# others (torch/nn/modules/module.py): past 200 characters on one line
KEYS = [f"action_{side}_proj.{part}" for side in ("in", "out") for part in ("weight", "bias")]
POLICY_ERROR = ("Error(s) in loading state_dict for Pi0:\n\tMissing key(s) in state_dict: "
                + ", ".join(f'"model.{key}"' for key in KEYS)
                + ". \n\tUnexpected key(s) in state_dict: "
                + ", ".join(f'"{key}"' for key in KEYS)
                + ". ")
POLICY_SAID = ('RuntimeError: Error(s) in loading state_dict for Pi0: Missing key(s) in state_dict: '
               '"model.action_in_proj.weight", "model.action_in_proj.bias"…')


class AcceleratorError(RuntimeError):
    """torch's error of a CUDA call that failed (torch.AcceleratorError), by its name."""


class _Broken(_Replay):
    """A capture that fails with torch's CUDA error: several lines, and longer than a reason says."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        raise AcceleratorError(CAPTURE_ERROR)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    return _clock.install(monkeypatch)


def _states() -> list:
    """test_optimize's _examples: a flow policy's observations, its state 0.0 to 0.3."""
    return [{"state": np.full(4, i / 10, dtype=np.float32)} for i in range(4)]


@pytest.mark.parametrize(("text", "most", "said"), [
    ("short\n\tone", 120, "short one"),                                  # fits: its whitespace one space, nothing cut
    ("one two three four", 12, "one two…"),                              # cut where a word ends, "…" within the 12
    ("one two three four", 8, "one two…"),                               # a cut right where a word ends keeps it
    ("one, two, three", 10, "one, two…"),                                # no comma left before the "…"
    ("x" * 30, 10, "x" * 9 + "…"),                                       # one word longer than all of it: cut in it
    ("ab " + "x" * 30, 10, "ab " + "x" * 6 + "…"),                       # no word ends in its latter half: cut there
])
def test_a_text_is_said_on_one_line_and_cut_where_a_word_ends(text, most, said):
    """Red, then green. (Red before: no such function - the error was cut at its first 120 characters as it was.)"""
    assert cuda_graphs._one_line(text, most) == said
    assert len(said) <= most and "\n" not in said


def test_a_capture_error_of_several_lines_is_said_on_one_line_without_torch_s_help():
    """Red, then green. A capture that failed with torch's CUDA error - several lines, past 120 characters - is said in
    the report's capture_failed (the build log's line of why its policy is loaded again), in cuda_graphs' reason (the
    status's "CUDA graphs: off - ...") and in the check's line, on one line each, without the help torch adds after
    every CUDA error: the error's name kept, nothing left to cut. (Red before: "...during capture\\nSearch for
    `cudaErrorStreamCaptureInvalidated' in ht)"; then cut after the last word that fits, "in…", the help filling the
    line.)"""
    said: list = []
    fast = optimize(_Policy(_Denoiser()), _examples(), capture=_Broken, whole_graph=False, say=said.append)
    assert fast.on == []
    assert fast.report["capture_failed"] == f"self.dit: its capture failed ({CAPTURE_SAID})"
    assert fast.report["switches"]["cuda_graphs"]["why"] == fast.report["capture_failed"]
    assert said == [f"optimize: cuda_graphs off - self.dit: its capture failed ({CAPTURE_SAID})"]


def test_a_served_module_s_capture_error_is_said_on_one_line_in_its_log():
    """Red, then green. Where a policy is served with its graphs (apply), a shape whose capture fails runs in eager
    mode, and its log's line says why on one line, as the check said it; its report keeps the same reason.
    (Red before: the line broke where torch's error does.)"""
    said: list = []

    def broken(inner, args, kwargs, pool):
        raise AcceleratorError(CAPTURE_ERROR)

    graphed = cuda_graphs.Graphed(_Denoiser().eval(), "model.dit", say=said.append, capture=broken)
    with torch.no_grad():
        graphed(torch.ones(1, 8))
    assert said == [f"cuda graphs: model.dit runs in eager mode for one of its shapes: its capture failed "
                    f"({CAPTURE_SAID})"]
    assert graphed.report()["eager"] == [["failed", CAPTURE_SAID]]


def test_a_policy_s_own_error_of_several_lines_is_said_on_one_line_with_nothing_turned_on():
    """Red, then green. A policy that raises on an observation with nothing turned on - torch's error of a state dict
    that misses keys, two lines - is not tried, and says why on one line, cut where a word ends, the line of the
    policy's own code it was raised at after it. (Red before: its line break kept, cut at 160 characters in the middle
    of a key.)"""
    model, said = _Flow().eval(), []

    def policy(observation):
        if observation["state"][0] > 0.15:
            raise RuntimeError(POLICY_ERROR)                  # where the policy raised
        return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _states(), capture=_Replay, say=said.append)
    at = f"{cuda_graphs._shown(__file__)}:{_line_of('# where the policy' + ' raised')}"
    why = f"the policy raised on an observation with nothing turned on: {POLICY_SAID} at {at}"
    assert fast.report["tried"] is False and fast.report["switches"]["cuda_graphs"]["why"] == why
    assert said == [f"optimize: not tried - {why}"]


def test_a_policy_s_own_error_of_several_lines_with_a_graph_in_place_is_said_on_one_line():
    """Red, then green. A policy whose own code raises once a graph is in place on its denoiser - its error two
    lines, past 160 characters - turns CUDA graphs off saying so on one line, cut where a word ends. (Red before: its
    line break kept, cut in the middle of a key.)"""
    model, said = _Flow().eval(), []

    def policy(observation):
        if "forward" in vars(model.dit):                 # a graph's call stands in for its forward: CUDA graphs are on
            raise RuntimeError(POLICY_ERROR)
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _states(), capture=_Replay, whole_graph=False, say=said.append)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert fast.on == [] and f"the policy raised with it on: {POLICY_SAID}" in why, why
    assert "\n" not in why and [line for line in said if "\n" in line] == []


def _line_of(mark: str) -> int:
    """The line of this file that holds `mark`."""
    with open(__file__, encoding="utf-8") as f:
        return next(n for n, line in enumerate(f, 1) if mark in line)


def _said_at(most: int) -> str:
    """POLICY_ERROR as a reason says it, on one line of at most `most` characters (cuda_graphs._error, pinned above)."""
    return cuda_graphs._error(RuntimeError(POLICY_ERROR), most)


def test_a_switch_that_cannot_be_put_in_place_says_why_on_one_line(monkeypatch):
    """Red, then green. torch_compile raising as it is put in place - an error of several lines, past 200 characters
    - is off, its line saying why on one line, cut where a word ends. (Red before: its first 200 characters as they
    were.)"""
    module = sys.modules["sequence_ai.engine.optimize"]  # the module: the package names its function so

    def raises(self):
        raise RuntimeError(POLICY_ERROR)

    monkeypatch.setattr(module._Trial, "_compiled", raises)
    said: list = []
    fast = optimize(_policy_of(_Flow().eval()), _states(), torch_compile=True, tolerance=1e-3, cuda_graphs=False,
                    whole_graph=False, say=said.append)
    why = fast.report["switches"]["torch_compile"]["why"]
    assert why == f"it could not be put in place: {_said_at(200)}" and why.endswith("…")
    assert f"optimize: torch_compile off - {why}" in said and [line for line in said if "\n" in line] == []


def test_a_module_tensorrt_cannot_build_is_said_on_one_line(monkeypatch):
    """Red, then green. A module TensorRT cannot build is left as it runs, and tensorrt's line says why on one line, cut
    where a word ends. (Red before: its first 160 characters as they were.)"""
    from sequence_ai.engine import compiled

    def raises(module, args, kwargs, say=None):
        raise RuntimeError(POLICY_ERROR)

    monkeypatch.setattr(compiled, "tensorrt", raises)
    said: list = []
    fast = optimize(_policy_of(_Flow().eval()), _states(), tensorrt=True, tolerance=1e-3, cuda_graphs=False,
                    whole_graph=False, say=said.append)
    why = fast.report["switches"]["tensorrt"]["why"]
    assert f"model.dit: {_said_at(160)}" in why and "\n" not in why, why
    assert f"optimize: tensorrt off - {why}" in said


def test_a_split_the_policy_raises_with_is_said_on_one_line():
    """Red, then green. A policy that raises with cfg_parallel's split in place takes it out, saying why on one line,
    cut where a word ends. (Red before: its first 160 characters as they were.)"""
    from sequence_ai.engine import cfg_parallel
    from tests.engine.test_cfg_parallel import _Toy

    model, split = _Toy(), {"on": False}

    def policy(observation):
        if split["on"]:
            raise RuntimeError(POLICY_ERROR)
        return {"out": model(torch.cat([torch.as_tensor(observation["x"])] * 2)).detach().numpy()}

    said: list = []
    examples = [{"x": [[float(i), 1.0, 2.0, 3.0]]} for i in range(4)]
    report = cfg_parallel.trial(policy, policy, lambda paths, on: split.update(on=on), examples,
                                limits={"max_abs": 1e-6}, min_speedup=0.0, rounds=1, say=said.append)
    assert report["on"] == []
    assert said == [f"optimize: cfg_parallel off - the policy raised with it on: {_said_at(160)}"]


def test_a_pipeline_the_policy_raises_with_is_said_on_one_line():
    """Red, then green. A policy that raises with its blocks cut into stages is not pipelined, and the line says, for
    each form tried, why on one line, cut where a word ends. (Red before: its first 200 characters as they were.)"""
    from sequence_ai.engine import pipeline_parallel
    from tests.engine.test_pipeline_parallel import _Chain

    chain, staged = _Chain(), {"on": False}

    def policy(observation):
        if staged["on"]:
            raise RuntimeError(POLICY_ERROR)
        return {"out": chain(torch.as_tensor(observation["x"])).detach().numpy()}

    said: list = []
    examples = [{"x": torch.randn(1, 4, 6).numpy()} for _ in range(3)]
    with torch.inference_mode():
        report = pipeline_parallel.trial(policy, policy, lambda spec, on: staged.update(on=on), examples, size=2,
                                         limits={"max_abs": 1e-6}, min_speedup=0.0, rounds=1, say=said.append)
    assert report["on"] == [] and len(said) == 1 and "\n" not in said[0], said
    assert said[0].startswith("optimize: pipeline_parallel off - ")
    assert f"the policy raised with it on: {_said_at(200)}" in said[0], said[0]


def test_what_an_earlier_check_kept_that_cannot_be_put_in_place_is_said_on_one_line(tmp_path, monkeypatch):
    """Red, then green. A start whose earlier check's switches cannot be put in place again - apply() raising, then the
    graphs' removal raising too - checks again, and its line says both on one line, each cut where a word ends. (Red
    before: their first 160 characters as they were.)"""
    module = sys.modules["sequence_ai.engine.optimize"]  # the module: the package names its function so
    from tests.engine.test_kept import _start_on

    _start_on(tmp_path)                                   # the check that keeps cuda_graphs and whole_graph
    real, failed = cuda_graphs.uninstall, []

    def apply(*args, **kwargs):
        raise RuntimeError(POLICY_ERROR)

    def uninstall(*args, **kwargs):                       # the removal after apply() raised, alone: the check after
        if not failed:                                    # it takes out what it tries, as ever
            failed.append(True)
            raise RuntimeError(POLICY_ERROR)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "apply", apply)
    monkeypatch.setattr(cuda_graphs, "uninstall", uninstall)
    _, said = _start_on(tmp_path)
    line = (f"optimize: what an earlier check turned on could not be put in place ({_said_at(160)}; taking it out "
            f"again: {_said_at(160)}): checked again")
    assert failed and line in said, said
