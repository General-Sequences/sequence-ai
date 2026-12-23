# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What optimize() says when its first pass in eager mode raises, before any switch is on - and that its own timing of
the policy's modules never makes a policy that captures CUDA graphs of its own raise.
  A policy may capture a graph of its own the first time it sees a shape (torch.cuda.graph), its modules called inside
  that capture while the check times them: no event is recorded on a stream under capture, and those calls are counted
  but not timed (cuda_graphs.Census).
  Where the pass raises all the same, its acts are played again with nothing of the check's on: acts that pass then
  are said as the check's error - its own timing's, by what it raised, or the policy's only while it was timed -, never
  as the policy's; acts that raise again are the policy's. Acts that answer each time after, timed or not, raised on the
  policy's first try alone: its checks begin again from the first act, once, the report keeping that error - eager
  mode's outputs there, as on any first pass, those of runs with nothing of the check's on.
  The error is said on one line without the help torch adds after every CUDA error (the error's name kept), with the
  file and line it was raised at - the policy's own, where one of its frames is in the traceback -, and the report
  keeps the whole traceback.
The GPU is a stand-in (_Cuda): CUDA's events and whether a capture is under way on the current stream, as the CUDA
runtime has them; the check's own code runs as it is.

    python -m pytest -q tests/engine/test_trial_errors.py
"""
from __future__ import annotations

import contextlib
import time

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402
from tests.engine.test_optimize import _Denoiser, _examples, _Flow, _policy_of, _Replay, _shy_flow  # noqa: E402


class AcceleratorError(RuntimeError):
    """torch's error of a CUDA call that failed (torch.AcceleratorError), by its name."""


# torch's text of a CUDA call that failed with cudaErrorInvalidValue: CUDA's words, then the lines torch adds after
# every CUDA error
INVALID = ("CUDA error: invalid argument\n"
           "Search for `cudaErrorInvalidValue' in "
           "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.\n"
           "CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below "
           "might be incorrect.\n"
           "For debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
           "Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n")
INVALID_SAID = "AcceleratorError: CUDA error: invalid argument (cudaErrorInvalidValue)"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    return _clock.install(monkeypatch)


class _Cuda:
    """What the check's timing reaches of CUDA, on a machine with none: a GPU (is_available), events that time
    (Event), the device's synchronize, and whether a capture of the policy's own is under way on the current stream
    (is_current_stream_capturing, `capturing`). An event recorded on a stream under capture is part of the graph, never
    a time: CUDA refuses it where `refuses` says - "record", the record itself; "time", its elapsed time after. With
    `broken`, every elapsed time is refused: the check's timing failing, whatever the policy does."""

    def __init__(self, monkeypatch, refuses: str = "time", broken: bool = False) -> None:
        self.capturing, self.refuses, self.broken = False, refuses, broken
        self.in_capture = 0                      # the events recorded while a capture was under way
        cuda = self

        class Event:
            def __init__(self, enable_timing: bool = False) -> None:
                self.at, self.captured = None, False

            def record(self, stream=None) -> None:
                if cuda.capturing:
                    cuda.in_capture += 1
                    if cuda.refuses == "record":
                        raise AcceleratorError(INVALID)
                    self.captured = True
                    return
                self.at = time.perf_counter()

            def elapsed_time(self, end) -> float:
                if cuda.broken or self.captured or end.captured:
                    raise AcceleratorError(INVALID)
                return (end.at - self.at) * 1e3

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: cuda.capturing)

    @contextlib.contextmanager
    def graph(self):
        """A capture of the policy's own, as torch.cuda.graph's: under way on the current stream while it runs."""
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False


class _GraphsItself(torch.nn.Module):
    """A model that captures a graph of its denoiser the first time it runs, as a policy that graphs itself does, and
    replays it after: the denoiser is called inside that capture, once, and never again; its head on every run."""

    def __init__(self, cuda: _Cuda) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.cuda, self.dit, self.head = cuda, _Denoiser(), torch.nn.Linear(8, 8)
        self.captured = None

    def forward(self, x):
        if self.captured is None:
            with self.cuda.graph():
                self.captured = self.dit(x)         # what its graph replays from here on
        return self.head(x + self.captured)


@pytest.mark.parametrize("refuses", ["record", "time"])
def test_calls_inside_a_capture_of_the_policy_s_own_are_counted_and_not_timed(monkeypatch, refuses):
    """Red, then green. A model that captures its denoiser itself, timed over three runs: no event is recorded on the
    stream under capture, the denoiser's call there is counted with no time, and the calls outside it are timed as
    ever. (Red before: an event recorded in the capture - CUDA refused its record, or its elapsed time after, with
    AcceleratorError: CUDA error: invalid argument.)"""
    cuda = _Cuda(monkeypatch, refuses)
    model = _GraphsItself(cuda).eval()
    census = cuda_graphs.Census({"model": model}, gpu="")
    with torch.no_grad():
        for _ in range(3):
            with census.act():
                model(torch.ones(1, 8))
    census.close()
    assert cuda.in_capture == 0
    first, *later = census.acts
    assert first["model.dit"]["calls"] == 1 and first["model.dit"]["ms"] == 0.0      # counted, untimed
    assert first["model.dit"]["untimed"] == 1 and first["model.head"]["untimed"] == 0
    assert [act["model.head"]["calls"] for act in census.acts] == [1, 1, 1]
    assert all("model.dit" not in act for act in later)                             # its graph replays it


@pytest.mark.parametrize("refuses", ["record", "time"])
def test_a_policy_that_captures_a_graph_of_its_own_is_tried(monkeypatch, refuses):
    """Red, then green. Such a policy, checked: it is tried - never "not tried - the policy raised on an observation
    with nothing turned on". (Red before: the check's events in its capture, refused by CUDA, said as the policy's
    error.)"""
    cuda = _Cuda(monkeypatch, refuses)
    model = _GraphsItself(cuda).eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model(torch.as_tensor(observation["state"]).repeat(2)[None])[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    assert "tried" not in fast.report, fast.report["switches"]["cuda_graphs"]
    assert cuda.in_capture == 0
    assert fast.report["untimed"] == 2              # the denoiser's call in the capture, and its linear layer's


def test_the_check_s_own_timing_raising_is_said_as_the_check_s_and_not_the_policy_s(monkeypatch):
    """Red, then green. CUDA refuses the check's timing itself (every elapsed time): the policy answers each act with
    the timing taken out, so nothing is tried and the reason says the check's own timing raised - never that the policy
    did. (Red before: "the policy raised on an observation with nothing turned on: AcceleratorError: ...".)"""
    _Cuda(monkeypatch, broken=True)
    said: list = []
    fast = optimize(_policy_of(_Flow().eval()), _examples(), capture=_Replay, say=said.append)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert fast.report["tried"] is False and "the policy raised" not in why, why
    assert why.startswith("the check's own timing of the policy's modules raised, and the policy answered the same "
                          f"acts without it: {INVALID_SAID} at "), why
    assert said == [f"optimize: not tried - {why}"]
    shown = fast.report["traceback"]
    assert "Traceback (most recent call last)" in shown and "elapsed_time" in shown, shown


class _Hooked(torch.nn.Module):
    """A model whose own code raises while anything hooks its calls - the check's timing among them."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        if self._forward_pre_hooks:
            raise RuntimeError("a hook is on this module")
        return self.lin(x)


def test_a_policy_that_raises_only_while_the_check_times_it_is_said_so():
    """Red, then green. A policy that raises only with the check's hooks on its modules answers the same acts with them
    taken out: nothing is tried, and the reason says it raised only while the check timed it. (Red before: said as
    the policy raising on an observation with nothing turned on.)"""
    model = _Hooked().eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert fast.report["tried"] is False, why
    assert why.startswith("the policy raised only while the check timed its modules, and answered the same acts "
                          "without that: RuntimeError: a hook is on this module at "), why


class _Lazy(torch.nn.Module):
    """A model whose first call raises - its lazy set-up failing once - and whose every call after answers; no hook has
    any part in it."""

    def __init__(self) -> None:
        super().__init__()
        self.lin, self.calls = torch.nn.Linear(4, 4), 0

    def forward(self, x):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("lazy init failed on first call")          # the lazy model's line
        return self.lin(x)


# What optimize() says of an error of the policy's first try alone - its first pass timed its modules, the acts played
# again answered with that timing and without it -, and what to change, said after the error and where it was raised
FIRST = ("the policy raised the first time it played these acts, as the check timed its modules, and answered them "
         "each time after, timed or not")
FIX = "make its first try answer as the later ones do - what it sets up the first time, set up as it loads"


def test_a_policy_that_raises_on_its_first_call_alone_has_its_checks_begun_again_and_its_speed_ups_tried():
    """Red, then green. A policy whose first call alone raises - nothing of the check's has any part in it - answers
    the same acts played again, with the check's timing and without it: its checks begin again from the first act and
    its speed-ups are tried, CUDA graphs kept on its denoiser. The error is said as the policy's, never the check's,
    with its line and what to change, and the report keeps it and its traceback. (Red before: nothing tried, "not tried
    - the policy raised the first time it played these acts".)"""
    model, calls = _Flow().eval(), []

    def policy(observation):
        calls.append(observation)
        if len(calls) == 1:
            raise RuntimeError("lazy init failed on first call")          # the lazy policy's line
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    said: list = []
    fast = optimize(policy, _examples(), capture=_Replay, say=said.append)
    at = f"{cuda_graphs._shown(__file__)}:{_line_of('# the lazy' + ' policy' + chr(39) + 's line')}"
    first = f"{FIRST}: RuntimeError: lazy init failed on first call at {at}; {FIX}"
    assert "tried" not in fast.report and "cuda_graphs" in fast.on, said
    assert fast.report["switches"]["cuda_graphs"]["modules"] == ["model.dit"]
    assert fast.report["first_raised"] == first
    assert said[0] == f"optimize: checks begun again from the first act - {first}"
    shown = fast.report["traceback"]
    assert shown.rstrip().splitlines()[-1] == "RuntimeError: lazy init failed on first call", shown


def test_a_policy_whose_first_error_is_at_its_third_act_has_its_checks_begun_again_with_none_of_that_pass_kept():
    """Red, then green. A policy that answers its first two acts, raises at its third alone and answers every act after:
    its checks begin again from the first act, keeping none of the outputs the pass that raised gave before it - each
    run is compared with its own outputs alone -, so its speed-ups are tried, CUDA graphs kept on its denoiser, and the
    report keeps its first error. (Red where the pass begun again follows that pass's two outputs: its first runs are
    then compared with the outputs of others, and the reason says "its outputs (actions) differ from one eager run to
    the next with the same random state, ...".)"""
    model, calls = _Flow().eval(), []

    def policy(observation):
        calls.append(observation)
        if len(calls) == 3:                                    # its third act, the first two answered
            raise RuntimeError("lazy init failed on third call")          # the late policy's line
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    at = f"{cuda_graphs._shown(__file__)}:{_line_of('# the late' + ' policy' + chr(39) + 's line')}"
    switch = fast.report["switches"]["cuda_graphs"]
    assert "tried" not in fast.report and switch["on"] and switch["modules"] == ["model.dit"], switch
    assert fast.report["first_raised"] == f"{FIRST}: RuntimeError: lazy init failed on third call at {at}; {FIX}"


def test_a_model_that_runs_otherwise_while_hooked_has_its_checks_begun_again_held_to_its_outputs_with_nothing_on():
    """Red, then green. A policy whose first call alone raises, its denoiser taking another path while anything hooks
    it (test_optimize._Shy): its checks begin again from the first act, and there too eager mode's outputs are those of
    runs with nothing of the check's on - its speed-ups tried, CUDA graphs kept on its denoiser. (Red before: its
    outputs said to differ from one eager run to the next, as the pass that counted its calls was held as eager
    mode's.)"""
    model, calls = _shy_flow(), []

    def policy(observation):
        calls.append(observation)
        if len(calls) == 1:
            raise RuntimeError("lazy init failed on first call")
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    switch = fast.report["switches"]["cuda_graphs"]
    assert fast.report["first_raised"].startswith(f"{FIRST}: RuntimeError: lazy init failed on first call at ")
    assert switch["on"], switch["why"]
    assert switch["modules"] == ["model.dit"] and "tried" not in fast.report


def test_a_policy_whose_first_try_raises_again_once_its_checks_began_again_is_not_tried():
    """Red, then green. A policy that raises the first time it is given each observation, and answers it each time
    after: its checks begin again from the first act once, and where it raises so again there - its first try at the
    next observation - nothing is tried, the reason saying its checks were begun again once already, with what it
    raised then; the report keeps the first error too. (Red before: nothing tried at its first error, which no part of
    the report kept apart.)"""
    model, seen = _Flow().eval(), set()

    def policy(observation):
        i = round(float(observation["state"][0]) * 10)
        if i not in seen:
            seen.add(i)
            raise RuntimeError(f"first sight of observation {i}")         # the wary policy's line
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    said: list = []
    fast = optimize(policy, _examples(), capture=_Replay, say=said.append)
    at = f"{cuda_graphs._shown(__file__)}:{_line_of('# the wary' + ' policy' + chr(39) + 's line')}"
    first = f"{FIRST}: RuntimeError: first sight of observation 0 at {at}; {FIX}"
    why = f"{FIRST} - its checks begun again once already: RuntimeError: first sight of observation 1 at {at}; {FIX}"
    assert fast.report["tried"] is False and fast.on == [] and "forward" not in vars(model.dit)
    assert fast.report["first_raised"] == first
    assert fast.report["switches"]["cuda_graphs"]["why"] == why
    assert said == [f"optimize: checks begun again from the first act - {first}", f"optimize: not tried - {why}"]
    assert fast.report["traceback"].rstrip().splitlines()[-1] == "RuntimeError: first sight of observation 1"


def test_the_check_s_timing_raising_as_the_acts_are_played_again_is_said_by_what_it_raised(monkeypatch):
    """Red, then green. A policy whose first call alone raises, with no part of the check's in it, its acts then played
    again with the check's timing on as CUDA refuses that timing: nothing is tried, and the reason says the check's own
    timing raised and what it raised then - never the policy's first error, which the timing had no part in; the report
    keeps that traceback. (Red before: "the check's own timing of the policy's modules raised, and the policy answered
    the same acts without it: RuntimeError: lazy init failed on first call".)"""
    _Cuda(monkeypatch, broken=True)
    model = _Lazy().eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model(torch.as_tensor(observation["state"])[None])[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert fast.report["tried"] is False and "lazy init" not in why, why
    assert why.startswith("the check's own timing of the policy's modules raised, and the policy answered the same "
                          f"acts without it: {INVALID_SAID} at "), why
    shown = fast.report["traceback"]
    assert "elapsed_time" in shown and "lazy init" not in shown, shown


def test_a_frame_of_seq_s_own_is_never_the_policy_s():
    """Red, then green. Where an error was raised is said by the policy's own frame: never one of seq's, the command
    line's package that comes with sequence_ai and serves the policy (on a platform's worker its folder is no installed
    package's) - the line said is the policy's that called it. (Red before: "seq/serve_local.py:2".)"""
    import os

    # seq brings in sequence_ai.base, which raises on Python 3.9 by design: skipped there, as the
    # other engine tests that need it are
    pytest.importorskip("sequence_ai.base")
    import seq

    space: dict = {}
    exec(compile("def served():\n    raise KeyError('wrist')\n", os.path.join(os.path.dirname(seq.__file__),
                                                                              "serve_local.py"), "exec"), space)
    try:
        space["served"]()                                    # the policy's call
    except KeyError as exc:
        raised = exc
    called = _line_of("# the policy" + chr(39) + "s call")
    assert cuda_graphs._raised_at(raised) == f"{cuda_graphs._shown(__file__)}:{called}"


def _linked(link, folder) -> str:
    """`link`, made a link to `folder` (its own links resolved): the same files by another path."""
    import os

    link.symlink_to(os.path.realpath(folder), target_is_directory=True)
    return str(link)


def test_where_python_names_its_standard_librarys_folder_by_a_link_its_frames_are_never_the_policys(
        tmp_path, monkeypatch):
    """Homebrew's Python names its standard library's folder by its opt/ link (sysconfig) and runs its modules from the
    Cellar/ folder the link points to: what json's code raised, called by the policy, is said at the policy's line."""
    import json
    import sysconfig

    paths = sysconfig.get_paths()
    named = {key: _linked(tmp_path / key, paths[key]) for key in ("stdlib", "platstdlib")}
    monkeypatch.setattr(sysconfig, "get_paths", lambda *args, **kwargs: {**paths, **named})
    try:
        json.loads("not json")                               # json's code, called by the policy
    except ValueError as exc:
        raised = exc
    called = _line_of("# json's code, called by the policy")
    assert cuda_graphs._raised_at(raised) == f"{cuda_graphs._shown(__file__)}:{called}"


def test_a_standard_library_module_run_from_a_link_to_its_folder_is_never_the_policys(tmp_path):
    """json's decoder run from a link to the standard library's folder, its frames' file the link's path, is Python's
    own all the same: what it raised, called by the policy, is said at the policy's line."""
    import importlib.util
    import os
    import sysconfig

    stdlib = _linked(tmp_path / "stdlib", sysconfig.get_paths()["stdlib"])
    spec = importlib.util.spec_from_file_location("_decoder_by_a_link", os.path.join(stdlib, "json", "decoder.py"))
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    try:
        decoder.JSONDecoder().decode("not json")             # json's code by a link, called by the policy
    except ValueError as exc:
        raised = exc
    called = _line_of("# json's code by a link, called by the policy")
    assert cuda_graphs._raised_at(raised) == f"{cuda_graphs._shown(__file__)}:{called}"


def test_a_standard_library_folder_of_links_to_each_of_its_files_holds_pythons_own_frames(tmp_path, monkeypatch):
    """A standard library's folder that holds a link to each of its files, as conda and stow make one: its frames'
    files are the folder's by their path as named, so what json's code there raised, called by the policy, is said at
    the policy's line."""
    import importlib.util
    import os
    import sysconfig

    paths = sysconfig.get_paths()
    stdlib = tmp_path / "stdlib"
    (stdlib / "json").mkdir(parents=True)
    (stdlib / "json" / "decoder.py").symlink_to(os.path.join(os.path.realpath(paths["stdlib"]), "json", "decoder.py"))
    monkeypatch.setattr(sysconfig, "get_paths",
                        lambda *args, **kwargs: {**paths, "stdlib": str(stdlib), "platstdlib": str(stdlib)})
    spec = importlib.util.spec_from_file_location("_decoder_by_its_own_link", str(stdlib / "json" / "decoder.py"))
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    try:
        decoder.JSONDecoder().decode("not json")             # json's code in a folder of links, called by the policy
    except ValueError as exc:
        raised = exc
    called = _line_of("# json's code in a folder of links, called by the policy")
    assert cuda_graphs._raised_at(raised) == f"{cuda_graphs._shown(__file__)}:{called}"


def _line_of(mark: str) -> int:
    """The line of this file that holds `mark`."""
    with open(__file__, encoding="utf-8") as f:
        return next(n for n, line in enumerate(f, 1) if mark in line and "_line_of(" not in line)


class _Head(torch.nn.Module):
    """A model of 4 values in and out."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, state):
        return self.lin(state)                                 # the policy's line


def test_a_policy_s_own_error_is_the_policy_s_with_its_file_and_line_and_whole_traceback():
    """Red, then green. A policy that raises in torch's own code - its model given a state it was not made for -
    raises again with nothing of the check's on: the policy's error, said with the line of the policy's own code it was
    raised from (the innermost frame of its own, before torch's), and the report keeps the whole traceback. (Red
    before: no file or line, no traceback.)"""
    model = _Head().eval()

    def policy(observation):
        state = torch.as_tensor(observation["state"])[None]
        if observation["state"][0] > 0.15:
            state = torch.cat([state, state], 1)
        with torch.no_grad():
            return {"actions": model(state)[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert fast.report["tried"] is False
    assert why.startswith("the policy raised on an observation with nothing turned on: RuntimeError: "), why
    assert "shapes cannot be multiplied" in why, why
    assert why.endswith(f" at {cuda_graphs._shown(__file__)}:{_line_of('# the policy' + chr(39) + 's line')}"), why
    shown = fast.report["traceback"]
    assert shown.startswith("Traceback (most recent call last)") and "linear.py" in shown, shown
    last = shown.rstrip().splitlines()[-1]
    assert last.startswith("RuntimeError: ") and "shapes cannot be multiplied" in last, last


def test_torch_s_help_after_a_cuda_error_is_left_out_of_a_reason_and_the_error_s_name_kept():
    """Red, then green. What torch adds after every CUDA error - where to look its name up, that kernel errors may be
    reported later, CUDA_LAUNCH_BLOCKING, TORCH_USE_CUDA_DSA - is no part of a reason: left out, the error's name kept
    after CUDA's words. (Red before: "... Search for `cudaErrorInvalidValue' in https://docs.nvidia.com/... for…".)"""
    assert cuda_graphs._error(AcceleratorError(INVALID)) == INVALID_SAID
    assert cuda_graphs._error(AcceleratorError(INVALID), 160) == INVALID_SAID
    plain = "CUDA error: out of memory\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1."
    assert cuda_graphs._error(AcceleratorError(plain)) == "AcceleratorError: CUDA error: out of memory"
