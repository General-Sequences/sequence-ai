# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy made faster on its own GPU, each speed-up turned on only once it is checked on observations of yours.

    import sequence_ai
    from sequence_ai.engine.serve import serve

    fast = sequence_ai.engine.optimize(policy, examples)     # 32 or more of your robot's own observations
    print(fast.report["on"])                                 # ["cuda_graphs", "whole_graph"]
    serve(fast, example=examples[0])

serve() and `sequence serve` run it by default, on the observations they warm up on (serve(examples=...) takes more).

Each technique is a switch of its own name. On by default, the two that leave the outputs exactly as they are:

    cuda_graphs    every module the model calls more than once a run with the same shapes (a denoiser), replayed from
                   a CUDA graph of its own kernels (cuda_graphs.py)
    whole_graph    a run's whole call into the model - its denoising loop and the noise it draws included - replayed as
                   one graph where it can be captured; where it cannot, cuda_graphs' modules alone

Off unless you turn them on, the four that change the outputs - each needs `tolerance`, the difference you accept:

    torch_compile  the modules the act spends its time in, compiled by torch.compile (compiled.py)
    fused_kernels  their norms, gated activations and rotary embeddings, each one kernel (fused.py)
    tensorrt       those modules built by TensorRT, TF32 off (compiled.py; the torch-tensorrt of your torch's version)
    precision      "fp16" or "fp32": those modules in that dtype (with tensorrt, its engines); "fp8": their linear
                   layers in 8-bit floating point, on a GPU of compute capability 8.9 or later (fp8.py); None, the
                   default: the model's own dtype, whatever it is

    fast = sequence_ai.engine.optimize(policy, examples, torch_compile=True, tolerance=1e-3)
    fast = sequence_ai.engine.optimize(policy, examples, precision="fp8", tolerance={"max_abs": 0.02, "cosine": 0.999})

`tolerance` is the largest difference you accept between an output with the switch and eager mode's: a number (the
largest absolute difference of any value), or a dict of max_abs, mean_abs and cosine (the least cosine similarity).

A JAX policy (one whose model jax.jit compiles) gets each switch's counterpart in XLA (xla.py):
cuda_graphs and whole_graph are XLA's command buffers, for straight-line work and for loops too - tried only when turned
on (cuda_graphs=True, whole_graph=True), as they saved about nothing on the JAX models measured and a try compiles the
model again for each;
precision is the dtype of the parameters its jitted functions are given; torch_compile and fused_kernels are what XLA
does already; tensorrt has none. Each is judged the same way.

A policy served by several processes can be checked in one and what it kept put in place in the others, with no
examples run there - apply() takes the report (JSON carries it):

    from sequence_ai.engine.optimize import apply

    report = sequence_ai.engine.optimize(policy, examples).report      # in one process
    apply(policy, report)                                              # in each other, the policy built the same way

In one sentence: the policy runs on each example as its torch modules' calls are counted (cuda_graphs.Census,
cuda_graphs.Calls) → it runs eagerly on each with a fixed random state, nothing of the check's on, and again - its
counted run standing for that where it gave the same outputs bit for bit - to see that the same inputs give the same
outputs (eager mode's outputs are what every switch is held to) → the switches that change the outputs are turned on one
at a time, in the order precision, tensorrt, fused_kernels, torch_compile, each judged on every example against eager
mode within `tolerance` → then cuda_graphs and whole_graph, on top of what is on, each judged bit for bit against it →
every switch timed with and without it, in turns - one that changes the outputs with cuda_graphs on in both turns, where
cuda_graphs is to be tried, as it will run - and kept only when its outputs pass and the act is at least 10% faster
(min_speedup); taken out otherwise, the report saying why.

WHY a fixed random state for each run of an example: a flow or diffusion policy draws its noise on every act, and two
runs compare only when they draw the same noise; seeded alike, eager mode and each switch begin from the same noise,
so the whole sampling loop is compared and not one step of it. A policy that takes `seed=` (as `sequence serve`'s call
does, for a template that derives its noise from a seed) is given each run's seed too.
WHY every run twice before anything is turned on: a value that changes from one run to the next with the same random
state is either a measurement of the run (a timing the policy reports), which is then left out of every comparison,
or an output of kernels that add in no fixed order, which no switch can be shown to keep exactly; either is said.
WHY eager mode's outputs from a run with nothing of the check's on, not from the pass that counts its modules' calls:
the counting hooks every module, and a model may run otherwise while anything hooks its modules - one with fused kernels
of its own falls back to its modules one by one, whose sums round apart from the fused kernels' - so outputs taken under
those hooks are no eager run's, and held against one they say a model that repeats itself bit for bit does not.
WHY the counted run stands for the run again where its outputs are eager mode's bit for bit: the hooks changed nothing
of them, and the same random state gave the same outputs twice - all that a run again would show; such a model, as most
are, has each run played twice before any switch is tried (counted, then eager mode). Where they part, the hooks
changed its path or its outputs vary, and only a run of its own tells which: each run is played a third time, with
nothing of the check's on, and held to eager mode's - 8 acts more on a sample of 8.
WHY each switch on its own, timed against the policy without it: a switch is worth running only for what it adds to the
ones already on, and one that fails takes nothing else down with it.
WHY a switch that changes the outputs is timed with cuda_graphs on in both turns, where cuda_graphs is to be tried: it
will run under the graphs, which take away the time each kernel takes to launch. Timed without them, a switch that
launches more kernels than the model did (fp8's scaling, for one) is judged by a cost the graphs remove, and one that
saves only launches by a saving the graphs make anyway. Its outputs are still held to eager mode's alone: timing and
accuracy are judged apart.
WHY the switches that change the outputs before the graphs: a graph replays the kernels it captured, so it is captured
of what runs - the compiled module, the fused kernels, the float16 copy - and checked bit for bit against that.
WHY a call is looked at before a graph is put in front of it (_Trial.moved, outside.py): a graph reads what the call was
not given where that was as it was captured. One that goes by what the policy keeps, its last frames say, would answer
by the old ones, or read memory given back since, which ends the process. A sample of one observation shows none of it,
and a replay to compare may be what ends the process; what the call reads shows it in eager mode, on two robots' first
two acts: 4 acts, and a third robot's where a call does go by it.
WHY at least 10% faster: a speed-up within the noise of the timing is no reason to run anything but the model's own
kernels.
WHY a switch no act of which was that much faster than any without it is timed three turns, more where an act of each of
the sample's shapes takes more, and not twelve, a call within one that saved too little is not tried, nor one that takes
less of the act than a graph has to save, where the act it was timed in stands for the others: whoever starts the policy
waits for each of them, and what a graph of a call saves is part of what one around it does, and of its time.
WHY the random states are put back afterwards: the checks draw from the global generators, and the policy's own draws
after them should be what they would have been.
WHY a policy may have something around its act (its call's `around_act`: a context manager that takes a run's item and
gives what the call is handed in its place): a policy that keeps its robots' episodes answers from what came before.
Each run's act is then answered in an episode, handed its observations before it (as `sequence serve`'s call does), so
every run starts from the state its sample's episode gives it. Only the act itself is timed, and only its modules'
calls counted.
WHY in passes (its call's `around_pass`, where it has one: a context manager each pass over the runs is played in): a
policy that keeps its episodes plays its sample's acts in their order, each going on in the episode the act before it
was answered in, a new episode once the sample is played through - so a pass costs each act once, where an episode
played from its start for each act cost n(n+1)/2 acts a pass for a sample of n. Its timing goes in rounds: one episode
a round, the sample's acts in their order, each timed where it comes, the switch's arms taking them in turn - the next
arm first each round, so that over two rounds each act is timed with the switch and without - every act's outputs held
to what its check found at that place, the first that is not ending its timing with the switch off; a switch that
changes the outputs has each arm play the round's episode whole in turn. The budget is read at a round's end alone,
after three rounds at the least. A sample of 8 acts that runs no switch is checked on 18 acts - 8 counted, the 2 its
calls are found on, and eager mode's 8 (26 where the counted outputs are not eager mode's: eager mode's 8 again).
WHY a policy that raises with nothing turned on is reported as not tried (`report["tried"]` False, and why): its answers
cannot be compared, and nothing was captured or changed, so it runs as it did. The reason says the error on one line and
the file and line it was raised at (cuda_graphs._raised_at), and the report keeps its whole traceback
(`report["traceback"]`).
WHY the acts of a first pass that raised are played again with nothing of the check's on (_Trial.baseline): that pass
times the policy's modules with hooks of its own, and an error raised there may be the check's - its own timing's, or
the policy's own code refusing the hooks. Acts that raise again are the policy's, said by what they raised then. Acts
that pass are the check's where one of its timing's own CUDA calls raised; else they are played once more with its
timing on: raising again, the check's where one of its timing's own CUDA calls raised then, said by what that raised,
else the policy raises only while the check times it; answering, the error was the policy's own on its first try alone
(a lazy set-up that failed once), and is said as the policy's - never the check's.
WHY the checks begin again from the first act where the error was the policy's first try's alone, once: it answers
every act after it, so its outputs can be compared - a policy whose first call raises as it starts would never have
its speed-ups tried. The error is said as its checks begin again, and the report keeps it (`report["first_raised"]`,
its traceback `report["traceback"]`). Once: a policy that raises so on each act's first try would have them begin
again for each, and where it raises so again, nothing is tried, its reason saying so.

Standard library only at import; torch, where the policy uses it, is imported when the checks run.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import math
import random
import statistics
import struct
import sys
import time
import types
from typing import Any, Callable, Iterable, NamedTuple, Optional

from . import in_front

__all__ = ["optimize", "apply", "Optimized", "check_switches", "differences", "SWITCHES", "MIN_SPEEDUP"]

SWITCHES = ("cuda_graphs", "whole_graph", "torch_compile", "fused_kernels", "tensorrt", "precision")
EXACT = ("cuda_graphs", "whole_graph")
CHANGING = ("precision", "tensorrt", "fused_kernels", "torch_compile")     # the order they are tried in
PRECISIONS = (None, "fp32", "fp16", "fp8")
MIN_SPEEDUP = 1.10    # how much faster an act must be for a switch to stay on
MIN_RUNS = 8          # the runs each switch is checked on, at the least: the examples again, each with its own seed
TIMED = 12            # the acts timed with and without a switch, at the most (a round of a sample's acts timed whole)
BUDGET_S = 30.0       # no timed act - no round, where a sample's acts are timed in rounds - is begun after this long
#                       on one switch; 3 are timed at the least, 3 rounds where they go in rounds
# WHY 30 s: each switch's timing - each candidate's - stops there, so a slow model has each of its candidates timed
# (three turns at the least: an act of 5 s still timed three times with the switch and without) and no candidate takes
# the time of those after it; warming up and capturing are never cut. A model whose turn takes under 2.5 s is timed its
# whole TIMED turns: one whose act takes 1.1 s times its 12 turns in 26 s, one of 1.5 s ten of them.
FEW = 32              # fewer examples than this, and the report says the check was a small one
WHOLE_TRIES = 4       # the calls tried as a whole graph, at the most, the outermost first
# What is said where the acts a first pass raised on, played again with nothing of the check's on, passed
# (_Trial._whose): the check's own timing raised (TIMING_RAISED); else, played once more with its timing on, they raised
# again - the policy raises only while the check times it (TIMED_RAISED) - or answered: the policy's own error, on its
# first try alone (FIRST_RAISED), its checks begun again from the first act, once; again there, nothing is tried
# (FIRST_AGAIN), as for the others. The error, and where it was raised, follow each.
TIMING_RAISED = ("the check's own timing of the policy's modules raised, and the policy answered the same acts "
                 "without it")
TIMED_RAISED = "the policy raised only while the check timed its modules, and answered the same acts without that"
FIRST_RAISED = ("the policy raised the first time it played these acts, as the check timed its modules, and answered "
                "them each time after, timed or not")
FIRST_AGAIN = f"{FIRST_RAISED} - its checks begun again once already"
# What a policy whose first try alone raised is to change, said after the error and where it was raised
FIRST_FIX = "make its first try answer as the later ones do - what it sets up the first time, set up as it loads"
REPLAYS = "{} replays CUDA graphs of its own, and one cannot be captured around another"
# Why neither graph switch is tried on a model that computes nothing on the GPU (cuda_graphs.Census.idle): its user left
# it on the CPU of a machine with a GPU, and reads it here
ON_CPU = ("the policy's modules compute nothing on the GPU: they run on the CPU, and a graph replays the GPU's work "
          "alone")
# Why a call has no graph put in front of it, though one could be captured (_Trial.moved), after its path: it goes by
# what the policy keeps; or what tells that raised
MOVED = ("goes by what the policy keeps between two acts, or sets on its model before one - its last frames, maybe -, "
         "which a graph would go on reading where it was as it was captured: hand the call that as an argument, and it "
         "can have a graph")
UNTOLD = "may go by what the policy keeps between two acts, and what tells whether it does raised {}"
LOOKED = 12           # the calls looked at for that, at the most, the outermost first, beside the modules graphed


class Optimized:
    """The policy optimize() made faster: calling it calls the policy, whose modules now run what the switches turned
    on (in place: the policy itself runs it too). `report` says what is on, what is not and why, and the act's times;
    `on` is its list of the switches on. `put`: what apply() put in front of the policy's own calls, each with a
    take_out() that says whether it is out (take_out)."""

    def __init__(self, policy: Callable[..., Any], report: dict, put: Iterable[Any] = ()) -> None:
        self.policy, self.report, self._put = policy, report, list(put)
        self.__wrapped__ = policy
        self.__qualname__ = getattr(policy, "__qualname__", None) or type(policy).__name__
        self.__name__ = getattr(policy, "__name__", None) or self.__qualname__

    @property
    def on(self) -> list[str]:
        return list(self.report["on"])

    def take_out(self) -> bool:
        """What apply() put in place taken out again while the policy serves: from its next call on it runs as it was
        written, and the GPU memory of its graphs is given back. Called between two of its calls, on the thread that
        makes them. False where one stays, as it cannot be out by the next call (xla.Buffered.take_out)."""
        if not all([one.take_out() for one in reversed(self._put)]):
            return False
        self._put.clear()
        self.report["on"] = []
        for name in EXACT:
            if self.report["switches"][name]["on"]:
                self.report["switches"][name] = {"on": False, "why": "taken out again"}
        in_front.give_back()
        return True

    def __call__(self, *args, **kwargs):
        return self.policy(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Optimized({self.__qualname__}, on={self.on})"


class _Run(NamedTuple):
    item: Any        # what the policy is called with: an observation, or a list of them for a batch function
    seed: int        # the random state it runs from
    timed: bool      # one of the runs the act is timed on (a batch function's smallest size)


def check_switches(*, cuda_graphs: Optional[bool] = None, whole_graph: Optional[bool] = None,
                   torch_compile: bool = False, fused_kernels: bool = False, tensorrt: bool = False,
                   precision: Optional[str] = None, tolerance: Any = None, cfg_parallel: bool = False,
                   pipeline_parallel: bool = False) -> dict:
    """The switches asked for, as optimize() takes them, and `tolerance` as a dict of its limits; ValueError naming
    what is wrong: a switch that changes the outputs without `tolerance`, a precision that is none of None, "fp32",
    "fp16", "fp8", or fp8 with tensorrt. serve() checks them before it starts, so a mistake is said at once."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision={precision!r}: it is None (the model's own dtype), \"fp32\", \"fp16\" or "
                         "\"fp8\"")
    changing = [name for name, on in (("torch_compile", torch_compile), ("fused_kernels", fused_kernels),
                                      ("tensorrt", tensorrt), ("cfg_parallel", cfg_parallel),
                                      ("pipeline_parallel", pipeline_parallel),
                                      (f"precision={precision!r}", precision is not None))
                if on]
    limits = _tolerance(tolerance)
    if changing and limits is None:
        said = " and ".join(changing)
        raise ValueError(f"{said} change{'s' if len(changing) == 1 else ''} the policy's outputs: give tolerance=, "
                         "the largest difference you accept from eager mode's - a number (the largest absolute "
                         "difference of any value), or {\"max_abs\": ..., \"mean_abs\": ..., \"cosine\": ...}")
    if tensorrt and precision == "fp8":
        raise ValueError("precision=\"fp8\" runs on torch's own FP8 multiply: with tensorrt, precision is None, "
                         "\"fp32\" or \"fp16\"")
    return {"cuda_graphs": None if cuda_graphs is None else bool(cuda_graphs),
            "whole_graph": None if whole_graph is None else bool(whole_graph), "torch_compile": bool(torch_compile),
            "fused_kernels": bool(fused_kernels), "tensorrt": bool(tensorrt), "precision": precision,
            "cfg_parallel": bool(cfg_parallel), "pipeline_parallel": bool(pipeline_parallel), "tolerance": limits}


def _tolerance(tolerance: Any) -> Optional[dict]:
    """`tolerance` as {"max_abs", "mean_abs", "cosine"}: a number is the largest absolute difference."""
    if tolerance is None:
        return None
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float, dict)):
        raise ValueError(f"tolerance={tolerance!r}: a number (the largest absolute difference), or a dict of max_abs, "
                         "mean_abs and cosine")
    limits = {"max_abs": float(tolerance)} if isinstance(tolerance, (int, float)) else dict(tolerance)
    unknown = sorted(set(limits) - {"max_abs", "mean_abs", "cosine"})
    if unknown or not limits:
        raise ValueError(f"tolerance={tolerance!r}: its limits are max_abs, mean_abs and cosine"
                         + (f", not {', '.join(unknown)}" if unknown else ""))
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0 or \
                (name == "cosine" and value > 1):
            raise ValueError(f"tolerance's {name}={value!r}: a number above 0" + (", 1 at most" if name == "cosine"
                                                                                 else ""))
        limits[name] = float(value)
    return limits


def optimize(policy: Callable[..., Any], examples: Any = None, *, batch: Optional[Iterable[int]] = None,
             cuda_graphs: Optional[bool] = None, whole_graph: Optional[bool] = None, torch_compile: bool = False,
             fused_kernels: bool = False, tensorrt: bool = False, precision: Optional[str] = None,
             tolerance: Any = None,
             min_speedup: float = MIN_SPEEDUP, seed: int = 0, budget_s: float = BUDGET_S,
             say: Callable[[str], Any] = print, capture: Optional[Callable[..., Any]] = None) -> Optimized:
    """
    `policy` made faster, each switch turned on only when the outputs on `examples` pass - bit for bit for
    cuda_graphs and whole_graph, within `tolerance` for the others - and the act is `min_speedup` faster with it (the
    module's docstring says what each switch does):

        fast = optimize(policy, examples)
        fast.report["switches"]["cuda_graphs"]    # {"on": True, "modules": [...], "speedup": 1.28, ...}: GR00T N1.7
                                                  # on an L4

    policy         the function serve() calls: an observation in, its output out; with `batch`, a list of
                   observations in and a list of outputs out, one for each. What it needs done around each act,
                   untimed, its `around_act` does (the module's docstring)
    examples       observations to check the outputs on: a list (32 or more of your robot's own are best), or one
    batch          the batch sizes serve() calls a batch function with: each is checked, its graphs captured here
    cuda_graphs, whole_graph   None: tried on a PyTorch policy, not on a JAX one (JAX_GRAPHS); True: tried; False:
                   not tried
    torch_compile, fused_kernels, tensorrt   True: tried, each needing `tolerance`
    precision      "fp16", "fp32" or "fp8": tried, needing `tolerance`; None: the model's own dtype
    tolerance      the largest difference accepted from eager mode's outputs: a number, or a dict of max_abs,
                   mean_abs and cosine; refused when a switch that changes the outputs is on without it
    min_speedup    how much faster the act must be for a switch to stay on: 1.1, 10%
    seed           the random state of the first run; each run has its own from there
    budget_s       the most seconds of timed acts for one switch
    say            where each switch's line goes (print); serve() sends them to its log
    capture        for tests: a stand-in for a CUDA graph (cuda_graphs.install's), so the checks run with no GPU

    The policy's modules are changed in place, so the policy itself runs what is on; the returned Optimized calls it
    and holds the report. A JAX policy has nothing for these switches (XLA compiles its whole run already), and is
    returned as it is, its report saying so. An Optimized is returned as it is: its policy was optimized already.
    """
    if isinstance(policy, Optimized):
        return policy
    asked = check_switches(cuda_graphs=cuda_graphs, whole_graph=whole_graph, torch_compile=torch_compile,
                           fused_kernels=fused_kernels, tensorrt=tensorrt, precision=precision, tolerance=tolerance)
    limits = asked.pop("tolerance")
    on = {name: (value is not None if name == "precision" else value) for name, value in asked.items()}
    examples = _examples(examples)
    sizes = None if batch is None else sorted({int(n) for n in batch})
    report: dict = {"on": [], "switches": {}, "examples": len(examples)}

    def off_all(why: str, said: str = "nothing turned on") -> Optimized:
        """Nothing tried, and why: the policy as it is - the acts its checks played before (none, where they never
        began) and nothing put in place, said in its report."""
        report["tried"] = False
        report.setdefault("acts", 0)
        report.setdefault("captured", False)
        report.setdefault("capture_failed", None)
        for name in SWITCHES:
            report["switches"][name] = {"on": False, "why": why if on[name] or on[name] is None else "turned off"}
        if any(on[name] or on[name] is None for name in SWITCHES):
            say(f"optimize: {said} - {why}")
        return Optimized(policy, report)

    if not any(on[name] or on[name] is None for name in SWITCHES):
        return off_all("every switch is turned off")
    names = _namespace(policy)
    from . import cuda_graphs as graphs

    roots = graphs.modules_of(names) if "torch" in sys.modules else {}
    found = None
    if not roots and "jax" in sys.modules:
        from . import xla

        found = xla.find(names, policy)            # a JAX policy: the functions jax.jit made, where it holds them
    if not roots and not (found and found.jitted):
        # its beginning is what the platform's checks know it by
        why = "the policy holds no torch module"
        if found:
            why += f", and {xla.JIT_NOT_FOUND}" + (f". {xla.JIT_WHERE}" if any(on[name] for name in EXACT) else "")
        return off_all(why)
    if not examples:
        return off_all("no observation to check the outputs on: give examples=, or the policy a @sample method")
    if not roots:
        return _jax(policy, found, examples, sizes, on, asked, limits, report, off_all,
                    dict(min_speedup=min_speedup, seed=seed, budget_s=budget_s, say=say))
    on.update({name: True for name in EXACT if on[name] is None})       # a PyTorch policy: the exact two by default
    import torch

    gpu = capture is not None or torch.cuda.is_available()
    if not gpu and not any(on[name] for name in CHANGING):
        return off_all("this machine has no CUDA GPU")
    episodic = getattr(policy, "around_pass", None) is not None     # it plays its sample's acts in its episodes
    runs = _runs(examples, sizes, seed, episodic=episodic)
    report["runs"] = len(runs)
    if len(examples) < FEW:
        report["note"] = (f"checked on {len(examples)} observation{'s' if len(examples) != 1 else ''}"
                          + (", each with several random states" if len(examples) < MIN_RUNS else "")
                          + f"; {FEW} or more of your robot's own check more")
    kept_rng = _states()
    # each new shape's first call under torch's sync check before it is captured, while the checks run (cuda_graphs
    # SYNC_CHECK): a module that reads the GPU back is said where, and never captured
    synced, graphs.SYNC_CHECK = graphs.SYNC_CHECK, True
    try:
        trial = _Trial(policy, runs, budget_s, min_speedup, say, limits, _digest(examples), batched=sizes is not None,
                       episode=len(examples))
        trial.compiled, trial.names = graphs.compiled_in(names), names
        # its checks begun again from the first act where the error was the policy's first try's alone - once, at the
        # most (the module's notes)
        for again in (False, True):
            try:
                # a capture that is not torch's own (a test's) takes calls wherever they run: every one is counted
                trial.baseline(roots, graphs, None if capture is None else "")
                break
            except Exception as exc:  # noqa: BLE001 (an error with nothing turned on, the policy's or the check's)
                report["traceback"] = _traceback(exc)
                first = isinstance(exc, _Whose) and exc.kind == "first"
                if first and not again:
                    report["first_raised"] = _raised(exc)             # kept, its traceback with it
                    say(f"optimize: checks begun again from the first act - {report['first_raised']}")
                    continue
                # the acts it played: its first passes' up to the one that raised, and those played again to tell whose
                # error it was (_Trial._whose)
                report["acts"] = trial.acts
                return off_all(_raised(_Whose(exc.raised, "again") if first else exc), "not tried")
        untimed = sum(row["untimed"] for act in trial.census.acts for row in act.values())
        if untimed:
            # the calls its census counted inside captures of the policy's own and did not time (cuda_graphs.Census)
            report["untimed"] = untimed
        if trial.skip:
            report["not_compared"] = sorted(trial.skip)
        if on["cuda_graphs"] and gpu and trial.exact_why is None:
            # cuda_graphs will be tried: each switch that changes the outputs is timed under its graphs, as it will run
            trial.stack = _Stack(trial, names, graphs, capture)
        try:
            for name in CHANGING:
                if not on[name]:
                    report["switches"][name] = {"on": False, "why": "turned off"}
                else:
                    report["switches"][name] = trial.changing(name, names, graphs, asked)
        finally:
            if trial.stack is not None:
                trial.stack.close()              # its graphs let go of: cuda_graphs captures and checks its own
                trial.stack = None
        for name in EXACT:
            if not on[name]:
                report["switches"][name] = {"on": False, "why": "turned off"}
            elif not gpu:
                report["switches"][name] = trial._off(name, "this machine has no CUDA GPU")
            elif trial.reference() is not None:
                report["switches"][name] = trial._off(name, trial.reference())
            elif name == "cuda_graphs":
                report["switches"][name], trial.graphed = trial.cuda_graphs(names, graphs, capture)
            else:
                report["switches"][name] = trial.whole_graph(names, graphs, capture, set(trial.graphed))
        if trial.now_stacked:
            # a switch kept under graphs that did not stay on (its graphs no faster, or not the same): the act as it
            # runs now, timed as it is
            trial.now_ms = round(trial.turns([lambda: None])[0], 2)
        report["on"] = [name for name in SWITCHES if report["switches"][name]["on"]]
        report["act_ms"] = {"eager": trial.eager_ms, "optimized": trial.now_ms}
        # the acts its checks played, those answered on the way to one among them, and whether anything was put in
        # place on its modules - a graph captured, a switch's change made -, kept or taken out after: a process it put
        # nothing in serves as any other does, so a server that ran the checks in a process of its own may serve from it
        report["acts"], report["captured"] = trial.acts, trial.captured
        # the first capture that failed, its module and why - its process's CUDA context may serve no more, which is
        # what a server that ran the checks in a process of its own starts another for - or None
        report["capture_failed"] = trial.capture_failed
    finally:
        graphs.SYNC_CHECK = synced
        _put_states(kept_rng)
    return Optimized(policy, report)


# What a JAX policy's switches that have no counterpart in XLA say (xla.py)
# Why the exact two are not tried on a JAX policy unless turned on: on the JAX models measured, XLA's own programs left
# its command buffers about nothing to save, and a try compiles the model again for each switch - minutes. The words
# name no way of turning them on: a server that runs optimize() for its user (a platform's) may offer none; optimize()
# says the way after them (_jax)
JAX_GRAPHS = ("not tried on a JAX policy: XLA already puts most of its work in command buffers, and a try compiles "
              "the model again")
_JAX_NONE = {"torch_compile": "a JAX model: XLA compiles each jitted function whole already",
             "fused_kernels": "a JAX model: XLA fuses its kernels already",
             "tensorrt": "a JAX model: TensorRT builds torch modules, and has no counterpart for JAX"}


def apply(policy: Callable[..., Any], report: dict, *, say: Callable[[str], Any] = print,
          capture: Optional[Callable[..., Any]] = None) -> Optimized:
    """
    The switches an earlier optimize() of this policy kept that leave its outputs exactly the same, put in place again
    without its checks: in another process that serves the policy built the same way - each replica of a policy
    served by many, or a server started again - once one process checked it.

        report = optimize(policy, examples).report      # where the policy is checked, once (JSON carries it)
        apply(policy, report)                           # where it is served again: no examples run, nothing timed

    cuda_graphs goes on the modules the report names and whole_graph on the call it names, and each new shape is still
    run in eager mode once, captured, and kept only where its graph answers byte for byte as eager mode did; a JAX
    policy's jitted functions are compiled with the command-buffer options it names. The switches that change the
    outputs are left off: each is checked where it is turned on. The Optimized it returns says what is on, and why
    each other switch is not.

    WHY optimize()'s checks are not run again: they run the policy on examples and time it, which a server cannot wait
    for at each start; what stays checked is each shape a graph is captured for, at its first call, as in optimize().
    """
    switches = dict((report or {}).get("switches") or {})
    out: dict = {"on": [], "switches": {}, "applied": True}
    put: list = []
    for name in SWITCHES:
        kept = switches.get(name) or {}
        why = ("turned off" if not kept.get("on")
               else "it changes the outputs: optimize() turns it on where it checks it")
        out["switches"][name] = {"on": False, "why": why}
    wanted = [name for name in EXACT if (switches.get(name) or {}).get("on")]
    if not wanted:
        return Optimized(policy, out)
    names = _namespace(policy)
    options = next((switches[name].get("xla_options") for name in reversed(wanted)
                    if switches[name].get("xla_options")), None)
    if options is not None:
        from . import xla

        found = xla.find(names, policy)
        if not found.jitted:
            for name in wanted:
                out["switches"][name] = {"on": False, "why": xla.JIT_NOT_FOUND}
            return Optimized(policy, out)
        try:
            put = [xla.Buffered(place.value, options) for place in found.jitted]
        except xla.JitConfigurationUnavailable as exc:
            for name in wanted:
                out["switches"][name] = {"on": False, "why": str(exc)}
            return Optimized(policy, out)
        for place, buffered in zip(found.jitted, put):
            place.set(buffered)
        for name in wanted:
            out["switches"][name] = {"on": True, "xla_options": dict(switches[name].get("xla_options") or options)}
    else:
        import torch

        from . import cuda_graphs as graphs

        gpu = capture is not None or torch.cuda.is_available()
        for name in wanted:                                   # cuda_graphs before whole_graph, as optimize() puts them
            whole = name == "whole_graph"
            named = switches[name].get("call") if whole else switches[name].get("modules")
            paths = ([named] if named else []) if whole else list(named or [])
            own = in_front.there()
            installed = graphs.install(names, paths, say=say, capture=capture, whole=whole) if paths and gpu else {}
            put += [one for one in installed.values() if one not in own]         # its author's stay (take_out)
            if installed:
                out["switches"][name] = {"on": True, **({"call": paths[0]} if whole else {"modules": list(installed)})}
            else:
                why = ("the report names nothing to graph" if not paths else "this machine has no CUDA GPU" if not gpu
                       else "nothing it names could be graphed here")
                out["switches"][name] = {"on": False, "why": why}
    out["on"] = [name for name in SWITCHES if out["switches"][name]["on"]]
    if out["on"]:
        say(f"optimize: {', '.join(out['on'])} on, as an earlier check kept them")
    return Optimized(policy, out, put)


def _raised(exc: Exception) -> str:
    """What a first pass raised with nothing turned on, said: the policy raised on an observation, or - its acts
    answered when played again with nothing of the check's on (_Whose) - the check's timing did (TIMING_RAISED), the
    policy did only while it was timed (TIMED_RAISED) or on its first try alone (FIRST_RAISED; FIRST_AGAIN, its checks
    begun again once already); then what was raised (_said) and where (cuda_graphs._raised_at); after an error of its
    first try alone, what to change (FIRST_FIX)."""
    from .cuda_graphs import _raised_at

    fix = ""
    if isinstance(exc, _Whose):
        why, fix, exc = _WHOSE[exc.kind], f"; {FIRST_FIX}" if exc.kind in ("first", "again") else "", exc.raised
    else:
        why = "the policy raised on an observation with nothing turned on"
    at = _raised_at(exc)
    return f"{why}: {_said(exc)}" + (f" at {at}" if at else "") + fix


def _traceback(exc: BaseException) -> str:
    """The whole traceback of what the first pass raised (`exc`, or the error a _Whose holds), as Python prints it."""
    import traceback

    exc = exc.raised if isinstance(exc, _Whose) else exc
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


# Each _Whose's kind, as its reason says it (_raised)
_WHOSE = {"timing": TIMING_RAISED, "timed": TIMED_RAISED, "first": FIRST_RAISED, "again": FIRST_AGAIN}


class _Whose(Exception):
    """What a first pass raised (`raised`) where its acts, played again with nothing of the check's on, passed - and
    whose it was (`kind`, _Trial._whose): "timing", the check's own timing's (cuda_graphs.Census.raised: what it
    raised); "timed", the policy's only while it is timed; "first", the policy's on its first try alone - "again"
    where it is so once its checks were begun again for that (optimize)."""

    def __init__(self, raised: BaseException, kind: str) -> None:
        super().__init__(str(raised))
        self.raised, self.kind = raised, kind


def _said(exc: BaseException, most: int = 160) -> str:
    """What was raised, as a reason of a switch says it: its class and its message on one line, cut where a word ends at
    `most` characters (cuda_graphs._error) - the policy's own code here, in cfg_parallel's and pipeline_parallel's
    trials, and what put a switch in place; the status of a policy whose CUDA graphs are off says it, as it says a
    capture's, and its log's line of each switch."""
    from .cuda_graphs import _error

    return _error(exc, most)


def _jax(policy, found, examples: list, sizes, on: dict, asked: dict, limits, report: dict, off_all,
         options: dict) -> Optimized:
    """optimize() for a JAX policy: each switch's counterpart in XLA (xla.py), judged as a torch switch is."""
    from . import xla

    say = options["say"]
    gpu = xla.gpu()

    def off(name: str, why: str) -> dict:
        say(f"optimize: {name} off - {why}")
        return {"on": False, "why": why}

    for name in ("tensorrt", "fused_kernels", "torch_compile"):
        report["switches"][name] = off(name, _JAX_NONE[name]) if on[name] else {"on": False, "why": "turned off"}
    for name in EXACT:
        if not gpu and on[name] is not False:
            report["switches"][name] = off(name, "JAX runs on no GPU here")
            on[name] = False
        elif on[name] is None:                   # not asked for: left off, and said why (JAX_GRAPHS) and how to
            say(f"optimize: {name} off - {JAX_GRAPHS}; turn it on to try it: {name}=True, "
                f"sequence serve --{name.replace('_', '-')}")
            report["switches"][name] = {"on": False, "why": JAX_GRAPHS}
            on[name] = False
    cast = on["precision"] and asked["precision"] != "fp8"
    if on["precision"] and not cast:
        report["switches"]["precision"] = off("precision", "a JAX model: fp8 needs scaled multiplies its own code "
                                              "would make; precision=\"fp16\" changes its dtype alone")
    elif not on["precision"]:
        report["switches"]["precision"] = {"on": False, "why": "turned off"}
    graphs = [name for name in EXACT if on[name]]
    if not cast and not graphs:
        for name in EXACT:
            report["switches"].setdefault(name, {"on": False, "why": "turned off"})
        # nothing played, nothing put in place
        report["acts"], report["captured"], report["capture_failed"] = 0, False, None
        return Optimized(policy, report)
    episodic = getattr(policy, "around_pass", None) is not None     # it plays its sample's acts in its episodes
    runs = _runs(examples, sizes, options["seed"], episodic=episodic)
    report["runs"] = len(runs)
    if len(examples) < FEW:
        report["note"] = (f"checked on {len(examples)} observation{'s' if len(examples) != 1 else ''}"
                          + (", each with several random states" if len(examples) < MIN_RUNS else "")
                          + f"; {FEW} or more of your robot's own check more")
    kept = _states()
    trial = _Trial(policy, runs, options["budget_s"], options["min_speedup"], say, limits, _digest(examples),
                   seed_with=found.seed, batched=sizes is not None, episode=len(examples))
    try:
        try:
            trial.baseline(None, None)
        except Exception as exc:  # noqa: BLE001 (the policy's own error, with nothing turned on: nothing was tried)
            report["acts"] = trial.acts                    # what it played, up to the act that raised
            report["traceback"] = _traceback(exc)
            return off_all(_raised(exc), "not tried")
        if trial.skip:
            report["not_compared"] = sorted(trial.skip)
        if cast:
            report["switches"]["precision"] = trial.jax_precision(found, asked["precision"])
        for name in ("cuda_graphs", "whole_graph"):
            options = xla.GRAPHS if name == "cuda_graphs" else xla.whole()
            if name not in graphs:
                report["switches"].setdefault(name, {"on": False, "why": "turned off"})
            elif trial.reference() is not None:
                report["switches"][name] = trial._off(name, trial.reference())
            elif options is None:
                report["switches"][name] = trial._off(name, "no way of naming loops puts one in a command buffer with "
                                                            "this version of XLA")
            else:
                report["switches"][name] = trial.jax_graphs(name, found, options)
        report["on"] = [name for name in SWITCHES if report["switches"][name]["on"]]
        report["act_ms"] = {"eager": trial.eager_ms, "optimized": trial.now_ms}
        report["acts"], report["captured"] = trial.acts, trial.captured     # as a torch policy's report says them
        report["capture_failed"] = None                                     # XLA's own compile: no capture of torch's
    finally:
        found.put_back_keys()
        _put_states(kept)
    return Optimized(policy, report)


class _Apart(Exception):
    """An act's outputs, as a switch that keeps them exactly was timed, that are not those it was checked to give at
    that place of the sample (_Trial._rounds): the switch is off, said why (_Trial.verdict)."""


class _Runs:
    """How one module the act spends its time in runs now: itself, or its float16 copy (`half`), by its own forward or
    by an engine (compiled, or built by TensorRT)."""

    def __init__(self, target, module=None, half: bool = False, engine=None, dtype=None, to=None) -> None:
        self.target, self.module, self.half, self.engine = target, module or target, half, engine
        self.dtype, self.to = dtype, to          # with a copy in another dtype (`half`): the module's, the copy's

    def but(self, **changed) -> "_Runs":
        fields = dict(target=self.target, module=self.module, half=self.half, engine=self.engine, dtype=self.dtype,
                      to=self.to)
        fields.update(changed)
        return _Runs(**fields)

    def forward(self) -> Optional[Callable]:
        """What the target's forward is: None for its class's own."""
        from .compiled import cast_around

        if not self.half and self.engine is None:
            return None
        run = self.engine if self.engine is not None else self.module
        return cast_around(run, self.dtype, self.to) if self.half else run


class _Trial:
    """The checks of one optimize(): the eager outputs every switch is held to, and each switch's check and timing."""

    def __init__(self, policy, runs: list[_Run], budget_s: float, min_speedup: float, say, limits, key: str,
                 seed_with: Optional[Callable[[int], Any]] = None, *, batched: bool = False, episode: int = 1) -> None:
        self.policy, self.runs, self.budget_s, self.min_speedup, self.say = policy, runs, budget_s, min_speedup, say
        # what the policy has around its act (the module's notes): given a run's item, it gives what the call takes
        self.around: Callable[[Any], Any] = getattr(policy, "around_act", None) or contextlib.nullcontext
        # what each pass over the runs is played in, for a policy that keeps its episodes (the module's notes); None for
        # any other, each of whose runs is its own
        self.around_pass: Optional[Callable[[], Any]] = getattr(policy, "around_pass", None)
        self.batched = batched                   # a run's item is a batch, a list of its acts
        self.episode = max(1, episode)           # the runs one playing of the sample takes: its examples, one an act
        self.acts = 0                            # the acts the checks played, those on the way to one among them
        self.captured = False                    # anything put in place on its modules: a graph, a switch's change
        self.capture_failed: Optional[str] = None   # the first capture that failed: its module and why (_note_failed)
        self.limits, self.key, self.seed_with = limits, key, seed_with     # seed_with: a JAX policy's keys, each run
        self.takes_seed = _takes_seed(policy)    # a policy that takes seed=: given each run's, its noise from it
        self.eager: list = []
        self.skip: set = set()                   # values that change from run to run with the same random state
        self.exact_why: Optional[str] = None     # why no exact switch can be checked, when none can
        self.census = self.calls = None
        self.compiled: dict = {}                 # what the policy compiled itself (cuda_graphs.compiled_in)
        self.eager_ms: Optional[float] = None    # the act's median time in eager mode, and with what is on now
        self.now_ms: Optional[float] = None
        self.now_stacked = False                 # now_ms was timed under a _Stack's graphs, which are not on (yet)
        self.changed: list[str] = []             # the switches kept that change the outputs
        self.runs_of: dict = {}                  # each target module's path: how it runs (_Runs)
        self.engines: set = set()                # the targets TensorRT runs
        self.graphed: list = []                  # the modules cuda_graphs kept
        self.stack: Optional[_Stack] = None      # the graphs a switch that changes the outputs is timed under, if any
        self._reference: Optional[list] = None
        self._reference_why: Any = False
        self.names: dict = {}                    # what the policy's modules are reached from, by name
        self._moved: Optional[dict] = None       # what `moved` says, once it was asked
        self.queued = False                      # whether a pass has acts played from a queue that one before filled

    # ── running ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def play(self, run: _Run, counted: Callable[[], Any] = contextlib.nullcontext) -> tuple[Any, float]:
        """The policy on one run: its output, as the robot would get it, and the act's milliseconds - what it has
        around its act neither timed nor `counted` (a context the act alone runs in)."""
        from .owned import own

        # each call its own observation: a policy may write into it, and into its bytes, which copy.deepcopy keeps - the
        # runs compared would not all be of one observation
        item = own(run.item)
        _seed_all(run.seed)
        if self.seed_with is not None:
            self.seed_with(run.seed)
        kwargs = {}
        if self.takes_seed:                       # a batch function's acts each their own seed, from the run's
            kwargs["seed"] = [run.seed * 1000 + j for j in range(len(item))] if isinstance(item, list) else run.seed
        with self.around(item) as handed, counted():
            # its acts counted as it is called, one that raises too: each of a batch's, and those its episode answered
            # on the way to it (its around_act's `earlier`)
            self.acts += (len(item) if self.batched else 1) + (int(getattr(handed, "earlier", 0) or 0)
                                                                  if self.around_pass is not None else 0)
            started = time.perf_counter()
            out = _host(self.policy(handed, **kwargs))  # copied off the GPU, so its time is in the act's
            took = (time.perf_counter() - started) * 1e3
        return out, took

    def passing(self):
        """A pass over runs played in their order: in the policy's `around_pass` where it has one - each act going on in
        the episode the act before it was answered in (the module's notes) -, else as each run is played alone."""
        return self.around_pass() if self.around_pass is not None else contextlib.nullcontext()

    def baseline(self, roots: dict, graphs, gpu: Optional[str] = None) -> None:
        """Its modules' calls counted on every run (`gpu`: as Census takes it); then eager mode's outputs on every run,
        with nothing of the check's on, and every run again - the counted pass, where it gave those outputs bit for
        bit, else a pass of its own with nothing of the check's on: a value that changed is a measurement of the run,
        left out of every comparison, unless it is an array - then no exact switch can be checked. With no torch module
        (`roots` None: a JAX model), nothing is counted, and every run is played again.
        WHY the counted pass's outputs are not eager mode's: its hooks are on every module, and a model may run
        otherwise while anything hooks them. WHY they stand for every run again where they are eager mode's bit for
        bit: the hooks changed nothing of them, and the same random state gave the same outputs twice (the module's
        notes)."""
        counted: Optional[list] = None               # the counted pass's outputs, a run's each; None where none was
        if roots is not None:
            counted = self._count(roots, graphs, gpu)
            self.calls = graphs.Calls(roots, gpu=gpu)
            with self.passing():                     # its first two runs: the sample's first acts, in their order
                for run in self.runs[:2]:
                    self.play(run, self.calls.run)
            ran = self.calls.ran(self.compiled)
            if ran != self.compiled:                 # compiled, and called as it is written: counted, as any other is
                self.compiled = ran
                counted = self._count(roots, graphs, gpu)
            self._model_runs()
        # eager mode's outputs, what every switch is held to: a pass of their own, with nothing of the check's on (the
        # module's notes); a pass begun again (optimize) takes none of them from the pass before it
        with self.passing():
            self.eager = [self.play(run)[0] for run in self.runs]
        # every run again: the counted pass, where it gave these outputs bit for bit, nothing varies - else a pass of
        # its own, with nothing of the check's on, held to them (the module's notes)
        varying: set = set()
        if counted is None or not all(_same(again, first) for again, first in zip(counted, self.eager)):
            with self.passing():
                for run, first in zip(self.runs, self.eager):
                    varying |= _varying(first, self.play(run)[0])
        arrays = sorted(path for path in varying if path.startswith("array:"))
        self.skip = {path.split(":", 1)[1] for path in varying if path.startswith("scalar:")}
        if arrays:
            leaf = arrays[0].split(":", 1)[1] or "its output"
            self.exact_why = (f"its outputs ({leaf}) differ from one eager run to the next with the same random state, "
                              "so no switch can be shown to keep them exactly")

    def _count(self, roots: dict, graphs, gpu: Optional[str]) -> list:
        """A pass over the runs with its modules' calls counted (`census`): each run's outputs, under its hooks - eager
        mode's only where they are so bit for bit (baseline). What it raises is said to be whose it is (_whose)."""
        self.census = graphs.Census(roots, gpu=gpu, compiled=self.compiled)
        counted: list = []
        played, failed = 0, None
        try:
            with self.passing():
                for run in self.runs:
                    played += 1
                    counted.append(self.play(run, self.census.act)[0])
        except Exception as exc:  # noqa: BLE001 (whose it is, the policy's or the check's: _whose)
            failed = exc
        finally:
            self.census.close()
        if failed is not None:
            raise self._whose(failed, self.runs[:played], roots, graphs, gpu)
        return counted

    def _whose(self, exc: Exception, runs: list, roots: dict, graphs, gpu: Optional[str]) -> Exception:
        """Whose error the first pass raised (`exc`, as it played `runs` with the policy's modules timed; `roots`,
        `graphs` and `gpu` as baseline takes them): the policy's where those runs, played again with nothing of the
        check's on, raise again - what they raise then. Where they pass (_Whose): the check's own timing's where one of
        the census's own CUDA calls raised; else they are played once more, timed by a census of their own - raising
        again, the check's own timing's where one of that census's own CUDA calls raised (what that raised), else the
        policy's only while it is timed; answering, the policy's on its first try alone (the module's notes)."""
        try:
            with self.passing():
                for run in runs:
                    self.play(run)
        except Exception as again:  # noqa: BLE001 (the policy's own error: it raised with nothing of the check's on)
            return again
        if self.census.raised is not None:
            return _Whose(exc, "timing")
        census = graphs.Census(roots, gpu=gpu, compiled=self.compiled)
        try:
            with self.passing():
                for run in runs:
                    self.play(run, census.act)
        except Exception:  # noqa: BLE001 (raised again with the check's timing on: the check's part in it)
            if census.raised is not None:        # its own timing raised this time: what it raised, not the first pass's
                return _Whose(census.raised, "timing")
            return _Whose(exc, "timed")
        finally:
            census.close()
        return _Whose(exc, "first")

    def _model_runs(self) -> None:
        """The runs whose act called no module of the model - answered from what an earlier act of its episode left,
        a queue it filled - neither counted for the candidates nor timed: a module the model calls only in the acts
        that run it is a candidate there, and an act that runs none of it is no measure of a switch. Their outputs are
        still compared. Nothing changes where every run called the model, or none did.
        WHY: each run plays its act after the acts its episode makes before it (the examples' `calls`), so such an act
        can be one that runs no model, where each act alone in an episode once ran it."""
        acts = self.census.acts
        ran = [bool(act) for act in acts]
        if len(ran) != len(self.runs) or all(ran) or not any(ran):
            return
        self.queued = True
        self.census.acts = [act for act in acts if act]
        timed = [run._replace(timed=run.timed and r) for run, r in zip(self.runs, ran)]
        if any(run.timed for run in timed):          # a timed run that ran the model is left to time on
            self.runs = timed

    def reference(self) -> Optional[str]:
        """Why the exact switches cannot be checked, or None: then `_reference` holds the outputs they are held to,
        eager mode's or, with switches that change them on, those of what runs now (seen to repeat)."""
        if self._reference_why is not False:
            return self._reference_why
        self._reference_why = self.exact_why
        if self.exact_why is None:
            self._reference = self.eager
            if self.changed:
                with self.passing():
                    first = [self.play(run)[0] for run in self.runs]
                with self.passing():
                    for run, want in zip(self.runs, first):
                        if not _same(self.play(run)[0], want, self.skip):
                            self._reference_why = (f"with {' and '.join(self.changed)} on, its outputs differ from one "
                                                   "run to the next with the same random state, so no graph can be "
                                                   "shown to keep them exactly")
                            break
                self._reference = first
        return self._reference_why

    def check(self, toggle: Callable[[bool], Any], exact: bool) -> tuple[Optional[str], Optional[dict]]:
        """Every run with the switch on, its outputs against what they are held to - bit for bit (`exact`), or eager
        mode's within the tolerance: (why they do not pass, or None; the largest differences found). A policy whose
        own code raises with the switch on refuses it."""
        toggle(True)
        self.captured = True                     # the switch is in place from here: its graphs captured as it runs
        held = self._reference if exact else self.eager
        worst: dict = {}
        with self.passing():                     # every run, in their order: an early verdict ends the pass with it
            for i, (run, want) in enumerate(zip(self.runs, held)):
                try:
                    got = self.play(run)[0]
                except Exception as exc:  # noqa: BLE001 (its own code refused the switch: the switch is taken out)
                    return f"the policy raised with it on: {_said(exc)}", None
                where = f"on run {i + 1} of {len(self.runs)}"
                if exact:
                    if not _same(got, want, self.skip):
                        before = "eager mode" if not self.changed else "what ran before it"
                        return f"its outputs differed from {before}'s {where}{_largest(want, got, self.skip)}", None
                    continue
                found = differences(want, got, self.skip)
                if found is None:
                    return f"its outputs were not shaped as eager mode's {where}", None
                for name, value in found.items():
                    worst[name] = (min(worst.get(name, 1.0), value) if name == "cosine"
                                   else max(worst.get(name, 0.0), value))
                for name, limit in self.limits.items():
                    value = found[name]
                    if (value < limit) if name == "cosine" else (value > limit):
                        return (f"its {name} from eager mode's was {value:.3g} {where}, past the {limit:g} of the "
                                "tolerance"), _rounded(worst)
        return None, _rounded(worst) if worst else None

    def timed(self, toggle: Callable[[bool], Any], exact: bool = False) -> tuple[float, float]:
        """The act's median milliseconds without the switch and with it, timed in turns on the timed runs until it is
        seen that the switch is not to be kept (_hopeless) - for a switch that keeps the outputs exactly (`exact`), each
        act's outputs held to what they were checked against (turns' `held`)."""
        before, after = self.turns([lambda: toggle(False), lambda: toggle(True)],
                                   held=self._reference if exact else None, until=self._hopeless)
        return before, after

    def _hopeless(self, times: list) -> bool:
        """Whether no act timed with a switch (the second of `times`) was min_speedup faster than any without it (the
        first): their medians will not be."""
        before, after = times
        return max(before) < self.min_speedup * min(after)

    def turns(self, arms: list, held: Optional[list] = None,
              until: Callable[[list], bool] = lambda times: False) -> list[float]:
        """The act's median milliseconds with each of `arms` in place - each a callable that puts its own in place -
        timed in turns on the timed runs, so that a machine that slows or speeds up slows or speeds up each alike: a
        policy that keeps its episodes in rounds (_rounds), any other an act at a time, each arm on the same run.
        `held`: each run's outputs as the switch timed keeps them exactly (its reference), which the rounds hold every
        act's outputs to; None for one that changes them, or a time with no switch to judge. `until`: whether the times
        so far, each arm's, are enough - asked once each arm was timed three times, and on an act of each of the
        sample's shapes (_shape)."""
        runs = [run for run in self.runs if run.timed]
        if self.around_pass is not None and any(run.timed for run in self.runs[:self.episode]):
            return self._rounds(arms, held, until)
        shapes = [_shape(run.item) for run in runs]
        each = 1 + max(map(shapes.index, shapes))              # the turns an act of every shape was timed in
        times: list = [[] for _ in arms]
        started = time.perf_counter()
        for k in range(TIMED):
            if k >= 3 and (time.perf_counter() - started > self.budget_s or k >= each and until(times)):
                break
            run = runs[k % len(runs)]
            for arm, got in zip(arms, times):
                arm()                                  # its own switches in place, then one act timed with them
                got.append(self.play(run)[1])
        return [statistics.median(got) for got in times]

    def _rounds(self, arms: list, held: Optional[list], until: Callable[[list], bool]) -> list[float]:
        """turns() for a policy that keeps its episodes: rounds, each the sample's acts (the runs of one playing of it,
        each with its own seed) in their order in one episode, each timed act timed where it comes. For a switch that
        keeps the outputs exactly (`held`), the arms take the timed acts in turn, the next arm first each round, so that
        over as many rounds as there are arms each act is timed with each one - and every act's outputs, whichever arm,
        are what they were checked to be at that place (`held`): one that is not ends its timing at once, the switch off
        (_Apart), as its episode's state would part from what the other arm is timed on. For one that changes them,
        each arm plays the round's episode whole in turn, so that no episode is played part with it and part without.
        The budget is read at a round's end alone: no round begun past it once three are timed and each arm at least
        three times, and none once each arm is timed TIMED times or, each act timed with each arm, `until` says so. An
        act that is not timed (_model_runs: answered from a queue) is played in its place, untimed, with its own seed,
        so each act's state is the one it was checked in.
        WHY the arms in turn within one episode: it times each arm as often as two episodes an arm would at half the
        acts, and a machine that slows or speeds up does so for both arms alike, act by act."""
        lineup = list(enumerate(self.runs[:self.episode]))      # the sample's acts in their order, each its place
        times: list = [[] for _ in arms]
        started = time.perf_counter()
        rounds = 0
        while True:
            if held is None and len(arms) > 1:
                for arm, got in zip(arms, times):     # each arm a whole episode of its own, in turn
                    arm()
                    with self.passing():
                        for _, run in lineup:
                            took = self.play(run)[1]
                            if run.timed:
                                got.append(took)
            else:
                with self.passing():                   # the round's one episode, ended with it
                    timed = 0
                    for k, run in lineup:
                        if not run.timed:
                            self.play(run)             # its state's, untimed
                            continue
                        arm = (timed + rounds) % len(arms)
                        timed += 1
                        arms[arm]()                    # its own switches in place, then this act timed with them
                        out, took = self.play(run)
                        times[arm].append(took)
                        if held is not None and not _same(out, held[k], self.skip):
                            before = "eager mode" if not self.changed else "what ran before it"
                            raise _Apart(f"its outputs differed from {before}'s at act {k + 1} of the sample as it "
                                         f"was timed, on and off in turn in one episode"
                                         f"{_largest(held[k], out, self.skip)}")
            rounds += 1
            least = min(len(got) for got in times)
            if rounds >= 3 and least >= 3 and (least >= TIMED or time.perf_counter() - started > self.budget_s):
                break
            if rounds % len(arms) == 0 and least >= 3 and until(times):
                break
        return [statistics.median(got) for got in times]

    def verdict(self, name: str, toggle: Callable[[bool], Any], detail: dict, said: Any, *, exact: bool = True,
                kept: Callable[[], Optional[str]] = lambda: None, stack: Optional["_Stack"] = None) -> dict:
        """A switch already in place, checked and timed: on, with its times; or off, with why. `kept`, once its outputs
        passed: why it is not in place after all (a graph that kept no shape), or None. `stack`: the graphs it is timed
        under in both turns (_Stack), or None to time it as it is; its outputs are checked without them either way."""
        why, worst = self.check(toggle, exact)
        if worst:
            detail = {**detail, "differences": worst}
        why = why or kept()
        if why is not None:
            toggle(False)
            return self._off(name, why, detail)
        try:
            before, after = self.timed(toggle, exact) if stack is None else stack.timed(toggle)
        except _Apart as apart:                    # an act's outputs parted from its check's as it was timed
            toggle(False)
            return self._off(name, str(apart), detail)
        speedup = before / after if after > 0 else math.inf
        times = {"act_ms": {"before": round(before, 2), "after": round(after, 2)}, "speedup": round(speedup, 2)}
        act = f"act {before:.1f} → {after:.1f} ms"
        if stack is not None:                      # its times are under the graphs: the report and its line say so
            times["timed_with"] = "cuda_graphs"
            act += " with cuda_graphs on in both"
        if speedup < self.min_speedup:
            toggle(False)
            faster = round((speedup - 1) * 100)
            needs = round((self.min_speedup - 1) * 100)
            return self._off(name, f"{faster}% faster ({act}), under the {needs}% it needs" if faster > 0
                             else f"no faster with it ({act})", {**detail, **times})
        toggle(True)                               # its timing may have ended on a turn without it (_rounds)
        if self.eager_ms is None and stack is None:      # under graphs, `before` is not eager mode's (_Stack times it)
            self.eager_ms = round(before, 2)
        self.now_ms = round(after, 2)
        self.now_stacked = stack is not None
        said = said() if callable(said) else said
        held = "the same outputs, bit for bit," if exact else "its outputs within the tolerance"
        found = detail.get("differences")         # a switch that changes them: its largest differences, on its line too
        largest = f" (largest differences: {', '.join(f'{k} {v:g}' for k, v in found.items())})" if found else ""
        self.say(f"optimize: {name} on - {said}: {held} on {len(self.runs)} runs{largest}; {act}")
        return {"on": True, **detail, **times, "checked": len(self.runs)}

    def _note_failed(self, installed: dict) -> None:
        """The first capture that failed among `installed` ({path: Graphed}) - its "failed" or "dropped" shape -, kept
        as the report's capture_failed where none was before: its module and why. A shape never captured - refused
        before its capture, a read of the GPU back among them - is no failure of one: its process is as clean as
        before."""
        if self.capture_failed is not None:
            return
        from .cuda_graphs import WHY_EAGER

        for path, graphed in installed.items():
            for kind, error in graphed.report()["eager"]:
                if kind in ("failed", "dropped"):
                    self.capture_failed = f"{path}: {WHY_EAGER[kind].format(error)}"
                    return

    def _off(self, name: str, why: str, detail: Optional[dict] = None) -> dict:
        self.say(f"optimize: {name} off - {why}")
        return {"on": False, "why": why, **(detail or {})}

    # ── the switches that change the outputs ────────────────────────────────────────────────────────────────────────
    def targets(self, names: dict, graphs) -> dict:
        """The modules the act spends its time in, by path: those called more than once a run (the census'
        candidates), or else the outermost it calls."""
        if not self.runs_of:
            rows = self.census.candidates(most=None) or self.census.called()
            for row in rows:
                try:
                    module, method = graphs._target(names, row["path"])
                except (LookupError, TypeError):
                    continue
                if method == "forward":
                    self.runs_of[row["path"]] = _Runs(module)
        return self.runs_of

    def changing(self, name: str, names: dict, graphs, asked: dict) -> dict:
        """One switch that changes the outputs, tried on the target modules: its verdict."""
        targets = self.targets(names, graphs)
        if not targets:
            return self._off(name, "no module of the policy runs with one shape a run to apply it to")
        try:
            if name == "precision":
                found = self._precision(asked["precision"])
            elif name == "tensorrt":
                found = self._tensorrt()
            elif name == "fused_kernels":
                found = self._fused()
            else:
                found = self._compiled()
        except Exception as exc:  # noqa: BLE001 (a switch that cannot be put in place is off, said why)
            return self._off(name, f"it could not be put in place: {_said(exc, 200)}")
        if isinstance(found, str):
            return self._off(name, found)
        self.captured = True                      # its change made - compiled, built, copied -, kept or taken out after
        patches, after, detail, said = found
        from . import fused

        def toggle(on: bool) -> None:
            (fused.reapply if on else fused.uninstall)(patches)

        stack = self.stack if self.stack is not None and self.stack.paths else None
        result = self.verdict(name, toggle, detail, said, exact=False, stack=stack)
        if stack is not None:
            stack.settle(result["on"])            # what runs from now on: what was timed with the switch, or without it
        if result["on"]:
            self.runs_of.update(after)
            self.changed.append(name if name != "precision" else f"precision={asked['precision']!r}")
            if name == "tensorrt":
                self.engines |= set(after)
        else:
            fused.uninstall(patches)
        return result

    def _forward_patches(self, after: dict) -> list:
        """The patches putting each target's new way of running in front of its forward."""
        from .fused import _ABSENT, Patch

        patches = []
        for path, runs in after.items():
            target = runs.target
            patches.append(Patch(target, "forward", runs.forward(), vars(target).get("forward", _ABSENT), path))
        return patches

    def _precision(self, precision: str):
        import torch

        from . import compiled, fp8

        if precision in ("fp16", "fp32"):
            to = torch.float16 if precision == "fp16" else torch.float32
            after, already = {}, []
            for path, runs in self.runs_of.items():
                dtype = next((p.dtype for p in runs.module.parameters() if p.is_floating_point()), None)
                if dtype == to:
                    already.append(path)
                    continue
                after[path] = runs.but(module=compiled.dtype_copy(runs.module, to), half=True, dtype=dtype, to=to)
            if not after:
                return f"the modules run in {str(to).replace('torch.', '')} already"
            return self._forward_patches(after), after, {"precision": precision, "modules": list(after)}, \
                f"{', '.join(after)} in {str(to).replace('torch.', '')}"
        why = fp8.unsupported()
        if why is not None:
            return why
        patches = fp8.install(self._held(self.runs_of), calibrate=self._calibrate, key=self.key, say=self.say)
        fp8.uninstall(patches)                    # in place again by the verdict's toggle
        if not patches:
            return "no linear layer of its modules keeps its outputs close in fp8, or none can run in it"
        return patches, {}, {"precision": "fp8", "layers": len(patches)}, f"{len(patches)} linear layers in fp8"

    def _tensorrt(self):
        from . import compiled

        inputs = self._inputs()
        after, whys = {}, []
        for path, runs in self.runs_of.items():
            if path not in inputs:
                whys.append(f"{path} was not called")
                continue
            args, kwargs = inputs[path]
            if runs.half:
                args, kwargs = _to_dtype(args, runs.to), _to_dtype(kwargs, runs.to)
            try:
                engine = compiled.tensorrt(runs.module, args, kwargs, say=self.say)
            except Exception as exc:  # noqa: BLE001 (a module TensorRT cannot build is left as it runs)
                whys.append(f"{path}: {_said(exc)}")
                continue
            after[path] = runs.but(engine=engine)
        if not after:
            return "; ".join(whys) or "no module could be built"
        return self._forward_patches(after), after, {"modules": list(after)}, f"{', '.join(after)} in TensorRT"

    def _fused(self):
        from . import fused

        running = {path: runs for path, runs in self.runs_of.items() if path not in self.engines}
        if not running:
            return "the modules run in TensorRT, whose engines take no other kernel"
        patches = fused.install(self._held(running), say=lambda line: None)
        fused.uninstall(patches)                  # in place again by the verdict's toggle
        if not patches:
            return "no norm, gated activation or rotary embedding of its modules is one the fused kernels compute alike"
        return patches, {}, {"replaced": [patch.what for patch in patches]}, f"{len(patches)} replaced"

    def _compiled(self):
        from . import compiled

        after = {path: runs.but(engine=compiled.torch_compile(runs.module))
                 for path, runs in self.runs_of.items() if path not in self.engines}
        if not after:
            return "the modules run in TensorRT already"
        return self._forward_patches(after), after, {"modules": list(after)}, f"{', '.join(after)} compiled"

    def _held(self, runs_of: dict):
        """The modules that run, together under one module (each by its path), for fused and fp8 to walk once."""
        import torch

        return torch.nn.ModuleDict({path.replace(".", "/") or "model": runs.module for path, runs in runs_of.items()})

    def _calibrate(self) -> None:
        with self.passing():
            for run in self.runs:
                self.play(run)

    def _inputs(self) -> dict:
        """Each target module's inputs on one run, as it got them: (args, kwargs) copied, for TensorRT to build on."""
        from .cuda_graphs import _static

        found: dict = {}
        hooks = []
        for path, runs in self.runs_of.items():
            def hook(module, args, kwargs, path=path):
                found.setdefault(path, (_static(tuple(args)), _static(dict(kwargs))))
            hooks.append(runs.target.register_forward_pre_hook(hook, with_kwargs=True))
        try:
            self.play(self.runs[0])
        finally:
            for hook in hooks:
                hook.remove()
        return found

    # ── a JAX policy's ──────────────────────────────────────────────────────────────────────────────────────────────
    def jax_graphs(self, name: str, found, options: dict) -> dict:
        """Each jitted function compiled with XLA `options` added to its defaults, in place of what runs now: kept
        when the outputs stay the same and the act is faster."""
        from . import xla

        before = [place.get() for place in found.jitted]
        try:
            after = [xla.Buffered(place.value, options) for place in found.jitted]
        except xla.JitConfigurationUnavailable as exc:
            return self._off(name, str(exc))

        def toggle(on: bool) -> None:
            for place, old, new in zip(found.jitted, before, after):
                place.set(new if on else old)

        said = "XLA command buffers " + ("with its loops in them, " if "xla_gpu_enable_command_buffer" in options
                                         else "") + "down to graphs of one operation"
        result = self.verdict(name, toggle, {"xla_options": dict(options)}, said)
        if not result["on"]:
            toggle(False)
        return result

    def jax_precision(self, found, precision: str) -> dict:
        """The parameter trees its jitted functions close over, cast to `precision`'s dtype: kept within the
        tolerance and faster."""
        from . import xla

        if not found.trees:
            return self._off("precision", "no parameter tree was found beside its jitted functions")
        import jax.numpy as jnp

        dtype = jnp.float16 if precision == "fp16" else jnp.float32
        cast = [xla.cast(place.value, dtype) for place in found.trees]

        def toggle(on: bool) -> None:
            for place, new in zip(found.trees, cast):
                place.set(new if on else place.value)

        result = self.verdict("precision", toggle, {"precision": precision, "trees": len(cast)},
                              f"its parameters in {jnp.dtype(dtype).name}", exact=False)
        if result["on"]:
            self.changed.append(f"precision={precision!r}")
        else:
            toggle(False)
        return result

    # ── the switches that keep the outputs exactly ──────────────────────────────────────────────────────────────────
    def moved(self) -> dict[str, Optional[str]]:
        """The path of each call that a graph may be put in front of: None, or why none is - it reads what it is not
        given, and that is somewhere else at the next act, or in the next episode (outside.Look). Looked at once, in
        eager mode, before a graph is on: two robots' acts, two each; and where those showed it, a third's, as what they
        made may be there for good (a table, made once)."""
        if self._moved is None:
            from .outside import Look

            rows = [*self.census.candidates(most=None), *self.calls.outermost(most=LOOKED)]
            paths = [path for path in dict.fromkeys(row["path"] for row in rows)
                     if path not in self.calls.compiled and not self.calls.replays(path)]     # none is tried of either
            look, robots = Look(self.names, paths), 2
            try:
                with look.on():
                    self._robot(look), self._robot(look)
                    if look.moved():
                        robots += 1
                        self._robot(look)
                moved, why = look.moved(), MOVED
                with self.passing():             # on to a pass' end: a queue that no episode empties stands as it did
                    for run in self.runs[2 * robots:] if self.queued else ():
                        self.play(run)
            except Exception as exc:  # noqa: BLE001 (its own code refused the look: it runs as it did)
                # none of a whole call then; a module of it is held to eager mode's answers, as ever
                modules = {row["path"] for row in self.census.candidates(most=None)}
                moved, why = [path for path in paths if path not in modules], UNTOLD.format(_said(exc))
                self.captured = True          # what that left half done stays: a server serves from another process
            self._moved = {path: why if path in moved else None for path in paths}
        return self._moved

    def _robot(self, look) -> None:
        """Two acts of a robot, one after the other, in one episode where the policy keeps them: the sample's first two,
        or its one act twice."""
        run, again = self.runs[:2]
        if self.around_pass is not None and self.episode == 1:
            again = run._replace(item=[*map(_after_itself, run.item)] if self.batched else _after_itself(run.item))
        with look.episode(), self.passing():
            self.play(run, look.act)
            self.play(again, look.act)

    def cuda_graphs(self, names: dict, graphs, capture) -> tuple[dict, list[str]]:
        """Every module the census found, graphed; kept, all of them, when the outputs stay the same and the act is
        faster."""
        if self.census.idle:
            return self._off("cuda_graphs", ON_CPU), []
        found, own = self.graphable()
        if not found:
            why = next((f"{row['path']} {why}" for row in own if (why := self.moved().get(row["path"]))), None)
            return self._off("cuda_graphs", why or (REPLAYS.format(own[0]["path"]) if own else self._beside_compiled(
                "no module is called more than once a run with the same shapes"))), []
        paths = [row["path"] for row in found]
        installed = graphs.install(names, paths, say=_quiet, capture=capture)
        if not installed:
            return self._off("cuda_graphs", "no module could be graphed"), []
        every = dict(installed)                   # each module tried, the ones kept() takes out among them

        def toggle(on: bool) -> None:
            for graphed in installed.values():
                graphed.on = on

        def kept() -> Optional[str]:
            """Every module that kept no graph taken out again; why none did, when none did."""
            idle = [path for path, graphed in installed.items() if not graphed.graphs]
            why = _none_kept(installed) if len(idle) == len(installed) else None
            self._note_failed(installed)          # before one is taken out, which lets go of what it noted
            graphs.uninstall(names, idle)
            for path in idle:
                installed.pop(path)
            return why

        calls = {row["path"]: row["calls"] for row in found}
        try:
            result = self.verdict("cuda_graphs", toggle, {"modules": list(installed)},
                                  lambda: ", ".join(f"{path} ({calls[path]} calls a run)" for path in installed),
                                  kept=kept)
        finally:
            self._note_failed(every)
        if not result["on"]:
            graphs.uninstall(names, list(installed))
            return result, []
        result["modules"] = list(installed)
        return result, list(installed)

    def graphable(self) -> tuple[list[dict], list[dict]]:
        """The modules worth a graph (the census' candidates) that one can be put in front of - none that is called in
        what the policy compiled -, and those that none can: one that replays CUDA graphs of its own, which none can be
        captured around, or that goes by what the policy keeps (moved)."""
        rows = [row for row in self.census.candidates(most=None) if row["path"] not in self.calls.compiled]
        own = [row for row in rows if self.calls.replays(row["path"]) or self.moved().get(row["path"])]
        return [row for row in rows if row not in own], own

    def _as_the_first(self) -> bool:
        """Whether no act of the sample takes more calls than its first, whose calls are the ones timed (Calls): none of
        its modules called more often, on an observation of other shapes (_shape). A memory that is short at first takes
        little of that act, and may take most of every other."""
        first, *rest = ({path: row["calls"] for path, row in act.items()} for act in self.census.acts)
        shapes = {_shape([*map(_answered, run.item)] if self.batched else _answered(run.item))
                  for run in self.runs if run.timed}
        return len(shapes) == 1 and all(n <= first.get(path, 0) for act in rest for path, n in act.items())

    def _beside_compiled(self, why: str) -> str:
        """`why` nothing is left to try, with what the policy compiled itself, which is left as it is."""
        paths = list(self.compiled)
        if not paths:
            return why
        more = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
        return f"the policy compiles {', '.join(paths[:3])}{more} itself, which stays as it is; beside that, {why}"

    def whole_graph(self, names: dict, graphs, capture, modules: set) -> dict:
        """The outermost calls a run makes into the model, tried one at a time as a whole graph: the first whose
        outputs stay the same and whose act is faster than with the modules alone stays on - or, of calls made beside
        it, none within the other, the one whose act is the fastest. Not tried: a call within one that is on, or that
        was timed with a graph for each of its shapes, which took off the act what one of this call would; and one that
        takes less of the act than has to be saved, where no act takes more calls than the one timed (_as_the_first)."""
        if self.census.idle:
            return self._off("whole_graph", ON_CPU)
        rows = [row for row in self.calls.outermost(most=None) if row["path"] not in modules]
        own = [row for row in rows if self.calls.replays(row["path"])]
        may = [row for row in rows if row not in own and row["path"] in self.moved()]
        whys = [f"{row['path']} {why}" for row in may if (why := self.moved()[row["path"]])]
        free = [row for row in may if not self.moved()[row["path"]]]
        if not free:
            return self._off("whole_graph", "; ".join(whys) or (REPLAYS.format(own[0]["path"]) if own else
                             self._beside_compiled("the model's calls were not found")))
        act_ms, tries, measured = self.now_ms or 0.0, 0, set()       # act_ms: 0 where it was not timed yet
        # what a graph has to take off it: 0, so that each is tried, where the first act's calls say nothing of the rest
        saves = act_ms - act_ms / max(1.0, self.min_speedup) if self._as_the_first() else 0.0
        passed, best = [], None                   # best: the fastest of those that `passed`: its graphs and verdict
        for row in free:
            path = row["path"]
            if row["ms"] < saves or not measured.isdisjoint(row["within"]):
                continue
            if tries == WHOLE_TRIES:
                break
            tries += 1
            installed = graphs.install(names, [path], say=_quiet, capture=capture, whole=True)
            graphed = installed.get(path)
            if graphed is None:
                whys.append(f"{path} could not be graphed")
                continue
            self.captured = True                      # captured below, as its first run plays

            def toggle(on: bool, graphed=graphed) -> None:
                graphed.on = on

            try:
                self.play(self.runs[0])                   # its first shape captured, or why not
            except Exception as exc:  # noqa: BLE001 (its own code refused it: the next call is tried)
                whys.append(f"{path}: the policy raised with it on: {_said(exc)}")
                self._note_failed({path: graphed})        # before it is taken out, which lets go of what it noted
                graphs.uninstall(names, [path])
                continue
            finally:
                self._note_failed({path: graphed})
            if not graphed.graphs:
                whys.append(f"{path}: {_why_none(graphed)}")
                graphs.uninstall(names, [path])
                continue
            result = self.verdict("whole_graph", toggle, {"call": path}, f"{path}, one graph a run",
                                  kept=lambda graphed=graphed: None if graphed.graphs else _why_none(graphed))
            told = graphed.report()
            if result["on"] or "speedup" in result and not told["eager"] and not told["unkeyed"]:
                measured.add(path)                    # a graph answered each act it was timed on
            if result["on"]:
                passed.append(path)
                slower = best
                if best is None or result["act_ms"]["after"] < best[1]["act_ms"]["after"]:
                    best = graphed, result
                else:
                    slower = graphed, result
                if slower is not None:
                    graphs.uninstall(names, [slower[1]["call"]])
                best[0].on = False                    # out of the way of the next one tried
                continue
            whys.append(f"{path}: {result['why']}")
            graphs.uninstall(names, [path])
        if best is None:
            return self._off("whole_graph", "; ".join(whys) or (
                f"no call left to try takes the {saves:.1f} of the act's {act_ms:.1f} ms that its graph would have to "
                "save"))
        graphed, result = best
        graphed.on, self.now_ms = True, result["act_ms"]["after"]
        if len(passed) > 1:
            self.say(f"optimize: whole_graph keeps {result['call']}, the fastest of the {len(passed)} it was on for")
        return result


class _Stack:
    """The modules cuda_graphs graphs, graphed under a switch that changes the outputs while it is timed (where
    cuda_graphs is to be tried): one set of graphs of what runs without the switch - kept from one switch to the next
    while that is still what runs - and one of what runs with it, each put in front of its modules' forward for its own
    turns and taken out after. Both are let go of once the switches are judged: cuda_graphs, tried after them, captures
    and checks its own on what is kept.

    WHY two sets, swapped in front of the forward, and not one turned on and off: a graph replays the kernels it
    captured, so a set captured without the switch would replay the model without it whichever way the switch is."""

    def __init__(self, trial: _Trial, names: dict, graphs, capture) -> None:
        self.trial, self.names, self.graphs, self.capture = trial, names, graphs, capture
        self.paths = [row["path"] for row in trial.graphable()[0]]                  # the modules cuda_graphs graphs
        self.under: Optional[dict] = None        # {path: Graphed} of what runs now, without the switch being timed
        self.over: Optional[dict] = None         # {path: Graphed} of what runs with it

    def timed(self, toggle: Callable[[bool], Any]) -> tuple[float, float]:
        """The act's median milliseconds without the switch and with it, each under its own graphs, timed in turns;
        the switch left on, with no graph in front of it. While no switch is on and nothing has timed eager mode, its
        own time too, in the same turns (the report's eager time)."""
        toggle(False)
        if self.under is None:
            self.under = self._captured()        # captured once, then kept while it is what runs (settle)
        toggle(True)
        self.over = self._captured()
        arms = [lambda: self._turn(toggle, False, self.under), lambda: self._turn(toggle, True, self.over)]
        eager = self.trial.eager_ms is None and not self.trial.changed
        if eager:
            arms.append(lambda: self._turn(toggle, False, {}))     # nothing on, no graph: eager mode
        try:
            times = self.trial.turns(arms)
        finally:
            self._turn(toggle, True, {})          # as verdict expects it after timing: the switch on, alone
        if eager:
            self.trial.eager_ms = round(times[2], 2)
        return times[0], times[1]

    def settle(self, kept: bool) -> None:
        """After a switch's verdict: what runs now is what was timed with it (kept) or without it; the other set's
        graphs let go of."""
        if self.over is None:                     # its outputs did not pass: nothing was captured for it
            return
        if kept:
            self.under, dropped = self.over, self.under
        else:
            dropped = self.over
        self.over = None
        _drop(dropped)

    def close(self) -> None:
        """Every graph taken out of the modules and let go of."""
        for graphed in (self.under, self.over):
            self._take(graphed or {})
            _drop(graphed)
        self.under = self.over = None

    def _turn(self, toggle: Callable[[bool], Any], on: bool, graphed: dict) -> None:
        """The switch on or off, with `graphed` in front of its modules' forward ({}: none)."""
        for one in (self.under, self.over):
            self._take(one or {})                 # whichever is in front: what was there before it, there again
        toggle(on)
        for path, one in graphed.items():
            module, method = self.graphs._target(self.names, path)
            setattr(module, method, one)

    def _captured(self) -> dict:
        """Graphs of what runs now: the modules graphed (cuda_graphs.install), each timed run played once so that its
        shape is captured - or left in eager mode, as cuda_graphs would leave it - and taken out again."""
        installed = self.graphs.install(self.names, self.paths, say=_quiet, capture=self.capture)
        self.trial.captured = self.trial.captured or bool(installed)
        try:
            with self.trial.passing():           # the timed runs in their order, those between answered on the way
                for run in self.trial.runs:
                    if run.timed:
                        self.trial.play(run)
        finally:
            self._take(installed)
            self.trial._note_failed(installed)   # a capture of them that failed, for the report (capture_failed)
        return installed

    def _take(self, graphed: dict) -> None:
        """Each graph of `graphed` that is in front of its module's forward taken out, its graphs kept: what was there
        before it (its class's forward, or the one a switch put there), there again."""
        for path, one in graphed.items():
            module, method = self.graphs._target(self.names, path)
            if vars(module).get(method) is not one:
                continue
            if one.before is self.graphs._NONE:
                delattr(module, method)
            else:
                setattr(module, method, one.before)


def _drop(graphed: Optional[dict]) -> None:
    """A set of graphs let go of, the memory they hold with them."""
    for one in (graphed or {}).values():
        one.graphs.clear()


def _quiet(line: str) -> None:
    """The graphs' own lines while they are tried: what each switch comes to is said once, by its verdict."""


def _none_kept(installed: dict) -> str:
    """Why no module kept a graph: the first one's reason that has one."""
    for path, graphed in installed.items():
        why = _why_none(graphed)
        if why:
            return f"{path}: {why}"
    return "no graph was kept"


def _why_none(graphed) -> str:
    """Why a Graphed kept no graph: its first shape's reason, or that its calls could not be keyed on."""
    from .cuda_graphs import WHY_EAGER

    for kind, error in graphed.report()["eager"]:
        return WHY_EAGER[kind].format(error)
    if graphed.unkeyed:
        return "it is called with an argument a graph cannot be keyed on"
    return "it was not called"


def _to_dtype(value: Any, dtype: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if type(value) in (list, tuple):
        return type(value)(_to_dtype(v, dtype) for v in value)
    if type(value) is dict:
        return {k: _to_dtype(v, dtype) for k, v in value.items()}
    return value


def _takes_seed(policy: Any) -> bool:
    """Whether the policy takes a `seed` keyword."""
    try:
        return "seed" in inspect.signature(policy).parameters
    except (TypeError, ValueError):
        return False


def _examples(examples: Any) -> list:
    """The examples as a list: None as none, one observation (a dict, or anything but a list or tuple) as a list of
    it."""
    if examples is None:
        return []
    if isinstance(examples, (list, tuple)):
        return list(examples)
    return [examples]


def _runs(examples: list, sizes: Optional[list[int]], seed: int, *, episodic: bool = False) -> list[_Run]:
    """What each check runs: every example at least once, and again with another seed until MIN_RUNS - for a batch
    function in lists of its smallest size, and once at each of its other sizes: as many examples, or, for a policy
    that keeps its episodes (`episodic`), as many episodes at its sample's first act.
    WHY its first act at the other sizes: a pass plays the sample's acts in their order, each going on in an episode the
    pass played up to it (the module's notes), and a batch of the sample's first acts begins that many episodes and
    plays none up to a later act - a batch of its first, second … acts would play each episode from its start up to
    its act, n(n-1)/2 acts more a pass for a batch of n."""
    first = 1 if sizes is None else sizes[0]
    runs = []
    for i in range(max(len(examples), MIN_RUNS)):
        if sizes is None:
            item = examples[i % len(examples)]
        else:
            item = [examples[(i + j) % len(examples)] for j in range(first)]
        runs.append(_Run(item, seed + i, True))
    for size in (sizes or [])[1:]:
        item = [examples[0]] * size if episodic else [examples[j % len(examples)] for j in range(size)]
        runs.append(_Run(item, seed + 100_000 + size, False))
    return runs


def _namespace(policy: Any) -> dict[str, Any]:
    """What a policy reaches, by name, for its torch modules to be found in (cuda_graphs.modules_of): a bound method's
    object and a callable object, as "self"; a function's closure, and the globals its code names - also in the
    functions it calls by name, two levels down; a bound method among them by its object (`sequence serve`'s call holds
    the policy's infer, bound to the policy)."""
    import functools

    from .xla import names_of

    out: dict[str, Any] = {}

    def add(name: str, value: Any) -> None:
        if value is not None and not isinstance(value, (types.ModuleType, type)) and not inspect.isroutine(value):
            out.setdefault(name, value)

    def take(name: str, value: Any, left: int) -> None:
        """One value the policy's code holds: a function walked, a bound method's object added under its name and its
        function walked, anything else added."""
        if inspect.ismethod(value):
            add(name, value.__self__)
            if left:
                walk(value.__func__, left - 1)
        elif inspect.isfunction(value) or isinstance(value, functools.partial):
            if left:
                walk(value, left - 1)
        else:
            add(name, value)

    def walk(fn: Any, left: int) -> None:
        if isinstance(fn, functools.partial):
            for i, arg in enumerate(fn.args):
                take(f"arg{i}", arg, left)
            for key, arg in fn.keywords.items():
                take(key, arg, left)
            walk(fn.func, left)
            return
        if inspect.ismethod(fn):
            add("self", fn.__self__)
            walk(fn.__func__, left)
            return
        if not inspect.isfunction(fn):
            if callable(fn):
                add("self", fn)
            return
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            try:
                value = cell.cell_contents
            except ValueError:                             # a closure variable not yet assigned
                continue
            take(name, value, left)
        for name in sorted(names_of(fn.__code__)):
            if name in fn.__globals__:
                take(name, fn.__globals__[name], left)

    walk(policy, 2)
    return out


def _states() -> tuple:
    """Every global random state the checks draw from: Python's, NumPy's (where imported), torch's (where imported:
    the CPU's, and the current GPU's where CUDA is in use)."""
    np = sys.modules.get("numpy")
    torch = sys.modules.get("torch")
    gpu = None
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        gpu = torch.cuda.get_rng_state()
    return (random.getstate(), np.random.get_state() if np is not None else None,
            torch.get_rng_state() if torch is not None else None, gpu)


def _put_states(states: tuple) -> None:
    py, np_state, cpu, gpu = states
    random.setstate(py)
    if np_state is not None:
        sys.modules["numpy"].random.set_state(np_state)
    torch = sys.modules.get("torch")
    if torch is not None and cpu is not None:
        torch.set_rng_state(cpu)
        if gpu is not None:
            torch.cuda.set_rng_state(gpu)


def _seed_all(seed: int) -> None:
    """Python's, NumPy's and torch's generators, the CPU's and every GPU's, seeded from `seed`."""
    random.seed(seed)
    np = sys.modules.get("numpy")
    if np is not None:
        np.random.seed(seed % (2 ** 32))
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)                        # every GPU's too, where CUDA is in use


def _after_itself(example: Any) -> Any:
    """The example of an act right after it, in the same episode, and on the same observations handed over again
    (seq.serve_local's: {"calls": the calls up to its act}); any other example, as it is."""
    calls = example.get("calls") if isinstance(example, dict) else None
    return {**example, "calls": [*calls, ("act",), *calls]} if isinstance(calls, list) else example


def _answered(example: Any) -> Any:
    """What an act of the example answers: the last of the calls up to it (_after_itself's), or the example itself."""
    calls = example.get("calls") if isinstance(example, dict) else None
    return calls[-1:] if isinstance(calls, list) else example


def _shape(value: Any) -> str:
    """What tells one example's shapes from another's: its structure, each array's dtype and shape, and any other value
    itself, a prompt's words among them, whose number is a shape too - but a joint's float and a frame's bytes."""
    def of(leaf: Any) -> Any:
        if hasattr(leaf, "dtype") and hasattr(leaf, "shape"):
            return str(leaf.dtype), tuple(leaf.shape)
        return type(leaf) if isinstance(leaf, (float, bytes)) else leaf
    return repr({path: of(leaf) for path, leaf in _leaves(value).items()})


def _digest(value: Any) -> str:
    """A short digest of the examples' contents, for a calibration kept on disk to be told apart."""
    h = hashlib.sha256()

    def feed(item: Any) -> None:
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                h.update(f"<{key}>".encode())
                feed(item[key])
        elif isinstance(item, (list, tuple)):
            h.update(b"[")
            for sub in item:
                feed(sub)
            h.update(b"]")
        elif hasattr(item, "tobytes") and hasattr(item, "dtype"):
            h.update(f"{item.dtype}{getattr(item, 'shape', ())}".encode())
            h.update(item.tobytes())
        else:
            h.update(repr(item).encode())

    feed(value)
    return h.hexdigest()[:24]


def _host(value: Any) -> Any:
    """An output as the robot would get it: each torch tensor (copied off the GPU, which waits for it) and JAX array in
    it as a numpy array, a dtype numpy has none of (bfloat16, float8) as float32 - which keeps its every value."""
    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_host(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_host(item) for item in value]            # a named tuple, as msgpack sends it: its items in a list
    if value is None or isinstance(value, (str, bytes, bytearray, bool, int, float)):
        return value
    if callable(getattr(value, "detach", None)) and callable(getattr(value, "cpu", None)):   # a torch tensor
        tensor = value.detach().cpu()
        try:
            return tensor.numpy()
        except TypeError:
            return tensor.float().numpy()
    if hasattr(value, "__array__") and not hasattr(value, "tobytes"):
        import numpy as np

        return np.asarray(value)
    return value


def _leaves(value: Any, path: str = "") -> dict:
    """Every value of an output by its place in it (`actions`, `chunks[0]`): its structure flattened."""
    if isinstance(value, dict):
        out: dict = {}
        for key, item in value.items():
            out.update(_leaves(item, f"{path}.{key}" if path else str(key)))
        return out or {path: {}}
    if isinstance(value, (list, tuple)):
        out = {}
        for i, item in enumerate(value):
            out.update(_leaves(item, f"{path}[{i}]"))
        return out or {path: type(value)()}
    return {path: value}


def _same_leaf(a: Any, b: Any) -> bool:
    """Two values equal byte for byte: an array of the same dtype, shape and bytes; a float of the same bits (a NaN is
    the NaN it was, -0.0 is not 0.0)."""
    if isinstance(a, float) and isinstance(b, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if hasattr(a, "tobytes") and hasattr(b, "tobytes") and hasattr(a, "dtype") and hasattr(b, "dtype"):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return type(a) is type(b) and a == b


def _same(a: Any, b: Any, skip: Iterable[str] = ()) -> bool:
    """Two outputs equal byte for byte, but for the values at `skip` (measurements of a run): the same structure and
    each value the same."""
    left, right = _leaves(a), _leaves(b)
    if left.keys() != right.keys():
        return False
    skip = set(skip)
    return all(path in skip or _same_leaf(left[path], right[path]) for path in left)


def _varying(a: Any, b: Any) -> set:
    """The values two runs of the same input gave differently, each as "array:<place>" or "scalar:<place>"; a
    difference of structure as an array's."""
    left, right = _leaves(a), _leaves(b)
    if left.keys() != right.keys():
        return {"array:"}
    found = set()
    for path in left:
        value = left[path]
        if not _same_leaf(value, right[path]):
            # one number on its own - a Python number, or an array of no dimension - is a measurement of the run
            scalar = (isinstance(value, (int, float)) and not isinstance(value, bool)) or getattr(value, "ndim", 1) == 0
            found.add(("scalar:" if scalar else "array:") + path)
    return found


def differences(a: Any, b: Any, skip: Iterable[str] = ()) -> Optional[dict]:
    """How far apart two outputs of the same structure are, over every number in them but those at `skip`: the largest
    and the mean absolute difference, and the cosine similarity of the two as vectors; None when their structures
    differ, they disagree on a value that is not a number, or they hold no number."""
    import numpy as np

    left, right = _leaves(a), _leaves(b)
    if left.keys() != right.keys():
        return None
    xs, ys = [], []
    for path in left:
        if path in set(skip):
            continue
        x, y = left[path], right[path]
        if isinstance(x, (bool, str, bytes)) or x is None or isinstance(x, (dict, list, tuple)):
            if x != y:
                return None
            continue
        try:
            xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError):
            if not _same_leaf(x, y):
                return None
            continue
        if xa.shape != ya.shape:
            return None
        xs.append(xa.reshape(-1))
        ys.append(ya.reshape(-1))
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not x.size:
        return None
    diff = np.abs(x - y)
    xx, yy, xy = float(np.dot(x, x)), float(np.dot(y, y)), float(np.dot(x, y))
    if xx == 0 or yy == 0:
        cosine = 1.0 if xx == yy else 0.0              # two zero vectors are alike; a zero and another are not
    else:
        cosine = max(-1.0, min(1.0, xy / math.sqrt(xx * yy)))   # one square root of the product: x against x is 1
    return {"max_abs": float(np.nanmax(diff)), "mean_abs": float(np.nanmean(diff)), "cosine": cosine}


def _rounded(found: dict) -> dict:
    return {name: float(f"{value:.6g}") for name, value in found.items()}


def _largest(a: Any, b: Any, skip: Iterable[str] = ()) -> str:
    """" (largest difference x)" for two outputs whose numbers compare; "" otherwise."""
    found = differences(a, b, skip)
    return f" (largest difference {found['max_abs']:.3g})" if found else ""
