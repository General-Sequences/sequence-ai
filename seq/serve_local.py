"""
`sequence serve [folder]`: a @seq.policy served from this machine's GPU - the class its folder declares, built as the platform
builds it, with its template's own weights read with your key - to robots that connect to this machine with
`sequence_ai.connect("http://127.0.0.1:8000", token="...")` (from another machine, this machine's address on its
network in place of 127.0.0.1), the token it prints as it starts - with --tls,
`sequence_ai.connect("https://127.0.0.1:8000", token="...", fingerprint="...")`, its certificate's fingerprint
printed beside the token. The line it prints holds the address itself, to be pasted as it is (engine.serve.robot_url).

In one sentence: the folder's class, found and imported as `sequence deploy` finds it (seq.loading) → each of its weights
parts a folder here: an official template's fetched by weights_get, an hf:// repo downloaded by huggingface_hub, or the
folder `--weights` names → the class built and run by the platform worker's own adapter, the public
sequence_ai.engine.adapter.RegisteredAdapter: its init= filled, its @seq.infer, @seq.observe, @seq.on_episode and
@seq.plan as a deployment runs them, a @seq.concurrent policy's acts stacked into one batch → served by
the engine's serve() with that adapter as the copy each robot's stream goes to (sequence_ai.engine.episodes.PolicyCopy):
each episode's frames in order, its acts, its end, its plans on their clock; each robot's acts held for a batch and its
robots seated by how the policy declares its answers play (hz, action_chunk_valid_len, action_chunk_replan_at,
max_wait_for_batch), as the platform's workers hold and seat them - the speed-ups that keep its answers the same tried
first on its sample episode's observations (sequence_ai.engine.optimize) → @seq.shutdown when it stops.

WHY the platform's own adapter: one template runs on the platform or on a GPU of your own, and only where the GPU is
changes, so its code answers here as it does there, decorator for decorator.
WHY a plan runs here only when it declares no models=: a model of the platform is called with the credential a
deployment's machine is handed for the models it declared, which a machine of your own is never handed; a plan that
declares none calls a model service of its own with sequence_ai.chat(server=...) from anywhere.
"""
from __future__ import annotations

import contextlib
import errno
import functools
import inspect
import itertools
import os
import re
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from seq.errors import PolicyDefinitionError
from seq.torch_fits import unfit




CHECKED_ACTS = 8

_CODE_BYTES = 256 * 2 ** 20


@dataclass
class Served:
    """What `sequence serve` hands the engine's serve(): the call, its batch sizes (None: one act a call), an observation to warm
    it with, what to run when it stops, the copy each robot's stream goes to (its adapter: episodes, observe,
    on_episode, plans), the observations its speed-ups are checked on (its sample episode's), how its answers play on
    its robots as serve() takes it (hz, action_chunk_valid_len, action_chunk_replan_at, max_wait_for_batch; empty where
    it declares too little to hold or seat its robots by), and whether its class has a @seq.shutdown."""
    name: str
    call: Callable[[Any], Any]
    batch: list[int] | None
    example: Any
    shutdown: Callable[[], Any]
    copy: Any = None
    examples: list = field(default_factory=list)
    plays: dict | None = None
    shuts_down: bool = False


def part_and_folder(given: str) -> tuple[str | None, str]:
    """`--weights DIR` and `--weights PART=DIR`, as (PART or None, DIR)."""
    part, eq, folder = given.partition("=")
    return (part, folder) if eq and part and not os.path.exists(given) else (None, given)


def weights_given(spec: Any, weights: Any, *,
                  say: Callable[[str], Any] | None = None) -> tuple[dict[str | None, str], str | None]:
    """Each folder `--weights` names, in its place: ({the name `spec`, a PolicySpec, has for the weights in it, None for
    weights with no name: the folder}, the folder `sequence train` wrote or None). `weights`: one or several, each as
    --weights takes it, text or a path.

    What training wrote is told by what is in it, as a deployment's is, and goes over the policy's own; the others are
    those, one each. PolicyDefinitionError, saying why, for one that would not be read.

    With `say`, for a policy nothing trains, only a training that has written no weights yet is refused: of any other
    that would not be read `say` is told, the last of two for one place is read - one that names the place before one
    that does not - and what is no folder here is the class's to read, a Hugging Face repo's name or a bucket's."""
    from sequence_ai.engine.train import STEP
    from sequence_ai.engine.trained import apart

    named = {}
    for given in map(os.fspath, [weights] if isinstance(weights, (str, os.PathLike)) else weights or ()):
        named[given] = part, folder = part_and_folder(given)
        if say is None and not os.path.exists(folder):
            raise PolicyDefinitionError(f"--weights {given}: no such folder" + (
                " - it takes one of this machine: a Hugging Face repo is named in the class, "
                f'@policy(weights="{folder}")' if folder.startswith("hf://") else ""))
    over, others = apart({given: folder for given, (_, folder) in named.items()})
    declared, own, by = list(_declared(spec)), {}, {}
    for given in sorted(others, key=lambda one: named[one][0] is not None) if say else others:
        (part, folder), why = named[given], None
        if part is None and len(declared) == 1:
            part = declared[0]
        if os.path.isfile(os.path.join(folder, STEP)):
            raise PolicyDefinitionError(f"--weights {given}: a run of sequence train that has written no weights yet: "
                                        "run its command again, and it goes on")
        if not declared:
            why = f"{spec.name} declares no weights, and {folder} holds none that sequence train wrote"
        elif part in own and say is None:
            why = (f"{own[part]} is {spec.name}'s {f'{part} ' if part else ''}weights already, and {folder} holds none "
                   "that sequence train wrote")
        elif say and named[given][0] is not None and not folder:
            why = "it names no folder"
        elif declared == [None] and part is not None:
            why = f"{spec.name} names none of its weights: write --weights {folder}"
        elif part is None and None not in declared:
            why = (f"{spec.name} has {len(declared)} folders of weights, {' and '.join(declared)}: say which it is, "
                   f"--weights {declared[0]}={folder}")
        elif part not in declared:
            why = f"{spec.name} has no weights named {part}: it has {' and '.join(declared)}"
        if why and say is None:
            raise PolicyDefinitionError(f"--weights {given}: {why}")
        if why:
            say(f"--weights {given} is not used: {why}")
            continue
        if part in own:
            say(f"--weights {by[part]} is not used: {given} is {spec.name}'s {f'{part} ' if part else ''}weights too")
        own[part], by[part] = folder, given
    for part, folder in own.items():
        if not os.path.exists(folder):
            say(f"--weights {by[part]} is no folder here: handed to {spec.name} as written")
    return own, over


def built_from(spec: Any, own: dict[str | None, str], over: str | None) -> list[str]:
    """What a policy is built from, as --weights names it: each of `spec`'s own weights, the folder given or where its
    class has them, and then the folder training wrote (weights_given)."""
    each = {**_declared(spec), **{part: os.path.normpath(folder) for part, folder in own.items()}}
    return [*(f"{part}={where}" if part else where for part, where in each.items()),
            *([os.path.normpath(over)] if over else [])]


def secrets_said(spec: Any, command: str, does: str) -> str:
    """What `command` says of the secrets a policy declares, whose values a worker puts in its environment: here nothing
    does, and their variables are kept with them, so each is named for its owner to set."""
    names = ", ".join(ref.name for ref in spec.secrets)
    return (f"{spec.name} declares secrets {names}: {command} puts nothing in its environment - set the variables they "
            f"hold yourself before it {does}")


def goes_over(spec: Any, folder: str) -> str:
    """What is said of the folder `sequence train` wrote as a policy is built with it: how far that training had got."""
    from sequence_ai.engine.trained import about

    said = about(folder)
    steps, step = said.get("steps"), said.get("step")
    far = "" if steps is None else f": trained for {steps:,} steps" if step in (None, steps) else \
        f": trained for {step:,} of its {steps:,} steps"
    return f"{folder} goes over {spec.name}'s own weights{far}"


def _declared(spec: Any) -> dict[str | None, str]:
    """Where the policy's class has each of its weights: {its name, None for weights with no name: the URI}."""
    parts: dict[str | None, str] = {spec.weights_name: spec.weights} if spec.weights else {}
    return {**parts, **{str(n): uri for n, uri in (spec.extra_weights or {}).items()}}


def weights_dirs(spec: Any, given: dict[str | None, str], *, api_key: str | None, base_url: str | None,
                 say: Callable[[str], Any]) -> Any:
    """Each weights part of `spec` (a PolicySpec) as a folder here, in the form the class's init= is filled with: the
    folder, for weights in one part; {part: folder} for named parts; None for none. `given`: those that are here
    (weights_given)."""
    folders = {part: given[part] if part in given else _local(uri, part, api_key=api_key, base_url=base_url, say=say)
               for part, uri in _declared(spec).items()}
    return folders[None] if list(folders) == [None] else folders or None


def _local(uri: str, part: str | None, *, api_key: str | None, base_url: str | None,
           say: Callable[[str], Any], into: str | os.PathLike | None = None) -> str:
    """One weights URI as a folder of this machine: `into` that one where it is given."""
    from sequence_ai.base.contract.templates import TEMPLATE_SCHEME, parse_template

    flag = f"--weights {part}=<folder>" if part else "--weights <folder>"
    if uri.startswith(TEMPLATE_SCHEME):
        from seq import weights_get

        name, version = parse_template(uri)
        return str(weights_get.fetch(name, version, dest=into, api_key=api_key, base_url=base_url, say=say))
    if uri.startswith("hf://"):
        from seq import hub

        return hub.folder(uri, into=into, instead=f"name its folder with {flag}", say=say)
    raise PolicyDefinitionError(f"{uri} is kept on the platform: download it and name its folder with {flag}")


def build(folder: str | os.PathLike, name: str | None = None, *, weights: list[str] | None = None,
          api_key: str | None = None, base_url: str | None = None, say: Callable[[str], Any] = print) -> Served:
    """The folder's @seq.policy, built here as the platform builds it - by the platform worker's own adapter - the copy
    and call that serve it, and the call its speed-ups are tried on, as the platform tries a version's
    (checked_call)."""
    from types import SimpleNamespace

    from sequence_ai.base.contract import SeqFlags

    from seq import lerobot_checkpoint
    from seq.loading import installed, its_packages, load_folder
    from seq.registry import models_declared, registration
    from seq.training import trains
    from sequence_ai.engine.adapter import RegisteredAdapter
    from sequence_ai.engine.episodes import PolicyCopy
    from sequence_ai.engine.kept import compiled_dir

    folder = Path(folder)
    installed(folder, say)
    _, cls = load_folder(folder, name, verb="serve")
    reg = registration(cls)
    spec = reg.spec


    models = models_declared(cls)
    if SeqFlags.PLAN in reg.bindings and models:
        raise PolicyDefinitionError(f"{spec.name}'s plan declares models={_names(models)}, models sequence serve cannot "
                                    "call: have its plan call a model with your own key - sequence_ai.chat(model, "
                                    'messages, server="openrouter") - and drop models=')
    if spec.secrets:
        say(secrets_said(spec, "sequence serve", "serves"))

    if "torch" in sys.modules and (refused := unfit()) is not None:
        say(f"{refused.message}: {refused.hint}")

    lerobot_checkpoint.deployed_alone(weights, cls)
    own, over = weights_given(spec, weights, say=None if trains(cls) else say)
    dirs = weights_dirs(spec, own, api_key=api_key, base_url=base_url, say=say)
    if over is not None:
        say(goes_over(spec, over))
    compiled_dir(spec.name, _files(folder, dirs, over), say=say)

    adapter = RegisteredAdapter(cls, SimpleNamespace(registration=reg, cls=cls))
    with its_packages(folder):
        adapter.load(dirs, trained=over)



    checked, _ = _checked(adapter._inst)
    sample = adapter.sample()
    examples = _observed(sample)
    copy = PolicyCopy(adapter, checked=checked, checked_on=_examples(sample, checked))
    copy.runs = _runs(spec, folder, own, over, dirs)
    return Served(spec.name, copy.call, copy.batch, examples[0] if examples else None, adapter.shutdown, copy,
                  examples, _plays(spec, hz=(adapter.declared_plays or {}).get("hz")),
                  SeqFlags.SHUTDOWN in reg.bindings)


def _files(folder: Path, dirs: Any, over: str | None) -> list:
    """What a policy is built from, as what it compiles itself is kept by (engine.kept.compiled_dir): each file of its
    folder that `sequence deploy` would take, and of its weights, by its place, its size and its date."""
    from seq import discover

    weights = [str(each) for each in [*(dirs.values() if isinstance(dirs, dict) else [dirs]), over] if each]
    paths = [folder] if folder.is_file() else [path for path, _ in discover.files_of(folder.resolve())]
    paths += [Path(top, name) for each in weights for top, _, names in os.walk(each) for name in names]
    found = []
    for path in paths:
        with contextlib.suppress(OSError):
            is_now = path.stat()
            found.append([str(path), is_now.st_size, is_now.st_mtime_ns])
    return [weights, sorted(found)]


def _runs(spec: Any, folder: Path, own: dict[str | None, str], over: str | None, dirs: Any) -> dict:
    """What `sequence serve` reads, as its robots' Policy.version says it (_core/which.py): the policy's name, the hash of
    its code, and its weights as --weights names them (built_from), with what tells one of a name from another - a
    Hugging Face repo's commit, the hash of the file sequence train wrote. Nothing for what is not known, as of a
    folder's."""
    from seq import source
    from sequence_ai.engine.trained import FILE

    read = dirs if isinstance(dirs, dict) else {None: dirs}
    revisions = [(f"{part}=" if part else "", None if part in own else _commit(read[part])) for part in _declared(spec)]
    if over is not None:
        revisions.append(("", source.file_sha256(Path(over) / FILE)))
    said = {"policy": spec.name, "code": _code(folder), "weights": ", ".join(built_from(spec, own, over)),
            "weights_revision": ", ".join(name + (revision or "not known") for name, revision in revisions)
            if any(revision for _, revision in revisions) else None}
    return {name: value for name, value in said.items() if value}


def _commit(folder: str) -> str | None:
    """The commit of a Hugging Face repo downloaded to `folder`, all of it or one folder or file (hub.folder), whose
    cache keeps each in snapshots/<commit>."""
    kept = re.search(r"/snapshots/([0-9a-f]{40})(?:/|$)", Path(folder).as_posix())
    return kept[1] if kept else None


def _code(folder: Path) -> str | None:
    """The files of the policy's folder as one hash, the one `sequence deploy` prints of them - or the one file it is
    served from; None where they are more than code is, or one cannot be read."""
    from seq import discover, source

    files = [(folder, folder.name)] if folder.is_file() else discover.files_of(folder.resolve())
    try:
        sizes = {path: path.stat().st_size for path, _ in files}
        if sum(sizes.values()) > _CODE_BYTES:
            return None
        return source.files_sha256((name, sizes[path], source.file_sha256(path)) for path, name in files)
    except OSError:
        return None


def _plays(spec: Any, *, hz: float | None = None) -> dict:
    """How the policy's answers play on its robots, as serve() takes it, from what it declares: its hz, with its
    action_chunk_valid_len or action_chunk_replan_at, and its max_wait_for_batch where set; empty where it declares no
    hz or neither number, whose robots the platform holds for no batch."""
    hz, valid, replan = hz or spec.hz, spec.action_chunk_valid_len, spec.action_chunk_replan_at
    if not hz or (valid is None and replan is None):
        return {}
    plays = {"hz": hz, "action_chunk_valid_len": valid, "action_chunk_replan_at": replan,
             "max_wait_for_batch": spec.max_wait_for_batch}
    return {key: value for key, value in plays.items() if value is not None}


def _names(models: list[str]) -> list[str]:
    """Catalogue ids as the policy names them: accounts/sequences/models/qwen3-8-27b as qwen3-8-27b."""
    return [m.rsplit("/", 1)[-1] for m in models]


def _observed(sample: Any) -> list:
    """The observations of the class's sample episode (@seq.sample), in its order: the first is what the server warms
    on before it says it is ready, and all of them what its speed-ups are checked on. [] for a class without one."""
    return [call[1] for call in sample or [] if _is(call, "observe") and len(call) >= 2]


def _is(call: Any, kind: str) -> bool:
    return isinstance(call, (list, tuple)) and bool(call) and call[0] == kind


def _kind(made: Any) -> str:
    """A call of an example (_examples) by its kind: "observe" for an observation handed over, "act" for an act - as a
    tuple, or as a list once msgpack has carried it."""
    return "observe" if made[0] == "observe" else "act"


def _examples(sample: Any, call: Callable) -> list:
    """What `call` (_checked's) is checked on, from the class's sample episode (@seq.sample): each of its observations;
    or, for a call that plays an episode for each act (_Episodes), each of the sample's acts with every call the sample
    makes before it, in its order - its observations and its earlier acts - of its first CHECKED_ACTS:
    {"calls": [("observe", <observation>) or ("act",), ...]}. [] for a class without one.
    An act that follows another with nothing observed between them is an example of its own: it is answered after
    that act, from another state."""

    if not hasattr(call, "around_act"):
        return _observed(sample)
    before: list = []
    out: list = []
    for made in sample or []:
        if _is(made, "observe") and len(made) >= 2:
            before.append(("observe", made[1]))
        elif _is(made, "act"):
            out.append({"calls": list(before)})
            before.append(("act",))
    return out[:CHECKED_ACTS]


def checked_call(instance: Any, episode: list | None = None) -> tuple[Callable[[Any], Any], list[int] | None, list]:
    """What an instance of a @seq.policy class is checked by: the call (one act's example in, its answer out; with
    batch sizes, a batch's acts), its batch sizes (None: one act a call), and the examples of its sample episode - what
    sequence_ai.engine.optimize checks its speed-ups with, alike under `sequence serve` and on the platform, where a hosted
    version's check runs it in its worker and each worker of the version applies what it kept
    (sequence_ai.engine.optimize.apply) to the call built the same way. `episode`, a robot's in the sample's own shape
    (the platform's worker keeps its latest where its owner asks), is checked after the sample, its first CHECKED_ACTS
    acts."""
    from sequence_ai.base.contract import SeqFlags

    from seq.registry import registration

    call, sizes = _checked(instance)
    sample = registration(type(instance)).bindings.get(SeqFlags.SAMPLE)
    examples = _examples(getattr(instance, sample)() if sample else None, call)
    if episode:

        examples += _examples(episode, call)[:CHECKED_ACTS]
    return call, sizes, examples


def _checked(instance: Any) -> tuple[Callable[[Any], Any], list[int] | None]:
    """checked_call's call and batch sizes, its sample episode left unread: sequence serve's copy is handed the call
    (PolicyCopy's `checked`), and reads the sample through its adapter.

    A policy whose act function is handed one observation as it came, and no episode, is called directly. Any other -
    one with an observe function or a @seq.on_episode hook, one whose act function takes its episode, its observation
    by name, as torch tensors or as the robot-arm preset's - is called as a deployment calls it, through the platform's
    own adapter, each act in an episode of its own (_Episodes).

    WHY each act after the calls the sample makes before it - its observations, and the acts before it answered first,
    untimed: each act is then answered from the state the sample's own episode gives it, the same state every time it
    is played, which the checks compare bit for bit. A policy that keeps state across its acts - a history that grows, a
    cache made at its first act - is checked at its later acts as a robot's episode reaches them. An act a policy answers
    without running a model (from a queue its earlier act filled) is neither counted nor timed by
    sequence_ai.engine.optimize.
    WHY in passes (`around_pass`), each act going on in the episode the act before it was answered in: the checks play
    the sample's acts in their order, so an episode played to an act is the one the next act needs, and a pass costs
    each act once, where an episode played from its start for each act costs n(n+1)/2 acts a pass for a sample of n.
    WHY `named`, the name the act function is held by: engine.optimize names a policy's modules by it, a version's
    check keeps those names and its workers look for them - "self" for the act function itself, "infer" for a call made
    around it (_call) - so the same policy's modules have the same names whichever way it is called here."""
    from types import SimpleNamespace

    from sequence_ai.base.contract import SeqFlags

    from seq.registry import registration
    from sequence_ai.engine.adapter import RegisteredAdapter

    reg = registration(type(instance))
    spec = reg.spec
    infer = getattr(instance, reg.bindings[SeqFlags.INFER])
    declared = getattr(getattr(type(instance), reg.bindings[SeqFlags.INFER]), "__seq_concurrent__", None) or {}
    sizes = list(spec.concurrency.sizes) if spec.concurrency and spec.concurrency.sizes else None
    parameters = inspect.signature(infer).parameters
    seeded, episodic = "seed" in parameters, "episode" in parameters
    adapter = RegisteredAdapter(instance, SimpleNamespace(registration=reg))
    adapter.load(None)
    if adapter.called_with_its_latest and not episodic:
        return _call(infer, sizes, bool(declared.get("collate", True)), seeded), sizes
    episodes = _Episodes(adapter, sizes)
    named = "self" if sizes is None and not seeded and not episodic else "infer"
    call = functools.partial(_played, **{named: infer}, episodes=episodes)
    call.around_act = episodes.around_act
    call.around_pass = episodes.around_pass
    return call, sizes


def _call(infer: Callable, sizes: list[int] | None, collate: bool, seeded: bool) -> Callable[[Any], Any]:
    """The act function called directly (_checked): one act's observation in, its answer out; or, with batch sizes,
    the acts that run together - stacked into one batch as a deployment's are (collate; each alone where they do not
    stack), or as a list (collate=False) - their answers out one an act. A robot's act has no seed, as on the platform;
    a policy whose infer takes one is also given `seed=` when sequence_ai.engine.optimize checks its speed-ups, so its
    noise is the same from one run to the next."""
    if sizes is None:
        if not seeded:
            return infer

        def one(observation: Any, seed: int | None = None) -> Any:
            return infer(observation, seed=seed)

        return one

    from sequence_ai.engine import stack

    least = sizes[0]

    def batch(observations: list, seed: list | None = None) -> list:
        n = len(observations)
        seeds = list(seed) if seed is not None else [None] * n
        kwargs = {"seed": seeds} if seeded else {}
        if not collate:
            return list(infer(list(observations), **kwargs))
        try:
            together = stack.stack(observations)
        except stack.Unstackable:
            if all(each is observations[0] for each in observations):
                raise
            return [batch([one] * least, [own] * least)[0] for one, own in zip(observations, seeds)]
        return stack.unstack(infer(together, **kwargs), n)

    return batch


class _Begun:
    """Episodes begun, or gone on with, their observations handed over, for the acts that answer them: what _played is
    called with. `earlier`: the acts answered on the way to theirs - the sample's acts before them that their episodes
    had not answered yet - which sequence_ai.engine.optimize counts among the acts its checks played."""

    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.earlier = 0


class _Lane:
    """One episode the checks play the sample in (_Episodes): its id, the calls of the sample it has made by their kind
    - "observe" for an observation handed over, "act" for an act answered, in the sample's order - and how many
    observations it was handed, the next one's seq."""

    def __init__(self, episode: str) -> None:
        self.episode, self.kinds, self.seen = episode, [], 0

    @property
    def made(self) -> int:
        """How many of the sample's calls it has made."""
        return len(self.kinds)

    def goes_on_to(self, kinds: list) -> bool:
        """Whether an act after calls of these kinds, in their order, goes on from where this episode is: what it made
        is the first of them. An example whose calls are not the sample's as this episode made them - one of
        observations alone, the acts between them left out - has an episode of its own."""
        return self.made <= len(kinds) and kinds[:self.made] == self.kinds


class _Episodes:
    """A policy's acts answered in episodes, by the platform's adapter (sequence_ai.engine.adapter), as the sample
    plays them: an episode begun (its @seq.on_episode, phase "start"), the sample's calls before an act made in their
    order - its observations handed over, to its observe function or kept as the latest, and its earlier acts answered,
    their answers dropped - then the act answered. Within a pass of the checks (around_pass) the next act goes on in
    the episode the act before it was answered in, and an episode is ended (phase "end") once the pass needs it no more;
    outside one, each act's episode is begun for it and ended after it. The act alone is what
    sequence_ai.engine.optimize times: the rest is `around_act` (that module's notes)."""

    def __init__(self, adapter: Any, sizes: list[int] | None) -> None:
        self._adapter, self._sizes, self._number = adapter, sizes, itertools.count()

        self._lanes: list[_Lane] | None = None

    @contextlib.contextmanager
    def around_pass(self) -> Iterator[None]:
        """A pass of the checks over the sample's acts, played in their order (sequence_ai.engine.optimize): within it
        each act goes on in the episode that answered the sample's acts before it, a new one begun where none did - its
        first act, or one played again -, and every episode it began ended as it ends. A pass within a pass is the
        outer one's."""
        if self._lanes is not None:
            yield
            return
        self._lanes = []
        try:
            yield
        finally:
            lanes, self._lanes = self._lanes, None
            for lane in lanes:
                self._adapter.episode_reset(lane.episode)

    @contextlib.contextmanager
    def around_act(self, item: Any) -> Iterator[_Begun]:
        """One act's episode, or a batch's, each played up to its act as its example says - the sample's observations
        handed over and its earlier acts answered, in their order, those its episode has not made yet -; ended after the
        act outside a pass, and whatever the pass where the act or a call before it failed."""
        examples = [item] if self._sizes is None else item
        lanes = self._lanes_for(examples)
        begun = _Begun([lane.episode for lane in lanes])
        answered = False
        try:
            for lane, example in zip(lanes, examples):
                begun.earlier += self._up_to(lane, example["calls"])
            yield begun
            answered = True
        finally:
            for lane in lanes:
                lane.kinds.append("act")
                if not answered or self._lanes is None:
                    self._end(lane)

    def _lanes_for(self, examples: list) -> list[_Lane]:
        """Each example's episode: outside a pass, a new one; within one, the episode the pass has played furthest that
        is not past the example's act - a new one where none is - and every other episode it left open ended, as no act
        after this one comes back to it (a pass plays the sample's acts in their order)."""
        if self._lanes is None:
            return [self._new() for _ in examples]
        free = list(self._lanes)
        chosen: list[_Lane | None] = []
        for example in examples:
            kinds = [_kind(made) for made in example["calls"]]
            fits = [lane for lane in free if lane.goes_on_to(kinds)]
            lane = max(fits, key=lambda one: one.made, default=None)
            if lane is not None:
                free.remove(lane)
            chosen.append(lane)
        for lane in free:
            self._end(lane)
        return [lane if lane is not None else self._new() for lane in chosen]

    def _new(self) -> _Lane:
        """A new episode, kept by the pass where there is one."""
        lane = _Lane(f"seq-checked-{next(self._number)}")
        if self._lanes is not None:
            self._lanes.append(lane)
        return lane

    def _end(self, lane: _Lane) -> None:
        """An episode ended (phase "end"), and the pass's no more."""
        if self._lanes is not None and lane in self._lanes:
            self._lanes.remove(lane)
        self._adapter.episode_reset(lane.episode)

    def _up_to(self, lane: _Lane, calls: list) -> int:
        """The calls `calls` holds that `lane`'s episode has not made yet, made in their order - each observation handed
        over, each act answered (_earlier): how many acts that answered."""
        acts = 0
        for made in calls[lane.made:]:
            if _kind(made) == "observe":
                self._adapter.observe(made[1], episode_id=lane.episode, seq=lane.seen)
                lane.seen += 1
            else:
                self._earlier(lane.episode)
                acts += 1
            lane.kinds.append(_kind(made))
        return acts

    def _earlier(self, episode: str) -> None:
        """An act the sample makes before the one checked, answered as that episode's robot would be answered, no seed
        of its own (the run's random state, set before it): its answer dropped, or what it failed with raised."""
        from sequence_ai.engine.batcher import output_of

        latest = self._latest(episode)
        if self._sizes is None:
            self._adapter.infer(seed=None, episode_id=episode, latest=latest)
            return

        answers = self._adapter.infer_batch(seeds=[None], episode_ids=[episode], params=[None],
                                            latest=None if latest is None else [latest])
        for answer in answers:
            output_of(answer)

    def act(self, begun: _Begun, seed: Any) -> Any:
        """The act of each episode begun: one's answer, or a batch's, one an act - or what one of them failed with,
        raised."""
        from sequence_ai.engine.batcher import output_of

        ids = begun.ids
        if self._sizes is None:
            return self._adapter.infer(seed=seed, episode_id=ids[0], latest=self._latest(ids[0]))
        latest = [self._latest(episode) for episode in ids]
        answers = self._adapter.infer_batch(seeds=list(seed) if seed is not None else [None] * len(ids),
                                            episode_ids=ids, params=[None] * len(ids),
                                            latest=None if None in latest else latest)
        return [output_of(answer) for answer in answers]

    def _latest(self, episode: str) -> Any:
        """The episode's latest observation as its server reads it for a robot-arm preset's act function; None for any
        other, which the adapter reads."""
        if self._adapter.io_mode == "raw" or not self._adapter.takes_latest:
            return None
        from sequence_ai.base import Observation

        return Observation.model_validate(self._adapter.latest(episode))


def _played(item: Any, seed: Any = None, *, episodes: _Episodes, **_named: Any) -> Any:
    """What _checked makes of a policy that keeps its episodes: an example in (_examples) - with batch sizes, a list
    of them - and its answer out, or theirs. Within `around_act`, it is handed the episodes that made begun.
    `_named`: the policy's act function, held by the name its modules are found under (_checked)."""
    if isinstance(item, _Begun):
        return episodes.act(item, seed)
    with episodes.around_act(item) as begun:
        return episodes.act(begun, seed)



TIMED_CALLS = 100


def time_acts(folder: str | os.PathLike, name: str | None = None, *, weights: list[str] | None = None,
              api_key: str | None = None, base_url: str | None = None, runs: int = TIMED_CALLS,
              cuda_graphs: bool | None = None, whole_graph: bool | None = None, torch_compile: bool = False,
              fused_kernels: bool = False, tensorrt: bool = False, precision: str | None = None,
              tolerance: Any = None) -> int:
    """`sequence serve --time`: the folder's policy built as `sequence serve` builds it and warmed up as it warms up - the
    speed-ups that keep its answers the same tried, and kept where faster - then timed on its sample episode on this
    machine: each batch size's first call (a compile in it) and the p50, p95 and p99 of `runs` more, the speed-ups kept
    and the GPU memory held. Nothing is served: what a robot's act would take here, known before deploying it."""
    from sequence_ai.engine.optimize import check_switches
    from sequence_ai.engine.serve import time_policy

    import time as _clock

    speedups = dict(cuda_graphs=cuda_graphs, whole_graph=whole_graph, torch_compile=torch_compile,
                    fused_kernels=fused_kernels, tensorrt=tensorrt, precision=precision, tolerance=tolerance)
    check_switches(**speedups)
    began = _clock.perf_counter()
    served = build(folder, name, weights=weights, api_key=api_key, base_url=base_url)
    load_s = _clock.perf_counter() - began
    try:
        if served.example is None:
            print(f"{served.name} has no @sample: --time times the policy on its sample episode's observations")
            return 2
        said = time_policy(served.call, runs=runs, batch=served.batch, example=served.example,
                           examples=served.examples, copy=served.copy, **(served.plays or {}), **speedups)
    finally:
        served.shutdown()
    print(_times(served.name, {**said, "load_s": load_s}, runs, batched=served.batch is not None))
    return 0


def _times(name: str, said: dict, runs: int, *, batched: bool) -> str:
    """What `sequence serve --time` prints of time_policy's measure: a line each batch size, the speed-ups and the memory."""
    import math

    from sequence_ai.engine.serve import _duration

    lines = [f"{name}: its @sample on this machine, warmed up as it is served, then {runs} calls of each batch "
             "size", "",
             f"  {'load':<13} {_duration(said['load_s'])}   (its code imported, its class built, its weights read)",
             f"  {'warm-up':<13} {_duration(said['warm_s'])}   (the speed-ups tried - a capture or a compile in it - "
             "and each batch size's first call)"]
    for n, t in said["sizes"].items():
        ms = t["ms"]
        at = [ms[min(len(ms) - 1, max(0, math.ceil(q * len(ms)) - 1))] for q in (0.50, 0.95, 0.99)]
        what = f"batch {n}" if batched else "one act"
        lines.append(f"  {what:<13} p50 {at[0]:.1f} ms   p95 {at[1]:.1f} ms   p99 {at[2]:.1f} ms")
    lines.append(f"  {'speed-ups on':<13} {', '.join(said['on']) or 'none'}")
    card, held = said["card_bytes"], said["torch_bytes"]
    lines.append(f"  {'GPU memory':<13} " + (f"{card / 1e9:.1f} GB in use on its card, {held / 1e9:.1f} GB of it torch's"
                                              if card is not None else
                                              "not read: the policy put nothing on a GPU through torch"))
    return "\n".join(lines)


def serve(folder: str | os.PathLike, name: str | None = None, *, host: str | None = None, port: int = 8000,
          weights: list[str] | None = None, token: str | None = None, tls: bool = False, api_key: str | None = None,
          base_url: str | None = None, cuda_graphs: bool | None = None, whole_graph: bool | None = None,
          torch_compile: bool = False, fused_kernels: bool = False, tensorrt: bool = False,
          precision: str | None = None, tolerance: Any = None, cfg_parallel: bool = False,
          pipeline_parallel: bool = False) -> int:
    """`sequence serve`: build the folder's policy and serve it until stopped (a Ctrl-C, a SIGTERM), then run its
    @seq.shutdown. Before it says it is ready, the speed-ups that keep its answers the same are tried on its sample
    episode's observations and kept where they are faster (sequence_ai.engine.optimize); `cuda_graphs`, `whole_graph`
    False leave one untried. What JAX compiles, and what those checks turned on, are kept on disk for the next start
    (sequence_ai.engine.kept).
    torch_compile, fused_kernels, tensorrt, precision, cfg_parallel (two processes, torchrun --nproc-per-node 2) and
    pipeline_parallel (two or more) change the answers, and are tried only with `tolerance`. `tls`: HTTPS on this
    user's own certificate (sequence_ai.engine.tls), its fingerprint in the line that says how a robot connects."""
    from sequence_ai._core.server_token import token_of
    from sequence_ai.engine import tls as engine_tls
    from sequence_ai.engine.kept import jax_cache
    from sequence_ai.engine.optimize import check_switches
    from sequence_ai.engine import ranks as _ranks
    from sequence_ai.engine.serve import _NoThread, answered_at, robot_url, serve as engine_serve
    from sequence_ai.errors import Conflict

    check_switches(cuda_graphs=cuda_graphs, whole_graph=whole_graph, torch_compile=torch_compile,
                   fused_kernels=fused_kernels, tensorrt=tensorrt, precision=precision, tolerance=tolerance,
                   cfg_parallel=cfg_parallel, pipeline_parallel=pipeline_parallel)




    group = _ranks.from_env()
    if group is not None:
        _ranks.own_card()
    leads = group is None or group.leads
    if leads:
        try:
            answered_at(host, port)
        except OSError as taken:
            raise Conflict(taken.strerror or str(taken)) from None


    certificate = engine_tls.files(True) if tls and leads else None
    pin = engine_tls.fingerprint(certificate[0]) if certificate else None
    jax_cache()
    served = build(folder, name, weights=weights, api_key=api_key, base_url=base_url)
    plays = served.plays or {}
    if plays and served.example is None:
        print(f"{served.name} declares how its answers play, and has no @sample to time its batches on: its robots "
              "are not held or seated by their time")
        plays = {}



    made = secrets.token_urlsafe(16) if token is None and leads and token_of(None) is None else None
    token = made or token
    asks = f', token="{made or "..."}"' if token_of(token) else ""

    pinned = f', fingerprint="{pin}"' if pin else ""




    url, elsewhere = robot_url(host, port, tls=pin is not None)
    who = "a robot on this machine" if elsewhere else "a robot"
    print(f"serving {served.name} on port {port}"
          + (f", in batches of {served.batch}" if served.batch else "")
          + (f", planning each episode every {served.copy.plan_every_s:g} s"
             if served.copy is not None and served.copy.plan_every_s else "")
          + (f", each robot held and seated by its time at {plays['hz']:g} Hz" if plays else "")
          + (f": {who} connects with sequence_ai.connect(\"{url}\"{asks}{pinned})" if leads else ""),
          flush=True)
    if leads and elsewhere:
        print(elsewhere, flush=True)
    ran: list[bool] = []

    def shutdown() -> None:
        if not ran:
            ran.append(True)
            served.shutdown()

    try:
        engine_serve(served.call, host=host, port=port, batch=served.batch, example=served.example, token=token,
                     tls=certificate or False, examples=served.examples, cuda_graphs=cuda_graphs,
                     whole_graph=whole_graph, torch_compile=torch_compile, fused_kernels=fused_kernels,
                     tensorrt=tensorrt, precision=precision, tolerance=tolerance, cfg_parallel=cfg_parallel,
                     pipeline_parallel=pipeline_parallel, copy=served.copy,
                     shutdown=shutdown if served.shuts_down else None, **plays)
    except OSError as failed:
        if failed.errno != errno.EADDRINUSE:
            raise
        raise Conflict(failed.strerror or str(failed)) from None
    except _NoThread as refused:
        raise Conflict(str(refused)) from None
    finally:
        shutdown()
    return 0
