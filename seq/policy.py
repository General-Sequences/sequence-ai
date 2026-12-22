"""
The class-level decorators: `@seq.policy(...)` (infra spec + registration) and `@seq.concurrent(...)` (the
sole concurrency entrypoint).

WHY `@seq.policy` is where registration happens: applying it is the "registration time" the goal keeps
referring to — the moment we introspect the class, validate everything, and attach a `PolicyRegistration`.
Everything that is malformed is rejected HERE, not deferred to when the harness loads the class.



"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, TypeVar



from seq.errors import PolicyDefinitionError

_T = TypeVar("_T", bound=type)



_ALLOWED_KWARGS = frozenset({

    "image", "weights", "secrets",







    "hz", "action_chunk_valid_len", "action_chunk_replan_at",



    "max_wait_for_batch",


    "perception",





    "arm",

    "name",

    "models",


    "init",



})


_NOT_A_KWARG = {
    "concurrency": "@seq.concurrent(sizes=[1, 2, 4, 8]) on the @seq.infer method",


    "robot": "arm=, the id of the arm it was made for (franka-panda, ur5e, ...)",

    "control": 'arm= alone: each action says what it is by its key, {"joints": ...}, {"ee_delta": ...} or '
               '{"ee_pose": ...}, its gripper beside it',


    "max_robots": "`sequence deploy --max-robots N`, or `sequence policy set <name> max_robots=N` once it is deployed",
}







_TEMPLATE_NAMED = re.compile(r"published version of the ([a-z0-9][a-z0-9-]*) template\b")
_NEWEST = re.compile(r"^## (v[0-9]+)\b", re.M)


def _template_of(made_in: str | None) -> tuple[str, str | None] | None:
    """The official template, and its version when said, whose folder `made_in` - the file that applied @seq.policy -
    is in, as that folder's CHANGELOG.md names them; None for a policy of one's own: no file (a notebook), no
    CHANGELOG.md beside it, or one no template's.

    WHY the CHANGELOG.md: `sequence init` writes the template's files and nothing else (template_fetch.unpack), so the
    template's own notes are the one thing in the folder that says which template it is. Whether its code was changed
    since is not in the folder at all - the platform tells it from the code a deploy sends, compared with the
    template's published files - so it is never guessed here."""
    if not made_in:
        return None
    try:
        text = (Path(made_in).parent / "CHANGELOG.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    named = _TEMPLATE_NAMED.search(text)
    if named is None:
        return None
    newest = _NEWEST.search(text)
    return named.group(1), (newest.group(1) if newest else None)


def _robot_refused(made_in: str | None) -> str:
    """What `robot=` is refused with, by where it is written.

    In one sentence: a folder `sequence init` wrote before 0.68 (_template_of) → init the template again first, which gets
    its current version, arm= included → then the other way, arm= by hand, with what it costs: a template whose code is
    changed deploys as its owner's own copy, its weights copied into their storage, its first deploy making that copy
    → anywhere else, a policy of one's own: arm= alone, as since 0.68.

    WHY init first: an official template's folder whose robot= was turned into arm= by hand is a changed template, and
    deploys as its owner's copy where the same template, init again, deploys on the platform's. Whether the folder's
    code was changed already cannot be told here (_template_of), so both ways are said, the init first.
    


"""
    template = _template_of(made_in)
    if template is None:
        return f"'robot' is not a @seq.policy argument; use {_NOT_A_KWARG['robot']}"
    name, version = template
    which = f"{version} of the {name} template" if version else f"the {name} template"

    return (f"'robot' is not a @seq.policy argument since sequence-ai 0.68, and this folder is {which}, from sequence init "
            f"before then: sequence init {name} <new folder> gets its current version.\n"
            f"Or write arm= in place of robot=, the id of the arm it was made for (franka-panda, ur5e, ...): a template "
            f"whose code is changed, by this too, deploys as your own copy - its weights are copied into your storage, "
            f"and its first deploy makes that copy first.")






DEPLOY_KWARGS = {"gpu": "--gpu", "cpu": "--cpu", "memory": "--memory", "max_gpus": "--max-gpus",
                 "min_workers": "--min-workers", "buffer_workers": "--buffer-workers",
                 "gpus_per_replica": "--gpus-per-replica", "replica_start": "--replica-start"}


def _deploy_kwargs_dropped(kwargs: dict[str, Any]) -> dict[str, Any]:
    """`kwargs` without the deploy's items (DEPLOY_KWARGS), each dropped wherever the policy is imported, said in one line
    on stderr: on the platform, whose deployment request holds them (its worker's log), and on this machine - `sequence
    serve`, which needs none, and `sequence deploy`, whose command names its card (it is refused without --gpu:
    sequence-cloud's deploy_items NEEDS_GPU) and which says the card's price once it is ready.

    Before: anywhere but the platform a policy naming one was refused, so a policy of 0.64's that ran on the platform
    as it was would not `sequence serve` here, nor import in a test, until its author deleted them - a change asked of
    them for nothing that changes what it does.

 
"""
    moved = [k for k in kwargs if k in DEPLOY_KWARGS]
    if not moved:
        return kwargs
    from seq.image import _on_platform

    flags = " ".join(f"{DEPLOY_KWARGS[k]} {kwargs[k]}" for k in moved)
    them = "it" if len(moved) == 1 else "them"
    name = f" {kwargs['name']}" if kwargs.get("name") else ""
    if _on_platform():


        print(f"@seq.policy{name} no longer takes {', '.join(moved)}: ignored here, as its deployment sets {them} "
              f"(sequence deploy <folder> {flags}).", file=sys.stderr)
    else:



        print(f"@seq.policy{name} no longer takes {', '.join(moved)}: ignored - sequence serve needs none, and a "
              f"deployment takes {them} on the deploy command (sequence deploy <folder> {flags}).", file=sys.stderr)
    return {k: v for k, v in kwargs.items() if k not in DEPLOY_KWARGS}



PLAYS_HOW = ("@seq.policy(hz=15, action_chunk_valid_len=15, action_chunk_replan_at=8) - hz the steps a second its "
             "answers play at, action_chunk_valid_len the steps of an answer that are valid, action_chunk_replan_at the "
             "step, counted from when its act is sent, at which its robot asks for the next answer (its last valid "
             "step when unset)")


HZ_NEEDED = f"@seq.policy needs hz=, the steps a second its answers play at: {PLAYS_HOW}"

PERCEPTION_HZ_NEEDED = ("@seq.policy(perception=True) needs hz=, the frames a second its robots send: "
                        "@seq.policy(perception=True, hz=10) - and no action chunk, which a perception policy has "
                        "none of")


def _reject_bad_kwarg_names(kwargs: dict[str, Any], *, made_in: str | None = None) -> None:
    """Raise a readable error for any not-a-kwarg / unknown name, BEFORE building the spec.

    WHY name-check before pydantic: pydantic's `extra=forbid` would also reject unknowns, but with a generic message. A
    user who typed `gpuu=` deserves to be told the names there are.
    `made_in` is the file that applied @seq.policy, which robot='s refusal reads its folder by (_robot_refused).
    """
    for name in kwargs:

        if name in _NOT_A_KWARG:
            raise PolicyDefinitionError(
                _robot_refused(made_in) if name == "robot"
                else f"{name!r} is not a @seq.policy argument; use {_NOT_A_KWARG[name]}"
            )


        if name not in _ALLOWED_KWARGS:
            raise PolicyDefinitionError(
                f"@seq.policy got unknown argument {name!r}; "
                f"allowed: {', '.join(sorted(_ALLOWED_KWARGS))}"
            )





CONCURRENT_WHAT = ("the batch sizes its infer is called with, ascending, 1 first: a copy seats as many robots as the "
                   "largest of them whose batch answers within the time one answer plays")
CONCURRENT_HOW = f"write @seq.concurrent(sizes=[1, 2, 4, 8]) on the @seq.infer method - {CONCURRENT_WHAT}"
_MOST = 256

def policy_sizes(sizes: Any) -> list[int]:
    """A policy's batch sizes as `@seq.concurrent(sizes=...)` lists them on its infer: whole numbers from 1 to _MOST,
    each once, ascending, 1 first - an act that finds no other robot's to join goes as a batch of 1."""
    if (not isinstance(sizes, (list, tuple)) or not sizes
            or any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= _MOST for n in sizes)):
        raise PolicyDefinitionError(f"@seq.concurrent(sizes=...) lists whole numbers from 1 to {_MOST}, got {sizes!r}: "
                                    f"{CONCURRENT_HOW}")
    listed = list(sizes)
    if listed != sorted(set(listed)) or listed[0] != 1:
        raise PolicyDefinitionError(
            f"@seq.concurrent(sizes={listed!r}) lists each size once, ascending, 1 first - sizes="
            f"{sorted({1, *listed})}: an act that finds no other robot's to join goes as a batch of 1")
    return listed


def concurrent(fn: Any = None, *, sizes: Any = None, collate: Any = True) -> Callable[[Any], Any]:
    """`@seq.concurrent(sizes=[1, 2, 4, 8])` on the `@seq.infer` method (above or below it) - how one worker serves
    robots. Without it a worker serves one robot a copy, infer taking one observation, as ever. With it infer takes
    the acts that run together as one batch, in the sizes it lists alone (each 1 to 256, ascending, 1 first: what its
    own code is built for, which only its author knows; a JAX policy compiles each): their inputs stacked by the
    platform - each array along a new first axis, numbers too, text a list, a window whose first axis differs padded
    with `<key>_mask` beside it; a picture is never padded, and acts whose pictures differ in size or type go in calls
    of their own - each inference parameter one value (acts that set others go in calls of their own, each padded to a
    listed size with its last act's inputs and seed, rows no act gets back), `seed` a list of the batch's rows and
    `episode` of its acts' own episodes; it returns one batch, its arrays a row an act, or a list of answers in
    the same order, and the platform splits it back. `collate=False` hands infer the acts as a list - each argument
    a list, one entry an act - for a policy that batches them in its own code. Its version's build check times each
    listed size, and the GPU memory it holds, on the class's sample episode (@seq.sample), which it needs; a worker on
    that card seats by those timings, and one on another card serves a robot a copy while it times them beside it.



    A copy seats as many robots, 64 at most, as the largest listed size whose batch
    answers within the time its robots can wait for an answer - the steps from action_chunk_replan_at to
    action_chunk_valid_len, at hz (@seq.policy) - and holds an early act within that time, so they fall into one batch;
    acts that fill no listed size go as the sizes that fit them (3 of [1, 2, 4] as 2, then 1); a policy that asks at
    its last valid step, or declares no action_chunk_valid_len, batches no robots, one robot a copy. One slow enough
    that this leaves no room for a batch sets max_wait_for_batch (@seq.policy(max_wait_for_batch=1.7), or `sequence
    policy set <name> max_wait_for_batch=1.7` once it is deployed): how long, in seconds and up to 60, a robot waits for
    an answer from when it sends its act, so that its act can share a batch with other robots'. A copy then seats its
    robots by that wait in place of those steps. When no copy can take a new robot, another worker starts within
    max_gpus.

    The declaration rides on the function (`__seq_concurrent__`) and `@seq.policy` puts it into the deploy request
    (PolicySpec.concurrency). gpus_per_replica and replica_start are the deploy's (`sequence deploy --gpus-per-replica N
    --replica-start one_by_one`).


"""

    if fn is not None or sizes is None:
        raise PolicyDefinitionError(f"@seq.concurrent needs sizes: {CONCURRENT_HOW}")
    if (not isinstance(sizes, (list, tuple)) or not sizes
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes)):


        raise PolicyDefinitionError(f"@seq.concurrent(sizes=...) on a policy's infer lists whole numbers from 1 to "
                                    f"{_MOST}, got {sizes!r}: {CONCURRENT_HOW}")

    if not isinstance(collate, bool):
        raise PolicyDefinitionError(f"@seq.concurrent(collate=...) is True - infer handed one batch, the platform "
                                    f"stacking it - or False, the acts as a list for its own code to batch; got "
                                    f"{collate!r}")



    declared = {"sizes": list(sizes), "collate": collate}

    def decorator(target: Any) -> Any:

        if isinstance(target, type):
            raise PolicyDefinitionError(f"@seq.concurrent goes on the @seq.infer method, not on the class "
                                        f"{target.__name__}: {CONCURRENT_HOW}. A worker's card groups are the "
                                        "deploy's: sequence deploy --gpus-per-replica N --replica-start one_by_one")

        getattr(target, "raw_fn", target).__seq_concurrent__ = dict(declared)
        return target

    return decorator


def _first_error(exc: Exception) -> str:
    """A pydantic ValidationError's first message, without pydantic's URL footer; any other exception as itself."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            first = errors()[0]
            where = ".".join(str(p) for p in first.get("loc") or ())
            return f"{where}: {first['msg']}" if where else str(first["msg"])
        except Exception:
            pass
    return str(exc)



def policy(*args: Any, **kwargs: Any) -> Callable[[_T], _T]:
    """`@seq.policy(hz=..., action_chunk_valid_len=..., ...)` — capture the policy's declaration and register the class.

    WHY it must be called with parens (never bare `@seq.policy`): a policy has no valid zero-arg form — at
    minimum `hz` is required — so a bare application is always a mistake. Where it runs is none of it: `sequence serve`
    serves it on the machine it is typed on, `sequence deploy <folder> --gpu L4` on the platform's card.
    """
    from seq._partial import keeping, refused



    if args:
        error = PolicyDefinitionError(
            "@seq.policy must be called with arguments: @seq.policy(hz=..., action_chunk_valid_len=..., ...)"
        )
        if len(args) == 1 and isinstance(args[0], type) and not kwargs and keeping():
            from seq.registry import _REG_ATTR

            return refused(args[0], _REG_ATTR, error)
        raise error
    try:
        kwargs = _deploy_kwargs_dropped(kwargs)

        _reject_bad_kwarg_names(kwargs, made_in=sys._getframe(1).f_globals.get("__file__"))
        if "hz" not in kwargs:
            raise PolicyDefinitionError(PERCEPTION_HZ_NEEDED if kwargs.get("perception") else HZ_NEEDED)
        bad = None
    except PolicyDefinitionError as exc:
        if not keeping():
            raise
        bad = exc

    def decorator(cls: _T) -> _T:


        from seq.registry import _REG_ATTR, applied_by, build_registration

        if bad is not None:
            return refused(cls, _REG_ATTR, bad)
        handle = _handle_as_base(cls)
        if handle is not None:

            if keeping():
                return refused(cls, _REG_ATTR, handle)
            raise handle


        return build_registration(cls, kwargs, applied=applied_by(sys._getframe(1)))

    return decorator


def _handle_as_base(cls: Any) -> PolicyDefinitionError | None:
    """The refusal of a policy class built on sequence_ai.Policy - the handle sequence_ai.connect() returns to a robot,
    not a base for a policy - else None.

    WHY: `class P(sequence_ai.Policy)` under @seq.policy read as a policy whose constructor wants a transport and a
    model, and was refused with "init={"transport": ..., "model": ...}" - a way on to a policy that cannot work. Once
    code says `import sequence_ai` alone, `seq.Policy` written as `sequence_ai.Policy` is the slip to expect.
    



    The handle is read from the modules imported already, never imported for this: a class cannot be built on it
    unless it was."""
    module = sys.modules.get("sequence_ai.act.policy")
    handle = getattr(module, "Policy", None)
    if not (isinstance(handle, type) and isinstance(cls, type) and issubclass(cls, handle)):
        return None
    return PolicyDefinitionError(
        f"{cls.__name__} is built on sequence_ai.Policy, which is what sequence_ai.connect() returns to a robot, not a "
        f"base for a policy: a policy needs none - write `class {cls.__name__}:` under @seq.policy(...)")
