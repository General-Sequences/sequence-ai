"""
Why a request found no GPU, in one sentence each, and the short phrase a queued robot's notice uses.

In one sentence: a refused or queued connect carries `details.reason` and its numbers -> `explain()` turns them into
the sentence a person reads (what is short, how long this robot waited for it, what to do) -> `errors.from_response`
puts that sentence on the exception, and `seq` prints the same words. An account at one of its own limits - Policies,
Inference, GPU Routing, CPU machines - reads the platform's sentence and hint as they came, the same words the console
shows.

WHY one sentence per reason rather than the status code: the ways to be short of a GPU look alike from outside (a 409 or
a 503) and have opposite remedies. The account's own limit is fixed by stopping something of yours, or by asking for
more; GPUs not available right now are not yours to fix, only to wait out; a deployment's one card type, when it is not
available, is waited for - a deployment runs on its one card and never switches - for as long as the platform's start
wait lets it. A caller handed "503" cannot tell which.


Httpx-free and Python 3.9-clean like the rest of the client: it only formats numbers the server sent.
"""

from __future__ import annotations

import math
import random
import sys
from typing import Any, Mapping, Optional

from .late import wait_steps


SHORTFALL = ("gpu_busy", "gpu_low_stock", "deployment_full", "robots_full", "in_line", "queue_timeout")


def count(value: Any) -> str:
    """A GPU count as text, or "unknown" when the platform could not read it. Never a number that reads as "full": an
    account whose usage is unknown is not an account at its limit."""
    if value is None or isinstance(value, bool):
        return "unknown"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "unknown"




_PARTS = (("build", "build checks"), ("shell", "shells"), ("gpu", "GPUs"))


def held(in_use: Optional[Mapping[str, Any]]) -> str:
    """What holds the account's GPUs, each part the platform reports said, 0 among them: 'serving 6, build checks 1,
    shells 0'. GET /v1/account and every gpu_limit_reached answer report them, and they add up to the cards held; a count
    it could not read says 'unknown'; a part the in_use does not carry is left out."""
    u = in_use if isinstance(in_use, Mapping) else {}
    words = f"serving {count(u.get('serving'))}"
    return words + "".join(f", {name} {count(u.get(key))}" for key, name in _PARTS if key in u)


def _when(retry_after_s: Optional[float]) -> str:
    """Give a human retry delay that is at least the server's Retry-After."""
    return f"in about {math.ceil(retry_after_s)} s" if retry_after_s and 0 < retry_after_s < math.inf else "in a minute"







IDLE_S = 300



LOAD_MAX = 0.9


def wait_said(said: Any) -> str:
    """What follows a batching policy's seats of its max_wait_for_batch, as the gateway says it beside them (a deploy's
    summary, the fleet): each robot's wait where it is set, that it is not where it is not; "" for one that does not
    batch, which says nothing of it."""
    if not isinstance(said, dict) or "max_wait_for_batch" not in said:
        return ""
    wait = said["max_wait_for_batch"]
    return (f", each waiting up to {wait:g} s for an answer (max_wait_for_batch)" if wait
            else "; max_wait_for_batch not set")


def duration(seconds: float) -> str:
    """How long a robot waited, as the platform says it: 600 -> "10 min", 90 -> "90 s"."""
    s = int(round(float(seconds)))
    return f"{round(s / 60)} min" if s >= 120 else f"{s} s"




FOLDER = "<folder>"


def runs_too(details: Optional[Mapping[str, Any]]) -> list:
    """The cards the platform names as running this policy too (`other_cards`: one copy fits there as its check measured
    it, its PyTorch build runs there and, under a monthly budget, none is dearer), by name, in its order; [] where it
    names none or a gateway sends none."""
    d = details if isinstance(details, Mapping) else {}
    cards = d.get("other_cards") if isinstance(d.get("other_cards"), list) else []
    return [str(c["gpu"]) for c in cards if isinstance(c, Mapping) and isinstance(c.get("gpu"), str) and c["gpu"]]


def asked_again(seconds: Any, *, when: bool = True) -> str:
    """When the platform asks for a card again (`next_check_in_s`), in words: "" where it said nothing of it. `when`
    False: that it keeps asking, no number said - what a notice printed while a robot waits says, as it says no seconds.
    
"""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return ""
    if not when:
        return "the platform keeps asking"
    return "the platform is asking again now" if seconds < 1 else f"the platform asks again in about {duration(seconds)}"


def deploy_on(cards: list, folder: str = FOLDER) -> str:
    """What its owner may do instead of waiting for its card: the cards a policy runs on too, and the command that
    deploys it on the first of them - "deploy this policy on A100-40GB or A100, which run it too: `sequence deploy
    <folder> --gpu A100-40GB`" -, "" for none. None of them is promised free: a deploy on one asks for that card as any
    deploy does."""
    if not cards:
        return ""
    named = cards[0] if len(cards) == 1 else f"{', '.join(cards[:-1])} or {cards[-1]}"
    return (f"deploy this policy on {named}, which {'runs' if len(cards) == 1 else 'run'} it too: "
            f"`sequence deploy {folder} --gpu {cards[0]}`")


def _named(details: Mapping[str, Any], none: str) -> str:
    """What a robot waits for, as a sentence names it: its card (`none` where the platform names none), "a machine" for a
    policy that runs on no card, which the platform names "cpu"."""
    gpu = str(details.get("gpu") or none)
    return "a machine" if gpu.lower() == "cpu" else gpu


def card_out_said(details: Optional[Mapping[str, Any]], folder: str = FOLDER, *, when: bool = True) -> Optional[str]:
    """What a robot waiting for its card is told while the platform has none of it anywhere (the gateway's
    `every_place_out`): what to do first - keep waiting, or deploy its policy on a card it runs on too, named, with the
    command (`other_cards`) -, then that its card is not available right now and when the platform asks again
    (`next_check_in_s`). None where the platform does not say so (a gateway from before, or a start whose machines may
    still come), whose words stay as they were. `sequence policy status` says the same sentence; `sequence deploy` and
    the console say it in the same words. `when` False: no number of when it asks again (asked_again), for a notice.
    WHY: a robot waited 4 hours for its card told only that it was not available right now, and nothing said what else
    its policy runs on, which the platform's answer had carried since the gateway's 4d63c573. WHY "not available right
    now", never that the card is out:


    """
    d = details if isinstance(details, Mapping) else {}
    if d.get("every_place_out") is not True:
        return None
    again = asked_again(d.get("next_check_in_s"), when=when)
    card = f"{_named(d, 'its card')} is not available right now" + (f"; {again}" if again else "")
    instead = deploy_on(runs_too(d), folder)
    return f"Keep waiting, or {instead}. {card[0].upper()}{card[1:]}." if instead else f"Keep waiting: {card}."



SHOWN_MS = 60.0


def frames_said(facts: Any, max_gpus: bool = True, keeps_up: bool = True) -> Optional[str]:
    """Why one GPU keeps up with no more robots than it does, where a policy reads every frame as it comes (@seq.observe),
    and what its owner may do, of the platform's `frames`: {"ms": one frame's time on the GPU, "per_s": how many a second
    each robot sends, "robots": how many one GPU keeps up with}. None where the platform says none of it: a policy whose
    frames cost it no robot, or a gateway from before. A robot its deployment's max_gpus has no seat for is told it
    (explain), and `sequence policy status` prints it, both this one sentence; `max_gpus` False: a deployment with none
    to raise. serve() says it of its own GPU; `keeps_up` False: one robot's acts beside its frames are more than it."""
    f = facts if isinstance(facts, Mapping) else {}
    ms, per_s, robots = (_positive(f.get(key)) for key in ("ms", "per_s", "robots"))
    if ms is None or per_s is None or robots is None or robots != int(robots):
        return None
    each = f"{ms:g} ms each and " if ms <= SHOWN_MS else ""
    so = f"Every frame is read on the GPU, {each}{per_s:g} a second from each robot, so one GPU"
    if ms * per_s >= 1000.0 or not keeps_up:

        return f"{so} does not keep up with even one robot. Send smaller frames or fewer of them."
    return (f"{so} keeps up with {int(robots)} robot{'s' if robots != 1 else ''}. Send smaller frames or fewer of them"
            f"{', or raise max_gpus' if max_gpus else ' to fit more on one'}.")


def _positive(value: Any) -> Optional[float]:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if number and 0 < value < math.inf else None


def explain(details: Optional[Mapping[str, Any]], *, retry_after_s: Optional[float] = None) -> Optional[str]:
    """The sentence for a shortfall `details` block, or None when its reason is not one of SHORTFALL.

    `retry_after_s` is the response's Retry-After, used where the sentence says when to try again."""
    d = details if isinstance(details, Mapping) else {}
    reason = d.get("reason")
    queued = d.get("queue_position") is not None
    in_line = f"you are queued at position {count(d.get('queue_position'))}"
    if reason == "gpu_busy" and not (queued and d.get("gpu")):
        return ("Its card is not available right now (your account's limit is not the problem); "
                + (f"{in_line}." if queued else f"try again {_when(retry_after_s)}."))
    if reason == "in_line":


        return ("Every seat on this deployment's workers is taken; "
                + (f"{in_line}." if queued else f"try again {_when(retry_after_s)}."))
    if reason in ("gpu_low_stock", "gpu_busy"):




        named, waited = _named(d, "This card"), d.get("waited_s")
        gpu = named[0].upper() + named[1:]
        if queued:

            most = d.get("queue_timeout_s")
            up_to = f", for up to {duration(most)}" if isinstance(most, (int, float)) else ""
            stands = f"{in_line} for one{up_to}, and nothing is billed while you wait."
            out = card_out_said(d)

            return (f"{out} {stands[0].upper()}{stands[1:]}" if out is not None
                    else f"{gpu} is not available right now; {stands}")
        refused = not isinstance(waited, (int, float))
        said = f"{gpu} is not available right now" if refused else \
            f"{gpu} was not available in the {duration(waited)} this robot waited"
        again = f"try again {_when(retry_after_s) if refused else 'in a minute'}"

        instead = deploy_on(runs_too(d)) if d.get("every_place_out") is True else ""
        return f"{again[0].upper()}{again[1:]}, or {instead}. {said}." if instead else f"{said}; {again}."
    if reason == "deployment_full":
        cap = f"max_gpus={count(d.get('max_gpus'))}"
        frames = frames_said(d.get("frames"))
        return (f"This deployment already holds its {cap} GPUs and every slot is taken; "
                + (f"{in_line}." if queued else
                   "raise its max_gpus with `sequence policy set <name> max_gpus=N`, or try again when a robot finishes.")
                + (f" {frames}" if frames else ""))
    if reason == "robots_full":


        return (f"This deployment already has its max_robots={count(d.get('max_robots'))} robots connected; "
                + (f"{in_line}." if queued else
                   "raise its max_robots with `sequence policy set <name> max_robots=N`, or try again when a robot "
                   "finishes."))
    if reason == "queue_timeout":
        waited = d.get("waited_s")
        took = f"Waited {float(waited):.0f} s" if isinstance(waited, (int, float)) else "Waited"
        return f"{took} in the queue and no slot freed up, so nothing is held; try again later."
    return None


def queue_phrase(reason: Optional[str], details: Optional[Mapping[str, Any]] = None) -> str:
    """Why a robot is queued, as the few words its notice carries; one in line for a card the platform has none of
    anywhere (its answer's `details`, card_out_said) hears which card, one for a machine of the platform's own that is at
    its limit, which one that is - an agent or a policy the platform runs."""
    d = details if isinstance(details, Mapping) else {}
    named = _named(d, "its card")
    if reason == "gpu_low_stock" and (d.get("every_place_out") is True or named == "a machine"):
        return f"{named} is not available right now"
    if reason == "platform_full" and d.get("scope") == "model" and d.get("model"):
        return f"{d['model']} is at the most machines it may use now"
    return {"gpu_busy": "its card is not available right now",
            "gpu_low_stock": "its card is not available right now",
            "gpu_limit_reached": "your account's GPUs in Inference are all in use",
            "container_limit_reached": "your account's CPU machines are all in use",
            "deployment_full": "the deployment holds its max_gpus and every slot is taken",
            "robots_full": "the deployment has its max_robots robots connected",
            "in_line": "every seat on the deployment's workers is taken",




            "platform_full": "this robot-use agent is at the most machines it may use now"}.get(
                reason or "", "waiting for a free slot")








QUEUE_POLL_MIN_S = 2.0
QUEUE_POLL_MAX_S = 30.0



HEAD_POLL_MIN_S = 1.0


def queue_wait(exc: Any) -> float:
    """Seconds before a queued robot (an `Unavailable` with `.queued`) polls again: the server's Retry-After, floored for
    the rate limit (less for the head of the line), capped, jittered."""
    asked = exc.retry_after_s if exc.retry_after_s and exc.retry_after_s > 0 else 5.0
    floor = HEAD_POLL_MIN_S if getattr(exc, "queue_position", None) == 1 else QUEUE_POLL_MIN_S
    return min(QUEUE_POLL_MAX_S, max(floor, asked)) * random.uniform(1.0, 1.2)


def queue_eta(exc: Any) -> Optional[float]:
    """The server's estimate of the wait, when it sent one (`eta_s`); else None. Never its Retry-After: that is when to
    ask again, and read as an estimate it told a robot "about 5s" for a wait of minutes.
    """
    eta = exc.details.get("eta_s")
    return float(eta) if isinstance(eta, (int, float)) and not isinstance(eta, bool) else None


def default_queue_notice(position: Optional[int], eta_s: Optional[float], waited_s: float,
                         reason: Optional[str], details: Optional[Mapping[str, Any]] = None) -> None:
    """Say that the robot is in line for a slot, and why — the queue's counterpart of the warming notice, called on every
    poll so a long wait reads as progress.
    On stderr: a robot's program writes its own data to stdout, and fifteen of these lines at the head of its JSON broke
    the parse."""
    where = f"position {position}" if position is not None else "in line"







    print(f"[sequences] queued for a seat: {where} — {queue_phrase(reason, details)}", file=sys.stderr, flush=True)
