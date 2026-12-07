"""
Kept for the imports of sequence-ai 0.54.1 to 0.67.4 and of sequence-cloud 0.67.0 to 0.67.4 alone: each of them imports
this module or its names as it is imported itself, and each takes the newest sequence-base below 0.9, so without it
none of them imports. New code does not use it: adapters are gone from sequence-ai 0.68.0 on, from the platform and
from the contract - no schema is exported for one, and SeqFlags has no member for their bit (its ACTION attribute is
kept for the same releases). Nothing in this package reads it, and it is left out of every __all__. Its code is
0.8.15's.





An adapter's pairs, as those releases wrote them: the benchmark and policy pairs a registered adapter converted
between, each side an account's name, `template:<name>` (anything made from that template) or `*` (any one), or "any"
for every pair.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Union

from pydantic import BaseModel, ConfigDict

ANY = "any"
WILDCARD = "*"
TEMPLATE = "template:"
MAX_PAIRS = 64



_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_TEMPLATE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


class AdapterPair(BaseModel):
    """One pair an adapter converts between: its benchmark side and its policy side, each an account's name,
    `template:<name>` or `*`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark: str
    policy: str


Pairs = Union[Literal["any"], list[AdapterPair]]

_EXAMPLE = 'pairs=[("libero-10", "my-pi05"), ("template:libero-spatial", "*")], or pairs="any"'


def _side(value: Any, which: str, i: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"pair {i}: its {which} is {value!r}, not a name")
    side = value.strip()
    if side == WILDCARD:
        return side
    if side.startswith(TEMPLATE):
        if not _TEMPLATE_NAME.fullmatch(side[len(TEMPLATE):]):
            raise ValueError(f"pair {i}: {which} {value!r}: a template is template:<name>, an official template's name "
                             "(lowercase letters, digits or '-'), e.g. template:libero-10")
        return side
    if not _NAME.fullmatch(side):
        raise ValueError(f"pair {i}: {which} {value!r} is no name: 1-64 letters, digits, '.', '_' or '-', starting "
                         "with a letter or digit - or template:<name>, or *")
    return side


def parse_pairs(value: Any) -> Pairs:
    """`"any"`, or the pairs as [(benchmark, policy), ...] or [{"benchmark", "policy"}, ...] → "any" or [AdapterPair,
    ...] in their order, each once. Raises ValueError saying which pair and which side is wrong; None and [] are wrong
    too - an adapter says which pairs it is for, or "any"."""
    if isinstance(value, str):
        if value == ANY:
            return ANY
        raise ValueError(f"pairs is {value!r}: write the (benchmark, policy) pairs the adapter converts between - "
                         f"{_EXAMPLE}")
    if value is None:
        raise ValueError(f"the adapter declares no pairs: say which benchmark → policy pairs it converts between - "
                         f"{_EXAMPLE}")
    try:
        items = list(value)
    except TypeError:
        raise ValueError(f"pairs is {value!r}, not a list of (benchmark, policy) pairs - {_EXAMPLE}") from None
    if not items:
        raise ValueError(f"pairs is empty: name at least one (benchmark, policy) pair - {_EXAMPLE}")
    out: list[AdapterPair] = []
    for i, item in enumerate(items, 1):
        if isinstance(item, AdapterPair):
            bench, policy = item.benchmark, item.policy
        elif isinstance(item, dict) and set(item) == {"benchmark", "policy"}:
            bench, policy = item["benchmark"], item["policy"]
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            bench, policy = item
        else:
            raise ValueError(f"pair {i} is {item!r}: a pair is (benchmark, policy)")
        pair = AdapterPair(benchmark=_side(bench, "benchmark", i), policy=_side(policy, "policy", i))
        if pair not in out:
            out.append(pair)
    if len(out) > MAX_PAIRS:
        raise ValueError(f"{len(out)} pairs; at most {MAX_PAIRS} - template:<name> or * names many at once")
    return out


def as_json(pairs: Pairs | None) -> str | list[dict] | None:
    """The pairs as the wire, the API and the table carry them: "any", [{"benchmark", "policy"}, ...], or None (a
    version registered before pairs)."""
    if pairs is None or pairs == ANY:
        return pairs
    return [p.model_dump() for p in pairs]


def _stored(pairs: Any) -> Pairs | None:
    """Pairs as kept (as_json's form) or as parsed; None for none - never raises on what parse_pairs once accepted."""
    if pairs is None or pairs == ANY:
        return pairs
    return [p if isinstance(p, AdapterPair) else AdapterPair(**p) for p in pairs]


def image_templates(image: Any) -> set[str]:
    """The templates an image installs the files of - each `template_files` step's template, the line a new project's entry
    file gets from its template and a user who edits the code keeps: what makes a benchmark or a policy one of the
    template's for `template:<name>`. `image`: an ImageSpec, or its dict as a request or a stored spec carries it."""
    if image is None:
        return set()
    steps = image.get("steps") if isinstance(image, dict) else getattr(image, "steps", None)
    out: set[str] = set()
    for step in steps or ():
        files = step.get("template_files") if isinstance(step, dict) else getattr(step, "template_files", None)
        name = files.get("template") if isinstance(files, dict) else getattr(files, "template", None)
        if isinstance(name, str) and name:
            out.add(name)
    return out


def side_matches(side: str, name: str, templates: Iterable[str] = ()) -> bool:
    """Whether one side of a pair is this benchmark or policy: `*`; `template:<t>` for one made from t; or its name."""
    if side == WILDCARD:
        return True
    if side.startswith(TEMPLATE):
        return side[len(TEMPLATE):] in set(templates or ())
    return side == name


def _rank_side(side: str) -> int:
    return 3 if side == WILDCARD else 1 if side.startswith(TEMPLATE) else 0


def rank(hit: AdapterPair | str) -> int:
    """How specific a matching pair is, the most specific lowest: name and name 0, name and template 1, template and
    template 2, a side `*` 3 and over, "any" 7 - the order an eval's adapters are offered in."""
    if hit == ANY:
        return 7
    return _rank_side(hit.benchmark) + _rank_side(hit.policy)


def match(pairs: Any, benchmark: tuple[str, Iterable[str]],
          policy: tuple[str, Iterable[str]]) -> AdapterPair | str | None:
    """The pair of `pairs` that lets `benchmark` and `policy` - each (its name in the account, the templates it is
    made from) - run with the adapter: the most specific one (rank); "any" for an adapter open to every pair; None
    when none does, and for no pairs (a version registered before pairs)."""
    pairs = _stored(pairs)
    if pairs is None:
        return None
    if pairs == ANY:
        return ANY
    (bench_name, bench_templates), (policy_name, policy_templates) = benchmark, policy
    hits = [p for p in pairs if side_matches(p.benchmark, bench_name, bench_templates)
            and side_matches(p.policy, policy_name, policy_templates)]
    return min(hits, key=rank) if hits else None


def describe(pairs: Any) -> list[str]:
    """The pairs as lines a person reads: ["any"], or ["template:libero-10 → template:pi05-libero", ...]; [] for
    none."""
    pairs = _stored(pairs)
    if pairs is None:
        return []
    if pairs == ANY:
        return [ANY]
    return [f"{p.benchmark} → {p.policy}" for p in pairs]
