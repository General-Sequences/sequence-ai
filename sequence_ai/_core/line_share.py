"""
A perception policy's robot told once, in numbers, when the line is most of each act's round trip: the bytes an
observation goes up as and an answer comes down as, their share of the round trip, the answers a second it gets, and
what a picture half the size would give, said as an estimate. Nothing is changed: every observation goes up as it was
handed over.

Each act answered (Policy._note_outside: not the first after a connect, nor one that waited for its worker) gives its
time on the line: its round trip less its worker's own time (_own_ms) and a ping's round trip. It is said once a
session (warn, and the log of "sequence_ai") where, over the last ACTS acts, the median share of the round trip is
SHARE or more, the median time on the line LEAST_S or more, and the median round trip longer than the frame its policy
declares (1 / hz): those numbers, what to make smaller - the picture on the robot, the answer with the policy's size=
and region= - and the answers a second at half the picture's size.

WHY the line's time, not the worker's wait for the act's frame: an act that goes behind its frame on the robot's
connection reaches the worker after it, the wait none, while the frame's upload is in its round trip all the same;
less the worker's own time and a ping, what is left is the bytes' time on the line, whichever came first.
WHY said and not fixed: a smaller or more compressed picture changes what the policy sees, and no rule for when is
right for every robot.
WHY these numbers - a wrong warning is worse than none:
- SHARE 0.5: the line is most of the round trip, so fewer bytes buy a third of it or more (on a simulated cellular
  line, tests/data/perception_line_trials.json, a 640x480 robot's bytes took 166 ms of its 345 ms round trip past an
  80 ms ping; on a wire, 2 of 21).
- a ping's round trip taken off: a far line that is not slow, a satellite's, is latency, which fewer bytes do not
  shorten. With no ping measured, nothing is said.
- the frame its policy declares: a robot that gets the answers a second its policy runs at keeps up, whatever the share.
- LEAST_S: what a worker does beside its policy (turning a picture back, taking the act) takes a few ms, so a share
  past SHARE of a few ms is that, none of the line's.
- ACTS and lower medians: six of ten acts must say it, so a stall of a link's, a Wi-Fi's or a lost packet's, one act or
  two, is never said.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable, Optional

from .act_size import size_words



SHARE, ACTS, LEAST_S = 0.5, 10, 0.05

HALF = 0.5


class LineShare:
    """One session's: told each observation the robot hands over (observed) and each act answered (acted), it says once
    (the module's docstring). It holds the robot's newest picture by reference alone, until it has said."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

        self._acts: deque = deque(maxlen=ACTS)
        self._picture: Any = None
        self.said: Optional[str] = None

    def observed(self, inputs: Any) -> None:
        """The robot handed `inputs` over: its largest camera picture - an HxWx3 uint8 array, within four levels of its
        dicts and lists - kept by reference for what half its size would come to. Nothing once it has said."""
        if self.said is None:
            picture = largest_picture(inputs)
            if picture is not None:
                self._picture = picture

    def acted(self, total_ms: Any, perf: Any, ping_ms: Any, up: Optional[int], down: Optional[int], hz: Any,
              sends: Optional[Callable[[Any], int]] = None) -> Optional[str]:
        """An act answered `total_ms` after it was sent, `perf` its worker's own times of it, `ping_ms` its connection's
        ping (None: none measured), `up` the bytes its observation went up as and `down` its answer came down as (None:
        not known), `hz` its policy's declared rate (None: none). Its words, once - from the call that finds the acts on
        the line - else None. `sends(picture) -> bytes`: what observe() sends a picture as, for half the picture's size
        (None: no estimate is said)."""
        own = _own_ms(perf)
        if self.said is not None or own is None or not _number(total_ms) or total_ms <= 0 or not _number(ping_ms):
            return None
        with self._lock:
            if self.said is not None:
                return None
            line_ms = min(max(total_ms - own - ping_ms, 0.0), total_ms)
            self._acts.append((line_ms / 1000.0, total_ms / 1000.0, up, down))
            if len(self._acts) < ACTS:
                return None
            share = _median([line / total for line, total, _, _ in self._acts])
            line_s, total_s = _median([a[0] for a in self._acts]), _median([a[1] for a in self._acts])
            declared = hz if _number(hz) and hz > 0 else None
            if share < SHARE or line_s < LEAST_S or (declared is not None and total_s <= 1.0 / declared):
                return None
            ups = [a[2] for a in self._acts if isinstance(a[2], int) and a[2] > 0]
            downs = [a[3] for a in self._acts if isinstance(a[3], int) and a[3] >= 0]
            up_b = int(_median(ups)) if ups else None
            down_b = int(_median(downs)) if downs else None
            half = _half(self._picture, up_b, down_b, line_s, total_s, sends)
            self.said = _words(share, line_s, total_s, float(ping_ms), up_b, down_b, declared, half)
            self._picture = None
            return self.said


def _words(share: float, line_s: float, total_s: float, ping_ms: float, up: Optional[int], down: Optional[int],
           hz: Optional[float], half: Optional[tuple]) -> str:
    """What the robot is told (the module's docstring): measured numbers as measured, an estimate said as one."""
    bytes_ = ", ".join(([f"{size_words(up)} up an observation"] if up else [])
                       + ([f"{size_words(down)} down an answer"] if down is not None else []))
    said = (f"perception: this robot's acts spent {share:.0%} of their round trip on the line - "
            f"{line_s * 1000:.0f} ms of {total_s * 1000:.0f} ms beyond a ping's {ping_ms:.0f} ms, the median of its "
            f"last {ACTS} acts"
            + (f" ({bytes_})" if bytes_ else "") + f" - so it gets about {1.0 / total_s:.1f} answers a second"
            + (f" where its policy runs at {hz:g}" if hz else "")
            + ". Fewer bytes go faster: a smaller picture, made so on the robot before observe(), or only the part of "
            "it the policy needs, and a smaller answer - its policy's perception.depth(size=..., region=...)")
    if half is not None:
        w, h, bytes_up, fps, x, y = half
        said += (f". At {w}x{h} a picture goes up as about {size_words(bytes_up)} and the robot would get about "
                 f"{fps:.1f} answers a second - an estimate, the line's time taken to go with the bytes: "
                 f"numpy.asarray(sequence_ai.resize_image(frame, {w}, {h}, mode=\"stretch\", filter=\"bilinear\")) "
                 "before observe(), "
                 f"and each x its policy answers times {x:g}, each y times {y:g}, in the robot's own picture")
    return said + ". Nothing was changed: every observation goes up as it is handed over"


def _half(picture: Any, up: Optional[int], down: Optional[int], line_s: float, total_s: float,
          sends: Optional[Callable[[Any], int]]) -> Optional[tuple]:
    """(w, h, bytes up, answers a second, x scale, y scale) with the robot's picture at HALF its sides: its
    observation's bytes with the picture as observe() sends it at that size in place of its own, the time on the line
    taken to go with the bytes each way - None where there is no picture, or what goes up or comes down is not known."""
    if picture is None or sends is None or not up or down is None:
        return None
    h, w = int(picture.shape[0]), int(picture.shape[1])
    small_w, small_h = max(2, int(w * HALF) // 2 * 2), max(2, int(h * HALF) // 2 * 2)
    try:
        import numpy as np

        from .encode import resize_image

        small = np.asarray(resize_image(picture, small_w, small_h, mode="stretch", filter="bilinear"), dtype=np.uint8)
        whole_bytes, small_bytes = sends(picture), sends(small)
    except Exception:
        return None
    if not whole_bytes or small_bytes is None:
        return None
    up_small = max(up - whole_bytes, 0) + small_bytes
    line_small = line_s * (up_small + down) / (up + down)
    return small_w, small_h, up_small, 1.0 / (total_s - line_s + line_small), w / small_w, h / small_h


def answer_bytes(value: Any, depth: int = 0) -> int:
    """About the bytes an answer came down as: its bytes and arrays' own, within four levels of its dicts and lists -
    the rest, a map's keys and numbers, a few bytes each."""
    if depth > 4:
        return 0
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value)
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if isinstance(value, dict):
        return sum(answer_bytes(k, depth + 1) + answer_bytes(v, depth + 1) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(answer_bytes(v, depth + 1) for v in value)
    return 8


def _own_ms(perf: Any) -> Optional[float]:
    """Its worker's own time on an act, in ms - all of its time but its wait for the act's frames to come:
    - frame_wait_ms said (a perception policy's worker, engine.serve's or the platform's): its handler's time less that;
    - queue_wait_ms or batch_wait_ms said (the platform's worker of any other policy): its policy's, its queue's and
      its batch's;
    - neither: its handler's time whole - a wait for the frames counted as the worker's own, never the line's, so a
      server that does not say its queue never has its queue said to be the line (eight robots on one GPU waited 110 ms
      of a 127 ms round trip, 15 ms of it their policy's).
    None where perf says neither its handler's time nor its policy's."""
    if not isinstance(perf, dict):
        return None
    handler, inference = perf.get("handler_ms"), perf.get("inference_ms")
    if _number(perf.get("frame_wait_ms")) and _number(handler):
        return max(float(handler) - float(perf["frame_wait_ms"]), 0.0)
    if _number(inference) and any(_number(perf.get(k)) for k in ("queue_wait_ms", "batch_wait_ms")):
        return sum(float(perf[k]) for k in ("inference_ms", "queue_wait_ms", "batch_wait_ms") if _number(perf.get(k)))
    return float(handler) if _number(handler) else None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _median(values: list) -> float:
    """The lower median: of ten acts, six or more must say it - half of them never do."""
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def largest_picture(value: Any, depth: int = 0) -> Any:
    """The largest HxWx3 uint8 array in `value`, its dicts and lists within four levels, or None. Never one marked
    sequence_ai.Video: a stream's frames go decoded from the one before, and a picture of its own says nothing of
    them."""
    if depth > 4:
        return None
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    if shape is not None and len(shape) == 3 and shape[2] == 3 and str(dtype) == "uint8":
        return value
    found = None
    for item in (value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()):
        picture = largest_picture(item, depth + 1)
        if picture is not None and (found is None or picture.shape[0] * picture.shape[1] >
                                    found.shape[0] * found.shape[1]):
            found = picture
    return found
