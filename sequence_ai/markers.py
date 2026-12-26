"""
The observation format's markers: wrap an item of what the robot observes to say what it is, and observe() sends it
in the form made for it; the worker turns it back into the array it was, so the policy's observe function reads the
data the robot built, item for item. A camera picture not wrapped (HxWx3 uint8, each side 32 pixels or more) goes as it
is, every pixel, compressed losslessly on the way (connect(pictures="exact"), the default) - or as a video keyframe of
its own where connect(pictures="keyframes") or "auto" says so; anything else not wrapped travels as it is.

    policy.observe({"head": sequence_ai.Video(frame),            # an RGB camera frame, HxWx3 uint8: low-latency video
                    "wrist_depth": sequence_ai.Depth(depth),    # a depth map, any integer or float dtype: lossless
                    "finger": sequence_ai.Tactile(touch),       # a tactile reading: an image's as high-quality video,
                    "joints": joints})                          #   any other array as it is; unwrapped: as it is
                                                                #   (a picture: as it is, every pixel)

Where the robot's connection cannot carry its cameras, a policy that reads each act's newest observation alone is sent
the newest, those before it left out, and the robot is told once what does not keep up. With connect(pictures="auto"),
unmarked pictures can move to smaller keyframes while marked Video stays at CRF 23.
A wrapped item must be the same kind every step, under the same key: each key has an encoder of its own for the
episode. Wrapping is plain Python; sending one needs Python 3.10 or later (3.11 or later on Windows on ARM, up to 3.13 on
a Linux with a glibc older than 2.28), where sequence-ai installs the encoders (sequence_ai.base.codec.marked, PyAV,
zstandard). Markers go in observe(), never in act().
"""
from __future__ import annotations

from typing import Any

__all__ = ["Depth", "Tactile", "Video"]


class _Marked:
    """An item of the observe data and what it is (`kind`, one of sequence_ai.base.codec.marked.KINDS)."""

    kind = ""
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        if isinstance(value, _Marked):
            raise TypeError(f"{type(self).__name__}({type(value).__name__}(...)): an item is marked once")
        self.value = value

    def __repr__(self) -> str:
        shape, dtype = getattr(self.value, "shape", None), getattr(self.value, "dtype", None)
        what = f"{dtype} {tuple(shape)}" if shape is not None else type(self.value).__name__
        return f"{type(self).__name__}({what})"


class Video(_Marked):
    """An RGB camera frame, HxWx3 uint8, sent as lossy low-latency H.264 at CRF 23 with a keyframe every second."""

    kind = "video"
    __slots__ = ()


class Depth(_Marked):
    """A depth map of any integer or float dtype, in the robot's own unit: sent losslessly, every value as it is."""

    kind = "depth"
    __slots__ = ()


class Tactile(_Marked):
    """A tactile reading: an image's (HxWx3 uint8) as high-quality video, at crf 12 whatever the connection, any other
    array as it is."""

    kind = "tactile"
    __slots__ = ()
