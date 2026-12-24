"""
A robot's cameras beside what its policy was trained on, as one picture to look at before the arm first moves: two of
them swapped, one mounted another way up or one of another shape raise no error, and the arm only moves worse.

In one sentence: camera_sheet(observation, samples) → every picture the observation holds, by its keys (_items, _seen)
→ the sample of each: the file of its name in a folder, or the first frame of a LeRobot dataset (_samples) → a row a
camera of either, the sample at the left and the robot's own at the right, at its sample's size.

Nothing is scored, sent or moved: whether two pictures show one view is for a person to see.
"""
from __future__ import annotations

import base64
import io
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from ..markers import _Marked

_SIDE = 32


_HIGH, _LONG, _WIDE, _LINE, _GAP = 320, 1280, 320, 24, 14


def camera_sheet(observation: Any, samples: str | os.PathLike | None = None) -> Any:
    """
    Each camera of `observation`, what the robot hands policy.observe(), beside a sample of what its policy was trained
    on: a PIL image, a row a camera, to look at before the arm first moves. Cameras swapped, or mounted another way,
    raise no error anywhere - the arm only moves worse. It is made on this machine and nothing is sent.

        sequence_ai.camera_sheet(read_obs_user(), "samples").save("cameras.png")

    samples     a folder with a picture for each camera, a .jpg or .png named by its key - wrist_image_left.jpg is
                observation/wrist_image_left's - as a template's samples/ is; or a LeRobot dataset of your own, of which
                the first frame is shown. None, and a camera with no picture there: the robot's alone

    The robot's picture is scaled to its sample's size, as a policy scales it to its own: one of another shape is
    seen squashed. A picture of other numbers than uint8, as a depth map is, goes from black, its lowest, to white.
    A sample whose camera was not read, or has another name in this observation, has a row too, and says so there.
    ValueError for an observation with no picture at all.
    """
    from PIL import Image, ImageDraw

    held = dict(_items(observation))
    now = {}
    for name, value in held.items():
        try:
            seen = _seen(value)
        except (TypeError, RuntimeError) as e:
            raise ValueError(f"{name}: {e}") from e
        if seen:
            now[name] = seen
    if not now:
        holds = ", ".join(f"{n}: {_told(v)}" for n, v in held.items())
        raise ValueError("this observation holds no camera picture, an RGB one of HxWx3 uint8 or a depth map, each "
                         f"side {_SIDE} pixels or more. It holds {holds or 'nothing'}")
    theirs = {} if samples is None else _samples(Path(samples))
    of = {name: next((s for s in theirs if _same(name, s)), None) for name in now}
    rows = []
    for name, (mine, size) in now.items():
        sample, its = theirs.get(of[name]) or (None, "")
        if sample and mine.size != sample.size:
            mine, size = mine.resize(sample.size, Image.BILINEAR), f"{size} scaled to {sample.width}x{sample.height}"
        rows.append((name, (sample, f"sample, {its}" if sample else "no sample"), (mine, f"now, {size}")))
    for name, (sample, its) in theirs.items():
        if name not in of.values():
            came = next((f": {_told(v)}" for n, v in held.items() if _same(n, name)), " of this name")
            rows.append((name, (sample, f"sample, {its}"), (None, f"now, no picture{came}")))
    wide = max(_WIDE, *(_fit(p)[0] for _, *both in rows for p, _ in both if p))
    high = 2 * _LINE + _HIGH + _GAP
    sheet = Image.new("RGB", (2 * wide + 3 * _GAP, high * len(rows) + _GAP), "white")
    draw = ImageDraw.Draw(sheet)
    for top, (name, *both) in zip(range(_GAP, sheet.height, high), rows):
        draw.text((_GAP, top), name, fill="black", font=_font(18))
        for left, (picture, words) in zip((_GAP, wide + 2 * _GAP), both):
            draw.text((left, top + _LINE), words, fill=(90, 90, 90), font=_font(15))
            if picture:
                sheet.paste(picture.resize(_fit(picture), Image.BILINEAR), (left, top + 2 * _LINE))
            else:
                draw.rectangle((left, top + 2 * _LINE, left + wide, top + 2 * _LINE + _HIGH), fill=(238, 238, 238))
    return sheet


def _fit(picture: Any) -> tuple[int, int]:
    """The size a picture is shown at: _HIGH high, or _LONG wide where that is less."""
    scale = min(_HIGH / picture.height, _LONG / picture.width)
    return max(1, round(picture.width * scale)), max(1, round(picture.height * scale))


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size)
    except (TypeError, ImportError):
        return ImageFont.load_default()


def _items(value: Any, name: str = "") -> Iterator[tuple[str, Any]]:
    """Each item an observation holds, by its keys, those of a dict in a dict joined by dots; of pictures stacked as one
    array, or listed, each by its number, but a batch of one by its key alone."""
    if getattr(value, "ndim", 0) > 3 and len(value) == 1:
        yield from _items(value[0], name)
        return
    if isinstance(value, dict):
        inside: Any = value.items()
    elif getattr(value, "ndim", 0) > 3 or (isinstance(value, (list, tuple))
                                           and any(not isinstance(v, (int, float, list)) for v in value)):
        inside = enumerate(value)
    else:
        yield name, value
        return
    for key, item in inside:
        yield from _items(item, f"{name}.{key}" if name else str(key))


def _seen(value: Any) -> Optional[tuple[Any, str]]:
    """(a camera's picture, as an RGB PIL image; its own size, in words, and what its numbers are where they are not
    uint8), or None for an item that is no picture."""
    import numpy as np
    from PIL import Image

    value = value.value if isinstance(value, _Marked) else value
    if isinstance(value, (str, bytes, bytearray)):
        try:
            if isinstance(value, str):
                value = base64.b64decode(value.partition(",")[2] if value.startswith("data:") else value)
            value = Image.open(io.BytesIO(value))
            value.load()
        except (ValueError, OSError):
            return None
    if hasattr(value, "save"):
        value = value if value.mode == "L" or value.mode[0] in "IF" else value.convert("RGB")
    elif not hasattr(value, "shape"):
        return None
    pixels = np.asarray(value)
    if pixels.ndim == 3 and pixels.shape[0] in (1, 3) and pixels.shape[2] > 4:
        pixels = np.moveaxis(pixels, 0, 2)
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if (pixels.ndim not in (2, 3) or pixels.shape[2:] not in ((), (3,), (4,)) or min(pixels.shape[:2]) < _SIDE
            or pixels.dtype.kind not in "buif"):
        return None
    size = f"{pixels.shape[1]}x{pixels.shape[0]}"
    if pixels.dtype != np.uint8:
        real = pixels[np.isfinite(pixels)]
        low, high = (float(real.min()), float(real.max())) if real.size else (0.0, 0.0)
        size += f", {pixels.dtype} {low:.4g} to {high:.4g}"
        shades = (pixels.astype(np.float64) - low) / ((high - low) or 1.0) * 255
        pixels = np.nan_to_num(shades, nan=0.0, posinf=255.0, neginf=0.0).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(pixels[:, :, :3] if pixels.ndim == 3 else pixels)).convert("RGB"), size


def _samples(folder: Path) -> dict:
    """{a camera: its sample, as _seen() has a picture}, of a folder of pictures or a LeRobot dataset's first frame."""
    if (folder / "meta" / "info.json").is_file():
        from ..engine.lerobot import Episodes
        from ..engine.lerobot_check import read_info

        found = _items(Episodes(folder, hz=read_info(folder)["fps"], horizon=1)[0]["observation"])
    else:
        found = ((p.stem, p.read_bytes()) for p in sorted(folder.iterdir())
                 if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file())
    samples = {name: seen for name, seen in ((n, _seen(v)) for n, v in found) if seen}
    if not samples:
        raise ValueError(f"{folder} holds no camera's picture: it is to hold a .jpg or .png for each, named by its "
                         "key, or to be a LeRobot dataset")
    return samples


def _same(name: str, other: str) -> bool:
    """Whether two names are one camera's: one is the end of the other, as front is of observation.images.front, the
    number of a picture in its stack aside."""
    a, b = (re.split(r"[./\\]", re.sub(r"(?<=.)(\.\d+)+$", "", n)) for n in (name, other))
    return a[-len(b):] == b or b[-len(a):] == a


def _told(value: Any) -> str:
    """What an item is, where a picture is looked for."""
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    return f"{dtype} {tuple(shape)}" if shape is not None else type(value).__name__
