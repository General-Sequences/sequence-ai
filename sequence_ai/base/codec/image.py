"""
The image codec: one camera frame <-> the base64 string the wire carries.

`encode` (frame -> base64 JPEG) is the SDK's client-side path; `decode` (base64 -> uint8 RGB array)
is the container/worker's server-side path. They live together so the wire format — JPEG, quality
95, RGB — is defined once and provable by a round-trip test, and so the SDK and the worker cannot
drift on what they put on and take off the wire.

Pillow is imported lazily inside each function, never at module scope: a caller who only passes
pre-encoded strings must not need it installed.

Nothing here fits a frame to a policy behind the caller's back (contract 0.5.2): `encode` sends the frame it is given,
`resize_image` is the tool the robot calls to fit one the way a camera's contract says the policy was trained, and
`image_size` reads a frame's width and height from its header - what the worker checks a declared camera against.


"""
from __future__ import annotations

import base64
import binascii
import io
import struct
from typing import Any








DEFAULT_JPEG_QUALITY = 95

def encode(frame: Any, *, quality: int = DEFAULT_JPEG_QUALITY) -> str:
    """
    One camera frame to the base64 image that `ImageFrame.data` carries.

    `frame` may be a numpy array, a PIL image, raw `bytes` already encoded, or a `str` already base64
    — the last two pass through untouched, so a caller with their own pipeline is not forced through
    this one. Codec is JPEG at `quality`, unconditionally, at the frame's own size: fitting it to a
    policy is `resize_image`, called by the robot. (Before contract 0.5.2 a frame over 640 px on its
    long edge was scaled down to it here.)
    """
    if isinstance(frame, str):
        return frame
    if isinstance(frame, (bytes, bytearray)):
        return base64.b64encode(bytes(frame)).decode()

    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError(
            "encoding an array or PIL image needs Pillow, which sequence-ai installs: pip install pillow. "
            "Pass an already-encoded base64 str or bytes to avoid it."
        ) from e

    img = frame if hasattr(frame, "save") else Image.fromarray(frame)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()





def decode(data: str) -> "Any":
    """
    base64 JPEG/PNG -> HxWx3 uint8 RGB array — the worker's server-side inverse of `encode`.

    This is what turns `ImageFrame.data` back into pixels for the model. Send JPEG q95: 16x smaller
    than a JSON int array, ~0.5% action delta.

    Returns a numpy array; numpy comes with sequence-ai alongside Pillow.
    """
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(data, validate=False)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)






MODES = ("pad", "stretch")
FILTERS = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")


def _to_image(frame: Any) -> "Any":
    """A frame as an RGB PIL image: a PIL image, encoded bytes (JPEG / PNG), base64 text (a data: URI too), or an
    HxWx3 uint8 array (anything Image.fromarray takes)."""
    from PIL import Image

    if isinstance(frame, str):
        frame = base64.b64decode(frame.split(",", 1)[1] if frame.startswith("data:") else frame, validate=False)
    if isinstance(frame, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(frame)))
    elif hasattr(frame, "save"):
        img = frame
    else:
        img = Image.fromarray(frame)
    return img if img.mode == "RGB" else img.convert("RGB")


def resize_image(frame: Any, width: int, height: int, *, mode: str, filter: str) -> "Any":
    """
    One camera frame fitted to `width` x `height`, as the robot sends it to a camera that reads that size: an RGB PIL
    image, for `encode` next.

    `mode` "pad" scales it into the box keeping its aspect ratio and pads the rest black, centred - openpi's
    resize_with_pad exactly (both edges truncated with int()), what the templates' client.py ran; "stretch" scales it
    to the box. `filter` is the resampling filter, one of FILTERS. Neither has a default: they are how the policy was
    trained, and a policy's contract names them (Camera.resize, Camera.filter). A frame already that size is returned
    as it is. `frame` is a PIL image, encoded JPEG / PNG bytes, base64 text, or an HxWx3 uint8 array.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if filter not in FILTERS:
        raise ValueError(f"filter must be one of {FILTERS}, got {filter!r}")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError(f"the size must be positive, got {width}x{height}")
    from PIL import Image

    img = _to_image(frame)
    if img.size == (width, height):
        return img
    resample = Image.Resampling[filter.upper()]
    if mode == "stretch":
        return img.resize((width, height), resample=resample)
    cur_width, cur_height = img.size
    ratio = max(cur_width / width, cur_height / height)
    resized_width, resized_height = int(cur_width / ratio), int(cur_height / ratio)
    resized = img.resize((resized_width, resized_height), resample=resample)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - resized_width) / 2)), max(0, int((height - resized_height) / 2))))
    return canvas


def image_size(data: str) -> tuple[int, int]:
    """
    (width, height) of the frame `ImageFrame.data` carries - base64 JPEG or PNG, a data: URI's prefix taken off -
    read from its header alone. ValueError for anything else.

    No Pillow: the SDK checks a frame with it before sending, where Pillow may not be installed, and Pillow refuses a
    header that declares a huge size (DecompressionBombError), which is then not "not an image" at all. A PNG's size
    is in its IHDR; a JPEG's in the first start-of-frame segment (SOF0-SOF15, but not C4 / C8 / CC, which are not
    frames).
    """
    text = data.split(",", 1)[1] if isinstance(data, str) and data.startswith("data:") else data
    try:
        raw = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError, TypeError) as e:
        raise ValueError("not base64") from e
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR" and len(raw) >= 24:
        return struct.unpack(">II", raw[16:24])
    if raw[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG or PNG image")
    i = 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            raise ValueError("a JPEG whose segments do not line up")
        marker = raw[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            i += 2
            continue
        if marker in (0xD9, 0xDA):
            break
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC) and i + 9 <= len(raw):
            height, width = struct.unpack(">HH", raw[i + 5:i + 9])
            return width, height
        i += 2 + int.from_bytes(raw[i + 2:i + 4], "big")
    raise ValueError("a JPEG with no frame header")



_DEPTH_UNITS = {"m": 1000.0, "mm": 1.0}


def encode_depth(depth: Any, *, unit: str = "m") -> str:
    """A depth map -> the base64 16-bit PNG a depth frame (ImageFrame kind="depth") carries: millimetres as uint16, 0
    where there is no reading (NaN, inf, <= 0), clipped at 65.535 m. `unit` is what the array holds: "m" (float metres,
    the default) or "mm". Lossless, unlike the JPEG colour frames take — a depth error is a geometry error.
    
"""
    import numpy as np
    from PIL import Image

    if unit not in _DEPTH_UNITS:
        raise ValueError(f"unit must be one of {sorted(_DEPTH_UNITS)}, got {unit!r}")
    arr = np.asarray(depth, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"a depth map is HxW, got shape {arr.shape}")
    mm = arr * _DEPTH_UNITS[unit]
    mm = np.where(np.isfinite(mm) & (mm > 0), mm, 0.0)
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(mm), 0, 65535).astype(np.uint16)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_depth(data: str) -> "Any":
    """A depth frame's data -> HxW uint16 millimetres (0: no reading) — the worker's inverse of `encode_depth`."""
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(data, validate=False)
    return np.asarray(Image.open(io.BytesIO(raw)), dtype=np.uint16)
