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

    It takes a JPEG or a PNG, by what its bytes are, read from its header before Pillow is given it and then opened
    with Pillow's JPEG and PNG readers alone:
      - a JPEG's application segments before its image data are taken out but APP0 (JFIF) and APP14 (Adobe): Exif,
        XMP, ICC profiles, MPF, which Pillow parses as it opens a picture and its decoding never reads. The pixels
        are the same; a JPEG of several pictures (MPO, as stereo cameras and phones write) gives its first.
      - a picture whose header declares more pixels than PIL.Image.MAX_IMAGE_PIXELS, as it is at the call, raises
        PIL.Image.DecompressionBombError before any is decoded (Pillow alone only warns below twice the limit); a
        policy that set the limit to None turned this off.
      - anything else - another format Pillow opens (TIFF, BMP, GIF, WebP, ...), bytes that are no picture, a header
        Pillow could not read - raises PIL.UnidentifiedImageError; a picture Pillow opens and cannot decode (cut off in
        its image data, a marker libjpeg does not take) raises the OSError Pillow raises (UnidentifiedImageError is one
        too).

    Returns a read-only numpy array; numpy comes with sequence-ai alongside Pillow.
    """
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    raw = base64.b64decode(data, validate=False)

    try:
        raw = _screened(raw, ("JPEG", "PNG"), Image.MAX_IMAGE_PIXELS)
    except _TooManyPixels as e:
        raise Image.DecompressionBombError(str(e)) from e
    except ValueError as e:
        raise UnidentifiedImageError(str(e)) from e
    with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)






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

















class _TooManyPixels(ValueError):
    """A picture whose header declares more pixels than the limit it is read under."""


def _screened(raw: bytes, formats: tuple[str, ...], max_pixels: int | None) -> bytes:
    """
    `raw`, a picture from the network, as Pillow may be given it - read from its header alone, without Pillow: a PNG
    as it is; a JPEG rebuilt from the segments read before its image data, every application segment but APP0 (JFIF)
    and APP14 (Adobe) left out - libjpeg reads those two for what the channels hold - and the bytes Pillow skips
    between segments left out too. Exif, XMP, ICC profiles, MPF and the rest are parsed by Pillow as it opens a
    picture and read by neither its decoding nor convert("RGB"): the pixels do not change, and a JPEG of several
    pictures (MPO) is the JPEG of its first.

    Raises ValueError for anything that is not a JPEG or PNG named in `formats`, or whose header Pillow could not read
    (it ends before its image data, a marker Pillow has no entry for, a length under 2, no frame header, a PNG whose
    first chunk is not a whole IHDR), and _TooManyPixels (a ValueError) when any width x height its header declares is
    over `max_pixels` (None: no limit). Nothing else is refused: what Pillow opens and libjpeg will not decode is left
    to them, as before.

    The header is walked as Pillow's JPEG reader walks it, marker by marker as its MARKER table has them: JPG, RST0-7,
    SOI, EOI and JPG0-13 carry no length, the rest of C0-FE do, bytes between segments and FF 00 are skipped, FF FF is
    a fill byte. Every frame header is read - SOF0-15 but DHT, JPG and DAC, and DHP, which Pillow reads as one - and
    every IHDR before a PNG's image data, since Pillow keeps the size of the last; what is handed on is only what was
    read, so no byte Pillow reads differently reaches it.
    """
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        kind = "PNG"
    elif raw[:3] == b"\xff\xd8\xff":
        kind = "JPEG"
    else:
        raise ValueError("not a JPEG or PNG image")
    if kind not in formats:
        raise ValueError(f"a {kind} image, where only {' or '.join(formats)} is taken")
    sizes = []
    if kind == "PNG":
        i = 8
        while True:
            if i + 8 > len(raw):
                raise ValueError("a PNG that ends before its image data")
            length, chunk = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
            if i == 8 and chunk != b"IHDR":
                raise ValueError("a PNG whose first chunk is not its IHDR")
            if chunk in (b"IDAT", b"fdAT", b"IEND"):
                break
            if chunk == b"IHDR":
                if length < 13 or i + 16 > len(raw):
                    raise ValueError("a PNG whose IHDR is cut short")
                sizes.append(struct.unpack(">II", raw[i + 8:i + 16]))
            i += 12 + length
        kept = raw
    else:
        pieces, i = [raw[:2]], 2
        while True:
            i = raw.find(b"\xff", i)
            if i < 0 or i + 1 >= len(raw):
                raise ValueError("a JPEG that ends before its image data")
            marker = raw[i + 1]
            if marker == 0xFF:
                i += 1
                continue
            if marker == 0x00:
                i += 2
                continue
            if marker < 0xC0:
                raise ValueError(f"a JPEG with marker {marker:02X} before its image data")
            if marker == 0xC8 or 0xD0 <= marker <= 0xD9 or 0xF0 <= marker <= 0xFD:
                pieces.append(raw[i:i + 2])
                i += 2
                continue
            if i + 4 > len(raw):
                raise ValueError("a JPEG that ends before its image data")
            length = int.from_bytes(raw[i + 2:i + 4], "big")
            end = i + 2 + length
            if length < 2:
                raise ValueError("a JPEG whose segments do not line up")
            if end > len(raw):
                raise ValueError("a JPEG that ends before its image data")
            if marker == 0xDA:
                pieces.append(raw[i:])
                break
            if (0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC)) or marker == 0xDE:
                if length < 7:
                    raise ValueError("a JPEG whose frame header is cut short")
                height, width = struct.unpack(">HH", raw[i + 5:i + 9])
                sizes.append((width, height))
            if not 0xE1 <= marker <= 0xEF or marker == 0xEE:
                pieces.append(raw[i:end])
            i = end
        if not sizes:
            raise ValueError("a JPEG with no frame header")
        kept = b"".join(pieces)
    for width, height in sizes:
        if max_pixels is not None and width * height > max_pixels:
            raise _TooManyPixels(f"a picture of {width} x {height} pixels, over the limit of {max_pixels} "
                                 f"(PIL.Image.MAX_IMAGE_PIXELS)")
    return kept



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
    """A depth frame's data -> HxW uint16 millimetres (0: no reading) — the worker's inverse of `encode_depth`.

    A depth frame is a 16-bit PNG, and a PNG is all it takes, read from its header before Pillow is given it and opened
    with Pillow's PNG reader alone: a picture whose header declares more pixels than PIL.Image.MAX_IMAGE_PIXELS raises
    PIL.Image.DecompressionBombError before any is decoded, anything that is not a PNG - a JPEG included - or whose
    header Pillow could not read PIL.UnidentifiedImageError, and a PNG Pillow cannot decode (cut off in its image
    data) the OSError Pillow raises. Read-only."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    raw = base64.b64decode(data, validate=False)




    try:
        raw = _screened(raw, ("PNG",), Image.MAX_IMAGE_PIXELS)
    except _TooManyPixels as e:
        raise Image.DecompressionBombError(str(e)) from e
    except ValueError as e:
        raise UnidentifiedImageError(str(e)) from e
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as img:




        img.load()
        return np.asarray(img, dtype=np.uint16)
