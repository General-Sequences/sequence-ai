# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A camera frame resized on the robot to the size its policy takes, before upload, and encoded as JPEG; and on the
server, turned back into the array its policy reads.

    from sequence_ai.network import frames

    frame = frames.resize_image(camera.read(), 224, 224, mode="pad", filter="bilinear")
    data = frames.encode(frame)        # a base64 JPEG, for an input that carries its frames as text

    image = frames.decode(data)        # on the server: the HxWx3 uint8 array

No function here changes a frame implicitly: `encode` sends the frame it is given, at its own size; `resize_image`
resizes a frame the way a policy was trained to see it, with the mode and the filter passed explicitly and no default;
`decode` returns the picture it is given at its own size; `image_size` reads a frame's width and height from its
header, without Pillow.

WHY on the robot: a frame resized before upload is a smaller upload, and the robot's code knows how its policy was
trained.

Adapted from Physical-Intelligence/openpi packages/openpi-client/src/openpi_client/image_tools.py (Apache-2.0): "pad"
is its _resize_with_pad_pil, so that a frame resized here is the frame openpi's own client sends
(THIRD_PARTY_NOTICES.md).

Pillow is imported where it is used, so importing this module costs nothing on a robot that sends no frames.
"""

from __future__ import annotations

import base64
import binascii
import io
import struct
from typing import Any

# Quality 95: the value was measured, not chosen by convention.
#
# On 50 real DROID observations (an exterior and a wrist camera, each fitted to 224 x 224), with a pi0.5 policy's
# sampling noise fixed (required: the policy draws new noise on each call), JPEG encoding changes the resulting
# action chunk - its mean |change| divided by its mean |action| - by, on average (median in brackets):
#     q100   3.1%  (1.9%)
#     q95    5.9%  (3.5%)
#     q85   10.2%  (5.8%)
#     q75   15.5%  (7.9%)
# The change grows as the quality drops. New sampling noise alone, with no JPEG, changes the chunk by 64.5%: at
# quality 95 JPEG moves the actions by about a tenth of what the policy's own sampling does.
#
# 95 and not 100: a little over half the bytes, for a change still about a tenth of the noise's. Not lower: below 95
# the change keeps growing while the bytes saved shrink - the two cameras' JPEGs are 42.3 KB together at q100,
# 23.6 KB at q95, 14.5 KB at q85 and 11.5 KB at q75, against 301 KB as arrays.
DEFAULT_JPEG_QUALITY = 95


def encode(frame: Any, *, quality: int = DEFAULT_JPEG_QUALITY) -> str:
    """
    One camera frame as a base64 JPEG, for an input that carries its frames as text.

    `frame` may be a numpy array, a PIL image, `bytes` that are already encoded, or a `str` that is already base64. A
    `str` is returned unchanged and `bytes` are only base64-encoded, so a caller with their own encoding pipeline can
    keep it. An array or a PIL image is always encoded as JPEG at `quality`, at the frame's own size.

    The frame is not resized here: the robot resizes it first with `resize_image`, the way its policy was trained.
    """
    if isinstance(frame, str):
        return frame
    if isinstance(frame, (bytes, bytearray)):
        return base64.b64encode(bytes(frame)).decode()
    return base64.b64encode(_jpeg(frame, quality)).decode()


def _jpeg(frame: Any, quality: int) -> bytes:
    """One frame - an array or a PIL image - as the bytes of a JPEG at `quality`, at its own size."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError(
            'encoding an array or PIL image requires Pillow, which is missing or broken: '
            'pip install pillow. Pass a base64 str or encoded bytes to avoid it.'
        ) from e

    img = frame if hasattr(frame, "save") else Image.fromarray(frame)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# What decode() opens. A picture comes over the network, so Pillow is not left to choose among all the formats it can
# open: some of them hand the file to other programs.
DECODED_FORMATS = ("JPEG", "PNG")


def decode(picture: Any) -> Any:
    """
    A picture sent as JPEG or PNG, as the HxWx3 uint8 array its policy reads: the server's half of `encode`.

        image = frames.decode(observation["image"])

    `picture` is base64 text, as `encode` writes it (a data: URI is accepted), or the encoded bytes. Anything else, an
    array included, is returned unchanged, so a server can pass every picture through this whether or not its robot
    encoded it. The array holds the picture's RGB values at its own size, read-only (as msgpack_io reads an array); a
    JPEG's values are close to those of the frame it was made from, not equal to them (DEFAULT_JPEG_QUALITY has how
    close).

    What the bytes are decides, not a data: URI's label: they are read from their header before Pillow is given them,
    and opened with Pillow's JPEG and PNG readers alone. A JPEG's application segments before its image data are taken
    out but APP0 (JFIF) and APP14 (Adobe) - Exif, XMP, ICC profiles, MPF, which Pillow parses as it opens a picture and
    never decodes with - so the pixels are the same, and a JPEG of several pictures (MPO) gives its first. Raises
    ValueError for text or bytes that are not a JPEG or PNG image Pillow can read, and for a picture whose header
    declares more pixels than PIL.Image.MAX_IMAGE_PIXELS, before any is decoded (a server that sets it to None turns
    this off).
    """
    if isinstance(picture, str):
        text = picture.partition(",")[2] if picture.startswith("data:") else picture
        try:
            raw = base64.b64decode(text, validate=False)
        except (binascii.Error, ValueError):
            raise ValueError("not a JPEG or PNG image: text that is not base64") from None
    elif isinstance(picture, (bytes, bytearray)):
        raw = bytes(picture)
    else:
        return picture
    try:
        import numpy as np
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError("decoding a picture requires numpy and Pillow, one of which is missing or broken: "
                          "pip install numpy pillow") from e

    # the header first, with the limit as the server has it now; then the two readers alone
    try:
        raw = _screened(raw, DECODED_FORMATS, Image.MAX_IMAGE_PIXELS)
    except _TooManyPixels as e:
        raise ValueError(str(e)) from e
    except ValueError as e:
        raise ValueError(f"not a JPEG or PNG image that Pillow can read: {e}") from e
    try:
        with Image.open(io.BytesIO(raw), formats=DECODED_FORMATS) as img:
            # decoded here, where Pillow raises for a picture cut short: numpy before 1.23 ignored an error raised in
            # __array_interface__ and returned an object array ("An exception was ignored while fetching the attribute
            # `__array_interface__`", numpy 1.21.5, the one ROS 2 Humble's Ubuntu has)
            img.load()
            array = np.asarray(img if img.mode == "RGB" else img.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError("not a JPEG or PNG image that Pillow can read") from e
    array.flags.writeable = False
    return array


# ── resizing a frame, and reading its size ────────────────────────────────────────────────────────────────────────────
# The resize modes, and the resampling filters under Pillow's names: the caller always passes both. With a default
# filter, frames resampled with LANCZOS once reached a policy trained on BILINEAR ones: the filter is part of what
# a policy was trained on.
MODES = ("pad", "stretch")
FILTERS = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")


def _to_image(frame: Any) -> Any:
    """A frame as an RGB PIL image. `frame` is a PIL image, encoded bytes (JPEG or PNG), base64 text (a data: URI is
    accepted), or an HxWx3 uint8 array (anything Image.fromarray takes)."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError('resizing a frame requires Pillow, which is missing or broken: '
                          'pip install pillow') from e

    if isinstance(frame, str):
        frame = base64.b64decode(frame.split(",", 1)[1] if frame.startswith("data:") else frame, validate=False)
    if isinstance(frame, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(frame)))
    elif hasattr(frame, "save"):
        img = frame
    else:
        img = Image.fromarray(frame)
    return img if img.mode == "RGB" else img.convert("RGB")


def resize_image(frame: Any, width: int, height: int, *, mode: str, filter: str) -> Any:
    """
    One camera frame resized to `width` x `height`, the way a policy was trained to see it: an RGB PIL image, ready for
    `encode`. Runs on the robot; nothing is sent.

        frame = frames.resize_image(camera.read(), 224, 224, mode="pad", filter="bilinear")
        data = frames.encode(frame)

    `mode` "pad" scales the frame to fit inside the box, keeping its aspect ratio, and pads the rest with black,
    centered, exactly as openpi's resize_with_pad does; "stretch" scales it to the box. `filter` is the resampling
    filter, one of FILTERS (Pillow's names). Neither has a default: they are how the policy was trained, which its
    author knows. A frame that already has that size is not resampled. `frame` is a PIL image, encoded JPEG or PNG
    bytes, base64 text, or an HxWx3 uint8 array.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if filter not in FILTERS:
        raise ValueError(f"filter must be one of {FILTERS}, got {filter!r}")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError(f"the size must be positive, got {width}x{height}")
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError('resizing a frame requires Pillow, which is not installed: '
                          'pip install pillow') from e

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


# ── a picture from the network, read before Pillow is given it ──────────────────────────────────────────────────────
# decode() hands Pillow the bytes a robot sent, and Image.open picks its reader by those bytes: formats= limits the
# readers it tries, not what the JPEG reader does inside Image.open - it parses an MPF segment's TIFF directory and
# makes a JPEG of two pictures an MPO, and, when no JFIF density is given, parses the Exif segment's directory for
# the dpi. Pillow before 13.0.0 lets a crafted directory there hold N times its segment (CVE-2026-128066) or copy
# the data once per repeated Exif marker (CVE-2026-96643). Taking those segments out first, from the header alone,
# protects every Pillow, and reading the size there refuses a picture over Pillow's pixel limit before Pillow holds
# its pixels.
# sequence_ai.base.codec.image has the same two, byte for byte: this module imports nothing but the standard library
# at module scope, so it can be copied out on its own.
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
    sizes = []                                                   # every (width, height) the header declares
    if kind == "PNG":
        i = 8
        while True:                                              # chunk by chunk, as Pillow reads the header
            if i + 8 > len(raw):
                raise ValueError("a PNG that ends before its image data")
            length, chunk = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
            if i == 8 and chunk != b"IHDR":
                raise ValueError("a PNG whose first chunk is not its IHDR")
            if chunk in (b"IDAT", b"fdAT", b"IEND"):              # where Pillow stops reading the header
                break
            if chunk == b"IHDR":
                if length < 13 or i + 16 > len(raw):              # Pillow refuses an IHDR under 13 bytes
                    raise ValueError("a PNG whose IHDR is cut short")
                sizes.append(struct.unpack(">II", raw[i + 8:i + 16]))
            i += 12 + length                                     # its length, type, data and CRC
        kept = raw
    else:
        pieces, i = [raw[:2]], 2                                 # its start of image, then each segment read
        while True:
            i = raw.find(b"\xff", i)                             # bytes between segments: skipped, as by Pillow
            if i < 0 or i + 1 >= len(raw):
                raise ValueError("a JPEG that ends before its image data")
            marker = raw[i + 1]
            if marker == 0xFF:                                   # a fill byte before a marker
                i += 1
                continue
            if marker == 0x00:                                   # a stuffed zero: skipped too
                i += 2
                continue
            if marker < 0xC0:                                    # no marker of Pillow's: it refuses the header
                raise ValueError(f"a JPEG with marker {marker:02X} before its image data")
            if marker == 0xC8 or 0xD0 <= marker <= 0xD9 or 0xF0 <= marker <= 0xFD:
                pieces.append(raw[i:i + 2])                      # a marker Pillow reads no length for
                i += 2
                continue
            if i + 4 > len(raw):
                raise ValueError("a JPEG that ends before its image data")
            length = int.from_bytes(raw[i + 2:i + 4], "big")
            end = i + 2 + length
            if length < 2:                                       # Pillow would step over two bytes, not the segment
                raise ValueError("a JPEG whose segments do not line up")
            if end > len(raw):
                raise ValueError("a JPEG that ends before its image data")
            if marker == 0xDA:                                   # the image data, which libjpeg reads from here on
                pieces.append(raw[i:])
                break
            if (0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC)) or marker == 0xDE:
                if length < 7:                                   # precision, height and width
                    raise ValueError("a JPEG whose frame header is cut short")
                height, width = struct.unpack(">HH", raw[i + 5:i + 9])
                sizes.append((width, height))
            if not 0xE1 <= marker <= 0xEF or marker == 0xEE:     # all but APP1-APP13 and APP15 is kept
                pieces.append(raw[i:end])
            i = end
        if not sizes:
            raise ValueError("a JPEG with no frame header")
        kept = b"".join(pieces)                                  # nothing skipped or taken out is in it
    for width, height in sizes:
        if max_pixels is not None and width * height > max_pixels:
            raise _TooManyPixels(f"a picture of {width} x {height} pixels, over the limit of {max_pixels} "
                                 f"(PIL.Image.MAX_IMAGE_PIXELS)")
    return kept


def _header_size(raw: bytes) -> tuple[int, int]:
    """(width, height) from a PNG's IHDR or a JPEG's first start-of-frame segment; ValueError otherwise."""
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR" and len(raw) >= 24:
        return struct.unpack(">II", raw[16:24])
    if raw[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG or PNG image")
    i = 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            raise ValueError("a JPEG with a malformed segment")
        marker = raw[i + 1]
        if marker == 0xFF:                                   # a fill byte before the marker
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:         # markers that carry no length
            i += 2
            continue
        if marker in (0xD9, 0xDA):                           # the image's end, or its data, before any frame header
            break
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC) and i + 9 <= len(raw):
            height, width = struct.unpack(">HH", raw[i + 5:i + 9])
            return width, height
        i += 2 + int.from_bytes(raw[i + 2:i + 4], "big")
    raise ValueError("a JPEG with no frame header")


def image_size(data: str) -> tuple[int, int]:
    """
    (width, height) of a base64 JPEG or PNG frame (a data: URI's prefix is removed first), read from its header without
    Pillow. Raises ValueError for anything else.
    """
    text = data.split(",", 1)[1] if isinstance(data, str) and data.startswith("data:") else data
    if not isinstance(text, str):
        raise ValueError("not base64 text")
    # The header is near the start: decode a prefix first, and the whole frame only when the prefix does not contain
    # it (a large metadata segment before a JPEG's frame header). This can run on every request.
    for part in (text[:8192], text):
        try:
            return _header_size(base64.b64decode(part, validate=False))
        except (binascii.Error, ValueError):
            if part is text:
                raise ValueError("not a JPEG or PNG image") from None
    raise ValueError("not a JPEG or PNG image")  # pragma: no cover - the loop returns or raises
