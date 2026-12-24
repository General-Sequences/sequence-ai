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
import re
import struct
import zlib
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
    keep it. An array or a PIL image is always encoded as JPEG at `quality`, at the frame's own size; ValueError for
    one with values over 255, as a depth map has.

    The frame is not resized here: the robot resizes it first with `resize_image`, the way its policy was trained.
    """
    if isinstance(frame, str):
        return frame
    if isinstance(frame, (bytes, bytearray)):
        return base64.b64encode(bytes(frame)).decode()
    return base64.b64encode(_jpeg(frame, quality)).decode()


def _rgb(img: Any) -> Any:
    """A PIL image as RGB. ValueError for one with values over 255, as a depth map has: Pillow cuts each at 255, so the
    policy would be sent a white picture."""
    if img.mode == "RGB":
        return img
    if img.mode[0] in "IF":                                      # 16- or 32-bit integers, and floats
        most = (img if img.mode in ("I", "F") else img.convert("I")).getextrema()[1]
        if most > 255:
            raise ValueError(f"a depth map, or another array of values over 255 (its largest is {most:g}), where a "
                             "picture is taken: send the array as it is, or scale it to 8 bits first")
    return img.convert("RGB")


def _jpeg(frame: Any, quality: int) -> bytes:
    """One frame - an array or a PIL image - as the bytes of a JPEG at `quality`, at its own size."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError(
            'encoding an array or PIL image requires Pillow, which is missing or broken: '
            'pip install pillow. Pass a base64 str or encoded bytes to avoid it.'
        ) from e

    img = _rgb(frame if hasattr(frame, "save") else Image.fromarray(frame))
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

    What the bytes are decides, not a data: URI's label: screen() reads them before Pillow is given them, and they are
    opened with Pillow's JPEG and PNG readers alone. A JPEG's application segments before its image data are taken out
    but APP0 (JFIF) and APP14 (Adobe) - Exif, XMP, ICC profiles, MPF, which Pillow parses as it opens a picture and
    never decodes with - and a PNG's chunks but the five its pixels are decoded from, so the pixels are the same, and a
    JPEG of several pictures (MPO) gives its first. Raises PictureRefused (a ValueError, its `reason` the check) for
    text or bytes that are not a JPEG or PNG image Pillow can read; before any is decoded, for one of more than
    MAX_STREAM_BYTES, a header declaring more than MAX_PICTURE_PIXELS, a JPEG of more than 100 scans, an animated
    PNG, one cut short, a lossless, arithmetic-coded or hierarchical JPEG, a 16-bit greyscale PNG (a depth map).
    """
    if isinstance(picture, str):
        text = picture.partition(",")[2] if picture.startswith("data:") else picture
        try:
            raw = base64.b64decode(text, validate=False)
        except (binascii.Error, ValueError):
            raise PictureRefused("not a JPEG or PNG image: text that is not base64", "format") from None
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

    raw = screen(raw, formats=DECODED_FORMATS)                # then the two readers alone
    try:
        with Image.open(io.BytesIO(raw), formats=DECODED_FORMATS) as img:
            # decoded here, where Pillow raises for a picture cut short: numpy before 1.23 ignored an error raised in
            # __array_interface__ and returned an object array ("An exception was ignored while fetching the attribute
            # `__array_interface__`", numpy 1.21.5, the one ROS 2 Humble's Ubuntu has)
            img.load()
            array = np.asarray(img if img.mode == "RGB" else img.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise PictureRefused("not a JPEG or PNG image that Pillow can read", "format") from e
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
    return _rgb(img)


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
# the data once per repeated Exif marker (CVE-2026-96643), and fills an animated PNG's whole canvas inside Image.open
# (GHSA-5xm2-6676-qcp9). screen() reads a picture without Pillow and hands on only what its pixels are decoded from,
# which protects every Pillow, and refuses one past its limits before Pillow holds a pixel of it.
# sequence_ai.base.codec.image has the same, byte for byte - PictureRefused, screen and its walks, and their constants -
# and takes MAX_STREAM_BYTES from sequence_ai.base.constants.limits: this module imports nothing but the standard
# library at module scope, so it can be copied out on its own.

# The most a picture from the network may be. Its bytes: the limit on one item of an observation, MAX_STREAM_BYTES of
# sequence_ai.base.constants.limits, restated as its number - this module imports nothing outside the standard
# library. Its pixels, fixed here: Pillow's Image.MAX_IMAGE_PIXELS can be set to None.
MAX_STREAM_BYTES = 64 * 1024 * 1024
MAX_PICTURE_PIXELS = 89_478_485                                    # Pillow's own default limit
_PNG_KEPT = (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND")          # all Pillow decodes a PNG's pixels from
_ANIMATED = (b"acTL", b"fcTL", b"fdAT")                            # an APNG's frames
_PNG_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}   # by a PNG's colour type
# A walk of a PNG's chunks or a JPEG's markers stops here: a picture has tens, and 64 MiB of empty ones would keep
# Python busy for seconds.
_MOST_CHUNKS = 65536
_MOST_SEGMENTS = 4096
# A JPEG's scans: libjpeg goes over the whole picture once for each - of a progressive one, and of a baseline one whose
# first scan has not all of its components - and a scan can be ten bytes long. A camera writes 1, encoders 18 at most (a
# progressive CMYK picture); Chrome and Android give up at 100 as well.
_MOST_SCANS = 100
# A JPEG's kinds: baseline, extended and progressive (SOF0-2) are taken. The others - lossless, arithmetic-coded,
# hierarchical - and a hierarchical one's DHP and EXP are refused: cameras write none, libjpeg decodes them with code of
# their own, and Pillow 12.3.0 writes past its memory reducing a lossless one, as thumbnail() and draft() do
# (CVE-2026-112403).
_SOF_TAKEN = (0xC0, 0xC1, 0xC2)
_SOF_REFUSED = {0xC3: "a lossless", 0xC5: "a hierarchical", 0xC6: "a hierarchical progressive",
                0xC7: "a hierarchical lossless", 0xC9: "an arithmetic-coded", 0xCA: "an arithmetic-coded progressive",
                0xCB: "an arithmetic-coded lossless", 0xCC: "an arithmetic-coded",
                0xCD: "a hierarchical arithmetic-coded", 0xCE: "a hierarchical arithmetic-coded progressive",
                0xCF: "a hierarchical arithmetic-coded lossless", 0xDE: "a hierarchical", 0xDF: "a hierarchical"}
_FILL = re.compile(rb"\xff+")
# Where a JPEG's scan data may end, as libjpeg finds it: FF, then neither 00 (FF 00 is a byte of the data) nor RST0-7
# (the data goes on after a restart). Fill bytes after the FF are skipped by _end_of_image, not repeated here: re would
# read a long run of them again from each one, its length squared.
_NEXT_MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7]")


class PictureRefused(ValueError):
    """A picture screen() does not hand on, in words that say what is wrong with it. `reason` names the check: "bytes"
    or "pixels" (more than MAX_STREAM_BYTES, or a header declaring more than MAX_PICTURE_PIXELS), "scans" (a JPEG of
    more than _MOST_SCANS), "format" (not a JPEG or PNG it takes, or not laid out as one), "frames" (an animated PNG)
    or "cut" (it ends before its end)."""

    def __init__(self, why: str, reason: str) -> None:
        super().__init__(why)
        self.reason = reason

    def __reduce__(self):
        return type(self), (str(self), self.reason)


def screen(picture: Any, *, formats: tuple[str, ...] = ("JPEG", "PNG")) -> bytes:
    """
    A JPEG or PNG from the network as a decoder may be given it, read from its bytes without decoding them: what is
    handed on decodes to the picture's pixels, and holds nothing else a decoder parses. PictureRefused - its `reason`
    the check, its words what is wrong - for anything else.

        raw = frames.screen(base64.b64decode(data))
        image = Image.open(io.BytesIO(raw), formats=("JPEG", "PNG"))

    `picture` is the encoded bytes; `formats` the kinds taken, "JPEG" and "PNG" or one of them. Refused: more than
    MAX_STREAM_BYTES ("bytes"); a header declaring more than MAX_PICTURE_PIXELS - every JPEG frame header and every
    PNG header is read, as Pillow keeps the last ("pixels"); a JPEG of more than _MOST_SCANS scans ("scans"); an
    animated PNG ("frames"); a picture that ends before its end, a JPEG's EOI or a PNG's IEND ("cut"); anything that is
    not a JPEG or a PNG of `formats`, or not laid out as one - a JPEG of a kind but baseline, extended and progressive
    (lossless, arithmetic-coded, hierarchical), a second frame header, a marker Pillow has no entry for before its image
    data, a PNG whose first chunk is not its IHDR, with a second one, an unknown critical chunk, its image data in two
    runs, a header no decoder reads (a bit depth or a sampling factor there is none of, a palette or a quantization
    table that is missing), a 16-bit greyscale PNG where a JPEG is taken too - a depth map, which Pillow's
    convert("RGB") makes a white picture of ("format").

    Handed on: a JPEG without its application segments but APP0 (JFIF) and APP14 (Adobe) - libjpeg reads those two for
    what the channels hold - and without the bytes between its segments; a PNG of its IHDR, PLTE, tRNS, IDAT and IEND
    chunks; each up to its end, so an MPO's second picture, after the first's EOI, is left out. No decoder reads Exif,
    XMP, an ICC profile or text for the pixels; a picture without any is handed on byte for byte.
    """
    if not isinstance(picture, (bytes, bytearray, memoryview)):
        raise TypeError(f"a picture is screened as its encoded bytes, not {type(picture).__name__}")
    if not formats or not set(formats) <= {"JPEG", "PNG"}:
        raise ValueError(f"formats are JPEG and PNG, or one of them: not {formats!r}")
    if memoryview(picture).nbytes > MAX_STREAM_BYTES:
        raise PictureRefused(f"a picture of {memoryview(picture).nbytes} bytes, over the limit of {MAX_STREAM_BYTES}: "
                             "send a smaller one, of fewer pixels or as a JPEG", "bytes")
    raw = bytes(picture)
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        kind = "PNG"
    elif raw[:3] == b"\xff\xd8\xff":
        kind = "JPEG"
    else:
        raise PictureRefused("not a JPEG or PNG image", "format")
    if kind not in formats:
        raise PictureRefused(f"a {kind} image, where only {' or '.join(formats)} is taken", "format")
    if kind == "JPEG":
        return _jpeg_kept(raw)
    kept = _png_kept(raw)
    if "JPEG" in formats and kept[24:26] == b"\x10\x00":         # its IHDR's bit depth and colour type
        raise PictureRefused("a 16-bit greyscale PNG, as a depth map is saved, where a picture is taken: send the "
                             "picture with 8 bits a channel", "format")
    return kept


def _pixels(width: int, height: int) -> None:
    """PictureRefused for a header that declares more than MAX_PICTURE_PIXELS, or none."""
    if not width * height:
        raise PictureRefused(f"a picture of {width} x {height} pixels", "format")
    if width * height > MAX_PICTURE_PIXELS:
        raise PictureRefused(f"a picture of {width} x {height} pixels, over the limit of {MAX_PICTURE_PIXELS}: "
                             "send it at that many pixels (width x height) or fewer", "pixels")


def _png_kept(raw: bytes) -> bytes:
    """
    A PNG's IHDR, PLTE, tRNS, IDAT and IEND chunks, each as it is, after its signature; PictureRefused where it is not
    laid out as the PNG standard has it: its IHDR first and once, a PLTE and a tRNS at most once each and before its
    image data, its IDAT chunks one after another, an IEND after them, no critical chunk but those; or where its IHDR
    has a bit depth, colour type or filter method there is none of, or the checksum of one of those three is wrong, as
    Pillow refuses it. Pillow decodes the image data of the last IHDR before it, and of the first run of IDAT alone, and
    a palette picture with no palette as black.
    """
    kept, i, chunks, seen = [raw[:8]], 8, 0, set()
    data = "before"                                              # its IDAT chunks: still to come, one by one, past
    while True:
        chunks += 1
        if chunks > _MOST_CHUNKS:
            raise PictureRefused(f"a PNG of more than {_MOST_CHUNKS} chunks", "format")
        length, chunk = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
        end = i + 12 + length                                    # its length, type, data and CRC
        if i + 8 > len(raw) or end > len(raw):
            raise PictureRefused("a PNG that ends before " + ("its image data" if data == "before" else "its IEND"),
                                 "cut")
        if i == 8 and chunk != b"IHDR":
            raise PictureRefused("a PNG whose first chunk is not its IHDR", "format")
        if not chunk.isalpha():
            raise PictureRefused("a PNG with a chunk whose type is not four letters", "format")
        if chunk in _ANIMATED:
            raise PictureRefused("an animated PNG (APNG), where one picture is taken", "frames")
        if chunk == b"IHDR":
            if length < 13:                                      # Pillow refuses a shorter one
                raise PictureRefused("a PNG whose IHDR is cut short", "format")
            width, height, depth, colour, _, filtering = struct.unpack(">IIBBBB", raw[i + 8:i + 20])
            _pixels(width, height)
            if depth not in _PNG_DEPTHS.get(colour, ()):
                raise PictureRefused(f"a PNG of bit depth {depth} and colour type {colour}, which no PNG has", "format")
            if filtering:
                raise PictureRefused(f"a PNG of filter method {filtering}, which no PNG has", "format")
        if chunk in (b"IHDR", b"PLTE", b"tRNS"):
            if chunk in seen:
                raise PictureRefused(f"a PNG with a second {chunk.decode()}", "format")
            if zlib.crc32(raw[i + 4:end - 4]) != int.from_bytes(raw[end - 4:end], "big"):
                raise PictureRefused(f"a PNG whose {chunk.decode()} fails its checksum", "format")
        if chunk == b"IDAT":
            if data == "past":
                raise PictureRefused("a PNG whose image data (IDAT) is in more than one run", "format")
            data = "in"
        elif data == "in":
            data = "past"
        if chunk in (b"PLTE", b"tRNS") and data != "before":
            raise PictureRefused(f"a PNG with its {chunk.decode()} after its image data", "format")
        if chunk == b"IEND":
            if data == "before":
                raise PictureRefused("a PNG with no image data", "format")
            if colour == 3 and b"PLTE" not in seen:
                raise PictureRefused("a palette PNG with no palette (PLTE)", "format")
            kept.append(raw[i:end])
            return b"".join(kept)                                # whatever follows its IEND is left out
        if chunk[:1].isupper() and chunk not in _PNG_KEPT:
            raise PictureRefused(f"a PNG with a critical chunk no decoder here reads ({chunk.decode()})", "format")
        if chunk in _PNG_KEPT:
            kept.append(raw[i:end])
        seen.add(chunk)
        i = end


def _jpeg_kept(raw: bytes) -> bytes:
    """
    A JPEG rebuilt from the segments read before its image data - every application segment but APP0 (JFIF) and APP14
    (Adobe) left out, and the bytes Pillow skips between segments left out too - then its image data as it is, up to
    and with its end of image (EOI); PictureRefused where Pillow could not read its header (it ends before its image
    data, a marker Pillow has no entry for, a length under 2, no frame header, one of other than 8 bits or of other
    than 1, 3 or 4 channels), where libjpeg could not (a sampling factor but 1 to 4, no quantization table), it is of a
    kind but baseline, extended and progressive (_SOF_REFUSED), it has a second frame header, no EOI, or more than
    _MOST_SCANS scans.

    The header is walked as Pillow's JPEG reader walks it, marker by marker as its MARKER table has them: JPG, RST0-7,
    SOI, EOI and JPG0-13 carry no length, the rest of C0-FE do, bytes between segments and FF 00 are skipped, FF FF is
    a fill byte. Its frame header is one of SOF0-2, and the only one: a second is refused, for its size first, as Pillow
    keeps the size of the last. What is handed on is only what was read, so no byte Pillow reads differently reaches it.
    The image data is walked as libjpeg walks it (_end_of_image).
    """
    pieces, i, headers, tables, steps = [raw[:2]], 2, 0, 0, 0    # its start of image, then each segment read
    while True:
        steps += 1
        if steps > _MOST_SEGMENTS:
            raise PictureRefused(f"a JPEG of more than {_MOST_SEGMENTS} segments", "format")
        i = raw.find(b"\xff", i)                                 # bytes between segments: skipped, as by Pillow
        if i < 0:
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        i = _FILL.match(raw, i).end() - 1                        # fill bytes before a marker: skipped too
        if i + 1 >= len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        marker = raw[i + 1]
        if marker == 0x00:                                       # a stuffed zero: skipped too
            i += 2
            continue
        if marker < 0xC0:                                        # no marker of Pillow's: it refuses the header
            raise PictureRefused(f"a JPEG with marker {marker:02X} before its image data", "format")
        if marker in _SOF_REFUSED:
            raise PictureRefused(f"{_SOF_REFUSED[marker]} JPEG (its marker FF {marker:02X}), where only baseline, "
                                 "extended and progressive ones (SOF0, SOF1, SOF2) are taken", "format")
        if marker == 0xC8 or 0xD0 <= marker <= 0xD9 or 0xF0 <= marker <= 0xFD:
            pieces.append(raw[i:i + 2])                          # a marker Pillow reads no length for
            i += 2
            continue
        if i + 4 > len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        length = int.from_bytes(raw[i + 2:i + 4], "big")
        end = i + 2 + length
        if length < 2:                                           # Pillow would step over two bytes, not the segment
            raise PictureRefused("a JPEG whose segments do not line up", "format")
        if end > len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        if marker == 0xDA:                                       # the image data, which libjpeg reads from here on
            if not headers:
                raise PictureRefused("a JPEG with no frame header", "format")
            if not tables:
                raise PictureRefused("a JPEG with no quantization table (DQT)", "format")
            pieces.append(raw[i:_end_of_image(raw, end, steps)])
            return b"".join(pieces)                              # nothing skipped, taken out or after its EOI is in it
        if marker in _SOF_TAKEN:
            if length < 8:                                       # precision, height, width, how many channels
                raise PictureRefused("a JPEG whose frame header is cut short", "format")
            bits, height, width, channels = struct.unpack(">BHHB", raw[i + 4:i + 10])
            _pixels(width, height)
            if headers:                                          # libjpeg refuses it; Pillow reads and keeps each
                raise PictureRefused("a JPEG with a second frame header", "format")
            if bits != 8:
                raise PictureRefused(f"a JPEG of {bits} bits a channel, where 8 are taken", "format")
            if channels not in (1, 3, 4) or length != 8 + 3 * channels:
                raise PictureRefused(f"a JPEG whose frame header is not one of 1, 3 or 4 channels ({channels}, in "
                                     f"{length} bytes)", "format")
            if any(not 1 <= factor <= 4 for each in raw[i + 11:end:3] for factor in (each >> 4, each & 15)):
                raise PictureRefused("a JPEG with a sampling factor that is not 1 to 4", "format")
            headers += 1
        tables += marker == 0xDB
        if not 0xE1 <= marker <= 0xEF or marker == 0xEE:         # all but APP1-APP13 and APP15 is kept
            pieces.append(raw[i:end])
        i = end


def _end_of_image(raw: bytes, i: int, steps: int) -> int:
    """
    Just past the EOI of a JPEG whose image data starts at `i`, after its first start-of-scan segment, walked as libjpeg
    walks it: a scan's data runs to the next marker (_NEXT_MARKER, past any fill bytes), and each marker after it - a
    segment its length long - to the next, the next scan's start among them, until the EOI, where libjpeg stops. TEM and
    the reserved markers (FF 01 to FF BF) have no length: at a restart libjpeg skips their two bytes alone, so what
    follows them is still to be walked. Fill bytes before a byte of the data or a restart (FF FF 00, FF FF D0) are the
    data going on, each counted as a segment. PictureRefused when there is no EOI, or more than _MOST_SCANS scans before
    it.
    """
    scans = 1                                                    # the one whose data starts at `i`
    while True:
        found = _NEXT_MARKER.search(raw, i)                      # past a scan's data, or between two scans
        if found is None:
            raise PictureRefused("a JPEG that ends before its end of image (EOI)", "cut")
        i = _FILL.match(raw, found.start()).end() + 1            # past the FF, its fill bytes and the byte after them
        if i > len(raw):
            raise PictureRefused("a JPEG that ends before its end of image (EOI)", "cut")
        marker = raw[i - 1]
        if marker == 0xD9:
            if scans > _MOST_SCANS:
                raise PictureRefused(f"a JPEG of {scans} scans, over the limit of {_MOST_SCANS}: send it as a baseline "
                                     "JPEG, or as a progressive one of fewer scans", "scans")
            return i
        steps += 1
        if steps > _MOST_SEGMENTS:
            raise PictureRefused(f"a JPEG of more than {_MOST_SEGMENTS} segments", "format")
        if marker < 0xC0 or 0xD0 <= marker <= 0xD7:              # a byte of the data, a restart, one with no length
            continue
        if i + 2 > len(raw):
            raise PictureRefused("a JPEG that ends before its end of image (EOI)", "cut")
        length = int.from_bytes(raw[i:i + 2], "big")
        if length < 2:
            raise PictureRefused("a JPEG whose segments do not line up", "format")
        scans += marker == 0xDA
        i += length                                              # after a start of scan, its data: searched as above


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
