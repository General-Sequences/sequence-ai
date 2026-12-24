"""
The image codec: one camera frame <-> the base64 string the wire carries.

`encode` (frame -> base64 JPEG) is the SDK's client-side path; `decode` (base64 -> uint8 RGB array)
is the container/worker's server-side path. They live together so the wire format — JPEG, quality
95, RGB — is defined once and provable by a round-trip test, and so the SDK and the worker cannot
drift on what they put on and take off the wire.

Pillow is imported lazily inside each function, never at module scope: a caller who only passes
pre-encoded strings must not need it installed.

Nothing here fits a frame to a policy behind the caller's back: `encode` sends the frame it is given, `resize_image` is
the tool the robot calls to fit one the way a camera's contract says the policy was trained, and `image_size` reads a
frame's width and height from its header - what the worker checks a declared camera against.
"""
from __future__ import annotations

import base64
import binascii
import io
import re
import struct
import zlib
from typing import Any

from sequence_ai.base.constants.limits import MAX_STREAM_BYTES







DEFAULT_JPEG_QUALITY = 95


def _rgb(img: Any) -> Any:
    """A PIL image as RGB. ValueError for one with values over 255, as a depth map has: Pillow cuts each at 255, so the
    policy would be sent a white picture."""
    if img.mode == "RGB":
        return img
    if img.mode[0] in "IF":
        most = (img if img.mode in ("I", "F") else img.convert("I")).getextrema()[1]
        if most > 255:
            raise ValueError(f"a depth map, or another array of values over 255 (its largest is {most:g}), where a "
                             "picture is taken: send the array as it is, or scale it to 8 bits first")
    return img.convert("RGB")


def encode(frame: Any, *, quality: int = DEFAULT_JPEG_QUALITY) -> str:
    """
    One camera frame to the base64 image that `ImageFrame.data` carries.

    `frame` may be a numpy array, a PIL image, raw `bytes` already encoded, or a `str` already base64
    — the last two pass through untouched, so a caller with their own pipeline is not forced through
    this one. Codec is JPEG at `quality`, unconditionally, at the frame's own size: fitting it to a
    policy is `resize_image`, called by the robot.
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

    img = _rgb(frame if hasattr(frame, "save") else Image.fromarray(frame))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def decode(data: str) -> "Any":
    """
    base64 JPEG/PNG -> HxWx3 uint8 RGB array — the worker's server-side inverse of `encode`.

    This is what turns `ImageFrame.data` back into pixels for the model. Send JPEG q95: 16x smaller
    than a JSON int array, ~0.5% action delta.

    It takes a JPEG or a PNG, by what its bytes are, read by screen() before Pillow is given it and then opened with
    Pillow's JPEG and PNG readers alone:
      - what no decoder reads for the pixels is taken out: a JPEG's application segments but APP0 (JFIF) and APP14
        (Adobe) - Exif, XMP, ICC profiles, MPF, which Pillow parses as it opens a picture - a PNG's chunks but IHDR,
        PLTE, tRNS, IDAT and IEND, and whatever follows the end of either. The pixels are the same; a JPEG of several
        pictures (MPO, as stereo cameras and phones write) gives its first.
      - a picture of more than MAX_STREAM_BYTES, one whose header declares more pixels than MAX_PICTURE_PIXELS, or a
        JPEG of more than 100 scans raises PIL.Image.DecompressionBombError before any is decoded, whatever
        PIL.Image.MAX_IMAGE_PIXELS is.
      - anything else screen() refuses - another format Pillow opens (TIFF, BMP, GIF, WebP, ...), bytes that are no
        picture, an animated PNG, one cut short, a 16-bit greyscale PNG (a depth map: decode_depth), a header Pillow
        could not read - raises PIL.UnidentifiedImageError; either is raised from the screen's PictureRefused, whose
        `reason` names the check. A picture Pillow opens and
        cannot decode (a marker libjpeg does not take, broken image data) raises the OSError Pillow raises.

    Returns a read-only numpy array; numpy comes with sequence-ai alongside Pillow.
    """
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(data, validate=False)
    try:
        raw = screen(raw)
    except PictureRefused as e:
        raise _as_pillows(e) from e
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
    return _rgb(img)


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

















MAX_PICTURE_PIXELS = 89_478_485
_PNG_KEPT = (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND")
_ANIMATED = (b"acTL", b"fcTL", b"fdAT")
_PNG_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}


_MOST_CHUNKS = 65536
_MOST_SEGMENTS = 4096



_MOST_SCANS = 100




_SOF_TAKEN = (0xC0, 0xC1, 0xC2)
_SOF_REFUSED = {0xC3: "a lossless", 0xC5: "a hierarchical", 0xC6: "a hierarchical progressive",
                0xC7: "a hierarchical lossless", 0xC9: "an arithmetic-coded", 0xCA: "an arithmetic-coded progressive",
                0xCB: "an arithmetic-coded lossless", 0xCC: "an arithmetic-coded",
                0xCD: "a hierarchical arithmetic-coded", 0xCE: "a hierarchical arithmetic-coded progressive",
                0xCF: "a hierarchical arithmetic-coded lossless", 0xDE: "a hierarchical", 0xDF: "a hierarchical"}
_FILL = re.compile(rb"\xff+")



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
    if "JPEG" in formats and kept[24:26] == b"\x10\x00":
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
    data = "before"
    while True:
        chunks += 1
        if chunks > _MOST_CHUNKS:
            raise PictureRefused(f"a PNG of more than {_MOST_CHUNKS} chunks", "format")
        length, chunk = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
        end = i + 12 + length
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
            if length < 13:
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
            return b"".join(kept)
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
    pieces, i, headers, tables, steps = [raw[:2]], 2, 0, 0, 0
    while True:
        steps += 1
        if steps > _MOST_SEGMENTS:
            raise PictureRefused(f"a JPEG of more than {_MOST_SEGMENTS} segments", "format")
        i = raw.find(b"\xff", i)
        if i < 0:
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        i = _FILL.match(raw, i).end() - 1
        if i + 1 >= len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        marker = raw[i + 1]
        if marker == 0x00:
            i += 2
            continue
        if marker < 0xC0:
            raise PictureRefused(f"a JPEG with marker {marker:02X} before its image data", "format")
        if marker in _SOF_REFUSED:
            raise PictureRefused(f"{_SOF_REFUSED[marker]} JPEG (its marker FF {marker:02X}), where only baseline, "
                                 "extended and progressive ones (SOF0, SOF1, SOF2) are taken", "format")
        if marker == 0xC8 or 0xD0 <= marker <= 0xD9 or 0xF0 <= marker <= 0xFD:
            pieces.append(raw[i:i + 2])
            i += 2
            continue
        if i + 4 > len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        length = int.from_bytes(raw[i + 2:i + 4], "big")
        end = i + 2 + length
        if length < 2:
            raise PictureRefused("a JPEG whose segments do not line up", "format")
        if end > len(raw):
            raise PictureRefused("a JPEG that ends before its image data", "cut")
        if marker == 0xDA:
            if not headers:
                raise PictureRefused("a JPEG with no frame header", "format")
            if not tables:
                raise PictureRefused("a JPEG with no quantization table (DQT)", "format")
            pieces.append(raw[i:_end_of_image(raw, end, steps)])
            return b"".join(pieces)
        if marker in _SOF_TAKEN:
            if length < 8:
                raise PictureRefused("a JPEG whose frame header is cut short", "format")
            bits, height, width, channels = struct.unpack(">BHHB", raw[i + 4:i + 10])
            _pixels(width, height)
            if headers:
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
        if not 0xE1 <= marker <= 0xEF or marker == 0xEE:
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
    scans = 1
    while True:
        found = _NEXT_MARKER.search(raw, i)
        if found is None:
            raise PictureRefused("a JPEG that ends before its end of image (EOI)", "cut")
        i = _FILL.match(raw, found.start()).end() + 1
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
        if marker < 0xC0 or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > len(raw):
            raise PictureRefused("a JPEG that ends before its end of image (EOI)", "cut")
        length = int.from_bytes(raw[i:i + 2], "big")
        if length < 2:
            raise PictureRefused("a JPEG whose segments do not line up", "format")
        scans += marker == 0xDA
        i += length


def _as_pillows(refused: PictureRefused) -> Exception:
    """The screen's refusal as the error Pillow raises for it: too many bytes, pixels or scans as a decompression bomb,
    anything else as a picture it cannot identify."""
    from PIL import Image, UnidentifiedImageError

    too_large = refused.reason in ("bytes", "pixels", "scans")
    return (Image.DecompressionBombError if too_large else UnidentifiedImageError)(str(refused))



_DEPTH_UNITS = {"m": 1000.0, "mm": 1.0}


def encode_depth(depth: Any, *, unit: str = "m") -> str:
    """A depth map -> the base64 16-bit PNG a depth frame (ImageFrame kind="depth") carries: millimetres as uint16, 0
    where there is no reading (NaN, inf, <= 0), clipped at 65.535 m. `unit` is what the array holds: "m" (float metres,
    the default) or "mm". Lossless, unlike the JPEG colour frames take — a depth error is a geometry error."""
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

    A depth frame is a 16-bit PNG, and a PNG is all it takes, read by screen() before Pillow is given it and opened with
    Pillow's PNG reader alone: one of more than MAX_STREAM_BYTES, or whose header declares more pixels than
    MAX_PICTURE_PIXELS, raises PIL.Image.DecompressionBombError before any is decoded, anything else screen() refuses -
    anything that is not a PNG, a JPEG included, an animated one, one cut short - PIL.UnidentifiedImageError, and a PNG
    Pillow cannot decode the OSError Pillow raises. Read-only."""
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(data, validate=False)


    try:
        raw = screen(raw, formats=("PNG",))
    except PictureRefused as e:
        raise _as_pillows(e) from e
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as img:


        img.load()
        return np.asarray(img, dtype=np.uint16)
