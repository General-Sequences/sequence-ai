# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The pictures the decode tests send a server, each made here by Pillow or written byte by byte rather than read from a
file, so what each one is can be read here: the formats Pillow opens and a server takes no picture in (TIFF, an MPO of
two pictures, a run-length BMP, GIF, WebP); JPEGs carrying the metadata segments Pillow parses as it opens one, the
public advisories' among them; PNGs whose header declares more pixels than Pillow's limit. And the tripwires that fail
a test the moment Pillow enters a reader a picture from the network must not reach, and the measure of the memory
Pillow holds a picture's pixels in, which tracemalloc does not see.
"""

from __future__ import annotations

import io
import os
import pathlib
import random
import struct
import subprocess
import sys
import zlib

from PIL import Image, features

ROOT = pathlib.Path(__file__).resolve().parents[2]


def gradient(mode: str = "RGB", size: tuple[int, int] = (64, 48)) -> Image.Image:
    """A picture of three different gradients, one per channel, so an encoder does real work and a changed pixel
    shows; in `mode`."""
    grey = Image.linear_gradient("L").resize(size)
    flipped = grey.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return Image.merge("RGB", (grey, grey.rotate(180), flipped)).convert(mode)


def saved(picture: Image.Image, fmt: str, **options) -> bytes:
    """`picture` as the bytes Pillow writes for `fmt`."""
    buf = io.BytesIO()
    picture.save(buf, format=fmt, **options)
    return buf.getvalue()


def mpo() -> bytes:
    """An MPO of two pictures, as a stereo camera or a phone writes one: Pillow reads it as MPO only with two or more
    (one picture is a JPEG to it), so the second is what makes it an MPO."""
    return saved(gradient(), "MPO", save_all=True, append_images=[gradient().rotate(90)])


def rle_bmp(bits: int) -> bytes:
    """A 4 x 2 BMP compressed run-length, BI_RLE8 at 8 bits a pixel and BI_RLE4 at 4. Pillow writes no compressed BMP,
    so it is written here byte by byte: each row one run of a palette index, an end of line after it, an end of
    bitmap at the end."""
    colours = 1 << bits
    palette = b"".join(bytes((i * 255 // (colours - 1), 64, 255 - i * 255 // (colours - 1), 0)) for i in range(colours))
    # a run is (count, index): at 4 bits the byte holds two indexes, which the run alternates
    runs = b"".join(bytes((4, (row + 1) * (0x11 if bits == 4 else 1))) + b"\0\0" for row in range(2)) + b"\0\1"
    offset = 14 + 40 + len(palette)
    info = struct.pack("<IiiHHIIiiII", 40, 4, 2, 1, bits, 1 if bits == 8 else 2, len(runs), 2835, 2835, colours, 0)
    return b"BM" + struct.pack("<IHHI", offset + len(runs), 0, 0, offset) + info + palette + runs


def foreign() -> dict[str, tuple[bytes, str]]:
    """The pictures in formats Pillow opens and a server takes none in: name -> (bytes, the format Pillow reads)."""
    pictures = {
        "tiff": (saved(gradient(), "TIFF"), "TIFF"),
        "bmp rle8": (rle_bmp(8), "BMP"),
        "bmp rle4": (rle_bmp(4), "BMP"),
        "gif": (saved(gradient("P"), "GIF"), "GIF"),
    }
    if features.check("webp"):                                   # a Pillow built without libwebp opens none
        pictures["webp"] = (saved(gradient(), "WEBP"), "WEBP")
    return pictures


# ── JPEG segments ─────────────────────────────────────────────────────────────────────────────────────────────────────
def segment(marker: int, payload: bytes) -> bytes:
    """One JPEG marker segment: FF, the marker, the length that counts itself, the payload."""
    return bytes((0xFF, marker)) + (len(payload) + 2).to_bytes(2, "big") + payload


def inserted(jpeg: bytes, segments: bytes) -> bytes:
    """`jpeg` with `segments` right after its start-of-image marker."""
    return jpeg[:2] + segments + jpeg[2:]


def without_jfif(jpeg: bytes) -> bytes:
    """`jpeg` without the JFIF (APP0) segment Pillow writes first. With no JFIF density, Pillow's JPEG reader reads the
    picture's dpi from its Exif segment as it opens it (JpegImageFile._read_dpi_from_exif)."""
    assert jpeg[2:4] == b"\xff\xe0", "Pillow writes its JFIF segment first"
    return jpeg[:2] + jpeg[4 + int.from_bytes(jpeg[4:6], "big"):]


def shared_tags(n: int) -> bytes:
    """A little-endian TIFF directory of `n` BYTE tags that each claim the whole directory as their value: Pillow 12.3
    reads each its own copy, n times the segment (CVE-2026-128066, GHSA-wqgw-9xfh-qf2g)."""
    size = 8 + 2 + 12 * n + 4
    entries = b"".join(struct.pack("<HHLL", tag, 1, size - 1, 1) for tag in range(1000, 1000 + n))
    return b"II*\0" + struct.pack("<LH", 8, n) + entries + b"\0" * 4


def exif_behind_a_jpg0_marker(jpeg: bytes) -> bytes:
    """`jpeg` (a JPEG with no JFIF segment) with JPG0 (FF F0) after its start of image, then two bytes that read as a
    length reaching over the Exif segment after them, then an Exif segment of 2,000 tags sharing their bytes. Pillow
    reads no length for JPG0: it skips the two bytes and parses the Exif inside Image.open - a walk that took them for
    JPG0's length would hand that Exif on as it is."""
    exif = segment(0xE1, b"Exif\0\0" + shared_tags(2000))
    return inserted(jpeg, b"\xff\xf0" + (len(exif) + 2).to_bytes(2, "big") + exif)


def _frame_header(jpeg: bytes) -> tuple[int, int]:
    """Where `jpeg`'s frame header (SOF0, as Pillow writes it) starts, and where it ends."""
    at = jpeg.index(b"\xff\xc0")
    return at, at + 2 + int.from_bytes(jpeg[at + 2:at + 4], "big")


def jpeg_declaring(width: int, height: int) -> bytes:
    """An 8 x 8 JPEG whose frame header (SOF0) declares `width` x `height`: its image data is still the 8 x 8 one."""
    jpeg = saved(gradient(size=(8, 8)), "JPEG")
    at, _ = _frame_header(jpeg)
    return jpeg[:at + 5] + struct.pack(">HH", height, width) + jpeg[at + 9:]   # past marker, length and precision


def jpeg_of_two_frame_headers(width: int, height: int) -> bytes:
    """An 8 x 8 JPEG with a second frame header (SOF0) after its first that declares `width` x `height`: Pillow reads
    both, and keeps the size of the last."""
    jpeg = saved(gradient(size=(8, 8)), "JPEG")
    at, end = _frame_header(jpeg)
    frame = bytearray(jpeg[at + 4:end])
    frame[1:5] = struct.pack(">HH", height, width)               # its height, then its width, after the precision
    return jpeg[:end] + segment(0xC0, bytes(frame)) + jpeg[end:]


def of_kind(jpeg: bytes, marker: int) -> bytes:
    """`jpeg` (baseline, as Pillow writes it) with its frame header's marker made `marker`: a JPEG that says it is of
    another kind - lossless, arithmetic-coded, hierarchical - before its image data, which is not."""
    at, _ = _frame_header(jpeg)
    return jpeg[:at + 1] + bytes((marker,)) + jpeg[at + 2:]


def lossless_jpeg(width: int = 1024, height: int = 768) -> bytes:
    """
    A lossless JPEG (SOF3) of `width` x `height` grey pixels, all 128, written here byte by byte as no writer of
    Pillow's writes one: predictor 1, each pixel's difference from it 0, coded as the one 1-bit code of its Huffman
    table - a bit a pixel, all zeros. 98,353 bytes at 1024 x 768. Pillow 12.3.0's thumbnail() of one, to half its
    size or less, writes past its memory: the process dies (SIGSEGV, SIGBUS or SIGTRAP), or raises OSError, run to run
    (CVE-2026-112403); decoded at its own size, it decodes.
    """
    frame = segment(0xC3, struct.pack(">BHHB", 8, height, width, 1) + bytes((1, 0x11, 0)))
    table = segment(0xC4, bytes((0x00, 1)) + bytes(15) + bytes((0,)))   # DC table 0: one code of length 1, for 0
    scan = segment(0xDA, bytes((1, 1, 0x00, 1, 0, 0)))                  # one component, table 0, predictor 1
    return b"\xff\xd8" + frame + table + scan + bytes((width * height + 7) // 8) + b"\xff\xd9"


def scan_starts(jpeg: bytes) -> list[int]:
    """Where each scan of `jpeg` - as an encoder writes one, no fill bytes in it - starts: its SOS segments."""
    starts, i = [], 2
    while jpeg[i + 1] != 0xD9:
        if jpeg[i + 1] == 0xDA:
            starts.append(i)
        i += 2 + int.from_bytes(jpeg[i + 2:i + 4], "big")
        while jpeg[i] != 0xFF or jpeg[i + 1] == 0x00 or 0xD0 <= jpeg[i + 1] <= 0xD7:     # after an SOS, its data
            i += 1
    return starts


def rescanned(jpeg: bytes, count: int) -> bytes:
    """`jpeg` made `count` scans long: its first scan again and again right after itself, before any that refines it, so
    each time it decodes to the coefficients it did and the picture is the same."""
    starts = scan_starts(jpeg)
    first, second = starts[:2]
    return jpeg[:second] + jpeg[first:second] * (count - len(starts)) + jpeg[second:]


def a_component_a_scan(grey: bytes) -> bytes:
    """A baseline colour JPEG with one scan for each of its three components, as `cjpeg -scans` writes one, each the
    image data of `grey` (a grey JPEG as Pillow writes it). libjpeg decodes every scan of one like this, and keeps only
    the first of a baseline JPEG whose first scan has all of its components."""
    at, end = _frame_header(grey)
    (scan,) = scan_starts(grey)
    data = grey[scan + 2 + int.from_bytes(grey[scan + 2:scan + 4], "big"):-2]
    frame = grey[at + 4:at + 9] + bytes((3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0))   # its precision and size, then three
    scans = b"".join(segment(0xDA, bytes((1, component, 0, 0, 63, 0))) + data for component in (1, 2, 3))
    return grey[:at] + segment(0xC0, frame) + grey[end:scan] + scans + b"\xff\xd9"


def scans_behind_a_reserved_marker(jpeg: bytes, hidden: bytes) -> bytes:
    """
    Two progressive JPEGs of one size, with restart markers, made one: `jpeg` up to the last restart of its first scan,
    then FF 05 - a marker the standard reserves - and two bytes that read as a length reaching over the rest of that
    scan and every scan of `hidden`, then its end. libjpeg, at a restart, skips FF 05 alone to look for the next marker,
    so it decodes them all and the picture is `hidden`'s; a walk that took the length would see one scan.
    """
    first, second = scan_starts(jpeg)[:2]
    restart = max(jpeg.rfind(bytes((0xFF, 0xD0 + n)), first, second) for n in range(8))
    frame = hidden.index(b"\xff\xc2")                            # its tables and scans follow its frame header
    after = jpeg[restart:second] + hidden[frame + 2 + int.from_bytes(hidden[frame + 2:frame + 4], "big"):-2]
    return jpeg[:restart] + b"\xff\x05" + (len(after) + 2).to_bytes(2, "big") + after + b"\xff\xd9"


def advisories(jpeg: bytes) -> dict[str, bytes]:
    """`jpeg` (a JPEG with no JFIF segment) carrying what each public advisory crafts, in the segments Pillow parses
    inside Image.open: an Exif or MPF directory of 2,000 tags over the same bytes (CVE-2026-128066), and 1 MB of Exif
    segments that are "Exif\\0\\0" over and over, which Pillow 12.3 copies once a marker (CVE-2026-96643)."""
    return {
        "exif tags sharing their bytes": inserted(jpeg, segment(0xE1, b"Exif\0\0" + shared_tags(2000))),
        "mpf tags sharing their bytes": inserted(jpeg, segment(0xE2, b"MPF\0" + shared_tags(2000))),
        "repeated exif markers": inserted(jpeg, segment(0xE1, b"Exif\0\0" * 10922) * 16),
    }


# ── PNGs by their header ──────────────────────────────────────────────────────────────────────────────────────────────
def _chunk(kind: bytes, data: bytes) -> bytes:
    """One PNG chunk: its length, its type, its data and the CRC of the last two."""
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _ihdr(width: int, height: int) -> bytes:
    """The header of a one-bit grey PNG of `width` x `height`."""
    return _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0))


def black_png(width: int, height: int, *, header_first: tuple[int, int] | None = None) -> bytes:
    """A real PNG of `width` x `height` black pixels at one bit each, its rows compressed one at a time: 90 million
    pixels are about 11 KB, and are never held whole here. With `header_first`, a second header declaring that size is
    written before the true one; Pillow reads the last one before the image data."""
    rows = zlib.compressobj(9)
    row = bytes(1 + (width + 7) // 8)                            # a row: its filter byte (none) and its bits, all 0
    data = b"".join(rows.compress(row) for _ in range(height)) + rows.flush()
    first = _ihdr(*header_first) if header_first else b""
    return b"\x89PNG\r\n\x1a\n" + first + _ihdr(width, height) + _chunk(b"IDAT", data) + _chunk(b"IEND", b"")


def png_headers(*sizes: tuple[int, int]) -> bytes:
    """A PNG with one IHDR for each (width, height) in `sizes` - 8-bit RGB - then the image data of one black pixel:
    Pillow keeps the size of the last IHDR before the image data."""
    headers = b"".join(_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) for w, h in sizes)
    return b"\x89PNG\r\n\x1a\n" + headers + _chunk(b"IDAT", zlib.compress(bytes(4))) + _chunk(b"IEND", b"")


def animated(png: bytes) -> bytes:
    """`png` as an animated PNG of one frame, its own image data: an acTL and the frame's fcTL after its IHDR, as
    Pillow's APNG writer puts them. Pillow opens it as an APNG and decodes the picture."""
    width, height = struct.unpack(">II", png[16:24])
    frame = struct.pack(">IIIIIHHBB", 0, width, height, 0, 0, 1, 1, 0, 0)  # sequence 0, the whole picture, delay 1/1
    return png[:33] + _chunk(b"acTL", struct.pack(">II", 1, 0)) + _chunk(b"fcTL", frame) + png[33:]


def padded(png: bytes, size: int) -> bytes:
    """`png` made `size` bytes long by a private ancillary chunk of zeros after its IHDR: a picture of that many bytes
    whose pixels are `png`'s."""
    return png[:33] + _chunk(b"prVt", bytes(size - len(png) - 12)) + png[33:]


def without_end(picture: bytes) -> bytes:
    """`picture` - a JPEG or a PNG as Pillow writes them - without its last marker or chunk: a JPEG's EOI, a PNG's IEND.
    Its image data is whole: Pillow alone decodes it to the picture."""
    if picture[:2] == b"\xff\xd8":
        assert picture[-2:] == b"\xff\xd9"
        return picture[:-2]
    assert picture[-12:] == _chunk(b"IEND", b"")
    return picture[:-12]


def cleared_apng(width: int, height: int) -> bytes:
    """
    An animated PNG of `width` x `height` RGBA whose one frame is a single pixel that clears to the background after
    it (APNG dispose_op 1): about 120 bytes. Opening it, Pillow before 13.0.0 fills a canvas of the whole declared
    size inside Image.open - 4 bytes a pixel - before its own check of the size runs (GHSA-5xm2-6676-qcp9).
    """
    frame = struct.pack(">IIIIIHHBB", 0, 1, 1, 0, 0, 1, 1, 1, 0)  # sequence 0, 1 x 1 at 0,0, delay 1/1, background
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + _chunk(b"acTL", struct.pack(">II", 1, 0)) + _chunk(b"fcTL", frame)
            + _chunk(b"IDAT", zlib.compress(b"\0" + bytes(4))) + _chunk(b"IEND", b""))


# ── what a test watches ───────────────────────────────────────────────────────────────────────────────────────────────
def tripwires(monkeypatch) -> list[str]:
    """
    Pillow's readers a picture from the network must never reach, each made to fail the moment it is entered: the MPO,
    TIFF, BMP, GIF and WebP readers; the TIFF directory reader an Exif or MPF segment is parsed with; getexif; and the
    JPEG reader's reading of the dpi from Exif, when there is Exif to read (every JPEG's opening calls it, and it
    returns at once when there is none). Each entry is recorded as well as raised, since Pillow catches some of what is
    raised inside it - an MPF segment it cannot read is only a warning - and the record is returned, for the test to
    find empty.

    An MPO is not opened by MpoImageFile._open: Image.open hands every JPEG to the JPEG reader, which turns one whose
    MPF segment counts two pictures or more into an MPO through MpoImageFile.adopt and _after_jpeg_open.
    """
    from PIL import BmpImagePlugin, GifImagePlugin, JpegImagePlugin, MpoImagePlugin, TiffImagePlugin

    entered: list[str] = []

    def wire(name, original=None, armed=lambda self: True):
        def tripped(self, *args, **kwargs):
            if armed(self):
                entered.append(name)
                raise AssertionError(f"Pillow entered {name}")
            return original(self, *args, **kwargs)
        return tripped

    targets = [(MpoImagePlugin.MpoImageFile, "_open"), (MpoImagePlugin.MpoImageFile, "_after_jpeg_open"),
               (TiffImagePlugin.TiffImageFile, "_open"), (TiffImagePlugin.ImageFileDirectory_v2, "load"),
               (BmpImagePlugin.BmpImageFile, "_open"), (GifImagePlugin.GifImageFile, "_open"),
               (Image.Image, "getexif")]
    if features.check("webp"):
        from PIL import WebPImagePlugin

        targets.append((WebPImagePlugin.WebPImageFile, "_open"))
    for owner, attribute in targets:
        monkeypatch.setattr(owner, attribute, wire(f"{owner.__name__}.{attribute}"))
    jpeg = JpegImagePlugin.JpegImageFile
    monkeypatch.setattr(jpeg, "_read_dpi_from_exif", wire("JpegImageFile._read_dpi_from_exif", jpeg._read_dpi_from_exif,
                                                          lambda self: "exif" in self.info and "dpi" not in self.info))
    return entered


def opened(monkeypatch) -> list[str]:
    """Image.open made to fail the moment it is called, each call recorded and the record returned: a picture refused
    from its header is never given to Pillow at all."""
    calls: list[str] = []

    def tripped(*args, **kwargs):
        calls.append("Image.open")
        raise AssertionError("Pillow was given the picture")

    monkeypatch.setattr(Image, "open", tripped)
    return calls


_RESIDENT = """
import base64, importlib, io, resource, sys, warnings
from PIL import Image
module, name = sys.argv[1].split(":")
entry = getattr(importlib.import_module(module), name)
text = sys.argv[3] == "text"
def give(raw):
    return entry(base64.b64encode(raw).decode() if text else raw)
small = io.BytesIO()
Image.new("I;16" if name == "decode_depth" else "RGB", (8, 8)).save(small, format="PNG")
give(small.getvalue())
picture = open(sys.argv[2], "rb").read()
unit = 1 if sys.platform == "darwin" else 1024
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
warnings.simplefilter("ignore")
try:
    give(picture)
    outcome = "returned"
except Exception as e:
    outcome = type(e).__name__
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - before, outcome)
"""


def resident_growth(entry: str, picture: bytes, folder: pathlib.Path, *, text: bool) -> tuple[int, str]:
    """
    How many bytes a fresh Python's resident-memory high-water mark rises by while `entry` ("module:function") is given
    `picture` (as base64 text when `text`), after the entry is imported and a small PNG decoded once; and what it
    raised ("returned" when nothing). Pillow holds a picture's pixels in memory of its own, which tracemalloc does not
    see; the process's high-water mark does.
    """
    path = folder / "picture"
    path.write_bytes(picture)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", _RESIDENT, entry, str(path), "text" if text else "bytes"],
                          capture_output=True, text=True, cwd=ROOT, env=env, timeout=300)
    assert done.returncode == 0, done.stderr
    grown, outcome = done.stdout.split()
    return int(grown), outcome


def _without(jpeg: bytes, marker: int) -> bytes:
    """`jpeg` without its segments of `marker` before its image data."""
    kept, i = [jpeg[:2]], 2
    while jpeg[i + 1] != 0xDA:
        end = i + 2 + int.from_bytes(jpeg[i + 2:i + 4], "big")
        kept.append(b"" if jpeg[i + 1] == marker else jpeg[i:end])
        i = end
    return b"".join(kept) + jpeg[i:]


def _set(picture: bytes, at: int, value: int) -> bytes:
    return picture[:at] + bytes((value,)) + picture[at + 1:]


def undecodable() -> dict[str, tuple[bytes, str]]:
    """Pictures laid out as a PNG or a JPEG whose header no decoder reads: name -> (its bytes, the words of its
    refusal). Pillow refuses each, but the palette PNG with no palette, which it makes black."""
    png, jpeg = saved(gradient(), "PNG"), saved(gradient(), "JPEG")
    size, rest = png[16:24], png[33:]                            # its width and height, its chunks after the IHDR
    frame = jpeg.index(b"\xff\xc0") + 4                          # its frame header: precision, height, width, channels

    def header(*fields: int) -> bytes:                           # `png` with these for its last five bytes of IHDR
        return png[:8] + _chunk(b"IHDR", size + bytes(fields)) + rest

    return {
        "png of 3 bits a channel": (header(3, 2, 0, 0, 0), "bit depth 3 and colour type 2"),
        "png of colour type 5": (header(8, 5, 0, 0, 0), "bit depth 8 and colour type 5"),
        "png of another filter method": (header(8, 2, 0, 1, 0), "filter method 1"),
        "png of a palette without one": (header(8, 3, 0, 0, 0), "no palette"),
        "png whose header fails its checksum": (_set(png, 29, png[29] ^ 1), "IHDR fails its checksum"),
        "png of no pixels": (png[:8] + _chunk(b"IHDR", bytes(4) + png[20:29]) + rest, "0 x 48 pixels"),
        "jpeg of 12 bits a channel": (_set(jpeg, frame, 12), "12 bits a channel"),
        "jpeg of two channels": (_set(jpeg, frame + 5, 2), "frame header"),
        "jpeg of a sampling factor of 0": (_set(jpeg, frame + 7, 0), "sampling factor"),
        "jpeg of no quantization table": (_without(jpeg, 0xDB), "quantization table"),
        "jpeg of no pixels": (_set(_set(jpeg, frame + 1, 0), frame + 2, 0), "64 x 0 pixels"),
    }


def broken_inside() -> dict[str, bytes]:
    """PNGs whose layout and checksums are right and whose image data does not decompress."""
    png = saved(gradient(), "PNG")
    data = zlib.compress(random.Random(1).randbytes(48 * (1 + 64 * 3)))
    half = len(data) // 2
    return {
        "png of data that is not compressed": png[:33] + _chunk(b"IDAT", b"not compressed" * 40) + _chunk(b"IEND", b""),
        "png of data broken half way": (png[:33] + _chunk(b"IDAT", data[:half] + b"\x00\xff\x13\x77" * 8 + data[half:])
                                        + _chunk(b"IEND", b"")),
    }
