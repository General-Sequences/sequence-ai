# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A camera frame resized on the robot (sequence_ai/network/frames.py): `encode()` sends a frame at its own size and
returns already-encoded input without re-encoding it; `resize_image` resizes one the way a policy was trained, with its
mode and filter passed explicitly; "pad" matches openpi's resize_with_pad byte for byte; `image_size` reads a frame's
size from its header; `decode` turns a JPEG or PNG back into the array on the server, and opens nothing else.

Adapted from Physical-Intelligence/openpi packages/openpi-client/src/openpi_client/image_tools.py (Apache-2.0): the
reference the test holds "pad" to is openpi's resize_with_pad (THIRD_PARTY_NOTICES.md).

    python -m pytest -q tests/network/test_frames.py
"""

import base64
import io
import struct

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from sequence_ai.network.frames import (  # noqa: E402
    DEFAULT_JPEG_QUALITY,
    FILTERS,
    MODES,
    decode,
    encode,
    image_size,
    resize_image,
)
from tests.network import _pictures as pictures  # noqa: E402


def _decoded(data: str):
    return Image.open(io.BytesIO(base64.b64decode(data)))


def _frame(h: int, w: int, seed: int = 0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _template_encode(frame, width: int, height: int) -> str:
    """openpi's resize_with_pad, then JPEG at 95: the reference "pad" must match, byte for byte."""
    img = Image.fromarray(frame).convert("RGB")
    cur_width, cur_height = img.size
    if (cur_width, cur_height) != (width, height):
        ratio = max(cur_width / width, cur_height / height)
        resized_width, resized_height = int(cur_width / ratio), int(cur_height / ratio)
        resized = img.resize((resized_width, resized_height), resample=Image.BILINEAR)
        img = Image.new(resized.mode, (width, height), 0)
        img.paste(resized, (max(0, int((width - resized_width) / 2)), max(0, int((height - resized_height) / 2))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def test_a_str_is_returned_unchanged_and_bytes_are_only_base64_encoded():
    assert encode("aGVsbG8=") == "aGVsbG8="
    assert encode(b"hello") == base64.b64encode(b"hello").decode()


def test_a_frame_is_encoded_at_its_own_size():
    """A frame is encoded at its own size: resizing it is the caller's decision."""
    assert _decoded(encode(_frame(1080, 1920))).size == (1920, 1080)
    assert _decoded(encode(_frame(126, 224))).size == (224, 126)


def test_the_codec_is_always_jpeg():
    assert _decoded(encode(_frame(64, 64))).format == "JPEG"
    assert DEFAULT_JPEG_QUALITY == 95


@pytest.mark.parametrize("size", [(224, 224), (320, 180), (640, 360), (320, 240), (256, 256)])
@pytest.mark.parametrize("shape", [(720, 1280), (480, 640), (1280, 720), (256, 256), (100, 1000)])
def test_pad_matches_openpis_resize_with_pad_byte_for_byte(size, shape):
    """Common policy input sizes, from landscape, portrait, square and extreme-aspect frames."""
    frame = _frame(*shape)
    assert encode(resize_image(frame, *size, mode="pad", filter="bilinear")) == _template_encode(frame, *size)


def test_stretch_fills_the_box_and_a_frame_already_that_size_is_not_resampled():
    stretched = resize_image(_frame(480, 640), 320, 180, mode="stretch", filter="lanczos")
    assert stretched.size == (320, 180) and np.asarray(stretched)[0].any()      # no black band: filled, not padded
    same = Image.fromarray(_frame(224, 224, seed=2))
    assert resize_image(same, 224, 224, mode="pad", filter="bilinear").tobytes() == same.tobytes()


def test_mode_and_filter_have_no_default():
    """With a default filter, LANCZOS frames once reached a policy trained on BILINEAR ones."""
    with pytest.raises(TypeError):
        resize_image(_frame(64, 64), 32, 32)                                     # type: ignore[call-arg]
    with pytest.raises(ValueError, match="mode must be one of"):
        resize_image(_frame(64, 64), 32, 32, mode="crop", filter="bilinear")
    with pytest.raises(ValueError, match="filter must be one of"):
        resize_image(_frame(64, 64), 32, 32, mode="pad", filter="BILINEAR")
    assert MODES == ("pad", "stretch") and FILTERS == ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")


def test_every_kind_of_frame_is_accepted():
    """A PIL image, encoded bytes, an array, and base64 text."""
    frame = _frame(480, 640, seed=1)
    pil = Image.fromarray(frame)
    png = io.BytesIO()
    pil.save(png, format="PNG")
    want = resize_image(frame, 224, 224, mode="pad", filter="bilinear").tobytes()
    for kind in (pil, pil.convert("RGBA"), png.getvalue(), base64.b64encode(png.getvalue()).decode(),
                 "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()):
        out = resize_image(kind, 224, 224, mode="pad", filter="bilinear")
        assert out.mode == "RGB" and out.tobytes() == want


@pytest.mark.parametrize("module", ["sequence_ai.network.frames", "sequence_ai._core.encode",
                                    "sequence_ai.base.codec.image"])
@pytest.mark.parametrize("depth", [np.linspace(300, 4000, 48 * 64).reshape(48, 64).astype(kind)
                                   for kind in ("uint16", "int32", "float32")], ids=["uint16", "int32", "float32"])
def test_a_depth_map_is_refused_where_a_picture_is_encoded_or_resized(module, depth):
    """Pillow's convert("RGB") cuts each value at 255: the policy was sent a white picture."""
    tools = pytest.importorskip(module)                     # the contract's is on Python 3.10 or later
    for frame in (depth, Image.fromarray(depth)):
        with pytest.raises(ValueError, match="a depth map"):
            tools.encode(frame)
        with pytest.raises(ValueError, match="a depth map"):
            tools.resize_image(frame, 32, 32, mode="pad", filter="bilinear")
    # values a picture has, in a wider type: encoded as they were
    small = (depth / 4000 * 255).astype("uint16")
    assert tools.encode(small) == tools.encode(small.astype("uint8"))


def test_image_size_reads_a_jpeg_or_png_header():
    img = Image.fromarray(_frame(360, 640))
    exif = Image.Exif()
    exif[0x010E] = "x" * 20000                      # a metadata segment longer than the 8 KB prefix decoded first
    shots = []
    for save in ({}, {"progressive": True}, {"exif": exif.tobytes()}):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95, **save)
        shots.append(buf.getvalue())
    png = io.BytesIO()
    img.save(png, format="PNG")
    for raw in (*shots, png.getvalue()):
        assert image_size(base64.b64encode(raw).decode()) == (640, 360)
    assert image_size("data:image/jpeg;base64," + base64.b64encode(shots[0]).decode()) == (640, 360)


def test_image_size_refuses_what_is_not_an_image():
    """It also returns the size a header declares even when huge, which Pillow would refuse as a decompression bomb."""
    huge = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 60000, 60000) + b"\x08\x02\0\0\0"
    assert image_size(base64.b64encode(huge).decode()) == (60000, 60000)
    gif = io.BytesIO()
    Image.fromarray(_frame(8, 8)).save(gif, format="GIF")
    jpeg = io.BytesIO()
    Image.fromarray(_frame(8, 8)).save(jpeg, format="JPEG")
    for data in ("aGVsbG8gd29ybGQ=", base64.b64encode(jpeg.getvalue()[:4]).decode(),
                 base64.b64encode(gif.getvalue()).decode(), ""):
        with pytest.raises(ValueError):
            image_size(data)


def _smooth(h: int, w: int):
    """A frame of gradients, as a camera's are: JPEG at 95 keeps it within a few levels (noise it would not)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx * 255 // w, yy * 255 // h, (xx + yy) * 255 // (h + w)], -1).astype(np.uint8)


def test_decode_turns_encodes_jpeg_back_into_the_array_close_to_the_frame():
    frame = _smooth(224, 224)
    back = decode(encode(frame))
    assert back.shape == (224, 224, 3) and back.dtype == np.uint8
    error = np.abs(back.astype(int) - frame.astype(int))
    assert error.mean() < 2 and error.max() < 32
    assert not back.flags.writeable                          # as msgpack_io reads an array
    assert np.array_equal(decode("data:image/jpeg;base64," + encode(frame)), back)


def test_decode_reads_a_png_exactly_as_text_or_bytes_and_in_rgb():
    frame = _frame(48, 64, seed=4)
    png = io.BytesIO()
    Image.fromarray(frame).save(png, format="PNG")
    for picture in (png.getvalue(), bytearray(png.getvalue()), base64.b64encode(png.getvalue()).decode()):
        assert np.array_equal(decode(picture), frame)
    for mode in ("L", "RGBA"):
        other = io.BytesIO()
        Image.fromarray(frame).convert(mode).save(other, format="PNG")
        assert decode(other.getvalue()).shape == (48, 64, 3)


def test_decode_returns_an_array_and_anything_else_unchanged():
    frame = _frame(8, 8)
    for value in (frame, None, 3, [1, 2]):
        assert decode(value) is value


def test_decode_opens_no_format_but_jpeg_and_png():
    """Pillow opens many more, and a picture comes over the network."""
    for fmt in ("GIF", "BMP", "TIFF"):
        other = io.BytesIO()
        Image.fromarray(_frame(8, 8)).save(other, format=fmt)
        with pytest.raises(ValueError, match="not a JPEG or PNG image"):
            decode(other.getvalue())
    jpeg = base64.b64decode(encode(_smooth(64, 64)))
    for bad in ("aGVsbG8gd29ybGQ=", "", b"", jpeg[: len(jpeg) // 2], "%%% not base64 %%%", "data:image/jpeg;base64"):
        with pytest.raises(ValueError):
            decode(bad)


def test_decode_reads_an_mpo_as_its_first_picture_whatever_its_label_says(monkeypatch):
    """A JPEG whose MPF segment counts two pictures - an MPO, as stereo cameras and phones write - is read as the
    JPEG of its first picture, and Pillow's MPO reader is never entered: the segment
    is taken out before Pillow is given the picture, as every application segment but JFIF and Adobe is. What the
    bytes are decides, not a data: URI's label - a TIFF labelled image/jpeg is refused."""
    raw = pictures.mpo()
    first = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    entered = pictures.tripwires(monkeypatch)
    for picture in (raw, "data:image/jpeg;base64," + base64.b64encode(raw).decode()):
        assert np.array_equal(decode(picture), first)
    tiff = pictures.saved(pictures.gradient(), "TIFF")
    with pytest.raises(ValueError, match="not a JPEG or PNG image"):
        decode("data:image/jpeg;base64," + base64.b64encode(tiff).decode())
    assert entered == []
