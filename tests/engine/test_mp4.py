# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""When each frame of a video is shown (engine/mp4.py): what a decoder gives, for each way a video is put in a file."""
import contextlib
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest

av = pytest.importorskip("av")

from sequence_ai.engine.mp4 import shown  # noqa: E402


def film(path, codec="libx264", rate=20, options=None, muxer=None, sound=False, first=0):
    with av.open(str(path), "w", options=muxer or {}) as out:
        if sound:
            voice = out.add_stream("aac", rate=16000)
            voice.codec_context.layout = "mono"
        stream = out.add_stream(codec, rate=rate, options=options or {})
        context = stream.codec_context
        context.width, context.height, context.pix_fmt, context.gop_size = 64, 48, "yuv420p", 12
        for i in range(50):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 20 + 4 * i, np.uint8), format="rgb24")
            frame.pts, frame.time_base = i + first, 1 / Fraction(rate)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        if sound:
            quiet = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
            quiet.sample_rate = 16000
            out.mux(voice.encode(quiet))
            out.mux(voice.encode())
    return path


@pytest.mark.parametrize("name, how", [
    ("one.mp4", {}), ("backwards.mp4", {"options": {"bf": "3"}}), ("ntsc.mp4", {"rate": Fraction(30000, 1001)}),
    ("front.mp4", {"muxer": {"movflags": "faststart"}, "options": {"bf": "2"}}), ("sound.mp4", {"sound": True}),
    ("late.mp4", {"first": 7}), ("parts.mp4", {"muxer": {"movflags": "frag_keyframe+empty_moov"}}),
    ("other.mp4", {"codec": "mpeg4"}), ("another.mkv", {"options": {"bf": "3"}})])
def test_each_frame_is_at_the_time_a_decoder_gives_it(tmp_path, name, how):
    path = film(tmp_path / name, **how)
    times, sizes = shown(path)
    with av.open(str(path)) as video:
        assert times == pytest.approx([float(f.pts * f.time_base) for f in video.decode(video=0)], abs=1e-9)
    with av.open(str(path)) as video:
        packets = sorted((p.pts, p.size) for p in video.demux(video=0) if p.pts is not None)
    assert sizes.tolist() == [size for _, size in packets] and len(times) == 50


def test_what_holds_no_whole_video_says_why(tmp_path):
    whole = film(tmp_path / "whole.mp4").read_bytes()
    front = film(tmp_path / "front.mp4", muxer={"movflags": "faststart"}).read_bytes()
    listed = whole.index(b"moov")
    short = "it is cut short, {:,} bytes of "
    for name, held, says in (("end.mp4", whole[:listed - 100], "it holds no list of its frames"),
                             ("list.mp4", whole[:-300], f"{short.format(len(whole) - 300)}{len(whole):,}"),
                             ("start.mp4", front[:-300], f"{short.format(len(front) - 300)}[0-9,]+"),
                             ("text.mp4", b"no video at all, but words" * 20, "Invalid data"),
                             ("none.mp4", b"", "no list")):
        (tmp_path / name).write_bytes(held)
        with pytest.raises(ValueError, match=says):
            shown(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        shown(tmp_path / "nowhere.mp4")


def test_a_table_said_to_end_past_its_file_is_not_read_to_find_that_out(tmp_path):
    with open(tmp_path / "said.mp4", "wb") as out:              # 200 MB of nothing, which this machine keeps as nothing
        out.write((16).to_bytes(4, "big") + b"ftypisom" + bytes(4) + (1).to_bytes(4, "big") + b"moov"
                  + (10 ** 9).to_bytes(8, "big"))
        out.truncate(2 * 10 ** 8)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="it is cut short, 200,000,000 bytes of 1,000,000,016"):
            shown(tmp_path / "said.mp4")
        assert tracemalloc.get_traced_memory()[1] < 10 ** 6
    finally:
        tracemalloc.stop()


def test_a_table_that_does_not_add_up_is_read_as_a_decoder_reads_it(tmp_path):
    """It may be anybody's, downloaded: what a table says of itself is not believed before memory is taken for it."""
    whole = bytearray(film(tmp_path / "whole.mp4").read_bytes())
    stts, stsz = whole.index(b"stts") + 4, whole.index(b"stsz") + 4

    def said(name, *numbers):
        held = bytearray(whole)
        for at, n in numbers:
            held[at:at + 4] = n.to_bytes(4, "big")
        (tmp_path / name).write_bytes(held)
        return tmp_path / name

    for path in (said("fewer.mp4", (stts + 8, 40)), said("chunks.mp4", (whole.index(b"stsc") + 16, 90))):
        with av.open(str(path)) as video:
            packets = sorted((float(p.pts * p.time_base), p.size) for p in video.demux(video=0) if p.pts is not None)
        times, sizes = shown(path)
        assert (times.tolist(), sizes.tolist()) == tuple(map(list, zip(*packets))), path.name
    tracemalloc.start()
    with contextlib.suppress(ValueError):
        shown(said("huge.mp4", (stts + 8, 2**24), (stsz + 4, 1), (stsz + 8, 2**24)))
    assert tracemalloc.get_traced_memory()[1] < 50e6
    tracemalloc.stop()
