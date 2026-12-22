# How is a perception answer laid out, byte for byte?

A perception policy's answer is one msgpack map, version 1. A robot that uses sequence-ai never reads it by hand:
`act()` returns a `PerceptionResult`. This page is for a robot that reads answers in another language or in ROS: with it,
a reader decodes every value bit for bit as sequence-ai does.

## The envelope

```text
{"__seq__": "perception", "v": 1, "frame": <int or nil>, "captured_at": <as the robot gave it, optional>,
 "items": {<name>: <item, or any other value>}}
```

- `frame` is always present: the number `observe()` gave the frame the answer is of, or nil where the policy's worker
  did not say it. Where the policy names no frame, its worker writes in the frame it handed the act, and with it the
  robot's own `captured_at` of that frame.
- An answer for one robot of a batch whose frame was not answered has no `items` and holds
  `"error": {"code": <a word>, "message": <words>}` instead. Its `frame`, as any answer's, is the frame its worker
  handed the act, or nil where none was said.
- An item is a map whose `"__seq__"` is `"depth"`, with `"v": 2`, or `"labels"`, `"masks"` or `"boxes"`, with
  `"v": 1`. Any other value, such as a VLM's words, is the policy's own. A reader passes on a map whose `"__seq__"` it
  does not know, as it came.
- `"actions"` is reserved for a later version and is never an item's name.
- An envelope whose `"v"` is not 1 is a later version: a reader refuses it, and never reads it as version 1.

Arrays inside items (a box's corners, confidences, class indices) are msgpack maps of their own, the msgpack-numpy
layout: `{"nd": true, "type": <numpy dtype string, such as "<f4">, "kind": "", "shape": [...], "data": <raw bytes>}`.
Its keys are msgpack bin, not str (`\xc4\x02nd`), and so is the empty `"kind"`; `"type"` is a str and `"data"` a bin.

## Coordinates

Every coordinate in an answer - a box's corners, a mask's pixels, a depth map's `region` - is in pixels of the picture
the robot handed to `observe()`. The SDK never resizes a perception policy's pictures, and never compresses them
harder on a slow line by itself. A robot that makes its picture smaller before `observe()` gets answers in the smaller
picture's pixels, and scales them back itself.

## Depth

```text
{"__seq__": "depth", "v": 2, "codec": "zstd-delta" | "png", "unit": "m" | "inverse",
 "scale": <float, unit m>, "lo": <float, unit inverse>, "hi": <float, unit inverse>,
 "shape": [h, w], "region": [x0, y0, x1, y1] (optional), "data": <bytes>}
```

A `"depth"` map with `"v": 1` is something else: a robot's own depth stream, sent with `sequence_ai.Depth`, which
holds `"dtype"` and `"shape"` and the robot's own unit. Tell the two apart by `"v"` alone, never by which fields a map
holds.

`data` holds h x w unsigned 16-bit values `q`, row by row.

| unit | q = 0 | q = 65535 | any other q |
|---|---|---|---|
| `m` | no reading (NaN) | beyond the range, or infinitely far (+inf) | q x `scale` metres |
| `inverse` | no value (NaN) | `hi`, the nearest point | `lo` + (q - 1) x (`hi` - `lo`) / 65534 |

`region`, where present, is the part of the robot's picture the map covers, from its top-left corner: the map's pixel
in row i and column j sits around x0 + (j + 0.5) x (x1 - x0) / w and y0 + (i + 0.5) x (y1 - y0) / h. Without it, the map
is the picture at the picture's own size.

## zstd-delta

`zstd-delta` writes an h x w map of unsigned integers of b bytes each. Depth has b = 2; a class map has b = 1 when its
`dtype` is `"|u1"` and b = 2 when it is `"<u2"`. Each map is written on its own, with nothing carried from one frame to
the next.

1. **Delta, each row on its own.** For each row r: d[r][0] = v[r][0], and d[r][c] = (v[r][c] - v[r][c - 1]) mod 2^(8b).
2. **Zigzag.** Read each d as a signed b-byte integer s in two's complement, and write z = (s << 1) XOR (s >> (8b - 1)),
   with an arithmetic shift on the right; z is unsigned.
3. **Byte planes.** Write every z little-endian in row-major order, then regroup the bytes: first byte 0 of every value
   (h x w bytes), then byte 1 of every value, and so on for b planes.
4. **zstd.** Compress the b planes, one after another, as a single zstd frame whose header holds its decompressed size,
   h x w x b. sequence-ai writes level 1; any level reads the same.

To read, run the steps backwards: decompress, refusing a frame whose header says another size than h x w x b; put the
bytes of each value back together; undo the zigzag with s = (z >> 1) XOR -(z AND 1); and add up each row from its left,
modulo 2^(8b).

```python
import numpy as np
import zstandard


def read_zstd_delta(data, h, w, b):
    """An h x w map of b-byte unsigned integers, as zstd-delta wrote it."""
    if zstandard.frame_content_size(data) != h * w * b:
        raise ValueError("the zstd frame's size is not the map's")
    raw = zstandard.ZstdDecompressor().decompress(data, max_output_size=h * w * b)
    planes = np.frombuffer(raw, np.uint8).reshape(b, h * w)
    z = planes.T.copy().view(f"<u{b}").reshape(h, w)
    s = ((z >> 1).view(f"<i{b}") ^ -(z.view(f"<i{b}") & 1)).view(f"<u{b}")
    return np.cumsum(s, axis=1, dtype=f"<u{b}")
```

## Depth as PNG

With `"codec": "png"`, `data` is a PNG of bit depth 16 and colour type 0 (greyscale), w x h pixels, holding the same q
values; PNG stores each sample big-endian. A reader checks the bit depth and size in its IHDR before it decodes a pixel.

## Class maps

```text
{"__seq__": "labels", "v": 1, "codec": "zstd-delta", "dtype": "|u1" | "<u2", "shape": [h, w],
 "region": [x0, y0, x1, y1] (optional), "names": [<class 0's name>, ...] (optional), "data": <bytes>}
```

Each value is a pixel's class index.

## Masks

```text
{"__seq__": "masks", "v": 1, "codec": "rle", "shape": [h, w], "counts": [<bytes, one entry per mask>, ...],
 "label": [...], "confidence": <float32 array>, "instance_id": <int32 array>, "box_index": <int32 array>}
```

`label`, `confidence`, `instance_id` and `box_index` are optional, with one value per mask. `label` is a list of names or an
int32 array of class indices, of the kind the policy gave: with no masks, an empty list or an int32 array of length 0.
`box_index` is the mask's box in a `boxes` item of the same answer.

Each entry of `counts` is one mask as run lengths, row by row: a run of 0s, then a run of 1s, and so on by turns. The
first run is of 0s and may be 0 long. Each run is a LEB128 varint: 7 bits a byte, the least significant group first, the
top bit set on every byte of a run but its last, at most 5 bytes. The runs add up to h x w; a reader checks the sum
before it allocates the mask.

```python
import numpy as np


def read_runs(data, h, w):
    """One mask, h x w bools, from its runs."""
    counts, value, shift = [], 0, 0
    for byte in data:
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            counts.append(value)
            value, shift = 0, 0
    if shift or sum(counts) != h * w:
        raise ValueError("the runs do not make an h x w mask")
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts).reshape(h, w)
```

## Boxes

```text
{"__seq__": "boxes", "v": 1, "xyxy": <float32 array (n, 4)>, "size": [w, h] (optional),
 "confidence": <float32 array (n,)> (optional), "label": [...] (optional)}
```

Each row of `xyxy` is x0, y0, x1, y1 in pixels of the robot's picture, from its top-left corner, x to the right and y
down. `size` is that picture's width and height. `label` is a list of names or an int32 array of class indices, of the
kind the policy gave: with no boxes, an empty list or an int32 array of length 0.
