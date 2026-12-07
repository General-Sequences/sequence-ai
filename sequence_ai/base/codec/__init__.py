"""
Image codec — the frame <-> wire transform, shared so the SDK (encode) and the worker (decode) cannot drift
on the wire format.

Needs Pillow + numpy, which `pip install sequence-ai` brings. The gateway, which neither encodes nor decodes, takes
the contract alone and never imports this.

    from sequence_ai.base.codec import encode, decode
"""
from sequence_ai.base.codec.image import (
    DEFAULT_JPEG_QUALITY,
    FILTERS,
    MODES,
    decode,
    decode_depth,
    encode,
    encode_depth,
    image_size,
    resize_image,
)

__all__ = ["encode", "decode", "encode_depth", "decode_depth", "resize_image", "image_size", "DEFAULT_JPEG_QUALITY",
           "MODES", "FILTERS"]
