# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An object found by its name, in a picture and in a video: the vision models General Sequences serves, SAM 3.1 and SAM 3
here, each answer as the model gives it.

    pip install sequence-ai
    export SEQUENCES_API_KEY=...            # your key
    python examples/find_an_object.py       # beside a table_user.jpg and a pick_user.mp4 of your own

Each call is billed: `sequence models --endpoint cv` lists the models with their prices. Names ending in _user are yours
to change.
"""
from sequence_ai import cv

# a picture: answered in one connection
picture_user = cv.run(
    "meta/sam-3-1/image-rle", arguments={"image_url": cv.encode_file("table_user.jpg"), "prompt": "red cup"}
)
print(picture_user["rle"])          # where the cup is: its mask

# a video: uploaded, queued, and waited for
video_user = cv.subscribe(
    "meta/sam-3/video-rle", arguments={"video_url": cv.upload_file("pick_user.mp4"), "prompt": "red cup"}
)
print(video_user["rle"])            # its mask in each frame
