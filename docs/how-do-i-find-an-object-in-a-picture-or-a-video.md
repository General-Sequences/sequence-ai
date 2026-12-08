# How do I find an object in a picture or a video?

Call `cv.run()` with a vision model, your picture and the object's name. The model's answer comes back as it is; here
it is the object's mask, from SAM 3.1.

```bash
pip install sequence-ai
export SEQUENCES_API_KEY=...            # your key
```

```python
from sequence_ai import cv

found_user = cv.run("meta/sam-3-1/image-rle",
                    arguments={"image_url": cv.encode_file("table_user.jpg"), "prompt": "red cup"})
print(found_user["rle"])
```

`rle` is the mask as text: pairs of a start pixel and a length, counted row by row. With `"include_boxes": True` in
`arguments` the answer has the object's `boxes` too, each `[cx, cy, w, h]` as a share of the picture's width and height.

The models run on General Sequences, and each call is billed. `cv` is part of `sequence-cloud`, which
`pip install sequence-ai` installs with it:
[What is open source, and what does General Sequences host?](what-is-open-source-and-what-is-hosted.md#sequence-cloud-the-services-client)

## In a video

`cv.subscribe()` queues the request and waits for its result, for a video or anything else that takes long:

```python
from sequence_ai import cv

found_user = cv.subscribe("meta/sam-3/video-rle",
                          arguments={"video_url": cv.upload_file("pick_user.mp4"), "prompt": "red cup"})
print(found_user["rle"])                # a mask for each frame
```

`on_queue_update=` is called with each status on the way: `cv.Queued`, `cv.InProgress`, `cv.Completed`. With
`client_timeout=60`, the platform is asked to cancel a request that is not done in 60 seconds, and
`cv.ClientTimeoutError` is raised.

[`examples/find_an_object.py`](../examples/find_an_object.py) is both calls in one file.

## Which models are there, and what does each take?

`sequence models --endpoint cv`, or `sequence_ai.models(endpoint="cv")`, lists them by the name a call takes, with
their prices: masks and boxes of what you name, text in a picture, depth, and objects and people in 3D.

`arguments` are the model's own. Each model's are at
`https://api.generalsequences.com/v1/cv/openapi.json?endpoint_id=meta/sam-3-1/image-rle`, with its name after
`endpoint_id=`.

A language model can say where an object is as well: `perceptron-mk1-5`, through `chat()`, marks it inline in its text,
as a `"point"`, a `"box"` or a `"polygon"`, in coordinates from 0 to 1000.

```python
import sequence_ai

question_user = [{"type": "text", "text": "Where is the red cup?"}, sequence_ai.image("table_user.jpg")]
reply_user = sequence_ai.chat("perceptron-mk1-5", [{"role": "user", "content": question_user}], annotation_format="box")
print(reply_user.content)
```

## How do I give it a picture or a video?

| You have | Pass |
| --- | --- |
| A small file | `cv.encode_file("table_user.jpg")`, which puts it in the request. A request is at most 16 MiB, a file of about 12 MB. |
| A larger one, or one for several calls | `cv.upload_file("pick_user.mp4")`, once, and its URL in each call. At most 100 MB, kept 7 days. |
| A Pillow image | `cv.encode_image(image_user)` or `cv.upload_image(image_user)` |
| A public URL | The URL |

`cv.upload_file("pick_user.mp4", lifecycle=cv.StorageSettings(expires_in="1h"))` keeps the file for an hour instead.

A file in an answer, such as a mask's PNG or a 3D model, is a URL as well, kept 7 days: download what you keep. Anyone
with a file's URL can read it, uploaded or in an answer.

## Queue it now, read it later

`cv.submit()` returns as soon as the request is queued, and its `request_id` finds it again from any program:

```python
from sequence_ai import cv

video_user = cv.upload_file("pick_user.mp4")
handle_user = cv.submit("meta/sam-3/video-rle", arguments={"video_url": video_user, "prompt": "red cup"})
request_id_user = handle_user.request_id

print(cv.status("meta/sam-3/video-rle", request_id_user))            # Queued, InProgress or Completed
found_user = cv.result("meta/sam-3/video-rle", request_id_user)      # waits for it
```

`cv.cancel()` takes the same two.

## With asyncio

Each call has a twin to await, its name ending in `_async`: `await cv.run_async(...)`, `await cv.subscribe_async(...)`,
`await cv.upload_file_async(...)`.

## When a call fails

A failed call is not charged. An answer that is an error raises `cv.ClientHTTPError`, with the `status_code` and the
platform's `message`. It is also the error every other call raises for that answer, so one `except` is enough:

```python
from sequence_ai import InvalidRequest, OutOfCredit, Unavailable, cv

try:
    found_user = cv.run("meta/sam-3-1/image-rle", arguments={"prompt": "red cup"})
except InvalidRequest as error_user:
    print(error_user)                       # which argument is wrong, and why
except OutOfCredit:
    ...                                     # the account's limit: stop
except Unavailable:
    ...                                     # no answer, or the model is busy: try again later
```

A busy platform is asked again for you, up to 10 times. A run whose answer is lost on the way is not sent again: it may
have run, and each run is charged.
