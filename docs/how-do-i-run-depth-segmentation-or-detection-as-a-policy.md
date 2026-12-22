# How do I run a depth, segmentation or detection model as a policy?

Declare the policy a perception policy, and return what its model saw with `sequence_ai.perception`. The robot keeps
calling `observe()` and `act()`, and `act()` returns a `PerceptionResult`: the depth map, masks or boxes as numpy
arrays, the frame they came from, and how old that frame is.

```python
import numpy as np
import seq
from sequence_ai import perception


@seq.policy(perception=True, hz=10)
class DepthUser:
    def __init__(self):
        self.model_user = load_depth_model_user()           # your model: a picture in, metres out

    @seq.infer
    def act(self, observation):
        depth_m_user = self.model_user(observation["image"])  # HxW float32, metres
        return perception.answer(observation, depth=perception.depth(depth_m_user))
```

```python
import sequence_ai

with sequence_ai.connect("my_depth_user") as policy_user:
    for frame_user in camera_user.frames():
        policy_user.observe({"image": frame_user})
        result_user = policy_user.act(max_age_s=0.2)
        if result_user is None:                    # an answer to a frame older than one already returned
            continue
        depth_user = result_user["depth"]          # HxW float32 metres: NaN no reading, inf beyond the range
        print(result_user.frame, result_user.age_s, result_user.late)
```

`perception.answer(observation, ...)` takes the observation the act function was handed. The platform writes the
frame's number into it, and the answer carries that number back, so `result.frame` is the frame the model really read.
It is the number `observe()` returned for that frame. An act function that takes its inputs by name, such as
`def act(self, image, prompt)`, is handed no frame number: return `perception.answer(depth=...)`, and the platform
writes in the number of the frame it handed that act, with the `captured_at` the robot sent it with. A frame you name
yourself, with `answer(frame=n)`, is kept.

## What a result holds

| | |
|---|---|
| `result["depth"]` and every other item | by the name the policy gave it, read when first used |
| `result.frame` | the number `observe()` gave the frame the answer is of |
| `result.observed_at` | when that frame was handed to `observe()`, by `time.monotonic()` on the robot |
| `result.age_s` | how old that frame is now, in seconds; it grows, so read it when you use the result |
| `result.late` | whether the frame was older than `act(max_age_s=...)` when `act()` returned; `None` without `max_age_s` |
| `result.captured_at` | your own stamp of the frame, passed as `observe(x, captured_at=t)`, back as you gave it |
| `result.region(name)` | the part of your picture a smaller or cropped map covers; `None` for a map at the picture's size |
| `result.raw` | the answer as it came |

Ages are measured on the robot's clock alone. Nothing depends on the server's clock.

## When an answer comes late

A late result is still returned, with `late` set: it is the newest picture the robot has, and a planner that knows the
frame's pose can still use it. How old is too old is yours to say, with `act(max_age_s=0.2)`; to skip a late result,
check `result.late`.

`act()` also returns `None` for a result of a frame older than one it already returned, such as a retry's answer that
arrived late, so the robot never steps back to an older picture.

## What each item is

| Item | The policy writes | The robot reads |
|---|---|---|
| `perception.depth(d)` | HxW metres; NaN, 0 and below are no reading, inf is past the range | float32 metres: NaN no reading, `inf` beyond 65.534 m (with the default `scale=0.001`) |
| `perception.depth(d, scale=0.0001)` | a wrist camera's map, a tenth of a millimetre a step | float32 metres, up to 6.5534 m |
| `perception.depth(d, unit="inverse")` | relative inverse depth, larger is nearer (what Depth Anything V2's relative models give) | float32 in the model's own scale, NaN none; never infinite |
| `perception.labels(ids, names=[...])` | an HxW map of class indices, 0 to 65535 | `{"ids": HxW uint8 or uint16, "names": [...]}` |
| `perception.masks(m, label=, confidence=, instance_id=, box_index=)` | (n, H, W), any number of each class | a `Masks`: `len()`, `.label`, `.confidence`, `.instance_id`, `.box_index`, `.mask(i)` one HxW bool mask, `.dense()` all of them |
| `perception.boxes(xyxy, confidence=, label=, size=(w, h))` | (n, 4) pixels of the picture: x0, y0, x1, y1 from its top-left corner | `{"xyxy": (n, 4) float32, "confidence", "label", "size"}` |
| any other value, such as a VLM's words | as it is | as it is |

Depth and class maps are lossless, apart from depth's step. Masks are sent as run lengths and are read back exactly.

A `label` comes back as the policy gave it, with boxes or with none. Names come back as a list of strings, `[]` when
there are none. Class indices, as whole numbers or a numpy or torch integer array, come back as an int32 array, of
length 0 when there are none. An empty list has no kind and comes back as `[]`: to get an int32 array of length 0, give
class indices as an integer array. A `label` of floats is refused with an error that says so: give class indices as
whole numbers (`cls.long()` or `.astype(int)`) and names as strings.

Every array may be a torch tensor as the model gave it: on its GPU, of any dtype (bfloat16 too), still holding its
grad. It is copied to the host once, and sends the same bytes as the same values given as numpy.

## Smaller answers

A depth map is the largest part of an answer. On a cellular link, send it smaller or send only the part you need:

```python
from sequence_ai import perception

item_user = perception.depth(depth_m_user, size=(320, 240))              # a quarter of the pixels
part_user = perception.depth(depth_m_user, region=(160, 240, 480, 480))  # x0, y0, x1, y1 of the picture
```

Each pixel of a smaller map is the nearest pixel of the full one, so it never blends near and far points.
`result.region("depth")` says which pixels of the picture the map covers.

| 640x480 depth map | Bytes | Encode | Decode |
|---|---|---|---|
| A model's metric depth | 51.1 KB | 2.2 ms | 2.3 ms |
| The same at `size=(320, 240)` | 18.6 KB | 0.6 ms | 0.5 ms |
| Relative inverse depth | 91.2 KB | 2.1 ms | 2.5 ms |
| The same at `size=(320, 240)` | 40.7 KB | 0.7 ms | 0.4 ms |
| A depth sensor's noisy map | 195.0 KB | 1.6 ms | 1.8 ms |
| A model's metric depth as a 16-bit PNG (`codec="png"`) | 43.1 KB | 8.0 ms | 2.7 ms |

Encode is `perception.answer()` from a float32 map to the packed bytes; decode is reading those bytes back to float32
metres. The times are the median CPU time of 30 runs on one core of an Apple M4, on synthetic scenes; a cloud GPU host's
CPU is slower. At 1280x720 a model's metric depth is 114.9 KB, and 43.1 KB at half size. At 640x480 a mask takes 1 to
2 KB and about 0.2 ms to encode or decode, and 20 boxes take 684 bytes. `tools/perception_bench.py` measures all of them
on any machine.

`codec="png"` writes a 16-bit PNG that any image library opens, for a robot that reads answers without this SDK. The
default codec takes about as many bytes - 51.1 KB to the PNG's 43.1 KB for a model's metric depth above - and is
several times faster to write; its bytes are specified in [How is a perception answer laid out,
byte for byte?](perception-answer-format.md).

## On a slow line

Nothing about a perception policy's pictures or answers changes by itself: every observation goes up as you hand it
over. When most of each act's round trip is spent on the line, `act()` says so once, as a warning and on the
`sequence_ai` log, with what it measured. In a trial on a simulated cellular line (2 Mbps up, 80 ms more round trip, 1%
of packets lost), a robot whose 640x480 pictures went up as about 38 KB each, compressed, read:

```text
perception: this robot's acts spent 62% of their round trip on the line - 166 ms of 345 ms beyond a ping's 80 ms, the
median of its last 10 acts (38 KB up an observation, 67 KB down an answer) - so it gets about 2.9 answers a second
where its policy runs at 15. Fewer bytes go faster: ...
```

It says this when, over the last 10 acts:
- the line takes half or more of the round trip;
- the line takes 50 ms or more;
- the robot gets fewer answers a second than the policy's `hz`.

The line's time is the round trip less what the server spent on the act - the policy's own time, its wait for a batch
or for a free GPU - and less a ping's round trip. A busy GPU, or a far line that is still fast, is never blamed on the
bytes.

To go faster, send fewer bytes each way:

- **A smaller picture**, made on the robot before `observe()`. The policy then answers in the smaller picture's pixels,
  so scale what it answers back to yours. Where it can, the warning names a size and the answers a second it would give,
  as an estimate.
- **Only the part of the picture the policy needs.** Crop it on the robot, and add the crop's corner to what comes
  back.
- **A smaller answer**, with the policy's `perception.depth(..., size=...)` or `region=` (Smaller answers, above).

```python
import numpy as np
import sequence_ai

small_user = np.asarray(sequence_ai.resize_image(frame_user, 320, 240, mode="stretch", filter="bilinear"))
policy_user.observe({"image": small_user})
result_user = policy_user.act()
xyxy_user = result_user["cars"]["xyxy"] * [640 / 320, 480 / 240, 640 / 320, 480 / 240]   # back to 640x480
```

## A batch of robots

With `@seq.concurrent`, one call of the policy holds several robots' frames. Return `perception.answers(...)`: one
answer for each robot, each with its own frame. Check the frames first with `perception.check_frames`, so a frame of the
wrong size fails its own robot and not the batch:

```python
import numpy as np
import seq
from sequence_ai import perception


@seq.policy(perception=True, hz=10, max_wait_for_batch=0.004)
class BatchedDepthUser:
    def __init__(self):
        self.model_user = load_depth_model_user()

    @seq.infer
    @seq.concurrent(sizes=[1, 2, 4, 8], collate=False)
    def act(self, observation):
        frames_user = perception.check_frames([o["image"] for o in observation], channels=3, max_pixels=1280 * 720)
        good_user = [f for f in frames_user if not isinstance(f, Exception)]
        depths_user = iter(self.model_user.batch(good_user) if good_user else [])
        maps_user = [f if isinstance(f, Exception) else next(depths_user) for f in frames_user]
        return perception.answers(observation, depth=perception.depth(maps_user))
```

A robot whose frame failed gets a `PolicyError` with the policy's words; the other robots get their results from the
same call. `max_wait_for_batch` is how long the first act of a batch waits for others, counted from when it arrives; keep
it to a few milliseconds.

For a small VLM in a batch, cap `max_new_tokens`: a short answer otherwise waits for the longest one in its batch.

## What it declares, and what it does not

A perception policy declares `hz`, the frames a second its robots send, and, to batch robots, `max_wait_for_batch`. It
declares no `action_chunk_valid_len` or `action_chunk_replan_at`: it answers a frame, not an action chunk.

A robot has one `act()` in flight at a time, so it gets at most one result per round trip.

## Robots on an older sequence-ai

A robot needs a sequence-ai that reads perception answers. An older one is refused when it connects, with the version to
install. `perception.decode(answer)` reads an answer that reached you another way, such as from another process.

Policies that do not declare `perception=True` are unchanged: `act()` returns what they return.
