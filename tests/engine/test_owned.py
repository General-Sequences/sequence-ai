# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a policy's code is handed is a copy of its own (sequence_ai/engine/owned.py): whatever it writes into an
observation - by numpy, by torch, which writes through an array numpy says is read-only, or into its dicts and lists -
its next call, another robot's act and the record read what the robot sent. Each kind of value own() copies; every way
the record is read, each value of it a copy made as it is read and nothing else copied; and, through the adapter a
deployment's worker and serve() share (sequence_ai/engine/adapter.py) and serve()'s own call of a function, each call
that hands a policy an observation.

    python -m pytest -q tests/engine/test_owned.py
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import copy
import ctypes
import dataclasses
import gc
import importlib
import io
import itertools
import json
import pickle
import sys
import threading
import types
import warnings
import weakref

import numpy as np
import pytest

from sequence_ai.engine import batcher, owned, record, robot_view
from sequence_ai.engine.owned import Lazy, LazyList, Seen, Steps, own, read

BIG = (owned.SMALL // 8 + 1,)                       # a float64 array of this shape is past what read() copies whole


def seen(value):
    """What `value` holds, an array as its dtype, shape and bytes: to tell whether two hold the same."""
    if isinstance(value, dict):
        return {key: seen(value[key]) for key in value}
    if isinstance(value, (list, tuple)):
        return [seen(item) for item in value]
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tobytes() if not value.dtype.hasobject else repr(value.tolist()))
    # in digits: bytes(b) of bytes is b itself, and a number of numpy's is its own memory: each would change with it
    if isinstance(value, np.generic):
        return (type(value).__name__, value.tobytes().hex())
    return bytes(value).hex() if isinstance(value, (bytes, bytearray, memoryview)) else value


def spoil(value):
    """Change `value` in place, everything in it that can be - an array numpy says is read-only, bytes and a number of
    numpy's too, their memory written as torch.from_numpy's and torch.frombuffer's tensors write it."""
    if isinstance(value, dict):
        for key in list(value):
            spoil(value[key])
        value["spoiled_user"] = 1
    elif isinstance(value, (list, tuple)):
        for item in value:
            spoil(item)
        if isinstance(value, list):
            value.append("spoiled")
    elif isinstance(value, np.ndarray) and value.size and not value.dtype.hasobject:
        assert value.flags.c_contiguous
        ctypes.memset(value.ctypes.data, 0xAB, value.nbytes)
    elif isinstance(value, (bytes, bytearray, memoryview, np.generic)) and len(bytes(value)):
        array = np.frombuffer(value, np.uint8)
        ctypes.memset(array.ctypes.data, 0xAB, array.nbytes)


def frame(n: int = 1, shape: tuple = (2, 3)) -> dict:
    """An observation as it comes off the wire: its arrays read the body's bytes, read-only."""
    def array(value, dtype=np.float32):
        return np.frombuffer(np.full(shape, value, dtype).tobytes(), dtype).reshape(shape)

    return {"state": array(n), "pose": {"xyz": array(n + 1, np.float64), "names": ["a", {"joint": array(n + 2)}]},
            "cameras": [array(n + 3, np.uint8), array(n + 4, np.uint8)], "words": "pick", "n": n, "none": None,
            "joints": bytes(range(n, n + 8)), "number": np.float32(n + 0.5)}


# ── own ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_everything_in_an_observation_is_a_copy_down_to_the_last_of_it_and_may_be_written_into():
    kept = frame()
    was = seen(kept)
    mine = own(kept)
    assert seen(mine) == was
    for array in (mine["state"], mine["pose"]["xyz"], mine["pose"]["names"][1]["joint"], *mine["cameras"]):
        assert array.flags.writeable and array.flags.owndata
    spoil(mine)
    assert seen(kept) == was and mine["spoiled_user"] == 1
    assert mine["joints"] == b"\xab" * 8 and own(kept)["words"] is kept["words"]        # text: nothing can write it


def test_one_array_under_two_keys_is_two():
    one = np.arange(6.0)
    mine = own({"a": one, "b": one, "part": one[2:4]})
    mine["a"][:] = 0
    assert mine["b"].tolist() == one.tolist() == list(range(6)) and mine["part"].tolist() == [2.0, 3.0]


@pytest.mark.parametrize("value", [
    np.array(5), np.array(2.5, np.float16), np.zeros((0, 3)), np.arange(12, dtype=">f4").reshape(3, 4),
    np.asfortranarray(np.arange(12).reshape(3, 4)), np.arange(12).reshape(3, 4)[::-1, ::2],
    np.array([(1, 2.5), (3, 4.5)], [("n", "i4"), ("x", "f8")]), np.array(["2026-11-29"], "datetime64[D]"),
    np.array([b"ab", b"c"]), np.array([True, False]), np.arange(4, dtype=np.complex64),
    np.ma.masked_array([1.0, 2.0, 3.0], mask=[0, 1, 0]),
], ids=lambda v: f"{type(v).__name__}-{v.dtype}-{v.shape}")
def test_an_array_of_any_kind_is_copied_as_it_is(value):
    mine = own(value)
    assert type(mine) is type(value) and (mine.dtype, mine.shape) == (value.dtype, value.shape)
    assert mine.tobytes() == value.tobytes() and not np.shares_memory(mine, value) and mine.flags.writeable
    assert not value.flags.forc or mine.flags.f_contiguous == value.flags.f_contiguous      # laid out as it was
    if isinstance(value, np.ma.MaskedArray):
        mine[0] = np.ma.masked
        assert value.mask.tolist() == [False, True, False]


def test_what_an_object_array_holds_and_a_structured_arrays_row_are_copied_too():
    held = np.empty(2, object)
    held[:] = [np.arange(3), {"a": [1]}]
    mine = own(held)
    mine[0][:] = 9
    mine[1]["a"].append(2)
    assert held[0].tolist() == [0, 1, 2] and held[1] == {"a": [1]}
    rows = np.array([(1, 2.5)], [("n", "i4"), ("x", "f8")])
    row = own({"row": rows[0]})["row"]
    row["n"] = 7
    assert rows["n"].tolist() == [1] and row["n"] == 7
    assert own(np.float32(1.5)) == np.float32(1.5) and type(own(np.float32(1.5))) is np.float32


@pytest.mark.parametrize("view", [memoryview(b"abcdef"), memoryview(bytearray(b"abcdef")), memoryview(b"abcdef")[::2],
                                  memoryview(np.arange(6, dtype=np.int16).reshape(2, 3)), memoryview(b"")],
                         ids=["read-only", "writable", "a step", "shaped", "empty"])
def test_a_memoryview_is_one_over_a_copy_that_may_be_written_into(view):
    was = view.tobytes()
    mine = own(view)
    assert isinstance(mine, memoryview) and mine.tobytes() == was and not mine.readonly
    assert (mine.format, mine.shape) == (view.format, view.shape)
    if mine.nbytes:
        mine.cast("B")[0] = 255
    assert view.tobytes() == was


def test_buffers_sets_tuples_and_what_is_not_data_at_all():
    kept = {"b": bytearray(b"ab"), "t": (np.zeros(2), [1]), "s": {1, 2}, "d": types.SimpleNamespace(x=[1])}
    was = copy.deepcopy(kept["b"]), kept["t"][0].tolist()
    mine = own(kept)
    mine["b"][0], mine["t"][0][0], mine["d"].x[0] = 9, 9, 9
    mine["t"][1].append(2)
    mine["s"].add(3)
    assert (kept["b"], kept["t"][0].tolist()) == was and kept["t"][1] == [1] and kept["s"] == {1, 2}
    assert kept["d"].x == [1] and type(mine["t"]) is tuple
    pair = Pair(np.zeros(1), 2)
    assert type(own(pair)) is Pair and own(pair).raw is not pair.raw and own(pair) == pair
    opened = io.BufferedReader(io.BytesIO(b"x"))
    assert own({"f": opened})["f"] is opened                # nothing copies one, and no robot sends one


@dataclasses.dataclass
class Plain:
    raw: bytes
    n: int = 1


@dataclasses.dataclass(frozen=True)
class Frozen:
    raw: bytes


if sys.version_info >= (3, 10):
    Slotted = dataclasses.make_dataclass("Slotted", [("raw", bytes)], slots=True)
else:
    Slotted = Plain
Pair = collections.namedtuple("Pair", "raw n")


class Words(dict):
    pass


class Numbers(list):
    pass


def _raw() -> bytes:
    return bytes(range(1, 9))


# What may hold bytes, and how to read them back out of a copy of it.
HOLDS = {
    "bytes": (lambda raw: raw, lambda got: got), "dict": (lambda raw: {"a": raw}, lambda got: got["a"]),
    "list": (lambda raw: [raw], lambda got: got[0]), "tuple": (lambda raw: (raw,), lambda got: got[0]),
    "nested": (lambda raw: {"a": [({"b": raw},)]}, lambda got: got["a"][0][0]["b"]),
    "namedtuple": (lambda raw: Pair(raw, 1), lambda got: got.raw), "set": (lambda raw: {raw}, lambda got: [*got][0]),
    "frozenset": (lambda raw: frozenset([raw]), lambda got: [*got][0]),
    "OrderedDict": (lambda raw: collections.OrderedDict(b=1, a=raw), lambda got: got["a"]),
    "defaultdict": (lambda raw: collections.defaultdict(list, a=raw), lambda got: got["a"]),
    "a dict of one's own": (lambda raw: Words(a=raw), lambda got: got["a"]),
    "a list of one's own": (lambda raw: Numbers([raw]), lambda got: got[0]),
    "a dataclass": (Plain, lambda got: got.raw), "a frozen one": (Frozen, lambda got: got.raw),
    "one with slots": (Slotted, lambda got: got.raw),
    "a dataclass in a dict": (lambda raw: {"a": [Plain(raw)]}, lambda got: got["a"][0].raw),
    "an object array": (lambda raw: np.array([raw, 1, None], object), lambda got: got[0]),
}


@pytest.mark.parametrize("holds", HOLDS)
def test_bytes_are_copied_wherever_they_are_as_torch_writes_into_them(holds):
    torch = pytest.importorskip("torch")
    make, out = HOLDS[holds]
    raw = _raw()
    kept = make(raw)
    for _ in range(2):
        mine = own(kept)
        assert type(mine) is type(kept) and out(mine).hex() == "0102030405060708" and out(mine) is not raw
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                         # torch says once that the buffer is read-only
            torch.frombuffer(out(mine), dtype=torch.uint8).zero_()
        assert out(mine).hex() == "00" * 8 and raw.hex() == "0102030405060708"
    if isinstance(kept, collections.defaultdict):
        assert mine["more"] == [] and "more" not in kept
    if isinstance(kept, collections.OrderedDict):
        assert list(mine) == ["b", "a"]


def test_bytes_in_a_pydantic_model_are_copied_in_its_fields_and_what_else_it_holds():
    pydantic = pytest.importorskip("pydantic")

    class Sent(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="allow")
        raw: bytes
        more: list[bytes] = []
        _private: bytes = pydantic.PrivateAttr(default=b"")

    kept = Sent(raw=_raw(), more=[_raw()], extra_user=_raw())
    kept._private = _raw()
    mine = own(kept)
    assert mine == kept and type(mine) is Sent and mine.model_fields_set == kept.model_fields_set
    for one in (mine.raw, mine.more[0], mine.extra_user, mine._private):
        spoil(one)
        assert one.hex() == "ab" * 8
    for one in (kept.raw, kept.more[0], kept.extra_user, kept._private):
        assert one.hex() == "0102030405060708"


def test_one_byte_and_none_are_as_they_are_to_read_and_one_is_its_own():
    one = bytes([77])
    mine = own(one)
    spoil(mine)
    assert (one, own(b"")) == (b"M", b"") and mine == b"\xab"


@pytest.mark.parametrize("number", [np.float32(5), np.int64(5), np.float16(5), np.complex64(5), np.bytes_(b"abc"),
                                    np.datetime64("2026-11-29")], ids=lambda n: type(n).__name__)
def test_a_number_of_numpys_is_copied_as_torch_writes_into_it(number):
    was = repr(number)
    mine = own({"a": [number]})["a"][0]
    assert type(mine) is type(number) and repr(mine) == was
    spoil(mine)
    assert repr(number) == was != repr(mine)


def test_a_torch_tensor_made_over_a_number_of_numpys_writes_into_the_copy_alone():
    torch = pytest.importorskip("torch")
    kept = np.float32(5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.frombuffer(own(kept), dtype=torch.float32).zero_()
        torch.frombuffer(own({"a": kept})["a"], dtype=torch.float32).zero_()
    assert kept == 5.0


def test_a_picture_of_pillows_and_one_still_in_its_file(tmp_path):
    image = pytest.importorskip("PIL.Image")
    kept = image.new("RGB", (4, 3), (1, 2, 3))
    for name in ("a.png", "a.bmp"):
        kept.save(tmp_path / name)
    for one in (kept, image.open(tmp_path / "a.png"), image.open(tmp_path / "a.bmp")):
        mine = own({"image": one})["image"]
        mine.putpixel((0, 0), (9, 9, 9))
        assert one.getpixel((0, 0)) == (1, 2, 3) and mine.getpixel((0, 0)) == (9, 9, 9)


def test_a_torch_tensor_is_copied_where_it_is_and_an_arrays_copy_is_safe_from_torch():
    torch = pytest.importorskip("torch")
    kept = {"t": torch.arange(4.0), "half": torch.ones(2, dtype=torch.bfloat16), "a": frame()["state"]}
    mine = own(kept)
    mine["t"].zero_()
    mine["half"].zero_()
    torch.from_numpy(mine["a"]).zero_()
    assert kept["t"].tolist() == [0.0, 1.0, 2.0, 3.0] and kept["half"].tolist() == [1.0, 1.0]
    assert kept["a"].tolist() == [[1.0] * 3] * 2 and mine["half"].dtype == torch.bfloat16


def test_the_robot_arm_presets_observation_is_copied_down_to_its_lists():
    kept = _arm()
    was = kept.model_dump()
    mine = own(kept)
    assert type(mine) is type(kept) and mine.model_dump() == was
    _spoil_arm(mine)
    assert kept.model_dump() == was != mine.model_dump()


def _arm():
    """The robot-arm preset's observation, as a server reads one for an act."""
    return pytest.importorskip("sequence_ai.base").Observation.model_validate({
        "images": [{"view": "front", "data": "aGk="}], "instruction": "pick",
        "proprioception": {"joint_positions": [0.5, 1.5]}, "state": {"eef_user": [1.0, 2.0]}})


def _spoil_arm(obs):
    obs.images[0].data = "eW8="
    obs.images.clear()
    obs.proprioception.joint_positions[0] = 9.0
    obs.state["eef_user"].append(9.0)
    obs.state["spoiled_user"] = [1.0]


# ── read: the record, a value at a time ──────────────────────────────────────────────────────────────────────────────

def test_a_small_value_is_read_whole_as_a_plain_dict_and_a_large_one_a_value_at_a_time():
    small, large = frame(), frame(shape=BIG)
    assert type(read(small)) is dict and seen(read(small)) == seen(small)
    lazy = read(large)
    assert type(lazy) is Lazy and isinstance(lazy, dict)
    assert lazy["state"] is lazy["state"] and not np.shares_memory(lazy["state"], large["state"])
    assert type(lazy["pose"]) is Lazy and type(lazy["cameras"]) is list             # two pictures of 8 KB
    assert type(read({"words": ["a"] * 50_000})) is dict                  # nothing in it to copy but its list
    assert type(read([np.zeros(BIG)])) is LazyList and type(read((np.zeros(BIG),))) is tuple


def test_reading_one_value_of_many_steps_copies_no_other(monkeypatch):
    copied = []

    class Array(np.ndarray):
        def copy(self, *args, **kwargs):
            copied.append(self.nbytes)
            return np.ndarray.copy(self, *args, **kwargs)

    picture = np.zeros((720, 1280, 3), np.uint8).view(Array)
    steps = Steps()
    for n in range(900):
        steps.put(n, {"state": np.full(7, n, np.float32).view(Array), "pose": {"xyz": np.zeros(3).view(Array)},
                      "cameras": {"a": picture, "b": picture}, "more": [picture, {"c": picture}]})
    assert [int(steps[n]["state"][0]) for n in steps] == list(range(900))
    assert [int(value["state"][0]) for value in steps.values()] == list(range(900))
    for last in itertools.islice(reversed(steps.items()), 3):
        assert int(last[1]["state"][0]) == last[0]
    assert {len(frame_["cameras"]) + len(frame_["more"]) for frame_ in steps.values()} == {4}
    assert set(copied) == {28}                                            # 7 float32: never a picture, nor a pose
    copied.clear()
    episode = Episode()
    episode.state[record.OBSERVATIONS] = steps
    plan = robot_view.view(episode, latest=steps.kept(899)).state[record.OBSERVATIONS]
    assert len(plan) == 900 and copied == [] and int(plan[-1]["state"][0]) == 899 and copied == [28]
    copied.clear()
    assert steps[5]["more"][1]["c"].shape == (720, 1280, 3) and copied == [picture.nbytes]      # the one it read


def _keyword(**kwargs):
    return kwargs


# Every way to read a dict: each is handed `steps`, and returns its values.
WAYS = {
    "by key": lambda d: [d[key] for key in d],
    "get": lambda d: [d.get(key) for key in d],
    "values": lambda d: list(d.values()),
    "values, newest first": lambda d: list(reversed(d.values())),
    "items": lambda d: [value for _, value in d.items()],
    "items, newest first": lambda d: [value for _, value in reversed(d.items())],
    "dict()": lambda d: list(dict(d).values()),
    "in a dict": lambda d: list({**d}.values()),
    "a dict's update": lambda d: [[into.update(d), list(into.values())][1] for into in [{}]][0],
    "| on its left": lambda d: list((d | {}).values()),
    "| on its right": lambda d: list(({} | d).values()),
    "copy()": lambda d: list(d.copy().values()),
    "copy.copy": lambda d: list(copy.copy(d).values()),
    "copy.deepcopy": lambda d: list(copy.deepcopy(d).values()),
    "pickle": lambda d: list(pickle.loads(pickle.dumps(d)).values()),
    "setdefault": lambda d: [d.setdefault(key, None) for key in list(d)],
    "its keys' mapping": lambda d: [d.keys().mapping[key] for key in d],
    "as keywords": lambda d: list(_keyword(**{str(key): value for key, value in d.items()}).values()),
    "pop": lambda d: [d.pop(key) for key in list(d)],
    "popitem": lambda d: [d.popitem()[1] for _ in list(d)],
}


@pytest.mark.parametrize("shape", [(2, 3), BIG], ids=["small", "large"])
@pytest.mark.parametrize("way", WAYS)
def test_whichever_way_the_record_is_read_what_is_kept_is_never_written_into(way, shape):
    frames = {n: frame(n, shape) for n in (1, 2, 3)}
    was = seen(frames)
    steps = Steps()
    for n, value in frames.items():
        steps.put(n, value)
    for value in WAYS[way](steps):
        spoil(value)
    assert seen(frames) == was                               # the server's, byte for byte
    if way not in ("pop", "popitem"):
        assert {n: seen(steps.kept(n)) for n in steps} == was and seen(steps[2]) == was[2]
        assert all("spoiled_user" not in steps[n] for n in steps)


@pytest.mark.parametrize("way", WAYS)
def test_whichever_way_a_frame_of_it_is_read_what_is_kept_is_never_written_into(way):
    kept = frame(shape=BIG)
    was = seen(kept)
    for value in WAYS[way](read(kept)):
        spoil(value)
    assert seen(kept) == was


def test_a_frame_is_its_readers_own_what_it_writes_into_it_stays_there():
    kept = frame(shape=BIG)
    was = seen(kept)
    mine = read(kept)
    mine["state"] /= 2
    mine["state"][0] = 7
    assert mine["state"][0] == 7 and mine["state"][1] == 0.5 and mine.get("state") is mine["state"]
    mine["new_user"] = new = np.zeros(2)
    mine.update(words="put", pose=new)
    mine |= {"n": 5, "cameras": [new]}
    assert mine["new_user"] is new and mine["pose"] is new and (mine["words"], mine["n"]) == ("put", 5)
    assert mine["cameras"][0] is new and mine == {**mine}
    mine["cameras"] = read(kept)["cameras"]
    del mine["joints"]
    assert mine.pop("joints", "gone") == "gone" and "joints" not in mine and mine.get("joints") is None
    with pytest.raises(KeyError):
        mine["joints"]
    with pytest.raises(KeyError):
        mine.pop("joints")
    with pytest.raises(TypeError):
        mine.pop("joints", 1, 2)
    for shallow in (mine.copy(), copy.copy(mine), read(kept).copy()):
        assert type(shallow) is Lazy and not np.shares_memory(shallow["cameras"][0], kept["cameras"][0])
    assert mine.copy()["state"] is mine["state"]                                    # read already: the same in a copy
    assert type(shallow)({"a": new})["a"] is new                                    # one made by anyone else: its own
    mine.clear()
    assert not mine and seen(kept) == was
    with pytest.raises(KeyError):
        mine.popitem()
    mine = read(kept)
    assert mine.setdefault("state", 1) is mine["state"] and mine.setdefault("new_user", new) is new
    assert "array" in repr(mine) and mine != {} and not mine == {}
    plain, text = {"a": bytes(owned.SMALL + 1), "n": 1}, read({"a": bytes(owned.SMALL + 1), "n": 1})
    assert type(text) is Lazy and text == plain and plain == text and not text != plain and text == read(plain)
    assert repr(text) == repr(plain)
    with pytest.raises(TypeError):
        hash(mine)


def _big_list():
    """Values a plain list compares, past what read() copies whole: entries of it unread and read both."""
    return [bytes([3]) * (owned.SMALL + 1), bytes([1]) * 10, "b", bytes([2]) * 20]


LISTS = {
    "+": lambda x: x + [1], "+ on its right": lambda x: [1] + x, "*": lambda x: x * 2,
    "* on its right": lambda x: 2 * x,
    "a slice": lambda x: x[1:3], "reversed": lambda x: list(reversed(x)), "sorted": lambda x: sorted(x, key=len),
    "sort": lambda x: x.sort(key=len) or x, "sort, reversed": lambda x: x.sort(key=len, reverse=True) or x,
    "reverse": lambda x: x.reverse() or x, "index": lambda x: x.index("b"), "count": lambda x: x.count(x[1]),
    "in": lambda x: (x[3] in x, "c" in x, 3 in x), "remove": lambda x: x.remove("b") or x, "pop": lambda x: x.pop(1),
    "insert": lambda x: x.insert(1, "c") or x, "append": lambda x: x.append("c") or x,
    "extend": lambda x: x.extend("cd") or x, "+=": lambda x: x.__iadd__(["c"]), "*=": lambda x: x.__imul__(2),
    "del": lambda x: x.__delitem__(1) or x,
    "del a slice": lambda x: x.__delitem__(slice(0, 2)) or x, "set": lambda x: x.__setitem__(0, "c") or x,
    "set a slice": lambda x: x.__setitem__(slice(0, 2), "cde") or x, "copy": lambda x: x.copy(), "copied": copy.copy,
    "deep": copy.deepcopy, "clear": lambda x: x.clear() or x, "repr": repr, "unpacked": lambda x: [*x],
    "a tuple": tuple,
    "a lambda's arguments": lambda x: (lambda *a: a)(*x),
    "put in another's slice": lambda x: (lambda p: p.__setitem__(slice(0, 1), x) or p)([0, 1]),
    "max": lambda x: max(x, key=len), "enumerate": lambda x: list(enumerate(x)),
}


@pytest.mark.parametrize("way", LISTS)
def test_each_way_a_list_is_used_gives_what_a_plain_one_gives(way):
    for begun in ((), (0, 3)):
        lazy, plain = read(_big_list()), _big_list()
        assert type(lazy) is LazyList
        for i in begun:
            lazy[i]
        got, want = LISTS[way](lazy), LISTS[way](plain)
        assert got == want and (type(got) is type(want) or isinstance(got, LazyList))
        assert [*lazy] == plain and len(lazy) == len(plain) and all(type(one) in (bytes, str) for one in lazy)


def test_lists_are_compared_by_what_is_in_them():
    one, two, plain = read(_big_list()), read(_big_list()), _big_list()
    assert one == two and one == plain and plain == one and not one != two and one is not two
    assert type(copy.copy(one)) is LazyList and type(one.copy()) is LazyList and copy.copy(one)[0] is one[0]
    more = [*plain[:2], "c", plain[3]]
    assert one < more and more > one and one <= two and one >= plain and not one > more
    with pytest.raises(TypeError):
        hash(one)


def test_what_reads_the_record_is_copied_as_a_plain_dict_list_or_tuple():
    steps, kept = Steps(), frame(shape=BIG)
    steps.put(1, kept)
    for one, plain in ((steps, dict), (read(kept), dict), (read([kept]), list), (Seen([kept]), tuple)):
        mine = own(one)
        assert type(mine) is plain and type(own({"a": one})["a"]) is plain
    assert seen(own(read(kept))) == seen(kept)


def test_a_large_list_is_its_readers_own_whichever_way_it_is_read_or_changed():
    def fresh():
        kept = [np.full(BIG, n, np.float32) for n in range(3)] + [{"a": np.zeros(BIG)}, [1, 2]]
        return kept, seen(kept)

    ways = [lambda x: [x[i] for i in range(-5, 5)], lambda x: x[1:4], lambda x: list(x), lambda x: [*x],
            lambda x: x + [], lambda x: [] + x, lambda x: x * 1, lambda x: 1 * x, lambda x: list(reversed(x)),
            lambda x: x.copy(),
            lambda x: copy.copy(x), lambda x: copy.deepcopy(x), lambda x: pickle.loads(pickle.dumps(x)),
            lambda x: [x.pop() for _ in range(5)], lambda x: [x.pop(0)], lambda x: [].__iadd__(x),
            lambda x: sorted(x, key=lambda item: spoil(item) or 0), lambda x: [x[0], *x[3:]],
            lambda x: (lambda *a: a)(*x), lambda x: x.sort(key=lambda item: spoil(item) or 0) or x,
            lambda x: x.reverse() or x, lambda x: x.insert(0, 1) or x, lambda x: x.append(1) or x,
            lambda x: x.extend([1]) or x, lambda x: x.__delitem__(0) or x, lambda x: x.__setitem__(0, 1) or x,
            lambda x: x.__setitem__(slice(0, 1), [1, 2]) or x, lambda x: x.__iadd__([1]), lambda x: x.__imul__(2)]
    for (n, way), begun in itertools.product(enumerate(ways), ((), (2,), (0, 3))):
        kept, was = fresh()
        mine = read(kept)
        for i in begun:                                                # some of it read already
            mine[i]
        for value in (*way(mine), *mine):
            spoil(value)
        assert seen(kept) == was, (n, begun)
    kept, was = fresh()
    mine = read(kept)
    assert mine[0] is mine[-5] and len(mine) == 5 and type(mine[4]) is list
    mine[1] = mine[-1] = new = np.zeros(BIG)
    assert mine[1] is mine[-4] is mine[4] is new and mine[2][0] == 2.0
    mine.append(new)
    mine += [new]
    assert mine[5] is mine[6] is new
    del mine[5:]
    for bad in (5, -6):
        with pytest.raises(IndexError):
            mine[bad]
    with pytest.raises(TypeError):
        mine["a"]
    mine = read(kept)
    mine.clear()
    assert mine == [] and list(mine) == [] and seen(kept) == was
    mine.append(new)
    assert mine[0] is new
    kept = [{"a": np.zeros(BIG)}, [1], {"a": np.ones(BIG)}]
    was, mine = seen(kept), read(kept)
    assert mine[1] == [1]
    mine.remove([1])                                                       # what came after it moves to its place
    spoil(mine[1])
    assert seen(kept) == was


# ── read from several threads at once ────────────────────────────────────────────────────────────────────────────────

THREADS = 8


def _at_once(*calls):
    """Each of `calls` on a thread of its own, all begun together: what each returned or raised, in order."""
    start, got = threading.Barrier(len(calls)), [None] * len(calls)

    def run(n, call):
        start.wait(10)
        try:
            got[n] = call()
        except Exception as e:  # noqa: BLE001 - what the caller looks at
            got[n] = e

    threads = [threading.Thread(target=run, args=(n, call)) for n, call in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    return got


@pytest.mark.parametrize("what", ["a dict's value", "a list's entry", "a dict's get", "its items", "a list's walk"])
def test_threads_that_copy_one_value_at_once_are_handed_one_copy_and_never_the_servers(what, monkeypatch):
    """Every thread is in the copying of it at once - each waits there for the others - and each writes into what it is
    handed: all hold one array, and the server's is as it was."""
    kept = [np.zeros(BIG)] if "list" in what else {"a": np.zeros(BIG)}
    lazy, copying, real = read(kept), threading.Barrier(THREADS), owned.read

    def read_(value):
        if isinstance(value, np.ndarray):
            copying.wait(10)
        return real(value)

    monkeypatch.setattr(owned, "read", read_)
    by = {"a dict's value": lambda: lazy["a"], "a list's entry": lambda: lazy[-1],
          "a dict's get": lambda: lazy.get("a"), "its items": lambda: dict(lazy.items())["a"],
          "a list's walk": lambda: list(lazy)[0]}[what]

    def use():
        got = by()
        got += 1
        return got

    got = _at_once(*[use] * THREADS)
    assert all(one is got[0] for one in got), got
    held = kept[0] if isinstance(kept, list) else kept["a"]
    assert not np.shares_memory(got[0], held) and not held.any()
    assert (got[0] == THREADS).all() or 0 < got[0][0] <= THREADS          # one array, every thread's += on it


@pytest.mark.parametrize("make", [lambda kept: read({"a": kept, "b": [kept] * 2}),
                                  lambda kept: read([kept, {"a": kept}, kept])], ids=["a dict", "a list"])
def test_readers_and_writers_at_once_never_come_by_what_the_server_keeps(make, monkeypatch):
    """Reading, writing, adding, taking away and copying, hundreds of times over on real threads that switch as often as
    they can: no array handed out is in the server's memory, and what one thread wrote last stays. Every round copies
    at once: a copy waits for another to begin beside it, as long as a thread of the round is left to begin one.

    Why a copy waits: a value is copied once (_take keeps the first copy) and a copy takes some tens of microseconds,
    so whether a second thread reached one before it ended was the scheduler's to decide - on a CI runner of four
    cores, Python 3.10 and 3.11 had no round of the 120 where one did, and the count of rounds that copied at once
    failed (assert 0 > 0) while every other assertion held. With the threads started 10 ms apart, no round copied at
    once without the wait, and every round does with it."""
    was, real, now, most = sys.getswitchinterval(), owned.read, [0], [0]
    turn, left = threading.Condition(), [0]      # left: the round's threads that have not ended, and may still copy

    def read_(value):
        with turn:
            now[0] += 1
            most[0] = max(most[0], now[0])
            turn.notify_all()
            # until a second copy is going on beside this one, or no other thread of the round is left to begin one
            turn.wait_for(lambda: now[0] > 1 or left[0] <= 1, timeout=10)
        try:
            return real(value)
        finally:
            with turn:
                now[0] -= 1
                turn.notify_all()

    def ended(call):
        """`call` on a thread of the round, which once it ends is one thread fewer that may begin a copy."""
        def run():
            try:
                return call()
            finally:
                with turn:
                    left[0] -= 1
                    turn.notify_all()
        return run

    monkeypatch.setattr(owned, "read", read_)
    sys.setswitchinterval(1e-6)
    try:
        together = 0
        for _ in range(120):
            kept = np.zeros(BIG)
            lazy, handed, most[0] = make(kept), [], 0
            mine = np.ones(1)
            is_dict = isinstance(lazy, dict)

            def reads(lazy=lazy, is_dict=is_dict, handed=handed):
                for _ in range(5):
                    for got in (lambda: list(lazy.values()) if is_dict else list(lazy),
                                lambda: [lazy.get("a"), *lazy.copy().values()] if is_dict else list(lazy.copy()),
                                lambda: list(reversed(lazy.values())) if is_dict else list(reversed(lazy)),
                                lambda: [lazy["a"]] if is_dict else lazy[:]):
                        try:
                            handed.extend(got())
                        except (KeyError, IndexError):       # taken away meanwhile
                            pass

            def writes(lazy=lazy, is_dict=is_dict, handed=handed, mine=mine):
                for _ in range(5):
                    if is_dict:
                        lazy.setdefault("new_user", mine)
                        handed.append(lazy.pop("b", None))
                        lazy["b"] = mine
                        lazy.update(a=mine)
                    else:
                        lazy.append(mine)
                        handed.append(lazy.pop(0))
                        lazy.insert(0, mine)
                        lazy.reverse()
                        lazy[-1] = mine

            left[0] = THREADS
            errors = [e for e in _at_once(*[ended(reads)] * (THREADS - 1), ended(writes)) if e is not None]
            assert not errors, errors
            together += most[0] > 1

            def arrays(value):
                if isinstance(value, np.ndarray):
                    return [value]
                if isinstance(value, dict):
                    value = value.values()
                return [a for item in value for a in arrays(item)] if not isinstance(value, (int, type(None))) else []

            assert not any(np.shares_memory(a, kept) for a in arrays(handed))
            assert (lazy["b"] is mine and lazy["a"] is mine) if is_dict else lazy[-1] is mine
            for a in arrays(handed):
                a += 1
            assert not kept.any()
        assert together == 120                                 # two threads were copying at once, in every round
    finally:
        sys.setswitchinterval(was)


# ── jax's and torch's trees, and other ways a dict is gone through ───────────────────────────────────────────────────

def _step():
    """What a step holds of the trees' own kinds: arrays alone, past what read() copies whole."""
    return {"b": np.ones(BIG), "a": {"c": np.full(BIG, 2.0)}, "l": [np.full(BIG, 3.0), np.full(BIG, 4.0)]}


def _trees():
    jax = pytest.importorskip("jax")
    torch_tree = pytest.importorskip("torch.utils._pytree")
    return {"jax": jax.tree_util.tree_map, "torch": torch_tree.tree_map}


@pytest.mark.parametrize("lib", ["jax", "torch"])
def test_a_function_mapped_over_a_step_by_jaxs_or_torchs_tree_is_called_on_each_array(lib):
    """Not on the whole step, nor passed over: a plain dict back, its values what the function made of each array."""
    tree_map = _trees()[lib]
    kept = _step()
    was = seen(kept)
    steps = Steps()
    steps.put(1, kept)                                           # the first step put tells each library imported
    for value in (steps[1], read(kept)):
        called = []

        def double(array, called=called):
            called.append(type(array))
            array *= 2
            return array

        got = tree_map(double, value)
        assert type(got) is type(got["a"]) is dict and type(got["l"]) is list
        assert set(called) == {np.ndarray} and len(called) == 4
        assert [got["b"][0], got["a"]["c"][0], got["l"][0][0], got["l"][1][0]] == [2.0, 4.0, 6.0, 8.0]
    got = tree_map(lambda a: a.sum(), steps)
    assert type(got) is dict and got[1]["b"] == BIG[0]
    got = tree_map(lambda a: a.sum(), Seen([kept, kept]))
    assert type(got) is tuple and got[1]["a"]["c"] == 2 * BIG[0]
    assert seen(kept) == was


@pytest.mark.parametrize("lib", ["jax", "torch"])
def test_a_steps_values_come_in_the_order_a_plain_dicts_do(lib):
    _trees()
    leaves = __import__("jax").tree_util.tree_leaves if lib == "jax" else \
        importlib.import_module("torch.utils._pytree").tree_leaves
    kept, steps = _step(), Steps()
    for step in (2, 1):
        steps.put(step, kept)
    for one, plain in ((read(kept), kept), (steps, {2: kept, 1: kept}), (read(kept["l"]), kept["l"]),
                       (Seen([kept]), (kept,))):
        assert [leaf[0] for leaf in leaves(one)] == [leaf[0] for leaf in leaves(plain)]


@pytest.mark.parametrize("lib", ["jax", "torch"])
def test_two_steps_are_stacked_by_a_tree_map_over_both_and_one_with_a_plain_dict_is_refused(lib):
    tree_map = _trees()[lib]
    # Putting a step after importing the libraries registers the reader types for both tree maps.
    steps = Steps()
    steps.put(0, _step())
    steps.put(1, _step())
    first, second = steps[0], steps[1]
    got = tree_map(lambda *a: np.stack(a), first, second)
    assert got["l"][1].shape == (2, *BIG) and type(got) is dict
    with pytest.raises(Exception, match=r"(?i)node|type|mismatch|expected"):      # never a part of it passed over
        tree_map(lambda *a: np.stack(a), first, _step())


def test_a_library_that_will_not_be_told_leaves_a_step_readable(monkeypatch):
    monkeypatch.setattr(owned, "_TREES", {"jax": lambda: 1 / 0, "not_imported_user": lambda: 1 / 0})
    monkeypatch.setitem(sys.modules, "jax", sys.modules.get("jax") or types.ModuleType("jax"))
    steps = Steps()
    steps.put(1, _step())
    assert steps[1]["b"][0] == 1.0 and "not_imported_user" in owned._TREES and "jax" not in owned._TREES
    importing = types.ModuleType("importing_user")
    importing.__spec__ = types.SimpleNamespace(_initializing=True)
    monkeypatch.setitem(sys.modules, "importing_user", importing)
    monkeypatch.setattr(owned, "_TREES", {"importing_user": lambda: 1 / 0})
    steps.put(2, _step())
    assert "importing_user" in owned._TREES                 # another thread is importing it: told at a later step


def test_torchs_default_collate_stacks_steps():
    data = pytest.importorskip("torch.utils.data")
    steps = [read({"a": np.full(BIG, float(n)), "n": n}) for n in range(2)]
    got = data.default_collate(steps)
    assert tuple(got["a"].shape) == (2, *BIG) and got["a"][1, 0].item() == 1.0 and got["n"].tolist() == [0, 1]
    assert dict(got).keys() == {"a", "n"} and steps[0]["a"][0] == 0.0


def test_each_way_a_dict_is_gone_through_gives_what_a_plain_one_gives():
    kept = frame(shape=BIG)
    was, lazy = seen(kept), read(kept)
    assert isinstance(lazy, dict) and type(lazy) is Lazy
    plain = (dict(lazy), {**lazy}, _keyword(**lazy), copy.copy(lazy), copy.deepcopy(lazy),
             pickle.loads(pickle.dumps(lazy)), lazy | {}, {} | lazy, lazy.copy(), dict(lazy.items()),
             dict(zip(lazy.keys(), lazy.values())))
    for way in plain:
        assert seen({key: way[key] for key in way}) == was and list(way) == list(kept)
    text = {key: value for key, value in kept.items() if key in ("words", "n", "none")}
    assert json.loads(json.dumps(Lazy.over({**text, "l": [1, {"a": 2}]}))) == {**text, "l": [1, {"a": 2}]}
    assert json.loads(json.dumps(LazyList.over([1, {"a": [2]}]))) == [1, {"a": [2]}]
    with pytest.raises(TypeError):
        json.dumps(lazy)                                           # as a plain dict of arrays does
    assert seen(kept) == was


def test_what_the_platform_compressed_is_handed_as_it_is_kept_and_all_else_in_its_item_is_copied():
    """The `data` of a marked item, as it came: nothing uses it but to decode it. A step of them is a plain dict, and no
    byte of it is copied however many are read."""
    data, value = bytes(range(64)) * 300, np.arange(4, dtype=np.int16)
    marked = {"__seq__": "video", "v": 1, "codec": "h264", "w": 8, "h": 8, "n": 0, "kf": True, "data": data}
    raw = {"__seq__": "tactile", "v": 1, "codec": "raw", "value": value, "shape": [2, 2]}
    kept = {"cam": marked, "more": [dict(marked), dict(marked), dict(marked)], "touch": raw, "state": np.zeros(7),
            "joints": _raw()}
    was, mine = seen(kept), read(kept)
    assert type(mine) is dict and mine["cam"]["data"] is data and mine["more"][2]["data"] is data
    assert type(mine["cam"]) is dict and mine["cam"] is not marked
    assert not np.shares_memory(mine["touch"]["value"], value) and mine["joints"] is not kept["joints"]
    mine["touch"]["shape"].append(9)
    mine["cam"]["n"] = 9
    mine["cam"].pop("data")
    spoil([mine["touch"]["value"], mine["state"], mine["joints"]])
    assert seen(kept) == was
    assert own(marked)["data"] is not data                         # a call's own observation is copied whole
    big = read({"__seq__": "tactile", "v": 1, "codec": "raw", "value": np.zeros(BIG), "data": data})
    assert type(big) is Lazy and big["codec"] == "raw"


def test_a_marked_item_in_a_step_is_copied_but_for_its_data_whatever_else_it_holds():
    """What a sender puts in a marked item beside its data is the reader's own too, and counted as it is copied."""
    data, extra = bytes(range(64)) * 300, np.arange(6, dtype=np.int16)
    video = {"__seq__": "video", "v": 1, "codec": "h264", "w": 8, "h": 8, "n": 0, "kf": True, "data": data,
             "extra_user": extra, "list_user": [1, [2]]}
    depth = {"__seq__": "depth", "v": 1, "codec": "zstd-delta", "dtype": "<u2", "shape": [2, 2], "data": data}
    kept = {"cam": video, "depth": depth, "state": np.zeros(7)}
    steps = Steps()
    steps.put(1, kept)
    was = seen(kept)
    for mine in (steps[1], steps[1], read(kept)):
        assert type(mine) is dict and mine["cam"]["data"] is data and mine["depth"]["data"] is data
        assert not np.shares_memory(mine["cam"]["extra_user"], extra)
        mine["cam"]["list_user"][1].append(3)
        mine["depth"]["shape"].append(9)
        mine["cam"]["n"] = 9
        spoil([mine["cam"]["extra_user"], mine["state"]])
        assert seen(kept) == was
    big = {"__seq__": "video", "v": 1, "codec": "h264", "data": data, "extra_user": np.zeros(BIG)}
    steps.put(2, {"cam": big})
    assert type(read({"cam": big})) is Lazy and type(steps[2]) is Lazy
    assert not np.shares_memory(steps[2]["cam"]["extra_user"], big["extra_user"])


def test_what_to_copy_of_a_step_is_worked_out_once_as_it_is_kept(monkeypatch):
    """A policy may read every step of a minute at each act: a read only copies. A step a policy puts in the record
    itself, or the robot sends again, is read as it is then."""
    data = bytes(range(64)) * 300
    steps = Steps()
    for n in range(50):
        steps.put(n, {"state": np.full(7, n, np.float32), "words": "pick it up", "joints": [0.5, np.zeros(2)],
                      **{f"cam{i}": {"__seq__": "video", "v": 1, "codec": "h264", "w": 8, "h": 8, "n": n,
                                     "kf": True, "data": data} for i in range(3)}})
    weighed, room, marked = [], owned._room, owned.is_marked
    monkeypatch.setattr(owned, "_room", lambda value, left: weighed.append(1) or room(value, left))
    monkeypatch.setattr(owned, "is_marked", lambda value: weighed.append(1) or marked(value))
    for _ in range(3):
        assert [int(steps[n]["state"][0]) for n in steps] == list(range(50))
        assert all(value["cam2"]["data"] is data for value in steps.values())
    assert weighed == [] and steps[3] is not steps[3] and steps[3]["cam0"] is not steps.kept(3)["cam0"]
    assert not np.shares_memory(steps[3]["joints"][1], steps.kept(3)["joints"][1])
    steps[7] = {"state": np.full(7, 70, np.float32)}                  # the policy's own, in the record
    steps.put(9, {"state": np.full(7, 90, np.float32)})               # sent again
    steps.drop(11)
    steps.put(11, {"state": np.full(7, 110, np.float32)})
    assert [int(steps[n]["state"][0]) for n in (7, 9, 11)] == [70, 90, 110]
    assert "cam0" not in steps[7] and steps[7]["state"] is not steps.kept(7)["state"]


def test_a_large_step_is_read_by_what_its_put_worked_out_for_each_of_its_values(monkeypatch):
    data = bytes(range(64)) * 300
    steps = Steps()
    for n in range(20):
        steps.put(n, {"state": np.full(7, n, np.float32), "cam": np.zeros(BIG), "goal_user": bytes(range(256)) * 300,
                      "pose": {"xyz": np.zeros(3), "names": ["a", "b"]}, "more": {"big": np.zeros(BIG), "n": n},
                      "number": np.float32(n), "pair": (np.zeros(2), "a"), "words": "pick it up",
                      "video": {"__seq__": "video", "v": 1, "codec": "h264", "w": 8, "h": 8, "n": n, "kf": True,
                                "data": data}})
    was = seen(steps.kept(4))
    weighed, room, marked = [], owned._room, owned.is_marked
    monkeypatch.setattr(owned, "_room", lambda value, left: weighed.append(1) or room(value, left))
    monkeypatch.setattr(owned, "is_marked", lambda value: weighed.append(1) or marked(value))
    assert [int(steps[n]["state"][0]) for n in steps] == list(range(20))
    mine, again = steps[4], steps[4].copy()
    assert type(mine) is Lazy and type(mine["pose"]) is dict and mine["video"]["data"] is data
    assert mine["words"] == "pick it up" and again["number"] == 4 and again["cam"] is not mine["cam"]
    assert again["pose"]["names"] == ["a", "b"] and weighed == []
    assert type(mine["more"]) is Lazy and mine["more"]["n"] == 4
    mine["video"].pop("data")
    spoil([mine[key] for key in mine] + [again[key] for key in ("goal_user", "number", "pair")])
    assert seen(steps.kept(4)) == was


def test_what_the_record_lets_go_of_or_keeps_another_in_the_place_of_is_freed():
    steps, gone = Steps(), []
    for n in range(5):
        state = np.full(7, n, np.float32)
        gone.append(weakref.ref(state))
        steps.put(n, {"state": state, "words": "pick it up"})
    del state
    steps.drop(0)
    steps.put(1, {"state": np.zeros(BIG)})                            # a large one in its place
    steps.put(2, [np.zeros(BIG)])
    steps.put(3, np.zeros(BIG))
    steps.put(4, {"state": np.zeros(7)})
    gc.collect()
    assert [ref() is None for ref in gone] == [True] * 5


def test_a_copy_of_any_of_them_is_a_plain_one_that_keeps_what_is_written_into_it():
    steps = Steps()
    steps.put(1, frame(shape=BIG))
    was = seen(steps.kept(1))
    for kept, plain, part in ((steps, dict, 1), (read(steps.kept(1)), dict, "pose"), (Seen([steps.kept(1)]), tuple, 0),
                              (read([steps.kept(1)]), list, 0)):
        for mine in (copy.deepcopy(kept), pickle.loads(pickle.dumps(kept))):
            assert type(mine) is plain and type(mine[part]) is dict
            mine[part]["new_user"] = 1
            assert mine[part]["new_user"] == 1
    assert seen(steps.kept(1)) == was


def test_a_plans_tuple_of_the_record_is_read_the_same_way():
    frames = [frame(n, BIG) for n in range(4)]
    was = seen(frames)
    record_ = Seen(frames)
    ways = [lambda x: [x[i] for i in range(-4, 4)], lambda x: x[1:], lambda x: list(x), lambda x: tuple(x),
            lambda x: x + (), lambda x: () + x, lambda x: x * 1, lambda x: 1 * x, lambda x: list(reversed(x)),
            lambda x: copy.copy(x), lambda x: copy.deepcopy(x), lambda x: pickle.loads(pickle.dumps(x)),
            lambda x: (lambda *a: a)(*x), lambda x: x[1:][1:][:1]]
    for n, way in enumerate(ways):
        for value in way(record_):
            spoil(value)
        assert seen(frames) == was, n
    assert isinstance(record_, tuple) and record_[-1] is not record_[-1] and Seen() == ()


def test_the_record_reads_as_the_dict_it_is():
    steps = Steps()
    for n in (2, 1):
        steps.put(n, {"x": [n, 1.5]})
    assert steps == {1: {"x": [1, 1.5]}, 2: {"x": [2, 1.5]}} and isinstance(steps, dict) and len(steps) == 2
    assert list(steps) == list(steps.keys()) == [2, 1] and 1 in steps and 3 not in steps
    assert steps.get(3, "none") == "none" and steps.get(3) is None
    assert json.loads(json.dumps(steps)) == {"2": {"x": [2, 1.5]}, "1": {"x": [1, 1.5]}}
    assert steps.oldest_first() == [{"x": [1, 1.5]}, {"x": [2, 1.5]}] and steps.kept(3) is None
    assert [step for step, _ in steps.items()] == [2, 1] and len(steps.values()) == 2
    assert (1, {"x": [1, 1.5]}) in steps.items()
    steps.drop(2)
    steps.drop(2)
    assert steps.setdefault(5, {"y": 1}) == {"y": 1} and sorted(steps) == [1, 5]


def test_the_record_is_read_while_another_thread_writes_it():
    """As a list of a plain dict's items is: what it held as the reading began, whatever goes or comes meanwhile."""
    steps = Steps()
    for n in range(5):
        steps.put(n, {"n": n})
    for walk in (lambda: steps.values(), lambda: (value for _, value in steps.items())):
        got = []
        for value in walk():
            steps.drop(value["n"] + 1)
            steps.put(100 + value["n"], {"n": 0})
            got.append(value["n"])
        assert got == [0, 1, 2, 3, 4]
        for step in list(steps):
            steps.drop(step)
        for n in range(5):
            steps.put(n, {"n": n})


def test_a_plan_reads_the_record_oldest_first_whatever_order_its_steps_came_in():
    episode = Episode()
    for n in (3, 1, 2):
        record.frame(episode, record.Record(), n, {"n": n})
        record._steps(episode, record.ACTIONS).put(n, [n])
    state = robot_view.view(episode).state
    assert state[record.OBSERVATIONS] == ({"n": 1}, {"n": 2}, {"n": 3}) and state[record.ACTIONS] == ([1], [2], [3])


# ── the record, kept by its server ───────────────────────────────────────────────────────────────────────────────────

class Episode:
    def __init__(self, id: str = "e1") -> None:  # noqa: A002 - the episode's id
        self.id, self.state = id, {}


def test_an_act_that_changes_what_the_record_holds_changes_neither_it_nor_what_the_next_reads():
    episode, rec, frames = Episode(), record.Record(), {n: frame(n) for n in range(3)}
    was = seen(frames)
    for n, value in frames.items():
        record.frame(episode, rec, n, value)
        record.answer(episode, rec, {"actions": np.full(4, n, np.float32), "why": ["go"]})
    for _ in range(2):
        assert seen(dict(episode.state[record.OBSERVATIONS])) == was
        for n, action in episode.state[record.ACTIONS].items():
            assert action["actions"].tolist() == [n] * 4 and action["why"] == ["go"]
            spoil(action)
        for value in episode.state[record.OBSERVATIONS].values():
            spoil(value)
    assert seen(frames) == was


def test_an_answer_is_kept_as_it_was_given_from_memory_its_policy_answers_in_again():
    torch = pytest.importorskip("torch")
    episode, rec = Episode(), record.Record()
    out, array = torch.zeros(3), np.zeros(3)
    half, raw, number = torch.zeros(3, dtype=torch.bfloat16), bytes(range(100, 108)), np.int64(0)
    for n in range(3):
        record.frame(episode, rec, n, {"n": n})
        out.fill_(n)
        array[:] = n
        half.fill_(n)
        for value in (raw, number):
            held = np.frombuffer(value, np.uint8)
            ctypes.memset(held.ctypes.data, n, held.nbytes)
        record.answer(episode, rec, {"t": out, "a": array, "half": half, "part": out[1:], "in": [out], "raw": raw,
                                     "number": number})
    for n, kept in episode.state[record.ACTIONS].items():
        assert (kept["t"].tolist(), kept["a"].tolist(), kept["half"].tolist()) == ([n] * 3,) * 3
        assert kept["part"].tolist() == [n] * 2 and kept["in"][0].tolist() == [n] * 3
        assert kept["raw"] == bytes([n]) * 8 and kept["number"].tobytes() == bytes([n]) * 8


def test_the_record_comes_back_where_its_policys_code_put_another_or_none():
    episode, rec = Episode(), record.Record()
    record.frame(episode, rec, 0, {"n": 0})
    record.frame(episode, rec, 1, {"n": 1})
    episode.state[record.OBSERVATIONS] = {1: {"n": 1}}            # the last of them alone, as a policy may keep it
    record.frame(episode, rec, 2, {"n": 2})
    assert episode.state[record.OBSERVATIONS] == {1: {"n": 1}, 2: {"n": 2}}
    for other in (None, "mine", [1]):
        episode.state[record.OBSERVATIONS] = other
        record.frame(episode, rec, 3, {"n": 3})
        assert type(episode.state[record.OBSERVATIONS]) is Steps and episode.state[record.OBSERVATIONS] == {3: {"n": 3}}
    del episode.state[record.OBSERVATIONS]
    record.answer(episode, rec, [1])
    record.frame(episode, rec, 4, {"n": 4})
    assert dict(episode.state[record.ACTIONS]) == {3: [1]}


def test_a_record_read_back_is_read_as_one_kept_here():
    episode, frames, actions = Episode(), {n: frame(n) for n in range(2)}, {0: np.zeros(3)}
    was = seen(frames)
    record.restored(episode, record.Record(), frames, actions)
    for value in episode.state[record.OBSERVATIONS].values():
        spoil(value)
    episode.state[record.ACTIONS][0][:] = 9
    assert seen(frames) == was and seen(dict(episode.state[record.OBSERVATIONS])) == was and not actions[0].any()


# ── each call that hands a policy an observation ─────────────────────────────────────────────────────────────────────

base = pytest.importorskip("sequence_ai.base")


def _adapter(cls, bindings=None, *, concurrent=None, episodes="shared", plan_every_s=None):
    """A policy class as the server holds it: `concurrent`, its batch sizes and whether they are stacked."""
    from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec
    from sequence_ai.engine.adapter import RegisteredAdapter

    flags = base.SeqFlags
    bound = {getattr(flags, name): method for name, method in (bindings or {"INFER": "infer"}).items()}
    if concurrent:
        getattr(cls, bound[flags.INFER]).__seq_concurrent__ = {"sizes": concurrent[0], "collate": concurrent[1]}
    reg = PolicyRegistration(
        spec=PolicySpec(name="p", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), episodes=episodes),
        handler_ref=f"{__name__}:{cls.__name__}", bindings=bound,
        **({"plan_every_s": plan_every_s} if plan_every_s else {}))
    adapter = RegisteredAdapter(cls, types.SimpleNamespace(registration=reg, cls=cls))
    adapter.load(None)
    return adapter


def _batch(adapter, *ids, **more):
    return adapter.infer_batch(seeds=[None] * len(ids), episode_ids=list(ids), params=[None] * len(ids), **more)


def test_an_act_function_is_handed_its_own_at_each_act_and_at_one_after_it_raised():
    class Spoils:
        def infer(self, obs):
            got = seen(obs)
            spoil(obs)
            if got["n"] == 2 and not getattr(self, "raised", False):
                self.raised = True
                raise RuntimeError("once")
            return {"seen": got}

    adapter, frames = _adapter(Spoils), {1: frame(1), 2: frame(2, BIG)}
    was = seen(frames)
    for n, value in frames.items():
        assert adapter.observe(value, episode_id="e1", seq=n)["ok"]
        if n == 2:
            with pytest.raises(RuntimeError, match="once"):
                adapter.infer(episode_id="e1")
        assert [adapter.infer(episode_id="e1")["seen"] for _ in range(3)] == [was[n]] * 3
    assert seen(frames) == was


def test_an_act_function_that_takes_its_inputs_by_name_and_an_observe_function_are_handed_their_own():
    class ByName:
        def infer(self, state, pose, n):
            got = seen({"state": state, "pose": pose})
            spoil([state, pose])
            return {"seen": got}

    class Observes:
        def see(self, obs, *, episode):
            episode.local["seen"] = seen(obs)
            spoil(obs)

        def infer(self, *, episode):
            kept = episode.state["seq.observations"]
            got = {"seen": episode.local["seen"], "record": [seen(kept[n]) for n in sorted(kept)]}
            for value in kept.values():
                spoil(value)
            return got

    value = {key: frame()[key] for key in ("state", "pose", "n")}
    was, by_name = seen(value), _adapter(ByName)
    by_name.observe(value, episode_id="e1", seq=0)
    for _ in range(2):
        assert by_name.infer(episode_id="e1")["seen"] == {"state": was["state"], "pose": was["pose"]}
    observes = _adapter(Observes, {"INFER": "infer", "OBSERVE": "see"})
    for n in range(2):
        observes.observe(value, episode_id="e1", seq=n)
        for _ in range(2):
            got = observes.infer(episode_id="e1")
            assert got["seen"] == was and got["record"] == [was] * (n + 1)
    assert seen(value) == was


def test_a_policy_that_takes_torch_tensors_is_handed_tensors_of_its_own():
    torch = pytest.importorskip("torch")

    class Takes:
        def infer(self, obs: dict[str, torch.Tensor]):
            got = {key: (str(obs[key].dtype), obs[key].flatten().tolist()) for key in ("state", "wide", "more")}
            for key in got:
                obs[key].zero_()
            obs["buffer"][0] = 9
            return {"seen": got, "buffer": bytes(obs["buffer"])}

    class Observes(Takes):
        def see(self, obs: dict[str, torch.Tensor], *, episode):
            episode.local["seen"] = Takes.infer(self, obs)

        def infer(self, *, episode):
            return episode.local["seen"]

    writable = np.full((2, 3), 2.0, np.float32)
    value = {"state": frame()["state"], "wide": np.full(2, 3.0), "more": writable, "buffer": bytearray(b"ab")}
    was = seen(value)
    for adapter, _again in ((_adapter(Takes), 1), (_adapter(Observes, {"INFER": "infer", "OBSERVE": "see"}), 1)):
        for n in range(2):
            adapter.observe(value, episode_id="e1", seq=n)
            for _ in range(2):
                got = adapter.infer(episode_id="e1")
                assert got["seen"]["state"] == ("torch.float32", [1.0] * 6) and got["buffer"] == b"\x09b"
                assert got["seen"]["wide"] == ("torch.float32", [3.0] * 2)
                assert got["seen"]["more"] == ("torch.float32", [2.0] * 6)
    assert seen(value) == was


def test_each_act_of_a_batch_taken_as_a_list_is_handed_its_own_though_two_hold_the_same_memory():
    class Lists:
        calls = 0

        def infer(self, observations):
            Lists.calls += 1
            got = []
            for obs in observations:
                got.append(seen(obs))
                spoil(obs)
            if len(observations) > 1 and Lists.calls == 1:
                raise RuntimeError("a batch")
            return got

    adapter, value = _adapter(Lists, concurrent=([1, 2, 4], False)), frame()
    was = seen(value)
    for episode in ("e1", "e2"):
        adapter.observe(value, episode_id=episode, seq=0)
    failed = _batch(adapter, "e1", "e2")
    assert all(one.together for one in failed)                            # each is run again alone
    assert [_batch(adapter, e)[0] for e in ("e1", "e2")] == [was, was]
    assert _batch(adapter, "e1", "e2") == [was, was] and seen(value) == was


def test_a_stacked_batch_is_its_own_what_does_not_stack_and_the_rows_that_pad_it_too():
    class Stacked:
        def __init__(self):
            self.handed = []

        def infer(self, obs):
            self.handed.append(seen(obs))
            rows = obs.get("extra_user")
            if rows is not None and len([r for r in rows if r is not None]) > 1:
                rows[0][:] = 5                                             # one act's own, not the row beside it
                self.apart = [r is None or r.tolist() for r in rows]
            spoil(obs)
            return [{"n": i} for i in range(len(obs["state"]))]

    adapter = _adapter(Stacked, concurrent=([1, 2, 4], True))
    shared = np.full(2, 7.0)
    frames = {e: {**frame(n), "names": ["a", ["b", bytearray(b"x")]], "buffer": bytearray(b"ab"),
                  **({"extra_user": shared} if e != "e3" else {})} for n, e in enumerate(("e1", "e2", "e3"), 1)}
    was = seen(frames)
    for episode, value in frames.items():
        adapter.observe(value, episode_id=episode, seq=0)
    for _ in range(2):                                                     # 3 acts, padded to 4
        assert [got["n"] for got in _batch(adapter, "e1", "e2", "e3")] == [0, 1, 2]
        assert adapter._inst.apart == [[5.0, 5.0], [7.0, 7.0], True, True]
        for episode in frames:                                             # alone: a batch of one
            adapter.infer(episode_id=episode)
    assert adapter._inst.handed[0] == adapter._inst.handed[4] and adapter._inst.handed[1:4] == adapter._inst.handed[5:]
    assert seen(frames) == was and shared.tolist() == [7.0, 7.0]


def test_a_plan_reads_its_own_of_the_record_and_its_plans_are_the_policys():
    class Plans:
        read = None

        def plan(self, robot):
            Plans.read = [[seen(value) for value in robot.state[key]] for key in ("seq.observations", "seq.actions")]
            for key in ("seq.observations", "seq.actions"):
                for value in robot.state[key]:
                    spoil(value)
                spoil(robot.state[key][-1])
            return {"waypoints": [1, 2, 3]}

        def infer(self, obs, *, episode):
            got = seen(obs)
            plans = episode.state.get("seq.plans")
            return {"seen": got["n"], "to": plans[-1]["value"]["waypoints"].pop(0) if plans else None}

    adapter = _adapter(Plans, {"INFER": "infer", "PLAN": "plan"}, plan_every_s=600.0)
    frames = {n: frame(n, BIG if n else (2, 3)) for n in range(3)}
    was = seen(frames)
    for n, value in frames.items():
        adapter.observe(value, episode_id="e1", seq=n)
        assert adapter.infer(episode_id="e1") == {"seen": n, "to": None}
    episode = adapter.plan_episode("e1")
    for _ in range(2):
        value = adapter.plan(episode)
        assert Plans.read == [[was[n] for n in frames], [{"seen": n, "to": None} for n in frames]]
    episode.state[record.PLANS] = [{"step": 2, "value": value}]
    # a waypoint its act takes off its plan is gone from it: were each act handed a copy, every one would be the first
    assert [adapter.infer(episode_id="e1")["to"] for _ in range(3)] == [1, 2, 3]
    assert seen(frames) == was


def test_the_robot_arm_presets_act_function_is_handed_an_observation_of_its_own():
    class Arm:
        def infer(self, obs: base.Observation) -> base.ActionChunk:
            Arm.got = [obs.model_dump()]
            _spoil_arm(obs)
            return base.ActionChunk.model_construct()

    class Arms:
        def infer(self, observations: list[base.Observation]) -> list[base.ActionChunk]:
            Arm.got = [obs.model_dump() for obs in observations]
            for obs in observations:
                _spoil_arm(obs)
            return [base.ActionChunk.model_construct() for _ in observations]

    kept = _arm()
    was = kept.model_dump()
    one = _adapter(Arm, episodes=None)
    assert one.io_mode != "raw"
    lists, stacked = (_adapter(type("Arms", (Arms,), {"infer": lambda self, observations, **kw: Arms.infer(
        self, observations)}), concurrent=([1, 2], collate)) for collate in (False, True))
    for adapter in (one, lists, stacked):
        for episode in ("e1", "e2"):
            adapter.observe({"n": 1}, episode_id=episode, seq=0)
        for _ in range(2):
            if adapter is one:
                adapter.infer(episode_id="e1", latest=kept)
                assert Arm.got == [was]
            else:
                assert not any(isinstance(got, batcher.Failed)
                               for got in _batch(adapter, "e1", "e2", latest=[kept] * 2))
                assert Arm.got == [was, was]                # one object, handed to both: each its own
    assert kept.model_dump() == was


def test_an_episode_read_back_is_handed_what_was_saved_at_each_act():
    class Reads:
        def infer(self, obs, *, episode):
            kept = episode.state["seq.observations"]
            got = {"seen": seen(obs), "record": [seen(kept[n]) for n in sorted(kept)],
                   "actions": episode.state["seq.actions"][0].tolist()}
            for value in (obs, *kept.values(), *episode.state["seq.actions"].values()):
                spoil(value)
            return got

    adapter, saved = _adapter(Reads), {str(n): frame(n) for n in range(3)}
    was, actions = seen(saved), {"0": np.full(3, 4.0)}
    assert adapter.restore_episode("e1", steps=3, through=2, observations=saved, actions=actions)
    for _ in range(3):
        got = adapter.infer(episode_id="e1")
        assert (got["seen"], got["record"]) == (was["2"], list(was.values())) and got["actions"] == [4.0] * 3
    assert seen(saved) == was and actions["0"].tolist() == [4.0] * 3


@pytest.mark.parametrize("sizes", [None, [1, 2, 4]], ids=["an act a call", "a batch a call"])
def test_a_function_is_handed_its_own_at_each_call_the_same_observation_twice_in_one_too(sizes):
    from sequence_ai.engine.serve import App

    def act(items):
        got = []
        for obs in [items] if sizes is None else items:
            got.append({"seen": seen(obs)})
            spoil(obs)
        return got[0] if sizes is None else got

    app, value = App(act, batch=sizes), frame()
    was = seen(value)
    for _ in range(3):
        items = [value] if sizes is None else [value, value]               # as its warm-up runs the example at a size
        assert [output["seen"] for output, _ in app._call(items)] == [was] * len(items)
    assert seen(value) == was


@pytest.mark.parametrize("what", ["a function", "a batch function", "a class", "one with observe", "its acts a list",
                                  "its acts stacked"])
def test_every_block_the_server_keeps_is_what_its_id_says_after_each_act(what):
    """An array or bytes of 16 KiB or more that stays the same is sent once, and each later observation names the one
    the server keeps: each act is handed it as it was sent, and each kept block's id, worked out again from what it
    holds, is still its own - one piece and several, and whoever wrote into what it was handed."""
    blocks = pytest.importorskip("sequence_ai.base.codec.blocks")
    from sequence_ai.engine.episodes import PolicyCopy
    from sequence_ai.engine.serve import App

    def still():                                                          # a robot's own, made anew: not the server's
        return {"map": np.full((256, 256), 5.0, np.float32), "goal": bytes([5]) * (1 << 16),
                "one": np.full((1, 128, 128), 5.0, np.float32),
                "window": np.stack([np.full((128, 128), n, np.float32) for n in range(4)])}

    def spoiled(obs):
        got = seen({key: obs[key] for key in ("map", "goal", "one", "window")})
        spoil(obs)
        return got

    class One:
        def infer(self, obs):
            return {"seen": spoiled(obs)}

    class Observes:
        def see(self, obs, *, episode):
            episode.local["seen"] = spoiled(obs)

        def infer(self, *, episode):
            return {"seen": episode.local["seen"]}

    class Lists:
        def infer(self, observations):
            return [{"seen": spoiled(obs)} for obs in observations]

    class Stacked:
        def infer(self, obs):
            got = [{"seen": seen({key: obs[key][i] for key in ("map", "goal", "one", "window")})}
                   for i in range(len(obs["k"]))]
            spoil(obs)
            return got

    if what in ("a function", "a batch function"):
        app = App((lambda obs: One().infer(obs)) if what == "a function" else Lists().infer,
                  batch=[1, 2] if what == "a batch function" else None)
    else:
        copy_ = PolicyCopy({"a class": lambda: _adapter(One),
                            "one with observe": lambda: _adapter(Observes, {"INFER": "infer", "OBSERVE": "see"}),
                            "its acts a list": lambda: _adapter(Lists, concurrent=([1, 2], False)),
                            "its acts stacked": lambda: _adapter(Stacked, concurrent=([1, 2], True))}[what]())
        app = App(copy_.call, copy=copy_, batch=copy_.batch)
    changed, answered = [], []

    async def main():
        plane, held = app._plane, blocks.Retention()
        kept = plane._kept("e1", "")
        for n in range(1, 5):
            encoded, contents, used = blocks.encode({"k": n, **still()})
            carried = {bid: bytes(memoryview(contents[bid])) for bid in contents if not held.holds(bid)}
            held.use(used)
            assert bool(carried) == (n == 1)                             # sent once
            plane.store.put(kept, [(n - 1, encoded)], [], 100 + sum(map(len, carried.values())), blocks=carried)
            await plane.store.forward(kept, plane.copy.observe)
            for act in (1, 2):
                answered.append(app._call([await plane.act("e1", n)])[0][0]["seen"])
                table = plane.store._eps[kept].blocks
                assert len(table) > 5
                changed.extend(f"observation {n}, act {act}: {bid.hex()[:8]}" for bid, data in table.items()
                               if blocks.block_id(data) != bid)

    asyncio.run(main())
    assert (changed, answered) == ([], [seen(still())] * 8)


def test_an_acts_handle_on_its_episode_is_what_its_copy_is_called_with():
    from sequence_ai.engine.episodes import _Act

    act = _Act("e1")
    assert own(act) is act and own([act])[0] is act


def test_each_run_of_a_speed_ups_check_is_of_the_example_as_it_was_given_its_bytes_too():
    """Were one run's writes there for the next, a number that changed would be taken for a measurement of the run and
    left out of every comparison, and a speed-up that changed it kept (optimize's baseline)."""
    optimize = importlib.import_module("sequence_ai.engine.optimize")        # the package names its function optimize

    def policy(obs):
        got = {"joints": float(np.frombuffer(obs["joints"], np.float32)[0]), "state": float(obs["state"][0])}
        spoil(obs)
        return got

    trial = object.__new__(optimize._Trial)
    trial.policy, trial.seed_with, trial.takes_seed, trial.around = policy, None, False, contextlib.nullcontext
    trial.around_pass, trial.batched, trial.acts = None, False, 0       # each run its own, one act, counted
    item = {"joints": np.full(4, 5.0, np.float32).tobytes(), "state": np.full(4, 6.0, np.float32)}
    run = optimize._Run(**{**dict.fromkeys(optimize._Run._fields), "item": item, "seed": 0})
    assert [trial.play(run)[0] for _ in range(3)] == [{"joints": 5.0, "state": 6.0}] * 3


# ── the policy's own threads ─────────────────────────────────────────────────────────────────────────────────────────

def _threads_spoil(values):
    """Each of `values`' items written into by a thread of its own, all at once."""
    def parts(value):
        if isinstance(value, dict):
            value = value.values()
        return [part for item in value for part in parts(item)] if isinstance(value, (list, tuple)) \
            or not isinstance(value, (np.ndarray, bytes, np.generic, str, int, float, type(None))) else [value]

    found = [part for part in parts(values) if isinstance(part, (np.ndarray, bytes, np.generic))]
    assert len(found) > 1
    _at_once(*[lambda part=part: spoil(part) for part in found])


def test_a_policy_that_works_on_what_it_is_handed_on_threads_of_its_own_changes_nothing_kept():
    """One act, a batch as a list and stacked, and a function's through serve()'s own call."""
    from sequence_ai.engine.serve import App

    class One:
        def infer(self, obs):
            got = seen(obs)
            _threads_spoil(obs)
            return got

    class Lists:
        def infer(self, observations):
            got = [seen(obs) for obs in observations]
            _threads_spoil(observations)
            return got

    class Stacked:
        def infer(self, obs):
            got = seen(obs)
            _threads_spoil(obs)
            return [{"got": got} for _ in obs["state"]]

    frames = {"e1": frame(1), "e2": frame(2)}
    was = seen(frames)
    for adapter, batched in ((_adapter(One), False), (_adapter(Lists, concurrent=([1, 2], False)), True),
                             (_adapter(Stacked, concurrent=([1, 2], True)), True)):
        for episode, value in frames.items():
            adapter.observe(value, episode_id=episode, seq=0)
        first = _batch(adapter, "e1", "e2") if batched else [adapter.infer(episode_id=e) for e in frames]
        again = _batch(adapter, "e1", "e2") if batched else [adapter.infer(episode_id=e) for e in frames]
        assert again == first and not any(isinstance(one, batcher.Failed) for one in first)
        if adapter._inst.__class__ is not Stacked:
            assert first == list(was.values())
    app = App(lambda items: [One().infer(obs) for obs in items], batch=[1, 2])
    for _ in range(2):
        assert [output for output, _ in app._call(list(frames.values()))] == list(was.values())
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for got in pool.map(lambda _: app._call(list(frames.values())), range(8)):
            assert [output for output, _ in got] == list(was.values())
    assert seen(frames) == was
