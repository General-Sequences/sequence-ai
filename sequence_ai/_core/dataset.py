"""
A robot's steps as a dataset: LeRobot v3.0, or every field kept as it was (JSON lines). What `sequence data export`
writes from recordings of your own: the files a policy server of your own's recorder saved
(sequence_ai.network.record.save).

In one sentence: each recording is read through an item at a time, for where in it each step its robots observed is,
what each act answered from which step, each label and each instruction -> its episodes, in the order they began, are
read again a step at a time into a dataset's writer (engine/lerobot_writer.py): a frame for every step observed, each
camera its video, the action the one its acts' answers give that step.
WHY read twice: what columns a dataset has, its rate, and whether any episode is labelled are known only at the
recordings' end, and a day of a robot's pictures is more than a machine's memory.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from sequence_ai._core import msgpack_io, recorder, which
from sequence_ai.engine.lerobot_check import _reading
from sequence_ai.engine.lerobot_writer import VERSION as LEROBOT_VERSION
from sequence_ai.engine.lerobot_writer import Writer, _column_names, _cut, _dotted, _items, _kind, _parquet, instruction
from sequence_ai.errors import InvalidRequest

_ACTION_KEYS = ("actions", "action", "rows", "chunk")
_PARTS = ("data/chunk-*", "videos/*/chunk-*", "meta/episodes/chunk-*")
_NO_RECORDING = "it is no recording"



class _Episode:
    """An episode: when and where each step it observed is, what its acts answered, and what was said of it."""

    def __init__(self) -> None:
        self.steps: dict = {}
        self.acts: list = []
        self.by: list = []
        self.asked = ""
        self.said: Optional[tuple] = None
        self.label: Optional[dict] = None
        self.state: Optional[dict] = None


class _Held:
    """What recordings hold, gathered an item at a time: their episodes, and an observation with every item that one of
    theirs has."""

    def __init__(self) -> None:
        self.episodes: dict = defaultdict(_Episode)
        self.like: Any = None
        self._sizes: dict = {}

    def observed(self, episode: str, step: Any, at: float, observation: Any, place: Any) -> None:
        if not isinstance(step, int):
            return
        held = self.episodes[episode]
        if step not in held.steps or at >= held.steps[step][0]:
            sizes = frozenset((keys, _kind(picture)[1]) for keys, picture in _pictures(observation))
            held.steps[step] = at, place, self._sizes.setdefault(sizes, sizes)
        _, text = instruction(observation)
        if text and (held.said is None or step < held.said[0]):
            held.said = step, text
        self.like = _merged(self.like, observation)

    def answered(self, episode: str, step: Any, at: float, outputs: Any, inputs: Any = None, by: Any = None) -> None:
        held, rows = self.episodes[episode], _rows_of(outputs)
        held.by.append((int(step or 0), at, which.read(by)))
        if rows is not None:
            held.acts.append((max(int(step or 0) - 1, 0), at, rows))
        held.asked = held.asked or (inputs.strip() if isinstance(inputs, str) else instruction(inputs)[1] or "")


def _merged(like: Any, value: Any) -> Any:
    """`like`, an observation, with each item of `value`, another, that it does not hold."""
    if isinstance(like, dict) and isinstance(value, dict) and "__seq__" not in like and "__seq__" not in value:
        for k, v in value.items():
            like[k] = _merged(like.get(k), v)
        return like
    if isinstance(like, list) and isinstance(value, list) and not all(isinstance(v, (int, float)) for v in like):
        return [_merged(a, b) for a, b in zip(like, value)] + like[len(value):] + value[len(like):]
    if isinstance(like, (str, list)):
        return like if (like.strip() if isinstance(like, str) else like) else value
    if like is None or getattr(like, "size", 1) == 0:
        return value

    return value if _is_one(like, "b") and _is_one(value, "uif") else like


def _is_one(value: Any, kinds: str) -> bool:
    """Whether `value` is one number, or bool, of a numpy type of `kinds`."""
    import numpy as np

    return isinstance(value, (bool, int, float, np.generic, np.ndarray)) and np.asarray(value).dtype.kind in kinds \
        and np.size(value) == 1 and np.ndim(value) < 2


def _rows_of(outputs: Any) -> Any:
    """The rows of an act function's answer, (rows, numbers): an array of rows, one row, or the one of those a map holds
    - its actions, action, rows or chunk, or its only array. None for an answer that is no rows of numbers."""
    import numpy as np

    if isinstance(outputs, dict):
        for key in _ACTION_KEYS:
            if key in outputs:
                return _rows_of(outputs[key])
        arrays = [rows for rows in map(_rows_of, outputs.values()) if rows is not None]
        return arrays[0] if len(arrays) == 1 else None
    if outputs is None or isinstance(outputs, (str, bytes)):
        return None
    try:
        a = np.asarray(outputs, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a.reshape(-1, a.shape[-1]) if a.ndim in (1, 2) and a.size else None



def write_steps(episodes: dict[str, list[dict]], labels: dict[str, dict], out: str, *,
                hz: float | None = None) -> dict:
    """Episodes held as rows, {its id: its rows}, as a LeRobot v3.0 dataset in the folder `out`: a frame for every step
    observed, in step order. A row is {"kind": "observe", "step", "ts", "observation"}; {"kind": "act", "step", "ts",
    "outputs"}, with "inputs" where it carried any; or {"kind": "state", "state", "skipped"}, what a policy kept at its
    episode's end, which goes to meta/episode_states.jsonl. `labels`: {its id: {"success", "notes"}}.

    Its fps is `hz`, else the pace its robots observed at, which meta/capture.json holds either way. Answers what was
    written: "episodes", "frames", "labelled", "states", "fps", "fps_from" ("declared", "observed" or "default"),
    "action_dim", 0 where no act answered, "left_out", what a dataset cannot hold, in words, "repeated", {a camera: at
    how many steps it sent no picture, and shows another of its own}, and "renamed", {a camera whose key is too long for
    a file's name: its column}."""
    held = _Held()
    for episode, rows in episodes.items():
        for row in rows:
            kind, at = row.get("kind"), float(row.get("ts") or 0.0)
            if kind == "observe":
                held.observed(episode, row.get("step"), at, _untagged(row.get("observation")), row)
            elif kind == "act":
                held.answered(episode, row.get("step"), at, _untagged(row.get("outputs")), _untagged(row.get("inputs")),
                              row.get("by"))
            elif kind == "state":
                held.episodes[episode].state = row
    for episode, label in labels.items():
        held.episodes[episode].label = label
    return _write(held, lambda row: _untagged(row.get("observation")), Path(out), hz)


def _write(held: _Held, load: Callable, out: Path, hz: Optional[float]) -> dict:
    """The dataset of what is `held`, each observation as `load` reads it again by its place: in `out` once all of it is
    written, and nothing of it there before."""
    import numpy as np

    takes, paces = {}, []
    for name, take in held.episodes.items():
        if take.steps:
            take.steps = dict(sorted(take.steps.items()))
            take.acts.sort(key=lambda act: act[:2])
            takes[name], times = take, [at for at, *_ in take.steps.values()]
            if times[-1] > times[0]:
                paces.append((len(times) - 1) / (times[-1] - times[0]))
    observed = round(sum(paces) / len(paces), 1) if paces else None
    fps = float(hz) if hz else (observed or 10.0)
    width = next((take.acts[0][2].shape[1] for take in takes.values() if take.acts), 0)
    silent = [name for name, take in takes.items() if width and not take.acts]
    order = sorted((name for name in takes if name not in silent),
                   key=lambda name: next(iter(takes[name].steps.values()))[0])
    sizes, unlike = _sizes({name: takes[name] for name in order})
    order = [name for name in order if name not in unlike]
    labelled = any(takes[name].label is not None for name in order)
    _replaceable(out, held.episodes)
    cut, states, written, repeated = 0, [], [], Counter()
    for keys, size in sizes.items():
        held.like = _put(held.like, keys, np.zeros(size, np.uint8))
    kinds = {keys: _kind(value) for keys, value in _items(held.like)}
    cameras = {keys: name for keys, name in _column_names(kinds).items() if kinds[keys][0] == "video"}
    beside = next(p for p in (out, *out.absolute().parents) if p.is_dir())
    with tempfile.TemporaryDirectory(prefix=".export-", dir=beside) as aside:
        with Writer(Path(aside) / "dataset", fps=fps, like=held.like) as writer:
            for name in order:
                frames = _add(writer, name, takes[name], load, labelled, cameras, repeated)
                cut += len(takes[name].steps) - frames
                if not frames:
                    continue
                if takes[name].state:
                    states.append({"episode_index": len(written), "episode_id": name,
                                   "state": takes[name].state.get("state"),
                                   "skipped": takes[name].state.get("skipped") or []})
                written.append(name)
        if not written:
            raise InvalidRequest("the recordings hold no keyframe of their robots' video, which its other frames are "
                                 "decoded from: record from before an episode begins")
        if states:
            (writer.folder / "meta" / "episode_states.jsonl").write_text("".join(json.dumps(s) + "\n" for s in states))
        _replace(out, writer.folder)
    left_out = []
    if cut:
        left_out.append(f"{cut} step(s) with a picture that is decoded from video the recordings do not hold")
    if silent:
        left_out.append(f"{len(silent)} episode(s) that no act answered: {_first_of(silent)}")
    if unlike:
        left_out.append(f"{len(unlike)} episode(s) with a camera at another size than in most: "
                        + _first_of([f"{name} ({how})" for name, how in unlike.items()]))
    return {"episodes": len(written), "frames": writer.frames,
            "labelled": sum(takes[name].label is not None for name in written), "states": len(states), "fps": fps,
            "fps_from": "declared" if hz else "observed" if observed is not None else "default", "action_dim": width,
            "left_out": left_out, "repeated": {_dotted(keys): n for keys, n in repeated.items()},
            "renamed": {_dotted(keys): _cut(name) for keys, name in cameras.items() if _cut(name) != name}}


def _first_of(named: list) -> str:
    return ", ".join(named[:5]) + (f" and {len(named) - 5} more" if len(named) > 5 else "")


def _sizes(takes: dict) -> tuple[dict, dict]:
    """The size of each camera, {its keys: (height, width, 3)}, as most of the episodes that have each at one size have
    them; and {episode: a camera of it and its size}, of each that has one at another."""
    sizes = {name: frozenset().union(*{size for *_, size in take.steps.values()}) for name, take in takes.items()}
    whole = Counter(held for held in sizes.values() if len(dict(held)) == len(held))
    if not whole:
        return {}, {}
    most = dict(whole.most_common(1)[0][0])
    unlike = {}
    for name, held in sizes.items():
        other = sorted(f"{_dotted(keys)} {size[0]}x{size[1]}" for keys, size in held if most.get(keys, size) != size)
        if other:
            unlike[name] = other[0]
    return most, unlike


def _add(out: Writer, name: str, take: _Episode, load: Callable, labelled: bool, cameras: Iterable,
         repeated: Counter) -> int:
    """One episode added to a dataset: how many frames of it, 0 where none of its pictures can be seen."""
    starts, won = [start for start, _, _ in take.acts], bool(take.label and take.label.get("success"))
    steps, frames = _shown(take, load, cameras, repeated), 0
    after = next(steps, None)
    while after is not None:
        (step, at, observation), after = after, next(steps, None)
        action = None
        if take.acts:


            start, _, rows = take.acts[max(bisect_right(starts, step) - 1, 0)]
            action = rows[min(max(step - start, 0), len(rows) - 1)]
        task = instruction(observation)[1] or (None if frames else take.asked or (take.said or (0, None))[1])
        try:
            out.add(observation, action, at=at, task=task,
                    **({"next.success": won and after is None} if labelled else {}))
        except InvalidRequest as unlike:
            raise InvalidRequest(f"episode {name}, step {step}: {unlike.message}",
                                 hint="--format jsonl keeps every step as it was sent") from None
        frames += 1
    if frames:
        said = take.label is not None
        out.end_episode(won if said else None, episode_id=name, notes=(take.label.get("notes") or "") if said else None,
                        **which.row(by for _, _, by in sorted(take.by, key=lambda act: act[:2])))
    return frames


def _shown(take: _Episode, load: Callable, cameras: Iterable, repeated: Counter) -> Iterator[tuple]:
    """(step, when, its observation) for each step of an episode whose pictures can be seen, its robot's video as the
    dataset takes it. A video holds a picture at every step: one of the `cameras` that sent none at a step shows the one
    before it there, or the first it sent where there was none yet, and `repeated` counts them."""
    streams: dict = defaultdict(_Stream)
    last: dict = {}
    for step, (at, place, _) in take.steps.items():
        observation = load(place)
        came = dict(_pictures(observation))

        for keys, picture in came.items():
            if isinstance(picture, dict):
                streams[keys].take(picture)

        if any(stream.lost and isinstance(came.get(keys, {}), dict) for keys, stream in streams.items()):
            continue
        observation = _given(observation, streams)
        for keys in cameras:
            sent = _picture(observation, keys)
            if sent is None:
                sent = streams[keys].again() if keys in streams else None
                sent = last.get(keys) if sent is None else sent
                sent = _first(take, load, keys, step) if sent is None else sent
                if sent is None:
                    continue
                observation = _put(observation, keys, sent)
                repeated[keys] += 1
            last[keys] = None if isinstance(sent, dict) else sent
        yield step, at, observation


def _picture(observation: Any, keys: tuple) -> Any:
    """What an observation holds under `keys`, None for nothing that a dataset has a column for."""
    for key in keys:
        try:
            observation = observation[key]
        except (KeyError, IndexError, TypeError):
            return None
    return next((value for _, value in _items(observation)), None)


def _first(take: _Episode, load: Callable, keys: tuple, after: int) -> Any:
    """The first picture a camera sent in an episode, `after` a step; None where it sent none."""
    from sequence_ai._core.marked_observe import _codec

    for step, (_, place, _) in take.steps.items():
        sent = _picture(load(place), keys) if step > after else None
        if isinstance(sent, dict):
            sent = _codec().decode(sent, _codec().Streams()) if sent["kf"] else None
        if sent is not None:
            return sent
    return None


def _put(observation: Any, keys: tuple, picture: Any) -> Any:
    """An observation with a picture under `keys`, beside what it holds."""
    if not keys:
        return picture
    key, *rest = keys
    if isinstance(observation, list) and isinstance(key, int):
        out: Any = observation + [None] * (key + 1 - len(observation))
    else:
        out = dict(observation) if isinstance(observation, dict) else {}
    under = out[key] if isinstance(out, list) else out.get(key)
    out[key] = _put(under, tuple(rest), picture)
    return out


class _Stream:
    """A camera's video as its robot encoded it, a frame at a time as they were sent. Each goes into the dataset as it
    is; where the frame it is decoded from did not, the picture it shows does."""

    def __init__(self) -> None:
        self._run: list = []
        self._seen, self._decoder = 0, None
        self._shows: Any = None
        self._last: Optional[int] = None

    def take(self, frame: dict) -> None:
        """The next frame."""
        if frame["kf"]:
            self._run, self._seen, self._decoder = [frame], 0, None
        elif self._run and int(frame["n"]) == int(self._run[-1]["n"]) + 1:
            self._run.append(frame)
        else:
            self._run = []

    @property
    def lost(self) -> bool:
        """Whether nothing that was sent decodes the last frame."""
        return not self._run

    def given(self) -> Any:
        """The last frame, as the dataset takes it."""
        frame = self._run[-1]
        if frame["kf"] or int(frame["n"]) - 1 == self._last:
            self._last = int(frame["n"])
            return frame
        return self.again()

    def again(self) -> Any:
        """What the last frame shows, for a step with none of its own: the next frame does not go in as it is."""
        from sequence_ai._core.marked_observe import _codec

        self._last, marked = None, _codec()
        self._decoder = self._decoder or marked.Streams()
        for sent in self._run[self._seen:]:
            self._shows = marked.decode(sent, self._decoder)
        self._seen = len(self._run)
        return self._shows


def _is_video(value: dict) -> bool:
    return "__seq__" in value and value.get("codec") == "h264"


def _pictures(value: Any, keys: tuple = ()) -> Iterator[tuple]:
    """(its keys, the picture) for each picture of an observation: a frame of a robot's video, or an array."""
    if isinstance(value, dict) and _is_video(value) or getattr(value, "ndim", 0) == 3 and _kind(value)[0] == "video":
        yield keys, value
    elif isinstance(value, (dict, list)):
        for k, v in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _pictures(v, (*keys, k))


def _given(value: Any, streams: dict, keys: tuple = ()) -> Any:
    """An observation with each frame of its robot's video as the dataset takes it."""
    if isinstance(value, dict):
        return streams[keys].given() if _is_video(value) else \
            {k: _given(v, streams, (*keys, k)) for k, v in value.items()}
    return [_given(v, streams, (*keys, i)) for i, v in enumerate(value)] if isinstance(value, list) else value



def _replaceable(out: Path, episodes: dict) -> None:
    """InvalidRequest for what is in `out` and not this export's to write over: a dataset written another way, one with
    a label given to it since, which its recordings do not hold, or a part of one."""
    if not (out / "meta" / "info.json").is_file():
        if any(folder for part in _PARTS for folder in out.glob(part)):
            raise InvalidRequest(f"{out} holds part of a dataset, as an export that was stopped leaves one: delete it, "
                                 "or name another folder")
        return
    _, pq = _parquet()
    files = sorted((out / "meta" / "episodes").glob("*/*.parquet"))
    if not files or any("episode_id" not in pq.read_schema(path).names for path in files):
        raise InvalidRequest(f"{out} holds a dataset that was not exported from recordings: name another folder")
    won = set()
    with _reading(out / "data"):
        for path in sorted((out / "data").glob("*/*.parquet")):
            if "next.success" in pq.read_schema(path).names:
                frames = pq.read_table(path, columns=["episode_index", "next.success"])
                won.update(frames.filter(frames["next.success"])["episode_index"].to_pylist())
    for path in files:
        for row in pq.read_table(path, columns=["episode_index", "episode_id", "success", "notes"]).to_pylist():
            name, given = row["episode_id"], row["success"]

            wrote = None if row["notes"] is None else row["episode_index"] in won
            label = episodes[name].label if name in episodes else None
            if given not in (None, wrote, label and bool(label.get("success"))):
                raise InvalidRequest(f"{out} holds a label its recordings do not, episode {name}'s, which writing over "
                                     "it would lose: name another folder")


def _replace(out: Path, new: Path) -> None:
    """The dataset in `new` moved to `out`, in the place of the one an export wrote there before; what else `out` holds
    stays."""
    info = out / "meta" / "info.json"
    if info.is_file():
        info.unlink()
        (out / "meta" / "episode_states.jsonl").unlink(missing_ok=True)
        for part in _PARTS:
            for folder in out.glob(part):
                shutil.rmtree(folder)
    for path in sorted((p for p in new.rglob("*") if p.is_file()), key=lambda p: p.name == info.name):
        at = out / path.relative_to(new)
        at.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, at)



def recordings(paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """Each recording a path names, and what is left out, in words: a file as it is; a folder's in name order, which are
    its .msgpack files, or where none of those is one, the files that begin as one does."""
    out, left_out, paths = [], [], list(paths)
    for path in paths:
        if os.path.isdir(path):
            files = [p for p in (os.path.join(path, name) for name in sorted(os.listdir(path)))
                     if os.path.isfile(p) and not os.path.basename(p).startswith(".")]
            unlike, named = {p: _unlike(p) for p in files}, {p for p in files if p.endswith(".msgpack")}
            begun = [p for p in files if not unlike[p]]
            found = [p for p in begun if p in named]
            others = [p for p in begun if p not in named] if found else []
            if others:
                left_out.append(f"{_first_of(others)}: a folder's recordings are its .msgpack files, where it has any")
            left_out += [f"{p}: {why}" for p, why in unlike.items()
                         if why and (p in named or not found and why != _NO_RECORDING)]
            out += found or begun
        elif not os.path.isfile(path):
            raise InvalidRequest(f"{path}: no such file or folder")
        elif os.path.getsize(path) and _unlike(path):
            raise InvalidRequest(f"{path}: {_unlike(path)}: a recording is a file a recorder saved "
                                 "(sequence_ai.network.record.save)")
        else:
            out.append(path)
    if not out:
        raise InvalidRequest(f"no recording in {', '.join(paths)}: a recording is a file a recorder saved "
                             "(sequence_ai.network.record.save)", hint=_hint(left_out))
    return out, left_out


def _unlike(path: str) -> str:
    """Why the file at `path` is no recording, empty for one."""
    try:
        return "" if recorder.begins(path) else _NO_RECORDING
    except OSError as exc:
        return f"it cannot be read ({exc.strerror})"


def _hint(left_out: list) -> Optional[str]:
    return "left out " + "; ".join(left_out) if left_out else None


def _placed(path: str, left_out: list) -> Iterator[tuple]:
    """recorder.placed(path), as far as the recording reads: what is after that goes to `left_out`, in words."""
    end = 0
    try:
        for offset, size, item in recorder.placed(path):
            yield offset, size, item
            end = offset + size
    except msgpack_io.MsgpackError:
        whole = os.path.getsize(path)
        left_out.append(f"the last {whole - end:,} of {path}'s {whole:,} bytes, which are no whole item: its recorder "
                        "was stopped, or the file is damaged")


def _read(files: list[str], left_out: list) -> _Held:
    """What the recordings `files` hold, each observation's place (its file, its item's place in it, which of the item's
    it is). A policy server's recorder (engine.recorder) writes each observation and each act as it came, under "t"; an
    older recording, under "kind", each act ("step") with the observations sent since the one before it, and an
    episode's end with those after its last act. What of a file does not read goes to `left_out`."""
    held = _Held()
    for path in files:
        for offset, size, item in _placed(path, left_out):
            kind, episode, at = item.get("kind") or item.get("t"), item.get("episode"), float(item.get("at") or 0.0)
            if not isinstance(episode, str) or not episode:
                continue
            if kind == "label":
                held.episodes[episode].label = {"success": item.get("success"), "notes": item.get("notes")}
            elif kind == "observe":
                held.observed(episode, item.get("step"), at, item.get("observation"), (path, offset, size, None))
            elif kind in ("step", "end"):
                for i, pair in enumerate(item.get("observations") or ()):
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        held.observed(episode, pair[0], at, pair[1], (path, offset, size, i))
            if kind in ("act", "step") and item.get("action") is not None:
                held.answered(episode, item.get("step"), at, item["action"], by=item.get("by"))
    return held


class _Observations:
    """The observations of recordings, read again by their places."""

    def __init__(self) -> None:
        self._file: Any = None
        self._at: tuple = ()
        self._item: dict = {}

    def __call__(self, place: tuple) -> Any:
        *at, i = place
        if tuple(at) != self._at:
            if self._at[:1] != (at[0],):
                self.close()
                self._file = open(at[0], "rb")
            self._at, self._item = tuple(at), recorder.item_at(self._file, *at[1:])
        return self._item["observation"] if i is None else self._item["observations"][i][1]

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


def export(paths: Iterable[str], out: str, *, fmt: str = "lerobot", fps: float | None = None, echo: Any = None) -> dict:
    """`sequence data export`: the recordings `paths` name as a LeRobot v3.0 dataset in `out`, at `fps` - unset, the
    pace its robots observed at - or (fmt "jsonl") every item of each as a line of JSON, its arrays and bytes in the
    tagged form JSON carries them in (_tagged), a file a recording."""
    echo = echo or print
    files, left_out = recordings(paths)
    if fmt == "jsonl":
        lost: list = []
        if not any(True for path in files for _ in _placed(path, lost)):
            raise InvalidRequest(f"nothing in {len(files)} recording(s), so there is no line to write: record while a "
                                 "robot runs, connected to the server", hint=_hint(left_out + lost))
        os.makedirs(out, exist_ok=True)
        lines = 0
        for path in files:
            dest = os.path.join(out, os.path.splitext(os.path.basename(path))[0] + ".jsonl")
            with open(dest, "w") as f:
                for _, _, item in _placed(path, left_out):
                    f.write(json.dumps(_tagged(item)) + "\n")
                    lines += 1
        echo(f"wrote {len(files)} file(s), {lines} line(s), to {out}")
        for left in left_out:
            echo(f"left out {left}")
        return {"files": len(files), "lines": lines}
    if fmt != "lerobot":
        raise InvalidRequest(f"--format is lerobot or jsonl, not {fmt!r}")
    held, observations = _read(files, left_out), _Observations()
    if not any(take.steps for take in held.episodes.values()):
        raise InvalidRequest(f"no observation in {len(files)} recording(s), so there is no dataset to write: record "
                             "while a robot runs, connected to the server", hint=_hint(left_out))
    try:
        summary = _write(held, observations, Path(out), fps)
    finally:
        observations.close()
    echo(f"wrote a LeRobot {LEROBOT_VERSION} dataset to {out}: {summary['episodes']} episode(s), "
         f"{summary['frames']} frame(s), {summary['labelled']} labelled, at {summary['fps']:g} fps"
         + (" - the pace its robots observed at" if summary["fps_from"] == "observed" else ""))
    if not summary["action_dim"]:
        echo("no act answered any of its steps: it has no action column")
    for camera, n in summary["repeated"].items():
        echo(f"{camera} sent no picture at {n} of {summary['frames']} steps: each shows the one before it, or the "
             "first one where there was none yet")
    for key, column in summary["renamed"].items():
        echo(f"{key[:40]}... is too long a key for a file's name: it is {column[:40]}...{column[-9:]} in the dataset")
    summary["left_out"] = left_out + summary["left_out"]
    for left in summary["left_out"]:
        echo(f"left out {left}")
    return summary


def _untagged(value: Any) -> Any:
    """A kept line's value as the robot sent it: {"__ndarray__", "dtype", "shape"} an array again, {"__bytes__"} bytes
    (the worker's capture writes them so, JSON carrying neither)."""
    if isinstance(value, dict):
        if "__ndarray__" in value:
            import numpy as np

            raw = base64.b64decode(value["__ndarray__"])
            return np.frombuffer(raw, np.dtype(value["dtype"])).reshape(value.get("shape") or [-1]).copy()
        if "__bytes__" in value:
            return base64.b64decode(value["__bytes__"])
        return {k: _untagged(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_untagged(v) for v in value]
    return value


def _tagged(value: Any) -> Any:
    """A recording's value as JSON carries it: an array {"__ndarray__", "dtype", "shape"}, bytes {"__bytes__"} -
    _untagged's forms, which a worker's capture writes."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _tagged(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tagged(v) for v in value]
    if isinstance(value, np.ndarray):
        return {"__ndarray__": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode(),
                "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode()}
    if isinstance(value, np.generic):
        return value.item()
    return value
