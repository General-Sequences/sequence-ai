# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What each argument of a loss is handed (engine/handed.py): the observation, what the engine makes of a batch, and the
columns that the dataset's owner added to it, by their names.

    python -m pytest -q tests/engine/test_handed.py
"""
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("av")
pytest.importorskip("safetensors")
pytest.importorskip("sequence_ai.base")

from sequence_ai._core.dataset import write_steps  # noqa: E402
from sequence_ai.engine import lerobot as reader  # noqa: E402
from sequence_ai.engine import train  # noqa: E402
from sequence_ai.engine.handed import by_key, hand  # noqa: E402
from sequence_ai.engine.lerobot import Episodes, Together  # noqa: E402
from sequence_ai.engine.stack import stack  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine._openpi_dataset import TOTAL as OPENPI  # noqa: E402
from tests.engine._openpi_dataset import written  # noqa: E402
from tests.engine._without import without  # noqa: E402
from tests.engine.test_lerobot import LENGTHS, TOTAL, add, lerobot  # noqa: E402

ADVANTAGE = np.linspace(-1, 1, TOTAL)                                   # 64 bits, as pandas and numpy work one out
REWARD, STAGE = np.arange(TOTAL, dtype=np.float32) / 8, np.arange(TOTAL, dtype=np.int32) % 4
GOAL = np.random.default_rng(0).normal(size=(TOTAL, 3)).astype(np.float32)
COLUMNS = {"advantage": ADVANTAGE, "next.reward": REWARD, "goal": GOAL, "stage": STAGE, "held": STAGE > 1,
           "alone": REWARD[:, None], "next.quality": REWARD, "info.quality": REWARD,
           "heat": np.zeros((TOTAL, 40, 30), np.float32), "next.advantage": REWARD}


def said_to_hold(folder, **columns):
    """The dataset in `folder`, its meta/info.json with `columns` more, {name: dtype}, or None for one left out."""
    path = folder / "meta/info.json"
    info = json.loads(path.read_text())
    for name, dtype in columns.items():
        name = name.replace("__", ".")
        info["features"][name] = {"dtype": dtype, "shape": [1], "names": None}
        if dtype is None:
            del info["features"][name]
    path.write_text(json.dumps(info))
    return folder


@pytest.fixture(scope="module")
def ours(tmp_path_factory):
    """A dataset with columns of its owner's, and one of words and one of pictures among them."""
    folder = add(lerobot(tmp_path_factory.mktemp("handed") / "d", "v3.0"), COLUMNS)
    return said_to_hold(folder, note="string", next__picture="video")


@pytest.fixture(scope="module")
def sent(tmp_path_factory):
    """What a robot sent: a `reward` of its own among it, beside the column of rewards that was added since."""
    rows = []
    for step in range(9):
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20, "observation": {
                      "state": np.full(2, step, np.float32), "reward": 0.5 * step, "prompt": "fold"}},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    folder = tmp_path_factory.mktemp("sent") / "d"
    write_steps({"e": rows}, {}, str(folder), hz=20)
    return add(folder, {"next.reward": np.arange(9.0) + 100, "advantage": np.arange(9.0)})


def of(folder, **how):
    return Episodes(folder, **{"hz": 20, "horizon": 3, **how})


def handed(signature, data, named=None):
    """What Policy.loss is handed of `data`, written with the arguments of `signature`."""
    held = {}
    exec(f"def loss{signature}: ...", held)
    return hand(list(inspect.signature(held["loss"]).parameters.values())[1:], "Policy.loss", data, named)


# ── which argument is what ────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("signature, columns", [
    ("(self, obs, actions)", ()),
    ("(self, obs, actions, mask, success, intervention)", ()),
    ("(self, obs, actions, mask, advantage)", ("advantage",)),
    ("(self, obs, actions, reward)", ("reward",)),                              # next.reward
    ("(self, obs, advantage, *, actions, stage, goal)", ("advantage", "stage", "goal")),
    ("(self, obs, *, actions, advantage)", ("advantage",)),
    ("(self, obs=None, *, actions, advantage)", ("advantage",)),
    ("(self, *args, actions, advantage)", ("advantage",)),
    ("(self, advantage, actions)", ()),                                         # the first is the observation
    ("(self, reward, actions, advantage)", ("advantage",)),
    ("(self, state, actions)", ()),
    ("(self, obs, actions, advantage=None)", ()),                               # what a loss had before there were any
    ("(self, obs, actions, weight=1.0)", ()),
    ("(self, obs, actions, weight=1.0, *, reward, advantage=None)", ("reward",)),
    ("(self, obs, actions, quality=None, note=None, heat=None)", ()),           # nor is one that could not be handed
    ("(self, obs, actions, state=None, top=None)", ()),                         # the observation holds them
    ("(self, obs, **given)", ()),
    ("(self, obs, actions, advantage, **given)", ("advantage",)),
], ids=str)
def test_an_argument_is_the_column_of_its_name(ours, signature, columns):
    takes = handed(signature, of(ours))
    assert (tuple(takes.columns), takes.by_name) == (columns, None)
    # by its very name, whatever other column ends in it
    assert all(found == (("next.reward",) if name == "reward" else (name,)) for name, found in takes.columns.items())


@pytest.mark.parametrize("signature, names, columns", [
    ("(self, state, reward, prompt, actions)", ("state", "reward", "prompt"), ()),
    ("(self, state, reward, prompt, actions, advantage)", ("state", "reward", "prompt"), ("advantage",)),
    ("(self, actions, advantage, state, reward, prompt)", ("state", "reward", "prompt"), ("advantage",)),
    ("(self, state, prompt, actions, reward=None)", ("state", "prompt", "reward"), ()),
    ("(self, state, prompt, actions, advantage, **rest)", ("state", "prompt"), ("advantage",)),
    ("(self, state, prompt, actions, advantage=None, **rest)", ("state", "prompt", "advantage"), ()),
    ("(self, state, prompt, actions, weight=1.0, **rest)", ("state", "prompt", "weight"), ()),
    ("(self, state, actions, advantage)", None, ("advantage",)),                # one left is the observation whole
    ("(self, obs, actions, reward=None)", None, ()),
    ("(self, obs, actions, frame_index, timestamp=None)", None, ("frame_index",)),
    ("(self, *rest, state, reward, prompt, actions)", ("state", "reward", "prompt"), ()),
    ("(self, extra=None, *, state, reward, prompt, actions)", ("extra", "state", "reward", "prompt"), ()),
], ids=str)
def test_a_key_of_the_observation_comes_before_a_column(sent, signature, names, columns):
    takes = handed(signature, of(sent))
    assert (tuple(takes.columns), takes.by_name and takes.by_name.names) == (columns, names)


@pytest.mark.parametrize("signature, keys", [
    ("(self, state, reward, actions)", ["reward", "state"]),                    # it cannot read one
    ("(self, state, reward, actions, task=None)", ["reward", "state", "task"]),
    ("(self, state, reward, actions, **rest)", ["reward", "state", "task"]),
    ("(self, state, task, actions)", None),                                     # reward, which it does not take
], ids=str)
def test_a_task_that_is_untold_goes_to_a_loss_that_has_an_argument_for_it(tmp_path, signature, keys):
    """Beside one whose robot sent its task: key by key too, a loss that takes none learns from both."""
    def sent(name, **said):
        rows = []
        for step in range(4):
            rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20, "observation": {
                          "state": np.full(2, step, np.float32), "reward": 0.5 * step, **said}},
                     {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                      "outputs": {"actions": [[step, 0.5]]}}]
        write_steps({"e": rows}, {}, str(tmp_path / name), hz=20)
        return of(tmp_path / name)

    both = Together([sent("asked", task="fold"), sent("runs")])
    if keys is None:
        with pytest.raises(InvalidRequest, match="hold 'reward', which it takes no argument for"):
            handed(signature, both)
        return
    takes = handed(signature, both)
    for held in (both[0]["observation"], stack([both[i]["observation"] for i in (0, 7)])):
        args, by_name = by_key(takes.by_name, held, "Policy.loss")
        assert not args and sorted(by_name) == keys


@pytest.mark.parametrize("signature, says", [
    ("(self, obs, actions, weight)",
     "Policy.loss is handed the observation as obs, and takes weight, which is no column of ./demos (it has action, "
     "next.success, advantage, next.reward, goal, stage, held, alone, next.quality, info.quality and 4 more) and no "
     "key of the observation (observation.state, observation.images.top, task): write the column into the dataset, or "
     "give the argument a default"),
    ("(self, obs, actions, weight, height)", "and takes weight and height, which are no columns of ./demos (it has "),
    ("(self, obs, actions, observation_mask)",
     "write the column into the dataset, or give the argument a default; an observation_mask comes with "
     "@loss(observation_offsets=(-10, -5, 0))"),
    ("(self, obs, actions, state)", "takes state, which is no column of ./demos"),
    ("(self, advantage, obs, actions)", "is handed the observation as advantage, and takes obs, which is no column of"),
    ("(self, actions, obs, advantage)",
     "Policy.loss is handed the observation first, whole: write def loss(self, obs, actions, advantage)"),
    ("(self, *, obs, actions, advantage)",
     "Policy.loss is handed the observation first, whole: write def loss(self, obs, actions, advantage)"),
    ("(self, obs, actions, quality)",
     "Policy.loss takes quality, and ./demos has 2 columns of that name, next.quality and info.quality: write the one "
     "it is to be handed as a column named quality"),
    ("(self, obs, actions, note)", "Policy.loss takes note, and note of ./demos holds words: a loss is handed numbers"),
    ("(self, obs, actions, picture)",
     "Policy.loss takes picture, and next.picture of ./demos holds pictures: a loss is handed numbers"),
    ("(self, obs, actions, heat)", "Policy.loss takes heat, and heat of ./demos holds 1,200 numbers a frame: a loss is "
                                   "handed 1,024 at the most"),
], ids=str)
def test_an_argument_that_the_data_has_nothing_for_is_refused(ours, signature, says):
    with pytest.raises(InvalidRequest) as no:
        handed(signature, of(ours), ["./demos"])
    assert says in str(no.value), no.value


@pytest.mark.parametrize("signature, says", [
    ("(self, obs, actions, reward)",
     "Policy.loss takes reward, a key of the observation, beside obs, which is none: read it from the observation, "
     "obs['reward'], or take each of its keys by name (state, reward, prompt)"),
    ("(self, state, prompt, actions, advantage)",
     "Policy.loss takes its inputs by name (state, prompt), and these hold 'reward', which it takes no argument for - "
     "to take them whole, write def loss(self, obs, actions, advantage)"),
    ("(self, obs=None, *, actions, reward, advantage)", "takes reward, a key of the observation, beside obs, which is"),
    ("(self, *, actions, state, reward, words)",
     "Policy.loss takes words, which is no column of ./runs (it has action, next.done, observed_at, next.reward and "
     "advantage) and no key of the observation (state, reward, prompt): write the column into the dataset, or give the "
     "argument a default"),
    ("(self, actions, state, reward, words)", "Policy.loss takes words, which is no column of ./runs (it has action"),
    ("(self, observation, state, prompt, actions)",
     "takes state and prompt, keys of the observation, beside observation, which is none: read them from the "
     "observation, observation['state'], or take each of its keys by name (state, reward, prompt)"),
], ids=str)
def test_a_key_beside_the_whole_observation_is_refused(sent, signature, says):
    with pytest.raises(InvalidRequest) as no:
        handed(signature, of(sent), ["./runs"])
    assert says in str(no.value), no.value


def test_a_key_that_is_the_name_of_a_column_too_is_the_key_whatever_the_column_is_called(sent, tmp_path):
    shutil.copytree(sent, tmp_path / "d")
    with pytest.raises(InvalidRequest, match=r"or take each of its keys by name \(state, reward, prompt\)$"):
        handed("(self, obs, actions, reward)", of(add(tmp_path / "d", {"reward": np.arange(9.0)})))


def test_a_column_of_a_dataset_that_names_no_observation_is_told_from_what_its_robot_saw(tmp_path):
    """openpi's scripts name none: a number of another name is taken for what the robot saw, and is its key."""
    ones = np.ones(OPENPI, np.float32)
    more = {name: ("float32", ones) for name in ("advantage", "force", "next.weight")}
    data = of(written(tmp_path / "d", "libero", more=more), hz=10)
    assert handed("(self, obs, actions, weight)", data).columns == {"weight": ("next.weight",)}
    assert "advantage" in data.unread and list(handed("(self, obs, actions, advantage)", data).columns) == ["advantage"]
    by_name = handed("(self, image, wrist_image, state, task, actions, force, advantage)", data)
    assert list(by_name.columns) == ["advantage"] and "force" in by_name.by_name.names
    with pytest.raises(InvalidRequest) as no:
        handed("(self, obs, actions, force)", data, ["./libero"])
    assert str(no.value) == (
        "Policy.loss takes force, a key of the observation, beside obs, which is none: read it from the observation, "
        "obs['force'], or take each of its keys by name (state, force, image, wrist_image, task). Of ./libero, whose "
        "names do not say what its robot saw, a column of your own is told by the name next.force")


def test_a_column_beside_an_observation_that_is_one_array(tmp_path):
    rows = [{"kind": "observe", "episode_id": "e", "step": 0, "ts": 0, "observation": np.zeros(3, np.float32)},
            {"kind": "act", "episode_id": "e", "step": 1, "ts": 0.01, "outputs": {"actions": [[0.0, 0.5]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "d"), hz=20)
    data = of(tmp_path / "d")
    assert isinstance(data[0]["observation"], np.ndarray)
    assert handed("(self, obs, actions, frame_index, weight=1.0)", data) == ({"frame_index": ("frame_index",)}, None)
    with pytest.raises(InvalidRequest, match=r"takes state, which is no column of ./demos \(it has action, next.done "
                                             r"and observed_at\) and no key of the observation: write the column in"):
        handed("(self, obs, actions, state)", data, ["./demos"])


def unlisted(folder):
    """What is said of each column in the data files of `folder` that its meta/info.json does not list."""
    said = []
    for argument in ("advantage", "goal", "reward", "note"):
        with pytest.raises(InvalidRequest) as no:
            handed(f"(self, obs, actions, {argument})", of(folder), ["./demos"])
        said.append(str(no.value))
    return said


@pytest.mark.parametrize("pandas", ["as this machine has it", "not installed"])
def test_a_column_that_info_json_does_not_list_is_said_to_be_there(tmp_path, pandas):
    """Written into the data files alone, as pandas does."""
    more = {"advantage": ADVANTAGE, "goal": GOAL, "next.reward": REWARD}
    folder = add(lerobot(tmp_path / "d", "v3.0"), more)
    path = folder / "data/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(path).append_column("note", pa.array(["good"] * TOTAL)), path)
    said_to_hold(folder, advantage=None, goal=None, next__reward=None)
    said = unlisted(folder) if pandas != "not installed" else json.loads(without(
        "pandas", "import json, sys; from tests.engine.test_handed import unlisted; "
                  "print(json.dumps(unlisted(sys.argv[1])))", str(folder)))
    assert said == [f"./demos keeps a column {name} in its data files that its meta/info.json does not list: "
                    f'add "{name}": {{{says}, "names": null}} to its "features"' for name, says in (
                        ("advantage", '"dtype": "float64", "shape": [1]'), ("goal", '"dtype": "float32", "shape": [3]'),
                        ("next.reward", '"dtype": "float32", "shape": [1]'),
                        ("note", '"dtype": "string", "shape": [1]'))]


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_column_written_as_the_docs_write_one_is_read(tmp_path, monkeypatch, version):
    """And written again, in the place of what it was."""
    page = (Path(__file__).resolve().parents[2] / "docs/how-do-i-train-a-policy-on-my-own-data.md").read_text()
    _, uses, writes, *_ = page.partition("## A column you added")[2].split("```python\n")
    assert "mask, advantage)" in uses
    lerobot(tmp_path / "demos", version)
    monkeypatch.chdir(tmp_path)
    for times in (1, 2):
        exec(writes.partition("```")[0], {"advantages_user": lambda frames, by=times: [
            float(x) * by for (x,) in map(np.atleast_1d, frames["observation.state"].to_pylist())]})
        data = of(tmp_path / "demos")
        handed("(self, obs, actions, mask, advantage)", data)
        assert data.handed["advantage"].tolist() == [i * times for i in range(TOTAL)]


# ── what it is handed of it ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("hz", [20, 10])
def test_a_column_is_handed_along_the_steps_of_the_actions(tmp_path, version, hz):
    data = of(add(lerobot(tmp_path / "d", version), COLUMNS), hz=hz)
    assert "columns" not in data[3]
    handed("(self, obs, actions, advantage, reward, goal, stage, held, alone)", data)
    for i in range(TOTAL):
        example, last = data[i], (LENGTHS[0] if i < LENGTHS[0] else TOTAL) - 1
        at = np.minimum(i + np.arange(3) * 20 // hz, last)
        assert example["mask"].tolist() == [i + k * 20 // hz <= last for k in range(3)]
        for name, wanted in {"advantage": ADVANTAGE.astype(np.float32), "reward": REWARD, "goal": GOAL,
                             "stage": STAGE.astype(np.int64), "held": STAGE > 1, "alone": REWARD}.items():
            has = example["columns"][name]
            assert has.dtype == wanted.dtype and np.array_equal(has, wanted[at]), (name, i)
    assert list(example["columns"]) == ["advantage", "reward", "goal", "stage", "held", "alone"]


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("dtype, held", [("int64", int), ("bool", bool), ("float32", float)])
def test_a_frame_with_no_number_of_it(tmp_path, version, dtype, held):
    """Of whole numbers and yes and no there is none to hand on, and a fraction is nan."""
    folder = said_to_hold(lerobot(tmp_path / "d", version), advantage=dtype)
    first = 0
    for path in sorted((folder / "data").glob("*/*.parquet")):
        table = pq.read_table(path)
        values = [None if i in (4, 11) else held(i % 2) for i in range(first, first + len(table))]
        pq.write_table(table.append_column("advantage", pa.array(values)), path)
        first += len(values)
    takes, data = "(self, obs, actions, advantage)", of(folder)
    if dtype == "float32":
        handed(takes, data)
        assert np.flatnonzero(np.isnan(data.handed["advantage"])).tolist() == [4, 11]
    else:
        with pytest.raises(InvalidRequest, match="^./demos: advantage holds nothing at 2 of its frames, the first in "
                                                 "episode 0$"):
            handed(takes, data, ["./demos"])


def test_a_column_of_another_shape_than_info_json_says(tmp_path):
    folder = add(lerobot(tmp_path / "d", "v3.0"), {"goal": GOAL})
    said_to_hold(folder, goal="float32")                                # one number a frame, and it has three
    with pytest.raises(InvalidRequest, match=r"^./demos: goal is not the \[1\] numbers a frame that its meta/info.json "
                                             r"says$"):
        handed("(self, obs, actions, goal)", of(folder), ["./demos"])


def test_a_column_that_is_in_some_of_the_files_alone(tmp_path):
    """Of an episode each: written into those that somebody looked at."""
    folder = said_to_hold(lerobot(tmp_path / "d", "v2.1"), advantage="float32")
    path = folder / "data/chunk-000/episode_000001.parquet"
    pq.write_table(pq.read_table(path).append_column("advantage", pa.array(REWARD[:LENGTHS[1]])), path)
    with pytest.raises(InvalidRequest, match="^./demos: 1 of its 2 data files have no column advantage, "
                                             "data/chunk-000/episode_000000.parquet the first of them$"):
        handed("(self, obs, actions, advantage)", of(folder), ["./demos"])


def test_a_column_that_is_no_numbers_though_info_json_says_so(tmp_path):
    folder = said_to_hold(lerobot(tmp_path / "d", "v3.0"), advantage="float32")
    path = folder / "data/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(path).append_column("advantage", pa.array(["0.5"] * TOTAL)), path)
    with pytest.raises(InvalidRequest, match="^./demos: advantage holds no numbers, and its meta/info.json says fl"):
        handed("(self, obs, actions, advantage)", of(folder), ["./demos"])


def test_several_datasets_each_have_it(tmp_path):
    parts = [of(add(lerobot(tmp_path / name, "v3.0"), columns)) for name, columns in (
        ("a", {"reward": REWARD}), ("b", {"next.reward": REWARD + 100}), ("c", {}), ("d", {"reward": STAGE}),
        ("e", {"reward": GOAL}))]
    a, b, none, whole, three = parts
    takes, named = "(self, obs, actions, reward)", ["./a", "./b"]
    both = Together([a, b], named)
    assert handed(takes, both, named).columns == {"reward": ("reward", "next.reward")}      # each by its name there
    assert both[TOTAL + 1]["columns"]["reward"].tolist() == (REWARD[1:4] + 100).tolist()
    for other, says in ((none, "takes reward, which is no column of ./b (it has action and next.success)"),
                        (whole, "./a and ./b cannot be trained on together: they differ in reward (float32 and int64)"),
                        (three, "./a and ./b cannot be trained on together: they differ in reward (float32 and 3 "
                                "float32)")):
        with pytest.raises(InvalidRequest) as no:
            handed(takes, Together([a, other], named), named)
        assert says in str(no.value), no.value
    assert handed("(self, obs, actions, reward=None)", Together([a, none], named), named).columns == {}


# ── a run of it ───────────────────────────────────────────────────────────────────────────────────────────────────────
class Weighs:
    """A policy of one small layer whose loss keeps what it was handed."""

    def __init__(self):
        torch.manual_seed(0)
        self.model, self.handed = torch.nn.Linear(1, 2 * 3), []

    def off(self, obs, actions):
        return (self.model(torch.as_tensor(obs["observation.state"]) / TOTAL).view(-1, 3, 2) - actions / TOTAL).square()

    def loss(self, obs, actions, mask, advantage, stage, held, goal):
        self.handed.append((obs, actions, mask, {"advantage": advantage, "stage": stage, "held": held, "goal": goal}))
        return (self.off(obs, actions).mean(-1) * advantage.exp() * mask).mean()

    def by_reward(self, obs, actions, reward):
        return (self.off(obs, actions).mean(-1) * reward).mean()

    def as_it_was(self, obs, actions):
        return self.off(obs, actions).mean()

    def by_none(self, obs, actions, weight=1.0):
        return (self.off(obs, actions).mean(-1) * weight).mean()

    def optimizer(self, params):
        return torch.optim.AdamW(params, lr=1e-2)


def run(folder, out, policy=None, data=None, **how):
    said, policy = [], policy or Weighs()
    train.run(policy, data or of(folder), out=out, say=said.append, **{
        "loss": "loss", "optimizer": "optimizer", "steps": 6, "batch_size": 8, "threads": 0,
        "about": {"datasets": ["./demos"]}, **how})
    return policy, said


@pytest.mark.parametrize("threads", [0, 2])
def test_a_loss_is_handed_its_columns_as_tensors_of_the_same_steps(ours, tmp_path, threads):
    policy, said = run(ours, tmp_path / "out", threads=threads)
    assert "its loss is handed columns of the data: advantage; stage; held; goal" in said
    seen, wants = 0, {"advantage": ADVANTAGE.astype(np.float32), "stage": STAGE.astype(np.int64), "held": STAGE > 1,
                      "goal": GOAL}
    for obs, _, mask, columns in policy.handed:
        for name, wanted in wants.items():
            has = columns[name]
            assert isinstance(has, torch.Tensor) and has.shape == (8, 3, *wanted.shape[1:])
            assert has.numpy().dtype == wanted.dtype
            for row, first in enumerate(obs["observation.state"][:, 0].astype(int)):
                last = (LENGTHS[0] if first < LENGTHS[0] else TOTAL) - 1
                assert np.array_equal(has[row], wanted[np.minimum(first + np.arange(3), last)])
                seen += int((~mask[row]).sum())
    assert seen                                                         # some of them past an episode's end


def test_a_loss_by_the_names_of_an_observation_and_a_column(sent, tmp_path):
    class ByName(Weighs):
        def loss(self, state, reward, prompt, actions, advantage):
            assert reward.shape == (8,) and max(reward) < 100 and advantage.shape == (8, 3) and prompt == ["fold"] * 8
            return (self.model(torch.as_tensor(state[:, :1])).view(-1, 3, 2) * advantage[..., None]).mean()

    run(sent, tmp_path / "out", ByName())


def test_a_run_says_which_column_an_argument_is(ours, tmp_path):
    says = "its loss is handed columns of the data: "
    assert says + "reward, the column next.reward" in run(ours, tmp_path / "one", loss="by_reward")[1]
    named = ["./demos", "./runs"]
    runs = add(lerobot(tmp_path / "runs", "v3.0"), {"reward": REWARD})
    both = Together([of(ours), of(runs)], named)
    assert says + "reward, the column next.reward of ./demos and reward of ./runs" in run(
        None, tmp_path / "both", data=both, loss="by_reward", about={"datasets": named})[1]
    # and nothing of any other
    for name in ("as_it_was", "by_none"):
        assert [line.split(" ")[0] for line in run(ours, tmp_path / name, loss=name)[1]] == ["training", "step", "step"]


def test_a_column_with_nan_at_frames_it_is_handed_is_said(tmp_path):
    """What a loss makes of one is its own to say; without a word its run would end on a loss that is nan."""
    def held(nan):
        values = REWARD.copy()
        values[nan] = np.nan
        name = "-".join(map(str, nan))
        return add(lerobot(tmp_path / name, "v2.1", labels=[True, False]), {"next.reward": values})

    class Fills(Weighs):
        def by_reward(self, obs, actions, reward):
            return super().by_reward(obs, actions, torch.nan_to_num(reward))

    _, said = run(held([2, 8]), tmp_path / "out", Fills(), loss="by_reward")
    assert ("reward of ./demos is nan or infinite at 2 of the 9 frames a loss is handed, the first of them frame 2 of "
            "episode 0") in said
    # episode 1 is a failure, of which nothing is learned
    other = held([12])
    assert not any("is nan" in line for line in run(other, tmp_path / "other", loss="by_reward")[1])
    # and so is each of another dataset's
    failed = add(lerobot(tmp_path / "failed", "v3.0", labels=[False, False]), {"next.reward": REWARD, "goal": GOAL})
    both = Together([of(other), of(failed)], ["./demos", "./failed"])
    said = run(None, tmp_path / "both", data=both, loss="by_reward", about={"datasets": ["./demos", "./failed"]})[1]
    assert not any("is nan" in line for line in said) and any("columns of the data: reward, " in line for line in said)


def alike(one, other):
    """Whether two runs wrote the same weights, bit for bit."""
    from safetensors.torch import load_file

    a, b = (load_file(out / "trained.safetensors") for out in (one, other))
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("column", ["weight", "next.weight"])
def test_an_argument_with_a_default_keeps_it_whatever_column_there_is(tmp_path, column):
    """A loss had it before there were columns: its policy is trained as it was, and is told how to be handed one."""
    folder = add(lerobot(tmp_path / "d", "v3.0"), {column: REWARD, "next.reward": REWARD})
    said = [run(folder, tmp_path / name, loss=name)[1] for name in ("as_it_was", "by_none", "by_reward")]
    assert alike(tmp_path / "as_it_was", tmp_path / "by_none")
    assert not alike(tmp_path / "as_it_was", tmp_path / "by_reward")
    says = f"weight keeps its default: to hand the loss your column {column}, write the argument without one"
    assert [says in lines for lines in said] == [False, True, False]


def test_a_default_beside_a_key_of_the_observation_is_said_nothing_of(sent, tmp_path):
    class Weighed(Weighs):
        def off(self, obs, actions):
            return (self.model(torch.as_tensor(obs["state"])[:, :1]).view(-1, 3, 2) - actions).square()

        def loss(self, obs, actions, reward=None, prompt=None, unheard=None):
            assert (reward, prompt, unheard) == (None, None, None)
            return self.off(obs, actions).mean()

    assert not any("default" in line for line in run(sent, tmp_path / "out", Weighed())[1])


# ── gone on with ──────────────────────────────────────────────────────────────────────────────────────────────────────
def stopped(folder, out, **how):
    """A run in `out` that is told to stop as its third batch is read."""
    class Stops(Weighs):
        def off(self, obs, actions):
            self.taken = getattr(self, "taken", 0) + 1
            if self.taken == 3:
                import os
                import signal

                os.kill(os.getpid(), signal.SIGTERM)
            return super().off(obs, actions)

    with pytest.raises(train.Stopped):
        run(folder, out, Stops(), **how)


def differs(folder, out, policy=None, **how):
    """What the run in `out` is said to differ in from this one."""
    with pytest.raises(InvalidRequest) as no:
        run(folder, out, policy, **how)
    return str(no.value).partition("holds a run that differs in ")[2].partition(": name another folder")[0]


def test_a_run_goes_on_only_with_the_column_it_began_with(ours, tmp_path):
    folder = tmp_path / "d"
    shutil.copytree(ours, folder)
    file = folder / "data/chunk-000/file-000.parquet"
    whole = pq.read_table(file)
    at = whole.schema.get_field_index("next.reward")

    def rewards(order):
        held = whole["next.reward"].combine_chunks().take(pa.array(order))
        pq.write_table(whole.set_column(at, whole.schema.field(at), held), file, compression="none",
                       use_dictionary=False, write_statistics=False)
        return file.stat().st_size

    size = rewards(range(TOTAL))
    stopped(folder, tmp_path / "out", loss="by_reward")
    assert rewards([1, 0, *range(2, TOTAL)]) == size                    # which its files' names and sizes do not say
    assert differs(folder, tmp_path / "out", loss="by_reward") == "what --dataset ./demos holds"
    rewards(range(TOTAL))
    path, said = tmp_path / "whole", run(folder, tmp_path / "out", loss="by_reward")[1]
    run(folder, path, loss="by_reward")
    assert "going on from step 3 of 6" in said and alike(tmp_path / "out", path)


def test_a_loss_that_takes_another_column_is_said_to_be_another(ours, tmp_path):
    """And not the dataset, which holds what it held."""
    class Other(Weighs):
        def by_reward(self, obs, actions, advantage):
            return (self.off(obs, actions).mean(-1) * advantage).mean()

    class Without(Weighs):
        def by_reward(self, obs, actions):
            return self.off(obs, actions).mean()

    stopped(ours, tmp_path / "out", loss="by_reward")
    assert [differs(ours, tmp_path / "out", policy(), loss="by_reward") for policy in (Other, Without)] == [
        "by_reward()"] * 2


def test_a_run_begun_before_there_were_columns_goes_on_with_its_default(tmp_path, monkeypatch):
    """Its dataset has a column by the name of an argument with one."""
    folder, out = add(lerobot(tmp_path / "d", "v3.0"), {"weight": REWARD}), tmp_path / "out"
    with monkeypatch.context() as then:                                 # which told a run of such a loss by no column
        then.setattr(train, "hand", lambda *_: train.Handed({}, None))
        then.setattr(train, "kept_said", lambda *_: ())
        stopped(folder, out, loss="by_none")
        run(folder, tmp_path / "whole", loss="by_none")
    assert "going on from step 3 of 6" in run(folder, out, loss="by_none")[1]
    assert alike(out, tmp_path / "whole")


def test_a_dataset_whose_columns_no_loss_takes_is_the_one_it_was(ours):
    """A run begun before a loss could take one goes on."""
    data, other = of(ours), of(ours)
    told = data.fingerprint()
    handed("(self, obs, actions, weight=1.0)", data)
    assert data.fingerprint() == told
    handed("(self, obs, actions, reward)", other)
    assert other.fingerprint() != told and other.fingerprint(columns=()) == told
    assert data.fingerprint(columns=["reward"]) == other.fingerprint()
    handed("(self, obs, actions)", other)                               # nor by a loss that comes after one that did
    assert other.fingerprint() == told and "columns" not in other[0]
    handed("(self, obs, actions, reward)", other)
    handed("(self, obs, actions, weight=1.0)", other)
    assert other.fingerprint() == told and "columns" not in other[0]
    handed("(self, obs, actions, reward)", other)
    both, others = Together([data]), Together([other])
    assert both.fingerprint() != others.fingerprint() and both.fingerprint(columns=["reward"]) == others.fingerprint()


# ── the batches ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_batch_made_ready_ahead_holds_the_same_columns(ours):
    """As a run on a GPU makes it, on the CPU, by the threads that read it."""
    policy, data = Weighs(), of(ours)
    takes = hand(inspect.signature(policy.loss).parameters.values(), "Weighs.loss", data)
    call, listed, near, _ = train._loss_of(policy, "loss", takes)
    batch, = train.Batches(data, 8, steps=1, listed=listed, columns=takes.columns)
    call(batch)
    call(near(batch))
    (*_, now), (*_, ahead) = policy.handed
    assert now.keys() == ahead.keys() and all(torch.equal(now[k], ahead[k]) for k in now)


def test_a_column_is_read_once_and_no_picture_but_the_first(ours, monkeypatch):
    """Of thousands of files, before the policy is built and again as it is trained."""
    decoded, read, frame, column = [], [], reader.Episodes._frame, reader.Episodes._column
    data = of(ours)
    monkeypatch.setattr(reader.Episodes, "_frame", lambda self, camera, episode, i, kept: decoded.append(i) or frame(
        self, camera, episode, i, kept))
    monkeypatch.setattr(reader.Episodes, "_column", lambda self, name, *of: read.append(name) or column(
        self, name, *of))
    for _ in range(2):
        handed("(self, obs, actions, advantage, reward)", data)
    assert read == ["advantage", "next.reward"] and set(decoded) == {0}
