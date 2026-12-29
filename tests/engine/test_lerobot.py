# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A LeRobot dataset read to train on (engine/lerobot.py): each example's pictures, numbers and actions are its own
frame's, in both of LeRobot's forms, and a dataset this package wrote gives back what the robot sent."""
import copy
import gc
import io
import json
import os
import pickle
import shutil
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai._core.dataset import write_steps  # noqa: E402
from sequence_ai.engine import compiled, load, stack  # noqa: E402
from sequence_ai.engine import lerobot as reader  # noqa: E402
from sequence_ai.engine.lerobot import (  # noqa: E402
    Episodes,
    Together,
    UntoldTask,
    held_out,
    numbered,
    stats,
)
from sequence_ai.errors import InvalidRequest  # noqa: E402

FPS, LENGTHS = 20, (9, 14)                        # two episodes, one after the other
TOTAL = sum(LENGTHS)


def shade(i):
    """Frame i's picture is one shade, 9 from its neighbours': more than a video codec moves it by."""
    return 20 + i * 9 % 230


def video(path, frames, fps=FPS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 48, "yuv420p", 4
        codec.bit_rate = 4_000_000        # at its own, a long one's shades drift by half of what tells two frames apart
        for i in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade(i), np.uint8), format="rgb24")))
        out.mux(stream.encode())


def lerobot(folder, version, labels=None, action_width=2, won=None, lengths=LENGTHS, action_column="action", fps=FPS):
    """Two episodes as LeRobot lays them out: v3.0 with both in one video and one parquet, v2.1 with files of their own.
    Frame i's state is i, its action [i, -i]. `labels`: each episode's in meta/episodes; `won`: the episodes whose last
    frame says next.success; `lengths`: each episode's, of v2.1's."""
    starts = np.cumsum([0, *lengths])
    wins = {starts[e + 1] - 1 for e in won or ()}
    features = {"observation.images.top": {"dtype": "video", "shape": [48, 64, 3], "names": None},
                "observation.state": {"dtype": "float32", "shape": [1], "names": ["x"]},
                action_column: {"dtype": "float32", "shape": [action_width], "names": None},
                "next.success": {"dtype": "bool", "shape": [1], "names": None}}

    def rows(first, last):
        n = range(first, last)
        return pa.table({"observation.state": pa.array([float(i) for i in n], pa.float32()),
                         action_column: pa.array([[float(i), -float(i), 0.0][:action_width] for i in n],
                                                  pa.list_(pa.float32(), action_width)),
                         "next.success": [i in wins for i in n],
                         "episode_index": [int(np.searchsorted(starts, i, side="right")) - 1 for i in n],
                         "task_index": [(int(np.searchsorted(starts, i, side="right")) - 1) % 2 for i in n]})

    said = [{"episode_index": e, "length": n, **({"success": labels[e]} if labels else {})}
            for e, n in enumerate(lengths)]
    meta = folder / "meta"
    meta.mkdir(parents=True)
    if version == "v3.0":
        where = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        video(folder / where.format(video_key="observation.images.top", chunk_index=0, file_index=0),
              range(starts[-1]), fps)
        (folder / "data/chunk-000").mkdir(parents=True)
        pq.write_table(rows(0, starts[-1]), folder / "data/chunk-000/file-000.parquet")
        key = "videos/observation.images.top"
        for e, start in zip(said, starts):
            e.update({f"{key}/chunk_index": 0, f"{key}/file_index": 0, f"{key}/from_timestamp": start / fps})
        (meta / "episodes/chunk-000").mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(said), meta / "episodes/chunk-000/file-000.parquet")
        pq.write_table(pa.table({"task_index": [0, 1], "task": ["fold", "stack"]}), meta / "tasks.parquet")
    else:
        where = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        (folder / "data/chunk-000").mkdir(parents=True)
        for e, (first, last) in enumerate(zip(starts, starts[1:])):
            video(folder / where.format(episode_chunk=0, video_key="observation.images.top", episode_index=e),
                  range(first, last), fps)
            pq.write_table(rows(first, last), folder / f"data/chunk-000/episode_{e:06d}.parquet")
        (meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in said))
        (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "fold"}\n{"task_index": 1, "task": "stack"}\n')
    (meta / "info.json").write_text(json.dumps({"codebase_version": version, "fps": fps, "features": features,
                                                "video_path": where, "chunks_size": 1000}))
    return folder


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("hz", [20, 10])
def test_each_example_is_its_own_frames(tmp_path, version, hz):
    data = Episodes(lerobot(tmp_path / "d", version), hz=hz, horizon=3)
    assert len(data) == TOTAL and data.episodes == 2 and data.success.all()
    step = FPS // hz
    for i in [*np.random.default_rng(0).permutation(TOTAL), 0, TOTAL - 1]:       # out of order, as training asks
        x, last = data[int(i)], (LENGTHS[0] if i < LENGTHS[0] else TOTAL) - 1
        seen = x["observation"]
        assert abs(float(seen["observation.images.top"].mean()) - shade(i)) < 4.5, i
        assert seen["observation.state"].tolist() == [i] and seen["task"] == ("fold" if i < LENGTHS[0] else "stack")
        wanted = [i, i + step, i + 2 * step]
        assert x["actions"].tolist() == [[min(t, last), -min(t, last)] for t in wanted]
        assert x["mask"].tolist() == [t <= last for t in wanted]


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_training_observation_windows_follow_the_policy_rate_inside_each_episode(tmp_path, version):
    from sequence_ai.engine.train import Batches

    data = Episodes(lerobot(tmp_path / "d", version), hz=10, horizon=3)
    assert data.observations_fit(np.array([4, 5, 9, TOTAL - 4]), 3).tolist() == [True, False, True, False]
    with pytest.raises(InvalidRequest, match="3 observations"):
        data.example(5, observation_chunk_len=3)
    assert data[4]["observation"]["observation.images.top"].shape == (48, 64, 3)

    batches = Batches(data, 2, steps=1, among=np.array([4, 9]), observation_chunk_len=3)
    observations, actions, mask, _ = next(iter(batches))
    assert observations["observation.images.top"].shape == (2, 3, 48, 64, 3)
    np.testing.assert_array_equal(observations["observation.state"][..., 0], actions[..., 0])
    assert mask.all()
    for images, steps in zip(observations["observation.images.top"], actions[..., 0]):
        np.testing.assert_allclose(images.mean(axis=(1, 2, 3)), [shade(int(i)) for i in steps], atol=4.5)


def test_sequence_train_reads_complete_windows_and_replays_held_out_episodes_one_frame_at_a_time(tmp_path):
    import seq

    torch = pytest.importorskip("torch")
    trained_on, replayed = [], []

    @seq.policy(name="test-complete-observation-windows", hz=10, action_chunk_valid_len=3)
    class Watches:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.infer
        def infer(self, obs):
            state = torch.as_tensor(obs["observation.state"])
            replayed.append(tuple(state.shape))
            return {"actions": self.model(state).repeat(3, 1)}

        @seq.loss(steps=3, batch_size=2, observation_chunk_len=3)
        def loss(self, obs, actions):
            state = torch.as_tensor(obs["observation.state"], device=actions.device)
            assert obs["observation.images.top"].shape == (2, 3, 48, 64, 3)
            assert all(len(tasks) == 3 and all(task == tasks[0] for task in tasks) for tasks in obs["task"])
            torch.testing.assert_close(state[..., 0], actions[..., 0])
            trained_on.append(tuple(state.shape))
            return (self.model(state) - actions).square().mean()

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-4)

    folders = [lerobot(tmp_path / "first", "v3.0"), lerobot(tmp_path / "second", "v2.1", lengths=(11, 16))]
    seq.train(Watches, dataset=folders, hold_out=1, out=tmp_path / "trained")
    assert trained_on == [(2, 3, 1)] * 3
    assert replayed and set(replayed) == {(1,)}


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_padded_history_and_shifted_actions_stay_in_each_episode_at_the_policy_rate(tmp_path, version):
    folder = lerobot(tmp_path / "data", version, lengths=(64, 64), fps=60)
    data = Episodes(folder, hz=30, horizon=20)
    for center, first, last in [(0, 0, 63), (29, 0, 63), (30, 0, 63), (63, 0, 63),
                                (64, 64, 127), (127, 64, 127)]:
        seen = data.example(center, observation_offsets=(-15, -10, -5, 0), action_chunk_start=-10)
        history = center + np.array([-30, -20, -10, 0])
        steps = center + 2 * np.arange(-10, 10)
        inside = seen["observation"]
        np.testing.assert_array_equal(seen["observation_mask"], (history >= first) & (history <= last))
        np.testing.assert_array_equal(seen["mask"], (steps >= first) & (steps <= last))
        history_inside = np.clip(history, first, last)
        np.testing.assert_array_equal(inside["observation.state"][:, 0], history_inside)
        np.testing.assert_array_equal(seen["actions"][:, 0], np.clip(steps, first, last))
        np.testing.assert_allclose(inside["observation.images.top"].mean(axis=(1, 2, 3)),
                                   [shade(frame) for frame in history_inside], atol=4.5)
        assert inside["task"] == ["fold" if first == 0 else "stack"] * 4
        if center == last:
            assert not seen["mask"][-5:].any()


def test_sequence_train_hands_padded_history_to_the_loss_without_losing_early_examples(tmp_path):
    import seq

    torch = pytest.importorskip("torch")
    trained_on = []

    @seq.policy(name="test-padded-observation-history", hz=20)
    class Watches:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.infer
        def infer(self, obs):
            return {"actions": self.model(torch.as_tensor(obs["observation.state"]))}

        @seq.loss(steps=1, batch_size=2 * TOTAL, observation_offsets=(-15, -10, -5, 0),
                  action_chunk_len=20, action_chunk_start=-10)
        def loss(self, obs, actions, mask, observation_mask, intervention, reward):
            state = torch.as_tensor(obs["observation.state"], device=actions.device)
            assert obs["observation.images.top"].shape == (2 * TOTAL, 4, 48, 64, 3)
            assert actions.shape == (2 * TOTAL, 20, 2)
            assert observation_mask.dtype == mask.dtype == torch.bool
            assert observation_mask.device == actions.device == mask.device
            assert intervention.shape == mask.shape and not intervention.any()
            torch.testing.assert_close(reward, actions[..., 0] / TOTAL)
            center = state[:, -1, 0]
            first = (center >= LENGTHS[0]).int() * LENGTHS[0]
            last = torch.where(first == 0, LENGTHS[0] - 1, TOTAL - 1)
            history = center[:, None] + state.new_tensor([-15, -10, -5, 0])
            steps = center[:, None] + torch.arange(-10, 10, device=center.device)
            torch.testing.assert_close(observation_mask, (history >= first[:, None]) & (history <= last[:, None]))
            torch.testing.assert_close(mask, (steps >= first[:, None]) & (steps <= last[:, None]))
            torch.testing.assert_close(state[..., 0], history.clamp(min=first[:, None], max=last[:, None]))
            trained_on.extend(center.tolist())
            return ((self.model(state[:, -1:]) - actions) / TOTAL).square()[mask].mean()

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-4)

    values = {"next.reward": np.arange(TOTAL, dtype=np.float32) / TOTAL}
    folders = [add(lerobot(tmp_path / "first", "v3.0"), values),
               add(lerobot(tmp_path / "second", "v3.0"), values)]
    seq.train(Watches, dataset=folders, out=tmp_path / "trained")
    assert sorted(trained_on) == sorted(list(range(TOTAL)) * 2)


def test_a_run_with_history_goes_on_where_it_stopped_and_with_no_other_window(tmp_path):
    import signal

    import seq
    from sequence_ai.engine import train

    torch = pytest.importorskip("torch")
    folder = lerobot(tmp_path / "d", "v3.0")
    ora = {"observation_offsets": (-15, -10, -5, 0), "action_chunk_start": -10}

    def run(out, stop_at=None, **window):
        steps, said = [], []

        @seq.policy(name="test-goes-on-with-history", hz=20)
        class Watches:
            def __init__(self):
                self.model = torch.nn.Linear(1, 2)

            @seq.infer
            def infer(self, obs):
                return {"actions": self.model(torch.as_tensor(obs["observation.state"]))}

            @seq.loss(steps=6, batch_size=4, action_chunk_len=20, **window)
            def loss(self, obs, actions, mask, **more):
                steps.append(more)
                if len(steps) == stop_at:
                    os.kill(os.getpid(), signal.SIGTERM)
                state = torch.as_tensor(obs["observation.state"]).reshape(4, -1).mean(1, keepdim=True)
                return ((self.model(state)[:, None] - actions) / TOTAL).square()[mask].mean()

            @seq.optimizer
            def optimizer(self, params):
                return torch.optim.SGD(params, lr=1e-3)

        seq.train(Watches, dataset=folder, out=tmp_path / out, say=said.append)
        return said

    def learned(out):
        from safetensors.torch import load_file

        return load_file(tmp_path / out / "trained.safetensors")

    run("whole", **ora)
    for out, window in (("taken", ora), ("plain", {})):
        with pytest.raises(train.Stopped):
            run(out, stop_at=3, **window)
    for out, window, says in (
        ("taken", {**ora, "observation_offsets": (-5, 0)},
         "observation_offsets= ((-15, -10, -5, 0) there, (-5, 0) here)"),
        ("taken", {**ora, "action_chunk_start": -9}, "action_chunk_start= (-10 there, -9 here)"),
        ("taken", {"observation_chunk_len": 2},
         "observation_chunk_len= (none there, 2 here), observation_offsets= ((-15, -10, -5, 0) there, none here) and "
         "action_chunk_start= (-10 there, none here)"),
        ("plain", ora,
         "observation_offsets= (none there, (-15, -10, -5, 0) here) and action_chunk_start= (none there, -10 here)"),
    ):
        with pytest.raises(InvalidRequest) as refused:
            run(out, **window)
        assert f"holds a run that differs in {says}" in str(refused.value)
    assert "going on from step 3 of 6" in run("taken", **ora)
    whole, taken = learned("whole"), learned("taken")
    assert whole.keys() == taken.keys() and all(torch.equal(whole[name], taken[name]) for name in whole)


@pytest.mark.parametrize("window", [{"observation_offsets": (-1, 0)}, {"observation_chunk_len": 2}])
def test_a_loss_that_raises_is_told_the_shapes_it_was_handed(tmp_path, window):
    import seq
    from seq.errors import PolicyDefinitionError

    torch = pytest.importorskip("torch")

    @seq.policy(name="test-shapes-of-a-window", hz=20, action_chunk_valid_len=1)
    class Raises:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.infer
        def infer(self, obs):
            return {"actions": self.model(torch.as_tensor(obs["observation.state"]))}

        @seq.loss(steps=1, batch_size=4, **window)
        def loss(self, obs, actions):
            assert obs["observation.state"].shape == (4, 2, 1)
            raise ValueError("two frames")

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-3)

    with pytest.raises(PolicyDefinitionError, match=r"4 at a time of: .*\['observation.state'\] \(2, 1\) float32"):
        seq.train(Raises, dataset=lerobot(tmp_path / "d", "v2.1", lengths=(1, 9)), out=tmp_path / "out")


def test_a_window_that_looks_ahead_ends_with_its_episode(tmp_path):
    seen = Episodes(lerobot(tmp_path / "d", "v3.0"), hz=10, horizon=1).example(LENGTHS[0] - 2,
                                                                               observation_offsets=(-4, 0, 1))
    assert seen["observation"]["observation.state"][:, 0].tolist() == [0, LENGTHS[0] - 2, LENGTHS[0] - 1]
    assert seen["observation_mask"].tolist() == [False, True, False]


def test_a_run_whose_actions_begin_earlier_goes_by_those_it_is_handed(tmp_path):
    """A person drove one episode from where its robot began to move: chunks that reach back past there are not theirs,
    so none is learned, and that episode is none of those learned from end to end, which alone are held out."""
    import seq

    torch = pytest.importorskip("torch")
    trained_on, taught, said = [], [], []

    @seq.policy(name="test-actions-from-earlier", hz=20)
    class Watches:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.stats
        def stats(self, stats):
            taught.append(stats)

        @seq.infer
        def infer(self, obs):
            return {"actions": self.model(torch.as_tensor(obs["observation.state"]))[None]}

        @seq.loss(steps=13, batch_size=10, skip_idle_start=True, action_chunk_len=3, action_chunk_start=-2)
        def loss(self, obs, actions, where, weight):
            trained_on.extend(where[:, -1].tolist())
            state = torch.as_tensor(obs["observation.state"], device=actions.device)
            return (self.model(state)[:, None] - actions).square().mean() + 0 * torch.nan_to_num(weight).sum()

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-4)

    first, second = standing(tmp_path / "first", (0, 12, 14)), standing(tmp_path / "second", (3, 5))
    weight, hand = np.ones(120, np.float32), np.zeros((120, 1), bool)
    weight[52], hand[52:80] = np.nan, True
    add(first, {"where": np.arange(120), "weight": weight, "intervention": hand})
    add(second, {"where": 1000 + np.arange(80), "weight": weight[:52].repeat(2)[:80]})
    seq.train(Watches, dataset=[first, second], hold_out=1, out=tmp_path / "trained", say=said.append)
    learned = [*range(40), *range(54, 80), *range(94, 120)]
    assert sorted(set(trained_on)) == [*learned, *range(1045, 1080)]
    assert f"holding out 1 of 5 episodes, which it does not learn from: 0 of {second}" in said
    assert (f"weight of {first} is nan or infinite at 1 of the 96 frames a loss is handed, the first of them frame 12 "
            "of episode 1") in said
    both = Together([Episodes(folder, hz=20, horizon=3) for folder in (first, second)])
    acted = both.columns()[("actions",)][[*range(40), *range(52, 80), *range(92, 120), *range(163, 200)]]
    assert np.allclose(taught[0]["actions"]["mean"], acted.mean(0), rtol=1e-6)


@pytest.mark.parametrize("default", [(), (None,)])
def test_the_observation_mask_of_a_window_is_ours_whatever_the_dataset_has_by_that_name(tmp_path, default):
    import seq

    torch = pytest.importorskip("torch")
    folder, handed, said = lerobot(tmp_path / "d", "v2.1", lengths=(1, 1, 1, 1)), [], []
    add(folder, {"observation_mask": np.full(4, 7), "state": np.zeros((4, 1), np.float32)})
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"] = {k: v for k, v in info["features"].items() if not k.startswith("observation.")}
    (folder / "meta/info.json").write_text(json.dumps(info))

    def loss(self, obs, actions, observation_mask):
        handed.append(observation_mask)
        return self.model(torch.as_tensor(obs["state"])).square().mean()

    loss.__defaults__ = default

    @seq.policy(name="test-a-mask-of-ours", hz=20, action_chunk_valid_len=1)
    class Masked:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.infer
        def infer(self, obs):
            return {"actions": self.model(torch.as_tensor(obs["state"]))}

        learns = seq.loss(steps=1, batch_size=4, observation_offsets=(-1, 0))(loss)

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-3)

    seq.train(Masked, dataset=folder, out=tmp_path / "out", say=said.append)
    assert handed[0].tolist() == [[False, True]] * 4
    said = [line.removeprefix(str(folder)) for line in said]
    assert [line for line in said if "observation_mask" in line] == [
        ": observation_mask is not read: numbers of int64, which count or mark its frames, and not what its robot saw"]


def test_a_policy_can_name_the_datasets_commanded_pose_column(tmp_path):
    import seq

    torch = pytest.importorskip("torch")
    steps = []

    @seq.policy(name="test-commanded-pose-column", hz=10)
    class Commands:
        def __init__(self):
            self.model = torch.nn.Linear(1, 2)

        @seq.infer
        def infer(self, obs):
            return {"actions": self.model(torch.as_tensor(obs["observation.state"]))}

        @seq.loss(steps=2, batch_size=1, action_chunk_len=3, observation_chunk_len=3,
                  action_column="action.cartesian_position")
        def loss(self, obs, actions):
            state = torch.as_tensor(obs["observation.state"], device=actions.device)
            torch.testing.assert_close(torch.cat((state, -state), dim=-1), actions)
            steps.append(actions.shape)
            return (self.model(state) - actions).square().mean()

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-4)

    folder = lerobot(tmp_path / "droid", "v2.1", action_column="action.cartesian_position")
    seq.train(Commands, dataset=folder, out=tmp_path / "trained")
    assert steps == [(1, 3, 2)] * 2


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_camera_is_read_under_the_name_it_is_given(tmp_path, version):
    """`cameras`: {the name a policy, or its arm, reads: the dataset's own}."""
    folder = lerobot(tmp_path / "d", version)
    plain = Episodes(folder, hz=20, horizon=2)
    data = Episodes(folder, hz=20, horizon=2, cameras={"up": "top"})
    for i in (0, 7, TOTAL - 1):
        seen, own = data[i]["observation"], plain[i]["observation"]
        assert (seen.pop("observation.images.up") == own.pop("observation.images.top")).all()
        assert sorted(seen) == sorted(own) == ["observation.state", "task"]
    # another dataset, as far as going on with a run is concerned; and with none given, the one it always was
    assert data.fingerprint() != plain.fingerprint() == Episodes(folder, hz=20, horizon=2, cameras={}).fingerprint()
    # one of several datasets that has it under that name already is read as it is
    assert Episodes(folder, hz=20, horizon=2, cameras={"top": "up"}).fingerprint() == plain.fingerprint()


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_every_episode_is_asked_the_task_it_is_given_and_nothing_else_of_it_changes(tmp_path, version):
    folder = lerobot(tmp_path / "d", version)
    plain, data, again, other = (Episodes(folder, hz=20, horizon=2) for _ in range(4))
    data.ask("fold the towel")
    for i in range(TOTAL):
        (seen, asked), (own, was) = ((x, x.pop("observation")) for x in (data[i], plain[i]))
        assert (asked.pop("task"), was.pop("task")) == ("fold the towel", "fold" if i < LENGTHS[0] else "stack")
        for a, b in ((asked, was), (seen, own)):
            assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    # a run is gone on with where it is asked the same
    again.ask("fold the towel")
    other.ask("fold a towel")
    assert data.fingerprint() == again.fingerprint()
    assert len({data.fingerprint(), other.fingerprint(), plain.fingerprint()}) == 3


def runs(folder, **said):
    """What a robot recorded, `said` in each of its observations beside its state."""
    rows = []
    for step in range(4):
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20,
                  "observation": {"observation.state": np.array([step], np.float32), **said}},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    write_steps({"e": rows}, {}, str(folder), hz=20)
    return Episodes(folder, hz=20, horizon=2)


def test_a_robots_own_recording_has_the_task_it_is_given_where_its_robot_said_one(tmp_path):
    for name, said, at in (("prompt", {"prompt": "so101_test"}, "prompt"), ("none", {}, "task")):
        data = runs(tmp_path / name, **said)
        data.ask("fold the towel")
        seen = [data[i]["observation"] for i in range(len(data))]
        assert [x.pop(at) for x in seen] == ["fold the towel"] * 4 and data.unasked == [], name
        assert [{k: v.tolist() for k, v in x.items()} for x in seen] == [{"observation.state": [i]} for i in range(4)]


def test_a_recording_with_no_place_for_a_task_is_refused_one(tmp_path):
    """One of a number where a task goes, and one whose observations are one array."""
    numbered_task = runs(tmp_path / "numbered", task=np.array([3], np.int64))
    with pytest.raises(InvalidRequest) as refused:
        numbered_task.ask("fold the towel")
    assert str(refused.value) == (f"{tmp_path / 'numbered'}'s robot sent numbers as its task, and no words: leave "
                                  "--task out")
    rows = []
    for step in range(3):
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20,
                  "observation": np.array([step, 0], np.float32)},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "bare"), hz=20)
    with pytest.raises(InvalidRequest, match="/bare's observations are one array, with no place for a task"):
        Episodes(tmp_path / "bare", hz=20, horizon=2).ask("fold the towel")


def test_datasets_asked_one_task_are_alike_in_it(tmp_path):
    """One that says none beside one that says two: a loss that reads its task learns from both."""
    parts = [Episodes(lerobot(tmp_path / "public", "v2.1"), hz=20, horizon=2),
             runs(tmp_path / "runs", **{"observation.images.top": np.zeros((48, 64, 3), np.uint8)})]
    assert Together(parts).untold is not None
    for part in parts:
        part.ask("fold the towel")
    both = Together(parts)
    assert both.untold is None and {both[i]["observation"]["task"] for i in range(len(both))} == {"fold the towel"}


@pytest.mark.parametrize("cameras, says", [
    ({"up": "front"}, "has no camera front to read as up: its cameras are side and top"),
    ({"top": "side"}, "has a camera top of its own: to read its side as top, say which its top is read as too"),
    ({"up": "top", "over": "top"}, "has one camera top, to be read as both up and over")])
def test_a_camera_that_cannot_be_read_so_is_said_with_those_it_has(tmp_path, cameras, says):
    with pytest.raises(InvalidRequest) as refused:
        Episodes(two_cameras(tmp_path / "d"), hz=20, horizon=2, cameras=cameras)
    assert str(refused.value) == f"{tmp_path / 'd'} {says}"


def test_a_camera_named_as_openpis_scripts_name_one_is_read_by_a_name_of_that_kind(tmp_path):
    """wrist_image_left, with no observation.images. before it, nor before the one it is read by."""
    held = {name: np.full((3, 24, 32, 3), shade, np.uint8) for name, shade in (("wrist_image_left", 40), ("over", 200))}
    data = Episodes(stills(tmp_path / "d", held), hz=FPS, horizon=1, cameras={"exterior_image_1_left": "over"})
    seen = data[1]["observation"]
    assert sorted(seen) == ["exterior_image_1_left", "task", "wrist_image_left"]
    assert (seen["exterior_image_1_left"] == 200).all() and (seen["wrist_image_left"] == 40).all()
    with pytest.raises(InvalidRequest, match="has no camera front to read as up: its cameras are over and wrist_im"):
        Episodes(tmp_path / "d", hz=FPS, horizon=1, cameras={"up": "front"})


def test_two_cameras_change_places(tmp_path):
    folder = two_cameras(tmp_path / "d")
    plain, turned = (Episodes(folder, hz=20, horizon=2, cameras=c)[3]["observation"] for c in (
        None, {"top": "side", "side": "top"}))
    assert (plain["observation.images.top"] != plain["observation.images.side"]).any()
    for a, b in (("top", "side"), ("side", "top")):
        assert (turned[f"observation.images.{a}"] == plain[f"observation.images.{b}"]).all()


def test_two_cameras_of_a_robots_own_recording_change_places_and_none_has_another_name(tmp_path):
    """Its policy or its arm reads each by the key its robot sent it under, so the keys stay as they are: of two that
    were wired the wrong way round, each key has the other's pictures, of their own size."""
    rows = []
    for step in range(4):
        cameras = {"left": np.full((24, 32, 3), 40, np.uint8), "right": np.full((25, 41, 3), 200, np.uint8)}
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20,
                  "observation": {"cameras": cameras, "top": np.full((24, 32, 3), 120, np.uint8), "q": [step]}},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "d"), hz=20)

    def read(**cameras):
        return Episodes(tmp_path / "d", hz=20, horizon=2, cameras={k.replace("__", "."): v for k, v in cameras.items()})

    left, right = {"cameras__left": "cameras.right"}, {"cameras__right": "cameras.left"}
    plain, turned = read()[2]["observation"], read(**left, **right)
    seen = turned[2]["observation"]
    assert seen.keys() == plain.keys() and seen["cameras"].keys() == plain["cameras"].keys()
    assert (seen["cameras"]["left"] == plain["cameras"]["right"]).all() and seen["cameras"]["left"].shape == (25, 41, 3)
    assert (seen["cameras"]["right"] == plain["cameras"]["left"]).all() and (seen["top"] == plain["top"]).all()
    assert turned.passed_by == {} and turned.fingerprint() != read().fingerprint()
    # under a name that is none of its keys, or two of them with one camera's pictures, no policy finds what it reads
    no_key = "gives each camera under the key its robot sent it by"
    one_way = "has a camera cameras.left of its own: to read its {} as cameras.left, say which its cameras.left is"
    for others, why in ((left, one_way.format("cameras.right")), ({"over": "top"}, no_key),
                        ({**left, "cameras__right": "top"}, one_way.format("cameras.right")),
                        ({"cameras__left": "top", "over": "cameras.left"}, one_way.format("top"))):
        alone = read(**others)
        assert alone.called == {} and len(alone.passed_by) == len(others)
        assert why in next(iter(alone.passed_by.values()))
    both = read(**left, **right, over="top")
    assert both.called == turned.called and list(both.passed_by) == ["over"]


def test_a_camera_that_changes_places_with_the_one_picture_of_a_robot_has_its_column(tmp_path):
    """observation.image, as PushT's is called, has no observation.images. before its name."""
    held = {name: np.full((3, 24, 32, 3), shade, np.uint8) for name, shade in (
        ("observation.image", 40), ("observation.images.wrist", 200))}
    data = Episodes(stills(tmp_path / "d", held), hz=FPS, horizon=1, cameras={
        "observation.image": "wrist", "wrist": "observation.image"})
    seen = data[1]["observation"]
    assert sorted(seen) == ["observation.image", "observation.images.wrist", "task"]
    assert (seen["observation.image"] == 200).all() and (seen["observation.images.wrist"] == 40).all()


def two_cameras(folder):
    """lerobot()'s, with a second camera whose picture is another."""
    lerobot(folder, "v2.1")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["observation.images.side"] = info["features"]["observation.images.top"]
    (folder / "meta/info.json").write_text(json.dumps(info))
    for e, (first, last) in enumerate([(0, LENGTHS[0]), (LENGTHS[0], TOTAL)]):
        video(folder / f"videos/chunk-000/observation.images.side/episode_{e:06d}.mp4",
              [TOTAL - 1 - i for i in range(first, last)])
    return folder


def test_an_episode_is_a_failure_where_the_dataset_says_so(tmp_path):
    """Not where next.success is False from end to end, as public sets of demonstrations hold it."""
    assert Episodes(lerobot(tmp_path / "none", "v3.0"), hz=20, horizon=2).success.tolist() == [True, True]
    assert Episodes(lerobot(tmp_path / "won", "v2.1", won=[1]), hz=20, horizon=2).success.tolist() == [False, True]
    both = lerobot(tmp_path / "both", "v3.0", labels=[True, False], won=[1])        # an episode's own label is the one
    assert Episodes(both, hz=20, horizon=2).success.tolist() == [True, False]
    for version in ("v3.0", "v2.1"):
        data = Episodes(lerobot(tmp_path / version, version, labels=[False, True]), hz=20, horizon=2)
        assert data.success.tolist() == [False, True]
        assert data.successes().tolist() == data.learned().frames.tolist() == list(range(LENGTHS[0], TOTAL))
        assert not data[0]["success"] and data[TOTAL - 1]["success"]
    with pytest.raises(InvalidRequest, match="1 of its 2 episodes are labelled neither .*: label episode 1 too"):
        Episodes(lerobot(tmp_path / "half", "v2.1", labels=[False, None]), hz=20, horizon=2)


# --- the steps a person drove ----------------------------------------------------------------------------------------
# Each episode's frames, those of it a person drove, and its label.
DRIVEN = [(7, (), True), (10, range(4, 10), True), (5, (), False), (9, (2, 3), True), (6, (0, 1, 2), True),
          (5, range(5), False), (12, (0, 1, *range(5, 12)), True), (2, range(2), True), (6, range(6), True)]


def driven(folder, version="v2.1", of=DRIVEN, alone=False, name="intervention", **more):
    """A dataset whose `intervention`, or the column called `name`, says which frames a person drove, as
    `connect(record=)` and LeRobot write it: a bool a frame, or (`alone`) a list of one."""
    lerobot(folder, version, lengths=[n for n, _, _ in of], labels=[won for _, _, won in of], **more)
    hands = np.concatenate([np.isin(np.arange(n), list(hand)) for n, hand, _ in of])
    add(folder, {name: hands[:, None]})
    for path in () if alone else (folder / "data").glob("*/*.parquet"):
        table = pq.read_table(path)
        at = table.schema.get_field_index(name)
        pq.write_table(table.set_column(at, name, table[name].combine_chunks().flatten()), path)
    return folder


@pytest.mark.parametrize("alone", [False, True], ids=["a bool", "a list of one"])
@pytest.mark.parametrize("hz", [20, 10])
def test_what_is_learned_is_whole_episodes_and_the_chunks_a_person_drove(tmp_path, hz, alone):
    """Of an episode no person took over, every step; where one did, the steps from which they drove the whole chunk,
    as many steps of the policy's as it has, less those past the episode's end; of a failure, none. One that a person
    drove from end to end is a demonstration."""
    data = Episodes(driven(tmp_path / "d", alone=alone), hz=hz, horizon=3)
    wanted, first = [], 0
    for n, hand, won in DRIVEN:
        for i in range(n):
            chunk = [i + step * 20 // hz for step in range(3)]
            example = data[first + i]
            assert example["intervention"].tolist() == [min(at, n - 1) in hand for at in chunk]
            if won and (not hand or all(at in hand for at in chunk if at < n)):
                wanted.append(first + i)
        first += n
    learned = data.learned()
    assert learned.frames.tolist() == wanted
    assert (learned.whole, learned.taken, learned.failures) == (3, 4, 2)
    assert learned.steps == len(wanted) - 7 - 2 - 6
    # of six times: 2 to 4 of an episode's 9 and 0 to 2 of another's 12, and with half the steps a second 0 to 3 of 6
    assert learned.short == (2 if hz == 20 else 3)


def test_shifted_action_windows_keep_only_the_valid_steps_a_person_drove(tmp_path):
    data = Episodes(driven(tmp_path / "d", of=[(4, (0, 1), True), (4, (2, 3), True)]), hz=20, horizon=3)
    np.testing.assert_array_equal(data.learned().frames, [6, 7])
    shifted = data.learned(action_chunk_start=-1).frames
    np.testing.assert_array_equal(shifted, [0, 7])
    np.testing.assert_array_equal(data.acted(shifted, action_chunk_start=-1), [0, 1, 6, 7])


@pytest.mark.parametrize("name", ["complementary_info.is_intervention", "is_intervention", "info.is_intervention"])
def test_what_others_call_the_frames_a_person_drove_is_read_as_that(tmp_path, name):
    """In one of four of the public datasets that say it: learned whole, what the policy got wrong was learned too."""
    data = Episodes(driven(tmp_path / "theirs", name=name), hz=20, horizon=3)
    ours = Episodes(driven(tmp_path / "ours"), hz=20, horizon=3)
    assert data.intervention.tolist() == ours.intervention.tolist() and ours.intervention.any()
    assert data.learned().frames.tolist() == ours.learned().frames.tolist()
    add(tmp_path / "theirs", {"intervention": np.zeros((len(data), 1), bool)})
    # LeRobot's own name first
    assert not Episodes(tmp_path / "theirs", hz=20, horizon=3).intervention.any()


def test_a_dataset_that_says_nothing_of_a_person_is_learned_as_it_was(tmp_path):
    data = Episodes(lerobot(tmp_path / "d", "v3.0", labels=[False, True]), hz=20, horizon=3)
    assert data.learned().frames.tolist() == list(range(LENGTHS[0], TOTAL))
    assert data.learned()[1:] == (1, 0, 0, 0, 1) and not data[3]["intervention"].any()
    nobody = Episodes(driven(tmp_path / "nobody", of=[(9, (), None), (5, (), None)]), hz=20, horizon=3)
    assert nobody.learned().frames.tolist() == list(range(len(nobody)))


def test_a_column_of_that_name_that_says_something_else_is_named_and_not_read(tmp_path):
    folder = add(lerobot(tmp_path / "d", "v3.0"), {"intervention": np.ones((TOTAL, 7), np.float32)})
    data = Episodes(folder, hz=20, horizon=3)
    assert "whether a person drove it" in data.unread["intervention"]
    assert not data[3]["intervention"].any() and len(data.learned().frames) == TOTAL


@pytest.mark.parametrize("dtype, none", [
    ("bool", None), ("int64", None), ("float32", float("nan")), ("int64", 2), ("bool", "")])
def test_a_frame_that_does_not_say_who_drove_it_is_not_taken_for_a_persons(tmp_path, dtype, none):
    """A null among numbers is read as nan, which is true to numpy."""
    folder, kind = lerobot(tmp_path / "d", "v3.0"), {"bool": bool, "int64": int, "float32": float}[dtype]
    file, whole = folder / "data/chunk-000/file-000.parquet", pq.read_table(folder / "data/chunk-000/file-000.parquet")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["intervention"] = {"dtype": dtype, "shape": [1], "names": None}
    (folder / "meta/info.json").write_text(json.dumps(info))
    said = [kind(3 <= i < 7) for i in range(TOTAL)]
    pq.write_table(whole.append_column("intervention", pa.array(said)), file)
    assert np.flatnonzero(Episodes(folder, hz=20, horizon=1).intervention).tolist() == [3, 4, 5, 6]
    said[LENGTHS[0] + 2] = none
    pq.write_table(whole.append_column("intervention", pa.array(said if none != "" else [*map(str, said)])), file)
    n, first = (TOTAL, 0) if none == "" else (1, 1)
    with pytest.raises(InvalidRequest, match=f"true nor false at {n} of its frames, the first in episode {first}"):
        Episodes(folder, hz=20, horizon=1)


def test_two_datasets_are_learned_each_by_its_own_steps(tmp_path):
    parts = [Episodes(folder, hz=20, horizon=3)
             for folder in (driven(tmp_path / "a"), lerobot(tmp_path / "b", "v3.0"), driven(tmp_path / "c"))]
    both, each = Together(parts).learned(), [p.learned() for p in parts]
    starts = np.cumsum([0, *map(len, parts)])
    assert both.frames.tolist() == [i + first for one, first in zip(each, starts) for i in one.frames.tolist()]
    assert both[1:] == tuple(sum(n) for n in zip(*(one[1:] for one in each)))


# --- how long a robot stands before it moves --------------------------------------------------------------------------
def standing(folder, waits, commands=None, frames=40, goes=10):
    """Episodes of `frames`, twenty a second, whose robots stand for `waits` of them, trembling by a tenth of a step of
    the `goes` they take after that; None: to the end. `commands`: what the actions say all along, where it is not
    where the state is."""
    lerobot(folder, "v2.1", lengths=[frames] * len(waits))
    for wait, path in zip(waits, sorted((folder / "data").glob("*/*.parquet"))):
        table, t = pq.read_table(path), np.arange(frames)
        at = (0 * t if wait is None else np.clip(t - wait, 0, goes)) + (wait is not None) * 0.1 * (t % 2)
        actions = [at, -at] if commands is None else [0 * t + commands] * 2
        moves = {"observation.state": at, "action": np.stack(actions, 1)}
        for name, values in moves.items():
            column = table.schema.get_field_index(name)
            table = table.set_column(column, name, pa.array(values.tolist(), table.schema.field(name).type))
        pq.write_table(table, path)
    return folder


def test_how_long_each_robot_stands_before_it_moves(tmp_path):
    data = Episodes(standing(tmp_path / "d", (0, 12, None, 25)), hz=20, horizon=2)
    assert data.waits_s.tolist() == [0, 0.6, 2, 1.25]
    first = [np.flatnonzero(~data.idle[start: start + 40])[:1].tolist() for start in range(0, 160, 40)]
    assert first == [[0], [12], [], [25]]                       # from the frame it sets off from on
    every, moving = data.learned(), data.learned(skip_idle=True)
    assert len(every.frames) == 160 and moving.frames.tolist() == np.flatnonzero(~data.idle).tolist()
    assert every[1:] == moving[1:]
    both = Together([data, Episodes(driven(tmp_path / "driven"), hz=20, horizon=2)])
    assert both.waits_s.tolist()[:4] == data.waits_s.tolist() and len(both.idle) == len(both)
    assert both.learned(skip_idle=True).frames[: len(moving.frames)].tolist() == moving.frames.tolist()


def test_a_robot_that_goes_by_one_command_does_not_stand(tmp_path):
    """Its actions are a speed, the same all along, and it moves from the first."""
    assert Episodes(standing(tmp_path / "d", (0, 0), commands=0.3), hz=20, horizon=2).waits_s.tolist() == [0, 0]


def test_a_robot_that_goes_as_slowly_all_along_does_not_stand(tmp_path):
    """It is 3% of its way on after 1.8 s of a minute; the other stands for 5 s, and then goes as slowly."""
    data = Episodes(standing(tmp_path / "d", (0, 100), frames=1200, goes=1200), hz=20, horizon=2)
    assert data.waits_s[0] == 0 and 5 <= data.waits_s[1] < 7


# --- the episodes held out of a training ------------------------------------------------------------------------------
def test_the_episodes_held_out_are_spread_over_those_learned_from_end_to_end(tmp_path):
    """None that is a failure, nor one that a person took over, which are no example of the task done."""
    data = Episodes(driven(tmp_path / "d"), hz=20, horizon=3)
    assert held_out(data, 1).tolist() == [7] and held_out(data, 2).tolist() == [0, 8]
    with pytest.raises(InvalidRequest, match="^--hold-out 3 leaves nothing to learn from: 3 of its 9 episodes are "
                                             "learned from end to end, and it takes from those$"):
        held_out(data, 3)
    many = Episodes(lerobot(tmp_path / "many", "v2.1", lengths=[2] * 20), hz=20, horizon=3)
    assert held_out(many, 5).tolist() == held_out(many, 5).tolist() == [2, 6, 10, 14, 18]
    for count in range(1, 20):
        assert len(set(held_out(many, count).tolist())) == count
    both = Together([many, data])
    assert held_out(both, 4).tolist() == [2, 8, 14, 20] and numbered(both, held_out(both, 4)) == [[2, 8, 14], [0]]
    assert both.episode.tolist() == [*many.episode.tolist(), *(data.episode + 20).tolist()]


def test_an_episode_is_not_held_out_of_one_copy_of_a_dataset_and_learned_from_another(tmp_path):
    folder = lerobot(tmp_path / "d", "v2.1", lengths=[2] * 4)
    twice = Together([Episodes(folder, hz=20, horizon=3),
                      Episodes(shutil.copytree(folder, tmp_path / "copy"), hz=20, horizon=3)])
    with pytest.raises(InvalidRequest, match="^--hold-out, and one dataset is named twice: an episode held out of the "
                                             "one would be learned from the other. Name it once$"):
        held_out(twice, 1)


def test_an_episode_there_twice_is_not_held_out_as_its_copy_is_learned_from(tmp_path):
    """Of a dataset merged into a larger one that is named beside it, and of a take copied in one dataset."""
    merged = Episodes(lerobot(tmp_path / "merged", "v2.1", lengths=[2] * 9), hz=20, horizon=3)
    part = Episodes(lerobot(tmp_path / "part", "v2.1", lengths=[2] * 5), hz=20, horizon=3)
    both = Together([merged, part])
    assert numbered(both, held_out(both, 3)) == [[5, 7, 8], []]
    with pytest.raises(InvalidRequest, match="^--hold-out 4 leaves nothing to learn from: 4 of its 14 episodes are "
                                             "learned from end to end and there once, and it takes from those$"):
        held_out(both, 4)
    folder = lerobot(tmp_path / "copied", "v2.1", lengths=[2] * 4)
    first, last = (folder / f"data/chunk-000/episode_00000{n}.parquet" for n in (0, 3))
    pq.write_table(pq.read_table(first).set_column(3, "episode_index", pa.array([3, 3])), last)
    data = Episodes(folder, hz=20, horizon=3)
    assert data.episodes == 4 and held_out(data, 1).tolist() == [2]


def test_an_episode_held_out_is_called_by_its_datasets_own_number(tmp_path):
    """Though one before it is left out, which cannot be trained on."""
    folder = lerobot(tmp_path / "d", "v2.1", lengths=[4] * 6)
    path = folder / "data/chunk-000/episode_000001.parquet"
    table, nan = pq.read_table(path), pa.array([[float("nan")] * 2] * 4, pa.list_(pa.float32(), 2))
    pq.write_table(table.set_column(table.schema.get_field_index("action"), "action", nan), path)
    data = Episodes(folder, hz=20, horizon=2)
    assert [*data.left_out] == [1] and held_out(data, 1).tolist() == [2] and numbered(data, [0, 2]) == [[0, 3]]


def test_a_robot_that_never_moves_is_not_held_out_where_standing_is_not_learned(tmp_path):
    data = Episodes(standing(tmp_path / "d", (None, 12, 25)), hz=20, horizon=2)
    assert held_out(data, 1).tolist() == [1] and held_out(data, 1, skip_idle=True).tolist() == [2]


def test_the_statistics_are_of_what_is_learned(tmp_path):
    """Its observations' of the frames a chunk begins at, its actions' of every step of those chunks: the last steps a
    person drove begin none, and are learned."""
    for name, parts in (("one", [driven(tmp_path / "d")]), ("two", [driven(tmp_path / "e"), driven(tmp_path / "f")])):
        parts = [Episodes(folder, hz=20, horizon=3) for folder in parts]
        parts[-1].action = parts[-1].action * 2 + 50                    # the second's are its own
        data = parts[0] if name == "one" else Together(parts)
        among = data.learned().frames
        held = stats(data, among)
        begins = np.array([data[i]["observation"]["observation.state"][0] for i in among])
        taught = {(i, k): data[i]["actions"][k] for i in among for k in np.flatnonzero(data[i]["mask"])}
        acted = np.stack(list({i + k: action for (i, k), action in taught.items()}.values()))
        assert held["observation.state"]["mean"] == pytest.approx(begins.mean())
        for stat in ("mean", "std", "min", "max"):
            assert held["actions"][stat] == pytest.approx(getattr(acted, stat)(axis=0)), stat
        assert acted.shape[0] > len(among)


@pytest.mark.parametrize("hz", [20, 10])
@pytest.mark.parametrize("folders", ["d", "de"], ids=["one dataset", "two"])
@pytest.mark.parametrize("action_chunk_start", [0, -2])
def test_how_far_each_step_goes_is_from_the_frame_its_answer_began_at(tmp_path, hz, folders, action_chunk_start):
    """Of every step together as a loss is handed them, past an episode's end its last action again; of each step apart,
    over the examples that have all of theirs in their episode."""
    pose = np.stack([np.arange(TOTAL) * 3.0, np.arange(TOTAL)[::-1] ** 2], 1).astype(np.float32)
    parts = [Episodes(add(lerobot(tmp_path / name, "v3.0"), {"observation.pose": pose + n}), hz=hz, horizon=4)
             for n, name in enumerate(folders)]
    for n, part in enumerate(parts):
        part.action = (part.action + n) ** 2                            # no two of its steps go as far
    data = parts[0] if len(parts) == 1 else Together(parts)
    for among in (None, np.arange(1, len(data), 3), np.array([len(data) - 1, 4, 0])):
        frames = np.arange(len(data)) if among is None else among
        taught = [data.example(int(i), action_chunk_start=action_chunk_start) for i in frames]
        went = np.stack([x["actions"].astype(float) - x["observation"]["observation.pose"] for x in taught])
        starts = np.where(frames % TOTAL < LENGTHS[0], 0, LENGTHS[0])
        ends = np.where(frames % TOTAL < LENGTHS[0], LENGTHS[0], TOTAL)
        stride = FPS // hz
        whole = ((frames % TOTAL + action_chunk_start * stride >= starts) &
                 (frames % TOTAL + (action_chunk_start + 3) * stride < ends))
        assert 0 < whole.sum() < len(frames)
        held = stats(data, among, action_chunk_start=action_chunk_start)
        for name, steps in (("relative_actions", went.reshape(-1, 2)), ("relative_actions_by_step", went[whole])):
            assert held[name].keys() == {"observation.pose"}            # its state is one number, an action two
            got, (q01, q99) = held[name]["observation.pose"], np.quantile(steps, [0.01, 0.99], axis=0)
            wanted = {"mean": steps.mean(0), "std": steps.std(0), "min": steps.min(0), "max": steps.max(0),
                      "q01": q01, "q99": q99}
            assert got.keys() == wanted.keys()
            for k, value in wanted.items():
                assert (got[k].shape, got[k].dtype) == (steps.shape[1:], np.float32), (name, k)
                assert got[k] == pytest.approx(value, rel=1e-5, abs=1e-5), (name, k)
    held = stats(data, np.array([len(data) - 1]), action_chunk_start=action_chunk_start)
    assert "relative_actions" in held and "relative_actions_by_step" not in held


@pytest.mark.parametrize("nested", [False, True], ids=["array", "namespace"])
@pytest.mark.parametrize("name, other", [("relative_actions", "relative_actions_by_step"),
                                         ("relative_actions_by_step", "relative_actions")])
def test_an_existing_observation_keeps_its_relative_actions_name(tmp_path, name, other, nested):
    """An exported observation's own keys survive normalization and the checkpoint metadata round trip."""
    from sequence_ai.engine import trained

    rows = []
    for step in range(4):
        absolute = np.array([100 + step, 200 + step], np.float32)
        seen = {"pose": np.ones(2, np.float32), name: {"pose": absolute} if nested else absolute}
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20, "observation": seen},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                  "outputs": {"actions": [[step, step * 2]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "training"), hz=20)
    held = stats(Episodes(tmp_path / "training", hz=20, horizon=3))
    restored = trained._arrays(trained._listed(held))
    assert (restored[name]["pose"] if nested else restored[name])["mean"] == pytest.approx([101.5, 201.5])
    assert restored[other]["pose"]["max"].max() == pytest.approx(5.0)       # 6 sent, from 1


def test_a_dataset_nobody_took_over_in_is_the_one_it_was(tmp_path):
    """A run begun before there was such a column to read goes on."""
    data = Episodes(lerobot(tmp_path / "d", "v3.0"), hz=20, horizon=3)
    told, data.intervention = data.fingerprint(), data.intervention[:0]
    assert data.fingerprint() == told


def test_a_dataset_whose_steps_a_person_drove_are_others_is_another(tmp_path):
    told = [Episodes(driven(tmp_path / str(k), of=[(7, hand, True)]), hz=20, horizon=3).fingerprint()
            for k, hand in enumerate([(), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3)])]
    assert told[1] == told[3] and len(set(told)) == 3


def test_a_rate_the_dataset_does_not_hold_is_refused(tmp_path):
    folder = lerobot(tmp_path / "d", "v3.0")
    for hz in (15, 30):
        with pytest.raises(InvalidRequest, match=f"holds 20 frames a second and the policy plays {hz}"):
            Episodes(folder, hz=hz, horizon=3)


def test_a_dataset_is_told_from_another_by_all_it_holds(tmp_path):
    """A run is gone on with on the dataset it was begun with, wherever that is now."""
    whole = lerobot(tmp_path / "d", "v3.0")

    def told(changed=lambda folder: None):
        folder = tmp_path / "other"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(whole, folder)
        changed(folder)
        return Episodes(folder, hz=20, horizon=3).fingerprint()

    def column(name, made):
        def changed(folder):
            path = folder / "data/chunk-000/file-000.parquet"
            table = pq.read_table(path)
            at, held = table.schema.get_field_index(name), table[name].combine_chunks()
            pq.write_table(table.set_column(at, table.schema.field(name), made(held)), path)
        return changed

    def words(folder):
        pq.write_table(pa.table({"task_index": [0, 1], "task": ["fold", "pour"]}), folder / "meta/tasks.parquet")

    def pictures(folder):
        path = folder / "videos/observation.images.top/chunk-000/file-000.mp4"
        before = path.stat().st_size
        video(path, [0] * TOTAL)
        assert path.stat().st_size != before

    own = Episodes(whole, hz=20, horizon=3).fingerprint()
    assert told() == own
    # what a Mac leaves in a folder it was opened in or copied through is no part of the dataset
    assert told(lambda folder: [(folder / at).write_bytes(b"of the Mac's own") for at in (
        "data/.DS_Store", "data/chunk-000/._file-000.parquet", "videos/.DS_Store")]) == own
    changes = {"state": column("observation.state", lambda held: pa.array(held.to_numpy() + 1)),
               "action": column("action", lambda held: held.take(pa.array([*range(1, TOTAL), 0]))),
               "task": column("task_index", lambda held: pa.array(1 - held.to_numpy())),
               "words": words, "pictures": pictures}
    each = {name: told(changed) for name, changed in changes.items()}
    assert len({own, *each.values()}) == 1 + len(each), each


def test_an_export_at_the_pace_a_late_robot_kept_says_how_to_write_it_again(tmp_path):
    """Its frames a second are what its robot came to, a little under what it was to do; one far off is another robot's
    loop, whose steps are not the policy's."""
    folder = lerobot(tmp_path / "d", "v3.0")
    (folder / "meta/capture.json").write_text("{}")
    info = folder / "meta/info.json"
    held = info.read_text()
    for fps, hz, says in ((9.3, 10, "write it again with sequence data export --fps 10"),
                          (28.8, 15, "write it again with sequence data export --fps 30"),
                          (2, 10, "train on a dataset whose frame rate is a whole multiple of the policy's hz"),
                          (14.7, 10, "train on a dataset whose frame rate is a whole multiple of the policy's hz")):
        info.write_text(held.replace('"fps": 20', f'"fps": {fps}'))
        with pytest.raises(InvalidRequest, match=f"holds {fps} frames a second and the policy plays {hz}: .*{says}"):
            Episodes(folder, hz=hz, horizon=1)


def test_two_datasets_are_one_after_the_other_and_alike(tmp_path):
    parts = [Episodes(lerobot(tmp_path / v, v, labels=labels), hz=20, horizon=2)
             for v, labels in (("v3.0", None), ("v2.1", [False, True]))]
    both = Together(parts)
    assert len(both) == 2 * TOTAL and both.success.tolist() == [True, True, False, True]
    assert both[TOTAL + 3]["actions"].tolist() == parts[1][3]["actions"].tolist()
    assert both.successes().tolist() == [*range(TOTAL), *range(TOTAL + LENGTHS[0], 2 * TOTAL)]
    assert both.learned().frames.tolist() == both.successes().tolist()
    held = stats(both, both.learned().frames)
    state = np.r_[np.arange(TOTAL), np.arange(LENGTHS[0], TOTAL)]
    assert held["observation.state"]["mean"] == pytest.approx(state.mean())
    assert held["actions"]["min"].tolist() == [0, 1 - TOTAL]
    wide = Episodes(lerobot(tmp_path / "wide", "v3.0", action_width=3), hz=20, horizon=2)
    with pytest.raises(InvalidRequest) as said:
        Together([*parts, wide])
    assert str(said.value) == (f"{parts[0].folder} and {wide.folder} cannot be trained on together: they differ in "
                               "actions ((2,) and (3,))")
    with pytest.raises(InvalidRequest, match=r"^hf://org/a and \./wide cannot be trained on together: "):
        Together([*parts, wide], ["hf://org/a", "./b", "./wide"])


def test_what_robots_sent_as_plain_numbers_is_alike(tmp_path):
    def sent(name, **said):
        rows = []
        for step in range(4):
            rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20, "observation": {
                          "state": np.array([step], np.float32), **said}},
                     {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                      "outputs": {"actions": [[step, 0.5]]}}]
        write_steps({"e": rows}, {}, str(tmp_path / name), hz=20)
        return Episodes(tmp_path / name, hz=20, horizon=2)

    one, other = (sent(name, gripper=0.5, closed=False) for name in ("one", "other"))
    assert [Together([one, other])[i]["observation"]["gripper"] for i in (0, 7)] == [0.5, 0.5]
    with pytest.raises(InvalidRequest, match=r"differ in gripper \(\(\) and none\)"):
        Together([one, sent("without", closed=False)])


def test_a_task_that_one_of_them_has_not_is_told_of_none_and_what_to_record_is_said(tmp_path):
    """A policy that reads no task is trained on both; one that does is told what its robot is to send."""
    def sent(name, **said):
        rows = []
        for step in range(4):
            seen = {"observation.images.top": np.full((48, 64, 3), shade(step), np.uint8),
                    "observation.state": np.array([step], np.float32), **said}
            rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 20, "observation": seen},
                     {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 20 + 0.01,
                      "outputs": {"actions": [[step, 0.5]]}}]
        write_steps({"e": rows}, {}, str(tmp_path / name), hz=20)
        return Episodes(tmp_path / name, hz=20, horizon=2)

    public = Episodes(lerobot(tmp_path / "public", "v3.0"), hz=20, horizon=2)
    again = ": have the robot of ./runs send {} in its observations, and record it again"
    none, prompt = sent("none"), sent("prompt", prompt="fold")
    wrist = sent("wrist", **{"observation.wrist": np.zeros(2, np.float32)})
    for one, other in ((public, none), (none, public)):
        both = Together([one, other], ["hf://org/a" if data is public else "./runs" for data in (one, other)])
        assert both.untold.dataset == "./runs"
        assert both.untold.why == ("./runs says nothing of what its robot was asked to do, and the policy's loss reads "
                                   "the task" + again.format('"task"') + ", or have the loss read none")
        for i in (0, len(one) - 1, len(one), len(both) - 1):
            assert both[i]["observation"]["task"] is both.untold
        assert public[0]["observation"]["task"] == "fold", "each is as it was by itself"
        assert "task" not in none[0]["observation"]
    assert Together([public, none, sent("more")]).untold.dataset == none.folder
    assert Together([none, sent("again")]).untold is None
    for one, other, differs in (
            (public, prompt, "prompt (none and text), task (text and none)" + again.format('"prompt" as "task"')),
            # a task would not make these alike
            (public, wrist, "observation.wrist (none and (2,)), task (text and none)"),
            (none, prompt, "prompt (none and text)")):
        named = ["hf://org/a" if data is public else "./runs" for data in (one, other)]
        with pytest.raises(InvalidRequest) as said:
            Together([one, other], named)
        assert str(said.value) == f"{named[0]} and {named[1]} cannot be trained on together: they differ in {differs}"
    told = Together([public, sent("task", task="fold")])
    assert told.untold is None and [told[i]["observation"]["task"] for i in (0, TOTAL)] == ["fold", "fold"]


def test_an_untold_task_is_handed_on_and_never_read():
    """A loss may hold it, copy it and hand it to a model that reads none; whatever it does with its words stops it."""
    task = UntoldTask("./runs", "send it")
    batch = stack.stack([{"state": np.zeros(2, np.float32), "task": task}] * 2)["task"]
    for held in (batch, copy.copy(batch), copy.deepcopy(batch), pickle.loads(pickle.dumps(batch)), batch[:2]):
        assert [(type(one), one.why) for one in held] == [(UntoldTask, "send it")] * 2
    assert task is not None and not any(hasattr(task, name) for name in ("to", "shape", "dtype", "__array__"))
    reads = [str, repr, bool, len, list, set, hash, "{}".format, lambda t: f"Task: {t}", lambda t: "Task: %s" % t,
             lambda t: "Task: " + t, lambda t: t + ".", lambda t: t == "", lambda t: "" != t, lambda t: t or "",
             lambda t: {"fold": 1}.get(t), lambda t: "fold" in t, lambda t: t[0], lambda t: t.strip(),
             lambda t: " ".join([t]), lambda t: [t] == [""], json.dumps, sorted]
    for n, read in enumerate(reads):
        with pytest.raises((InvalidRequest, AttributeError, TypeError)):
            pytest.fail(f"read {n} got {type(read([task, task] if read in (set, sorted) else task)).__name__}")


def test_what_this_package_wrote_is_what_the_robot_sent(tmp_path):
    rng = np.random.default_rng(0)
    sent = [{"cameras": [np.full((24, 32, 3), shade(step + 9 * k), np.uint8) for k in range(2)],
             "robot": {"q": rng.normal(size=6).astype(np.float32), "grip": np.float64(step / 4)},
             "prompt": "fold the towel"} for step in range(4)]
    rows = []
    for step, obs in enumerate(sent):
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 10, "observation": obs},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 10 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "d"), hz=10)
    data = Episodes(tmp_path / "d", hz=10, horizon=2)
    for step, obs in enumerate(sent):
        got = data[step]["observation"]
        assert got.keys() == obs.keys() and got["prompt"] == obs["prompt"]
        assert len(got["cameras"]) == 2
        assert all(np.abs(a.astype(int) - b).max() < 4 for a, b in zip(got["cameras"], obs["cameras"]))
        assert np.array_equal(got["robot"]["q"], obs["robot"]["q"]) and got["robot"]["q"].dtype == np.float32
        assert np.asarray(got["robot"]["grip"]).item() == obs["robot"]["grip"]
    assert set(stats(data)) == {"robot", "actions"} and set(stats(data)["robot"]) == {"q", "grip"}


def picture(values):
    """An array as a file of its own: a PNG, or a TIFF for numbers a PNG cannot hold."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(values).save(out, format="TIFF" if values.dtype == np.float32 else "PNG")
    return out.getvalue()


def stills(folder, columns, files=1):
    """A v3.0 dataset whose pictures are in its parquet files, as LeRobot keeps them where it makes no video: `columns`,
    {name: a frame's picture each}, over `files` files of an episode each."""
    frames = len(next(iter(columns.values())))
    held = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    whole = pa.table({"action": pa.array([[float(i)] for i in range(frames)], pa.list_(pa.float32(), 1)),
                      "episode_index": [i * files // frames for i in range(frames)], "task_index": [0] * frames,
                      **{k: pa.array([{"bytes": picture(v), "path": None} for v in each], held)
                         for k, each in columns.items()}})
    (folder / "data/chunk-000").mkdir(parents=True)
    (folder / "meta/episodes/chunk-000").mkdir(parents=True)
    each = frames // files
    for file in range(files):
        pq.write_table(whole.slice(file * each, each), folder / f"data/chunk-000/file-{file:03d}.parquet")
    pq.write_table(pa.table({"episode_index": list(range(files))}), folder / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"task_index": [0], "task": ["fold"]}), folder / "meta/tasks.parquet")
    features = {"action": {"dtype": "float32", "shape": [1], "names": None},
                **{k: {"dtype": "image", "shape": list(v[0].shape), "names": None} for k, v in columns.items()}}
    (folder / "meta/info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": FPS, "features": features}))
    return folder


def test_a_picture_of_distances_is_the_numbers_it_holds(tmp_path, monkeypatch):
    """A depth camera's, 16 bits or a float a pixel, which as RGB would be 0 or 255 nearly everywhere. A grey picture is
    a picture, three channels as any other."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    rng = np.random.default_rng(0)
    held = {"observation.images.depth": rng.integers(200, 4000, (3, 24, 32)).astype(np.uint16),
            "observation.images.range": rng.uniform(0.2, 4, (3, 24, 32)).astype(np.float32),
            "observation.images.grey": rng.integers(0, 255, (3, 24, 32)).astype(np.uint8)}
    data = Episodes(stills(tmp_path / "d", held), hz=FPS, horizon=1)
    for i in range(3):
        seen = data[i]["observation"]
        for name in ("observation.images.depth", "observation.images.range"):
            assert seen[name].dtype == held[name].dtype and np.array_equal(seen[name], held[name][i]), name
        grey = held["observation.images.grey"][i]
        assert np.array_equal(seen["observation.images.grey"], np.stack([grey] * 3, axis=2))


def add(folder, columns):
    """The dataset in `folder` with `columns` more, {name: a frame a row}, each as lists in lists."""
    info, at = json.loads((folder / "meta/info.json").read_text()), 0
    for path in sorted((folder / "data").glob("*/*.parquet")):
        table = pq.read_table(path)
        for name, values in columns.items():
            held = values[at:at + len(table)]
            made = pa.array(held.reshape(-1))
            for n in held.shape[:0:-1]:
                made = pa.ListArray.from_arrays(np.arange(0, len(made) + 1, n, np.int32), made)
            table = table.append_column(name, made)
            info["features"][name] = {"dtype": str(values.dtype), "shape": list(values.shape[1:]), "names": None}
        pq.write_table(table, path)
        at += len(table)
    (folder / "meta/info.json").write_text(json.dumps(info))
    return folder


MAPS = {"observation.depth": np.arange(TOTAL * 40 * 30, dtype=np.uint16).reshape(TOTAL, 40, 30),
        "observation.points": np.random.default_rng(0).normal(size=(TOTAL, 500, 3))}


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_map_of_numbers_is_read_a_frame_at_a_time(tmp_path, monkeypatch, version):
    """A depth camera's or a cloud of points: more than the memory of a machine, over the frames of a dataset."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    narrow = np.random.default_rng(1).normal(size=(TOTAL, 32, 32)).astype(np.float32)
    data = Episodes(add(lerobot(tmp_path / "d", version), {**MAPS, "observation.touch": narrow}), hz=20, horizon=2)
    alone = {("observation.state",), ("observation.touch",), ("actions",)}
    assert set(data.columns()) == alone and {(k,) for k in stats(data)} == alone
    assert not (tmp_path / "cache").exists()                            # not one of them is read before it is asked for
    for i in (TOTAL - 1, 0, LENGTHS[0], 3):
        seen = data[i]["observation"]
        for name, held in MAPS.items():
            wanted = held[i].astype(np.float32) if held.dtype == np.float64 else held[i]
            assert seen[name].dtype == wanted.dtype and np.array_equal(seen[name], wanted), (name, i)
            seen[name][:] = 0                                           # a policy may write over what it is handed
        assert np.array_equal(data[i]["observation"]["observation.depth"], MAPS["observation.depth"][i])
        assert np.array_equal(seen["observation.touch"], narrow[i])
    assert len(list((tmp_path / "cache").rglob("*.arrow"))) == 2 * len(data.files)


@pytest.mark.parametrize("mark", [
    {"info": {"is_depth_map": True}}, {"info": {"video.is_depth_map": True}},
    {"video_info": {"video.is_depth_map": True}}, {"info": {"video.pix_fmt": "gray12le"}},
    {"dtype": "depth_video", "info": {"video.is_depth_map": True, "depth_encoder": "ffv1", "depth_ext": ".mkv"}}])
def test_what_it_does_not_read_is_left_out_and_named(tmp_path, mark):
    """A depth camera's video: LeRobot packs the distances into its shades, and as a picture they would be another
    thing; Flex-π's own kind of one, in a file beside the cameras' and in no parquet; and a column of words, where a
    policy is handed the episode's task."""
    folder = lerobot(tmp_path / "d", "v3.0")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["observation.images.depth"] = {"dtype": "video", "shape": [48, 64, 1], "names": None, **mark}
    info["features"]["observation.subtask"] = {"dtype": "string", "shape": [1], "names": None}
    (folder / "meta/info.json").write_text(json.dumps(info))
    data = Episodes(folder, hz=20, horizon=1)
    assert set(data[0]["observation"]) == {"observation.images.top", "observation.state", "task"}
    assert set(data.unread) == {"observation.images.depth", "observation.subtask"}
    assert "depth" in data.unread["observation.images.depth"]
    assert Episodes(lerobot(tmp_path / "plain", "v3.0"), hz=20, horizon=1).unread == {}
    # one that says of a camera in words what it is, as sriramsk/droid_lerobot does
    del info["features"]["observation.images.depth"], info["features"]["observation.subtask"]
    info["features"]["observation.images.top"]["info"] = "Wrist camera image"
    (folder / "meta/info.json").write_text(json.dumps(info))
    assert Episodes(folder, hz=20, horizon=1).cameras == ["observation.images.top"]


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="counts the files this process has open in /dev/fd")
def test_the_videos_it_keeps_open_have_a_bound_whatever_threads_read_it(tmp_path):
    """A Mac's shell gives a process 256 files, and a dataset has a video an episode and camera."""
    lengths = (2,) * 90
    data = Episodes(lerobot(tmp_path / "d", "v2.1", lengths=lengths), hz=20, horizon=1)
    before = len(os.listdir("/dev/fd"))
    frames = np.random.default_rng(0).integers(0, len(data), 1200).tolist()
    with ThreadPoolExecutor(16) as threads:
        seen = list(threads.map(lambda i: data[i]["observation"]["observation.images.top"].mean(), frames))
    assert [i for i, mean in zip(frames, seen) if abs(mean - shade(i)) >= 4.5] == []
    assert len(os.listdir("/dev/fd")) - before <= 64
    again = pickle.loads(pickle.dumps(data))                    # as another process is handed it: no file goes along
    assert abs(again[5]["observation"]["observation.images.top"].mean() - shade(5)) < 4.5


@pytest.mark.parametrize("kept", ["a video", "its parquet", "a map"])
def test_a_dataset_written_where_another_was_is_the_one_that_is_read(tmp_path, monkeypatch, kept):
    """By a process that read the other: a notebook that trains, writes its runs again and trains again, or goes on in
    another directory, where the same name is another dataset's."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")

    def written(n):
        """A dataset, the frame of it that no other of them has, and what is in that."""
        runs = Path("runs")
        if kept == "a video":
            return lerobot(runs, "v2.1", lengths=(5 + n, 4)), 5 + n, "observation.images.top", shade(5 + n)
        if kept == "its parquet":
            pictures = [np.full((24, 32, 3), 50 * n, np.uint8)]
            return stills(runs, {"observation.images.top": pictures}), 0, "observation.images.top", 50 * n
        depth = np.full((TOTAL, 40, 30), 50 * n, np.uint16)
        return add(lerobot(runs, "v2.1"), {"observation.depth": depth}), 0, "observation.depth", 50 * n

    for n, where in enumerate(("bench", "robot", "robot")):
        (tmp_path / where).mkdir(exist_ok=True)
        monkeypatch.chdir(tmp_path / where)
        if n == 2:
            shutil.move("runs", "before")
        folder, i, name, value = written(n)
        assert abs(Episodes(folder, hz=FPS, horizon=1)[i]["observation"][name].mean() - value) < 4.5, n


def test_a_files_pictures_are_unpacked_once_and_one_files_at_a_time(tmp_path, monkeypatch):
    """Whatever threads ask for them: a file's are hundreds of megabytes, and each thread would hold them all."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    shades = [np.full((24, 32, 3), 7 * i, np.uint8) for i in range(12)]
    data = Episodes(stills(tmp_path / "d", {"observation.images.top": shades}, files=3), hz=FPS, horizon=1)
    new_file, replace, now, together, unpacked = pa.ipc.new_file, os.replace, [], [], []

    def begins(*a, **k):
        now.append(1)
        together.append(len(now))
        time.sleep(0.05)
        return new_file(*a, **k)

    def ends(part, kept):
        unpacked.append(kept)
        now.pop()
        return replace(part, kept)

    monkeypatch.setattr(pa.ipc, "new_file", begins)
    monkeypatch.setattr(os, "replace", ends)
    with ThreadPoolExecutor(8) as threads:
        seen = list(threads.map(lambda i: data[i % 12]["observation"]["observation.images.top"], range(48)))
    assert all((x == 7 * (i % 12)).all() for i, x in enumerate(seen))
    assert len(unpacked) == 3 and max(together) == 1


def test_a_frame_its_video_does_not_hold_is_not_the_one_after_it(tmp_path):
    path, gone = tmp_path / "a.mp4", 6
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 48, "yuv420p", 4
        for i in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade(i), np.uint8), format="rgb24")
            frame.pts = i
            if i != gone:
                out.mux(stream.encode(frame))
        out.mux(stream.encode())
    held = reader._Video(path)
    for i in (0, gone - 1, gone, gone + 1, gone, 11):                   # read on to it, and sought
        if i == gone:
            with pytest.raises(InvalidRequest, match="a.mp4 has no frame at 0.300 s"):
                held.at(i / FPS, 0.5 / FPS)
        else:
            assert abs(float(reader._rgb(held.at(i / FPS, 0.5 / FPS)).mean()) - shade(i)) < 4.5, i


def moving(path, codec="libx264", rate=FPS, ticks=None, frames=48, height=48, form="yuv420p", colors=None, **options):
    """A video of a square that moves, over shades that change: no two of its frames are alike. `ticks`: when each frame
    is shown, in frames of `rate`; `colors`: the colorspace and the range it says that it is in."""
    y, x = np.mgrid[0:height, 0:64]
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=rate, options={k.replace("_", "-"): str(v) for k, v in options.items()})
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, height, form
        if colors:
            stream.codec_context.colorspace, stream.codec_context.color_range = colors
        for i, at in enumerate(ticks or range(frames)):
            seen = np.stack([(3 * x + 5 * i) % 200, (4 * y + 9 * i) % 200, (x + y + 7 * i) % 200], axis=2)
            seen[i % 40:i % 40 + 8, (3 * i) % 56:(3 * i) % 56 + 8] = 250
            frame = av.VideoFrame.from_ndarray(seen.astype(np.uint8), format="rgb24")
            frame.pts = at
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


class Counted:
    """A video's container, or a packet of it, that counts the frames decoded of it."""

    def __init__(self, held, count):
        self._held, self._count = held, count

    def __getattr__(self, name):
        return getattr(self._held, name)

    def decode(self, *stream):
        for frame in self._held.decode(*stream):
            self._count.append(frame.pts)
            yield frame

    def demux(self, stream):
        return (Counted(packet, self._count) for packet in self._held.demux(stream))


@pytest.mark.parametrize("codec, every", [("libx264", 2), ("libsvtav1", 2), ("libx264", 5), ("libx264", 1)])
def test_no_frame_is_decoded_that_a_picture_does_not_need(tmp_path, codec, every):
    """Those from the last keyframe on, and it alone where it is the picture: every other frame of LeRobot's is one."""
    path, count = moving(tmp_path / "a.mp4", codec, height=64, g=every, bf=0), []       # PyAV 14 makes no AV1 lower
    with av.open(str(path)) as video:
        keys = [i for i, packet in enumerate(video.demux(video=0)) if packet.is_keyframe]
    held = reader._Video(path)
    held.container = Counted(held.container, count)
    for i in np.random.default_rng(0).permutation(48).tolist():
        held.frames = None                                              # sought, and not read on to
        count.clear()
        held.at(i / FPS, 0.5 / FPS)
        assert len(count) == i - max(k for k in keys if k <= i) + 1, i


def test_a_video_of_few_keyframes_is_not_held_in_memory(tmp_path):
    held = reader._Video(moving(tmp_path / "a.mp4", frames=300, x264_params="keyint=1000:scenecut=0:bframes=0"))
    count, waiting = [], []
    held.container = Counted(held.container, count)
    demux = held.container.demux

    def read(stream):
        for n, packet in enumerate(demux(stream), 1):
            waiting.append(n - len(count))
            yield packet

    held.container.demux = read
    held.at(299 / FPS, 0.5 / FPS)
    assert len(count) == 300 and max(waiting) <= 70


def test_a_video_that_is_closed_leaves_no_memory_behind(tmp_path):
    """At once, and not when Python next looks for what holds itself: a dataset of many files closes one a picture."""
    held = reader._Video(moving(tmp_path / "a.mp4", g=2))
    held.at(7 / FPS, 0.5 / FPS)
    left = weakref.ref(held)
    gc.disable()
    try:
        held.close()
        del held
        assert left() is None
    finally:
        gc.enable()


def test_a_picture_is_turned_by_the_thread_that_asks_for_it_alone(tmp_path):
    """As many of those as there are processors read at once: what others did beside them would be in their way."""
    with av.open(str(moving(tmp_path / "a.mp4", height=480))) as video:
        frame = next(video.decode(video=0))
    reader._rgb(frame)
    whole, own = time.process_time(), time.thread_time()
    for _ in range(500):
        reader._rgb(frame)
    whole, own = time.process_time() - whole, time.thread_time() - own
    assert whole < 1.5 * own


VIDEOS = {"AV1, as LeRobot's": dict(codec="libsvtav1", height=64, g=2, crf=30),
          "a keyframe every other frame": dict(g=2, bf=0),
          "two in a hundred frames": dict(g=80, frames=100), "one in a hundred": dict(g=1000, frames=100),
          "frames decoded in another order": dict(g=12, bf=3),
          "HEVC, whose keyframe the frame before it needs": dict(codec="libx265", g=2, x265_params="log-level=none"),
          "HEVC, whose keyframe the three before it need": dict(codec="libx265", g=4, x265_params="log-level=none"),
          "H.264 in groups that lean on the next": dict(g=8, bf=3, x264_params="open-gop=1"),
          "frames gone, others decoded in another order": dict(g=3, ticks=[i for i in range(60) if i % 7 and i % 11]),
          "three frames in the time of one": dict(rate=3 * FPS, g=4, frames=144),
          "frames gone here and there": dict(g=3, bf=0, ticks=[i for i in range(60) if i % 7 and i % 11])}


@pytest.mark.parametrize("kind", VIDEOS)
def test_a_picture_is_the_first_of_its_time_in_whatever_order_they_are_read(tmp_path, kind):
    """To the byte what a video read from its beginning on holds."""
    path = moving(tmp_path / "a.mp4", **VIDEOS[kind])
    with av.open(str(path)) as video:
        whole = [(float(f.pts * f.time_base), f.to_ndarray(format="rgb24")) for f in video.decode(video=0)]
    held, half, read = reader._Video(path), 0.5 / FPS, 0
    asked = np.random.default_rng(1).permutation(int(whole[-1][0] * FPS) + 1).tolist()
    for i in (*asked, *range(9), *asked[::-1]):
        shown = next((picture for at, picture in whole if at > i / FPS - half), None)
        if any(i / FPS - half < at < i / FPS + half for at, _ in whole):
            assert np.array_equal(reader._rgb(held.at(i / FPS, half)), shown), i
            read += 1
        else:
            with pytest.raises(InvalidRequest, match="has no frame at"):
                held.at(i / FPS, half)
    assert read > len(asked)


def pictures(data, order, threads=8):
    """{a frame: the pictures an example of it holds}, read in `order` by several threads."""
    with ThreadPoolExecutor(threads) as pool:
        seen = pool.map(lambda i: data[i]["observation"], order)
        return {i: {k: v for k, v in one.items() if k.startswith("observation.images.")} for i, one in zip(order, seen)}


def alike(some, others):
    return all(some[i].keys() == others[i].keys() for i in some) and all(
        some[i][k].dtype == v.dtype and np.array_equal(some[i][k], v) for i in some for k, v in others[i].items())


def counted(monkeypatch, of, name):
    """The arguments of each call of a method from now on."""
    calls, method = [], getattr(of, name)
    monkeypatch.setattr(of, name, lambda self, *a: calls.append(a) or method(self, *a))
    return calls


@pytest.mark.parametrize("times", [2, 2.5, 3, 5, 6])
def test_a_picture_is_the_one_nearest_its_moment_where_the_video_holds_more(tmp_path, times):
    """Of an arm that says ten times a second where it is and is filmed at thirty: none from before it was there."""
    folder = lerobot(tmp_path / "d", "v3.0")
    path = moving(folder / VIDEO, rate=int(times * FPS), frames=int(times * TOTAL), g=4)
    with av.open(str(path)) as film:
        whole = [(float(f.pts * f.time_base), f.to_ndarray(format="rgb24")) for f in film.decode(video=0)]
    data = Episodes(folder, hz=FPS, horizon=1)
    for order, threads in ((np.random.default_rng(0).permutation(TOTAL).tolist(), 8), (range(TOTAL), 1)):
        for i, seen in pictures(data, order, threads).items():
            off = min(abs(at - i / FPS) for at, _ in whole) + 1e-6           # two may be as near as each other
            assert any(np.array_equal(seen["observation.images.top"], picture)
                       for at, picture in whole if abs(at - i / FPS) < off), i


KINDS = {"as most are": {}, "three times the dataset's rate": dict(rate=3 * FPS, frames=3 * TOTAL),
         "of a height whose planes PyAV does not take back": dict(height=50), "of HD's colors": dict(colors=(1, 1)),
         "of all 256 shades": dict(form="yuvj420p"), "of a color for each of its points": dict(form="yuv444p"),
         "in groups that lean on the next": dict(codec="libx265", x265_params="log-level=none")}


@pytest.mark.parametrize("kind", KINDS)
def test_a_picture_that_a_run_kept_is_the_one_it_decoded(tmp_path, monkeypatch, kind):
    """To the byte, whatever a policy did to the last it was handed; and nothing is decoded a second time."""
    folder = lerobot(tmp_path / "d", "v3.0")
    moving(folder / VIDEO, **{"g": 4, "frames": TOTAL, **KINDS[kind]})
    data, rng = Episodes(folder, hz=FPS, horizon=1), np.random.default_rng(0)
    plain, decoded = pictures(data, range(TOTAL)), counted(monkeypatch, reader._Video, "at")
    with reader._keeping(1 << 30):
        for turn in range(3):
            seen = pictures(data, rng.permutation(TOTAL).tolist())
            assert alike(seen, plain), turn
            for one in seen.values():
                one["observation.images.top"][:] = 0
            assert len(decoded) <= TOTAL
        assert {i for *_, i in reader._files().kept.held} == set(range(TOTAL))
    assert reader._files().kept is None and pictures(data, [3], 1) and decoded[-1][0] == 3 / FPS


def test_a_picture_kept_in_a_datasets_own_files_is_unpacked_once_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    rng = np.random.default_rng(0)
    held = {"observation.images.depth": rng.integers(200, 4000, (6, 24, 32)).astype(np.uint16),
            "observation.images.range": rng.uniform(0.2, 4, (6, 24, 32)).astype(np.float32),
            "observation.images.top": rng.integers(0, 255, (6, 24, 32, 3)).astype(np.uint8)}
    data = Episodes(stills(tmp_path / "d", held), hz=FPS, horizon=1)
    unpacked = counted(monkeypatch, Episodes, "_still")
    with reader._keeping(1 << 30):
        for order in (range(6), (5, 0, 3), range(6)):
            seen = pictures(data, order)
            assert alike(seen, {i: {k: v[i] for k, v in held.items()} for i in range(6)})
            for one in seen.values():
                for each in one.values():
                    if each.flags.writeable:
                        each[:] = 0
    assert len(unpacked) == 18


def test_what_a_picture_is_decoded_from_is_kept_with_it(tmp_path, monkeypatch):
    """A robot's own video has a keyframe a second, and to decode the last of that second is to decode them all; but not
    as frames of this episode's what is in the video before it begins."""
    folder, first = lerobot(tmp_path / "d", "v3.0"), LENGTHS[0]
    moving(folder / VIDEO, frames=TOTAL, x264_params="keyint=1000:scenecut=0:bframes=0")
    data = Episodes(folder, hz=FPS, horizon=1)
    plain, decoded = pictures(data, range(TOTAL)), counted(monkeypatch, reader._Video, "at")
    monkeypatch.setattr(reader, "_FILES", reader._Files())  # a video one of those threads left goes on where it is
    with reader._keeping(1 << 30):
        data[first + 5]
        assert {i for *_, i in reader._files().kept.held} == set(range(first, first + 6))
        assert alike(pictures(data, range(first, first + 6)), plain) and len(decoded) == 1


def test_a_run_keeps_what_there_is_room_for_and_lets_it_go(tmp_path):
    data = Episodes(lerobot(tmp_path / "d", "v3.0"), hz=FPS, horizon=1)
    plain, size = pictures(data, range(TOTAL)), 64 * 48 * 3 // 2
    with reader._keeping(5 * size + 100):
        for _ in range(3):
            assert alike(pictures(data, range(TOTAL)), plain)
        kept = weakref.ref(reader._files().kept)
        assert [held.nbytes for held, *_ in kept().held.values()] == [size] * 5 and kept().room == 100
    assert kept() is None


def test_a_run_keeps_the_pictures_a_policy_shrinks_as_it_shrank_them(tmp_path, monkeypatch):
    """Each once, those a later one is decoded from too: they are the most of what a run may keep. None is shrunk to be
    let go."""
    folder = lerobot(tmp_path / "d", "v3.0")
    moving(folder / VIDEO, frames=TOTAL, x264_params="keyint=1000:scenecut=0:bframes=0")
    data, camera, shrunk = Episodes(folder, hz=FPS, horizon=1), "observation.images.top", []
    whole = pictures(data, range(TOTAL))
    small = {i: {camera: one[camera][::2, ::2]} for i, one in whole.items()}
    data.shrinks = {camera: lambda picture: shrunk.append(1) or picture[::2, ::2]}
    size = small[0][camera].nbytes
    with reader._keeping(1 << 30):
        for _ in range(3):
            seen = pictures(data, np.random.default_rng(0).permutation(TOTAL).tolist())
            assert alike(seen, small)
            for one in seen.values():
                one[camera][:] = 0
        assert {held.nbytes for held, *_ in reader._files().kept.held.values()} == {size}
        assert TOTAL <= len(shrunk) <= 2 * TOTAL                # two threads may be at one at once
    monkeypatch.setattr(reader, "_FILES", reader._Files())      # a video one of those threads left goes on where it is
    with reader._keeping(2 * size + 100):
        assert alike(pictures(data, range(4), 1), {i: small[i] for i in range(4)})
        shrunk.clear()
        assert alike(pictures(data, [LENGTHS[0] - 1], 1), {LENGTHS[0] - 1: small[LENGTHS[0] - 1]}) and len(shrunk) == 1
    data.shrinks = {}
    assert alike(pictures(data, range(TOTAL)), whole)


def test_a_run_goes_on_where_the_system_gives_it_no_memory_to_keep_pictures_in(tmp_path, monkeypatch):
    data = Episodes(lerobot(tmp_path / "d", "v3.0"), hz=FPS, horizon=1)
    plain = pictures(data, range(TOTAL))

    def none(*a):
        raise OSError(12, "Cannot allocate memory")

    monkeypatch.setattr(reader.mmap, "mmap", none)
    with reader._keeping(1 << 30):
        assert alike(pictures(data, range(TOTAL)), plain) and not reader._files().kept.held


@pytest.mark.parametrize("limit, quarter", [("max", None), (f"{2 << 30}", 512 << 20), (f"{1 << 62}", None),
                                            (None, None)])
def test_a_run_keeps_a_quarter_of_the_memory_it_may_have(tmp_path, monkeypatch, limit, quarter):
    """Of its container's, where that has less than the machine; and half of what is free, where that is less."""
    if limit:
        (tmp_path / "memory.max").write_text(limit + "\n")
    monkeypatch.setattr(reader, "_LIMITS", (str(tmp_path / "memory.max"), str(tmp_path / "of an older kernel")))
    monkeypatch.setattr(load, "_available", lambda: 0)                          # as where it is not said
    assert reader._room() == (quarter or os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 4)
    monkeypatch.setattr(load, "_available", lambda: 100 << 20)
    assert reader._room() == 50 << 20
    assert [reader._room(size << 20) for size in (40, 100, 900)] == [30 << 20, 0, 0]        # beside a checkpoint


@pytest.mark.parametrize("form", [{}, {"movflags": "frag_keyframe+empty_moov"}], ids=["an MP4", "one in fragments"])
def test_an_episode_whose_first_frames_need_what_its_video_does_not_hold_is_left_out(tmp_path, form):
    """As one that was cut out of a longer video leaves them: listed, and decoded by nothing."""
    whole = moving(tmp_path / "whole.mp4", codec="libx265", g=6, frames=TOTAL + 20, x265_params="log-level=none")
    folder = lerobot(tmp_path / "d", "v3.0")
    with av.open(str(whole)) as held, av.open(str(folder / VIDEO), "w", options=form) as cut:
        packets = [p for p in held.demux(video=0) if p.pts is not None]
        begins = next(i for i, p in enumerate(packets) if p.is_keyframe and any(q.pts < p.pts for q in packets[i:]))
        packets, stream = packets[begins:], cut.add_stream_from_template(held.streams.video[0], opaque=True)
        first = min(p.pts for p in packets)
        assert first < packets[0].pts
        for p in packets:
            p.pts, p.dts, p.stream = p.pts - first, p.dts - first, stream
            cut.mux(p)
    with av.open(str(folder / VIDEO)) as video:
        shown = [float(f.pts * f.time_base) for f in video.decode(video=0)]
    there = sum(any(abs(at - i / FPS) < 0.5 / FPS for at in shown) for i in range(LENGTHS[0]))
    data = Episodes(folder, hz=FPS, horizon=1)
    assert 0 < there < LENGTHS[0] and f"the video has {there} of its {LENGTHS[0]} frames" in data.left_out[0]
    assert list(data.left_out) == [0] and len(pictures(data, range(len(data)))) == LENGTHS[1]


def outside(folder):
    """A video and a picture of somebody's, beside the dataset and no part of it."""
    video(folder / "outside/private.mp4", range(TOTAL))
    (folder / "outside/private.png").write_bytes(picture(np.full((24, 32, 3), 77, np.uint8)))
    return folder / "outside"


@pytest.mark.parametrize("where", ["{away}/private.mp4", "../outside/private.mp4", "videos/../../outside/private.mp4",
                                   "http://127.0.0.1:9/private.mp4", "{video_key.__class__}", "{video_key:>900000000}",
                                   None])
def test_a_dataset_names_no_video_outside_itself(tmp_path, monkeypatch, where):
    """It may be anybody's, downloaded: what it names of this machine is not read, nor what it names of another."""
    away = outside(tmp_path)
    folder = lerobot(tmp_path / "d", "v3.0")
    info = json.loads((folder / "meta/info.json").read_text())
    info["video_path"] = where and where.replace("{away}", str(away))
    (folder / "meta/info.json").write_text(json.dumps(info))
    monkeypatch.chdir(folder)
    with pytest.raises(InvalidRequest, match="names a file outside itself|the file is not there|says no video_path"):
        Episodes(".", hz=20, horizon=1)[0]


@pytest.mark.parametrize("where", ["{away}/private.png", "../outside/private.png", "/dev/stdin"])
def test_a_dataset_names_no_picture_outside_itself(tmp_path, monkeypatch, where):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    away = outside(tmp_path)
    folder = stills(tmp_path / "d", {"observation.images.top": [np.zeros((24, 32, 3), np.uint8)] * 2})
    kept = folder / "data/chunk-000/file-000.parquet"
    table = pq.read_table(kept)
    at = table.schema.get_field_index("observation.images.top")
    named = pa.array([{"bytes": None, "path": where.replace("{away}", str(away))}] * 2, table.schema.field(at).type)
    pq.write_table(table.set_column(at, table.schema.field(at), named), kept)
    with pytest.raises(InvalidRequest, match="names a file outside itself"):
        Episodes(folder, hz=20, horizon=1)[0]


def test_a_picture_in_a_file_of_its_own_is_read_from_the_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    folder = stills(tmp_path / "d", {"observation.images.top": [np.zeros((24, 32, 3), np.uint8)] * 2})
    (folder / "images").mkdir()
    (folder / "images/0.png").write_bytes(picture(np.full((24, 32, 3), 77, np.uint8)))
    kept = folder / "data/chunk-000/file-000.parquet"
    table = pq.read_table(kept)
    at = table.schema.get_field_index("observation.images.top")
    named = pa.array([{"bytes": None, "path": "images/0.png"}] * 2, table.schema.field(at).type)
    pq.write_table(table.set_column(at, table.schema.field(at), named), kept)
    assert (Episodes(folder, hz=20, horizon=1)[1]["observation"]["observation.images.top"] == 77).all()


VIDEO = "videos/observation.images.top/chunk-000/file-000.mp4"
BROKEN = {"no JSON": ("meta/info.json", lambda b: b"{"),
          "no fps": ("meta/info.json", lambda b: b.replace(b"fps", b"f")),
          "no features": ("meta/info.json", lambda b: b.replace(b'"features"', b'"others"')),
          "a parquet cut short": ("data/chunk-000/file-000.parquet", lambda b: b[: len(b) // 2]),
          "a video cut short": (VIDEO, lambda b: b[: len(b) // 2]), "no video": (VIDEO, lambda b: None),
          "words for a video": (VIDEO, lambda b: b"version https://git-lfs.github.com/spec/v1")}


@pytest.mark.parametrize("broken", BROKEN)
def test_a_file_that_is_broken_or_missing_is_named(tmp_path, broken):
    """As a download cut short leaves one, in a line and not in a library's traceback."""
    folder = lerobot(tmp_path / "d", "v3.0")
    name, change = BROKEN[broken]
    left = change((folder / name).read_bytes())
    (folder / name).write_bytes(left) if left is not None else (folder / name).unlink()
    with pytest.raises(InvalidRequest, match=f"{name} cannot be read|(be read|is not there|LFS pointer).*{name}"):
        Episodes(folder, hz=20, horizon=1)[TOTAL - 1]


def test_a_rate_that_is_no_number_is_refused(tmp_path):
    folder = lerobot(tmp_path / "d", "v3.0")
    info = folder / "meta/info.json"
    for rate in ("Infinity", "NaN", "0", "-20"):
        info.write_text(info.read_text().replace('"fps": 20', f'"fps": {rate}'))
        with pytest.raises(InvalidRequest, match="frames a second"):
            Episodes(folder, hz=20, horizon=1)
        info.write_text(info.read_text().replace(f'"fps": {rate}', '"fps": 20'))


@pytest.mark.parametrize("dtype", ["S20000000", "O", "V8", "<c16", "no such type", 7])
def test_a_number_that_was_sent_as_no_number_is_refused(tmp_path, dtype):
    folder = lerobot(tmp_path / "d", "v3.0")
    held = folder / "meta/capture.json"
    for as_sent in ("<f8", dtype):
        held.write_text(json.dumps({"sent_as": {"observation.state": {"key": ["state"], "dtype": as_sent}}}))
        if as_sent == "<f8":
            assert Episodes(folder, hz=20, horizon=1)[0]["observation"]["state"].dtype == np.float64
    with pytest.raises(InvalidRequest, match="meta/capture.json"):
        Episodes(folder, hz=20, horizon=1)
