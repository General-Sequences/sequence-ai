# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A policy trains on its own clock when each action is the recording's next state."""
import json

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("av")

from sequence_ai.engine.lerobot import Episodes, _keeping  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.engine.test_lerobot import lerobot, video  # noqa: E402


def _next_state_recording(folder, fps, mode=None, version="v2.1", moving=True):
    stride = max(1, fps // 30)
    lengths = (4 * stride + stride - 1, 6 * stride)
    lerobot(folder, version, lengths=lengths, fps=fps)
    path = folder / "meta/info.json"
    info = json.loads(path.read_text())
    features = info["features"]
    for name in ("observation.state", "action"):
        features[name] = {"dtype": "float32", "shape": [32], "names": None}
    if mode is not None:
        features["action"]["mode"] = mode
    path.write_text(json.dumps(info))

    shared = folder / "data/chunk-000/file-000.parquet"
    parts, colours, first = [], [], 0
    for episode, length in enumerate(lengths):
        path = shared if version == "v3.0" else folder / f"data/chunk-000/episode_{episode:06d}.parquet"
        table = pq.read_table(path)
        if version == "v3.0":
            table = table.slice(first, length)
        poses = episode * 100 + np.arange(length + 1, dtype=np.float32) * moving / stride
        for name, rows in (("observation.state", poses[:-1]), ("action", poses[1:])):
            vectors = (rows[:, None] + np.arange(32, dtype=np.float32)).tolist()
            array = pa.array(vectors, pa.list_(pa.float32(), 32))
            table = table.set_column(table.schema.get_field_index(name), name, array)
        # Each retained picture also appears at 30 Hz. Skipped frames have a visibly different shade.
        shades = [episode * 9 + i // stride + 15 * (i % stride) for i in range(length)]
        if version == "v3.0":
            parts.append(table)
            colours.extend(shades)
        else:
            pq.write_table(table, path)
            picture = info["video_path"].format(episode_chunk=0, episode_index=episode,
                                                video_key="observation.images.top")
            video(folder / picture, shades, fps)
        first += length
    if version == "v3.0":
        pq.write_table(pa.concat_tables(parts), shared, row_group_size=8)
        picture = info["video_path"].format(chunk_index=0, file_index=0, video_key="observation.images.top")
        video(folder / picture, colours, fps)
    return folder


@pytest.mark.parametrize("fps", [60, 120])
@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_next_state_actions_and_images_use_the_same_policy_clock(tmp_path, fps, version):
    from sequence_ai.engine.train import Batches

    how = {"hz": 30, "horizon": 6, "recording_fps": 30}
    native = Episodes(_next_state_recording(tmp_path / "native", 30, version=version), **how)
    fast = Episodes(_next_state_recording(tmp_path / "fast", fps, version=version),
                    **how, resample_next_state_actions=True)
    assert fast.start.tolist() == native.start.tolist() == [0, 4]
    assert fast.end.tolist() == native.end.tolist() == [4, 10]
    assert fast.learned().frames.tolist() == native.learned().frames.tolist() == list(range(10))

    window = {"observation_offsets": (-2, 0, 3), "action_chunk_start": -1}
    before = Batches(native, 10, steps=1, **window)
    after = Batches(fast, 10, steps=1, **window)
    want_obs, want_actions, want_mask, want_success, want_views = next(iter(before))
    with _keeping(1 << 20):
        obs, actions, mask, success, views = next(iter(after))
        source = Episodes(fast.folder, hz=30, horizon=1)
        camera = "observation.images.top"
        assert abs(fast[1]["observation"][camera].mean() - source[1]["observation"][camera].mean()) > 5
    np.testing.assert_array_equal(actions, want_actions)
    np.testing.assert_array_equal(mask, want_mask)
    np.testing.assert_array_equal(success, want_success)
    np.testing.assert_array_equal(views, want_views)
    np.testing.assert_array_equal(obs["observation.state"], want_obs["observation.state"])
    np.testing.assert_allclose(obs["observation.images.top"], want_obs["observation.images.top"], atol=3)

    last = fast.example(3, **window)
    assert last["actions"][:, 0].tolist() == [3, 4, 4, 4, 4, 4]
    assert last["mask"].tolist() == [True, True, False, False, False, False]
    assert last["observation"]["observation.state"][:, 0].tolist() == [1, 3, 3]
    assert last["observation_mask"].tolist() == [True, True, False]
    first_in_second = fast.example(4, **window)
    assert first_in_second["actions"][0, 0] == 101 and not first_in_second["mask"][0]
    assert first_in_second["observation"]["observation.state"][0, 0] == 100


@pytest.mark.parametrize("mode", ["delta", "position_delta"])
def test_resampling_does_not_change_a_declared_delta_action(tmp_path, mode):
    folder = _next_state_recording(tmp_path / "fast", 60, mode)
    with pytest.raises(InvalidRequest, match="Use a recording at 30 fps"):
        Episodes(folder, hz=30, horizon=3, recording_fps=30, resample_next_state_actions=True)


@pytest.mark.parametrize("fps", [24, 50, 60])
def test_resampling_refuses_another_rate_or_no_motion_evidence(tmp_path, fps):
    folder = _next_state_recording(tmp_path / "recording", fps, moving=fps != 60)
    with pytest.raises(InvalidRequest, match="Use a recording at 30 fps"):
        Episodes(folder, hz=30, horizon=3, recording_fps=30, resample_next_state_actions=True)


def test_resampling_checks_that_actions_really_are_the_next_state(tmp_path):
    folder = _next_state_recording(tmp_path / "fast", 60, "absolute_next_state")
    path = folder / "data/chunk-000/episode_000001.parquet"
    table = pq.read_table(path)
    wrong = table.set_column(table.schema.get_field_index("action"), "action", table["observation.state"])
    pq.write_table(wrong, path)
    with pytest.raises(InvalidRequest, match="episode 1.*each action is the absolute position of the next frame"):
        Episodes(folder, hz=30, horizon=3, recording_fps=30, resample_next_state_actions=True)


def test_sequence_train_uses_the_template_recording_clock(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from seq import cli

    folder = tmp_path / "policy"
    folder.mkdir()
    (folder / "policy.py").write_text('''
import seq
import torch

TRAINING_DATA = {"columns": ["observation.state", "action"], "recording_fps": 30,
                 "resample_next_state_actions": True}


@seq.policy(name="next-pose", hz=30, action_chunk_valid_len=1)
class NextPose(seq.Policy):
    def __init__(self):
        self.model = torch.nn.Linear(32, 32)

    @seq.infer
    def infer(self, obs):
        return {"actions": self.model(obs["observation.state"])[None]}

    @seq.loss(steps=1, batch_size=10, observation_offsets=(-1, 0), skip_idle_start=False)
    def loss(self, obs, actions):
        state = torch.as_tensor(obs["observation.state"][:, -1], device=actions.device)
        torch.testing.assert_close(actions[:, 0], state + 1)
        return (self.model(state) - actions[:, 0]).square().mean()

    @seq.optimizer
    def optimizer(self, weights):
        return torch.optim.SGD(weights, lr=0.0001)
''')
    fast = _next_state_recording(tmp_path / "fast", 120)
    out = tmp_path / "trained"
    assert cli.main(["train", str(folder), "--dataset", str(fast), "--out", str(out)]) == 0
    assert "trained:" in capsys.readouterr().out
