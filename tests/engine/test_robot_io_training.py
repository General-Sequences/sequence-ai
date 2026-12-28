from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("a policy is trained on Python 3.10 or later", allow_module_level=True)

import seq
from sequence_ai.base.contract.robot_io import infer_robot_io, select_training_cameras
from sequence_ai.engine import trained
from sequence_ai.engine.lerobot_writer import Writer
from sequence_ai.errors import InvalidRequest


def recording(folder: Path, *, cameras: tuple[str, ...] = ()) -> dict:
    """Three episodes with a much larger movement in the one held out."""
    with Writer(folder, fps=24) as writer:
        for episode, (state, action, tasks) in enumerate((
            (2, 10, ("fold", "fold", "open")),
            (100, 1000, ("held out",) * 3),
            (8, 70, ("fold", "fold", "fold")),
        )):
            for t, task in enumerate(tasks):
                frame = {"state": np.array([state + t, state - t], dtype=np.float32), "task": task}
                for name in cameras:
                    frame[name] = np.full((16, 18, 3), 75 * episode + 10 * t, dtype=np.uint8)
                writer.add(frame, [action + 2 * t, action - t], at=episode + t / 24)
            writer.end_episode(success=True)
    metadata = folder / "meta" / "info.json"
    info = json.loads(metadata.read_text())
    for key in ("observation.state", "action"):
        info["features"][key]["names"] = ["joint_1", "gripper"]
    metadata.write_text(json.dumps(info))
    capture = folder / "meta" / "capture.json"
    capture.write_text(json.dumps({**json.loads(capture.read_text()), "arm": "an-unregistered-robot"}))
    return info


@seq.policy(name="raw-robot-io-probe", action_chunk_valid_len=1)
class Policy:
    events = []

    def __init__(self):
        self.model = torch.nn.Linear(2, 2)
        self.profile = None

    def use_robot_io(self, profile):
        self.profile = profile
        self.events.append(("robot_io", profile))

    @seq.stats
    def stats(self, stats):
        if self.profile is None:
            raise AssertionError("statistics came before the robot I/O")
        self.events.append(("stats", stats))

    @seq.infer
    def infer(self, observations):
        self.events.append(("sent", [observations["prompt"]]))
        return {"actions": self.model(torch.as_tensor(observations["state"], dtype=torch.float32))[None]}

    @seq.loss(steps=1, batch_size=2)
    def loss(self, obs, actions):
        keys = {"state", "task", *(one["key"] for one in self.profile["cameras"])}
        if self.profile["fps"] != 24 or set(obs) != keys:
            raise AssertionError("the registered policy's fixed data rate or arm was used")
        self.events.append(("learned", obs["task"]))
        state = torch.as_tensor(obs["state"], dtype=torch.float32)
        target = torch.as_tensor(actions, dtype=torch.float32)
        return (self.model(state)[:, None] - target).square().mean()

    @seq.optimizer
    def optimizer(self, weights):
        return torch.optim.SGD(weights, lr=0.0001)


# a policy that is told nothing, and tells none of its cameras from another: the line the platform reads of its file
# says so, and its contract with it
UNTOLD = """
import torch

import seq

TRAINING_ROBOT_IO = {"min_cameras": 1, "task": False, "cameras_any_order": True}


@seq.policy(name="untold", action_chunk_valid_len=1)
class Untold:
    def __init__(self):
        self.model = torch.nn.Linear(2, 2)

    def use_robot_io(self, profile):
        assert "task" not in profile, profile

    @seq.infer
    def infer(self, observations):
        assert set(observations) == {"state", "top_eye"}, set(observations)
        return {"actions": self.model(torch.as_tensor(observations["state"], dtype=torch.float32))[None]}

    @seq.loss(steps=1, batch_size=2)
    def loss(self, obs, actions):
        state, target = (torch.as_tensor(each, dtype=torch.float32) for each in (obs["state"], actions))
        return (self.model(state)[:, None] - target).square().mean()

    @seq.optimizer
    def optimizer(self, weights):
        return torch.optim.SGD(weights, lr=0.0001)
"""


class RobotIOTrainingTest(unittest.TestCase):
    def test_what_a_policys_file_says_of_it_is_in_its_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = recording(folder / "recording", cameras=("top_eye",))
            (folder / "policy").mkdir()
            (folder / "policy" / "policy.py").write_text(UNTOLD)
            whole = infer_robot_io(info)[0]
            untold = {key: value for key, value in whole.items() if key != "task"}
            # here, by its file; on the platform, as the platform read it: before it was asked either, and since
            for given in (None, whole, untold, {**untold, "cameras_any_order": True}):
                said = {} if given is None else {"SEQ_TRAINING_ROBOT_IO": json.dumps(given)}
                with self.subTest(given=given), patch.dict(os.environ, said):
                    out = seq.train(folder / "policy", dataset=str(folder / "recording"), hold_out=1,
                                    out=Path(tempfile.mkdtemp(dir=tmp)) / "trained", say=lambda _: None)
                    contract = trained.about(out)["robot_io"]
                    self.assertNotIn("task", contract)
                    self.assertIs(contract.get("cameras_any_order"), True if given is None else
                                  given.get("cameras_any_order"))
                    self.assertEqual(contract["tasks"], ["fold", "open"])       # what was done in its recordings
                    # its answers, asked for in the episode held out, as a robot asks for them
                    self.assertIn("held_out", json.loads((out / "log.jsonl").read_text().splitlines()[-1]))

    def test_a_task_given_for_all_of_its_episodes_is_what_it_learns_is_tested_by_and_has_in_its_contract(self):
        for given, learned, sent in ((None, {"fold", "open"}, {"held out"}),
                                     ("  fold the towel ", {"fold the towel"}, {"fold the towel"})):
            Policy.events.clear()
            with self.subTest(given=given), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "recording"
                recording(data, cameras=("top_eye",))
                out = seq.train(Policy, dataset=data, hold_out=1, task=given, out=Path(tmp) / "trained",
                                say=lambda _: None)
                self.assertEqual(set(trained.about(out)["robot_io"]["tasks"]), learned)
                said = {what: {words for name, its in Policy.events if name == what for words in its}
                        for what in ("learned", "sent")}
                self.assertLessEqual(said["learned"], learned)
                self.assertTrue(said["learned"])
                self.assertEqual(said["sent"], sent)

    def test_a_policy_that_reads_no_task_says_that_one_it_is_given_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, said = Path(tmp), []
            recording(folder / "recording", cameras=("top_eye",))
            (folder / "policy").mkdir()
            (folder / "policy" / "policy.py").write_text(UNTOLD)
            for given in (None, "fold the towel"):
                out = seq.train(folder / "policy", dataset=str(folder / "recording"), task=given,
                                out=folder / f"trained-{given}", say=said.append)
                self.assertNotIn("task", trained.about(out)["robot_io"])
                self.assertEqual(said.count("untold reads no task: what an episode is asked changes nothing"),
                                 int(given is not None))

    def test_platform_choice_uses_the_selected_state_and_action_parquet_columns(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info = recording(data)
            features = info["features"]
            features["actions"] = features["action"]
            features["observation.raw_joints"] = features["observation.state"]
            (data / "meta" / "info.json").write_text(json.dumps(info))
            for path in (data / "data").glob("*/*.parquet"):
                table = pq.read_table(path)
                for name, source, offset in (("actions", "action", 300),
                                             ("observation.raw_joints", "observation.state", 900)):
                    column = table[source]
                    values = [[number + offset for number in frame] for frame in column.to_pylist()]
                    table = table.append_column(name, pa.array(values, type=column.type))
                pq.write_table(table, path)

            self.assertIn("action.feature", {one["field"] for one in infer_robot_io(info)[1]})
            pinned, unresolved = infer_robot_io(info, overrides={
                "state": {"feature": "observation.raw_joints"}, "action": {"feature": "actions"},
            })
            self.assertEqual(unresolved, [])
            found = profile_for(data, supplied=pinned)
            part = RobotEpisodes(data, profile=found, horizon=1)
            self.assertEqual(part[0]["observation"]["state"].tolist(), [902.0, 902.0])
            self.assertEqual(part[0]["actions"].tolist(), [[310.0, 310.0]])

    def test_a_dropped_frame_cannot_set_the_limit_for_all_actions(self):
        from sequence_ai.engine.robot_io import _action_steps

        frames = np.arange(4096, dtype=np.float32)
        actions = np.stack((frames, 2 * frames, frames * 0), axis=1)
        actions[2048:, 0] += 9
        self.assertEqual(_action_steps(actions, np.ones(len(actions) - 1, dtype=bool)), [1.5, 2.0, 0.0])

    def test_a_gripper_shut_at_once_may_shut_at_once(self):
        """It moves in two rows of an episode's three thousand: a robot's runner writes no step past this number."""
        from sequence_ai.engine.robot_io import _action_steps

        rows, episodes = 3000, 60
        gripper = np.zeros(rows)
        gripper[1000:2000] = 100
        moving, still = 0.5 * np.arange(rows), np.zeros(rows)
        actions = np.tile(np.stack([gripper, moving, still], axis=1), (episodes, 1))
        consecutive = np.arange(1, len(actions)) % rows != 0
        self.assertEqual(_action_steps(actions, consecutive), [100, 0.5, 0])

    def test_raw_training_weights_hold_only_the_statistics_of_the_episodes_learned(self):
        Policy.events.clear()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "recording"
            info = recording(data, cameras=("top_eye",))
            resolved, unresolved = infer_robot_io(info, cameras={"scene": "observation.images.top_eye"})
            self.assertEqual(unresolved, [])
            with patch.dict(os.environ, {"SEQ_TRAINING_ROBOT_IO": json.dumps(resolved)}):
                out = seq.train(Policy, dataset=data, hold_out=1, out=folder / "trained", say=lambda _: None)
            details = trained.about(out)
            profile = details["robot_io"]
            self.assertEqual(details["held_out"], [[1]])
            self.assertEqual(profile["fps"], 24.0)
            self.assertEqual(profile["task"], {"key": "prompt"})
            self.assertNotIn("cameras_any_order", profile)                  # its file says nothing of them
            self.assertEqual(profile["cameras"][0]["shape"], [16, 18, 3])
            self.assertEqual(profile["state"]["start"], {"mean": [5.0, 5.0], "min": [2.0, 2.0], "max": [8.0, 8.0]})
            self.assertEqual(profile["state"]["min"], [2.0, 0.0])
            self.assertEqual(profile["state"]["max"], [10.0, 8.0])
            self.assertEqual(profile["action"]["min"], [10.0, 8.0])
            self.assertEqual(profile["action"]["max"], [74.0, 70.0])
            self.assertEqual(profile["action"]["max_step"], [2.0, 1.0])
            self.assertEqual(profile["tasks"], ["fold", "open"])
            self.assertEqual(profile["state"]["step"], [None, None])
            self.assertEqual(profile["action"]["step"], [None, None])
            self.assertIn("held_out", json.loads((out / "log.jsonl").read_text().splitlines()[-1]))
            self._samples(out)
            self.assertEqual([name for name, _ in Policy.events[:2]], ["robot_io", "stats"])

            from seq.registry import registration
            from sequence_ai.engine.adapter import RegisteredAdapter

            serves = RegisteredAdapter(Policy, SimpleNamespace(registration=registration(Policy), cls=Policy))
            try:
                serves.load(None, trained=out)
                self.assertEqual(serves.built.profile, profile)
                self.assertEqual(serves.declared_plays["hz"], 24.0)
                reply = serves.built.infer({"state": [3.0, 2.0], "prompt": "fold"})
                self.assertEqual(reply["actions"].shape, (1, 2))
            finally:
                serves.shutdown()

    def _samples(self, out):
        from PIL import Image

        file = out / "robot-samples.json"
        self.assertLess(file.stat().st_size, 1 << 20)
        samples = json.loads(file.read_text())
        self.assertEqual(samples["version"], 1)
        images = [Image.open(io.BytesIO(base64.b64decode(jpeg))) for jpeg in samples["cameras"]["top_eye"]]
        self.assertEqual([image.size for image in images], [(18, 16), (18, 16)])
        for image, first_pixel in zip(images, (0, 150)):
            self.assertLessEqual(abs(image.getpixel((0, 0))[0] - first_pixel), 2)

    def test_observed_step_requires_a_consistent_grid_and_enough_distinct_values(self):
        from sequence_ai.engine.robot_io import _resolution

        grid = np.arange(12, dtype=np.float32) * (360 / 4095) + 50
        noise = 50 + np.linspace(0, 0.00004, 12, dtype=np.float32)
        sparse = np.repeat([1, 2, 3], 4)
        irregular = np.sqrt(np.arange(12))
        step, *others = _resolution(np.stack((grid, noise, sparse, irregular), axis=1).astype(np.float32))
        self.assertAlmostEqual(step, 360 / 4095, places=5)
        self.assertEqual(others, [None, None, None])

    def test_camera_observations_keep_the_wire_key_from_the_validated_profile(self):
        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            recording(data, cameras=("top_eye",))
            found = profile_for(data, cameras={"scene": "top_eye"})
            self.assertEqual([(one["key"], one["role"]) for one in found["cameras"]], [("top_eye", "scene")])
            parts = RobotEpisodes(data, profile=found, horizon=1)
            frame = parts[0]["observation"]
            self.assertEqual(set(frame), {"state", "top_eye", "task"})
            self.assertEqual(frame["top_eye"].shape, (16, 18, 3))
            self.assertEqual(frame["state"].tolist(), [2.0, 2.0])

    def test_platform_camera_selection_is_reproduced_with_an_extra_recorded_view(self):
        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info = recording(data, cameras=("top_eye", "hand_eye", "side_eye"))
            selected = {"scene": "observation.images.top_eye", "left_wrist": "observation.images.hand_eye"}
            raw, unresolved = infer_robot_io(info, cameras=selected)
            self.assertEqual(len(raw["cameras"]), 3)
            planned, unresolved = select_training_cameras(raw, unresolved, explicit=True)
            self.assertEqual(unresolved, [])
            self.assertEqual({view["key"]: view["role"] for view in planned["cameras"]},
                             {"top_eye": "scene", "hand_eye": "left_wrist"})

            loaded = profile_for(data, supplied=planned)
            part = RobotEpisodes(data, profile=loaded, horizon=1)
            self.assertEqual(loaded, planned)
            self.assertEqual(set(part[0]["observation"]), {"state", "task", "top_eye", "hand_eye"})
            with self.assertRaisesRegex(InvalidRequest, "contract in cameras"):
                profile_for(data, supplied=planned, cameras={"scene": "side_eye"})
            planned["cameras"][0]["shape"] = [15, 18, 3]
            with self.assertRaisesRegex(InvalidRequest, "contract in cameras"):
                profile_for(data, supplied=planned)

    def test_raw_training_does_not_open_an_unselected_camera_video(self):
        from sequence_ai.engine.robot_io import RobotEpisodes

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info = recording(data, cameras=("top_eye", "side_eye"))
            profile, unresolved = select_training_cameras(*infer_robot_io(
                info, cameras={"scene": "observation.images.top_eye"}), explicit=True)
            self.assertEqual(unresolved, [])
            videos = data / "videos"
            (videos / "observation.images.side_eye").rename(videos / "unused")
            part = RobotEpisodes(data, profile=profile, horizon=1)
            self.assertEqual(part.episodes, 3)
            self.assertEqual(set(part[0]["observation"]), {"state", "task", "top_eye"})

    def test_the_platform_camera_order_is_shared_across_recordings(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = recording(folder / "first", cameras=("top_eye", "hand_eye"))
            selected = {"scene": "observation.images.top_eye", "left_wrist": "observation.images.hand_eye"}
            planned, unresolved = select_training_cameras(*infer_robot_io(info, cameras=selected), explicit=True)
            self.assertEqual(unresolved, [])

            second = folder / "second"
            info = recording(second, cameras=("top_eye", "hand_eye"))
            info["features"] = dict(reversed(tuple(info["features"].items())))
            (second / "meta" / "info.json").write_text(json.dumps(info))
            self.assertEqual(profile_for(second, supplied=planned), planned)

    def test_a_platform_profile_can_keep_arbitrary_cameras_without_roles(self):
        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info = recording(data, cameras=("overhead", "side_eye"))
            supplied, unresolved = infer_robot_io(info)
            self.assertEqual(unresolved, [])
            for view in supplied["cameras"]:
                view["role"] = None
            loaded = profile_for(data, supplied=supplied)
            part = RobotEpisodes(data, profile=loaded, horizon=1)
            self.assertEqual(loaded, supplied)
            self.assertEqual(set(part[0]["observation"]), {"state", "task", "overhead", "side_eye"})

    def test_the_platform_cannot_change_pinned_metadata_dimensions_or_fps(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info = recording(data)
            supplied, _ = infer_robot_io(info)
            self.assertEqual(profile_for(data, supplied=supplied), supplied)
            supplied["state"]["shape"] = [3]
            with self.assertRaisesRegex(InvalidRequest, "state"):
                profile_for(data, supplied=supplied)
            supplied["state"]["shape"] = [2]
            supplied["fps"] = 30
            with self.assertRaisesRegex(InvalidRequest, "fps"):
                profile_for(data, supplied=supplied)

            supplied["fps"] = 24
            supplied["action"]["names"].reverse()
            with self.assertRaisesRegex(InvalidRequest, "axis order"):
                profile_for(data, supplied=supplied)
