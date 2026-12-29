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


def recording(folder: Path, *, cameras: tuple[str, ...] = (), frame_shape: tuple[int, ...] = (16, 18, 3)) -> dict:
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
                    frame[name] = np.full(frame_shape, 75 * episode + 10 * t, dtype=np.uint8)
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


def recording_for_camera_selection(folder: Path, names: tuple[str, ...] = (
        "z_fixture", "right_wrist", "fixed_corner", "a_loading", "tool_rgb", "overhead")) -> None:
    features = {
        "observation.state": {"dtype": "float32", "shape": [1], "names": ["joint"]},
        "action": {"dtype": "float32", "shape": [1], "names": ["joint"]},
    }
    for name in names:
        features[f"observation.images.{name}"] = {"dtype": "video", "shape": [16, 18, 3]}
    if "tool_rgb" in names:
        features["observation.images.tool_rgb"]["role"] = "left_wrist"
    if "depth" in names:
        features["observation.images.depth"] = {"dtype": "image", "shape": [16, 18, 1]}
    metadata = folder / "meta" / "info.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"codebase_version": "v3.0", "fps": 24, "features": features}))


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
        for camera in self.profile["cameras"]:
            actual = tuple(obs[camera["key"]].shape[1:])
            assert actual == tuple(camera["shape"]), (camera["shape"], actual)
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


# one that reads no picture of more than 100 pixels as it was taken, but as its own code shrinks it, in answers too
SMALLER = UNTOLD.replace('"cameras_any_order": True}', '"most_pixels": 100}').replace("""
    def use_robot_io(self, profile):
        assert "task" not in profile, profile
""", """
    def use_robot_io(self, profile):
        assert profile["most_pixels"] == 100, profile

    def shrunk(self, picture):
        assert picture.shape == (16, 18, 3) and picture.dtype == "uint8", picture.shape
        return picture[::2, ::2].copy()
""").replace("        assert set(observations) ==", """        assert observations["top_eye"].shape == (16, 18, 3)
        assert set(observations) ==""").replace(
    """        state, target =""", """        assert obs["top_eye"].shape == (2, 8, 9, 3)
        state, target =""")


class RobotIOTrainingTest(unittest.TestCase):
    def test_a_picture_larger_than_a_policy_reads_is_learned_from_as_the_policy_shrinks_it(self):
        """And its answers are asked for, before it is served, by the whole picture, as a robot will."""
        for hold_out in (None, 1):
            with self.subTest(hold_out=hold_out), tempfile.TemporaryDirectory() as tmp:
                folder, said = Path(tmp), []
                recording(folder / "recording", cameras=("top_eye",))
                (folder / "policy").mkdir()
                (folder / "policy" / "policy.py").write_text(SMALLER)
                out = seq.train(folder / "policy", dataset=str(folder / "recording"), hold_out=hold_out,
                                out=folder / "trained", say=said.append)
                kept = trained.about(out)["robot_io"]
                self.assertEqual((kept["most_pixels"], kept["cameras"][0]["shape"]), (100, [16, 18, 3]))
                self._samples(out, 2 if hold_out else 3)
                self.assertEqual("held_out" in (out / "log.jsonl").read_text(), hold_out is not None, said)

    def test_a_larger_picture_of_an_odd_size_is_shrunk_without_the_line_its_video_added(self):
        """A video's sides are even: what is learned from is what is made of the picture that was sent, which is what a
        robot sends to be answered."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            recording(folder / "recording", cameras=("top_eye",), frame_shape=(15, 17, 3))
            (folder / "policy").mkdir()
            (folder / "policy" / "policy.py").write_text(SMALLER.replace("(16, 18, 3)", "(15, 17, 3)"))
            out = seq.train(folder / "policy", dataset=str(folder / "recording"), hold_out=1, out=folder / "trained",
                            say=lambda line: None)
            self.assertEqual(trained.about(out)["robot_io"]["cameras"][0]["shape"], [15, 17, 3])

    def test_the_ranges_in_its_contract_are_of_the_actions_a_loss_is_handed_before_the_observation_too(self):
        """Of an episode a person took over, those of the one chunk they drove whole: its last two frames'."""
        from tests.engine.test_lerobot import add

        @seq.policy(name="actions-from-one-before", action_chunk_valid_len=1)
        class Earlier(Policy):
            @seq.loss(steps=1, batch_size=2, action_chunk_len=2, action_chunk_start=-1)
            def loss(self, obs, actions):
                return super().loss(obs, actions)

        with tempfile.TemporaryDirectory() as tmp:
            recording(Path(tmp) / "recording")
            add(Path(tmp) / "recording", {"intervention": np.array([[0], [1], [1], *[[0]] * 6], bool)})
            out = seq.train(Earlier, dataset=Path(tmp) / "recording", out=Path(tmp) / "trained", say=lambda _: None)
            self.assertEqual(trained.about(out)["robot_io"]["action"]["min"], [12, 8])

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

    def _samples(self, out, episodes=2):
        from PIL import Image

        file = out / "robot-samples.json"
        self.assertLess(file.stat().st_size, 1 << 20)
        samples = json.loads(file.read_text())
        self.assertEqual(samples["version"], 1)
        images = [Image.open(io.BytesIO(base64.b64decode(jpeg))) for jpeg in samples["cameras"]["top_eye"]]
        self.assertEqual([image.size for image in images], [(18, 16)] * episodes)
        for image, first_pixel in zip(images, (0, 150) if episodes == 2 else (0, 75, 150)):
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

    def test_recorded_camera_limit_prefers_unique_roles_and_preserves_recorded_order(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            recording_for_camera_selection(data)
            legacy = profile_for(data, says={"cameras_any_order": True})
            self.assertEqual(len(legacy["cameras"]), 6)
            self.assertEqual({camera["key"]: camera["role"] for camera in legacy["cameras"] if camera["role"]},
                             {"right_wrist": "right_wrist", "tool_rgb": "left_wrist"})

            found = profile_for(data, says={"max_cameras": 3})
            self.assertEqual(found["cameras"], [
                {"key": key, "feature": f"observation.images.{key}", "role": role, "shape": [16, 18, 3]}
                for key, role in (("right_wrist", "right_wrist"), ("a_loading", None), ("tool_rgb", "left_wrist"))
            ])

    def test_recorded_camera_limit_keeps_the_camera_on_a_hand_and_leaves_a_depth_map_out(self):
        from sequence_ai.engine.robot_io import profile_for

        for names, kept in ((("front", "side", "top", "wrist"), ["front", "side", "wrist"]),
                            (("base", "laptop", "phone", "gripper_cam"), ["base", "laptop", "gripper_cam"]),
                            (("depth", "front", "left_wrist", "right_wrist"), ["front", "left_wrist", "right_wrist"])):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                recording_for_camera_selection(Path(tmp), names)
                found = profile_for(Path(tmp), says={"max_cameras": 3})
                self.assertEqual([view["key"] for view in found["cameras"]], kept)

    def test_recorded_camera_limit_keeps_the_explicit_selection(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            recording_for_camera_selection(data)
            selected = {"scene": "z_fixture", "left_wrist": "observation.images.a_loading"}
            found = profile_for(data, cameras=selected, says={"max_cameras": 3})
            self.assertEqual([(view["key"], view["role"]) for view in found["cameras"]],
                             [("z_fixture", "scene"), ("a_loading", "left_wrist")])
            with self.assertRaisesRegex(InvalidRequest, "accepts up to 2 cameras"):
                profile_for(data, cameras={**selected, "right_wrist": "right_wrist"}, says={"max_cameras": 2})

    def test_recorded_camera_limit_leaves_the_supplied_selection_to_contract_validation(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            recording_for_camera_selection(data)
            supplied = profile_for(data)
            cameras = {view["key"]: view for view in supplied["cameras"]}
            supplied["cameras"] = [cameras[name] for name in ("tool_rgb", "z_fixture", "right_wrist", "a_loading")]
            self.assertEqual(profile_for(data, supplied=supplied, says={"max_cameras": 3}), supplied)
            supplied["cameras"][0]["shape"] = [18, 16, 3]
            with self.assertRaisesRegex(InvalidRequest, "contract in cameras"):
                profile_for(data, supplied=supplied, says={"max_cameras": 3})

    def test_real_odd_recordings_train_and_keep_the_sent_shape_in_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            shape = (255, 341, 3)
            info = recording(data, cameras=("top_eye",), frame_shape=shape)
            self.assertEqual(info["features"]["observation.images.top_eye"]["shape"], [256, 342, 3])
            old_plan, _ = infer_robot_io(info)
            for label, env in (("local", {}), ("queued", {"SEQ_TRAINING_ROBOT_IO": json.dumps(old_plan)})):
                with self.subTest(source=label), patch.dict(os.environ, env):
                    out = seq.train(Policy, dataset=data, out=Path(tmp) / label, hold_out=1, say=lambda _: None)
                    camera, = trained.about(out)["robot_io"]["cameras"]
                    self.assertEqual(camera["shape"], list(shape))
            again = seq.train(Policy, dataset=data, weights=[str(out)], out=Path(tmp) / "again",
                              hold_out=1, say=lambda _: None)
            self.assertEqual(trained.about(again)["robot_io"]["cameras"][0]["shape"], list(shape))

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

    def test_one_arm_by_each_name_that_lerobot_has_given_it_is_one_robot(self):
        """so101_follower until LeRobot 0.4.3, so_follower since: who upgraded before recording more trains on both."""
        from sequence_ai.engine.robot_io import one_robot, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, robot in (("first", "so101_follower"), ("second", "so_follower"), ("other", "koch_follower")):
                info = recording(folder / name, cameras=("top_eye",))
                for key in ("observation.state", "action"):
                    info["features"][key]["units"] = ["degrees", "0 to 100"]
                (folder / name / "meta" / "info.json").write_text(json.dumps({**info, "robot_type": robot}))
            planned = profile_for(folder / "first")
            self.assertEqual(planned["robot_type"], "so101_follower")
            # as the platform has it from the first of them, and as each of them says it itself
            second = profile_for(folder / "second", supplied=planned)
            self.assertEqual({**second, "robot_type": "so101_follower"}, planned)
            self.assertTrue(one_robot(second, planned) and one_robot(planned, second))
            other = profile_for(folder / "other")
            self.assertFalse(one_robot(other, planned) or one_robot({**second, "fps": 30}, planned))
            with self.assertRaisesRegex(InvalidRequest, "robot_type"):
                profile_for(folder / "other", supplied=planned)

            def trained_on(*names):
                out = seq.train(Policy, dataset=[folder / name for name in names], out=folder / f"on-{'-'.join(names)}",
                                say=lambda _: None)
                return trained.about(out)["robot_io"]

            # by the name that the first of them has for it
            self.assertEqual(trained_on("first", "second")["robot_type"], "so101_follower")
            with self.assertRaisesRegex(Exception, "its robot I/O differs"):
                trained_on("first", "other")

    def test_an_so100_and_an_so101_are_two_robots_whichever_has_the_name_of_both(self):
        """LeRobot calls either so_follower now: a recording by that name goes with one of them, not with both."""
        from sequence_ai.engine.robot_io import one_robot, profile_for

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for robot in ("so_follower", "so100_follower", "so101_follower"):
                info = recording(folder / robot, cameras=("top_eye",))
                (folder / robot / "meta" / "info.json").write_text(json.dumps({**info, "robot_type": robot}))
            old, new = (profile_for(folder / robot) for robot in ("so100_follower", "so101_follower"))
            self.assertFalse(one_robot(old, new) or one_robot(new, old))
            with self.assertRaisesRegex(InvalidRequest, "robot_type"):
                profile_for(folder / "so101_follower", supplied=old)
            for names in (("so100_follower", "so101_follower"), ("so_follower", "so100_follower", "so101_follower")):
                with self.assertRaisesRegex(Exception, "its robot I/O differs from .*so100_follower"):
                    seq.train(Policy, dataset=[folder / name for name in names], out=folder / f"on-{len(names)}",
                              say=lambda _: None)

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

    def test_numbered_recordings_train_and_keep_their_provenance_in_the_checkpoint(self):
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            named, unnamed = folder / "named", folder / "unnamed"
            info = recording(named)
            info["robot_type"] = "piper"
            info["features"]["observation.state"]["units"] = ["radians", "counts"]
            no_names = recording(unnamed)
            no_names["features"]["observation.state"]["names"] = ["state"]
            no_names["features"]["action"]["names"] = []
            wraps = [{"turn": 2 * np.pi, "from": -np.pi, "robot_from": 0}, None]
            for data, metadata in ((named, info), (unnamed, no_names)):
                for key in ("observation.state", "action"):
                    metadata["features"][key]["wraps"] = wraps
                (data / "meta" / "info.json").write_text(json.dumps(metadata))

            numbered, unresolved = infer_robot_io(no_names)
            self.assertEqual(unresolved, [])
            self.assertEqual(profile_for(unnamed, supplied=numbered), numbered)
            supplied, unresolved = infer_robot_io(info)
            self.assertEqual(unresolved, [])
            supplied["arms"] = None
            supplied["robot_type"] = None
            for lane in ("state", "action"):
                self.assertEqual(numbered[lane]["names"], ["axis_1", "axis_2"])
                self.assertEqual(numbered[lane]["names_source"], "numbered")
                supplied[lane]["names_source"] = "numbered"
            self.assertEqual(profile_for(named, supplied=supplied), supplied)
            self.assertEqual(profile_for(unnamed, supplied=supplied), supplied)
            with patch.dict(os.environ, {"SEQ_TRAINING_ROBOT_IO": json.dumps(supplied)}):
                out = seq.train(Policy, dataset=[unnamed, named], out=folder / "trained", say=lambda _: None)
            saved = trained.about(out)["robot_io"]
            for lane in ("state", "action"):
                self.assertEqual(saved[lane]["names_source"], "numbered")
                self.assertEqual(saved[lane]["names"], ["joint_1", "gripper"])
                self.assertEqual(saved[lane]["wraps"], wraps)
            self.assertIsNone(saved["arms"])
            self.assertIsNone(saved["robot_type"])
            self.assertEqual(saved["state"]["units"], ["radians", "counts"])

            no_names["robot_type"] = "piper"
            (unnamed / "meta" / "info.json").write_text(json.dumps(no_names))
            local = seq.train(Policy, dataset=unnamed, out=folder / "trained-locally", say=lambda _: None)
            self.assertIsNone(trained.about(local)["robot_io"]["robot_type"])

            supplied["state"]["names"].reverse()
            with self.assertRaisesRegex(InvalidRequest, "axis order"):
                profile_for(named, supplied=supplied)
            supplied["state"]["names"].reverse()
            supplied["state"]["units"].reverse()
            with self.assertRaisesRegex(InvalidRequest, "supplied units differ"):
                profile_for(named, supplied=supplied)
            supplied["state"]["units"].reverse()
            del no_names["features"]["action"]["wraps"]
            (unnamed / "meta" / "info.json").write_text(json.dumps(no_names))
            with self.assertRaisesRegex(InvalidRequest, "disagrees .* in action"):
                profile_for(unnamed, supplied=supplied)

    def test_local_training_aligns_numbered_axes_without_binding_a_physical_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            named, numbered = folder / "named", folder / "numbered"
            wraps = [{"turn": 360, "from": -180, "robot_from": 0}, None]
            for path in (named, numbered):
                info = recording(path)
                if path == named:
                    info["robot_type"] = "piper"
                for lane in ("observation.state", "action"):
                    axis = info["features"][lane]
                    axis.update(units=["degrees", "counts"], wraps=wraps)
                    if path == numbered:
                        axis.pop("names")
                (path / "meta" / "info.json").write_text(json.dumps(info))

            for first, other in ((named, numbered), (numbered, named)):
                with self.subTest(first=first.name):
                    out = seq.train(Policy, dataset=[first, other], out=folder / f"on-{first.name}", say=lambda _: None)
                    profile = trained.about(out)["robot_io"]
                    self.assertEqual(profile["action"]["grippers"], [1])
                    for lane in ("state", "action"):
                        self.assertEqual(profile[lane]["names"], ["joint_1", "gripper"])
                        self.assertEqual(profile[lane]["names_source"], "numbered")
                        self.assertEqual(profile[lane]["units"], ["degrees", "counts"])
                        self.assertEqual(profile[lane]["wraps"], wraps)
                    self.assertIsNone(profile["robot_type"])
                    self.assertIsNone(profile["arms"])

            meta = numbered / "meta" / "info.json"
            recorded = json.loads(meta.read_text())
            for field, value in (("wraps", [{**wraps[0], "from": -90}, None]),
                                 ("units", ["radians", "counts"]), ("units", None)):
                with self.subTest(field=field, value=value):
                    altered = json.loads(json.dumps(recorded))
                    axis = altered["features"]["observation.state"]
                    if value is None:
                        axis.pop(field)
                    else:
                        axis[field] = value
                    meta.write_text(json.dumps(altered))
                    with self.assertRaisesRegex(InvalidRequest, "its robot I/O differs"):
                        seq.train(Policy, dataset=[named, numbered], out=folder / "refused", say=lambda _: None)

            meta.write_text(json.dumps({**recorded, "robot_type": "koch_follower"}))
            with self.assertRaisesRegex(InvalidRequest, "its robot I/O differs"):
                seq.train(Policy, dataset=[named, numbered], out=folder / "refused", say=lambda _: None)

            meta.write_text(json.dumps(recorded))
            swapped = folder / "swapped"
            recording(swapped)
            wrong_order = json.loads((named / "meta" / "info.json").read_text())
            wrong_order["features"]["action"]["names"].reverse()
            (swapped / "meta" / "info.json").write_text(json.dumps(wrong_order))
            with self.assertRaisesRegex(InvalidRequest, "its robot I/O differs"):
                seq.train(Policy, dataset=[numbered, named, swapped], out=folder / "refused", say=lambda _: None)

    def test_where_a_joint_starts_over_goes_from_its_recording_to_the_checkpoint(self):
        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for, statistics

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            info, wraps = recording(data), [{"turn": 360, "from": -180, "robot_from": 0}, None]
            for key in ("observation.state", "action"):
                info["features"][key]["wraps"] = wraps
            (data / "meta" / "info.json").write_text(json.dumps(info))
            supplied, unresolved = infer_robot_io(info)
            self.assertEqual(unresolved, [])
            profile = profile_for(data, supplied=supplied)
            self.assertEqual(profile, supplied)
            said = statistics(RobotEpisodes(data, profile=profile, horizon=1), profile, None)
            self.assertEqual([said[lane]["wraps"] for lane in ("state", "action")], [wraps, wraps])
            # what the platform was told of another recording is not learned under this one's numbers
            del supplied["state"]["wraps"]
            with self.assertRaisesRegex(InvalidRequest, "disagrees .* in state"):
                profile_for(data, supplied=supplied)

    def test_locally_numbered_axes_do_not_advertise_an_arm_to_older_clients(self):
        from seq.run.arms import Kind
        from sequence_ai.engine.robot_io import profile_for

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            joints = list(Kind().joints)
            zeros = np.zeros(len(joints), dtype=np.float32)
            with Writer(data, fps=24) as writer:
                writer.add({"state": zeros}, zeros, at=0)
                writer.end_episode()
            meta = data / "meta" / "info.json"
            info = json.loads(meta.read_text())
            info["robot_type"] = "so101_follower"
            info["features"]["observation.state"]["names"] = ["state"]
            info["features"]["action"].update(names=joints, mode="absolute")
            meta.write_text(json.dumps(info))

            preview, unresolved = infer_robot_io(info)
            self.assertEqual(unresolved, [])
            self.assertEqual(preview["robot_type"], "so101_follower")
            profile = profile_for(data)
            self.assertIsNone(profile["robot_type"])
            self.assertEqual(profile_for(data, keep_robot_type=True)["robot_type"], "so101_follower")
            self.assertEqual(profile["state"]["names_source"], "numbered")
            self.assertEqual(profile["action"]["names"], joints)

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

    def test_two_cameras_with_each_others_name_trade_their_sizes_and_are_other_data(self):
        from sequence_ai.engine.robot_io import RobotEpisodes, profile_for, roles_and_trades, with_names_traded

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "recording"
            recording(data, cameras=("left", "right", "top"))
            roles, both = roles_and_trades(data, {"left": "right", "right": "left"})
            profile = profile_for(data, cameras=roles)
            plain, traded = (RobotEpisodes(data, profile=profile, horizon=1, traded=its) for its in ({}, both))
            self.assertNotEqual(traded.fingerprint(), plain.fingerprint())
            views = [{**view, "shape": [n, n, 3]} for n, view in enumerate(profile["cameras"], 16)]
            sized, (left, right, top) = {**profile, "cameras": views}, (view["shape"] for view in views)
            self.assertEqual([view["shape"] for view in with_names_traded(sized, both)["cameras"]], [right, left, top])
