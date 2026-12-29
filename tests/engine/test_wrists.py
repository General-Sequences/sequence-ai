# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""Whose arm each wrist camera of a dataset is on (engine/wrists.py): said where the two have each other's name, and of
nothing else."""
import copy
import time
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("av")

from sequence_ai.engine.lerobot_check import check  # noqa: E402
from sequence_ai.engine.wrists import Wrists, swapped  # noqa: E402
from tests.engine import _two_arms  # noqa: E402
from tests.engine._two_arms import (  # noqa: E402
    FPS,
    HIGH,
    LEFT,
    NAMES,
    RIGHT,
    RIGHT_WAY,
    TOP,
    TURNS,
    WIDE,
    WRONG_WAY,
    on,
    table,
    turned,
)


def recorded(folder, sees, **how):
    found = check(_two_arms.recorded(folder, sees, **how))
    assert not found.wrong, found.wrong
    return found


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_two_cameras_with_each_others_name_are_said_to_be_and_when_to_see_it(tmp_path, version):
    said = swapped(recorded(tmp_path / "towels", WRONG_WAY, version=version))
    assert (said["left"], said["right"]) == ("left_wrist", "right_wrist")
    turns, alone = turned(TURNS * 2), set()
    assert 1 <= len(said["seen"]) <= 3
    for each in said["seen"]:
        begin, end = round(each["from"] * FPS), round(each["to"] * FPS)
        during = turns[begin:end]
        assert set(during) <= {each["moves"], "none"} and during.count(each["moves"]) > 0.75 * len(during), during
        assert 0.4 <= each["to"] - each["from"] <= 2.0
        alone.add((each["episode"], each["moves"]))
    assert all(0 <= n < 3 and arm in ("left", "right") for n, arm in alone)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_two_cameras_with_their_own_names_are_not_said_a_word_of(tmp_path, version):
    assert swapped(recorded(tmp_path / "towels", RIGHT_WAY, version=version)) is None


def black_mat(part, i, turn, camera):
    """What a camera sees of a towel on a black mat: nothing at all but for the towel, and its own fingers."""
    out = np.zeros_like(part)
    out[70:, 100:150] = part[70:, 100:150] // 2 + 90
    out[90:, 5:25] = 200
    out[90:, 135:155] = 190
    return out


def test_on_a_black_mat_it_is_told_by_what_there_is_to_see(tmp_path):
    wrong = recorded(tmp_path / "wrong", WRONG_WAY, draw=black_mat)
    assert swapped(wrong)["right"] == "right_wrist"
    assert swapped(recorded(tmp_path / "right", RIGHT_WAY, draw=black_mat)) is None


def cloth(part, i, turn, camera):
    """A cloth that is folded before a camera while any arm moves: most of its picture, not all."""
    if turn != "none":
        begin = 30 + 5 * (i % 100)
        part[30:, 20:] = table(9)[begin:begin + HIGH - 30, 20:WIDE]
    return part


@pytest.mark.parametrize("why, sees, how", [
    ("both move at once", WRONG_WAY, {"turns": ("both", "none") * 3}),
    ("neither moves", WRONG_WAY, {"turns": ("none",) * 4}),
    ("one arm alone does", WRONG_WAY, {"turns": ("left", "none", "both") * 2}),
    ("there is one camera on a wrist", dict(zip((TOP, LEFT), (None, "right"))), {}),
    ("both are on the left arm", on("left", "left"), {}),
    ("both are on the right arm", on("right", "right"), {}),
    ("the left one stands", on(None, "left"), {}),
    ("the right one stands", on("right", None), {}),
    ("both stand", on(None, None), {}),
    ("one stands before a cloth", on(None, "left"), {"draw": cloth}),
    ("the pictures are black", WRONG_WAY, {"draw": lambda part, *_: part * 0}),
    ("they are one shade", WRONG_WAY, {"draw": lambda part, *_: part * 0 + 180}),
    ("a lamp goes on", on(None, None), {"draw": lambda part, i, *_: part // 2 + i % 7 * 15}),
    ("no joint says whose it is", WRONG_WAY, {"names": [f"motor_{i}" for i in range(14)]}),
    ("no number is named", WRONG_WAY, {"names": None}),
])
def test_where_it_cannot_be_told_not_a_word_is_said(tmp_path, why, sees, how):
    assert swapped(recorded(tmp_path / "towels", sees, **how)) is None, why


def test_a_camera_that_is_on_the_arm_in_some_episodes_alone_is_not_said_to_be(tmp_path):
    """The recordings of two set-ups in one dataset: of either, the other's names are wrong."""
    first, rest = on(None, "right"), WRONG_WAY
    assert swapped(recorded(tmp_path / "towels", [first, rest, rest])) is None
    assert swapped(recorded(tmp_path / "others", [RIGHT_WAY, rest, rest])) is None


def test_one_put_right_that_recorded_on_into_the_same_folder_is_not_said_to_be(tmp_path):
    """Its owner was told, and did as they were told: what they record since is right, however little of it there is."""
    assert swapped(recorded(tmp_path / "towels", [WRONG_WAY] * 8 + [RIGHT_WAY], episodes=9)) is None
    assert swapped(recorded(tmp_path / "others", [WRONG_WAY] * 4 + [RIGHT_WAY], episodes=5)) is None


def test_one_moment_alone_says_nothing_of_an_episode(tmp_path):
    """In the last of nine, two cameras that see nothing else go by see it the right way round for one second."""
    begun, still = Counter(), {}

    def draw(part, i, turn, camera):
        begun[camera] += i == 0
        return part if begun[camera] < 9 or i <= 5 else still.setdefault(camera, part)

    said = swapped(recorded(tmp_path / "towels", [WRONG_WAY] * 8 + [RIGHT_WAY], episodes=9, draw=draw))
    assert said["left"] == "left_wrist" and said["seen"][-1]["episode"] == 7


@pytest.mark.parametrize("episodes", [3, 9])
def test_one_that_was_not_is_seen_to_be_in_its_last_episodes_too(tmp_path, episodes):
    """By which who has it recorded since tells that nobody put its robot right."""
    seen = swapped(recorded(tmp_path / "towels", WRONG_WAY, episodes=episodes))["seen"]
    assert len(seen) <= 3 and seen[-1]["episode"] == episodes - 1
    assert len({(each["episode"], each["from"]) for each in seen}) == len(seen)


def test_no_moment_is_shown_twice(tmp_path):
    """Of one episode alone, that of the last is one of the clearest of all."""
    its = recorded(tmp_path / "towels", WRONG_WAY, episodes=1, turns=("right", "none", "left", "none") * 2)
    seen = [each["from"] for each in swapped(its)["seen"]]
    assert len(set(seen)) == len(seen) > 1


def test_the_joints_are_told_by_their_names_in_a_list_in_a_list_too(tmp_path):
    assert swapped(recorded(tmp_path / "towels", WRONG_WAY, names=[NAMES]))["left"] == "left_wrist"


def test_of_more_cameras_on_a_hand_none_is_taken_for_the_one(tmp_path):
    four = {f"observation.images.{arm}_wrist_{eye}": on for arm, on in (("left", "right"), ("right", "left"))
            for eye in ("left", "right")}
    assert swapped(recorded(tmp_path / "towels", four)) is None


def test_what_cannot_be_looked_at_says_nothing_and_never_fails(tmp_path):
    found = recorded(tmp_path / "towels", WRONG_WAY)
    assert swapped(found) and swapped(found, seconds=0) is None             # before any is looked at
    video = found.folder / f"videos/{LEFT}/chunk-000/file-000.mp4"
    whole = video.read_bytes()
    for held in (whole[:len(whole) // 2], b"no video at all", b""):
        video.write_bytes(held)
        assert swapped(found) is None
    video.unlink()
    assert swapped(found) is None


def test_an_episode_that_is_broken_is_not_looked_at(tmp_path):
    found = copy.copy(recorded(tmp_path / "towels", WRONG_WAY))
    found.wrong = [{"episode": 0, "file": "", "why": "its video is cut short"}]
    assert {n for _, n, _ in Wrists(found).moments} == {1, 2}
    found.wrong = [{"episode": None, "file": "", "why": "it has no action"}]
    assert not Wrists(found).moments and swapped(found) is None


def test_no_more_of_the_videos_is_read_than_it_asks_for(tmp_path):
    """The platform fetches those parts of each file alone: the rest of it is not there."""
    found = recorded(tmp_path / "towels", WRONG_WAY)
    said, whole, asked = swapped(found), {}, []
    for camera in (LEFT, RIGHT):
        path = f"videos/{camera}/chunk-000/file-000.mp4"
        whole[path] = held = (found.folder / path).read_bytes()
        table_at = held.index(b"moov") - 4
        (found.folder / path).write_bytes(bytes(held.index(b"mdat") + 4) + bytes(table_at - held.index(b"mdat") - 4)
                                          + held[table_at:])
        with open(found.folder / path, "r+b") as f:
            f.write(held[:held.index(b"mdat") + 4])

    def bring(spans):
        asked.append(spans)
        for path, parts in spans.items():
            with open(found.folder / path, "r+b") as f:
                for begin, n in parts:
                    f.seek(begin)
                    f.write(whole[path][begin:begin + n])

    assert swapped(found) is None                                           # of videos whose pictures are not there
    assert swapped(found, bring=bring) == said
    assert len(asked) == 2 and all(set(each) == set(whole) for each in asked)   # its last episodes by themselves too
    assert all(sum(n for _, n in parts) < len(whole[path]) / 2 for each in asked for path, parts in each.items())


def test_what_brings_them_may_fail_or_be_late(tmp_path):
    found = recorded(tmp_path / "towels", WRONG_WAY)

    def fails(spans):
        raise OSError("its store does not answer")

    assert swapped(found, bring=fails) is None
    assert swapped(found, seconds=0.2, bring=lambda spans: time.sleep(0.3)) is None


def test_what_its_last_episodes_show_is_not_waited_for(tmp_path):
    found, asked = recorded(tmp_path / "towels", WRONG_WAY, episodes=9), []

    def once(spans):
        asked.append(spans)
        if len(asked) > 1:
            raise OSError("its store does not answer")

    said = swapped(found, bring=once)
    assert len(asked) == 2 and (said["left"], len(said["seen"])) == ("left_wrist", 3)
