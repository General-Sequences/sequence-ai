# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import numpy as np
import pytest

if sys.version_info < (3, 10):          # before the contract is imported, which needs 3.10 too
    pytest.skip("a policy is served on Python 3.10 or later", allow_module_level=True)

from sequence_ai.base.episode import Episode
from sequence_ai.engine.convert import ConversionError
from sequence_ai.engine.data_plane import Refused
from sequence_ai.engine.lerobot_check import LeRobotStateGuard

DEGREES = np.array([30, 62, -105, -36, 110, 40, 70], dtype=np.float64)
RADIANS = np.r_[np.deg2rad(DEGREES[:-1]), DEGREES[-1] / 100]
SPAN_DEG = np.array([8, 13, 24, 10, 25, 12, 15], dtype=np.float64)
SPAN_RAD = np.r_[np.deg2rad(SPAN_DEG[:-1]), SPAN_DEG[-1] / 100]


def _check(center, span):
    stats = {"observation.state": {"min": center - span, "max": center + span}}
    return LeRobotStateGuard(SimpleNamespace(steps=[object(), SimpleNamespace(stats=stats)]))


@pytest.mark.parametrize("center,span,given", [
    (DEGREES, SPAN_DEG, np.r_[RADIANS[:-1], DEGREES[-1]]),
    (RADIANS, SPAN_RAD, np.r_[DEGREES[:-1], RADIANS[-1]]),
    (DEGREES, SPAN_DEG, np.r_[DEGREES[:-1], RADIANS[-1]]),
    (RADIANS, SPAN_RAD, np.r_[RADIANS[:-1], DEGREES[-1]]),
    (DEGREES, SPAN_DEG, np.r_[DEGREES[5::-1], DEGREES[-1]]),
])
def test_the_first_reading_in_different_units_or_order_is_refused(center, span, given):
    guard = _check(center, span)
    episode = Episode("wrong")
    with pytest.raises(ConversionError, match="units and joint order") as raised:
        guard.check(given, episode)
    assert Refused.of(raised.value).status == 400
    assert Refused.of(raised.value).details == {"reason": "observation"}
    assert episode.local == {}


def test_one_joint_far_outside_any_expected_reading_is_refused():
    guard = _check(DEGREES, SPAN_DEG)
    far = DEGREES.copy()
    far[2] = 777
    with pytest.raises(ConversionError, match="units and joint order"):
        guard.check(far, Episode("wrong"))


@pytest.mark.parametrize("center,span", [(DEGREES, SPAN_DEG), (RADIANS, SPAN_RAD)])
def test_a_first_reading_a_little_past_the_recording_range_is_allowed(center, span):
    guard = _check(center, span)
    guard.check(center + 1.4 * span, Episode("good"))
    np.testing.assert_allclose(guard.center, center)


def test_warmup_and_one_robot_do_not_validate_another_robots_first_frame():
    guard = _check(DEGREES, SPAN_DEG)
    guard.check(guard.center, Episode("sample"))
    one = Episode("one")
    guard.check(DEGREES, one)
    guard.check(RADIANS, one)
    with pytest.raises(ConversionError):
        guard.check(RADIANS, Episode("another"))


def test_mean_and_standard_deviation_supply_a_range_when_minimum_and_maximum_are_absent():
    stats = {"observation.state": {"mean": DEGREES, "std": SPAN_DEG / 3}}
    guard = LeRobotStateGuard(SimpleNamespace(steps=[SimpleNamespace(stats=stats)]))
    guard.check(DEGREES, Episode("good"))
    with pytest.raises(ConversionError):
        guard.check(RADIANS, Episode("wrong"))


@pytest.mark.parametrize("given", [[1, 2], ["joint"] * 7, [np.nan] * 7])
def test_a_malformed_first_reading_is_a_client_error(given):
    guard = _check(DEGREES, SPAN_DEG)
    with pytest.raises(ConversionError, match="7 finite joint values") as raised:
        guard.check(given, Episode("bad"))
    assert Refused.of(raised.value).status == 400


def test_a_checkpoint_without_state_statistics_keeps_its_existing_behavior():
    guard = LeRobotStateGuard(SimpleNamespace(steps=[object()]))
    assert guard.center is None
    guard.check(None, Episode("old"))


def test_a_numeric_reading_within_both_scales_stays_valid():
    guard = _check(np.r_[DEGREES[:-1], 45], np.r_[SPAN_DEG[:-1], 45])
    guard.check(np.r_[DEGREES[:-1], 0.6], Episode("in_range"))
