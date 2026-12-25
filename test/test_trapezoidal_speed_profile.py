"""
Unit test of TrapezoidalSpeedProfile

Author: Shisato Yano
"""

import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../src/components/control/speed_profile")
from trapezoidal_speed_profile import TrapezoidalSpeedProfile


# test instance
spd_prf = TrapezoidalSpeedProfile(10, 2, 100)


def test_init():
    assert spd_prf.max_spd_mps == 10
    assert spd_prf.max_accel_mps2 == 2
    assert spd_prf.distance_m == 100

    assert spd_prf.accel_time_s == 5
    assert spd_prf.decel_time_s == 5
    assert spd_prf.const_time_s == 5

    assert spd_prf.target_speed_mps == 0.0


def test_target_speed_accel_time():
    assert spd_prf.decide_target_speed_mps(0.0, 1.0) == 2.0
    assert spd_prf.decide_target_speed_mps(1.0, 1.0) == 4.0
    assert spd_prf.decide_target_speed_mps(2.0, 1.0) == 6.0
    assert spd_prf.decide_target_speed_mps(3.0, 1.0) == 8.0
    assert spd_prf.decide_target_speed_mps(4.0, 1.0) == 10.0
    assert spd_prf.decide_target_speed_mps(5.0, 1.0) == 10.0


def test_target_speed_const_time():
    assert spd_prf.decide_target_speed_mps(6.0, 1.0) == 10.0
    assert spd_prf.decide_target_speed_mps(7.0, 1.0) == 10.0
    assert spd_prf.decide_target_speed_mps(8.0, 1.0) == 10.0
    assert spd_prf.decide_target_speed_mps(9.0, 1.0) == 10.0
    assert spd_prf.decide_target_speed_mps(10.0, 1.0) == 10.0


def test_target_speed_decel_time():
    assert spd_prf.decide_target_speed_mps(11.0, 1.0) == 8.0
    assert spd_prf.decide_target_speed_mps(12.0, 1.0) == 6.0
    assert spd_prf.decide_target_speed_mps(13.0, 1.0) == 4.0
    assert spd_prf.decide_target_speed_mps(14.0, 1.0) == 2.0
    assert spd_prf.decide_target_speed_mps(15.0, 1.0) == 0.0
    assert spd_prf.decide_target_speed_mps(16.0, 1.0) == 0.0


def _travelled_distance_and_peak(profile, delta_time_sec=0.01):
    elapsed_time_sec, distance_m, peak_mps = 0.0, 0.0, 0.0
    total_time_sec = profile.accel_time_s + profile.const_time_s + profile.decel_time_s
    while elapsed_time_sec < total_time_sec + 1.0:
        elapsed_time_sec += delta_time_sec
        speed_mps = profile.decide_target_speed_mps(elapsed_time_sec, delta_time_sec)
        distance_m += speed_mps * delta_time_sec
        peak_mps = max(peak_mps, speed_mps)
    return distance_m, peak_mps, speed_mps


@pytest.mark.parametrize("distance_m", [100, 50, 40, 25, 10, 2])
def test_travelled_distance_matches_course_distance(distance_m):
    # 10 m/s at 2 m/s^2 needs 50 m to speed up and stop again
    profile = TrapezoidalSpeedProfile(10, 2, distance_m)
    travelled_m, peak_mps, last_mps = _travelled_distance_and_peak(profile)

    assert travelled_m == pytest.approx(distance_m, rel=0.02)
    assert peak_mps <= 10
    assert last_mps == 0.0


def test_short_distance_becomes_triangle():
    profile = TrapezoidalSpeedProfile(10, 2, 8)

    # peak^2 / accel = distance
    assert profile.peak_spd_mps == pytest.approx(4.0)
    assert profile.accel_time_s == pytest.approx(2.0)
    assert profile.decel_time_s == pytest.approx(2.0)
    assert profile.const_time_s == pytest.approx(0.0)
    assert profile.max_spd_mps == 10


def test_zero_distance_stays_stopped():
    profile = TrapezoidalSpeedProfile(10, 2, 0)

    assert profile.peak_spd_mps == 0.0
    assert profile.decide_target_speed_mps(0.1, 0.1) == 0.0
    assert profile.decide_target_speed_mps(1.0, 0.1) == 0.0


def test_negative_distance_is_rejected():
    with pytest.raises(ValueError, match="distance_m must not be negative"):
        TrapezoidalSpeedProfile(10, 2, -5)

