"""
Unit test of cubic_spline_course.py

Author: Hassan Rehman
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/course/cubic_spline_course")
from cubic_spline_course import CubicSplineCourse


def test_short_course_slows_down_once():
    # 5 m course, fewer than 100 points: the speed must fall steadily to 0 at the end
    course = CubicSplineCourse([0.0, 2.5, 5.0], [0.0, 0.0, 0.0], 20)
    speeds = course.speed_array

    assert len(speeds) < 100
    assert speeds[0] > 0.0
    assert speeds[-1] == pytest.approx(0.0)
    for before, after in zip(speeds[:-1], speeds[1:]):
        assert after < before
    assert all(speed > 0.0 for speed in speeds[:-1])


def test_long_course_keeps_full_speed_before_deceleration():
    # 20 m course: the first points still run at the target speed (20 km/h)
    course = CubicSplineCourse([0.0, 10.0, 20.0], [0.0, 0.0, 0.0], 20)
    speeds = course.speed_array

    assert len(speeds) >= 100
    assert speeds[len(speeds) - 101] == pytest.approx(20 / 3.6)
    # the deceleration starts at index 100, 100 points before the end
    assert speeds[100] == pytest.approx(19.8 / 3.6)
    assert speeds[-1] == pytest.approx(0.0)


def test_course_ending_in_reverse_slows_down_to_stop():
    # 27 m forward, a small tip, then back along a line 0.3 m to the side
    course = CubicSplineCourse([0.0, 13.5, 27.0, 27.2, 27.0, 13.5, 0.0],
                               [0.0, 0.0, 0.0, 0.15, 0.3, 0.3, 0.3], 20)
    target_speed_mps = 20 / 3.6
    speeds = [course.point_speed_mps(i) for i in range(course.length())]

    # the course really ends with a reverse section
    assert speeds[-101] == pytest.approx(-target_speed_mps)

    # never faster than the target speed, in either direction
    assert max(abs(speed) for speed in speeds) <= target_speed_mps + 1e-9

    # the reverse speed shrinks point by point over the last 100 points and ends at 0
    last_speeds = speeds[-100:]
    assert all(speed <= 0.0 for speed in last_speeds)
    assert all(abs(after) < abs(before) for before, after in zip(last_speeds, last_speeds[1:]))
    assert speeds[-1] == pytest.approx(0.0)


def test_slowdown_starting_on_switch_back_point_still_stops():
    # the last 100 points start exactly on the switch-back point, whose speed is 0
    course = CubicSplineCourse([0.0, 13.5, 27.0, 27.1, 27.0, 22.1, 17.2],
                               [0.0, 0.0, 0.0, 0.1, 0.2, 0.2, 0.2], 20)
    target_speed_mps = 20 / 3.6
    speeds = [course.point_speed_mps(i) for i in range(course.length())]

    assert speeds[-100] == pytest.approx(0.0)
    assert speeds[-99] < 0.0
    assert max(abs(speed) for speed in speeds) <= target_speed_mps + 1e-9
    assert abs(speeds[-2]) < 0.1
    assert speeds[-1] == pytest.approx(0.0)


def test_forward_ending_after_reverse_section_slows_down_to_stop():
    # two switch-backs: the last 100 points start in reverse and end forward
    course = CubicSplineCourse([0.0, 13.5, 27.0, 27.2, 27.0, 21.0, 15.0, 14.8, 15.0, 15.5, 16.0],
                               [0.0, 0.0, 0.0, 0.15, 0.3, 0.3, 0.3, 0.45, 0.6, 0.6, 0.6], 20)
    target_speed_mps = 20 / 3.6
    speeds = [course.point_speed_mps(i) for i in range(course.length())]

    assert speeds[-100] < 0.0
    assert speeds[-2] > 0.0
    assert max(abs(speed) for speed in speeds) <= target_speed_mps + 1e-9
    assert speeds[-2] < 0.1
    assert speeds[-1] == pytest.approx(0.0)

