"""
Unit tests for genetic_algorithm_path_planner.py

Author: Dimpi79
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/plan/ga")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/visualization")
from genetic_algorithm_path_planner import (  # noqa: E402
    GeneticAlgorithmPathPlanner,
    catmull_rom_spline,
    curvature_cost,
    path_length,
)
from min_max import MinMax  # noqa: E402


def test_catmull_rom_spline_passes_through_control_points():
    points = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])

    spline = catmull_rom_spline(points, samples_per_segment=10)

    assert spline.shape == (21, 2)
    assert spline[[0, 10, 20]] == pytest.approx(points)


def test_catmull_rom_spline_interpolates_between_evenly_spaced_points():
    points = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])

    spline = catmull_rom_spline(points, samples_per_segment=10)

    assert spline[10:20, 0] == pytest.approx(np.arange(2.0, 3.0, 0.1))


def test_path_length_uses_euclidean_distance():
    path = np.array([[0.0, 0.0], [3.0, 4.0]])

    assert path_length(path) == pytest.approx(5.0)


def test_curvature_cost_is_zero_for_a_straight_path():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])

    assert curvature_cost(path) == pytest.approx(0.0, abs=1e-6)


def test_curvature_cost_squares_turning_angles():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

    assert curvature_cost(path) == pytest.approx((np.pi / 2) ** 2)

@pytest.mark.parametrize(
    "point",
    [(-0.5, 1.5), (1.5, -0.5), (10.5, 1.5), (1.5, 10.5)],
    ids=["left", "below", "right", "above"],
)
def test_start_or_goal_just_outside_the_map_is_rejected(tmp_path, point):
    # 10 x 10 free cells of 1 m from (0, 0). Each point is half a cell outside.
    map_file = tmp_path / "map.npy"
    np.save(map_file, np.zeros((10, 10)))
    limits = {"x_lim": MinMax(0, 10), "y_lim": MinMax(0, 10)}

    with pytest.raises(ValueError, match="Start point is outside the map"):
        GeneticAlgorithmPathPlanner(point, (8.5, 8.5), str(map_file), **limits)
    with pytest.raises(ValueError, match="Goal point is outside the map"):
        GeneticAlgorithmPathPlanner((1.5, 1.5), point, str(map_file), **limits)
