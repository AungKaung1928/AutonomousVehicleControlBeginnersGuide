"""
Unit tests for GradientPathPlanner coordinate conversion and boundary gradients.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.append(
    str(Path(__file__).absolute().parent) + "/../src/components/plan/gradient"
)
from gradient_path_planner import GradientPathPlanner


def _make_planner(tmp_path):
    potential_file = tmp_path / "potential.json"
    potential_file.write_text(
        json.dumps(
            {
                "metadata": {
                    "resolution": 1.0,
                    "width": 4,
                    "height": 3,
                    "origin": [0.0, 0.0],
                },
                "goal_pos": [3.5, 1.5],
                "potential_grid": [[0.0, 1.0, 2.0, 3.0]] * 3,
            }
        ),
        encoding="utf-8",
    )
    return GradientPathPlanner(str(potential_file), start=(0.5, 0.5))


def test_world_to_grid_rejects_positions_outside_left_and_bottom_edges(tmp_path):
    planner = _make_planner(tmp_path)

    assert planner._world_to_grid(-0.5, 0.5) is None
    assert planner._world_to_grid(0.5, -0.5) is None
    assert planner._world_to_grid(0.5, 0.5) == (0, 0)


def test_compute_gradient_uses_one_sided_difference_on_left_and_right_edges(tmp_path):
    planner = _make_planner(tmp_path)

    left_grad = tuple(float(g) for g in planner._compute_gradient(0.5, 1.5))
    right_grad = tuple(float(g) for g in planner._compute_gradient(3.5, 1.5))

    assert left_grad == pytest.approx((1.0, 0.0))
    assert right_grad == pytest.approx((1.0, 0.0))


def test_plan_stops_at_a_local_minimum_instead_of_jumping_over_it_until_max_iterations(tmp_path):
    # One row of 0.5 m cells along x. The potential falls to a local minimum at
    # x = 2.25 m, rises to a ridge at x = 4.25 m and falls again to the goal at
    # x = 9.75 m. The two sides of the minimum have different slopes, so the
    # gradient is not zero in its cell. From x = 0.25 m the path walks into the
    # local minimum, and its 0.3 m steps then jump back and forth over it.
    row = [8.0, 6.0, 4.0, 2.0, 1.0, 3.0, 5.0, 7.0, 8.0, 7.0,
           6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.2, 0.0]
    potential_file = tmp_path / "potential.json"
    potential_file.write_text(
        json.dumps(
            {
                "metadata": {
                    "resolution": 0.5,
                    "width": 20,
                    "height": 3,
                    "origin": [0.0, 0.0],
                },
                "goal_pos": [9.75, 0.75],
                "potential_grid": [row] * 3,
            }
        ),
        encoding="utf-8",
    )
    planner = GradientPathPlanner(str(potential_file), start=(0.25, 0.75))

    result = planner.plan()

    assert not result["success"]
    assert result["termination_reason"] == "local_minimum"
    assert result["local_minimum_detected"]
    # 7 steps reach the minimum; stuck_count_limit = 20 more steps confirm it
    assert len(result["path"]) < 50
    assert result["path"][-1][0] == pytest.approx(2.25, abs=0.5)

