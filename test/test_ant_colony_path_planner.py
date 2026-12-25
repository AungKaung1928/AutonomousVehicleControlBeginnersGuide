"""
test_ant_colony_path_planner.py

Author: xbsheng
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src/components/plan/aco"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "src/components/visualization"))
from ant_colony_path_planner import AntColonyPathPlanner  # noqa: E402
from min_max import MinMax  # noqa: E402


def test_remove_cycles_cuts_out_loop_at_revisited_cell() -> None:
    path = [(0, 0), (1, 0), (2, 0), (1, 0), (1, 1)]

    assert AntColonyPathPlanner._remove_cycles(path) == [(0, 0), (1, 0), (1, 1)]


def test_prune_collinear_keeps_endpoints_and_corner() -> None:
    path = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2)]

    assert AntColonyPathPlanner._prune_collinear(path) == [(0, 0), (2, 0), (4, 2)]


def test_densify_path_rounds_intermediate_cells() -> None:
    path = [(0, 0), (10, 0)]

    dense = AntColonyPathPlanner._densify_path(path, max_step_cells=4)

    assert dense == [(0, 0), (3, 0), (7, 0), (10, 0)]

@pytest.mark.parametrize(
    "point",
    [(-0.5, 1.5), (1.5, -0.5), (10.5, 1.5), (1.5, 10.5)],
    ids=["left", "below", "right", "above"],
)
def test_start_or_goal_just_outside_the_map_is_rejected(tmp_path, point) -> None:
    # 10 x 10 free cells of 1 m from (0, 0). Each point is half a cell outside.
    map_file = tmp_path / "map.npy"
    np.save(map_file, np.zeros((10, 10)))
    limits = {"x_lim": MinMax(0, 10), "y_lim": MinMax(0, 10)}

    with pytest.raises(ValueError, match="Start point is outside the map"):
        AntColonyPathPlanner(point, (8.5, 8.5), str(map_file), **limits)
    with pytest.raises(ValueError, match="Goal point is outside the map"):
        AntColonyPathPlanner((1.5, 1.5), point, str(map_file), **limits)
