"""
Test of A* path planning and navigation simulation

Author: Shreyansh Shethia
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/simulations/path_planning/astar_hybrid_path_planning")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/plan/astar_hybrid")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/mapping/grid")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/visualization")
import astar_hybrid_path_planning
from astar_hybrid_path_planner import AStarHybridPathPlanner
from grid_line_cells import cells_on_segment
from min_max import MinMax


def test_simulation(tmp_path):
    astar_hybrid_path_planning.show_plot = False
    astar_hybrid_path_planning.output_dir = str(tmp_path)
    astar_hybrid_path_planning.main()

    assert (tmp_path / "map.json").exists()
    assert (tmp_path / "path.json").exists()

def test_no_step_of_the_path_passes_through_an_obstacle(tmp_path):
    # 40 m x 20 m map with 0.5 m cells. A wall one cell thick stands at x = 20 m
    # from y = 4 m to y = 16 m, between the start and the goal, with a gap of 4 m
    # below it and above it.
    grid = np.zeros((40, 80))
    grid[8:32, 40] = 1
    map_file = tmp_path / "map.npy"
    path_file = tmp_path / "path.json"
    np.save(map_file, grid)

    AStarHybridPathPlanner(
        (2.25, 10.25, 0.0), (37.25, 10.25, 0.0), str(map_file),
        x_lim=MinMax(0, 40), y_lim=MinMax(0, 20),
        path_filename=str(path_file), visualize=False,
    )

    with open(path_file) as f:
        path = json.load(f)
    assert len(path) > 1
    # The path stays inside the map, so every cell index below is a cell of the grid
    assert all(0.0 <= x < 40.0 and 0.0 <= y < 20.0 for x, y, _ in path)
    for (x1, y1, _), (x2, y2, _) in zip(path, path[1:]):
        for grid_x, grid_y in cells_on_segment((x1, y1), (x2, y2), 0.0, 0.0, 0.5):
            assert grid[grid_y, grid_x] == 0
