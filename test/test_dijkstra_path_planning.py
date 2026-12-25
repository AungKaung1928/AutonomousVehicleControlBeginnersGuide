"""
Test of Dijkstra path planning and navigation simulation

Author: Ashish Varma
"""

import json
from pathlib import Path
import sys
import pytest

from path_planning_checks import assert_course_planned

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/simulations/path_planning/dijkstra_path_planning")
import dijkstra_path_planning
from dijkstra_path_planner import DijkstraPathPlanner
from min_max import MinMax


def test_simulation(tmp_path):
    dijkstra_path_planning.show_plot = False
    dijkstra_path_planning.output_dir = str(tmp_path)

    course, obst_list = dijkstra_path_planning.main()

    assert (tmp_path / "map.json").exists()
    assert (tmp_path / "path.json").exists()
    assert_course_planned(course, obst_list, start_m=(0, 0), goal_m=(50, -10))


@pytest.mark.parametrize("point", [(-0.5, 0.5), (0.5, -0.5), (4.5, 0.5), (0.5, 4.5)])
def test_start_or_goal_outside_the_map_raises_value_error(tmp_path, point):
    # 4 x 4 free cells of 1 m from (0, 0). Each point is half a cell outside.
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps([[0, 0, 0, 0]] * 4), encoding="utf-8")

    with pytest.raises(ValueError):
        DijkstraPathPlanner(point, (3.5, 3.5), str(map_file), x_lim=MinMax(0, 4), y_lim=MinMax(0, 4),
                            path_filename=str(tmp_path / "path.json"))
    with pytest.raises(ValueError):
        DijkstraPathPlanner((0.5, 0.5), point, str(map_file), x_lim=MinMax(0, 4), y_lim=MinMax(0, 4),
                            path_filename=str(tmp_path / "path.json"))
    assert not (tmp_path / "path.json").exists()


def test_start_and_goal_inside_the_map_give_a_path_between_their_cells(tmp_path):
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps([[0, 0, 0, 0]] * 4), encoding="utf-8")

    planner = DijkstraPathPlanner((0.5, 0.5), (3.5, 3.5), str(map_file), x_lim=MinMax(0, 4), y_lim=MinMax(0, 4),
                                  path_filename=str(tmp_path / "path.json"))

    assert tuple(planner.path[0]) == (0, 0)
    assert tuple(planner.path[-1]) == (3, 3)

