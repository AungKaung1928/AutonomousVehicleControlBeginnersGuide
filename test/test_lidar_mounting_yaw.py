"""
Test of Omni directional LiDAR with a mounting yaw angle

Author: qwist1233-cpu
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/sensors")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/sensors/lidar")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/state")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/obstacle")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/mapping/polar_histogram")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/detection/l_shape_fitting")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/vehicle")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/visualization")
from omni_directional_lidar import OmniDirectionalLidar
from sensor_parameters import SensorParameters
from state import State
from obstacle import Obstacle
from obstacle_list import ObstacleList
from sensors import Sensors
from polar_histogram_mapper import PolarHistogramMapper
from l_shape_fitting_detector import LShapeFittingDetector
from four_wheels_vehicle import FourWheelsVehicle
from vehicle_specification import VehicleSpecification


def _noiseless_points(mount_yaw_deg: float, vehicle_yaw_deg: float = 0.0) -> tuple[npt.NDArray[np.float64], SensorParameters]:
    # one 2 m x 2 m obstacle in front of the vehicle, its near face at x = 9 m
    obst_list = ObstacleList()
    obst_list.add_obstacle(Obstacle(State(x_m=10.0, y_m=0.0), length_m=1.0, width_m=1.0))

    params = SensorParameters(lon_m=0.0, lat_m=0.0, yaw_deg=mount_yaw_deg,
                              angle_std_scale=0.0, dist_std_rate=0.0)
    lidar = OmniDirectionalLidar(obst_list, params)

    state = State(x_m=0.0, y_m=0.0, yaw_rad=np.deg2rad(vehicle_yaw_deg))
    lidar.install(state)
    lidar.update(state)

    points = np.array([p.get_transformed_data(0.0, 0.0, params.INST_YAW_RAD, 0.0, 0.0, state.get_yaw_rad())
                       for p in lidar.get_point_cloud()])
    return points, params


def test_points_lie_on_obstacle_face_without_mounting_yaw():
    points, _ = _noiseless_points(mount_yaw_deg=0.0)
    assert len(points) > 0
    assert np.allclose(points[:, 0], 9.0, atol=0.05)
    assert np.all(np.abs(points[:, 1]) <= 1.0 + 1e-6)


def test_points_lie_on_obstacle_face_with_mounting_yaw():
    points, _ = _noiseless_points(mount_yaw_deg=30.0)
    assert len(points) > 0
    assert np.allclose(points[:, 0], 9.0, atol=0.05)
    assert np.all(np.abs(points[:, 1]) <= 1.0 + 1e-6)


def test_points_lie_on_obstacle_face_with_vehicle_and_mounting_yaw():
    points, _ = _noiseless_points(mount_yaw_deg=30.0, vehicle_yaw_deg=10.0)
    assert len(points) > 0
    assert np.allclose(points[:, 0], 9.0, atol=0.05)
    assert np.all(np.abs(points[:, 1]) <= 1.0 + 1e-6)


def test_sensor_odometry_includes_mounting_yaw():
    _, params = _noiseless_points(mount_yaw_deg=30.0, vehicle_yaw_deg=10.0)
    yaw_rad = np.arctan2(params.curr_sensor_tf[1, 0], params.curr_sensor_tf[0, 0])
    assert np.isclose(yaw_rad, np.deg2rad(40.0))


def test_points_lie_on_obstacle_face_after_vehicle_turned_several_times():
    # the vehicle yaw is not normalized while it drives, so it can be several turns away from 0
    for vehicle_yaw_deg in [720.0, -720.0, 1090.0]:
        points, _ = _noiseless_points(mount_yaw_deg=30.0, vehicle_yaw_deg=vehicle_yaw_deg)
        assert len(points) > 0
        assert np.allclose(points[:, 0], 9.0, atol=0.05)
        assert np.all(np.abs(points[:, 1]) <= 1.0 + 1e-6)


def _vehicle_facing_obstacle(mount_yaw_deg: float) -> FourWheelsVehicle:
    # the vehicle at the origin with yaw 0, one 2 m x 2 m obstacle straight ahead at (10, 0)
    obst_list = ObstacleList()
    obst_list.add_obstacle(Obstacle(State(x_m=10.0, y_m=0.0), length_m=1.0, width_m=1.0))

    params = SensorParameters(lon_m=0.0, lat_m=0.0, yaw_deg=mount_yaw_deg,
                              angle_std_scale=0.0, dist_std_rate=0.0)
    lidar = OmniDirectionalLidar(obst_list, params)
    mapper = PolarHistogramMapper(sensor_params=params, num_sectors=72, smoothing_window=1)
    vehicle = FourWheelsVehicle(State(), VehicleSpecification(), sensors=Sensors(lidar=lidar),
                                mapper=mapper, detector=LShapeFittingDetector())
    vehicle.update(0.1)
    return vehicle


def test_polar_histogram_peak_is_ahead_of_vehicle_with_mounting_yaw():
    for mount_yaw_deg in [0.0, 30.0, 90.0]:
        histogram = _vehicle_facing_obstacle(mount_yaw_deg).mapper.get_histogram()
        peak_index = int(np.argmax(histogram.get_raw_density()))
        # sectors are 5 deg wide, so the obstacle straight ahead peaks in the sector next to 0 deg
        assert abs(histogram.sector_center_angle_rad(peak_index)) <= np.deg2rad(2.5) + 1e-9


def test_detected_rectangle_is_drawn_on_obstacle_with_mounting_yaw():
    for mount_yaw_deg in [0.0, 30.0, 90.0]:
        vehicle = _vehicle_facing_obstacle(mount_yaw_deg)
        elems = []
        vehicle._draw_detection_data(plt.figure().add_subplot(111), elems, vehicle.state)
        plt.close()

        # one rectangle: elems are its contour and its center point, on the near face x = 9 m
        assert len(elems) == 2
        assert np.isclose(elems[1].get_xdata()[0], 9.0, atol=0.05)
        assert np.isclose(elems[1].get_ydata()[0], 0.0, atol=0.05)
