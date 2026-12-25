"""
Unit test of State

Author: Shisato Yano
"""

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pytest
import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/state")
from state import State


# test instance
state = State(0.0, 1.0, np.deg2rad(90), 3.0, 'b')


def test_initialization():
    assert round(state.STOP_SPEED_MPS, 1) == 0.1
    assert round(state.MAX_SPEED_MPS, 1) == 16.7
    assert round(state.MIN_SPEED_MPS, 1) == -2.8
    assert state.DRAW_COLOR == 'b'
    assert state.x_history[0] == 0.0
    assert state.y_history[0] == 1.0


def test_get_x_m():
    assert state.get_x_m() == 0.0


def test_get_y_m():
    assert state.get_y_m() == 1.0


def test_x_y_yaw():
    x_y_yaw_array = state.x_y_yaw()
    assert x_y_yaw_array[0, 0] == 0.0
    assert x_y_yaw_array[1, 0] == 1.0
    assert x_y_yaw_array[2, 0] == np.deg2rad(90)


def test_get_speed():
    assert round(state.get_speed_mps(), 1) == 3.0
    assert round(state.get_speed_kmph(), 1) == 10.8


def test_update():
    state.update(1.0, 0.0, 1.0)
    updated_x_y_yaw = state.x_y_yaw()
    assert round(updated_x_y_yaw[0, 0], 1) == 0.0
    assert round(updated_x_y_yaw[1, 0], 1) == 4.5
    assert round(updated_x_y_yaw[2, 0], 1) == round(np.deg2rad(90), 1)
    assert round(state.get_speed_mps(), 1) == 4.0
    assert round(state.get_speed_kmph(), 1) == 14.4
    assert round(state.x_history[-1], 1) == 0.0
    assert round(state.y_history[-1], 1) == 4.5


def test_stop_speed():
    state.update(-3.91, 0.0, 1.0)
    assert round(state.get_speed_mps(), 1) == 0.0
    assert round(state.get_speed_kmph(), 1) == 0.0


def test_max_speed():
    state.update(16.8, 0.0, 1.0)
    assert round(state.get_speed_mps(), 1) == 16.7
    assert round(state.get_speed_kmph(), 1) == 60.0


def test_min_speed():
    state.update(-19.6, 0.0, 1.0)
    assert round(state.get_speed_mps(), 1) == -2.8
    assert round(state.get_speed_kmph(), 1) == -10.0


def test_draw():
    plt.clf()
    plt.close()
    
    figure = plt.figure(figsize=(8, 8))
    axes = figure.add_subplot(111)
    state.draw(axes, [])


def test_start_from_rest_with_small_acceleration():
    # 1.0 m/s^2 adds 0.1 m/s per 0.1 s step, less than the stop speed of 0.5 km/h (0.139 m/s)
    rest_state = State()
    for _ in range(10):
        rest_state.update(1.0, 0.0, 0.1)
    assert rest_state.get_speed_mps() == pytest.approx(1.0)
    assert rest_state.get_x_m() == pytest.approx(0.5)


def test_braking_below_stop_speed_stops():
    moving_state = State(speed_mps=0.2)
    moving_state.update(-1.0, 0.0, 0.1)
    assert moving_state.get_speed_mps() == 0.0

    coasting_state = State(speed_mps=0.1)
    coasting_state.update(0.0, 0.0, 0.1)
    assert coasting_state.get_speed_mps() == 0.0


def test_held_gentle_brake_keeps_the_vehicle_stopped():
    # the brake stays on after the stop: the vehicle must not start to reverse
    braking_state = State(speed_mps=0.5)
    for _ in range(30):
        braking_state.update(-1.0, 0.0, 0.1)
    assert braking_state.get_speed_mps() == 0.0
