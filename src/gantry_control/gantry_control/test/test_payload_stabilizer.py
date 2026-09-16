import sys

import pytest

from payload_stabilizer import (
    PayloadStabilizer,
    initial_filtered_measurement,
    parse_args,
)


@pytest.mark.parametrize('controller', ('phased-pd', 'lqg'))
def test_direct_angle_controllers_initialize_filter_in_degrees(controller):
    assert initial_filtered_measurement(controller, 142.45, 9.11) == 9.11


def test_legacy_controller_initializes_filter_in_millimetres():
    assert initial_filtered_measurement('legacy-pd', 142.45, 9.11) == 142.45


def test_default_control_rate_matches_encoder_rate(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['payload_stabilizer.py'])
    assert parse_args().rate_hz == 200.0


def test_cart_offset_hold_bypasses_velocity_slew():
    stabilizer = PayloadStabilizer.__new__(PayloadStabilizer)
    stabilizer.active_axes = ('x', 'y')
    stabilizer._last_cmd_mm_s = {'x': 45.0, 'y': -10.0}
    stabilizer._last_control_wall = 1.0

    now = 1.005
    cmd, status = stabilizer._apply_command_safety_and_slew(
        {'x': 0.0, 'y': 0.0}, 'cart_offset_hold', now)

    assert cmd == {'x': 0.0, 'y': 0.0}
    assert stabilizer._last_cmd_mm_s == {'x': 0.0, 'y': 0.0}
    assert stabilizer._last_control_wall == now
    assert status == 'cart_offset_hard_stop'
