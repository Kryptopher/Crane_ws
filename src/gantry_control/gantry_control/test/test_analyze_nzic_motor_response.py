import math

import numpy as np

from analyze_nzic_motor_response import (
    fit_stationary_start_state,
    modal_terminal_amplitude_mm,
)


def test_no_trolley_motion_preserves_modal_amplitude():
    omega = 3.3
    time_s = np.linspace(0.0, 2.0, 201)
    amplitude = modal_terminal_amplitude_mm(
        time_s, np.zeros_like(time_s), 20.0, 350.0, omega)
    assert math.isclose(
        amplitude,
        math.hypot(20.0, 350.0 / omega),
        rel_tol=1.0e-12,
    )


def test_full_period_velocity_pulse_has_zero_modal_effect():
    omega = 3.3
    period = 2.0 * math.pi / omega
    amplitude = modal_terminal_amplitude_mm(
        np.asarray((0.0, period)),
        np.asarray((100.0, 100.0)),
        0.0,
        0.0,
        omega,
    )
    assert amplitude < 1.0e-10


def test_stationary_fit_recovers_start_state():
    omega = 3.3
    time_s = np.linspace(-0.9, -0.01, 90)
    expected_position = 20.0
    expected_velocity = 350.0
    swing_mm = (
        expected_position * np.cos(omega * time_s)
        + expected_velocity * np.sin(omega * time_s) / omega
    )
    position, velocity, rmse = fit_stationary_start_state(
        time_s, swing_mm, omega)
    assert math.isclose(position, expected_position, abs_tol=1.0e-10)
    assert math.isclose(velocity, expected_velocity, abs_tol=1.0e-10)
    assert rmse < 1.0e-10
