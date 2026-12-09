import math
import sys
import time
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from gantry_control.msg import TrajCmd
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

from adaptive_paper_tdf_player import (
    AdaptivePaperTdfPlayer,
    NonzeroIcNotReady,
    PositionPeakSample,
    confirmed_positive_position_peak,
    GantryStateSample,
    TimedPayloadObservation,
    actuator_compensated_profile_start,
    check_args,
    closer_timed_payload_observation,
    coupling_id_doublet_events,
    effective_payload_sample_age_ms,
    fixed_model_delay_s,
    payload_time_at_wall,
    payload_wall_at_time,
    parse_args,
    scaled_nonzero_ic_frequency,
    select_nonzero_ic_shaper_frequency,
    update_payload_clock_calibration,
)
from nonzero_ic_exciter import ExciteCommand
from nonzero_ic_shaper import (
    ActuationDelayModel,
    FreeSwingFrequencyEstimate,
    correct_finite_amplitude_frequency,
    delay_compensated_profile_events,
    estimate_free_swing_frequency,
    fit_free_swing_at_fixed_frequency,
    solve_nonzero_ic_shaper,
    solve_nonzero_ic_five_switch,
    solve_nonzero_ic_three_segment_reversal,
    solve_robust_nonzero_ic_shaper,
)


class _RecordingLogger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)

    def warn(self, message):
        self.messages.append(message)

    def error(self, message):
        self.messages.append(message)


def test_coupling_id_doublet_events_return_to_the_anchor():
    events = coupling_id_doublet_events(1.0, 150.0, 0.65)

    assert [event[0] for event in events] == pytest.approx([0.0, 0.65, 1.30])
    assert [event[1] for event in events] == pytest.approx([150.0, -150.0, 0.0])
    net_travel_mm = sum(
        events[index][1] * (events[index + 1][0] - events[index][0])
        for index in range(len(events) - 1)
    )
    assert net_travel_mm == pytest.approx(0.0)


def test_coupling_id_doublet_events_reverse_the_whole_profile():
    events = coupling_id_doublet_events(-1.0, 150.0, 0.65)
    assert [event[0] for event in events] == pytest.approx([0.0, 0.65, 1.30])
    assert [event[1] for event in events] == pytest.approx([-150.0, 150.0, 0.0])


def test_coupling_id_velocity_and_end_time_are_zero_net_travel():
    player = SimpleNamespace(
        args=SimpleNamespace(profile='coupling-id'),
        direction=1.0,
        vmax_abs_mm_s=150.0,
        tf=0.65,
    )

    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, -0.01) == 0.0
    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, 0.0) == 150.0
    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, 0.649) == 150.0
    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, 0.65) == -150.0
    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, 1.299) == -150.0
    assert AdaptivePaperTdfPlayer._axis_velocity_for_time(player, 1.30) == 0.0
    assert AdaptivePaperTdfPlayer._end_time(player) == pytest.approx(1.30)


def test_frequency_scale_does_not_modify_the_fitted_frequency_value():
    fitted_omega = 3.2242

    assert scaled_nonzero_ic_frequency(fitted_omega, 0.99) == pytest.approx(
        3.191958)
    assert scaled_nonzero_ic_frequency(fitted_omega, 1.00) == pytest.approx(
        fitted_omega)
    assert scaled_nonzero_ic_frequency(fitted_omega, 1.01) == pytest.approx(
        3.256442)
    assert fitted_omega == pytest.approx(3.2242)


def test_fixed_shaper_frequency_overrides_scale_without_changing_fit():
    fitted_omega = 3.2242

    selected = select_nonzero_ic_shaper_frequency(
        fitted_omega_rad_s=fitted_omega,
        scale=1.0,
        fixed_omega_rad_s=3.25,
    )

    assert selected == pytest.approx(3.25)
    assert fitted_omega == pytest.approx(3.2242)


def test_finite_amplitude_correction_is_identity_at_zero_amplitude():
    corrected = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.27,
        amplitude_mm=0.0,
        rope_length_m=0.9017,
    )

    assert corrected.amplitude_angle_rad == 0.0
    assert corrected.correction_factor == 1.0
    assert corrected.small_angle_omega_rad_s == pytest.approx(3.27)


@pytest.mark.parametrize(
    ('amplitude_deg', 'finite_omega', 'expected_small_angle_omega'),
    [
        (7.027629, 3.267464110759542, 3.2705390586721155),
        (11.888572, 3.2616268558019414, 3.270425208444327),
        (17.685630, 3.2514111915934283, 3.270879435106458),
    ],
)
def test_finite_amplitude_correction_matches_measured_rope_sweep(
    amplitude_deg,
    finite_omega,
    expected_small_angle_omega,
):
    rope_length_m = 0.9017
    amplitude_mm = 1000.0 * rope_length_m * math.sin(
        math.radians(amplitude_deg))

    corrected = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=finite_omega,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
    )

    assert math.degrees(corrected.amplitude_angle_rad) == pytest.approx(
        amplitude_deg)
    assert corrected.small_angle_omega_rad_s == pytest.approx(
        expected_small_angle_omega, abs=1.0e-12)


@pytest.mark.parametrize(
    ('omega', 'amplitude_mm', 'rope_length_m'),
    [
        (0.0, 100.0, 0.9017),
        (3.27, float('nan'), 0.9017),
        (3.27, 100.0, 0.0),
        (3.27, 901.7, 0.9017),
    ],
)
def test_finite_amplitude_correction_rejects_invalid_inputs(
    omega,
    amplitude_mm,
    rope_length_m,
):
    with pytest.raises(ValueError):
        correct_finite_amplitude_frequency(
            finite_amplitude_omega_rad_s=omega,
            amplitude_mm=amplitude_mm,
            rope_length_m=rope_length_m,
        )


def test_nonlinearity_gain_defaults_to_the_simple_pendulum():
    rope_length_m = 0.9017
    amplitude_mm = 1000.0 * rope_length_m * math.sin(math.radians(17.4))

    corrected = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2235,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
    )

    assert corrected.nonlinearity_gain == 1.0
    assert corrected.correction_factor == pytest.approx(
        corrected.simple_pendulum_correction_factor)


def test_nonlinearity_gain_scales_only_the_departure_from_unity():
    rope_length_m = 0.9017
    amplitude_mm = 1000.0 * rope_length_m * math.sin(math.radians(17.4))
    gain = 0.0743 / 0.0625

    baseline = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2235,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
    )
    corrected = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2235,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
        nonlinearity_gain=gain,
    )

    assert corrected.simple_pendulum_correction_factor == pytest.approx(
        baseline.simple_pendulum_correction_factor)
    assert corrected.correction_factor == pytest.approx(
        1.0 + gain * (baseline.simple_pendulum_correction_factor - 1.0))
    # The measured coefficient softens more than an ideal point mass, so the
    # corrected small-angle pole must sit above the simple-pendulum value.
    assert (
        corrected.small_angle_omega_rad_s
        > baseline.small_angle_omega_rad_s
    )


def test_nonlinearity_gain_reaches_the_measured_small_angle_pole():
    """The 2026-09-01 batch: 3.2235 rad/s fitted at 17.4 deg free swing.

    The residual window of the same runs measured the true small-angle pole
    directly at 3.2473 rad/s with the cart parked.  The calibrated gain must
    close that gap far better than the ideal simple-pendulum correction.
    """
    rope_length_m = 0.9017
    amplitude_mm = 1000.0 * rope_length_m * math.sin(math.radians(17.4))
    measured_small_angle_omega = 3.2473

    ideal = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2235,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
    )
    calibrated = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2235,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
        nonlinearity_gain=0.0743 / 0.0625,
    )

    ideal_error = abs(ideal.small_angle_omega_rad_s - measured_small_angle_omega)
    calibrated_error = abs(
        calibrated.small_angle_omega_rad_s - measured_small_angle_omega)

    assert calibrated_error < 0.5 * ideal_error
    assert calibrated_error / measured_small_angle_omega < 1.0e-3


def test_measured_angle_reproduces_the_rope_length_path():
    """The displacement path inverts the length the publisher multiplied in.

    Feeding the angle directly must therefore agree with asin(A/L) whenever
    the two configured lengths match -- and, unlike that path, must not depend
    on the length at all.
    """
    rope_length_m = 0.9017
    theta_0 = math.radians(18.35)
    amplitude_mm = 1000.0 * rope_length_m * math.sin(theta_0)

    via_length = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2462,
        amplitude_mm=amplitude_mm,
        rope_length_m=rope_length_m,
        nonlinearity_gain=1.14,
    )
    via_angle = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2462,
        nonlinearity_gain=1.14,
        amplitude_angle_rad=theta_0,
    )

    assert via_angle.amplitude_angle_rad == pytest.approx(theta_0)
    assert via_angle.small_angle_omega_rad_s == pytest.approx(
        via_length.small_angle_omega_rad_s, rel=1e-12)


@pytest.mark.parametrize('rope_length_m', [0.60, 0.9017, 1.40])
def test_measured_angle_path_ignores_rope_length(rope_length_m):
    """A stale or mismatched length cannot bias the angle-based correction."""
    corrected = correct_finite_amplitude_frequency(
        finite_amplitude_omega_rad_s=3.2462,
        amplitude_mm=123.0,
        rope_length_m=rope_length_m,
        nonlinearity_gain=1.14,
        amplitude_angle_rad=math.radians(18.35),
    )

    assert corrected.small_angle_omega_rad_s == pytest.approx(3.2701, abs=1e-4)


def test_correction_requires_an_amplitude_source():
    with pytest.raises(ValueError, match='amplitude_angle_rad'):
        correct_finite_amplitude_frequency(finite_amplitude_omega_rad_s=3.27)


@pytest.mark.parametrize('angle_rad', [float('nan'), 0.5 * math.pi, 2.0])
def test_correction_rejects_invalid_measured_angle(angle_rad):
    with pytest.raises(ValueError):
        correct_finite_amplitude_frequency(
            finite_amplitude_omega_rad_s=3.27,
            amplitude_angle_rad=angle_rad,
        )


@pytest.mark.parametrize('gain', [float('nan'), -0.1])
def test_finite_amplitude_correction_rejects_invalid_gain(gain):
    with pytest.raises(ValueError):
        correct_finite_amplitude_frequency(
            finite_amplitude_omega_rad_s=3.27,
            amplitude_mm=100.0,
            rope_length_m=0.9017,
            nonlinearity_gain=gain,
        )


def test_actuation_delay_model_is_affine_in_the_velocity_step():
    model = ActuationDelayModel(intercept_ms=8.73, slope_ms_per_m_s=8.725)

    assert model.delay_ms(0.0) == pytest.approx(8.73)
    assert model.delay_ms(1000.0) == pytest.approx(8.73 + 8.725)
    # Direction of the step must not matter, only its magnitude.
    assert model.delay_ms(-700.0) == pytest.approx(model.delay_ms(700.0))


@pytest.mark.parametrize(
    ('intercept_ms', 'slope_ms_per_m_s'),
    [(-1.0, 8.725), (8.73, -1.0), (float('nan'), 8.725)],
)
def test_actuation_delay_model_rejects_invalid_parameters(
    intercept_ms,
    slope_ms_per_m_s,
):
    with pytest.raises(ValueError):
        ActuationDelayModel(
            intercept_ms=intercept_ms,
            slope_ms_per_m_s=slope_ms_per_m_s,
        )


def test_delay_compensation_shortens_the_stretched_impulse_spacing():
    """A small opening step followed by a large one is the diagnosed case.

    The 700 mm/s step reaches the motor later than the 58 mm/s step, so the
    realised impulse spacing is stretched.  Compensation must pull the large
    step earlier while leaving the first knot at the service-required zero.
    """
    model = ActuationDelayModel(intercept_ms=8.73, slope_ms_per_m_s=8.725)
    events = ((0.0, 58.0), (1.1985, 700.0), (1.4286, 641.9), (2.6271, 0.0))

    compensated, advances_ms = delay_compensated_profile_events(events, model)

    assert compensated[0][0] == pytest.approx(0.0)
    assert advances_ms[0] == pytest.approx(0.0)
    # Velocities are untouched; only the knot times move.
    assert [knot[1] for knot in compensated] == [knot[1] for knot in events]
    # The 58 -> 700 mm/s step is delayed ~5.6 ms more than the opening step.
    expected_advance_ms = (
        model.delay_ms(700.0 - 58.0) - model.delay_ms(58.0)
    )
    assert advances_ms[1] == pytest.approx(expected_advance_ms)
    assert expected_advance_ms > 0.0
    assert compensated[1][0] < events[1][0]
    # Spacing between the opening pair shrinks by exactly that differential.
    nominal_spacing = events[1][0] - events[0][0]
    realised_spacing = compensated[1][0] - compensated[0][0]
    assert nominal_spacing - realised_spacing == pytest.approx(
        1.0e-3 * expected_advance_ms)


def test_delay_compensation_is_identity_for_equal_steps():
    """A delay common to every switch shifts time only, so nothing moves."""
    model = ActuationDelayModel(intercept_ms=12.0, slope_ms_per_m_s=0.0)
    events = ((0.0, 100.0), (0.9, 200.0), (1.8, 100.0), (2.7, 0.0))

    compensated, advances_ms = delay_compensated_profile_events(events, model)

    for original, adjusted in zip(events, compensated):
        assert adjusted[0] == pytest.approx(original[0])
    assert all(advance == pytest.approx(0.0) for advance in advances_ms)


def test_delay_compensation_rejects_reordered_knots():
    model = ActuationDelayModel(intercept_ms=0.0, slope_ms_per_m_s=90.0)
    # 1 ms apart, but the second step is 700 mm/s larger and so ~63 ms later.
    events = ((0.0, 10.0), (0.001, 700.0), (1.0, 0.0))

    with pytest.raises(ValueError, match='reordered'):
        delay_compensated_profile_events(events, model)


def test_delay_compensation_rejects_empty_and_nonfinite_profiles():
    model = ActuationDelayModel()

    with pytest.raises(ValueError):
        delay_compensated_profile_events((), model)
    with pytest.raises(ValueError):
        delay_compensated_profile_events(((0.0, float('nan')),), model)


def _arming_player(delay_compensation, profile_events):
    """Minimal stand-in exercising ``_arm_controller_timed_profile``."""
    sent = {}

    class Client:
        def service_is_ready(self):
            return True

        def call_async(self, request):
            sent['request'] = request
            return object()

    class Clock:
        def now(self):
            return SimpleNamespace(nanoseconds=1_000_000_000)

    player = SimpleNamespace(
        schedule=SimpleNamespace(A0=0.5, A1=0.5, T=0.9608),
        timed_profile_cli=Client(),
        nonzero_ic_profile_events=profile_events,
        direction=1.0,
        vmax_abs_mm_s=700.0,
        tf=1.5714,
        payload_clock_offset_s=0.0,
        latest_payload_queue_delay_ms=1.0,
        args=SimpleNamespace(
            axis='x',
            timed_profile_delay_compensation=delay_compensation,
            timed_profile_delay_intercept_ms=8.73,
            timed_profile_delay_slope_ms_per_m_s=8.725,
        ),
        get_logger=lambda: _RecordingLogger(),
        get_clock=lambda: Clock(),
    )
    return player, sent


def test_arming_applies_delay_compensation_to_the_sent_profile():
    events = ((0.0, 58.0), (1.1985, 700.0), (1.4286, 641.9), (2.6271, 0.0))
    player, sent = _arming_player(True, events)

    AdaptivePaperTdfPlayer._arm_controller_timed_profile(
        player,
        start_wall=time.monotonic() + 1.0,
        fitted_peak_wall=time.monotonic() + 1.0,
    )

    request = sent['request']
    model = ActuationDelayModel(intercept_ms=8.73, slope_ms_per_m_s=8.725)
    expected, advances_ms = delay_compensated_profile_events(events, model)

    assert request.time_s[0] == pytest.approx(0.0)
    assert request.time_s == pytest.approx([knot[0] for knot in expected])
    assert request.vx_mm_s == pytest.approx([knot[1] for knot in expected])
    assert player.timed_profile_delay_advances_ms == pytest.approx(advances_ms)
    # The large 58 -> 700 mm/s step must be commanded earlier than nominal.
    assert request.time_s[1] < events[1][0]


def test_arming_without_compensation_sends_the_nominal_profile():
    events = ((0.0, 58.0), (1.1985, 700.0), (1.4286, 641.9), (2.6271, 0.0))
    player, sent = _arming_player(False, events)

    AdaptivePaperTdfPlayer._arm_controller_timed_profile(
        player,
        start_wall=time.monotonic() + 1.0,
        fitted_peak_wall=time.monotonic() + 1.0,
    )

    request = sent['request']
    assert request.time_s == pytest.approx([knot[0] for knot in events])
    assert player.timed_profile_delay_advances_ms is None


def test_coupling_id_arming_sends_an_atomic_return_to_anchor_profile():
    sent = {}

    class Client:
        def service_is_ready(self):
            return True

        def call_async(self, request):
            sent['request'] = request
            return object()

    class Clock:
        def now(self):
            return SimpleNamespace(nanoseconds=1_000_000_000)

    player = SimpleNamespace(
        timed_profile_cli=Client(),
        latest_cart_q_mm=200.0,
        direction=1.0,
        vmax_abs_mm_s=150.0,
        tf=0.65,
        payload_clock_offset_s=0.0,
        latest_payload_queue_delay_ms=2.0,
        args=SimpleNamespace(
            axis='x',
            target_distance_mm=97.5,
            workspace_min_mm=0.0,
            workspace_max_mm=1150.0,
            workspace_margin_mm=5.0,
            timed_profile_lead_s=1.0,
        ),
        get_logger=lambda: _RecordingLogger(),
        get_clock=lambda: Clock(),
    )

    now = time.monotonic()
    AdaptivePaperTdfPlayer._arm_coupling_id_profile(player, now)

    request = sent['request']
    assert request.time_s == pytest.approx([0.0, 0.65, 1.30])
    assert request.vx_mm_s == pytest.approx([150.0, -150.0, 0.0])
    assert request.vy_mm_s == pytest.approx([0.0, 0.0, 0.0])
    assert player.timed_profile_start_wall == pytest.approx(now + 1.0)
    assert player.phase == 'arm_profile'


def test_coupling_id_arming_rejects_a_workspace_excursion():
    player = SimpleNamespace(
        timed_profile_cli=SimpleNamespace(service_is_ready=lambda: True),
        latest_cart_q_mm=1100.0,
        direction=1.0,
        vmax_abs_mm_s=150.0,
        tf=0.65,
        args=SimpleNamespace(
            target_distance_mm=97.5,
            workspace_min_mm=0.0,
            workspace_max_mm=1150.0,
            workspace_margin_mm=5.0,
        ),
    )

    with pytest.raises(ValueError, match='leaves the configured workspace'):
        AdaptivePaperTdfPlayer._arm_coupling_id_profile(
            player, time.monotonic())


@pytest.mark.parametrize(
    ('extra_argv', 'accepted'),
    [
        ([], True),
        (['--timed-profile-delay-compensation'], True),
        (['--nonzero-ic-nonlinearity-gain', '1.19'], False),
        (
            [
                '--nonzero-ic-nonlinearity-gain', '1.19',
                '--nonzero-ic-finite-amplitude-correction',
            ],
            True,
        ),
        (
            [
                '--nonzero-ic-nonlinearity-gain', '7.0',
                '--nonzero-ic-finite-amplitude-correction',
            ],
            False,
        ),
        (
            [
                '--timed-profile-delay-compensation',
                '--timed-profile-delay-slope-ms-per-m-s', '-1',
            ],
            False,
        ),
        (
            [
                '--timed-profile-delay-compensation',
                '--timed-profile-delay-intercept-ms', '250',
            ],
            False,
        ),
        (
            [
                '--no-controller-timed-profile',
                '--timed-profile-delay-compensation',
            ],
            False,
        ),
        (['--nonzero-ic-angle-identification'], False),
        (
            [
                '--nonzero-ic-angle-identification',
                '--nonzero-ic-finite-amplitude-correction',
            ],
            True,
        ),
    ],
)
def test_check_args_gates_the_new_calibration_flags(
    monkeypatch,
    extra_argv,
    accepted,
):
    argv = ['prog', '--profile', 'nonzero-ic', '--axis', 'x'] + extra_argv
    monkeypatch.setattr(sys, 'argv', argv)

    assert check_args(parse_args()) is accepted


def test_actuation_lead_advances_profile_relative_to_fitted_peak():
    fitted_peak_wall = 100.500

    assert actuator_compensated_profile_start(
        fitted_peak_wall, 0.0) == pytest.approx(100.500)
    assert actuator_compensated_profile_start(
        fitted_peak_wall, 25.0) == pytest.approx(100.475)


def test_payload_clock_calibration_separates_clock_offset_and_queue_delay():
    offset, delay, reset = update_payload_clock_calibration(
        None, None, payload_time_s=20.0, receive_wall_s=100.0)
    assert offset == pytest.approx(80.0)
    assert delay == pytest.approx(0.0)
    assert reset is False

    offset, delay, reset = update_payload_clock_calibration(
        offset, 20.0, payload_time_s=20.010, receive_wall_s=100.012)
    assert offset == pytest.approx(80.0)
    assert delay == pytest.approx(0.002)
    assert reset is False

    # A cleaner observation lowers the calibrated offset; later excess is
    # measured relative to that floor rather than hidden as sample freshness.
    offset, delay, _ = update_payload_clock_calibration(
        offset, 20.010, payload_time_s=20.020, receive_wall_s=100.019)
    assert offset == pytest.approx(79.999)
    assert delay == pytest.approx(0.0)
    offset, delay, _ = update_payload_clock_calibration(
        offset, 20.020, payload_time_s=20.030, receive_wall_s=100.033)
    assert delay == pytest.approx(0.004)


def test_payload_clock_calibration_restarts_after_source_clock_reset():
    offset, delay, reset = update_payload_clock_calibration(
        80.0, 20.0, payload_time_s=0.2, receive_wall_s=101.0)

    assert offset == pytest.approx(100.8)
    assert delay == pytest.approx(0.0)
    assert reset is True


def test_payload_clock_mapping_is_invertible():
    assert payload_time_at_wall(100.25, 80.0) == pytest.approx(20.25)
    assert payload_wall_at_time(20.25, 80.0) == pytest.approx(100.25)


def test_effective_payload_sample_age_does_not_double_count_transport_age():
    assert effective_payload_sample_age_ms(6.4, 5.4) == pytest.approx(6.4)
    assert effective_payload_sample_age_ms(3.1, 5.5) == pytest.approx(5.5)


def test_effective_payload_sample_age_requires_clock_calibrated_delay():
    assert effective_payload_sample_age_ms(None, 5.0) is None
    assert effective_payload_sample_age_ms(float('nan'), 5.0) is None
    assert effective_payload_sample_age_ms(4.0, None) == pytest.approx(4.0)


def test_nearest_measured_peak_observation_is_kept_separate_from_prediction():
    first = closer_timed_payload_observation(
        None,
        sample_time_s=10.008,
        target_time_s=10.0,
        swing_mm=250.0,
        world_payload_velocity_mm_s=-21.0,
    )
    closer = closer_timed_payload_observation(
        first,
        sample_time_s=9.997,
        target_time_s=10.0,
        swing_mm=252.0,
        world_payload_velocity_mm_s=4.0,
    )
    farther = closer_timed_payload_observation(
        closer,
        sample_time_s=10.006,
        target_time_s=10.0,
        swing_mm=251.0,
        world_payload_velocity_mm_s=-16.0,
    )

    assert isinstance(first, TimedPayloadObservation)
    assert closer.offset_ms == pytest.approx(-3.0)
    assert closer.world_payload_velocity_mm_s == pytest.approx(4.0)
    assert farther is closer


def test_payload_callback_diagnostic_combines_relative_and_cart_velocity():
    player = SimpleNamespace(
        args=SimpleNamespace(axis='x'),
        latest_payload_time=20.004,
        latest_swing_mm=240.0,
        latest_payload_rel_vx_mm_s=-35.0,
        latest_payload_rel_vy_mm_s=0.0,
        timed_profile_start_payload_time=20.000,
        timed_profile_peak_payload_time=20.020,
        nonzero_ic_measured_command_start=None,
        nonzero_ic_measured_peak=None,
    )
    cart = GantryStateSample(
        rx_wall=100.0,
        stamp=100.0,
        x=0.1,
        y=0.0,
        vx=0.012,
        vy=0.0,
    )

    AdaptivePaperTdfPlayer._capture_timed_payload_observations(player, cart)

    assert player.nonzero_ic_measured_command_start.offset_ms == pytest.approx(4.0)
    assert (
        player.nonzero_ic_measured_command_start.world_payload_velocity_mm_s
        == pytest.approx(-23.0)
    )
    assert player.nonzero_ic_measured_peak.offset_ms == pytest.approx(-16.0)


def test_payload_callback_diagnostic_prefers_unfiltered_relative_velocity():
    player = SimpleNamespace(
        args=SimpleNamespace(axis='x'),
        latest_payload_time=20.0,
        latest_swing_mm=240.0,
        latest_payload_rel_vx_mm_s=55.0,
        latest_payload_rel_vy_mm_s=0.0,
        latest_payload_rel_raw_vx_mm_s=3.0,
        latest_payload_rel_raw_vy_mm_s=0.0,
        timed_profile_start_payload_time=20.0,
        timed_profile_peak_payload_time=None,
        nonzero_ic_measured_command_start=None,
        nonzero_ic_measured_peak=None,
    )
    cart = GantryStateSample(
        rx_wall=100.0,
        stamp=100.0,
        x=0.1,
        y=0.0,
        vx=0.002,
        vy=0.0,
    )

    AdaptivePaperTdfPlayer._capture_timed_payload_observations(player, cart)

    assert (
        player.nonzero_ic_measured_command_start.world_payload_velocity_mm_s
        == pytest.approx(5.0)
    )


def test_free_swing_fit_recovers_frequency_and_terminal_state():
    omega = math.sqrt(9.80665 / 0.9)
    amplitude_mm = 72.0
    phase_rad = 0.63
    offset_mm = -3.5
    samples = []
    for index in range(501):
        time_s = index * 0.01
        deterministic_noise_mm = 0.35 * math.sin(17.0 * time_s)
        position_mm = (
            offset_mm
            + amplitude_mm * math.cos(omega * time_s + phase_rad)
            + deterministic_noise_mm
        )
        samples.append((time_s, position_mm))

    estimate = estimate_free_swing_frequency(
        samples,
        omega_min_rad_s=2.6,
        omega_max_rad_s=4.0,
        grid_count=401,
    )
    fitted_position, fitted_velocity = estimate.oscillation_state_at(5.0)
    expected_position = amplitude_mm * math.cos(omega * 5.0 + phase_rad)
    expected_velocity = -amplitude_mm * omega * math.sin(
        omega * 5.0 + phase_rad
    )

    assert estimate.omega_n_rad_s == pytest.approx(omega, abs=2.0e-4)
    assert estimate.amplitude_mm == pytest.approx(amplitude_mm, abs=0.1)
    assert estimate.offset_mm == pytest.approx(offset_mm, abs=0.1)
    assert estimate.normalized_rmse < 0.01
    assert fitted_position == pytest.approx(expected_position, abs=0.1)
    assert fitted_velocity == pytest.approx(expected_velocity, abs=0.5)


def test_free_swing_fit_rejects_an_insufficient_window():
    with pytest.raises(ValueError, match='at least 6'):
        estimate_free_swing_frequency(
            [(0.0, 1.0), (0.1, 2.0)],
            omega_min_rad_s=2.5,
            omega_max_rad_s=4.2,
        )


def test_fixed_frequency_position_fit_recovers_state_without_derivative():
    omega = 3.2955
    amplitude_mm = 105.0
    phase_rad = -0.41
    offset_mm = 2.75
    samples = []
    for index in range(151):
        time_s = index * 0.01
        position_mm = (
            offset_mm
            + amplitude_mm * math.cos(omega * time_s + phase_rad)
            + 0.2 * math.sin(19.0 * time_s)
        )
        samples.append((time_s, position_mm))

    estimate = fit_free_swing_at_fixed_frequency(samples, omega)
    position_mm, velocity_mm_s = estimate.oscillation_state_at(1.5)

    assert estimate.omega_n_rad_s == pytest.approx(omega)
    assert estimate.amplitude_mm == pytest.approx(amplitude_mm, abs=0.1)
    assert position_mm == pytest.approx(
        amplitude_mm * math.cos(omega * 1.5 + phase_rad), abs=0.1)
    assert velocity_mm_s == pytest.approx(
        -amplitude_mm * omega * math.sin(omega * 1.5 + phase_rad),
        abs=0.5,
    )


def test_matches_supplied_matlab_example():
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=100.0,
        initial_payload_velocity_mm_s=20.0,
        maximum_speed_mm_s=240.0,
        omega_n_rad_s=math.pi,
        move_duration_s=600.0 / 240.0,
    )

    assert shaper.A0 == pytest.approx(0.2300448389348808, abs=1.0e-12)
    assert shaper.A1 == pytest.approx(0.7699551610651192, abs=1.0e-12)
    assert shaper.is_forward_only
    assert shaper.switch_time_s == pytest.approx(
        1.7069813556924764, abs=1.0e-12
    )
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1.0e-11)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1.0e-11)


def test_command_has_expected_four_intervals_and_exact_displacement():
    vmax = 240.0
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=100.0,
        initial_payload_velocity_mm_s=20.0,
        maximum_speed_mm_s=vmax,
        omega_n_rad_s=math.pi,
        move_duration_s=2.5,
    )

    assert shaper.gain_at(0.5 * shaper.switch_time_s) == pytest.approx(shaper.A0)
    assert shaper.gain_at(
        0.5 * (shaper.switch_time_s + shaper.move_duration_s)
    ) == pytest.approx(1.0)
    assert shaper.gain_at(
        shaper.move_duration_s + 0.5 * shaper.switch_time_s
    ) == pytest.approx(shaper.A1)
    assert shaper.gain_at(shaper.duration_s) == 0.0

    displacement_mm = vmax * (
        shaper.A0 * shaper.switch_time_s
        + (shaper.move_duration_s - shaper.switch_time_s)
        + shaper.A1 * shaper.switch_time_s
    )
    assert displacement_mm == pytest.approx(600.0, abs=1.0e-10)


def test_nonzero_ic_five_switch_matches_supplied_closed_form_and_matrix():
    shaper = solve_nonzero_ic_five_switch(
        initial_swing_mm=50.0,
        initial_payload_velocity_mm_s=100.0,
        maximum_speed_mm_s=500.0,
        omega_n_rad_s=2.0 * math.pi,
        move_duration_s=0.75,
    )

    theta = np.arange(5, dtype=float) * math.pi / 2.0
    theta_p = 2.0 * math.pi * 0.75
    pulse_phasor = 1.0 - np.exp(-1j * theta_p)
    alpha = 2.0 * math.pi * 50.0 / 500.0
    beta = 100.0 / 500.0
    gamma = (beta + 1j * alpha) / pulse_phasor
    delta = (
        theta_p * np.exp(-1j * theta_p) * gamma - alpha
    ) / pulse_phasor
    matrix = np.vstack((
        np.ones(5),
        np.cos(theta),
        -np.sin(theta),
        theta * np.cos(theta),
        -theta * np.sin(theta),
    ))
    numerical = np.linalg.solve(matrix, np.asarray((
        1.0, gamma.real, gamma.imag, delta.real, delta.imag)))

    assert shaper.impulse_times_s == pytest.approx(
        tuple(theta / (2.0 * math.pi)), abs=1e-12)
    assert shaper.amplitudes == pytest.approx(tuple(numerical), abs=1e-12)
    assert sum(shaper.amplitudes) == pytest.approx(1.0, abs=1e-12)
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1e-9)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1e-9)
    assert shaper.derivative_condition_error == pytest.approx(0.0, abs=1e-12)
    assert not shaper.is_forward_only


def test_nonzero_ic_five_switch_propagates_id_start_state_through_delay():
    omega = 3.2
    delay = 0.8
    x0 = 120.0
    v0 = -40.0
    cosine = math.cos(omega * delay)
    sine = math.sin(omega * delay)
    x_at_command = x0 * cosine + v0 * sine / omega
    v_at_command = -omega * x0 * sine + v0 * cosine
    delayed = solve_nonzero_ic_five_switch(
        initial_swing_mm=x0,
        initial_payload_velocity_mm_s=v0,
        maximum_speed_mm_s=700.0,
        omega_n_rad_s=omega,
        move_duration_s=1.1,
        initial_delay_s=delay,
    )
    direct = solve_nonzero_ic_five_switch(
        initial_swing_mm=x_at_command,
        initial_payload_velocity_mm_s=v_at_command,
        maximum_speed_mm_s=700.0,
        omega_n_rad_s=omega,
        move_duration_s=1.1,
    )
    assert delayed.amplitudes == pytest.approx(direct.amplitudes, abs=1e-12)


def test_nonzero_ic_five_switch_keeps_exact_formula_and_reports_speed_violation():
    with pytest.raises(ValueError, match='exceeds the speed bound'):
        solve_nonzero_ic_five_switch(
            initial_swing_mm=50.0,
            initial_payload_velocity_mm_s=100.0,
            maximum_speed_mm_s=500.0,
            omega_n_rad_s=2.0 * math.pi,
            move_duration_s=0.75,
            maximum_absolute_gain=1.0,
        )


@pytest.mark.parametrize('initial_swing_mm', [80.0, 100.0, 120.0, 140.0])
def test_three_segment_reversal_is_exact_and_speed_bounded(initial_swing_mm):
    result = solve_nonzero_ic_three_segment_reversal(
        initial_swing_mm=initial_swing_mm,
        initial_payload_velocity_mm_s=0.0,
        target_distance_mm=375.0,
        maximum_speed_mm_s=500.0,
        omega_n_rad_s=3.678,
        initial_delay_s=2.0 * math.pi / 3.678,
    )

    assert result.event_positions_mm[0] == pytest.approx(0.0)
    assert result.event_positions_mm[-1] == pytest.approx(375.0, abs=1.0e-8)
    assert max(abs(value) for value in result.velocities_mm_s) <= 500.0
    assert result.velocities_mm_s[0] > 0.0
    assert result.velocities_mm_s[1] < 0.0
    assert result.velocities_mm_s[2] > 0.0
    assert result.terminal_position_residual_mm == pytest.approx(0.0, abs=1.0e-8)
    assert result.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1.0e-8)


def test_three_segment_reversal_rejects_unreachable_speed_bound():
    with pytest.raises(ValueError, match='speed bound'):
        solve_nonzero_ic_three_segment_reversal(
            initial_swing_mm=120.0,
            initial_payload_velocity_mm_s=0.0,
            target_distance_mm=375.0,
            maximum_speed_mm_s=20.0,
            omega_n_rad_s=3.678,
            maximum_segment_duration_s=2.0,
        )

def test_robust_nonzero_ic_schedule_is_forward_only_exact_and_improves_band():
    vmax = 750.0
    move_duration = 1100.0 / vmax
    shaper = solve_robust_nonzero_ic_shaper(
        initial_swing_mm=287.293,
        initial_payload_velocity_mm_s=0.0,
        maximum_speed_mm_s=vmax,
        omega_n_rad_s=3.271088,
        move_duration_s=move_duration,
        frequency_band_fraction=0.05,
    )

    assert sum(shaper.start_amplitudes) == pytest.approx(1.0, abs=1e-10)
    assert sum(shaper.stop_amplitudes) == pytest.approx(1.0, abs=1e-10)
    assert sum(
        amplitude * delay
        for amplitude, delay in zip(
            shaper.start_amplitudes, shaper.impulse_times_s
        )
    ) == pytest.approx(sum(
        amplitude * delay
        for amplitude, delay in zip(
            shaper.stop_amplitudes, shaper.impulse_times_s
        )
    ), abs=1e-10)
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1e-7)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1e-7)
    assert (
        shaper.worst_case_residual_fraction
        < shaper.baseline_worst_case_residual_fraction
    )

    events = shaper.gain_events()
    assert events[0][0] == pytest.approx(0.0)
    assert events[-1] == pytest.approx((shaper.duration_s, 0.0))
    assert all(0.0 <= gain <= 1.0 for _, gain in events)
    displacement = 0.0
    prior_time = 0.0
    prior_gain = 0.0
    for event_time, gain in events:
        displacement += vmax * prior_gain * (event_time - prior_time)
        prior_time = event_time
        prior_gain = gain
    assert displacement == pytest.approx(1100.0, abs=1e-7)


@pytest.mark.parametrize('band', [0.0, 0.25, float('nan')])
def test_robust_nonzero_ic_rejects_invalid_frequency_band(band):
    with pytest.raises(ValueError, match='band fraction'):
        solve_robust_nonzero_ic_shaper(
            initial_swing_mm=287.293,
            initial_payload_velocity_mm_s=0.0,
            maximum_speed_mm_s=750.0,
            omega_n_rad_s=3.271088,
            move_duration_s=1100.0 / 750.0,
            frequency_band_fraction=band,
        )


def test_piecewise_crane_dynamics_finish_at_rest_over_the_trolley():
    omega = math.pi
    vmax = 240.0
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=100.0,
        initial_payload_velocity_mm_s=20.0,
        maximum_speed_mm_s=vmax,
        omega_n_rad_s=omega,
        move_duration_s=2.5,
    )

    # Exact propagation of x_ddot=-omega^2*(x-q), q_dot=u for each
    # constant-velocity interval.  Payload position/velocity and trolley
    # position remain continuous when the commanded velocity switches.
    payload_position = 100.0
    payload_velocity = 20.0
    trolley_position = 0.0
    segments = (
        (shaper.switch_time_s, shaper.A0 * vmax),
        (shaper.move_duration_s - shaper.switch_time_s, vmax),
        (shaper.switch_time_s, shaper.A1 * vmax),
    )
    for duration, trolley_velocity in segments:
        relative_position = payload_position - trolley_position
        relative_velocity = payload_velocity - trolley_velocity
        phase = omega * duration
        next_relative_position = (
            relative_position * math.cos(phase)
            + relative_velocity * math.sin(phase) / omega
        )
        next_relative_velocity = (
            -omega * relative_position * math.sin(phase)
            + relative_velocity * math.cos(phase)
        )
        trolley_position += trolley_velocity * duration
        payload_position = trolley_position + next_relative_position
        payload_velocity = trolley_velocity + next_relative_velocity

    assert trolley_position == pytest.approx(600.0, abs=1.0e-10)
    assert payload_position == pytest.approx(trolley_position, abs=1.0e-10)
    assert payload_velocity == pytest.approx(0.0, abs=1.0e-10)


def test_prescribed_delay_uses_id_start_state_and_finishes_at_rest():
    omega = math.pi
    vmax = 240.0
    delay = 5.25
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=100.0,
        initial_payload_velocity_mm_s=20.0,
        maximum_speed_mm_s=vmax,
        omega_n_rad_s=omega,
        move_duration_s=2.5,
        initial_delay_s=delay,
    )

    # Propagate freely from t0 through tau, then apply the returned local
    # staircase. This independently checks the paper's IC-at-ID-start rule.
    relative_position = 100.0
    relative_velocity = 20.0
    phase = omega * delay
    relative_position, relative_velocity = (
        relative_position * math.cos(phase)
        + relative_velocity * math.sin(phase) / omega,
        -omega * relative_position * math.sin(phase)
        + relative_velocity * math.cos(phase),
    )
    trolley_position = 0.0
    payload_position = relative_position
    payload_velocity = relative_velocity
    segments = (
        (shaper.switch_time_s, shaper.A0 * vmax),
        (shaper.move_duration_s - shaper.switch_time_s, vmax),
        (shaper.switch_time_s, shaper.A1 * vmax),
    )
    for duration, trolley_velocity in segments:
        relative_position = payload_position - trolley_position
        relative_velocity = payload_velocity - trolley_velocity
        phase = omega * duration
        next_relative_position = (
            relative_position * math.cos(phase)
            + relative_velocity * math.sin(phase) / omega
        )
        next_relative_velocity = (
            -omega * relative_position * math.sin(phase)
            + relative_velocity * math.cos(phase)
        )
        trolley_position += trolley_velocity * duration
        payload_position = trolley_position + next_relative_position
        payload_velocity = trolley_velocity + next_relative_velocity

    assert trolley_position == pytest.approx(600.0, abs=1.0e-10)
    assert payload_position == pytest.approx(trolley_position, abs=1.0e-10)
    assert payload_velocity == pytest.approx(0.0, abs=1.0e-10)
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1.0e-10)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1.0e-10)


def test_zero_initial_state_reduces_to_standard_zv():
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=0.0,
        initial_payload_velocity_mm_s=0.0,
        maximum_speed_mm_s=240.0,
        omega_n_rad_s=math.pi,
        move_duration_s=2.5,
    )

    assert (shaper.A0, shaper.A1) == pytest.approx((0.5, 0.5))
    assert shaper.switch_time_s == pytest.approx(1.0)
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1.0e-12)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1.0e-12)


def test_signed_coefficients_are_kept_when_within_command_speed_bound():
    shaper = solve_nonzero_ic_shaper(
        initial_swing_mm=-150.0,
        initial_payload_velocity_mm_s=0.0,
        maximum_speed_mm_s=240.0,
        omega_n_rad_s=math.pi,
        move_duration_s=2.5,
        maximum_absolute_gain=400.0 / 240.0,
    )

    assert shaper.A0 < 0.0
    assert shaper.A1 > 1.0
    assert not shaper.is_forward_only
    assert max(abs(shaper.A0), abs(shaper.A1)) * 240.0 < 400.0
    assert shaper.terminal_position_residual_mm == pytest.approx(0.0, abs=1.0e-11)
    assert shaper.terminal_velocity_residual_mm_s == pytest.approx(0.0, abs=1.0e-11)


def test_signed_solution_is_rejected_only_when_hardware_bound_is_exceeded():
    with pytest.raises(ValueError, match='command-speed bound'):
        solve_nonzero_ic_shaper(
            initial_swing_mm=150.0,
            initial_payload_velocity_mm_s=0.0,
            maximum_speed_mm_s=240.0,
            omega_n_rad_s=math.pi,
            move_duration_s=2.5,
            maximum_absolute_gain=400.0 / 240.0,
        )


def test_negative_world_move_uses_direction_transformed_initial_state():
    positive = solve_nonzero_ic_shaper(
        initial_swing_mm=100.0,
        initial_payload_velocity_mm_s=20.0,
        maximum_speed_mm_s=240.0,
        omega_n_rad_s=math.pi,
        move_duration_s=2.5,
    )
    negative_world = solve_nonzero_ic_shaper(
        initial_swing_mm=(-1.0) * (-100.0),
        initial_payload_velocity_mm_s=(-1.0) * (-20.0),
        maximum_speed_mm_s=240.0,
        omega_n_rad_s=math.pi,
        move_duration_s=2.5,
    )

    assert negative_world == positive


def test_rejects_a_switch_after_the_unshaped_move():
    with pytest.raises(ValueError, match='switch time'):
        solve_nonzero_ic_shaper(
            initial_swing_mm=100.0,
            initial_payload_velocity_mm_s=20.0,
            maximum_speed_mm_s=240.0,
            omega_n_rad_s=math.pi,
            move_duration_s=1.0,
        )


def test_professor_two_switch_allows_separated_rectangular_pulses():
    solution = solve_nonzero_ic_shaper(
        initial_swing_mm=20.0,
        initial_payload_velocity_mm_s=350.0,
        maximum_speed_mm_s=500.0,
        omega_n_rad_s=3.29867226,
        move_duration_s=0.75,
        maximum_absolute_gain=1.0,
        allow_separated_pulses=True,
    )

    assert (solution.A0, solution.A1) == pytest.approx(
        (0.68399214, 0.31600786), abs=1.0e-8)
    assert solution.switch_time_s == pytest.approx(0.89896254, abs=1.0e-8)
    assert np.asarray(solution.gain_events()) == pytest.approx(np.asarray((
        (0.0, 0.68399214),
        (0.75, 0.0),
        (0.89896254, 0.31600786),
        (1.64896254, 0.0),
    )), abs=1.0e-8)
    assert solution.terminal_position_residual_mm == pytest.approx(
        0.0, abs=1.0e-9)
    assert solution.terminal_velocity_residual_mm_s == pytest.approx(
        0.0, abs=1.0e-9)


@pytest.mark.parametrize(
    'override',
    [
        {'maximum_speed_mm_s': 0.0},
        {'omega_n_rad_s': -1.0},
        {'move_duration_s': float('nan')},
    ],
)
def test_rejects_invalid_inputs(override):
    arguments = {
        'initial_swing_mm': 100.0,
        'initial_payload_velocity_mm_s': 20.0,
        'maximum_speed_mm_s': 240.0,
        'omega_n_rad_s': math.pi,
        'move_duration_s': 2.5,
    }
    arguments.update(override)
    with pytest.raises(ValueError):
        solve_nonzero_ic_shaper(**arguments)


def _position_peak_samples(direction=1.0):
    values = [
        (-0.09, -20.0), (-0.08, -10.0), (-0.07, 0.0),
        (-0.06, 30.0), (-0.05, 80.0), (-0.04, 130.0),
        (-0.03, 170.0), (-0.02, 180.0),
        (-0.01, 181.5), (0.00, 181.5), (0.01, 181.5),
        (0.02, 180.9), (0.03, 180.3), (0.04, 179.5),
    ]
    return [
        PositionPeakSample(
            time_s=5.0 + dt,
            swing_mm=direction * swing,
            angle_deg=direction * swing / 10.0,
            cart_velocity_mm_s=0.0,
        )
        for dt, swing in values
    ]


@pytest.mark.parametrize('direction', [1.0, -1.0])
def test_position_peak_detector_backdates_quantized_plateau(direction):
    samples = _position_peak_samples(direction)
    assert confirmed_positive_position_peak(samples[:-3], direction, 10.0) is None
    peak = confirmed_positive_position_peak(samples, direction, 10.0)

    assert peak is not None
    assert peak.time_s == pytest.approx(5.0)
    assert peak.swing_mm == pytest.approx(direction * 181.5)
    assert peak.cart_velocity_mm_s == pytest.approx(0.0)


def test_position_peak_detector_requires_negative_to_positive_lobe():
    samples = _position_peak_samples()[3:]
    assert confirmed_positive_position_peak(samples, 1.0, 10.0) is None


def test_id_start_capture_uses_position_peak_and_preserves_backdated_samples():
    samples = _position_peak_samples()
    player = SimpleNamespace(
        latest_payload_wall=10.04,
        latest_payload_time=5.04,
        payload_clock_offset_s=5.0,
        direction=1.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            nonzero_ic_start_at_peak=True,
            nonzero_ic_min_fit_amplitude_mm=10.0,
            tau=4.0,
        ),
        nonzero_ic_pre_id_peak_samples=samples.copy(),
        nonzero_ic_swing_samples=[(4.0, 10.0)],
        nonzero_ic_angle_samples=[(4.0, 1.0)],
        get_logger=lambda: _RecordingLogger(),
    )
    player._latch_nonzero_ic_id_start = MethodType(
        AdaptivePaperTdfPlayer._latch_nonzero_ic_id_start, player)
    player._current_nonzero_ic_world_state = lambda: pytest.fail(
        'filtered velocity must not define t0')

    captured = AdaptivePaperTdfPlayer._maybe_capture_nonzero_ic_id_start(
        player, now=10.04)

    assert captured is True
    assert player.phase == 'id_hold'
    assert player.nonzero_ic_id_start_payload_time == pytest.approx(5.0)
    assert player.nonzero_ic_id_start_wall == pytest.approx(10.0)
    assert player.nonzero_ic_id_start_measured_swing_mm == pytest.approx(181.5)
    assert player.nonzero_ic_id_start_measured_payload_velocity_mm_s == 0.0
    assert player.nonzero_ic_id_start_peak_confirmation_delay_ms == pytest.approx(40.0)
    assert player.nonzero_ic_swing_samples[0] == pytest.approx((5.0, 181.5))
    assert len(player.nonzero_ic_swing_samples) == 5
    assert player.nonzero_ic_angle_samples[0][0] == pytest.approx(5.0)


def test_fixed_model_five_switch_peak_capture_skips_identification():
    logger = _RecordingLogger()
    player = SimpleNamespace(
        latest_payload_wall=10.04,
        payload_clock_offset_s=5.0,
        nonzero_ic_pre_id_peak_samples=[],
        nonzero_ic_swing_samples=[],
        nonzero_ic_angle_samples=[],
        args=SimpleNamespace(
            tau=4.0,
            nonzero_ic_five_switch=True,
            nonzero_ic_adaptive_frequency=False,
            nonzero_ic_omega_rad_s=3.3,
            nonzero_ic_five_switch_delay_s=5.292467389,
        ),
        get_logger=lambda: logger,
    )

    AdaptivePaperTdfPlayer._latch_nonzero_ic_id_start(
        player,
        now=10.04,
        sample_time_s=5.0,
        world_swing_mm=107.93,
        world_velocity_mm_s=0.0,
        angle_deg=6.78,
        pre_id_samples=[],
        source='position peak',
    )

    assert player.phase == 'wait_peak'
    assert player.id_hold_start_wall == pytest.approx(10.0)
    assert 'no system identification' in logger.messages[-1]


def test_fixed_model_five_switch_uses_prescribed_activation_delay():
    calls = {}
    player = SimpleNamespace(
        latest_payload_wall=104.0,
        latest_payload_queue_delay_ms=20.0,
        latest_payload_encoder_sample_age_ms=2.0,
        nonzero_ic_id_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=True,
            controller_timed_profile=True,
            timed_profile_actuation_lead_ms=0.0,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_adaptive_frequency=False,
            nonzero_ic_robust=False,
            nonzero_ic_five_switch=True,
            nonzero_ic_five_switch_delay_s=5.292467389,
        ),
        phase='wait_peak',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = (
        lambda state_capture_wall_override: calls.update(
            activation=state_capture_wall_override))
    player._arm_controller_timed_profile = (
        lambda start_wall, reference_wall: calls.update(
            start=start_wall, reference=reference_wall))

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.0)

    assert started is False
    assert calls['activation'] == pytest.approx(105.292467389)
    assert calls['start'] == pytest.approx(105.292467389)
    assert calls['reference'] == pytest.approx(105.292467389)


def test_direct_state_hybrid_arms_atomic_profile_after_short_lead():
    calls = {}
    player = SimpleNamespace(
        latest_payload_wall=104.0,
        latest_payload_queue_delay_ms=2.0,
        latest_payload_encoder_sample_age_ms=3.0,
        nonzero_ic_id_start_wall=None,
        nonzero_ic_direct_state_wait_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=True,
            controller_timed_profile=True,
            timed_profile_actuation_lead_ms=0.0,
            timed_profile_lead_s=0.25,
            nonzero_ic_max_payload_queue_delay_ms=25.0,
            nonzero_ic_direct_state_start=True,
            nonzero_ic_direct_state_timeout_s=20.0,
            nonzero_ic_adaptive_frequency=False,
            nonzero_ic_robust=False,
            nonzero_ic_five_switch=True,
            nonzero_ic_two_switch_professor=False,
        ),
        phase='wait_peak',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = (
        lambda state_capture_wall_override: calls.update(
            activation=state_capture_wall_override))
    player._arm_controller_timed_profile = (
        lambda start_wall, reference_wall: calls.update(
            start=start_wall, reference=reference_wall))

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.0)

    assert started is False
    assert calls['activation'] == pytest.approx(104.25)
    assert calls['start'] == pytest.approx(104.25)
    assert calls['reference'] == pytest.approx(104.25)


def test_direct_state_minimum_wait_prevents_early_arm():
    calls = {}
    logger = _RecordingLogger()
    player = SimpleNamespace(
        latest_payload_wall=104.0,
        latest_payload_queue_delay_ms=2.0,
        latest_payload_encoder_sample_age_ms=3.0,
        nonzero_ic_id_start_wall=None,
        nonzero_ic_direct_state_wait_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=True,
            controller_timed_profile=True,
            timed_profile_actuation_lead_ms=0.0,
            timed_profile_lead_s=0.25,
            nonzero_ic_max_payload_queue_delay_ms=25.0,
            nonzero_ic_direct_state_start=True,
            nonzero_ic_direct_state_min_wait_s=8.0,
            nonzero_ic_direct_state_timeout_s=20.0,
            nonzero_ic_adaptive_frequency=False,
            nonzero_ic_robust=False,
            nonzero_ic_five_switch=True,
            nonzero_ic_two_switch_professor=False,
        ),
        phase='wait_peak',
        _last_nonzero_ic_wait_log_wall=-math.inf,
        _last_nonzero_ic_wait_reason='',
        get_logger=lambda: logger,
    )
    player._configure_nonzero_ic_schedule = (
        lambda **_kwargs: calls.update(configured=True))
    player._arm_controller_timed_profile = (
        lambda *_args: calls.update(armed=True))

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.0)

    assert started is False
    assert calls == {}
    assert 'settling delay' in logger.messages[-1]


def test_fixed_model_five_switch_schedule_logs_without_frequency_fit(
    monkeypatch,
):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic',
        '--axis', 'x',
        '--target-distance-mm', '375',
        '--vmax-mm-s', '500',
        '--max-travel-mm', '425',
        '--workspace-min-mm', '0',
        '--workspace-max-mm', '1150',
        '--workspace-margin-mm', '5',
        '--nonzero-ic-max-command-speed-mm-s', '500',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.3',
        '--nonzero-ic-five-switch',
        '--nonzero-ic-five-switch-delay-s', '5.292467389',
        '--excite',
    ])
    args = parse_args()
    logger = _RecordingLogger()
    player = SimpleNamespace(
        args=args,
        direction=1.0,
        vmax_abs_mm_s=500.0,
        tf=0.75,
        nonzero_ic_id_start_wall=100.0,
        nonzero_ic_id_start_payload_time=50.0,
        nonzero_ic_id_start_measured_swing_mm=108.095,
        nonzero_ic_id_start_measured_payload_velocity_mm_s=0.0,
        latest_cart_state_sample=GantryStateSample(
            rx_wall=0.0, stamp=0.0, x=0.03, y=0.0, vx=0.0, vy=0.0),
        latest_gantry_state_sample=None,
        nonzero_ic_predicted_command_start_swing_mm=None,
        nonzero_ic_predicted_command_start_payload_velocity_mm_s=None,
        get_logger=lambda: logger,
    )

    capture_wall = AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=105.292467389)

    assert capture_wall == pytest.approx(105.292467389)
    assert player.schedule.source == 'nonzero_ic_five_switch'
    assert getattr(player, 'nonzero_ic_frequency_estimate', None) is None
    assert player.nonzero_ic_five_switch_solution.minimum_gain >= 0.0
    assert any('gain_range=[0.000000, 0.662222]' in m for m in logger.messages)


def test_direct_five_switch_uses_live_command_start_state_without_delay(
    monkeypatch,
):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic',
        '--axis', 'x',
        '--target-distance-mm', '375',
        '--vmax-mm-s', '500',
        '--max-travel-mm', '425',
        '--workspace-min-mm', '0',
        '--workspace-max-mm', '1150',
        '--workspace-margin-mm', '5',
        '--nonzero-ic-max-command-speed-mm-s', '500',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.3',
        '--nonzero-ic-five-switch',
        '--nonzero-ic-direct-state-start',
        '--no-controller-timed-profile',
        '--no-nonzero-ic-start-at-peak',
        '--excite',
    ])
    args = parse_args()
    player = SimpleNamespace(
        args=args,
        direction=1.0,
        vmax_abs_mm_s=500.0,
        tf=0.75,
        nonzero_ic_id_start_wall=None,
        latest_swing_mm=20.0,
        latest_payload_rel_vx_mm_s=350.0,
        latest_payload_rel_vy_mm_s=0.0,
        latest_cart_state_sample=GantryStateSample(
            rx_wall=0.0, stamp=0.0, x=0.03, y=0.0, vx=0.0, vy=0.0),
        latest_gantry_state_sample=None,
        nonzero_ic_predicted_command_start_swing_mm=None,
        nonzero_ic_predicted_command_start_payload_velocity_mm_s=None,
        get_logger=lambda: _RecordingLogger(),
    )

    capture_wall = AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=100.0)

    assert capture_wall == pytest.approx(100.0)
    assert player.nonzero_ic_initial_swing_mm == pytest.approx(20.0)
    assert player.nonzero_ic_initial_payload_velocity_mm_s == pytest.approx(350.0)
    assert player.nonzero_ic_initial_delay_s == pytest.approx(0.0)
    assert player.schedule.source == 'nonzero_ic_five_switch'


def test_direct_five_switch_gates_projection_then_uses_exact_target_state(
    monkeypatch,
):
    omega = 3.6
    lead_s = 0.25
    target_x_mm = 20.0
    target_v_mm_s = 350.0
    gated_x_mm = 18.0
    gated_v_mm_s = 370.0
    phase = omega * lead_s
    measured_x_mm = (
        gated_x_mm * math.cos(phase)
        - gated_v_mm_s * math.sin(phase) / omega)
    measured_v_mm_s = (
        omega * gated_x_mm * math.sin(phase)
        + gated_v_mm_s * math.cos(phase))
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic', '--axis', 'x',
        '--target-distance-mm', '375', '--vmax-mm-s', '500',
        '--max-travel-mm', '425', '--workspace-min-mm', '0',
        '--workspace-max-mm', '1150', '--workspace-margin-mm', '5',
        '--nonzero-ic-max-command-speed-mm-s', '500',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.3',
        '--nonzero-ic-five-switch', '--nonzero-ic-direct-state-start',
        '--nonzero-ic-direct-use-target-state',
        '--no-nonzero-ic-start-at-peak', '--excite',
        '--excite-omega-rad-s', '3.6',
    ])
    monkeypatch.setattr(
        'adaptive_paper_tdf_player.time.monotonic', lambda: 100.0)
    player = SimpleNamespace(
        args=parse_args(), direction=1.0, vmax_abs_mm_s=500.0, tf=0.75,
        nonzero_ic_id_start_wall=None,
        latest_swing_mm=measured_x_mm,
        latest_payload_rel_vx_mm_s=measured_v_mm_s,
        latest_payload_rel_vy_mm_s=0.0,
        latest_payload_rel_raw_vx_mm_s=measured_v_mm_s,
        latest_payload_queue_delay_ms=0.0,
        latest_payload_encoder_sample_age_ms=0.0,
        latest_cart_state_sample=GantryStateSample(
            rx_wall=0.0, stamp=0.0, x=0.03, y=0.0, vx=0.0, vy=0.0),
        latest_gantry_state_sample=None,
        nonzero_ic_predicted_command_start_swing_mm=None,
        nonzero_ic_predicted_command_start_payload_velocity_mm_s=None,
        get_logger=lambda: _RecordingLogger(),
    )

    AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=100.0 + lead_s)

    assert player.nonzero_ic_initial_swing_mm == pytest.approx(target_x_mm)
    assert player.nonzero_ic_initial_payload_velocity_mm_s == pytest.approx(
        target_v_mm_s)
    assert player.nonzero_ic_predicted_command_start_swing_mm == pytest.approx(
        gated_x_mm)
    assert (
        player.nonzero_ic_predicted_command_start_payload_velocity_mm_s
        == pytest.approx(gated_v_mm_s)
    )
    assert player.nonzero_ic_initial_delay_s == pytest.approx(0.0)


def _direct_two_switch_player(monkeypatch, extra_args, x_mm, v_mm_s):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic', '--axis', 'x',
        '--target-distance-mm', '1100', '--vmax-mm-s', '394',
        '--max-travel-mm', '1120', '--workspace-min-mm', '0',
        '--workspace-max-mm', '1150', '--workspace-margin-mm', '5',
        '--nonzero-ic-max-command-speed-mm-s', '394',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.2623',
        '--nonzero-ic-two-switch-professor',
        '--nonzero-ic-direct-state-start',
        '--nonzero-ic-direct-target-swing-mm', '125.3',
        '--nonzero-ic-direct-target-velocity-mm-s', '0',
        '--nonzero-ic-direct-swing-tolerance-mm', '3',
        '--nonzero-ic-direct-velocity-tolerance-mm-s', '10',
        '--no-nonzero-ic-start-at-peak', '--excite',
        '--excite-omega-rad-s', '3.2623',
        *extra_args,
    ])
    monkeypatch.setattr(
        'adaptive_paper_tdf_player.time.monotonic', lambda: 100.0)
    return SimpleNamespace(
        args=parse_args(), direction=1.0, vmax_abs_mm_s=394.0,
        tf=1100.0 / 394.0,
        nonzero_ic_id_start_wall=None,
        latest_swing_mm=x_mm,
        latest_payload_rel_vx_mm_s=v_mm_s,
        latest_payload_rel_vy_mm_s=0.0,
        latest_payload_rel_raw_vx_mm_s=v_mm_s,
        latest_payload_queue_delay_ms=0.0,
        latest_payload_encoder_sample_age_ms=0.0,
        latest_cart_state_sample=GantryStateSample(
            rx_wall=0.0, stamp=0.0, x=0.03, y=0.0, vx=0.0, vy=0.0),
        latest_gantry_state_sample=None,
        nonzero_ic_predicted_command_start_swing_mm=None,
        nonzero_ic_predicted_command_start_payload_velocity_mm_s=None,
        get_logger=lambda: _RecordingLogger(),
    )


def test_direct_two_switch_zero_ic_design_gates_live_state_then_uses_zv(
    monkeypatch,
):
    player = _direct_two_switch_player(
        monkeypatch, ['--nonzero-ic-design-zero-ic'], 124.0, 4.0)

    AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=100.0)

    omega = 3.2623
    assert player.nonzero_ic_initial_swing_mm == pytest.approx(0.0)
    assert player.nonzero_ic_initial_payload_velocity_mm_s == pytest.approx(0.0)
    assert player.nonzero_ic_predicted_command_start_swing_mm == pytest.approx(
        124.0)
    assert (
        player.nonzero_ic_predicted_command_start_payload_velocity_mm_s
        == pytest.approx(4.0)
    )
    assert player.schedule.source == (
        'nonzero_ic_two_switch_professor_zero_ic_design')
    speeds = [speed for _, speed in player.nonzero_ic_profile_events]
    times = [time_s for time_s, _ in player.nonzero_ic_profile_events]
    assert speeds[0] == pytest.approx(0.5 * 394.0)
    assert times[1] == pytest.approx(math.pi / omega)


def test_direct_two_switch_ic_aware_uses_measured_state(monkeypatch):
    player = _direct_two_switch_player(monkeypatch, [], 124.0, 4.0)

    AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=100.0)

    assert player.nonzero_ic_initial_swing_mm == pytest.approx(124.0)
    assert player.nonzero_ic_initial_payload_velocity_mm_s == pytest.approx(4.0)
    assert player.schedule.source == 'nonzero_ic_two_switch_professor'


_REST_BASELINE_ARGS = [
    'adaptive_paper_tdf_player.py',
    '--profile', 'nonzero-ic', '--axis', 'x',
    '--target-distance-mm', '1100', '--vmax-mm-s', '397',
    '--max-travel-mm', '1150', '--workspace-min-mm', '0',
    '--workspace-max-mm', '1150', '--workspace-margin-mm', '5',
    '--nonzero-ic-max-command-speed-mm-s', '397',
    '--no-nonzero-ic-adaptive-frequency',
    '--nonzero-ic-omega-rad-s', '3.2895',
    '--nonzero-ic-two-switch-professor',
    '--nonzero-ic-direct-state-start', '--no-nonzero-ic-start-at-peak',
    '--nonzero-ic-direct-target-swing-mm', '0',
    '--nonzero-ic-direct-target-velocity-mm-s', '0',
    '--nonzero-ic-direct-swing-tolerance-mm', '3',
    '--nonzero-ic-direct-velocity-tolerance-mm-s', '10',
    '--controller-timed-profile',
]


def test_zero_ic_design_from_rest_is_accepted_without_excite(monkeypatch):
    monkeypatch.setattr(
        sys, 'argv', _REST_BASELINE_ARGS + ['--nonzero-ic-design-zero-ic'])
    assert check_args(parse_args()) is True


def test_ic_aware_direct_start_still_requires_excite(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _REST_BASELINE_ARGS)
    assert check_args(parse_args()) is False


def test_rest_baseline_motion_start_goes_to_direct_gate(monkeypatch):
    monkeypatch.setattr(
        sys, 'argv', _REST_BASELINE_ARGS + ['--nonzero-ic-design-zero-ic'])
    monkeypatch.setattr(
        'adaptive_paper_tdf_player.time.monotonic', lambda: 42.0)
    player = SimpleNamespace(
        args=parse_args(), motion_started=False, exciter=None,
        latest_cart_q_mm=30.0, get_logger=lambda: _RecordingLogger())
    msg = SimpleNamespace(command=TrajCmd.MOTION_START)

    AdaptivePaperTdfPlayer._traj_cmd_cb(player, msg)

    assert player.phase == 'wait_peak'
    assert player.nonzero_ic_direct_state_wait_start_wall == 42.0
    assert player.wall_start is None


def test_zero_ic_design_requires_direct_two_switch(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic', '--axis', 'x',
        '--target-distance-mm', '1100', '--vmax-mm-s', '394',
        '--nonzero-ic-max-command-speed-mm-s', '394',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.2623',
        '--nonzero-ic-two-switch-professor',
        '--nonzero-ic-design-zero-ic',
        '--excite',
    ])
    assert check_args(parse_args()) is False


def test_direct_five_switch_waits_outside_live_state_window(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic',
        '--axis', 'x',
        '--target-distance-mm', '375',
        '--vmax-mm-s', '500',
        '--nonzero-ic-max-command-speed-mm-s', '500',
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', '3.3',
        '--nonzero-ic-five-switch',
        '--nonzero-ic-direct-state-start',
        '--no-controller-timed-profile',
        '--no-nonzero-ic-start-at-peak',
        '--excite',
    ])
    player = SimpleNamespace(
        args=parse_args(),
        direction=1.0,
        vmax_abs_mm_s=500.0,
        tf=0.75,
        nonzero_ic_id_start_wall=None,
        latest_swing_mm=40.0,
        latest_payload_rel_vx_mm_s=350.0,
        latest_payload_rel_vy_mm_s=0.0,
        latest_cart_state_sample=GantryStateSample(
            rx_wall=0.0, stamp=0.0, x=0.03, y=0.0, vx=0.0, vy=0.0),
        latest_gantry_state_sample=None,
    )

    with pytest.raises(NonzeroIcNotReady, match='measured command-start state'):
        AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
            player, state_capture_wall_override=100.0)



def test_paper_schedule_uses_captured_id_start_state_not_fitted_phase(monkeypatch):
    estimate = FreeSwingFrequencyEstimate(
        omega_n_rad_s=3.28,
        offset_mm=-0.6,
        cosine_coefficient_mm=276.6,
        sine_coefficient_mm=-123.8 / 3.28,
        amplitude_mm=279.2,
        rmse_mm=3.1,
        normalized_rmse=0.011,
        reference_time_s=100.0,
        window_duration_s=4.0,
        sample_count=400,
    )
    arguments = {}

    def capture_solver(**kwargs):
        arguments.update(kwargs)
        raise ValueError('captured solver arguments')

    monkeypatch.setattr(
        sys.modules[AdaptivePaperTdfPlayer.__module__],
        'solve_nonzero_ic_shaper', capture_solver)
    player = SimpleNamespace(
        latest_payload_time=104.0,
        latest_payload_wall=204.0,
        payload_clock_offset_s=100.0,
        nonzero_ic_id_start_wall=200.0,
        nonzero_ic_id_start_payload_time=100.0,
        nonzero_ic_id_start_measured_swing_mm=279.8,
        nonzero_ic_id_start_measured_payload_velocity_mm_s=7.6,
        args=SimpleNamespace(
            nonzero_ic_adaptive_frequency=True,
            nonzero_ic_robust=False,
            controller_timed_profile=True,
            timed_profile_actuation_lead_ms=0.0,
            initial_swing_mm=None,
            initial_payload_velocity_mm_s=None,
            nonzero_ic_start_at_peak=True,
            nonzero_ic_finite_amplitude_correction=False,
            nonzero_ic_shaper_frequency_scale=1.0,
            nonzero_ic_shaper_omega_rad_s=0.0,
            nonzero_ic_max_command_speed_mm_s=750.0,
        ),
        direction=1.0,
        vmax_abs_mm_s=750.0,
        tf=1100.0 / 750.0,
    )
    player._update_nonzero_ic_frequency_estimate = lambda: estimate

    with pytest.raises(ValueError, match='captured solver arguments'):
        AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
            player, state_capture_wall_override=205.0)

    assert arguments['initial_swing_mm'] == pytest.approx(279.8)
    assert arguments['initial_payload_velocity_mm_s'] == pytest.approx(7.6)
    assert arguments['initial_delay_s'] == pytest.approx(5.0)
    assert arguments['omega_n_rad_s'] == pytest.approx(3.28)


def test_nonzero_profile_uses_state_capture_time_not_pre_fit_timer_time():
    class Logger:
        def info(self, _message):
            pass

    player = SimpleNamespace(
        latest_payload_wall=10.0,
        args=SimpleNamespace(payload_fresh_timeout=0.25, excite=False),
        phase='wait_peak',
        wall_start=None,
        latest_cart_q_mm=50.0,
        final_zero_wall=1.0,
        residual_samples=[(0.0, 1.0)],
        get_logger=lambda: Logger(),
    )
    player._configure_nonzero_ic_schedule = lambda: 10.085

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player,
        now=10.0,
    )

    assert started
    assert player.wall_start == pytest.approx(10.085)
    assert player.start_cart_q_mm == pytest.approx(50.0)
    assert player.residual_samples == []


@pytest.mark.parametrize(
    ('direction', 'expected_wall'),
    ((1.0, 102.0), (-1.0, 101.0)),
)
def test_controller_timed_start_selects_peak_in_direction_of_travel(
    direction,
    expected_wall,
):
    estimate = FreeSwingFrequencyEstimate(
        omega_n_rad_s=math.pi,
        offset_mm=0.0,
        cosine_coefficient_mm=100.0,
        sine_coefficient_mm=0.0,
        amplitude_mm=100.0,
        rmse_mm=0.1,
        normalized_rmse=0.001,
        reference_time_s=0.0,
        window_duration_s=5.0,
        sample_count=501,
    )
    player = SimpleNamespace(
        latest_payload_time=0.0,
        latest_payload_wall=100.0,
        payload_clock_offset_s=100.0,
        direction=direction,
    )

    start_wall = AdaptivePaperTdfPlayer._next_positive_peak_wall(
        player,
        estimate,
        earliest_wall=100.25,
    )

    assert start_wall == pytest.approx(expected_wall)


def test_controller_profile_lead_does_not_change_fitted_peak_state():
    calls = {}

    class Logger:
        def info(self, _message):
            pass

    player = SimpleNamespace(
        latest_payload_wall=10.0,
        latest_payload_queue_delay_ms=0.5,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            timed_profile_lead_s=0.25,
            timed_profile_actuation_lead_ms=25.0,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_robust=True,
        ),
        phase='wait_peak',
        get_logger=lambda: Logger(),
    )
    estimate = object()
    player._update_nonzero_ic_frequency_estimate = lambda: estimate

    def next_peak(received_estimate, earliest_wall):
        calls['next_peak'] = (received_estimate, earliest_wall)
        return 12.0

    player._next_positive_peak_wall = next_peak
    player._configure_nonzero_ic_schedule = lambda state_capture_wall_override: (
        calls.update(state_capture=state_capture_wall_override)
    )
    player._arm_controller_timed_profile = lambda start_wall, fitted_peak_wall: (
        calls.update(start=start_wall, peak=fitted_peak_wall)
    )

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player,
        now=10.0,
    )

    assert started is False
    assert calls['next_peak'][0] is estimate
    # Keep the configured service lead after subtracting the actuator advance.
    assert calls['next_peak'][1] == pytest.approx(10.275)
    # The state remains projected to the physical peak, while the controller
    # schedule is issued 25 ms earlier.
    assert calls['state_capture'] == pytest.approx(12.0)
    assert calls['peak'] == pytest.approx(12.0)
    assert calls['start'] == pytest.approx(11.975)


def test_nonrobust_controller_start_does_not_wait_for_a_second_peak():
    calls = {}
    player = SimpleNamespace(
        latest_payload_wall=10.0,
        latest_payload_queue_delay_ms=0.5,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            timed_profile_lead_s=0.25,
            timed_profile_actuation_lead_ms=25.0,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_robust=False,
        ),
        phase='wait_peak',
        get_logger=lambda: _RecordingLogger(),
    )
    player._next_positive_peak_wall = lambda *_args: pytest.fail(
        'nonrobust paper path must not select a second peak')
    player._configure_nonzero_ic_schedule = lambda state_capture_wall_override: (
        calls.update(activation=state_capture_wall_override)
    )
    player._arm_controller_timed_profile = lambda start_wall, reference_wall: (
        calls.update(start=start_wall, reference=reference_wall)
    )

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=10.0)

    assert started is False
    assert calls['activation'] == pytest.approx(10.275)
    assert calls['reference'] == pytest.approx(10.275)
    assert calls['start'] == pytest.approx(10.25)

def test_nonrobust_controller_start_is_fixed_five_seconds_after_id_start():
    calls = {}
    player = SimpleNamespace(
        latest_payload_wall=104.08,
        latest_payload_queue_delay_ms=12.0,
        latest_payload_encoder_sample_age_ms=3.0,
        nonzero_ic_id_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            tau=4.0,
            timed_profile_lead_s=1.0,
            timed_profile_actuation_lead_ms=25.0,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_adaptive_frequency=True,
            nonzero_ic_robust=False,
        ),
        phase='wait_peak',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = lambda state_capture_wall_override: (
        calls.update(activation=state_capture_wall_override)
    )
    player._arm_controller_timed_profile = lambda start_wall, reference_wall: (
        calls.update(start=start_wall, reference=reference_wall)
    )

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.08)

    assert started is False
    assert calls['start'] == pytest.approx(104.975)
    assert calls['activation'] == pytest.approx(105.0)
    assert calls['reference'] == pytest.approx(105.0)


def test_timestamped_paper_start_rejects_stale_encoder_data():
    player = SimpleNamespace(
        latest_payload_wall=104.08,
        latest_payload_queue_delay_ms=260.0,
        latest_payload_encoder_sample_age_ms=20.0,
        nonzero_ic_id_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            nonzero_ic_adaptive_frequency=True,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_robust=False,
        ),
        phase='wait_peak',
        wall_start=None,
        _last_nonzero_ic_wait_log_wall=-math.inf,
        _last_nonzero_ic_wait_reason='',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = lambda **_kwargs: pytest.fail(
        'stale timestamped telemetry must not arm the profile')

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.08)

    assert started is False
    assert 'freshness budget' in player._last_nonzero_ic_wait_reason


def test_nonrobust_fixed_start_aborts_if_deadline_is_missed():
    aborted = []
    player = SimpleNamespace(
        latest_payload_wall=104.9,
        latest_payload_queue_delay_ms=0.5,
        nonzero_ic_id_start_wall=100.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            tau=4.0,
            timed_profile_lead_s=1.0,
            timed_profile_actuation_lead_ms=0.0,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
            nonzero_ic_robust=False,
        ),
        phase='wait_peak',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = lambda **_kwargs: pytest.fail(
        'late schedule must not be solved')
    player._abort_without_estimate = lambda *_args, **kwargs: (
        aborted.append(kwargs['reason'])
    )

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player, now=104.9)

    assert started is False
    assert player.wall_start == pytest.approx(104.9)
    assert 'missed fixed ID-start-to-profile deadline' in aborted[0]



def test_controller_profile_waits_for_a_nonqueued_payload_sample():
    player = SimpleNamespace(
        latest_payload_wall=10.0,
        latest_payload_queue_delay_ms=38.0,
        args=SimpleNamespace(
            payload_fresh_timeout=0.25,
            excite=False,
            controller_timed_profile=True,
            nonzero_ic_max_payload_queue_delay_ms=5.0,
        ),
        phase='wait_peak',
        wall_start=None,
        _last_nonzero_ic_wait_log_wall=-math.inf,
        _last_nonzero_ic_wait_reason='',
        get_logger=lambda: _RecordingLogger(),
    )
    player._configure_nonzero_ic_schedule = lambda **_kwargs: pytest.fail(
        'a queued payload sample must not arm the profile')

    started = AdaptivePaperTdfPlayer._maybe_begin_nonzero_ic_profile(
        player,
        now=10.01,
    )

    assert started is False
    assert 'callback queue' in player._last_nonzero_ic_wait_reason


def test_nonzero_profile_publishes_first_command_in_locking_callback():
    published = []
    logged = []
    player = SimpleNamespace(
        done=False,
        start_requested=True,
        motion_started=True,
        _last_stream_wall=None,
        wall_start=None,
        run_start_wall=time.monotonic() - 5.0,
        phase='wait_peak',
        aborted=False,
        final_zero_wall=None,
        schedule=object(),
        args=SimpleNamespace(
            profile='nonzero-ic',
            axis='x',
            residual_window=10.0,
            print_period=0.25,
            excite=False,
        ),
        _last_id_status_print=0.0,
        _runtime_safety_reason=lambda _now: None,
    )
    player._publish_stream = lambda vx, vy: published.append((vx, vy))

    def begin(_now):
        player.wall_start = time.monotonic()
        return True

    player._maybe_begin_nonzero_ic_profile = begin
    player._axis_velocity_for_time = lambda _move_t: 358.0
    player._log_row = lambda move_t, vx, vy: logged.append((move_t, vx, vy))
    player._end_time = lambda: 2.0
    player._is_colleague_profile = lambda: False

    AdaptivePaperTdfPlayer._stream_timer_cb(player)

    assert published[0] == (0.0, 0.0)
    assert published[1] == (358.0, 0.0)
    assert len(logged) == 2
    assert -5.01 < logged[0][0] < -4.99
    assert logged[0][1:] == (0.0, 0.0)
    assert 0.0 <= logged[1][0] < 0.01


def test_encoder_diagnostics_are_decoded_from_publisher_labels():
    fields = (
        'time', 'arduino_ms', 'pitch_raw', 'roll_raw',
        'pitch_count', 'roll_count',
        'imu1_gx_dps', 'imu1_gy_dps', 'imu1_gz_dps',
        'imu2_gx_dps', 'imu2_gy_dps', 'imu2_gz_dps',
        'packet_age_ms', 'packet_seen', 'serial_lines', 'parse_errors',
        'stale', 'wrap_events',
    )
    msg = Float64MultiArray()
    dim = MultiArrayDimension()
    dim.label = ','.join(fields)
    dim.size = len(fields)
    dim.stride = len(fields)
    msg.layout.dim.append(dim)
    msg.data = [
        4.0, 4000.0, 10.0, 20.0, 30.0, 40.0,
        1.1, 1.2, 1.3, 2.1, 2.2, 2.3,
        7.5, 1.0, 1234.0, 2.0, 0.0, 3.0,
    ]
    player = SimpleNamespace(
        latest_enc_diag_wall=None,
        latest_enc_time=None,
        latest_enc_arduino_ms=None,
        latest_enc_pitch_raw=None,
        latest_enc_roll_raw=None,
        latest_enc_pitch_count=None,
        latest_enc_roll_count=None,
        latest_enc_imu1_ax=None,
        latest_enc_imu1_ay=None,
        latest_enc_imu1_az=None,
        latest_enc_imu1_gx=None,
        latest_enc_imu1_gy=None,
        latest_enc_imu1_gz=None,
        latest_enc_imu2_ax=None,
        latest_enc_imu2_ay=None,
        latest_enc_imu2_az=None,
        latest_enc_imu2_gx=None,
        latest_enc_imu2_gy=None,
        latest_enc_imu2_gz=None,
        latest_enc_packet_age_ms=None,
        latest_enc_packet_seen=None,
        latest_enc_serial_lines=None,
        latest_enc_parse_errors=None,
        latest_enc_stale=None,
    )

    AdaptivePaperTdfPlayer._encoder_diag_cb(player, msg)

    assert player.latest_enc_imu1_gx == pytest.approx(1.1)
    assert player.latest_enc_imu2_gz == pytest.approx(2.3)
    assert player.latest_enc_packet_age_ms == pytest.approx(7.5)
    assert player.latest_enc_serial_lines == pytest.approx(1234.0)
    assert player.latest_enc_parse_errors == pytest.approx(2.0)
    assert player.latest_enc_stale == pytest.approx(0.0)


def test_runtime_safety_rejects_stale_gantry_and_excess_actual_travel():
    now = 100.0
    args = SimpleNamespace(
        gantry_fresh_timeout=0.25,
        require_encoder_health=False,
        axis='x',
        workspace_min_mm=0.0,
        workspace_max_mm=1150.0,
        workspace_margin_mm=5.0,
        max_travel_mm=850.0,
    )
    state = SimpleNamespace(rx_wall=99.0, x=0.5, y=0.0)
    player = SimpleNamespace(
        args=args,
        latest_gantry_state_sample=state,
        phase='maneuver',
        start_cart_q_mm=100.0,
        direction=1.0,
    )
    player._encoder_health_ready = lambda _now: True

    reason = AdaptivePaperTdfPlayer._runtime_safety_reason(player, now)
    assert 'gantry state is stale' in reason

    state.rx_wall = now
    state.x = 0.951
    reason = AdaptivePaperTdfPlayer._runtime_safety_reason(player, now)
    assert 'actual travel' in reason


def test_runtime_safety_rejects_unhealthy_encoder_and_workspace_margin():
    now = 100.0
    args = SimpleNamespace(
        gantry_fresh_timeout=0.25,
        require_encoder_health=True,
        axis='x',
        workspace_min_mm=0.0,
        workspace_max_mm=1150.0,
        workspace_margin_mm=5.0,
        max_travel_mm=850.0,
    )
    state = SimpleNamespace(rx_wall=now, x=0.5, y=0.0)
    player = SimpleNamespace(
        args=args,
        latest_gantry_state_sample=state,
        phase='id_hold',
        start_cart_q_mm=None,
        direction=1.0,
    )
    player._encoder_health_ready = lambda _now: False
    reason = AdaptivePaperTdfPlayer._runtime_safety_reason(player, now)
    assert 'encoder diagnostics' in reason

    player._encoder_health_ready = lambda _now: True
    state.x = 0.002
    reason = AdaptivePaperTdfPlayer._runtime_safety_reason(player, now)
    assert 'workspace margin' in reason


def test_excite_phase_hands_off_to_id_start_peak_wait_on_convergence():
    published = []

    class FakeExciter:
        def update(self, now, angle_deg, cart_offset_mm):
            return ExciteCommand(
                velocity_mm_s=0.0,
                amplitude_est_deg=21.0,
                peak_est_deg=21.0,
                angle_rate_deg_s=0.3,
                phase='converged',
                drive_sign=1.0,
                converged=True,
            )

    player = SimpleNamespace(
        args=SimpleNamespace(
            axis='x',
            payload_fresh_timeout=0.25,
            excite_travel_budget_mm=200.0,
            excite_target_angle_deg=21.0,
            tau=5.0,
        ),
        latest_enc_wall=100.45,
        latest_cart_q_mm=500.0,
        excite_start_cart_q_mm=490.0,
        excite_angle_bias_deg=0.0,
        exciter=FakeExciter(),
        _latest_excite_cmd=None,
        phase='excite',
        id_hold_start_wall=None,
        run_start_wall=99.0,
        _last_excite_wait_log_wall=0.0,
        get_logger=lambda: _RecordingLogger(),
        _excite_axis_angle_deg=lambda: 21.0,
        _cart_within_workspace=lambda: True,
        _publish_stream=lambda vx, vy: published.append((vx, vy)),
        _log_row=lambda move_t, vx, vy: None,
    )

    AdaptivePaperTdfPlayer._run_excite_phase(player, now=100.5)

    assert player.phase == 'wait_id_peak'
    assert player.id_hold_start_wall is None
    assert published == [(0.0, 0.0)]
    assert player._latest_excite_cmd.converged


def test_excite_phase_drives_the_axis_until_converged():
    published = []

    class FakeExciter:
        def update(self, now, angle_deg, cart_offset_mm):
            return ExciteCommand(
                velocity_mm_s=133.0,
                amplitude_est_deg=8.0,
                peak_est_deg=8.5,
                angle_rate_deg_s=40.0,
                phase='servo',
                drive_sign=1.0,
            )

    player = SimpleNamespace(
        args=SimpleNamespace(
            axis='x',
            payload_fresh_timeout=0.25,
            excite_travel_budget_mm=200.0,
            excite_target_angle_deg=21.0,
            tau=5.0,
        ),
        latest_enc_wall=100.45,
        latest_cart_q_mm=500.0,
        excite_start_cart_q_mm=490.0,
        excite_angle_bias_deg=0.0,
        exciter=FakeExciter(),
        _latest_excite_cmd=None,
        phase='excite',
        id_hold_start_wall=None,
        run_start_wall=99.0,
        _last_excite_wait_log_wall=0.0,
        get_logger=lambda: _RecordingLogger(),
        _excite_axis_angle_deg=lambda: 12.0,
        _cart_within_workspace=lambda: True,
        _publish_stream=lambda vx, vy: published.append((vx, vy)),
        _log_row=lambda move_t, vx, vy: None,
    )

    AdaptivePaperTdfPlayer._run_excite_phase(player, now=100.5)

    assert player.phase == 'excite'
    assert published == [(133.0, 0.0)]


def test_excite_phase_aborts_when_the_cart_leaves_the_workspace():
    player = SimpleNamespace(
        args=SimpleNamespace(axis='x', payload_fresh_timeout=0.25),
        latest_enc_wall=100.45,
        exciter=SimpleNamespace(),
        phase='excite',
        wall_start=None,
        _last_excite_wait_log_wall=0.0,
        aborted=False,
        get_logger=lambda: _RecordingLogger(),
        _excite_axis_angle_deg=lambda: 5.0,
        _cart_within_workspace=lambda: False,
        _publish_stream=lambda vx, vy: None,
    )

    def abort(move_t, reason=None):
        player.aborted = True
        player.abort_reason = reason

    player._abort_without_estimate = abort
    player._abort_excite = MethodType(AdaptivePaperTdfPlayer._abort_excite, player)

    AdaptivePaperTdfPlayer._run_excite_phase(player, now=100.5)

    assert player.aborted
    assert 'workspace' in player.abort_reason
    # wall_start is anchored so the main loop can collect residual and finish.
    assert player.wall_start == pytest.approx(100.5)
    assert player.phase == 'residual'


def test_id_hold_phase_advances_to_wait_peak_after_tau():
    published = []
    logged = []
    now_ref = time.monotonic()
    player = SimpleNamespace(
        done=False,
        start_requested=True,
        motion_started=True,
        _last_stream_wall=None,
        wall_start=None,
        phase='id_hold',
        aborted=False,
        id_hold_start_wall=now_ref - 6.0,
        run_start_wall=now_ref - 6.0,
        args=SimpleNamespace(profile='nonzero-ic', tau=5.0, excite=True),
        get_logger=lambda: _RecordingLogger(),
        _publish_stream=lambda vx, vy: published.append((vx, vy)),
        _log_row=lambda move_t, vx, vy: logged.append(move_t),
        _runtime_safety_reason=lambda _now: None,
    )

    AdaptivePaperTdfPlayer._stream_timer_cb(player)

    assert player.phase == 'wait_peak'
    assert published == [(0.0, 0.0)]
    assert logged and logged[0] < 0.0


def _excite_argv(*extra):
    return [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic',
        '--excite',
        '--axis', 'x',
        '--target-distance-mm', '800',
        '--vmax-mm-s', '600',
        '--max-travel-mm', '850',
        '--nonzero-ic-max-command-speed-mm-s', '600',
        '--nonzero-ic-adaptive-frequency',
        *extra,
    ]


def test_check_args_accepts_a_valid_excite_invocation(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _excite_argv('--excite-target-angle-deg', '21'))
    assert check_args(parse_args()) is True


def test_check_args_accepts_controller_timed_coupling_id(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'coupling-id',
        '--target-distance-mm', '97.5',
        '--vmax-mm-s', '150',
        '--max-travel-mm', '130',
        '--timed-profile-lead-s', '1.0',
    ])

    args = parse_args()
    assert check_args(args) is True
    assert args.profile == 'coupling-id'


def test_check_args_rejects_coupling_id_without_controller_timing(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [
        'adaptive_paper_tdf_player.py',
        '--profile', 'coupling-id',
        '--target-distance-mm', '97.5',
        '--vmax-mm-s', '150',
        '--max-travel-mm', '130',
        '--no-controller-timed-profile',
    ])

    assert check_args(parse_args()) is False


def test_check_args_accepts_independent_frequency_and_timing_controls(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-shaper-frequency-scale', '1.01',
            '--timed-profile-actuation-lead-ms', '25',
        ),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_shaper_frequency_scale == pytest.approx(1.01)
    assert args.timed_profile_actuation_lead_ms == pytest.approx(25.0)
    assert args.nonzero_ic_max_payload_queue_delay_ms == pytest.approx(15.0)


def test_check_args_accepts_opt_in_finite_amplitude_correction(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv('--nonzero-ic-finite-amplitude-correction'),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_finite_amplitude_correction is True


def test_finite_amplitude_correction_defaults_off(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _excite_argv())
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_finite_amplitude_correction is False


def test_check_args_accepts_opt_in_robust_nonzero_ic(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-robust',
            '--nonzero-ic-robust-band-fraction', '0.05',
            '--timed-profile-lead-s', '1.0',
        ),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_robust is True
    assert args.nonzero_ic_robust_band_fraction == pytest.approx(0.05)


def test_check_args_accepts_separate_nonzero_ic_five_switch_mode(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv('--nonzero-ic-five-switch'),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_five_switch is True
    assert args.nonzero_ic_robust is False
    assert args.nonzero_ic_five_switch_allow_reversal is False


def test_check_args_accepts_fixed_model_five_switch_trial(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.3',
            '--nonzero-ic-five-switch-delay-s', '5.292467389',
        ),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_adaptive_frequency is False
    assert args.nonzero_ic_five_switch_delay_s == pytest.approx(5.292467389)


def test_check_args_accepts_fixed_model_professor_two_switch_trial(
    monkeypatch,
):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-two-switch-professor',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.29867226',
            '--nonzero-ic-two-switch-delay-s', '3.389813516',
        ),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_two_switch_professor is True
    assert args.nonzero_ic_adaptive_frequency is False
    assert args.nonzero_ic_two_switch_delay_s == pytest.approx(3.389813516)


def test_check_args_accepts_peak_started_three_segment_reversal(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-three-segment-reversal',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.678',
            '--controller-timed-profile',
            '--nonzero-ic-start-at-peak',
        ),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_three_segment_reversal is True
    assert args.nonzero_ic_adaptive_frequency is False
    assert fixed_model_delay_s(args) == pytest.approx(2.0 * math.pi / 3.678)


@pytest.mark.parametrize(
    'method_flag',
    ['--nonzero-ic-two-switch-professor', '--nonzero-ic-five-switch'],
)
def test_check_args_accepts_direct_measured_state_professor_trial(
    monkeypatch,
    method_flag,
):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            method_flag,
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.3',
            '--nonzero-ic-direct-state-start',
            '--no-controller-timed-profile',
            '--no-nonzero-ic-start-at-peak',
            '--nonzero-ic-direct-target-swing-mm', '20',
            '--nonzero-ic-direct-target-velocity-mm-s', '350',
        ),
    )

    args = parse_args()
    assert check_args(args) is True
    assert args.nonzero_ic_direct_state_start is True
    assert args.nonzero_ic_direct_target_swing_mm == pytest.approx(20.0)
    assert args.nonzero_ic_direct_target_velocity_mm_s == pytest.approx(350.0)
    assert args.nonzero_ic_direct_state_min_wait_s == pytest.approx(0.0)
    assert args.nonzero_ic_direct_fit_window_s == pytest.approx(0.0)


def test_check_args_accepts_controller_timed_direct_state_trial(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.3',
            '--nonzero-ic-direct-state-start',
            '--nonzero-ic-direct-use-target-state',
            '--controller-timed-profile',
            '--no-nonzero-ic-start-at-peak',
            '--timed-profile-lead-s', '0.25',
        ),
    )

    args = parse_args()
    assert check_args(args) is True
    assert args.controller_timed_profile is True
    assert args.nonzero_ic_direct_use_target_state is True


def test_check_args_rejects_direct_state_start_with_peak_or_delay(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.3',
            '--nonzero-ic-direct-state-start',
            '--no-controller-timed-profile',
            '--nonzero-ic-five-switch-delay-s', '1.0',
        ),
    )

    assert check_args(parse_args()) is False


def test_check_args_rejects_fixed_model_five_switch_without_delay(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--no-nonzero-ic-adaptive-frequency',
            '--nonzero-ic-omega-rad-s', '3.3',
        ),
    )

    assert check_args(parse_args()) is False


def test_check_args_rejects_mixing_five_switch_and_optimizer_modes(monkeypatch):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--nonzero-ic-robust',
        ),
    )
    assert check_args(parse_args()) is False


def test_check_args_rejects_knot_compensation_for_exact_five_switch_mode(
    monkeypatch,
):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-five-switch',
            '--timed-profile-delay-compensation',
        ),
    )
    assert check_args(parse_args()) is False


def test_check_args_rejects_short_controller_lead_for_robust_nonzero_ic(
    monkeypatch,
):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-robust',
            '--timed-profile-lead-s', '0.25',
        ),
    )
    assert check_args(parse_args()) is False


@pytest.mark.parametrize('band', ['0', '0.25', 'nan'])
def test_check_args_rejects_invalid_robust_nonzero_ic_band(monkeypatch, band):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv(
            '--nonzero-ic-robust',
            '--nonzero-ic-robust-band-fraction', band,
        ),
    )
    assert check_args(parse_args()) is False


def test_check_args_accepts_fixed_shaper_frequency_with_adaptive_state_fit(
    monkeypatch,
):
    monkeypatch.setattr(
        sys,
        'argv',
        _excite_argv('--nonzero-ic-shaper-omega-rad-s', '3.25'),
    )
    args = parse_args()

    assert check_args(args) is True
    assert args.nonzero_ic_adaptive_frequency is True
    assert args.nonzero_ic_shaper_omega_rad_s == pytest.approx(3.25)


@pytest.mark.parametrize(
    'argv',
    [
        [
            'adaptive_paper_tdf_player.py',
            '--profile', 'pulse',
            '--nonzero-ic-finite-amplitude-correction',
        ],
        _excite_argv(
            '--nonzero-ic-finite-amplitude-correction',
            '--no-nonzero-ic-adaptive-frequency',
        ),
        _excite_argv(
            '--nonzero-ic-finite-amplitude-correction',
            '--nonzero-ic-shaper-omega-rad-s', '3.27',
        ),
    ],
)
def test_check_args_rejects_incompatible_finite_amplitude_correction(
    monkeypatch,
    argv,
):
    monkeypatch.setattr(sys, 'argv', argv)
    assert check_args(parse_args()) is False


@pytest.mark.parametrize(
    'extra',
    [
        ('--nonzero-ic-shaper-frequency-scale', '0.79'),
        ('--nonzero-ic-shaper-frequency-scale', '1.21'),
        ('--timed-profile-actuation-lead-ms', '-1'),
        ('--timed-profile-actuation-lead-ms', '101'),
        ('--nonzero-ic-max-payload-queue-delay-ms', '-1'),
        ('--nonzero-ic-max-payload-queue-delay-ms', '101'),
        ('--no-controller-timed-profile',
         '--timed-profile-actuation-lead-ms', '25'),
        ('--nonzero-ic-shaper-omega-rad-s', '-1'),
        ('--nonzero-ic-shaper-omega-rad-s', '4.1'),
        ('--nonzero-ic-shaper-omega-rad-s', '3.25',
         '--nonzero-ic-shaper-frequency-scale', '1.01'),
    ],
)
def test_check_args_rejects_bad_frequency_or_timing_controls(
    monkeypatch,
    extra,
):
    monkeypatch.setattr(sys, 'argv', _excite_argv(*extra))
    assert check_args(parse_args()) is False


@pytest.mark.parametrize(
    'extra',
    [
        ('--excite-target-angle-deg', '35', '--excite-abort-angle-deg', '30'),
        ('--excite-speed-mm-s', '900'),
        ('--excite-angle-band-deg', '0.2', '--excite-angle-tolerance-deg', '1.0'),
    ],
)
def test_check_args_rejects_bad_excite_parameters(monkeypatch, extra):
    monkeypatch.setattr(sys, 'argv', _excite_argv(*extra))
    assert check_args(parse_args()) is False


def test_check_args_rejects_excite_outside_nonzero_ic(monkeypatch):
    monkeypatch.setattr(
        sys, 'argv',
        ['adaptive_paper_tdf_player.py', '--profile', 'pulse', '--excite'],
    )
    assert check_args(parse_args()) is False


# --- Professor's robust three-pulse shaper (set 2 robustness experiment) ---

from nonzero_ic_shaper import solve_nonzero_ic_three_pulse_robust  # noqa: E402
from adaptive_paper_tdf_player import precheck_three_pulse  # noqa: E402

_W_NOM = 3.2895
_VMAX_SET2 = 354.9
_TP_SET2 = 1000.0 / _VMAX_SET2


def _three_pulse_residual(solution, omega_true, x0, v0):
    """Undamped residual amplitude (mm) after the last edge at omega_true."""
    vmax = solution.move_duration_s and _VMAX_SET2
    events = []
    for t, a in zip(solution.impulse_times_s, solution.amplitudes):
        events += [(t, a * vmax), (t + solution.move_duration_s, -a * vmax)]
    tf = max(t for t, _ in events)
    p = x0 * math.cos(omega_true * tf) + v0 / omega_true * math.sin(omega_true * tf)
    q = -x0 * math.sin(omega_true * tf) + v0 / omega_true * math.cos(omega_true * tf)
    for t, du in events:
        r = omega_true * (tf - t)
        p += -du / omega_true * math.sin(r)
        q += -du / omega_true * math.cos(r)
    return math.hypot(p, q)


def test_three_pulse_zero_ic_is_zvd():
    s = solve_nonzero_ic_three_pulse_robust(
        initial_swing_mm=0.0, initial_payload_velocity_mm_s=0.0,
        maximum_speed_mm_s=_VMAX_SET2, omega_n_rad_s=_W_NOM,
        move_duration_s=_TP_SET2)
    period = 2.0 * math.pi / _W_NOM
    assert s.amplitudes == pytest.approx((0.25, 0.5, 0.25), abs=1e-9)
    assert s.impulse_times_s == pytest.approx((0.0, period / 2, period), abs=1e-9)


def test_three_pulse_set2_design_is_admissible_and_robust():
    x0, v0 = 15.0, 85.46
    s = solve_nonzero_ic_three_pulse_robust(
        initial_swing_mm=x0, initial_payload_velocity_mm_s=v0,
        maximum_speed_mm_s=_VMAX_SET2, omega_n_rad_s=_W_NOM,
        move_duration_s=_TP_SET2)
    assert min(s.amplitudes) >= 0.0
    assert sum(s.amplitudes) == pytest.approx(1.0, abs=1e-12)
    assert s.is_forward_only
    assert s.shortest_segment_s >= 0.4
    assert s.impulse_times_s == pytest.approx((0.0, 1.1115, 2.2091), abs=2e-4)
    assert s.amplitudes == pytest.approx((0.3963, 0.4247, 0.1790), abs=2e-4)
    # Zero residual at the design frequency and the expected ~second-order
    # growth away from it (cf. the non-robust two-switch, first order).
    assert _three_pulse_residual(s, _W_NOM, x0, v0) < 1e-6
    two = solve_nonzero_ic_shaper(
        initial_swing_mm=x0, initial_payload_velocity_mm_s=v0,
        maximum_speed_mm_s=_VMAX_SET2, omega_n_rad_s=_W_NOM,
        move_duration_s=_TP_SET2, allow_separated_pulses=True)
    for ratio in (0.95, 1.05):
        robust = _three_pulse_residual(s, _W_NOM * ratio, x0, v0)
        assert robust < 0.25 * two_switch_residual(two, _W_NOM * ratio, x0, v0)


def two_switch_residual(two, omega_true, x0, v0):
    shim = SimpleNamespace(
        impulse_times_s=(0.0, two.switch_time_s), amplitudes=(two.A0, two.A1),
        move_duration_s=_TP_SET2)
    return _three_pulse_residual(shim, omega_true, x0, v0)


def test_three_pulse_large_ic_has_no_admissible_solution():
    # (200 mm, 600 mm/s) lies outside the cancellable disk (2 vmax/w)|sin(w Tp/2)|, so no
    # shaper of this pulse length can cancel it. (49.5, 162.8), used before, does have a
    # root (T2 = 6.29 s) that the old two-period seed grid missed.
    with pytest.raises(ValueError, match='no admissible robust three-pulse'):
        solve_nonzero_ic_three_pulse_robust(
            initial_swing_mm=200.0, initial_payload_velocity_mm_s=600.0,
            maximum_speed_mm_s=_VMAX_SET2, omega_n_rad_s=_W_NOM,
            move_duration_s=_TP_SET2)


def test_three_pulse_finds_roots_beyond_two_periods():
    # XV at 6 deg, 45 deg phase (set 2 at vmax 375, xf 1000): the only admissible root has
    # T2 of about 3.4 periods; the old seed grid stopped at two periods and missed it.
    vmax, amp = 375.0, 900.0 * math.sin(math.radians(6.0))
    shaper = solve_nonzero_ic_three_pulse_robust(
        initial_swing_mm=amp * math.cos(math.pi / 4),
        initial_payload_velocity_mm_s=amp * _W_NOM * math.sin(math.pi / 4),
        maximum_speed_mm_s=vmax, omega_n_rad_s=_W_NOM, move_duration_s=1000.0 / vmax)
    assert shaper.impulse_times_s[2] * _W_NOM / (2 * math.pi) > 2.0
    assert min(shaper.amplitudes) >= 0.0
    assert shaper.shortest_segment_s >= 0.4 - 1e-9
    assert abs(shaper.terminal_position_residual_mm) < 1e-5
    assert abs(shaper.derivative_condition_error) < 1e-7


def test_three_pulse_rejects_full_period_pulse():
    with pytest.raises(ValueError, match='singular'):
        solve_nonzero_ic_three_pulse_robust(
            initial_swing_mm=10.0, initial_payload_velocity_mm_s=10.0,
            maximum_speed_mm_s=300.0, omega_n_rad_s=_W_NOM,
            move_duration_s=2.0 * math.pi / _W_NOM)


def _set2_argv(*extra):
    return [
        'adaptive_paper_tdf_player.py',
        '--profile', 'nonzero-ic', '--axis', 'x',
        '--target-distance-mm', '1000', '--vmax-mm-s', str(_VMAX_SET2),
        '--max-travel-mm', '1150', '--workspace-min-mm', '0',
        '--workspace-max-mm', '1150', '--workspace-margin-mm', '5',
        '--nonzero-ic-max-command-speed-mm-s', str(_VMAX_SET2),
        '--no-nonzero-ic-adaptive-frequency',
        '--nonzero-ic-omega-rad-s', str(_W_NOM),
        '--nonzero-ic-direct-state-start', '--no-nonzero-ic-start-at-peak',
        '--nonzero-ic-direct-target-swing-mm', '15.0',
        '--nonzero-ic-direct-target-velocity-mm-s', '85.5',
        '--nonzero-ic-direct-swing-tolerance-mm', '1.5',
        '--nonzero-ic-direct-velocity-tolerance-mm-s', '6.6',
        '--nonzero-ic-direct-use-target-state',
        '--controller-timed-profile', '--excite',
        '--excite-omega-rad-s', '4.40',
        *extra,
    ]


def test_check_args_accepts_three_pulse_set2_run(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _set2_argv('--nonzero-ic-three-pulse-professor'))
    args = parse_args()
    assert check_args(args) is True
    assert fixed_model_delay_s(args) == 0.0
    design = precheck_three_pulse(args)
    assert design is not None and min(design.amplitudes) >= 0.0


def test_check_args_rejects_three_pulse_with_two_switch(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _set2_argv(
        '--nonzero-ic-three-pulse-professor', '--nonzero-ic-two-switch-professor'))
    assert check_args(parse_args()) is False


def test_precheck_refuses_infeasible_three_pulse_target(monkeypatch):
    argv = _set2_argv('--nonzero-ic-three-pulse-professor')
    argv[argv.index('--nonzero-ic-direct-target-swing-mm') + 1] = '200.0'
    argv[argv.index('--nonzero-ic-direct-target-velocity-mm-s') + 1] = '600.0'
    monkeypatch.setattr(sys, 'argv', argv)
    args = parse_args()
    assert check_args(args) is True
    with pytest.raises(ValueError):
        precheck_three_pulse(args)


def test_direct_three_pulse_schedule_uses_target_state_and_design_omega(monkeypatch):
    player = _direct_two_switch_player(monkeypatch, [], 15.4, 86.0)
    # Re-point the fake player at the set 2 three-pulse configuration:
    # measured on a 0.5 m rope (excite omega 4.40), designed at 0.9 m.
    monkeypatch.setattr(sys, 'argv', _set2_argv('--nonzero-ic-three-pulse-professor'))
    player.args = parse_args()
    player.vmax_abs_mm_s = _VMAX_SET2
    player.tf = _TP_SET2
    player._three_pulse_cache = {}
    player._solve_three_pulse = MethodType(
        AdaptivePaperTdfPlayer._solve_three_pulse, player)

    AdaptivePaperTdfPlayer._configure_nonzero_ic_schedule(
        player, state_capture_wall_override=100.0)

    assert player.schedule.source == 'nonzero_ic_three_pulse_professor'
    assert player.nonzero_ic_initial_swing_mm == pytest.approx(15.0)
    assert player.nonzero_ic_initial_payload_velocity_mm_s == pytest.approx(85.5)
    assert player.nonzero_ic_used_omega_rad_s == pytest.approx(_W_NOM)
    solution = player.nonzero_ic_three_pulse_solution
    assert solution is not None and solution.omega_n_rad_s == pytest.approx(_W_NOM)
    speeds = [speed for _, speed in player.nonzero_ic_profile_events]
    assert min(speeds) >= 0.0 and max(speeds) <= _VMAX_SET2 + 1e-6
    assert speeds[-1] == pytest.approx(0.0, abs=1e-9)
    assert len(player._three_pulse_cache) == 1


def test_check_args_three_pulse_requires_target_state(monkeypatch):
    argv = [a for a in _set2_argv('--nonzero-ic-three-pulse-professor')
            if a != '--nonzero-ic-direct-use-target-state']
    monkeypatch.setattr(sys, 'argv', argv)
    assert check_args(parse_args()) is False


def test_three_pulse_precheck_uses_the_shaper_omega_override(monkeypatch):
    monkeypatch.setattr(sys, 'argv', _set2_argv(
        '--nonzero-ic-three-pulse-professor', '--nonzero-ic-shaper-omega-rad-s', '3.0'))
    args = parse_args()
    assert check_args(args) is True
    assert precheck_three_pulse(args).omega_n_rad_s == pytest.approx(3.0)


from nonzero_ic_shaper import phase_locked_activation_time  # noqa: E402


def _free_swing(amplitude, omega, phase0, t):
    return (amplitude * math.cos(omega * t + phase0),
            -amplitude * omega * math.sin(omega * t + phase0))


def test_phase_lock_lands_on_target_state():
    omega = 3.2895
    target_x, target_v = 66.5, 218.8
    target_amp = math.hypot(target_x, target_v / omega)
    for phase0 in np.linspace(-3.1, 3.1, 13):
        x, v = _free_swing(target_amp, omega, phase0, 0.0)
        t, amp, tamp = phase_locked_activation_time(
            swing_mm=x, velocity_mm_s=v, sample_time_s=0.0, omega_rad_s=omega,
            target_swing_mm=target_x, target_velocity_mm_s=target_v, earliest_time_s=0.0)
        assert 0.0 <= t < 2 * math.pi / omega
        assert amp == pytest.approx(target_amp) and tamp == pytest.approx(target_amp)
        xt, vt = _free_swing(target_amp, omega, phase0, t)
        assert xt == pytest.approx(target_x, abs=1e-9)
        assert vt == pytest.approx(target_v, abs=1e-9)


def test_phase_lock_respects_earliest_time_and_scales_with_amplitude():
    omega = 3.2895
    period = 2 * math.pi / omega
    target_x, target_v = 66.5, 218.8
    x, v = _free_swing(1.02 * math.hypot(target_x, target_v / omega), omega, 0.4, 0.0)
    t0, amp, tamp = phase_locked_activation_time(
        swing_mm=x, velocity_mm_s=v, sample_time_s=10.0, omega_rad_s=omega,
        target_swing_mm=target_x, target_velocity_mm_s=target_v, earliest_time_s=10.0)
    t1, _, _ = phase_locked_activation_time(
        swing_mm=x, velocity_mm_s=v, sample_time_s=10.0, omega_rad_s=omega,
        target_swing_mm=target_x, target_velocity_mm_s=target_v, earliest_time_s=t0 + 1e-6)
    assert t1 == pytest.approx(t0 + period)
    assert amp / tamp == pytest.approx(1.02)
    xt, vt = _free_swing(amp, omega, 0.4, t0 - 10.0)
    assert xt / target_x == pytest.approx(1.02) and vt / target_v == pytest.approx(1.02)


def test_phase_lock_rejects_bad_inputs():
    with pytest.raises(ValueError):
        phase_locked_activation_time(
            swing_mm=1.0, velocity_mm_s=1.0, sample_time_s=0.0, omega_rad_s=0.0,
            target_swing_mm=1.0, target_velocity_mm_s=1.0, earliest_time_s=0.0)


def test_player_phase_lock_schedules_target_crossing_and_waits_for_amplitude():
    from adaptive_paper_tdf_player import (  # noqa: E402
        AdaptivePaperTdfPlayer, NonzeroIcNotReady)
    omega = 3.2895
    target_x, target_v = 66.5, 218.8
    target_amp = math.hypot(target_x, target_v / omega)

    def make(amplitude):
        logs = []
        node = SimpleNamespace(
            args=SimpleNamespace(
                excite_omega_rad_s=omega, nonzero_ic_omega_rad_s=omega,
                nonzero_ic_direct_fit_window_s=1.5, timed_profile_lead_s=0.15,
                nonzero_ic_direct_target_swing_mm=target_x,
                nonzero_ic_direct_target_velocity_mm_s=target_v,
                nonzero_ic_direct_amplitude_tolerance_mm=1.0,
                nonzero_ic_direct_phase_lock_window_s=10.0),
            direction=1.0, get_logger=lambda: SimpleNamespace(info=logs.append))
        ts = np.arange(0.0, 1.5, 0.01)
        node.nonzero_ic_swing_samples = [
            (float(t), 3.0 + amplitude * math.cos(omega * t)) for t in ts]
        node.latest_payload_time = float(ts[-1])
        node._phase_locked_activation_wall = MethodType(
            AdaptivePaperTdfPlayer._phase_locked_activation_wall, node)
        return node, ts[-1]

    node, t_last = make(target_amp + 0.3)
    before = time.monotonic()
    activation = node._phase_locked_activation_wall(0.0, 0.014)
    after = time.monotonic()
    assert activation >= before + 0.164
    # state of the true swing at the activation instant (sample time = call time)
    for now in (before, after):
        tau = activation - now
        x = (target_amp + 0.3) * math.cos(omega * (t_last + tau))
        v = -(target_amp + 0.3) * omega * math.sin(omega * (t_last + tau))
        err = abs(math.atan2(-v / omega, x) - math.atan2(-target_v / omega, target_x))
        assert err <= omega * (after - before) + 1e-6

    node, _ = make(target_amp + 1.5)
    with pytest.raises(NonzeroIcNotReady, match='amplitude'):
        node._phase_locked_activation_wall(0.0, 0.014)


def _damped_swing(amplitude, omega, sigma, phase0, t):
    env = amplitude * math.exp(-sigma * t)
    return (env * math.cos(omega * t + phase0),
            env * (-sigma * math.cos(omega * t + phase0) - omega * math.sin(omega * t + phase0)))


def test_damped_fixed_fit_recovers_current_state_and_undamped_fit_is_biased():
    omega, zeta = 3.2895, 0.00336
    sigma = zeta * omega
    ts = np.arange(0.0, 1.5, 0.01)
    samples = [(float(t), 2.0 + _damped_swing(94.0, omega, sigma, 0.3, t)[0]) for t in ts]
    x_true, v_true = _damped_swing(94.0, omega, sigma, 0.3, ts[-1])
    damped = fit_free_swing_at_fixed_frequency(samples, omega, sigma)
    x, v = damped.oscillation_state_at(ts[-1])
    assert x == pytest.approx(x_true, abs=1e-6) and v == pytest.approx(v_true, abs=1e-5)
    # projecting forward follows the damped swing
    x2, v2 = damped.oscillation_state_at(ts[-1] + 0.2)
    x2t, v2t = _damped_swing(94.0, omega, sigma, 0.3, ts[-1] + 0.2)
    assert x2 == pytest.approx(x2t, abs=1e-6) and v2 == pytest.approx(v2t, abs=1e-5)
    undamped = fit_free_swing_at_fixed_frequency(samples, omega)
    bias = undamped.amplitude_mm - 94.0 * math.exp(-sigma * ts[-1])
    assert 0.5 < bias < 1.2          # the ~1 % amplitude bias the damped fit removes


def test_damped_phase_lock_lands_on_target_direction_with_decayed_amplitude():
    omega, sigma = 3.2895, 0.00336 * 3.2895
    target_x, target_v = 66.5, 218.8
    for phase0 in np.linspace(-3.0, 3.0, 9):
        x, v = _damped_swing(95.0, omega, sigma, phase0, 0.0)
        t, amp, tamp = phase_locked_activation_time(
            swing_mm=x, velocity_mm_s=v, sample_time_s=0.0, omega_rad_s=omega,
            target_swing_mm=target_x, target_velocity_mm_s=target_v,
            earliest_time_s=0.0, decay_rate_1_s=sigma)
        xt, vt = _damped_swing(95.0, omega, sigma, phase0, t)
        ratio = amp / tamp
        assert xt == pytest.approx(ratio * target_x, abs=1e-6)
        assert vt == pytest.approx(ratio * target_v, abs=1e-5)
        assert amp == pytest.approx(95.0 * math.exp(-sigma * t))


def test_player_phase_lock_with_fit_zeta_uses_true_current_amplitude():
    from adaptive_paper_tdf_player import (  # noqa: E402
        AdaptivePaperTdfPlayer, NonzeroIcNotReady)
    omega, zeta = 3.2895, 0.00336
    sigma = zeta * omega
    target_x, target_v = 66.5, 218.8
    target_amp = math.hypot(target_x, (target_v + sigma * target_x) / omega)
    ts = np.arange(0.0, 1.5, 0.01)

    def node_for(current_amp, fit_zeta):
        a0 = current_amp * math.exp(sigma * ts[-1])   # amplitude at t = 0 that decays to current_amp
        node = SimpleNamespace(
            args=SimpleNamespace(
                excite_omega_rad_s=omega, nonzero_ic_omega_rad_s=omega,
                nonzero_ic_direct_fit_window_s=1.5, timed_profile_lead_s=0.15,
                nonzero_ic_direct_target_swing_mm=target_x,
                nonzero_ic_direct_target_velocity_mm_s=target_v,
                nonzero_ic_direct_amplitude_tolerance_mm=0.5,
                nonzero_ic_direct_phase_lock_window_s=10.0,
                nonzero_ic_direct_fit_zeta=fit_zeta),
            direction=1.0, get_logger=lambda: SimpleNamespace(info=lambda *_: None))
        node.nonzero_ic_swing_samples = [
            (float(t), _damped_swing(a0, omega, sigma, 0.0, t)[0]) for t in ts]
        node.latest_payload_time = float(ts[-1])
        node._phase_locked_activation_wall = MethodType(
            AdaptivePaperTdfPlayer._phase_locked_activation_wall, node)
        return node

    # true swing 0.9 mm below target: the damped fit sees it and waits ...
    with pytest.raises(NonzeroIcNotReady, match='amplitude'):
        node_for(target_amp - 0.9, zeta)._phase_locked_activation_wall(0.0, 0.014)
    # ... the undamped fit over-reads the amplitude by ~0.8 mm and would fire
    node_for(target_amp - 0.9, 0.0)._phase_locked_activation_wall(0.0, 0.014)
    # on target, the damped fit fires
    node_for(target_amp, zeta)._phase_locked_activation_wall(0.0, 0.014)
