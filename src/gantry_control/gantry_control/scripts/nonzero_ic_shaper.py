#!/usr/bin/env python3
"""Closed-form input shaper for an undamped crane with a nonzero initial state.

The state is ``[payload position, payload velocity, trolley position]``.  The
coordinate origin is translated to the trolley position at motion start, so
``initial_swing_mm`` is payload position minus trolley position.  Inputs are
expressed in the positive direction of the requested move.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class NonzeroIcShaper:
    """Two-impulse velocity shaper and its verified terminal residual."""

    A0: float
    A1: float
    switch_time_s: float
    move_duration_s: float
    omega_n_rad_s: float
    initial_swing_mm: float
    initial_payload_velocity_mm_s: float
    terminal_position_residual_mm: float
    terminal_velocity_residual_mm_s: float

    @property
    def duration_s(self) -> float:
        return self.move_duration_s + self.switch_time_s

    @property
    def is_forward_only(self) -> bool:
        """Whether every commanded velocity is between zero and ``vmax``."""
        return 0.0 <= self.A0 <= 1.0 and 0.0 <= self.A1 <= 1.0

    def gain_at(self, time_s: float) -> float:
        """Return the commanded velocity as a fraction of maximum speed."""
        if not math.isfinite(time_s) or time_s < 0.0:
            return 0.0
        gain = 0.0
        for event_time, event_gain in self.gain_events():
            if time_s < event_time:
                break
            gain = event_gain
        return gain

    def gain_events(self) -> tuple[tuple[float, float], ...]:
        """Return two shifted rectangular pulses as a merged staircase.

        This is equivalent to the professor's MATLAB expression
        ``((t>=T)-(t>=T+Tp))*A.'`` and remains correct when the second pulse
        starts after the first pulse has ended.
        """
        changes = sorted((
            (0.0, self.A0),
            (self.switch_time_s, self.A1),
            (self.move_duration_s, -self.A0),
            (self.move_duration_s + self.switch_time_s, -self.A1),
        ))
        events: list[tuple[float, float]] = []
        gain = 0.0
        index = 0
        while index < len(changes):
            event_time = changes[index][0]
            while (
                index < len(changes)
                and math.isclose(
                    changes[index][0], event_time,
                    rel_tol=0.0, abs_tol=1.0e-10,
                )
            ):
                gain += changes[index][1]
                index += 1
            if abs(gain) < 1.0e-12:
                gain = 0.0
            elif abs(gain - 1.0) < 1.0e-12:
                gain = 1.0
            events.append((event_time, gain))
        return tuple(events)


@dataclass(frozen=True)
class RobustNonzeroIcShaper:
    """Positive-weight NZIC profile optimized over a frequency band.

    ``start_amplitudes`` are positive velocity increments applied at
    ``impulse_times_s``.  ``stop_amplitudes`` are positive decrements applied
    at the same delays after ``move_duration_s``.  Unit sums make the command
    rise monotonically from zero to ``vmax`` and return monotonically to zero;
    equal first moments preserve the requested travel exactly.
    """

    impulse_times_s: tuple[float, float, float]
    start_amplitudes: tuple[float, float, float]
    stop_amplitudes: tuple[float, float, float]
    move_duration_s: float
    omega_n_rad_s: float
    initial_swing_mm: float
    initial_payload_velocity_mm_s: float
    terminal_position_residual_mm: float
    terminal_velocity_residual_mm_s: float
    frequency_band_fraction: float
    worst_case_residual_fraction: float
    baseline_worst_case_residual_fraction: float
    optimizer_iterations: int

    @property
    def duration_s(self) -> float:
        return self.move_duration_s + self.impulse_times_s[-1]

    @property
    def tail_s(self) -> float:
        return self.impulse_times_s[-1]

    def gain_events(self) -> tuple[tuple[float, float], ...]:
        """Return merged ``(time, velocity/vmax)`` staircase events."""
        changes: list[tuple[float, float]] = []
        for delay_s, amplitude in zip(
            self.impulse_times_s, self.start_amplitudes
        ):
            changes.append((delay_s, amplitude))
        for delay_s, amplitude in zip(
            self.impulse_times_s, self.stop_amplitudes
        ):
            changes.append((self.move_duration_s + delay_s, -amplitude))
        changes.sort(key=lambda item: item[0])

        events: list[tuple[float, float]] = []
        gain = 0.0
        index = 0
        while index < len(changes):
            event_time = changes[index][0]
            while (
                index < len(changes)
                and math.isclose(
                    changes[index][0], event_time,
                    rel_tol=0.0, abs_tol=1.0e-10,
                )
            ):
                gain += changes[index][1]
                index += 1
            if abs(gain) < 1.0e-12:
                gain = 0.0
            elif abs(gain - 1.0) < 1.0e-12:
                gain = 1.0
            if (
                events
                and math.isclose(
                    events[-1][1], gain, rel_tol=0.0, abs_tol=1.0e-12
                )
            ):
                continue
            events.append((event_time, gain))
        return tuple(events)

    def gain_at(self, time_s: float) -> float:
        if not math.isfinite(time_s) or time_s < 0.0:
            return 0.0
        gain = 0.0
        for event_time, event_gain in self.gain_events():
            if time_s < event_time:
                break
            gain = event_gain
        return gain


@dataclass(frozen=True)
class NonzeroIcFiveSwitchShaper:
    """Exact fixed-phase, derivative-zero NZIC shaper.

    Five equal-duration rectangular velocity pulses start at phases
    [0, pi/2, pi, 3*pi/2, 2*pi]. Their analytical amplitudes may be
    negative; this class reports the resulting cumulative velocity levels
    without modifying or optimizing the supplied formulation.
    """

    impulse_times_s: tuple[float, float, float, float, float]
    amplitudes: tuple[float, float, float, float, float]
    move_duration_s: float
    omega_n_rad_s: float
    initial_swing_mm: float
    initial_payload_velocity_mm_s: float
    initial_delay_s: float
    terminal_position_residual_mm: float
    terminal_velocity_residual_mm_s: float
    derivative_condition_error: float

    @property
    def duration_s(self) -> float:
        return self.move_duration_s + self.impulse_times_s[-1]

    @property
    def tail_s(self) -> float:
        return self.impulse_times_s[-1]

    def gain_events(self) -> tuple[tuple[float, float], ...]:
        """Return the exact cumulative velocity/vmax staircase."""
        changes: list[tuple[float, float]] = []
        for delay_s, amplitude in zip(self.impulse_times_s, self.amplitudes):
            changes.append((delay_s, amplitude))
            changes.append((self.move_duration_s + delay_s, -amplitude))
        changes.sort(key=lambda item: item[0])

        events: list[tuple[float, float]] = []
        gain = 0.0
        index = 0
        while index < len(changes):
            event_time = changes[index][0]
            while (
                index < len(changes)
                and math.isclose(
                    changes[index][0], event_time,
                    rel_tol=0.0, abs_tol=1.0e-10,
                )
            ):
                gain += changes[index][1]
                index += 1
            if abs(gain) < 1.0e-12:
                gain = 0.0
            events.append((event_time, gain))
        return tuple(events)

    @property
    def minimum_gain(self) -> float:
        return min(gain for _, gain in self.gain_events())

    @property
    def maximum_gain(self) -> float:
        return max(gain for _, gain in self.gain_events())

    @property
    def is_forward_only(self) -> bool:
        return (
            self.minimum_gain >= -1.0e-10
            and self.maximum_gain <= 1.0 + 1.0e-10
        )


@dataclass(frozen=True)
class NonzeroIcThreePulseShaper(NonzeroIcFiveSwitchShaper):
    """Professor's robust three-pulse NZIC shaper (numerical solution).

    Three rectangular velocity pulses of length ``move_duration_s`` start at
    ``impulse_times_s = (0, T1, T2)`` with amplitudes ``(A0, A1, A2)``. They
    satisfy nominal cancellation, zero first-order frequency sensitivity and
    unity gain. Among the admissible solutions found (all A_k >= 0, ordered
    times, every constant-velocity segment at least ``minimum_segment_s``),
    the one with the smallest T2 is returned, as in the paper.
    """

    minimum_segment_s: float = 0.0
    candidate_count: int = 0

    @property
    def shortest_segment_s(self) -> float:
        events = self.gain_events()
        return min(
            later[0] - earlier[0] for earlier, later in zip(events, events[1:]))


@dataclass(frozen=True)
class NonzeroIcThreeSegmentReversal:
    """Exact three-segment NZIC schedule with bounded reversal allowed."""

    segment_duration_s: float
    velocities_mm_s: tuple[float, float, float]
    omega_n_rad_s: float
    initial_swing_mm: float
    initial_payload_velocity_mm_s: float
    initial_delay_s: float
    target_distance_mm: float
    event_positions_mm: tuple[float, float, float, float]
    terminal_position_residual_mm: float
    terminal_velocity_residual_mm_s: float

    @property
    def duration_s(self) -> float:
        return 3.0 * self.segment_duration_s

    @property
    def tail_s(self) -> float:
        return self.duration_s

    def velocity_events(self) -> tuple[tuple[float, float], ...]:
        dt = self.segment_duration_s
        return (
            (0.0, self.velocities_mm_s[0]),
            (dt, self.velocities_mm_s[1]),
            (2.0 * dt, self.velocities_mm_s[2]),
            (3.0 * dt, 0.0),
        )


def solve_nonzero_ic_three_segment_reversal(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    target_distance_mm: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    initial_delay_s: float = 0.0,
    minimum_segment_duration_s: float | None = None,
    maximum_segment_duration_s: float = 2.0,
    search_count: int = 6001,
    residual_tolerance: float = 1.0e-7,
) -> NonzeroIcThreeSegmentReversal:
    """Find the fastest exact equal-duration forward/back/forward schedule.

    For a candidate segment duration, the three velocity levels are the
    unique solution of three linear equations: exact trolley travel and zero
    terminal modal position/velocity. Candidate durations are searched from
    short to long and the first speed-bounded solution is returned.
    """
    values = (
        initial_swing_mm,
        initial_payload_velocity_mm_s,
        target_distance_mm,
        maximum_speed_mm_s,
        omega_n_rad_s,
        initial_delay_s,
        maximum_segment_duration_s,
        residual_tolerance,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError('three-segment reversal inputs must be finite')
    if target_distance_mm <= 0.0 or maximum_speed_mm_s <= 0.0:
        raise ValueError('distance and maximum speed must be positive')
    if omega_n_rad_s <= 0.0 or initial_delay_s < 0.0:
        raise ValueError('omega must be positive and delay nonnegative')
    if search_count < 10 or residual_tolerance <= 0.0:
        raise ValueError('invalid reversal search count or residual tolerance')
    lower = (
        target_distance_mm / (3.0 * maximum_speed_mm_s)
        if minimum_segment_duration_s is None
        else float(minimum_segment_duration_s)
    )
    if lower <= 0.0:
        raise ValueError('invalid three-segment duration bounds')
    if maximum_segment_duration_s <= lower:
        raise ValueError(
            'no exact three-segment reversal schedule satisfies the speed bound '
            'within the configured duration range')

    delay_phase = omega_n_rad_s * initial_delay_s
    activation_swing = (
        initial_swing_mm * math.cos(delay_phase)
        + initial_payload_velocity_mm_s * math.sin(delay_phase) / omega_n_rad_s
    )
    activation_velocity = (
        -omega_n_rad_s * initial_swing_mm * math.sin(delay_phase)
        + initial_payload_velocity_mm_s * math.cos(delay_phase)
    )
    modal_target = activation_velocity + 1j * omega_n_rad_s * activation_swing

    selected: tuple[float, np.ndarray] | None = None
    for dt in np.linspace(lower, maximum_segment_duration_s, search_count):
        edges = np.arange(4, dtype=float) * dt
        modal_columns = (
            np.exp(-1j * omega_n_rad_s * edges[:-1])
            - np.exp(-1j * omega_n_rad_s * edges[1:])
        )
        matrix = np.vstack((
            np.full(3, dt),
            modal_columns.real,
            modal_columns.imag,
        ))
        if np.linalg.cond(matrix) > 1.0e10:
            continue
        try:
            velocities = np.linalg.solve(
                matrix,
                np.asarray((
                    target_distance_mm,
                    modal_target.real,
                    modal_target.imag,
                )),
            )
        except np.linalg.LinAlgError:
            continue
        if np.max(np.abs(velocities)) <= maximum_speed_mm_s + 1.0e-9:
            selected = float(dt), velocities
            break
    if selected is None:
        raise ValueError(
            'no exact three-segment reversal schedule satisfies the speed bound')

    dt, velocities = selected
    positions = np.concatenate((
        np.asarray((0.0,)),
        np.cumsum(velocities * dt),
    ))
    edge_times = np.arange(4, dtype=float) * dt
    velocity_steps = np.diff(np.concatenate((
        np.asarray((0.0,)), velocities, np.asarray((0.0,)),
    )))
    terminal_modal = np.exp(1j * omega_n_rad_s * edge_times[-1]) * (
        modal_target
        - np.sum(
            velocity_steps * np.exp(-1j * omega_n_rad_s * edge_times)
        )
    )
    terminal_velocity = float(terminal_modal.real)
    terminal_position = float(terminal_modal.imag / omega_n_rad_s)
    scale = max(
        abs(activation_swing),
        abs(activation_velocity) / omega_n_rad_s,
        maximum_speed_mm_s / omega_n_rad_s,
        1.0,
    )
    if max(
        abs(float(positions[-1]) - target_distance_mm) / max(target_distance_mm, 1.0),
        abs(terminal_position) / scale,
        abs(terminal_velocity) / omega_n_rad_s / scale,
    ) > residual_tolerance:
        raise ValueError('three-segment reversal terminal verification failed')

    return NonzeroIcThreeSegmentReversal(
        segment_duration_s=dt,
        velocities_mm_s=tuple(float(value) for value in velocities),
        omega_n_rad_s=float(omega_n_rad_s),
        initial_swing_mm=float(initial_swing_mm),
        initial_payload_velocity_mm_s=float(initial_payload_velocity_mm_s),
        initial_delay_s=float(initial_delay_s),
        target_distance_mm=float(target_distance_mm),
        event_positions_mm=tuple(float(value) for value in positions),
        terminal_position_residual_mm=terminal_position,
        terminal_velocity_residual_mm_s=terminal_velocity,
    )

@dataclass(frozen=True)
class FreeSwingFrequencyEstimate:
    """Zero-damping sinusoid fitted to a stationary-trolley swing window."""

    omega_n_rad_s: float
    offset_mm: float
    cosine_coefficient_mm: float
    sine_coefficient_mm: float
    amplitude_mm: float
    rmse_mm: float
    normalized_rmse: float
    reference_time_s: float
    window_duration_s: float
    sample_count: int
    decay_rate_1_s: float = 0.0

    def oscillation_state_at(self, time_s: float) -> tuple[float, float]:
        """Return fitted displacement and velocity, excluding sensor offset.

        With a decay rate sigma the swing is exp(-sigma*tau)*(C cos(w tau) + S sin(w tau)),
        tau measured from reference_time_s; sigma = 0 is the original undamped fit.
        """
        tau = float(time_s) - self.reference_time_s
        phase = self.omega_n_rad_s * tau
        cosine = math.cos(phase)
        sine = math.sin(phase)
        envelope = math.exp(-self.decay_rate_1_s * tau)
        oscillation = (
            self.cosine_coefficient_mm * cosine
            + self.sine_coefficient_mm * sine
        )
        position_mm = envelope * oscillation
        velocity_mm_s = envelope * (self.omega_n_rad_s * (
            -self.cosine_coefficient_mm * sine
            + self.sine_coefficient_mm * cosine
        ) - self.decay_rate_1_s * oscillation)
        return position_mm, velocity_mm_s


def fit_free_swing_at_fixed_frequency(
    samples: Iterable[tuple[float, float]],
    omega_rad_s: float,
    decay_rate_1_s: float = 0.0,
) -> FreeSwingFrequencyEstimate:
    """Fit offset/cosine/sine coefficients at a prescribed frequency.

    decay_rate_1_s (sigma = zeta*omega) fixes a known exponential decay of the
    swing so a constant-amplitude fit does not report the window-average
    amplitude of a decaying swing; 0 keeps the original undamped fit.

    This is intended for direct-state hardware gates.  Position history is
    considerably less noisy than a one-sample encoder derivative, while the
    experiment still keeps the plant-state frequency separate from the
    deliberately mismatched shaper-design frequency.
    """
    if not math.isfinite(omega_rad_s) or omega_rad_s <= 0.0:
        raise ValueError('fixed fit frequency must be positive and finite')
    finite_samples = [
        (float(time_s), float(position_mm))
        for time_s, position_mm in samples
        if math.isfinite(time_s) and math.isfinite(position_mm)
    ]
    if len(finite_samples) < 6:
        raise ValueError('fixed-frequency swing fit needs at least 6 samples')
    finite_samples.sort(key=lambda item: item[0])
    times = np.asarray([item[0] for item in finite_samples], dtype=float)
    positions = np.asarray([item[1] for item in finite_samples], dtype=float)
    reference_time_s = float(times[-1])
    relative_times = times - reference_time_s
    if relative_times[-1] - relative_times[0] <= 0.0:
        raise ValueError('fixed-frequency swing fit needs positive duration')
    if not math.isfinite(decay_rate_1_s) or decay_rate_1_s < 0.0:
        raise ValueError('fixed-fit decay rate must be finite and nonnegative')
    envelope = np.exp(-decay_rate_1_s * relative_times)
    design = np.column_stack((
        np.ones_like(relative_times),
        envelope * np.cos(omega_rad_s * relative_times),
        envelope * np.sin(omega_rad_s * relative_times),
    ))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, positions, rcond=None)
    if rank < 3:
        raise ValueError('fixed-frequency swing fit is rank deficient')
    prediction = design @ coefficients
    residual = positions - prediction
    offset_mm, cosine_mm, sine_mm = (
        float(value) for value in coefficients)
    amplitude_mm = math.hypot(cosine_mm, sine_mm)
    rmse_mm = float(math.sqrt(np.mean(residual * residual)))
    return FreeSwingFrequencyEstimate(
        omega_n_rad_s=float(omega_rad_s),
        offset_mm=offset_mm,
        cosine_coefficient_mm=cosine_mm,
        sine_coefficient_mm=sine_mm,
        amplitude_mm=amplitude_mm,
        rmse_mm=rmse_mm,
        normalized_rmse=rmse_mm / max(amplitude_mm, 1.0e-12),
        reference_time_s=reference_time_s,
        window_duration_s=float(times[-1] - times[0]),
        sample_count=len(times),
        decay_rate_1_s=float(decay_rate_1_s),
    )


def phase_locked_activation_time(
    *,
    swing_mm: float,
    velocity_mm_s: float,
    sample_time_s: float,
    omega_rad_s: float,
    target_swing_mm: float,
    target_velocity_mm_s: float,
    earliest_time_s: float,
    decay_rate_1_s: float = 0.0,
) -> tuple[float, float, float]:
    """Earliest time >= earliest_time_s at which a free swing reaches the target phase.

    The free swing is x = R exp(-sigma t) cos(theta), v = R exp(-sigma t)
    (-sigma cos(theta) - omega sin(theta)) with theta advancing at omega, so a
    state (x, v) has phase atan2(-(v + sigma x)/omega, x) and amplitude
    hypot(x, (v + sigma x)/omega). The target state defines the target phase.
    Returns (activation_time_s, swing amplitude at that time, target amplitude);
    the caller checks the amplitude. sigma = 0 is the undamped case.
    """
    values = (swing_mm, velocity_mm_s, sample_time_s, omega_rad_s,
              target_swing_mm, target_velocity_mm_s, earliest_time_s, decay_rate_1_s)
    if (not all(math.isfinite(float(value)) for value in values) or omega_rad_s <= 0.0
            or decay_rate_1_s < 0.0):
        raise ValueError('phase-locked activation inputs must be finite with omega > 0, sigma >= 0')
    omega = float(omega_rad_s)
    sigma = float(decay_rate_1_s)

    def phase_and_amplitude(x, v):
        quadrature = (float(v) + sigma * float(x)) / omega
        return math.atan2(-quadrature, float(x)), math.hypot(float(x), quadrature)

    phase, amplitude = phase_and_amplitude(swing_mm, velocity_mm_s)
    target_phase, target_amplitude = phase_and_amplitude(target_swing_mm, target_velocity_mm_s)
    period = 2.0 * math.pi / omega
    activation = float(sample_time_s) + ((target_phase - phase) % (2.0 * math.pi)) / omega
    if activation < earliest_time_s:
        activation += math.ceil((earliest_time_s - activation) / period) * period
    amplitude_at_activation = amplitude * math.exp(-sigma * (activation - float(sample_time_s)))
    return activation, amplitude_at_activation, target_amplitude


@dataclass(frozen=True)
class ActuationDelayModel:
    """Affine model of the drive's area-equivalent velocity-step delay.

    A commanded velocity step does not appear at the motor instantaneously.
    The *area-equivalent* delay is the centroid of the realised step, i.e. the
    ``tau`` for which the lost travel equals ``delta_v * tau``; it is the
    quantity the timing audit reports as ``motor_area_equivalent_delay_ms``.

    Regressing 100 switch events from 25 controller-timed runs
    (2026-09-01..02) gave

        tau = 8.73 ms + 8.725 ms per (m/s) of |delta v|,   p = 0.004

    with median 9.4 ms below 100 mm/s and 17.1 ms in the 600-800 mm/s bin.
    Because a nonzero-IC staircase opens with a small step and follows it with
    a large one, the large impulse lands roughly 7 ms later than the small one
    and the *effective* impulse spacing is stretched by that difference.
    """

    intercept_ms: float = 8.73
    slope_ms_per_m_s: float = 8.725

    def __post_init__(self) -> None:
        for name in ('intercept_ms', 'slope_ms_per_m_s'):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f'actuation delay {name} must be finite and nonnegative')

    def delay_ms(self, delta_velocity_mm_s: float) -> float:
        """Area-equivalent delay of a step of ``delta_velocity_mm_s``."""
        delta = float(delta_velocity_mm_s)
        if not math.isfinite(delta):
            raise ValueError('velocity step must be finite')
        return (
            float(self.intercept_ms)
            + float(self.slope_ms_per_m_s) * abs(delta) * 1.0e-3
        )


def delay_compensated_profile_events(
    events: Iterable[tuple[float, float]],
    model: ActuationDelayModel,
    initial_velocity_mm_s: float = 0.0,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """Advance each staircase knot by its step's delay, relative to the first.

    Only the *differential* delay is removed.  A delay common to every switch
    merely translates the whole profile in time: it changes neither the travel
    integral nor the modal cancellation, and the epoch alignment against the
    fitted payload peak is already owned by ``--timed-profile-actuation-lead-ms``.
    The differential part is what stretches the impulse spacing, and stretched
    spacing is exactly what an empirical shaper-frequency scale was hiding.

    Returns the compensated ``(time_s, velocity_mm_s)`` knots -- whose first
    time is still ``0`` as the service contract requires -- together with the
    per-knot advance in milliseconds, positive meaning the knot is commanded
    that much earlier than nominal.  Raises ``ValueError`` if compensation
    would reorder knots.
    """
    raw = tuple((float(t), float(v)) for t, v in events)
    if not raw:
        raise ValueError('profile must contain at least one knot')
    if any(not math.isfinite(t) or not math.isfinite(v) for t, v in raw):
        raise ValueError('profile knots must be finite')

    previous_velocity = float(initial_velocity_mm_s)
    if not math.isfinite(previous_velocity):
        raise ValueError('initial velocity must be finite')

    delays_ms: list[float] = []
    for _, velocity in raw:
        delays_ms.append(model.delay_ms(velocity - previous_velocity))
        previous_velocity = velocity

    reference_ms = delays_ms[0]
    shifts_ms = tuple(reference_ms - delay for delay in delays_ms)
    compensated = tuple(
        (time_s + 1.0e-3 * shift_ms, velocity)
        for (time_s, velocity), shift_ms in zip(raw, shifts_ms)
    )
    for earlier, later in zip(compensated, compensated[1:]):
        if later[0] <= earlier[0]:
            raise ValueError(
                'actuation delay compensation reordered the profile knots; '
                'the staircase has switches closer together than their '
                'differential drive delay'
            )
    return compensated, tuple(-shift for shift in shifts_ms)


@dataclass(frozen=True)
class FiniteAmplitudeFrequencyCorrection:
    """Map a measured finite-amplitude period to the pendulum's linear pole."""

    finite_amplitude_omega_rad_s: float
    small_angle_omega_rad_s: float
    amplitude_angle_rad: float
    correction_factor: float
    simple_pendulum_correction_factor: float = 1.0
    nonlinearity_gain: float = 1.0


def correct_finite_amplitude_frequency(
    finite_amplitude_omega_rad_s: float,
    amplitude_mm: float | None = None,
    rope_length_m: float | None = None,
    nonlinearity_gain: float = 1.0,
    *,
    amplitude_angle_rad: float | None = None,
) -> FiniteAmplitudeFrequencyCorrection:
    """Return the undamped small-angle frequency of the observed pendulum.

    The free-swing fit observes the finite-amplitude angular frequency

        omega_f = pi * omega_0 / (2*K(sin(theta_0/2)^2)),

    while the linear nonzero-IC model requires ``omega_0``.  The complete
    elliptic integral is evaluated through its arithmetic-geometric-mean
    identity, keeping this realtime helper independent of an iterative ODE fit.

    ``theta_0`` may be supplied two ways.  Pass ``amplitude_angle_rad`` when the
    swing angle has been fitted directly -- the encoder measures angle, so this
    needs no rope length at all and is the preferred path.  Otherwise
    ``amplitude_mm`` is the fitted horizontal displacement amplitude and
    ``theta_0 = asin(amplitude / rope_length)``; that inverts the same length
    the publisher used to form the displacement, so the two cancel *provided
    both are configured identically*.  Relying on that coupling is the reason
    the angle path exists.

    That closed form assumes an ideal *simple* pendulum, whose leading-order
    softening is ``omega(theta_0)/omega_0 = 1 - theta_0^2/16``.  The rig's
    payload is not a point mass, and the 2026-09-04 single-decay sweep (164
    sliding-window fits spanning 19.8-2.7 deg in one release) measured

        omega(theta_0) = omega_0 * (1 - c*theta_0^2),  c = 0.0712 +/- 0.0006

    against the ideal ``1/16 = 0.0625`` -- 14 sigma away, so the departure is
    real.  The corresponding gain 1.14 nulls the residual amplitude slope.  ``nonlinearity_gain`` scales the
    departure of the correction from unity by ``c_measured / c_ideal`` so a
    calibrated rig can use its own softening coefficient:

        applied = 1 + gain * (simple_pendulum_factor - 1).

    The default of 1.0 reproduces the exact simple-pendulum correction, so
    behaviour is unchanged unless a gain is configured.
    """
    omega_f = float(finite_amplitude_omega_rad_s)
    gain = float(nonlinearity_gain)
    if not math.isfinite(omega_f) or omega_f <= 0.0:
        raise ValueError('finite-amplitude frequency must be positive and finite')
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError('nonlinearity gain must be finite and nonnegative')

    if amplitude_angle_rad is not None:
        theta_0 = abs(float(amplitude_angle_rad))
        if not math.isfinite(theta_0):
            raise ValueError('fitted swing angle must be finite')
        if theta_0 >= 0.5 * math.pi:
            raise ValueError('fitted swing angle must be below 90 degrees')
    else:
        if amplitude_mm is None or rope_length_m is None:
            raise ValueError(
                'supply amplitude_angle_rad, or both amplitude_mm and '
                'rope_length_m')
        amplitude_m = abs(float(amplitude_mm)) * 1.0e-3
        length_m = float(rope_length_m)
        if not math.isfinite(amplitude_m):
            raise ValueError('finite-amplitude displacement must be finite')
        if not math.isfinite(length_m) or length_m <= 0.0:
            raise ValueError('rope length must be positive and finite')
        amplitude_ratio = amplitude_m / length_m
        if amplitude_ratio >= 1.0:
            raise ValueError(
                'fitted swing amplitude must be smaller than the rope length')
        theta_0 = math.asin(amplitude_ratio)
    elliptic_parameter = math.sin(0.5 * theta_0) ** 2
    arithmetic = 1.0
    geometric = math.sqrt(1.0 - elliptic_parameter)
    for _ in range(32):
        next_arithmetic = 0.5 * (arithmetic + geometric)
        next_geometric = math.sqrt(arithmetic * geometric)
        arithmetic, geometric = next_arithmetic, next_geometric
        if abs(arithmetic - geometric) <= 1.0e-15 * arithmetic:
            break
    simple_pendulum_factor = 1.0 / arithmetic
    correction_factor = 1.0 + gain * (simple_pendulum_factor - 1.0)
    if not math.isfinite(correction_factor) or correction_factor <= 0.0:
        raise ValueError(
            'nonlinearity gain produced a nonpositive frequency correction')
    return FiniteAmplitudeFrequencyCorrection(
        finite_amplitude_omega_rad_s=omega_f,
        small_angle_omega_rad_s=omega_f * correction_factor,
        amplitude_angle_rad=theta_0,
        correction_factor=correction_factor,
        simple_pendulum_correction_factor=simple_pendulum_factor,
        nonlinearity_gain=gain,
    )


def estimate_free_swing_frequency(
    samples: Iterable[tuple[float, float]],
    *,
    omega_min_rad_s: float,
    omega_max_rad_s: float,
    grid_count: int = 401,
) -> FreeSwingFrequencyEstimate:
    """Fit ``offset + C*cos(omega*t) + S*sin(omega*t)`` by grid search.

    Times may be irregular.  The final sample is used as the phase reference,
    which makes the fitted state at capture numerically well conditioned.
    """
    if (
        not math.isfinite(omega_min_rad_s)
        or not math.isfinite(omega_max_rad_s)
        or omega_min_rad_s <= 0.0
        or omega_max_rad_s <= omega_min_rad_s
    ):
        raise ValueError('frequency search bounds must satisfy 0 < min < max')
    if grid_count < 5:
        raise ValueError('frequency grid_count must be at least 5')

    finite_samples = [
        (float(time_s), float(position_mm))
        for time_s, position_mm in samples
        if math.isfinite(time_s) and math.isfinite(position_mm)
    ]
    if len(finite_samples) < 6:
        raise ValueError('free-swing fit needs at least 6 finite samples')
    finite_samples.sort(key=lambda item: item[0])
    times = np.asarray([item[0] for item in finite_samples], dtype=float)
    positions = np.asarray([item[1] for item in finite_samples], dtype=float)
    if times[-1] - times[0] <= 0.0:
        raise ValueError('free-swing fit window must have positive duration')
    relative_times = times - times[-1]

    frequencies = np.linspace(
        omega_min_rad_s, omega_max_rad_s, int(grid_count), dtype=float
    )

    def fit_at(omega: float) -> tuple[np.ndarray, float]:
        design = np.column_stack((
            np.ones_like(relative_times),
            np.cos(omega * relative_times),
            np.sin(omega * relative_times),
        ))
        coefficients, _, _, _ = np.linalg.lstsq(design, positions, rcond=None)
        residual = positions - design @ coefficients
        return coefficients, float(np.mean(residual * residual))

    # Evaluate the complete frequency grid as one batch of 3x3 normal
    # equations.  The earlier per-frequency ``lstsq`` loop occupied the
    # single-threaded ROS executor for roughly 65--75 ms with a 5 s/100 Hz
    # window.  During that pause payload samples were queued or dropped, which
    # made an otherwise continuous pre-motion sinusoid look discontinuous in
    # the run log.  This batched form is algebraically equivalent and leaves
    # only the final refined candidate for the more robust ``lstsq`` call.
    phases = frequencies[:, None] * relative_times[None, :]
    cosine = np.cos(phases)
    sine = np.sin(phases)
    sample_count = float(len(relative_times))

    normal = np.empty((len(frequencies), 3, 3), dtype=float)
    normal[:, 0, 0] = sample_count
    normal[:, 0, 1] = normal[:, 1, 0] = np.sum(cosine, axis=1)
    normal[:, 0, 2] = normal[:, 2, 0] = np.sum(sine, axis=1)
    normal[:, 1, 1] = np.sum(cosine * cosine, axis=1)
    normal[:, 1, 2] = normal[:, 2, 1] = np.sum(cosine * sine, axis=1)
    normal[:, 2, 2] = np.sum(sine * sine, axis=1)

    rhs = np.empty((len(frequencies), 3), dtype=float)
    rhs[:, 0] = np.sum(positions)
    rhs[:, 1] = cosine @ positions
    rhs[:, 2] = sine @ positions
    # rhs is a stack of vectors, one per frequency. NumPy 2 reads a 2-D b as a
    # matrix, so add the column axis explicitly (same result on NumPy 1).
    coefficients_grid = np.linalg.solve(normal, rhs[..., None])[..., 0]

    # SSE = y'y - 2*b'X'y + b'X'Xb.  Avoid constructing a prediction matrix
    # for every candidate while retaining the same least-squares objective.
    position_energy = float(positions @ positions)
    errors = (
        position_energy
        - 2.0 * np.einsum('gi,gi->g', coefficients_grid, rhs)
        + np.einsum(
            'gi,gij,gj->g', coefficients_grid, normal, coefficients_grid,
            optimize=True,
        )
    ) / sample_count
    errors = np.maximum(errors, 0.0)
    best_index = int(np.argmin(errors))
    best_omega = float(frequencies[best_index])

    # Quadratic interpolation provides sub-grid frequency precision without a
    # dependency on an iterative optimizer.
    if 0 < best_index < len(frequencies) - 1:
        left_error = float(errors[best_index - 1])
        center_error = float(errors[best_index])
        right_error = float(errors[best_index + 1])
        curvature = left_error - 2.0 * center_error + right_error
        if curvature > 1.0e-20:
            grid_step = float(frequencies[1] - frequencies[0])
            offset_steps = 0.5 * (left_error - right_error) / curvature
            offset_steps = max(-1.0, min(1.0, offset_steps))
            best_omega += offset_steps * grid_step

    coefficients, mean_square_error = fit_at(best_omega)
    offset_mm, cosine_mm, sine_mm = (float(value) for value in coefficients)
    amplitude_mm = math.hypot(cosine_mm, sine_mm)
    rmse_mm = math.sqrt(max(mean_square_error, 0.0))
    normalized_rmse = rmse_mm / max(amplitude_mm, 1.0e-12)
    return FreeSwingFrequencyEstimate(
        omega_n_rad_s=best_omega,
        offset_mm=offset_mm,
        cosine_coefficient_mm=cosine_mm,
        sine_coefficient_mm=sine_mm,
        amplitude_mm=amplitude_mm,
        rmse_mm=rmse_mm,
        normalized_rmse=normalized_rmse,
        reference_time_s=float(times[-1]),
        window_duration_s=float(times[-1] - times[0]),
        sample_count=len(times),
    )


def _terminal_residuals(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    move_duration_s: float,
    switch_time_s: float,
    A0: float,
    A1: float,
    initial_delay_s: float = 0.0,
) -> tuple[float, float]:
    """Evaluate the delayed two-pulse profile's terminal relative state."""
    x0 = initial_swing_mm
    v0 = initial_payload_velocity_mm_s
    vmax = maximum_speed_mm_s
    omega = omega_n_rad_s
    tp = move_duration_s
    ts = switch_time_s
    tau = initial_delay_s

    # State is [payload-minus-trolley position, relative velocity / omega].
    # A trolley-velocity jump du produces an instantaneous -du/omega jump in
    # the second state. Propagate the ID-start state and all command edges to
    # the final edge to verify both zero- and prescribed-delay designs.
    final_time_s = tau + tp + ts
    phase = omega * final_time_s
    position_residual = x0 * math.cos(phase) + (v0 / omega) * math.sin(phase)
    scaled_velocity_residual = (
        -x0 * math.sin(phase) + (v0 / omega) * math.cos(phase)
    )
    for event_time_s, velocity_jump_mm_s in (
        (tau, A0 * vmax),
        (tau + ts, A1 * vmax),
        (tau + tp, -A0 * vmax),
        (tau + tp + ts, -A1 * vmax),
    ):
        remaining_phase = omega * (final_time_s - event_time_s)
        jump = -velocity_jump_mm_s / omega
        position_residual += jump * math.sin(remaining_phase)
        scaled_velocity_residual += jump * math.cos(remaining_phase)
    return position_residual, omega * scaled_velocity_residual


def solve_nonzero_ic_shaper(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    move_duration_s: float,
    initial_delay_s: float = 0.0,
    maximum_absolute_gain: float | None = None,
    allow_separated_pulses: bool = False,
    residual_tolerance: float = 1.0e-8,
) -> NonzeroIcShaper:
    """Solve the two-impulse nonzero-initial-condition shaper.

    This is the closed-form solution in the supplied MATLAB example, extended
    by the paper's prescribed ``initial_delay_s``. The supplied initial state
    is always the state at the beginning of that delay. The
    returned command is ``A0*vmax`` until ``Ts``, ``vmax`` until ``tp``, and
    ``A1*vmax`` until ``tp+Ts``.  The supplied equations can legitimately
    return a negative coefficient or one greater than unity.  Set
    ``maximum_absolute_gain`` to impose a hardware command-speed bound without
    changing that closed-form solution.
    """
    values = {
        'initial_swing_mm': initial_swing_mm,
        'initial_payload_velocity_mm_s': initial_payload_velocity_mm_s,
        'maximum_speed_mm_s': maximum_speed_mm_s,
        'omega_n_rad_s': omega_n_rad_s,
        'move_duration_s': move_duration_s,
        'initial_delay_s': initial_delay_s,
        'residual_tolerance': residual_tolerance,
    }
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f'{name} must be finite')
    if maximum_speed_mm_s <= 0.0:
        raise ValueError('maximum_speed_mm_s must be positive')
    if omega_n_rad_s <= 0.0:
        raise ValueError('omega_n_rad_s must be positive')
    if move_duration_s <= 0.0:
        raise ValueError('move_duration_s must be positive')
    if initial_delay_s < 0.0:
        raise ValueError('initial_delay_s must be nonnegative')
    if residual_tolerance <= 0.0:
        raise ValueError('residual_tolerance must be positive')
    if maximum_absolute_gain is not None and (
        not math.isfinite(maximum_absolute_gain)
        or maximum_absolute_gain < 1.0
    ):
        raise ValueError('maximum_absolute_gain must be finite and at least 1')

    x0 = float(initial_swing_mm)
    v0 = float(initial_payload_velocity_mm_s)
    vmax = float(maximum_speed_mm_s)
    omega = float(omega_n_rad_s)
    tp = float(move_duration_s)
    tau = float(initial_delay_s)

    # The zero-state limit of the supplied formula is 0/0.  Its continuous
    # physical solution is the ordinary undamped ZV shaper.
    normalized_ic = math.hypot(omega * x0 / vmax, v0 / vmax)
    if normalized_ic <= 1.0e-12:
        switch_time_s = math.pi / omega
        A0 = 0.5
        A1 = 0.5
    else:
        pulse_phase = omega * tp
        pulse_half_sine = math.sin(0.5 * pulse_phase)
        if abs(pulse_half_sine) <= 1.0e-12:
            raise ValueError(
                "nonzero-IC pulse duration is singular at this frequency")
        delta = omega * (tau + 0.5 * tp)
        R = (
            omega * x0 * math.cos(delta) + v0 * math.sin(delta)
        ) / (2.0 * vmax * pulse_half_sine)
        I = (
            omega * x0 * math.sin(delta) - v0 * math.cos(delta)
        ) / (2.0 * vmax * pulse_half_sine)

        # alpha=(R-1)/I. Keep numerator and denominator separate so atan2
        # remains well-conditioned when I is small.
        alpha_numerator = R - 1.0
        alpha_denominator = I

        # This is algebraically atan2(2*alpha/(alpha^2+1),
        # (1-alpha^2)/(alpha^2+1)), but remains well-conditioned when the
        # denominator of alpha approaches zero.
        scale = math.hypot(alpha_numerator, alpha_denominator)
        if scale <= 1.0e-14:
            raise ValueError('nonzero-IC phase equation is singular for this move')
        numerator_scaled = alpha_numerator / scale
        denominator_scaled = alpha_denominator / scale
        switch_phase = math.atan2(
            2.0 * numerator_scaled * denominator_scaled,
            denominator_scaled**2 - numerator_scaled**2,
        )
        if switch_phase <= 1.0e-12:
            switch_phase += 2.0 * math.pi
        switch_time_s = switch_phase / omega

        amplitude_denominator = math.sin(switch_phase)
        if abs(amplitude_denominator) <= 1.0e-12:
            raise ValueError('nonzero-IC amplitude equation is singular for this move')
        A1 = -I / amplitude_denominator
        A0 = 1.0 - A1

    time_tolerance_s = 1.0e-10 * max(1.0, tp)
    if switch_time_s <= 0.0 or (
        not allow_separated_pulses
        and switch_time_s > tp + time_tolerance_s
    ):
        raise ValueError(
            f'nonzero-IC switch time Ts={switch_time_s:.6f}s is outside '
            f'the monotonic interval (0, tp={tp:.6f}s]'
        )
    if not allow_separated_pulses:
        switch_time_s = min(switch_time_s, tp)

    if not (math.isfinite(A0) and math.isfinite(A1)):
        raise ValueError('nonzero-IC solution produced non-finite amplitudes')
    if maximum_absolute_gain is not None and max(
        abs(A0), abs(A1), 1.0
    ) > maximum_absolute_gain + 1.0e-10:
        raise ValueError(
            f'nonzero-IC solution exceeds the command-speed bound: '
            f'A0={A0:.6f}, A1={A1:.6f}, '
            f'maximum absolute gain={maximum_absolute_gain:.6f}'
        )

    position_residual, velocity_residual = _terminal_residuals(
        initial_swing_mm=x0,
        initial_payload_velocity_mm_s=v0,
        maximum_speed_mm_s=vmax,
        omega_n_rad_s=omega,
        move_duration_s=tp,
        switch_time_s=switch_time_s,
        A0=A0,
        A1=A1,
        initial_delay_s=tau,
    )
    residual_scale = max(abs(x0), abs(v0) / omega, vmax / omega, 1.0)
    normalized_residual = max(
        abs(position_residual), abs(velocity_residual) / omega
    ) / residual_scale
    if normalized_residual > residual_tolerance:
        raise ValueError(
            'closed-form nonzero-IC solution failed terminal verification: '
            f'position={position_residual:.6g}mm, '
            f'velocity={velocity_residual:.6g}mm/s'
        )

    return NonzeroIcShaper(
        A0=A0,
        A1=A1,
        switch_time_s=switch_time_s,
        move_duration_s=tp,
        omega_n_rad_s=omega,
        initial_swing_mm=x0,
        initial_payload_velocity_mm_s=v0,
        terminal_position_residual_mm=position_residual,
        terminal_velocity_residual_mm_s=velocity_residual,
    )


def _robust_terminal_state(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_rad_s: float,
    move_duration_s: float,
    impulse_times_s: np.ndarray,
    start_amplitudes: np.ndarray,
    stop_amplitudes: np.ndarray,
) -> np.ndarray:
    """Return terminal ``[position, velocity/omega]`` for one staircase."""

    final_time_s = move_duration_s + float(impulse_times_s[-1])

    def transition(elapsed_s: float) -> np.ndarray:
        phase = omega_rad_s * elapsed_s
        cosine = math.cos(phase)
        sine = math.sin(phase)
        return np.asarray(((cosine, sine), (-sine, cosine)), dtype=float)

    state = transition(final_time_s) @ np.asarray((
        initial_swing_mm,
        initial_payload_velocity_mm_s / omega_rad_s,
    ))
    velocity_jump = maximum_speed_mm_s / omega_rad_s
    for delay_s, amplitude in zip(impulse_times_s, start_amplitudes):
        state += transition(final_time_s - float(delay_s)) @ np.asarray((
            0.0, -velocity_jump * float(amplitude),
        ))
    for delay_s, amplitude in zip(impulse_times_s, stop_amplitudes):
        state += transition(
            final_time_s - move_duration_s - float(delay_s)
        ) @ np.asarray((0.0, velocity_jump * float(amplitude)))
    return state


def solve_nonzero_ic_five_switch(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    move_duration_s: float,
    initial_delay_s: float = 0.0,
    maximum_absolute_gain: float | None = None,
    require_forward_only: bool = False,
    residual_tolerance: float = 1.0e-8,
) -> NonzeroIcFiveSwitchShaper:
    """Evaluate the exact nonzero-IC five-switch closed form.

    The supplied initial condition is defined at the beginning of
    initial_delay_s. It is propagated freely to the first command, after
    which the exact alpha, beta, gamma, delta, fixed phases, and five
    analytical amplitudes are used without numerical optimization.
    """
    values = {
        'initial_swing_mm': initial_swing_mm,
        'initial_payload_velocity_mm_s': initial_payload_velocity_mm_s,
        'maximum_speed_mm_s': maximum_speed_mm_s,
        'omega_n_rad_s': omega_n_rad_s,
        'move_duration_s': move_duration_s,
        'initial_delay_s': initial_delay_s,
        'residual_tolerance': residual_tolerance,
    }
    if any(not math.isfinite(float(value)) for value in values.values()):
        raise ValueError('nonzero-IC five-switch inputs must be finite')
    if maximum_speed_mm_s <= 0.0 or omega_n_rad_s <= 0.0:
        raise ValueError('nonzero-IC five-switch speed and frequency must be positive')
    if move_duration_s <= 0.0:
        raise ValueError('nonzero-IC five-switch move duration must be positive')
    if initial_delay_s < 0.0:
        raise ValueError('nonzero-IC five-switch initial delay must be nonnegative')
    if residual_tolerance <= 0.0:
        raise ValueError('nonzero-IC five-switch residual tolerance must be positive')
    if maximum_absolute_gain is not None and (
        not math.isfinite(maximum_absolute_gain)
        or maximum_absolute_gain <= 0.0
    ):
        raise ValueError('maximum absolute gain must be finite and positive')

    omega = float(omega_n_rad_s)
    vmax = float(maximum_speed_mm_s)
    pulse_duration = float(move_duration_s)
    delay = float(initial_delay_s)
    delay_phase = omega * delay
    cosine = math.cos(delay_phase)
    sine = math.sin(delay_phase)
    activation_swing_mm = (
        float(initial_swing_mm) * cosine
        + float(initial_payload_velocity_mm_s) * sine / omega
    )
    activation_velocity_mm_s = (
        -omega * float(initial_swing_mm) * sine
        + float(initial_payload_velocity_mm_s) * cosine
    )

    alpha = omega * activation_swing_mm / vmax
    beta = activation_velocity_mm_s / vmax
    theta_p = omega * pulse_duration
    pulse_phasor = 1.0 - np.exp(-1j * theta_p)
    if abs(pulse_phasor) <= 1.0e-8:
        raise ValueError(
            'singular nonzero-IC five-switch pulse: omega*Tp is an integer '
            'multiple of 2*pi')
    gamma = (beta + 1j * alpha) / pulse_phasor
    delta = (
        theta_p * np.exp(-1j * theta_p) * gamma - alpha
    ) / pulse_phasor
    gr, gi = float(gamma.real), float(gamma.imag)
    dr, di = float(delta.real), float(delta.imag)
    amplitudes = np.asarray((
        (1.0 + 3.0 * gr) / 4.0 + gi / 2.0
        - (dr + di) / (2.0 * math.pi),
        di / math.pi - 3.0 * gi / 2.0,
        (1.0 - gr) / 2.0 + gi - di / math.pi,
        di / math.pi - gi / 2.0,
        (1.0 - gr) / 4.0 + gi / 2.0
        + (dr - di) / (2.0 * math.pi),
    ), dtype=float)
    phases = np.arange(5, dtype=float) * math.pi / 2.0
    times = phases / omega

    S = np.sum(amplitudes * np.exp(-1j * phases))
    D = np.sum(amplitudes * phases * np.exp(-1j * phases))
    nominal_error = pulse_phasor * S - beta - 1j * alpha
    derivative_error = (
        theta_p * np.exp(-1j * theta_p) * S
        - pulse_phasor * D - alpha
    )
    if max(
        abs(float(np.sum(amplitudes)) - 1.0),
        abs(nominal_error),
        abs(derivative_error),
    ) > residual_tolerance:
        raise ValueError('nonzero-IC five-switch closed form failed phasor verification')

    terminal = _robust_terminal_state(
        initial_swing_mm=activation_swing_mm,
        initial_payload_velocity_mm_s=activation_velocity_mm_s,
        maximum_speed_mm_s=vmax,
        omega_rad_s=omega,
        move_duration_s=pulse_duration,
        impulse_times_s=times,
        start_amplitudes=amplitudes,
        stop_amplitudes=amplitudes,
    )
    scale = max(
        abs(activation_swing_mm),
        abs(activation_velocity_mm_s) / omega,
        vmax / omega,
        1.0,
    )
    normalized_terminal = max(
        abs(float(terminal[0])), abs(float(terminal[1]))
    ) / scale
    if normalized_terminal > residual_tolerance:
        raise ValueError(
            'nonzero-IC five-switch terminal verification failed: '
            f'normalized residual={normalized_terminal:.3e}')

    result = NonzeroIcFiveSwitchShaper(
        impulse_times_s=tuple(float(value) for value in times),
        amplitudes=tuple(float(value) for value in amplitudes),
        move_duration_s=pulse_duration,
        omega_n_rad_s=omega,
        initial_swing_mm=float(initial_swing_mm),
        initial_payload_velocity_mm_s=float(initial_payload_velocity_mm_s),
        initial_delay_s=delay,
        terminal_position_residual_mm=float(terminal[0]),
        terminal_velocity_residual_mm_s=float(terminal[1] * omega),
        derivative_condition_error=float(abs(derivative_error)),
    )
    max_gain = max(abs(result.minimum_gain), abs(result.maximum_gain))
    if maximum_absolute_gain is not None and (
        max_gain > maximum_absolute_gain + 1.0e-10
    ):
        raise ValueError(
            'nonzero-IC five-switch command exceeds the speed bound: '
            f'gain range=[{result.minimum_gain:.6f}, '
            f'{result.maximum_gain:.6f}], maximum absolute gain='
            f'{maximum_absolute_gain:.6f}')
    if require_forward_only and not result.is_forward_only:
        raise ValueError(
            'nonzero-IC five-switch command is not forward-only: '
            f'gain range=[{result.minimum_gain:.6f}, '
            f'{result.maximum_gain:.6f}]')
    return result

def _three_pulse_equations(variables, phi, alpha, beta):
    """Paper conditions in phase form, theta_k = omega*T_k, Phi = omega*Tp.

    Rows: Re and Im of nominal cancellation, the two frequency-derivative
    conditions (scaled by omega/vmax), and unity gain.
    """
    a0, a1, a2, theta1, theta2 = variables
    rows = np.zeros(5)
    for amplitude, theta in ((a0, 0.0), (a1, theta1), (a2, theta2)):
        end = theta + phi
        rows[0] += amplitude * (math.cos(theta) - math.cos(end))
        rows[1] += amplitude * (math.sin(end) - math.sin(theta))
        rows[2] += amplitude * (end * math.cos(end) - theta * math.cos(theta))
        rows[3] += amplitude * (theta * math.sin(theta) - end * math.sin(end))
        rows[4] += amplitude
    rows[0] -= beta
    rows[1] -= alpha
    rows[2] -= alpha
    rows[4] -= 1.0
    return rows


def _staircase_segments(times, amplitudes, pulse_duration):
    changes = sorted(
        [(float(t), float(a)) for t, a in zip(times, amplitudes)]
        + [(float(t) + pulse_duration, -float(a)) for t, a in zip(times, amplitudes)])
    edges = []
    for time_s, _ in changes:
        if not edges or time_s - edges[-1] > 1.0e-9:
            edges.append(time_s)
    return [later - earlier for earlier, later in zip(edges, edges[1:])]


def solve_nonzero_ic_three_pulse_robust(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    move_duration_s: float,
    initial_delay_s: float = 0.0,
    minimum_segment_s: float = 0.4,
    maximum_final_delay_periods: float = 4.0,
    residual_tolerance: float = 1.0e-8,
) -> NonzeroIcThreePulseShaper:
    """Solve the professor's robust three-pulse NZIC shaper numerically.

    Unknowns A0, A1, A2, T1, T2 (T0 = 0); conditions g1..g5 of the paper:
    zero residual at omega, zero d(residual)/d(omega) with the initial state
    held fixed, and A0 + A1 + A2 = 1. The system is nonlinear with several
    solutions, so a fixed deterministic grid of starting points is used. A
    solution is admissible when every A_k >= 0 (speed stays in [0, vmax]),
    0 < T1 < T2 <= maximum_final_delay_periods periods and every
    constant-velocity segment lasts at least ``minimum_segment_s``. The
    admissible solution with the smallest T2 is returned. Raises ValueError
    when none is found (which does not prove that none exists).
    """
    from scipy.optimize import fsolve

    values = (initial_swing_mm, initial_payload_velocity_mm_s, maximum_speed_mm_s,
              omega_n_rad_s, move_duration_s, initial_delay_s, minimum_segment_s,
              maximum_final_delay_periods, residual_tolerance)
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError('nonzero-IC three-pulse inputs must be finite')
    if maximum_speed_mm_s <= 0.0 or omega_n_rad_s <= 0.0 or move_duration_s <= 0.0:
        raise ValueError('nonzero-IC three-pulse speed, frequency and duration must be positive')
    if initial_delay_s < 0.0 or minimum_segment_s < 0.0:
        raise ValueError('nonzero-IC three-pulse delay and minimum segment must be nonnegative')
    if maximum_final_delay_periods <= 0.0 or residual_tolerance <= 0.0:
        raise ValueError('nonzero-IC three-pulse limits must be positive')

    omega = float(omega_n_rad_s)
    vmax = float(maximum_speed_mm_s)
    pulse_duration = float(move_duration_s)
    delay = float(initial_delay_s)
    cosine, sine = math.cos(omega * delay), math.sin(omega * delay)
    activation_swing_mm = (
        float(initial_swing_mm) * cosine
        + float(initial_payload_velocity_mm_s) * sine / omega)
    activation_velocity_mm_s = (
        -omega * float(initial_swing_mm) * sine
        + float(initial_payload_velocity_mm_s) * cosine)
    alpha = omega * activation_swing_mm / vmax
    beta = activation_velocity_mm_s / vmax
    phi = omega * pulse_duration
    if abs(1.0 - complex(math.cos(phi), -math.sin(phi))) <= 1.0e-8:
        raise ValueError(
            'singular nonzero-IC three-pulse pulse: omega*Tp is an integer multiple of 2*pi')

    theta_max = 2.0 * math.pi * float(maximum_final_delay_periods)
    candidates = []
    # Seeds cover the whole admissible region 0 < theta1 < theta2 <= theta_max at about one
    # seed per radian in each direction; a coarser grid that only reached 2 periods missed
    # admissible roots (e.g. every XV design above 5 deg at vmax 375, xf 1000).
    starts = np.linspace(0.05, theta_max, max(24, int(math.ceil(theta_max)) + 1))
    for theta1_start in starts:
        for theta2_start in starts[starts > theta1_start]:
            # Seed the amplitudes from the three conditions linear in them.
            matrix = np.array([
                [math.cos(t) - math.cos(t + phi) for t in (0.0, theta1_start, theta2_start)],
                [math.sin(t + phi) - math.sin(t) for t in (0.0, theta1_start, theta2_start)],
                [1.0, 1.0, 1.0],
            ])
            try:
                seed_amplitudes = np.linalg.solve(matrix, np.array([beta, alpha, 1.0]))
            except np.linalg.LinAlgError:
                seed_amplitudes = np.full(3, 1.0 / 3.0)
            if not np.all(np.isfinite(seed_amplitudes)) or np.max(np.abs(seed_amplitudes)) > 10.0:
                seed_amplitudes = np.full(3, 1.0 / 3.0)
            start = np.concatenate((seed_amplitudes, (theta1_start, theta2_start)))
            solution, _, flag, _ = fsolve(
                _three_pulse_equations, start, args=(phi, alpha, beta),
                full_output=True, xtol=1.0e-13)
            if flag != 1:
                continue
            if np.max(np.abs(_three_pulse_equations(solution, phi, alpha, beta))) > residual_tolerance:
                continue
            a0, a1, a2, theta1, theta2 = (float(value) for value in solution)
            if min(a0, a1, a2) < -1.0e-9:
                continue
            if not (0.0 < theta1 < theta2 <= theta_max):
                continue
            times = (0.0, theta1 / omega, theta2 / omega)
            amplitudes = (max(a0, 0.0), max(a1, 0.0), max(a2, 0.0))
            segments = _staircase_segments(times, amplitudes, pulse_duration)
            if min(segments) < float(minimum_segment_s) - 1.0e-9:
                continue
            if any(abs(theta2 - other[1][2] * omega) < 1.0e-6
                   and abs(theta1 - other[1][1] * omega) < 1.0e-6 for other in candidates):
                continue
            candidates.append((theta2, times, amplitudes))
    if not candidates:
        raise ValueError(
            'no admissible robust three-pulse solution (A_k >= 0, segments >= '
            f'{minimum_segment_s:.3f} s, T2 <= {maximum_final_delay_periods:g} periods) '
            f'for x0={activation_swing_mm:.2f} mm, v0={activation_velocity_mm_s:.2f} mm/s, '
            f'vmax={vmax:.1f} mm/s, Tp={pulse_duration:.3f} s, omega={omega:.4f} rad/s')
    candidates.sort(key=lambda item: item[0])
    _, times, amplitudes = candidates[0]

    terminal = _robust_terminal_state(
        initial_swing_mm=activation_swing_mm,
        initial_payload_velocity_mm_s=activation_velocity_mm_s,
        maximum_speed_mm_s=vmax,
        omega_rad_s=omega,
        move_duration_s=pulse_duration,
        impulse_times_s=np.asarray(times),
        start_amplitudes=np.asarray(amplitudes),
        stop_amplitudes=np.asarray(amplitudes),
    )
    scale = max(abs(activation_swing_mm), abs(activation_velocity_mm_s) / omega,
                vmax / omega, 1.0)
    normalized_terminal = max(abs(float(terminal[0])), abs(float(terminal[1]))) / scale
    if normalized_terminal > 1.0e3 * residual_tolerance:
        raise ValueError(
            'nonzero-IC three-pulse terminal verification failed: '
            f'normalized residual={normalized_terminal:.3e}')
    rows = _three_pulse_equations(
        (*amplitudes, times[1] * omega, times[2] * omega), phi, alpha, beta)
    return NonzeroIcThreePulseShaper(
        impulse_times_s=times,
        amplitudes=amplitudes,
        move_duration_s=pulse_duration,
        omega_n_rad_s=omega,
        initial_swing_mm=float(initial_swing_mm),
        initial_payload_velocity_mm_s=float(initial_payload_velocity_mm_s),
        initial_delay_s=delay,
        terminal_position_residual_mm=float(terminal[0]),
        terminal_velocity_residual_mm_s=float(terminal[1] * omega),
        derivative_condition_error=float(math.hypot(rows[2], rows[3])),
        minimum_segment_s=float(minimum_segment_s),
        candidate_count=len(candidates),
    )


def solve_robust_nonzero_ic_shaper(
    *,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    maximum_speed_mm_s: float,
    omega_n_rad_s: float,
    move_duration_s: float,
    frequency_band_fraction: float = 0.05,
    band_sample_count: int = 21,
    residual_tolerance: float = 1.0e-7,
) -> RobustNonzeroIcShaper:
    """Optimize a forward-only NZIC staircase over a frequency band.

    The ordinary two-impulse closed form supplies an exactly feasible seed.
    One intermediate start/stop opportunity and separate positive start and
    stop weights add freedom to reduce off-nominal residual.  The optimizer
    enforces unity start/stop sums, equal first moments (exact travel), and
    exact nominal terminal position and velocity.  It then minimizes a smooth
    approximation of the worst residual across the requested frequency band.

    This is a specified-insensitivity robust NZIC profile, not the existing
    zero-initial-condition ZVD baseline.
    """

    values = {
        'initial_swing_mm': initial_swing_mm,
        'initial_payload_velocity_mm_s': initial_payload_velocity_mm_s,
        'maximum_speed_mm_s': maximum_speed_mm_s,
        'omega_n_rad_s': omega_n_rad_s,
        'move_duration_s': move_duration_s,
        'residual_tolerance': residual_tolerance,
    }
    if any(not math.isfinite(float(value)) for value in values.values()):
        raise ValueError('robust nonzero-IC inputs must be finite')
    if maximum_speed_mm_s <= 0.0 or omega_n_rad_s <= 0.0:
        raise ValueError('robust nonzero-IC speed and frequency must be positive')
    if move_duration_s <= 0.0:
        raise ValueError('robust nonzero-IC move duration must be positive')
    if (
        not math.isfinite(frequency_band_fraction)
        or not 0.0 < frequency_band_fraction < 0.25
    ):
        raise ValueError('robust frequency band fraction must be in (0, 0.25)')
    if band_sample_count < 5:
        raise ValueError('robust frequency band needs at least 5 samples')
    if residual_tolerance <= 0.0:
        raise ValueError('robust residual tolerance must be positive')

    baseline = solve_nonzero_ic_shaper(
        initial_swing_mm=initial_swing_mm,
        initial_payload_velocity_mm_s=initial_payload_velocity_mm_s,
        maximum_speed_mm_s=maximum_speed_mm_s,
        omega_n_rad_s=omega_n_rad_s,
        move_duration_s=move_duration_s,
        maximum_absolute_gain=1.0,
        residual_tolerance=residual_tolerance,
    )
    initial_amplitude_mm = math.hypot(
        initial_swing_mm,
        initial_payload_velocity_mm_s / omega_n_rad_s,
    )
    if initial_amplitude_mm < 1.0e-6:
        raise ValueError(
            'robust nonzero-IC optimization needs a measurable initial state')

    # Variables are start weights p[0:3], stop weights q[0:3], and the two
    # nonzero impulse times.  The seed exactly reproduces the closed form.
    initial_variables = np.asarray((
        baseline.A0, 0.0, baseline.A1,
        baseline.A0, 0.0, baseline.A1,
        0.5 * baseline.switch_time_s, baseline.switch_time_s,
    ), dtype=float)
    sample_scales = np.linspace(
        1.0 - frequency_band_fraction,
        1.0 + frequency_band_fraction,
        int(band_sample_count),
    )

    def unpack(variables: np.ndarray):
        return (
            variables[:3],
            variables[3:6],
            np.asarray((0.0, variables[6], variables[7])),
        )

    def normalized_profile_terminals(
        times: np.ndarray,
        start: np.ndarray,
        stop: np.ndarray,
        frequency_scales: np.ndarray,
    ) -> np.ndarray:
        scales = np.asarray(frequency_scales, dtype=float)
        omegas = omega_n_rad_s * scales
        final_time_s = move_duration_s + times[-1]
        initial_phase = omegas * final_time_s
        position = (
            initial_swing_mm * np.cos(initial_phase)
            + initial_payload_velocity_mm_s / omegas * np.sin(initial_phase)
        )
        velocity_over_omega = (
            -initial_swing_mm * np.sin(initial_phase)
            + initial_payload_velocity_mm_s / omegas * np.cos(initial_phase)
        )
        jump = maximum_speed_mm_s / omegas
        for delay_s, amplitude in zip(times, start):
            phase = omegas * (final_time_s - delay_s)
            position -= jump * amplitude * np.sin(phase)
            velocity_over_omega -= jump * amplitude * np.cos(phase)
        for delay_s, amplitude in zip(times, stop):
            phase = omegas * (final_time_s - move_duration_s - delay_s)
            position += jump * amplitude * np.sin(phase)
            velocity_over_omega += jump * amplitude * np.cos(phase)
        return np.column_stack((position, velocity_over_omega)) / initial_amplitude_mm

    def normalized_terminals(
        variables: np.ndarray, frequency_scales: np.ndarray
    ) -> np.ndarray:
        start, stop, times = unpack(variables)
        return normalized_profile_terminals(
            times, start, stop, frequency_scales)

    def normalized_terminal(
        variables: np.ndarray, frequency_scale: float
    ) -> np.ndarray:
        return normalized_terminals(
            variables, np.asarray((frequency_scale,))
        )[0]

    def equality_constraints(variables: np.ndarray) -> np.ndarray:
        start, stop, times = unpack(variables)
        nominal = normalized_terminal(variables, 1.0)
        return np.asarray((
            float(np.sum(start) - 1.0),
            float(np.sum(stop) - 1.0),
            float(np.dot(start - stop, times) / move_duration_s),
            float(nominal[0]),
            float(nominal[1]),
        ))

    def band_objective(variables: np.ndarray) -> float:
        residuals = normalized_terminals(variables, sample_scales)
        residual_norms = np.linalg.norm(residuals, axis=1)
        # An eighth norm is smooth for SLSQP but emphasizes the edge/worst
        # residual much more strongly than an ordinary least-squares mean.
        return float(np.sum((residual_norms**2 + 1.0e-16) ** 4) ** 0.125)

    minimum_time_gap_s = 1.0e-4
    constraints = [
        {'type': 'eq', 'fun': equality_constraints},
        {
            'type': 'ineq',
            'fun': lambda variables: variables[6] - minimum_time_gap_s,
        },
        {
            'type': 'ineq',
            'fun': lambda variables: (
                variables[7] - variables[6] - minimum_time_gap_s
            ),
        },
        {
            'type': 'ineq',
            'fun': lambda variables: move_duration_s - variables[7],
        },
    ]
    result = minimize(
        band_objective,
        initial_variables,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * 6 + [
            (minimum_time_gap_s, move_duration_s),
            (2.0 * minimum_time_gap_s, move_duration_s),
        ],
        constraints=constraints,
        options={'ftol': 1.0e-12, 'maxiter': 1000, 'disp': False},
    )
    equality_error = float(np.max(np.abs(equality_constraints(result.x))))
    if not result.success or equality_error > residual_tolerance:
        raise ValueError(
            'no forward-only robust nonzero-IC schedule was found: '
            f'{result.message}; equality error={equality_error:.3e}')

    start_raw, stop_raw, times_raw = unpack(result.x)
    start = np.asarray([
        0.0 if abs(value) < 1.0e-10 else float(value)
        for value in start_raw
    ])
    stop = np.asarray([
        0.0 if abs(value) < 1.0e-10 else float(value)
        for value in stop_raw
    ])
    times = np.asarray(times_raw, dtype=float)
    terminal = _robust_terminal_state(
        initial_swing_mm=initial_swing_mm,
        initial_payload_velocity_mm_s=initial_payload_velocity_mm_s,
        maximum_speed_mm_s=maximum_speed_mm_s,
        omega_rad_s=omega_n_rad_s,
        move_duration_s=move_duration_s,
        impulse_times_s=times,
        start_amplitudes=start,
        stop_amplitudes=stop,
    )
    terminal_fraction = max(
        abs(float(terminal[0])), abs(float(terminal[1]))
    ) / initial_amplitude_mm
    if terminal_fraction > residual_tolerance:
        raise ValueError(
            'robust nonzero-IC schedule failed nominal verification: '
            f'normalized residual={terminal_fraction:.3e}')

    dense_scales = np.linspace(
        1.0 - frequency_band_fraction,
        1.0 + frequency_band_fraction,
        101,
    )

    def worst_case(
        impulse_times: np.ndarray,
        start_weights: np.ndarray,
        stop_weights: np.ndarray,
    ) -> float:
        return float(np.max(np.linalg.norm(
            normalized_profile_terminals(
                impulse_times, start_weights, stop_weights, dense_scales
            ),
            axis=1,
        )))

    robust_worst = worst_case(times, start, stop)
    baseline_times = np.asarray((0.0, baseline.switch_time_s))
    baseline_weights = np.asarray((baseline.A0, baseline.A1))
    baseline_worst = worst_case(
        baseline_times, baseline_weights, baseline_weights)
    if robust_worst >= baseline_worst - 1.0e-6:
        raise ValueError(
            'robust nonzero-IC optimization did not improve the frequency band: '
            f'robust={robust_worst:.6f}, baseline={baseline_worst:.6f}')

    robust = RobustNonzeroIcShaper(
        impulse_times_s=tuple(float(value) for value in times),
        start_amplitudes=tuple(float(value) for value in start),
        stop_amplitudes=tuple(float(value) for value in stop),
        move_duration_s=float(move_duration_s),
        omega_n_rad_s=float(omega_n_rad_s),
        initial_swing_mm=float(initial_swing_mm),
        initial_payload_velocity_mm_s=float(initial_payload_velocity_mm_s),
        terminal_position_residual_mm=float(terminal[0]),
        terminal_velocity_residual_mm_s=float(terminal[1] * omega_n_rad_s),
        frequency_band_fraction=float(frequency_band_fraction),
        worst_case_residual_fraction=robust_worst,
        baseline_worst_case_residual_fraction=baseline_worst,
        optimizer_iterations=int(getattr(result, 'nit', 0)),
    )
    gains = tuple(gain for _, gain in robust.gain_events())
    if min(gains) < -1.0e-8 or max(gains) > 1.0 + 1.0e-8:
        raise ValueError('robust nonzero-IC command is not forward-only')
    return robust
