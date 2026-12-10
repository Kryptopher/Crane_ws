import math
import threading
from collections import deque
from types import SimpleNamespace

import pytest

import payload_perception.encoder_serial_node as encoder_module
from payload_perception.encoder_serial_node import EncoderSerialNode


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _velocity_only_node(alpha=0.35):
    node = object.__new__(EncoderSerialNode)
    node._prev_rel_t = None
    node._prev_rel_pos = None
    node._prev_rel_vel = None
    node._last_raw_rel_vel = None
    node._rel_vel_min_dt_s = 0.003
    node._rel_vel_alpha = alpha
    node._rel_vel_ref_dt_s = 0.0
    return node


def test_relative_velocity_exposes_raw_derivative_before_ema():
    node = _velocity_only_node()

    filtered, raw = node._payload_relative_velocity(1.0, (0.0, 0.0, 0.0))
    assert all(math.isnan(value) for value in filtered)
    assert all(math.isnan(value) for value in raw)

    filtered, raw = node._payload_relative_velocity(1.01, (0.01, 0.0, 0.0))
    assert raw[0] == pytest.approx(1.0)
    assert filtered[0] == pytest.approx(1.0)

    filtered, raw = node._payload_relative_velocity(1.02, (0.03, 0.0, 0.0))
    assert raw[0] == pytest.approx(2.0)
    assert filtered[0] == pytest.approx(0.35 * 2.0 + 0.65 * 1.0)


def test_relative_counts_apply_measured_pitch_and_roll_sign_convention():
    node = object.__new__(EncoderSerialNode)
    node._pitch_raw = 125
    node._roll_raw = -80
    node._pitch_zero = 100
    node._roll_zero = -50
    node._invert_pitch = False
    node._invert_roll = True

    pitch, roll = node._relative_counts_locked()

    assert pitch == 25
    assert roll == 30


def test_publish_uses_serial_receive_time_and_does_not_repeat_pose(monkeypatch):
    node = object.__new__(EncoderSerialNode)
    node._lock = threading.Lock()
    node._arduino_ms = 1234.0
    node._pitch_raw = 10
    node._roll_raw = 20
    node._transport = [float('nan')] * 3
    node._gyro_dps = [0.0] * 6
    node._packet_age_ms = 0.0
    node._packet_seen = 1.0
    node._serial_lines = 7
    node._parse_errors = 0
    node._wrap_events = 0
    node._last_rx_mono = 12.345
    node._last_sample_mono = 12.345
    node._encoder_sequence = float('nan')
    node._encoder_sample_us = float('nan')
    node._device_timestamp_active = False
    node._dropped_queued_samples = 0
    node._device_period_us = float('nan')
    node._publish_tick_count = 0
    node._stale_timeout_s = 0.5
    node._sample_queue = deque([(
        1234.0, 10, 20, [float('nan')] * 3, [0.0] * 6,
        0.0, 1.0, 12.345, 12.345, 7,
    )])
    node._t0 = 10.0
    node._deg_per_count = 0.1
    node._relative_counts_locked = lambda: (10, 20)
    node.pub = _Publisher()
    node.pub_rel = _Publisher()
    node.pub_imu = _Publisher()
    node.pub_transport = _Publisher()
    node.pub_diag = _Publisher()
    node._build_rel_msg = lambda t, pitch, roll, age: SimpleNamespace(
        t=t, pitch=pitch, roll=roll, age=age)
    node._build_imu_msg = lambda *values: SimpleNamespace(values=values)
    monkeypatch.setattr(encoder_module.time, 'monotonic', lambda: 12.350)

    node._publish()

    assert len(node.pub.messages) == 1
    assert node.pub.messages[0].data[0] == pytest.approx(2.345)
    assert node.pub_rel.messages[0].age == pytest.approx(5.0)
    assert node.pub_diag.messages[0].data[18] == pytest.approx(5.0)

    node._publish()

    assert len(node.pub.messages) == 1
    assert len(node.pub_rel.messages) == 1
    assert len(node.pub_imu.messages) == 1
    assert len(node.pub_transport.messages) == 1
    assert len(node.pub_diag.messages) == 1


def test_publish_fifo_preserves_samples_when_serial_and_timer_ticks_cross(
        monkeypatch):
    node = object.__new__(EncoderSerialNode)
    node._lock = threading.Lock()
    node._arduino_ms = 1240.0
    node._pitch_raw = 12
    node._roll_raw = 22
    node._transport = [float('nan')] * 3
    node._gyro_dps = [float('nan')] * 6
    node._packet_age_ms = float('nan')
    node._packet_seen = 0.0
    node._serial_lines = 8
    node._parse_errors = 0
    node._wrap_events = 0
    node._last_rx_mono = 12.350
    node._last_sample_mono = 12.350
    node._encoder_sequence = float('nan')
    node._encoder_sample_us = float('nan')
    node._device_timestamp_active = False
    node._dropped_queued_samples = 0
    node._device_period_us = float('nan')
    node._publish_tick_count = 0
    node._stale_timeout_s = 0.5
    node._sample_queue = deque([
        (1234.0, 10, 20, [float('nan')] * 3, [float('nan')] * 6,
         float('nan'), 0.0, 12.345, 12.345, 7),
        (1240.0, 12, 22, [float('nan')] * 3, [float('nan')] * 6,
         float('nan'), 0.0, 12.350, 12.350, 8),
    ])
    node._t0 = 10.0
    node._deg_per_count = 0.1
    node._relative_counts_locked = lambda: (12, 22)
    node.pub = _Publisher()
    node.pub_rel = _Publisher()
    node.pub_imu = _Publisher()
    node.pub_transport = _Publisher()
    node.pub_diag = _Publisher()
    node._build_rel_msg = lambda t, pitch, roll, age: SimpleNamespace(
        t=t, pitch=pitch, roll=roll, age=age)
    node._build_imu_msg = lambda *values: SimpleNamespace(values=values)
    times = iter((12.351, 12.356))
    monkeypatch.setattr(encoder_module.time, 'monotonic', lambda: next(times))

    node._publish()
    node._publish()

    assert [message.data[3] for message in node.pub.messages] == [12.0]
    assert [message.data[0] for message in node.pub.messages] == pytest.approx(
        [2.350])
    assert node._dropped_queued_samples == 1
    assert len(node._sample_queue) == 0


def _timestamp_only_node():
    node = object.__new__(EncoderSerialNode)
    node._device_timestamp_active = False
    node._device_prev_sequence = None
    node._device_prev_raw_us = None
    node._device_unwrapped_us = 0
    node._device_anchor_us = 0
    node._device_anchor_mono = 0.0
    node._device_clock_pll_gain = 0.002
    node._device_clock_max_correction_s = 50e-6
    node._device_period_us = float('nan')
    node._device_rate_confirmed = False
    node._device_rate_sent_mono = 0.0
    return node


def test_device_sample_timestamp_removes_usb_arrival_jitter():
    node = _timestamp_only_node()

    mapped = [
        node._map_device_sample_time(10, 1_000_000, 20.000),
        node._map_device_sample_time(11, 1_005_000, 20.013),
        node._map_device_sample_time(12, 1_010_000, 20.014),
    ]

    assert mapped == pytest.approx([20.000, 20.005, 20.010], abs=3e-5)
    assert node._device_timestamp_active


def test_device_sample_timestamp_unwraps_micros_rollover():
    node = _timestamp_only_node()

    first = node._map_device_sample_time(100, 0xFFFFFF00, 30.0)
    second = node._map_device_sample_time(101, 0x00001288, 30.009)

    assert first == pytest.approx(30.0)
    assert second - first == pytest.approx(0.005, abs=1e-5)


def test_relative_velocity_ema_keeps_time_constant_at_higher_rate():
    def step_response(dt, ref_dt):
        # Payload at rest until t = 10 ms, then moving at 1 m/s: the filtered
        # velocity at 100 ms is 1 - (1 - alpha)^9 at 100 Hz.
        node = _velocity_only_node(alpha=0.35)
        node._rel_vel_ref_dt_s = ref_dt
        out = None
        for k in range(int(round(0.1 / dt)) + 1):
            t = k * dt
            out, _ = node._payload_relative_velocity(
                t, (max(0.0, t - 0.01), 0.0, 0.0))
        return out[0]

    at_100 = step_response(0.01, 0.0)
    assert step_response(0.01, 0.01) == pytest.approx(at_100)
    assert at_100 == pytest.approx(1.0 - 0.65 ** 9)
    assert step_response(0.005, 0.01) == pytest.approx(at_100)
    # Without rescaling the 200 Hz filter settles noticeably faster.
    assert step_response(0.005, 0.0) > at_100 + 0.01


class _Serial:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)


class _Logger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


def _rate_node(rate_hz):
    node = _timestamp_only_node()
    node._device_rate_hz = rate_hz
    node._device_rate_cmd = {100.0: b'S', 200.0: b'F'}.get(rate_hz)
    node._ser = _Serial()
    node.get_logger = lambda: _Logger()
    return node


def _feed(node, start_seq, start_us, period_us, start_t, n):
    for i in range(n):
        t = start_t + i * period_us * 1e-6
        node._map_device_sample_time(
            start_seq + i, start_us + i * period_us, t)
        node._service_device_rate(t)
    return start_seq + n, start_us + n * period_us, start_t + n * period_us * 1e-6


def test_device_rate_is_requested_and_confirmed():
    node = _rate_node(200.0)
    seq, us, t = _feed(node, 0, 1_000_000, 10_000, 5.0, 20)
    assert node._ser.writes == [b'F']
    assert not node._device_rate_confirmed
    _feed(node, seq, us, 5_000, t, 400)
    assert node._device_rate_confirmed
    assert node._device_period_us == pytest.approx(5_000, rel=0.01)
    assert node._ser.writes == [b'F']


def test_device_rate_is_resent_when_firmware_ignores_it():
    node = _rate_node(200.0)
    _feed(node, 0, 1_000_000, 10_000, 5.0, 250)
    assert not node._device_rate_confirmed
    assert node._ser.writes == [b'F', b'F', b'F']


def test_device_rate_rerequested_after_mega_restart():
    node = _rate_node(200.0)
    seq, us, t = _feed(node, 0, 1_000_000, 10_000, 5.0, 5)
    seq, us, t = _feed(node, seq, us, 5_000, t, 400)
    assert node._device_rate_confirmed
    # Restart: sequence and micros start over at the boot-default 100 Hz.
    _feed(node, 0, 500_000, 10_000, t + 2.0, 5)
    assert not node._device_rate_confirmed
    assert node._ser.writes == [b'F', b'F']


def test_device_rate_zero_sends_nothing():
    node = _rate_node(0.0)
    _feed(node, 0, 1_000_000, 10_000, 5.0, 300)
    assert node._ser.writes == []
