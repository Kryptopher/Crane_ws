#!/usr/bin/env python3
"""Run-environment checks and metadata for hardware experiments.

Collects what a run depends on but the CSV does not record: scheduling class of the
gantry controller and encoder node, CPU governors, the launch command, the code version,
the encoder's rope length, the measured encoder sample rate and the trolley start position.
``problems()`` turns that into a list of human-readable issues; the player refuses to start
on any of them with ``--preflight strict`` and only warns with ``--preflight warn``.

Pure Python except ``probe_ros``, so the checks are unit-testable without ROS or hardware.
"""
from __future__ import annotations

import os
import platform
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CONTROLLER_PATTERN = 'lib/gantry_control/gantry_controller'
ENCODER_PATTERN = 'encoder_serial_node'
LAUNCH_PATTERN = 'ros2 launch'
WORKSPACE = Path.home() / 'crane_ws'

SCHED_NAMES = {0: 'OTHER', 1: 'FIFO', 2: 'RR', 3: 'BATCH', 5: 'IDLE', 6: 'DEADLINE'}
MIN_ENCODER_RATE_HZ = 80.0
ROPE_LENGTH_TOLERANCE_M = 0.005


def find_pids(pattern, proc=Path('/proc')):
    """PIDs whose command line contains ``pattern`` (this process excluded)."""
    pids = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cmdline = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(
                errors='replace')
        except OSError:
            continue
        if pattern in cmdline and 'run_environment' not in cmdline:
            pids.append(int(entry.name))
    return sorted(pids)


def cmdline(pid, proc=Path('/proc')):
    try:
        return (proc / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode(
            errors='replace').strip()
    except OSError:
        return ''


def thread_scheduling(pid, proc=Path('/proc')):
    """{policy name: thread count} and the set of real-time priorities over all threads."""
    counts, priorities = {}, set()
    try:
        tids = [int(t.name) for t in (proc / str(pid) / 'task').iterdir()]
    except OSError:
        return counts, priorities
    for tid in tids:
        try:
            policy = os.sched_getscheduler(tid)
            priority = os.sched_getparam(tid).sched_priority
        except OSError:
            continue
        name = SCHED_NAMES.get(policy, str(policy))
        counts[name] = counts.get(name, 0) + 1
        if priority:
            priorities.add(priority)
    return counts, priorities


def process_summary(pattern):
    pids = find_pids(pattern)
    if not pids:
        return {'running': False}
    pid = pids[0]
    counts, priorities = thread_scheduling(pid)
    return {
        'running': True, 'pid': pid, 'threads_by_policy': counts,
        'rt_priorities': sorted(priorities),
        'all_threads_realtime': bool(counts) and set(counts) <= {'FIFO', 'RR'},
    }


def cpu_governors(sysfs=Path('/sys/devices/system/cpu')):
    out = {}
    for cpu in sorted(sysfs.glob('cpu[0-9]*')):
        try:
            out[cpu.name] = (cpu / 'cpufreq' / 'scaling_governor').read_text().strip()
        except OSError:
            pass
    return out


def git_state(repo=WORKSPACE):
    def run(*cmd):
        try:
            return subprocess.run(['git', '-C', str(repo), *cmd], capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    status = run('status', '--porcelain', '--untracked-files=no')
    return {'commit': run('rev-parse', 'HEAD'), 'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
            'dirty_files': [line[3:] for line in status.splitlines()]}


def collect():
    """Everything that does not need ROS."""
    launches = find_pids(LAUNCH_PATTERN)
    return {
        'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'host': socket.gethostname(),
        'kernel': platform.release(),
        'machine': platform.machine(),
        'rtprio_limit': _rtprio_limit(),
        'controller': process_summary(CONTROLLER_PATTERN),
        'encoder': process_summary(ENCODER_PATTERN),
        'launch_commands': [cmdline(pid) for pid in launches],
        'cpu_governors': cpu_governors(),
        'git': git_state(),
    }


def _rtprio_limit():
    try:
        import resource
        return resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    except (ImportError, AttributeError, OSError):
        return None


def problems(env, expected_rope_length_m=None, workspace=None):
    """Issues that make a run not comparable with the campaign.

    ``env`` is ``collect()`` plus the optional ROS keys ``encoder_rope_length_m``,
    ``encoder_rate_hz`` and ``start_position_mm``. ``workspace`` is
    (low_mm, high_mm, travel_mm) with travel signed in the direction of motion.
    """
    issues = []
    for key, label in (('controller', 'gantry_controller'), ('encoder', 'encoder_serial_node')):
        proc = env.get(key, {})
        if not proc.get('running'):
            issues.append(f'{label} is not running')
        elif not proc.get('all_threads_realtime'):
            issues.append(
                f'{label} is not at real-time priority (threads {proc.get("threads_by_policy")}); '
                'launch with controller_rt:=true encoder_rt:=true')
    rope = env.get('encoder_rope_length_m')
    if expected_rope_length_m is not None:
        if rope is None:
            issues.append('could not read rope_length_m from /encoder_serial_node')
        elif abs(rope - expected_rope_length_m) > ROPE_LENGTH_TOLERANCE_M:
            issues.append(
                f'encoder rope_length_m is {rope:g} m but the run uses '
                f'{expected_rope_length_m:g} m; launch with rope_length_m:={expected_rope_length_m:g}')
    rate = env.get('encoder_rate_hz')
    if rate is None:
        issues.append('no encoder samples received on /payload/pose_e_rel')
    elif rate < MIN_ENCODER_RATE_HZ:
        issues.append(f'encoder sample rate {rate:.0f} Hz is below {MIN_ENCODER_RATE_HZ:.0f} Hz')
    start = env.get('start_position_mm')
    if workspace is not None:
        low, high, travel = workspace
        if start is None:
            issues.append('trolley position unknown (/gantry/state)')
        elif not (low <= start + travel <= high and low <= start <= high):
            issues.append(
                f'move from {start:.1f} mm by {travel:+.0f} mm ends at {start + travel:.1f} mm, '
                f'outside [{low:.0f}, {high:.0f}] mm; jog the trolley first')
    return issues


def probe_ros(node, axis='x', payload_topic='/payload/pose_e_rel', listen_s=1.5, timeout_s=3.0):
    """Encoder rope length, encoder sample rate and trolley position, via a temporary node."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from std_msgs.msg import Float64MultiArray
    from gantry_control.msg import GantryState

    result = {}
    client = node.create_client(GetParameters, '/encoder_serial_node/get_parameters')
    if client.wait_for_service(timeout_sec=timeout_s):
        request = GetParameters.Request(names=['rope_length_m'])
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
        if future.done() and future.result() is not None and future.result().values:
            result['encoder_rope_length_m'] = float(future.result().values[0].double_value)

    stamps, positions = set(), []
    from rclpy.qos import qos_profile_sensor_data
    node.create_subscription(
        Float64MultiArray, payload_topic,
        lambda msg: stamps.add(float(msg.data[0])) if msg.data else None,
        qos_profile_sensor_data)
    node.create_subscription(
        GantryState, '/gantry/state',
        lambda msg: positions.append(1000.0 * (msg.x if axis == 'x' else msg.y)),
        qos_profile_sensor_data)
    end = time.monotonic() + listen_s
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if len(stamps) > 1:
        times = sorted(stamps)
        span = times[-1] - times[0]
        result['encoder_rate_hz'] = (len(times) - 1) / span if span > 0 else None
    if positions:
        result['start_position_mm'] = positions[-1]
    return result
