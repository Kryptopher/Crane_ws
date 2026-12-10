import json
import math
import os
import time

import pytest

import dashboard_tools as dt


def _integrate(traj):
    x, y = traj.x_m[0], traj.y_m[0]
    for i in range(len(traj.times_s) - 1):
        step = traj.times_s[i + 1] - traj.times_s[i]
        x += 1e-3 * traj.vx_mm_s[i] * step
        y += 1e-3 * traj.vy_mm_s[i] * step
    return x, y


@pytest.mark.parametrize('shape', ['circle', 'ellipse', 'figure8', 'lissajous', 'line', 'spiral'])
def test_shapes_start_at_cart_and_close(shape):
    spec = {'shape': shape, 'period_s': 6.0, 'cycles': 2, 'ramp_s': 1.0}
    traj = dt.generate_trajectory(spec, (0.5, 0.5), workspace_m=1.1)
    assert traj.x_m[0] == pytest.approx(0.5) and traj.y_m[0] == pytest.approx(0.5)
    # Whole cycles of a closed shape end where they started.
    if shape != 'lissajous':
        assert traj.stats['end_offset_mm'] < 0.5
    # Integrating the row velocities reproduces the planned end point.
    ex, ey = _integrate(traj)
    assert ex == pytest.approx(traj.x_m[-1], abs=1e-6)
    assert ey == pytest.approx(traj.y_m[-1], abs=1e-6)
    assert traj.vx_mm_s[0] == pytest.approx(0.0, abs=2.0)
    assert traj.vx_mm_s[-1] == 0.0 and traj.vy_mm_s[-1] == 0.0


def test_circle_radius_and_speed():
    spec = {'shape': 'circle', 'radius_mm': 80, 'period_s': 4.0, 'cycles': 3, 'ramp_s': 1.0}
    traj = dt.generate_trajectory(spec, (0.5, 0.5), workspace_m=1.1)
    cx, cy = 0.5 - 0.080, 0.5
    radii = [math.hypot(x - cx, y - cy) for x, y in zip(traj.x_m, traj.y_m)]
    assert max(radii) == pytest.approx(0.080, abs=1e-6)
    assert min(radii) == pytest.approx(0.080, abs=1e-6)
    assert traj.stats['max_speed_mm_s'] == pytest.approx(2 * math.pi * 80 / 4.0, rel=0.01)
    # Ramp 1 s, hold, ramp: duration = cycles * period + ramp.
    assert traj.stats['duration_s'] == pytest.approx(3 * 4.0 + 1.0, abs=0.02)
    assert traj.ok


def test_limits_are_reported():
    fast = dt.generate_trajectory(
        {'shape': 'circle', 'radius_mm': 200, 'period_s': 1.0, 'cycles': 1},
        (0.5, 0.5), workspace_m=1.1)
    assert not fast.ok
    assert any('speed' in p for p in fast.problems)
    edge = dt.generate_trajectory(
        {'shape': 'circle', 'radius_mm': 100, 'period_s': 8.0, 'cycles': 1},
        (0.05, 0.5), workspace_m=1.1)
    assert any('workspace' in p for p in edge.problems)


def test_custom_expression_and_safety():
    traj = dt.generate_trajectory(
        {'shape': 'custom', 'x_expr': '100*sin(u)', 'y_expr': '50*(1-cos(2*u))',
         'period_s': 6, 'cycles': 1, 'ramp_s': 1},
        (0.5, 0.5), workspace_m=1.1)
    assert traj.ok
    assert traj.stats['x_range_m'] == pytest.approx([0.4, 0.6], abs=1e-3)
    for bad in ('__import__("os")', 'open("x")', '().__class__', 'u if 1 else "a"',
                'sin(u, key=1)', '9**9**9', 'lambda: 1'):
        with pytest.raises((ValueError, SyntaxError)):
            dt.compile_expression(bad)
    with pytest.raises(ValueError):
        dt.generate_trajectory({'shape': 'custom', 'x_expr': 'q*2', 'y_expr': '0'},
                               (0.5, 0.5), workspace_m=1.1)


def test_csv_round_trip(tmp_path):
    traj = dt.generate_trajectory({'shape': 'figure8', 'period_s': 5, 'cycles': 1},
                                  (0.5, 0.5), workspace_m=1.1)
    path = tmp_path / 'gen.csv'
    traj.write_csv(str(path), 'figure8 test')
    lines = path.read_text().splitlines()
    assert lines[0] == 'time_s,vx_mm_s,vy_mm_s'
    assert lines[1].startswith('#')
    rows = [line.split(',') for line in lines if not line.startswith(('#', 'time'))]
    assert len(rows) == traj.stats['rows']
    assert float(rows[-1][1]) == 0.0 and float(rows[-1][2]) == 0.0


def test_swing_buffer_stats():
    buf = dt.SwingBuffer(seconds=30)
    for i in range(2000):
        t = i * 0.005
        buf.add(t, 2.0 * math.sin(2 * math.pi * 0.5 * t), 0.0)
    st = buf.stats(now=10.0, window_s=4.0)
    assert st['pitch_p2p_deg'] == pytest.approx(4.0, abs=0.01)
    assert st['pitch_rms_deg'] == pytest.approx(2.0 / math.sqrt(2), abs=0.01)
    pts = buf.since(9.0, max_rate_hz=50)
    assert 45 <= len(pts) <= 51


def test_run_manager_runs_preset_and_reads_summary(tmp_path):
    script = tmp_path / 'run.sh'
    out = tmp_path / 'runs'
    out.mkdir()
    script.write_text(
        '#!/bin/bash\necho "running $1"\n'
        f'echo \'{{"residual_10s_p2p_deg": 0.25}}\' > {out}/x_$1_summary.json\n')
    preset_dir = tmp_path / 'presets'
    preset_dir.mkdir()
    (preset_dir / 'demo.json').write_text(json.dumps({
        'name': 'Demo', 'script': str(script),
        'summary_glob': str(out / 'x_{tag}_summary.json')}))
    rm = dt.RunManager(str(preset_dir))
    assert rm.presets()[0]['available']
    ok, msg = rm.start('demo', 'bad tag!')
    assert not ok
    ok, msg = rm.start('demo', 'rep01')
    assert ok, msg
    deadline = time.time() + 10
    while rm.status()['state'] == 'running' and time.time() < deadline:
        time.sleep(0.05)
    st = rm.status()
    assert st['state'] == 'done'
    assert 'running rep01' in st['output']
    assert st['summary']['metrics'][0]['value'] == pytest.approx(0.25)


def test_classify_setup():
    paper = dt.classify_setup(
        {'control_rate_hz': 100.0, 'teknic_baud_rate': 230400, 'parallel_motor_io': False},
        {'device_rate_hz': 0.0})
    assert paper['kind'] == 'paper'
    fast = dt.classify_setup(
        {'control_rate_hz': 200.0, 'teknic_baud_rate': 921600, 'parallel_motor_io': True},
        {'device_rate_hz': 200.0})
    assert fast['kind'] == 'fast'
    assert dt.classify_setup({}, {})['kind'] == 'unknown'


def test_belt_speed_limit_depends_on_direction():
    # Same cart speed (~850 mm/s peak): along X each belt runs at cart speed,
    # on the diagonal one belt needs |vx|+|vy| = sqrt(2) times that.
    spec = {'shape': 'line', 'length_mm': 400.0, 'period_s': 1.5, 'cycles': 1,
            'ramp_s': 0.5}
    along_x = dt.generate_trajectory(dict(spec, angle_deg=0.0), (0.55, 0.55),
                                     workspace_m=1.1)
    diagonal = dt.generate_trajectory(dict(spec, angle_deg=45.0), (0.55, 0.55),
                                      workspace_m=1.1)
    assert along_x.stats['max_speed_mm_s'] > 400.0
    assert not any('belt' in p for p in along_x.problems)
    assert any('belt' in p for p in diagonal.problems)


def _residual_amplitude(impulses, omega):
    # Undamped pendulum response to the impulse train: |sum A e^{i w t}|.
    re = sum(a * math.cos(omega * t) for t, a in impulses)
    im = sum(a * math.sin(omega * t) for t, a in impulses)
    return math.hypot(re, im)


@pytest.mark.parametrize('name', ['zv', 'zvd', 'ei'])
def test_shapers_cancel_the_design_frequency(name):
    w = dt.default_shaper_omega(0.9)
    imp = dt.shaper_impulses(name, w)
    assert abs(sum(a for _, a in imp) - 1.0) < 1e-12
    limit = 0.06 if name == 'ei' else 1e-9
    assert _residual_amplitude(imp, w) <= limit
    # ZVD and EI tolerate a 10% frequency error far better than ZV.
    if name != 'zv':
        assert _residual_amplitude(imp, 1.1 * w) < 0.5 * _residual_amplitude(
            dt.shaper_impulses('zv', w), 1.1 * w)


def test_shaped_shape_keeps_its_end_and_takes_longer():
    spec = {'shape': 'circle', 'radius_mm': 80, 'period_s': 6, 'cycles': 1, 'ramp_s': 1.0}
    plain = dt.generate_trajectory(spec, (0.5, 0.5), workspace_m=1.1)
    shaped = dt.generate_trajectory(
        dict(spec, shaper='zvd', shaper_omega_rad_s=dt.default_shaper_omega(0.9)),
        (0.5, 0.5), workspace_m=1.1)
    assert shaped.ok
    added = shaped.stats['shaper_added_s']
    assert abs(added - 2 * math.pi / dt.default_shaper_omega(0.9)) < 0.02
    assert abs(shaped.stats['duration_s'] - plain.stats['duration_s'] - added) < 0.02
    assert abs(shaped.x_m[-1] - plain.x_m[-1]) < 1e-9
    assert abs(shaped.y_m[-1] - plain.y_m[-1]) < 1e-9


def test_path_recorder_measures_dogleg():
    rec = dt.PathRecorder()
    rec.start('goto', [(0.0, 0.0), (0.4, 0.2)], now=0.0)
    # Dog-leg: X first, then Y (what unequal motor finishes produce).
    for i in range(41):
        rec.add(i * 0.05, 0.01 * i, 0.0)
    for i in range(1, 21):
        rec.add(2.0 + i * 0.05, 0.4, 0.01 * i)
    r = rec.finish()
    assert not rec.active
    # Farthest point from the straight line is the corner (0.4, 0).
    expect = 0.4 * 0.2 / math.hypot(0.4, 0.2)
    assert abs(r['max_offpath_mm'] - 1e3 * expect) < 0.5
    assert r['final_error_mm'] < 1e-6
    straight = dt.PathRecorder()
    straight.start('goto', [(0.0, 0.0), (0.4, 0.2)], now=0.0)
    for i in range(41):
        straight.add(i * 0.05, 0.01 * i, 0.005 * i)
    assert straight.finish()['max_offpath_mm'] < 1e-6
