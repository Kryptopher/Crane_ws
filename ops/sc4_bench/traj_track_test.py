#!/usr/bin/env python3
"""Tracking test: stream a smooth, continuously changing XY trajectory and
measure how closely the cart follows it.

Unlike the input-shaping runs (mostly constant velocity with a few steps),
this reference changes velocity all the time, so the controller rate and the
command-to-motion lag show up directly as position error.

Segments (each starts and ends at rest at the start point):
  xchirp  X sine sweep 0.9 -> 3 Hz
  ychirp  Y sine sweep 0.9 -> 3 Hz
  circle  small XY circles with a varying speed (0.9-1.4 rev/s)
  noise   X and Y band-limited multisine, 0.9-4 Hz, fixed seed
Frequencies stay above 0.9 Hz so the 0.5 Hz pendulum mode is not driven
hard; the payload may still stay on, but securing it is better.

The script streams TrajCmd.STREAM velocities at --pub-rate (default 500 Hz);
the controller applies the newest one each control cycle.  It records the
controller's PLAYBACK messages (cart position each cycle) and reports
position error vs the reference and the best-fit lag.

Preconditions: crane_ws mission planner running, motors homed, cart parked
near the middle of the workspace, nobody else publishing /traj_cmd.

  python3 traj_track_test.py --dry-run            # limits and excursion only
  python3 traj_track_test.py --tag r100_default   # run it (moves the crane)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

DT = 0.001  # reference grid, s
WS_MIN_M, WS_MAX_M = 0.08, 1.07  # stay well inside the 0..1.15 m workspace


# ── reference generation ─────────────────────────────────────────────────────
def taper(n: int, ramp_s: float) -> np.ndarray:
    """Cosine ramp in and out (Tukey window) over ramp_s at each end."""
    w = np.ones(n)
    k = min(int(ramp_s / DT), n // 2)
    r = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
    w[:k] = r
    w[n - k:] = r[::-1]
    return w


def limit(p: np.ndarray, vmax: float, amax: float) -> np.ndarray:
    """Scale a position segment (mm) so |v| <= vmax and |a| <= amax."""
    v = np.gradient(p, DT, axis=0)
    a = np.gradient(v, DT, axis=0)
    s = min(1.0, vmax / np.abs(v).max(), amax / np.abs(a).max())
    return p * s


def seg_chirp(axis: int, T=12.0, f0=0.9, f1=3.0, vmax=200.0, amax=2500.0):
    t = np.arange(0, T, DT)
    f = f0 + (f1 - f0) * t / T
    phi = 2 * np.pi * np.cumsum(f) * DT
    va = np.minimum(vmax, amax / (2 * np.pi * f))
    p1 = va / (2 * np.pi * f) * np.sin(phi) * taper(len(t), 1.0)
    p = np.zeros((len(t), 2))
    p[:, axis] = p1
    return limit(p, vmax, amax)


def seg_circle(T=14.0, R=40.0, vmax=300.0, amax=3000.0):
    t = np.arange(0, T, DT)
    rev_s = 1.15 + 0.25 * np.sin(2 * np.pi * t / 7.0)  # 0.9..1.4 rev/s
    th = 2 * np.pi * np.cumsum(rev_s) * DT
    w = taper(len(t), 1.5)
    p = np.stack([w * R * np.sin(th), w * R * (np.cos(th) - 1.0)], axis=1)
    return limit(p, vmax, amax)


def seg_noise(T=15.0, vmax=250.0, amax=3000.0, seed=7):
    t = np.arange(0, T, DT)
    rng = np.random.default_rng(seed)
    freqs = np.linspace(0.9, 4.0, 9)
    p = np.zeros((len(t), 2))
    for ax in range(2):
        ph = rng.uniform(0, 2 * np.pi, len(freqs))
        for f, q in zip(freqs, ph):
            p[:, ax] += np.sin(2 * np.pi * f * t + q) / f  # ~flat velocity spectrum
    p *= taper(len(t), 1.5)[:, None]
    p -= p[0]  # exactly zero at the start (taper makes the end zero too)
    p *= taper(len(t), 1.5)[:, None]
    return limit(p * 50.0, vmax, amax)


SEGMENTS = {'xchirp': seg_chirp(0), 'ychirp': seg_chirp(1),
            'circle': seg_circle(), 'noise': seg_noise()}


def build_reference(names, gap_s=1.5):
    """Concatenate segments with rest gaps; returns t (s), pos (mm), vel (mm/s)."""
    gap = np.zeros((int(gap_s / DT), 2))
    parts = [gap]
    for n in names:
        parts += [SEGMENTS[n], gap]
    p = np.concatenate(parts)
    v = np.gradient(p, DT, axis=0)
    t = np.arange(len(p)) * DT
    return t, p, v


# ── ROS runner ───────────────────────────────────────────────────────────────
def recorder(conn, stop):
    """Separate process: log the controller's PLAYBACK messages.

    Kept out of the streaming process so receiving /traj_cmd traffic (our own
    500 Hz STREAM echo included) cannot stall the stream."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from gantry_control.msg import TrajCmd

    rclpy.init()
    node = Node('traj_track_recorder')
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE, depth=500)
    rows = []
    PB = TrajCmd.PLAYBACK

    def on_traj(m):
        if m.command == PB:
            rows.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.time_s,
                         m.x, m.y, m.vx_mm_s, m.vy_mm_s,
                         m.motor_a_vel_rad_s, m.motor_b_vel_rad_s))

    node.create_subscription(TrajCmd, '/traj_cmd', on_traj, qos)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    conn.send('ready')
    while not stop.is_set():
        ex.spin_once(timeout_sec=0.05)
        if conn.poll():
            if conn.recv() == 'clear':
                rows.clear()
    conn.send(rows)
    node.destroy_node()
    rclpy.shutdown()


def run(args, t_ref, p_ref, v_ref):
    import multiprocessing as mp
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_srvs.srv import Trigger
    from gantry_control.msg import GantryState, TrajCmd
    from gantry_control.srv import SetMode

    rclpy.init()
    node = Node('traj_track_test')
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE, depth=50)
    pub = node.create_publisher(TrajCmd, '/traj_cmd', qos)
    st = {'state': None}
    ctx = mp.get_context('spawn')
    stop = ctx.Event()
    conn, child = ctx.Pipe()
    rec = ctx.Process(target=recorder, args=(child, stop), daemon=True)
    rec.start()
    if not conn.poll(15.0) or conn.recv() != 'ready':
        raise RuntimeError('recorder process did not start')

    def on_state(m):
        st['state'] = m

    node.create_subscription(GantryState, '/gantry/state', on_state, 10)
    mode_cli = node.create_client(SetMode, '/gantry/set_mode')
    enable_cli = node.create_client(Trigger, '/gantry/enable')
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def stream(vx, vy):
        m = TrajCmd()
        m.header.stamp = node.get_clock().now().to_msg()
        m.command = TrajCmd.STREAM
        m.vx_mm_s, m.vy_mm_s = float(vx), float(vy)
        pub.publish(m)

    def call(cli, req, what):
        if not cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'{what}: service not available')
        fut = cli.call_async(req)
        t_end = time.monotonic() + 5.0
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.01)
        r = fut.result()
        if r is None or not r.success:
            raise RuntimeError(f'{what} failed: {r.message if r else "no response"}')
        return r

    def set_mode(mode):
        req = SetMode.Request()
        req.mode = mode
        return call(mode_cli, req, f'set_mode {mode}')

    exit_code = 0
    try:
        t_end = time.monotonic() + 5.0
        while st['state'] is None and time.monotonic() < t_end:
            time.sleep(0.05)
        s0 = st['state']
        if s0 is None:
            raise RuntimeError('no /gantry/state (is the mission planner running?)')
        if not s0.homed or s0.estop or s0.homing_active:
            raise RuntimeError(f'gantry not ready: homed={s0.homed} estop={s0.estop} '
                               f'homing={s0.homing_active}')
        x0, y0 = s0.x, s0.y
        lo = (x0 + p_ref.min(0)[0] / 1000, y0 + p_ref.min(0)[1] / 1000)
        hi = (x0 + p_ref.max(0)[0] / 1000, y0 + p_ref.max(0)[1] / 1000)
        if min(lo) < WS_MIN_M or max(hi) > WS_MAX_M:
            raise RuntimeError(f'reference leaves the safe box from start ({x0:.3f}, {y0:.3f}) m: '
                               f'x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:.3f}..{hi[1]:.3f}')
        # A just-created node (this one) can show as _NODE_NAME_UNKNOWN_ until
        # discovery settles, so re-check for up to 3 s before refusing.
        t_end = time.monotonic() + 3.0
        while True:
            others = [i.node_name for i in node.get_publishers_info_by_topic('/traj_cmd')
                      if i.node_name not in ('traj_track_test', 'gantry_controller')]
            if not others or time.monotonic() > t_end:
                break
            time.sleep(0.2)
        if others:
            raise RuntimeError(f'other /traj_cmd publishers: {others}')
        print(f'start ({x0*1000:.1f}, {y0*1000:.1f}) mm, controller {s0.loop_rate_hz:.0f} Hz; '
              f'arming TRAJ', flush=True)

        set_mode('TRAJ')
        stream(0, 0)
        if not st['state'].enabled:
            call(enable_cli, Trigger.Request(), 'enable')
        t_hold = time.monotonic() + 1.0
        while time.monotonic() < t_hold:
            stream(0, 0)
            time.sleep(0.01)
        conn.send('clear')

        period = 1.0 / args.pub_rate
        lead = args.lead_ms / 1000.0
        n_ref = len(t_ref)
        t0_ros = now_s()
        t0 = time.monotonic()
        k = 0
        abort = None
        last_pub = time.monotonic()
        max_gap = 0.0
        print(f'streaming {t_ref[-1]:.1f} s at {args.pub_rate:.0f} Hz '
              f'(lead {args.lead_ms:.1f} ms)', flush=True)
        while True:
            el = time.monotonic() - t0
            i = int((el + lead) / DT)
            if el / DT >= n_ref - 1:
                break
            i = min(i, n_ref - 1)
            stream(v_ref[i, 0], v_ref[i, 1])
            tp = time.monotonic()
            gap = tp - last_pub
            last_pub = tp
            max_gap = max(max_gap, gap) if k > 0 else 0.0
            k += 1
            if gap > 0.050 and k > 1:
                abort = f'stream stalled {gap*1000:.0f} ms'
                break
            if k % max(1, int(args.pub_rate / 50)) == 0:
                s = st['state']
                j = min(int(el / DT), n_ref - 1)
                ex_mm = (s.x - x0) * 1000 - p_ref[j, 0]
                ey_mm = (s.y - y0) * 1000 - p_ref[j, 1]
                if s.estop:
                    abort = 'E-stop'
                elif math.hypot(ex_mm, ey_mm) > args.max_err_mm:
                    abort = f'tracking error {math.hypot(ex_mm, ey_mm):.1f} mm'
                elif not (WS_MIN_M <= s.x <= WS_MAX_M and WS_MIN_M <= s.y <= WS_MAX_M):
                    abort = 'left the safe box'
                if abort:
                    break
            nxt = t0 + k * period
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
        t_hold = time.monotonic() + 1.0
        while time.monotonic() < t_hold:
            stream(0, 0)
            time.sleep(0.01)
        set_mode('IDLE')
        print(f'stream: {k} samples, largest publish gap {max_gap*1000:.1f} ms', flush=True)
        if abort:
            print(f'ABORTED: {abort}', flush=True)
            exit_code = 2

        stop.set()
        data = np.array(conn.recv())
        rec.join(5.0)
        out = Path(args.out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        f = out / f'track_{args.tag}.csv'
        with f.open('w', newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['t_s', 'ctrl_time_s', 'x_mm', 'y_mm', 'cmd_vx_mm_s', 'cmd_vy_mm_s',
                        'mot_a_vel_rad_s', 'mot_b_vel_rad_s', 'ref_x_mm', 'ref_y_mm',
                        'ref_vx_mm_s', 'ref_vy_mm_s'])
            for r in data:
                tt = r[0] - t0_ros
                j = int(np.clip(round(tt / DT), 0, n_ref - 1))
                w.writerow([f'{tt:.6f}', f'{r[1]:.6f}', f'{(r[2]-x0)*1000:.4f}',
                            f'{(r[3]-y0)*1000:.4f}', f'{r[4]:.3f}', f'{r[5]:.3f}',
                            f'{r[6]:.5f}', f'{r[7]:.5f}', f'{p_ref[j,0]:.4f}',
                            f'{p_ref[j,1]:.4f}', f'{v_ref[j,0]:.3f}', f'{v_ref[j,1]:.3f}'])
        print(f'wrote {f} ({len(data)} controller cycles)')
        print(score(f))
    except Exception as exc:  # stop streaming; controller holds zero after timeout
        print(f'ERROR: {exc}', file=sys.stderr)
        exit_code = 1
        try:
            for _ in range(30):
                stream(0, 0)
                time.sleep(0.01)
        except Exception:
            pass
    finally:
        stop.set()
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    return exit_code


# ── scoring (also usable offline: --score FILE...) ───────────────────────────
def score(path) -> str:
    import pandas as pd
    d = pd.read_csv(path)
    d = d[(d.t_s > 0.5) & (d.t_s < d.t_s.max() - 0.5)]
    t = d.t_s.to_numpy()
    ex = d.x_mm.to_numpy() - d.ref_x_mm.to_numpy()
    ey = d.y_mm.to_numpy() - d.ref_y_mm.to_numpy()
    e = np.hypot(ex, ey)
    dt = np.diff(t)
    rate = 1.0 / np.median(dt)
    # best-fit lag: shift the reference later by tau, minimise RMS error
    taus = np.arange(-0.020, 0.040, 0.0005)
    rms = []
    for tau in taus:
        x_s = np.interp(t - tau, t, d.ref_x_mm)
        y_s = np.interp(t - tau, t, d.ref_y_mm)
        rms.append(np.sqrt(np.mean((d.x_mm - x_s) ** 2 + (d.y_mm - y_s) ** 2)))
    kbest = int(np.argmin(rms))
    return (f'{Path(path).name}: {rate:.0f} Hz | pos err RMS {np.sqrt(np.mean(e**2)):.2f} mm, '
            f'max {e.max():.2f} mm | best-fit lag {taus[kbest]*1000:.1f} ms '
            f'(RMS after removing lag {rms[kbest]:.2f} mm) | '
            f'cycle dt p99 {np.percentile(dt,99)*1000:.1f} ms, max {dt.max()*1000:.1f} ms')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--segments', default='xchirp,ychirp,circle,noise')
    ap.add_argument('--pub-rate', type=float, default=500.0, help='STREAM publish rate, Hz')
    ap.add_argument('--lead-ms', type=float, default=0.0,
                    help='publish the reference this far ahead (lag compensation test)')
    ap.add_argument('--max-err-mm', type=float, default=25.0, help='abort threshold')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--out-dir', default='~/crane_port/sc4_bench/results/track')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--zero-motion', action='store_true',
                    help='arm TRAJ and stream zeros for the full duration (no motion)')
    ap.add_argument('--score', nargs='*', help='score existing CSVs and exit')
    args = ap.parse_args()

    if args.score:
        for f in args.score:
            print(score(f))
        return 0
    names = [s.strip() for s in args.segments.split(',') if s.strip()]
    bad = [n for n in names if n not in SEGMENTS]
    if bad:
        print(f'unknown segments {bad}; choose from {list(SEGMENTS)}', file=sys.stderr)
        return 1
    t, p, v = build_reference(names)
    a = np.gradient(v, DT, axis=0)
    print(f'reference {t[-1]:.1f} s; excursion x {p[:,0].min():.0f}..{p[:,0].max():.0f} mm, '
          f'y {p[:,1].min():.0f}..{p[:,1].max():.0f} mm; |v| max {np.abs(v).max():.0f} mm/s; '
          f'|a| max {np.abs(a).max():.0f} mm/s^2; end offset ({p[-1,0]:.3f}, {p[-1,1]:.3f}) mm')
    for n in names:
        s = SEGMENTS[n]
        sv = np.gradient(s, DT, axis=0)
        sa = np.gradient(sv, DT, axis=0)
        print(f'  {n:7s} {len(s)*DT:5.1f} s  |p| {np.abs(s).max():5.1f} mm  '
              f'|v| {np.abs(sv).max():5.0f} mm/s  |a| {np.abs(sa).max():5.0f} mm/s^2')
    if args.dry_run:
        return 0
    if args.zero_motion:
        p, v = np.zeros_like(p), np.zeros_like(v)
        print('ZERO MOTION: streaming zeros only (pipeline check)')
    return run(args, t, p, v)


if __name__ == '__main__':
    sys.exit(main())
