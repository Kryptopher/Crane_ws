"""Helpers for the crane dashboard: generated trajectories, run presets, swing buffer.

Kept free of ROS imports so they can be unit tested on their own.
"""
from __future__ import annotations

import ast
import glob
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Generated trajectories
# ---------------------------------------------------------------------------

# Hard limits for generated trajectories (crane frame, mm). The paper moves use
# up to 375 mm/s; the tracking tests ran 300 mm/s and 3 m/s^2 cleanly.
# Each motor drives one belt at vx+vy or vx-vy (H-frame), so a diagonal move
# needs more belt speed than the cart speed. The motors top out at 2800 RPM =
# 1167 mm/s of belt; keep 10% in hand.
MAX_SPEED_MM_S = 1000.0
MAX_BELT_MM_S = 1050.0
MAX_ACCEL_MM_S2 = 3000.0
MAX_DURATION_S = 300.0
SAMPLE_DT_S = 0.01
WORKSPACE_MARGIN_M = 0.03

SHAPES = {
    'circle': {
        'label': 'Circle',
        'params': {'radius_mm': 80.0},
        'help': 'Starts on the circle; the centre is radius_mm to the -X side.',
    },
    'ellipse': {
        'label': 'Ellipse',
        'params': {'a_mm': 120.0, 'b_mm': 60.0},
        'help': 'Semi-axes a (X) and b (Y); starts on the ellipse.',
    },
    'figure8': {
        'label': 'Figure-8',
        'params': {'a_mm': 120.0, 'b_mm': 60.0},
        'help': 'x = a sin(u), y = b sin(2u) / 2.',
    },
    'lissajous': {
        'label': 'Lissajous',
        'params': {'a_mm': 100.0, 'b_mm': 100.0, 'fx': 3.0, 'fy': 2.0, 'phase_deg': 90.0},
        'help': 'x = a sin(fx u), y = b sin(fy u + phase).',
    },
    'line': {
        'label': 'Back and forth',
        'params': {'length_mm': 200.0, 'angle_deg': 0.0},
        'help': 'Out and back along a line at angle_deg from +X (one cycle = out and back).',
    },
    'spiral': {
        'label': 'Spiral',
        'params': {'radius_mm': 100.0},
        'help': 'Spiral out to radius_mm over the cycles, then back in.',
    },
    'custom': {
        'label': 'Custom function',
        'params': {},
        'help': ('x(u), y(u) in mm, u = phase in radians (0 to 2*pi*cycles). '
                 'Functions: sin cos tan asin acos atan atan2 sqrt exp log abs '
                 'min max sign floor; constants pi e. The path is shifted so it '
                 'starts at the cart.'),
    },
}

_SAFE_FUNCS: Dict[str, Any] = {
    'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
    'asin': math.asin, 'acos': math.acos, 'atan': math.atan, 'atan2': math.atan2,
    'sqrt': math.sqrt, 'exp': math.exp, 'log': math.log, 'abs': abs,
    'min': min, 'max': max, 'floor': math.floor,
    'sign': lambda v: (v > 0) - (v < 0),
}
_SAFE_CONSTS = {'pi': math.pi, 'e': math.e}
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
    ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd, ast.IfExp, ast.Compare, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.FloorDiv,
)


def compile_expression(text: str, variables: Tuple[str, ...] = ('u',)) -> Callable[..., float]:
    """Compile a math expression after checking it only uses safe syntax."""
    text = (text or '').strip()
    if not text:
        raise ValueError('empty expression')
    if len(text) > 300:
        raise ValueError('expression too long (300 characters max)')
    tree = ast.parse(text, mode='eval')
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f'not allowed in expression: {type(node).__name__}')
        if isinstance(node, ast.Name):
            if node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTS \
                    and node.id not in variables:
                raise ValueError(f'unknown name: {node.id}')
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError('only the listed functions can be called')
            if node.keywords:
                raise ValueError('keyword arguments are not allowed')
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError('only numbers are allowed as constants')
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Only a plain number up to 10 as the exponent: rules out 9**9**9.
            right = node.right
            if isinstance(right, ast.UnaryOp) and isinstance(right.operand, ast.Constant):
                right = right.operand
            if not isinstance(right, ast.Constant) or abs(float(right.value)) > 10:
                raise ValueError('exponent must be a number between -10 and 10')
    # Evaluate in floating point so no expression can build huge integers.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = float(node.value)
    code = compile(tree, '<expr>', 'eval')
    env = {'__builtins__': {}, **_SAFE_FUNCS, **_SAFE_CONSTS}

    def fn(**kwargs: float) -> float:
        value = eval(code, env, kwargs)  # noqa: S307 - AST-checked above
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('expression gave a non-finite value')
        return value

    return fn


def _shape_function(shape: str, params: Dict[str, Any]) -> Callable[[float], Tuple[float, float]]:
    """Return p(u) in mm; u is the phase in radians. p(0) need not be 0."""
    def f(name: str, default: float) -> float:
        try:
            return float(params.get(name, default))
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be a number')

    if shape == 'circle':
        r = f('radius_mm', 80.0)
        return lambda u: (r * math.cos(u), r * math.sin(u))
    if shape == 'ellipse':
        a, b = f('a_mm', 120.0), f('b_mm', 60.0)
        return lambda u: (a * math.cos(u), b * math.sin(u))
    if shape == 'figure8':
        a, b = f('a_mm', 120.0), f('b_mm', 60.0)
        return lambda u: (a * math.sin(u), 0.5 * b * math.sin(2.0 * u))
    if shape == 'lissajous':
        a, b = f('a_mm', 100.0), f('b_mm', 100.0)
        fx, fy = f('fx', 3.0), f('fy', 2.0)
        ph = math.radians(f('phase_deg', 90.0))
        return lambda u: (a * math.sin(fx * u), b * math.sin(fy * u + ph))
    if shape == 'line':
        length = f('length_mm', 200.0)
        ang = math.radians(f('angle_deg', 0.0))
        c, s = math.cos(ang), math.sin(ang)

        def line(u: float) -> Tuple[float, float]:
            d = 0.5 * length * (1.0 - math.cos(u))
            return (d * c, d * s)
        return line
    if shape == 'spiral':
        r_max = f('radius_mm', 100.0)
        total = 2.0 * math.pi * max(1.0, f('cycles', 3.0))

        def spiral(u: float) -> Tuple[float, float]:
            frac = min(max(u / total, 0.0), 1.0)
            r = r_max * math.sin(math.pi * frac)  # out, then back in
            return (r * math.cos(u), r * math.sin(u))
        return spiral
    if shape == 'custom':
        fx_expr = compile_expression(str(params.get('x_expr', '')))
        fy_expr = compile_expression(str(params.get('y_expr', '')))
        return lambda u: (fx_expr(u=u), fy_expr(u=u))
    raise ValueError(f'unknown shape: {shape}')


def _phase_profile(total_phase: float, omega: float, ramp_s: float,
                   dt: float) -> List[float]:
    """Phase samples u(t) with a smooth (1 - cos) ramp in and out of omega."""
    ramp_s = max(0.0, ramp_s)
    if omega <= 0.0 or total_phase <= 0.0:
        raise ValueError('period and cycles must be positive')
    # Each ramp covers omega * ramp_s / 2 of phase; shrink the ramps if the
    # path is too short to reach full speed.
    if omega * ramp_s > total_phase:
        ramp_s = total_phase / omega
    hold_s = (total_phase - omega * ramp_s) / omega
    duration = 2.0 * ramp_s + hold_s
    if duration > MAX_DURATION_S:
        raise ValueError(f'trajectory too long ({duration:.0f} s, max {MAX_DURATION_S:.0f} s)')

    def phase_at(t: float) -> float:
        if ramp_s <= 0.0:
            return omega * min(max(t, 0.0), duration)
        if t <= 0.0:
            return 0.0
        if t < ramp_s:  # integral of omega * (1 - cos(pi t / Tr)) / 2
            return 0.5 * omega * (t - ramp_s / math.pi * math.sin(math.pi * t / ramp_s))
        if t < ramp_s + hold_s:
            return 0.5 * omega * ramp_s + omega * (t - ramp_s)
        if t < duration:
            tau = duration - t
            return total_phase - 0.5 * omega * (
                tau - ramp_s / math.pi * math.sin(math.pi * tau / ramp_s))
        return total_phase

    n = int(math.ceil(duration / dt))
    return [phase_at(i * dt) for i in range(n + 1)]


@dataclass
class GeneratedTrajectory:
    times_s: List[float]
    x_m: List[float]           # absolute cart positions (crane frame)
    y_m: List[float]
    vx_mm_s: List[float]       # per-row velocity (row i applies from t_i to t_i+1)
    vy_mm_s: List[float]
    stats: Dict[str, Any]
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def preview(self, max_points: int = 600) -> List[List[float]]:
        step = max(1, len(self.x_m) // max_points)
        pts = [[round(x, 4), round(y, 4)] for x, y in zip(self.x_m[::step], self.y_m[::step])]
        pts.append([round(self.x_m[-1], 4), round(self.y_m[-1], 4)])
        return pts

    def write_csv(self, path: str, header_comment: str = '') -> None:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as fp:
            fp.write('time_s,vx_mm_s,vy_mm_s\n')
            if header_comment:
                for line in header_comment.splitlines():
                    fp.write(f'# {line}\n')
            for t, vx, vy in zip(self.times_s, self.vx_mm_s, self.vy_mm_s):
                fp.write(f'{t:.4f},{vx:.4f},{vy:.4f}\n')


# Input shapers for the generated shapes. Convolving the commanded motion with
# these impulse trains cancels the pendulum's response at its natural
# frequency (ZV), with tolerance to frequency error (ZVD, EI). Times are in
# damped half-periods; the shaped motion lasts that much longer.
SHAPERS = {
    'none': 'No shaping',
    'zv': 'ZV (shortest, sensitive to frequency error)',
    'zvd': 'ZVD (robust, adds one period)',
    'ei': 'EI 5% (most robust, adds one period)',
}
# Measured swing frequency of the 0.9 m rope (L090 system identification,
# ops/nzic_ic_campaign.py OMEGA_NOM); other lengths scale as 1/sqrt(L).
L090_OMEGA_RAD_S = 3.2895


def default_shaper_omega(rope_length_m: float) -> float:
    rope = rope_length_m if rope_length_m and rope_length_m > 0.05 else 0.9
    return L090_OMEGA_RAD_S * math.sqrt(0.9 / rope)


def shaper_impulses(name: str, omega_rad_s: float,
                    zeta: float = 0.0) -> List[Tuple[float, float]]:
    """(time_s, amplitude) pairs; amplitudes sum to 1."""
    if name in ('', 'none', None):
        return [(0.0, 1.0)]
    if not (0.5 <= omega_rad_s <= 30.0):
        raise ValueError('shaper frequency must be 0.5–30 rad/s')
    if not (0.0 <= zeta < 0.5):
        raise ValueError('shaper damping ratio must be 0–0.5')
    wd = omega_rad_s * math.sqrt(1.0 - zeta * zeta)
    half = math.pi / wd
    k = math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta * zeta))
    if name == 'zv':
        amps = [1.0, k]
    elif name == 'zvd':
        amps = [1.0, 2.0 * k, k * k]
    elif name == 'ei':
        v = 0.05   # undamped EI with 5% vibration tolerance
        amps = [(1 + v) / 4, (1 - v) / 2, (1 + v) / 4]
    else:
        raise ValueError(f'unknown shaper {name!r}')
    total = sum(amps)
    return [(i * half, a / total) for i, a in enumerate(amps)]


def apply_shaper(values: List[float], dt: float,
                 impulses: List[Tuple[float, float]]) -> List[float]:
    """Convolve a position sequence with an impulse train (holds the ends)."""
    if len(impulses) == 1:
        return list(values)
    shifts = [(int(round(t / dt)), a) for t, a in impulses]
    n_out = len(values) + shifts[-1][0]
    last = len(values) - 1
    out = []
    for n in range(n_out):
        acc = 0.0
        for k, a in shifts:
            m = n - k
            acc += a * values[0 if m < 0 else (last if m > last else m)]
        out.append(acc)
    return out


def generate_trajectory(spec: Dict[str, Any], start_m: Tuple[float, float],
                        workspace_m: float, dt: float = SAMPLE_DT_S) -> GeneratedTrajectory:
    """Build a velocity profile that traces the shape starting at the cart.

    spec: shape, period_s (one cycle), cycles, ramp_s, rotation_deg, plus the
    shape's parameters (and x_expr / y_expr for 'custom').
    """
    shape = str(spec.get('shape', 'circle'))
    try:
        period = float(spec.get('period_s', 4.0))
        cycles = float(spec.get('cycles', 2.0))
        ramp_s = float(spec.get('ramp_s', 1.0))
        rot = math.radians(float(spec.get('rotation_deg', 0.0)))
        direction = -1.0 if str(spec.get('direction', 'ccw')) == 'cw' else 1.0
    except (TypeError, ValueError):
        raise ValueError('period, cycles, ramp and rotation must be numbers')
    if not (0.2 <= period <= 120.0):
        raise ValueError('period must be 0.2–120 s')
    if not (0.25 <= cycles <= 100.0):
        raise ValueError('cycles must be 0.25–100')
    if not (0.0 <= ramp_s <= 20.0):
        raise ValueError('ramp must be 0–20 s')

    params = dict(spec)
    params.setdefault('cycles', cycles)
    raw_p = _shape_function(shape, params)

    def p(u: float) -> Tuple[float, float]:
        try:
            return raw_p(u)
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise ValueError(f'shape could not be evaluated at u={u:.3f}: {exc}')

    total_phase = 2.0 * math.pi * cycles
    phases = _phase_profile(total_phase, 2.0 * math.pi / period, ramp_s, dt)
    x0, y0 = p(0.0)
    cr, sr = math.cos(rot), math.sin(rot)
    xs: List[float] = []
    ys: List[float] = []
    for u in phases:
        px, py = p(direction * u)
        dx, dy = px - x0, py - y0
        xs.append(start_m[0] + 1e-3 * (cr * dx - sr * dy))
        ys.append(start_m[1] + 1e-3 * (sr * dx + cr * dy))

    shaper = str(spec.get('shaper', 'none') or 'none')
    shaper_omega = None
    added_s = 0.0
    if shaper != 'none':
        try:
            shaper_omega = float(spec.get('shaper_omega_rad_s'))
            zeta = float(spec.get('shaper_zeta', 0.0) or 0.0)
        except (TypeError, ValueError):
            raise ValueError('shaper frequency and damping must be numbers')
        imp = shaper_impulses(shaper, shaper_omega, zeta)
        xs = apply_shaper(xs, dt, imp)
        ys = apply_shaper(ys, dt, imp)
        added_s = imp[-1][0]

    times = [i * dt for i in range(len(xs))]
    vx = [1e3 * (xs[i + 1] - xs[i]) / dt for i in range(len(xs) - 1)] + [0.0]
    vy = [1e3 * (ys[i + 1] - ys[i]) / dt for i in range(len(ys) - 1)] + [0.0]
    speeds = [math.hypot(a, b) for a, b in zip(vx, vy)]
    belts = [max(abs(a + b), abs(a - b)) for a, b in zip(vx, vy)]
    accels = [math.hypot(vx[i + 1] - vx[i], vy[i + 1] - vy[i]) / dt
              for i in range(len(vx) - 2)] or [0.0]
    stats = {
        'shape': shape,
        'duration_s': round(times[-1], 3),
        'rows': len(times),
        'max_speed_mm_s': round(max(speeds), 1),
        'max_belt_mm_s': round(max(belts), 1),
        'shaper': shaper,
        'shaper_omega_rad_s': shaper_omega,
        'shaper_added_s': round(added_s, 3),
        'max_accel_mm_s2': round(max(accels), 0),
        'x_range_m': [round(min(xs), 4), round(max(xs), 4)],
        'y_range_m': [round(min(ys), 4), round(max(ys), 4)],
        'end_offset_mm': round(1e3 * math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]), 1),
    }
    problems: List[str] = []
    if stats['max_speed_mm_s'] > MAX_SPEED_MM_S:
        problems.append(
            f'peak speed {stats["max_speed_mm_s"]:.0f} mm/s > {MAX_SPEED_MM_S:.0f} '
            '(lengthen the period or shrink the shape)')
    if stats['max_belt_mm_s'] > MAX_BELT_MM_S:
        problems.append(
            f'peak motor belt speed {stats["max_belt_mm_s"]:.0f} mm/s > {MAX_BELT_MM_S:.0f} '
            '(diagonal motion loads one motor with |vx|+|vy|; slow down or rotate the shape)')
    if stats['max_accel_mm_s2'] > MAX_ACCEL_MM_S2:
        problems.append(
            f'peak acceleration {stats["max_accel_mm_s2"]:.0f} mm/s² > '
            f'{MAX_ACCEL_MM_S2:.0f} (lengthen the period or the ramp)')
    lo, hi = WORKSPACE_MARGIN_M, workspace_m - WORKSPACE_MARGIN_M
    if min(xs) < lo or max(xs) > hi or min(ys) < lo or max(ys) > hi:
        problems.append(
            f'path leaves the workspace ({lo:.2f}–{hi:.2f} m): '
            f'x {min(xs):.3f}–{max(xs):.3f}, y {min(ys):.3f}–{max(ys):.3f} m')
    return GeneratedTrajectory(times, xs, ys, vx, vy, stats, problems)


# ---------------------------------------------------------------------------
# Experiment run presets
# ---------------------------------------------------------------------------

TAG_RE = re.compile(r'^[A-Za-z0-9_.-]{1,48}$')
SUMMARY_KEYS = (
    ('residual_10s_p2p_deg', 'Residual p2p (10 s)', '°'),
    ('residual_10s_rms_demeaned_deg', 'Residual RMS (10 s)', '°'),
    ('residual_final_5s_p2p_deg', 'Residual p2p (last 5 s)', '°'),
    ('measured_command_start_swing_mm', 'Start swing', 'mm'),
    ('predicted_command_start_swing_mm', 'Target start swing', 'mm'),
    ('measured_command_start_payload_velocity_mm_s', 'Start velocity', 'mm/s'),
    ('predicted_command_start_payload_velocity_mm_s', 'Target start velocity', 'mm/s'),
)


def load_presets(preset_dir: str) -> List[Dict[str, Any]]:
    """Read *.json run presets: {name, script, summary_glob, description, setup}."""
    presets = []
    for path in sorted(glob.glob(os.path.join(preset_dir, '*.json'))):
        try:
            with open(path) as fp:
                data = json.load(fp)
        except (OSError, ValueError):
            continue
        script = os.path.expanduser(str(data.get('script', '')))
        if not script:
            continue
        presets.append({
            'id': os.path.splitext(os.path.basename(path))[0],
            'name': str(data.get('name', os.path.basename(path))),
            'description': str(data.get('description', '')),
            'setup': str(data.get('setup', '')),
            'script': script,
            'available': os.path.isfile(script),
            'summary_glob': os.path.expanduser(str(data.get('summary_glob', ''))),
            'reference': data.get('reference', {}),
        })
    return presets


def read_summary(summary_glob: str, tag: str) -> Optional[Dict[str, Any]]:
    if not summary_glob:
        return None
    matches = sorted(glob.glob(summary_glob.replace('{tag}', tag)), key=os.path.getmtime)
    if not matches:
        return None
    try:
        with open(matches[-1]) as fp:
            data = json.load(fp)
    except (OSError, ValueError):
        return None
    flat: Dict[str, Any] = {}

    def walk(d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v)
            elif k not in flat:
                flat[k] = v
    walk(data)
    metrics = []
    for key, label, unit in SUMMARY_KEYS:
        v = flat.get(key)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            metrics.append({'key': key, 'label': label, 'value': float(v), 'unit': unit})
    return {'path': matches[-1], 'metrics': metrics}


class RunManager:
    """Runs one preset script at a time and keeps its recent output."""

    def __init__(self, preset_dir: str) -> None:
        self.preset_dir = preset_dir
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._lines: deque = deque(maxlen=300)
        self._info: Dict[str, Any] = {'state': 'idle'}

    def presets(self) -> List[Dict[str, Any]]:
        return load_presets(self.preset_dir)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self, preset_id: str, tag: str) -> Tuple[bool, str]:
        if not TAG_RE.match(tag or ''):
            return False, 'Tag must be 1–48 characters: letters, digits, _ . -'
        preset = next((p for p in self.presets() if p['id'] == preset_id), None)
        if preset is None:
            return False, f'Unknown run preset: {preset_id}'
        if not preset['available']:
            return False, f'Script not found: {preset["script"]}'
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, 'A run is already in progress'
            self._lines.clear()
            try:
                self._proc = subprocess.Popen(
                    ['bash', preset['script'], tag],
                    cwd=os.path.dirname(preset['script']),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, text=True, bufsize=1,
                    start_new_session=True)
            except OSError as exc:
                self._proc = None
                return False, f'Could not start run: {exc}'
            self._info = {
                'state': 'running', 'preset': preset_id, 'name': preset['name'],
                'tag': tag, 'started': time.time(), 'summary_glob': preset['summary_glob'],
                'reference': preset.get('reference', {}), 'exit_code': None,
                'summary': None,
            }
            proc = self._proc
        threading.Thread(target=self._pump, args=(proc,), daemon=True).start()
        return True, f'Started {preset["name"]} ({tag})'

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self._lock:
                self._lines.append(line.rstrip('\n')[-400:])
        code = proc.wait()
        with self._lock:
            info = dict(self._info)
        summary = read_summary(info.get('summary_glob', ''), info.get('tag', ''))
        with self._lock:
            if self._proc is proc:
                self._info.update({
                    'state': 'done' if code == 0 else 'failed',
                    'exit_code': code, 'finished': time.time(), 'summary': summary,
                })

    def stop(self) -> Tuple[bool, str]:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return True, 'No run in progress'
        try:
            os.killpg(proc.pid, signal.SIGINT)  # players stop the cart on SIGINT
        except ProcessLookupError:
            return True, 'Run already finished'

        def escalate() -> None:
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        threading.Thread(target=escalate, daemon=True).start()
        with self._lock:
            self._info['state'] = 'stopping'
        return True, 'Stopping run (Ctrl+C sent)'

    def status(self, tail: int = 40) -> Dict[str, Any]:
        with self._lock:
            info = dict(self._info)
            info['output'] = list(self._lines)[-tail:]
        if info.get('started'):
            end = info.get('finished') or time.time()
            info['elapsed_s'] = round(end - info['started'], 1)
        info.pop('summary_glob', None)
        return info


# ---------------------------------------------------------------------------
# Swing buffer
# ---------------------------------------------------------------------------

class SwingBuffer:
    """Recent pitch/roll samples for the live plot and residual statistics."""

    def __init__(self, seconds: float = 60.0, max_rate_hz: float = 250.0) -> None:
        self._lock = threading.Lock()
        self._buf: deque = deque(maxlen=int(seconds * max_rate_hz))

    def add(self, t: float, pitch_deg: float, roll_deg: float) -> None:
        if math.isfinite(pitch_deg) and math.isfinite(roll_deg):
            with self._lock:
                self._buf.append((t, pitch_deg, roll_deg))

    def since(self, t0: float, max_rate_hz: float = 50.0) -> List[List[float]]:
        with self._lock:
            samples = [s for s in self._buf if s[0] > t0]
        out: List[List[float]] = []
        last = -1e9
        min_dt = 1.0 / max_rate_hz
        for t, p, r in samples:
            if t - last >= 0.9 * min_dt:
                out.append([round(t, 4), round(p, 4), round(r, 4)])
                last = t
        return out

    def stats(self, now: float, window_s: float = 10.0) -> Dict[str, Any]:
        with self._lock:
            samples = [s for s in self._buf if now - s[0] <= window_s]
        if len(samples) < 10:
            return {}
        out: Dict[str, Any] = {'window_s': window_s, 'n': len(samples)}
        for idx, name in ((1, 'pitch'), (2, 'roll')):
            vals = [s[idx] for s in samples]
            mean = sum(vals) / len(vals)
            out[f'{name}_p2p_deg'] = max(vals) - min(vals)
            out[f'{name}_rms_deg'] = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        return out


# ---------------------------------------------------------------------------
# Setup classification and alerts
# ---------------------------------------------------------------------------

def classify_setup(ctrl: Dict[str, Any], enc: Dict[str, Any]) -> Dict[str, str]:
    """Name the running setup so paper and fast runs are not mixed by accident."""
    if not ctrl:
        return {'name': 'unknown', 'kind': 'unknown', 'detail': 'controller settings not read yet'}
    rate = float(ctrl.get('control_rate_hz', 0) or 0)
    baud = int(ctrl.get('teknic_baud_rate', 0) or 0)
    par = bool(ctrl.get('parallel_motor_io', False))
    enc_rate = float(enc.get('device_rate_hz', 0) or 0) if enc else 0.0
    detail = (f'{rate:.0f} Hz · {baud} baud · motor I/O {"parallel" if par else "sequential"}'
              f' · encoder {enc_rate:.0f} Hz' if enc_rate else
              f'{rate:.0f} Hz · {baud} baud · motor I/O {"parallel" if par else "sequential"}'
              ' · encoder 100 Hz (default)')
    if abs(rate - 100) < 1 and baud == 230400 and not par and enc_rate in (0.0, 100.0):
        return {'name': 'Paper setup', 'kind': 'paper', 'detail': detail}
    if abs(rate - 200) < 1 and baud == 921600 and par and enc_rate == 200.0:
        return {'name': 'Fast setup', 'kind': 'fast', 'detail': detail}
    return {'name': 'Custom setup', 'kind': 'custom', 'detail': detail}


# ---------------------------------------------------------------------------
# Planned-versus-actual path of a go-to move or a generated shape
# ---------------------------------------------------------------------------

def _point_segment_distance(px: float, py: float, ax: float, ay: float,
                            bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    if den <= 0.0:
        return math.hypot(px - ax, py - ay)
    u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / den))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


def path_deviation_m(planned: List[Tuple[float, float]],
                     actual: List[Tuple[float, float]]) -> List[float]:
    """Distance from each actual point to the planned polyline."""
    if not planned:
        return []
    segs = list(zip(planned[:-1], planned[1:])) or [(planned[0], planned[0])]
    out = []
    for px, py in actual:
        out.append(min(_point_segment_distance(px, py, a[0], a[1], b[0], b[1])
                       for a, b in segs))
    return out


class PathRecorder:
    """Records the cart path during one move and compares it with the plan.

    The dashboard starts it when a go-to or shape begins, feeds it every
    /gantry/state sample, and finishes it when the motion ends. The last
    result (planned and actual points, off-path and final error) stays
    available for the map overlay.
    """

    MAX_SAMPLES = 60000
    MAX_PLOT_POINTS = 600

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._kind = ''
        self._planned: List[Tuple[float, float]] = []
        self._actual: List[Tuple[float, float, float]] = []
        self._t0 = 0.0
        self._result: Optional[Dict[str, Any]] = None
        self._seq = 0

    @property
    def active(self) -> bool:
        return self._active

    def start(self, kind: str, planned: List[Tuple[float, float]], now: float) -> None:
        with self._lock:
            self._active = True
            self._kind = kind
            self._planned = [(float(x), float(y)) for x, y in planned]
            self._actual = []
            self._t0 = now

    def add(self, now: float, x: float, y: float) -> None:
        if not self._active:
            return
        with self._lock:
            if self._active and len(self._actual) < self.MAX_SAMPLES:
                self._actual.append((now - self._t0, float(x), float(y)))

    def finish(self, note: str = '') -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._active:
                return self._result
            self._active = False
            actual = list(self._actual)
            planned = list(self._planned)
            kind = self._kind
        pts = [(x, y) for _, x, y in actual]
        dev = path_deviation_m(planned, pts)
        result: Dict[str, Any] = {
            'kind': kind,
            'note': note,
            'samples': len(actual),
            'duration_s': round(actual[-1][0], 2) if actual else 0.0,
        }
        if dev:
            i_max = max(range(len(dev)), key=dev.__getitem__)
            result['max_offpath_mm'] = round(1e3 * dev[i_max], 2)
            result['max_offpath_at'] = [round(pts[i_max][0], 4), round(pts[i_max][1], 4)]
            result['rms_offpath_mm'] = round(
                1e3 * math.sqrt(sum(d * d for d in dev) / len(dev)), 2)
        if pts and planned:
            end = planned[-1]
            result['final_error_mm'] = round(
                1e3 * math.hypot(pts[-1][0] - end[0], pts[-1][1] - end[1]), 2)
        step = max(1, len(pts) // self.MAX_PLOT_POINTS)
        result['actual'] = [[round(x, 4), round(y, 4)] for x, y in pts[::step]]
        if pts:
            result['actual'].append([round(pts[-1][0], 4), round(pts[-1][1], 4)])
        pstep = max(1, len(planned) // self.MAX_PLOT_POINTS)
        result['planned'] = [[round(x, 4), round(y, 4)] for x, y in planned[::pstep]]
        if planned:
            result['planned'].append([round(planned[-1][0], 4), round(planned[-1][1], 4)])
        with self._lock:
            self._seq += 1
            result['id'] = self._seq
            self._result = result
        return result

    def result(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._result

    def result_id(self) -> int:
        with self._lock:
            return self._seq
