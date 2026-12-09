import os

import run_environment as re_env


def _env(**overrides):
    env = {
        'controller': {'running': True, 'all_threads_realtime': True,
                       'threads_by_policy': {'FIFO': 13}},
        'encoder': {'running': True, 'all_threads_realtime': True,
                    'threads_by_policy': {'FIFO': 9}},
        'encoder_rope_length_m': 0.9,
        'encoder_rate_hz': 95.0,
        'start_position_mm': 30.0,
    }
    env.update(overrides)
    return env


WORKSPACE = (5.0, 1145.0, 1100.0)


def test_clean_environment_has_no_problems():
    assert re_env.problems(_env(), expected_rope_length_m=0.9, workspace=WORKSPACE) == []


def test_non_realtime_controller_is_reported():
    env = _env(controller={'running': True, 'all_threads_realtime': False,
                           'threads_by_policy': {'OTHER': 13}})
    issues = re_env.problems(env, expected_rope_length_m=0.9, workspace=WORKSPACE)
    assert len(issues) == 1 and 'gantry_controller' in issues[0]


def test_missing_encoder_node_is_reported():
    issues = re_env.problems(_env(encoder={'running': False}), workspace=WORKSPACE)
    assert any('encoder_serial_node is not running' in i for i in issues)


def test_rope_length_mismatch_is_reported():
    issues = re_env.problems(_env(encoder_rope_length_m=0.9144),
                             expected_rope_length_m=0.9, workspace=WORKSPACE)
    assert len(issues) == 1 and 'rope_length_m' in issues[0]


def test_rope_length_not_checked_without_expectation():
    assert re_env.problems(_env(encoder_rope_length_m=0.9144), workspace=WORKSPACE) == []


def test_low_encoder_rate_is_reported():
    issues = re_env.problems(_env(encoder_rate_hz=60.0), workspace=WORKSPACE)
    assert len(issues) == 1 and 'sample rate' in issues[0]


def test_move_past_workspace_is_reported():
    issues = re_env.problems(_env(start_position_mm=50.0), workspace=WORKSPACE)
    assert len(issues) == 1 and 'ends at 1150.0 mm' in issues[0]


def test_negative_move_inside_workspace_is_ok():
    env = _env(start_position_mm=1120.0)
    assert re_env.problems(env, workspace=(5.0, 1145.0, -1100.0)) == []


def test_own_process_scheduling_is_read():
    counts, _ = re_env.thread_scheduling(os.getpid())
    assert sum(counts.values()) >= 1


def test_collect_has_expected_keys():
    env = re_env.collect()
    for key in ('controller', 'encoder', 'git', 'cpu_governors', 'kernel', 'rtprio_limit'):
        assert key in env
