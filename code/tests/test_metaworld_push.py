"""Isolate state and observation semantics from MuJoCo's native simulator."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from jepa_planning import metaworld_push as mp


def test_reset_seeds_before_resetting_and_returns_only_observation():
    robot = SimpleNamespace()
    robot.seed = lambda seed: setattr(robot, "task", (robot.seeded_rand_vec, seed))
    env = SimpleNamespace(unwrapped=robot, reset=lambda: (robot.task, {}))
    assert mp.reset_task(env, 123) == (True, 123)


def test_expert_clips_and_converts_controls_before_stepping(monkeypatch):
    policy = SimpleNamespace(get_action=lambda obs: np.array([obs, -3, 3, 0.5]))
    monkeypatch.setitem(sys.modules, "metaworld.policies", SimpleNamespace(SawyerPushV3Policy=lambda: policy))
    env = SimpleNamespace(step=lambda action: (action[0] + 1, 0, False, False, {}))
    final, actions = mp.run_expert(env, 0, 2)
    assert final == 2 and all(action.dtype == np.float32 for action in actions)
    np.testing.assert_array_equal(actions, [[0, -1, 1, .5], [1, -1, 1, .5]])


def test_snapshot_and_restore_copy_history_and_restore_step_count(monkeypatch):
    # Emulate the MuJoCo API's in-place reads and writes with a two-value state.
    sim = SimpleNamespace(mjtState=SimpleNamespace(mjSTATE_INTEGRATION=9),
                          mj_stateSize=lambda model, state: 2,
                          mj_getState=lambda model, data, dst, state: np.copyto(dst, data),
                          mj_setState=lambda model, data, src, state: np.copyto(data, src),
                          mj_forward=Mock())
    monkeypatch.setitem(sys.modules, "mujoco", sim)
    robot = SimpleNamespace(model=1, data=np.array([2., 3.]), _prev_obs=np.array([4]), curr_path_length=5)
    env = SimpleNamespace(unwrapped=robot)
    saved = mp.snapshot(env)
    robot.data[:] = 0
    robot._prev_obs[:] = 0
    robot.curr_path_length = 10
    mp.restore(env, saved)
    np.testing.assert_array_equal(robot.data, [2., 3.])
    assert robot.curr_path_length == 5 and robot._prev_obs.item() == 4
    robot._prev_obs[:] = 7
    assert saved["prev_obs"].item() == 4
    sim.mj_forward.assert_called_once_with(robot.model, robot.data)


def test_hand_motion_restores_pose_and_zeroes_only_puck_velocity():
    data = SimpleNamespace(qpos=np.arange(16.), qvel=np.ones(15), mocap_pos=np.zeros((1, 3)),
                           mocap_quat=np.zeros((1, 4)))
    robot = SimpleNamespace(data=data, frame_skip=5, set_state=Mock(),
                            do_simulation=lambda *args: data.qpos.fill(-1))
    mp.move_hand_keep_puck(SimpleNamespace(unwrapped=robot), np.array([1., 2., 3.]), steps=1)
    pos, vel = robot.set_state.call_args.args
    np.testing.assert_array_equal(pos[9:], np.arange(9., 16.))
    np.testing.assert_array_equal(pos[:9], -1)
    np.testing.assert_array_equal(vel[:9], 1)
    np.testing.assert_array_equal(vel[9:], 0)
    np.testing.assert_array_equal(data.mocap_pos, [[1., 2., 3.]])


def test_observe_reorders_rgb_and_copies_reusable_render_buffer():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    robot = SimpleNamespace(_get_curr_obs_combined_no_goal=lambda: np.arange(7))
    obs = mp.observe(SimpleNamespace(render=lambda: pixels, unwrapped=robot))
    pixels[:] = 0
    assert obs["visual"].shape == (1, 1, 3, 2, 2)
    torch.testing.assert_close(obs["visual"][0, 0, :, 1, 0], torch.tensor([6, 7, 8], dtype=torch.uint8))
    torch.testing.assert_close(obs["proprio"], torch.tensor([[[0., 1., 2., 3.]]]))
