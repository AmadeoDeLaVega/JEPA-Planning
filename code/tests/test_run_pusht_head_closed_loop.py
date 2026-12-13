"""Exercise CEM updates and episode bookkeeping with deterministic toy dynamics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import run_pusht_head_closed_loop as loop


@pytest.mark.parametrize("batch_size", [1, 3, 4])
def test_cem_clips_samples_and_returns_first_chunk_of_elite_mean(batch_size):
    # The endpoint equals the last action. The two closest endpoints have
    # first actions [2, 1] (after clipping) and [0, 1].
    model = SimpleNamespace(device="cpu", encode=lambda obs: None,
                            unroll=lambda start, actions: {"visual": actions[:, :, None, :]})
    obs = {"visual": np.zeros((2, 2, 3), np.uint8), "proprio": [0, 0]}
    draws = np.array([[[[-2, -2], [2, 0]], [[7, 1], [2, 0]], [[0, 1], [1, 0]], [[1, 1], [-2, 0]]]])
    cfg = dict(controls_per_chunk=1, cem_horizon=2, cem_iterations=1, cem_elites=2,
               action_clip=2., batch_size=batch_size)
    action, cost = loop.cem_plan(model, obs, torch.tensor([[2., 0.]]), torch.eye(2), draws, cfg)
    np.testing.assert_array_equal(action, [1., 1.])
    assert cost == 0


def test_replans_share_noise_between_photos_and_count_initial_success(monkeypatch):
    noise, executed = [], []

    def plan(model, obs, goal, head, normals, cfg):
        noise.append(normals)
        return np.array([1., -1.]), 0.

    def step(action):
        executed.append(action)
        return {}, 0, False, {"state": np.array([0., 0., 100., 0., 0.])}

    monkeypatch.setattr(loop, "cem_plan", plan)
    env = SimpleNamespace(reset=lambda: ({}, {}), step=step)
    pre = SimpleNamespace(action_mean=torch.tensor([1., 2.]), action_std=torch.tensor([2., 3.]))
    model = SimpleNamespace(device="cpu", action_dim=2, preprocessor=pre)
    tasks = {"target": np.zeros((1, 3)), "initial": np.zeros((1, 5)), "group": [11]}
    cfg = dict(seed=7, replans=2, goal_photos=2, controls_per_chunk=1,
               cem_iterations=2, cem_samples=4, cem_horizon=1)
    rows = loop.run_head(env, model, torch.eye(2), tasks, torch.zeros(1, 2, 1, 2), cfg)
    assert [r["photo"] for r in rows] == [0, 1]
    assert all(r["ever_pose_success"] == 1 and r["final_pose_success"] == 0 for r in rows)
    assert all(r["best_combined_error"] == 0 and r["final_position_error"] == 100 for r in rows)
    np.testing.assert_array_equal(executed, [[3., -1.]] * 4)
    np.testing.assert_array_equal(noise[:2], noise[2:])
    assert not np.array_equal(noise[0], noise[1])
