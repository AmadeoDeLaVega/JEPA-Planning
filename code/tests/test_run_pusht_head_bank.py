"""Test task reconstruction, independent rollouts and prediction batching."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from experiments import run_pusht_head_bank as bank


def test_load_tasks_filters_partial_groups_and_orders_photos_by_slot(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"config": {"seed": 27}}))
    targets = np.arange(9).reshape(3, 3)
    groups = [2, 1, 0, 0, 2, 0]
    np.savez(tmp_path / "images.npz", group=groups, slot=[1, 0, 1, 0, 0, 2],
             target_poses=targets, object_pose=targets[groups])
    tasks = bank.load_tasks(tmp_path, "test", photos=2)
    np.testing.assert_array_equal(tasks["group"], [0, 2])
    np.testing.assert_array_equal(tasks["photo_index"], [[3, 2], [4, 0]])
    np.testing.assert_array_equal(tasks["photo_object_pose"][:, 1], targets[[0, 2]])
    # Dropping group 1 must not change the random stream for group 2.
    full = bank.load_tasks(tmp_path, "test", photos=1)
    np.testing.assert_array_equal(tasks["initial"], full["initial"][[0, 2]])


def test_verify_targets_reports_largest_absolute_coordinate_difference(monkeypatch):
    poses = iter([np.array([0., 1., 0.]), np.array([0., -4., 2.])])
    monkeypatch.setattr(bank.pg, "sample_target", lambda *args: next(poses))
    tasks = {"group_cfg": {"seed": 2}, "group": [0, 1], "target": np.zeros((2, 3))}
    assert bank.verify_targets(None, tasks, "val", None, None) == 4.


def test_bank_restores_start_for_each_candidate_and_denormalizes_once(monkeypatch):
    class Env:
        def reset(self):
            self.state = self.reset_to_state.copy()
            return {"visual": 0, "proprio": 0}, {}

        def step(self, action):
            self.state += action
            return {"visual": 1, "proprio": 1}, 0, False, {"state": self.state}

    chunks = np.array([[[[1., 2.]]], [[[-1., 0.]]]])
    monkeypatch.setattr(bank, "sample_action_chunks", lambda *args: chunks)
    tasks = {"initial": np.array([[10., 20.]]), "group": [3]}
    cfg = dict(seed=1, candidates_per_task=2, horizon=1, controls_per_chunk=1, action_clip=2)
    out = bank.run_bank(Env(), tasks, cfg, "val", np.array([1., 2.]), np.array([3., 4.]))
    np.testing.assert_array_equal(out["end_state"], [[14, 30], [8, 22]])
    np.testing.assert_array_equal(out["actions"][0], chunks.reshape(2, 1, 2))


def test_predict_flattens_tasks_then_candidates_and_keeps_final_step():
    calls = []

    def unroll(start, batch):
        calls.append(tuple(batch.shape))
        return {"visual": start + batch[:, :, None, :]}

    model = SimpleNamespace(device="cpu", encode=lambda obs: obs["proprio"].item(), unroll=unroll)
    inputs = {"initial_visual": np.zeros((2, 1, 1, 3), np.uint8),
              "initial_proprio": np.array([[0], [10]]),
              "actions": np.arange(12, dtype=np.float32).reshape(2, 3, 2, 1)}
    result = bank.predict(model, inputs, batch_size=2)
    assert calls == [(2, 2, 1), (2, 1, 1)] * 2
    torch.testing.assert_close(result, torch.tensor([1, 3, 5, 17, 19, 21], dtype=torch.float16).view(6, 1, 1))
