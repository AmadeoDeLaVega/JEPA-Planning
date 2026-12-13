"""Test the photo intervention without rendering a scene or loading DINO-WM."""

from types import SimpleNamespace

import numpy as np
import torch

from experiments import goal_photo_sensitivity as photo


def test_selection_change_is_distinct_from_success_and_physical_regret():
    endpoints = torch.tensor([[0.], [1.], [2.]])
    errors = np.array([3., 1., 7.])
    metrics = photo.compare_photos(endpoints, endpoints[[0, 2]], errors, [False, True, False])
    assert metrics == {"selection_changed": True, "success_changed": False,
                       "error_change_cm": 4., "regret_cm": 4.}


def test_tied_costs_select_first_candidate_for_both_photos():
    metrics = photo.compare_photos(torch.tensor([[0.], [2.]]), torch.tensor([[1.], [0.]]),
                                   np.array([1., 10.]), [True, False])
    assert not metrics["selection_changed"] and not metrics["success_changed"]
    assert metrics["regret_cm"] == 0


def test_frame_conversion_batches_images_channel_first(monkeypatch):
    monkeypatch.setattr(photo, "BATCH", 2)
    images = np.arange(36, dtype=np.uint8).reshape(3, 2, 2, 3)
    calls = []

    def encode(batch):
        calls.append(tuple(batch.shape))
        return batch

    features = photo.encode_frames(SimpleNamespace(encode=encode), images)
    assert calls == [(2, 1, 3, 2, 2), (1, 1, 3, 2, 2)]
    np.testing.assert_array_equal(features, images.transpose(0, 3, 1, 2))


def test_predict_returns_last_time_step_in_candidate_order(monkeypatch):
    monkeypatch.setattr(photo, "BATCH", 2)
    model = SimpleNamespace(device="cpu", unroll=lambda start, actions: {"visual": actions + start})
    actions = torch.arange(12).view(2, 3, 2)
    torch.testing.assert_close(photo.predict_endpoints(model, 5, actions), actions[-1] + 5)


def test_goal_photos_retry_if_a_hand_is_too_close(monkeypatch):
    positions = iter(np.array([[0., 0., 0.], [0.1, 0., 0.], [-0.07, 0., 0.], [0.07, 0., 0.]]))
    restores, offsets = [], []
    monkeypatch.setattr(photo.mp, "restore", lambda env, snap: restores.append(snap))
    monkeypatch.setattr(photo.mp, "move_hand_keep_puck", lambda env, offset: offsets.append(offset))
    monkeypatch.setattr(photo.mp, "hand_pos", lambda env: next(positions))
    monkeypatch.setattr(photo.mp, "puck_pose", lambda env: np.zeros(7))
    env = SimpleNamespace(render=lambda: len(restores))
    photos, separation = photo.goal_photos(env, "start", np.random.default_rng(0))
    assert photos == [3, 4] and separation == 0.14
    assert restores == ["start"] * 4
    np.testing.assert_allclose(offsets[2], -offsets[3])
