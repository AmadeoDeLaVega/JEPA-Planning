"""Lean sanity checks for UnifiedGoalHead (PASR-Head & linear baseline)."""

from pathlib import Path
import numpy as np
import torch

from jepa_planning.unified_goal_head import (
    UnifiedGoalHead,
    compute_patch_variance_prior,
    load_unified_head,
    save_unified_head,
    unified_goal_loss,
)


def test_patch_variance_prior_highlights_object_patches():
    rng = torch.Generator().manual_seed(0)
    # 8 groups x 4 views = 32 samples, 16 patches, 8 dims.
    group_ids = np.repeat(np.arange(8), 4)
    feats = torch.zeros(32, 16, 8)
    # Patches 0..3 move across groups (object signal); patches 4..7 vary within groups (hand noise).
    for g in range(8):
        feats[g * 4 : (g + 1) * 4, :4, :] = torch.randn(1, 4, 8, generator=rng) * 3.0
        feats[g * 4 : (g + 1) * 4, 4:8, :] = torch.randn(4, 4, 8, generator=rng) * 3.0
    w = compute_patch_variance_prior(feats, group_ids, gamma=1.5, uniform_floor=0.10)
    assert w.shape == (16,)
    assert abs(float(w.sum()) - 1.0) < 1e-5
    assert float(w[:4].mean()) > 3.0 * float(w[4:8].mean())


def test_pasr_head_forward_distance_keypoints_and_checkpoint(tmp_path: Path):
    torch.manual_seed(0)
    head = UnifiedGoalHead(feature_dim=32, rank=8, num_keypoints=4, hidden_dim=16, grid_size=4, arch="pasr")
    cand = torch.randn(6, 16, 32)
    goal_single = torch.randn(16, 32)
    goal_multi = torch.randn(3, 16, 32)

    d_single = head.distance(cand, goal_single)
    d_multi = head.distance(cand, goal_multi)
    assert d_single.shape == (6,) and d_multi.shape == (6,)
    assert float(head.distance(goal_single.unsqueeze(0), goal_single)) < 1e-6

    # Dense-horizon rollout scoring.
    rollout = torch.randn(3, 6, 16, 32)
    d_dense = head.rollout_costs(rollout, goal_multi, step_weights=[0.2, 0.3, 0.5])
    assert d_dense.shape == (6,)

    # Keypoint extraction returns grid coordinates inside [-1, 1]^2.
    kp_xy, attn = head.extract_keypoints(cand)
    assert kp_xy.shape == (6, 4, 2) and attn.shape == (6, 4, 4, 4)
    assert float(kp_xy.abs().max()) <= 1.0 + 1e-5

    # Loss backward pass produces finite gradients for all parameters.
    loss, stats = unified_goal_loss(head, torch.randn(8, 16, 32), torch.randn(8, 16, 32))
    loss.backward()
    assert np.isfinite(stats["loss_total"])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    # Save and reload matches predictions identically.
    ckpt = tmp_path / "pasr.pt"
    save_unified_head(ckpt, head, {"tag": "smoke"})
    reloaded, meta = load_unified_head(ckpt)
    assert meta["tag"] == "smoke"
    assert torch.allclose(head.embed(cand), reloaded.embed(cand), atol=1e-6)
