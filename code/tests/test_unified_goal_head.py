"""Lean sanity checks for UnifiedGoalHead (Stage-1 Residual/Linear/PASR, Stage-2 APRA & K-bank MPC)."""

from pathlib import Path
import numpy as np
import pytest
import torch

from experiments.train_unified_head import (
    evaluate_photo_audit,
    evaluate_rollout_audit,
    train_head,
)
from jepa_planning import trust_mpc as tm
from jepa_planning.unified_goal_head import (
    UnifiedGoalHead,
    UnifiedHeadConfig,
    compute_patch_variance_prior,
    init_apra_from_stage1,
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


@pytest.mark.parametrize("base_arch", ["residual", "linear"])
def test_apra_zero_init_parity_param_count_and_checkpoint(tmp_path: Path, base_arch: str):
    """Fable Assert #4: zero-init APRA matches Stage-1 rollout_costs to 1e-6 for residual & linear."""
    torch.manual_seed(11)
    # Verify exact 14,464-parameter APRA bridge budget at D=384, r=32.
    cfg_full = UnifiedHeadConfig(arch="apra", base_arch=base_arch, lambda_kp=0.0)
    full_apra = UnifiedGoalHead(**cfg_full.to_dict())
    assert sum(p.numel() for p in full_apra.pred_parameters()) == 14_464

    # Build a small Stage-1 head (with non-zero residual weights if base_arch=='residual').
    spatial_w = torch.linspace(1.0, 2.0, 16)
    base_head = UnifiedGoalHead(
        feature_dim=24,
        rank=8,
        hidden_dim=16,
        grid_size=4,
        arch=base_arch,
        lambda_kp=0.0,
        spatial_weights=spatial_w,
    )
    if base_arch == "residual":
        with torch.no_grad():
            base_head.res_fc2.weight.normal_(0.0, 0.2)
            base_head.res_dwconv.weight.normal_(0.0, 0.2)

    apra_head = init_apra_from_stage1(base_head)
    assert apra_head.arch == "apra" and apra_head.base_arch == base_arch

    cand = torch.randn(5, 16, 24)
    rollout = torch.randn(3, 5, 16, 24)
    goal_multi = torch.randn(2, 16, 24)
    weights = [0.2, 0.3, 0.5]

    # Step-0 zero-init guarantees embed_pred(x) == embed(x) bit-for-bit and rollout_costs within 1e-6.
    assert torch.equal(apra_head.embed(cand), base_head.embed(cand))
    assert torch.equal(apra_head.embed_pred(cand), apra_head.embed(cand))
    assert torch.allclose(
        apra_head.rollout_costs(cand, goal_multi),
        base_head.rollout_costs(cand, goal_multi),
        atol=1e-6,
    )
    assert torch.allclose(
        apra_head.rollout_costs(rollout, goal_multi, step_weights=weights),
        base_head.rollout_costs(rollout, goal_multi, step_weights=weights),
        atol=1e-6,
    )

    # Checkpoint round-trip preserves arch, base_arch, and both Phi_goal & Psi outputs.
    ckpt = tmp_path / f"apra_{base_arch}.pt"
    save_unified_head(ckpt, apra_head, {"kind_test": base_arch})
    reloaded, _ = load_unified_head(ckpt)
    assert reloaded.arch == "apra" and reloaded.base_arch == base_arch
    assert torch.allclose(apra_head.rollout_costs(rollout, goal_multi, weights), reloaded.rollout_costs(rollout, goal_multi, weights), atol=1e-6)

    # Backwards-compatible reload of a legacy Stage-1 checkpoint lacking 'base_arch' in config.
    legacy_ckpt = tmp_path / f"legacy_{base_arch}.pt"
    save_unified_head(legacy_ckpt, base_head)
    payload = torch.load(legacy_ckpt, map_location="cpu", weights_only=False)
    payload["config"].pop("base_arch", None)
    torch.save(payload, legacy_ckpt)
    legacy_reloaded, _ = load_unified_head(legacy_ckpt)
    assert legacy_reloaded.arch == base_arch
    assert torch.allclose(legacy_reloaded.embed(cand), base_head.embed(cand), atol=1e-6)


@pytest.mark.parametrize("stage2_loss", ["both", "mse", "xnce"])
def test_stage2_apra_preserves_stage1_bit_for_bit(tmp_path: Path, stage2_loss: str):
    """Fable Asserts #1, #2, #3: Stage-2 freezes Phi_goal bit-for-bit while updating pred_*."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    # Synthetic Stage-1 residual head saved to disk.
    stage1 = UnifiedGoalHead(feature_dim=24, rank=8, hidden_dim=16, grid_size=4, arch="residual", lambda_kp=0.0)
    with torch.no_grad():
        stage1.res_fc2.weight.normal_(0.0, 0.15)
        stage1.res_dwconv.weight.normal_(0.0, 0.15)
    stage1_ckpt = tmp_path / "stage1.pt"
    save_unified_head(stage1_ckpt, stage1)

    # Synthetic held-out val photo-audit data and predictor rollout bank (20 rollouts -> 14 train / 6 eval).
    val_groups = np.repeat(np.arange(6), 3)
    val_vis = torch.randn(18, 16, 24)
    val_data = {"visual": val_vis, "group": torch.from_numpy(val_groups)}

    # Construct rollouts with structured signal + blur offset so pred_* gets meaningful gradients.
    n_roll = 20
    base_obj = torch.randn(n_roll, 16, 24)
    z_pred = base_obj * 0.7 + 0.3 * torch.randn(n_roll, 16, 24)
    z_act = base_obj + 0.15 * torch.randn(n_roll, 16, 24)
    g1 = base_obj + 0.1 * torch.randn(n_roll, 16, 24)
    g2 = base_obj + 0.1 * torch.randn(n_roll, 16, 24)
    # Place puck_xy on a 2D grid spaced by ~3 cm so near-miss 2-7 cm pairs exist.
    puck_xy = torch.tensor(rng.uniform(-0.05, 0.05, size=(n_roll, 2)), dtype=torch.float32)
    pred_rollouts = {"views": torch.stack([z_pred, z_act, g1, g2], dim=1), "puck_xy": puck_xy}

    device = torch.device("cpu")
    before_stage1_params = {
        k: v.detach().clone() for k, v in stage1.named_parameters()
    }
    before_photo_audit = evaluate_photo_audit(stage1, val_data, device)
    act_cand = z_act[:5]
    goal_bank = torch.stack([g1[0], g2[0]], dim=0)
    before_act_dist = stage1.distance(act_cand, goal_bank).detach().clone()

    trained_apra, meta = train_head(
        train_data=None,
        val_data=val_data,
        pred_rollouts=pred_rollouts,
        env="metaworld",
        init_from=stage1_ckpt,
        stage2=True,
        stage2_loss=stage2_loss,
        rollout_train_end=14,
        steps=12,
        batch_size=8,
        lr=3e-3,
        seed=3,
        device_name="cpu",
    )

    # Assert #1: EVERY Stage-1 Phi_goal parameter is bit-for-bit identical; pred_* params DID update.
    for name, param in trained_apra.named_parameters():
        if name.startswith("pred_"):
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False
            assert torch.equal(param.detach(), before_stage1_params[name]), f"Stage-1 param {name} mutated!"
    assert float(trained_apra.pred_up.weight.abs().max()) > 0.0, "pred_up weights failed to update in Stage-2!"

    # Assert #2: Static photo audit is bit-for-bit identical before and after Stage-2 training.
    after_photo_audit = evaluate_photo_audit(trained_apra, val_data, device)
    assert after_photo_audit == before_photo_audit
    assert meta["val_metrics"] == before_photo_audit

    # Assert #3: ACT under Phi_goal (default distance()) is bit-for-bit identical; Psi differs on rollout_costs.
    after_act_dist = trained_apra.distance(act_cand, goal_bank).detach()
    assert torch.equal(after_act_dist, before_act_dist)
    assert not torch.equal(
        trained_apra.distance(act_cand, goal_bank, use_pred_bridge=True).detach(),
        after_act_dist,
    )

    # Honest held-out rollout audit populates all required keys on views[14:].
    audit = meta["rollout_audit"]
    assert audit["num_eval_rollouts"] == 6
    for key in (
        "rollout_top1_phi",
        "rollout_top1_psi",
        "rollout_mean_dist_phi",
        "rollout_mean_dist_psi",
        "regression_slope_psi",
        "near_miss_auroc_clean",
        "near_miss_auroc_act",
        "near_miss_auroc_pred_phi",
        "near_miss_auroc_pred_psi",
    ):
        assert key in audit
    # Direct helper check matches saved metadata.
    assert evaluate_rollout_audit(trained_apra, pred_rollouts["views"][14:], device, puck_xy=puck_xy[14:]) == audit


def test_trust_mpc_nonlinear_goal_bank_averages_in_phi_space():
    """Verify trust_mpc_plan with K=2 averages in Phi-space (NOT raw feature space) for UnifiedGoalHead."""

    class _ActionPatchModel:
        """Simple model emitting each action vector into the 2x2 visual feature grid."""

        def __init__(self) -> None:
            self.device = torch.device("cpu")

        def encode(self, obs: dict) -> torch.Tensor:
            return torch.zeros(1, 1, 4, 8)

        def unroll(self, encoded_state: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
            horizon, batch_size, act_dim = actions.shape
            padded = torch.zeros(horizon + 1, batch_size, 1, 2, 2, 8)
            patch_vec = actions[-1].unsqueeze(1).repeat(1, 4, 1)
            padded[-1, :, 0, :, :, :act_dim] = patch_vec.reshape(batch_size, 2, 2, act_dim)
            return {"visual": padded}

    torch.manual_seed(42)
    head = UnifiedGoalHead(
        feature_dim=8,
        rank=4,
        hidden_dim=12,
        grid_size=2,
        arch="residual",
        lambda_kp=0.0,
        mlp_scale=1.5,
        conv_scale=0.5,
    )
    # Give residual layers strong non-zero weights so Phi(0.5*(g0+g1)) != 0.5*(Phi(g0)+Phi(g1)).
    with torch.no_grad():
        head.res_fc1.weight.normal_(0.0, 1.0)
        head.res_fc2.weight.normal_(0.0, 1.0)
        head.res_dwconv.weight.normal_(0.0, 0.5)
    head.eval()

    goal_bank = torch.randn(2, 4, 8)
    hold_chunk = np.array([0.2, -0.3, 0.1, 0.4], dtype=np.float32)
    normals = np.random.default_rng(0).standard_normal((2, 8, 2, 4)).astype(np.float32)
    obs = {"visual": np.zeros((16, 16, 3), dtype=np.uint8), "proprio": np.zeros(4, dtype=np.float32)}

    # Construct the exact visual tensor produced by the hold trajectory.
    hold_vis = torch.zeros(1, 4, 8)
    hold_vis[0, :, :4] = torch.from_numpy(hold_chunk)

    expected_phi_avg_cost = float(head.rollout_costs(hold_vis, goal_bank)[0])
    wrong_raw_avg_cost = float(head.rollout_costs(hold_vis, goal_bank.mean(dim=0))[0])
    assert abs(expected_phi_avg_cost - wrong_raw_avg_cost) > 1e-3, "Test setup must be genuinely nonlinear!"

    _, _, diag = tm.trust_mpc_plan(
        _ActionPatchModel(),
        obs,
        goal_bank,
        head,
        normals,
        hold_chunk,
        num_elites=4,
        stay_margin=0.0,
    )
    assert diag["hold_cost"] == pytest.approx(expected_phi_avg_cost, rel=1e-5, abs=1e-6)
    assert abs(diag["hold_cost"] - wrong_raw_avg_cost) > 1e-3
