#!/usr/bin/env python3
"""Train and evaluate UnifiedGoalHead (Stage-1 Residual/Linear/PASR & Stage-2 APRA) on PushT or Meta-World.

Supports clean ablations across:
  - Architecture: ``--arch residual`` | ``linear`` | ``pasr`` | ``apra`` (with ``--base-arch residual|linear``)
  - Stage-1 loss: ``--loss infonce_vicreg`` (default) | ``infonce`` | ``vicreg``
  - Stage-2 APRA: ``--stage2 --init-from stage1.pt --stage2-loss both|mse|xnce``
                  (freezes Stage-1 Phi_goal bit-for-bit and trains ONLY the 14,464-param pred_* bridge)
  - Rollout split:``--pred-rollouts path/to/train.pt --rollout-train-end 307``
                  (trains on views[:end] and audits strictly held-out views[end:])
  - Data budget:  ``--budget B --hands K`` (strictly subsampling M = B / K targets)
  - Controls:     ``--shuffle-labels`` (label-permutation sanity control)

Usage (Stage-2 APRA):
  .venv/bin/python code/experiments/train_unified_head.py \
      --init-from      results/unified_heads/mw_residual.pt \
      --val-features   results/metaworld_goal_groups_v3/val/features.pt \
      --pred-rollouts  results/metaworld_pred_rollouts_v3/train.pt \
      --rollout-train-end 307 --stage2 --stage2-loss both \
      --env metaworld --device mps --output results/unified_heads/mw_apra_both.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_planning.unified_goal_head import (  # noqa: E402
    UnifiedGoalHead,
    apra_stage2_loss,
    compute_patch_variance_prior,
    init_apra_from_stage1,
    load_unified_head,
    save_unified_head,
    unified_goal_loss,
)


def _load_split_features(path: Path) -> dict:
    """Load encoded features.pt in either Meta-World v2 or PushT goal-group layout."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    # PushT layout stores features under 'groups' and labels in sibling images.npz / sensitivity.npz.
    if "visual" not in data and "groups" in data:
        split_dir = path.parent
        images = np.load(split_dir / "images.npz")
        out = {
            "visual": data["groups"],
            "group": torch.from_numpy(np.asarray(images["group"], dtype=np.int64)),
            "object_pose": torch.from_numpy(np.asarray(images["object_pose"], dtype=np.float32)),
        }
        if "sensitivity" in data and (split_dir / "sensitivity.npz").exists():
            sens = np.load(split_dir / "sensitivity.npz")
            out["sensitivity_visual"] = data["sensitivity"]
            out["sensitivity_group"] = torch.from_numpy(np.asarray(sens["group"], dtype=np.int64))
            out["sensitivity_kind"] = [str(k) for k in sens["kind"]]
            out["sensitivity_amount"] = torch.from_numpy(np.asarray(sens["amount"], dtype=np.float32))
        data = out

    vis = data["visual"]
    if vis.ndim == 4:
        vis = vis.reshape(vis.shape[0], -1, vis.shape[-1])
    data["visual"] = vis
    return data


def _select_budget_subset(group_ids: np.ndarray, budget: int | None, hands: int | None, seed: int) -> np.ndarray:
    """Select M = budget // hands targets with K = hands photos each (exact proposal allocation)."""
    unique_groups = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    if budget is None:
        return np.arange(len(group_ids))
    k = int(hands or 4)
    m = max(2, int(budget) // k)
    chosen_groups = rng.choice(unique_groups, size=min(m, len(unique_groups)), replace=False)
    selected = []
    for gid in chosen_groups:
        idxs = np.where(group_ids == gid)[0]
        if len(idxs) >= 2:
            pick = rng.choice(idxs, size=min(k, len(idxs)), replace=False)
            selected.append(pick)
    return np.concatenate(selected)


@torch.inference_mode()
def evaluate_photo_audit(head: UnifiedGoalHead, val_data: dict, device: torch.device) -> dict:
    """Evaluate held-out photo retrieval (top-1, AUROC) and puck/T shift sensitivity ratios."""
    head.eval()
    vis = val_data["visual"].to(device=device, dtype=torch.float32)
    groups = np.asarray(val_data["group"], dtype=np.int64)
    embs = head.embed(vis)  # [N, D_emb]

    # Full pairwise squared distance matrix [N, N].
    sq = embs.square().sum(dim=-1, keepdim=True)
    dists = (sq + sq.transpose(0, 1) - 2.0 * embs.matmul(embs.transpose(0, 1))).clamp_min(0.0).cpu().numpy()
    n = len(groups)
    eye_mask = np.eye(n, dtype=bool)
    same_mask = (groups[:, None] == groups[None, :]) & (~eye_mask)
    diff_mask = groups[:, None] != groups[None, :]

    # Top-1 retrieval: is each photo's nearest neighbor from the same object target?
    nn_dists = dists.copy()
    nn_dists[eye_mask] = np.inf
    nearest = np.argmin(nn_dists, axis=1)
    top1 = float(np.mean(groups[nearest] == groups))

    # AUROC via Mann-Whitney rank probability (exact, no sklearn needed).
    same_vals = dists[same_mask]
    diff_vals = dists[diff_mask]
    # Subsample diff_vals deterministically if very large so evaluation takes <0.1s.
    if len(diff_vals) > 20000:
        step = max(1, len(diff_vals) // 20000)
        diff_vals = diff_vals[::step]
    auroc = float(np.mean(same_vals[:, None] < diff_vals[None, :]) + 0.5 * np.mean(same_vals[:, None] == diff_vals[None, :]))

    # Median within-group hand nuisance spread (baseline denominator for shift sensitivity).
    within_med = float(np.median(same_vals)) if len(same_vals) else 1e-6
    metrics = {
        "top1": round(top1, 4),
        "auroc": round(auroc, 4),
        "within_median_dist": round(within_med, 6),
        "effective_rank": round(head.effective_rank(), 2),
    }

    # Optional shift sensitivity ratios (e.g., 2 cm, 5 cm, 10 cm, 15 cm in Meta-World or 10 px in PushT).
    if "sensitivity_visual" in val_data:
        svis = val_data["sensitivity_visual"]
        if svis.ndim == 4:
            svis = svis.reshape(svis.shape[0], -1, svis.shape[-1])
        s_embs = head.embed(svis.to(device=device, dtype=torch.float32))
        s_groups = np.asarray(val_data["sensitivity_group"], dtype=np.int64)
        s_amounts = np.asarray(val_data["sensitivity_amount"], dtype=np.float32)

        # Reference embedding = slot 0 of each group (same fixed arm pose used during rendering).
        first_idx_by_group = {}
        for idx, g in enumerate(groups):
            if int(g) not in first_idx_by_group:
                first_idx_by_group[int(g)] = idx
        ref_indices = [first_idx_by_group[int(g)] for g in s_groups]
        ref_embs = embs[ref_indices]
        shift_dists = (s_embs - ref_embs).square().sum(dim=-1).cpu().numpy()

        s_kinds = [str(k) for k in val_data.get("sensitivity_kind", ["shift"] * len(s_amounts))]
        # Report each (kind, amount) separately so PushT pixel shifts and angle rotations never mix.
        unique_pairs = sorted(set(zip(s_kinds, [round(float(a), 4) for a in s_amounts])))
        shift_medians = []
        for kind_val, amt in unique_pairs:
            mask = np.array([(k == kind_val) and np.isclose(a, amt) for k, a in zip(s_kinds, s_amounts)])
            med_d = float(np.median(shift_dists[mask]))
            ratio = med_d / max(within_med, 1e-8)
            short_kind = "rot" if "rot" in kind_val.lower() else "shift"
            key = f"sens_{short_kind}_{int(round(amt))}"
            metrics[key] = round(ratio, 3)
            if short_kind == "shift":
                shift_medians.append((amt, med_d))

        if len(shift_medians) >= 2:
            shift_medians.sort()
            metrics["shift_growth_ratio"] = round(shift_medians[-1][1] / max(shift_medians[0][1], 1e-8), 3)

    return metrics


def _pairwise_sq_dists(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Compute exact pairwise squared Euclidean distance matrix ``||a_i - b_j||^2``."""
    a_sq = a.square().sum(dim=-1, keepdim=True)
    b_sq = b.square().sum(dim=-1, keepdim=True).transpose(0, 1)
    return (a_sq + b_sq - 2.0 * a.matmul(b.transpose(0, 1))).clamp_min(0.0).cpu().numpy()


def _mann_whitney_auroc(pos_dists: np.ndarray, neg_dists: np.ndarray) -> float:
    """Exact rank-based AUROC where smaller distance indicates a positive match."""
    pos = np.asarray(pos_dists, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_dists, dtype=np.float64).reshape(-1)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    if len(neg) > 20000:
        step = max(1, len(neg) // 20000)
        neg = neg[::step]
    return float(np.mean(pos[:, None] < neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


@torch.inference_mode()
def evaluate_rollout_audit(
    head: UnifiedGoalHead,
    rollout_views: torch.Tensor | dict,
    device: torch.device,
    puck_xy: torch.Tensor | np.ndarray | None = None,
) -> dict:
    """Evaluate strictly held-out predictor-rollout alignment, OLS slope, and near-miss AUROC.

    Expects ``rollout_views`` of shape ``[M, 4, P, D]`` (or a dict with key ``"views"`` and
    optional ``"puck_xy"`` in metres), where view slots are:
        ``0 = z_pred`` (frozen ViTPredictor rollout),
        ``1 = z_act``  (actual simulator contact endpoint),
        ``2 = g_clean1`` (clean relocated-hand goal photo 1),
        ``3 = g_clean2`` (clean relocated-hand goal photo 2).

    Reports:
      - ``rollout_top1_phi`` / ``rollout_top1_psi``: top-1 retrieval of ``g1`` from ``z_pred``
        under Stage-1 ``Phi_goal`` vs. Stage-2 APRA ``Psi``.
      - ``rollout_mean_dist_phi`` / ``rollout_mean_dist_psi``: mean matched squared distance
        ``||embed(z_pred_i) - Phi(g1_i)||^2`` under ``Phi_goal`` vs. ``Psi``.
      - ``regression_slope_psi`` (and ``regression_slope_phi``): global OLS projection slope
        ``<psi - mu_psi, phi_bar - mu_phi_bar> / ||phi_bar - mu_phi_bar||^2`` diagnosing
        pure-MSE shrinkage toward the mean (< 1.0 contracts the MPC cost basin).
      - When ``puck_xy`` is provided: near-miss AUROC on 2-7 cm distractor pairs for clean
        (``g1 vs g2``), contact (``z_act vs g1``), ``Phi(z_pred) vs g1``, and ``Psi(z_pred) vs g1``.
    """
    head.eval()
    if isinstance(rollout_views, dict):
        if puck_xy is None and "puck_xy" in rollout_views:
            puck_xy = rollout_views["puck_xy"]
        views = rollout_views["views"]
    else:
        views = rollout_views

    views_dev = views.to(device=device, dtype=torch.float32)
    m = int(views_dev.shape[0])
    if m < 2:
        return {}

    z_pred = views_dev[:, 0]
    z_act = views_dev[:, 1]
    g1 = views_dev[:, 2]
    g2 = views_dev[:, 3]

    phi_pred = head.embed(z_pred)
    psi_pred = head.embed_pred(z_pred)
    phi_act = head.embed(z_act)
    phi_g1 = head.embed(g1)
    phi_g2 = head.embed(g2)
    phi_bar = 0.5 * (phi_g1 + phi_g2)

    d_phi = _pairwise_sq_dists(phi_pred, phi_g1)
    d_psi = _pairwise_sq_dists(psi_pred, phi_g1)
    diag_idx = np.arange(m)

    top1_phi = float(np.mean(np.argmin(d_phi, axis=1) == diag_idx))
    top1_psi = float(np.mean(np.argmin(d_psi, axis=1) == diag_idx))
    mean_dist_phi = float(np.mean(np.diag(d_phi)))
    mean_dist_psi = float(np.mean(np.diag(d_psi)))

    # OLS slope of Psi(z_pred) (and Phi(z_pred)) regressed onto the clean prototype phi_bar.
    phi_c = phi_bar - phi_bar.mean(dim=0, keepdim=True)
    psi_c = psi_pred - psi_pred.mean(dim=0, keepdim=True)
    pred_c = phi_pred - phi_pred.mean(dim=0, keepdim=True)
    denom = float(phi_c.square().sum().clamp_min(1e-12).item())
    slope_psi = float((psi_c * phi_c).sum().item() / denom)
    slope_phi = float((pred_c * phi_c).sum().item() / denom)

    audit: dict[str, float | int | None] = {
        "num_eval_rollouts": m,
        "rollout_top1_phi": round(top1_phi, 4),
        "rollout_top1_psi": round(top1_psi, 4),
        "rollout_mean_dist_phi": round(mean_dist_phi, 6),
        "rollout_mean_dist_psi": round(mean_dist_psi, 6),
        "regression_slope_phi": round(slope_phi, 4),
        "regression_slope_psi": round(slope_psi, 4),
    }

    # Optional 2-7 cm near-miss AUROC when ground-truth puck_xy (metres) is stored with rollouts.
    if puck_xy is not None:
        xy = np.asarray(puck_xy.detach().cpu() if isinstance(puck_xy, torch.Tensor) else puck_xy, dtype=np.float64)
        if xy.shape[0] == m and xy.shape[-1] >= 2:
            xy2 = xy[:, :2]
            pair_cm = 100.0 * np.linalg.norm(xy2[:, None, :] - xy2[None, :, :], axis=-1)
            near_mask = (~np.eye(m, dtype=bool)) & (pair_cm >= 2.0) & (pair_cm <= 7.0)
            audit["near_miss_num_pairs"] = int(near_mask.sum())
            if near_mask.any():
                d_clean = _pairwise_sq_dists(phi_g1, phi_g2)
                d_act = _pairwise_sq_dists(phi_act, phi_g1)
                audit["near_miss_auroc_clean"] = round(_mann_whitney_auroc(np.diag(d_clean), d_clean[near_mask]), 4)
                audit["near_miss_auroc_act"] = round(_mann_whitney_auroc(np.diag(d_act), d_act[near_mask]), 4)
                audit["near_miss_auroc_pred_phi"] = round(_mann_whitney_auroc(np.diag(d_phi), d_phi[near_mask]), 4)
                audit["near_miss_auroc_pred_psi"] = round(_mann_whitney_auroc(np.diag(d_psi), d_psi[near_mask]), 4)
            else:
                audit["near_miss_auroc_clean"] = None
                audit["near_miss_auroc_act"] = None
                audit["near_miss_auroc_pred_phi"] = None
                audit["near_miss_auroc_pred_psi"] = None

    return audit


def train_head(
    train_data: dict | None,
    val_data: dict | None,
    *,
    pred_rollouts: dict | None = None,
    env: str = "metaworld",
    arch: str = "pasr",
    base_arch: str = "residual",
    loss_type: str = "infonce_vicreg",
    rank: int = 32,
    num_keypoints: int = 16,
    hidden_dim: int = 96,
    lambda_kp: float | None = None,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    tau: float = 0.08,
    mu_inv: float = 1.0,
    mu_var: float = 0.25,
    mu_cov: float = 0.25,
    budget: int | None = None,
    hands: int | None = None,
    shuffle_labels: bool = False,
    use_spatial_prior: bool = True,
    init_from: str | Path | None = None,
    stage2: bool = False,
    stage2_loss: str = "both",
    rollout_train_end: int | None = None,
    seed: int = 0,
    device_name: str = "mps",
) -> tuple[UnifiedGoalHead, dict]:
    """Fit UnifiedGoalHead (Stage-1 static/joint OR Stage-2 frozen-backbone APRA)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device_name)

    # Prepare honest train/eval split for predictor rollouts whenever pred_rollouts is provided.
    rollout_train_dev = None
    rollout_eval_views = None
    rollout_eval_puck_xy = None
    split_end: int | None = None
    if pred_rollouts is not None:
        all_rollout_views = pred_rollouts["views"]  # [N_r, 4, P, D]
        all_puck_xy = pred_rollouts.get("puck_xy")
        n_roll_total = int(all_rollout_views.shape[0])
        if rollout_train_end is not None:
            split_end = int(rollout_train_end)
            if not 1 <= split_end <= n_roll_total:
                raise ValueError(f"rollout_train_end ({split_end}) must lie in [1, {n_roll_total}]")
        elif stage2:
            # Default honest 80/20 split in Stage-2 (exact 307 / 77 on Meta-World's 384-rollout bank).
            split_end = max(1, int(0.8 * n_roll_total)) if n_roll_total >= 5 else n_roll_total
        else:
            split_end = n_roll_total

        rollout_train_dev = all_rollout_views[:split_end].to(device=device, dtype=torch.float16)
        if split_end < n_roll_total:
            rollout_eval_views = all_rollout_views[split_end:]
            if all_puck_xy is not None:
                rollout_eval_puck_xy = all_puck_xy[split_end:]

    # --- Build or load UnifiedGoalHead ---
    subset_len = 0
    num_groups = 0
    feats_dev = None
    valid_groups: list[np.ndarray] = []

    if init_from is not None:
        # Load Stage-1 checkpoint weights + spatial_weights + base_arch into zero-init arch='apra'.
        stage1_head, _ = load_unified_head(init_from, device="cpu")
        head = init_apra_from_stage1(stage1_head).to(device)
        arch = head.arch
        base_arch = head.base_arch
    else:
        if train_data is None:
            raise ValueError("train_data is required unless init_from is provided for Stage-2 training")
        # 1) Select requested calibration budget subset (M targets x K hands).
        all_groups = np.asarray(train_data["group"], dtype=np.int64)
        subset_idx = _select_budget_subset(all_groups, budget, hands, seed)
        subset_len = int(len(subset_idx))
        feats_cpu = train_data["visual"][subset_idx]  # fp16 [N_sub, P, D]
        groups_sub = all_groups[subset_idx].copy()
        if shuffle_labels:
            rng.shuffle(groups_sub)

        # Build fast index lookup: group_id -> list of local feature indices.
        group_to_indices: dict[int, list[int]] = {}
        for local_i, gid in enumerate(groups_sub):
            group_to_indices.setdefault(int(gid), []).append(local_i)
        valid_groups = [np.array(idxs, dtype=np.int64) for idxs in group_to_indices.values() if len(idxs) >= 2]
        num_groups = len(valid_groups)

        # 2) Compute closed-form variance spatial prior from training groups only (zero test leakage).
        if use_spatial_prior:
            gamma = 1.5 if env == "metaworld" else 1.0
            floor = 0.10 if env == "metaworld" else 0.25
            spatial_w = compute_patch_variance_prior(feats_cpu, groups_sub, gamma=gamma, uniform_floor=floor)
        else:
            spatial_w = None

        if lambda_kp is None:
            lambda_kp = 0.0 if arch in ("linear", "residual", "apra") else (0.65 if env == "metaworld" else 0.25)

        grid_size = int(round(int(feats_cpu.shape[1]) ** 0.5))
        head = UnifiedGoalHead(
            feature_dim=int(feats_cpu.shape[-1]),
            rank=rank,
            num_keypoints=num_keypoints,
            hidden_dim=hidden_dim,
            lambda_kp=lambda_kp,
            grid_size=grid_size,
            arch=arch,
            base_arch=base_arch,
            spatial_weights=spatial_w,
        ).to(device)
        feats_dev = feats_cpu.to(device=device, dtype=torch.float16)

    t0 = perf_counter()
    last_metrics: dict[str, float] = {}

    if stage2:
        if rollout_train_dev is None:
            raise ValueError("--stage2 requires pred_rollouts to train the APRA predictor bridge")
        if head.arch != "apra":
            raise ValueError(f"--stage2 requires arch='apra' (or --init-from), got arch='{head.arch}'")

        # Strictly freeze every Stage-1 Phi_goal parameter and pass ONLY pred_* params to AdamW
        # so zero gradient updates and zero decoupled weight decay ever touch Phi_goal.
        head.freeze_goal_backbone_()
        trainable_params = head.pred_parameters()
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr * 0.05)

        n_roll_avail = int(rollout_train_dev.shape[0])
        n_roll = min(batch_size, n_roll_avail)

        for step in range(1, steps + 1):
            head.train()
            r_idx = torch.from_numpy(rng.choice(n_roll_avail, size=n_roll, replace=False)).to(device)
            t_idx = (
                torch.from_numpy(rng.choice(n_roll_avail, size=n_roll, replace=False)).to(device)
                if shuffle_labels
                else r_idx
            )
            # 75% z_pred (view 0) + 25% z_act (view 1) keeps dense horizon h in [0, 6] anchored at contact.
            src_view = torch.where(torch.rand(n_roll, device=device) < 0.75, 0, 1)
            z_src = rollout_train_dev[r_idx, src_view].float()
            g1 = rollout_train_dev[t_idx, 2].float()
            g2 = rollout_train_dev[t_idx, 3].float()

            loss, last_metrics = apra_stage2_loss(
                head,
                z_src,
                g1,
                g2,
                stage2_loss=stage2_loss,
                tau=tau,
                mu_inv=mu_inv,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()
            scheduler.step()

            if step in (1, max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps):
                print(
                    f"stage2 step {step:4d}/{steps} | loss={last_metrics['loss_total']:.4f} "
                    f"xnce={last_metrics['loss_xnce']:.4f} inv={last_metrics['loss_inv']:.4f}"
                )
    else:
        if feats_dev is None or num_groups == 0:
            raise ValueError("Stage-1 training requires train_data with at least one multi-view group")
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr * 0.05)

        eff_batch = min(batch_size, num_groups)
        for step in range(1, steps + 1):
            head.train()
            # Sample half static goal-group pairs and (when provided) half predictor-rollout pairs.
            if rollout_train_dev is not None:
                n_static = eff_batch // 2
                n_roll = min(eff_batch - n_static, int(rollout_train_dev.shape[0]))
            else:
                n_static = eff_batch
                n_roll = 0

            # Static equivalence pairs: two distinct hand views of each sampled object target.
            chosen_g = rng.choice(num_groups, size=n_static, replace=False)
            idx_a = np.empty(n_static, dtype=np.int64)
            idx_b = np.empty(n_static, dtype=np.int64)
            for i, gi in enumerate(chosen_g):
                pair = rng.choice(valid_groups[gi], size=2, replace=False)
                idx_a[i], idx_b[i] = pair[0], pair[1]

            va = feats_dev[torch.from_numpy(idx_a).to(device)].float()
            vb = feats_dev[torch.from_numpy(idx_b).to(device)].float()

            # Predictor-aligned pairs: pull ViTPredictor rollout z_pred (view 0) or z_act (view 1)
            # directly to a clean relocated-hand photo g_clean1/g_clean2 (views 2 or 3).
            if n_roll > 0:
                r_idx = torch.from_numpy(rng.choice(rollout_train_dev.shape[0], size=n_roll, replace=False)).to(device)
                # If shuffle_labels control is active, break rollout pairing too so no real signal leaks.
                t_idx = (
                    torch.from_numpy(rng.choice(rollout_train_dev.shape[0], size=n_roll, replace=False)).to(device)
                    if shuffle_labels
                    else r_idx
                )
                # 75% z_pred -> g_clean, 25% z_act -> g_clean so both predicted and real contact states align.
                src_view = torch.where(torch.rand(n_roll, device=device) < 0.75, 0, 1)
                tgt_view = torch.where(torch.rand(n_roll, device=device) < 0.50, 2, 3)
                va_roll = rollout_train_dev[r_idx, src_view].float()
                vb_roll = rollout_train_dev[t_idx, tgt_view].float()
                va = torch.cat([va, va_roll], dim=0)
                vb = torch.cat([vb, vb_roll], dim=0)

            loss, last_metrics = unified_goal_loss(
                head,
                va,
                vb,
                loss_type=loss_type,
                tau=tau,
                mu_inv=mu_inv,
                mu_var=mu_var,
                mu_cov=mu_cov,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            if step in (1, max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps):
                print(
                    f"step {step:4d}/{steps} | loss={last_metrics['loss_total']:.4f} "
                    f"nce={last_metrics['loss_nce']:.4f} kp={last_metrics['loss_kp_nce']:.4f} "
                    f"inv={last_metrics['loss_inv']:.4f} var={last_metrics['loss_var']:.4f} "
                    f"cov={last_metrics['loss_cov']:.4f}"
                )

    train_seconds = perf_counter() - t0
    val_metrics = evaluate_photo_audit(head, val_data, device) if val_data is not None else {}
    rollout_audit = (
        evaluate_rollout_audit(head, rollout_eval_views, device, puck_xy=rollout_eval_puck_xy)
        if rollout_eval_views is not None and int(rollout_eval_views.shape[0]) >= 2
        else {}
    )
    metadata = {
        "env": env,
        "arch": head.arch,
        "base_arch": head.base_arch,
        "loss_type": stage2_loss if stage2 else loss_type,
        "stage2": bool(stage2),
        "stage2_loss": stage2_loss if stage2 else None,
        "init_from": str(init_from) if init_from is not None else None,
        "budget": subset_len,
        "num_groups": int(num_groups),
        "used_pred_rollouts": pred_rollouts is not None,
        "rollout_train_end": split_end,
        "shuffle_labels": bool(shuffle_labels),
        "use_spatial_prior": bool(use_spatial_prior),
        "steps": steps,
        "lr": lr,
        "tau": tau,
        "mu_inv": mu_inv,
        "lambda_kp": head.lambda_kp,
        "train_seconds": round(train_seconds, 2),
        "final_train_metrics": last_metrics,
        "val_metrics": val_metrics,
        "rollout_audit": rollout_audit,
        "num_params": int(sum(p.numel() for p in head.parameters())),
        "num_trainable_params": int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
    }
    return head, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-features", type=Path, default=None)
    parser.add_argument("--val-features", type=Path)
    parser.add_argument("--pred-rollouts", type=Path)
    parser.add_argument("--env", choices=("metaworld", "pusht"), required=True)
    parser.add_argument("--arch", choices=("residual", "linear", "pasr", "apra"), default="residual")
    parser.add_argument("--base-arch", choices=("residual", "linear"), default="residual")
    parser.add_argument("--loss", choices=("infonce_vicreg", "infonce", "vicreg"), default="infonce_vicreg")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--stage2", action="store_true")
    parser.add_argument("--stage2-loss", choices=("both", "mse", "xnce"), default="both")
    parser.add_argument("--rollout-train-end", type=int, default=None)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--num-keypoints", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lambda-kp", type=float, default=None)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--tau", type=float, default=0.08)
    parser.add_argument("--mu-inv", type=float, default=1.0)
    parser.add_argument("--mu-var", type=float, default=0.25)
    parser.add_argument("--mu-cov", type=float, default=0.25)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--hands", type=int, default=None)
    parser.add_argument("--shuffle-labels", action="store_true")
    parser.add_argument("--no-spatial-prior", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.train_features is None and not (args.stage2 and args.init_from is not None):
        parser.error("--train-features is required unless running --stage2 with --init-from")

    train_data = _load_split_features(args.train_features) if args.train_features else None
    val_data = _load_split_features(args.val_features) if args.val_features else None
    pred_data = torch.load(args.pred_rollouts, map_location="cpu", weights_only=False) if args.pred_rollouts else None

    head, meta = train_head(
        train_data,
        val_data,
        pred_rollouts=pred_data,
        env=args.env,
        arch=args.arch,
        base_arch=args.base_arch,
        loss_type=args.loss,
        rank=args.rank,
        num_keypoints=args.num_keypoints,
        hidden_dim=args.hidden_dim,
        lambda_kp=args.lambda_kp,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        tau=args.tau,
        mu_inv=args.mu_inv,
        mu_var=args.mu_var,
        mu_cov=args.mu_cov,
        budget=args.budget,
        hands=args.hands,
        shuffle_labels=args.shuffle_labels,
        use_spatial_prior=not args.no_spatial_prior,
        init_from=args.init_from,
        stage2=args.stage2,
        stage2_loss=args.stage2_loss,
        rollout_train_end=args.rollout_train_end,
        seed=args.seed,
        device_name=args.device,
    )
    save_unified_head(args.output, head, meta)
    print(
        f"Saved {args.output} ({meta['num_params']:,} total / "
        f"{meta['num_trainable_params']:,} trainable params, {meta['train_seconds']}s)"
    )
    if meta["val_metrics"]:
        print("VAL AUDIT:", json.dumps(meta["val_metrics"], indent=2))
    if meta["rollout_audit"]:
        print("ROLLOUT AUDIT:", json.dumps(meta["rollout_audit"], indent=2))


if __name__ == "__main__":
    main()
