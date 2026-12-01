#!/usr/bin/env python3
"""Train and evaluate UnifiedGoalHead (PASR-Head & Linear baselines) on PushT or Meta-World.

Supports clean ablations across:
  - Architecture: ``--arch pasr`` (Spatial-Softmax Keypoints + Residual Patch Adapter)
                  vs. ``--arch linear`` (proposal 384 -> 32 linear head)
  - Loss:         ``--loss infonce_vicreg`` (default) | ``infonce`` | ``vicreg``
  - Rollout mix:  ``--pred-rollouts path/to/train.pt`` (aligns head to ViTPredictor latents)
  - Data budget:  ``--budget B --hands K`` (strictly subsampling M = B / K targets)
  - Controls:     ``--shuffle-labels`` (label-permutation sanity control)

Usage:
  .venv/bin/python code/experiments/train_unified_head.py \
      --train-features results/metaworld_goal_groups_v2/train/features.pt \
      --val-features   results/metaworld_goal_groups_v2/val/features.pt \
      --pred-rollouts  results/metaworld_pred_rollouts/train.pt \
      --env metaworld --arch pasr --loss infonce_vicreg \
      --device mps --output results/unified_heads/mw_pasr_pred.pt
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
    compute_patch_variance_prior,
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


def train_head(
    train_data: dict,
    val_data: dict | None,
    *,
    pred_rollouts: dict | None = None,
    env: str = "metaworld",
    arch: str = "pasr",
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
    seed: int = 0,
    device_name: str = "mps",
) -> tuple[UnifiedGoalHead, dict]:
    """Fit UnifiedGoalHead on cached fp16 features (+ optional predictor rollout pairs)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device_name)

    # 1) Select requested calibration budget subset (M targets x K hands).
    all_groups = np.asarray(train_data["group"], dtype=np.int64)
    subset_idx = _select_budget_subset(all_groups, budget, hands, seed)
    feats_cpu = train_data["visual"][subset_idx]  # fp16 [N_sub, 256, 384]
    groups_sub = all_groups[subset_idx].copy()
    if shuffle_labels:
        rng.shuffle(groups_sub)

    # Build fast index lookup: group_id -> list of local feature indices.
    group_to_indices = {}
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
        lambda_kp = 0.0 if arch in ("linear", "residual") else (0.65 if env == "metaworld" else 0.25)

    head = UnifiedGoalHead(
        feature_dim=int(feats_cpu.shape[-1]),
        rank=rank,
        num_keypoints=num_keypoints,
        hidden_dim=hidden_dim,
        lambda_kp=lambda_kp,
        arch=arch,
        spatial_weights=spatial_w,
    ).to(device)

    # Keep fp16 tensors resident on device if they fit comfortably (<= 1.2 GB); speeds MPS 5x.
    feats_dev = feats_cpu.to(device=device, dtype=torch.float16)
    rollout_views_dev = None
    if pred_rollouts is not None:
        rollout_views_dev = pred_rollouts["views"].to(device=device, dtype=torch.float16)  # [N_r, 4, 256, 384]

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    eff_batch = min(batch_size, num_groups)
    t0 = perf_counter()
    last_metrics = {}

    for step in range(1, steps + 1):
        head.train()
        # Sample half static goal-group pairs and (when provided) half predictor-rollout pairs.
        if rollout_views_dev is not None:
            n_static = eff_batch // 2
            n_roll = min(eff_batch - n_static, int(rollout_views_dev.shape[0]))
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
            r_idx = torch.from_numpy(rng.choice(rollout_views_dev.shape[0], size=n_roll, replace=False)).to(device)
            # If shuffle_labels control is active, break rollout pairing too so no real signal leaks.
            t_idx = torch.from_numpy(rng.choice(rollout_views_dev.shape[0], size=n_roll, replace=False)).to(device) if shuffle_labels else r_idx
            # 75% z_pred -> g_clean, 25% z_act -> g_clean so both predicted and real contact states align.
            src_view = torch.where(torch.rand(n_roll, device=device) < 0.75, 0, 1)
            tgt_view = torch.where(torch.rand(n_roll, device=device) < 0.50, 2, 3)
            va_roll = rollout_views_dev[r_idx, src_view].float()
            vb_roll = rollout_views_dev[t_idx, tgt_view].float()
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

        if step in (1, steps // 4, steps // 2, (3 * steps) // 4, steps):
            print(
                f"step {step:4d}/{steps} | loss={last_metrics['loss_total']:.4f} "
                f"nce={last_metrics['loss_nce']:.4f} kp={last_metrics['loss_kp_nce']:.4f} "
                f"inv={last_metrics['loss_inv']:.4f} var={last_metrics['loss_var']:.4f} "
                f"cov={last_metrics['loss_cov']:.4f}"
            )

    train_seconds = perf_counter() - t0
    val_metrics = evaluate_photo_audit(head, val_data, device) if val_data is not None else {}
    metadata = {
        "env": env,
        "arch": arch,
        "loss_type": loss_type,
        "budget": int(len(subset_idx)),
        "num_groups": int(num_groups),
        "used_pred_rollouts": pred_rollouts is not None,
        "shuffle_labels": bool(shuffle_labels),
        "use_spatial_prior": bool(use_spatial_prior),
        "steps": steps,
        "lr": lr,
        "tau": tau,
        "lambda_kp": head.lambda_kp,
        "train_seconds": round(train_seconds, 2),
        "final_train_metrics": last_metrics,
        "val_metrics": val_metrics,
        "num_params": int(sum(p.numel() for p in head.parameters())),
    }
    return head, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--val-features", type=Path)
    parser.add_argument("--pred-rollouts", type=Path)
    parser.add_argument("--env", choices=("metaworld", "pusht"), required=True)
    parser.add_argument("--arch", choices=("residual", "linear", "pasr"), default="residual")
    parser.add_argument("--loss", choices=("infonce_vicreg", "infonce", "vicreg"), default="infonce_vicreg")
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

    train_data = _load_split_features(args.train_features)
    val_data = _load_split_features(args.val_features) if args.val_features else None
    pred_data = torch.load(args.pred_rollouts, map_location="cpu", weights_only=False) if args.pred_rollouts else None

    head, meta = train_head(
        train_data,
        val_data,
        pred_rollouts=pred_data,
        env=args.env,
        arch=args.arch,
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
        seed=args.seed,
        device_name=args.device,
    )
    save_unified_head(args.output, head, meta)
    print(f"Saved {args.output} ({meta['num_params']:,} params, {meta['train_seconds']}s)")
    print("VAL AUDIT:", json.dumps(meta["val_metrics"], indent=2))


if __name__ == "__main__":
    main()
