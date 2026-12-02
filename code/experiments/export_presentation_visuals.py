#!/usr/bin/env python3
"""Export real-data 3D & interactive visualization assets for the presentation deck.

Default mode runs 100% on CPU (zero MuJoCo / MPS usage) and exports three compact,
self-contained JSON files into ``results/presentation_assets/``:
  1. ``patch_explorer_v3.json`` — 16x16 DINOv2 spatial variance anatomy, spatial prior
     ``w_p``, real 224x224 PNG frames (same-puck moved-arm & different-puck similar-arm),
     and exact 16x16 per-patch squared-error maps for Plain MSE vs. Learned Head.
  2. ``cost_surfaces.json`` — 3D Meta-World v3 near-miss shift curves + 2D tabletop cost
     surface ``J(x, y)`` + cross-target distance curves, AND 2D PushT shift/rotation
     sensitivity curves + ``(dx, dy, dtheta)`` cost surface.
  3. ``manifold_pca3d.json`` — Exact 3D PCA embedding of ``[Phi(g_clean), Phi(z_act),
     Phi(z_pred)]`` (and ``Psi(z_pred)`` when an APRA checkpoint is present) on the
     strictly held-out Meta-World v3 rollout slice (rows 307..383).

Optional MuJoCo/MPS trajectory + GIF duel exporter (run later once GPU is free):
  OMP_NUM_THREADS=2 PYTHONPATH=code .venv/bin/python code/experiments/export_presentation_visuals.py \
      --render-duels --device mps \
      --mw-episodes results/unified_eval_mw_v3_24/episodes_unbiased.csv \
      --goalswap-episodes results/unified_eval_mw_v3_goalswap12/episodes_goal_swap.csv
"""

from __future__ import annotations

import argparse
import base64
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402

from jepa_planning import ROOT  # noqa: E402
from jepa_planning.unified_goal_head import UnifiedGoalHead, load_unified_head  # noqa: E402


# ---------------------------------------------------------------------------
# General numeric / serialization / geometry helpers
# ---------------------------------------------------------------------------


def _assert_finite_and_round(obj: Any, ndigits: int = 5, path: str = "root") -> Any:
    """Recursively validate all numbers are finite (zero NaN/Inf) and round floats."""
    if isinstance(obj, dict):
        return {str(k): _assert_finite_and_round(v, ndigits, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_assert_finite_and_round(v, ndigits, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, np.ndarray):
        return _assert_finite_and_round(obj.tolist(), ndigits, path)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value {val!r} at {path}")
        return round(val, ndigits)
    return obj


def _write_json(path: Path, payload: dict, ndigits: int = 5) -> int:
    """Validate, compact-serialize, and write JSON; return byte size."""
    clean = _assert_finite_and_round(payload, ndigits=ndigits)
    text = json.dumps(clean, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return len(text.encode("utf-8"))


def _encode_png_data_uri(rgb_uint8: np.ndarray, size: tuple[int, int] = (224, 224)) -> str:
    """Encode a uint8 RGB array as a crisp 224x224 PNG base64 data URI."""
    arr = np.asarray(rgb_uint8, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _exact_pca_3d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic exact 3D PCA via SVD on centered float64 matrix X [N, D].

    Returns ``(coords [N, 3], mean [D], components [3, D], explained_var_ratio [3])``.
    """
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    xc = arr - mean
    # Use full_matrices=False so [N, D] with N << D runs in milliseconds via thin SVD.
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(3, vt.shape[0])
    comps = vt[:k].copy()
    scores = (u[:, :k] * s[:k]).copy()
    # Canonical sign: make the entry with largest absolute loading positive for stability.
    for j in range(k):
        pivot = int(np.argmax(np.abs(comps[j])))
        if comps[j, pivot] < 0.0:
            comps[j] *= -1.0
            scores[:, j] *= -1.0
    if k < 3:
        pad = np.zeros((arr.shape[0], 3 - k), dtype=np.float64)
        scores = np.concatenate([scores, pad], axis=1)
        comps = np.concatenate([comps, np.zeros((3 - k, arr.shape[1]), dtype=np.float64)], axis=0)
    total_var = float(np.sum(s ** 2))
    ev = np.zeros(3, dtype=np.float64)
    if total_var > 1e-12:
        ev[:k] = (s[:k] ** 2) / total_var
    return scores, mean[0], comps, ev


def _rbf_surface_2d(
    points_xy: np.ndarray,
    values: np.ndarray,
    *,
    grid_n: int = 17,
    pad_frac: float = 0.04,
    smooth: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth multiquadric RBF interpolation on a regular 2D tabletop grid.

    Used alongside the exact measured target pins so 3D WebGL surface meshes render
    smoothly across the workspace without artificial overshoot.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
    ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
    px = max((xmax - xmin) * pad_frac, 1e-6)
    py = max((ymax - ymin) * pad_frac, 1e-6)
    xs = np.linspace(xmin - px, xmax + px, grid_n)
    ys = np.linspace(ymin - py, ymax + py, grid_n)

    # Normalize coordinates to unit box so RBF lengthscale is scale-invariant.
    sx = max(xmax - xmin, 1e-6)
    sy = max(ymax - ymin, 1e-6)
    p_norm = np.column_stack([(pts[:, 0] - xmin) / sx, (pts[:, 1] - ymin) / sy])

    d_pp = np.linalg.norm(p_norm[:, None, :] - p_norm[None, :, :], axis=-1)
    eps = max(float(np.median(d_pp[d_pp > 0])) * 0.65, 0.15)
    phi = np.sqrt(d_pp ** 2 + eps ** 2)

    # Regularized thin-plate-like linear system with constant + linear drift terms.
    n = len(pts)
    poly = np.column_stack([np.ones(n), p_norm])
    a_mat = np.zeros((n + 3, n + 3), dtype=np.float64)
    a_mat[:n, :n] = phi + smooth * np.eye(n)
    a_mat[:n, n:] = poly
    a_mat[n:, :n] = poly.T
    rhs = np.zeros(n + 3, dtype=np.float64)
    rhs[:n] = vals
    coeff = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]
    w_rbf, w_poly = coeff[:n], coeff[n:]

    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    q_norm = np.column_stack([((gx - xmin) / sx).ravel(), ((gy - ymin) / sy).ravel()])
    d_qp = np.linalg.norm(q_norm[:, None, :] - p_norm[None, :, :], axis=-1)
    q_phi = np.sqrt(d_qp ** 2 + eps ** 2)
    q_poly = np.column_stack([np.ones(len(q_norm)), q_norm])
    z_flat = q_phi @ w_rbf + q_poly @ w_poly
    lo_clip = 0.0
    hi_clip = float(max(vals.max() * 1.15, 1e-6))
    z_grid = np.clip(z_flat, lo_clip, hi_clip).reshape(grid_n, grid_n)
    return xs, ys, z_grid


def _load_split_features(path: Path) -> dict:
    """Load encoded features.pt in either Meta-World v3 or PushT goal-group layout."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if "visual" not in data and "groups" in data:
        split_dir = path.parent
        images = np.load(split_dir / "images.npz")
        out = {
            "visual": data["groups"],
            "group": torch.from_numpy(np.asarray(images["group"], dtype=np.int64)),
            "object_pose": torch.from_numpy(np.asarray(images["object_pose"], dtype=np.float32)),
            "target_poses": np.asarray(images["target_poses"], dtype=np.float64),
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
    if "sensitivity_visual" in data and data["sensitivity_visual"].ndim == 4:
        sv = data["sensitivity_visual"]
        data["sensitivity_visual"] = sv.reshape(sv.shape[0], -1, sv.shape[-1])
    return data


def _find_optional_apra_ckpt(heads_dir: Path, env_prefix: str, explicit_path: Path | None) -> Path | None:
    """Locate an APRA checkpoint if present (explicit flag or glob in heads_dir)."""
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    if not heads_dir.exists():
        return None
    candidates = sorted(
        p for p in heads_dir.glob("*.pt")
        if "apra" in p.name.lower() and (env_prefix in p.name.lower() or env_prefix == "")
    )
    return candidates[0] if candidates else None


@torch.inference_mode()
def _embed_clean(scorer: UnifiedGoalHead | None, feats: torch.Tensor) -> torch.Tensor:
    """Embed clean frames ``[N, P, D]`` into a flat Euclidean vector ``[N, D_emb]``."""
    x = feats.float()
    if scorer is None:
        # Plain MSE scaling: squared Euclidean distance equals mean_p (||z_p - g_p||^2 / D).
        p, d = x.shape[-2], x.shape[-1]
        return x.reshape(x.shape[0], p * d) / math.sqrt(float(p * d))
    if hasattr(scorer, "embed_goal"):
        return scorer.embed_goal(x).float()
    return scorer.embed(x).float()


@torch.inference_mode()
def _embed_pred(scorer: UnifiedGoalHead | None, feats: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Embed predicted rollout latents ``[N, P, D]``; returns ``(emb, is_asymmetric)``."""
    x = feats.float()
    if scorer is None:
        return _embed_clean(None, x), False
    is_apra = getattr(scorer, "arch", None) == "apra"
    if hasattr(scorer, "embed_pred"):
        return scorer.embed_pred(x).float(), is_apra
    for attr in ("embed_rollout", "embed_source", "psi"):
        if hasattr(scorer, attr):
            return getattr(scorer, attr)(x).float(), True
    return scorer.embed(x).float(), False


@torch.inference_mode()
def _pairwise_sq_dists(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Exact squared Euclidean distance matrix ``||a_i - b_j||^2``."""
    a64 = a.detach().cpu().to(torch.float64)
    b64 = b.detach().cpu().to(torch.float64)
    a_sq = a64.square().sum(dim=-1, keepdim=True)
    b_sq = b64.square().sum(dim=-1, keepdim=True).transpose(0, 1)
    return (a_sq + b_sq - 2.0 * (a64 @ b64.transpose(0, 1))).clamp_min(0.0).numpy()


def _compute_var_decomposition(features: torch.Tensor, group_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact 16x16 total, within-group (hand), and between-group (puck) patch variance."""
    feats = features.detach().float()
    groups = torch.as_tensor(group_ids, dtype=torch.long)
    num_patches = feats.shape[1]

    global_mean = feats.mean(dim=0, keepdim=True)
    var_total = (feats - global_mean).square().sum(dim=-1).mean(dim=0)

    within_sum = torch.zeros(num_patches, dtype=torch.float32)
    total_pairs = 0.0
    for gid in torch.unique(groups):
        gf = feats[groups == gid]
        k = int(gf.shape[0])
        if k < 2:
            continue
        gm = gf.mean(dim=0, keepdim=True)
        gvar = (gf - gm).square().sum(dim=-1).sum(dim=0) / (k - 1)
        wp = k * (k - 1) / 2.0
        within_sum += wp * gvar
        total_pairs += wp

    var_within = within_sum / max(total_pairs, 1.0)
    var_between = (var_total - var_within).clamp_min(0.0)
    return {
        "var_total": var_total.numpy().reshape(16, 16),
        "var_within": var_within.numpy().reshape(16, 16),
        "var_between": var_between.numpy().reshape(16, 16),
    }


# ---------------------------------------------------------------------------
# Deliverable 1: patch_explorer_v3.json
# ---------------------------------------------------------------------------


@torch.inference_mode()
def export_patch_explorer(
    mw_train_path: Path,
    mw_test_path: Path,
    sample_images_path: Path,
    head_static_path: Path,
    head_pred_path: Path | None,
    out_path: Path,
) -> dict:
    """Export 16x16 DINOv2 spatial anatomy & real per-patch error maps."""
    train_data = _load_split_features(mw_train_path)
    test_data = _load_split_features(mw_test_path)
    sample_npz = np.load(sample_images_path)

    head_static, meta_static = load_unified_head(head_static_path, device="cpu")
    head_pred = load_unified_head(head_pred_path, device="cpu")[0] if (head_pred_path and head_pred_path.exists()) else None

    # 1. Exact 16x16 variance decomposition on training pool + saved spatial weights w_p.
    var_maps = _compute_var_decomposition(train_data["visual"], train_data["group"].numpy())
    w_p = head_static.spatial_weights.detach().cpu().numpy().reshape(16, 16)

    # 2. Pick group 0 frames from sample_images.npz with largest hand shift (img_a vs img_b)
    #    and a different-puck target at nearly identical hand pose (img_diff).
    s_groups = sample_npz["group"]
    s_hand = sample_npz["hand_pos"]
    s_puck = sample_npz["puck_pose"]
    s_vis = sample_npz["visual"]

    g0_indices = np.where(s_groups == 0)[0]
    best_pair = None
    for i in range(len(g0_indices)):
        for j in range(i + 1, len(g0_indices)):
            ia, ib = int(g0_indices[i]), int(g0_indices[j])
            hdist = float(np.linalg.norm(s_hand[ia] - s_hand[ib]))
            if best_pair is None or hdist > best_pair[0]:
                best_pair = (hdist, ia, ib)
    assert best_pair is not None
    _, idx_a, idx_b = best_pair

    # Find a different-target frame with similar hand position to idx_a and >=12 cm puck shift.
    best_diff = None
    for idx in range(len(s_groups)):
        if int(s_groups[idx]) == 0:
            continue
        pdist = float(np.linalg.norm(s_puck[idx, :2] - s_puck[idx_a, :2]))
        if pdist < 0.12:
            continue
        hdist = float(np.linalg.norm(s_hand[idx] - s_hand[idx_a]))
        if best_diff is None or hdist < best_diff[0]:
            best_diff = (hdist, pdist, int(idx))
    assert best_diff is not None
    diff_hand_m, diff_puck_m, idx_diff = best_diff

    # Map sample_images indices to exact matching rows in test/features.pt (verified by hand_pos + group).
    t_groups = test_data["group"].numpy()
    t_hands = test_data["hand_pos"].numpy()

    def _match_feature_row(s_idx: int) -> int:
        cand = np.where(t_groups == int(s_groups[s_idx]))[0]
        dists = np.linalg.norm(t_hands[cand] - s_hand[s_idx], axis=-1)
        best_local = int(np.argmin(dists))
        if float(dists[best_local]) > 1e-4:
            raise RuntimeError(f"sample_images[{s_idx}] did not align with test/features.pt (err={dists[best_local]})")
        return int(cand[best_local])

    f_a = test_data["visual"][_match_feature_row(idx_a)].float()
    f_b = test_data["visual"][_match_feature_row(idx_b)].float()
    f_d = test_data["visual"][_match_feature_row(idx_diff)].float()

    # 3. Exact 16x16 per-patch squared distance maps (mean over 256 patches == exact total cost!).
    def _per_patch_mse(za: torch.Tensor, zb: torch.Tensor) -> np.ndarray:
        return (za - zb).square().sum(dim=-1).div(float(za.shape[-1])).numpy().reshape(16, 16)

    def _per_patch_head(head: UnifiedGoalHead, za: torch.Tensor, zb: torch.Tensor) -> np.ndarray:
        _, la, _ = head.forward_branches(za.unsqueeze(0))
        _, lb, _ = head.forward_branches(zb.unsqueeze(0))
        # head.embed scales local by sqrt((1 - lambda_kp) / P); with lambda_kp == 0, mean_p ||la_p - lb_p||^2 == head.distance!
        scale = 1.0 - float(head.lambda_kp)
        return ((la[0] - lb[0]).square().sum(dim=-1) * scale).cpu().numpy().reshape(16, 16)

    mse_same_grid = _per_patch_mse(f_a, f_b)
    mse_diff_grid = _per_patch_mse(f_a, f_d)
    head_same_grid = _per_patch_head(head_static, f_a, f_b)
    head_diff_grid = _per_patch_head(head_static, f_a, f_d)

    # Cross-check scalar summaries against exact head.distance().
    mse_same = float(mse_same_grid.mean())
    mse_diff = float(mse_diff_grid.mean())
    head_same = float(head_static.distance(f_a.unsqueeze(0), f_b).item())
    head_diff = float(head_static.distance(f_a.unsqueeze(0), f_d).item())
    assert abs(head_same - float(head_same_grid.mean())) < 1e-4, "Patch grid mismatch on same pair"
    assert abs(head_diff - float(head_diff_grid.mean())) < 1e-4, "Patch grid mismatch on diff pair"

    ratio_mse = mse_diff / max(mse_same, 1e-12)
    ratio_head = head_diff / max(head_same, 1e-12)

    error_maps = {
        "same_puck_moved_arm": {
            "plain_mse": mse_same_grid,
            "learned_head": head_same_grid,
        },
        "diff_puck_same_arm": {
            "plain_mse": mse_diff_grid,
            "learned_head": head_diff_grid,
        },
    }
    scalars = {
        "mse_same": mse_same,
        "mse_diff": mse_diff,
        "head_same": head_same,
        "head_diff": head_diff,
        "ratio_mse": ratio_mse,
        "ratio_head": ratio_head,
        "ratio_gain_factor": ratio_head / max(ratio_mse, 1e-12),
    }

    if head_pred is not None:
        hp_same_grid = _per_patch_head(head_pred, f_a, f_b)
        hp_diff_grid = _per_patch_head(head_pred, f_a, f_d)
        hp_same = float(head_pred.distance(f_a.unsqueeze(0), f_b).item())
        hp_diff = float(head_pred.distance(f_a.unsqueeze(0), f_d).item())
        error_maps["same_puck_moved_arm"]["learned_head_pred"] = hp_same_grid
        error_maps["diff_puck_same_arm"]["learned_head_pred"] = hp_diff_grid
        scalars["head_pred_same"] = hp_same
        scalars["head_pred_diff"] = hp_diff
        scalars["ratio_head_pred"] = hp_diff / max(hp_same, 1e-12)

    payload = {
        "meta": {
            "dataset": "metaworld_goal_groups_v3",
            "grid_size": 16,
            "head_checkpoint": str(head_static_path.relative_to(ROOT)) if head_static_path.is_relative_to(ROOT) else str(head_static_path),
            "head_arch": head_static.arch,
            "head_rank": head_static.rank,
            "head_effective_rank": head_static.effective_rank(),
            "head_params": int(meta_static.get("num_params", sum(p.numel() for p in head_static.parameters()))),
            "train_samples": int(train_data["visual"].shape[0]),
            "train_groups": int(len(np.unique(train_data["group"].numpy()))),
        },
        "spatial_anatomy": {
            "var_total": var_maps["var_total"],
            "var_within": var_maps["var_within"],
            "var_between": var_maps["var_between"],
            "w_p": w_p,
            "w_p_peak_over_uniform": float(w_p.max() * 256.0),
            "w_p_min_over_uniform": float(w_p.min() * 256.0),
        },
        "frames": {
            "img_a": {
                "label": "Reference Goal (Group 0, Hand A)",
                "group": int(s_groups[idx_a]),
                "sample_index": int(idx_a),
                "hand_pos_m": s_hand[idx_a].tolist(),
                "puck_xyz_m": s_puck[idx_a, :3].tolist(),
                "png_data_uri": _encode_png_data_uri(s_vis[idx_a]),
            },
            "img_b": {
                "label": "Same Puck, Relocated Arm (Group 0, Hand B)",
                "group": int(s_groups[idx_b]),
                "sample_index": int(idx_b),
                "hand_pos_m": s_hand[idx_b].tolist(),
                "puck_xyz_m": s_puck[idx_b, :3].tolist(),
                "hand_shift_from_a_cm": float(np.linalg.norm(s_hand[idx_b] - s_hand[idx_a]) * 100.0),
                "puck_shift_from_a_cm": float(np.linalg.norm(s_puck[idx_b, :3] - s_puck[idx_a, :3]) * 100.0),
                "png_data_uri": _encode_png_data_uri(s_vis[idx_b]),
            },
            "img_diff": {
                "label": f"Different Puck, Similar Arm (Group {int(s_groups[idx_diff])})",
                "group": int(s_groups[idx_diff]),
                "sample_index": int(idx_diff),
                "hand_pos_m": s_hand[idx_diff].tolist(),
                "puck_xyz_m": s_puck[idx_diff, :3].tolist(),
                "hand_shift_from_a_cm": float(diff_hand_m * 100.0),
                "puck_shift_from_a_cm": float(diff_puck_m * 100.0),
                "png_data_uri": _encode_png_data_uri(s_vis[idx_diff]),
            },
        },
        "error_maps": error_maps,
        "scalars": scalars,
    }
    nbytes = _write_json(out_path, payload, ndigits=5)
    return {"path": str(out_path), "bytes": nbytes, "scalars": scalars}


# ---------------------------------------------------------------------------
# Deliverable 2A: cost_surfaces.json
# ---------------------------------------------------------------------------


def _photo_audit_and_sensitivity(
    embs: torch.Tensor,
    groups: np.ndarray,
    sens_embs: torch.Tensor | None,
    sens_groups: np.ndarray | None,
    sens_kinds: list[str] | None,
    sens_amounts: np.ndarray | None,
) -> dict:
    """Compute exact photo-audit metrics and normalized sensitivity curves."""
    dists = _pairwise_sq_dists(embs, embs)
    n = len(groups)
    eye = np.eye(n, dtype=bool)
    same_mask = (groups[:, None] == groups[None, :]) & (~eye)
    diff_mask = groups[:, None] != groups[None, :]

    nn = dists.copy()
    nn[eye] = np.inf
    top1 = float(np.mean(groups[np.argmin(nn, axis=1)] == groups))

    same_vals = dists[same_mask]
    diff_vals = dists[diff_mask]
    if len(diff_vals) > 20000:
        diff_vals = diff_vals[:: max(1, len(diff_vals) // 20000)]
    auroc = float(
        np.mean(same_vals[:, None] < diff_vals[None, :])
        + 0.5 * np.mean(same_vals[:, None] == diff_vals[None, :])
    )
    within_med = float(np.median(same_vals))
    within_mean = float(np.mean(same_vals))
    within_p25 = float(np.percentile(same_vals, 25))
    within_p75 = float(np.percentile(same_vals, 75))
    denom = max(within_med, 1e-12)

    out: dict[str, Any] = {
        "top1": top1,
        "auroc": auroc,
        "within_median": within_med,
        "within_mean": within_mean,
        "within_norm_iqr": [within_p25 / denom, within_p75 / denom],
        "curves": {},
        "full_dists": dists,
    }

    if sens_embs is not None and sens_groups is not None and sens_amounts is not None:
        first_idx = {}
        for idx, g in enumerate(groups):
            gi = int(g)
            if gi not in first_idx:
                first_idx[gi] = idx
        ref_idx = [first_idx[int(g)] for g in sens_groups]
        s_diff = (sens_embs.to(torch.float64) - embs[ref_idx].to(torch.float64)).square().sum(dim=-1).numpy()
        kinds = sens_kinds if sens_kinds is not None else ["shift"] * len(sens_amounts)
        by_kind: dict[str, list[tuple[float, np.ndarray]]] = {}
        for kind_val in sorted(set(kinds)):
            amts = sorted(set(round(float(a), 4) for k, a in zip(kinds, sens_amounts) if k == kind_val))
            rows = []
            for amt in amts:
                m = np.array([(k == kind_val) and np.isclose(a, amt) for k, a in zip(kinds, sens_amounts)])
                rows.append((amt, s_diff[m]))
            by_kind[kind_val] = rows

        for kind_val, rows in by_kind.items():
            short = "rotation_deg" if "rot" in kind_val.lower() else ("shift_cm" if "cm" in kind_val.lower() else "shift_px")
            xs = [0.0] + [r[0] for r in rows]
            med_norm = [1.0] + [float(np.median(r[1])) / denom for r in rows]
            mean_norm = [within_mean / denom] + [float(np.mean(r[1])) / denom for r in rows]
            p25_norm = [within_p25 / denom] + [float(np.percentile(r[1], 25)) / denom for r in rows]
            p75_norm = [within_p75 / denom] + [float(np.percentile(r[1], 75)) / denom for r in rows]
            med_raw = [within_med] + [float(np.median(r[1])) for r in rows]
            out["curves"][short] = {
                "amounts": xs,
                "median_norm": med_norm,
                "mean_norm": mean_norm,
                "p25_norm": p25_norm,
                "p75_norm": p75_norm,
                "median_raw": med_raw,
            }
            if len(rows) >= 2:
                out[f"{short}_growth_ratio"] = float(np.median(rows[-1][1]) / max(float(np.median(rows[0][1])), 1e-12))

    return out


def _binned_pair_curve(
    pair_dists: np.ndarray,
    pair_costs_norm: np.ndarray,
    bin_edges: np.ndarray,
) -> dict:
    """Aggregate all cross-target pairs into distance bins for smooth 1D cost-vs-distance curves."""
    centers, counts, med, mean, p25, p75 = [], [], [], [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        m = (pair_dists >= lo) & (pair_dists < hi)
        if not np.any(m):
            continue
        vals = pair_costs_norm[m]
        centers.append(float(0.5 * (lo + hi)))
        counts.append(int(vals.size))
        med.append(float(np.median(vals)))
        mean.append(float(np.mean(vals)))
        p25.append(float(np.percentile(vals, 25)))
        p75.append(float(np.percentile(vals, 75)))
    return {
        "bin_centers": centers,
        "counts": counts,
        "median_norm": med,
        "mean_norm": mean,
        "p25_norm": p25,
        "p75_norm": p75,
    }


@torch.inference_mode()
def export_cost_surfaces(
    mw_test_path: Path,
    pusht_test_path: Path,
    mw_heads_dir: Path,
    pusht_heads_dir: Path,
    mw_apra_ckpt: Path | None,
    pusht_apra_ckpt: Path | None,
    out_path: Path,
) -> dict:
    """Export Meta-World v3 and PushT cost curves & 2D/3D cost landscapes."""
    # --- Part A: 3D Meta-World v3 ---
    mw_data = _load_split_features(mw_test_path)
    mw_vis = mw_data["visual"]
    mw_groups = mw_data["group"].numpy()
    mw_pucks = mw_data["puck_pose"].numpy()
    mw_unique_g = np.sort(np.unique(mw_groups))
    mw_group_puck_xyz = np.array([mw_pucks[mw_groups == g][0, :3] for g in mw_unique_g], dtype=np.float64)

    # Central reference target (maximizes coverage around ref goal on the tabletop).
    mw_center = mw_group_puck_xyz[:, :2].mean(axis=0)
    mw_ref_pos_idx = int(np.argmin(np.linalg.norm(mw_group_puck_xyz[:, :2] - mw_center, axis=1)))
    mw_ref_gid = int(mw_unique_g[mw_ref_pos_idx])
    mw_ref_xyz = mw_group_puck_xyz[mw_ref_pos_idx]
    mw_ref_rows = np.where(mw_groups == mw_ref_gid)[0]

    mw_specs: list[tuple[str, str, Path | None]] = [
        ("plain_mse", "Plain Patch MSE", None),
        ("linear_vicreg", "Linear VICReg", mw_heads_dir / "mw_v3_linear_vicreg_B1024.pt"),
        ("linear_pred", "Linear + Pred Rollouts", mw_heads_dir / "mw_v3_linear_pred_B1024.pt"),
        ("resid_static", "Residual Head (Static)", mw_heads_dir / "mw_v3_resid_static_B1024.pt"),
        ("resid_pred", "Residual Head (Pred-Aligned)", mw_heads_dir / "mw_v3_resid_pred_B1024_s0.pt"),
    ]
    found_mw_apra = _find_optional_apra_ckpt(mw_heads_dir, "mw", mw_apra_ckpt)
    if found_mw_apra is not None:
        mw_specs.append(("apra", "APRA (Asymmetric Pred Adapter)", found_mw_apra))

    # Pairwise physical distances between all 30 test targets (cm).
    mw_pair_phys_cm = np.linalg.norm(
        mw_group_puck_xyz[:, None, :2] - mw_group_puck_xyz[None, :, :2], axis=-1
    ) * 100.0
    mw_off_diag = ~np.eye(len(mw_unique_g), dtype=bool)
    mw_bin_edges = np.arange(0.0, 32.5, 2.5)

    mw_models_out = {}
    mw_grid_xs, mw_grid_ys = None, None
    for key, label, ckpt in mw_specs:
        if ckpt is not None and not ckpt.exists():
            continue
        scorer = None if ckpt is None else load_unified_head(ckpt, device="cpu")[0]
        embs = _embed_clean(scorer, mw_vis)
        sens_embs = _embed_clean(scorer, mw_data["sensitivity_visual"])
        audit = _photo_audit_and_sensitivity(
            embs,
            mw_groups,
            sens_embs,
            mw_data["sensitivity_group"].numpy(),
            [str(k) for k in mw_data["sensitivity_kind"]],
            mw_data["sensitivity_amount"].numpy(),
        )
        full_dists = audit.pop("full_dists")
        denom = max(audit["within_median"], 1e-12)

        # Target-to-target mean cost across all hand views [30, 30].
        m_t = len(mw_unique_g)
        group_rows = [np.where(mw_groups == g)[0] for g in mw_unique_g]
        t_cost = np.zeros((m_t, m_t), dtype=np.float64)
        for i in range(m_t):
            for j in range(m_t):
                block = full_dists[np.ix_(group_rows[i], group_rows[j])]
                t_cost[i, j] = float(block.mean()) / denom

        # Reference-goal tabletop costs for every one of the 30 targets (across its 4 hand views vs ref slot 0 & mean).
        ref_slot0 = int(mw_ref_rows[0])
        target_mean_norm, target_min_norm, target_max_norm, target_raw_mean = [], [], [], []
        for i, rows in enumerate(group_rows):
            if i == mw_ref_pos_idx:
                other_rows = [r for r in rows if r != ref_slot0]
                vals = full_dists[other_rows, ref_slot0] if other_rows else full_dists[rows, ref_slot0]
            else:
                vals = full_dists[rows, ref_slot0]
            target_mean_norm.append(float(vals.mean()) / denom)
            target_min_norm.append(float(vals.min()) / denom)
            target_max_norm.append(float(vals.max()) / denom)
            target_raw_mean.append(float(vals.mean()))

        # Smooth 17x17 tabletop grid via RBF from the 30 exact measured target costs.
        gxs, gys, gz = _rbf_surface_2d(mw_group_puck_xyz[:, :2], np.array(target_mean_norm), grid_n=17)
        mw_grid_xs, mw_grid_ys = gxs, gys

        mw_models_out[key] = {
            "label": label,
            "effective_rank": float(scorer.effective_rank()) if scorer is not None else 384.0,
            "photo_audit": {
                "top1": audit["top1"],
                "auroc": audit["auroc"],
                "within_median_raw": audit["within_median"],
                "within_norm_iqr": audit["within_norm_iqr"],
                "shift_growth_ratio": audit.get("shift_cm_growth_ratio", 1.0),
            },
            "sensitivity_shift_cm": audit["curves"]["shift_cm"],
            "all_pairs_distance_cm": _binned_pair_curve(
                mw_pair_phys_cm[mw_off_diag], t_cost[mw_off_diag], mw_bin_edges
            ),
            "ref_target_costs": {
                "mean_norm": target_mean_norm,
                "min_norm": target_min_norm,
                "max_norm": target_max_norm,
                "mean_raw": target_raw_mean,
            },
            "surface_z_norm": gz,
        }

    mw_targets_meta = []
    for i, g in enumerate(mw_unique_g):
        xyz = mw_group_puck_xyz[i]
        dx_cm = float((xyz[0] - mw_ref_xyz[0]) * 100.0)
        dy_cm = float((xyz[1] - mw_ref_xyz[1]) * 100.0)
        mw_targets_meta.append({
            "group": int(g),
            "x_m": float(xyz[0]),
            "y_m": float(xyz[1]),
            "dx_cm": dx_cm,
            "dy_cm": dy_cm,
            "dist_cm": float(math.hypot(dx_cm, dy_cm)),
        })

    # --- Part B: 2D PushT ---
    pt_data = _load_split_features(pusht_test_path)
    pt_vis = pt_data["visual"]
    pt_groups = pt_data["group"].numpy()
    pt_poses = pt_data["object_pose"].numpy()
    pt_unique_g = np.sort(np.unique(pt_groups))
    pt_group_poses = np.array([pt_poses[pt_groups == g][0] for g in pt_unique_g], dtype=np.float64)

    pt_center = pt_group_poses[:, :2].mean(axis=0)
    pt_ref_pos_idx = int(np.argmin(np.linalg.norm(pt_group_poses[:, :2] - pt_center, axis=1)))
    pt_ref_gid = int(pt_unique_g[pt_ref_pos_idx])
    pt_ref_pose = pt_group_poses[pt_ref_pos_idx]
    pt_ref_rows = np.where(pt_groups == pt_ref_gid)[0]

    pt_specs: list[tuple[str, str, Path | None]] = [
        ("plain_mse", "Plain Patch MSE", None),
        ("linear_infonce", "Linear InfoNCE", pusht_heads_dir / "pusht_linear_infonce_B1024.pt"),
        ("linear_vicreg", "Linear VICReg", pusht_heads_dir / "pusht_linear_vicreg_B1024.pt"),
        ("resid_pred_old_argmax", "Residual Pred (Old Argmax Bank)", pusht_heads_dir / "pusht_resid_nokp_pred_B1024.pt"),
        ("resid_pred_v2", "Residual Pred v2 (50/35/15 Multi-Regime)", pusht_heads_dir / "pusht_resid_pred_v2_307.pt"),
    ]
    found_pt_apra = _find_optional_apra_ckpt(pusht_heads_dir, "pusht", pusht_apra_ckpt)
    if found_pt_apra is not None:
        pt_specs.append(("apra", "APRA (Asymmetric Pred Adapter)", found_pt_apra))

    pt_pair_phys_px = np.linalg.norm(
        pt_group_poses[:, None, :2] - pt_group_poses[None, :, :2], axis=-1
    )
    pt_off_diag = ~np.eye(len(pt_unique_g), dtype=bool)
    pt_bin_edges = np.arange(0.0, 260.0, 20.0)

    pt_models_out = {}
    pt_grid_xs, pt_grid_ys = None, None
    pt_group_rows = [np.where(pt_groups == g)[0] for g in pt_unique_g]
    for key, label, ckpt in pt_specs:
        if ckpt is not None and not ckpt.exists():
            continue
        scorer = None if ckpt is None else load_unified_head(ckpt, device="cpu")[0]
        embs = _embed_clean(scorer, pt_vis)
        sens_embs = _embed_clean(scorer, pt_data["sensitivity_visual"])
        audit = _photo_audit_and_sensitivity(
            embs,
            pt_groups,
            sens_embs,
            pt_data["sensitivity_group"].numpy(),
            pt_data["sensitivity_kind"],
            pt_data["sensitivity_amount"].numpy(),
        )
        full_dists = audit.pop("full_dists")
        denom = max(audit["within_median"], 1e-12)

        # Target-to-target mean cost across all 8 agent views [100, 100].
        m_p = len(pt_unique_g)
        t_cost = np.zeros((m_p, m_p), dtype=np.float64)
        for i in range(m_p):
            for j in range(m_p):
                t_cost[i, j] = float(full_dists[np.ix_(pt_group_rows[i], pt_group_rows[j])].mean()) / denom

        ref_slot0 = int(pt_ref_rows[0])
        target_mean_norm, target_std_norm = [], []
        for i, rows in enumerate(pt_group_rows):
            if i == pt_ref_pos_idx:
                other = [r for r in rows if r != ref_slot0]
                vals = full_dists[other, ref_slot0] if other else full_dists[rows, ref_slot0]
            else:
                vals = full_dists[rows, ref_slot0]
            target_mean_norm.append(float(vals.mean()) / denom)
            target_std_norm.append(float(vals.std()) / denom)

        gxs, gys, gz = _rbf_surface_2d(pt_group_poses[:, :2], np.array(target_mean_norm), grid_n=15)
        pt_grid_xs, pt_grid_ys = gxs, gys

        pt_models_out[key] = {
            "label": label,
            "effective_rank": float(scorer.effective_rank()) if scorer is not None else 384.0,
            "photo_audit": {
                "top1": audit["top1"],
                "auroc": audit["auroc"],
                "within_median_raw": audit["within_median"],
                "within_norm_iqr": audit["within_norm_iqr"],
                "shift_growth_ratio": audit.get("shift_px_growth_ratio", 1.0),
                "rotation_growth_ratio": audit.get("rotation_deg_growth_ratio", 1.0),
            },
            "sensitivity_shift_px": audit["curves"]["shift_px"],
            "sensitivity_rotation_deg": audit["curves"]["rotation_deg"],
            "all_pairs_distance_px": _binned_pair_curve(
                pt_pair_phys_px[pt_off_diag], t_cost[pt_off_diag], pt_bin_edges
            ),
            "ref_target_costs": {
                "mean_norm": target_mean_norm,
                "std_norm": target_std_norm,
            },
            "surface_z_norm": gz,
        }

    pt_targets_meta = []
    for i, g in enumerate(pt_unique_g):
        x, y, th = pt_group_poses[i]
        dx = float(x - pt_ref_pose[0])
        dy = float(y - pt_ref_pose[1])
        dth = float(abs(((th - pt_ref_pose[2] + math.pi) % (2.0 * math.pi)) - math.pi) * 180.0 / math.pi)
        pt_targets_meta.append({
            "group": int(g),
            "x_px": float(x),
            "y_px": float(y),
            "theta_deg": float(th * 180.0 / math.pi),
            "dx_px": dx,
            "dy_px": dy,
            "dist_px": float(math.hypot(dx, dy)),
            "dtheta_deg": dth,
        })

    assert mw_grid_xs is not None and mw_grid_ys is not None
    assert pt_grid_xs is not None and pt_grid_ys is not None

    payload = {
        "metaworld_v3": {
            "num_targets": int(len(mw_unique_g)),
            "hands_per_target": int(len(mw_ref_rows)),
            "ref_group": mw_ref_gid,
            "ref_puck_xyz_m": mw_ref_xyz.tolist(),
            "surface_grid": {
                "x_m": mw_grid_xs,
                "y_m": mw_grid_ys,
                "dx_cm": (mw_grid_xs - mw_ref_xyz[0]) * 100.0,
                "dy_cm": (mw_grid_ys - mw_ref_xyz[1]) * 100.0,
            },
            "targets": mw_targets_meta,
            "models": mw_models_out,
        },
        "pusht": {
            "num_targets": int(len(pt_unique_g)),
            "agents_per_target": int(len(pt_ref_rows)),
            "ref_group": pt_ref_gid,
            "ref_pose_xy_rad": pt_ref_pose.tolist(),
            "surface_grid": {
                "x_px": pt_grid_xs,
                "y_px": pt_grid_ys,
                "dx_px": pt_grid_xs - pt_ref_pose[0],
                "dy_px": pt_grid_ys - pt_ref_pose[1],
            },
            "targets": pt_targets_meta,
            "models": pt_models_out,
        },
    }
    nbytes = _write_json(out_path, payload, ndigits=4)
    return {
        "path": str(out_path),
        "bytes": nbytes,
        "mw_models": list(mw_models_out.keys()),
        "pusht_models": list(pt_models_out.keys()),
        "mw_audit": {k: v["photo_audit"] for k, v in mw_models_out.items()},
        "pusht_audit": {k: v["photo_audit"] for k, v in pt_models_out.items()},
    }


# ---------------------------------------------------------------------------
# Deliverable 2B: manifold_pca3d.json
# ---------------------------------------------------------------------------


@torch.inference_mode()
def export_manifold_pca3d(
    pred_rollouts_path: Path,
    mw_heads_dir: Path,
    mw_apra_ckpt: Path | None,
    out_path: Path,
    *,
    heldout_start: int = 307,
) -> dict:
    """Export 3D PCA cross-manifold vectors on strictly held-out rollouts (rows 307..383)."""
    roll = torch.load(pred_rollouts_path, map_location="cpu", weights_only=False)
    views = roll["views"]  # [384, 4, 256, 384]
    view_names = [str(v) for v in roll["view_names"]]
    puck_xy = roll["puck_xy"].numpy()

    idx_pred = view_names.index("z_pred")
    idx_act = view_names.index("z_act")
    idx_c1 = view_names.index("g_clean1")
    idx_c2 = view_names.index("g_clean2")

    n_total = int(views.shape[0])
    sl = slice(heldout_start, n_total)
    n_held = n_total - heldout_start

    z_pred_f = views[sl, idx_pred]
    z_act_f = views[sl, idx_act]
    g_c1_f = views[sl, idx_c1]
    g_c2_f = views[sl, idx_c2]

    # Strictly held-out joint model (trained on rows 0..306 only, evaluated on 307..383).
    joint_heldout = mw_heads_dir / "mw_v3_sym_resid_pred_307.pt"
    joint_ckpt = joint_heldout if joint_heldout.exists() else (mw_heads_dir / "mw_v3_resid_pred_B1024_s0.pt")
    specs: list[tuple[str, str, Path | None]] = [
        ("plain_mse", "Plain Patch MSE", None),
        ("resid_static", "Residual Head (Static Only)", mw_heads_dir / "mw_v3_resid_static_B1024.pt"),
        ("resid_pred", "Joint Residual Pred (Held-Out 307..383)", joint_ckpt),
    ]
    found_apra = _find_optional_apra_ckpt(mw_heads_dir, "mw", mw_apra_ckpt)
    if found_apra is not None:
        specs.append(("apra", "APRA (Asymmetric Pred Adapter)", found_apra))

    models_out = {}
    for key, label, ckpt in specs:
        if ckpt is not None and not ckpt.exists():
            continue
        scorer = None if ckpt is None else load_unified_head(ckpt, device="cpu")[0]

        e_c1 = _embed_clean(scorer, g_c1_f)
        e_c2 = _embed_clean(scorer, g_c2_f)
        e_act = _embed_clean(scorer, z_act_f)
        e_pred_phi = _embed_clean(scorer, z_pred_f)
        e_pred_psi, is_asym = _embed_pred(scorer, z_pred_f)

        # Fit 3D PCA on stacked [Phi(g_clean1), Phi(z_act), Phi(z_pred)] (float64 exact).
        stacked = np.concatenate(
            [e_c1.numpy(), e_act.numpy(), e_pred_phi.numpy()],
            axis=0,
        ).astype(np.float64)
        scores, mean_vec, comps, ev = _exact_pca_3d(stacked)
        coords_c1 = scores[0:n_held]
        coords_act = scores[n_held : 2 * n_held]
        coords_pred = scores[2 * n_held : 3 * n_held]
        coords_c2 = (e_c2.numpy().astype(np.float64) - mean_vec[None, :]) @ comps.T

        # Exact full-space quantitative manifold-shift metrics.
        d_pred_c1_mat = _pairwise_sq_dists(e_pred_phi, e_c1)
        d_act_c1_mat = _pairwise_sq_dists(e_act, e_c1)
        d_c1_c2 = np.diag(_pairwise_sq_dists(e_c1, e_c2))
        d_pred_act = np.diag(_pairwise_sq_dists(e_pred_phi, e_act))
        d_pred_c1 = np.diag(d_pred_c1_mat)
        d_act_c1 = np.diag(d_act_c1_mat)

        nuisance = max(float(np.mean(d_c1_c2)), 1e-12)
        metrics: dict[str, Any] = {
            "dist_pred_to_clean_mean": float(np.mean(d_pred_c1)),
            "dist_act_to_clean_mean": float(np.mean(d_act_c1)),
            "dist_clean1_to_clean2_mean": float(np.mean(d_c1_c2)),
            "dist_pred_to_act_mean": float(np.mean(d_pred_act)),
            "pred_to_clean_over_nuisance": float(np.mean(d_pred_c1)) / nuisance,
            "act_to_clean_over_nuisance": float(np.mean(d_act_c1)) / nuisance,
            "pred_to_clean_top1": float(np.mean(np.argmin(d_pred_c1_mat, axis=1) == np.arange(n_held))),
            "act_to_clean_top1": float(np.mean(np.argmin(d_act_c1_mat, axis=1) == np.arange(n_held))),
        }

        entry: dict[str, Any] = {
            "label": label,
            "explained_variance_ratio": ev.tolist(),
            "total_explained_variance_3d": float(ev.sum()),
            "metrics": metrics,
            "coords": {
                "g_clean1": coords_c1,
                "g_clean2": coords_c2,
                "z_act": coords_act,
                "z_pred": coords_pred,
            },
        }

        if is_asym:
            coords_psi = (e_pred_psi.numpy().astype(np.float64) - mean_vec[None, :]) @ comps.T
            d_psi_c1_mat = _pairwise_sq_dists(e_pred_psi, e_c1)
            d_psi_c1 = np.diag(d_psi_c1_mat)
            entry["coords"]["psi_z_pred"] = coords_psi
            metrics["psi_pred_to_clean_mean"] = float(np.mean(d_psi_c1))
            metrics["psi_pred_to_clean_over_nuisance"] = float(np.mean(d_psi_c1)) / nuisance
            metrics["psi_pred_to_clean_top1"] = float(np.mean(np.argmin(d_psi_c1_mat, axis=1) == np.arange(n_held)))

        models_out[key] = entry

    payload = {
        "meta": {
            "source": str(pred_rollouts_path.relative_to(ROOT)) if pred_rollouts_path.is_relative_to(ROOT) else str(pred_rollouts_path),
            "horizon": int(roll.get("horizon", 6)),
            "total_rows": n_total,
            "heldout_row_start": int(heldout_start),
            "heldout_row_end": int(n_total - 1),
            "num_heldout": int(n_held),
            "view_names": view_names,
        },
        "row_indices": list(range(heldout_start, n_total)),
        "puck_xy_m": puck_xy[sl].tolist(),
        "models": models_out,
    }
    nbytes = _write_json(out_path, payload, ndigits=4)
    return {
        "path": str(out_path),
        "bytes": nbytes,
        "models": {k: v["metrics"] for k, v in models_out.items()},
    }


# ---------------------------------------------------------------------------
# Deliverable 3: Optional --render-duels --device mps (MuJoCo 3D trajectories + GIFs)
# ---------------------------------------------------------------------------


def _read_episodes_csv(path: Path) -> list[dict]:
    """Read an episodes CSV produced by eval_unified_benchmark.py."""
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _auto_pick_conditions(
    rows: list[dict],
    baseline_cond: str | None,
    ours_cond: str | None,
) -> tuple[str, str]:
    """Resolve baseline (Plain MSE) and best learned condition names from episode rows."""
    conds = sorted({r["condition"] for r in rows})
    if baseline_cond is None:
        for pref in ("plain_mse_receding_trust", "plain_mse_std_cem"):
            if pref in conds:
                baseline_cond = pref
                break
        if baseline_cond is None:
            mse_cands = [c for c in conds if "mse" in c.lower()]
            baseline_cond = mse_cands[0] if mse_cands else conds[0]

    if ours_cond is None:
        non_mse = [c for c in conds if c != baseline_cond and "mse" not in c.lower()]
        for pref in ("apra", "resid_pred_s0_receding", "resid_pred", "pasr_pred", "linear_pred", "resid_static"):
            matches = [c for c in non_mse if pref in c.lower()]
            if matches:
                ours_cond = matches[0]
                break
        if ours_cond is None:
            ours_cond = non_mse[-1] if non_mse else conds[-1]

    return baseline_cond, ours_cond


def select_duel_cases(
    mw_episodes_csv: Path,
    goalswap_episodes_csv: Path,
    baseline_cond: str | None = None,
    ours_cond: str | None = None,
) -> dict:
    """Auto-select Cases A (error->fix), B (causal goal-swap), and C (honest failure)."""
    mw_rows = _read_episodes_csv(mw_episodes_csv)
    gs_rows = _read_episodes_csv(goalswap_episodes_csv)

    base_mw, ours_mw = _auto_pick_conditions(mw_rows, baseline_cond, ours_cond)
    base_gs, ours_gs = _auto_pick_conditions(gs_rows, baseline_cond, ours_cond)

    mw_by_seed: dict[int, dict[str, dict]] = {}
    for r in mw_rows:
        mw_by_seed.setdefault(int(r["task_seed"]), {})[r["condition"]] = r

    gs_by_seed: dict[int, dict[str, dict]] = {}
    for r in gs_rows:
        gs_by_seed.setdefault(int(r["task_seed"]), {})[r["condition"]] = r

    # Case A: biggest clear improvement where Plain MSE > 12 cm and Ours < 3.5 cm (fallback: largest gain).
    case_a_strict, case_a_fallback = [], []
    for seed, cmap in sorted(mw_by_seed.items()):
        if base_mw not in cmap or ours_mw not in cmap:
            continue
        eb = float(cmap[base_mw]["final_error_cm"])
        eo = float(cmap[ours_mw]["final_error_cm"])
        gain = eb - eo
        item = (gain, seed, eb, eo)
        case_a_fallback.append(item)
        if eb > 12.0 and eo < 3.5:
            case_a_strict.append(item)
    pool_a = case_a_strict if case_a_strict else case_a_fallback
    if not pool_a:
        raise ValueError(f"No paired tasks found for {base_mw} vs {ours_mw} in {mw_episodes_csv}")
    pool_a.sort(reverse=True)
    _, seed_a, eb_a, eo_a = pool_a[0]

    # Case B: causal goal-swap bifurcation — same s_0, Goal A vs Goal B push puck in genuinely different directions.
    case_b_scored = []
    for seed, cmap in sorted(gs_by_seed.items()):
        if base_gs not in cmap or ours_gs not in cmap:
            continue
        eb_gs = float(cmap[base_gs]["final_error_cm"])
        eo_gs = float(cmap[ours_gs]["final_error_cm"])
        eo_native_dist = float(cmap[ours_gs]["native_goal_error_cm"])
        # Prefer tasks where Ours succeeds or gets close on swapped Goal B, stays far from native Goal A,
        # beats Plain MSE clearly, and (if present in mw_rows) also moved toward Goal A in normal run.
        bifurc_cm = 0.0
        if seed in mw_by_seed and ours_mw in mw_by_seed[seed]:
            ra = mw_by_seed[seed][ours_mw]
            rb = cmap[ours_gs]
            if all(k in ra and k in rb for k in ("final_puck_x", "final_puck_y", "final_puck_z")):
                pa = np.array([float(ra["final_puck_x"]), float(ra["final_puck_y"]), float(ra["final_puck_z"])])
                pb = np.array([float(rb["final_puck_x"]), float(rb["final_puck_y"]), float(rb["final_puck_z"])])
                bifurc_cm = float(np.linalg.norm(pa - pb) * 100.0)
        score = (eb_gs - eo_gs) + 0.5 * bifurc_cm + 0.25 * max(eo_native_dist - eo_gs, 0.0) - 0.5 * eo_gs
        case_b_scored.append((score, seed, eb_gs, eo_gs, bifurc_cm))
    if not case_b_scored:
        raise ValueError(f"No paired goal-swap tasks found in {goalswap_episodes_csv}")
    case_b_scored.sort(reverse=True)
    _, seed_b, eb_b, eo_b, bifurc_b = case_b_scored[0]

    # Case C: honest failure mode showcase where Ours still struggles (> 10 cm, fallback: worst Ours error).
    case_c_strict, case_c_fallback = [], []
    for seed, cmap in sorted(mw_by_seed.items()):
        if seed in (seed_a, seed_b) or base_mw not in cmap or ours_mw not in cmap:
            continue
        eb = float(cmap[base_mw]["final_error_cm"])
        eo = float(cmap[ours_mw]["final_error_cm"])
        item = (eo, seed, eb)
        case_c_fallback.append(item)
        if eo > 10.0:
            case_c_strict.append(item)
    pool_c = case_c_strict if case_c_strict else case_c_fallback
    if not pool_c:
        # Allow overlap if tiny test CSV.
        pool_c = [(float(c[ours_mw]["final_error_cm"]), s, float(c[base_mw]["final_error_cm"]))
                  for s, c in mw_by_seed.items() if base_mw in c and ours_mw in c]
    pool_c.sort(reverse=True)
    eo_c, seed_c, eb_c = pool_c[0]

    return {
        "baseline_cond_mw": base_mw,
        "ours_cond_mw": ours_mw,
        "baseline_cond_gs": base_gs,
        "ours_cond_gs": ours_gs,
        "case_a": {"task_seed": seed_a, "baseline_err_cm": eb_a, "ours_err_cm": eo_a},
        "case_b": {"task_seed": seed_b, "baseline_swap_err_cm": eb_b, "ours_swap_err_cm": eo_b, "bifurcation_cm": bifurc_b},
        "case_c": {"task_seed": seed_c, "baseline_err_cm": eb_c, "ours_err_cm": eo_c},
    }


def _annotate_frame(frame: np.ndarray, title: str, subtitle: str, accent_rgb: tuple[int, int, int]) -> np.ndarray:
    """Add a crisp 28 px header banner above a 224x224 RGB frame for GIF clarity."""
    h, w, _ = frame.shape
    bar_h = 28
    canvas = Image.new("RGB", (w, h + bar_h), color=(15, 18, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (w, 3)], fill=accent_rgb)
    draw.text((6, 5), title, fill=(242, 246, 255))
    draw.text((6, 16), subtitle, fill=accent_rgb)
    canvas.paste(Image.fromarray(frame, mode="RGB"), (0, bar_h))
    return np.asarray(canvas, dtype=np.uint8)


def _save_side_by_side_gif(
    frames_left: list[np.ndarray],
    frames_right: list[np.ndarray],
    errs_left: list[float],
    errs_right: list[float],
    title_left: str,
    title_right: str,
    out_path: Path,
    *,
    fps: int = 6,
    hold_end_frames: int = 8,
) -> None:
    """Render a crisp side-by-side 224x224 panel GIF (with pause on final frame)."""
    import imageio.v2 as imageio

    n = min(len(frames_left), len(frames_right))
    gif_frames = []
    for t in range(n):
        fl = _annotate_frame(frames_left[t], title_left, f"step {t:02d} | err {errs_left[t]:.1f} cm", (248, 113, 113))
        fr = _annotate_frame(frames_right[t], title_right, f"step {t:02d} | err {errs_right[t]:.1f} cm", (52, 211, 153))
        sep = np.full((fl.shape[0], 4, 3), 30, dtype=np.uint8)
        gif_frames.append(np.concatenate([fl, sep, fr], axis=1))
    for _ in range(hold_end_frames):
        gif_frames.append(gif_frames[-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, gif_frames, duration=1.0 / fps, loop=0)


def _save_single_gif(
    frames: list[np.ndarray],
    errs: list[float],
    title: str,
    accent_rgb: tuple[int, int, int],
    out_path: Path,
    *,
    fps: int = 6,
    hold_end_frames: int = 8,
) -> None:
    """Render a crisp single-panel 224x224+header GIF."""
    import imageio.v2 as imageio

    gif_frames = [
        _annotate_frame(frames[t], title, f"step {t:02d} | err {errs[t]:.1f} cm", accent_rgb)
        for t in range(len(frames))
    ]
    for _ in range(hold_end_frames):
        gif_frames.append(gif_frames[-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, gif_frames, duration=1.0 / fps, loop=0)


@torch.inference_mode()
def _replay_single_metaworld_episode(
    env,
    model,
    start_snap: dict,
    start_enc: dict,
    goal_feat: torch.Tensor,
    goal_puck_xyz: np.ndarray,
    scorer,
    cfg_c: dict,
    raw_normals_per_replan: list[np.ndarray],
    smooth_normals_per_replan: list[np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    hold_chunk: np.ndarray,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    *,
    receding_cadence: bool = True,
    step_chunks: int = 1,
    cem_elites: int = 6,
    dense_weights: tuple[float, ...] = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20),
) -> tuple[dict, list[np.ndarray]]:
    """Replay one Meta-World episode matching eval_unified_benchmark.py and record every step."""
    from jepa_planning import metaworld_push as mp
    from jepa_planning.metaworld_planning import metaworld_cem_plan, metaworld_trust_mpc_plan, puck_metrics_cm

    def _score_one(vis_feat: torch.Tensor) -> float:
        if hasattr(scorer, "distance"):
            return float(scorer.distance(vis_feat, goal_feat).item())
        g = goal_feat.mean(dim=0, keepdim=True) if goal_feat.ndim == 3 else goal_feat.unsqueeze(0)
        return float((vis_feat - g).matmul(scorer.transpose(0, 1)).square().sum(dim=-1).mean().item())

    mp.restore(env, start_snap)
    planner_kind = str(cfg_c.get("planner", "trust_mpc"))
    use_smooth = bool(cfg_c.get("smooth", True))
    use_dense = bool(cfg_c.get("dense", True))
    sw = list(dense_weights) if (use_dense and dense_weights is not None) else None
    replans = len(raw_normals_per_replan)

    init_vis_feat = start_enc["visual"][0, 0].reshape(1, -1, 384).float()
    init_latent_cost = max(_score_one(init_vis_feat), 1e-6)

    gripper_xyz: list[list[float]] = [mp.hand_pos(env).tolist()]
    puck_xyz: list[list[float]] = [mp.puck_pose(env)[:3].tolist()]
    error_cm: list[float] = [float(puck_metrics_cm(mp.puck_pose(env)[:3], goal_puck_xyz)["error_3d_cm"])]
    frames: list[np.ndarray] = [env.render().copy()]
    replan_logs: list[dict] = []

    prev_plan = None
    for rep in range(replans):
        cur_obs = mp.observe(env)
        normals = smooth_normals_per_replan[rep] if use_smooth else raw_normals_per_replan[rep]
        if receding_cadence and bool(cfg_c.get("adaptive_std", True)):
            cur_vis_feat = model.encode(cur_obs)["visual"][0, 0].reshape(1, -1, 384).float()
            cur_latent_cost = _score_one(cur_vis_feat)
            rep_std = float(np.clip(0.25 + 0.90 * np.sqrt(max(cur_latent_cost / init_latent_cost, 0.0)), 0.25, 1.15))
        else:
            rep_std = 1.0
        use_prior_center = bool(cfg_c.get("sample_around_prior", not receding_cadence))

        if planner_kind == "standard_cem":
            _, plan, diag = metaworld_cem_plan(
                model, cur_obs, goal_feat, scorer, normals, lower, upper,
                num_elites=cem_elites, batch_size=64, step_weights=sw,
                init_mean=(hold_chunk if receding_cadence else None),
                init_std=rep_std,
            )
        else:
            _, plan, diag = metaworld_trust_mpc_plan(
                model, cur_obs, goal_feat, scorer, normals, lower, upper, hold_chunk,
                previous_plan=prev_plan, num_elites=cem_elites, batch_size=64,
                stay_margin=float(cfg_c.get("stay_margin", 0.04 if receding_cadence else 0.0)),
                step_weights=sw, dual_certify=True,
                init_std=rep_std,
                sample_around_prior=use_prior_center, step_chunks=step_chunks,
            )
        prev_plan = plan
        replan_logs.append({
            "replan": rep,
            "step_index": len(puck_xyz) - 1,
            "rep_std": rep_std,
            "hold_cost": float(diag.get("hold_cost", diag.get("selected_cost", 0.0))),
            "selected_cost": float(diag.get("selected_cost", 0.0)),
            "used_stay_gate": bool(diag.get("used_stay_gate", False)),
            "jensen_violation": bool(diag.get("jensen_violation", False)),
        })

        for chunk in plan[:step_chunks]:
            for step_a in chunk.reshape(-1, 4):
                raw_a = np.clip(step_a * act_std + act_mean, -1.0, 1.0)
                env.step(raw_a)
                gripper_xyz.append(mp.hand_pos(env).tolist())
                puck_xyz.append(mp.puck_pose(env)[:3].tolist())
                error_cm.append(float(puck_metrics_cm(mp.puck_pose(env)[:3], goal_puck_xyz)["error_3d_cm"]))
                frames.append(env.render().copy())

    record = {
        "condition": str(cfg_c.get("name", "unknown")),
        "planner": planner_kind,
        "init_error_cm": error_cm[0],
        "final_error_cm": error_cm[-1],
        "best_error_cm": float(min(error_cm)),
        "gripper_xyz_m": gripper_xyz,
        "puck_xyz_m": puck_xyz,
        "error_cm": error_cm,
        "replans": replan_logs,
        "final_frame_png": _encode_png_data_uri(frames[-1]),
    }
    return record, frames


@torch.inference_mode()
def render_duels_3d(
    mw_test_path: Path,
    mw_episodes_csv: Path,
    goalswap_episodes_csv: Path,
    conditions_json: Path,
    out_dir: Path,
    *,
    device_name: str = "mps",
    baseline_cond: str | None = None,
    ours_cond: str | None = None,
    ours_ckpt: Path | None = None,
    receding_cadence: bool = True,
    hide_marker: bool = True,
    wide_settled: bool = True,
) -> dict:
    """Replay the 3 auto-selected showcase tasks on MuJoCo + DINO-WM and export 3D trajectories + GIFs."""
    import os

    os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")
    from experiments.eval_unified_benchmark import load_scorer
    from experiments.make_metaworld_dataset import make_wide_settled_task
    from jepa_planning import metaworld_push as mp
    from jepa_planning.metaworld_planning import metaworld_action_bounds, smooth_chunk_normals
    from jepa_planning.model import load_world_model

    selection = select_duel_cases(mw_episodes_csv, goalswap_episodes_csv, baseline_cond, ours_cond)
    cond_list = json.loads(conditions_json.read_text()) if conditions_json.exists() else []
    cond_map = {c["name"]: dict(c) for c in cond_list}

    base_name = selection["baseline_cond_mw"]
    ours_name = selection["ours_cond_mw"]
    base_cfg = cond_map.get(
        base_name,
        {"name": base_name, "head": "mse", "planner": "trust_mpc", "smooth": True, "dense": True, "goal_k": 1, "stay_margin": 0.04, "adaptive_std": True, "sample_around_prior": False},
    )
    ours_cfg = cond_map.get(
        ours_name,
        {"name": ours_name, "head": "results/unified_heads_v3/mw_v3_resid_pred_B1024_s0.pt", "planner": "trust_mpc", "smooth": True, "dense": True, "goal_k": 1, "stay_margin": 0.04, "adaptive_std": True, "sample_around_prior": False},
    )
    if ours_ckpt is not None:
        ours_cfg = dict(ours_cfg)
        ours_cfg["head"] = str(ours_ckpt)

    device = torch.device(device_name)
    model = load_world_model("metaworld", device=device_name)
    base_scorer = load_scorer(base_cfg["head"], device)
    ours_scorer = load_scorer(ours_cfg["head"], device)

    test_data = _load_split_features(mw_test_path)
    vis_all = test_data["visual"]
    groups_all = test_data["group"].numpy()
    seeds_all = test_data["target_seed"].numpy()
    puck_all = test_data["puck_pose"].numpy().astype(np.float64)
    unique_groups = sorted(np.unique(groups_all))
    seed_to_tidx = {int(seeds_all[np.where(groups_all == g)[0][0]]): i for i, g in enumerate(unique_groups)}

    act_mean = np.asarray(model.preprocessor.action_mean, dtype=np.float32)
    act_std = np.asarray(model.preprocessor.action_std, dtype=np.float32)
    lower, upper, hold_chunk = metaworld_action_bounds(act_mean, act_std, controls_per_chunk=5)
    action_dim = len(lower)

    horizon = 6
    replans = 6 if receding_cadence else 3
    step_chunks = 1 if receding_cadence else 3
    cem_samples = 32 if receding_cadence else 64
    cem_elites = 6 if receding_cadence else 8
    dense_weights = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20) if receding_cadence else (0.05, 0.05, 0.10, 0.15, 0.25, 0.40)

    env = mp.make_push_env()
    if hide_marker:
        mp.hide_goal_marker(env)

    def _prepare_task(task_seed: int, swap_goal: bool = False):
        t_idx = seed_to_tidx[task_seed]
        gid_a = unique_groups[t_idx]
        gid_b = unique_groups[(t_idx + 1) % len(unique_groups)]
        idxs_a = np.where(groups_all == gid_a)[0]
        idxs_b = np.where(groups_all == gid_b)[0]
        if wide_settled:
            start_snap, _, _, _ = make_wide_settled_task(env, task_seed)
            mp.restore(env, start_snap)
        else:
            obs = mp.reset_task(env, task_seed)
            obs, _ = mp.run_expert(env, obs, 40)
            start_snap = mp.snapshot(env)
        start_obs = mp.observe(env)
        start_enc = model.encode(start_obs)
        start_frame = env.render().copy()
        ep_rng = np.random.default_rng(np.random.SeedSequence([60000, task_seed]))
        raw_n = [ep_rng.normal(size=(2, cem_samples, horizon, action_dim)).astype(np.float32) for _ in range(replans)]
        smooth_n = [smooth_chunk_normals(n, controls_per_chunk=5, chunk_corr=0.85) for n in raw_n]

        g_idxs = idxs_b if swap_goal else idxs_a
        k_use = int(ours_cfg.get("goal_k", 1))
        g_bank = vis_all[g_idxs].to(device=device, dtype=torch.float32)
        g_feat = g_bank[0] if k_use == 1 else g_bank[:k_use]
        g_xyz = puck_all[g_idxs[0], :3].copy()
        native_xyz = puck_all[idxs_a[0], :3].copy()
        return start_snap, start_enc, start_frame, raw_n, smooth_n, g_feat, g_xyz, native_xyz

    cases_out = {}
    try:
        # --- Case A: Normal 3D Error -> Fix Showcase ---
        sa = int(selection["case_a"]["task_seed"])
        snap, enc, s_frame, rn, sn, g_feat, g_xyz, _ = _prepare_task(sa, swap_goal=False)
        rec_a_base, fr_a_base = _replay_single_metaworld_episode(
            env, model, snap, enc, g_feat, g_xyz, base_scorer, base_cfg, rn, sn,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        rec_a_ours, fr_a_ours = _replay_single_metaworld_episode(
            env, model, snap, enc, g_feat, g_xyz, ours_scorer, ours_cfg, rn, sn,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        gif_a = out_dir / "duel_case_a_error_to_fix.gif"
        _save_side_by_side_gif(
            fr_a_base, fr_a_ours, rec_a_base["error_cm"], rec_a_ours["error_cm"],
            "Plain MSE (Baseline)", "Learned Head (Ours)", gif_a,
        )
        cases_out["case_a_error_to_fix"] = {
            "task_seed": sa,
            "goal_puck_xyz_m": g_xyz.tolist(),
            "start_frame_png": _encode_png_data_uri(s_frame),
            "gif_file": gif_a.name,
            "baseline": rec_a_base,
            "ours": rec_a_ours,
        }

        # --- Case B: Causal 3D Goal-Swap Bifurcation (exact same s_0, Goal A vs Goal B!) ---
        sb = int(selection["case_b"]["task_seed"])
        snap_b, enc_b, s_frame_b, rn_b, sn_b, g_feat_a, g_xyz_a, _ = _prepare_task(sb, swap_goal=False)
        _, _, _, _, _, g_feat_b, g_xyz_b, _ = _prepare_task(sb, swap_goal=True)
        rec_b_ours_a, fr_b_ours_a = _replay_single_metaworld_episode(
            env, model, snap_b, enc_b, g_feat_a, g_xyz_a, ours_scorer, ours_cfg, rn_b, sn_b,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        rec_b_ours_b, fr_b_ours_b = _replay_single_metaworld_episode(
            env, model, snap_b, enc_b, g_feat_b, g_xyz_b, ours_scorer, ours_cfg, rn_b, sn_b,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        rec_b_base_b, fr_b_base_b = _replay_single_metaworld_episode(
            env, model, snap_b, enc_b, g_feat_b, g_xyz_b, base_scorer, base_cfg, rn_b, sn_b,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        gif_b = out_dir / "duel_case_b_goalswap_bifurcation.gif"
        _save_side_by_side_gif(
            fr_b_ours_a, fr_b_ours_b, rec_b_ours_a["error_cm"], rec_b_ours_b["error_cm"],
            "Same s0 -> Goal Photo A", "Same s0 -> Swapped Goal B", gif_b,
        )
        gif_b_vs_mse = out_dir / "duel_case_b_goalswap_vs_mse.gif"
        _save_side_by_side_gif(
            fr_b_base_b, fr_b_ours_b, rec_b_base_b["error_cm"], rec_b_ours_b["error_cm"],
            "Plain MSE (Swapped Goal B)", "Ours (Swapped Goal B)", gif_b_vs_mse,
        )
        p_end_a = np.asarray(rec_b_ours_a["puck_xyz_m"][-1])
        p_end_b = np.asarray(rec_b_ours_b["puck_xyz_m"][-1])
        cases_out["case_b_goalswap_bifurcation"] = {
            "task_seed": sb,
            "goal_a_puck_xyz_m": g_xyz_a.tolist(),
            "goal_b_puck_xyz_m": g_xyz_b.tolist(),
            "bifurcation_distance_cm": float(np.linalg.norm(p_end_a - p_end_b) * 100.0),
            "start_frame_png": _encode_png_data_uri(s_frame_b),
            "gif_file": gif_b.name,
            "gif_vs_mse_file": gif_b_vs_mse.name,
            "ours_goal_a": rec_b_ours_a,
            "ours_goal_b": rec_b_ours_b,
            "baseline_goal_b": rec_b_base_b,
        }

        # --- Case C: Honest Failure Mode Showcase ---
        sc = int(selection["case_c"]["task_seed"])
        snap_c, enc_c, s_frame_c, rn_c, sn_c, g_feat_c, g_xyz_c, _ = _prepare_task(sc, swap_goal=False)
        rec_c_base, fr_c_base = _replay_single_metaworld_episode(
            env, model, snap_c, enc_c, g_feat_c, g_xyz_c, base_scorer, base_cfg, rn_c, sn_c,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        rec_c_ours, fr_c_ours = _replay_single_metaworld_episode(
            env, model, snap_c, enc_c, g_feat_c, g_xyz_c, ours_scorer, ours_cfg, rn_c, sn_c,
            lower, upper, hold_chunk, act_mean, act_std,
            receding_cadence=receding_cadence, step_chunks=step_chunks, cem_elites=cem_elites, dense_weights=dense_weights,
        )
        gif_c = out_dir / "duel_case_c_honest_failure.gif"
        _save_single_gif(
            fr_c_ours, rec_c_ours["error_cm"], "Honest Failure Mode (Ours)", (251, 191, 36), gif_c
        )
        cases_out["case_c_honest_failure"] = {
            "task_seed": sc,
            "goal_puck_xyz_m": g_xyz_c.tolist(),
            "start_frame_png": _encode_png_data_uri(s_frame_c),
            "gif_file": gif_c.name,
            "baseline": rec_c_base,
            "ours": rec_c_ours,
        }
    finally:
        env.close()

    traj_path = out_dir / "trajectories_3d_v3.json"
    payload = {
        "meta": {
            "receding_cadence": receding_cadence,
            "hide_marker": hide_marker,
            "wide_settled": wide_settled,
            "baseline_condition": base_cfg["name"],
            "ours_condition": ours_cfg["name"],
            "ours_checkpoint": str(ours_cfg["head"]),
            "selection_summary": selection,
        },
        "cases": cases_out,
    }
    nbytes = _write_json(traj_path, payload, ndigits=4)
    return {"path": str(traj_path), "bytes": nbytes, "selection": selection}


# ---------------------------------------------------------------------------
# Main CLI entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/presentation_assets")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mw-train-features", type=Path, default=ROOT / "results/metaworld_goal_groups_v3/train/features.pt")
    parser.add_argument("--mw-test-features", type=Path, default=ROOT / "results/metaworld_goal_groups_v3/test/features.pt")
    parser.add_argument("--mw-sample-images", type=Path, default=ROOT / "results/metaworld_goal_groups_v3/test/sample_images.npz")
    parser.add_argument("--mw-pred-rollouts", type=Path, default=ROOT / "results/metaworld_pred_rollouts_v3/train.pt")
    parser.add_argument("--pusht-test-features", type=Path, default=ROOT / "results/pusht_goal_groups/test/features.pt")
    parser.add_argument("--mw-heads-dir", type=Path, default=ROOT / "results/unified_heads_v3")
    parser.add_argument("--pusht-heads-dir", type=Path, default=ROOT / "results/unified_heads")
    parser.add_argument("--mw-apra-ckpt", type=Path, default=None)
    parser.add_argument("--pusht-apra-ckpt", type=Path, default=None)
    parser.add_argument("--skip-cpu-exports", action="store_true")

    # Optional MuJoCo + MPS 3D trajectory & GIF exporter (only runs when --render-duels is explicitly passed).
    parser.add_argument("--render-duels", action="store_true")
    parser.add_argument("--mw-episodes", type=Path, default=ROOT / "results/unified_eval_mw_v3_24/episodes_unbiased.csv")
    parser.add_argument("--goalswap-episodes", type=Path, default=ROOT / "results/unified_eval_mw_v3_goalswap12/episodes_goal_swap.csv")
    parser.add_argument("--conditions-json", type=Path, default=ROOT / "results/unified_eval_configs/mw_v3_conditions.json")
    parser.add_argument("--baseline-cond", type=str, default=None)
    parser.add_argument("--ours-cond", type=str, default=None)
    parser.add_argument("--ours-ckpt", type=Path, default=None)
    parser.add_argument("--no-receding-cadence", action="store_true")
    parser.add_argument("--show-goal-marker", action="store_true")
    parser.add_argument("--no-wide-settled", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    if not args.skip_cpu_exports:
        print("[1/3] Exporting patch_explorer_v3.json (CPU)...")
        report["patch_explorer"] = export_patch_explorer(
            args.mw_train_features,
            args.mw_test_features,
            args.mw_sample_images,
            args.mw_heads_dir / "mw_v3_resid_static_B1024.pt",
            args.mw_heads_dir / "mw_v3_resid_pred_B1024_s0.pt",
            args.output_dir / "patch_explorer_v3.json",
        )

        print("[2/3] Exporting cost_surfaces.json (CPU)...")
        report["cost_surfaces"] = export_cost_surfaces(
            args.mw_test_features,
            args.pusht_test_features,
            args.mw_heads_dir,
            args.pusht_heads_dir,
            args.mw_apra_ckpt,
            args.pusht_apra_ckpt,
            args.output_dir / "cost_surfaces.json",
        )

        print("[3/3] Exporting manifold_pca3d.json (CPU)...")
        report["manifold_pca3d"] = export_manifold_pca3d(
            args.mw_pred_rollouts,
            args.mw_heads_dir,
            args.mw_apra_ckpt,
            args.output_dir / "manifold_pca3d.json",
        )

    if args.render_duels:
        print(f"[duels] Rendering 3D trajectories + GIFs on device={args.device}...")
        report["duels_3d"] = render_duels_3d(
            args.mw_test_features,
            args.mw_episodes,
            args.goalswap_episodes,
            args.conditions_json,
            args.output_dir,
            device_name=args.device,
            baseline_cond=args.baseline_cond,
            ours_cond=args.ours_cond,
            ours_ckpt=args.ours_ckpt,
            receding_cadence=not args.no_receding_cadence,
            hide_marker=not args.show_goal_marker,
            wide_settled=not args.no_wide_settled,
        )

    report["elapsed_seconds"] = round(perf_counter() - t0, 2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
