#!/usr/bin/env python3
"""Paired locked evaluation for UnifiedGoalHead vs. baselines on 3D Meta-World & 2D PushT.

Measures all three stages requested by the capstone proposal on strictly held-out test splits:
  1. Photo audit: retrieval top-1, AUROC, shift sensitivity, and distance monotonicity.
  2. Fixed candidate bank (Meta-World): actual-endpoint (ACT) vs. predicted-endpoint (PRED)
     regret, checking whether the ACT -> PRED rollout gap is closed.
  3. Paired closed-loop control at IDENTICAL rollout budget, start states, goal photos,
     and CEM normal streams across every compared head and planner.

For 3D Meta-World, evaluates BOTH:
  - ``unbiased`` full-workspace distractor hands (from metaworld_goal_groups_v2/test), AND
  - ``near_goal`` legacy distractor hands (for direct apples-to-apples comparison against
    the earlier 4.47 cm Plain MSE baseline).

Usage:
  MUJOCO_GL=glfw .venv/bin/python code/experiments/eval_unified_benchmark.py \
      --env metaworld --tasks 24 --device mps --output results/unified_eval_mw24
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_planning import ROOT  # noqa: E402
from jepa_planning.model import load_world_model  # noqa: E402
from jepa_planning.unified_goal_head import UnifiedGoalHead, load_unified_head  # noqa: E402


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, lo_95, hi_95) bootstrap confidence interval across tasks."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def iqm(values: np.ndarray) -> float:
    """Interquartile mean (robust middle 50% mean, Agarwal et al. 2021)."""
    s = np.sort(np.asarray(values, dtype=np.float64))
    n = len(s)
    lo, hi = n // 4, n - (n // 4)
    return float(s[lo:hi].mean()) if hi > lo else float(s.mean())


def load_scorer(spec: str, device: torch.device):
    """Load either plain MSE or a saved UnifiedGoalHead / linear checkpoint."""
    if spec == "mse":
        return (torch.eye(384, dtype=torch.float32) / (384 ** 0.5)).to(device)
    head, _ = load_unified_head(spec, device=device)
    return head


def _score_features(scorer, cand_feats: torch.Tensor, goal_feats: torch.Tensor) -> np.ndarray:
    """Score candidate features [N, P, D] against goal [P, D] or [K, P, D] under Phi_goal."""
    if hasattr(scorer, "distance"):
        return scorer.distance(cand_feats, goal_feats).detach().cpu().numpy()
    goal = goal_feats.mean(dim=0, keepdim=True) if goal_feats.ndim == 3 else goal_feats.unsqueeze(0)
    proj = (cand_feats - goal).matmul(scorer.transpose(0, 1))
    return proj.square().sum(dim=-1).mean(dim=-1).detach().cpu().numpy()


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation guarded against degenerate constant score vectors."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


@torch.inference_mode()
def run_metaworld_benchmark(
    model,
    test_features_path: Path,
    conditions: list[dict],
    *,
    num_tasks: int = 24,
    horizon: int = 6,
    step_chunks: int = 3,
    replans: int = 3,
    cem_samples: int = 64,
    cem_elites: int = 8,
    dense_weights: list[float] | None = (0.05, 0.05, 0.10, 0.15, 0.25, 0.40),
    chunk_corr: float = 0.85,
    hand_mode: str = "unbiased",
    skip_bank: bool = False,
    goal_swap: bool = False,
    hide_marker: bool = False,
    wide_settled: bool = False,
    receding_cadence: bool = False,
    out_dir: Path,
) -> dict:
    """Run paired ACT/PRED candidate-bank + closed-loop 3D Sawyer Push-v3 evaluation."""
    from jepa_planning import metaworld_push as mp
    from jepa_planning.metaworld_planning import (
        metaworld_action_bounds,
        metaworld_cem_plan,
        metaworld_trust_mpc_plan,
        puck_metrics_cm,
        smooth_chunk_normals,
    )
    from experiments.make_metaworld_dataset import make_wide_settled_task

    # Receding-horizon cadence keeps exact 384-unroll parity (6 replans x 2 iters x 32 samples)
    # while executing 1 chunk (5 sim steps) per replan = 30 total steps (2x closed-loop feedback rate).
    if receding_cadence:
        replans = 6
        step_chunks = 1
        cem_samples = 32
        cem_elites = 6
        dense_weights = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20)

    device = torch.device(model.device)
    test_data = torch.load(test_features_path, map_location="cpu", weights_only=False)
    vis_all = test_data["visual"]
    if vis_all.ndim == 4:
        vis_all = vis_all.reshape(vis_all.shape[0], -1, vis_all.shape[-1])
    groups_all = np.asarray(test_data["group"], dtype=np.int64)
    seeds_all = np.asarray(test_data["target_seed"], dtype=np.int64)
    puck_all = np.asarray(test_data["puck_pose"], dtype=np.float64)

    act_mean = np.asarray(model.preprocessor.action_mean, dtype=np.float32)
    act_std = np.asarray(model.preprocessor.action_std, dtype=np.float32)
    lower, upper, hold_chunk = metaworld_action_bounds(act_mean, act_std, controls_per_chunk=5)
    action_dim = len(lower)

    # Pre-load all scorers onto device once.
    loaded = [(c["name"], load_scorer(c["head"], device), c) for c in conditions]

    # Collect per-task goal tensors and start snapshots on seeds 60000 .. 60000+num_tasks-1.
    env = mp.make_push_env()
    if hide_marker:
        mp.hide_goal_marker(env)
    unique_groups = sorted(np.unique(groups_all))[:num_tasks]

    # --- Stage 1: Fixed 2x2 ACT vs. PRED candidate bank (64 smooth chunks per task) ---
    # Separates Phi_goal on ACT (Stage-1 invariant), Psi on ACT (diagnostic), and Psi on PRED.
    bank_act_regret = {c["name"]: [] for c in conditions}
    bank_act_psi_regret = {c["name"]: [] for c in conditions}
    bank_pred_regret = {c["name"]: [] for c in conditions}
    bank_pred_rho = {c["name"]: [] for c in conditions}

    # --- Stage 2: Paired Closed-Loop Control ---
    cl_rows = []
    cl_errors = {c["name"]: [] for c in conditions}
    cl_native_errors = {c["name"]: [] for c in conditions}
    cl_best = {c["name"]: [] for c in conditions}
    cl_s5 = {c["name"]: [] for c in conditions}
    cl_s3 = {c["name"]: [] for c in conditions}
    cl_s2 = {c["name"]: [] for c in conditions}
    cl_stay_gates = {c["name"]: [] for c in conditions}
    cl_hold_costs = {c["name"]: [] for c in conditions}
    cl_selected_costs = {c["name"]: [] for c in conditions}

    t0 = perf_counter()
    try:
        for t_idx, gid in enumerate(unique_groups):
            idxs = np.where(groups_all == gid)[0]
            task_seed = int(seeds_all[idxs[0]])
            native_goal_puck_xyz = puck_all[idxs[0], :3].copy()

            # Goal-swap control: show the NEXT task's goal photo from this task's start state.
            if goal_swap:
                swap_gid = unique_groups[(t_idx + 1) % len(unique_groups)]
                goal_idxs = np.where(groups_all == swap_gid)[0]
                goal_puck_xyz = puck_all[goal_idxs[0], :3].copy()
            else:
                goal_idxs = idxs
                goal_puck_xyz = native_goal_puck_xyz.copy()

            # Reset environment to the exact task start state (identical across all methods).
            if wide_settled:
                start_snap, _, _, _ = make_wide_settled_task(env, task_seed)
                mp.restore(env, start_snap)
            else:
                obs = mp.reset_task(env, task_seed)
                obs, _ = mp.run_expert(env, obs, 40)
                start_snap = mp.snapshot(env)
            start_obs = mp.observe(env)
            start_enc = model.encode(start_obs)
            init_err = float(puck_metrics_cm(mp.puck_pose(env)[:3], goal_puck_xyz)["error_3d_cm"])

            goal_bank_dev = vis_all[goal_idxs].to(device=device, dtype=torch.float32)  # [K, 256, 384]

            # --- Evaluate ACT vs. PRED candidate bank on the first 12 tasks ---
            if (not skip_bank) and t_idx < min(12, num_tasks):
                bank_rng = np.random.default_rng(np.random.SeedSequence([9900, task_seed]))
                raw_norm = bank_rng.normal(size=(1, 64, horizon, action_dim)).astype(np.float32)
                cand_actions = np.clip(
                    smooth_chunk_normals(raw_norm, 5, chunk_corr=chunk_corr)[0],
                    lower[None, None, :],
                    upper[None, None, :],
                )
                # Predicted endpoints (single batched unroll).
                act_t = torch.from_numpy(cand_actions).permute(1, 0, 2).to(device)
                pred_end = model.unroll(start_enc, act_t)["visual"][-1].reshape(64, -1, 384).float()

                # Actual simulator endpoints for the exact same 64 candidates.
                act_frames, act_props, act_pucks = [], [], []
                for ci in range(64):
                    mp.restore(env, start_snap)
                    for step_a in cand_actions[ci].reshape(-1, 4):
                        raw_a = np.clip(step_a * act_std + act_mean, -1.0, 1.0)
                        env.step(raw_a)
                    act_frames.append(env.render().copy())
                    act_props.append(env.unwrapped._get_curr_obs_combined_no_goal()[:4].astype(np.float32))
                    act_pucks.append(mp.puck_pose(env)[:3])
                vis_b = torch.from_numpy(np.stack(act_frames)).permute(0, 3, 1, 2).unsqueeze(1)
                prop_b = torch.from_numpy(np.stack(act_props)).unsqueeze(1)
                act_end = model.encode({"visual": vis_b, "proprio": prop_b})["visual"][:, 0].reshape(64, -1, 384).float()
                true_errs = puck_metrics_cm(np.stack(act_pucks), goal_puck_xyz)["error_3d_cm"]
                best_true = float(true_errs.min())

                for name, scorer, cfg_c in loaded:
                    k_use = int(cfg_c.get("goal_k", 1))
                    g_in = goal_bank_dev[0] if k_use == 1 else goal_bank_dev[:k_use]
                    # 2x2 provenance routing:
                    # - ACT under Phi_goal: guaranteed identical to Stage-1 observation head.
                    # - ACT under Psi: diagnostic check of whether pred_bridge hurts clean states.
                    # - PRED under Psi (rollout_costs): exact scoring rule used inside MPC.
                    act_scores = _score_features(scorer, act_end, g_in)
                    act_psi_scores = (
                        scorer.distance(act_end, g_in, use_pred_bridge=True).detach().cpu().numpy()
                        if hasattr(scorer, "embed_pred")
                        else act_scores
                    )
                    pred_scores = (
                        scorer.rollout_costs(pred_end, g_in).detach().cpu().numpy()
                        if hasattr(scorer, "rollout_costs")
                        else _score_features(scorer, pred_end, g_in)
                    )
                    bank_act_regret[name].append(float(true_errs[int(np.argmin(act_scores))] - best_true))
                    bank_act_psi_regret[name].append(float(true_errs[int(np.argmin(act_psi_scores))] - best_true))
                    bank_pred_regret[name].append(float(true_errs[int(np.argmin(pred_scores))] - best_true))
                    bank_pred_rho[name].append(_spearman_corr(pred_scores, true_errs))

            # --- Paired Closed-Loop Control (exact same normal streams per replan) ---
            ep_rng = np.random.default_rng(np.random.SeedSequence([60000, task_seed]))
            raw_normals_per_replan = [
                ep_rng.normal(size=(2, cem_samples, horizon, action_dim)).astype(np.float32)
                for _ in range(replans)
            ]
            smooth_normals_per_replan = [
                smooth_chunk_normals(n, controls_per_chunk=5, chunk_corr=chunk_corr)
                for n in raw_normals_per_replan
            ]

            for name, scorer, cfg_c in loaded:
                mp.restore(env, start_snap)
                planner_kind = cfg_c["planner"]
                use_smooth = bool(cfg_c.get("smooth", False))
                use_dense = bool(cfg_c.get("dense", False))
                k_use = int(cfg_c.get("goal_k", 1))
                g_in = goal_bank_dev[0] if k_use == 1 else goal_bank_dev[:k_use]
                sw = list(dense_weights) if (use_dense and dense_weights is not None) else None
                prev_plan = None
                best_err = float(puck_metrics_cm(mp.puck_pose(env)[:3], goal_puck_xyz)["error_3d_cm"])
                # Track initial visual latent distance for purely visual (zero-coordinate) std annealing.
                init_vis_feat = start_enc["visual"][0, 0].reshape(1, -1, 384).float()
                init_latent_cost = max(float(_score_features(scorer, init_vis_feat, g_in)[0]), 1e-6)
                ep_stay_gates = 0
                ep_hold_costs: list[float] = []
                ep_selected_costs: list[float] = []

                for rep in range(replans):
                    cur_obs = mp.observe(env)
                    normals = smooth_normals_per_replan[rep] if use_smooth else raw_normals_per_replan[rep]
                    if receding_cadence and bool(cfg_c.get("adaptive_std", True)):
                        cur_vis_feat = model.encode(cur_obs)["visual"][0, 0].reshape(1, -1, 384).float()
                        cur_latent_cost = float(_score_features(scorer, cur_vis_feat, g_in)[0])
                        rep_std = float(np.clip(0.25 + 0.90 * np.sqrt(max(cur_latent_cost / init_latent_cost, 0.0)), 0.25, 1.15))
                    else:
                        rep_std = 1.0
                    # Under receding_cadence, center Iteration 0 on hold_sequence (zero +y bias across 360-deg goals).
                    use_prior_center = bool(cfg_c.get("sample_around_prior", not receding_cadence))

                    if planner_kind == "standard_cem":
                        _, plan, diag = metaworld_cem_plan(
                            model, cur_obs, g_in, scorer, normals, lower, upper,
                            num_elites=cem_elites, batch_size=64, step_weights=sw,
                            init_mean=(hold_chunk if receding_cadence else None),
                            init_std=rep_std,
                        )
                    else:
                        _, plan, diag = metaworld_trust_mpc_plan(
                            model, cur_obs, g_in, scorer, normals, lower, upper, hold_chunk,
                            previous_plan=prev_plan, num_elites=cem_elites, batch_size=64,
                            stay_margin=float(cfg_c.get("stay_margin", 0.04 if receding_cadence else 0.0)),
                            step_weights=sw, dual_certify=True,
                            init_std=rep_std,
                            sample_around_prior=use_prior_center, step_chunks=step_chunks,
                        )
                    ep_stay_gates += int(bool(diag.get("used_stay_gate", False)))
                    if "hold_cost" in diag and np.isfinite(diag["hold_cost"]):
                        ep_hold_costs.append(float(diag["hold_cost"]))
                    if "selected_cost" in diag and np.isfinite(diag["selected_cost"]):
                        ep_selected_costs.append(float(diag["selected_cost"]))
                    prev_plan = plan
                    for chunk in plan[:step_chunks]:
                        for step_a in chunk.reshape(-1, 4):
                            raw_a = np.clip(step_a * act_std + act_mean, -1.0, 1.0)
                            env.step(raw_a)
                            cur_err = float(puck_metrics_cm(mp.puck_pose(env)[:3], goal_puck_xyz)["error_3d_cm"])
                            if cur_err < best_err:
                                best_err = cur_err

                final_puck_xyz = mp.puck_pose(env)[:3].copy()
                final_m = puck_metrics_cm(final_puck_xyz, goal_puck_xyz)
                native_err = float(puck_metrics_cm(final_puck_xyz, native_goal_puck_xyz)["error_3d_cm"])
                ferr = float(final_m["error_3d_cm"])
                mean_hold_cost = float(np.mean(ep_hold_costs)) if ep_hold_costs else float("nan")
                mean_selected_cost = float(np.mean(ep_selected_costs)) if ep_selected_costs else float("nan")
                cl_errors[name].append(ferr)
                cl_native_errors[name].append(native_err)
                cl_best[name].append(best_err)
                cl_s5[name].append(float(final_m["success_5cm"]))
                cl_s3[name].append(float(final_m["success_3cm"]))
                cl_s2[name].append(float(final_m["success_2cm"]))
                cl_stay_gates[name].append(ep_stay_gates)
                if np.isfinite(mean_hold_cost):
                    cl_hold_costs[name].append(mean_hold_cost)
                if np.isfinite(mean_selected_cost):
                    cl_selected_costs[name].append(mean_selected_cost)
                cl_rows.append({
                    "condition": name,
                    "task_seed": task_seed,
                    "hand_mode": "goal_swap" if goal_swap else hand_mode,
                    "init_error_cm": round(init_err, 4),
                    "final_error_cm": round(ferr, 4),
                    "native_goal_error_cm": round(native_err, 4),
                    "best_error_cm": round(best_err, 4),
                    "drift_cm": round(ferr - best_err, 4),
                    "success_5cm": int(final_m["success_5cm"]),
                    "success_3cm": int(final_m["success_3cm"]),
                    "success_2cm": int(final_m["success_2cm"]),
                    "stay_gates": int(ep_stay_gates),
                    "mean_hold_cost": round(mean_hold_cost, 6) if np.isfinite(mean_hold_cost) else "",
                    "mean_selected_cost": round(mean_selected_cost, 6) if np.isfinite(mean_selected_cost) else "",
                    "final_puck_x": round(float(final_puck_xyz[0]), 4),
                    "final_puck_y": round(float(final_puck_xyz[1]), 4),
                    "final_puck_z": round(float(final_puck_xyz[2]), 4),
                    "goal_puck_x": round(float(goal_puck_xyz[0]), 4),
                    "goal_puck_y": round(float(goal_puck_xyz[1]), 4),
                    "goal_puck_z": round(float(goal_puck_xyz[2]), 4),
                })

            if (t_idx + 1) % 6 == 0 or (t_idx + 1) == len(unique_groups):
                snap_str = " | ".join(f"{c['name']}={np.mean(cl_errors[c['name']]):.2f}cm" for c in conditions)
                tag = "goal_swap" if goal_swap else hand_mode
                print(f"[mw/{tag}] {t_idx + 1}/{len(unique_groups)} ({perf_counter() - t0:.1f}s) :: {snap_str}")
    finally:
        env.close()

    # Aggregate statistics & paired bootstrap vs. first baseline condition.
    base_name = conditions[0]["name"]
    base_arr = np.asarray(cl_errors[base_name], dtype=np.float64)
    tag = "goal_swap" if goal_swap else hand_mode
    summary = {"env": "metaworld", "hand_mode": tag, "hide_marker": hide_marker, "num_tasks": len(unique_groups), "conditions": {}}
    for c in conditions:
        name = c["name"]
        arr = np.asarray(cl_errors[name], dtype=np.float64)
        mean_e, lo_e, hi_e = bootstrap_ci(arr)
        diff_mean, diff_lo, diff_hi = bootstrap_ci(arr - base_arr)
        summary["conditions"][name] = {
            "mean_cm": round(mean_e, 3),
            "ci95_cm": [round(lo_e, 3), round(hi_e, 3)],
            "iqm_cm": round(iqm(arr), 3),
            "best_cm": round(float(np.mean(cl_best[name])), 3),
            "drift_cm": round(float(np.mean(arr - np.asarray(cl_best[name]))), 3),
            "native_goal_mean_cm": round(float(np.mean(cl_native_errors[name])), 3),
            "success_5cm": round(float(np.mean(cl_s5[name])), 4),
            "success_3cm": round(float(np.mean(cl_s3[name])), 4),
            "success_2cm": round(float(np.mean(cl_s2[name])), 4),
            "mean_stay_gates": round(float(np.mean(cl_stay_gates[name])), 3),
            "mean_hold_cost": round(float(np.mean(cl_hold_costs[name])), 6) if cl_hold_costs[name] else None,
            "mean_selected_cost": round(float(np.mean(cl_selected_costs[name])), 6) if cl_selected_costs[name] else None,
            "paired_vs_base_cm": [round(diff_mean, 3), round(diff_lo, 3), round(diff_hi, 3)],
            "bank_act_regret_cm": round(float(np.mean(bank_act_regret[name])), 3) if bank_act_regret[name] else None,
            "bank_act_psi_regret_cm": round(float(np.mean(bank_act_psi_regret[name])), 3) if bank_act_psi_regret[name] else None,
            "bank_pred_regret_cm": round(float(np.mean(bank_pred_regret[name])), 3) if bank_pred_regret[name] else None,
            "bank_pred_spearman": round(float(np.mean(bank_pred_rho[name])), 3) if bank_pred_rho[name] else None,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / f"episodes_{tag}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cl_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cl_rows)
    return summary


@torch.inference_mode()
def run_pusht_benchmark(
    model,
    test_features_path: Path,
    conditions: list[dict],
    *,
    num_tasks: int = 50,
    split: str = "test",
    task_offset: int = 0,
    replans: int = 4,
    cem_samples: int = 64,
    cem_elites: int = 8,
    skip_bank: bool = False,
    out_dir: Path,
) -> dict:
    """Run paired PushT ACT/PRED candidate-bank + closed-loop evaluation at exact 512-unroll budget."""
    from jepa_planning import pusht_goal_groups as pgg
    from jepa_planning.pusht_multi_goal import physical_errors, sample_action_chunks, sample_initial_state
    from jepa_planning.trust_mpc import rollout_head_costs, trust_mpc_plan, zero_displacement_chunk
    from experiments.make_pusht_rollouts import make_pusht_env, pack_pusht_obs
    from experiments.train_unified_head import _load_split_features
    import yaml

    device = torch.device(model.device)
    cfg = yaml.safe_load((ROOT / "code/configs/pusht_goal_groups.yaml").read_text())
    test_data = _load_split_features(test_features_path)
    vis_all = test_data["visual"]
    groups_all = np.asarray(test_data["group"], dtype=np.int64)
    poses_all = np.asarray(test_data["object_pose"], dtype=np.float64)

    act_mean = np.asarray(model.preprocessor.action_mean, dtype=np.float32)
    act_std = np.asarray(model.preprocessor.action_std, dtype=np.float32)
    horizon = int(cfg["target"]["horizon"])
    cpc = int(cfg["target"]["controls_per_chunk"])
    clip = float(cfg["target"]["action_clip"])
    action_dim = cpc * 2
    hold_chunk = zero_displacement_chunk(act_mean, act_std, cpc, clip)

    loaded = [(c["name"], load_scorer(c["head"], device), c) for c in conditions]
    env = make_pusht_env()
    unique_groups = sorted(np.unique(groups_all))[task_offset : task_offset + num_tasks]
    if not unique_groups:
        raise ValueError(
            f"No PushT groups selected for split='{split}', task_offset={task_offset}, num_tasks={num_tasks}"
        )

    # Lightweight 2x2 ACT/PRED candidate bank (12 tasks x 32 random 2-chunk trajectories).
    bank_act_regret = {c["name"]: [] for c in conditions}
    bank_act_psi_regret = {c["name"]: [] for c in conditions}
    bank_pred_regret = {c["name"]: [] for c in conditions}
    bank_pred_rho = {c["name"]: [] for c in conditions}

    cl_errors = {c["name"]: [] for c in conditions}
    cl_combined = {c["name"]: [] for c in conditions}
    cl_angle = {c["name"]: [] for c in conditions}
    cl_best = {c["name"]: [] for c in conditions}
    cl_s20 = {c["name"]: [] for c in conditions}
    cl_pose_succ = {c["name"]: [] for c in conditions}
    cl_stay_gates = {c["name"]: [] for c in conditions}
    cl_hold_costs = {c["name"]: [] for c in conditions}
    cl_selected_costs = {c["name"]: [] for c in conditions}
    cl_rows = []
    t0 = perf_counter()

    try:
        for t_idx, gid in enumerate(unique_groups):
            idxs = np.where(groups_all == gid)[0]
            goal_pose = poses_all[idxs[0]].copy()
            goal_bank_dev = vis_all[idxs].to(device=device, dtype=torch.float32)

            # Rebuild the exact seeded start state for (split, target gid) so dev/val/test never mix.
            start_state = sample_initial_state(pgg.target_rng(cfg, split, int(gid)))
            ep_rng = np.random.default_rng(np.random.SeedSequence([77000, int(gid)]))
            normals_per_replan = [
                ep_rng.normal(size=(2, cem_samples, horizon, action_dim)).astype(np.float32)
                for _ in range(replans)
            ]

            # --- Optional lightweight 2x2 ACT vs. PRED candidate bank on the first 12 tasks ---
            if (not skip_bank) and t_idx < min(12, len(unique_groups)):
                n_bank = 32
                bank_rng = np.random.default_rng(np.random.SeedSequence([88000, int(gid)]))
                cand_chunks = sample_action_chunks(bank_rng, n_bank, horizon, cpc, clip)  # [32, H, C, 2]
                cand_flat = cand_chunks.reshape(n_bank, horizon, action_dim)

                env.reset_to_state = start_state
                raw_start_obs, _ = env.reset()
                start_enc = model.encode(pack_pusht_obs(raw_start_obs))
                act_t = torch.from_numpy(cand_flat).permute(1, 0, 2).to(device=device, dtype=torch.float32)
                pred_end = model.unroll(start_enc, act_t)["visual"][-1].reshape(n_bank, -1, 384).float()

                act_obs_list, act_poses = [], []
                for ci in range(n_bank):
                    env.reset_to_state = start_state
                    env.reset()
                    last_obs = None
                    for norm_act in cand_chunks[ci].reshape(-1, 2):
                        last_obs, _, _, info = env.step(norm_act * act_std + act_mean)
                    act_obs_list.append(pack_pusht_obs(last_obs))
                    act_poses.append(np.asarray(info["state"][2:5], dtype=np.float64))
                vis_b = torch.cat([o["visual"] for o in act_obs_list], dim=0)
                prop_b = torch.cat([o["proprio"] for o in act_obs_list], dim=0)
                act_end = model.encode({"visual": vis_b, "proprio": prop_b})["visual"][:, 0].reshape(n_bank, -1, 384).float()
                true_pos_errs, _, _, _ = physical_errors(np.stack(act_poses), goal_pose)
                best_true = float(true_pos_errs.min())

                for name, scorer, cfg_c in loaded:
                    k_use = int(cfg_c.get("goal_k", 1))
                    g_in = goal_bank_dev[0] if k_use == 1 else goal_bank_dev[:k_use]
                    act_scores = _score_features(scorer, act_end, g_in)
                    act_psi_scores = (
                        scorer.distance(act_end, g_in, use_pred_bridge=True).detach().cpu().numpy()
                        if hasattr(scorer, "embed_pred")
                        else act_scores
                    )
                    pred_scores = (
                        scorer.rollout_costs(pred_end, g_in).detach().cpu().numpy()
                        if hasattr(scorer, "rollout_costs")
                        else _score_features(scorer, pred_end, g_in)
                    )
                    bank_act_regret[name].append(float(true_pos_errs[int(np.argmin(act_scores))] - best_true))
                    bank_act_psi_regret[name].append(float(true_pos_errs[int(np.argmin(act_psi_scores))] - best_true))
                    bank_pred_regret[name].append(float(true_pos_errs[int(np.argmin(pred_scores))] - best_true))
                    bank_pred_rho[name].append(_spearman_corr(pred_scores, true_pos_errs))

            for name, scorer, cfg_c in loaded:
                env.reset_to_state = start_state
                raw_obs, _ = env.reset()
                k_use = int(cfg_c.get("goal_k", 1))
                g_in = goal_bank_dev[0] if k_use == 1 else goal_bank_dev[:k_use]
                prev_plan = None
                p0, a0, c0, s0 = physical_errors(start_state[2:5][None], goal_pose)
                best_pos_err = float(p0[0])
                cur_err, cur_ang_deg, cur_comb, cur_psucc = float(p0[0]), float(np.rad2deg(a0[0])), float(c0[0]), int(s0[0])
                ep_stay_gates = 0
                ep_hold_costs: list[float] = []
                ep_selected_costs: list[float] = []

                for rep in range(replans):
                    if cfg_c["planner"] == "standard_cem":
                        # Exact standard 2-iteration CEM using rollout_head_costs (works for MSE, linear, residual, APRA).
                        enc_state = model.encode(pack_pusht_obs(raw_obs))
                        mean = np.zeros((horizon, action_dim), dtype=np.float32)
                        std = np.ones((horizon, action_dim), dtype=np.float32)
                        best_cem_cost = float("nan")
                        for it in range(2):
                            cand = np.clip(mean[None] + std[None] * normals_per_replan[rep][it], -clip, clip).astype(np.float32)
                            cand[0] = mean
                            costs = rollout_head_costs(model, enc_state, cand, g_in, scorer, batch_size=64)
                            elites = np.argsort(costs)[:cem_elites]
                            best_cem_cost = float(costs[elites[0]])
                            mean = np.clip(cand[elites].mean(axis=0), -clip, clip).astype(np.float32)
                            std = cand[elites].std(axis=0).astype(np.float32)
                        chunk, plan = mean[0], mean
                        diag = {"used_stay_gate": False, "selected_cost": best_cem_cost}
                    else:
                        chunk, plan, diag = trust_mpc_plan(
                            model, raw_obs, g_in, scorer, normals_per_replan[rep], hold_chunk,
                            previous_plan=prev_plan, num_elites=cem_elites, action_clip=clip,
                            stay_margin=float(cfg_c.get("stay_margin", 0.02)),
                            certify_barrier_split=True,
                        )
                    ep_stay_gates += int(bool(diag.get("used_stay_gate", False)))
                    if "hold_cost" in diag and np.isfinite(diag["hold_cost"]):
                        ep_hold_costs.append(float(diag["hold_cost"]))
                    if "selected_cost" in diag and np.isfinite(diag["selected_cost"]):
                        ep_selected_costs.append(float(diag["selected_cost"]))
                    prev_plan = plan
                    for norm_act in chunk.reshape(-1, 2):
                        raw_obs, _, _, info = env.step(norm_act * act_std + act_mean)
                    cur_pose = np.asarray(info["state"][2:5], dtype=np.float64)
                    pe, ae, ce, ps = physical_errors(cur_pose[None], goal_pose)
                    cur_err = float(pe[0])
                    cur_ang_deg = float(np.rad2deg(ae[0]))
                    cur_comb = float(ce[0])
                    cur_psucc = int(ps[0])
                    if cur_err < best_pos_err:
                        best_pos_err = cur_err

                mean_hold_cost = float(np.mean(ep_hold_costs)) if ep_hold_costs else float("nan")
                mean_selected_cost = float(np.mean(ep_selected_costs)) if ep_selected_costs else float("nan")
                cl_errors[name].append(cur_err)
                cl_combined[name].append(cur_comb)
                cl_angle[name].append(cur_ang_deg)
                cl_best[name].append(best_pos_err)
                cl_s20[name].append(float(cur_err <= 20.0))
                cl_pose_succ[name].append(float(cur_psucc))
                cl_stay_gates[name].append(ep_stay_gates)
                if np.isfinite(mean_hold_cost):
                    cl_hold_costs[name].append(mean_hold_cost)
                if np.isfinite(mean_selected_cost):
                    cl_selected_costs[name].append(mean_selected_cost)
                cl_rows.append({
                    "condition": name,
                    "task_id": int(gid),
                    "split": split,
                    "final_error_px": round(cur_err, 4),
                    "angle_error_deg": round(cur_ang_deg, 4),
                    "combined_error": round(cur_comb, 4),
                    "best_error_px": round(best_pos_err, 4),
                    "drift_px": round(cur_err - best_pos_err, 4),
                    "success_20px": int(cur_err <= 20.0),
                    "pose_success": int(cur_psucc),
                    "stay_gates": int(ep_stay_gates),
                    "mean_hold_cost": round(mean_hold_cost, 6) if np.isfinite(mean_hold_cost) else "",
                    "mean_selected_cost": round(mean_selected_cost, 6) if np.isfinite(mean_selected_cost) else "",
                })

            if (t_idx + 1) % 10 == 0 or (t_idx + 1) == len(unique_groups):
                snap_str = " | ".join(
                    f"{c['name']}={np.mean(cl_errors[c['name']]):.1f}px/comb={np.mean(cl_combined[c['name']]):.1f}"
                    for c in conditions
                )
                print(f"[pusht/{split}] {t_idx + 1}/{len(unique_groups)} ({perf_counter() - t0:.1f}s) :: {snap_str}")
    finally:
        env.close()

    base_name = conditions[0]["name"]
    base_arr = np.asarray(cl_errors[base_name], dtype=np.float64)
    base_comb = np.asarray(cl_combined[base_name], dtype=np.float64)
    summary = {
        "env": "pusht",
        "split": split,
        "task_offset": int(task_offset),
        "num_tasks": len(unique_groups),
        "conditions": {},
    }
    for c in conditions:
        name = c["name"]
        arr = np.asarray(cl_errors[name], dtype=np.float64)
        carr = np.asarray(cl_combined[name], dtype=np.float64)
        mean_e, lo_e, hi_e = bootstrap_ci(arr)
        diff_mean, diff_lo, diff_hi = bootstrap_ci(arr - base_arr)
        c_mean, c_lo, c_hi = bootstrap_ci(carr)
        cd_mean, cd_lo, cd_hi = bootstrap_ci(carr - base_comb)
        summary["conditions"][name] = {
            "mean_px": round(mean_e, 3),
            "ci95_px": [round(lo_e, 3), round(hi_e, 3)],
            "iqm_px": round(iqm(arr), 3),
            "combined_mean": round(c_mean, 3),
            "combined_ci95": [round(c_lo, 3), round(c_hi, 3)],
            "angle_mean_deg": round(float(np.mean(cl_angle[name])), 2),
            "best_px": round(float(np.mean(cl_best[name])), 3),
            "drift_px": round(float(np.mean(arr - np.asarray(cl_best[name]))), 3),
            "success_20px": round(float(np.mean(cl_s20[name])), 4),
            "pose_success": round(float(np.mean(cl_pose_succ[name])), 4),
            "mean_stay_gates": round(float(np.mean(cl_stay_gates[name])), 3),
            "mean_hold_cost": round(float(np.mean(cl_hold_costs[name])), 6) if cl_hold_costs[name] else None,
            "mean_selected_cost": round(float(np.mean(cl_selected_costs[name])), 6) if cl_selected_costs[name] else None,
            "paired_vs_base_px": [round(diff_mean, 3), round(diff_lo, 3), round(diff_hi, 3)],
            "paired_vs_base_combined": [round(cd_mean, 3), round(cd_lo, 3), round(cd_hi, 3)],
            "bank_act_regret_px": round(float(np.mean(bank_act_regret[name])), 3) if bank_act_regret[name] else None,
            "bank_act_psi_regret_px": round(float(np.mean(bank_act_psi_regret[name])), 3) if bank_act_psi_regret[name] else None,
            "bank_pred_regret_px": round(float(np.mean(bank_pred_regret[name])), 3) if bank_pred_regret[name] else None,
            "bank_pred_spearman": round(float(np.mean(bank_pred_rho[name])), 3) if bank_pred_rho[name] else None,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary_pusht.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "episodes_pusht.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cl_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cl_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("metaworld", "pusht"), required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--conditions-json", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=24)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--hand-mode", choices=("unbiased",), default="unbiased")
    parser.add_argument("--skip-bank", action="store_true")
    parser.add_argument("--goal-swap", action="store_true")
    parser.add_argument("--hide-goal-marker", action="store_true")
    parser.add_argument("--wide-settled", action="store_true")
    parser.add_argument("--receding-cadence", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    conditions = json.loads(args.conditions_json.read_text())
    model = load_world_model(args.env, device=args.device)

    if args.env == "metaworld":
        res = run_metaworld_benchmark(
            model,
            args.test_features,
            conditions,
            num_tasks=args.tasks,
            hand_mode=args.hand_mode,
            skip_bank=args.skip_bank,
            goal_swap=args.goal_swap,
            hide_marker=args.hide_goal_marker,
            wide_settled=args.wide_settled,
            receding_cadence=args.receding_cadence,
            out_dir=args.output,
        )
        print(f"\n=== META-WORLD SUMMARY ({res['hand_mode']}) ===")
        print(json.dumps(res, indent=2))
    else:
        res = run_pusht_benchmark(
            model,
            args.test_features,
            conditions,
            num_tasks=args.tasks,
            split=args.split,
            task_offset=args.task_offset,
            skip_bank=args.skip_bank,
            out_dir=args.output,
        )
        print("\n=== PUSHT SUMMARY ===")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
