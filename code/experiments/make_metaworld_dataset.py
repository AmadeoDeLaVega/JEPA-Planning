#!/usr/bin/env python3
"""Build compact fp16 Meta-World Push-v3 goal-group and predictor-rollout datasets.

Why this script replaces multi-GB raw image dumps for Meta-World training:
1. Uses ``move_hand_to_xy_keep_puck`` (absolute mocap positioning) so distractor hands
   genuinely span the entire tabletop ``[-0.20, 0.20] x [0.58, 0.86] m`` instead of
   clustering near ``y = 0.85 m`` due to kinematic saturation lag.
2. Samples training puck targets across the full push path (``make_workspace_target``)
   so spatial keypoints see objects everywhere trajectories travel, while keeping ``val``
   and ``test`` targets 100% identical to the locked benchmark construction (``t = 70``).
3. Encodes frames directly into compact ``fp16`` DINO-WM features (~196 KB per photo)
   so all splits + predictor-aligned rollout pairs fit in ~620 MB total disk space.
4. Builds predictor-aligned training groups ``[z_pred, z_act, g_clean1, g_clean2]``:
   each group rolls out a realistic 6-chunk action sequence through both MuJoCo and the
   frozen ViTPredictor, then renders two clean relocated-hand photos of the exact final
   puck pose. Zero privileged object coordinates are ever passed to the goal head.

Usage:
  MUJOCO_GL=glfw .venv/bin/python code/experiments/make_metaworld_dataset.py --device mps
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from jepa_planning import ROOT  # noqa: E402
from jepa_planning import goal_groups as gg  # noqa: E402
from jepa_planning import metaworld_push as mp  # noqa: E402
from jepa_planning.metaworld_planning import render_puck_sensitivity_pairs  # noqa: E402
from jepa_planning.model import load_world_model  # noqa: E402


@torch.inference_mode()
def encode_frames_fp16(model, frames: list[np.ndarray], proprios: list[np.ndarray], batch_size: int = 32) -> torch.Tensor:
    """Encode RGB frames [N, 224, 224, 3] and proprio [N, 4] into fp16 visual features [N, 256, 384]."""
    chunks = []
    for start in range(0, len(frames), batch_size):
        vis_np = np.stack(frames[start : start + batch_size])  # [B, H, W, 3]
        prop_np = np.stack(proprios[start : start + batch_size]).astype(np.float32)  # [B, 4]
        vis = torch.from_numpy(vis_np).permute(0, 3, 1, 2).unsqueeze(1)  # [B, 1, 3, H, W]
        prop = torch.from_numpy(prop_np).unsqueeze(1)  # [B, 1, 4]
        encoded = model.encode({"visual": vis, "proprio": prop})["visual"]
        # Squeeze time axis and flatten spatial grid if needed -> [B, 256, 384] fp16.
        feat = encoded[:, 0].reshape(len(vis_np), -1, encoded.shape[-1]).to(dtype=torch.float16).cpu()
        chunks.append(feat)
    return torch.cat(chunks, dim=0)


def build_static_split(
    env,
    model,
    cfg: dict,
    split: str,
    out_dir: Path,
    *,
    full_workspace: bool = False,
    with_sensitivity: bool = False,
    sensitivity_shifts: list[float] = (0.02, 0.05, 0.10, 0.15),
    save_sample_images: bool = False,
) -> dict:
    """Render and encode one split (train, val, or test) directly into compact fp16 features.pt."""
    bank = gg.hand_bank(cfg)[split]
    needed = cfg["hands_per_target"][split]
    seeds = gg.target_seeds(cfg, split)
    ws_rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 77, len(seeds)]))

    frames, proprios = [], []
    groups, slots, target_seeds, hand_indices, hand_positions, puck_poses = [], [], [], [], [], []
    sens_frames, sens_proprios = [], []
    sens_groups, sens_seeds, sens_amounts, sens_shifts, sens_hands, sens_pucks = [], [], [], [], [], []
    rejected, short = Counter(), []

    t0 = perf_counter()
    for group_idx, seed in enumerate(seeds):
        if full_workspace and split == "train":
            goal_snap, goal_pose = gg.make_workspace_target(env, int(seed), cfg, ws_rng)
        else:
            goal_snap, goal_pose = gg.make_target(env, int(seed), cfg)

        order = gg.hand_order(cfg, int(seed), len(bank))
        photos, reasons = gg.render_group(
            env, goal_snap, goal_pose, bank, order, needed, cfg, direct_mocap=True
        )
        rejected.update(reasons)
        if len(photos) < needed:
            short.append({"target_seed": int(seed), "accepted": len(photos)})

        for slot_idx, photo in enumerate(photos):
            frames.append(photo["frame"])
            proprios.append(photo["proprio"])
            groups.append(group_idx)
            slots.append(slot_idx)
            target_seeds.append(int(seed))
            hand_indices.append(photo["hand_bank_index"])
            hand_positions.append(photo["hand_pos"])
            puck_poses.append(goal_pose)

        # Optionally render puck-shift sensitivity pairs at a fixed arm pose (val/test).
        if with_sensitivity and photos:
            ref_xy = bank[photos[0]["hand_bank_index"]]
            mp.restore(env, goal_snap)
            mp.move_hand_to_xy_keep_puck(env, ref_xy)
            u = env.unwrapped
            base_qpos = u.data.qpos.copy()
            base_qvel = u.data.qvel.copy()
            for shift in sensitivity_shifts:
                qpos = base_qpos.copy()
                qvel = base_qvel.copy()
                qpos[9] += float(shift)
                qvel[9:15] = 0.0
                u.set_state(qpos, qvel)
                sens_frames.append(env.render().copy())
                sens_proprios.append(u._get_curr_obs_combined_no_goal()[:4].astype(np.float32))
                sens_groups.append(group_idx)
                sens_seeds.append(int(seed))
                sens_amounts.append(round(float(shift) * 100.0, 4))
                sens_shifts.append(float(shift))
                sens_hands.append(mp.hand_pos(env))
                sens_pucks.append(mp.puck_pose(env))

    visual_features = encode_frames_fp16(model, frames, proprios)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "visual": visual_features,
        "group": torch.tensor(groups, dtype=torch.long),
        "slot": torch.tensor(slots, dtype=torch.long),
        "target_seed": torch.tensor(target_seeds, dtype=torch.long),
        "hand_bank_index": torch.tensor(hand_indices, dtype=torch.long),
        "hand_pos": torch.tensor(np.stack(hand_positions), dtype=torch.float32),
        "puck_pose": torch.tensor(np.stack(puck_poses), dtype=torch.float32),
    }

    if sens_frames:
        payload["sensitivity_visual"] = encode_frames_fp16(model, sens_frames, sens_proprios)
        payload["sensitivity_group"] = torch.tensor(sens_groups, dtype=torch.long)
        payload["sensitivity_target_seed"] = torch.tensor(sens_seeds, dtype=torch.long)
        payload["sensitivity_kind"] = ["shift_cm"] * len(sens_frames)
        payload["sensitivity_amount"] = torch.tensor(sens_amounts, dtype=torch.float32)
        payload["sensitivity_shifts_m"] = torch.tensor(sens_shifts, dtype=torch.float32)

    torch.save(payload, out_dir / "features.pt")
    np.save(out_dir / "hand_bank.npy", bank)

    # Save a lightweight sample of compressed PNG/uint8 frames for visualization only (optional).
    if save_sample_images and frames:
        keep = min(len(frames), 48)
        np.savez_compressed(
            out_dir / "sample_images.npz",
            visual=np.stack(frames[:keep]),
            group=np.array(groups[:keep]),
            target_seed=np.array(target_seeds[:keep]),
            hand_pos=np.stack(hand_positions[:keep]),
            puck_pose=np.stack(puck_poses[:keep]),
        )

    elapsed = perf_counter() - t0
    tried = len(frames) + sum(rejected.values())
    summary = {
        "split": split,
        "num_targets": int(len(seeds)),
        "num_images": int(len(frames)),
        "num_sensitivity_images": int(len(sens_frames)),
        "acceptance_rate": float(len(frames) / max(tried, 1)),
        "rejected": dict(rejected),
        "targets_short": len(short),
        "seconds": round(elapsed, 2),
        "size_mb": round((out_dir / "features.pt").stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[static/{split}] {json.dumps(summary)}")
    return summary


@torch.inference_mode()
def build_predictor_rollout_bank(
    env,
    model,
    cfg: dict,
    out_path: Path,
    *,
    num_rollouts: int = 384,
    horizon: int = 6,
    controls_per_chunk: int = 5,
    seed: int = 1234,
) -> dict:
    """Build predictor-aligned training tuples ``[z_pred, z_act, g_clean1, g_clean2]`` in fp16.

    Each rollout starts from a training seed (never touching val/test seeds!), runs a realistic
    6-chunk pushing action sequence (mix of noisy expert push & random chunks) through BOTH:
      1) the frozen DINO-WM ``model.unroll`` -> predicted latent ``z_pred`` (blurry + occluded),
      2) MuJoCo physics -> actual final frame ``z_act`` + two clean relocated-hand photos
         ``g_clean1, g_clean2`` showing the exact same final puck pose with different arm poses.

    Training the goal head to pull ``z_pred`` toward ``g_clean1/g_clean2`` directly closes
    the ACT -> PRED rollout diffusion & grasp-occlusion gap without using any coordinates.
    """
    from metaworld.policies import SawyerPushV3Policy

    rng = np.random.default_rng(seed)
    bank = gg.hand_bank(cfg)["train"]
    train_start_seed = int(cfg["first_seed"]["train"])
    policy = SawyerPushV3Policy()

    act_mean = np.asarray(model.preprocessor.action_mean, dtype=np.float32)
    act_std = np.asarray(model.preprocessor.action_std, dtype=np.float32)
    device = torch.device(model.device)

    z_pred_list, z_act_list, g1_list, g2_list, puck_xy_list = [], [], [], [], []
    t0 = perf_counter()

    for idx in range(num_rollouts):
        # Strictly stay inside the training seed range (100000..109999), never val (200000+) or test (60000+).
        task_seed = train_start_seed + 1000 + idx
        obs = mp.reset_task(env, task_seed)
        warmup = int(rng.integers(20, 48))
        obs, _ = mp.run_expert(env, obs, warmup)

        # Encode start state for the frozen world model.
        start_obs = mp.observe(env)
        encoded_start = model.encode(start_obs)

        # Generate a realistic 6-chunk (30-step) action sequence:
        # 55% noisy expert push (keeps grasp + pushes puck), 45% smooth random chunk exploration.
        use_noisy_expert = rng.random() < 0.55
        noise_scale = float(rng.uniform(0.05, 0.35)) if use_noisy_expert else 1.0
        raw_chunks = []
        norm_chunks = []
        for _ in range(horizon):
            chunk_raw = []
            chunk_norm = []
            if not use_noisy_expert:
                # Smooth chunk-level direction so random trajectories move coherently.
                chunk_dir = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            for _ in range(controls_per_chunk):
                if use_noisy_expert:
                    base_act = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)
                    raw_act = np.clip(base_act + rng.normal(0.0, noise_scale, size=4), -1.0, 1.0).astype(np.float32)
                else:
                    raw_act = np.clip(chunk_dir + rng.normal(0.0, 0.15, size=4), -1.0, 1.0).astype(np.float32)
                obs, *_ = env.step(raw_act)
                chunk_raw.append(raw_act)
                chunk_norm.append((raw_act - act_mean) / act_std)
            raw_chunks.append(np.concatenate(chunk_raw))
            norm_chunks.append(np.concatenate(chunk_norm))

        # 1) Frozen world-model predicted endpoint z_pred [256, 384] fp16.
        action_seq = torch.from_numpy(np.stack(norm_chunks)).unsqueeze(1).to(device=device, dtype=torch.float32)  # [H, 1, 20]
        pred_vis = model.unroll(encoded_start, action_seq)["visual"][-1, 0]  # [256, 384]
        z_pred = pred_vis.reshape(-1, pred_vis.shape[-1]).to(dtype=torch.float16).cpu()

        # 2) Actual simulator endpoint z_act + two clean relocated-hand goal photos of the exact final puck pose.
        end_snap = mp.snapshot(env)
        end_puck = mp.puck_pose(env)
        act_frame = env.render().copy()
        act_prop = env.unwrapped._get_curr_obs_combined_no_goal()[:4].astype(np.float32)

        order = rng.permutation(len(bank))
        clean_photos, _ = gg.render_group(
            env, end_snap, end_puck, bank, order, needed=2, cfg=cfg, direct_mocap=True
        )
        if len(clean_photos) < 2:
            continue

        encoded_three = encode_frames_fp16(
            model,
            [act_frame, clean_photos[0]["frame"], clean_photos[1]["frame"]],
            [act_prop, clean_photos[0]["proprio"], clean_photos[1]["proprio"]],
            batch_size=3,
        )
        z_pred_list.append(z_pred)
        z_act_list.append(encoded_three[0])
        g1_list.append(encoded_three[1])
        g2_list.append(encoded_three[2])
        puck_xy_list.append(end_puck[:2].astype(np.float32))

        if (idx + 1) % 64 == 0:
            print(f"[pred_rollouts] {idx + 1}/{num_rollouts} ({len(z_pred_list)} accepted, {perf_counter() - t0:.1f}s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Shape: [N, 4, 256, 384] fp16 -> view 0=z_pred, 1=z_act, 2=g_clean1, 3=g_clean2
    views = torch.stack(
        [torch.stack(z_pred_list), torch.stack(z_act_list), torch.stack(g1_list), torch.stack(g2_list)],
        dim=1,
    )
    payload = {
        "views": views,
        "view_names": ["z_pred", "z_act", "g_clean1", "g_clean2"],
        "puck_xy": torch.tensor(np.stack(puck_xy_list), dtype=torch.float32),
        "horizon": horizon,
    }
    torch.save(payload, out_path)
    summary = {
        "num_groups": int(views.shape[0]),
        "shape": list(views.shape),
        "seconds": round(perf_counter() - t0, 2),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }
    (out_path.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[pred_rollouts] Saved {out_path}: {json.dumps(summary)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "code/configs/metaworld_goal_groups_calibrated.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/metaworld_goal_groups_v2")
    parser.add_argument("--rollout-out", type=Path, default=ROOT / "results/metaworld_pred_rollouts/train.pt")
    parser.add_argument("--train-targets", type=int, default=256)
    parser.add_argument("--val-targets", type=int, default=24)
    parser.add_argument("--test-targets", type=int, default=50)
    parser.add_argument("--num-rollouts", type=int, default=384)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--skip-rollouts", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["num_targets"]["train"] = int(args.train_targets)
    cfg["num_targets"]["val"] = int(args.val_targets)
    cfg["num_targets"]["test"] = int(args.test_targets)
    gg.validate_config(cfg)

    model = load_world_model("metaworld", device=args.device)
    env = mp.make_push_env()
    try:
        if not args.skip_static:
            build_static_split(env, model, cfg, "train", args.output_root / "train", full_workspace=True)
            build_static_split(env, model, cfg, "val", args.output_root / "val", with_sensitivity=True, save_sample_images=True)
            build_static_split(env, model, cfg, "test", args.output_root / "test", with_sensitivity=True, save_sample_images=True)
        if not args.skip_rollouts:
            build_predictor_rollout_bank(env, model, cfg, args.rollout_out, num_rollouts=args.num_rollouts)
    finally:
        env.close()


if __name__ == "__main__":
    main()
