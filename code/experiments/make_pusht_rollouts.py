#!/usr/bin/env python3
"""Build a compact fp16 PushT predictor-rollout training bank [z_pred, z_act, g1, g2].

Why this helps PushT:
- Static goal groups teach the head to ignore the blue agent disc on crisp simulator renders.
- Pairing 2-chunk ViTPredictor rollout endpoints ``z_pred`` directly with relocated-agent
  renders ``g_clean1, g_clean2`` of the same final T-block pose teaches the head to stay
  accurate even on blurry world-model predictions where the agent is touching the T.
- Uses ONLY the training agent bank and fresh training start states (never touching val/test).
- Stores compact fp16 features (~400 MB for 512 rollout groups).

Usage:
  .venv/bin/python code/experiments/make_pusht_rollouts.py --num-rollouts 512 --device mps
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
import yaml  # noqa: E402

import os
from jepa_planning import ROOT  # noqa: E402
from jepa_planning import pusht_goal_groups as pgg  # noqa: E402
from jepa_planning.model import load_world_model  # noqa: E402
from jepa_planning.pusht_multi_goal import (  # noqa: E402
    sample_action_chunks,
    sample_initial_state,
)


def make_pusht_env():
    """PushT environment matching the frozen DINO-WM checkpoint configuration."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv

    env = PushTEnv(render_size=224, with_target=True, with_velocity=True)
    env.seed(0)
    return env


def pack_pusht_obs(raw_obs: dict) -> dict[str, torch.Tensor]:
    """Convert raw PushT env obs dict into [1, 1, ...] tensors for model.encode."""
    return {
        "visual": torch.from_numpy(np.asarray(raw_obs["visual"])).permute(2, 0, 1)[None, None],
        "proprio": torch.from_numpy(np.asarray(raw_obs["proprio"], dtype=np.float32))[None, None],
    }


@torch.inference_mode()
def encode_obs_batch(model, obs_list: list[dict]) -> torch.Tensor:
    """Encode a list of single-frame PushT observations into fp16 visual features [N, 256, 384]."""
    vis = torch.cat([o["visual"] for o in obs_list], dim=0)
    prop = torch.cat([o["proprio"] for o in obs_list], dim=0)
    enc = model.encode({"visual": vis, "proprio": prop})["visual"]
    return enc[:, 0].reshape(len(obs_list), -1, enc.shape[-1]).to(dtype=torch.float16).cpu()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "code/configs/pusht_goal_groups.yaml")
    parser.add_argument("--num-rollouts", type=int, default=512)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pusht_pred_rollouts/train.pt")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    model = load_world_model("pusht", device=args.device)
    env = make_pusht_env()
    rng = np.random.default_rng(args.seed)

    # Strictly use the training split's disjoint agent bank (never val/test agents).
    train_agents = pgg.agent_bank(cfg)["train"]
    act_mean = np.asarray(model.preprocessor.action_mean, dtype=np.float32)
    act_std = np.asarray(model.preprocessor.action_std, dtype=np.float32)
    horizon = int(cfg["target"]["horizon"])
    cpc = int(cfg["target"]["controls_per_chunk"])
    clip = float(cfg["target"]["action_clip"])
    device = torch.device(model.device)

    z_pred_list, z_act_list, g1_list, g2_list = [], [], [], []
    t0 = perf_counter()

    try:
        for i in range(args.num_rollouts):
            initial = sample_initial_state(rng)
            env.reset_to_state = initial
            raw_start_obs, _ = env.reset()
            start_obs = pack_pusht_obs(raw_start_obs)
            encoded_start = model.encode(start_obs)

            # Pick a non-trivial 2-chunk push from 16 random candidate chunks.
            chunks = sample_action_chunks(rng, 16, horizon, cpc, clip)
            best_chunk = None
            best_move = -1.0
            best_end_pose = None
            best_act_obs = None
            for seq in chunks:
                env.reset_to_state = initial
                env.reset()
                last_obs = None
                for norm_act in seq.reshape(-1, 2):
                    last_obs, _, _, info = env.step(norm_act * act_std + act_mean)
                end_pose = np.asarray(info["state"][2:5], dtype=np.float32)
                move = float(np.linalg.norm(end_pose[:2] - initial[2:4]))
                if move > best_move:
                    best_move = move
                    best_chunk = seq
                    best_end_pose = end_pose
                    best_act_obs = pack_pusht_obs(last_obs)

            # 1) Frozen world-model predicted endpoint z_pred [256, 384] fp16.
            action_tensor = torch.from_numpy(best_chunk).reshape(horizon, 1, cpc * 2).to(device=device, dtype=torch.float32)
            pred_vis = model.unroll(encoded_start, action_tensor)["visual"][-1, 0]
            z_pred = pred_vis.reshape(-1, pred_vis.shape[-1]).to(dtype=torch.float16).cpu()

            # 2) Two clean relocated-agent photos showing the exact same final T-block pose.
            order = rng.permutation(len(train_agents))
            photos, _ = pgg.render_group(
                env, best_end_pose, train_agents, order, 2,
                cfg["pose_tolerance"], cfg["min_agent_clearance"],
            )
            if len(photos) < 2:
                continue

            g1_obs = {
                "visual": torch.from_numpy(photos[0]["visual"]).permute(2, 0, 1)[None, None],
                "proprio": torch.from_numpy(photos[0]["proprio"].astype(np.float32))[None, None],
            }
            g2_obs = {
                "visual": torch.from_numpy(photos[1]["visual"]).permute(2, 0, 1)[None, None],
                "proprio": torch.from_numpy(photos[1]["proprio"].astype(np.float32))[None, None],
            }
            enc3 = encode_obs_batch(model, [best_act_obs, g1_obs, g2_obs])
            z_pred_list.append(z_pred)
            z_act_list.append(enc3[0])
            g1_list.append(enc3[1])
            g2_list.append(enc3[2])

            if (i + 1) % 128 == 0:
                print(f"[pusht_pred_rollouts] {i + 1}/{args.num_rollouts} ({len(z_pred_list)} accepted, {perf_counter() - t0:.1f}s)")
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    views = torch.stack(
        [torch.stack(z_pred_list), torch.stack(z_act_list), torch.stack(g1_list), torch.stack(g2_list)],
        dim=1,
    )
    torch.save({"views": views, "view_names": ["z_pred", "z_act", "g_clean1", "g_clean2"]}, args.output)
    summary = {
        "num_groups": int(views.shape[0]),
        "shape": list(views.shape),
        "seconds": round(perf_counter() - t0, 2),
        "size_mb": round(args.output.stat().st_size / (1024 * 1024), 2),
    }
    (args.output.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {args.output}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
