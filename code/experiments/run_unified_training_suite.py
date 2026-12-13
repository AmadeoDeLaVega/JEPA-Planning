#!/usr/bin/env python3
"""Train the full UnifiedGoalHead comparison & ablation suite on Meta-World and/or PushT.

Trains and audits every model needed for the capstone comparison table:
  - Proposal Linear InfoNCE (reproduces spectral rank-1 collapse at large B)
  - Proposal Linear + VICReg (simple anti-collapse baseline without Fantope)
  - Unified PASR-Head (static only vs. predictor-aligned, InfoNCE vs. VICReg vs. combined)
  - Budget scaling (B = 64, 256, 1024) + shuffled-label sanity control

All trained checkpoints (~370 KB each) and a single JSON audit table are saved to --output.

Usage:
  .venv/bin/python code/experiments/run_unified_training_suite.py --env metaworld --device mps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from jepa_planning import ROOT  # noqa: E402
from jepa_planning.unified_goal_head import UnifiedGoalHead, save_unified_head  # noqa: E402
from experiments.train_unified_head import _load_split_features, evaluate_photo_audit, train_head  # noqa: E402


def _identity_mse_head(dim: int = 384) -> torch.Tensor:
    return torch.eye(dim, dtype=torch.float32) / (dim ** 0.5)


def run_suite(env: str, device_name: str, out_dir: Path) -> dict:
    """Train all comparison heads for ``env`` and audit them on the locked held-out test split."""
    if env == "metaworld":
        train_path = ROOT / "results/metaworld_goal_groups_v2/train/features.pt"
        val_path = ROOT / "results/metaworld_goal_groups_v2/val/features.pt"
        test_path = ROOT / "results/metaworld_goal_groups_v2/test/features.pt"
        rollout_path = ROOT / "results/metaworld_pred_rollouts/train.pt"
        specs = [
            dict(name="linear_infonce_B512", arch="linear", loss="infonce", budget=512, hands=4, pred=False, spatial=False, steps=1200, lr=3e-3, tau=0.10),
            dict(name="linear_vicreg_B1024", arch="linear", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=True, steps=1200, lr=2e-3, tau=0.08),
            dict(name="pasr_static_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=True, steps=1400, lr=1.5e-3, tau=0.08),
            dict(name="pasr_vicreg_only_pred", arch="pasr", loss="vicreg", budget=1024, hands=4, pred=True, spatial=True, steps=1400, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B64", arch="pasr", loss="infonce_vicreg", budget=64, hands=4, pred=True, spatial=True, steps=1200, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B256", arch="pasr", loss="infonce_vicreg", budget=256, hands=4, pred=True, spatial=True, steps=1400, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=True, spatial=True, steps=1600, lr=1.5e-3, tau=0.08),
            dict(name="pasr_shuffled_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=False, shuffle=True, steps=1000, lr=1.5e-3, tau=0.08),
        ]
    else:
        train_path = ROOT / "results/pusht_goal_groups/train/features.pt"
        val_path = ROOT / "results/pusht_goal_groups/val/features.pt"
        test_path = ROOT / "results/pusht_goal_groups/test/features.pt"
        rollout_path = ROOT / "results/pusht_pred_rollouts/train.pt"
        specs = [
            dict(name="linear_infonce_B1024", arch="linear", loss="infonce", budget=1024, hands=4, pred=False, spatial=False, steps=1200, lr=3e-3, tau=0.10),
            dict(name="linear_vicreg_B1024", arch="linear", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=True, steps=1200, lr=2e-3, tau=0.08),
            dict(name="pasr_static_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=True, steps=1400, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B64", arch="pasr", loss="infonce_vicreg", budget=64, hands=4, pred=True, spatial=True, steps=1200, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B256", arch="pasr", loss="infonce_vicreg", budget=256, hands=4, pred=True, spatial=True, steps=1400, lr=1.5e-3, tau=0.08),
            dict(name="pasr_pred_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=True, spatial=True, steps=1600, lr=1.5e-3, tau=0.08),
            dict(name="pasr_shuffled_B1024", arch="pasr", loss="infonce_vicreg", budget=1024, hands=4, pred=False, spatial=False, shuffle=True, steps=1000, lr=1.5e-3, tau=0.08),
        ]

    train_data = _load_split_features(train_path)
    val_data = _load_split_features(val_path)
    test_data = _load_split_features(test_path)
    pred_data = torch.load(rollout_path, map_location="cpu", weights_only=False) if rollout_path.exists() else None

    device = torch.device(device_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"env": env, "heads": {}}

    # Baseline Plain MSE audit on locked test split.
    mse_head = UnifiedGoalHead(feature_dim=384, rank=384, arch="linear", lambda_kp=0.0).to(device)
    with torch.no_grad():
        mse_head.linear_weight.copy_(_identity_mse_head(384).to(device))
    results["heads"]["plain_mse"] = {
        "test_audit": evaluate_photo_audit(mse_head, test_data, device),
        "val_audit": evaluate_photo_audit(mse_head, val_data, device),
    }
    print(f"[{env}] plain_mse test_audit: {results['heads']['plain_mse']['test_audit']}")

    for sp in specs:
        name = sp["name"]
        print(f"\n--- Training [{env}] {name} ---")
        head, meta = train_head(
            train_data,
            val_data,
            pred_rollouts=(pred_data if sp["pred"] else None),
            env=env,
            arch=sp["arch"],
            loss_type=sp["loss"],
            budget=sp["budget"],
            hands=sp["hands"],
            steps=sp["steps"],
            lr=sp["lr"],
            tau=sp["tau"],
            shuffle_labels=bool(sp.get("shuffle", False)),
            use_spatial_prior=bool(sp["spatial"]),
            seed=0,
            device_name=device_name,
        )
        test_audit = evaluate_photo_audit(head, test_data, device)
        meta["test_metrics"] = test_audit
        ckpt_path = out_dir / f"{env}_{name}.pt"
        save_unified_head(ckpt_path, head, meta)
        results["heads"][name] = {
            "checkpoint": str(ckpt_path),
            "num_params": meta["num_params"],
            "train_seconds": meta["train_seconds"],
            "val_audit": meta["val_metrics"],
            "test_audit": test_audit,
        }
        print(f"[{env}] {name} TEST AUDIT: {test_audit}")

    summary_path = out_dir / f"{env}_suite_audit.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote suite summary: {summary_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("metaworld", "pusht", "both"), default="both")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, default=ROOT / "results/unified_heads")
    args = parser.parse_args()

    envs = ["metaworld", "pusht"] if args.env == "both" else [args.env]
    for e in envs:
        run_suite(e, args.device, args.output)


if __name__ == "__main__":
    main()
