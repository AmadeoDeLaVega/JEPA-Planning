"""Unified Goal-Cost Models (PASR / Residual / Linear / APRA) for frozen DINO-WM.

Why this model exists:
- A frozen DINO-WM represents each camera frame as a 16x16 grid of 384-dim ViT patches.
- Plain patch MSE compares every feature equally, so a goal photo with a different robot
  arm/pusher position tricks the planner into chasing the robot instead of the object.
- Stage-1 observation heads (``arch='residual'`` or ``arch='linear'``) learn a shared
  hand-invariant goal embedding ``Phi_goal(z)`` from static equivalence groups of photos
  that share the same object pose under varied robot arm poses.
- Stage-2 Asymmetric Predictor-Residual Adapter (``arch='apra'``) preserves the frozen
  Stage-1 observation geometry ``Phi_goal`` bit-for-bit on real photos (static goals and
  simulator audit states), while attaching a lightweight 14,464-parameter zero-initialized
  residual bridge ``Delta_pred`` that maps blurry ViTPredictor rollout features ``z_pred``
  into ``Phi_goal``-space:
      ``Psi(z) = Phi_goal(z) + Delta_pred(z)``
  Provenance routing guarantees strict Stage-1 parity on real observations:
  - ``embed(z)`` and ``distance(cand, goal)`` ALWAYS apply ``Phi_goal`` to both sides
    (unless ``use_pred_bridge=True`` is explicitly requested for diagnostics).
  - ``rollout_costs(rollout, goal)`` ALWAYS applies ``Psi = embed_pred`` to predicted
    rollout features and ``Phi_goal = embed`` to the clean goal photo(s).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UnifiedHeadConfig:
    """Serializable configuration for :class:`UnifiedGoalHead`."""

    feature_dim: int = 384
    rank: int = 32
    num_keypoints: int = 16
    hidden_dim: int = 96
    lambda_kp: float = 0.65
    grid_size: int = 16
    arch: str = "residual"
    base_arch: str = "residual"
    mlp_scale: float = 0.15
    conv_scale: float = 0.20

    def to_dict(self) -> dict:
        return asdict(self)


def compute_patch_variance_prior(
    features: torch.Tensor,
    group_ids: np.ndarray | torch.Tensor,
    *,
    gamma: float = 1.5,
    uniform_floor: float = 0.10,
) -> torch.Tensor:
    """Compute closed-form spatial patch weights from between-object vs. within-hand variance.

    Every equivalence group contains multiple photos of the same object pose with different
    robot hand positions. Patches where the robot arm moves around have high within-group
    variance; patches where the target object moves across groups have high between-group
    variance. The ratio ``between / (within + tau)`` highlights the object's workspace
    without ever training spatial weights end-to-end (which avoids ViT border shortcuts).
    """
    feats = features.detach().float()
    groups = torch.as_tensor(group_ids, dtype=torch.long, device=feats.device)
    num_samples, num_patches, _ = feats.shape

    # Total variance per patch across the entire training pool.
    global_mean = feats.mean(dim=0, keepdim=True)
    total_var = (feats - global_mean).square().sum(dim=-1).mean(dim=0)

    # Unbiased within-group variance per patch: measures how noisy a patch is when only the hand moves.
    within_sum = torch.zeros(num_patches, dtype=torch.float32, device=feats.device)
    total_pairs = 0.0
    for gid in torch.unique(groups):
        group_feats = feats[groups == gid]
        k = int(group_feats.shape[0])
        if k < 2:
            continue
        group_mean = group_feats.mean(dim=0, keepdim=True)
        # Sum of squared deviations divided by (k - 1) equals half the mean pairwise squared distance.
        group_var = (group_feats - group_mean).square().sum(dim=-1).sum(dim=0) / (k - 1)
        weight_pairs = k * (k - 1) / 2.0
        within_sum += weight_pairs * group_var
        total_pairs += weight_pairs

    within_var = within_sum / max(total_pairs, 1.0)
    between_var = (total_var - within_var).clamp_min(0.0)

    # Median total variance stabilizes quiet background patches so 0 / 0 never explodes.
    tau = float(total_var.median().clamp_min(1e-6))
    raw_score = (between_var / (within_var + tau)).clamp_min(1e-8).pow(float(gamma))
    weights = raw_score / raw_score.sum().clamp_min(1e-12)

    # Blend with a small uniform floor so unexpected edge positions still retain non-zero weight.
    floor = float(np.clip(uniform_floor, 0.0, 1.0))
    return (1.0 - floor) * weights + (floor / num_patches)


class UnifiedGoalHead(nn.Module):
    """Unified goal-cost network supporting ``linear``, ``residual``, ``pasr``, and ``apra``.

    Maps frozen DINO-WM patch grids ``[B, P, D]`` to a Euclidean embedding ``Phi_goal(z)``
    so that single-goal distances, multi-goal prototypes (average of ``K`` goal embeddings
    in ``Phi_goal``-space), and dense-horizon rollout costs share one metric space.

    When ``arch == 'apra'``, attaches a zero-initialized Asymmetric Predictor-Residual Adapter
    bridge ``Delta_pred`` (14,464 params at ``D=384, r=32``) that reads the full ``D``-dim
    patch features and produces ``Psi(z) = Phi_goal(z) + Delta_pred(z)`` for world-model
    rollout predictions while leaving ``Phi_goal`` frozen and bit-for-bit untouched on
    clean observation photos.
    """

    def __init__(
        self,
        feature_dim: int = 384,
        rank: int = 32,
        num_keypoints: int = 16,
        hidden_dim: int = 96,
        lambda_kp: float = 0.65,
        grid_size: int = 16,
        arch: str = "pasr",
        base_arch: str = "residual",
        spatial_weights: torch.Tensor | None = None,
        mlp_scale: float = 0.15,
        conv_scale: float = 0.20,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.num_keypoints = int(num_keypoints)
        self.hidden_dim = int(hidden_dim)
        self.grid_size = int(grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.arch = str(arch)
        self.base_arch = str(base_arch)
        if self.arch not in ("linear", "residual", "pasr", "apra"):
            raise ValueError(f"Unsupported arch '{self.arch}'; expected one of linear, residual, pasr, apra")
        if self.arch == "apra" and self.base_arch not in ("residual", "linear"):
            raise ValueError(f"APRA base_arch must be 'residual' or 'linear', got '{self.base_arch}'")

        # Stage-1 observation backbone Phi_goal:
        # - For arch='apra', follow base_arch ('residual' or 'linear') with lambda_kp = 0.0.
        # - For arch='residual' or 'linear', omit the legacy keypoint tower completely.
        if self.arch == "apra":
            self.use_residual = self.base_arch == "residual"
            self.lambda_kp = 0.0
        else:
            self.use_residual = self.arch in ("residual", "pasr")
            self.lambda_kp = float(lambda_kp) if (self.arch == "pasr" and float(lambda_kp) > 0.0) else 0.0
        self.mlp_scale = float(mlp_scale)
        self.conv_scale = float(conv_scale)

        # Fixed spatial prior weights w (sum to 1 across the 256 patches).
        if spatial_weights is None:
            w = torch.full((self.num_patches,), 1.0 / self.num_patches, dtype=torch.float32)
        else:
            w = spatial_weights.detach().float().reshape(-1)
            w = w / w.sum().clamp_min(1e-12)
        self.register_buffer("spatial_weights", w)

        # Fixed 2D mesh coordinates in [-1, 1]^2 for the 16x16 patch grid (row = y, col = x).
        coords = torch.linspace(-1.0, 1.0, self.grid_size, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        mesh_xy = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # [256, 2]
        self.register_buffer("mesh_xy", mesh_xy)

        # --- Micro branch: proposal linear projection L [rank, feature_dim] ---
        init_l = torch.randn(self.rank, self.feature_dim)
        init_l = init_l / init_l.norm().clamp_min(1e-8)
        self.linear_weight = nn.Parameter(init_l)

        if self.use_residual:
            # --- Micro residual adapters: initialized at zero so training starts cleanly from L ---
            self.res_norm = nn.LayerNorm(self.feature_dim)
            self.res_fc1 = nn.Linear(self.feature_dim, self.hidden_dim)
            self.res_fc2 = nn.Linear(self.hidden_dim, self.rank)
            nn.init.zeros_(self.res_fc2.weight)
            nn.init.zeros_(self.res_fc2.bias)

            self.res_dwconv = nn.Conv2d(self.rank, self.rank, kernel_size=3, padding=1, groups=self.rank)
            nn.init.zeros_(self.res_dwconv.weight)
            nn.init.zeros_(self.res_dwconv.bias)

        if self.lambda_kp > 0.0:
            # Optional legacy Spatial-Softmax keypoint tower (disabled by default; kept only for ablations).
            self.kp_norm = nn.LayerNorm(self.feature_dim)
            self.kp_conv = nn.Sequential(
                nn.Conv2d(self.feature_dim, self.hidden_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, groups=self.hidden_dim),
                nn.GELU(),
                nn.Conv2d(self.hidden_dim, self.num_keypoints, kernel_size=1),
            )

        if self.arch == "apra":
            # --- Stage-2 Asymmetric Predictor-Residual Adapter (APRA) bridge ---
            # Parameter budget at D=384, r=32:
            #   LayerNorm(384):            768
            #   Linear(384 -> 32):      12,320
            #   DWConv2d(32, k=3, g=32):   320
            #   Linear(32 -> 32):        1,056
            #   Total:                  14,464 params.
            # Reads the full 384-D DINO patch grid directly (recovering predictor-blur /
            # contact-shadow cues projected out by Phi_goal), applies local 3x3 spatial
            # context to de-blur shifted object blobs, and adds a residual correction into
            # the frozen Phi_goal metric space. Strictly zero-initialized at the output
            # projection so step-0 embed_pred(z) == embed(z) bit-for-bit.
            self.pred_norm = nn.LayerNorm(self.feature_dim)
            self.pred_down = nn.Linear(self.feature_dim, self.rank)
            self.pred_dwconv = nn.Conv2d(self.rank, self.rank, kernel_size=3, padding=1, groups=self.rank)
            self.pred_up = nn.Linear(self.rank, self.rank)
            nn.init.zeros_(self.pred_up.weight)
            nn.init.zeros_(self.pred_up.bias)

    def freeze_goal_backbone_(self) -> UnifiedGoalHead:
        """Freeze every Stage-1 Phi_goal parameter and leave only APRA ``pred_*`` trainable.

        Used during Stage-2 APRA training so that the observation metric Phi_goal stays
        bit-for-bit invariant across every static photo audit and ACT evaluation.
        """
        for name, param in self.named_parameters():
            param.requires_grad_(name.startswith("pred_"))
        return self

    def pred_parameters(self) -> list[nn.Parameter]:
        """Return only the Stage-2 APRA ``pred_*`` parameters (empty for non-APRA arches)."""
        return [p for name, p in self.named_parameters() if name.startswith("pred_")]

    def normalized_linear(self) -> torch.Tensor:
        """Return Frobenius-normalized linear matrix L (||L||_F = 1) for scale stability."""
        return self.linear_weight / self.linear_weight.norm().clamp_min(1e-8)

    def forward_branches(self, features: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """Compute macro keypoints, micro patch embeddings, and spatial attention maps.

        Args:
            features: DINO-WM visual features of shape ``[..., P, D]``.

        Returns:
            keypoints_flat: ``[..., 2 * C]`` expected 2D grid coordinates (or None for linear arch).
            local_patches: ``[..., P, rank]`` spatially weighted patch-channel embeddings.
            attention_maps: ``[..., C, P]`` softmax weights over patches (or None for linear arch).
        """
        orig_shape = features.shape[:-2]
        x = features.reshape(-1, self.num_patches, self.feature_dim).float()
        batch = x.shape[0]

        # 1) Micro branch: unit-norm linear projection + optional residual MLP & 3x3 depthwise context.
        L = self.normalized_linear()
        base_proj = x.matmul(L.transpose(0, 1))  # [B, P, r]

        if self.use_residual:
            mlp_delta = self.res_fc2(F.gelu(self.res_fc1(self.res_norm(x))))
            base_grid = base_proj.transpose(1, 2).reshape(batch, self.rank, self.grid_size, self.grid_size)
            conv_delta = self.res_dwconv(base_grid).reshape(batch, self.rank, self.num_patches).transpose(1, 2)
            local = base_proj + self.mlp_scale * mlp_delta + self.conv_scale * conv_delta
        else:
            local = base_proj

        # Apply fixed spatial prior sqrt(P * w_p) so uniform weights give scale 1.0.
        patch_scale = torch.sqrt(self.num_patches * self.spatial_weights).view(1, self.num_patches, 1)
        local = local * patch_scale

        # 2) Optional legacy Spatial-Softmax keypoints (skipped completely when lambda_kp == 0).
        keypoints_flat = None
        attention_maps = None
        if self.lambda_kp > 0.0:
            grid_in = self.kp_norm(x).transpose(1, 2).reshape(batch, self.feature_dim, self.grid_size, self.grid_size)
            logits = self.kp_conv(grid_in).reshape(batch, self.num_keypoints, self.num_patches)
            # Gentle log-prior bias keeps keypoints focused on the workspace rather than static walls.
            log_prior = 0.5 * torch.log(self.spatial_weights.clamp_min(1e-6)).view(1, 1, self.num_patches)
            attention_maps = F.softmax(logits + log_prior, dim=-1)  # [B, C, P]
            # Expected 2D coordinates in [-1, 1]^2: smooth global gradient even with zero patch overlap!
            kp_xy = torch.matmul(attention_maps, self.mesh_xy)  # [B, C, 2]
            keypoints_flat = kp_xy.reshape(batch, 2 * self.num_keypoints)
            keypoints_flat = keypoints_flat.reshape(*orig_shape, 2 * self.num_keypoints)
            attention_maps = attention_maps.reshape(*orig_shape, self.num_keypoints, self.num_patches)

        local = local.reshape(*orig_shape, self.num_patches, self.rank)
        return keypoints_flat, local, attention_maps

    def embed(self, features: torch.Tensor) -> torch.Tensor:
        """Encode ``[..., P, D]`` observation features into ``Phi_goal(z)``.

        Provenance rule: ``embed`` ALWAYS routes through the Stage-1 observation backbone
        ``Phi_goal`` (never the APRA predictor bridge), ensuring static goal photos and
        real simulator audit states remain bit-for-bit identical to Stage 1.
        """
        kp_flat, local, _ = self.forward_branches(features)
        local_flat = local.flatten(start_dim=-2) * math.sqrt((1.0 - self.lambda_kp) / self.num_patches)
        if kp_flat is None or self.lambda_kp <= 0.0:
            return local_flat
        kp_scaled = kp_flat * math.sqrt(self.lambda_kp / (2.0 * self.num_keypoints))
        return torch.cat([kp_scaled, local_flat], dim=-1)

    def embed_pred(self, features: torch.Tensor) -> torch.Tensor:
        """Encode ``[..., P, D]`` world-model rollout features into ``Psi(z)``.

        For non-APRA architectures, returns ``Phi_goal(z)`` directly.
        For ``arch='apra'``, evaluates the Stage-1 backbone ``Phi_goal(z)`` plus the
        asymmetric predictor-residual bridge ``Delta_pred(z)`` scaled by the exact same
        ``sqrt(P * spatial_weights) * sqrt(1 / P)`` weighting as ``embed()``. Because
        ``pred_up`` is zero-initialized, ``embed_pred(z) == embed(z)`` bit-for-bit at
        Stage-2 initialization.
        """
        base = self.embed(features)
        if self.arch != "apra":
            return base

        orig_shape = features.shape[:-2]
        x = features.reshape(-1, self.num_patches, self.feature_dim).float()
        batch = x.shape[0]

        h = self.pred_down(self.pred_norm(x))  # [B, P, r]
        h_grid = h.transpose(1, 2).reshape(batch, self.rank, self.grid_size, self.grid_size)
        h_conv = F.gelu(self.pred_dwconv(h_grid)).reshape(batch, self.rank, self.num_patches).transpose(1, 2)
        delta = self.pred_up(h_conv)  # [B, P, r]

        # Match embed() spatial prior and 1 / sqrt(P) patch normalization identically.
        patch_scale = torch.sqrt(self.num_patches * self.spatial_weights).view(1, self.num_patches, 1)
        delta = delta * patch_scale
        delta_flat = delta.flatten(start_dim=1) * math.sqrt(1.0 / self.num_patches)
        delta_flat = delta_flat.reshape(*orig_shape, self.num_patches * self.rank)
        return base + delta_flat

    @torch.inference_mode()
    def extract_keypoints(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(keypoints_xy [..., C, 2], attention_grid [..., C, H, W])`` for visualization."""
        kp_flat, _, attn = self.forward_branches(features)
        if kp_flat is None or attn is None:
            raise ValueError("extract_keypoints requires arch='pasr'")
        orig = features.shape[:-2]
        return (
            kp_flat.reshape(*orig, self.num_keypoints, 2),
            attn.reshape(*orig, self.num_keypoints, self.grid_size, self.grid_size),
        )

    def distance(
        self,
        candidate_features: torch.Tensor,
        goal_features: torch.Tensor,
        use_pred_bridge: bool = False,
    ) -> torch.Tensor:
        """Squared Euclidean goal distance in ``Phi_goal``-space.

        Provenance routing:
        - Default (``use_pred_bridge=False``): ``||Phi_goal(cand) - Phi_goal(goal)||^2``
          on both sides, preserving exact Stage-1 parity on static photo audits and
          actual-endpoint (ACT) candidate banks.
        - Diagnostic / rollout mode (``use_pred_bridge=True``):
          ``||Psi(cand) - Phi_goal(goal)||^2`` with the APRA predictor bridge applied
          ONLY on the candidate side and frozen ``Phi_goal`` on the clean goal side.

        Supports both single goals ``[P, D]`` and multi-goal banks ``[K, P, D]`` (which are
        averaged in ``Phi_goal``-space into a single prototype vector at zero extra rollout cost).
        """
        cand_emb = self.embed_pred(candidate_features) if use_pred_bridge else self.embed(candidate_features)
        if goal_features.ndim == 2:
            goal_emb = self.embed(goal_features.unsqueeze(0)).squeeze(0)
        elif goal_features.ndim == 3:
            # Multi-goal prototype: average embedded equivalent goals to cancel residual hand noise.
            goal_emb = self.embed(goal_features).mean(dim=0)
        else:
            raise ValueError(f"goal_features must be [P, D] or [K, P, D], got {tuple(goal_features.shape)}")

        while goal_emb.ndim < cand_emb.ndim:
            goal_emb = goal_emb.unsqueeze(0)
        return (cand_emb - goal_emb).square().sum(dim=-1)

    def rollout_costs(
        self,
        rollout_visuals: torch.Tensor,
        goal_features: torch.Tensor,
        step_weights: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Drop-in planner scorer for terminal ``[N, P, D]`` or dense-horizon ``[H, N, P, D]`` rollouts.

        Provenance routing: ALWAYS encodes predicted rollout latents through ``Psi = embed_pred``
        and clean goal photo(s) through ``Phi_goal = embed``.
        """
        if rollout_visuals.ndim == 3:
            return self.distance(rollout_visuals, goal_features, use_pred_bridge=True)
        if rollout_visuals.ndim != 4:
            raise ValueError(f"rollout_visuals must be [N, P, D] or [H, N, P, D], got {tuple(rollout_visuals.shape)}")

        horizon = rollout_visuals.shape[0]
        if step_weights is None:
            return self.distance(rollout_visuals[-1], goal_features, use_pred_bridge=True)

        weights = torch.as_tensor(step_weights, dtype=torch.float32, device=rollout_visuals.device)
        weights = weights / weights.sum().clamp_min(1e-12)
        if weights.shape != (horizon,):
            raise ValueError(f"step_weights length {len(weights)} does not match horizon {horizon}")

        # Embed goal prototype once via Phi_goal, then score all H predicted rollout steps via Psi.
        goal_emb = (
            self.embed(goal_features.unsqueeze(0)).squeeze(0)
            if goal_features.ndim == 2
            else self.embed(goal_features).mean(dim=0)
        )
        step_embs = self.embed_pred(rollout_visuals)  # [H, N, D_emb]
        step_dists = (step_embs - goal_emb.view(1, 1, -1)).square().sum(dim=-1)  # [H, N]
        return (weights.view(horizon, 1) * step_dists).sum(dim=0)

    def effective_rank(self) -> float:
        """Participation-ratio effective rank of the micro linear matrix L."""
        s = torch.linalg.svdvals(self.normalized_linear().detach().cpu().float())
        eig = s.square()
        eig = eig / eig.sum().clamp_min(1e-12)
        return float(1.0 / eig.square().sum())

    def config_dict(self) -> dict:
        return {
            "arch": self.arch,
            "base_arch": self.base_arch,
            "feature_dim": self.feature_dim,
            "rank": self.rank,
            "num_keypoints": self.num_keypoints,
            "hidden_dim": self.hidden_dim,
            "lambda_kp": self.lambda_kp,
            "grid_size": self.grid_size,
            "mlp_scale": self.mlp_scale,
            "conv_scale": self.conv_scale,
        }


def _vicreg_var_cov(embeddings: torch.Tensor, gamma: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-free VICReg variance hinge + off-diagonal covariance penalty (100% native MPS)."""
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    # Normalize overall RMS so the variance target gamma=1.0 is independent of embedding scale.
    rms = centered.square().mean().clamp_min(1e-8).sqrt()
    z = centered / rms
    batch, dim = z.shape
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-6)
    var_loss = F.relu(gamma - std).mean()
    cov = (z.transpose(0, 1) @ z) / max(batch - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.square().sum() / max(dim * (dim - 1), 1)
    return var_loss, cov_loss


def unified_goal_loss(
    head: UnifiedGoalHead,
    view_a: torch.Tensor,
    view_b: torch.Tensor,
    *,
    loss_type: str = "infonce_vicreg",
    tau: float = 0.08,
    mu_inv: float = 1.0,
    mu_var: float = 0.25,
    mu_cov: float = 0.25,
    kp_var_target: float = 0.14,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the plain-math Contrastive + VICReg training objective on paired same-object views.

    Args:
        head: UnifiedGoalHead instance.
        view_a: First view of each target ``[B, P, D]`` (clean photo or predicted rollout).
        view_b: Second view of the same target ``[B, P, D]`` (clean photo with a different hand).
        loss_type: One of ``'infonce'``, ``'vicreg'``, or ``'infonce_vicreg'``.
    """
    kp_a, loc_a, _ = head.forward_branches(view_a)
    kp_b, loc_b, _ = head.forward_branches(view_b)

    # Assemble unified Euclidean embeddings for both views.
    loc_scale = math.sqrt((1.0 - head.lambda_kp) / head.num_patches)
    emb_a_loc = loc_a.flatten(start_dim=1) * loc_scale
    emb_b_loc = loc_b.flatten(start_dim=1) * loc_scale

    if kp_a is not None and head.lambda_kp > 0.0:
        kp_scale = math.sqrt(head.lambda_kp / (2.0 * head.num_keypoints))
        emb_a = torch.cat([kp_a * kp_scale, emb_a_loc], dim=-1)
        emb_b = torch.cat([kp_b * kp_scale, emb_b_loc], dim=-1)
    else:
        emb_a, emb_b = emb_a_loc, emb_b_loc

    # Pairwise squared Euclidean distance matrix D[i, j] = ||Phi(a_i) - Phi(b_j)||^2.
    a_sq = emb_a.square().sum(dim=-1, keepdim=True)
    b_sq = emb_b.square().sum(dim=-1, keepdim=True).transpose(0, 1)
    dist_matrix = (a_sq + b_sq - 2.0 * emb_a.matmul(emb_b.transpose(0, 1))).clamp_min(0.0)

    batch = emb_a.shape[0]
    labels = torch.arange(batch, device=emb_a.device)

    # 1) Direct invariance: used in VICReg and combined InfoNCE+VICReg; omitted in pure InfoNCE
    #    so pure InfoNCE vs. InfoNCE+VICReg is an exact single-variable ablation.
    loss_inv = torch.diagonal(dist_matrix).mean()
    inv_weight = mu_inv if loss_type in ("vicreg", "infonce_vicreg") else 0.0

    # 2) Symmetric in-batch InfoNCE: pull matched object poses closer than all B-1 other targets.
    if loss_type in ("infonce", "infonce_vicreg"):
        loss_nce = 0.5 * (
            F.cross_entropy(-dist_matrix / tau, labels)
            + F.cross_entropy(-dist_matrix.transpose(0, 1) / tau, labels)
        )
    else:
        loss_nce = torch.zeros((), device=emb_a.device)

    # 3) VICReg variance + covariance on spatial-pooled micro channels (prevents rank-1 collapse).
    loss_var = torch.zeros((), device=emb_a.device)
    loss_cov = torch.zeros((), device=emb_a.device)
    if loss_type in ("vicreg", "infonce_vicreg"):
        # Compute VICReg on patch-level micro channels (flattened across samples & active patches)
        # so the regularizer directly constrains the actual embedding space used for distance.
        patch_tokens = torch.cat([loc_a, loc_b], dim=0).reshape(-1, head.rank)
        v_loc, c_loc = _vicreg_var_cov(patch_tokens, gamma=1.0)
        loss_var = loss_var + v_loc
        loss_cov = loss_cov + c_loc

    # Optional keypoint-only InfoNCE only when keypoint branch is explicitly enabled (lambda_kp > 0).
    loss_kp_nce = torch.zeros((), device=emb_a.device)
    if kp_a is not None and head.lambda_kp > 0.0 and loss_type in ("infonce", "infonce_vicreg"):
        ka_sq = kp_a.square().sum(dim=-1, keepdim=True)
        kb_sq = kp_b.square().sum(dim=-1, keepdim=True).transpose(0, 1)
        kp_dist = (ka_sq + kb_sq - 2.0 * kp_a.matmul(kp_b.transpose(0, 1))).clamp_min(0.0) / (2.0 * head.num_keypoints)
        loss_kp_nce = 0.5 * (
            F.cross_entropy(-kp_dist / tau, labels)
            + F.cross_entropy(-kp_dist.transpose(0, 1) / tau, labels)
        )

    total = loss_nce + 0.5 * loss_kp_nce + inv_weight * loss_inv + mu_var * loss_var + mu_cov * loss_cov
    metrics = {
        "loss_total": float(total.detach()),
        "loss_nce": float(loss_nce.detach()),
        "loss_kp_nce": float(loss_kp_nce.detach()),
        "loss_inv": float(loss_inv.detach()),
        "loss_var": float(loss_var.detach()),
        "loss_cov": float(loss_cov.detach()),
    }
    return total, metrics


def apra_stage2_loss(
    head: UnifiedGoalHead,
    z_src: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    *,
    stage2_loss: str = "both",
    tau: float = 0.08,
    mu_inv: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the two-term Stage-2 APRA objective aligning ``Psi(z_src)`` to frozen ``Phi_bar``.

    Why these exact two terms (and nothing else):
    - Target prototype ``phi_bar = 0.5 * (Phi_goal(g1) + Phi_goal(g2))`` is computed with
      ``torch.no_grad()`` under the frozen Stage-1 observation backbone ``Phi_goal``, averaging
      two relocated-hand goal photos of the exact final object pose to suppress residual hand
      variance on the target side.
    - ``loss_inv = mean(||Psi(z_src_i) - phi_bar_i||^2)`` directly pulls predicted rollout
      embeddings toward the true object pose in ``Phi_goal``-space.
    - ``loss_xnce`` (symmetric InfoNCE over pairwise squared distances ``-||Psi_i - phi_bar_j||^2 / tau``)
      prevents pure-MSE regression-to-the-mean shrinkage (which would otherwise contract the
      OLS slope ``<psi - mu_psi, phi_bar - mu_phi> / ||phi_bar - mu_phi||^2`` below 1.0 and
      flatten the MPC cost basin).

    Args:
        head: APRA-configured ``UnifiedGoalHead`` (Stage-1 backbone frozen).
        z_src: Source rollout features ``[B, P, D]`` (typically 75% ``z_pred``, 25% ``z_act``).
        g1: Clean relocated-hand goal view 1 ``[B, P, D]`` for each rollout endpoint.
        g2: Clean relocated-hand goal view 2 ``[B, P, D]`` for each rollout endpoint.
        stage2_loss: One of ``'both'`` (``loss_xnce + mu_inv * loss_inv``),
            ``'mse'`` (``mu_inv * loss_inv``), or ``'xnce'`` (``loss_xnce``).
        tau: InfoNCE temperature (matches Stage-1 default ``0.08``).
        mu_inv: Weight on ``loss_inv`` when ``stage2_loss`` is ``'both'`` or ``'mse'``.
    """
    if stage2_loss not in ("both", "mse", "xnce"):
        raise ValueError(f"stage2_loss must be one of 'both', 'mse', 'xnce', got '{stage2_loss}'")

    with torch.no_grad():
        phi_bar = 0.5 * (head.embed(g1) + head.embed(g2))  # [B, D_emb], frozen Phi_goal target

    psi = head.embed_pred(z_src)  # [B, D_emb]

    # Pairwise squared Euclidean distance matrix D[i, j] = ||Psi(z_src_i) - phi_bar_j||^2.
    psi_sq = psi.square().sum(dim=-1, keepdim=True)
    phi_sq = phi_bar.square().sum(dim=-1, keepdim=True).transpose(0, 1)
    dist_matrix = (psi_sq + phi_sq - 2.0 * psi.matmul(phi_bar.transpose(0, 1))).clamp_min(0.0)

    batch = psi.shape[0]
    labels = torch.arange(batch, device=psi.device)
    loss_inv = torch.diagonal(dist_matrix).mean()
    loss_xnce = 0.5 * (
        F.cross_entropy(-dist_matrix / tau, labels)
        + F.cross_entropy(-dist_matrix.transpose(0, 1) / tau, labels)
    )

    if stage2_loss == "both":
        total = loss_xnce + mu_inv * loss_inv
    elif stage2_loss == "mse":
        total = mu_inv * loss_inv
    else:
        total = loss_xnce

    metrics = {
        "loss_total": float(total.detach()),
        "loss_xnce": float(loss_xnce.detach()),
        "loss_inv": float(loss_inv.detach()),
    }
    return total, metrics


def init_apra_from_stage1(stage1_head: UnifiedGoalHead) -> UnifiedGoalHead:
    """Wrap a trained Stage-1 ``residual`` or ``linear`` head into a zero-init ``arch='apra'`` head.

    Copies every Stage-1 observation weight and buffer (including ``spatial_weights``)
    verbatim into the new APRA module while leaving the 14,464-param ``pred_*`` bridge
    at its strict zero-output initialization so ``embed_pred(z) == embed(z)`` bit-for-bit.
    """
    if stage1_head.lambda_kp > 0.0:
        raise ValueError(
            "init_apra_from_stage1 requires a Stage-1 backbone with lambda_kp == 0.0 "
            f"(arch='residual' or 'linear'), got arch='{stage1_head.arch}', lambda_kp={stage1_head.lambda_kp}"
        )
    if stage1_head.arch == "apra":
        base_arch = stage1_head.base_arch
    elif stage1_head.arch == "linear":
        base_arch = "linear"
    else:
        # Both 'residual' and legacy 'pasr' with lambda_kp=0 use the residual observation backbone.
        base_arch = "residual"

    apra_head = UnifiedGoalHead(
        feature_dim=stage1_head.feature_dim,
        rank=stage1_head.rank,
        num_keypoints=stage1_head.num_keypoints,
        hidden_dim=stage1_head.hidden_dim,
        lambda_kp=0.0,
        grid_size=stage1_head.grid_size,
        arch="apra",
        base_arch=base_arch,
        spatial_weights=stage1_head.spatial_weights.detach().clone(),
        mlp_scale=stage1_head.mlp_scale,
        conv_scale=stage1_head.conv_scale,
    )
    # Load ONLY Stage-1 observation parameters & buffers (never overwrite fresh zero-init pred_*).
    stage1_state = {
        k: v.detach().clone()
        for k, v in stage1_head.state_dict().items()
        if not k.startswith("pred_") and not k.startswith("kp_")
    }
    apra_head.load_state_dict(stage1_state, strict=False)
    return apra_head


def save_unified_head(path: str | Path, head: UnifiedGoalHead, metadata: dict | None = None) -> None:
    """Save a UnifiedGoalHead checkpoint with config, state_dict, and metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "unified_goal_head",
        "config": head.config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        # Keep top-level L and spatial_weights for easy inspection & backwards compatibility.
        "L": head.normalized_linear().detach().cpu(),
        "spatial_weights": head.spatial_weights.detach().cpu(),
        "metadata": metadata or {},
    }
    torch.save(payload, target)


def load_unified_head(path: str | Path, device: str | torch.device = "cpu") -> tuple[UnifiedGoalHead, dict]:
    """Load a saved UnifiedGoalHead (or wrap a legacy linear-head .pt checkpoint transparently)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and payload.get("kind") == "unified_goal_head":
        cfg = dict(payload["config"])
        # Backwards-compatible default for checkpoints saved before base_arch was introduced.
        cfg.setdefault("base_arch", "linear" if cfg.get("arch") == "linear" else "residual")
        head = UnifiedGoalHead(**cfg)
        # strict=False seamlessly loads older arch='pasr', lambda_kp=0.0 checkpoints that stored unused kp_* weights.
        head.load_state_dict(payload["state_dict"], strict=False)
        head.to(device).eval()
        return head, dict(payload.get("metadata", {}))

    # Backwards-compatible wrapper for existing linear/spatial-channel checkpoints.
    L = payload["L"] if isinstance(payload, dict) and "L" in payload else payload
    L = torch.as_tensor(L, dtype=torch.float32)
    spatial_weights = payload.get("spatial_weights") if isinstance(payload, dict) else None
    head = UnifiedGoalHead(
        feature_dim=int(L.shape[1]),
        rank=int(L.shape[0]),
        arch="linear",
        base_arch="linear",
        lambda_kp=0.0,
        spatial_weights=spatial_weights,
    )
    with torch.no_grad():
        head.linear_weight.copy_(L)
    head.to(device).eval()
    return head, (dict(payload) if isinstance(payload, dict) else {})
