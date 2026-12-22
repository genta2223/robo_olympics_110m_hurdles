"""Stage 3A-v4.6 Track A: State-dependent return-distance router (R1-A) with 4 multi-label heads."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.expert_router import AutonomousExpertRouter

RETURN_DX_CANDIDATES_M: Tuple[float, ...] = (1.20, 1.40, 1.60, 1.80, 2.00)
T0_DEFAULT_ACTION_IDX: int = 3  # 1.80m
RETURN_FEATURE_DIM: int = 32


def extract_return_decision_features(
    obs_96: torch.Tensor,
    mu_jump: torch.Tensor,
    mu_limbo: torch.Tensor,
) -> torch.Tensor:
    """Extract 32-dim causal online features available at decision_dx_m (no future labels, seeds, or IDs).

    Components (total 32):
      - base_ang_vel_norm (3): obs[:, 0:3]
      - projected_gravity (3): obs[:, 3:6]
      - prev_actions (12): obs[:, 33:45]
      - lateral_error_norm (1): obs[:, 45:46]
      - heading_sin_cos (2): obs[:, 46:48]
      - lin_vel_xy_norm (2): obs[:, 48:50]
      - far_dx_norm (1): obs[:, 50:51]
      - base_vz_norm (1): obs[:, 54:55]
      - base_z_dev (1): obs[:, 55:56]
      - foot_in_contact (4): obs[:, 64:68]
      - action_diff_l2 (1): ||mu_jump - mu_limbo||_2
      - action_diff_linf (1): max(|mu_jump - mu_limbo|)
    """
    diff = mu_jump - mu_limbo
    diff_l2 = torch.norm(diff, p=2, dim=-1, keepdim=True)
    diff_max = torch.max(torch.abs(diff), dim=-1, keepdim=True).values
    feats = torch.cat(
        [
            obs_96[:, 0:3],
            obs_96[:, 3:6],
            obs_96[:, 33:45],
            obs_96[:, 45:46],
            obs_96[:, 46:48],
            obs_96[:, 48:50],
            obs_96[:, 50:51],
            obs_96[:, 54:55],
            obs_96[:, 55:56],
            obs_96[:, 64:68],
            diff_l2,
            diff_max,
        ],
        dim=-1,
    )
    return feats


class ReturnDistanceRouter(nn.Module):
    """MLP(128, 64, ELU) with 4 multi-label heads (p_ovo, p_fast, p_fall, p_bypass) over 5 return distances."""

    def __init__(
        self,
        input_dim: int = RETURN_FEATURE_DIM,
        hidden_dims: Sequence[int] = (128, 64),
        candidates_m: Sequence[float] = RETURN_DX_CANDIDATES_M,
        default_idx: int = T0_DEFAULT_ACTION_IDX,
        minimum_predicted_gain: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.candidates_m = tuple(float(x) for x in candidates_m)
        self.num_actions = len(self.candidates_m)
        self.default_idx = int(default_idx)
        self.minimum_predicted_gain = float(minimum_predicted_gain)

        layers = []
        in_d = self.input_dim
        for h_d in self.hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(nn.ELU())
            in_d = h_d
        self.trunk = nn.Sequential(*layers)

        self.head_ovo = nn.Linear(in_d, self.num_actions)
        self.head_fast = nn.Linear(in_d, self.num_actions)
        self.head_fall = nn.Linear(in_d, self.num_actions)
        self.head_bypass = nn.Linear(in_d, self.num_actions)

        self.register_buffer("feat_mean", torch.zeros(self.input_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(self.input_dim, dtype=torch.float32))
        self.register_buffer("candidates_tensor", torch.tensor(self.candidates_m, dtype=torch.float32))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.detach().to(device=self.feat_mean.device, dtype=torch.float32))
        self.feat_std.copy_(torch.clamp(std.detach().to(device=self.feat_std.device, dtype=torch.float32), min=1e-4))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_norm = (x - self.feat_mean) / self.feat_std
        h = self.trunk(x_norm)
        return {
            "ovo": self.head_ovo(h),
            "fast": self.head_fast(h),
            "fall": self.head_fall(h),
            "bypass": self.head_bypass(h),
        }

    def predict_probs(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.forward(x)
        return {k: torch.sigmoid(v) for k, v in logits.items()}

    @staticmethod
    def compute_multilabel_bce_loss(
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_ovo = F.binary_cross_entropy_with_logits(logits["ovo"], targets["ovo"])
        loss_fast = F.binary_cross_entropy_with_logits(logits["fast"], targets["fast"])
        loss_fall = F.binary_cross_entropy_with_logits(logits["fall"], targets["fall"])
        loss_bypass = F.binary_cross_entropy_with_logits(logits["bypass"], targets["bypass"])
        total = loss_ovo + loss_fast + loss_fall + loss_bypass
        breakdown = {
            "total": float(total.item()),
            "ovo": float(loss_ovo.item()),
            "fast": float(loss_fast.item()),
            "fall": float(loss_fall.item()),
            "bypass": float(loss_bypass.item()),
        }
        return total, breakdown

    @torch.no_grad()
    def select_return_dx(
        self,
        x: torch.Tensor,
        minimum_predicted_gain: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select return distance via utility = p_ovo + 0.15*p_fast - 2.0*p_fall - 2.0*p_bypass with T0 fallback."""
        gain_thresh = (
            float(minimum_predicted_gain) if minimum_predicted_gain is not None else self.minimum_predicted_gain
        )
        probs = self.predict_probs(x)
        utility = probs["ovo"] + 0.15 * probs["fast"] - 2.0 * probs["fall"] - 2.0 * probs["bypass"]
        best_val, best_idx = torch.max(utility, dim=-1)
        t0_val = utility[:, self.default_idx]
        use_best = (best_val - t0_val) >= gain_thresh
        chosen_idx = torch.where(use_best, best_idx, torch.full_like(best_idx, self.default_idx))
        chosen_dx = self.candidates_tensor[chosen_idx]
        return chosen_dx, chosen_idx, utility, use_best


class StateDependentExpertRouter(AutonomousExpertRouter):
    """AutonomousExpertRouter extended with once-per-return R1-A state-dependent return distance selection."""

    def __init__(
        self,
        jump_fn: Callable[[torch.Tensor], torch.Tensor],
        limbo_fn: Callable[[torch.Tensor], torch.Tensor],
        return_router: Optional[ReturnDistanceRouter] = None,
        decision_dx_m: float = 2.20,
        minimum_predicted_gain: Optional[float] = None,
        shuffle_features: bool = False,
        **kwargs: Any,
    ) -> None:
        self.return_router = return_router
        self.decision_dx_m = float(decision_dx_m)
        self.minimum_predicted_gain = minimum_predicted_gain
        self.shuffle_features = bool(shuffle_features)
        super().__init__(jump_fn=jump_fn, limbo_fn=limbo_fn, **kwargs)

    def reset(self, num_envs: Optional[int] = None, env_ids: Optional[torch.Tensor] = None) -> None:
        super().reset(num_envs=num_envs, env_ids=env_ids)
        default_dx = float(self.limbo_to_jump_commit_dx_m)
        if env_ids is not None:
            if len(env_ids) == 0:
                return
            self.return_decided[env_ids] = False
            self.env_return_dx[env_ids] = default_dx
            self.decision_count[env_ids] = 0
            return
        n = int(num_envs) if num_envs is not None else int(self.gate.shape[0])
        self.return_decided = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self.env_return_dx = torch.full((n,), default_dx, device=self.device, dtype=torch.float32)
        self.decision_count = torch.zeros((n,), device=self.device, dtype=torch.long)

    def _step_state_machine_with_features(
        self,
        obs_96: torch.Tensor,
        mu_jump: torch.Tensor,
        mu_limbo: torch.Tensor,
    ) -> torch.Tensor:
        n = obs_96.shape[0]
        if self.gate.shape[0] != n or self.gate.device != obs_96.device:
            self.device = obs_96.device
            self.reset(num_envs=n)

        has_active = obs_96[:, 52] > 0.5
        bar_h = obs_96[:, 51]
        far_dx = obs_96[:, 50] * 10.0
        near_dx = obs_96[:, 53]
        in_near = has_active & (torch.abs(near_dx) < 0.95)
        dx = torch.where(in_near, near_dx, far_dx)

        target_switched = (dx - self.prev_dx) > 1.0
        should_release = self.committed & ((~has_active) | (dx <= self.release_dx_m) | target_switched)
        self.committed = self.committed & (~should_release)

        if self.immediate_return_to_jump:
            imm_jump = target_switched & has_active & (bar_h <= self.jump_max_height_m) & (self.target_gate > 0.5)
            self.target_gate = torch.where(imm_jump, torch.zeros_like(self.target_gate), self.target_gate)

        # R1-A: Once-per-return state-dependent decision at decision_dx_m before upcoming red bar
        if self.return_router is not None:
            need_decision = (
                (~self.committed)
                & (self.target_gate > 0.5)
                & (~self.return_decided)
                & has_active
                & (bar_h <= self.jump_max_height_m)
                & (dx <= self.decision_dx_m)
                & (dx > self.release_dx_m)
            )
            if bool(need_decision.any().item()):
                feats = extract_return_decision_features(obs_96, mu_jump, mu_limbo)
                if self.shuffle_features and n > 1:
                    perm = torch.randperm(n, device=obs_96.device)
                    feats = feats[perm]
                chosen_dx, _, _, _ = self.return_router.select_return_dx(
                    feats, minimum_predicted_gain=self.minimum_predicted_gain
                )
                chosen_dx = chosen_dx.to(device=self.device, dtype=torch.float32)
                self.env_return_dx = torch.where(need_decision, chosen_dx, self.env_return_dx)
                self.return_decided = self.return_decided | need_decision
                self.decision_count = self.decision_count + need_decision.to(dtype=torch.long)

        if self.cruise_recovery_enabled:
            cruise_trigger = (
                (~self.committed)
                & (self.target_gate > 0.5)
                & ((~has_active) | (dx > self.long_gap_threshold_m))
            )
            self.target_gate = torch.where(cruise_trigger, torch.zeros_like(self.target_gate), self.target_gate)
            self.in_cruise_recovery = self.in_cruise_recovery | cruise_trigger

        unlocked_active = (~self.committed) & has_active & (dx > self.release_dx_m)
        commit_limbo = unlocked_active & (dx <= self.jump_to_limbo_commit_dx_m) & (bar_h >= self.limbo_min_height_m)
        commit_jump = unlocked_active & (dx <= self.env_return_dx) & (bar_h <= self.jump_max_height_m)

        self.target_gate = torch.where(commit_limbo, torch.ones_like(self.target_gate), self.target_gate)
        self.target_gate = torch.where(commit_jump, torch.zeros_like(self.target_gate), self.target_gate)
        self.committed = self.committed | commit_limbo | commit_jump
        self.in_cruise_recovery = self.in_cruise_recovery & (~(commit_limbo | commit_jump))

        # Re-arm return decision whenever entering a new LIMBO pass
        if bool(commit_limbo.any().item()):
            self.return_decided = torch.where(commit_limbo, torch.zeros_like(self.return_decided), self.return_decided)
            self.env_return_dx = torch.where(
                commit_limbo,
                torch.full_like(self.env_return_dx, float(self.limbo_to_jump_commit_dx_m)),
                self.env_return_dx,
            )

        max_delta_up = self.dt / max(self.jump_to_limbo_blend_time_s, self.dt)
        max_delta_down_normal = self.dt / max(self.limbo_to_jump_blend_time_s, self.dt)
        max_delta_down_recovery = self.dt / max(self.recovery_blend_time_s, self.dt)
        max_delta_down = torch.where(
            self.in_cruise_recovery,
            torch.full_like(self.gate, max_delta_down_recovery),
            torch.full_like(self.gate, max_delta_down_normal),
        )
        diff = self.target_gate - self.gate
        step_delta = torch.where(
            diff >= 0.0,
            torch.clamp(diff, 0.0, max_delta_up),
            torch.maximum(diff, -max_delta_down),
        )
        self.gate = torch.clamp(self.gate + step_delta, 0.0, 1.0)
        self.in_cruise_recovery = self.in_cruise_recovery & (self.gate > 1e-6)
        self.prev_dx = torch.where(has_active, dx, torch.full_like(dx, 10.0))
        return self.gate

    @torch.no_grad()
    def act(self, obs_96: torch.Tensor, forced_gate: Optional[float] = None) -> torch.Tensor:
        jump_obs = self.build_jump_obs(obs_96)
        limbo_obs = self.build_limbo_obs(obs_96, jump_max_height_m=self.jump_max_height_m)
        mu_jump = self.jump_fn(jump_obs)
        mu_limbo = self.limbo_fn(limbo_obs)

        if forced_gate is not None:
            g = torch.full((obs_96.shape[0],), float(forced_gate), device=obs_96.device, dtype=obs_96.dtype)
        else:
            g = self._step_state_machine_with_features(obs_96, mu_jump, mu_limbo)
        return torch.lerp(mu_jump, mu_limbo, g.unsqueeze(-1))
