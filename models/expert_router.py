"""Autonomous deterministic expert router combining frozen Jump (92-dim) and Limbo (96-dim) specialists."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Callable, Dict, Optional

import torch


def _sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class AutonomousExpertRouter:
    """Autonomous height-driven router with COMMIT/PASSING/RELEASE lock and smooth linear blending.

    Uses strictly observed hurdle height (obs_96[:, 51]) and distance (obs_96[:, 50] * 10.0) —
    never reads external ground-truth route labels.
    """

    def __init__(
        self,
        jump_fn: Callable[[torch.Tensor], torch.Tensor],
        limbo_fn: Callable[[torch.Tensor], torch.Tensor],
        num_envs: int = 1,
        device: str | torch.device = "cpu",
        dt: float = 0.02,
        blend_time_s: float = 0.12,
        jump_max_height_m: float = 0.16,
        limbo_min_height_m: float = 0.36,
        commit_dx_m: float = 1.80,
        release_dx_m: float = -0.60,
        jump_to_limbo_commit_dx_m: Optional[float] = None,
        jump_to_limbo_blend_time_s: Optional[float] = None,
        limbo_to_jump_commit_dx_m: Optional[float] = None,
        limbo_to_jump_blend_time_s: Optional[float] = None,
        immediate_return_to_jump: bool = False,
        cruise_recovery_enabled: bool = False,
        long_gap_threshold_m: float = 4.0,
        recovery_blend_time_s: float = 0.20,
    ) -> None:
        self.jump_fn = jump_fn
        self.limbo_fn = limbo_fn
        self.device = torch.device(device)
        self.dt = float(dt)
        self.blend_time_s = float(blend_time_s)
        self.jump_max_height_m = float(jump_max_height_m)
        self.limbo_min_height_m = float(limbo_min_height_m)
        self.commit_dx_m = float(commit_dx_m)
        self.release_dx_m = float(release_dx_m)
        self.jump_to_limbo_commit_dx_m = (
            float(jump_to_limbo_commit_dx_m) if jump_to_limbo_commit_dx_m is not None else float(commit_dx_m)
        )
        self.jump_to_limbo_blend_time_s = (
            float(jump_to_limbo_blend_time_s) if jump_to_limbo_blend_time_s is not None else float(blend_time_s)
        )
        self.limbo_to_jump_commit_dx_m = (
            float(limbo_to_jump_commit_dx_m) if limbo_to_jump_commit_dx_m is not None else 2.60
        )
        self.limbo_to_jump_blend_time_s = (
            float(limbo_to_jump_blend_time_s) if limbo_to_jump_blend_time_s is not None else float(blend_time_s)
        )
        self.immediate_return_to_jump = bool(immediate_return_to_jump)
        self.cruise_recovery_enabled = bool(cruise_recovery_enabled)
        self.long_gap_threshold_m = float(long_gap_threshold_m)
        self.recovery_blend_time_s = float(recovery_blend_time_s)

        self.reset(num_envs=num_envs)

    def reset(self, num_envs: Optional[int] = None, env_ids: Optional[torch.Tensor] = None) -> None:
        if env_ids is not None:
            if len(env_ids) == 0:
                return
            self.gate[env_ids] = 0.0
            self.target_gate[env_ids] = 0.0
            self.committed[env_ids] = False
            self.prev_dx[env_ids] = 10.0
            self.in_cruise_recovery[env_ids] = False
            return
        n = int(num_envs) if num_envs is not None else int(self.gate.shape[0])
        self.gate = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self.target_gate = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self.committed = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self.prev_dx = torch.full((n,), 10.0, device=self.device, dtype=torch.float32)
        self.in_cruise_recovery = torch.zeros((n,), device=self.device, dtype=torch.bool)

    @staticmethod
    def build_jump_obs(obs_96: torch.Tensor) -> torch.Tensor:
        """Supply exact first 92 columns expected by frozen v3 Jump expert (model_3450.pt)."""
        return obs_96[..., :92]

    @staticmethod
    def build_limbo_obs(obs_96: torch.Tensor, jump_max_height_m: float = 0.16) -> torch.Tensor:
        """Supply 96-dim obs to Limbo expert with nominal-posture safety guard on red bars (<= 0.16m)."""
        l_obs = obs_96.clone()
        if l_obs.shape[-1] >= 96:
            is_red = (l_obs[..., 52] > 0.5) & (l_obs[..., 51] <= jump_max_height_m)
            l_obs[..., 92:96] = torch.where(is_red.unsqueeze(-1), torch.zeros_like(l_obs[..., 92:96]), l_obs[..., 92:96])
        return l_obs

    def step_state_machine(self, obs_96: torch.Tensor) -> torch.Tensor:
        """Update autonomous COMMIT/PASSING/RELEASE state and smoothly interpolated gate in [0, 1]."""
        n = obs_96.shape[0]
        if self.gate.shape[0] != n or self.gate.device != obs_96.device:
            self.device = obs_96.device
            self.reset(num_envs=n)

        has_active = obs_96[:, 52] > 0.5
        bar_h = obs_96[:, 51]
        # Reconstruct signed dx from near_dx (col 53, [-1,1]m) when in [-0.95, 0.95], else col 50 * 10.0
        far_dx = obs_96[:, 50] * 10.0
        near_dx = obs_96[:, 53]
        in_near = has_active & (torch.abs(near_dx) < 0.95)
        dx = torch.where(in_near, near_dx, far_dx)

        # Release lock when hurdle cleared/switched (dx jumps upward by > 1.0m), passed beyond release_dx_m, or inactive
        target_switched = (dx - self.prev_dx) > 1.0
        should_release = self.committed & ((~has_active) | (dx <= self.release_dx_m) | target_switched)
        self.committed = self.committed & (~should_release)

        # R0.1 immediate return to JUMP upon clearing a blue bar and seeing an upcoming red bar
        if self.immediate_return_to_jump:
            imm_jump = target_switched & has_active & (bar_h <= self.jump_max_height_m) & (self.target_gate > 0.5)
            self.target_gate = torch.where(imm_jump, torch.zeros_like(self.target_gate), self.target_gate)

        # R0.3 long-gap / post-final-bar cruise recovery back to normal running (gate=0.0)
        if self.cruise_recovery_enabled:
            cruise_trigger = (
                (~self.committed)
                & (self.target_gate > 0.5)
                & ((~has_active) | (dx > self.long_gap_threshold_m))
            )
            self.target_gate = torch.where(cruise_trigger, torch.zeros_like(self.target_gate), self.target_gate)
            self.in_cruise_recovery = self.in_cruise_recovery | cruise_trigger

        # Commit strictly when unlocked, within directional commit distance, and bar height matches a clear mode
        unlocked_active = (~self.committed) & has_active & (dx > self.release_dx_m)
        commit_limbo = unlocked_active & (dx <= self.jump_to_limbo_commit_dx_m) & (bar_h >= self.limbo_min_height_m)
        commit_jump = unlocked_active & (dx <= self.limbo_to_jump_commit_dx_m) & (bar_h <= self.jump_max_height_m)

        self.target_gate = torch.where(commit_limbo, torch.ones_like(self.target_gate), self.target_gate)
        self.target_gate = torch.where(commit_jump, torch.zeros_like(self.target_gate), self.target_gate)
        self.committed = self.committed | commit_limbo | commit_jump
        self.in_cruise_recovery = self.in_cruise_recovery & (~(commit_limbo | commit_jump))

        # Smooth directional linear interpolation (Jump->Limbo vs Limbo->Jump vs R0.3 Cruise Recovery)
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
            g = self.step_state_machine(obs_96)
        return torch.lerp(mu_jump, mu_limbo, g.unsqueeze(-1))

    def __call__(self, obs_96: torch.Tensor) -> torch.Tensor:
        return self.act(obs_96)

    @torch.no_grad()
    def verify_gate_equivalence(
        self,
        device: str | torch.device = "cpu",
        jump_ckpt_path: Optional[str] = None,
        limbo_ckpt_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Gate V42-0: Verify gate=0 matches Jump alone (<=1e-6) and gate=1 matches Limbo alone (<=1e-6)."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(37042)
        obs_96 = torch.randn((32, 96), generator=gen, dtype=torch.float32).to(device=device)
        obs_96[:16, 51] = 0.10
        obs_96[16:, 51] = 0.42
        obs_96[:, 52] = 1.0

        mu_jump_direct = self.jump_fn(self.build_jump_obs(obs_96))
        mu_limbo_direct = self.limbo_fn(self.build_limbo_obs(obs_96, self.jump_max_height_m))
        mu_router_0 = self.act(obs_96, forced_gate=0.0)
        mu_router_1 = self.act(obs_96, forced_gate=1.0)

        diff_jump = float(torch.max(torch.abs(mu_router_0 - mu_jump_direct)).item())
        diff_limbo = float(torch.max(torch.abs(mu_router_1 - mu_limbo_direct)).item())

        report = {
            "jump_checkpoint": os.path.basename(jump_ckpt_path) if jump_ckpt_path else None,
            "jump_sha256": _sha256_file(jump_ckpt_path),
            "limbo_checkpoint": os.path.basename(limbo_ckpt_path) if limbo_ckpt_path else None,
            "limbo_sha256": _sha256_file(limbo_ckpt_path),
            "max_abs_diff_gate0_jump": diff_jump,
            "max_abs_diff_gate1_limbo": diff_limbo,
            "gate0_equivalent_1e_6": diff_jump <= 1e-6,
            "gate1_equivalent_1e_6": diff_limbo <= 1e-6,
            "blend_time_s": self.blend_time_s,
            "jump_max_height_m": self.jump_max_height_m,
            "limbo_min_height_m": self.limbo_min_height_m,
            "commit_dx_m": self.commit_dx_m,
            "release_dx_m": self.release_dx_m,
            "jump_to_limbo_commit_dx_m": self.jump_to_limbo_commit_dx_m,
            "jump_to_limbo_blend_time_s": self.jump_to_limbo_blend_time_s,
            "limbo_to_jump_commit_dx_m": self.limbo_to_jump_commit_dx_m,
            "limbo_to_jump_blend_time_s": self.limbo_to_jump_blend_time_s,
            "immediate_return_to_jump": self.immediate_return_to_jump,
            "cruise_recovery_enabled": self.cruise_recovery_enabled,
            "long_gap_threshold_m": self.long_gap_threshold_m,
            "recovery_blend_time_s": self.recovery_blend_time_s,
        }
        if not (report["gate0_equivalent_1e_6"] and report["gate1_equivalent_1e_6"]):
            raise RuntimeError(f"AutonomousExpertRouter Gate V42-0 equivalence failed: {report}")
        return report
