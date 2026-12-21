"""Frozen 84-dim parent Actor + zero-initialized 92-dim Residual ActorCritic for Stage 3A-v3."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal


def _build_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, activation: str = "elu") -> nn.Sequential:
    act_cls = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
    }.get(activation.lower(), nn.ELU)
    layers: List[nn.Module] = []
    prev = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(prev, int(h)))
        layers.append(act_cls())
        prev = int(h)
    layers.append(nn.Linear(prev, int(out_dim)))
    return nn.Sequential(*layers)


def _sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ResidualActorCritic(nn.Module):
    """RSL-RL compatible ActorCritic combining a frozen 84-dim parent actor with a 92-dim residual actor.

    Policy mean:
        mu = mu_parent(parent_obs_84) + residual_scale * tanh(residual_actor(obs_92))
    All PPO sampling/log_prob/entropy operations use Normal(mu, std) consistently across rollout and update.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        num_obs: int = 92,
        parent_obs_dim: int = 84,
        num_actions: int = 12,
        parent_hidden_dims: Sequence[int] = (512, 256, 128),
        residual_hidden_dims: Sequence[int] = (256, 256, 128),
        critic_hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 0.25,
        residual_scale: float = 0.50,
        parent_ref_height_m: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_obs = int(num_obs)
        self.parent_obs_dim = int(parent_obs_dim)
        self.num_actions = int(num_actions)
        self.residual_scale = float(residual_scale)
        self.parent_ref_height_m = float(parent_ref_height_m)

        self.parent_actor = _build_mlp(self.parent_obs_dim, parent_hidden_dims, self.num_actions, activation)
        self.residual_actor = _build_mlp(self.num_obs, residual_hidden_dims, self.num_actions, activation)
        self.critic = _build_mlp(self.num_obs, critic_hidden_dims, 1, activation)
        self.std = nn.Parameter(torch.full((self.num_actions,), float(init_noise_std), dtype=torch.float32))

        # Strictly zero-initialize final residual layer so initial policy equals parent exactly
        last_linear = self.residual_actor[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

        # Freeze parent actor permanently
        self.freeze_parent()
        self.distribution: Optional[Normal] = None
        Normal.set_default_validate_args(False)

    def freeze_parent(self) -> None:
        for p in self.parent_actor.parameters():
            p.requires_grad_(False)
        self.parent_actor.eval()

    def train(self, mode: bool = True) -> "ResidualActorCritic":
        super().train(mode)
        # Always keep frozen parent actor in eval mode
        self.parent_actor.eval()
        return self

    def reset(self, dones: Optional[torch.Tensor] = None) -> None:
        return None

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only trainable parameters (residual_actor, critic, std), strictly excluding frozen parent_actor."""
        for p in self.parameters():
            if p.requires_grad:
                yield p

    def build_parent_obs(self, obs_92: torch.Tensor) -> torch.Tensor:
        """Deterministically derive 84-dim parent reference observation (ref_height=0.10m) from obs_92.

        obs_92[..., 60:64] stores unclipped `sole_z / 0.15` when `has_upcoming` (col 52 > 0.5),
        allowing exact lossless reconstruction of clamped 10cm-reference foot margins regardless of actual bar height.
        """
        p_obs = obs_92[..., : self.parent_obs_dim].clone()
        if self.parent_obs_dim >= 64:
            has_upcoming = p_obs[..., 52] > 0.5
            ref_h = torch.full_like(p_obs[..., 51], self.parent_ref_height_m)
            p_obs[..., 51] = torch.where(has_upcoming, ref_h, torch.zeros_like(ref_h))
            parent_margin = torch.clamp(obs_92[..., 60:64] - (self.parent_ref_height_m / 0.15), -1.0, 1.0)
            p_obs[..., 60:64] = torch.where(
                has_upcoming.unsqueeze(-1), parent_margin, torch.zeros_like(parent_margin)
            )
        return p_obs

    def build_residual_obs(self, obs_92: torch.Tensor) -> torch.Tensor:
        """Convert unclipped `sole_z / 0.15` in cols 60..63 to actual-bar clamped foot margins for residual/critic."""
        r_obs = obs_92.clone()
        if r_obs.shape[-1] >= 64:
            has_upcoming = r_obs[..., 52] > 0.5
            actual_h = r_obs[..., 51]
            res_margin = torch.clamp(obs_92[..., 60:64] - (actual_h / 0.15).unsqueeze(-1), -1.0, 1.0)
            r_obs[..., 60:64] = torch.where(
                has_upcoming.unsqueeze(-1), res_margin, torch.zeros_like(res_margin)
            )
        return r_obs

    def compute_mean(
        self,
        observations: torch.Tensor,
        parent_observations: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p_obs = parent_observations if parent_observations is not None else self.build_parent_obs(observations)
        r_obs = self.build_residual_obs(observations)
        with torch.no_grad():
            mu_parent = self.parent_actor(p_obs)
        mu_res = self.residual_scale * torch.tanh(self.residual_actor(r_obs))
        return mu_parent + mu_res

    def update_distribution(self, observations: torch.Tensor) -> None:
        mean = self.compute_mean(observations)
        std = torch.clamp(self.std, min=1e-4).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.compute_mean(observations)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.critic(self.build_residual_obs(critic_observations))

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def load_parent_checkpoint(self, ckpt_path: str, device: str | torch.device = "cpu") -> Dict[str, Any]:
        """Load frozen 84-dim parent actor weights (and initial std) from a Stage 2C checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)

        parent_sd: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("actor."):
                parent_sd[k[len("actor.") :]] = v.to(device=device)
        if not parent_sd:
            raise ValueError(f"No 'actor.*' weights found in parent checkpoint: {ckpt_path}")

        self.parent_actor.load_state_dict(parent_sd, strict=True)
        for p in self.parent_actor.parameters():
            p.requires_grad_(False)
        self.parent_actor.eval()

        if "std" in sd and sd["std"].shape == self.std.shape:
            with torch.no_grad():
                self.std.copy_(sd["std"].to(device=self.std.device, dtype=self.std.dtype))

        return self.verify_zero_init_equivalence(ckpt_path=ckpt_path, device=device)

    @torch.no_grad()
    def verify_zero_init_equivalence(
        self,
        ckpt_path: Optional[str] = None,
        device: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Verify that initial ResidualActorCritic output matches frozen parent actor within <= 1e-6."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(31092)
        obs_92 = torch.randn((32, self.num_obs), generator=gen, dtype=torch.float32).to(device=device)
        # Set realistic active 0.10m bar + unclipped sole_z/0.15 + non-zero trailing 8 dims
        obs_92[:, 51] = self.parent_ref_height_m
        obs_92[:, 52] = 1.0
        obs_92[:, 60:64] = torch.linspace(0.0, 0.35, 4, device=device).unsqueeze(0) / 0.15
        p_obs = self.build_parent_obs(obs_92)

        mu_parent = self.parent_actor(p_obs)
        mu_combined = self.compute_mean(obs_92)
        max_diff = float(torch.max(torch.abs(mu_combined - mu_parent)).item())

        # Independent grid check: heights=[0.10, 0.14, 0.30, 0.36, 0.42] x sole_z=[0.00, 0.08, 0.22, 0.35]
        grid_heights = [0.10, 0.14, 0.30, 0.36, 0.42]
        grid_soles = [0.00, 0.08, 0.22, 0.35]
        max_recon_diff = 0.0
        for h_val in grid_heights:
            for sz_val in grid_soles:
                o92 = torch.zeros((1, self.num_obs), device=device, dtype=torch.float32)
                o92[0, 51] = h_val
                o92[0, 52] = 1.0
                o92[0, 60:64] = sz_val / 0.15
                expected_p84 = o92[:, : self.parent_obs_dim].clone()
                expected_p84[0, 51] = self.parent_ref_height_m
                expected_p84[0, 60:64] = max(-1.0, min(1.0, (sz_val - self.parent_ref_height_m) / 0.15))
                got_p84 = self.build_parent_obs(o92)
                d = float(torch.max(torch.abs(got_p84 - expected_p84)).item())
                if d > max_recon_diff:
                    max_recon_diff = d

        parent_trainable = sum(p.numel() for p in self.parent_actor.parameters() if p.requires_grad)
        trainable_count = sum(p.numel() for p in self.trainable_parameters())

        report = {
            "parent_checkpoint": os.path.basename(ckpt_path) if ckpt_path else None,
            "parent_checkpoint_sha256": _sha256_file(ckpt_path) if ckpt_path else None,
            "parent_obs_dim": self.parent_obs_dim,
            "residual_obs_dim": self.num_obs,
            "residual_scale": self.residual_scale,
            "max_abs_actor_diff": max_diff,
            "actor_equivalent_1e_6": max_diff <= 1e-6,
            "max_parent_obs_recon_diff": max_recon_diff,
            "parent_obs_recon_equivalent_1e_6": max_recon_diff <= 1e-6,
            "parent_frozen": parent_trainable == 0,
            "parent_trainable_params": parent_trainable,
            "residual_trainable_params": trainable_count,
            "optimizer_state_count": 0,
        }
        if not (report["actor_equivalent_1e_6"] and report["parent_obs_recon_equivalent_1e_6"] and parent_trainable == 0):
            raise RuntimeError(f"ResidualActorCritic zero-init equivalence check failed: {report}")
        return report


class GatedSecondResidualActorCritic(nn.Module):
    """Stage 3A-v3.1: Completely frozen v3 ResidualActorCritic teacher + gated second residual adapter.

    Policy mean:
        teacher_mu = teacher.compute_mean(obs_92)  (permanently frozen, eval mode, excluded from Adam)
        adapter_obs = build_adapter_obs(obs_92)    (non-saturated sole_z & bar height up to 0.55m)
        gate = sigmoid(gate_net(adapter_obs)) if gate_enabled else 1.0
        delta = adapter_residual_scale * tanh(adapter_net(adapter_obs))
        mu = teacher_mu + gate * delta
    """

    is_recurrent: bool = False

    def __init__(
        self,
        num_obs: int = 92,
        parent_obs_dim: int = 84,
        num_actions: int = 12,
        parent_hidden_dims: Sequence[int] = (512, 256, 128),
        teacher_residual_hidden_dims: Sequence[int] = (256, 256, 128),
        adapter_hidden_dims: Sequence[int] = (256, 256, 128),
        gate_hidden_dims: Sequence[int] = (128, 64),
        critic_hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 0.20,
        teacher_residual_scale: float = 0.50,
        adapter_residual_scale: float = 1.00,
        parent_ref_height_m: float = 0.10,
        adapter_sole_z_mode: str = "absolute_unclipped",
        gate_enabled: bool = True,
        gate_initial_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_obs = int(num_obs)
        self.parent_obs_dim = int(parent_obs_dim)
        self.num_actions = int(num_actions)
        self.adapter_residual_scale = float(adapter_residual_scale)
        self.parent_ref_height_m = float(parent_ref_height_m)
        if adapter_sole_z_mode not in ("absolute_unclipped", "original_v3"):
            raise ValueError(f"Unsupported adapter_sole_z_mode: {adapter_sole_z_mode}")
        self.adapter_sole_z_mode = str(adapter_sole_z_mode)
        self.gate_enabled = bool(gate_enabled)
        self.gate_initial_bias = float(gate_initial_bias)

        # Complete v3 ResidualActorCritic teacher (permanently frozen)
        self.teacher = ResidualActorCritic(
            num_obs=self.num_obs,
            parent_obs_dim=self.parent_obs_dim,
            num_actions=self.num_actions,
            parent_hidden_dims=parent_hidden_dims,
            residual_hidden_dims=teacher_residual_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            residual_scale=teacher_residual_scale,
            parent_ref_height_m=parent_ref_height_m,
        )
        self.freeze_teacher()

        # Trainable second residual adapter, autonomous gate, critic, and std
        self.adapter_net = _build_mlp(self.num_obs, adapter_hidden_dims, self.num_actions, activation)
        self.gate_net = _build_mlp(self.num_obs, gate_hidden_dims, 1, activation)
        self.critic = _build_mlp(self.num_obs, critic_hidden_dims, 1, activation)
        self.std = nn.Parameter(torch.full((self.num_actions,), float(init_noise_std), dtype=torch.float32))

        # Strictly zero-initialize adapter final layer -> initial delta = 0.0
        adapter_last = self.adapter_net[-1]
        assert isinstance(adapter_last, nn.Linear)
        nn.init.zeros_(adapter_last.weight)
        nn.init.zeros_(adapter_last.bias)

        # Zero-initialize gate final layer weight & set bias -> initial gate = sigmoid(gate_initial_bias) = 0.5
        gate_last = self.gate_net[-1]
        assert isinstance(gate_last, nn.Linear)
        nn.init.zeros_(gate_last.weight)
        nn.init.constant_(gate_last.bias, self.gate_initial_bias)

        self.distribution: Optional[Normal] = None
        Normal.set_default_validate_args(False)

    def freeze_teacher(self) -> None:
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

    def train(self, mode: bool = True) -> "GatedSecondResidualActorCritic":
        super().train(mode)
        self.teacher.eval()
        return self

    def reset(self, dones: Optional[torch.Tensor] = None) -> None:
        return None

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Yield strictly trainable parameters (adapter_net, gate_net, critic, std), excluding frozen teacher."""
        teacher_ids = {id(p) for p in self.teacher.parameters()}
        for p in self.parameters():
            if p.requires_grad and id(p) not in teacher_ids:
                yield p

    def snapshot_teacher_params(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.teacher.state_dict().items()}

    def count_teacher_param_changes(self, snapshot: Dict[str, torch.Tensor]) -> int:
        changed = 0
        for k, v in self.teacher.state_dict().items():
            if not torch.equal(v.detach().cpu(), snapshot[k]):
                changed += 1
        return changed

    def build_adapter_obs(self, obs_92: torch.Tensor) -> torch.Tensor:
        """Build non-saturated observation for adapter_net, gate_net, and new critic."""
        if self.adapter_sole_z_mode == "original_v3":
            return self.teacher.build_residual_obs(obs_92)

        a_obs = obs_92.clone()
        has_upcoming = a_obs[..., 52] > 0.5
        # Non-saturated absolute foot sole height (obs_92[..., 60:64] already holds unclipped sole_z / 0.15)
        sole_abs = torch.clamp(obs_92[..., 60:64], -2.0, 3.0)
        a_obs[..., 60:64] = torch.where(has_upcoming.unsqueeze(-1), sole_abs, torch.zeros_like(sole_abs))
        # Non-saturated bar top height up to 0.55m+ in col 84: clamp((bar_top - 0.25) / 0.25, -1.5, 1.5)
        if a_obs.shape[-1] >= 85:
            bar_h_norm = torch.clamp((obs_92[..., 51] - 0.25) / 0.25, -1.5, 1.5)
            a_obs[..., 84] = torch.where(has_upcoming, bar_h_norm, torch.zeros_like(bar_h_norm))
        return a_obs

    def compute_gate(self, observations: torch.Tensor) -> torch.Tensor:
        if not self.gate_enabled:
            return torch.ones((*observations.shape[:-1], 1), device=observations.device, dtype=observations.dtype)
        a_obs = self.build_adapter_obs(observations)
        return torch.sigmoid(self.gate_net(a_obs))

    def compute_delta(self, observations: torch.Tensor) -> torch.Tensor:
        a_obs = self.build_adapter_obs(observations)
        return self.adapter_residual_scale * torch.tanh(self.adapter_net(a_obs))

    def compute_mean(self, observations: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            teacher_mu = self.teacher.compute_mean(observations)
        a_obs = self.build_adapter_obs(observations)
        gate = (
            torch.sigmoid(self.gate_net(a_obs))
            if self.gate_enabled
            else torch.ones((*a_obs.shape[:-1], 1), device=a_obs.device, dtype=a_obs.dtype)
        )
        delta = self.adapter_residual_scale * torch.tanh(self.adapter_net(a_obs))
        return teacher_mu + gate * delta

    def update_distribution(self, observations: torch.Tensor) -> None:
        mean = self.compute_mean(observations)
        std = torch.clamp(self.std, min=1e-4).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.compute_mean(observations)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.critic(self.build_adapter_obs(critic_observations))

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def load_teacher_checkpoint(self, ckpt_path: str, device: str | torch.device = "cpu") -> Dict[str, Any]:
        """Load complete v3 ResidualActorCritic checkpoint into frozen self.teacher with strict=True."""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        self.teacher.load_state_dict(sd, strict=True)
        self.freeze_teacher()
        if "std" in sd and sd["std"].shape == self.std.shape:
            with torch.no_grad():
                self.std.copy_(sd["std"].to(device=self.std.device, dtype=self.std.dtype))
        return self.verify_zero_init_equivalence(ckpt_path=ckpt_path, device=device)

    @torch.no_grad()
    def verify_zero_init_equivalence(
        self,
        ckpt_path: Optional[str] = None,
        device: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Verify initial mu == teacher_mu (<= 1e-6), teacher_trainable_params == 0, and initial gate."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(31192)
        obs_92 = torch.randn((32, self.num_obs), generator=gen, dtype=torch.float32).to(device=device)
        obs_92[:, 51] = torch.linspace(0.10, 0.55, 32, device=device)
        obs_92[:, 52] = 1.0
        obs_92[:, 60:64] = torch.linspace(0.0, 0.30, 4, device=device).unsqueeze(0) / 0.15

        teacher_mu = self.teacher.compute_mean(obs_92)
        combined_mu = self.compute_mean(obs_92)
        gate_vals = self.compute_gate(obs_92)
        max_diff = float(torch.max(torch.abs(combined_mu - teacher_mu)).item())
        init_gate_mean = float(gate_vals.mean().item())
        teacher_trainable = sum(p.numel() for p in self.teacher.parameters() if p.requires_grad)
        trainable_count = sum(p.numel() for p in self.trainable_parameters())

        report = {
            "teacher_checkpoint": os.path.basename(ckpt_path) if ckpt_path else None,
            "teacher_sha256": _sha256_file(ckpt_path) if ckpt_path else None,
            "adapter_sole_z_mode": self.adapter_sole_z_mode,
            "adapter_residual_scale": self.adapter_residual_scale,
            "gate_enabled": self.gate_enabled,
            "initial_gate_mean": round(init_gate_mean, 6),
            "max_abs_actor_diff": max_diff,
            "actor_equivalent_1e_6": max_diff <= 1e-6,
            "teacher_frozen": teacher_trainable == 0,
            "teacher_trainable_params": teacher_trainable,
            "trainable_param_count": trainable_count,
            "frozen_teacher_param_count": sum(p.numel() for p in self.teacher.parameters()),
            "optimizer_state_count": 0,
        }
        if not (report["actor_equivalent_1e_6"] and report["teacher_frozen"]):
            raise RuntimeError(f"GatedSecondResidualActorCritic equivalence check failed: {report}")
        return report
