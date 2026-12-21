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

    def freeze_parent(self) -> None:
        for p in self.parent_actor.parameters():
            p.requires_grad_(False)
        self.parent_actor.eval()

        self.distribution: Optional[Normal] = None
        Normal.set_default_validate_args(False)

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

        Guarantees exact bit-identical parent_obs across rollout and PPO minibatch updates,
        and exact identity with obs_92[:, :84] when bar_top == 0.10m.
        """
        p_obs = obs_92[..., : self.parent_obs_dim].clone()
        if self.parent_obs_dim >= 64:
            has_upcoming = p_obs[..., 52] > 0.5
            actual_bar_h = p_obs[..., 51]
            ref_h = torch.full_like(actual_bar_h, self.parent_ref_height_m)
            p_obs[..., 51] = torch.where(has_upcoming, ref_h, torch.zeros_like(actual_bar_h))
            dh_norm = ((actual_bar_h - self.parent_ref_height_m) / 0.15).unsqueeze(-1)
            shifted_margin = torch.clamp(p_obs[..., 60:64] + dh_norm, -1.0, 1.0)
            p_obs[..., 60:64] = torch.where(has_upcoming.unsqueeze(-1), shifted_margin, torch.zeros_like(shifted_margin))
        return p_obs

    def compute_mean(
        self,
        observations: torch.Tensor,
        parent_observations: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p_obs = parent_observations if parent_observations is not None else self.build_parent_obs(observations)
        with torch.no_grad():
            mu_parent = self.parent_actor(p_obs)
        mu_res = self.residual_scale * torch.tanh(self.residual_actor(observations))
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
        return self.critic(critic_observations)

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
        # Set realistic active 0.10m bar + non-zero trailing 8 dims
        obs_92[:, 51] = self.parent_ref_height_m
        obs_92[:, 52] = 1.0
        p_obs = self.build_parent_obs(obs_92)

        mu_parent = self.parent_actor(p_obs)
        mu_combined = self.compute_mean(obs_92)
        max_diff = float(torch.max(torch.abs(mu_combined - mu_parent)).item())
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
            "parent_frozen": parent_trainable == 0,
            "parent_trainable_params": parent_trainable,
            "residual_trainable_params": trainable_count,
            "optimizer_state_count": 0,
        }
        if not (report["actor_equivalent_1e_6"] and parent_trainable == 0):
            raise RuntimeError(f"ResidualActorCritic zero-init equivalence check failed: {report}")
        return report
