"""Modular reward functions loaded dynamically from configs/*.yaml."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Tuple

import torch

if TYPE_CHECKING:
    from envs.hurdle_env import HurdleEnv


# Event-based rewards are applied once per event (not scaled by dt).
EVENT_REWARD_NAMES = frozenset(
    {
        "hurdle_clearance",
        "hurdle_knockdown",
        "finish_bonus",
        "fall_penalty",
    }
)


def reward_tracking_lin_vel_x(env: HurdleEnv) -> torch.Tensor:
    err = env.commands[:, 0] - env.base_lin_vel[:, 0]
    sigma = float(getattr(env, "tracking_sigma", 1.0))
    return torch.exp(-(err * err) / sigma)


def reward_forward_progress(env: HurdleEnv) -> torch.Tensor:
    dx = env.base_pos[:, 0] - env.last_base_pos_x
    return torch.clamp(dx / env.dt, -1.0, 6.0)


def reward_tracking_lin_vel_y(env: HurdleEnv) -> torch.Tensor:
    """Squared lateral velocity deviation from 0 (use negative weight as penalty)."""
    err = env.commands[:, 1] - env.base_lin_vel[:, 1]
    return err * err


def reward_tracking_ang_vel_z(env: HurdleEnv) -> torch.Tensor:
    """Squared yaw-rate deviation from 0 (use negative weight as penalty)."""
    err = env.commands[:, 2] - env.base_ang_vel[:, 2]
    return err * err


def reward_base_height(env: HurdleEnv) -> torch.Tensor:
    return (env.base_pos[:, 2] - env.base_height_target) ** 2


def reward_orientation_flat(env: HurdleEnv) -> torch.Tensor:
    return torch.sum(env.projected_gravity[:, :2] ** 2, dim=1)


def reward_lin_vel_z(env: HurdleEnv) -> torch.Tensor:
    return env.base_lin_vel[:, 2] ** 2


def reward_ang_vel_xy(env: HurdleEnv) -> torch.Tensor:
    return torch.sum(env.base_ang_vel[:, :2] ** 2, dim=1)


def reward_action_rate(env: HurdleEnv) -> torch.Tensor:
    return torch.sum((env.actions - env.last_actions) ** 2, dim=1)


def reward_torque_l2(env: HurdleEnv) -> torch.Tensor:
    return torch.sum(env.torques ** 2, dim=1)


def reward_dof_vel_l2(env: HurdleEnv) -> torch.Tensor:
    return torch.sum(env.dof_vel ** 2, dim=1)


def reward_similar_to_default(env: HurdleEnv) -> torch.Tensor:
    return torch.sum((env.dof_pos - env.default_dof_pos) ** 2, dim=1)


def reward_lane_center(env: HurdleEnv) -> torch.Tensor:
    return env.base_pos[:, 1] ** 2


def reward_hurdle_clearance(env: HurdleEnv) -> torch.Tensor:
    return env.newly_cleared_count.to(dtype=torch.float32)


def reward_hurdle_knockdown(env: HurdleEnv) -> torch.Tensor:
    return env.newly_knocked_count.to(dtype=torch.float32)


def reward_finish_bonus(env: HurdleEnv) -> torch.Tensor:
    return env.newly_finished.to(dtype=torch.float32)


def reward_fall_penalty(env: HurdleEnv) -> torch.Tensor:
    return env.fell_buf.to(dtype=torch.float32)


def reward_alive_bonus(env: HurdleEnv) -> torch.Tensor:
    return (~env.reset_buf).to(dtype=torch.float32)


REWARD_REGISTRY: Dict[str, Callable[["HurdleEnv"], torch.Tensor]] = {
    "tracking_lin_vel_x": reward_tracking_lin_vel_x,
    "forward_progress": reward_forward_progress,
    "tracking_lin_vel_y": reward_tracking_lin_vel_y,
    "tracking_ang_vel_z": reward_tracking_ang_vel_z,
    "base_height": reward_base_height,
    "orientation_flat": reward_orientation_flat,
    "lin_vel_z": reward_lin_vel_z,
    "ang_vel_xy": reward_ang_vel_xy,
    "action_rate": reward_action_rate,
    "torque_l2": reward_torque_l2,
    "dof_vel_l2": reward_dof_vel_l2,
    "similar_to_default": reward_similar_to_default,
    "lane_center": reward_lane_center,
    "hurdle_clearance": reward_hurdle_clearance,
    "hurdle_knockdown": reward_hurdle_knockdown,
    "finish_bonus": reward_finish_bonus,
    "fall_penalty": reward_fall_penalty,
    "alive_bonus": reward_alive_bonus,
}


def compute_rewards(
    env: "HurdleEnv",
    reward_weights: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute total step reward and per-term breakdown from config weights."""
    total_reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    term_values: Dict[str, torch.Tensor] = {}

    for name, weight in reward_weights.items():
        w = float(weight)
        if w == 0.0:
            continue
        if name not in REWARD_REGISTRY:
            raise KeyError(
                f"Unknown reward term '{name}' in config. "
                f"Available terms: {sorted(REWARD_REGISTRY.keys())}"
            )
        raw = REWARD_REGISTRY[name](env)
        scale = w if name in EVENT_REWARD_NAMES else (w * env.dt)
        weighted = raw * scale
        total_reward += weighted
        term_values[name] = weighted

    return total_reward, term_values
