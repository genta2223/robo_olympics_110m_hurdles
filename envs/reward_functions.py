"""Modular reward functions loaded dynamically from configs/*.yaml."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Tuple

import torch

if TYPE_CHECKING:
    from envs.hurdle_env import HurdleEnv


# Event-based rewards are applied once per event (not scaled by dt).
EVENT_REWARD_NAMES = frozenset(
    {
        "jump_takeoff",
        "jump_flight",
        "airborne_bar_landing",
        "verified_airborne_clearance",
        "safe_airborne_quality",
        "foot_clearance",
        "foot_worst_margin",
        "landing_stability",
        "hurdle_clearance",
        "jump_clearance_bonus",
        "limbo_speed_bonus",
        "route_quality_progress",
        "approach_route_quality",
        "crouch_peak_excess",
        "passage_speed_bonus",
        "fast_under_bonus",
        "recovery_bonus",
        "hurdle_contact",
        "hurdle_knockdown",
        "hurdle_bypass",
        "missed_crossing",
        "invalid_finish",
        "stall_penalty",
        "finish_bonus",
        "fall_penalty",
        "out_of_lane_penalty",
    }
)

# Continuous terms temporarily relaxed during hurdle takeoff / flight / landing phases.
# Note: tracking_lin_vel_x weight is NOT relaxed (only its Gaussian width widens during jumps).
PHASE_RELAXED_REWARDS = frozenset(
    {
        "orientation_flat",
        "ang_vel_xy",
        "action_rate",
        "torque_l2",
    }
)


def _moving_gate(env: HurdleEnv) -> torch.Tensor:
    """Forward-speed gate in [0, 1] scaled by target_vx to prevent standing-still reward hacking."""
    target = max(float(env.target_vx), 0.1)
    return torch.clamp(env.world_lin_vel[:, 0] / target, 0.0, 1.0)


def reward_tracking_lin_vel_x(env: HurdleEnv) -> torch.Tensor:
    """Gaussian tracking of target forward velocity; widens width during jump phase without dropping weight."""
    err = env.world_lin_vel[:, 0] - env.commands[:, 0]
    base_width = max(float(getattr(env, "tracking_velocity_width", 0.5)), 0.05)
    jump_width = max(float(getattr(env, "jump_tracking_velocity_width", base_width)), base_width)
    in_jump = getattr(env, "in_jump_phase", None)
    if in_jump is not None:
        width = torch.where(
            in_jump,
            torch.full_like(err, jump_width),
            torch.full_like(err, base_width),
        )
    else:
        width = base_width
    return torch.exp(-((err / width) ** 2))


def reward_forward_progress(env: HurdleEnv) -> torch.Tensor:
    """Bounded forward velocity progress in [0, 1] to encourage acceleration without overspeed."""
    target = max(float(env.target_vx), 0.1)
    return torch.clamp(env.world_lin_vel[:, 0] / target, 0.0, 1.0)


def reward_tracking_heading(env: HurdleEnv) -> torch.Tensor:
    """Forward-gated heading alignment reward along the +X lane axis."""
    return _moving_gate(env) * torch.exp(-((env.base_yaw / 0.25) ** 2))


def reward_tracking_ang_vel_z(env: HurdleEnv) -> torch.Tensor:
    """Forward-gated positive yaw-rate stability reward."""
    return _moving_gate(env) * torch.exp(-((env.base_ang_vel[:, 2] / 0.5) ** 2))


def reward_tracking_lane(env: HurdleEnv) -> torch.Tensor:
    """Forward-gated lane centering reward."""
    scale = max(0.4 * env.lane_half_width, 0.1)
    return _moving_gate(env) * torch.exp(-((env.base_pos[:, 1] / scale) ** 2))


def reward_lateral_velocity(env: HurdleEnv) -> torch.Tensor:
    """Squared world-frame lateral velocity (use negative weight as penalty)."""
    return env.world_lin_vel[:, 1] ** 2


def reward_tracking_lin_vel_y(env: HurdleEnv) -> torch.Tensor:
    """Alias for squared lateral velocity deviation (use negative weight as penalty)."""
    return env.world_lin_vel[:, 1] ** 2


def reward_lane_boundary(env: HurdleEnv) -> torch.Tensor:
    """Quadratic penalty when |y| exceeds 60% of lane half-width."""
    margin = 0.6 * env.lane_half_width
    excess = torch.clamp(torch.abs(env.base_pos[:, 1]) - margin, min=0.0)
    return excess * excess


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


# --- Stage 2 Hurdle Jumping & Clearance Rewards ---


def reward_foot_approach(env: HurdleEnv) -> torch.Tensor:
    """Continuous approach foot-lift shaping reward (scaled by dt, capped at +1.0 per hurdle)."""
    return env.step_foot_approach_score


def reward_jump_takeoff(env: HurdleEnv) -> torch.Tensor:
    """One-shot pulse per hurdle for true hind-foot liftoff in the approach window."""
    return env.newly_takeoff


def reward_jump_flight(env: HurdleEnv) -> torch.Tensor:
    """One-shot pulse per hurdle for >=3-step full-airborne flight over the bar."""
    return env.newly_flight


def reward_airborne_bar_landing(env: HurdleEnv) -> torch.Tensor:
    """One-shot pulse per hurdle for landing cleanly after crossing the bar plane while fully airborne."""
    return env.newly_airborne_bar_landing


def reward_verified_airborne_clearance(env: HurdleEnv) -> torch.Tensor:
    """One-shot pulse per hurdle on finalized clean clearance backed by independent physical airborne bar crossing."""
    return env.newly_verified_airborne_clearance


def reward_safe_airborne_quality(env: HurdleEnv) -> torch.Tensor:
    """Continuous NaN-safe airborne quality score on finalized clean clearance (not scaled by dt)."""
    return env.newly_safe_airborne_quality


def reward_foot_clearance(env: HurdleEnv) -> torch.Tensor:
    """First-time bar crossing sigmoid quality score per foot (front=1.0, hind=1.5)."""
    return env.newly_foot_clearance_score


def reward_foot_worst_margin(env: HurdleEnv) -> torch.Tensor:
    """One-shot reward per hurdle based on minimum clearance across all 4 feet."""
    return env.newly_foot_worst_margin_score


def reward_landing_stability(env: HurdleEnv) -> torch.Tensor:
    """One-shot landing posture & forward speed retention score after 0.30s window."""
    return env.newly_landing_stability_score


def reward_hurdle_clearance(env: HurdleEnv) -> torch.Tensor:
    """One-shot reward on finalized strict clean clearance."""
    return env.newly_cleared_count.to(dtype=torch.float32)


def reward_jump_clearance_bonus(env: HurdleEnv) -> torch.Tensor:
    """Extra one-shot bonus when strict clearance included takeoff, airborne flight, and landing."""
    return env.newly_jump_cleared_count.to(dtype=torch.float32)


def reward_limbo_speed_bonus(env: HurdleEnv) -> torch.Tensor:
    """One-shot speed-retention bonus on finalized under-bar (limbo) clearance (not scaled by dt)."""
    buf = getattr(env, "newly_limbo_speed_bonus", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_limbo_crouch_shaping(env: HurdleEnv) -> torch.Tensor:
    """Continuous shaping reward encouraging low-crouch high-speed approach under high bars (Stage 3A only)."""
    if not bool(getattr(env, "adaptive_height_enabled", False)) or getattr(env, "num_hurdles", 0) == 0:
        return torch.zeros_like(env.rew_buf)
    if not hasattr(env, "hurdle_bar_top_z") or not hasattr(env, "hurdle_bar_bottom_z"):
        return torch.zeros_like(env.rew_buf)

    has_active, target_hx, target_idx = env._get_active_hurdle_targets_with_idx()
    t_top = env.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
    t_bot = env.hurdle_bar_bottom_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
    rel_x = target_hx - env.base_pos[:, 0]

    ah_cfg = getattr(env, "adaptive_height_cfg", {}) or {}
    trigger_h = float(ah_cfg.get("crouch_trigger_height_m", 0.26))
    in_zone = has_active & (t_top >= trigger_h) & (rel_x >= -0.40) & (rel_x <= 1.50)

    target_crouch_z = torch.clamp(t_bot - 0.12, min=0.16, max=0.26)
    base_z = env.base_pos[:, 2]
    has_headroom = base_z <= (t_bot - 0.06)
    crouch_gauss = torch.exp(-(((base_z - target_crouch_z) / 0.06) ** 2))
    speed_factor = torch.clamp(env.world_lin_vel[:, 0] / max(float(env.target_vx), 0.1), 0.0, 1.2)
    return torch.where(in_zone & has_headroom, crouch_gauss * speed_factor, torch.zeros_like(base_z))


def reward_route_quality_progress(env: HurdleEnv) -> torch.Tensor:
    """Forward-progress-gated autonomous route quality (max of over/under margin, unscaled by dt)."""
    buf = getattr(env, "newly_route_quality_progress", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_approach_route_quality(env: HurdleEnv) -> torch.Tensor:
    """Early approach (dx in [0.40, 1.50]m) progress- & speed-gated route quality (unscaled by dt)."""
    buf = getattr(env, "newly_approach_route_quality", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_passage_speed_bonus(env: HurdleEnv) -> torch.Tensor:
    """One-shot speed-retention bonus on finalized clean clearance (over or under, unscaled by dt)."""
    buf = getattr(env, "newly_passage_speed_bonus", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_recovery_bonus(env: HurdleEnv) -> torch.Tensor:
    """One-shot recovery confirmation bonus on finalized contactless clearance (unscaled by dt)."""
    buf = getattr(env, "newly_recovery_bonus", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_hurdle_contact(env: HurdleEnv) -> torch.Tensor:
    """Capped one-shot penalty on hurdle contact/disturbance."""
    return env.newly_contacted_weight


def reward_hurdle_knockdown(env: HurdleEnv) -> torch.Tensor:
    """Capped one-shot penalty on hurdle knockdown."""
    return env.newly_knocked_weight


def reward_hurdle_bypass(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty on lateral hurdle bypass."""
    return env.newly_bypassed_count.to(dtype=torch.float32)


def reward_missed_crossing(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty when passing >0.80m beyond hurdle without valid crossing."""
    return env.newly_missed_crossing.to(dtype=torch.float32)


def reward_invalid_finish(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty when reaching finish line with uncleared hurdles remaining."""
    return env.invalid_finish_buf.to(dtype=torch.float32)


def reward_stall_penalty(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty on standstill stall termination."""
    return env.stalled_buf.to(dtype=torch.float32)


def reward_finish_bonus(env: HurdleEnv) -> torch.Tensor:
    return env.newly_finished.to(dtype=torch.float32)


def reward_fall_penalty(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty on physical fall termination (0 on timeout)."""
    return env.physical_fall_buf.to(dtype=torch.float32)


def reward_out_of_lane_penalty(env: HurdleEnv) -> torch.Tensor:
    """One-shot penalty on sustained lane-exit termination (0 on timeout)."""
    return env.out_of_lane_buf.to(dtype=torch.float32)


def reward_alive_bonus(env: HurdleEnv) -> torch.Tensor:
    return (~env.reset_buf).to(dtype=torch.float32)


def _crouch_zone_targets(env: HurdleEnv) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (in_crouch_zone, in_maintain_zone, target_z, ceiling_bot_z) for virtual crouch or real bar."""
    if getattr(env, "num_obs", 53) == 96 and hasattr(env, "compute_posture_command"):
        pcmd = env.compute_posture_command()
        return (
            pcmd["in_crouch_window"],
            pcmd["in_maintain_zone"],
            pcmd["current_target_z"],
            pcmd["ceiling_bot_z"],
        )

    x = env.base_pos[:, 0]
    nominal_z = torch.full_like(x, float(getattr(env, "base_height_target", 0.32)))

    if bool(getattr(env, "virtual_crouch_enabled", False)) and getattr(env, "num_hurdles", 0) == 0:
        tz_low = getattr(env, "virtual_crouch_target_z", nominal_z)
        # Smoothstep lower in [3.40, 4.60], hold in [4.60, 5.50], smoothstep recover in [5.50, 6.50]
        t_down = torch.clamp((x - 3.40) / 1.20, 0.0, 1.0)
        s_down = t_down * t_down * (3.0 - 2.0 * t_down)
        t_up = torch.clamp((x - 5.50) / 1.00, 0.0, 1.0)
        s_up = t_up * t_up * (3.0 - 2.0 * t_up)
        target_z = torch.where(
            x < 4.60,
            nominal_z + s_down * (tz_low - nominal_z),
            torch.where(x <= 5.50, tz_low, tz_low + s_up * (nominal_z - tz_low)),
        )
        in_zone = (x >= 3.40) & (x <= 6.50)
        in_maint = (x >= 4.60) & (x <= 5.50)
        ceiling_bot = tz_low + 0.10  # virtual bar_top = tz_low + 0.13, bar_bot = tz_low + 0.10
        return in_zone, in_maint, target_z, ceiling_bot

    if getattr(env, "num_hurdles", 0) > 0 and hasattr(env, "hurdle_bar_bottom_z"):
        has_active, target_hx, target_idx = env._get_active_hurdle_targets_with_idx()
        bar_bot = env.hurdle_bar_bottom_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
        dx = target_hx - x
        in_zone = has_active & (dx >= -0.50) & (dx <= 1.60)
        in_maint = has_active & (dx >= -0.50) & (dx <= 0.40)
        tz_low = torch.clamp(bar_bot - 0.11, min=0.20, max=0.32)
        t_down = torch.clamp((1.60 - dx) / 1.20, 0.0, 1.0)
        s_down = t_down * t_down * (3.0 - 2.0 * t_down)
        target_z = nominal_z + s_down * (tz_low - nominal_z)
        return in_zone, in_maint, target_z, bar_bot

    zeros_b = torch.zeros_like(x, dtype=torch.bool)
    return zeros_b, zeros_b, nominal_z, nominal_z + 0.20


def reward_crouch_height_tracking(env: HurdleEnv) -> torch.Tensor:
    """Continuous speed-gated target base-height tracking in virtual/real crouch zones (scaled by dt)."""
    in_zone, _, target_z, _ = _crouch_zone_targets(env)
    speed_gate = torch.clamp((env.world_lin_vel[:, 0] - 0.60) / 0.80, 0.0, 1.0)
    width = max(float(getattr(env, "height_tracking_width_m", 0.035)), 1e-4)
    track = torch.exp(-(((env.base_pos[:, 2] - target_z) / width) ** 2))
    return torch.where(in_zone, track * speed_gate, torch.zeros_like(track))


def reward_crouch_height_excess(env: HurdleEnv) -> torch.Tensor:
    """Continuous smooth-L1 penalty on base_z exceeding current_target_z + 0.005m (scaled by dt)."""
    in_zone, _, target_z, _ = _crouch_zone_targets(env)
    exc = torch.relu(env.base_pos[:, 2] - target_z - 0.005) / 0.03
    val = torch.nn.functional.smooth_l1_loss(exc, torch.zeros_like(exc), reduction="none")
    return torch.where(in_zone, val, torch.zeros_like(val))


def reward_crouch_local_excess(env: HurdleEnv) -> torch.Tensor:
    """Continuous squared penalty on body_top_z exceeding ceiling_bot_z - 0.015m (scaled by dt)."""
    in_zone, _, _, ceiling_bot = _crouch_zone_targets(env)
    body_top = getattr(env, "body_top_z", env.base_pos[:, 2] + 0.08)
    exc = torch.relu(body_top + 0.015 - ceiling_bot) / 0.03
    val = torch.clamp(exc ** 2, 0.0, 4.0)
    return torch.where(in_zone, val, torch.zeros_like(val))


def reward_crouch_peak_excess(env: HurdleEnv) -> torch.Tensor:
    """One-shot monotonic increment of peak headroom excess in crouch window (EVENT_REWARD_NAMES, unscaled by dt)."""
    buf = getattr(env, "newly_crouch_peak_excess", None)
    if buf is None:
        return torch.zeros_like(env.rew_buf)
    return buf


def reward_crouch_speed_tracking(env: HurdleEnv) -> torch.Tensor:
    """Continuous joint speed (1.60 m/s) + crouch target height tracking (scaled by dt)."""
    in_zone, _, target_z, _ = _crouch_zone_targets(env)
    vx_track = torch.exp(-(((env.world_lin_vel[:, 0] - 1.60) / 0.35) ** 2))
    z_track = torch.exp(-(((env.base_pos[:, 2] - target_z) / 0.025) ** 2))
    v44_floor = float(getattr(env, "v44_speed_floor", 0.0))
    joint = vx_track * (v44_floor + (1.0 - v44_floor) * z_track)
    return torch.where(in_zone, joint, torch.zeros_like(vx_track))


def reward_v44_speed_deficit(env: HurdleEnv) -> torch.Tensor:
    """Stage 3A-v4.4 continuous speed deficit penalty in blue-bar approach (0.5x) & passage (1.0x) windows (scaled by dt)."""
    if not bool(getattr(env, "v44_enabled", False)) or not hasattr(env, "v44_approach_mask"):
        return torch.zeros_like(env.rew_buf)
    target_v = float(getattr(env, "v44_target_speed_mps", 1.48))
    vx = env.world_lin_vel[:, 0]
    deficit = torch.relu((target_v - vx) / 0.20)
    loss = torch.nn.functional.smooth_l1_loss(deficit, torch.zeros_like(deficit), reduction="none")
    zone_w = torch.where(
        env.v44_passage_mask,
        torch.ones_like(loss),
        torch.where(env.v44_approach_mask, torch.full_like(loss, 0.5), torch.zeros_like(loss)),
    )
    return loss * zone_w


def reward_crouch_local_margin_deficit(env: HurdleEnv) -> torch.Tensor:
    """Stage 3A-v4.2 continuous penalty on worst per-part headroom deficit while overlapping bar (scaled by dt)."""
    if not bool(getattr(env, "v42_enabled", False)) or not hasattr(env, "v42_local_part_overlap"):
        return torch.zeros_like(env.rew_buf)
    ov = env.v42_local_part_overlap
    margin = env.v42_local_part_margin
    deficit = torch.relu((0.015 - margin) / 0.025)
    loss = torch.nn.functional.smooth_l1_loss(deficit, torch.zeros_like(deficit), reduction="none")
    masked = torch.where(ov, loss, torch.zeros_like(loss))
    return masked.amax(dim=-1)


def reward_crouch_predicted_margin_deficit(env: HurdleEnv) -> torch.Tensor:
    """Stage 3A-v4.2 continuous penalty on worst per-part predicted headroom deficit during approach (scaled by dt)."""
    if not bool(getattr(env, "v42_enabled", False)) or not hasattr(env, "v42_pred_approach_mask"):
        return torch.zeros_like(env.rew_buf)
    mask = env.v42_pred_approach_mask
    margin = env.v42_pred_part_margin
    deficit = torch.relu((0.015 - margin) / 0.030)
    loss = torch.nn.functional.smooth_l1_loss(deficit, torch.zeros_like(deficit), reduction="none")
    masked = torch.where(mask, loss, torch.zeros_like(loss))
    return masked.amax(dim=-1)


def reward_crouch_clearance_quality(env: HurdleEnv) -> torch.Tensor:
    """Continuous speed-gated headroom clearance quality under virtual/real bar ceiling (scaled by dt)."""
    in_zone, _, _, ceiling_bot = _crouch_zone_targets(env)
    speed_gate = torch.clamp((env.world_lin_vel[:, 0] - 0.60) / 0.80, 0.0, 1.0)
    body_top = getattr(env, "body_top_z", env.base_pos[:, 2] + 0.08)
    qual = torch.sigmoid((ceiling_bot - body_top - 0.015) / 0.015)
    return torch.where(in_zone, qual * speed_gate, torch.zeros_like(qual))


def reward_crouch_top_vz_sq(env: HurdleEnv) -> torch.Tensor:
    """Vertical bounce penalty (-(body_top_vz^2)) during low-posture maintain zone (scaled by dt)."""
    _, in_maint, _, _ = _crouch_zone_targets(env)
    bvz = getattr(env, "body_top_vz", env.world_lin_vel[:, 2])
    return torch.where(in_maint, bvz ** 2, torch.zeros_like(bvz))


def reward_crouch_pitch_sq(env: HurdleEnv) -> torch.Tensor:
    """Pitch-stability penalty (base_pitch^2, use negative weight in YAML) in crouch zone (scaled by dt)."""
    in_zone, _, _, _ = _crouch_zone_targets(env)
    return torch.where(in_zone, env.base_pitch ** 2, torch.zeros_like(env.base_pitch))


def reward_fast_under_bonus(env: HurdleEnv) -> torch.Tensor:
    """Stage 3A-v4.3 event bonus aligned with fast_under_finish_rate (not scaled by dt)."""
    return getattr(env, "newly_fast_under_bonus", torch.zeros_like(env.rew_buf))


REWARD_REGISTRY: Dict[str, Callable[["HurdleEnv"], torch.Tensor]] = {
    "tracking_lin_vel_x": reward_tracking_lin_vel_x,
    "forward_progress": reward_forward_progress,
    "tracking_heading": reward_tracking_heading,
    "tracking_ang_vel_z": reward_tracking_ang_vel_z,
    "tracking_lane": reward_tracking_lane,
    "lateral_velocity": reward_lateral_velocity,
    "tracking_lin_vel_y": reward_tracking_lin_vel_y,
    "lane_boundary": reward_lane_boundary,
    "base_height": reward_base_height,
    "orientation_flat": reward_orientation_flat,
    "lin_vel_z": reward_lin_vel_z,
    "ang_vel_xy": reward_ang_vel_xy,
    "action_rate": reward_action_rate,
    "torque_l2": reward_torque_l2,
    "dof_vel_l2": reward_dof_vel_l2,
    "similar_to_default": reward_similar_to_default,
    "lane_center": reward_lane_center,
    "foot_approach": reward_foot_approach,
    "jump_takeoff": reward_jump_takeoff,
    "jump_flight": reward_jump_flight,
    "airborne_bar_landing": reward_airborne_bar_landing,
    "verified_airborne_clearance": reward_verified_airborne_clearance,
    "safe_airborne_quality": reward_safe_airborne_quality,
    "foot_clearance": reward_foot_clearance,
    "foot_worst_margin": reward_foot_worst_margin,
    "landing_stability": reward_landing_stability,
    "hurdle_clearance": reward_hurdle_clearance,
    "jump_clearance_bonus": reward_jump_clearance_bonus,
    "limbo_speed_bonus": reward_limbo_speed_bonus,
    "limbo_crouch_shaping": reward_limbo_crouch_shaping,
    "route_quality_progress": reward_route_quality_progress,
    "approach_route_quality": reward_approach_route_quality,
    "passage_speed_bonus": reward_passage_speed_bonus,
    "recovery_bonus": reward_recovery_bonus,
    "hurdle_contact": reward_hurdle_contact,
    "hurdle_knockdown": reward_hurdle_knockdown,
    "hurdle_bypass": reward_hurdle_bypass,
    "missed_crossing": reward_missed_crossing,
    "invalid_finish": reward_invalid_finish,
    "stall_penalty": reward_stall_penalty,
    "finish_bonus": reward_finish_bonus,
    "fall_penalty": reward_fall_penalty,
    "out_of_lane_penalty": reward_out_of_lane_penalty,
    "alive_bonus": reward_alive_bonus,
    "crouch_height_tracking": reward_crouch_height_tracking,
    "crouch_height_excess": reward_crouch_height_excess,
    "crouch_local_excess": reward_crouch_local_excess,
    "crouch_peak_excess": reward_crouch_peak_excess,
    "crouch_speed_tracking": reward_crouch_speed_tracking,
    "crouch_local_margin_deficit": reward_crouch_local_margin_deficit,
    "crouch_predicted_margin_deficit": reward_crouch_predicted_margin_deficit,
    "crouch_clearance_quality": reward_crouch_clearance_quality,
    "crouch_top_vz_sq": reward_crouch_top_vz_sq,
    "crouch_pitch_sq": reward_crouch_pitch_sq,
    "fast_under_bonus": reward_fast_under_bonus,
    "v44_speed_deficit": reward_v44_speed_deficit,
}


def compute_rewards(
    env: "HurdleEnv",
    reward_weights: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute total step reward and per-term breakdown from config weights."""
    total_reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    term_values: Dict[str, torch.Tensor] = {}
    phase_scales: Dict[str, torch.Tensor] = getattr(env, "phase_scales", {})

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
        if name in PHASE_RELAXED_REWARDS and name in phase_scales:
            weighted = weighted * phase_scales[name]
        total_reward += weighted
        term_values[name] = weighted

    return total_reward, term_values
