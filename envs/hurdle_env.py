"""Vectorized Unitree Go2 110m Hurdles RL Environment in Genesis."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import genesis as gs
import numpy as np
import torch

from envs.reward_functions import PHASE_RELAXED_REWARDS, compute_rewards
from envs.track_builder import TrackArtifacts, build_track


GO2_JOINT_NAMES: List[str] = [
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
]

GO2_FOOT_LINK_NAMES: List[str] = [
    "FL_foot",
    "FR_foot",
    "RL_foot",
    "RR_foot",
]

GO2_CALF_LINK_NAMES: List[str] = [
    "FL_calf",
    "FR_calf",
    "RL_calf",
    "RR_calf",
]

GO2_CALF_TO_FOOT_OFFSET: Tuple[float, float, float] = (0.0, 0.0, -0.213)

GO2_DEFAULT_JOINT_ANGLES: Dict[str, float] = {
    "FL_hip_joint": 0.0,
    "FR_hip_joint": 0.0,
    "RL_hip_joint": 0.0,
    "RR_hip_joint": 0.0,
    "FL_thigh_joint": 0.8,
    "FR_thigh_joint": 0.8,
    "RL_thigh_joint": 1.0,
    "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5,
    "FR_calf_joint": -1.5,
    "RL_calf_joint": -1.5,
    "RR_calf_joint": -1.5,
}


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q (w, x, y, z)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by the inverse of quaternion q (w, x, y, z)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def quat_to_euler_xyz(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert quaternion (w, x, y, z) to roll, pitch, yaw in radians."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = torch.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def quat_local_up_z(q: torch.Tensor) -> torch.Tensor:
    """Return the world Z component of a body's local +Z axis for quaternion (w, x, y, z)."""
    x, y = q[:, 1], q[:, 2]
    return 1.0 - 2.0 * (x * x + y * y)


def classify_terminations(
    physical_fall: torch.Tensor,
    out_of_lane_raw: torch.Tensor,
    crossed_finish: torch.Tensor,
    already_finished: torch.Tensor,
    episode_length: torch.Tensor,
    max_episode_length: int,
    hurdle_failed: Optional[torch.Tensor] = None,
    invalid_finish: Optional[torch.Tensor] = None,
    stalled: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mutually exclusive termination classification.

    Priority order:
      physical_fall > out_of_lane > hurdle_failed > invalid_finish > stalled > valid_finish > time_out.
    Returns:
      (physical_fall, out_of_lane, newly_finished, finished_buf, time_out, reset_buf)
    """
    out_of_lane = out_of_lane_raw & (~physical_fall)
    failed = physical_fall | out_of_lane
    if hurdle_failed is not None:
        failed = failed | hurdle_failed
    if invalid_finish is not None:
        failed = failed | invalid_finish
    if stalled is not None:
        failed = failed | stalled
    valid_finish = crossed_finish & (~failed)
    newly_finished = valid_finish & (~already_finished)
    finished_buf = already_finished | valid_finish
    time_out = (episode_length >= max_episode_length) & (~failed) & (~finished_buf)
    reset_buf = failed | finished_buf | time_out
    return physical_fall, out_of_lane, newly_finished, finished_buf, time_out, reset_buf


# Exclusive episode terminal reason codes (Stage 3A-v3 100% accounting)
TERMINAL_REASON_NAMES: Tuple[str, ...] = (
    "none",
    "goal",
    "physical_fall",
    "bar_contact",
    "post_contact",
    "bypass",
    "stall",
    "timeout",
    "missed_crossing",
    "invalid_finish",
    "out_of_lane",
    "other",
)

CONTACT_LINK_NAMES: Tuple[str, ...] = (
    "none",
    "head_proxy",
    "back_or_torso_proxy",
    "thigh_or_calf_proxy",
    "foot_proxy",
    "post_proxy",
)


class HurdleEnv:
    """RSL-RL compatible vectorized Unitree Go2 Hurdles environment."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        num_envs: Optional[int] = None,
        device: str = "cuda:0",
        show_viewer: bool = False,
        add_camera: bool = False,
        auto_reset: bool = True,
        randomize_reset: bool = False,
        use_position_mixture: bool = False,
        use_spacing_sampling: bool = False,
    ) -> None:
        self.cfg = cfg
        self.auto_reset = auto_reset
        self.randomize_reset = randomize_reset
        self.use_position_mixture = bool(use_position_mixture)
        self.position_sampling_cfg: Dict[str, Any] = dict(cfg.get("position_sampling", {}))
        env_cfg = cfg["env"]
        self.spacing_sampling_cfg: Dict[str, Any] = dict(env_cfg.get("spacing_sampling", {}))
        self.use_spacing_sampling = bool(use_spacing_sampling and self.spacing_sampling_cfg.get("enabled", False))
        # Stage 3A-v4.6: Optional non-destructive short/long approach & spacing layout mixture
        self.long_approach_mixture_cfg: Dict[str, Any] = dict(env_cfg.get("long_approach_mixture", {}) or {})
        self.use_long_approach_mixture = bool(self.long_approach_mixture_cfg.get("enabled", False))
        track_cfg = cfg["track"]
        eval_cfg = cfg.get("eval", {})

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_envs = int(num_envs if num_envs is not None else env_cfg["num_envs"])
        self.dt = float(env_cfg["dt"])
        self.substeps = int(env_cfg.get("substeps", 2))
        self.max_episode_length = int(math.ceil(float(env_cfg["episode_length_s"]) / self.dt))

        self.num_actions = len(GO2_JOINT_NAMES)
        obs_cfg = cfg.get("observations", {})
        # Obs: 53, 68, 78, 84, 88, 92, or 96 (Stage 3A-v4.1 explicit posture command)
        self.num_obs = int(obs_cfg.get("num_obs", 53))
        if self.num_obs not in (53, 68, 78, 84, 88, 92, 96):
            raise ValueError(
                f"Unsupported observations.num_obs={self.num_obs}; expected 53, 68, 78, 84, 88, 92, or 96."
            )
        self.hurdle_target_switch = str(obs_cfg.get("hurdle_target_switch", "clean_confirm"))
        if self.hurdle_target_switch not in ("clean_confirm", "geometric_pass"):
            raise ValueError(
                f"Unsupported observations.hurdle_target_switch={self.hurdle_target_switch!r}; "
                "expected 'clean_confirm' or 'geometric_pass'."
            )
        self.num_privileged_obs = None

        self.action_scale = float(env_cfg.get("action_scale", 0.25))
        self.clip_actions = float(env_cfg.get("clip_actions", 10.0))
        self.kp = float(env_cfg.get("kp", 20.0))
        self.kv = float(env_cfg.get("kv", 0.5))
        self.target_vx = float(env_cfg.get("target_vx", 1.5))
        self.tracking_velocity_width = float(env_cfg.get("tracking_velocity_width", 0.5))
        self.jump_tracking_velocity_width = float(env_cfg.get("jump_tracking_velocity_width", 1.10))
        self.base_height_target = float(env_cfg.get("base_height_target", 0.32))
        self.start_x = float(env_cfg.get("start_x", -0.45))

        self.eval_init_y_range = float(eval_cfg.get("eval_init_y_range", 0.10))
        self.eval_init_yaw_rad = math.radians(float(eval_cfg.get("eval_init_yaw_deg", 5.0)))
        self.eval_init_dof_noise = float(eval_cfg.get("eval_init_dof_noise", 0.02))

        self.lane_half_width = float(track_cfg.get("lane_width_m", 1.8)) * 0.5
        self.term_roll_rad = math.radians(float(env_cfg.get("termination_roll_deg", 45.0)))
        self.term_pitch_rad = math.radians(float(env_cfg.get("termination_pitch_deg", 50.0)))
        self.term_base_height = float(env_cfg.get("termination_base_height", 0.15))
        out_of_lane_grace_s = float(env_cfg.get("out_of_lane_grace_s", 0.10))
        self.out_of_lane_steps_thresh = max(1, int(round(out_of_lane_grace_s / self.dt)))

        # Strict hurdle clearance & jump phase thresholds
        self.hurdle_contact_cos_thresh = math.cos(math.radians(float(env_cfg.get("hurdle_contact_tilt_deg", 8.0))))
        self.hurdle_contact_disp_m = float(env_cfg.get("hurdle_contact_disp_m", 0.03))
        self.hurdle_knock_cos_thresh = math.cos(math.radians(float(env_cfg.get("hurdle_knock_tilt_deg", 35.0))))
        self.hurdle_knock_disp_m = float(env_cfg.get("hurdle_knock_disp_m", 0.18))
        self.foot_radius = float(env_cfg.get("foot_radius", 0.022))
        self.foot_contact_height_thresh = float(env_cfg.get("foot_contact_height_thresh", 0.035))
        self.min_foot_clearance_m = float(env_cfg.get("min_foot_clearance_m", 0.015))
        self.target_foot_clearance_m = float(env_cfg.get("target_foot_clearance_m", 0.035))
        self.clearance_sigmoid_width_m = float(env_cfg.get("clearance_sigmoid_width_m", 0.015))
        self.torso_bypass_y_m = float(env_cfg.get("torso_bypass_y_m", 0.35))
        self.foot_pass_margin_x_m = float(env_cfg.get("foot_pass_margin_x_m", 0.05))
        self.post_pass_stable_steps_req = max(1, int(round(float(env_cfg.get("post_pass_stable_s", 0.30)) / self.dt)))
        self.post_pass_confirm_timeout_steps = int(env_cfg.get("post_pass_confirm_timeout_steps", 40))
        self.missed_crossing_margin_x_m = float(env_cfg.get("missed_crossing_margin_x_m", 0.80))
        self.hurdle_penalty_floor = float(env_cfg.get("hurdle_penalty_floor", -8.0))
        self.landing_roll_rad = math.radians(float(env_cfg.get("landing_roll_deg", 25.0)))
        self.landing_pitch_rad = math.radians(float(env_cfg.get("landing_pitch_deg", 30.0)))
        self.landing_min_height_m = float(env_cfg.get("landing_min_height_m", 0.20))
        self.landing_min_vx_mps = float(env_cfg.get("landing_min_vx_mps", 0.50))
        self.max_phase_relax_steps = max(1, int(round(float(env_cfg.get("max_phase_relax_s", 0.95)) / self.dt)))

        # Per-env hurdle X jitter & approach shaping params
        self.hurdle_x_jitter_m = max(0.0, float(env_cfg.get("hurdle_x_jitter_m", 0.0)))
        self.nominal_position_probability = float(env_cfg.get("nominal_position_probability", 0.20))
        self.foot_approach_window_m = float(env_cfg.get("foot_approach_window_m", 0.40))
        self.foot_approach_peak_m = float(env_cfg.get("foot_approach_peak_m", 0.12))
        self.foot_approach_sigma_m = float(env_cfg.get("foot_approach_sigma_m", 0.18))
        self.foot_approach_cap = float(env_cfg.get("foot_approach_cap", 2.0))
        self.max_takeoff_to_flight_steps = max(1, int(round(float(env_cfg.get("max_takeoff_to_flight_s", 0.20)) / self.dt)))
        self.min_flight_steps = max(1, int(round(float(env_cfg.get("min_flight_s", 0.06)) / self.dt)))
        self.max_flight_steps = max(self.min_flight_steps, int(round(float(env_cfg.get("max_flight_s", 0.45)) / self.dt)))

        # Stall detection (1.0s grace period + 1.0s forward progress < 0.15m)
        self.stall_window_steps = max(1, int(round(float(env_cfg.get("stall_window_s", 1.0)) / self.dt)))
        self.stall_grace_steps = max(1, int(round(float(env_cfg.get("stall_grace_s", 1.0)) / self.dt)))
        self.stall_min_progress_m = float(env_cfg.get("stall_min_progress_m", 0.15))

        self.reward_weights: Dict[str, float] = dict(cfg.get("reward_weights", {}))

        # Stage 3A: Optional adaptive-height hurdle-limbo mode (default False -> zero impact on Stage 2C)
        self.adaptive_height_cfg: Dict[str, Any] = dict(env_cfg.get("adaptive_height", {}))
        self.adaptive_height_enabled: bool = bool(self.adaptive_height_cfg.get("enabled", False))
        self.adaptive_height_version: int = int(self.adaptive_height_cfg.get("version", 2))
        self.bar_thickness_m: float = float(self.adaptive_height_cfg.get("bar_thickness_m", 0.03))
        self.suppress_jump_shaping_on_high_bar: bool = bool(
            self.adaptive_height_cfg.get("suppress_jump_shaping_on_high_bar", True)
        )
        self.fixed_adaptive_heights: Optional[List[float]] = None
        if self.adaptive_height_enabled:
            self.term_base_height = float(self.adaptive_height_cfg.get("min_base_height_m", 0.11))
            self.landing_min_height_m = min(self.landing_min_height_m, self.term_base_height + 0.02)

        # Build Genesis scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=self.substeps),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )

        # Build tartan track, lane markings, and hurdles (Stage 2C L-hurdles or Stage 3A adaptive-height gates)
        self.track: TrackArtifacts = build_track(
            self.scene,
            track_cfg,
            adaptive_height_cfg=self.adaptive_height_cfg if self.adaptive_height_enabled else None,
        )
        self.num_hurdles = len(self.track.hurdle_entities)
        if self.num_hurdles > 1 and self.use_position_mixture and self.position_sampling_cfg:
            raise ValueError("Absolute-position mixture is single-hurdle only.")
        if self.use_spacing_sampling:
            if self.num_hurdles != 3:
                raise ValueError("spacing_sampling requires num_hurdles == 3.")
            if self.use_position_mixture:
                raise ValueError("spacing_sampling cannot be combined with use_position_mixture.")
        self.hurdle_width_m = float(self.track.hurdle_width_m)
        self.finish_line_x = self.track.finish_line_x

        # Load Unitree Go2 robot behind the white start line (x = 0.0)
        self.base_init_pos = torch.tensor([self.start_x, 0.0, 0.42], device=self.device, dtype=torch.float32)
        self.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        self.robot = self.scene.add_entity(
            morph=gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=(self.start_x, 0.0, 0.42),
                quat=(1.0, 0.0, 0.0, 0.0),
            )
        )

        # Optional offscreen camera for headless MP4 recording
        self.cam = None
        self.cam_offset = np.array(eval_cfg.get("camera_offset", [0.6, -2.6, 0.85]), dtype=np.float32)
        self.cam_lookat_offset = np.array(
            eval_cfg.get("camera_lookat_offset", [0.5, 0.0, 0.28]), dtype=np.float32
        )
        if add_camera:
            cam_res = tuple(eval_cfg.get("camera_res", [640, 480]))
            self.cam = self.scene.add_camera(
                res=cam_res,
                pos=tuple(self.cam_offset.tolist()),
                lookat=tuple(self.cam_lookat_offset.tolist()),
                fov=42,
                GUI=False,
            )

        # Build parallel environments
        self.scene.build(n_envs=self.num_envs)

        # Map motor DOF indices & configure PD gains
        self.motors_dof_idx = [self.robot.get_joint(name).dof_idx_local for name in GO2_JOINT_NAMES]
        self.robot.set_dofs_kp([self.kp] * self.num_actions, dofs_idx_local=self.motors_dof_idx)
        self.robot.set_dofs_kv([self.kv] * self.num_actions, dofs_idx_local=self.motors_dof_idx)

        # Resolve 4 foot links (prefer FL/FR/RL/RR_foot; fallback to *_calf + local foot offset)
        self.foot_links: List[Any] = []
        foot_offsets: List[Tuple[float, float, float]] = []
        self.foot_uses_offset: List[bool] = []
        for foot_name, calf_name in zip(GO2_FOOT_LINK_NAMES, GO2_CALF_LINK_NAMES):
            try:
                link = self.robot.get_link(foot_name)
                offset = (0.0, 0.0, 0.0)
                uses_offset = False
            except Exception:
                link = self.robot.get_link(calf_name)
                offset = GO2_CALF_TO_FOOT_OFFSET
                uses_offset = True
            self.foot_links.append(link)
            foot_offsets.append(offset)
            self.foot_uses_offset.append(uses_offset)
        self.foot_local_offset_tensor = torch.tensor(
            foot_offsets, device=self.device, dtype=torch.float32
        )  # (4, 3)

        self.default_dof_pos = torch.tensor(
            [GO2_DEFAULT_JOINT_ANGLES[name] for name in GO2_JOINT_NAMES],
            device=self.device,
            dtype=torch.float32,
        )
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )
        # Front feet (FL, FR) weight 1.0, hind feet (RL, RR) weight 1.5 -> normalized by sum 5.0
        self.foot_clearance_weights = torch.tensor([1.0, 1.0, 1.5, 1.5], device=self.device, dtype=torch.float32) / 5.0

        # Precompute nominal & per-env hurdle X position tensors
        if self.num_hurdles > 0:
            self.hurdle_x_tensor = torch.tensor(
                [p[0] for p in self.track.hurdle_init_positions],
                device=self.device,
                dtype=torch.float32,
            )
            self.hurdle_initial_x = self.hurdle_x_tensor.unsqueeze(0).repeat(self.num_envs, 1)
        else:
            self.hurdle_x_tensor = torch.empty(0, device=self.device, dtype=torch.float32)
            self.hurdle_initial_x = torch.empty((self.num_envs, 0), device=self.device, dtype=torch.float32)

        # Allocate vectorized state buffers
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.dof_vel = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.torques = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)

        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_base_pos_x = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_base_pos_z = torch.full((self.num_envs,), 0.42, device=self.device, dtype=torch.float32)
        self.pos_x_history = torch.full(
            (self.num_envs, self.stall_window_steps), self.start_x, device=self.device, dtype=torch.float32
        )
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.base_roll = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.base_pitch = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.base_yaw = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.world_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        # 4-foot tracking tensors (FL, FR, RL, RR)
        self.foot_pos = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=torch.float32)
        self.prev_foot_pos = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=torch.float32)
        self.foot_in_contact = torch.ones((self.num_envs, 4), device=self.device, dtype=torch.bool)
        self.prev_foot_in_contact = torch.ones((self.num_envs, 4), device=self.device, dtype=torch.bool)
        self.all_feet_airborne_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.hind_liftoff_age = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.foot_state_age = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.foot_vz = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        # Phase84 observation state buffers (independent of Verified judgment)
        self.prev_landing_offset = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.time_since_prev_landing = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_landing_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_landing_hurdle_id = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.flight_crossed_hurdle_id = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.current_airborne_duration = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prefill_partial_episode = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.commands = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.commands[:, 0] = self.target_vx

        # Per-hurdle strict clearance & event buffers
        self.hurdle_foot_passed = torch.zeros((self.num_envs, self.num_hurdles, 4), device=self.device, dtype=torch.bool)
        self.hurdle_foot_clear_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles, 4), device=self.device, dtype=torch.bool
        )
        self.hurdle_foot_cross_clearance = torch.full(
            (self.num_envs, self.num_hurdles, 4), -1.0, device=self.device, dtype=torch.float32
        )
        self.hurdle_worst_margin_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_geometric_pass = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_post_pass_stable_steps = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_post_pass_elapsed_steps = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_contacted = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_knocked = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_bypassed = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_missed = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_failed = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_cleared = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        # Stage 3A adaptive-height per-env bar height & over/under clearance buffers
        init_h_val = float(self.track.hurdle_height_m) if self.num_hurdles > 0 else 0.10
        self.hurdle_bar_top_z = torch.full(
            (self.num_envs, self.num_hurdles), init_h_val, device=self.device, dtype=torch.float32
        )
        self.hurdle_bar_bottom_z = torch.clamp(self.hurdle_bar_top_z - self.bar_thickness_m, min=0.0)
        self.hurdle_over_cleared = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_under_cleared = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_indeterminate_cleared = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_cross_base_z = torch.full(
            (self.num_envs, self.num_hurdles), float("nan"), device=self.device, dtype=torch.float32
        )
        self.hurdle_cross_vx = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32)
        self.newly_limbo_speed_bonus = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        # Stage 3A-v3 full-body envelope, physical/legacy contact confusion, progress & speed-retention buffers
        self.body_top_z = torch.full((self.num_envs,), 0.42, device=self.device, dtype=torch.float32)
        self.prev_body_top_z = torch.full((self.num_envs,), 0.42, device=self.device, dtype=torch.float32)
        self.body_top_vz = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.head_top_z = torch.full((self.num_envs,), 0.42, device=self.device, dtype=torch.float32)
        self.back_top_z = torch.full((self.num_envs,), 0.42, device=self.device, dtype=torch.float32)
        self.ep_max_x = torch.full((self.num_envs,), self.start_x, device=self.device, dtype=torch.float32)
        self.hurdle_physical_bar_contact = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_physical_post_contact = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_legacy_contacted = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_first_contact_link = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_entry_vx_sum = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32)
        self.hurdle_entry_vx_cnt = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32)
        self.hurdle_cross_vx_sum = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32)
        self.hurdle_cross_vx_cnt = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32)
        self.hurdle_under_overlap_seen = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_under_overlap_clean = torch.ones(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.newly_route_quality_progress = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_approach_route_quality = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_passage_speed_bonus = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_recovery_bonus = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_terminal_reason = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Stage 3A-v4: local-overlap under-clear buffers, missed_crossing cause bits, and virtual crouch (V4-L0)
        self.virtual_crouch_cfg: Dict[str, Any] = dict(env_cfg.get("virtual_crouch", {}) or {})
        self.virtual_crouch_enabled: bool = bool(self.virtual_crouch_cfg.get("enabled", False))
        self.virtual_crouch_target_z = torch.full((self.num_envs,), 0.32, device=self.device, dtype=torch.float32)
        self.fixed_virtual_crouch_target_z: Optional[float] = None
        self.bar_depth_m: float = float(env_cfg.get("bar_depth_m", 0.025))
        self.height_tracking_width_m: float = float(env_cfg.get("height_tracking_width_m", 0.035))
        self.v42_cfg: Dict[str, Any] = dict(env_cfg.get("v42", {}) or {})
        self.v42_enabled: bool = bool(self.v42_cfg.get("enabled", False))
        self.v43_cfg: Dict[str, Any] = dict(env_cfg.get("v43", {}) or {})
        self.v43_enabled: bool = bool(self.v43_cfg.get("enabled", False))
        self.newly_fast_under_bonus = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.v44_cfg: Dict[str, Any] = dict(env_cfg.get("v44", {}) or {})
        self.v44_enabled: bool = bool(self.v44_cfg.get("enabled", False))
        self.v44_speed_floor: float = float(self.v44_cfg.get("speed_tracking_floor", 0.0)) if self.v44_enabled else 0.0
        self.v44_target_speed_mps: float = float(self.v44_cfg.get("target_speed_mps", 1.48))
        self.v44_approach_start_dx: float = float(self.v44_cfg.get("approach_start_dx_m", 2.20))
        self.v44_passage_start_dx: float = float(self.v44_cfg.get("passage_start_dx_m", 0.80))
        self.v44_passage_end_dx: float = float(self.v44_cfg.get("passage_end_dx_m", -0.30))
        self.v44_approach_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.v44_passage_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.crouch_peak_excess_max = torch.zeros(
            (self.num_envs, max(self.num_hurdles, 1)), device=self.device, dtype=torch.float32
        )
        self.newly_crouch_peak_excess = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_part_top_z = torch.full((self.num_envs, 3), 0.40, device=self.device, dtype=torch.float32)
        self.part_top_vz = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.v42_local_part_overlap = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.bool)
        self.v42_local_part_margin = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.v42_pred_approach_mask = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.bool)
        self.v42_pred_part_margin = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.hurdle_local_under_overlap_seen = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_local_under_violation = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_under_v31_cleared = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_under_v4_local_cleared = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_missed_cause_bits = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_jump_flight_achieved = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_jump_landed = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_cycle_airborne_crossed = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_strict_jump_landed = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_airborne_bar_landing_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        # Independent physical flight cycle tracker (decoupled from takeoff_active / *_rewarded)
        self.phys_cycle_active = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.phys_cycle_crossed = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.phys_cycle_steps = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long)
        self.hurdle_physical_jump_landed = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_verified_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        # P20-03 diagnostic-only buffers (first torso bar-plane crossing foot height & support flag)
        self.hurdle_cross_recorded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_cross_min_z = torch.full(
            (self.num_envs, self.num_hurdles), float("nan"), device=self.device, dtype=torch.float32
        )
        self.hurdle_cross_support = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_jump_cleared = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_takeoff_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_takeoff_active = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_steps_since_takeoff = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_flight_steps = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long
        )
        self.hurdle_flight_rewarded = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool
        )
        self.hurdle_relax_steps = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.long)
        self.hurdle_penalty_accum = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32
        )
        self.hurdle_approach_accum = torch.zeros(
            (self.num_envs, self.num_hurdles), device=self.device, dtype=torch.float32
        )

        # Per-step event & continuous score buffers
        self.newly_takeoff = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_flight = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_airborne_bar_landing = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_verified_airborne_clearance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_safe_airborne_quality = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_foot_clearance_score = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_foot_worst_margin_score = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.step_foot_approach_score = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_landing_stability_score = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_cleared_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.newly_jump_cleared_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.newly_contacted_weight = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_knocked_weight = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.newly_bypassed_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.newly_missed_crossing = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.in_jump_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.diagnostic_presented_x: Optional[torch.Tensor] = None
        self.phase_scales: Dict[str, torch.Tensor] = {
            name: torch.ones(self.num_envs, device=self.device, dtype=torch.float32)
            for name in PHASE_RELAXED_REWARDS
        }

        self.finished_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.newly_finished = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.physical_fall_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.out_of_lane_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.out_of_lane_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.hurdle_fail_term_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.invalid_finish_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.stalled_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.fell_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Episode reward logging for RSL-RL and learning curve history
        self.episode_sums: Dict[str, torch.Tensor] = {
            name: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            for name in self.reward_weights.keys()
        }
        self.cur_episode_reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.completed_ep_rewards: Deque[float] = deque(maxlen=4096)
        self.completed_ep_lengths: Deque[float] = deque(maxlen=4096)
        self.completed_ep_clean_clears: Deque[float] = deque(maxlen=4096)

        # Per-iteration GPU event counters (zero per-step CPU sync; consumed once per PPO iter)
        self.iter_clean_counts = torch.zeros(max(self.num_hurdles, 1), device=self.device, dtype=torch.long)
        self.iter_legacy_counts = torch.zeros(max(self.num_hurdles, 1), device=self.device, dtype=torch.long)
        self.iter_verified_counts = torch.zeros(max(self.num_hurdles, 1), device=self.device, dtype=torch.long)
        self.iter_finish_count = torch.zeros(1, device=self.device, dtype=torch.long)
        self.iter_safe_airborne_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.extras: Dict[str, Any] = {"observations": {}}

        self.reset()

    def set_hurdle_x_jitter(self, jitter_m: float) -> None:
        """Dynamically update per-env hurdle X randomization half-range for curriculum learning."""
        self.hurdle_x_jitter_m = max(0.0, float(jitter_m))

    def sample_hurdle_positions(self, n_reset: int, hx_nom: float) -> torch.Tensor:
        """Sample per-env hurdle X positions from a validated mixture distribution (prob sum == 1.0)."""
        ps = getattr(self, "position_sampling_cfg", {}) or {}
        p_uniform = float(ps.get("uniform_probability", 0.0))
        p_nominal = float(ps.get("nominal_probability", 0.0))
        weak_bands = list(ps.get("weak_bands", []))

        total_prob = p_uniform + p_nominal + sum(float(b.get("probability", 0.0)) for b in weak_bands)
        if abs(total_prob - 1.0) > 1e-5:
            raise ValueError(
                f"position_sampling probabilities must sum to 1.0 (got {total_prob:.6f})."
            )

        u_range = ps.get("uniform_range_m", [hx_nom - self.hurdle_x_jitter_m, hx_nom + self.hurdle_x_jitter_m])
        u_min, u_max = float(u_range[0]), float(u_range[1])
        nom_x = float(ps.get("nominal_x_m", hx_nom))

        draw = torch.rand(n_reset, device=self.device, dtype=torch.float32)
        out = torch.full((n_reset,), nom_x, device=self.device, dtype=torch.float32)

        cum = 0.0
        if p_uniform > 0.0:
            mask = (draw >= cum) & (draw < cum + p_uniform)
            u_vals = u_min + torch.rand(n_reset, device=self.device, dtype=torch.float32) * (u_max - u_min)
            out = torch.where(mask, u_vals, out)
            cum += p_uniform

        if p_nominal > 0.0:
            mask = (draw >= cum) & (draw < cum + p_nominal)
            out = torch.where(mask, torch.full_like(out, nom_x), out)
            cum += p_nominal

        for idx, band in enumerate(weak_bands):
            p_b = float(band.get("probability", 0.0))
            if p_b <= 0.0:
                continue
            b_min = float(band["x_min_m"])
            b_max = float(band["x_max_m"])
            is_last = idx == len(weak_bands) - 1
            mask = (draw >= cum) if is_last else ((draw >= cum) & (draw < cum + p_b))
            b_vals = b_min + torch.rand(n_reset, device=self.device, dtype=torch.float32) * (b_max - b_min)
            out = torch.where(mask, b_vals, out)
            cum += p_b

        return out

    def _to_tensor(self, arr: Any) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            t = arr.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(arr, device=self.device, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def _read_foot_positions(self) -> torch.Tensor:
        """Read 4 foot world positions without per-step GPU-to-CPU sync."""
        pos_list: List[torch.Tensor] = []
        offsets = getattr(self, "foot_local_offset_tensor", None)
        uses_offset = getattr(self, "foot_uses_offset", None)
        for i, link in enumerate(self.foot_links):
            l_pos = self._to_tensor(link.get_pos())
            if uses_offset is not None and offsets is not None and uses_offset[i]:
                l_quat = self._to_tensor(link.get_quat())
                local_off = offsets[i].unsqueeze(0).expand(l_pos.shape[0], 3)
                l_pos = l_pos + quat_rotate(l_quat, local_off)
            pos_list.append(l_pos)
        return torch.stack(pos_list, dim=1)  # (N, 4, 3)

    def _sync_robot_state(self) -> None:
        self.prev_foot_pos[:] = self.foot_pos
        self.prev_foot_in_contact[:] = self.foot_in_contact
        self.base_pos[:] = self._to_tensor(self.robot.get_pos())
        self.base_quat[:] = self._to_tensor(self.robot.get_quat())
        self.base_roll[:], self.base_pitch[:], self.base_yaw[:] = quat_to_euler_xyz(self.base_quat)
        self.world_lin_vel[:] = self._to_tensor(self.robot.get_vel())
        world_ang_vel = self._to_tensor(self.robot.get_ang())
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.world_lin_vel)
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, world_ang_vel)
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.global_gravity)
        self.dof_pos[:] = self._to_tensor(self.robot.get_dofs_position(dofs_idx_local=self.motors_dof_idx))
        self.dof_vel[:] = self._to_tensor(self.robot.get_dofs_velocity(dofs_idx_local=self.motors_dof_idx))

        self.foot_pos[:] = self._read_foot_positions()
        self.foot_vz[:] = (self.foot_pos[:, :, 2] - self.prev_foot_pos[:, :, 2]) / self.dt
        self.foot_in_contact[:] = self.foot_pos[:, :, 2] <= self.foot_contact_height_thresh
        all_airborne = ~self.foot_in_contact.any(dim=1)
        self.all_feet_airborne_steps = torch.where(
            all_airborne,
            self.all_feet_airborne_steps + 1,
            torch.zeros_like(self.all_feet_airborne_steps),
        )
        hind_liftoff = self.prev_foot_in_contact[:, 2:].any(dim=1) & (~self.foot_in_contact[:, 2:].any(dim=1))
        self.hind_liftoff_age[:] = torch.where(
            hind_liftoff,
            torch.zeros_like(self.hind_liftoff_age),
            torch.clamp(self.hind_liftoff_age + self.dt, max=0.50),
        )
        same_contact = self.foot_in_contact == self.prev_foot_in_contact
        self.foot_state_age[:] = torch.where(
            same_contact,
            torch.clamp(self.foot_state_age + self.dt, max=0.30),
            torch.zeros_like(self.foot_state_age),
        )

    def _reset_phase_scales(self) -> None:
        self.in_jump_phase.zero_()
        for t in self.phase_scales.values():
            t.fill_(1.0)

    def _update_hurdle_metrics(self, physical_fall_now: torch.Tensor) -> None:
        self.newly_takeoff.zero_()
        self.newly_flight.zero_()
        self.newly_airborne_bar_landing.zero_()
        self.newly_verified_airborne_clearance.zero_()
        self.newly_safe_airborne_quality.zero_()
        if hasattr(self, "newly_limbo_speed_bonus"):
            self.newly_limbo_speed_bonus.zero_()
        if hasattr(self, "newly_route_quality_progress"):
            self.newly_route_quality_progress.zero_()
            if hasattr(self, "newly_approach_route_quality"):
                self.newly_approach_route_quality.zero_()
            self.newly_passage_speed_bonus.zero_()
            self.newly_recovery_bonus.zero_()
        if hasattr(self, "newly_crouch_peak_excess"):
            self.newly_crouch_peak_excess.zero_()
        if hasattr(self, "newly_fast_under_bonus"):
            self.newly_fast_under_bonus.zero_()
        self.newly_foot_clearance_score.zero_()
        self.newly_foot_worst_margin_score.zero_()
        self.step_foot_approach_score.zero_()
        self.newly_landing_stability_score.zero_()
        self.newly_cleared_count.zero_()
        self.newly_jump_cleared_count.zero_()
        self.newly_contacted_weight.zero_()
        self.newly_knocked_weight.zero_()
        self.newly_bypassed_count.zero_()
        self.newly_missed_crossing.zero_()
        self._reset_phase_scales()

        ah_on = bool(getattr(self, "adaptive_height_enabled", False))
        ah_v3 = ah_on and int(getattr(self, "adaptive_height_version", 2)) >= 3
        ah_v4 = ah_on and int(getattr(self, "adaptive_height_version", 2)) >= 4
        vc_on = bool(getattr(self, "virtual_crouch_enabled", False))

        robot_x = self.base_pos[:, 0]
        robot_y = self.base_pos[:, 1]
        robot_z = self.base_pos[:, 2]
        vx = self.world_lin_vel[:, 0]
        vz = self.world_lin_vel[:, 2]

        # Stage 3A-v3/v4 & virtual crouch: update full-body envelope even when num_hurdles == 0
        head_pos = None
        back_pos = None
        center_top_z = None
        mono_dx = None
        if ah_v3 or vc_on:
            head_off = torch.tensor([0.27, 0.0, 0.08], device=self.device, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3)
            back_off = torch.tensor([-0.18, 0.0, 0.07], device=self.device, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3)
            ctr_off = torch.tensor([0.0, 0.0, 0.075], device=self.device, dtype=torch.float32).unsqueeze(0).expand(self.num_envs, 3)
            head_pos = self.base_pos + quat_rotate(self.base_quat, head_off)
            back_pos = self.base_pos + quat_rotate(self.base_quat, back_off)
            center_pos = self.base_pos + quat_rotate(self.base_quat, ctr_off)
            head_top_z = head_pos[:, 2]
            back_top_z = back_pos[:, 2]
            center_top_z = center_pos[:, 2]
            body_top_z_now = torch.maximum(torch.maximum(head_top_z, back_top_z), center_top_z)
            self.prev_body_top_z[:] = self.body_top_z
            self.body_top_z[:] = body_top_z_now
            self.body_top_vz[:] = (body_top_z_now - self.prev_body_top_z) / max(self.dt, 1e-4)
            self.head_top_z[:] = head_top_z
            self.back_top_z[:] = back_top_z
            prev_max_x = self.ep_max_x.clone()
            self.ep_max_x[:] = torch.maximum(self.ep_max_x, robot_x)
            mono_dx = torch.clamp(self.ep_max_x - prev_max_x, 0.0, 0.06)

            # Stage 3A-v4.1/v4.2: monotonic crouch_peak_excess event buffer (per-hurdle safe)
            if hasattr(self, "newly_crouch_peak_excess") and hasattr(self, "crouch_peak_excess_max"):
                pcmd = self.compute_posture_command()
                in_cw = pcmd["in_crouch_window"]
                ceil_bot = pcmd["ceiling_bot_z"]
                cur_exc = torch.where(
                    in_cw,
                    torch.relu(self.body_top_z + 0.015 - ceil_bot),
                    torch.zeros_like(self.body_top_z),
                )
                if self.crouch_peak_excess_max.ndim == 2:
                    if self.num_hurdles > 0:
                        _, _, pk_tidx = self._get_active_hurdle_targets_with_idx()
                        pk_idx_col = pk_tidx.unsqueeze(1)
                    else:
                        pk_idx_col = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.long)
                    prev_peak = self.crouch_peak_excess_max.gather(1, pk_idx_col).squeeze(1)
                    new_peak = torch.where(in_cw, torch.maximum(prev_peak, cur_exc), prev_peak)
                    self.crouch_peak_excess_max.scatter_(1, pk_idx_col, new_peak.unsqueeze(1))
                else:
                    prev_peak = self.crouch_peak_excess_max.clone()
                    new_peak = torch.where(in_cw, torch.maximum(prev_peak, cur_exc), prev_peak)
                    self.crouch_peak_excess_max[:] = new_peak
                delta_peak = torch.relu(new_peak - prev_peak)
                self.newly_crouch_peak_excess[:] = torch.clamp(delta_peak / 0.03, 0.0, 3.0)

            # Stage 3A-v4.2: per-part local & predicted headroom margins (head, center, back)
            if hasattr(self, "prev_part_top_z") and hasattr(self, "part_top_vz"):
                part_top_now = torch.stack([head_top_z, center_top_z, back_top_z], dim=-1)
                self.part_top_vz[:] = (part_top_now - self.prev_part_top_z) / max(self.dt, 1e-4)
                self.prev_part_top_z[:] = part_top_now
                if bool(getattr(self, "v42_enabled", False)) and self.num_hurdles > 0 and hasattr(self, "hurdle_bar_bottom_z"):
                    has_act_v42, target_hx_v42, tidx_v42 = self._get_active_hurdle_targets_with_idx()
                    bar_bot_col = self.hurdle_bar_bottom_z.gather(1, tidx_v42.unsqueeze(1))  # (N, 1)
                    hx_v42_col = target_hx_v42.unsqueeze(1)
                    part_x = torch.stack([head_pos[:, 0], robot_x, back_pos[:, 0]], dim=-1)
                    bar_half_d = 0.5 * float(getattr(self, "bar_depth_m", 0.025))
                    part_half_x = torch.tensor(
                        [0.075 + bar_half_d, 0.140 + bar_half_d, 0.120 + bar_half_d],
                        device=self.device,
                        dtype=torch.float32,
                    ).unsqueeze(0)
                    self.v42_local_part_overlap[:] = has_act_v42.unsqueeze(1) & (torch.abs(part_x - hx_v42_col) <= part_half_x)
                    self.v42_local_part_margin[:] = bar_bot_col - part_top_now

                    dx_part = hx_v42_col - part_x
                    self.v42_pred_approach_mask[:] = has_act_v42.unsqueeze(1) & (dx_part > 0.0) & (dx_part <= 1.20)
                    vx_safe_col = torch.clamp(vx, min=0.50).unsqueeze(1)
                    ttc = torch.clamp(dx_part / vx_safe_col, 0.0, 0.20)
                    pred_top = part_top_now + self.part_top_vz * ttc
                    self.v42_pred_part_margin[:] = bar_bot_col - pred_top
                elif hasattr(self, "v42_local_part_overlap"):
                    self.v42_local_part_overlap.zero_()
                    self.v42_pred_approach_mask.zero_()

            # Stage 3A-v4.4: continuous blue-bar approach & passage masks (retained across target switch)
            if bool(getattr(self, "v44_enabled", False)) and self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
                dx_all_v44 = self.hurdle_initial_x - robot_x.unsqueeze(1)  # (N, H)
                is_blue_v44 = self.hurdle_bar_top_z >= 0.36
                pass_any = (
                    is_blue_v44
                    & (dx_all_v44 <= self.v44_passage_start_dx)
                    & (dx_all_v44 >= self.v44_passage_end_dx)
                ).any(dim=1)
                appr_any = (
                    is_blue_v44
                    & (dx_all_v44 <= self.v44_approach_start_dx)
                    & (dx_all_v44 > self.v44_passage_start_dx)
                ).any(dim=1)
                self.v44_passage_mask[:] = pass_any
                self.v44_approach_mask[:] = appr_any & (~pass_any)
            elif hasattr(self, "v44_approach_mask"):
                self.v44_approach_mask.zero_()
                self.v44_passage_mask.zero_()

        if self.num_hurdles == 0:
            return

        bar_z = float(self.track.hurdle_height_m)
        half_valid_y = max(0.05, self.hurdle_width_m * 0.5 - 0.08)

        # H03: true liftoff transition for hind feet & landing transition after airborne flight
        hind_takeoff_transition = self.prev_foot_in_contact[:, 2:].any(dim=1) & (~self.foot_in_contact[:, 2:].any(dim=1))
        any_foot_contact_now = self.foot_in_contact.any(dim=1)
        all_airborne_now = ~any_foot_contact_now
        all_airborne_prev = ~self.prev_foot_in_contact.any(dim=1)

        # Phase84 continuous airborne duration & previous-hurdle landing history (independent of Verified)
        has_phase84_landing = hasattr(self, "current_airborne_duration")
        prev_air_dur = None
        if has_phase84_landing:
            prev_air_dur = self.current_airborne_duration.clone()
            self.current_airborne_duration = torch.where(
                all_airborne_now,
                self.current_airborne_duration + self.dt,
                torch.zeros_like(self.current_airborne_duration),
            )
            self.time_since_prev_landing = torch.where(
                self.prev_landing_valid,
                self.time_since_prev_landing + self.dt,
                torch.zeros_like(self.time_since_prev_landing),
            )
            # Clear flight_crossed_hurdle_id at the start of a new airborne cycle
            if hasattr(self, "flight_crossed_hurdle_id"):
                new_flight_start = all_airborne_now & (~all_airborne_prev)
                self.flight_crossed_hurdle_id = torch.where(
                    new_flight_start,
                    torch.full_like(self.flight_crossed_hurdle_id, -1),
                    self.flight_crossed_hurdle_id,
                )

        w_contact = float(self.reward_weights.get("hurdle_contact", -5.0))
        w_knock = float(self.reward_weights.get("hurdle_knockdown", -8.0))
        w_approach = max(float(self.reward_weights.get("foot_approach", 0.0)), 1e-6)
        pen_floor = float(self.hurdle_penalty_floor)  # e.g. -8.0

        any_relax_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        for h_idx, entity in enumerate(self.track.hurdle_entities):
            _hx_nom, hy, _hz = self.track.hurdle_init_positions[h_idx]
            hx = self.hurdle_initial_x[:, h_idx]  # (N,) per-env hurdle X position
            hx_col = hx.unsqueeze(1)  # (N, 1)
            h_pos = self._to_tensor(entity.get_pos())
            h_quat = self._to_tensor(entity.get_quat())

            # CRITICAL-02: snapshot active mask BEFORE updating hurdle_failed this step
            active_before = (~self.hurdle_cleared[:, h_idx]) & (~self.hurdle_failed[:, h_idx])

            up_z = quat_local_up_z(h_quat)
            disp_x = torch.abs(h_pos[:, 0] - hx)
            disp_xy = torch.sqrt((h_pos[:, 0] - hx) ** 2 + (h_pos[:, 1] - hy) ** 2)

            # 1. Contact & knockdown detection with duplicate penalty floor cap (-8.0 per hurdle)
            if ah_on:
                bar_top_vec = self.hurdle_bar_top_z[:, h_idx]  # (N,)
                bar_bot_vec = self.hurdle_bar_bottom_z[:, h_idx]  # (N,)
                bar_ctr_vec = bar_top_vec - 0.5 * float(getattr(self, "bar_thickness_m", 0.03))
                bar_z_col = bar_top_vec.unsqueeze(1)  # (N, 1)
                half_w = max(0.20, self.hurdle_width_m * 0.5)
                curr_fx_tmp = self.foot_pos[:, :, 0]
                curr_fy_tmp = self.foot_pos[:, :, 1]
                curr_fz_tmp = self.foot_pos[:, :, 2]

                torso_hit_legacy = (
                    (torch.abs(robot_x - hx) <= 0.24)
                    & (torch.abs(robot_y - hy) <= half_w)
                    & ((robot_z + 0.045) > bar_bot_vec)
                    & ((robot_z - 0.045) < bar_top_vec)
                )
                foot_hit_legacy = (
                    (torch.abs(curr_fx_tmp - hx_col) <= 0.03)
                    & (torch.abs(curr_fy_tmp - hy) <= half_w)
                    & ((curr_fz_tmp + self.foot_radius) > bar_bot_vec.unsqueeze(1))
                    & ((curr_fz_tmp - self.foot_radius) < bar_top_vec.unsqueeze(1))
                ).any(dim=1)
                knocked_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

                if ah_v3 and head_pos is not None and back_pos is not None and center_top_z is not None:
                    legacy_contact_now = torso_hit_legacy | foot_hit_legacy
                    self.hurdle_legacy_contacted[:, h_idx] |= legacy_contact_now

                    head_bar_hit = (
                        (torch.abs(head_pos[:, 0] - hx) <= 0.075)
                        & (torch.abs(head_pos[:, 1] - hy) <= half_w)
                        & (self.head_top_z > bar_bot_vec)
                        & ((head_pos[:, 2] - 0.08) < bar_top_vec)
                    )
                    back_bar_hit = (
                        (torch.abs(back_pos[:, 0] - hx) <= 0.14)
                        & (torch.abs(back_pos[:, 1] - hy) <= half_w)
                        & (self.back_top_z > bar_bot_vec)
                        & ((back_pos[:, 2] - 0.07) < bar_top_vec)
                    )
                    torso_bar_hit = (
                        (torch.abs(robot_x - hx) <= 0.22)
                        & (torch.abs(robot_y - hy) <= half_w)
                        & (center_top_z > bar_bot_vec)
                        & ((robot_z - 0.055) < bar_top_vec)
                    )
                    thigh_pos = 0.5 * (self.base_pos.unsqueeze(1) + self.foot_pos)
                    thigh_bar_hit = (
                        (torch.abs(thigh_pos[:, :, 0] - hx_col) <= 0.045)
                        & (torch.abs(thigh_pos[:, :, 1] - hy) <= half_w)
                        & ((thigh_pos[:, :, 2] + 0.03) > bar_bot_vec.unsqueeze(1))
                        & ((thigh_pos[:, :, 2] - 0.03) < bar_top_vec.unsqueeze(1))
                    ).any(dim=1)
                    foot_bar_hit = (
                        (torch.abs(curr_fx_tmp - hx_col) <= 0.035)
                        & (torch.abs(curr_fy_tmp - hy) <= half_w)
                        & ((curr_fz_tmp + self.foot_radius) > bar_bot_vec.unsqueeze(1))
                        & ((curr_fz_tmp - self.foot_radius) < bar_top_vec.unsqueeze(1))
                    ).any(dim=1)
                    phys_bar_hit = head_bar_hit | back_bar_hit | torso_bar_hit | thigh_bar_hit | foot_bar_hit

                    post_y = max(0.30, self.hurdle_width_m * 0.5)
                    post_h = float(getattr(self, "adaptive_height_cfg", {}).get("post_height_m", 0.44))
                    post_hit_body = (
                        (torch.abs(robot_x - hx) <= 0.24)
                        & (torch.abs(torch.abs(robot_y - hy) - post_y) <= 0.14)
                        & (robot_z < post_h)
                    )
                    post_hit_foot = (
                        (torch.abs(curr_fx_tmp - hx_col) <= 0.04)
                        & (torch.abs(torch.abs(curr_fy_tmp - hy) - post_y) <= 0.05)
                        & (curr_fz_tmp < post_h)
                    ).any(dim=1)
                    phys_post_hit = post_hit_body | post_hit_foot

                    self.hurdle_physical_bar_contact[:, h_idx] |= phys_bar_hit
                    self.hurdle_physical_post_contact[:, h_idx] |= phys_post_hit

                    # Latch first_contact_link code: 1=head, 2=back_torso, 3=thigh_calf, 4=foot, 5=post
                    no_link_yet = self.hurdle_first_contact_link[:, h_idx] == 0
                    link_code = torch.zeros_like(self.hurdle_first_contact_link[:, h_idx])
                    link_code = torch.where(phys_post_hit, torch.full_like(link_code, 5), link_code)
                    link_code = torch.where(foot_bar_hit & (link_code == 0), torch.full_like(link_code, 4), link_code)
                    link_code = torch.where(thigh_bar_hit & (link_code == 0), torch.full_like(link_code, 3), link_code)
                    link_code = torch.where((back_bar_hit | torso_bar_hit) & (link_code == 0), torch.full_like(link_code, 2), link_code)
                    link_code = torch.where(head_bar_hit, torch.full_like(link_code, 1), link_code)
                    self.hurdle_first_contact_link[:, h_idx] = torch.where(
                        no_link_yet & (link_code > 0),
                        link_code,
                        self.hurdle_first_contact_link[:, h_idx],
                    )

                    contacted_now = phys_bar_hit | phys_post_hit
                    suppress_jump = None
                else:
                    contacted_now = torso_hit_legacy | foot_hit_legacy
                    high_bar_mask = bar_top_vec >= 0.26
                    suppress_jump = high_bar_mask & bool(getattr(self, "suppress_jump_shaping_on_high_bar", True))
            else:
                bar_top_vec = None
                bar_bot_vec = None
                bar_ctr_vec = None
                bar_z_col = bar_z
                knocked_now = (up_z < self.hurdle_knock_cos_thresh) | (disp_x > self.hurdle_knock_disp_m)
                contacted_now = knocked_now | (up_z < self.hurdle_contact_cos_thresh) | (disp_xy > self.hurdle_contact_disp_m)
                suppress_jump = None

            newly_knocked = knocked_now & (~self.hurdle_knocked[:, h_idx])
            newly_contacted = contacted_now & (~self.hurdle_contacted[:, h_idx]) & (~newly_knocked)

            self.hurdle_contacted[:, h_idx] |= contacted_now
            self.hurdle_knocked[:, h_idx] |= knocked_now

            # Apply contact penalty capped at pen_floor
            if w_contact < 0.0:
                rem_budget = torch.clamp(pen_floor - self.hurdle_penalty_accum[:, h_idx], max=0.0)
                applied_c = torch.where(
                    newly_contacted,
                    torch.maximum(torch.full_like(rem_budget, w_contact), rem_budget),
                    torch.zeros_like(rem_budget),
                )
                self.hurdle_penalty_accum[:, h_idx] += applied_c
                self.newly_contacted_weight += applied_c / w_contact

            # Apply knockdown penalty capped at pen_floor
            if w_knock < 0.0:
                rem_budget = torch.clamp(pen_floor - self.hurdle_penalty_accum[:, h_idx], max=0.0)
                applied_k = torch.where(
                    newly_knocked,
                    torch.maximum(torch.full_like(rem_budget, w_knock), rem_budget),
                    torch.zeros_like(rem_budget),
                )
                self.hurdle_penalty_accum[:, h_idx] += applied_k
                self.newly_knocked_weight += applied_k / w_knock

            # 2. Interpolated 4-foot crossing using foot-bottom height (H01) & lateral bypass
            prev_fx = self.prev_foot_pos[:, :, 0]
            curr_fx = self.foot_pos[:, :, 0]
            crossed = (prev_fx < hx_col) & (curr_fx >= hx_col)
            denom = torch.where(crossed, curr_fx - prev_fx, torch.ones_like(curr_fx))
            alpha = torch.clamp((hx_col - prev_fx) / denom, 0.0, 1.0)
            cross_y = self.prev_foot_pos[:, :, 1] + alpha * (self.foot_pos[:, :, 1] - self.prev_foot_pos[:, :, 1])
            cross_z = self.prev_foot_pos[:, :, 2] + alpha * (self.foot_pos[:, :, 2] - self.prev_foot_pos[:, :, 2])
            foot_bottom_z = cross_z - self.foot_radius
            clearance = foot_bottom_z - bar_z_col

            in_y_bounds = torch.abs(cross_y - hy) <= half_valid_y
            foot_side_bypass = (crossed & (~in_y_bounds)).any(dim=1)
            torso_in_zone = (torch.abs(robot_x - hx) <= 0.35) | ((self.last_base_pos_x < hx) & (robot_x >= hx))
            torso_side_bypass = torso_in_zone & (torch.abs(robot_y - hy) > self.torso_bypass_y_m)
            bypassed_now = foot_side_bypass | torso_side_bypass

            newly_bypassed = bypassed_now & (~self.hurdle_bypassed[:, h_idx]) & (~self.hurdle_cleared[:, h_idx])
            self.hurdle_bypassed[:, h_idx] |= bypassed_now & (~self.hurdle_cleared[:, h_idx])
            self.newly_bypassed_count += newly_bypassed.long()

            # Mark permanent failure if contacted, knocked, or bypassed before clearance
            self.hurdle_failed[:, h_idx] |= (
                (self.hurdle_contacted[:, h_idx] | self.hurdle_knocked[:, h_idx] | self.hurdle_bypassed[:, h_idx])
                & (~self.hurdle_cleared[:, h_idx])
            )

            # Shaping uses pre-contact active mask (except bypass) so partial clearance isn't wiped on contact step
            shaping_active = active_before & (~bypassed_now)
            active = (~self.hurdle_cleared[:, h_idx]) & (~self.hurdle_failed[:, h_idx])

            # H05 + HIGH-03: Mixed sigmoid foot clearance quality (50% min_clearance + 50% target_clearance)
            rewardable_cross = (
                crossed & in_y_bounds & shaping_active.unsqueeze(1) & (~self.hurdle_foot_clear_rewarded[:, h_idx])
            )
            self.hurdle_foot_clear_rewarded[:, h_idx] |= rewardable_cross
            self.hurdle_foot_cross_clearance[:, h_idx] = torch.where(
                rewardable_cross,
                clearance,
                self.hurdle_foot_cross_clearance[:, h_idx],
            )
            sigmoid_quality = 0.5 * torch.sigmoid(
                (clearance - self.min_foot_clearance_m) / 0.012
            ) + 0.5 * torch.sigmoid(
                (clearance - self.target_foot_clearance_m) / max(self.clearance_sigmoid_width_m, 1e-4)
            )
            weighted_quality = (
                rewardable_cross.to(dtype=torch.float32) * sigmoid_quality * self.foot_clearance_weights.unsqueeze(0)
            ).sum(dim=1)
            if suppress_jump is not None:
                weighted_quality = torch.where(suppress_jump, torch.zeros_like(weighted_quality), weighted_quality)
            self.newly_foot_clearance_score += weighted_quality

            # Strict geometric foot pass still requires active (no contact/knockdown) & clearance >= 0.015m
            valid_foot_cross = crossed & in_y_bounds & (clearance >= self.min_foot_clearance_m) & active.unsqueeze(1)
            self.hurdle_foot_passed[:, h_idx] |= valid_foot_cross

            # H05: Continuous foot_approach reward in [0.0, window]m before hurdle (capped at foot_approach_cap)
            if float(self.reward_weights.get("foot_approach", 0.0)) > 0.0:
                d_feet = hx_col - curr_fx  # (N, 4)
                c_feet = (self.foot_pos[:, :, 2] - self.foot_radius) - bar_z_col
                in_app_window = (
                    (d_feet >= 0.0)
                    & (d_feet <= self.foot_approach_window_m)
                    & (~self.hurdle_foot_passed[:, h_idx])
                    & shaping_active.unsqueeze(1)
                    & (vx >= 0.70).unsqueeze(1)
                )
                if suppress_jump is not None:
                    in_app_window = in_app_window & (~suppress_jump.unsqueeze(1))
                raw_app = torch.where(
                    in_app_window,
                    torch.exp(-(((d_feet - self.foot_approach_peak_m) / self.foot_approach_sigma_m) ** 2))
                    * torch.sigmoid((c_feet - self.min_foot_clearance_m) / 0.012),
                    torch.zeros_like(d_feet),
                ).sum(dim=1)
                step_rew_val = raw_app * self.dt * w_approach
                rem_app_cap = torch.clamp(self.foot_approach_cap - self.hurdle_approach_accum[:, h_idx], min=0.0)
                capped_rew_val = torch.minimum(step_rew_val, rem_app_cap)
                self.hurdle_approach_accum[:, h_idx] += capped_rew_val
                self.step_foot_approach_score += capped_rew_val / (self.dt * w_approach)

            # 3. Single-cycle takeoff -> airborne flight -> landing event tracking (HIGH-04)
            dx_to_hurdle = hx - robot_x
            takeoff_cond = (
                active
                & (~self.hurdle_takeoff_active[:, h_idx])
                & (~self.hurdle_jump_flight_achieved[:, h_idx])
                & (dx_to_hurdle >= 0.15)
                & (dx_to_hurdle <= 0.85)
                & (vx >= 0.70)
                & hind_takeoff_transition
                & (vz > 0.30)
            )
            if suppress_jump is not None:
                takeoff_cond = takeoff_cond & (~suppress_jump)
            newly_takeoff_reward = takeoff_cond & (~self.hurdle_takeoff_rewarded[:, h_idx])
            self.hurdle_takeoff_rewarded[:, h_idx] |= newly_takeoff_reward
            self.newly_takeoff += newly_takeoff_reward.to(dtype=torch.float32)

            # Start new takeoff cycle
            self.hurdle_takeoff_active[:, h_idx] = torch.where(
                takeoff_cond, torch.ones_like(takeoff_cond), self.hurdle_takeoff_active[:, h_idx]
            )
            self.hurdle_steps_since_takeoff[:, h_idx] = torch.where(
                takeoff_cond,
                torch.zeros_like(self.hurdle_steps_since_takeoff[:, h_idx]),
                self.hurdle_steps_since_takeoff[:, h_idx] + self.hurdle_takeoff_active[:, h_idx].long(),
            )
            self.hurdle_flight_steps[:, h_idx] = torch.where(
                takeoff_cond,
                all_airborne_now.long(),
                torch.where(
                    self.hurdle_takeoff_active[:, h_idx] & all_airborne_now,
                    self.hurdle_flight_steps[:, h_idx] + 1,
                    torch.where(
                        self.hurdle_takeoff_active[:, h_idx] & (~self.hurdle_jump_flight_achieved[:, h_idx]),
                        torch.zeros_like(self.hurdle_flight_steps[:, h_idx]),
                        self.hurdle_flight_steps[:, h_idx],
                    ),
                ),
            )

            # Flight achieved within max_takeoff_to_flight_steps (0.20s) and valid duration [0.06s, 0.45s]
            flight_cond = (
                active
                & self.hurdle_takeoff_active[:, h_idx]
                & (~self.hurdle_jump_flight_achieved[:, h_idx])
                & (self.hurdle_steps_since_takeoff[:, h_idx] <= self.max_takeoff_to_flight_steps)
                & (torch.abs(dx_to_hurdle) < 0.45)
                & (self.hurdle_flight_steps[:, h_idx] >= self.min_flight_steps)
                & (self.hurdle_flight_steps[:, h_idx] <= self.max_flight_steps)
            )
            if suppress_jump is not None:
                flight_cond = flight_cond & (~suppress_jump)
            newly_flight_reward = flight_cond & (~self.hurdle_flight_rewarded[:, h_idx])
            self.hurdle_flight_rewarded[:, h_idx] |= newly_flight_reward
            self.hurdle_jump_flight_achieved[:, h_idx] |= flight_cond
            self.newly_flight += newly_flight_reward.to(dtype=torch.float32)

            # Invalidate excessively long flight (> 0.45s)
            flight_too_long = self.hurdle_jump_flight_achieved[:, h_idx] & (
                self.hurdle_flight_steps[:, h_idx] > self.max_flight_steps
            )
            self.hurdle_jump_flight_achieved[:, h_idx] &= ~flight_too_long

            # Strict in-cycle airborne bar-plane crossing (torso crosses hx forward while fully airborne)
            airborne_cross_now = (
                self.hurdle_takeoff_active[:, h_idx]
                & all_airborne_prev
                & all_airborne_now
                & (self.last_base_pos_x < hx)
                & (robot_x >= hx)
                & (vx > 0.0)
                & (~contacted_now)
            )
            self.hurdle_cycle_airborne_crossed[:, h_idx] |= airborne_cross_now

            # Landing event: after valid airborne flight in this cycle, any foot touches back down
            landing_event = (
                self.hurdle_takeoff_active[:, h_idx]
                & self.hurdle_jump_flight_achieved[:, h_idx]
                & any_foot_contact_now
            )
            self.hurdle_jump_landed[:, h_idx] |= landing_event

            valid_cycle_landing = (
                landing_event
                & self.hurdle_cycle_airborne_crossed[:, h_idx]
                & (self.hurdle_flight_steps[:, h_idx] >= self.min_flight_steps)
                & (self.hurdle_flight_steps[:, h_idx] <= self.max_flight_steps)
                & (~self.hurdle_contacted[:, h_idx])
                & (~self.hurdle_failed[:, h_idx])
            )
            self.hurdle_strict_jump_landed[:, h_idx] |= valid_cycle_landing
            newly_abl = valid_cycle_landing & (~self.hurdle_airborne_bar_landing_rewarded[:, h_idx])
            self.hurdle_airborne_bar_landing_rewarded[:, h_idx] |= newly_abl
            self.newly_airborne_bar_landing += newly_abl.to(dtype=torch.float32)

            # Expire takeoff cycle if landed, timed out, touched down before flight, or flight too long
            # (Legacy v5 behavior preserved: do NOT clear hurdle_jump_flight_achieved / hurdle_jump_landed)
            cycle_expired = (
                landing_event
                | flight_too_long
                | (
                    self.hurdle_takeoff_active[:, h_idx]
                    & (~self.hurdle_jump_flight_achieved[:, h_idx])
                    & (
                        (self.hurdle_steps_since_takeoff[:, h_idx] > self.max_takeoff_to_flight_steps)
                        | ((self.hurdle_steps_since_takeoff[:, h_idx] >= 1) & any_foot_contact_now)
                    )
                )
            )
            self.hurdle_takeoff_active[:, h_idx] &= ~cycle_expired

            # 3b. Independent physical flight cycle tracker (purely from all-feet airborne state)
            self.phys_cycle_active[:, h_idx] |= all_airborne_now
            self.phys_cycle_steps[:, h_idx] = torch.where(
                all_airborne_now,
                self.phys_cycle_steps[:, h_idx] + 1,
                self.phys_cycle_steps[:, h_idx],
            )
            bar_cross = (self.last_base_pos_x < hx) & (robot_x >= hx) & (robot_x > self.last_base_pos_x)
            cross_alpha = torch.clamp(
                (hx - self.last_base_pos_x) / torch.clamp(robot_x - self.last_base_pos_x, min=1e-6),
                0.0,
                1.0,
            )
            foot_z_at_cross = self.prev_foot_pos[:, :, 2] + cross_alpha.unsqueeze(1) * (
                self.foot_pos[:, :, 2] - self.prev_foot_pos[:, :, 2]
            )
            # P20-03 diagnostic only: record first torso bar-plane crossing min foot z & support flag
            first_bar_cross = bar_cross & (~self.hurdle_cross_recorded[:, h_idx])
            cross_min_z_now = foot_z_at_cross.amin(dim=1)
            self.hurdle_cross_min_z[:, h_idx] = torch.where(
                first_bar_cross, cross_min_z_now, self.hurdle_cross_min_z[:, h_idx]
            )
            self.hurdle_cross_support[:, h_idx] = torch.where(
                first_bar_cross,
                cross_min_z_now <= self.foot_contact_height_thresh,
                self.hurdle_cross_support[:, h_idx],
            )
            self.hurdle_cross_recorded[:, h_idx] |= first_bar_cross
            if hasattr(self, "hurdle_cross_base_z"):
                prev_bz = getattr(self, "last_base_pos_z", robot_z)
                base_z_at_cross = prev_bz + cross_alpha * (robot_z - prev_bz)
                self.hurdle_cross_base_z[:, h_idx] = torch.where(
                    first_bar_cross, base_z_at_cross, self.hurdle_cross_base_z[:, h_idx]
                )
                self.hurdle_cross_vx[:, h_idx] = torch.where(
                    first_bar_cross, vx, self.hurdle_cross_vx[:, h_idx]
                )
            all_feet_air_at_cross = (foot_z_at_cross > self.foot_contact_height_thresh).all(dim=1)
            phys_cross_now = self.phys_cycle_active[:, h_idx] & bar_cross & all_feet_air_at_cross & (~contacted_now)
            self.phys_cycle_crossed[:, h_idx] |= phys_cross_now
            if hasattr(self, "flight_crossed_hurdle_id"):
                airborne_bar_cross = (all_airborne_prev | all_airborne_now) & bar_cross & all_feet_air_at_cross
                self.flight_crossed_hurdle_id = torch.where(
                    airborne_bar_cross,
                    torch.full_like(self.flight_crossed_hurdle_id, h_idx),
                    self.flight_crossed_hurdle_id,
                )

            flight_end = all_airborne_prev & (~all_airborne_now)
            phys_valid_landing = (
                flight_end
                & self.phys_cycle_active[:, h_idx]
                & self.phys_cycle_crossed[:, h_idx]
                & (self.phys_cycle_steps[:, h_idx] >= self.min_flight_steps)
                & (self.phys_cycle_steps[:, h_idx] <= self.max_flight_steps)
                & (~self.hurdle_contacted[:, h_idx])
                & (~self.hurdle_failed[:, h_idx])
            )
            self.hurdle_physical_jump_landed[:, h_idx] |= phys_valid_landing
            self.phys_cycle_active[:, h_idx] &= ~flight_end
            self.phys_cycle_crossed[:, h_idx] &= ~flight_end
            self.phys_cycle_steps[:, h_idx] = torch.where(
                flight_end,
                torch.zeros_like(self.phys_cycle_steps[:, h_idx]),
                self.phys_cycle_steps[:, h_idx],
            )

            # 4. Geometric pass: Stage 2C (over only) vs Stage 3A (over OR under limbo)
            all_feet_passed = self.hurdle_foot_passed[:, h_idx].all(dim=1)
            all_feet_clear_x = (curr_fx > (hx_col + self.foot_pass_margin_x_m)).all(dim=1)

            # Stage 3A-v3: entry/cross velocity accumulation & autonomous route_quality_progress (anti-loitering)
            if ah_v3 and bar_top_vec is not None and bar_bot_vec is not None and mono_dx is not None:
                in_entry = active & (dx_to_hurdle >= 0.80) & (dx_to_hurdle <= 1.50)
                self.hurdle_entry_vx_sum[:, h_idx] += torch.where(in_entry, vx, torch.zeros_like(vx))
                self.hurdle_entry_vx_cnt[:, h_idx] += in_entry.long()
                in_cross_zone = active & (torch.abs(dx_to_hurdle) <= 0.30)
                self.hurdle_cross_vx_sum[:, h_idx] += torch.where(in_cross_zone, vx, torch.zeros_like(vx))
                self.hurdle_cross_vx_cnt[:, h_idx] += in_cross_zone.long()

                in_overlap = active & (torch.abs(robot_x - hx) <= 0.25)
                self.hurdle_under_overlap_seen[:, h_idx] |= in_overlap & (self.body_top_z < bar_bot_vec)
                self.hurdle_under_overlap_clean[:, h_idx] &= (~in_overlap) | (self.body_top_z < bar_bot_vec)

                # Stage 3A-v4: part-local overlap check (unified bar_half_d = bar_depth_m / 2)
                if head_pos is not None and back_pos is not None and center_top_z is not None and hasattr(self, "hurdle_local_under_violation"):
                    bar_half_d = 0.5 * float(getattr(self, "bar_depth_m", 0.025))
                    head_ov = active & (torch.abs(head_pos[:, 0] - hx) <= (0.075 + bar_half_d))
                    ctr_ov = active & (torch.abs(robot_x - hx) <= (0.140 + bar_half_d))
                    back_ov = active & (torch.abs(back_pos[:, 0] - hx) <= (0.120 + bar_half_d))
                    any_loc_ov = head_ov | ctr_ov | back_ov
                    loc_viol = (
                        (head_ov & (self.head_top_z >= bar_bot_vec))
                        | (ctr_ov & (center_top_z >= bar_bot_vec))
                        | (back_ov & (self.back_top_z >= bar_bot_vec))
                    )
                    self.hurdle_local_under_overlap_seen[:, h_idx] |= any_loc_ov
                    self.hurdle_local_under_violation[:, h_idx] |= loc_viol

                in_rqp = active & (dx_to_hurdle >= -0.30) & (dx_to_hurdle <= 1.50) & (mono_dx > 0.0)
                if in_rqp.any():
                    min_foot_bot = (self.foot_pos[:, :, 2] - self.foot_radius).amin(dim=1)
                    q_over = torch.sigmoid((min_foot_bot - bar_top_vec - 0.015) / 0.025)
                    q_under = torch.sigmoid((bar_bot_vec - self.body_top_z - 0.020) / 0.025)
                    q_best = torch.maximum(q_over, q_under)
                    self.newly_route_quality_progress += torch.where(
                        in_rqp, q_best * (mono_dx / 1.80), torch.zeros_like(q_best)
                    )

                # Stage 3A-v3.1: early approach_route_quality in dx in [0.40, 1.50]m (anti-loitering, speed-gated)
                if hasattr(self, "newly_approach_route_quality"):
                    in_arq = active & (dx_to_hurdle >= 0.40) & (dx_to_hurdle <= 1.50) & (mono_dx > 0.0)
                    if in_arq.any():
                        pred_top = self.body_top_z + 0.08 * torch.clamp(self.body_top_vz, -3.0, 3.0)
                        under_m = bar_bot_vec - pred_top
                        q_u_early = torch.sigmoid((under_m - 0.015) / 0.040)
                        min_foot_bot_e = (self.foot_pos[:, :, 2] - self.foot_radius).amin(dim=1)
                        q_o_early = torch.sigmoid((min_foot_bot_e - bar_top_vec - 0.015) / 0.040)
                        q_early = torch.maximum(q_u_early, q_o_early)
                        speed_gate = torch.clamp((vx - 0.60) / 0.80, 0.0, 1.0)
                        self.newly_approach_route_quality += torch.where(
                            in_arq, q_early * speed_gate * (mono_dx / 1.10), torch.zeros_like(q_early)
                        )

            if ah_on and bar_ctr_vec is not None and hasattr(self, "hurdle_cross_base_z"):
                cross_bz = self.hurdle_cross_base_z[:, h_idx]
                has_cross = self.hurdle_cross_recorded[:, h_idx] & torch.isfinite(cross_bz)
                over_geom = active & all_feet_passed & all_feet_clear_x & ((~has_cross) | (cross_bz >= bar_ctr_vec))
                if ah_v3 and back_pos is not None:
                    full_body_exited = (
                        active & all_feet_clear_x & (back_pos[:, 0] > (hx + 0.05)) & (robot_x > (hx + 0.20))
                    )
                    under_geom_v31 = (
                        full_body_exited
                        & has_cross
                        & (cross_bz < bar_ctr_vec)
                        & self.hurdle_under_overlap_seen[:, h_idx]
                        & self.hurdle_under_overlap_clean[:, h_idx]
                        & (~self.hurdle_physical_bar_contact[:, h_idx])
                        & (~self.hurdle_physical_post_contact[:, h_idx])
                    )
                    if ah_v4 and hasattr(self, "hurdle_local_under_violation"):
                        under_geom = (
                            full_body_exited
                            & has_cross
                            & (cross_bz < bar_ctr_vec)
                            & self.hurdle_local_under_overlap_seen[:, h_idx]
                            & (~self.hurdle_local_under_violation[:, h_idx])
                            & (~self.hurdle_physical_bar_contact[:, h_idx])
                            & (~self.hurdle_physical_post_contact[:, h_idx])
                        )
                    else:
                        under_geom = under_geom_v31
                else:
                    under_geom = (
                        active
                        & has_cross
                        & (cross_bz < bar_ctr_vec)
                        & all_feet_clear_x
                        & (robot_x > (hx + 0.10))
                    )
                geom_pass_now = over_geom | under_geom
            else:
                geom_pass_now = active & all_feet_passed & all_feet_clear_x
            self.hurdle_geometric_pass[:, h_idx] |= geom_pass_now

            # HIGH-02: Fire foot_worst_margin strictly on geom_pass_now (never on contact/failed step), max once/hurdle
            worst_margin_trigger = geom_pass_now & (~self.hurdle_worst_margin_rewarded[:, h_idx])
            if suppress_jump is not None:
                worst_margin_trigger = worst_margin_trigger & (~suppress_jump)
            self.hurdle_worst_margin_rewarded[:, h_idx] |= worst_margin_trigger
            worst_margin = self.hurdle_foot_cross_clearance[:, h_idx].amin(dim=1)
            worst_score = torch.sigmoid((worst_margin - self.target_foot_clearance_m) / 0.012)
            self.newly_foot_worst_margin_score += worst_margin_trigger.to(dtype=torch.float32) * worst_score

            # Missed crossing: robot moved > 0.80m past hurdle without geometric pass
            missed_now = active & (~self.hurdle_geometric_pass[:, h_idx]) & (robot_x > (hx + self.missed_crossing_margin_x_m))
            newly_missed = missed_now & (~self.hurdle_missed[:, h_idx])
            if newly_missed.any() and hasattr(self, "hurdle_missed_cause_bits"):
                c_bits = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
                has_cr_m = self.hurdle_cross_recorded[:, h_idx] & torch.isfinite(self.hurdle_cross_base_z[:, h_idx]) if hasattr(self, "hurdle_cross_base_z") else self.hurdle_cross_recorded[:, h_idx]
                c_bits |= (~has_cr_m).long() * 1
                if hasattr(self, "hurdle_under_overlap_clean"):
                    c_bits |= (~self.hurdle_under_overlap_clean[:, h_idx]).long() * 2
                if hasattr(self, "hurdle_local_under_violation"):
                    c_bits |= self.hurdle_local_under_violation[:, h_idx].long() * 4
                c_bits |= (~all_feet_clear_x).long() * 8
                self.hurdle_missed_cause_bits[:, h_idx] = torch.where(
                    newly_missed, c_bits, self.hurdle_missed_cause_bits[:, h_idx]
                )
            self.hurdle_missed[:, h_idx] |= missed_now
            self.hurdle_failed[:, h_idx] |= missed_now
            self.newly_missed_crossing += newly_missed.long()

            # 5. Post-pass 0.30s (15-step) landing stability confirmation (with 40-step timeout)
            awaiting_confirm = (~self.hurdle_cleared[:, h_idx]) & (~self.hurdle_failed[:, h_idx]) & self.hurdle_geometric_pass[:, h_idx]
            self.hurdle_post_pass_elapsed_steps[:, h_idx] += awaiting_confirm.long()
            confirm_timeout = awaiting_confirm & (self.hurdle_post_pass_elapsed_steps[:, h_idx] > self.post_pass_confirm_timeout_steps)

            stable_now = (
                awaiting_confirm
                & (~confirm_timeout)
                & (~physical_fall_now)
                & (torch.abs(self.base_roll) < self.landing_roll_rad)
                & (torch.abs(self.base_pitch) < self.landing_pitch_rad)
                & (robot_z > self.landing_min_height_m)
                & (vx > self.landing_min_vx_mps)
                & (~self.hurdle_contacted[:, h_idx])
                & (~self.hurdle_knocked[:, h_idx])
                & (~self.hurdle_bypassed[:, h_idx])
            )

            delayed_fail = awaiting_confirm & (physical_fall_now | self.hurdle_contacted[:, h_idx] | confirm_timeout)
            self.hurdle_failed[:, h_idx] |= delayed_fail

            self.hurdle_post_pass_stable_steps[:, h_idx] = torch.where(
                stable_now,
                self.hurdle_post_pass_stable_steps[:, h_idx] + 1,
                torch.zeros_like(self.hurdle_post_pass_stable_steps[:, h_idx]),
            )

            newly_cleared = (
                awaiting_confirm
                & (~self.hurdle_failed[:, h_idx])
                & (self.hurdle_post_pass_stable_steps[:, h_idx] >= self.post_pass_stable_steps_req)
            )
            self.hurdle_cleared[:, h_idx] |= newly_cleared
            self.newly_cleared_count += newly_cleared.long()

            if newly_cleared.any():
                posture_score = torch.exp(
                    -((self.base_roll / self.landing_roll_rad) ** 2 + (self.base_pitch / self.landing_pitch_rad) ** 2)
                )
                vel_score = torch.clamp(vx / max(self.target_vx, 0.1), 0.0, 1.0)
                self.newly_landing_stability_score += newly_cleared.to(dtype=torch.float32) * (
                    0.5 * posture_score + 0.5 * vel_score
                )

            # Stage 3A: classify over_clear vs under_clear (limbo) and award speed/recovery bonuses
            if ah_on and bar_ctr_vec is not None and hasattr(self, "hurdle_under_cleared"):
                cross_bz = self.hurdle_cross_base_z[:, h_idx]
                has_cross_clr = self.hurdle_cross_recorded[:, h_idx] & torch.isfinite(cross_bz)
                is_under_mode = has_cross_clr & (cross_bz < bar_ctr_vec)
                if ah_v3:
                    is_over_mode = all_feet_passed & ((~has_cross_clr) | (cross_bz >= bar_ctr_vec))
                    newly_under = newly_cleared & is_under_mode
                    newly_over = newly_cleared & (~is_under_mode) & is_over_mode
                    newly_indet = newly_cleared & (~newly_under) & (~newly_over)
                    self.hurdle_under_cleared[:, h_idx] |= newly_under
                    self.hurdle_over_cleared[:, h_idx] |= newly_over
                    newly_under_v4_local = torch.zeros_like(newly_under)
                    if hasattr(self, "hurdle_under_v31_cleared"):
                        self.hurdle_under_v31_cleared[:, h_idx] |= (
                            newly_under & self.hurdle_under_overlap_seen[:, h_idx] & self.hurdle_under_overlap_clean[:, h_idx]
                        )
                        newly_under_v4_local = (
                            newly_under & self.hurdle_local_under_overlap_seen[:, h_idx] & (~self.hurdle_local_under_violation[:, h_idx])
                        )
                        self.hurdle_under_v4_local_cleared[:, h_idx] |= newly_under_v4_local
                    if hasattr(self, "hurdle_indeterminate_cleared"):
                        self.hurdle_indeterminate_cleared[:, h_idx] |= newly_indet
                    if newly_cleared.any():
                        e_cnt = self.hurdle_entry_vx_cnt[:, h_idx]
                        c_cnt = self.hurdle_cross_vx_cnt[:, h_idx]
                        valid_spd = newly_cleared & (e_cnt > 0) & (c_cnt > 0)
                        v_entry = self.hurdle_entry_vx_sum[:, h_idx] / torch.clamp(e_cnt.to(dtype=torch.float32), min=1.0)
                        v_cross = self.hurdle_cross_vx_sum[:, h_idx] / torch.clamp(c_cnt.to(dtype=torch.float32), min=1.0)
                        psb = torch.minimum(
                            torch.clamp(v_cross / max(self.target_vx, 0.1), 0.0, 1.0),
                            torch.clamp((v_cross / torch.clamp(v_entry, min=0.50)) / 0.95, 0.0, 1.0),
                        )
                        self.newly_passage_speed_bonus += torch.where(valid_spd, psb, torch.zeros_like(psb))
                        self.newly_recovery_bonus += newly_cleared.to(dtype=torch.float32)
                        if (
                            bool(getattr(self, "v43_enabled", False))
                            or float(self.reward_weights.get("fast_under_bonus", 0.0)) != 0.0
                        ) and hasattr(self, "newly_fast_under_bonus"):
                            no_c = (~self.hurdle_physical_bar_contact[:, h_idx]) & (~self.hurdle_physical_post_contact[:, h_idx])
                            valid_fast = newly_under_v4_local & no_c & (e_cnt > 0) & (c_cnt > 0)
                            fast_now = (
                                valid_fast
                                & (v_entry >= 1.30)
                                & (v_cross >= 1.40)
                                & ((v_cross / torch.clamp(v_entry, min=0.50)) >= 0.90)
                            )
                            self.newly_fast_under_bonus += fast_now.to(dtype=torch.float32)
                else:
                    newly_under = newly_cleared & is_under_mode
                    newly_over = newly_cleared & (~is_under_mode)
                    self.hurdle_under_cleared[:, h_idx] |= newly_under
                    self.hurdle_over_cleared[:, h_idx] |= newly_over
                    if hasattr(self, "hurdle_under_v31_cleared"):
                        self.hurdle_under_v31_cleared[:, h_idx] |= (
                            newly_under & self.hurdle_under_overlap_seen[:, h_idx] & self.hurdle_under_overlap_clean[:, h_idx]
                        )
                        self.hurdle_under_v4_local_cleared[:, h_idx] |= (
                            newly_under & self.hurdle_local_under_overlap_seen[:, h_idx] & (~self.hurdle_local_under_violation[:, h_idx])
                        )
                    if newly_under.any():
                        limbo_spd = torch.clamp(self.hurdle_cross_vx[:, h_idx] / max(self.target_vx, 0.1), 0.0, 1.3)
                        self.newly_limbo_speed_bonus += torch.where(newly_under, limbo_spd, torch.zeros_like(limbo_spd))
                # Jump & verified airborne bonuses apply to over-bar clearances only
                newly_jump_cleared = (
                    newly_over & self.hurdle_jump_flight_achieved[:, h_idx] & self.hurdle_jump_landed[:, h_idx]
                )
                self.hurdle_jump_cleared[:, h_idx] |= newly_jump_cleared
                self.newly_jump_cleared_count += newly_jump_cleared.long()

                verified_now = (
                    self.hurdle_over_cleared[:, h_idx]
                    & self.hurdle_physical_jump_landed[:, h_idx]
                    & (~self.hurdle_contacted[:, h_idx])
                    & (~self.hurdle_failed[:, h_idx])
                    & (~self.hurdle_verified_rewarded[:, h_idx])
                )
                self.hurdle_verified_rewarded[:, h_idx] |= verified_now
                self.newly_verified_airborne_clearance += verified_now.to(dtype=torch.float32)
            else:
                # H03 + HIGH-04: legacy jump_clearance (protected +3.0)
                newly_jump_cleared = (
                    newly_cleared & self.hurdle_jump_flight_achieved[:, h_idx] & self.hurdle_jump_landed[:, h_idx]
                )
                self.hurdle_jump_cleared[:, h_idx] |= newly_jump_cleared
                self.newly_jump_cleared_count += newly_jump_cleared.long()

                # Independent verified_airborne_clearance (max once per hurdle, fires when finalized clean + physical jump)
                verified_now = (
                    self.hurdle_cleared[:, h_idx]
                    & self.hurdle_physical_jump_landed[:, h_idx]
                    & (~self.hurdle_contacted[:, h_idx])
                    & (~self.hurdle_failed[:, h_idx])
                    & (~self.hurdle_verified_rewarded[:, h_idx])
                )
                self.hurdle_verified_rewarded[:, h_idx] |= verified_now
                self.newly_verified_airborne_clearance += verified_now.to(dtype=torch.float32)

            # Continuous NaN-safe airborne quality reward on newly_cleared (does NOT alter Clean/Verified)
            z_raw = self.hurdle_cross_min_z[:, h_idx]
            foot_raw = self.hurdle_foot_cross_clearance[:, h_idx]
            valid_saq = (
                self.hurdle_cross_recorded[:, h_idx]
                & torch.isfinite(z_raw)
                & torch.isfinite(foot_raw).all(dim=1)
                & (foot_raw > -0.5).all(dim=1)
            )
            z_safe = torch.nan_to_num(z_raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
            foot_safe = torch.nan_to_num(foot_raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
            min_margin = foot_safe.amin(dim=1)
            q_air = torch.sigmoid((z_safe - self.foot_contact_height_thresh) / 0.008)
            q_foot = torch.sigmoid((min_margin - 0.025) / 0.012)
            quality = q_air * (0.5 + 0.5 * q_foot)
            trigger_saq = (
                newly_cleared
                & valid_saq
                & (~self.hurdle_contacted[:, h_idx])
                & (~self.hurdle_failed[:, h_idx])
                & (~self.hurdle_bypassed[:, h_idx])
            )
            saq_val = torch.where(trigger_saq, quality, torch.zeros_like(quality))
            self.newly_safe_airborne_quality += saq_val

            # Accumulate per-hurdle event counts on GPU (before reset_idx)
            if hasattr(self, "iter_clean_counts"):
                self.iter_clean_counts[h_idx] += newly_cleared.long().sum()
                self.iter_legacy_counts[h_idx] += newly_jump_cleared.long().sum()
                self.iter_verified_counts[h_idx] += verified_now.long().sum()
                self.iter_safe_airborne_sum += saq_val.sum()

            # 6. Phase-based penalty relaxation (uses shaping_active so contact step doesn't snap penalties back)
            in_jump_phase = shaping_active & (
                ((dx_to_hurdle >= -0.45) & (dx_to_hurdle <= 0.85)) | self.hurdle_geometric_pass[:, h_idx]
            )
            can_relax = in_jump_phase & (self.hurdle_relax_steps[:, h_idx] < self.max_phase_relax_steps)
            self.hurdle_relax_steps[:, h_idx] += can_relax.long()
            any_relax_active |= can_relax

        # Phase84 landing history state machine: update ONLY on valid airborne-bar-crossing landings
        if has_phase84_landing and prev_air_dur is not None and hasattr(self, "flight_crossed_hurdle_id"):
            landing_now = (
                all_airborne_prev
                & (~all_airborne_now)
                & (prev_air_dur >= (self.min_flight_steps * self.dt - 1e-6))
                & (prev_air_dur <= (self.max_flight_steps * self.dt + 1e-6))
            )
            valid_hurdle_landing = landing_now & (self.flight_crossed_hurdle_id >= 0)
            if bool(valid_hurdle_landing.any().item()):
                safe_hid = torch.clamp(self.flight_crossed_hurdle_id, min=0)
                crossed_hx = self.hurdle_initial_x.gather(1, safe_hid.unsqueeze(1)).squeeze(1)
                land_off = robot_x - crossed_hx
                self.prev_landing_hurdle_id = torch.where(
                    valid_hurdle_landing,
                    self.flight_crossed_hurdle_id,
                    self.prev_landing_hurdle_id,
                )
                self.prev_landing_offset = torch.where(valid_hurdle_landing, land_off, self.prev_landing_offset)
                self.time_since_prev_landing = torch.where(
                    valid_hurdle_landing,
                    torch.zeros_like(self.time_since_prev_landing),
                    self.time_since_prev_landing,
                )
                self.prev_landing_valid = self.prev_landing_valid | valid_hurdle_landing
            # End of airborne cycle clears flight_crossed_hurdle_id
            self.flight_crossed_hurdle_id = torch.where(
                ~all_airborne_now,
                torch.full_like(self.flight_crossed_hurdle_id, -1),
                self.flight_crossed_hurdle_id,
            )

        self.in_jump_phase[:] = any_relax_active
        if any_relax_active.any():
            relax_map = {
                "orientation_flat": 0.25,
                "ang_vel_xy": 0.25,
                "action_rate": 0.30,
                "torque_l2": 0.30,
            }
            for name, factor in relax_map.items():
                if name in self.phase_scales:
                    self.phase_scales[name] = torch.where(
                        any_relax_active,
                        torch.full_like(self.phase_scales[name], factor),
                        self.phase_scales[name],
                    )

    def _get_active_hurdle_targets_with_idx(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (has_active [N], target_hx [N], target_idx [N]) for the first unfinalized, non-failed hurdle."""
        if self.num_hurdles == 0:
            return (
                torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            )
        active_mask = (~self.hurdle_cleared) & (~self.hurdle_failed)  # (N, H)
        if getattr(self, "hurdle_target_switch", "clean_confirm") == "geometric_pass" and self.num_hurdles > 1:
            active_mask[:, :-1] &= ~self.hurdle_geometric_pass[:, :-1]
        has_active = active_mask.any(dim=1)
        first_idx = torch.argmax(active_mask.to(dtype=torch.long), dim=1)
        target_hx = self.hurdle_initial_x.gather(1, first_idx.unsqueeze(1)).squeeze(1)
        return has_active, target_hx, first_idx

    def _get_active_hurdle_targets(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (has_active [N], target_hx [N]) for the first unfinalized, non-failed hurdle."""
        has_active, target_hx, _ = self._get_active_hurdle_targets_with_idx()
        return has_active, target_hx

    def compute_posture_command(self) -> Dict[str, torch.Tensor]:
        """Unified posture command generator for both L0 (virtual crouch) and L1/L2 (real bars)."""
        x = self.base_pos[:, 0]
        vx_safe = torch.clamp(self.world_lin_vel[:, 0], min=0.50)
        nominal_z = torch.full_like(x, float(getattr(self, "base_height_target", 0.32)))

        vc_cfg = getattr(self, "virtual_crouch_cfg", {}) or {}
        offset_m = float(vc_cfg.get("target_to_bar_top_offset_m", 0.14))
        bar_thick = float(getattr(self, "bar_thickness_m", 0.03))

        if bool(getattr(self, "virtual_crouch_enabled", False)) and self.num_hurdles == 0:
            d_start = float(vc_cfg.get("descend_start_x", 1.50))
            h_start = float(vc_cfg.get("hold_start_x", 2.50))
            h_end = float(vc_cfg.get("hold_end_x", 6.50))
            r_end = float(vc_cfg.get("recover_end_x", 7.50))

            final_tz = getattr(self, "virtual_crouch_target_z", nominal_z)
            bar_top = final_tz + offset_m
            ceil_bot = torch.clamp(bar_top - bar_thick, min=0.0)

            d_len = max(h_start - d_start, 1e-3)
            r_len = max(r_end - h_end, 1e-3)
            t_down = torch.clamp((x - d_start) / d_len, 0.0, 1.0)
            s_down = t_down * t_down * (3.0 - 2.0 * t_down)
            ds_down_dx = (6.0 * t_down * (1.0 - t_down)) / d_len

            t_up = torch.clamp((x - h_end) / r_len, 0.0, 1.0)
            s_up = t_up * t_up * (3.0 - 2.0 * t_up)
            ds_up_dx = (6.0 * t_up * (1.0 - t_up)) / r_len

            in_desc = (x >= d_start) & (x < h_start)
            in_maint = (x >= h_start) & (x <= h_end)
            in_rec = (x > h_end) & (x <= r_end)
            in_win = (x >= d_start) & (x <= r_end)

            cur_tz = torch.where(
                x < h_start,
                nominal_z + s_down * (final_tz - nominal_z),
                torch.where(x <= h_end, final_tz, final_tz + s_up * (nominal_z - final_tz)),
            )
            dz_dx = torch.where(
                in_desc,
                ds_down_dx * (final_tz - nominal_z),
                torch.where(in_rec, ds_up_dx * (nominal_z - final_tz), torch.zeros_like(x)),
            )
            target_vz = dz_dx * self.world_lin_vel[:, 0]
            # Time to next transition milestone (h_start before hold, h_end during hold, r_end during recover)
            next_x = torch.where(
                x < h_start,
                torch.full_like(x, h_start),
                torch.where(x <= h_end, torch.full_like(x, h_end), torch.full_like(x, r_end)),
            )
            t_trans = torch.where(x <= r_end, (next_x - x) / vx_safe, torch.zeros_like(x))
            return {
                "current_target_z": cur_tz,
                "final_target_z": torch.where(x <= r_end, final_tz, nominal_z),
                "target_vz": target_vz,
                "time_to_transition": t_trans,
                "in_crouch_window": in_win,
                "in_maintain_zone": in_maint,
                "ceiling_bot_z": ceil_bot,
                "bar_top_z": bar_top,
            }

        if self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
            has_active, target_hx, target_idx = self._get_active_hurdle_targets_with_idx()
            bar_top = self.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
            ceil_bot = self.hurdle_bar_bottom_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
            final_tz = torch.clamp(bar_top - offset_m, min=0.22, max=0.32)

            d_start = target_hx - 1.60
            h_start = target_hx - 0.40
            h_end = target_hx + 0.50
            r_end = target_hx + 1.50

            t_down = torch.clamp((x - d_start) / 1.20, 0.0, 1.0)
            s_down = t_down * t_down * (3.0 - 2.0 * t_down)
            ds_down_dx = (6.0 * t_down * (1.0 - t_down)) / 1.20

            t_up = torch.clamp((x - h_end) / 1.00, 0.0, 1.0)
            s_up = t_up * t_up * (3.0 - 2.0 * t_up)
            ds_up_dx = (6.0 * t_up * (1.0 - t_up)) / 1.00

            in_desc = has_active & (x >= d_start) & (x < h_start)
            in_maint = has_active & (x >= h_start) & (x <= h_end)
            in_rec = has_active & (x > h_end) & (x <= r_end)
            in_win = has_active & (x >= d_start) & (x <= r_end)

            cur_tz_raw = torch.where(
                x < h_start,
                nominal_z + s_down * (final_tz - nominal_z),
                torch.where(x <= h_end, final_tz, final_tz + s_up * (nominal_z - final_tz)),
            )
            cur_tz = torch.where(has_active, cur_tz_raw, nominal_z)
            dz_dx = torch.where(
                in_desc,
                ds_down_dx * (final_tz - nominal_z),
                torch.where(in_rec, ds_up_dx * (nominal_z - final_tz), torch.zeros_like(x)),
            )
            target_vz = dz_dx * self.world_lin_vel[:, 0]
            next_x = torch.where(x < h_start, h_start, torch.where(x <= h_end, h_end, r_end))
            t_trans = torch.where(has_active, (next_x - x) / vx_safe, torch.zeros_like(x))
            return {
                "current_target_z": cur_tz,
                "final_target_z": torch.where(has_active, final_tz, nominal_z),
                "target_vz": target_vz,
                "time_to_transition": t_trans,
                "in_crouch_window": in_win,
                "in_maintain_zone": in_maint,
                "ceiling_bot_z": ceil_bot,
                "bar_top_z": bar_top,
            }

        zeros = torch.zeros_like(x)
        zeros_b = torch.zeros_like(x, dtype=torch.bool)
        return {
            "current_target_z": nominal_z,
            "final_target_z": nominal_z,
            "target_vz": zeros,
            "time_to_transition": zeros,
            "in_crouch_window": zeros_b,
            "in_maintain_zone": zeros_b,
            "ceiling_bot_z": nominal_z + 0.20,
            "bar_top_z": nominal_z + 0.23,
        }

    def _compute_next_hurdle_obs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Observe the first unfinalized, non-failed hurdle: [rel_dx_norm, height_m, has_upcoming]."""
        out = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        has_active, target_hx, target_idx = self._get_active_hurdle_targets_with_idx()
        if self.num_hurdles == 0:
            if bool(getattr(self, "virtual_crouch_enabled", False)):
                vc_cfg = getattr(self, "virtual_crouch_cfg", {}) or {}
                r_end = float(vc_cfg.get("recover_end_x", 7.50 if self.num_obs == 96 else 5.50))
                off_m = float(vc_cfg.get("target_to_bar_top_offset_m", 0.14 if self.num_obs == 96 else 0.13))
                v_hx = torch.full((self.num_envs,), float(vc_cfg.get("virtual_bar_x", 5.0)), device=self.device, dtype=torch.float32)
                v_active = self.base_pos[:, 0] <= r_end
                rel_dx = v_hx - self.base_pos[:, 0]
                v_bar_top = self.virtual_crouch_target_z + off_m
                out[:, 0] = torch.where(v_active, torch.clamp(rel_dx / 10.0, -0.2, 1.0), torch.ones_like(rel_dx))
                out[:, 1] = torch.where(v_active, v_bar_top, torch.zeros_like(v_bar_top))
                out[:, 2] = v_active.to(dtype=torch.float32)
                return out, v_active, v_hx
            out[:, 0] = 1.0
            return out, has_active, target_hx

        presented_x = getattr(self, "diagnostic_presented_x", None)
        if presented_x is not None:
            obs_target_hx = presented_x.to(device=self.device, dtype=torch.float32)
            if obs_target_hx.ndim == 0:
                obs_target_hx = obs_target_hx.expand(self.num_envs)
            elif obs_target_hx.ndim > 1:
                obs_target_hx = obs_target_hx.reshape(-1)
            if obs_target_hx.shape[0] == 1 and self.num_envs > 1:
                obs_target_hx = obs_target_hx.expand(self.num_envs)
        else:
            obs_target_hx = target_hx

        rel_dx = obs_target_hx - self.base_pos[:, 0]
        dx_norm = torch.where(
            has_active,
            torch.clamp(rel_dx / 10.0, -0.2, 1.0),
            torch.ones_like(rel_dx),
        )
        if bool(getattr(self, "adaptive_height_enabled", False)) and hasattr(self, "hurdle_bar_top_z"):
            target_h_vec = self.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
        else:
            target_h_vec = torch.full_like(rel_dx, self.track.hurdle_height_m)
        next_h = torch.where(
            has_active,
            target_h_vec,
            torch.zeros_like(rel_dx),
        )
        out[:, 0] = dx_norm
        out[:, 1] = next_h
        out[:, 2] = has_active.to(dtype=torch.float32)
        return out, has_active, obs_target_hx

    def _compute_observations(self) -> None:
        course_obs = torch.stack(
            [
                self.base_pos[:, 1] / max(self.lane_half_width, 0.1),
                torch.sin(self.base_yaw),
                torch.cos(self.base_yaw),
                self.world_lin_vel[:, 0] / 1.5,
                self.world_lin_vel[:, 1] / 1.5,
            ],
            dim=-1,
        )
        hurdle_obs, has_active, target_hx = self._compute_next_hurdle_obs()
        obs_parts = [
            self.base_ang_vel * 0.25,
            self.projected_gravity,
            self.commands * torch.tensor([0.5, 0.5, 0.25], device=self.device),
            (self.dof_pos - self.default_dof_pos) * 1.0,
            self.dof_vel * 0.05,
            self.actions,
            course_obs,
            hurdle_obs,
        ]
        if self.num_obs >= 68:
            if bool(getattr(self, "adaptive_height_enabled", False)) and self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
                _, _, _tidx68 = self._get_active_hurdle_targets_with_idx()
                bar_z_obs: Any = self.hurdle_bar_top_z.gather(1, _tidx68.unsqueeze(1))
            else:
                bar_z_obs = float(self.track.hurdle_height_m)
            rel_dx = target_hx - self.base_pos[:, 0]
            near_dx = torch.where(has_active, torch.clamp(rel_dx / 1.0, -1.0, 1.0), torch.zeros_like(rel_dx)).unsqueeze(1)
            base_vz = self.world_lin_vel[:, 2:3] / 2.0
            base_z_dev = (self.base_pos[:, 2:3] - 0.32) / 0.15
            foot_rel_dx = torch.where(
                has_active.unsqueeze(1),
                torch.clamp((target_hx.unsqueeze(1) - self.foot_pos[:, :, 0]) / 1.0, -1.0, 1.0),
                torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32),
            )
            if (
                self.num_obs in (92, 96)
                and (
                    (bool(getattr(self, "adaptive_height_enabled", False)) and int(getattr(self, "adaptive_height_version", 2)) >= 3)
                    or bool(getattr(self, "virtual_crouch_enabled", False))
                )
            ):
                # Store unclipped sole_z / 0.15 so ResidualActorCritic can losslessly reconstruct
                # both parent_obs (ref_h=0.10m) and residual_obs (actual_h) without clamping loss.
                foot_clear_margin = torch.where(
                    has_active.unsqueeze(1),
                    (self.foot_pos[:, :, 2] - self.foot_radius) / 0.15,
                    torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32),
                )
            else:
                foot_clear_margin = torch.where(
                    has_active.unsqueeze(1),
                    torch.clamp((self.foot_pos[:, :, 2] - self.foot_radius - bar_z_obs) / 0.15, -1.0, 1.0),
                    torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32),
                )
            foot_contact = self.foot_in_contact.to(dtype=torch.float32)
            obs_parts.extend([near_dx, base_vz, base_z_dev, foot_rel_dx, foot_clear_margin, foot_contact])

        if self.num_obs >= 78:
            vx_safe = torch.clamp(self.world_lin_vel[:, 0], min=0.50)
            rel_dx = target_hx - self.base_pos[:, 0]
            time_to_hurdle = torch.where(
                has_active,
                torch.clamp(rel_dx / vx_safe, -0.30, 1.00),
                torch.zeros_like(rel_dx),
            ).unsqueeze(1)
            hind_age_norm = torch.clamp(self.hind_liftoff_age / 0.50, 0.0, 1.0).unsqueeze(1)
            contact_sign = torch.where(
                self.foot_in_contact,
                torch.ones_like(self.foot_state_age),
                -torch.ones_like(self.foot_state_age),
            )
            signed_foot_age = torch.clamp((contact_sign * self.foot_state_age) / 0.30, -1.0, 1.0)
            foot_vz_norm = torch.clamp(self.foot_vz / 3.0, -1.0, 1.0)
            obs_parts.extend([time_to_hurdle, hind_age_norm, signed_foot_age, foot_vz_norm])

        if self.num_obs >= 84:
            has_act_idx, _raw_thx, target_idx = self._get_active_hurdle_targets_with_idx()
            if self.num_hurdles > 1:
                next_idx = torch.clamp(target_idx + 1, max=self.num_hurdles - 1)
                has_next = has_act_idx & ((target_idx + 1) < self.num_hurdles)
                next_hx = self.hurdle_initial_x.gather(1, next_idx.unsqueeze(1)).squeeze(1)
                spacing_norm = torch.where(
                    has_next,
                    torch.clamp((next_hx - target_hx - 3.50) / 0.10, -2.0, 2.0),
                    torch.zeros_like(target_hx),
                ).unsqueeze(1)
                next_valid = has_next.to(dtype=torch.float32).unsqueeze(1)
            else:
                next_idx = torch.zeros_like(target_idx)
                has_next = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
                spacing_norm = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
                next_valid = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)

            landing_valid = self.prev_landing_valid
            if hasattr(self, "prev_landing_hurdle_id"):
                valid_history = (
                    has_act_idx
                    & (target_idx > 0)
                    & self.prev_landing_valid
                    & (self.prev_landing_hurdle_id == (target_idx - 1))
                )
            else:
                valid_history = landing_valid

            landing_offset_norm = torch.where(
                valid_history,
                torch.clamp(self.prev_landing_offset / 0.60, -1.0, 1.0),
                torch.zeros_like(self.prev_landing_offset),
            ).unsqueeze(1)
            landing_age_norm = torch.where(
                valid_history,
                torch.clamp(self.time_since_prev_landing / 2.50, 0.0, 1.0),
                torch.zeros_like(self.time_since_prev_landing),
            ).unsqueeze(1)
            landing_valid = valid_history.to(dtype=torch.float32).unsqueeze(1)
            airborne_duration_norm = torch.clamp(self.current_airborne_duration / 0.45, 0.0, 1.0).unsqueeze(1)
            obs_parts.extend(
                [spacing_norm, next_valid, landing_offset_norm, landing_age_norm, landing_valid, airborne_duration_norm]
            )

        if self.num_obs == 88:
            if self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
                t_top = self.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                t_bot = self.hurdle_bar_bottom_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                n_top = self.hurdle_bar_top_z.gather(1, next_idx.unsqueeze(1)).squeeze(1)
                target_bar_top_z_norm = torch.where(
                    has_act_idx,
                    torch.clamp((t_top - 0.20) / 0.15, -1.5, 1.5),
                    torch.zeros_like(t_top),
                ).unsqueeze(1)
                target_bar_bottom_z_norm = torch.where(
                    has_act_idx,
                    torch.clamp((t_bot - 0.17) / 0.15, -1.5, 1.5),
                    torch.zeros_like(t_bot),
                ).unsqueeze(1)
                next_bar_top_z_norm = torch.where(
                    has_next,
                    torch.clamp((n_top - 0.20) / 0.15, -1.5, 1.5),
                    torch.zeros_like(n_top),
                ).unsqueeze(1)
                bar_type = torch.where(
                    t_top <= 0.14,
                    torch.full_like(t_top, -1.0),
                    torch.where(t_top >= 0.26, torch.ones_like(t_top), torch.zeros_like(t_top)),
                )
                target_bar_type_norm = torch.where(has_act_idx, bar_type, torch.zeros_like(bar_type)).unsqueeze(1)
            else:
                z1 = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
                target_bar_top_z_norm = z1
                target_bar_bottom_z_norm = z1
                next_bar_top_z_norm = z1
                target_bar_type_norm = z1
            obs_parts.extend(
                [target_bar_top_z_norm, target_bar_bottom_z_norm, next_bar_top_z_norm, target_bar_type_norm]
            )

        if self.num_obs in (92, 96):
            if self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
                t_top = self.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                t_bot = self.hurdle_bar_bottom_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                n_top = self.hurdle_bar_top_z.gather(1, next_idx.unsqueeze(1)).squeeze(1)
                use_h92 = has_act_idx
            elif bool(getattr(self, "virtual_crouch_enabled", False)):
                vc_cfg = getattr(self, "virtual_crouch_cfg", {}) or {}
                off_m = float(vc_cfg.get("target_to_bar_top_offset_m", 0.14 if self.num_obs == 96 else 0.13))
                t_top = self.virtual_crouch_target_z + off_m
                t_bot = torch.clamp(t_top - 0.03, min=0.0)
                n_top = torch.zeros_like(t_top)
                use_h92 = has_active
            else:
                t_top = None
                t_bot = None
                n_top = None
                use_h92 = None

            if t_top is not None and t_bot is not None and n_top is not None and use_h92 is not None:
                cur_bar_top_norm = torch.where(
                    use_h92, torch.clamp((t_top - 0.20) / 0.15, -1.5, 1.5), torch.zeros_like(t_top)
                ).unsqueeze(1)
                nxt_bar_top_norm = torch.where(
                    has_next, torch.clamp((n_top - 0.20) / 0.15, -1.5, 1.5), torch.zeros_like(n_top)
                ).unsqueeze(1)
                head_m_norm = torch.where(
                    use_h92, torch.clamp((t_bot - self.head_top_z) / 0.20, -1.5, 1.5), torch.zeros_like(t_bot)
                ).unsqueeze(1)
                back_m_norm = torch.where(
                    use_h92, torch.clamp((t_bot - self.back_top_z) / 0.20, -1.5, 1.5), torch.zeros_like(t_bot)
                ).unsqueeze(1)
                env_m_norm = torch.where(
                    use_h92, torch.clamp((t_bot - self.body_top_z) / 0.20, -1.5, 1.5), torch.zeros_like(t_bot)
                ).unsqueeze(1)
                pred_m_norm = torch.where(
                    use_h92,
                    torch.clamp((t_bot - (self.body_top_z + 0.08 * self.body_top_vz)) / 0.20, -1.5, 1.5),
                    torch.zeros_like(t_bot),
                ).unsqueeze(1)
                body_vz_norm = torch.clamp(self.body_top_vz / 2.0, -1.5, 1.5).unsqueeze(1)
                nxt_h_chg_norm = torch.where(
                    has_next, torch.clamp((n_top - t_top) / 0.30, -1.5, 1.5), torch.zeros_like(t_top)
                ).unsqueeze(1)
            else:
                z1 = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
                cur_bar_top_norm = z1
                nxt_bar_top_norm = z1
                head_m_norm = z1
                back_m_norm = z1
                env_m_norm = z1
                pred_m_norm = z1
                body_vz_norm = z1
                nxt_h_chg_norm = z1
            obs_parts.extend(
                [
                    cur_bar_top_norm,
                    nxt_bar_top_norm,
                    head_m_norm,
                    back_m_norm,
                    env_m_norm,
                    pred_m_norm,
                    body_vz_norm,
                    nxt_h_chg_norm,
                ]
            )

        if self.num_obs == 96:
            pcmd = self.compute_posture_command()
            cmd_cur_z = ((pcmd["current_target_z"] - 0.32) / 0.10).unsqueeze(1)
            cmd_fin_z = ((pcmd["final_target_z"] - 0.32) / 0.10).unsqueeze(1)
            cmd_tvz = torch.clamp(pcmd["target_vz"] / 0.30, -2.0, 2.0).unsqueeze(1)
            cmd_ttrans = torch.clamp(pcmd["time_to_transition"] / 2.0, -1.0, 1.0).unsqueeze(1)
            obs_parts.extend([cmd_cur_z, cmd_fin_z, cmd_tvz, cmd_ttrans])

        self.obs_buf = torch.cat(obs_parts, dim=-1)
        if self.num_obs == 92:
            # Build 84-dim parent observation with reference height 0.10m for frozen Stage 2C parent actor
            parent_obs_84 = self.obs_buf[:, :84].clone()
            ref_h = float(getattr(self, "adaptive_height_cfg", {}).get("parent_ref_height_m", 0.10))
            if self.num_hurdles > 0 and hasattr(self, "hurdle_bar_top_z"):
                t_top_p = self.hurdle_bar_top_z.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                parent_obs_84[:, 51] = torch.where(
                    has_active, torch.full_like(t_top_p, ref_h), torch.zeros_like(t_top_p)
                )
                parent_obs_84[:, 60:64] = torch.where(
                    has_active.unsqueeze(1),
                    torch.clamp((self.foot_pos[:, :, 2] - self.foot_radius - ref_h) / 0.15, -1.0, 1.0),
                    torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32),
                )
            self.extras.setdefault("observations", {})["parent_obs"] = parent_obs_84

    def sample_adaptive_bar_heights(self, n_reset: int) -> torch.Tensor:
        """Sample per-env, per-hurdle bar top heights in [min, max] -> (n_reset, num_hurdles)."""
        H = self.num_hurdles
        fixed_h = getattr(self, "fixed_adaptive_heights", None)
        if fixed_h is not None:
            if len(fixed_h) != H:
                raise ValueError(
                    f"fixed_adaptive_heights length ({len(fixed_h)}) must match num_hurdles ({H})."
                )
            return torch.tensor(fixed_h, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(n_reset, 1)

        cfg = getattr(self, "adaptive_height_cfg", {}) or {}
        scenarios = cfg.get("scenario_sampling", None)
        if scenarios and isinstance(scenarios, list):
            probs = [float(s.get("prob", 0.0)) for s in scenarios]
            p_sum = sum(probs)
            if p_sum > 0.0:
                cdf = torch.cumsum(torch.tensor([p / p_sum for p in probs], device=self.device, dtype=torch.float32), dim=0)
                u = torch.rand((n_reset,), device=self.device, dtype=torch.float32)
                out = torch.zeros((n_reset, H), device=self.device, dtype=torch.float32)
                assigned = torch.zeros((n_reset,), device=self.device, dtype=torch.bool)
                for idx_s, s in enumerate(scenarios):
                    heights_list = [float(v) for v in s.get("heights_m", [0.10] * H)]
                    if len(heights_list) == 1 and H > 1:
                        heights_list = heights_list * H
                    h_vec = torch.tensor(heights_list[:H], device=self.device, dtype=torch.float32).unsqueeze(0)
                    mask = (~assigned) & (u <= cdf[idx_s]) if idx_s < len(scenarios) - 1 else (~assigned)
                    if mask.any():
                        out = torch.where(mask.unsqueeze(1), h_vec.expand(n_reset, H), out)
                        assigned |= mask
                return out

        low_lo, low_hi = [float(x) for x in cfg.get("low_range_m", [0.08, 0.14])]
        mid_lo, mid_hi = [float(x) for x in cfg.get("mid_range_m", [0.15, 0.25])]
        high_lo, high_hi = [float(x) for x in cfg.get("high_range_m", [0.26, 0.36])]
        probs = [float(x) for x in cfg.get("band_probs", [0.40, 0.20, 0.40])]
        p_sum = sum(probs)
        p0 = probs[0] / p_sum
        p1 = (probs[0] + probs[1]) / p_sum

        u_band = torch.rand((n_reset, H), device=self.device, dtype=torch.float32)
        u_val = torch.rand((n_reset, H), device=self.device, dtype=torch.float32)
        h_low = low_lo + u_val * (low_hi - low_lo)
        h_mid = mid_lo + u_val * (mid_hi - mid_lo)
        h_high = high_lo + u_val * (high_hi - high_lo)
        return torch.where(u_band < p0, h_low, torch.where(u_band < p1, h_mid, h_high))

    def sample_multi3_positions(self, n_reset: int) -> torch.Tensor:
        """Sample independent inter-hurdle spacings (d12, d23) for 3-hurdle layouts -> (n_reset, 3)."""
        if self.num_hurdles != 3:
            raise ValueError("spacing_sampling requires num_hurdles == 3.")
        if getattr(self, "use_position_mixture", False):
            raise ValueError("spacing_sampling cannot be combined with use_position_mixture.")
        cfg = getattr(self, "spacing_sampling_cfg", {}) or {}
        fixed_prob = float(cfg.get("fixed_layout_probability", 0.30))
        x1_val = float(cfg.get("first_hurdle_x_m", 5.00))
        nom_sp = float(cfg.get("nominal_spacing_m", 3.50))
        d12_jitter = max(0.0, float(cfg.get("d12_jitter_m", 0.05)))
        d23_jitter = max(0.0, float(cfg.get("d23_jitter_m", 0.05)))
        min_sp = float(cfg.get("minimum_spacing_m", 3.30))

        d12 = torch.clamp(
            nom_sp + (torch.rand(n_reset, device=self.device) * 2.0 - 1.0) * d12_jitter,
            min=min_sp,
        )
        d23 = torch.clamp(
            nom_sp + (torch.rand(n_reset, device=self.device) * 2.0 - 1.0) * d23_jitter,
            min=min_sp,
        )
        keep_fixed = torch.rand(n_reset, device=self.device) < fixed_prob
        d12 = torch.where(keep_fixed, torch.full_like(d12, nom_sp), d12)
        d23 = torch.where(keep_fixed, torch.full_like(d23, nom_sp), d23)
        x1 = torch.full((n_reset,), x1_val, device=self.device, dtype=torch.float32)
        x2 = x1 + d12
        x3 = x2 + d23
        return torch.stack([x1, x2, x3], dim=1)

    def sample_long_approach_positions(self, n_reset: int) -> torch.Tensor:
        """Sample per-env hurdle X layouts from configured short/long approach mixture + uniform jitter."""
        H = self.num_hurdles
        cfg = getattr(self, "long_approach_mixture_cfg", {}) or {}
        layouts = list(cfg.get("layouts", []))
        jitter_m = max(0.0, float(cfg.get("jitter_m", 0.0)))
        if not layouts:
            return self.hurdle_x_tensor.unsqueeze(0).repeat(n_reset, 1)

        probs = [max(0.0, float(item.get("prob", 1.0))) for item in layouts]
        p_sum = sum(probs)
        if p_sum <= 0.0:
            probs = [1.0 / len(layouts)] * len(layouts)
        else:
            probs = [p / p_sum for p in probs]

        cdf = torch.cumsum(torch.tensor(probs, device=self.device, dtype=torch.float32), dim=0)
        u = torch.rand((n_reset,), device=self.device, dtype=torch.float32)
        out = torch.zeros((n_reset, H), device=self.device, dtype=torch.float32)
        assigned = torch.zeros((n_reset,), device=self.device, dtype=torch.bool)
        for idx, item in enumerate(layouts):
            pos_list = list(item.get("positions_m", []))
            if len(pos_list) != H:
                raise ValueError(
                    f"long_approach_mixture layout[{idx}] length ({len(pos_list)}) != num_hurdles ({H})."
                )
            pick = (~assigned) & ((u <= cdf[idx]) if idx < len(layouts) - 1 else torch.ones_like(assigned))
            if bool(pick.any().item()):
                out[pick] = torch.tensor(pos_list, device=self.device, dtype=torch.float32)
                assigned |= pick

        if jitter_m > 0.0:
            out = out + (torch.rand((n_reset, H), device=self.device, dtype=torch.float32) * 2.0 - 1.0) * jitter_m
        return out

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return

        n_reset = len(envs_idx)
        dof_pos_reset = self.default_dof_pos.unsqueeze(0).repeat(n_reset, 1)
        reset_pos = self.base_init_pos.unsqueeze(0).repeat(n_reset, 1)
        reset_quat = self.base_init_quat.unsqueeze(0).repeat(n_reset, 1)
        init_yaw = torch.zeros(n_reset, device=self.device, dtype=torch.float32)

        if self.randomize_reset:
            if self.eval_init_y_range > 0.0:
                dy = (torch.rand(n_reset, device=self.device) * 2.0 - 1.0) * self.eval_init_y_range
                reset_pos[:, 1] += dy
            if self.eval_init_yaw_rad > 0.0:
                init_yaw = (torch.rand(n_reset, device=self.device) * 2.0 - 1.0) * self.eval_init_yaw_rad
                half_yaw = 0.5 * init_yaw
                reset_quat[:, 0] = torch.cos(half_yaw)
                reset_quat[:, 1] = 0.0
                reset_quat[:, 2] = 0.0
                reset_quat[:, 3] = torch.sin(half_yaw)
            if self.eval_init_dof_noise > 0.0:
                ddof = (torch.rand_like(dof_pos_reset) * 2.0 - 1.0) * self.eval_init_dof_noise
                dof_pos_reset = dof_pos_reset + ddof

        self.dof_pos[envs_idx] = dof_pos_reset
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        self.robot.set_pos(reset_pos, zero_velocity=True, envs_idx=envs_idx)
        self.robot.set_quat(reset_quat, zero_velocity=True, envs_idx=envs_idx)

        if (
            self.num_hurdles > 1
            and getattr(self, "use_position_mixture", False)
            and getattr(self, "position_sampling_cfg", None)
        ):
            raise ValueError("Absolute-position mixture is single-hurdle only.")

        sampled_multi3_x: Optional[torch.Tensor] = None
        if getattr(self, "use_long_approach_mixture", False) and self.num_hurdles > 0:
            sampled_multi3_x = self.sample_long_approach_positions(n_reset)
        elif getattr(self, "use_spacing_sampling", False):
            sampled_multi3_x = self.sample_multi3_positions(n_reset)

        sampled_bar_top: Optional[torch.Tensor] = None
        if getattr(self, "adaptive_height_enabled", False) and self.num_hurdles > 0:
            sampled_bar_top = self.sample_adaptive_bar_heights(n_reset)
            self.hurdle_bar_top_z[envs_idx] = sampled_bar_top
            self.hurdle_bar_bottom_z[envs_idx] = torch.clamp(sampled_bar_top - self.bar_thickness_m, min=0.0)

        for h_idx, entity in enumerate(self.track.hurdle_entities):
            hx_nom, hy, hz = self.track.hurdle_init_positions[h_idx]
            if sampled_multi3_x is not None:
                hx_env = sampled_multi3_x[:, h_idx]
            elif getattr(self, "use_position_mixture", False) and getattr(self, "position_sampling_cfg", None):
                hx_env = self.sample_hurdle_positions(n_reset, hx_nom)
            elif self.hurdle_x_jitter_m > 0.0:
                jitter = (torch.rand(n_reset, device=self.device) * 2.0 - 1.0) * self.hurdle_x_jitter_m
                keep_nom = torch.rand(n_reset, device=self.device) < self.nominal_position_probability
                hx_env = torch.where(keep_nom, torch.full_like(jitter, hx_nom), hx_nom + jitter)
            else:
                hx_env = torch.full((n_reset,), hx_nom, device=self.device, dtype=torch.float32)
            self.hurdle_initial_x[envs_idx, h_idx] = hx_env
            h_pos = torch.zeros((n_reset, 3), device=self.device, dtype=torch.float32)
            h_pos[:, 0] = hx_env
            h_pos[:, 1] = hy
            if sampled_bar_top is not None:
                h_pos[:, 2] = torch.clamp(sampled_bar_top[:, h_idx] - 0.5 * self.bar_thickness_m, min=0.5 * self.bar_thickness_m)
            else:
                h_pos[:, 2] = hz
            h_quat = self.base_init_quat.unsqueeze(0).repeat(n_reset, 1)
            entity.set_pos(h_pos, zero_velocity=True, envs_idx=envs_idx)
            entity.set_quat(h_quat, zero_velocity=True, envs_idx=envs_idx)

            # Stage 3A-v3: sync side posts X position with crossbar hx_env
            post_ents = getattr(self.track, "hurdle_post_entities", [])
            if getattr(self, "adaptive_height_enabled", False) and len(post_ents) >= 2 * (h_idx + 1):
                post_y = max(0.30, self.hurdle_width_m * 0.5)
                post_h = float(getattr(self, "adaptive_height_cfg", {}).get("post_height_m", 0.44))
                for p_i, sign in enumerate((-1.0, 1.0)):
                    p_pos = torch.zeros((n_reset, 3), device=self.device, dtype=torch.float32)
                    p_pos[:, 0] = hx_env
                    p_pos[:, 1] = hy + sign * post_y
                    p_pos[:, 2] = post_h * 0.5
                    post_ents[2 * h_idx + p_i].set_pos(p_pos, zero_velocity=True, envs_idx=envs_idx)
                    post_ents[2 * h_idx + p_i].set_quat(h_quat, zero_velocity=True, envs_idx=envs_idx)

        self.base_pos[envs_idx] = reset_pos
        self.last_base_pos_x[envs_idx] = reset_pos[:, 0]
        if hasattr(self, "last_base_pos_z"):
            self.last_base_pos_z[envs_idx] = reset_pos[:, 2]
        if hasattr(self, "body_top_z"):
            init_top_z = reset_pos[:, 2] + 0.08
            self.body_top_z[envs_idx] = init_top_z
            self.prev_body_top_z[envs_idx] = init_top_z
            self.body_top_vz[envs_idx] = 0.0
            self.head_top_z[envs_idx] = init_top_z
            self.back_top_z[envs_idx] = reset_pos[:, 2] + 0.07
            self.ep_max_x[envs_idx] = reset_pos[:, 0]
            self.last_terminal_reason[envs_idx] = 0
        if bool(getattr(self, "virtual_crouch_enabled", False)) and hasattr(self, "virtual_crouch_target_z"):
            fixed_tz = getattr(self, "fixed_virtual_crouch_target_z", None)
            if fixed_tz is not None:
                self.virtual_crouch_target_z[envs_idx] = float(fixed_tz)
            else:
                dist_cfg = self.virtual_crouch_cfg.get(
                    "target_z_distribution",
                    [[0.32, 0.20], [0.30, 0.40], [0.29, 0.30], [0.27, 0.10]],
                )
                probs = [float(p) for _, p in dist_cfg]
                p_sum = max(sum(probs), 1e-6)
                cdf = torch.cumsum(torch.tensor([p / p_sum for p in probs], device=self.device, dtype=torch.float32), dim=0)
                u = torch.rand((n_reset,), device=self.device, dtype=torch.float32)
                sampled_tz = torch.full((n_reset,), float(dist_cfg[-1][0]), device=self.device, dtype=torch.float32)
                assigned = torch.zeros((n_reset,), device=self.device, dtype=torch.bool)
                for idx_d, (tz_val, _) in enumerate(dist_cfg):
                    m = (~assigned) & (u <= cdf[idx_d]) if idx_d < len(dist_cfg) - 1 else (~assigned)
                    sampled_tz = torch.where(m, torch.full_like(sampled_tz, float(tz_val)), sampled_tz)
                    assigned |= m
                self.virtual_crouch_target_z[envs_idx] = sampled_tz
        if hasattr(self, "crouch_peak_excess_max"):
            self.crouch_peak_excess_max[envs_idx] = 0.0
            self.newly_crouch_peak_excess[envs_idx] = 0.0
        if hasattr(self, "newly_fast_under_bonus"):
            self.newly_fast_under_bonus[envs_idx] = 0.0
        if hasattr(self, "v44_approach_mask"):
            self.v44_approach_mask[envs_idx] = False
            self.v44_passage_mask[envs_idx] = False
        if hasattr(self, "prev_part_top_z"):
            self.prev_part_top_z[envs_idx] = (reset_pos[:, 2:3] + 0.08).expand(-1, 3)
            self.part_top_vz[envs_idx] = 0.0
            self.v42_local_part_overlap[envs_idx] = False
            self.v42_local_part_margin[envs_idx] = 0.0
            self.v42_pred_approach_mask[envs_idx] = False
            self.v42_pred_part_margin[envs_idx] = 0.0
        self.pos_x_history[envs_idx] = reset_pos[:, 0:1]
        self.base_quat[envs_idx] = reset_quat
        self.base_roll[envs_idx] = 0.0
        self.base_pitch[envs_idx] = 0.0
        self.base_yaw[envs_idx] = init_yaw
        self.world_lin_vel[envs_idx] = 0.0
        self.base_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0
        self.projected_gravity[envs_idx] = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.torques[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = False
        self.finished_buf[envs_idx] = False
        self.newly_finished[envs_idx] = False
        self.physical_fall_buf[envs_idx] = False
        self.out_of_lane_buf[envs_idx] = False
        self.out_of_lane_steps[envs_idx] = 0
        self.hurdle_fail_term_buf[envs_idx] = False
        self.invalid_finish_buf[envs_idx] = False
        self.stalled_buf[envs_idx] = False
        self.fell_buf[envs_idx] = False
        self.time_out_buf[envs_idx] = False
        self.in_jump_phase[envs_idx] = False

        if getattr(self, "foot_links", None):
            cur_feet = self._read_foot_positions()
            self.foot_pos[envs_idx] = cur_feet[envs_idx]
            self.prev_foot_pos[envs_idx] = cur_feet[envs_idx]
        else:
            self.foot_pos[envs_idx] = 0.0
            self.prev_foot_pos[envs_idx] = 0.0
        self.foot_in_contact[envs_idx] = True
        self.prev_foot_in_contact[envs_idx] = True
        self.all_feet_airborne_steps[envs_idx] = 0
        self.hind_liftoff_age[envs_idx] = 0.0
        self.foot_state_age[envs_idx] = 0.0
        self.foot_vz[envs_idx] = 0.0
        if hasattr(self, "prev_landing_offset"):
            self.prev_landing_offset[envs_idx] = 0.0
            self.time_since_prev_landing[envs_idx] = 0.0
            self.prev_landing_valid[envs_idx] = False
            self.current_airborne_duration[envs_idx] = 0.0
        if hasattr(self, "prev_landing_hurdle_id"):
            self.prev_landing_hurdle_id[envs_idx] = -1
        if hasattr(self, "flight_crossed_hurdle_id"):
            self.flight_crossed_hurdle_id[envs_idx] = -1
        if hasattr(self, "prefill_partial_episode"):
            self.prefill_partial_episode[envs_idx] = False

        if self.num_hurdles > 0:
            self.hurdle_foot_passed[envs_idx] = False
            self.hurdle_foot_clear_rewarded[envs_idx] = False
            self.hurdle_foot_cross_clearance[envs_idx] = -1.0
            self.hurdle_worst_margin_rewarded[envs_idx] = False
            self.hurdle_geometric_pass[envs_idx] = False
            self.hurdle_post_pass_stable_steps[envs_idx] = 0
            self.hurdle_post_pass_elapsed_steps[envs_idx] = 0
            self.hurdle_contacted[envs_idx] = False
            self.hurdle_knocked[envs_idx] = False
            self.hurdle_bypassed[envs_idx] = False
            self.hurdle_missed[envs_idx] = False
            self.hurdle_failed[envs_idx] = False
            self.hurdle_cleared[envs_idx] = False
            if hasattr(self, "hurdle_over_cleared"):
                self.hurdle_over_cleared[envs_idx] = False
                self.hurdle_under_cleared[envs_idx] = False
                self.hurdle_cross_base_z[envs_idx] = float("nan")
                self.hurdle_cross_vx[envs_idx] = 0.0
            if hasattr(self, "hurdle_indeterminate_cleared"):
                self.hurdle_indeterminate_cleared[envs_idx] = False
                self.hurdle_physical_bar_contact[envs_idx] = False
                self.hurdle_physical_post_contact[envs_idx] = False
                self.hurdle_legacy_contacted[envs_idx] = False
                self.hurdle_first_contact_link[envs_idx] = 0
                self.hurdle_entry_vx_sum[envs_idx] = 0.0
                self.hurdle_entry_vx_cnt[envs_idx] = 0
                self.hurdle_cross_vx_sum[envs_idx] = 0.0
                self.hurdle_cross_vx_cnt[envs_idx] = 0
                self.hurdle_under_overlap_seen[envs_idx] = False
                self.hurdle_under_overlap_clean[envs_idx] = True
            if hasattr(self, "hurdle_local_under_violation"):
                self.hurdle_local_under_overlap_seen[envs_idx] = False
                self.hurdle_local_under_violation[envs_idx] = False
                self.hurdle_under_v31_cleared[envs_idx] = False
                self.hurdle_under_v4_local_cleared[envs_idx] = False
                self.hurdle_missed_cause_bits[envs_idx] = 0
            self.hurdle_jump_flight_achieved[envs_idx] = False
            self.hurdle_jump_landed[envs_idx] = False
            self.hurdle_cycle_airborne_crossed[envs_idx] = False
            self.hurdle_strict_jump_landed[envs_idx] = False
            self.hurdle_airborne_bar_landing_rewarded[envs_idx] = False
            self.phys_cycle_active[envs_idx] = False
            self.phys_cycle_crossed[envs_idx] = False
            self.phys_cycle_steps[envs_idx] = 0
            self.hurdle_physical_jump_landed[envs_idx] = False
            self.hurdle_verified_rewarded[envs_idx] = False
            self.hurdle_cross_recorded[envs_idx] = False
            self.hurdle_cross_min_z[envs_idx] = float("nan")
            self.hurdle_cross_support[envs_idx] = False
            self.hurdle_jump_cleared[envs_idx] = False
            self.hurdle_takeoff_rewarded[envs_idx] = False
            self.hurdle_takeoff_active[envs_idx] = False
            self.hurdle_steps_since_takeoff[envs_idx] = 0
            self.hurdle_flight_steps[envs_idx] = 0
            self.hurdle_flight_rewarded[envs_idx] = False
            self.hurdle_relax_steps[envs_idx] = 0
            self.hurdle_penalty_accum[envs_idx] = 0.0
            self.hurdle_approach_accum[envs_idx] = 0.0

        self.newly_takeoff[envs_idx] = 0.0
        self.newly_flight[envs_idx] = 0.0
        self.newly_airborne_bar_landing[envs_idx] = 0.0
        self.newly_verified_airborne_clearance[envs_idx] = 0.0
        self.newly_safe_airborne_quality[envs_idx] = 0.0
        if hasattr(self, "newly_limbo_speed_bonus"):
            self.newly_limbo_speed_bonus[envs_idx] = 0.0
        if hasattr(self, "newly_route_quality_progress"):
            self.newly_route_quality_progress[envs_idx] = 0.0
            if hasattr(self, "newly_approach_route_quality"):
                self.newly_approach_route_quality[envs_idx] = 0.0
            self.newly_passage_speed_bonus[envs_idx] = 0.0
            self.newly_recovery_bonus[envs_idx] = 0.0
        self.newly_foot_clearance_score[envs_idx] = 0.0
        self.newly_foot_worst_margin_score[envs_idx] = 0.0
        self.step_foot_approach_score[envs_idx] = 0.0
        self.newly_landing_stability_score[envs_idx] = 0.0
        self.newly_cleared_count[envs_idx] = 0
        self.newly_jump_cleared_count[envs_idx] = 0
        self.newly_contacted_weight[envs_idx] = 0.0
        self.newly_knocked_weight[envs_idx] = 0.0
        self.newly_bypassed_count[envs_idx] = 0
        self.newly_missed_crossing[envs_idx] = 0

        self.cur_episode_reward[envs_idx] = 0.0
        log_dict: Dict[str, float] = {}
        for name, buf in self.episode_sums.items():
            log_dict[f"rew_{name}"] = float(torch.mean(buf[envs_idx]).item())
            buf[envs_idx] = 0.0
        self.extras["episode"] = log_dict

    def reset(self) -> Tuple[torch.Tensor, Dict[str, Any]]:
        all_idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(all_idx)
        self._compute_observations()
        return self.obs_buf, self.extras

    def get_observations(self) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return self.obs_buf, self.extras

    def get_privileged_observations(self) -> None:
        return None

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        self.extras.pop("episode", None)
        self.last_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        self.last_base_pos_x[:] = self.base_pos[:, 0]
        if hasattr(self, "last_base_pos_z"):
            self.last_base_pos_z[:] = self.base_pos[:, 2]

        target_dof_pos = self.actions * self.action_scale + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, dofs_idx_local=self.motors_dof_idx)
        self.scene.step()

        self.episode_length_buf += 1
        self._sync_robot_state()
        self.torques[:] = self.kp * (target_dof_pos - self.dof_pos) - self.kv * self.dof_vel

        # Update rolling 1.0s position history for stall detection
        oldest_x = self.pos_x_history[:, 0].clone()
        self.pos_x_history[:, :-1] = self.pos_x_history[:, 1:].clone()
        self.pos_x_history[:, -1] = self.base_pos[:, 0]

        physical_fall_raw = (
            (torch.abs(self.base_roll) > self.term_roll_rad)
            | (torch.abs(self.base_pitch) > self.term_pitch_rad)
            | (self.base_pos[:, 2] < self.term_base_height)
        )

        # Update strict hurdle clearance, bypass, jump phases, and relaxation scales
        self._update_hurdle_metrics(physical_fall_raw)

        outside_lane = torch.abs(self.base_pos[:, 1]) > self.lane_half_width
        self.out_of_lane_steps = torch.where(
            outside_lane,
            self.out_of_lane_steps + 1,
            torch.zeros_like(self.out_of_lane_steps),
        )
        out_of_lane_raw = self.out_of_lane_steps >= self.out_of_lane_steps_thresh

        reached_finish_line = self.base_pos[:, 0] >= self.finish_line_x
        if self.num_hurdles > 0:
            all_hurdles_cleared = self.hurdle_cleared.all(dim=1)
            hurdle_failed_any = self.hurdle_failed.any(dim=1)
            crossed_finish = reached_finish_line & all_hurdles_cleared
            invalid_finish_raw = reached_finish_line & (~all_hurdles_cleared) & (~hurdle_failed_any)
            stalled_raw = (
                (self.episode_length_buf >= (self.stall_grace_steps + self.stall_window_steps))
                & ((self.base_pos[:, 0] - oldest_x) < self.stall_min_progress_m)
            )
        else:
            hurdle_failed_any = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            crossed_finish = reached_finish_line
            invalid_finish_raw = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            stalled_raw = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        (
            physical_fall,
            out_of_lane,
            newly_finished,
            finished_buf,
            time_out,
            reset_buf,
        ) = classify_terminations(
            physical_fall=physical_fall_raw,
            out_of_lane_raw=out_of_lane_raw,
            crossed_finish=crossed_finish,
            already_finished=self.finished_buf,
            episode_length=self.episode_length_buf,
            max_episode_length=self.max_episode_length,
            hurdle_failed=hurdle_failed_any,
            invalid_finish=invalid_finish_raw,
            stalled=stalled_raw,
        )

        self.physical_fall_buf[:] = physical_fall
        self.out_of_lane_buf[:] = out_of_lane
        self.hurdle_fail_term_buf[:] = hurdle_failed_any & (~physical_fall) & (~out_of_lane)
        self.invalid_finish_buf[:] = (
            invalid_finish_raw & (~physical_fall) & (~out_of_lane) & (~self.hurdle_fail_term_buf)
        )
        self.stalled_buf[:] = (
            stalled_raw
            & (~physical_fall)
            & (~out_of_lane)
            & (~self.hurdle_fail_term_buf)
            & (~self.invalid_finish_buf)
        )
        self.newly_finished[:] = newly_finished
        if hasattr(self, "iter_finish_count"):
            self.iter_finish_count += newly_finished.long().sum()
        self.finished_buf[:] = finished_buf
        self.fell_buf[:] = self.physical_fall_buf | self.out_of_lane_buf
        self.time_out_buf[:] = time_out
        self.reset_buf[:] = reset_buf

        # Exclusive terminal reason assignment (codes 1..11 matching TERMINAL_REASON_NAMES)
        if hasattr(self, "last_terminal_reason"):
            term_code = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            if self.num_hurdles > 0:
                hf = self.hurdle_fail_term_buf
                post_c = (
                    self.hurdle_physical_post_contact.any(dim=1)
                    if hasattr(self, "hurdle_physical_post_contact")
                    else torch.zeros_like(hf)
                )
                bar_c = (
                    self.hurdle_physical_bar_contact.any(dim=1)
                    if hasattr(self, "hurdle_physical_bar_contact")
                    else torch.zeros_like(hf)
                ) | self.hurdle_contacted.any(dim=1) | self.hurdle_knocked.any(dim=1)
                byp_c = self.hurdle_bypassed.any(dim=1)
                mis_c = self.hurdle_missed.any(dim=1)
            else:
                hf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
                post_c = hf
                bar_c = hf
                byp_c = hf
                mis_c = hf

            # Assign in reverse priority order so higher-priority reasons overwrite lower
            term_code = torch.where(reset_buf, torch.full_like(term_code, 11), term_code)  # other
            term_code = torch.where(time_out, torch.full_like(term_code, 7), term_code)  # timeout
            term_code = torch.where(newly_finished, torch.full_like(term_code, 1), term_code)  # goal
            term_code = torch.where(self.stalled_buf, torch.full_like(term_code, 6), term_code)  # stall
            term_code = torch.where(self.invalid_finish_buf, torch.full_like(term_code, 9), term_code)  # invalid_finish
            term_code = torch.where(hf & mis_c, torch.full_like(term_code, 8), term_code)  # missed_crossing
            term_code = torch.where(hf & byp_c, torch.full_like(term_code, 5), term_code)  # bypass
            term_code = torch.where(hf & bar_c, torch.full_like(term_code, 3), term_code)  # bar_contact
            term_code = torch.where(hf & post_c, torch.full_like(term_code, 4), term_code)  # post_contact
            term_code = torch.where(self.out_of_lane_buf, torch.full_like(term_code, 10), term_code)  # out_of_lane
            term_code = torch.where(self.physical_fall_buf, torch.full_like(term_code, 2), term_code)  # physical_fall
            self.last_terminal_reason[:] = torch.where(reset_buf, term_code, self.last_terminal_reason)

        # Compute modular rewards (with phase-relaxed continuous penalties during jumps)
        self.rew_buf[:], term_values = compute_rewards(self, self.reward_weights)
        self.cur_episode_reward += self.rew_buf
        for name, val in term_values.items():
            if name in self.episode_sums:
                self.episode_sums[name] += val

        # Preserve termination flags BEFORE auto-reset clears self.reset_buf / self.time_out_buf
        dones = self.reset_buf.clone()
        self.extras["time_outs"] = self.time_out_buf.to(dtype=torch.float32).clone()
        if hasattr(self, "last_terminal_reason"):
            self.extras["terminal_reason"] = self.last_terminal_reason.clone()

        reset_ids = torch.nonzero(dones, as_tuple=False).flatten()
        if len(reset_ids) > 0:
            if hasattr(self, "prefill_partial_episode"):
                valid_stat_ids = reset_ids[~self.prefill_partial_episode[reset_ids]]
            else:
                valid_stat_ids = reset_ids
            if len(valid_stat_ids) > 0:
                done_rews = self.cur_episode_reward[valid_stat_ids].detach().cpu().tolist()
                done_lens = self.episode_length_buf[valid_stat_ids].detach().cpu().tolist()
                self.completed_ep_rewards.extend(float(r) for r in done_rews)
                self.completed_ep_lengths.extend(float(l) for l in done_lens)
                if self.num_hurdles > 0:
                    done_clears = (
                        self.hurdle_cleared[valid_stat_ids].all(dim=1).to(dtype=torch.float32).detach().cpu().tolist()
                    )
                    self.completed_ep_clean_clears.extend(float(c) for c in done_clears)
            if hasattr(self, "prefill_partial_episode"):
                self.prefill_partial_episode[reset_ids] = False

        if self.auto_reset and len(reset_ids) > 0:
            self.reset_idx(reset_ids)

        self._compute_observations()
        return self.obs_buf, self.rew_buf, dones, self.extras

    def clear_episode_stats(self) -> None:
        """Clear rolling episode buffers and per-iter event counters (used after physical prefill)."""
        self.completed_ep_rewards.clear()
        self.completed_ep_lengths.clear()
        self.completed_ep_clean_clears.clear()
        if hasattr(self, "prefill_partial_episode"):
            self.prefill_partial_episode.fill_(True)
        if hasattr(self, "iter_clean_counts"):
            self.iter_clean_counts.zero_()
            self.iter_legacy_counts.zero_()
            self.iter_verified_counts.zero_()
            self.iter_finish_count.zero_()
            self.iter_safe_airborne_sum.zero_()

    def consume_iter_event_counts(self) -> Dict[str, Any]:
        """Return and reset per-iteration event firing counts for Gate A5-0 / P22-03 logging."""
        if not hasattr(self, "iter_clean_counts"):
            return {}
        n_h = self.num_hurdles
        clean_list = [int(x) for x in self.iter_clean_counts[:n_h].detach().cpu().tolist()] if n_h > 0 else []
        legacy_list = [int(x) for x in self.iter_legacy_counts[:n_h].detach().cpu().tolist()] if n_h > 0 else []
        ver_list = [int(x) for x in self.iter_verified_counts[:n_h].detach().cpu().tolist()] if n_h > 0 else []
        fin_cnt = int(self.iter_finish_count.item())
        saq_sum = round(float(self.iter_safe_airborne_sum.item()), 4)
        self.iter_clean_counts.zero_()
        self.iter_legacy_counts.zero_()
        self.iter_verified_counts.zero_()
        self.iter_finish_count.zero_()
        self.iter_safe_airborne_sum.zero_()
        return {
            "clean_per_hurdle": clean_list,
            "legacy_per_hurdle": legacy_list,
            "verified_per_hurdle": ver_list,
            "finish_bonus_count": fin_cnt,
            "safe_airborne_quality_sum": saq_sum,
        }

    def get_episode_stats(self) -> Dict[str, float]:
        """Return recent completed-episode mean reward, length, and clean clear rate."""
        if len(self.completed_ep_rewards) > 0:
            mean_rew = sum(self.completed_ep_rewards) / len(self.completed_ep_rewards)
            mean_len = sum(self.completed_ep_lengths) / len(self.completed_ep_lengths)
        else:
            mean_rew = float(torch.mean(self.cur_episode_reward).item())
            mean_len = float(torch.mean(self.episode_length_buf.to(dtype=torch.float32)).item())
        mean_clean = (
            sum(self.completed_ep_clean_clears) / len(self.completed_ep_clean_clears)
            if len(self.completed_ep_clean_clears) > 0
            else 0.0
        )
        return {
            "mean_reward": float(mean_rew),
            "mean_episode_length": float(mean_len),
            "mean_clean_clear_rate": float(mean_clean),
        }

    def update_tracking_camera(self, env_idx: int = 0) -> None:
        """Move the side-tracking camera to follow the robot along the track."""
        if self.cam is None:
            return
        pos_np = self.base_pos[env_idx].detach().cpu().numpy()
        cam_pos = (
            float(pos_np[0] + self.cam_offset[0]),
            float(self.cam_offset[1]),
            float(self.cam_offset[2]),
        )
        cam_lookat = (
            float(pos_np[0] + self.cam_lookat_offset[0]),
            float(pos_np[1] + self.cam_lookat_offset[1]),
            float(self.cam_lookat_offset[2]),
        )
        self.cam.set_pose(pos=cam_pos, lookat=cam_lookat)
