"""Vectorized Unitree Go2 110m Hurdles RL Environment in Genesis."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import genesis as gs
import numpy as np
import torch

from envs.reward_functions import compute_rewards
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mutually exclusive termination classification.

    Priority order: physical_fall > out_of_lane > valid_finish > time_out.
    Returns:
      (physical_fall, out_of_lane, newly_finished, finished_buf, time_out, reset_buf)
    """
    out_of_lane = out_of_lane_raw & (~physical_fall)
    failed = physical_fall | out_of_lane
    valid_finish = crossed_finish & (~failed)
    newly_finished = valid_finish & (~already_finished)
    finished_buf = already_finished | valid_finish
    time_out = (episode_length >= max_episode_length) & (~failed) & (~finished_buf)
    reset_buf = failed | finished_buf | time_out
    return physical_fall, out_of_lane, newly_finished, finished_buf, time_out, reset_buf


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
    ) -> None:
        self.cfg = cfg
        self.auto_reset = auto_reset
        self.randomize_reset = randomize_reset
        env_cfg = cfg["env"]
        track_cfg = cfg["track"]
        eval_cfg = cfg.get("eval", {})

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_envs = int(num_envs if num_envs is not None else env_cfg["num_envs"])
        self.dt = float(env_cfg["dt"])
        self.substeps = int(env_cfg.get("substeps", 2))
        self.max_episode_length = int(math.ceil(float(env_cfg["episode_length_s"]) / self.dt))

        self.num_actions = len(GO2_JOINT_NAMES)
        # Obs (53): ang_vel(3) + proj_grav(3) + commands(3) + dof_pos(12) + dof_vel(12)
        #           + actions(12) + course_state(5) + hurdle_info(3)
        self.num_obs = 53
        self.num_privileged_obs = None

        self.action_scale = float(env_cfg.get("action_scale", 0.25))
        self.clip_actions = float(env_cfg.get("clip_actions", 10.0))
        self.kp = float(env_cfg.get("kp", 20.0))
        self.kv = float(env_cfg.get("kv", 0.5))
        self.target_vx = float(env_cfg.get("target_vx", 1.5))
        self.tracking_velocity_width = float(env_cfg.get("tracking_velocity_width", 0.5))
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

        self.hurdle_knock_cos_thresh = math.cos(
            math.radians(float(env_cfg.get("hurdle_knock_tilt_deg", 35.0)))
        )
        self.hurdle_knock_disp_m = float(env_cfg.get("hurdle_knock_disp_m", 0.18))
        self.reward_weights: Dict[str, float] = dict(cfg.get("reward_weights", {}))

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

        # Build tartan track, lane markings, and dynamic L-shaped hurdles
        self.track: TrackArtifacts = build_track(self.scene, track_cfg)
        self.num_hurdles = len(self.track.hurdle_entities)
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

        self.default_dof_pos = torch.tensor(
            [GO2_DEFAULT_JOINT_ANGLES[name] for name in GO2_JOINT_NAMES],
            device=self.device,
            dtype=torch.float32,
        )
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )

        # Precompute hurdle X positions tensor
        if self.num_hurdles > 0:
            self.hurdle_x_tensor = torch.tensor(
                [p[0] for p in self.track.hurdle_init_positions],
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self.hurdle_x_tensor = torch.empty(0, device=self.device, dtype=torch.float32)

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
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.base_roll = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.base_pitch = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.base_yaw = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.world_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        self.commands = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.commands[:, 0] = self.target_vx

        # Hurdle & race status buffers
        self.hurdle_knocked = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.hurdle_cleared = torch.zeros((self.num_envs, self.num_hurdles), device=self.device, dtype=torch.bool)
        self.newly_knocked_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.newly_cleared_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.finished_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.newly_finished = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.physical_fall_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.out_of_lane_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.out_of_lane_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.fell_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Episode reward logging for RSL-RL and learning curve history
        self.episode_sums: Dict[str, torch.Tensor] = {
            name: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            for name in self.reward_weights.keys()
        }
        self.cur_episode_reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.completed_ep_rewards: Deque[float] = deque(maxlen=256)
        self.completed_ep_lengths: Deque[float] = deque(maxlen=256)
        self.extras: Dict[str, Any] = {"observations": {}}

        self.reset()

    def _to_tensor(self, arr: Any) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            t = arr.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(arr, device=self.device, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def _sync_robot_state(self) -> None:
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

    def _update_hurdle_metrics(self) -> None:
        self.newly_knocked_count.zero_()
        self.newly_cleared_count.zero_()
        if self.num_hurdles == 0:
            return

        robot_x = self.base_pos[:, 0]
        for h_idx, entity in enumerate(self.track.hurdle_entities):
            init_x = self.track.hurdle_init_positions[h_idx][0]
            h_pos = self._to_tensor(entity.get_pos())
            h_quat = self._to_tensor(entity.get_quat())

            up_z = quat_local_up_z(h_quat)
            disp_x = torch.abs(h_pos[:, 0] - init_x)
            knocked_now = (up_z < self.hurdle_knock_cos_thresh) | (disp_x > self.hurdle_knock_disp_m)

            newly_knocked = knocked_now & (~self.hurdle_knocked[:, h_idx])
            self.hurdle_knocked[:, h_idx] |= knocked_now
            self.newly_knocked_count += newly_knocked.long()

            passed = robot_x > (init_x + 0.25)
            newly_cleared = passed & (~self.hurdle_cleared[:, h_idx]) & (~self.hurdle_knocked[:, h_idx])
            self.hurdle_cleared[:, h_idx] |= newly_cleared
            self.newly_cleared_count += newly_cleared.long()

    def _compute_next_hurdle_obs(self) -> torch.Tensor:
        """Compute [relative_dx_norm, next_hurdle_height_m, has_upcoming] for each env."""
        out = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        if self.num_hurdles == 0:
            out[:, 0] = 1.0
            return out

        robot_x = self.base_pos[:, 0:1]  # (N, 1)
        rel_dx = self.hurdle_x_tensor.unsqueeze(0) - robot_x  # (N, H)
        upcoming_mask = rel_dx > -0.15  # still approaching or right over hurdle
        masked_dx = torch.where(upcoming_mask, rel_dx, torch.full_like(rel_dx, 1e6))
        min_dx, _ = torch.min(masked_dx, dim=1)
        has_upcoming = min_dx < 1e5

        dx_norm = torch.where(
            has_upcoming,
            torch.clamp(min_dx / 10.0, -0.2, 1.0),
            torch.ones_like(min_dx),
        )
        next_h = torch.where(
            has_upcoming,
            torch.full_like(min_dx, self.track.hurdle_height_m),
            torch.zeros_like(min_dx),
        )
        out[:, 0] = dx_norm
        out[:, 1] = next_h
        out[:, 2] = has_upcoming.to(dtype=torch.float32)
        return out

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
        hurdle_obs = self._compute_next_hurdle_obs()
        self.obs_buf = torch.cat(
            [
                self.base_ang_vel * 0.25,
                self.projected_gravity,
                self.commands * torch.tensor([0.5, 0.5, 0.25], device=self.device),
                (self.dof_pos - self.default_dof_pos) * 1.0,
                self.dof_vel * 0.05,
                self.actions,
                course_obs,
                hurdle_obs,
            ],
            dim=-1,
        )

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return

        n_reset = len(envs_idx)
        # Reset robot joints and root pose (with optional small eval perturbation)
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

        # Reset dynamic L-shaped hurdles upright at initial track positions
        for h_idx, entity in enumerate(self.track.hurdle_entities):
            hx, hy, hz = self.track.hurdle_init_positions[h_idx]
            h_pos = torch.tensor([hx, hy, hz], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(n_reset, 1)
            h_quat = self.base_init_quat.unsqueeze(0).repeat(n_reset, 1)
            entity.set_pos(h_pos, zero_velocity=True, envs_idx=envs_idx)
            entity.set_quat(h_quat, zero_velocity=True, envs_idx=envs_idx)

        # Reset state & tracking buffers
        self.base_pos[envs_idx] = reset_pos
        self.last_base_pos_x[envs_idx] = reset_pos[:, 0]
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
        self.fell_buf[envs_idx] = False
        self.time_out_buf[envs_idx] = False

        if self.num_hurdles > 0:
            self.hurdle_knocked[envs_idx] = False
            self.hurdle_cleared[envs_idx] = False
        self.newly_knocked_count[envs_idx] = 0
        self.newly_cleared_count[envs_idx] = 0

        # Log episode reward breakdown for RSL-RL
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
        self.last_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        self.last_base_pos_x[:] = self.base_pos[:, 0]

        target_dof_pos = self.actions * self.action_scale + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, dofs_idx_local=self.motors_dof_idx)
        self.scene.step()

        self.episode_length_buf += 1
        self._sync_robot_state()
        self.torques[:] = self.kp * (target_dof_pos - self.dof_pos) - self.kv * self.dof_vel

        # Update hurdle knockdown & clearance counters
        self._update_hurdle_metrics()

        # Check finish line crossing and mutually exclusive termination criteria
        physical_fall_raw = (
            (torch.abs(self.base_roll) > self.term_roll_rad)
            | (torch.abs(self.base_pitch) > self.term_pitch_rad)
            | (self.base_pos[:, 2] < self.term_base_height)
        )
        outside_lane = torch.abs(self.base_pos[:, 1]) > self.lane_half_width
        self.out_of_lane_steps = torch.where(
            outside_lane,
            self.out_of_lane_steps + 1,
            torch.zeros_like(self.out_of_lane_steps),
        )
        out_of_lane_raw = self.out_of_lane_steps >= self.out_of_lane_steps_thresh
        crossed_finish = self.base_pos[:, 0] >= self.finish_line_x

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
        )

        self.physical_fall_buf[:] = physical_fall
        self.out_of_lane_buf[:] = out_of_lane
        self.newly_finished[:] = newly_finished
        self.finished_buf[:] = finished_buf
        self.fell_buf[:] = self.physical_fall_buf | self.out_of_lane_buf
        self.time_out_buf[:] = time_out
        self.reset_buf[:] = reset_buf

        # Compute modular rewards
        self.rew_buf[:], term_values = compute_rewards(self, self.reward_weights)
        self.cur_episode_reward += self.rew_buf
        for name, val in term_values.items():
            if name in self.episode_sums:
                self.episode_sums[name] += val

        # Preserve termination flags BEFORE auto-reset clears self.reset_buf / self.time_out_buf
        dones = self.reset_buf.clone()
        self.extras["time_outs"] = self.time_out_buf.to(dtype=torch.float32).clone()

        # Record completed episode stats before auto-reset wipes buffers
        reset_ids = torch.nonzero(dones, as_tuple=False).flatten()
        if len(reset_ids) > 0:
            done_rews = self.cur_episode_reward[reset_ids].detach().cpu().tolist()
            done_lens = self.episode_length_buf[reset_ids].detach().cpu().tolist()
            self.completed_ep_rewards.extend(float(r) for r in done_rews)
            self.completed_ep_lengths.extend(float(l) for l in done_lens)

        # Auto-reset terminated envs (disabled during evaluation to inspect final state)
        if self.auto_reset and len(reset_ids) > 0:
            self.reset_idx(reset_ids)

        self._compute_observations()
        return self.obs_buf, self.rew_buf, dones, self.extras

    def get_episode_stats(self) -> Dict[str, float]:
        """Return recent completed-episode mean reward and length (with active fallback)."""
        if len(self.completed_ep_rewards) > 0:
            mean_rew = sum(self.completed_ep_rewards) / len(self.completed_ep_rewards)
            mean_len = sum(self.completed_ep_lengths) / len(self.completed_ep_lengths)
        else:
            mean_rew = float(torch.mean(self.cur_episode_reward).item())
            mean_len = float(torch.mean(self.episode_length_buf.to(dtype=torch.float32)).item())
        return {
            "mean_reward": float(mean_rew),
            "mean_episode_length": float(mean_len),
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
