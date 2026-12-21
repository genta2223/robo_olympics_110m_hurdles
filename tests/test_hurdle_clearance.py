"""Unit tests for strict 4-foot hurdle clearance, bypass detection, landing stability, and jump rewards."""

from __future__ import annotations

from collections import deque
import math
import os
import sys
import types
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if "genesis" not in sys.modules:
    stub_gs = types.ModuleType("genesis")
    stub_gs.Scene = object
    sys.modules["genesis"] = stub_gs
if "rsl_rl" not in sys.modules:
    stub_rsl = types.ModuleType("rsl_rl")
    stub_runners = types.ModuleType("rsl_rl.runners")
    stub_runners.OnPolicyRunner = object
    sys.modules["rsl_rl"] = stub_rsl
    sys.modules["rsl_rl.runners"] = stub_runners

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from envs.reward_functions import EVENT_REWARD_NAMES, PHASE_RELAXED_REWARDS, compute_rewards  # noqa: E402
from envs.track_builder import TrackArtifacts  # noqa: E402
from scripts.train import expand_state_dict_obs_dim, load_checkpoint_with_obs_expansion, run_physical_prefill  # noqa: E402


class _MockScene:
    def step(self) -> None:
        pass


class _MockLink:
    def __init__(self, pos: torch.Tensor, quat: torch.Tensor | None = None) -> None:
        self.pos = pos
        self.quat = (
            quat
            if quat is not None
            else torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).unsqueeze(0).repeat(pos.shape[0], 1)
        )

    def get_pos(self) -> torch.Tensor:
        return self.pos.clone()

    def get_quat(self) -> torch.Tensor:
        return self.quat.clone()


class _MockHurdleEntity:
    def __init__(self, num_envs: int, init_pos: tuple[float, float, float]) -> None:
        self.pos = torch.tensor(init_pos, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        self.quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)

    def get_pos(self) -> torch.Tensor:
        return self.pos.clone()

    def get_quat(self) -> torch.Tensor:
        return self.quat.clone()

    def set_pos(self, pos, zero_velocity=True, envs_idx=None) -> None:
        self.pos[envs_idx] = pos

    def set_quat(self, quat, zero_velocity=True, envs_idx=None) -> None:
        self.quat[envs_idx] = quat


class _MockRobot:
    def __init__(self, num_envs: int) -> None:
        self.pos = torch.tensor([4.0, 0.0, 0.35], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        self.quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        self.vel = torch.tensor([1.4, 0.0, 0.0], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        self.ang = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.dof_pos = torch.zeros((num_envs, 12), dtype=torch.float32)
        self.dof_vel = torch.zeros((num_envs, 12), dtype=torch.float32)
        # 4 feet: FL, FR, RL, RR
        self.foot_links = [
            _MockLink(torch.tensor([4.15, 0.12, 0.02], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)),
            _MockLink(torch.tensor([4.15, -0.12, 0.02], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)),
            _MockLink(torch.tensor([3.85, 0.12, 0.02], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)),
            _MockLink(torch.tensor([3.85, -0.12, 0.02], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)),
        ]

    def control_dofs_position(self, target, dofs_idx_local=None) -> None:
        pass

    def get_pos(self) -> torch.Tensor:
        return self.pos.clone()

    def get_quat(self) -> torch.Tensor:
        return self.quat.clone()

    def get_vel(self) -> torch.Tensor:
        return self.vel.clone()

    def get_ang(self) -> torch.Tensor:
        return self.ang.clone()

    def get_dofs_position(self, dofs_idx_local=None) -> torch.Tensor:
        return self.dof_pos.clone()

    def get_dofs_velocity(self, dofs_idx_local=None) -> torch.Tensor:
        return self.dof_vel.clone()

    def set_dofs_position(self, position, dofs_idx_local=None, zero_velocity=True, envs_idx=None) -> None:
        self.dof_pos[envs_idx] = position

    def set_pos(self, pos, zero_velocity=True, envs_idx=None) -> None:
        self.pos[envs_idx] = pos

    def set_quat(self, quat, zero_velocity=True, envs_idx=None) -> None:
        self.quat[envs_idx] = quat


def _build_hurdle_test_env(
    num_envs: int = 1,
    hurdle_positions: list[float] | None = None,
    hurdle_height_m: float = 0.05,
    hurdle_width_m: float = 1.4,
    num_obs: int = 53,
) -> HurdleEnv:
    if hurdle_positions is None:
        hurdle_positions = [5.0]
    num_hurdles = len(hurdle_positions)

    env = object.__new__(HurdleEnv)
    env.device = torch.device("cpu")
    env.num_envs = num_envs
    env.num_actions = 12
    env.num_obs = num_obs
    env.dt = 0.02
    env.max_episode_length = 750
    env.auto_reset = False
    env.randomize_reset = False
    env.action_scale = 0.25
    env.clip_actions = 10.0
    env.kp = 25.0
    env.kv = 0.6
    env.target_vx = 1.4
    env.tracking_velocity_width = 0.75
    env.jump_tracking_velocity_width = 1.10
    env.base_height_target = 0.32
    env.start_x = -0.45
    env.lane_half_width = 0.9
    env.term_roll_rad = math.radians(45.0)
    env.term_pitch_rad = math.radians(50.0)
    env.term_base_height = 0.15
    env.out_of_lane_steps_thresh = 5

    env.hurdle_contact_cos_thresh = math.cos(math.radians(8.0))
    env.hurdle_contact_disp_m = 0.03
    env.hurdle_knock_cos_thresh = math.cos(math.radians(35.0))
    env.hurdle_knock_disp_m = 0.18
    env.foot_radius = 0.022
    env.foot_contact_height_thresh = 0.035
    env.min_foot_clearance_m = 0.015
    env.target_foot_clearance_m = 0.035
    env.clearance_sigmoid_width_m = 0.015
    env.torso_bypass_y_m = 0.35
    env.foot_pass_margin_x_m = 0.05
    env.post_pass_stable_steps_req = 15  # 0.30s at dt=0.02
    env.post_pass_confirm_timeout_steps = 40
    env.missed_crossing_margin_x_m = 0.80
    env.hurdle_penalty_floor = -8.0
    env.landing_roll_rad = math.radians(25.0)
    env.landing_pitch_rad = math.radians(30.0)
    env.landing_min_height_m = 0.20
    env.landing_min_vx_mps = 0.50
    env.max_phase_relax_steps = 47
    env.hurdle_x_jitter_m = 0.0
    env.nominal_position_probability = 0.20
    env.foot_approach_window_m = 0.40
    env.foot_approach_peak_m = 0.12
    env.foot_approach_sigma_m = 0.18
    env.foot_approach_cap = 2.0
    env.max_takeoff_to_flight_steps = 10
    env.min_flight_steps = 3
    env.max_flight_steps = 22
    env.stall_window_steps = 50
    env.stall_grace_steps = 50
    env.stall_min_progress_m = 0.15

    hurdle_entities = [_MockHurdleEntity(num_envs, (hx, 0.0, 0.002)) for hx in hurdle_positions]
    hurdle_init_pos = [(hx, 0.0, 0.002) for hx in hurdle_positions]
    env.track = TrackArtifacts(
        ground=None,
        hurdle_entities=hurdle_entities,
        hurdle_init_positions=hurdle_init_pos,
        hurdle_height_m=hurdle_height_m if num_hurdles > 0 else 0.0,
        hurdle_width_m=hurdle_width_m,
        finish_line_x=12.0,
    )
    env.num_hurdles = num_hurdles
    env.hurdle_width_m = hurdle_width_m
    env.finish_line_x = 12.0
    env.hurdle_x_tensor = (
        torch.tensor(hurdle_positions, dtype=torch.float32) if num_hurdles > 0 else torch.empty(0, dtype=torch.float32)
    )
    env.hurdle_initial_x = (
        env.hurdle_x_tensor.unsqueeze(0).repeat(num_envs, 1)
        if num_hurdles > 0
        else torch.empty((num_envs, 0), dtype=torch.float32)
    )

    env.scene = _MockScene()
    env.robot = _MockRobot(num_envs)
    env.foot_links = env.robot.foot_links
    env.foot_uses_offset = [False] * 4
    env.foot_local_offset_tensor = torch.zeros((4, 3), dtype=torch.float32)
    env.foot_clearance_weights = torch.tensor([1.0, 1.0, 1.5, 1.5], dtype=torch.float32) / 5.0
    env.motors_dof_idx = list(range(12))
    env.default_dof_pos = torch.zeros(12, dtype=torch.float32)
    env.base_init_pos = torch.tensor([-0.45, 0.0, 0.42], dtype=torch.float32)
    env.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    env.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32).repeat(num_envs, 1)

    env.reward_weights = {
        "tracking_lin_vel_x": 6.0,
        "forward_progress": 2.0,
        "foot_approach": 2.0,
        "jump_takeoff": 0.75,
        "jump_flight": 0.75,
        "airborne_bar_landing": 0.25,
        "verified_airborne_clearance": 0.25,
        "safe_airborne_quality": 1.0,
        "foot_clearance": 4.0,
        "foot_worst_margin": 3.0,
        "landing_stability": 3.0,
        "hurdle_clearance": 15.0,
        "jump_clearance_bonus": 2.0,
        "hurdle_contact": -5.0,
        "hurdle_knockdown": -8.0,
        "hurdle_bypass": -8.0,
        "missed_crossing": -5.0,
        "invalid_finish": -5.0,
        "stall_penalty": -3.0,
        "finish_bonus": 15.0,
    }

    env.obs_buf = torch.zeros((num_envs, num_obs), dtype=torch.float32)
    env.rew_buf = torch.zeros(num_envs, dtype=torch.float32)
    env.reset_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
    env.actions = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.last_actions = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.dof_pos = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.dof_vel = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.torques = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.base_pos = env.robot.pos.clone()
    env.last_base_pos_x = env.robot.pos[:, 0].clone()
    env.last_base_pos_z = env.robot.pos[:, 2].clone()
    env.pos_x_history = env.robot.pos[:, 0:1].repeat(1, env.stall_window_steps)
    env.base_quat = env.robot.quat.clone()
    env.base_roll = torch.zeros(num_envs, dtype=torch.float32)
    env.base_pitch = torch.zeros(num_envs, dtype=torch.float32)
    env.base_yaw = torch.zeros(num_envs, dtype=torch.float32)
    env.world_lin_vel = env.robot.vel.clone()
    env.base_lin_vel = env.robot.vel.clone()
    env.base_ang_vel = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.projected_gravity = env.global_gravity.clone()
    env.commands = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.commands[:, 0] = 1.4

    env.foot_pos = env._read_foot_positions()
    env.prev_foot_pos = env.foot_pos.clone()
    env.foot_in_contact = torch.ones((num_envs, 4), dtype=torch.bool)
    env.prev_foot_in_contact = torch.ones((num_envs, 4), dtype=torch.bool)
    env.all_feet_airborne_steps = torch.zeros(num_envs, dtype=torch.long)
    env.hind_liftoff_age = torch.zeros(num_envs, dtype=torch.float32)
    env.foot_state_age = torch.zeros((num_envs, 4), dtype=torch.float32)
    env.foot_vz = torch.zeros((num_envs, 4), dtype=torch.float32)
    env.prev_landing_offset = torch.zeros(num_envs, dtype=torch.float32)
    env.time_since_prev_landing = torch.zeros(num_envs, dtype=torch.float32)
    env.prev_landing_valid = torch.zeros(num_envs, dtype=torch.bool)
    env.prev_landing_hurdle_id = torch.full((num_envs,), -1, dtype=torch.long)
    env.flight_crossed_hurdle_id = torch.full((num_envs,), -1, dtype=torch.long)
    env.current_airborne_duration = torch.zeros(num_envs, dtype=torch.float32)
    env.prefill_partial_episode = torch.zeros(num_envs, dtype=torch.bool)

    env.hurdle_foot_passed = torch.zeros((num_envs, num_hurdles, 4), dtype=torch.bool)
    env.hurdle_foot_clear_rewarded = torch.zeros((num_envs, num_hurdles, 4), dtype=torch.bool)
    env.hurdle_foot_cross_clearance = torch.full((num_envs, num_hurdles, 4), -1.0, dtype=torch.float32)
    env.hurdle_worst_margin_rewarded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_geometric_pass = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_post_pass_stable_steps = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_post_pass_elapsed_steps = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_contacted = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_knocked = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_bypassed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_missed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_failed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_cleared = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.adaptive_height_enabled = False
    env.adaptive_height_cfg = {}
    env.bar_thickness_m = 0.03
    env.suppress_jump_shaping_on_high_bar = True
    env.fixed_adaptive_heights = None
    env.hurdle_bar_top_z = torch.full((num_envs, num_hurdles), float(hurdle_height_m), dtype=torch.float32)
    env.hurdle_bar_bottom_z = torch.clamp(env.hurdle_bar_top_z - env.bar_thickness_m, min=0.0)
    env.hurdle_over_cleared = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_under_cleared = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_cross_base_z = torch.full((num_envs, num_hurdles), float("nan"), dtype=torch.float32)
    env.hurdle_cross_vx = torch.zeros((num_envs, num_hurdles), dtype=torch.float32)
    env.newly_limbo_speed_bonus = torch.zeros(num_envs, dtype=torch.float32)
    env.hurdle_jump_flight_achieved = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_jump_landed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_cycle_airborne_crossed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_strict_jump_landed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_airborne_bar_landing_rewarded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.phys_cycle_active = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.phys_cycle_crossed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.phys_cycle_steps = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_physical_jump_landed = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_verified_rewarded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_cross_recorded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_cross_min_z = torch.full((num_envs, num_hurdles), float("nan"), dtype=torch.float32)
    env.hurdle_cross_support = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_jump_cleared = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_takeoff_rewarded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_takeoff_active = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_steps_since_takeoff = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_flight_steps = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_flight_rewarded = torch.zeros((num_envs, num_hurdles), dtype=torch.bool)
    env.hurdle_relax_steps = torch.zeros((num_envs, num_hurdles), dtype=torch.long)
    env.hurdle_penalty_accum = torch.zeros((num_envs, num_hurdles), dtype=torch.float32)
    env.hurdle_approach_accum = torch.zeros((num_envs, num_hurdles), dtype=torch.float32)

    env.newly_takeoff = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_flight = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_airborne_bar_landing = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_verified_airborne_clearance = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_safe_airborne_quality = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_foot_clearance_score = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_foot_worst_margin_score = torch.zeros(num_envs, dtype=torch.float32)
    env.step_foot_approach_score = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_landing_stability_score = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_cleared_count = torch.zeros(num_envs, dtype=torch.long)
    env.newly_jump_cleared_count = torch.zeros(num_envs, dtype=torch.long)
    env.newly_contacted_weight = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_knocked_weight = torch.zeros(num_envs, dtype=torch.float32)
    env.newly_bypassed_count = torch.zeros(num_envs, dtype=torch.long)
    env.newly_missed_crossing = torch.zeros(num_envs, dtype=torch.long)
    env.in_jump_phase = torch.zeros(num_envs, dtype=torch.bool)
    env.diagnostic_presented_x = None
    env.phase_scales = {name: torch.ones(num_envs, dtype=torch.float32) for name in PHASE_RELAXED_REWARDS}

    env.finished_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.newly_finished = torch.zeros(num_envs, dtype=torch.bool)
    env.physical_fall_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.out_of_lane_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.out_of_lane_steps = torch.zeros(num_envs, dtype=torch.long)
    env.hurdle_fail_term_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.invalid_finish_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.stalled_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.fell_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.time_out_buf = torch.zeros(num_envs, dtype=torch.bool)

    env.episode_sums = {k: torch.zeros(num_envs, dtype=torch.float32) for k in env.reward_weights}
    env.cur_episode_reward = torch.zeros(num_envs, dtype=torch.float32)
    env.completed_ep_rewards = deque(maxlen=64)
    env.completed_ep_lengths = deque(maxlen=64)
    env.completed_ep_clean_clears = deque(maxlen=64)
    env.iter_clean_counts = torch.zeros(max(num_hurdles, 1), dtype=torch.long)
    env.iter_legacy_counts = torch.zeros(max(num_hurdles, 1), dtype=torch.long)
    env.iter_verified_counts = torch.zeros(max(num_hurdles, 1), dtype=torch.long)
    env.iter_finish_count = torch.zeros(1, dtype=torch.long)
    env.iter_safe_airborne_sum = torch.zeros(1, dtype=torch.float32)
    env.extras = {"observations": {}}
    return env


def _set_feet(env: HurdleEnv, coords: list[tuple[float, float, float]]) -> None:
    for i, (fx, fy, fz) in enumerate(coords):
        env.robot.foot_links[i].pos[0] = torch.tensor([fx, fy, fz], dtype=torch.float32)


class TestHurdleClearance(unittest.TestCase):
    def test_1_torso_only_pass_not_cleared(self) -> None:
        """Torso crosses hurdle while all 4 feet remain behind -> NOT cleared and hurdle stays observed."""
        env = _build_hurdle_test_env()
        env.robot.pos[0] = torch.tensor([5.20, 0.0, 0.35])
        _set_feet(env, [(4.90, 0.12, 0.02), (4.90, -0.12, 0.02), (4.70, 0.12, 0.02), (4.70, -0.12, 0.02)])

        obs, _, _, _ = env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_geometric_pass[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))
        # Hurdle observation still active (has_upcoming == 1.0)
        self.assertEqual(obs[0, -1].item(), 1.0)

    def test_2_front_feet_only_pass_not_cleared(self) -> None:
        """Only front feet cross over bar while hind feet remain behind -> NOT cleared."""
        env = _build_hurdle_test_env()
        env.robot.pos[0] = torch.tensor([5.05, 0.0, 0.35])
        _set_feet(env, [(5.15, 0.12, 0.12), (5.15, -0.12, 0.12), (4.85, 0.12, 0.02), (4.85, -0.12, 0.02)])

        env.step(torch.zeros((1, 12)))
        self.assertEqual(env.hurdle_foot_passed[0, 0].tolist(), [True, True, False, False])
        self.assertFalse(bool(env.hurdle_geometric_pass[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

    def test_3_lateral_bypass_fails_permanently(self) -> None:
        """Torso swerves around hurdle (|y| > 0.35m) -> permanent bypass failure & penalty."""
        env = _build_hurdle_test_env()
        env.robot.pos[0] = torch.tensor([5.02, 0.50, 0.35])
        _set_feet(env, [(5.15, 0.60, 0.12), (5.15, 0.40, 0.12), (5.10, 0.60, 0.12), (5.10, 0.40, 0.12)])

        _, rew, _, _ = env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_bypassed[0, 0].item()))
        self.assertTrue(bool(env.hurdle_failed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))
        self.assertLess(rew[0].item(), -7.0)

    def test_4_delayed_fall_at_0_20s_after_pass_fails(self) -> None:
        """All 4 feet clear bar, robot stays upright for 10 steps (0.20s), then falls -> NOT cleared."""
        env = _build_hurdle_test_env()
        # Step 1: all 4 feet cross bar cleanly
        env.robot.pos[0] = torch.tensor([5.15, 0.0, 0.35])
        _set_feet(env, [(5.20, 0.12, 0.12), (5.20, -0.12, 0.12), (5.10, 0.12, 0.12), (5.10, -0.12, 0.12)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_geometric_pass[0, 0].item()))

        # Steps 2..10: upright for 0.20s total (10 steps < 15 steps)
        for _ in range(9):
            env.robot.pos[0, 0] += 0.03
            env.step(torch.zeros((1, 12)))
            self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

        # Step 11 (0.22s): robot collapses (base_z = 0.10 < 0.15)
        env.robot.pos[0, 2] = 0.10
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_failed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

    def test_5_full_4_foot_pass_and_0_30s_stability_clears_and_unlocks_goal(self) -> None:
        """Takeoff + 3-step airborne flight + 4-foot clearance + 15 stable steps -> clean & jump clearance."""
        env = _build_hurdle_test_env()
        # Step 1: takeoff in approach window [0.15, 0.85]m before x=5.0
        env.robot.pos[0] = torch.tensor([4.50, 0.0, 0.38])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.50])
        _set_feet(env, [(4.65, 0.12, 0.08), (4.65, -0.12, 0.08), (4.35, 0.12, 0.08), (4.35, -0.12, 0.08)])
        env.step(torch.zeros((1, 12)))
        self.assertEqual(env.newly_takeoff[0].item(), 1.0)

        # Steps 2..3: remain airborne >= 3 steps near hurdle (|dx| < 0.45)
        for x in (4.70, 4.90):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.42])
            _set_feet(env, [(x + 0.05, 0.12, 0.12), (x + 0.05, -0.12, 0.12), (x - 0.05, 0.12, 0.12), (x - 0.05, -0.12, 0.12)])
            env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_jump_flight_achieved[0, 0].item()))

        # Step 4: all 4 feet cross bar cleanly (> 5.05) -> 1st stable step
        env.robot.pos[0] = torch.tensor([5.20, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(5.30, 0.12, 0.12), (5.30, -0.12, 0.12), (5.10, 0.12, 0.12), (5.10, -0.12, 0.12)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_geometric_pass[0, 0].item()))
        self.assertGreater(env.newly_foot_clearance_score[0].item(), 0.0)
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

        # Remaining 14 stable steps with feet landing on ground -> total 15 steps (0.30s)
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        for _ in range(14):
            env.robot.pos[0, 0] += 0.03
            env.step(torch.zeros((1, 12)))

        self.assertTrue(bool(env.hurdle_jump_landed[0, 0].item()))
        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))
        self.assertTrue(bool(env.hurdle_jump_cleared[0, 0].item()))
        self.assertGreater(env.newly_landing_stability_score[0].item(), 0.0)

        # Crossing finish line now succeeds because all hurdles are cleared
        env.robot.pos[0, 0] = 12.1
        _, _, dones, _ = env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.finished_buf[0].item()))
        self.assertTrue(bool(dones[0].item()))

    def test_6_single_step_jump_interpolation_succeeds(self) -> None:
        """Feet jump from x=4.90 to x=5.15 in a single step at z=0.12 -> interpolated clearance passes."""
        env = _build_hurdle_test_env()
        # Start just before hurdle
        env.robot.pos[0] = torch.tensor([4.90, 0.0, 0.36])
        _set_feet(env, [(4.92, 0.12, 0.12), (4.92, -0.12, 0.12), (4.88, 0.12, 0.12), (4.88, -0.12, 0.12)])
        env.step(torch.zeros((1, 12)))

        # Single-step leap over x=5.0 to x=5.15
        env.robot.pos[0] = torch.tensor([5.20, 0.0, 0.36])
        _set_feet(env, [(5.20, 0.12, 0.12), (5.20, -0.12, 0.12), (5.12, 0.12, 0.12), (5.12, -0.12, 0.12)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_foot_passed[0, 0].all().item()))
        self.assertTrue(bool(env.hurdle_geometric_pass[0, 0].item()))

        for _ in range(14):
            env.robot.pos[0, 0] += 0.03
            env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))

    def test_7_flat_ground_airborne_gives_zero_jump_reward(self) -> None:
        """Jumping on flat ground (no hurdles or far from hurdle) yields strictly 0 jump rewards."""
        env = _build_hurdle_test_env(hurdle_positions=[])
        env.robot.pos[0] = torch.tensor([2.0, 0.0, 0.45])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.60])
        _set_feet(env, [(2.15, 0.12, 0.15), (2.15, -0.12, 0.15), (1.85, 0.12, 0.15), (1.85, -0.12, 0.15)])

        for _ in range(5):
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, env.reward_weights)
            self.assertEqual(terms["jump_takeoff"].item(), 0.0)
            self.assertEqual(terms["jump_flight"].item(), 0.0)
            self.assertEqual(terms["foot_clearance"].item(), 0.0)
            self.assertEqual(terms["hurdle_clearance"].item(), 0.0)
            self.assertEqual(terms["jump_clearance_bonus"].item(), 0.0)

    def test_8_reset_clears_all_hurdle_and_airborne_state(self) -> None:
        """reset_idx completely wipes all hurdle tracking, airborne, and relaxation state."""
        env = _build_hurdle_test_env()
        env.hurdle_foot_passed[:] = True
        env.hurdle_geometric_pass[:] = True
        env.hurdle_post_pass_stable_steps[:] = 12
        env.hurdle_contacted[:] = True
        env.hurdle_knocked[:] = True
        env.hurdle_bypassed[:] = True
        env.hurdle_failed[:] = True
        env.hurdle_cleared[:] = True
        env.hurdle_jump_flight_achieved[:] = True
        env.hurdle_jump_cleared[:] = True
        env.hurdle_takeoff_rewarded[:] = True
        env.hurdle_flight_rewarded[:] = True
        env.hurdle_relax_steps[:] = 30
        env.all_feet_airborne_steps[:] = 5

        env.reset_idx(torch.tensor([0], dtype=torch.long))

        self.assertFalse(bool(env.hurdle_foot_passed.any().item()))
        self.assertFalse(bool(env.hurdle_geometric_pass.any().item()))
        self.assertEqual(int(env.hurdle_post_pass_stable_steps.sum().item()), 0)
        self.assertFalse(bool(env.hurdle_contacted.any().item()))
        self.assertFalse(bool(env.hurdle_knocked.any().item()))
        self.assertFalse(bool(env.hurdle_bypassed.any().item()))
        self.assertFalse(bool(env.hurdle_failed.any().item()))
        self.assertFalse(bool(env.hurdle_cleared.any().item()))
        self.assertFalse(bool(env.hurdle_jump_flight_achieved.any().item()))
        self.assertFalse(bool(env.hurdle_jump_cleared.any().item()))
        self.assertFalse(bool(env.hurdle_takeoff_rewarded.any().item()))
        self.assertFalse(bool(env.hurdle_flight_rewarded.any().item()))
        self.assertEqual(int(env.hurdle_relax_steps.sum().item()), 0)
        self.assertEqual(int(env.all_feet_airborne_steps.sum().item()), 0)

    def test_9_calf_fallback_rotated_foot_offset(self) -> None:
        """When using *_calf fallback, local [0, 0, -0.213] offset is rotated by calf quaternion."""
        env = _build_hurdle_test_env()
        # Simulate calf link at z=0.233 with identity quat -> foot at z=0.020 (grounded <= 0.035)
        env.foot_uses_offset = [True] * 4
        env.foot_local_offset_tensor = torch.tensor([[0.0, 0.0, -0.213]] * 4, dtype=torch.float32)
        for i in range(4):
            env.robot.foot_links[i].pos[0] = torch.tensor([4.0, 0.0, 0.233], dtype=torch.float32)
            env.robot.foot_links[i].quat[0] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        feet_upright = env._read_foot_positions()
        self.assertAlmostEqual(feet_upright[0, 0, 2].item(), 0.020, places=4)

        # Rotate calf +90 deg around +Y: local (0, 0, -0.213) -> world (-0.213, 0, 0)
        s = math.sqrt(0.5)
        env.robot.foot_links[0].quat[0] = torch.tensor([s, 0.0, s, 0.0], dtype=torch.float32)
        feet_pitched = env._read_foot_positions()
        self.assertAlmostEqual(feet_pitched[0, 0, 0].item(), 4.0 - 0.213, places=4)
        self.assertAlmostEqual(feet_pitched[0, 0, 2].item(), 0.233, places=4)

    def test_10_hurdle_knockdown_terminates_immediately(self) -> None:
        """Knocking down a hurdle terminates the episode immediately with dones=True and time_outs=0."""
        env = _build_hurdle_test_env()
        # Tip hurdle forward (displacement > 0.18m)
        env.track.hurdle_entities[0].pos[0, 0] = 5.30
        _, _, dones, extras = env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_knocked[0, 0].item()))
        self.assertTrue(bool(env.hurdle_failed[0, 0].item()))
        self.assertTrue(bool(env.hurdle_fail_term_buf[0].item()))
        self.assertTrue(bool(dones[0].item()))
        self.assertEqual(extras["time_outs"][0].item(), 0.0)

    def test_11_invalid_finish_terminates_immediately(self) -> None:
        """Reaching finish line with uncleared hurdle triggers invalid_finish termination and penalty."""
        env = _build_hurdle_test_env(hurdle_positions=[11.8])
        # Jump directly past finish line (x=12.1) without clearing hurdle at x=11.8 (within 0.8m so not missed_crossing)
        env.robot.pos[0] = torch.tensor([12.1, 0.0, 0.35])
        _set_feet(env, [(11.7, 0.12, 0.02), (11.7, -0.12, 0.02), (11.6, 0.12, 0.02), (11.6, -0.12, 0.02)])
        _, rew, dones, extras = env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.invalid_finish_buf[0].item()))
        self.assertFalse(bool(env.finished_buf[0].item()))
        self.assertTrue(bool(dones[0].item()))
        self.assertEqual(extras["time_outs"][0].item(), 0.0)
        self.assertLess(rew[0].item(), -4.0)

    def test_12_foot_radius_clearance_check(self) -> None:
        """Foot-bottom height (cross_z - foot_radius) governs strict clearance >= 0.015m."""
        env = _build_hurdle_test_env(hurdle_height_m=0.05)
        # Position feet right before hurdle at z=0.080 (front) and z=0.095 (hind)
        env.robot.pos[0] = torch.tensor([4.95, 0.0, 0.35])
        _set_feet(env, [(4.95, 0.12, 0.080), (4.95, -0.12, 0.080), (4.95, 0.12, 0.095), (4.95, -0.12, 0.095)])
        env.step(torch.zeros((1, 12)))

        # Cross hurdle horizontally:
        # Front center z=0.080 -> bottom=0.058 -> clearance=0.008 < 0.015 (NOT passed)
        # Hind  center z=0.095 -> bottom=0.073 -> clearance=0.023 >= 0.015 (PASSED)
        env.robot.pos[0] = torch.tensor([5.05, 0.0, 0.35])
        _set_feet(env, [(5.05, 0.12, 0.080), (5.05, -0.12, 0.080), (5.05, 0.12, 0.095), (5.05, -0.12, 0.095)])
        env.step(torch.zeros((1, 12)))
        self.assertEqual(env.hurdle_foot_passed[0, 0].tolist(), [False, False, True, True])

    def test_13_continuous_clearance_and_approach_rewards(self) -> None:
        """Near-miss crossing earns sigmoid foot_clearance quality, and foot_approach stays capped <= +1.0."""
        env = _build_hurdle_test_env(hurdle_height_m=0.05)
        # Approach window: feet at x=4.92 (d=0.08m before x=5.0), lifted to z=0.12
        env.robot.pos[0] = torch.tensor([4.80, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.92, 0.12, 0.12), (4.92, -0.12, 0.12), (4.85, 0.12, 0.12), (4.85, -0.12, 0.12)])
        total_approach_rew = 0.0
        for _ in range(40):
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, env.reward_weights)
            total_approach_rew += terms["foot_approach"].item()
        self.assertGreater(total_approach_rew, 0.5)
        self.assertLessEqual(total_approach_rew, env.foot_approach_cap + 1e-4)

        # Lower feet to z=0.080 just before bar, then cross at z=0.080 (bottom=0.058 -> clearance=0.008 < 0.015)
        _set_feet(env, [(4.95, 0.12, 0.080), (4.95, -0.12, 0.080), (4.95, 0.12, 0.080), (4.95, -0.12, 0.080)])
        env.step(torch.zeros((1, 12)))
        _set_feet(env, [(5.05, 0.12, 0.080), (5.05, -0.12, 0.080), (5.05, 0.12, 0.080), (5.05, -0.12, 0.080)])
        env.step(torch.zeros((1, 12)))
        _, terms = compute_rewards(env, env.reward_weights)
        self.assertGreater(terms["foot_clearance"].item(), 0.0)
        self.assertFalse(bool(env.hurdle_foot_passed[0, 0].any().item()))

    def test_14_contact_and_knockdown_penalty_floor_cap(self) -> None:
        """Contact (-5.0) followed by knockdown (-8.0) on same hurdle is capped at -8.0 total."""
        env = _build_hurdle_test_env()
        # Step 1: light contact (disp = 0.05m > 0.03m, < 0.18m)
        env.track.hurdle_entities[0].pos[0, 0] = 5.05
        env.step(torch.zeros((1, 12)))
        _, terms1 = compute_rewards(env, env.reward_weights)
        pen1 = terms1["hurdle_contact"].item() + terms1["hurdle_knockdown"].item()
        self.assertAlmostEqual(pen1, -5.0, places=4)

        # Step 2: full knockdown (disp = 0.30m > 0.18m) -> incremental penalty only -3.0 (total -8.0)
        env.track.hurdle_entities[0].pos[0, 0] = 5.30
        env.step(torch.zeros((1, 12)))
        _, terms2 = compute_rewards(env, env.reward_weights)
        pen2 = terms2["hurdle_contact"].item() + terms2["hurdle_knockdown"].item()
        self.assertAlmostEqual(pen2, -3.0, places=4)
        self.assertAlmostEqual(pen1 + pen2, -8.0, places=4)

    def test_15_stall_termination_after_grace_period(self) -> None:
        """Standstill robot is protected during 1.0s grace period, then terminated by stall with penalty."""
        env = _build_hurdle_test_env()
        env.robot.pos[0] = torch.tensor([0.0, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([0.0, 0.0, 0.0])
        env.pos_x_history[:] = 0.0
        _set_feet(env, [(0.15, 0.12, 0.02), (0.15, -0.12, 0.02), (-0.15, 0.12, 0.02), (-0.15, -0.12, 0.02)])

        # Steps 1..99: still before grace(50) + window(50) = 100 steps -> not stalled
        for _ in range(99):
            _, _, dones, _ = env.step(torch.zeros((1, 12)))
            self.assertFalse(bool(env.stalled_buf[0].item()))
            self.assertFalse(bool(dones[0].item()))

        # Step 100: progress over 1.0s is 0.0 < 0.15m -> stall termination
        _, rew, dones, extras = env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.stalled_buf[0].item()))
        self.assertTrue(bool(dones[0].item()))
        self.assertEqual(extras["time_outs"][0].item(), 0.0)
        self.assertLess(rew[0].item(), -2.5)

    def test_16_per_env_hurdle_jitter_zero_false_contact(self) -> None:
        """Per-env hurdle X randomization causes zero false contact/knockdown right after reset."""
        torch.manual_seed(0)
        env = _build_hurdle_test_env(num_envs=32, hurdle_positions=[5.0])
        env.set_hurdle_x_jitter(0.50)
        env.reset()

        # Hurdle X positions should vary across envs while some remain at nominal 5.0m
        hx = env.hurdle_initial_x[:, 0]
        self.assertGreater(float((hx.max() - hx.min()).item()), 0.20)
        self.assertTrue(bool((hx == 5.0).any().item()))

        # Step once at initial pose -> zero contact/knockdown despite non-nominal hurdle positions
        env.step(torch.zeros((32, 12)))
        self.assertEqual(int(env.hurdle_contacted.sum().item()), 0)
        self.assertEqual(int(env.hurdle_knocked.sum().item()), 0)

    def test_17_contact_step_preserves_partial_clearance_reward_without_success(self) -> None:
        """When contact and another foot crossing happen on the same step, foot_clearance reward is kept while success stays False."""
        env = _build_hurdle_test_env(hurdle_height_m=0.05)
        # Position feet right before hurdle at x=4.95
        env.robot.pos[0] = torch.tensor([4.95, 0.0, 0.35])
        _set_feet(env, [(4.95, 0.12, 0.12), (4.95, -0.12, 0.12), (4.95, 0.12, 0.02), (4.95, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))

        # Same step: front feet cross cleanly at z=0.12 while hurdle is contacted (disp=0.06m)
        env.robot.pos[0] = torch.tensor([5.05, 0.0, 0.35])
        _set_feet(env, [(5.08, 0.12, 0.12), (5.08, -0.12, 0.12), (4.98, 0.12, 0.02), (4.98, -0.12, 0.02)])
        env.track.hurdle_entities[0].pos[0, 0] = 5.06
        env.step(torch.zeros((1, 12)))
        _, terms = compute_rewards(env, env.reward_weights)

        self.assertTrue(bool(env.hurdle_contacted[0, 0].item()))
        self.assertTrue(bool(env.hurdle_failed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))
        self.assertGreater(terms["foot_clearance"].item(), 0.0)

    def test_18_obs_53_to_68_checkpoint_transfer_equivalence(self) -> None:
        """Zero-padded 53->68 Actor transfer produces identical output (<1e-5 diff) and 68-dim env obs works."""
        torch.manual_seed(7)

        class _ActorWrap(nn.Module):
            def __init__(self, in_dim: int) -> None:
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(in_dim, 64), nn.ELU(), nn.Linear(64, 12))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.actor(x)

        actor_53 = _ActorWrap(53)
        actor_68 = _ActorWrap(68)

        adapted_sd, expanded_keys = expand_state_dict_obs_dim(actor_53.state_dict(), actor_68.state_dict())
        actor_68.load_state_dict(adapted_sd, strict=True)
        self.assertEqual(len(expanded_keys), 1)

        obs_53 = torch.randn(16, 53)
        extra_15 = torch.randn(16, 15) * 5.0
        obs_68 = torch.cat([obs_53, extra_15], dim=-1)

        with torch.no_grad():
            diff = torch.max(torch.abs(actor_68(obs_68) - actor_53(obs_53))).item()
        self.assertLess(diff, 1e-5)

        # Verify 68-dim env outputs 68 dims and zeroes hurdle-dependent dims when no active hurdle
        env68 = _build_hurdle_test_env(num_envs=2, hurdle_positions=[], num_obs=68)
        obs, _ = env68.reset()
        self.assertEqual(obs.shape, (2, 68))
        # Indices: 53 (near_dx), 56..59 (foot_rel_dx), 60..63 (foot_clear_margin) must be 0.0
        self.assertEqual(float(obs[:, 53].abs().max().item()), 0.0)
        self.assertEqual(float(obs[:, 56:64].abs().max().item()), 0.0)

    def test_19_separate_gait_cycle_takeoff_and_flight_not_coupled(self) -> None:
        """Takeoff followed by touchdown / >0.20s delay expires cycle so a later flight is NOT coupled."""
        env = _build_hurdle_test_env()
        # Step 1: valid takeoff at x=4.30 (0.70m before hurdle)
        env.robot.pos[0] = torch.tensor([4.30, 0.0, 0.38])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.50])
        _set_feet(env, [(4.45, 0.12, 0.02), (4.45, -0.12, 0.02), (4.15, 0.12, 0.08), (4.15, -0.12, 0.08)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_takeoff_active[0, 0].item()))

        # Step 2: feet touch down before achieving full-airborne flight -> cycle expires
        env.robot.pos[0] = torch.tensor([4.45, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.60, 0.12, 0.02), (4.60, -0.12, 0.02), (4.30, 0.12, 0.02), (4.30, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_takeoff_active[0, 0].item()))

        # Later unrelated airborne steps near hurdle (without a fresh takeoff) must NOT count as jump flight
        for x in (4.70, 4.80, 4.90, 5.00):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.42])
            env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
            _set_feet(env, [(x + 0.05, 0.12, 0.12), (x + 0.05, -0.12, 0.12), (x - 0.05, 0.12, 0.12), (x - 0.05, -0.12, 0.12)])
            env.step(torch.zeros((1, 12)))

        self.assertFalse(bool(env.hurdle_jump_flight_achieved[0, 0].item()))
        self.assertFalse(bool(env.hurdle_jump_cleared[0, 0].item()))

    def test_20_foot_worst_margin_once_and_monotonic(self) -> None:
        """foot_worst_margin fires strictly once on geom_pass_now and drops when the lowest foot is lower."""
        # Case A: 3 feet high (z=0.14), 1 lowest foot barely clearing (z=0.105 -> bottom=0.083 -> margin=0.018 >= 0.015)
        env_low = _build_hurdle_test_env(hurdle_height_m=0.065)
        env_low.robot.pos[0] = torch.tensor([4.95, 0.0, 0.35])
        _set_feet(env_low, [(4.95, 0.12, 0.14), (4.95, -0.12, 0.14), (4.95, 0.12, 0.14), (4.95, -0.12, 0.105)])
        env_low.step(torch.zeros((1, 12)))

        # Cross only 3 feet first -> geom_pass_now is False -> foot_worst_margin MUST remain 0.0
        env_low.robot.pos[0] = torch.tensor([5.02, 0.0, 0.35])
        _set_feet(env_low, [(5.08, 0.12, 0.14), (5.08, -0.12, 0.14), (5.08, 0.12, 0.14), (4.98, -0.12, 0.105)])
        env_low.step(torch.zeros((1, 12)))
        _, terms_3 = compute_rewards(env_low, env_low.reward_weights)
        self.assertEqual(terms_3["foot_worst_margin"].item(), 0.0)

        # Cross 4th (lowest) foot past x=5.05 -> geom_pass_now is True -> fires once
        env_low.robot.pos[0] = torch.tensor([5.10, 0.0, 0.35])
        _set_feet(env_low, [(5.12, 0.12, 0.14), (5.12, -0.12, 0.14), (5.12, 0.12, 0.14), (5.08, -0.12, 0.105)])
        env_low.step(torch.zeros((1, 12)))
        _, terms_low = compute_rewards(env_low, env_low.reward_weights)
        rew_low = terms_low["foot_worst_margin"].item()
        self.assertTrue(bool(env_low.hurdle_geometric_pass[0, 0].item()))
        self.assertGreater(rew_low, 0.0)

        # Next step -> must NOT fire a second time
        env_low.robot.pos[0] = torch.tensor([5.15, 0.0, 0.35])
        env_low.step(torch.zeros((1, 12)))
        _, terms_repeat = compute_rewards(env_low, env_low.reward_weights)
        self.assertEqual(terms_repeat["foot_worst_margin"].item(), 0.0)

        # Case B: all 4 feet high (z=0.14 -> bottom=0.118 -> margin=0.053 over 0.065m bar) -> strictly higher reward
        env_high = _build_hurdle_test_env(hurdle_height_m=0.065)
        env_high.robot.pos[0] = torch.tensor([4.95, 0.0, 0.35])
        _set_feet(env_high, [(4.95, 0.12, 0.14), (4.95, -0.12, 0.14), (4.95, 0.12, 0.14), (4.95, -0.12, 0.14)])
        env_high.step(torch.zeros((1, 12)))
        env_high.robot.pos[0] = torch.tensor([5.10, 0.0, 0.35])
        _set_feet(env_high, [(5.08, 0.12, 0.14), (5.08, -0.12, 0.14), (5.08, 0.12, 0.14), (5.08, -0.12, 0.14)])
        env_high.step(torch.zeros((1, 12)))
        _, terms_high = compute_rewards(env_high, env_high.reward_weights)
        rew_high = terms_high["foot_worst_margin"].item()
        self.assertGreater(rew_high, rew_low * 2.0)

        # Verify reset clears worst_margin state
        env_high.reset_idx(torch.tensor([0], dtype=torch.long))
        self.assertFalse(bool(env_high.hurdle_worst_margin_rewarded.any().item()))
        self.assertEqual(float(env_high.hurdle_foot_cross_clearance[0, 0, 0].item()), -1.0)

    def test_21_foot_worst_margin_blocked_on_contact(self) -> None:
        """On a contact step, foot_clearance still fires via shaping_active, while foot_worst_margin stays 0.0."""
        env = _build_hurdle_test_env(hurdle_height_m=0.065)
        env.robot.pos[0] = torch.tensor([4.95, 0.0, 0.35])
        _set_feet(env, [(4.95, 0.12, 0.14), (4.95, -0.12, 0.14), (4.95, 0.12, 0.14), (4.95, -0.12, 0.14)])
        env.step(torch.zeros((1, 12)))

        # All 4 feet cross past 5.05m while hurdle is contacted (disp=0.06m)
        env.robot.pos[0] = torch.tensor([5.10, 0.0, 0.35])
        _set_feet(env, [(5.08, 0.12, 0.14), (5.08, -0.12, 0.14), (5.08, 0.12, 0.14), (5.08, -0.12, 0.14)])
        env.track.hurdle_entities[0].pos[0, 0] = 5.06
        env.step(torch.zeros((1, 12)))
        _, terms = compute_rewards(env, env.reward_weights)

        self.assertTrue(bool(env.hurdle_contacted[0, 0].item()))
        self.assertGreater(terms["foot_clearance"].item(), 0.0)
        self.assertEqual(terms["foot_worst_margin"].item(), 0.0)

    def test_22_diagnostic_presented_x_only_changes_obs_cols(self) -> None:
        """diagnostic_presented_x alters ONLY obs cols 50, 53, 56..59 without touching physical hurdle state."""
        env = _build_hurdle_test_env(num_envs=2, hurdle_positions=[4.90], hurdle_height_m=0.08, num_obs=68)
        env.robot.pos[:] = torch.tensor([4.40, 0.05, 0.35])
        env.base_pos[:] = env.robot.pos.clone()
        env.foot_pos[:, :, 0] = torch.tensor([[4.55, 4.55, 4.25, 4.25], [4.55, 4.55, 4.25, 4.25]])
        env._compute_observations()
        obs_baseline = env.obs_buf.clone()

        env.diagnostic_presented_x = torch.tensor([5.10, 5.10], dtype=torch.float32)
        env._compute_observations()
        obs_overridden = env.obs_buf.clone()

        # Physical hurdle position & hurdle_initial_x remain unchanged at 4.90m
        self.assertAlmostEqual(float(env.hurdle_initial_x[0, 0].item()), 4.90, places=5)
        self.assertAlmostEqual(float(env.track.hurdle_entities[0].get_pos()[0, 0].item()), 4.90, places=5)

        diff = torch.abs(obs_overridden - obs_baseline)
        changed_cols = {50, 53, 56, 57, 58, 59}
        for col in range(68):
            col_max = float(diff[:, col].max().item())
            if col in changed_cols:
                self.assertGreater(col_max, 0.01, f"Expected obs col {col} to change under diagnostic_presented_x")
            else:
                self.assertEqual(col_max, 0.0, f"Obs col {col} must NOT change under diagnostic_presented_x")

    def test_23_sample_hurdle_positions_mixture_and_validation(self) -> None:
        """sample_hurdle_positions respects mixture proportions in [4.70, 5.30] and rejects prob sum != 1.0."""
        torch.manual_seed(49)
        env = _build_hurdle_test_env(num_envs=1, hurdle_positions=[5.0])
        env.use_position_mixture = True
        env.position_sampling_cfg = {
            "uniform_probability": 0.60,
            "nominal_probability": 0.20,
            "uniform_range_m": [4.70, 5.30],
            "nominal_x_m": 5.00,
            "weak_bands": [
                {"name": "A", "probability": 0.10, "x_min_m": 4.80, "x_max_m": 4.92},
                {"name": "B", "probability": 0.10, "x_min_m": 5.24, "x_max_m": 5.30},
            ],
        }

        samples = env.sample_hurdle_positions(n_reset=20000, hx_nom=5.0)
        self.assertGreaterEqual(float(samples.min().item()), 4.70 - 1e-6)
        self.assertLessEqual(float(samples.max().item()), 5.30 + 1e-6)

        # Exact nominal 5.00m fraction ~ 0.20
        nom_frac = float((samples == 5.00).float().mean().item())
        self.assertAlmostEqual(nom_frac, 0.20, delta=0.02)

        # Band A [4.80, 4.92]: 0.10 + 0.60 * (0.12 / 0.60) = 0.22
        band_a_frac = float(((samples >= 4.80) & (samples <= 4.92)).float().mean().item())
        self.assertAlmostEqual(band_a_frac, 0.22, delta=0.02)

        # Band B [5.24, 5.30]: 0.10 + 0.60 * (0.06 / 0.60) = 0.16
        band_b_frac = float(((samples >= 5.24) & (samples <= 5.30)).float().mean().item())
        self.assertAlmostEqual(band_b_frac, 0.16, delta=0.02)

        # Invalid probability sum != 1.0 must raise ValueError
        env.position_sampling_cfg["uniform_probability"] = 0.50
        with self.assertRaises(ValueError):
            env.sample_hurdle_positions(n_reset=100, hx_nom=5.0)

    def test_24_obs_78_phase_features_and_68_to_78_transfer(self) -> None:
        """78-dim obs has valid ranges, diagnostic_presented_x alignment on col 68, and exact 68->78 transfer."""
        env = _build_hurdle_test_env(num_envs=2, hurdle_positions=[4.90], hurdle_height_m=0.08, num_obs=78)
        env.robot.pos[:] = torch.tensor([4.40, 0.05, 0.35])
        env.robot.vel[:] = torch.tensor([1.40, 0.0, 0.10])
        for i, fx in enumerate((4.55, 4.55, 4.25, 4.25)):
            env.robot.foot_links[i].pos[:] = torch.tensor([fx, 0.12 if i % 2 == 0 else -0.12, 0.02])

        # Step 1: grounded -> positive signed_foot_state_age
        obs1, _, _, _ = env.step(torch.zeros((2, 12)))
        self.assertEqual(obs1.shape, (2, 78))
        self.assertGreaterEqual(float(obs1[:, 68].min().item()), -0.30)
        self.assertLessEqual(float(obs1[:, 68].max().item()), 1.00)
        self.assertGreaterEqual(float(obs1[:, 69].min().item()), 0.0)
        self.assertLessEqual(float(obs1[:, 69].max().item()), 1.0)
        self.assertGreater(float(obs1[0, 70].item()), 0.0)  # grounded age > 0

        # Step 2: hind feet lift off -> hind_liftoff_age resets to 0.0, foot_vz > 0
        env.robot.foot_links[2].pos[:, 2] = 0.08
        env.robot.foot_links[3].pos[:, 2] = 0.08
        obs2, _, _, _ = env.step(torch.zeros((2, 12)))
        self.assertAlmostEqual(float(obs2[0, 69].item()), 0.0, places=5)
        self.assertGreater(float(obs2[0, 76].item()), 0.0)  # RL foot_vz > 0
        self.assertGreater(float(obs2[0, 77].item()), 0.0)  # RR foot_vz > 0

        # Step 3: hind feet remain airborne -> hind_liftoff_age advances by dt/0.50, signed age negative
        obs3, _, _, _ = env.step(torch.zeros((2, 12)))
        self.assertAlmostEqual(float(obs3[0, 69].item()), 0.02 / 0.50, places=5)
        self.assertLess(float(obs3[0, 72].item()), 0.0)  # RL airborne age < 0

        # Verify diagnostic_presented_x updates col 68 (time_to_hurdle) + cols 50, 53, 56..59 ONLY
        obs_base = obs3.clone()
        env.diagnostic_presented_x = torch.tensor([5.10, 5.10], dtype=torch.float32)
        env._compute_observations()
        diff = torch.abs(env.obs_buf - obs_base)
        changed_cols = {50, 53, 56, 57, 58, 59, 68}
        for col in range(78):
            col_max = float(diff[:, col].max().item())
            if col in changed_cols:
                self.assertGreater(col_max, 0.01, f"Expected obs col {col} to change under diagnostic_presented_x")
            else:
                self.assertEqual(col_max, 0.0, f"Obs col {col} must NOT change under diagnostic_presented_x")

        # Verify 68 -> 78 zero-padded Actor transfer preserves exact output (< 1e-5 diff)
        torch.manual_seed(50)

        class _ActorWrap78(nn.Module):
            def __init__(self, in_dim: int) -> None:
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(in_dim, 64), nn.ELU(), nn.Linear(64, 12))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.actor(x)

        actor_68 = _ActorWrap78(68)
        actor_78 = _ActorWrap78(78)
        adapted_sd, expanded_keys = expand_state_dict_obs_dim(actor_68.state_dict(), actor_78.state_dict())
        actor_78.load_state_dict(adapted_sd, strict=True)
        self.assertEqual(len(expanded_keys), 1)

        x68 = torch.randn(16, 68)
        x78 = torch.cat([x68, torch.randn(16, 10) * 5.0], dim=-1)
        with torch.no_grad():
            max_diff = torch.max(torch.abs(actor_78(x78) - actor_68(x68))).item()
        self.assertLess(max_diff, 1e-5)

    def test_25_premature_jump_preserves_legacy_but_blocks_physical_until_real_cross(self) -> None:
        """Landing before bar preserves legacy jump flags (+3.0 protected) while physical tracker stays False and resets for a real jump."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        # Step 1: takeoff at x=4.40 (0.60m before bar)
        env.robot.pos[0] = torch.tensor([4.40, 0.0, 0.38])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.50])
        _set_feet(env, [(4.55, 0.12, 0.08), (4.55, -0.12, 0.08), (4.25, 0.12, 0.08), (4.25, -0.12, 0.08)])
        env.step(torch.zeros((1, 12)))
        self.assertEqual(env.newly_takeoff[0].item(), 1.0)

        # Steps 2..3: airborne for 3 steps STILL BEFORE bar (x=4.55, 4.65)
        for x in (4.55, 4.65):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.42])
            _set_feet(env, [(x + 0.05, 0.12, 0.14), (x + 0.05, -0.12, 0.14), (x - 0.05, 0.12, 0.14), (x - 0.05, -0.12, 0.14)])
            env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_jump_flight_achieved[0, 0].item()))

        # Step 4: land BEFORE bar (x=4.75 < 5.0)
        env.robot.pos[0] = torch.tensor([4.75, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.85, 0.12, 0.02), (4.85, -0.12, 0.02), (4.65, 0.12, 0.02), (4.65, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        # Legacy flags preserved (+3.0 protected)
        self.assertTrue(bool(env.hurdle_jump_flight_achieved[0, 0].item()))
        self.assertTrue(bool(env.hurdle_jump_landed[0, 0].item()))
        # Independent physical tracker stays False and resets its cycle buffers cleanly
        self.assertFalse(bool(env.hurdle_physical_jump_landed[0, 0].item()))
        self.assertFalse(bool(env.phys_cycle_active[0, 0].item()))
        self.assertEqual(int(env.phys_cycle_steps[0, 0].item()), 0)

        # Steps 5..8: a fresh real jump over the bar (even with legacy takeoff_rewarded already True) succeeds in physical tracker!
        for x in (4.85, 4.95, 5.10):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.44])
            _set_feet(env, [(x + 0.08, 0.12, 0.16), (x + 0.08, -0.12, 0.16), (x - 0.08, 0.12, 0.16), (x - 0.08, -0.12, 0.16)])
            env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.phys_cycle_crossed[0, 0].item()))
        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.35])
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_physical_jump_landed[0, 0].item()))

    def test_26_airborne_bar_crossing_and_clean_landing_fires_unscaled_event_reward(self) -> None:
        """Crossing bar plane while fully airborne and landing cleanly fires airborne_bar_landing once with full weight 0.25."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        # Step 1: takeoff at x=4.65
        env.robot.pos[0] = torch.tensor([4.65, 0.0, 0.38])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.50])
        _set_feet(env, [(4.75, 0.12, 0.14), (4.75, -0.12, 0.14), (4.55, 0.12, 0.14), (4.55, -0.12, 0.14)])
        env.step(torch.zeros((1, 12)))

        # Step 2: airborne approaching bar (x=4.85)
        env.robot.pos[0] = torch.tensor([4.85, 0.0, 0.44])
        _set_feet(env, [(4.95, 0.12, 0.16), (4.95, -0.12, 0.16), (4.75, 0.12, 0.16), (4.75, -0.12, 0.16)])
        env.step(torch.zeros((1, 12)))

        # Step 3: cross bar plane (4.85 -> 5.05) while ALL 4 feet airborne on prev & curr step (3rd airborne step)
        env.robot.pos[0] = torch.tensor([5.05, 0.0, 0.44])
        _set_feet(env, [(5.15, 0.12, 0.16), (5.15, -0.12, 0.16), (4.95, 0.12, 0.16), (4.95, -0.12, 0.16)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_cycle_airborne_crossed[0, 0].item()))
        self.assertTrue(bool(env.hurdle_jump_flight_achieved[0, 0].item()))
        self.assertEqual(env.newly_airborne_bar_landing[0].item(), 0.0)  # not landed yet

        # Step 4: clean touchdown after bar -> fires airborne_bar_landing == 1.0 with full weight 0.25 (not * dt)
        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        _, terms = compute_rewards(env, env.reward_weights)
        self.assertTrue(bool(env.hurdle_strict_jump_landed[0, 0].item()))
        self.assertEqual(env.newly_airborne_bar_landing[0].item(), 1.0)
        self.assertAlmostEqual(terms["airborne_bar_landing"].item(), 0.25, places=6)

        # Step 5: must NOT fire a second time
        env.robot.pos[0] = torch.tensor([5.40, 0.0, 0.35])
        env.step(torch.zeros((1, 12)))
        _, terms_next = compute_rewards(env, env.reward_weights)
        self.assertEqual(terms_next["airborne_bar_landing"].item(), 0.0)

    def test_27_grounded_bar_crossing_does_not_fire_airborne_bar_landing(self) -> None:
        """Crossing the bar plane while a foot is on the ground must NOT fire airborne_bar_landing."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        # Step 1: takeoff at x=4.65
        env.robot.pos[0] = torch.tensor([4.65, 0.0, 0.38])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.50])
        _set_feet(env, [(4.75, 0.12, 0.14), (4.75, -0.12, 0.14), (4.55, 0.12, 0.14), (4.55, -0.12, 0.14)])
        env.step(torch.zeros((1, 12)))

        # Step 2..3: airborne for 3 steps before bar (x=4.80, 4.92)
        for x in (4.80, 4.92):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.42])
            _set_feet(env, [(x + 0.05, 0.12, 0.16), (x + 0.05, -0.12, 0.16), (x - 0.05, 0.12, 0.16), (x - 0.05, -0.12, 0.16)])
            env.step(torch.zeros((1, 12)))

        # Step 4: touch ground ON the bar-crossing step (4.92 -> 5.05) -> grounded crossing, must NOT fire
        env.robot.pos[0] = torch.tensor([5.05, 0.0, 0.35])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(5.15, 0.12, 0.02), (5.15, -0.12, 0.02), (4.95, 0.12, 0.16), (4.95, -0.12, 0.16)])
        env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_cycle_airborne_crossed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_strict_jump_landed[0, 0].item()))
        self.assertEqual(env.newly_airborne_bar_landing[0].item(), 0.0)

    def test_28_verified_airborne_clearance_fires_once_unscaled_on_final_clean(self) -> None:
        """verified_airborne_clearance fires once (full weight 0.25, no dt scaling) ONLY when clean clearance finalizes after physical airborne bar crossing."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        # Pure airborne flight over bar (3 airborne steps, no reliance on takeoff_active)
        for x in (4.75, 4.92, 5.15):
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.44])
            env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
            _set_feet(env, [(x + 0.08, 0.12, 0.17), (x + 0.08, -0.12, 0.17), (x - 0.08, 0.12, 0.17), (x - 0.08, -0.12, 0.17)])
            env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.phys_cycle_crossed[0, 0].item()))
        self.assertEqual(env.newly_verified_airborne_clearance[0].item(), 0.0)

        # Touchdown after bar -> hurdle_physical_jump_landed becomes True, but verified_airborne_clearance waits for 15-step clean confirmation
        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.35])
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_physical_jump_landed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))
        self.assertEqual(env.newly_verified_airborne_clearance[0].item(), 0.0)

        # Complete remaining 13 stable steps (1st was x=5.15, 2nd was x=5.25 -> step 15 finalizes clean clearance!)
        fired_total = 0.0
        for _ in range(14):
            env.robot.pos[0, 0] += 0.03
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, env.reward_weights)
            fired_total += terms["verified_airborne_clearance"].item()

        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))
        self.assertTrue(bool(env.hurdle_verified_rewarded[0, 0].item()))
        self.assertAlmostEqual(fired_total, 0.25, places=6)

        # Verify reset clears independent physical tracker state
        env.reset_idx(torch.tensor([0], dtype=torch.long))
        self.assertFalse(bool(env.hurdle_physical_jump_landed.any().item()))
        self.assertFalse(bool(env.hurdle_verified_rewarded.any().item()))
        self.assertFalse(bool(env.phys_cycle_active.any().item()))

    def test_29_multi_hurdle_position_mixture_raises_value_error(self) -> None:
        """num_hurdles > 1 with use_position_mixture=True must raise ValueError to protect multi-hurdle layout."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10)
        env.use_position_mixture = True
        env.position_sampling_cfg = {
            "uniform_probability": 0.16,
            "nominal_probability": 0.20,
            "uniform_range_m": [4.70, 5.30],
            "nominal_x_m": 5.00,
            "weak_bands": [{"name": "narrow_core", "probability": 0.64, "x_min_m": 4.85, "x_max_m": 5.15}],
        }
        with self.assertRaisesRegex(ValueError, "Absolute-position mixture is single-hurdle only."):
            env.reset_idx(torch.tensor([0], dtype=torch.long))

    def test_30_hurdle_target_switch_geometric_pass_multi_and_single(self) -> None:
        """geometric_pass switches obs from H1->H2 immediately while preserving delayed contact, last hurdle, and single-hurdle."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10)
        env.hurdle_target_switch = "geometric_pass"

        # Before H1 geometric pass -> target is H1 (5.0)
        has_act, target_hx = env._get_active_hurdle_targets()
        self.assertTrue(bool(has_act[0].item()))
        self.assertAlmostEqual(float(target_hx[0].item()), 5.0, places=5)

        # Simulate H1 geometric pass (still unconfirmed for 0.30s) -> obs switches immediately to H2 (8.5)
        env.hurdle_geometric_pass[0, 0] = True
        has_act, target_hx = env._get_active_hurdle_targets()
        self.assertTrue(bool(has_act[0].item()))
        self.assertAlmostEqual(float(target_hx[0].item()), 8.5, places=5)
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

        # Delayed contact on H1 still fails H1 even though obs already switched to H2
        env.track.hurdle_entities[0].pos[0, 0] = 5.10  # > 0.03m disp -> contact
        env.robot.pos[0] = torch.tensor([5.30, 0.0, 0.35])
        _set_feet(env, [(5.40, 0.12, 0.02), (5.40, -0.12, 0.02), (5.20, 0.12, 0.02), (5.20, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env.hurdle_failed[0, 0].item()))
        self.assertFalse(bool(env.hurdle_cleared[0, 0].item()))

        # Last hurdle (H3) must stay observed even after geometric_pass until clean confirmation
        env2 = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10)
        env2.hurdle_target_switch = "geometric_pass"
        env2.hurdle_cleared[0, 0] = True
        env2.hurdle_cleared[0, 1] = True
        env2.hurdle_geometric_pass[0, 2] = True
        has_act, target_hx = env2._get_active_hurdle_targets()
        self.assertTrue(bool(has_act[0].item()))
        self.assertAlmostEqual(float(target_hx[0].item()), 12.0, places=5)

        # Single-hurdle must remain unchanged under geometric_pass
        env_single = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        env_single.hurdle_target_switch = "geometric_pass"
        env_single.hurdle_geometric_pass[0, 0] = True
        has_act, target_hx = env_single._get_active_hurdle_targets()
        self.assertTrue(bool(has_act[0].item()))
        self.assertAlmostEqual(float(target_hx[0].item()), 5.0, places=5)

    def test_31_spacing_sampling_distribution_and_guards(self) -> None:
        """spacing_sampling generates independent d12/d23 within bounds, syncs entities, and enforces safety guards."""
        torch.manual_seed(1234)
        env = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10)
        env.use_spacing_sampling = True
        env.spacing_sampling_cfg = {
            "enabled": True,
            "fixed_layout_probability": 0.30,
            "first_hurdle_x_m": 5.00,
            "nominal_spacing_m": 3.50,
            "d12_jitter_m": 0.05,
            "d23_jitter_m": 0.05,
            "minimum_spacing_m": 3.30,
        }
        pts = env.sample_multi3_positions(2000)
        self.assertEqual(tuple(pts.shape), (2000, 3))
        self.assertTrue(torch.allclose(pts[:, 0], torch.full((2000,), 5.0)))
        d12 = pts[:, 1] - pts[:, 0]
        d23 = pts[:, 2] - pts[:, 1]
        self.assertGreaterEqual(float(d12.min().item()), 3.4499)
        self.assertLessEqual(float(d12.max().item()), 3.5501)
        self.assertGreaterEqual(float(d23.min().item()), 3.4499)
        self.assertLessEqual(float(d23.max().item()), 3.5501)
        fixed_frac = float(((d12 == 3.5) & (d23 == 3.5)).float().mean().item())
        self.assertGreater(fixed_frac, 0.25)
        self.assertLess(fixed_frac, 0.35)

        # reset_idx syncs physical hurdle entity X with hurdle_initial_x
        env.reset_idx(torch.tensor([0], dtype=torch.long))
        for h_idx in range(3):
            self.assertAlmostEqual(
                float(env.hurdle_initial_x[0, h_idx].item()),
                float(env.track.hurdle_entities[h_idx].pos[0, 0].item()),
                places=5,
            )

        # Guard 1: cannot combine with use_position_mixture
        env.use_position_mixture = True
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            env.sample_multi3_positions(1)

        # Guard 2: requires num_hurdles == 3
        env_single = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        env_single.use_spacing_sampling = True
        with self.assertRaisesRegex(ValueError, "num_hurdles == 3"):
            env_single.reset_idx(torch.tensor([0], dtype=torch.long))

    def test_32_p20_03_cross_support_diagnostic_buffers(self) -> None:
        """P20-03 diagnostic records first torso bar-plane crossing min foot z & support flag, and clears on reset."""
        # Case 1: grounded foot during torso crossing -> cross_support=True
        env_sup = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        env_sup.robot.pos[0] = torch.tensor([4.90, 0.0, 0.36])
        env_sup.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env_sup, [(4.98, 0.12, 0.16), (4.98, -0.12, 0.16), (4.82, 0.12, 0.02), (4.82, -0.12, 0.16)])
        env_sup.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env_sup.hurdle_cross_recorded[0, 0].item()))

        env_sup.robot.pos[0] = torch.tensor([5.10, 0.0, 0.36])
        _set_feet(env_sup, [(5.18, 0.12, 0.16), (5.18, -0.12, 0.16), (5.02, 0.12, 0.02), (5.02, -0.12, 0.16)])
        env_sup.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env_sup.hurdle_cross_recorded[0, 0].item()))
        self.assertAlmostEqual(float(env_sup.hurdle_cross_min_z[0, 0].item()), 0.02, places=4)
        self.assertTrue(bool(env_sup.hurdle_cross_support[0, 0].item()))

        env_sup.reset_idx(torch.tensor([0], dtype=torch.long))
        self.assertFalse(bool(env_sup.hurdle_cross_recorded[0, 0].item()))
        self.assertTrue(math.isnan(float(env_sup.hurdle_cross_min_z[0, 0].item())))
        self.assertFalse(bool(env_sup.hurdle_cross_support[0, 0].item()))

        # Case 2: all 4 feet airborne during torso crossing -> cross_support=False
        env_air = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
        env_air.robot.pos[0] = torch.tensor([4.90, 0.0, 0.44])
        env_air.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env_air, [(4.98, 0.12, 0.18), (4.98, -0.12, 0.18), (4.82, 0.12, 0.18), (4.82, -0.12, 0.18)])
        env_air.step(torch.zeros((1, 12)))

        env_air.robot.pos[0] = torch.tensor([5.10, 0.0, 0.44])
        _set_feet(env_air, [(5.18, 0.12, 0.18), (5.18, -0.12, 0.18), (5.02, 0.12, 0.18), (5.02, -0.12, 0.18)])
        env_air.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env_air.hurdle_cross_recorded[0, 0].item()))
        self.assertAlmostEqual(float(env_air.hurdle_cross_min_z[0, 0].item()), 0.18, places=4)
        self.assertFalse(bool(env_air.hurdle_cross_support[0, 0].item()))

    def test_33_safe_airborne_quality_nan_monotonic_unscaled_and_invariance(self) -> None:
        """safe_airborne_quality is NaN-safe, monotonic in min_z/margin, 0 on contact/bypass, once/hurdle, unscaled by dt, and preserves Verified."""
        self.assertIn("safe_airborne_quality", EVENT_REWARD_NAMES)

        def _finalize_with_state(cross_rec: bool, cross_min_z: float, foot_margin: float, contacted: bool = False, bypassed: bool = False):
            env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10)
            env.hurdle_geometric_pass[0, 0] = True
            env.hurdle_post_pass_stable_steps[0, 0] = env.post_pass_stable_steps_req - 1
            env.hurdle_cross_recorded[0, 0] = cross_rec
            env.hurdle_cross_min_z[0, 0] = cross_min_z
            env.hurdle_foot_cross_clearance[0, 0, :] = foot_margin
            env.hurdle_contacted[0, 0] = contacted
            env.hurdle_bypassed[0, 0] = bypassed
            env.base_pos[0, 0] = 5.35
            env.foot_pos[0, :, 0] = 5.35
            env.robot.pos[0] = torch.tensor([5.40, 0.0, 0.35])
            env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
            _set_feet(env, [(5.50, 0.12, 0.02), (5.50, -0.12, 0.02), (5.30, 0.12, 0.02), (5.30, -0.12, 0.02)])
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, {"safe_airborne_quality": 1.0})
            val1 = float(terms["safe_airborne_quality"][0].item())
            ver_flag = bool(env.hurdle_verified_rewarded[0, 0].item())
            # Step again: must NOT fire a second time
            env.robot.pos[0, 0] += 0.03
            env.step(torch.zeros((1, 12)))
            _, terms2 = compute_rewards(env, {"safe_airborne_quality": 1.0})
            val2 = float(terms2["safe_airborne_quality"][0].item())
            return val1, val2, ver_flag

        # 1. NaN resistance (unrecorded / NaN min_z -> strictly 0.0, finite)
        v_nan, _, ver_nan = _finalize_with_state(False, float("nan"), 0.04)
        self.assertEqual(v_nan, 0.0)
        self.assertFalse(ver_nan)

        # 2. Monotonicity in min_z and foot_margin + once-per-hurdle + unscaled by dt
        v_low_z, v_second, ver_low = _finalize_with_state(True, 0.020, 0.030)
        v_high_z, _, _ = _finalize_with_state(True, 0.055, 0.030)
        v_high_m, _, _ = _finalize_with_state(True, 0.055, 0.060)
        self.assertGreater(v_high_z, v_low_z)
        self.assertGreater(v_high_m, v_high_z)
        self.assertGreater(v_high_m, 0.8)  # unscaled by dt (dt=0.02 would shrink to ~0.018)
        self.assertEqual(v_second, 0.0)
        self.assertFalse(ver_low)  # Verified remains False (untouched by safe_airborne_quality)

        # 3. Zero on contact or bypass
        v_cnt, _, _ = _finalize_with_state(True, 0.060, 0.050, contacted=True)
        v_byp, _, _ = _finalize_with_state(True, 0.060, 0.050, bypassed=True)
        self.assertEqual(v_cnt, 0.0)
        self.assertEqual(v_byp, 0.0)

    def test_34_physical_prefill_frozen_weights_state_preserved_and_stats_cleared(self) -> None:
        """run_physical_prefill freezes actor weights, disperses env states without post-reset, and clears stats."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10, num_envs=8, num_obs=78)
        env.auto_reset = True

        # Make mock step advance robot.pos[:, 0] by +0.03m per step so prefill disperses x across envs
        orig_step = env.step

        def _advancing_step(actions):
            env.robot.pos[:, 0] += 0.03
            return orig_step(actions)

        env.step = _advancing_step  # type: ignore[method-assign]

        actor = nn.Linear(78, 12)
        before_w = actor.weight.detach().clone()

        class _MockAlg:
            def __init__(self, mod):
                self.actor_critic = mod

        class _MockRunner:
            def __init__(self, mod):
                self.alg = _MockAlg(mod)

            def get_inference_policy(self, device="cpu"):
                return lambda obs: self.alg.actor_critic(obs)

        runner = _MockRunner(actor)
        env.completed_ep_rewards.append(12.3)
        env.iter_clean_counts[0] = 5

        stats = run_physical_prefill(
            env=env,
            runner=runner,
            prefill_cfg={"enabled": True, "steps": 64, "reset_seed": 22051, "deterministic_policy": True},
            device="cpu",
            output_dir=None,
        )
        # Actor weights strictly unchanged
        self.assertTrue(torch.equal(before_w, actor.weight.detach()))
        # Rolling stats & event counters cleared
        self.assertEqual(len(env.completed_ep_rewards), 0)
        self.assertEqual(int(env.iter_clean_counts.sum().item()), 0)
        # Physical states preserved (NOT all reset to start_x) and dispersed
        self.assertGreater(stats["base_x_std"], 0.05)
        self.assertGreater(stats["episode_length_mean"], 1.0)

    def test_35_a5c_a5q_yaml_exact_diff_and_orientation_flat(self) -> None:
        """A5-C and A5-Q preserve orientation_flat=-1.0 and differ ONLY in stage & safe_airborne_quality."""
        import copy
        import yaml

        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7a3c_control_0100.yaml"), encoding="utf-8") as f:
            base = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7a5c_prefill_control_0100.yaml"), encoding="utf-8") as f:
            a5c = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7a5q_safe_airborne_0100.yaml"), encoding="utf-8") as f:
            a5q = yaml.safe_load(f)

        self.assertEqual(a5c["reward_weights"]["orientation_flat"], -1.0)
        self.assertEqual(a5q["reward_weights"]["orientation_flat"], -1.0)
        self.assertEqual(a5c["reward_weights"]["jump_clearance_bonus"], 3.0)
        self.assertEqual(a5c["reward_weights"]["verified_airborne_clearance"], 0.25)

        exp_c = copy.deepcopy(base)
        exp_c["stage"] = "stage2c_v7a5c_prefill_control_0100"
        exp_c["train"]["physical_prefill"] = {
            "enabled": True,
            "steps": 512,
            "reset_seed": 22051,
            "deterministic_policy": True,
        }
        exp_c["reward_weights"]["safe_airborne_quality"] = 0.0
        self.assertEqual(exp_c, a5c)

        exp_q = copy.deepcopy(a5c)
        exp_q["stage"] = "stage2c_v7a5q_safe_airborne_0100"
        exp_q["reward_weights"]["safe_airborne_quality"] = 1.0
        self.assertEqual(exp_q, a5q)

    def test_36_obs_84_shape_existing_78_invariance_and_new6_bounds(self) -> None:
        """84-dim obs preserves 0..77 identically, computes spacing/landing/airborne bounds without NaNs."""
        env78 = _build_hurdle_test_env(hurdle_positions=[5.0, 8.55, 12.05], hurdle_height_m=0.10, num_obs=78)
        env84 = _build_hurdle_test_env(hurdle_positions=[5.0, 8.55, 12.05], hurdle_height_m=0.10, num_obs=84)
        env78._compute_observations()
        env84._compute_observations()
        self.assertEqual(tuple(env84.obs_buf.shape), (1, 84))
        self.assertTrue(torch.allclose(env78.obs_buf, env84.obs_buf[:, :78], atol=1e-6))
        self.assertTrue(torch.isfinite(env84.obs_buf).all())

        # Target is H1 (5.0), next is H2 (8.55) -> spacing_norm = (3.55 - 3.50) / 0.10 = 0.5, next_valid = 1.0
        self.assertAlmostEqual(float(env84.obs_buf[0, 78].item()), 0.5, places=4)
        self.assertAlmostEqual(float(env84.obs_buf[0, 79].item()), 1.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 80].item()), 0.0, places=5)  # landing invalid
        self.assertAlmostEqual(float(env84.obs_buf[0, 81].item()), 0.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 82].item()), 0.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 83].item()), 0.0, places=5)

        # Last hurdle (H3) has no next hurdle + active landing history + clipped airborne duration
        env84.hurdle_cleared[0, 0] = True
        env84.hurdle_cleared[0, 1] = True
        env84.prev_landing_valid[0] = True
        env84.prev_landing_hurdle_id[0] = 1
        env84.prev_landing_offset[0] = 0.30
        env84.time_since_prev_landing[0] = 1.25
        env84.current_airborne_duration[0] = 0.90  # exceeds 0.45 -> clips to 1.0
        env84._compute_observations()
        self.assertAlmostEqual(float(env84.obs_buf[0, 78].item()), 0.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 79].item()), 0.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 80].item()), 0.5, places=4)
        self.assertAlmostEqual(float(env84.obs_buf[0, 81].item()), 0.5, places=4)
        self.assertAlmostEqual(float(env84.obs_buf[0, 82].item()), 1.0, places=5)
        self.assertAlmostEqual(float(env84.obs_buf[0, 83].item()), 1.0, places=5)

    def test_37_obs_78_to_84_transfer_equivalence_and_reset_optimizer(self) -> None:
        """78->84 zero-padded transfer preserves actor/critic outputs (<=1e-6) and clears Adam optimizer state."""
        import tempfile

        class _ToyAC(nn.Module):
            def __init__(self, obs_dim: int):
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, 12))
                self.critic = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, 1))
                self.std = nn.Parameter(torch.full((12,), 0.35))

            def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
                return self.actor(obs)

            def evaluate(self, obs: torch.Tensor) -> torch.Tensor:
                return self.critic(obs)

        class _ToyAlg:
            def __init__(self, ac: nn.Module):
                self.actor_critic = ac
                self.optimizer = torch.optim.Adam(ac.parameters(), lr=1e-4)

        class _ToyRunner:
            def __init__(self, ac: nn.Module):
                self.alg = _ToyAlg(ac)
                self.current_learning_iteration = 0

            def load(self, path: str) -> None:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                self.alg.actor_critic.load_state_dict(ckpt["model_state_dict"])
                self.alg.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                self.current_learning_iteration = int(ckpt["iter"])

        torch.manual_seed(23084)
        ac78 = _ToyAC(78)
        opt78 = torch.optim.Adam(ac78.parameters(), lr=1e-4)
        # Populate Adam state
        loss = ac78.act_inference(torch.randn(4, 78)).sum() + ac78.evaluate(torch.randn(4, 78)).sum()
        loss.backward()
        opt78.step()
        self.assertGreater(len(opt78.state), 0)

        with tempfile.TemporaryDirectory(prefix="test_78_84_", ignore_cleanup_errors=True) as tmp:
            ckpt_path = os.path.join(tmp, "model_3361.pt")
            torch.save(
                {"model_state_dict": ac78.state_dict(), "optimizer_state_dict": opt78.state_dict(), "iter": 3361},
                ckpt_path,
            )

            # 1. Same-dim 78->78 with reset_optimizer=True clears Adam state
            r78 = _ToyRunner(_ToyAC(78))
            expanded78, _ = load_checkpoint_with_obs_expansion(r78, ckpt_path, device="cpu", reset_optimizer=True)
            self.assertFalse(expanded78)
            self.assertEqual(len(r78.alg.optimizer.state), 0)

            # 2. Expanded 78->84 verifies <=1e-6 actor/critic equivalence and 0 optimizer state
            r84 = _ToyRunner(_ToyAC(84))
            expanded84, report = load_checkpoint_with_obs_expansion(
                r84, ckpt_path, device="cpu", reset_optimizer=True, output_dir=tmp
            )
            self.assertTrue(expanded84)
            assert report is not None
            self.assertTrue(report["actor_equivalent_1e_6"])
            self.assertTrue(report["critic_equivalent_1e_6"])
            self.assertEqual(report["optimizer_state_count"], 0)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "v7b_transfer_equivalence.json")))

    def test_38_prefill_partial_episode_excluded_from_stats(self) -> None:
        """Episodes spanning prefill boundary are excluded from completed_ep_* stats, while subsequent full episodes are recorded."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10, num_obs=84)
        env.auto_reset = True
        env.clear_episode_stats()
        self.assertTrue(bool(env.prefill_partial_episode[0].item()))

        # Trigger immediate fall on partial prefill episode -> excluded from stats, flag cleared
        env.robot.pos[0] = torch.tensor([4.0, 0.0, 0.05])
        env.step(torch.zeros((1, 12)))
        self.assertEqual(len(env.completed_ep_rewards), 0)
        self.assertFalse(bool(env.prefill_partial_episode[0].item()))

        # Trigger fall on next (full) episode -> recorded in stats
        env.robot.pos[0] = torch.tensor([4.0, 0.0, 0.05])
        env.step(torch.zeros((1, 12)))
        self.assertEqual(len(env.completed_ep_rewards), 1)

    def test_39_v7b0_v7b1_yaml_exact_diff(self) -> None:
        """V7-B0 and V7-B1 preserve all A5-C reward weights and differ ONLY in stage & observations.num_obs."""
        import copy
        import yaml

        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7a5c_prefill_control_0100.yaml"), encoding="utf-8") as f:
            a5c = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7b0_phase78_control_0100.yaml"), encoding="utf-8") as f:
            b0 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7b1_phase84_0100.yaml"), encoding="utf-8") as f:
            b1 = yaml.safe_load(f)

        self.assertEqual(b0["reward_weights"], a5c["reward_weights"])
        self.assertEqual(b1["reward_weights"], a5c["reward_weights"])
        self.assertEqual(b0["train"]["reset_optimizer_state"], True)
        self.assertEqual(b1["train"]["reset_optimizer_state"], True)
        self.assertEqual(b0["ppo"]["learning_rate"], 3.0e-6)
        self.assertEqual(b0["ppo"]["desired_kl"], 0.005)

        exp_b1 = copy.deepcopy(b0)
        exp_b1["stage"] = "stage2c_v7b1_phase84_0100"
        exp_b1["observations"]["num_obs"] = 84
        self.assertEqual(exp_b1, b1)

    def test_40_rescale_policy_std_preserves_ratios_clamps_and_actor_mean(self) -> None:
        """rescale_policy_std scales to target_mean=0.25, preserves ratios, clamps [0.10, 0.45], leaves actor mean unchanged."""
        from scripts.train import rescale_policy_std

        torch.manual_seed(2401)

        class _ToyPolicyStd(nn.Module):
            def __init__(self, init_std: torch.Tensor) -> None:
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(78, 32), nn.ELU(), nn.Linear(32, 12))
                self.std = nn.Parameter(init_std.clone())

            def act_inference(self, x: torch.Tensor) -> torch.Tensor:
                return self.actor(x)

        class _ToyPolicyLogStd(nn.Module):
            def __init__(self, init_std: torch.Tensor) -> None:
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(78, 32), nn.ELU(), nn.Linear(32, 12))
                self.log_std = nn.Parameter(torch.log(init_std.clone()))

        # Case 1: Normal joint ratios -> exact mean 0.25, ratios preserved, actor mean unchanged
        base_std = torch.tensor([0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.35, 0.37, 0.39, 0.41])
        pol = _ToyPolicyStd(base_std)
        obs = torch.randn(16, 78)
        with torch.no_grad():
            mean_before = pol.act_inference(obs).clone()

        rep = rescale_policy_std(pol, target_mean=0.25, min_std=0.10, max_std=0.45, preserve_joint_ratios=True, freeze=False)
        with torch.no_grad():
            mean_after = pol.act_inference(obs).clone()

        self.assertAlmostEqual(float(pol.std.mean().item()), 0.25, places=5)
        self.assertAlmostEqual(rep["mean_after"], 0.25, places=5)
        # Check joint ratio preservation
        ratios_before = base_std / base_std[0]
        ratios_after = pol.std.detach() / pol.std.detach()[0]
        self.assertLess(float(torch.max(torch.abs(ratios_before - ratios_after)).item()), 1e-5)
        # Actor deterministic output must be bit-identical
        self.assertEqual(float(torch.max(torch.abs(mean_before - mean_after)).item()), 0.0)
        self.assertTrue(pol.std.requires_grad)

        # Case 2: Extreme ratios trigger [0.10, 0.45] clamp and log_std + freeze=True
        ext_std = torch.tensor([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20])
        pol_log = _ToyPolicyLogStd(ext_std)
        rep_log = rescale_policy_std(pol_log, target_mean=0.25, min_std=0.10, max_std=0.45, preserve_joint_ratios=True, freeze=True)
        actual_log_std = torch.exp(pol_log.log_std.detach())
        self.assertGreaterEqual(float(actual_log_std.min().item()), 0.10 - 1e-6)
        self.assertLessEqual(float(actual_log_std.max().item()), 0.45 + 1e-6)
        self.assertFalse(pol_log.log_std.requires_grad)
        self.assertEqual(rep_log["param_name"], "log_std")

    def test_41_obs_84_landing_history_state_machine(self) -> None:
        """84-dim landing history ignores flat-ground hops, updates ONLY after airborne hurdle cross, never flips at x=6.75m, and resets per-env."""
        env = _build_hurdle_test_env(
            num_envs=2,
            hurdle_positions=[5.0, 8.5, 12.0],
            hurdle_height_m=0.10,
            num_obs=84,
        )
        env.hurdle_target_switch = "geometric_pass"
        env.auto_reset = False

        def _set_both_feet(coords):
            for f_idx, xyz in enumerate(coords):
                env.foot_links[f_idx].pos[:] = torch.tensor(xyz, dtype=torch.float32)

        # T01: Flat-ground hop BEFORE H1 (x=2.0 -> 2.4) must NOT set prev_landing_valid
        env.robot.pos[:, 0] = 2.0
        _set_both_feet([(2.1, 0.12, 0.02), (2.1, -0.12, 0.02), (1.9, 0.12, 0.02), (1.9, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        for x in (2.1, 2.2, 2.3):
            env.robot.pos[:, 0] = x
            _set_both_feet([(x + 0.1, 0.12, 0.14), (x + 0.1, -0.12, 0.14), (x - 0.1, 0.12, 0.14), (x - 0.1, -0.12, 0.14)])
            env.step(torch.zeros((2, 12)))
        # Land on flat ground
        env.robot.pos[:, 0] = 2.4
        _set_both_feet([(2.5, 0.12, 0.02), (2.5, -0.12, 0.02), (2.3, 0.12, 0.02), (2.3, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        self.assertFalse(bool(env.prev_landing_valid.any().item()))
        self.assertEqual(int(env.prev_landing_hurdle_id[0].item()), -1)

        # T02: Airborne crossing of H1 (x=5.0) and landing at x=5.30 -> updates prev_landing_hurdle_id=0, offset=+0.30
        env.robot.pos[:, 0] = 4.70
        _set_both_feet([(4.80, 0.12, 0.02), (4.80, -0.12, 0.02), (4.60, 0.12, 0.02), (4.60, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        for x in (4.85, 5.10, 5.20):
            env.robot.pos[:, 0] = x
            _set_both_feet([(x + 0.10, 0.12, 0.18), (x + 0.10, -0.12, 0.18), (x - 0.05, 0.12, 0.18), (x - 0.05, -0.12, 0.18)])
            env.step(torch.zeros((2, 12)))
        # Land at x=5.30 (offset = +0.30m from H1=5.0)
        env.robot.pos[:, 0] = 5.30
        _set_both_feet([(5.40, 0.12, 0.02), (5.40, -0.12, 0.02), (5.20, 0.12, 0.02), (5.20, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        self.assertTrue(bool(env.prev_landing_valid.all().item()))
        self.assertEqual(int(env.prev_landing_hurdle_id[0].item()), 0)
        self.assertAlmostEqual(float(env.prev_landing_offset[0].item()), 0.30, places=4)
        # Since H1 passed geometrically, target_idx switched to 1 (H2), so valid_history is True and obs[80] == 0.30/0.60 == 0.5
        self.assertAlmostEqual(float(env.obs_buf[0, 80].item()), 0.50, places=3)
        self.assertEqual(float(env.obs_buf[0, 82].item()), 1.0)

        # T03: Flat-ground hop AFTER x=6.75m midpoint (x=6.9 -> 7.3) must NOT overwrite H1 landing offset or flip to H2
        env.robot.pos[:, 0] = 6.90
        _set_both_feet([(7.0, 0.12, 0.02), (7.0, -0.12, 0.02), (6.8, 0.12, 0.02), (6.8, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        for x in (7.0, 7.1, 7.2):
            env.robot.pos[:, 0] = x
            _set_both_feet([(x + 0.1, 0.12, 0.14), (x + 0.1, -0.12, 0.14), (x - 0.1, 0.12, 0.14), (x - 0.1, -0.12, 0.14)])
            env.step(torch.zeros((2, 12)))
        env.robot.pos[:, 0] = 7.30
        _set_both_feet([(7.4, 0.12, 0.02), (7.4, -0.12, 0.02), (7.2, 0.12, 0.02), (7.2, -0.12, 0.02)])
        env.step(torch.zeros((2, 12)))
        self.assertEqual(int(env.prev_landing_hurdle_id[0].item()), 0)
        self.assertAlmostEqual(float(env.prev_landing_offset[0].item()), 0.30, places=4)
        self.assertAlmostEqual(float(env.obs_buf[0, 80].item()), 0.50, places=3)

        # T04: Partial reset of env 0 clears ONLY env 0 history while keeping env 1 intact
        env.reset_idx(torch.tensor([0], dtype=torch.long))
        self.assertFalse(bool(env.prev_landing_valid[0].item()))
        self.assertEqual(int(env.prev_landing_hurdle_id[0].item()), -1)
        self.assertEqual(int(env.flight_crossed_hurdle_id[0].item()), -1)
        self.assertTrue(bool(env.prev_landing_valid[1].item()))
        self.assertEqual(int(env.prev_landing_hurdle_id[1].item()), 0)
        self.assertAlmostEqual(float(env.prev_landing_offset[1].item()), 0.30, places=4)

    def test_42_v7c0_v7c1_yaml_exact_diff(self) -> None:
        """V7-C0 and V7-C1 preserve all V7-B0 settings/rewards and differ ONLY in stage & train.resume_action_std."""
        import copy
        import yaml

        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7b0_phase78_control_0100.yaml"), encoding="utf-8") as f:
            b0 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7c0_high_verified_control_0100.yaml"), encoding="utf-8") as f:
            c0 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7c1_high_verified_std025_0100.yaml"), encoding="utf-8") as f:
            c1 = yaml.safe_load(f)

        self.assertEqual(c0["observations"]["num_obs"], 78)
        self.assertEqual(c1["observations"]["num_obs"], 78)
        self.assertEqual(c0["reward_weights"], b0["reward_weights"])
        self.assertEqual(c1["reward_weights"], b0["reward_weights"])
        self.assertEqual(c0["train"]["resume_action_std"], {"enabled": False})
        self.assertEqual(
            c1["train"]["resume_action_std"],
            {
                "enabled": True,
                "mode": "scale_to_target_mean",
                "target_mean": 0.25,
                "preserve_joint_ratios": True,
                "freeze": False,
            },
        )

        exp_c1 = copy.deepcopy(c0)
        exp_c1["stage"] = "stage2c_v7c1_high_verified_std025_0100"
        exp_c1["train"]["resume_action_std"] = c1["train"]["resume_action_std"]
        self.assertEqual(exp_c1, c1)

    def test_43_expected_parent_sha256_verification(self) -> None:
        """verify_expected_parent_sha256 passes on exact match and raises RuntimeError on mismatch or missing file."""
        import hashlib
        import tempfile
        from scripts.train import verify_expected_parent_sha256

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            p = os.path.join(tmp, "dummy_parent.pt")
            payload = b"robo_olympics_p1_checkpoint_payload"
            with open(p, "wb") as f:
                f.write(payload)
            expected = hashlib.sha256(payload).hexdigest()

            # Exact match passes (case-insensitive)
            self.assertEqual(verify_expected_parent_sha256(p, expected), expected)
            self.assertEqual(verify_expected_parent_sha256(p, expected.upper()), expected)
            # No expected hash skips guard
            self.assertEqual(verify_expected_parent_sha256(p, None), expected)

            # Mismatch raises RuntimeError
            with self.assertRaises(RuntimeError):
                verify_expected_parent_sha256(p, "0" * 64)

            # Missing file when expected hash is set raises RuntimeError
            with self.assertRaises(RuntimeError):
                verify_expected_parent_sha256(os.path.join(tmp, "missing.pt"), expected)

    def test_44_chain_retention_metrics_and_zero_denominator(self) -> None:
        """compute_chain_retention_metrics computes exact chain rates/retentions and returns None on zero denominators."""
        from scripts.diagnose_v7_d_suite import compute_chain_retention_metrics

        # 5 trials:
        # 0: 111 & finished
        # 1: 111 & NOT finished
        # 2: 110 & NOT finished
        # 3: 100 & NOT finished
        # 4: 011 & finished (H1 not verified -> excluded from chain12/chain123)
        ver = torch.tensor(
            [
                [True, True, True],
                [True, True, True],
                [True, True, False],
                [True, False, False],
                [False, True, True],
            ],
            dtype=torch.bool,
        )
        fin = torch.tensor([True, False, False, False, True], dtype=torch.bool)
        m = compute_chain_retention_metrics(ver, fin)
        self.assertEqual(m["h1_verified_count"], 4)
        self.assertEqual(m["chain12_verified_count"], 3)
        self.assertEqual(m["chain123_verified_count"], 2)
        self.assertEqual(m["chain123_finished_count"], 1)
        self.assertAlmostEqual(m["chain12_verified_rate"], 0.6, places=4)
        self.assertAlmostEqual(m["chain123_verified_rate"], 0.4, places=4)
        self.assertAlmostEqual(m["verified_chain_retention_12"], 0.75, places=4)
        self.assertAlmostEqual(m["verified_chain_retention_23"], 0.6667, places=4)
        self.assertAlmostEqual(m["verified_chain_finish_retention"], 0.5, places=4)

        # Zero denominator case (no H1 verified) -> retention fields are None
        ver_zero = torch.zeros((4, 3), dtype=torch.bool)
        fin_zero = torch.zeros((4,), dtype=torch.bool)
        m0 = compute_chain_retention_metrics(ver_zero, fin_zero)
        self.assertEqual(m0["chain12_verified_rate"], 0.0)
        self.assertEqual(m0["chain123_verified_rate"], 0.0)
        self.assertIsNone(m0["verified_chain_retention_12"])
        self.assertIsNone(m0["verified_chain_retention_23"])
        self.assertIsNone(m0["verified_chain_finish_retention"])

    def test_45_v7d0_v7d1_yaml_exact_diff(self) -> None:
        """V7-D0 and V7-D1 pin P1 SHA-256, preserve std=0.25/78-dim, and differ ONLY in stage & verified_airborne_clearance."""
        import copy
        import yaml

        p1_sha = "5f50a554593675a6a5825470f1811d96a23aa6a09ec4568bf29b0ba60221a2ec"
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7d0_explicit_p1_control_0100.yaml"), encoding="utf-8") as f:
            d0 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7d1_explicit_p1_protect_0100.yaml"), encoding="utf-8") as f:
            d1 = yaml.safe_load(f)

        self.assertEqual(d0["observations"]["num_obs"], 78)
        self.assertEqual(d0["observations"]["hurdle_target_switch"], "geometric_pass")
        self.assertEqual(d0["train"]["expected_parent_sha256"], p1_sha)
        self.assertEqual(d1["train"]["expected_parent_sha256"], p1_sha)
        self.assertEqual(d0["train"]["resume_action_std"]["target_mean"], 0.25)
        self.assertEqual(d0["reward_weights"]["jump_clearance_bonus"], 3.0)
        self.assertEqual(d0["reward_weights"]["verified_airborne_clearance"], 0.25)
        self.assertEqual(d0["reward_weights"]["safe_airborne_quality"], 0.0)
        self.assertEqual(d1["reward_weights"]["verified_airborne_clearance"], 1.50)

        exp_d1 = copy.deepcopy(d0)
        exp_d1["stage"] = "stage2c_v7d1_explicit_p1_protect_0100"
        exp_d1["reward_weights"]["verified_airborne_clearance"] = 1.50
        self.assertEqual(exp_d1, d1)

    def test_46_v7e0_v7e1_yaml_exact_diff(self) -> None:
        """V7-E0 and V7-E1 pin D1_3385 SHA-256, preserve all D1 rewards/std=0.25, and differ ONLY in stage & num_obs."""
        import copy
        import yaml

        d1_3385_sha = "3f3493e60821c8be7ae231f6447f204048415a43e44d6b61fdbf42aa7386d9a4"
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7d1_explicit_p1_protect_0100.yaml"), encoding="utf-8") as f:
            d1 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7e0_d1_3385_phase78_0100.yaml"), encoding="utf-8") as f:
            e0 = yaml.safe_load(f)
        with open(os.path.join(REPO_ROOT, "configs/stage2c_v7e1_d1_3385_phase84_0100.yaml"), encoding="utf-8") as f:
            e1 = yaml.safe_load(f)

        self.assertEqual(e0["observations"]["num_obs"], 78)
        self.assertEqual(e1["observations"]["num_obs"], 84)
        self.assertEqual(e0["train"]["expected_parent_sha256"], d1_3385_sha)
        self.assertEqual(e1["train"]["expected_parent_sha256"], d1_3385_sha)
        self.assertEqual(e0["reward_weights"], d1["reward_weights"])
        self.assertEqual(e1["reward_weights"], d1["reward_weights"])
        self.assertEqual(e0["train"]["physical_prefill"]["reset_seed"], 25051)

        exp_e1 = copy.deepcopy(e0)
        exp_e1["stage"] = "stage2c_v7e1_d1_3385_phase84_0100"
        exp_e1["observations"]["num_obs"] = 84
        self.assertEqual(exp_e1, e1)

    def test_47_v7e_obs_ablation_transforms(self) -> None:
        """O0/O1/O6/O7 observation ablation transforms mutate ONLY the intended columns without touching input."""
        from scripts.diagnose_v7_e_suite import apply_obs_ablation_transform

        torch.manual_seed(2601)
        x = torch.randn((8, 84), dtype=torch.float32)
        x[:, 78] = 0.75  # non-zero spacing_norm
        x_orig = x.clone()

        o0 = apply_obs_ablation_transform(x, "O0_full84")
        self.assertEqual(float(torch.max(torch.abs(o0 - x_orig)).item()), 0.0)

        o1 = apply_obs_ablation_transform(x, "O1_mask_new6")
        self.assertEqual(float(torch.max(torch.abs(o1[:, :78] - x_orig[:, :78])).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(o1[:, 78:84])).item()), 0.0)

        o6 = apply_obs_ablation_transform(x, "O6_mask_spacing")
        self.assertEqual(float(torch.max(torch.abs(o6[:, :78] - x_orig[:, :78])).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(o6[:, 78])).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(o6[:, 79:84] - x_orig[:, 79:84])).item()), 0.0)

        o7 = apply_obs_ablation_transform(x, "O7_flip_spacing")
        self.assertEqual(float(torch.max(torch.abs(o7[:, :78] - x_orig[:, :78])).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(o7[:, 78] + x_orig[:, 78])).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(o7[:, 79:84] - x_orig[:, 79:84])).item()), 0.0)

        # Input tensor must remain untouched
        self.assertEqual(float(torch.max(torch.abs(x - x_orig)).item()), 0.0)

    def test_48_adaptive_height_disabled_preserves_stage2c_behavior(self) -> None:
        """When adaptive_height_enabled=False, 84-dim obs and over-bar Stage 2C behavior remain unchanged."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10, num_obs=84)
        self.assertFalse(env.adaptive_height_enabled)
        env._compute_observations()
        self.assertEqual(env.obs_buf.shape, (1, 84))
        self.assertTrue(bool(torch.isfinite(env.obs_buf).all().item()))
        # Under-bar pass must NOT clear when adaptive_height is disabled
        env.robot.pos[0] = torch.tensor([4.90, 0.0, 0.14])
        _set_feet(env, [(4.95, 0.12, 0.02), (4.95, -0.12, 0.02), (4.85, 0.12, 0.02), (4.85, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.14])
        _set_feet(env, [(5.30, 0.12, 0.02), (5.30, -0.12, 0.02), (5.20, 0.12, 0.02), (5.20, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_geometric_pass[0, 0].item()))

    def test_49_obs_88_shape_84_invariance_and_bar_band_encoding(self) -> None:
        """88-dim obs matches 0..83 identically and encodes Red(-1), Yellow(0), Blue(+1) bar heights cleanly."""
        env84 = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10, num_obs=84)
        env88 = _build_hurdle_test_env(hurdle_positions=[5.0, 8.5, 12.0], hurdle_height_m=0.10, num_obs=88)
        env88.adaptive_height_enabled = True
        env88.hurdle_bar_top_z[0] = torch.tensor([0.10, 0.20, 0.32])
        env88.hurdle_bar_bottom_z[0] = torch.clamp(env88.hurdle_bar_top_z[0] - 0.03, min=0.0)

        env84._compute_observations()
        env88._compute_observations()
        self.assertEqual(env88.obs_buf.shape, (1, 88))
        self.assertLess(float(torch.max(torch.abs(env88.obs_buf[:, :84] - env84.obs_buf)).item()), 1e-6)

        # Target H1 (0.10m -> Red=-1.0), Next H2 (0.20m -> norm=0.0)
        self.assertAlmostEqual(float(env88.obs_buf[0, 84].item()), (0.10 - 0.20) / 0.15, places=4)
        self.assertAlmostEqual(float(env88.obs_buf[0, 85].item()), (0.07 - 0.17) / 0.15, places=4)
        self.assertAlmostEqual(float(env88.obs_buf[0, 86].item()), 0.0, places=4)
        self.assertEqual(float(env88.obs_buf[0, 87].item()), -1.0)

        # Advance to H2 (0.20m -> Yellow=0.0), Next H3 (0.32m -> norm=0.8)
        env88.hurdle_cleared[0, 0] = True
        env88._compute_observations()
        self.assertEqual(float(env88.obs_buf[0, 87].item()), 0.0)
        self.assertAlmostEqual(float(env88.obs_buf[0, 86].item()), (0.32 - 0.20) / 0.15, places=4)

        # Advance to H3 (0.32m -> Blue=+1.0), No next hurdle -> col 86 == 0.0
        env88.hurdle_cleared[0, 1] = True
        env88._compute_observations()
        self.assertEqual(float(env88.obs_buf[0, 87].item()), 1.0)
        self.assertEqual(float(env88.obs_buf[0, 86].item()), 0.0)

    def test_50_stage3a_over_under_clear_and_limbo_speed_bonus(self) -> None:
        """Under-bar limbo clears cleanly with unscaled limbo_speed_bonus (0 on contact), and high bar suppresses jump shaping."""
        from envs.reward_functions import EVENT_REWARD_NAMES

        self.assertIn("limbo_speed_bonus", EVENT_REWARD_NAMES)
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.32, num_obs=88)
        env.adaptive_height_enabled = True
        env.term_base_height = 0.11
        env.landing_min_height_m = 0.13
        env.reward_weights["limbo_speed_bonus"] = 3.0
        env.hurdle_bar_top_z[0, 0] = 0.32
        env.hurdle_bar_bottom_z[0, 0] = 0.29

        # Crouch under high bar (base_z=0.18 < bar_bottom=0.29) at vx=1.4 m/s -> no contact, under_clear!
        env.robot.pos[0] = torch.tensor([4.70, 0.0, 0.18])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.80, 0.12, 0.02), (4.80, -0.12, 0.02), (4.60, 0.12, 0.02), (4.60, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))

        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.18])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_contacted[0, 0].item()))
        self.assertTrue(bool(env.hurdle_geometric_pass[0, 0].item()))

        # Hold stable for 15 steps -> under_cleared=True and limbo_speed_bonus == 3.0 * (1.4 / 1.4) = 3.0 (unscaled by dt!)
        limbo_rew_total = 0.0
        for step_i in range(15):
            env.robot.pos[0] = torch.tensor([5.30 + 0.02 * step_i, 0.0, 0.18])
            env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, env.reward_weights)
            limbo_rew_total += float(terms["limbo_speed_bonus"].item())

        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))
        self.assertTrue(bool(env.hurdle_under_cleared[0, 0].item()))
        self.assertFalse(bool(env.hurdle_over_cleared[0, 0].item()))
        self.assertAlmostEqual(limbo_rew_total, 3.0, places=4)

        # Contact case: robot hits bar at z=0.30 -> contacted=True, limbo_speed_bonus=0.0
        env2 = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.32, num_obs=88)
        env2.adaptive_height_enabled = True
        env2.reward_weights["limbo_speed_bonus"] = 3.0
        env2.hurdle_bar_top_z[0, 0] = 0.32
        env2.hurdle_bar_bottom_z[0, 0] = 0.29
        env2.robot.pos[0] = torch.tensor([5.00, 0.0, 0.30])
        env2.step(torch.zeros((1, 12)))
        self.assertTrue(bool(env2.hurdle_contacted[0, 0].item()))
        self.assertEqual(float(env2.newly_limbo_speed_bonus[0].item()), 0.0)

    def test_51_obs_84_to_88_transfer_equivalence_and_stage3a_yaml(self) -> None:
        """84->88 transfer preserves actor/critic/std (<=1e-6) with Adam reset and Stage 3A YAML matches spec."""
        import tempfile
        import yaml
        from scripts.train import load_checkpoint_with_obs_expansion

        class _ToyAC88(nn.Module):
            def __init__(self, obs_dim: int):
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, 12))
                self.critic = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, 1))
                self.std = nn.Parameter(torch.full((12,), 0.25))

            def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
                return self.actor(obs)

            def evaluate(self, obs: torch.Tensor) -> torch.Tensor:
                return self.critic(obs)

        class _ToyAlg88:
            def __init__(self, ac):
                self.actor_critic = ac
                self.optimizer = torch.optim.Adam(ac.parameters(), lr=1e-5)

        class _ToyRunner88:
            def __init__(self, ac):
                self.alg = _ToyAlg88(ac)
                self.current_learning_iteration = 0

        torch.manual_seed(30088)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ckpt_path = os.path.join(tmp, "model_3409.pt")
            ac84 = _ToyAC88(84)
            torch.save({"model_state_dict": ac84.state_dict(), "iter": 3409}, ckpt_path)

            r88 = _ToyRunner88(_ToyAC88(88))
            expanded, report = load_checkpoint_with_obs_expansion(
                r88, ckpt_path, device="cpu", reset_optimizer=True, output_dir=tmp
            )
            self.assertTrue(expanded)
            assert report is not None
            self.assertTrue(report["actor_equivalent_1e_6"])
            self.assertTrue(report["critic_equivalent_1e_6"])
            self.assertTrue(report["std_equivalent_1e_7"])
            self.assertEqual(report["optimizer_state_count"], 0)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "stage3a_transfer_equivalence.json")))

        with open(os.path.join(REPO_ROOT, "configs/stage3a_adaptive_hurdle_limbo.yaml"), encoding="utf-8") as f:
            s3 = yaml.safe_load(f)
        self.assertEqual(s3["observations"]["num_obs"], 88)
        self.assertEqual(s3["env"]["adaptive_height"]["enabled"], True)
        self.assertEqual(s3["env"]["adaptive_height"]["min_base_height_m"], 0.11)
        self.assertEqual(s3["reward_weights"]["limbo_speed_bonus"], 5.0)
        self.assertEqual(s3["reward_weights"]["limbo_crouch_shaping"], 4.0)
        self.assertEqual(s3["train"]["expected_parent_sha256"], "6c1428adc5e61897df4ac2de5a88a000259736d1b2936d4e498c9e31a69ceea0")

    def test_52_limbo_crouch_shaping_behavior(self) -> None:
        """limbo_crouch_shaping is continuous (non-event), 0 when disabled or on low bar, and favors low crouch + speed under high bar."""
        from envs.reward_functions import EVENT_REWARD_NAMES, reward_limbo_crouch_shaping

        self.assertNotIn("limbo_crouch_shaping", EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.36, num_obs=88)
        env.hurdle_bar_top_z[0, 0] = 0.36
        env.hurdle_bar_bottom_z[0, 0] = 0.33
        env.base_pos[0] = torch.tensor([4.50, 0.0, 0.21])
        env.world_lin_vel[0] = torch.tensor([1.4, 0.0, 0.0])

        # Disabled -> strictly 0.0
        env.adaptive_height_enabled = False
        self.assertEqual(float(reward_limbo_crouch_shaping(env)[0].item()), 0.0)

        # Enabled on low bar (0.10m < 0.26m) -> strictly 0.0
        env.adaptive_height_enabled = True
        env.hurdle_bar_top_z[0, 0] = 0.10
        env.hurdle_bar_bottom_z[0, 0] = 0.07
        self.assertEqual(float(reward_limbo_crouch_shaping(env)[0].item()), 0.0)

        # Enabled on high bar (0.36m, bottom=0.33m, target_crouch_z=0.21m)
        env.hurdle_bar_top_z[0, 0] = 0.36
        env.hurdle_bar_bottom_z[0, 0] = 0.33
        # Standing tall (0.34m > 0.27m headroom) -> 0.0
        env.base_pos[0] = torch.tensor([4.50, 0.0, 0.34])
        r_stand = float(reward_limbo_crouch_shaping(env)[0].item())
        self.assertEqual(r_stand, 0.0)
        # Partial crouch (0.25m <= 0.27m) -> positive
        env.base_pos[0] = torch.tensor([4.50, 0.0, 0.25])
        r_mid = float(reward_limbo_crouch_shaping(env)[0].item())
        # Optimal crouch (0.21m) -> higher than partial crouch and standing
        env.base_pos[0] = torch.tensor([4.50, 0.0, 0.21])
        r_low = float(reward_limbo_crouch_shaping(env)[0].item())
        self.assertGreater(r_mid, 0.0)
        self.assertGreater(r_low, r_mid)
        self.assertAlmostEqual(r_low, 1.0, places=4)

    def test_53_stage3a_recorder_camera_method_and_v2_yaml(self) -> None:
        """diagnose_stage3_height_sweep imports cleanly, uses HurdleEnv.update_tracking_camera, and matches Stage 3A-v2 YAML."""
        import yaml
        import scripts.diagnose_stage3_height_sweep as s3_diag

        self.assertTrue(hasattr(HurdleEnv, "update_tracking_camera"))
        src = open(os.path.join(REPO_ROOT, "scripts/diagnose_stage3_height_sweep.py"), encoding="utf-8").read()
        self.assertIn("update_tracking_camera(", src)
        self.assertNotIn("update_camera(", src)
        self.assertEqual(s3_diag.MIXED_HEIGHTS_M, [0.10, 0.36, 0.14])
        self.assertEqual(len(s3_diag.SWEEP_HEIGHTS_M), 10)

        with open(os.path.join(REPO_ROOT, "configs/stage3a_adaptive_hurdle_limbo.yaml"), encoding="utf-8") as f:
            s3 = yaml.safe_load(f)
        self.assertEqual(s3["env"]["adaptive_height"]["high_range_m"], [0.32, 0.42])
        self.assertEqual(s3["ppo"]["learning_rate"], 2.0e-5)
        self.assertEqual(s3["ppo"]["max_iterations"], 150)

    def test_54_stage3a_high_bar_042_under_clear_and_obs_sync(self) -> None:
        """At h=0.42m (bottom=0.39m), normal/light-crouch pass (base_z=0.32m) achieves under_clear & clean_clear, and obs col 51/60..63 sync to 0.42m."""
        env = _build_hurdle_test_env(hurdle_positions=[5.0], hurdle_height_m=0.10, num_obs=88)
        env.adaptive_height_enabled = True
        env.term_base_height = 0.11
        env.landing_min_height_m = 0.13
        env.reward_weights["limbo_speed_bonus"] = 5.0
        env.hurdle_bar_top_z[0, 0] = 0.42
        env.hurdle_bar_bottom_z[0, 0] = 0.39

        # Obs col 51 (next_h) must report actual 0.42m (NOT stale track.hurdle_height_m=0.10m)
        env._compute_observations()
        self.assertAlmostEqual(float(env.obs_buf[0, 51].item()), 0.42, places=4)

        # Pass under h=0.42m at light-crouch/normal running height base_z=0.32m, vx=1.4 m/s
        env.robot.pos[0] = torch.tensor([4.70, 0.0, 0.32])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.80, 0.12, 0.02), (4.80, -0.12, 0.02), (4.60, 0.12, 0.02), (4.60, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))

        env.robot.pos[0] = torch.tensor([5.25, 0.0, 0.32])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(5.35, 0.12, 0.02), (5.35, -0.12, 0.02), (5.15, 0.12, 0.02), (5.15, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        self.assertFalse(bool(env.hurdle_contacted[0, 0].item()))
        self.assertFalse(bool(env.hurdle_missed[0, 0].item()))
        self.assertTrue(bool(env.hurdle_geometric_pass[0, 0].item()))

        limbo_total = 0.0
        for step_i in range(15):
            env.robot.pos[0] = torch.tensor([5.30 + 0.03 * step_i, 0.0, 0.32])
            env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
            env.step(torch.zeros((1, 12)))
            _, terms = compute_rewards(env, env.reward_weights)
            limbo_total += float(terms["limbo_speed_bonus"].item())

        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))
        self.assertTrue(bool(env.hurdle_under_cleared[0, 0].item()))
        self.assertFalse(bool(env.hurdle_over_cleared[0, 0].item()))
        self.assertFalse(bool(env.stalled_buf[0].item()))
        self.assertAlmostEqual(limbo_total, 5.0, places=4)

    def _init_v3_buffers(self, env: HurdleEnv) -> None:
        n = env.num_envs
        h = env.num_hurdles
        env.adaptive_height_enabled = True
        env.adaptive_height_version = 3
        env.adaptive_height_cfg = {"enabled": True, "version": 3, "bar_thickness_m": 0.03, "post_height_m": 0.46}
        env.bar_thickness_m = 0.03
        env.suppress_jump_shaping_on_high_bar = False
        env.hurdle_bar_top_z = torch.full((n, h), 0.42, dtype=torch.float32)
        env.hurdle_bar_bottom_z = torch.full((n, h), 0.39, dtype=torch.float32)
        env.hurdle_over_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_under_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_indeterminate_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_cross_base_z = torch.full((n, h), float("nan"), dtype=torch.float32)
        env.hurdle_cross_vx = torch.zeros((n, h), dtype=torch.float32)
        env.last_base_pos_z = env.base_pos[:, 2].clone()
        env.body_top_z = env.base_pos[:, 2] + 0.08
        env.prev_body_top_z = env.body_top_z.clone()
        env.body_top_vz = torch.zeros((n,), dtype=torch.float32)
        env.head_top_z = env.body_top_z.clone()
        env.back_top_z = env.base_pos[:, 2] + 0.07
        env.ep_max_x = env.base_pos[:, 0].clone()
        env.hurdle_physical_bar_contact = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_physical_post_contact = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_legacy_contacted = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_first_contact_link = torch.zeros((n, h), dtype=torch.long)
        env.hurdle_entry_vx_sum = torch.zeros((n, h), dtype=torch.float32)
        env.hurdle_entry_vx_cnt = torch.zeros((n, h), dtype=torch.long)
        env.hurdle_cross_vx_sum = torch.zeros((n, h), dtype=torch.float32)
        env.hurdle_cross_vx_cnt = torch.zeros((n, h), dtype=torch.long)
        env.hurdle_under_overlap_seen = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_under_overlap_clean = torch.ones((n, h), dtype=torch.bool)
        env.newly_limbo_speed_bonus = torch.zeros((n,), dtype=torch.float32)
        env.newly_route_quality_progress = torch.zeros((n,), dtype=torch.float32)
        env.newly_passage_speed_bonus = torch.zeros((n,), dtype=torch.float32)
        env.newly_recovery_bonus = torch.zeros((n,), dtype=torch.float32)
        env.last_terminal_reason = torch.zeros((n,), dtype=torch.long)

    def test_stage3a_v3_residual_actor_critic_zero_init_and_frozen_parent(self) -> None:
        import tempfile
        from models.residual_actor_critic import ResidualActorCritic

        ac = ResidualActorCritic(
            num_obs=92,
            parent_obs_dim=84,
            num_actions=12,
            residual_scale=0.50,
            parent_ref_height_m=0.10,
        )
        # Create dummy 84-dim parent checkpoint
        dummy_sd = {
            f"actor.{k}": v.clone() for k, v in ac.parent_actor.state_dict().items()
        }
        dummy_sd["std"] = torch.full((12,), 0.35, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = os.path.join(td, "parent_84.pt")
            torch.save({"model_state_dict": dummy_sd, "iter": 3409}, ckpt_path)
            ac.load_parent_checkpoint(ckpt_path, device="cpu")

        equiv = ac.verify_zero_init_equivalence(device="cpu")
        self.assertTrue(equiv["actor_equivalent_1e_6"])
        self.assertLessEqual(equiv["max_abs_actor_diff"], 1e-6)
        self.assertTrue(equiv["parent_frozen"])

        # Verify backward pass leaves parent_actor gradients untouched while training residual_actor
        obs92 = torch.randn((8, 92), dtype=torch.float32)
        mu = ac.act_inference(obs92)
        loss = (mu ** 2).mean()
        loss.backward()
        for p in ac.parent_actor.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        res_grads = [p.grad for p in ac.residual_actor.parameters() if p.grad is not None]
        self.assertGreater(len(res_grads), 0)

    def test_stage3a_v3_92dim_obs_and_non_redundancy(self) -> None:
        env = _build_hurdle_test_env(num_envs=2, num_obs=92)
        self._init_v3_buffers(env)
        env.hurdle_bar_top_z[:, 0] = torch.tensor([0.10, 0.42])
        env.hurdle_bar_bottom_z[:, 0] = torch.tensor([0.07, 0.39])
        env.head_top_z[:] = torch.tensor([0.40, 0.36])
        env.back_top_z[:] = torch.tensor([0.39, 0.33])
        env.body_top_z[:] = torch.tensor([0.40, 0.36])
        env.body_top_vz[:] = torch.tensor([0.0, -0.5])

        env._compute_observations()
        self.assertEqual(tuple(env.obs_buf.shape), (2, 92))
        self.assertTrue(torch.isfinite(env.obs_buf).all())
        self.assertAlmostEqual(float(env.obs_buf[0, 51].item()), 0.10, places=4)
        self.assertAlmostEqual(float(env.obs_buf[1, 51].item()), 0.42, places=4)
        # Parent obs 84 must have ref_height = 0.10m in col 51 for both envs
        parent_obs = env.extras["observations"]["parent_obs"]
        self.assertEqual(tuple(parent_obs.shape), (2, 84))
        self.assertAlmostEqual(float(parent_obs[1, 51].item()), 0.10, places=4)
        # Head and back margins differ when head_top_z != back_top_z
        self.assertNotAlmostEqual(float(env.obs_buf[1, 86].item()), float(env.obs_buf[1, 87].item()), places=3)

    def test_stage3a_v3_route_quality_anti_loitering_and_event_rewards(self) -> None:
        for rname in ("route_quality_progress", "passage_speed_bonus", "recovery_bonus"):
            self.assertIn(rname, EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=1, num_obs=92)
        self._init_v3_buffers(env)
        env.reward_weights["route_quality_progress"] = 4.0
        env.reward_weights["passage_speed_bonus"] = 6.0
        env.reward_weights["recovery_bonus"] = 3.0
        env.hurdle_bar_top_z[0, 0] = 0.42
        env.hurdle_bar_bottom_z[0, 0] = 0.39

        # Forward progress into approach window -> positive route_quality_progress
        env.robot.pos[0] = torch.tensor([4.05, 0.0, 0.28])
        env.robot.vel[0] = torch.tensor([1.5, 0.0, 0.0])
        _set_feet(env, [(4.15, 0.12, 0.02), (4.15, -0.12, 0.02), (3.95, 0.12, 0.02), (3.95, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        _, terms_fwd = compute_rewards(env, env.reward_weights)
        self.assertGreater(float(terms_fwd["route_quality_progress"].item()), 0.0)

        # Loitering at same X -> zero route_quality_progress (anti-loitering)
        env.step(torch.zeros((1, 12)))
        _, terms_stay = compute_rewards(env, env.reward_weights)
        self.assertAlmostEqual(float(terms_stay["route_quality_progress"].item()), 0.0, places=6)

        # Moving backward -> zero route_quality_progress
        env.robot.pos[0] = torch.tensor([3.95, 0.0, 0.28])
        env.step(torch.zeros((1, 12)))
        _, terms_back = compute_rewards(env, env.reward_weights)
        self.assertAlmostEqual(float(terms_back["route_quality_progress"].item()), 0.0, places=6)

    def test_stage3a_v3_exclusive_terminal_reasons_and_p1_config(self) -> None:
        import yaml
        from envs.hurdle_env import TERMINAL_REASON_NAMES

        cfg_path = os.path.join(REPO_ROOT, "configs", "stage3a_v3_p1_single_limbo.yaml")
        self.assertTrue(os.path.exists(cfg_path))
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(int(cfg["observations"]["num_obs"]), 92)
        self.assertTrue(cfg["residual_policy"]["enabled"])
        self.assertEqual(cfg["track"]["hurdle_positions"], [5.0])
        self.assertAlmostEqual(float(cfg["ppo"]["learning_rate"]), 1.0e-4, places=8)
        self.assertEqual(int(cfg["ppo"]["max_iterations"]), 50)
        self.assertEqual(
            cfg["train"]["expected_parent_sha256"],
            "6c1428adc5e61897df4ac2de5a88a000259736d1b2936d4e498c9e31a69ceea0",
        )
        probs = [float(s["prob"]) for s in cfg["env"]["adaptive_height"]["scenario_sampling"]]
        self.assertAlmostEqual(sum(probs), 1.0, places=6)

        # Exclusive terminal assignment on 3 envs: env0=physical_fall, env1=bar_contact, env2=timeout
        env = _build_hurdle_test_env(num_envs=3, num_obs=92)
        self._init_v3_buffers(env)
        env.auto_reset = False
        # env0 falls (z < 0.10)
        env.robot.pos[0] = torch.tensor([4.0, 0.0, 0.05])
        # env1 hits bar at x=5.0, z=0.39..0.42
        env.robot.pos[1] = torch.tensor([5.0, 0.0, 0.38])
        # env2 times out
        env.episode_length_buf[2] = env.max_episode_length - 1
        env.robot.pos[2] = torch.tensor([4.2, 0.0, 0.30])
        _, _, dones, _ = env.step(torch.zeros((3, 12)))
        self.assertTrue(bool(dones.all().item()))
        reasons = [TERMINAL_REASON_NAMES[int(c)] for c in env.last_terminal_reason.tolist()]
        self.assertEqual(reasons[0], "physical_fall")
        self.assertEqual(reasons[1], "bar_contact")
        self.assertEqual(reasons[2], "timeout")

    def test_all_config_reward_weights_exist_in_registry(self) -> None:
        import glob
        import yaml
        from envs.reward_functions import REWARD_REGISTRY

        cfg_paths = sorted(glob.glob(os.path.join(REPO_ROOT, "configs", "*.yaml")))
        self.assertGreater(len(cfg_paths), 0)
        for cfg_path in cfg_paths:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            rw = cfg.get("reward_weights") or {}
            unknown = [k for k in rw.keys() if k not in REWARD_REGISTRY]
            self.assertEqual(
                unknown,
                [],
                f"Unknown reward_weights keys in {os.path.basename(cfg_path)}: {unknown}",
            )


if __name__ == "__main__":
    unittest.main()
