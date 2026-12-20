"""Regression tests for mutually exclusive termination flags and auto_reset dones preservation."""

from __future__ import annotations

from collections import deque
import os
import sys
import types
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Allow running unit tests on machines without genesis installed
if "genesis" not in sys.modules:
    stub_gs = types.ModuleType("genesis")
    stub_gs.Scene = object
    sys.modules["genesis"] = stub_gs

import torch  # noqa: E402

from envs.hurdle_env import HurdleEnv, classify_terminations  # noqa: E402
from envs.track_builder import TrackArtifacts  # noqa: E402


class _MockScene:
    def step(self) -> None:
        pass


class _MockRobot:
    def __init__(self, num_envs: int, num_actions: int) -> None:
        self.pos = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.pos[:, 2] = 0.35
        self.quat = torch.zeros((num_envs, 4), dtype=torch.float32)
        self.quat[:, 0] = 1.0
        self.vel = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.ang = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.dof_pos = torch.zeros((num_envs, num_actions), dtype=torch.float32)
        self.dof_vel = torch.zeros((num_envs, num_actions), dtype=torch.float32)

    def control_dofs_position(self, target: torch.Tensor, dofs_idx_local=None) -> None:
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


def _build_stub_env(num_envs: int = 8, auto_reset: bool = True) -> HurdleEnv:
    env = object.__new__(HurdleEnv)
    env.device = torch.device("cpu")
    env.num_envs = num_envs
    env.num_actions = 12
    env.num_obs = 53
    env.dt = 0.02
    env.max_episode_length = 10
    env.auto_reset = auto_reset
    env.randomize_reset = False
    env.action_scale = 0.25
    env.clip_actions = 10.0
    env.kp = 25.0
    env.kv = 0.6
    env.target_vx = 1.5
    env.tracking_velocity_width = 0.75
    env.base_height_target = 0.32
    env.start_x = -0.45
    env.lane_half_width = 0.9
    env.term_roll_rad = 0.7854
    env.term_pitch_rad = 0.8727
    env.term_base_height = 0.15
    env.out_of_lane_steps_thresh = 1
    env.finish_line_x = 20.0
    env.num_hurdles = 0
    env.hurdle_width_m = 1.4
    env.foot_radius = 0.022
    env.foot_contact_height_thresh = 0.035
    env.jump_tracking_velocity_width = 1.10
    env.stall_window_steps = 50
    env.stall_grace_steps = 50
    env.stall_min_progress_m = 0.15
    env.track = TrackArtifacts(ground=None, hurdle_entities=[], hurdle_init_positions=[], finish_line_x=20.0)
    env.scene = _MockScene()
    env.robot = _MockRobot(num_envs, 12)
    env.foot_links = [
        types.SimpleNamespace(get_pos=lambda: torch.zeros((num_envs, 3), dtype=torch.float32))
        for _ in range(4)
    ]
    env.foot_uses_offset = [False] * 4
    env.foot_local_offset_tensor = torch.zeros((4, 3), dtype=torch.float32)
    env.motors_dof_idx = list(range(12))
    env.default_dof_pos = torch.zeros(12, dtype=torch.float32)
    env.base_init_pos = torch.tensor([-0.45, 0.0, 0.42], dtype=torch.float32)
    env.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    env.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32).repeat(num_envs, 1)
    env.hurdle_x_tensor = torch.empty(0, dtype=torch.float32)
    env.hurdle_initial_x = torch.empty((num_envs, 0), dtype=torch.float32)
    env.hurdle_x_jitter_m = 0.0
    env.nominal_position_probability = 0.20
    env.reward_weights = {
        "tracking_lin_vel_x": 6.0,
        "forward_progress": 2.0,
        "finish_bonus": 25.0,
        "fall_penalty": -5.0,
        "out_of_lane_penalty": -5.0,
    }
    env.obs_buf = torch.zeros((num_envs, 53), dtype=torch.float32)
    env.rew_buf = torch.zeros(num_envs, dtype=torch.float32)
    env.reset_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
    env.actions = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.last_actions = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.dof_pos = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.dof_vel = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.torques = torch.zeros((num_envs, 12), dtype=torch.float32)
    env.base_pos = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.last_base_pos_x = torch.zeros(num_envs, dtype=torch.float32)
    env.pos_x_history = torch.full((num_envs, 50), -0.45, dtype=torch.float32)
    env.base_quat = env.base_init_quat.unsqueeze(0).repeat(num_envs, 1)
    env.base_roll = torch.zeros(num_envs, dtype=torch.float32)
    env.base_pitch = torch.zeros(num_envs, dtype=torch.float32)
    env.base_yaw = torch.zeros(num_envs, dtype=torch.float32)
    env.world_lin_vel = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.base_lin_vel = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.base_ang_vel = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.projected_gravity = env.global_gravity.clone()
    env.commands = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.commands[:, 0] = 1.5
    env.hurdle_knocked = torch.zeros((num_envs, 0), dtype=torch.bool)
    env.hurdle_cleared = torch.zeros((num_envs, 0), dtype=torch.bool)
    env.hurdle_failed = torch.zeros((num_envs, 0), dtype=torch.bool)
    env.foot_pos = torch.zeros((num_envs, 4, 3), dtype=torch.float32)
    env.prev_foot_pos = torch.zeros((num_envs, 4, 3), dtype=torch.float32)
    env.foot_in_contact = torch.ones((num_envs, 4), dtype=torch.bool)
    env.prev_foot_in_contact = torch.ones((num_envs, 4), dtype=torch.bool)
    env.all_feet_airborne_steps = torch.zeros(num_envs, dtype=torch.long)
    env.hind_liftoff_age = torch.zeros(num_envs, dtype=torch.float32)
    env.foot_state_age = torch.zeros((num_envs, 4), dtype=torch.float32)
    env.foot_vz = torch.zeros((num_envs, 4), dtype=torch.float32)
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
    env.phase_scales = {}
    env.hurdle_fail_term_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.invalid_finish_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.stalled_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.finished_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.newly_finished = torch.zeros(num_envs, dtype=torch.bool)
    env.physical_fall_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.out_of_lane_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.out_of_lane_steps = torch.zeros(num_envs, dtype=torch.long)
    env.fell_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.time_out_buf = torch.zeros(num_envs, dtype=torch.bool)
    env.episode_sums = {k: torch.zeros(num_envs, dtype=torch.float32) for k in env.reward_weights}
    env.cur_episode_reward = torch.zeros(num_envs, dtype=torch.float32)
    env.completed_ep_rewards = deque(maxlen=64)
    env.completed_ep_lengths = deque(maxlen=64)
    env.completed_ep_clean_clears = deque(maxlen=64)
    env.extras = {"observations": {}}
    return env


class TestTerminationLogic(unittest.TestCase):
    def test_classify_terminations_exclusive_and_simultaneous(self) -> None:
        # Envs:
        # 0: normal running
        # 1: physical fall
        # 2: out of lane
        # 3: valid finish
        # 4: timeout
        # 5: physical fall + out of lane + finish + timeout -> physical fall wins
        # 6: out of lane + finish + timeout -> out of lane wins
        # 7: finish + timeout -> valid finish wins
        pf_in = torch.tensor([0, 1, 0, 0, 0, 1, 0, 0], dtype=torch.bool)
        ool_in = torch.tensor([0, 0, 1, 0, 0, 1, 1, 0], dtype=torch.bool)
        fin_in = torch.tensor([0, 0, 0, 1, 0, 1, 1, 1], dtype=torch.bool)
        already_fin = torch.zeros(8, dtype=torch.bool)
        ep_len = torch.tensor([3, 3, 3, 3, 10, 10, 10, 10], dtype=torch.long)

        pf, ool, newly_fin, fin, to, reset = classify_terminations(
            pf_in, ool_in, fin_in, already_fin, ep_len, max_episode_length=10
        )

        self.assertEqual(pf.tolist(), [False, True, False, False, False, True, False, False])
        self.assertEqual(ool.tolist(), [False, False, True, False, False, False, True, False])
        self.assertEqual(newly_fin.tolist(), [False, False, False, True, False, False, False, True])
        self.assertEqual(fin.tolist(), [False, False, False, True, False, False, False, True])
        self.assertEqual(to.tolist(), [False, False, False, False, True, False, False, False])
        self.assertEqual(reset.tolist(), [False, True, True, True, True, True, True, True])

        # Verify mutual exclusivity: every env has at most one active termination reason
        reason_sum = pf.int() + ool.int() + fin.int() + to.int()
        self.assertEqual(reason_sum.tolist(), [0, 1, 1, 1, 1, 1, 1, 1])

    def test_step_preserves_dones_and_timeouts_with_auto_reset(self) -> None:
        env = _build_stub_env(num_envs=8, auto_reset=True)
        # Set up 8 distinct scenarios right before step()
        # 0: normal running
        # 1: physical fall (z = 0.05 < 0.15)
        env.robot.pos[1, 2] = 0.05
        # 2: out of lane (y = 1.2 > 0.9)
        env.robot.pos[2, 1] = 1.2
        # 3: valid finish (x = 20.5 >= 20.0)
        env.robot.pos[3, 0] = 20.5
        # 4: timeout (ep_len becomes 10)
        env.episode_length_buf[4] = 9
        # 5: simultaneous fall + OOB + finish + timeout
        env.robot.pos[5] = torch.tensor([20.5, 1.2, 0.05])
        env.episode_length_buf[5] = 9
        # 6: simultaneous OOB + finish + timeout
        env.robot.pos[6] = torch.tensor([20.5, 1.2, 0.35])
        env.episode_length_buf[6] = 9
        # 7: simultaneous finish + timeout
        env.robot.pos[7] = torch.tensor([20.5, 0.0, 0.35])
        env.episode_length_buf[7] = 9

        obs, rew, dones, extras = env.step(torch.zeros((8, 12), dtype=torch.float32))

        self.assertEqual(obs.shape, (8, 53))
        # Returned dones MUST be True for envs 1..7 even though auto_reset cleared env.reset_buf
        self.assertEqual(dones.tolist(), [False, True, True, True, True, True, True, True])
        self.assertEqual(env.reset_buf.tolist(), [False] * 8)

        # Returned time_outs MUST be 1.0 ONLY for env 4 (genuine timeout)
        self.assertEqual(extras["time_outs"].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

        # Verify rewards: finish bonus (+25) for 3 & 7, fall/OOB penalty (-5) for 1, 2, 5, 6, no penalty for timeout (4)
        self.assertGreater(rew[3].item(), 20.0)
        self.assertGreater(rew[7].item(), 20.0)
        self.assertLess(rew[1].item(), -4.0)
        self.assertLess(rew[2].item(), -4.0)
        self.assertLess(rew[5].item(), -4.0)
        self.assertLess(rew[6].item(), -4.0)
        self.assertGreaterEqual(rew[4].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
