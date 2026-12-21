"""CPU mock integration tests for Stage 3A-v4 (local-overlap under-clear, virtual crouch, 53->92 transfer, eval & bundle)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
import torch.nn as nn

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
if "imageio" not in sys.modules:
    stub_iio = types.ModuleType("imageio")
    stub_iio_v2 = types.ModuleType("imageio.v2")
    sys.modules["imageio"] = stub_iio
    sys.modules["imageio.v2"] = stub_iio_v2

from envs.reward_functions import EVENT_REWARD_NAMES, REWARD_REGISTRY, compute_rewards  # noqa: E402
from scripts.diagnose_stage3_v3 import _atomic_write_json  # noqa: E402
from scripts.diagnose_stage3_v4 import evaluate_v4_condition  # noqa: E402
from scripts.eval_and_record import plot_learning_curve, save_keyframes_grid  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from scripts.train import find_stage1_flat_checkpoint, load_checkpoint_with_obs_expansion  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env, _set_feet  # noqa: E402


class _SimpleMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 12) -> None:
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, act_dim))
        self.critic = nn.Sequential(nn.Linear(obs_dim, 32), nn.ELU(), nn.Linear(32, 1))
        self.std = nn.Parameter(torch.full((act_dim,), 0.30, dtype=torch.float32))

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def evaluate(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)


class _MockV4EvalEnv:
    def __init__(self, num_envs: int = 4) -> None:
        self.num_envs = num_envs
        self.num_hurdles = 1
        self.num_obs = 92
        self.num_actions = 12
        self.device = torch.device("cpu")
        self.dt = 0.02
        self.max_episode_length = 5
        self.fixed_adaptive_heights = [0.42]
        self._step = 0

    def reset(self):
        n = self.num_envs
        self._step = 0
        self.base_pos = torch.zeros((n, 3), dtype=torch.float32)
        self.hurdle_initial_x = torch.full((n, 1), 5.0, dtype=torch.float32)
        self.hurdle_bar_bottom_z = torch.full((n, 1), 0.39, dtype=torch.float32)
        self.body_top_z = torch.full((n,), 0.34, dtype=torch.float32)
        self.episode_length_buf = torch.zeros((n,), dtype=torch.long)
        self.finished_buf = torch.zeros((n,), dtype=torch.bool)
        self.last_terminal_reason = torch.zeros((n,), dtype=torch.long)
        self.hurdle_cleared = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_over_cleared = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_under_cleared = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_under_v31_cleared = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_under_v4_local_cleared = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_missed_cause_bits = torch.zeros((n, 1), dtype=torch.long)
        self.hurdle_physical_bar_contact = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_physical_post_contact = torch.zeros((n, 1), dtype=torch.bool)
        self.hurdle_first_contact_link = torch.zeros((n, 1), dtype=torch.long)
        self.hurdle_entry_vx_sum = torch.zeros((n, 1), dtype=torch.float32)
        self.hurdle_entry_vx_cnt = torch.zeros((n, 1), dtype=torch.long)
        self.hurdle_cross_vx_sum = torch.zeros((n, 1), dtype=torch.float32)
        self.hurdle_cross_vx_cnt = torch.zeros((n, 1), dtype=torch.long)
        return torch.zeros((n, 92), dtype=torch.float32), {}

    def step(self, actions: torch.Tensor):
        self._step += 1
        n = self.num_envs
        dones = torch.zeros((n,), dtype=torch.bool)
        extras = {}
        if self._step == 1:
            self.base_pos[:, 0] = 4.9
        elif self._step == 2:
            # Env 0: v4 local under clear (NOT v31) + goal + speed retention 0.92
            self.finished_buf[0] = True
            self.hurdle_cleared[0, 0] = True
            self.hurdle_under_cleared[0, 0] = True
            self.hurdle_under_v4_local_cleared[0, 0] = True
            self.hurdle_entry_vx_sum[0, 0] = 1.50
            self.hurdle_entry_vx_cnt[0, 0] = 1
            self.hurdle_cross_vx_sum[0, 0] = 1.38
            self.hurdle_cross_vx_cnt[0, 0] = 1
            self.last_terminal_reason[0] = 1
            # Env 1: both v31 & v4 under clear + goal
            self.finished_buf[1] = True
            self.hurdle_cleared[1, 0] = True
            self.hurdle_under_cleared[1, 0] = True
            self.hurdle_under_v31_cleared[1, 0] = True
            self.hurdle_under_v4_local_cleared[1, 0] = True
            self.last_terminal_reason[1] = 1
            # Env 2: missed_crossing (8) with global_envelope_violation bit (2)
            self.hurdle_missed_cause_bits[2, 0] = 2
            self.last_terminal_reason[2] = 8
            # Env 3: bar_contact (3)
            self.hurdle_physical_bar_contact[3, 0] = True
            self.hurdle_first_contact_link[3, 0] = 1
            self.last_terminal_reason[3] = 3
            dones[:] = True
            extras["terminal_reason"] = self.last_terminal_reason.clone()
        return torch.zeros((n, 92), dtype=torch.float32), torch.zeros((n,)), dones, extras


class TestStage3V4Integration(unittest.TestCase):
    def _init_v4_buffers(self, env, bar_top: float = 0.45) -> None:
        n = env.num_envs
        h = env.num_hurdles
        env.adaptive_height_enabled = h > 0
        env.adaptive_height_version = 4
        env.adaptive_height_cfg = {"enabled": h > 0, "version": 4, "bar_thickness_m": 0.03, "post_height_m": 0.60}
        env.bar_thickness_m = 0.03
        env.suppress_jump_shaping_on_high_bar = False
        env.virtual_crouch_enabled = h == 0
        env.virtual_crouch_cfg = {"enabled": h == 0}
        env.virtual_crouch_target_z = torch.full((n,), 0.29, dtype=torch.float32)
        env.hurdle_bar_top_z = torch.full((n, h), bar_top, dtype=torch.float32)
        env.hurdle_bar_bottom_z = torch.full((n, h), bar_top - 0.03, dtype=torch.float32)
        env.hurdle_over_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_under_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_indeterminate_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_under_v31_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_under_v4_local_cleared = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_missed_cause_bits = torch.zeros((n, h), dtype=torch.long)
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
        env.hurdle_local_under_overlap_seen = torch.zeros((n, h), dtype=torch.bool)
        env.hurdle_local_under_violation = torch.zeros((n, h), dtype=torch.bool)
        env.newly_limbo_speed_bonus = torch.zeros((n,), dtype=torch.float32)
        env.newly_route_quality_progress = torch.zeros((n,), dtype=torch.float32)
        env.newly_approach_route_quality = torch.zeros((n,), dtype=torch.float32)
        env.newly_passage_speed_bonus = torch.zeros((n,), dtype=torch.float32)
        env.newly_recovery_bonus = torch.zeros((n,), dtype=torch.float32)
        env.last_terminal_reason = torch.zeros((n,), dtype=torch.long)

    def test_1_local_overlap_under_clear_eliminates_head_rise_false_negative(self) -> None:
        env = _build_hurdle_test_env(num_envs=1, num_obs=92)
        self._init_v4_buffers(env, bar_top=0.45)  # bar_bot = 0.42m

        # Step 1: approaching cleanly at base_z=0.31 (head_top=0.39 < 0.42)
        env.robot.pos[0] = torch.tensor([4.85, 0.0, 0.31])
        env.robot.vel[0] = torch.tensor([1.5, 0.0, 0.0])
        _set_feet(env, [(4.95, 0.12, 0.02), (4.95, -0.12, 0.02), (4.75, 0.12, 0.02), (4.75, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))

        # Step 2: torso crosses x=5.08 (still in global |x-5.0|<=0.25), nose pitches UP after head already exited bar (head_x=5.35 > 5.09)
        # Pitch = -0.25 rad (nose UP): head_z = 0.32 + 0.08*cos(0.25) + 0.27*sin(0.25) ~= 0.464 >= 0.42!
        # Meanwhile center_top_z ~= 0.393 < 0.42 and back_top_z ~= 0.343 < 0.42!
        half_p = -0.125  # pitch = -0.25 rad
        env.robot.quat[0] = torch.tensor([float(np.cos(half_p)), 0.0, float(np.sin(half_p)), 0.0])
        env.robot.pos[0] = torch.tensor([5.08, 0.0, 0.32])
        env.robot.vel[0] = torch.tensor([1.5, 0.0, 0.0])
        _set_feet(env, [(5.20, 0.12, 0.02), (5.20, -0.12, 0.02), (4.95, 0.12, 0.02), (4.95, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))

        # Global envelope was violated (v31 false negative!), while part-local violation stays False!
        self.assertFalse(bool(env.hurdle_under_overlap_clean[0, 0].item()))
        self.assertFalse(bool(env.hurdle_local_under_violation[0, 0].item()))

        # Step 3+: exit cleanly and hold stability for 15 steps -> under_v4_local_cleared == True!
        env.robot.quat[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        for i in range(16):
            x = 5.30 + 0.03 * i
            env.robot.pos[0] = torch.tensor([x, 0.0, 0.32])
            env.robot.vel[0] = torch.tensor([1.5, 0.0, 0.0])
            _set_feet(env, [(x + 0.10, 0.12, 0.02), (x + 0.10, -0.12, 0.02), (x - 0.10, 0.12, 0.02), (x - 0.10, -0.12, 0.02)])
            env.step(torch.zeros((1, 12)))

        self.assertTrue(bool(env.hurdle_cleared[0, 0].item()))
        self.assertTrue(bool(env.hurdle_under_v4_local_cleared[0, 0].item()))
        self.assertFalse(bool(env.hurdle_under_v31_cleared[0, 0].item()))

    def test_2_virtual_crouch_zero_hurdles_obs92_and_crouch_rewards(self) -> None:
        for rname in ("crouch_height_tracking", "crouch_clearance_quality", "crouch_top_vz_sq", "crouch_pitch_sq"):
            self.assertIn(rname, REWARD_REGISTRY)
            self.assertNotIn(rname, EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=2, num_obs=92)
        env.num_hurdles = 0
        env.track.hurdle_entities = []
        env.track.hurdle_init_positions = []
        self._init_v4_buffers(env)
        env.virtual_crouch_target_z[:] = torch.tensor([0.29, 0.32])
        env.reward_weights.update(
            {
                "crouch_height_tracking": 3.0,
                "crouch_clearance_quality": 4.0,
                "crouch_top_vz_sq": -0.20,
                "crouch_pitch_sq": -1.0,
            }
        )

        # Env 0: running fast (vx=1.5) in maintain zone (x=4.9, z=0.29); Env 1: standing still (vx=0.0)
        env.robot.pos[0] = torch.tensor([4.90, 0.0, 0.29])
        env.robot.vel[0] = torch.tensor([1.5, 0.0, 0.0])
        env.robot.pos[1] = torch.tensor([4.90, 0.0, 0.32])
        env.robot.vel[1] = torch.tensor([0.0, 0.0, 0.0])
        obs, _, _, _ = env.step(torch.zeros((2, 12)))

        self.assertEqual(tuple(obs.shape), (2, 92))
        self.assertTrue(torch.isfinite(obs).all())
        # Virtual bar top = target_crouch_z + 0.13 -> 0.42m for env0, 0.45m for env1
        self.assertAlmostEqual(float(obs[0, 51].item()), 0.42, places=4)
        self.assertAlmostEqual(float(obs[1, 51].item()), 0.45, places=4)

        _, terms = compute_rewards(env, env.reward_weights)
        self.assertGreater(float(terms["crouch_height_tracking"][0].item()), 0.0)
        self.assertAlmostEqual(float(terms["crouch_height_tracking"][1].item()), 0.0, places=6)
        self.assertGreater(float(terms["crouch_clearance_quality"][0].item()), 0.0)
        self.assertAlmostEqual(float(terms["crouch_clearance_quality"][1].item()), 0.0, places=6)

    def test_3_flat_53_to_92_zero_pad_transfer_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Create Stage 1 53-dim checkpoint under stage1_sprint_v3_1_test/model_498.pt
            s1_dir = os.path.join(td, "stage1_sprint_v3_1_test")
            os.makedirs(s1_dir, exist_ok=True)
            p53 = _SimpleMLPPolicy(obs_dim=53)
            ckpt_53 = os.path.join(s1_dir, "model_498.pt")
            torch.save({"model_state_dict": p53.state_dict(), "iter": 498}, ckpt_53)

            found = find_stage1_flat_checkpoint(runs_root=td)
            self.assertEqual(os.path.abspath(found), os.path.abspath(ckpt_53))

            p92 = _SimpleMLPPolicy(obs_dim=92)
            opt = torch.optim.Adam(p92.parameters(), lr=3e-5)
            dummy_runner = types.SimpleNamespace(
                alg=types.SimpleNamespace(actor_critic=p92, optimizer=opt),
                current_learning_iteration=0,
            )
            out_dir = os.path.join(td, "v4_out")
            inbox_dir = os.path.join(td, "inbox")
            expanded, report = load_checkpoint_with_obs_expansion(
                dummy_runner,
                ckpt_53,
                device="cpu",
                reset_optimizer=True,
                output_dir=out_dir,
                audit_inbox_dir=inbox_dir,
            )
            self.assertTrue(expanded)
            self.assertEqual(report["src_obs_dim"], 53)
            self.assertEqual(report["dst_obs_dim"], 92)
            self.assertLessEqual(report["max_abs_actor_diff_rand_pad"], 1e-6)
            self.assertEqual(report["optimizer_state_count"], 0)
            self.assertTrue(os.path.exists(os.path.join(inbox_dir, "stage3a_v4_transfer_equivalence.json")))

    def test_4_diagnose_v4_eval_json_media_and_publish_dry_run(self) -> None:
        env = _MockV4EvalEnv(num_envs=4)
        res = evaluate_v4_condition(env, lambda o: torch.zeros((o.shape[0], 12)), [0.42], num_episodes=4, seed=34100)
        self.assertAlmostEqual(res["under_v31_rate"], 0.25, places=4)
        self.assertAlmostEqual(res["under_v4_local_rate"], 0.50, places=4)
        self.assertEqual(res["missed_crossing_causes"]["total_missed_crossing"], 1)
        self.assertEqual(res["missed_crossing_causes"]["global_envelope_violation"], 1)
        self.assertAlmostEqual(res["median_successful_under_speed_retention"], 0.92, places=4)

        with tempfile.TemporaryDirectory() as td:
            run_id = "stage3a_v4_l2_limbo_042_20261222_999999"
            inbox = os.path.join(td, "inbox")
            fake_repo = os.path.join(td, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)

            _atomic_write_json(os.path.join(inbox, f"{run_id}_summary.json"), res)
            _atomic_write_json(os.path.join(inbox, "diagnose_stage3a_v4_d0.json"), {"ok": True})
            _atomic_write_json(os.path.join(inbox, "diagnose_stage3a_v4_limbo.json"), res)
            _atomic_write_json(os.path.join(inbox, "stage3a_v4_transfer_equivalence.json"), {"ok": True})

            frames = [np.full((48, 64, 3), i * 15, dtype=np.uint8) for i in range(12)]
            kf_png = os.path.join(inbox, f"{run_id}_keyframes.png")
            self.assertTrue(save_keyframes_grid(frames, kf_png, run_id=run_id, video_fps=50, num_frames=12))

            hist_path = os.path.join(td, "training_history.json")
            with open(hist_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump([{"iteration": 1, "mean_reward": 12.0, "mean_episode_length": 150.0}], f)
            lc_png = os.path.join(inbox, f"{run_id}_learning_curve.png")
            self.assertTrue(plot_learning_curve(hist_path, lc_png, run_id, "stage3a_v4_l2_limbo_042"))

            with open(os.path.join(inbox, f"{run_id}_eval.mp4"), "wb") as f:
                f.write(b"MP4BYTES")

            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v4_d0.json",
                    "stage3a_v4_limbo.json",
                    "stage3a_v4_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])


if __name__ == "__main__":
    unittest.main()
