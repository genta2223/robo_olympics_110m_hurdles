"""CPU mock integration tests for Stage 3A-v4.1 (constant-col folding 53->96, 96-dim posture command, v4.1 crouch rewards, L0 eval & curve)."""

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
from scripts.diagnose_stage3_v41 import evaluate_l0_target_z, plot_posture_tracking_curve  # noqa: E402
from scripts.eval_and_record import plot_learning_curve, save_keyframes_grid  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from scripts.train import load_checkpoint_with_obs_expansion  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env  # noqa: E402
from tests.test_stage3_v4_integration import _SimpleMLPPolicy  # noqa: E402


class _MockL0Env:
    def __init__(self, num_envs: int = 4) -> None:
        self.num_envs = num_envs
        self.num_obs = 96
        self.num_actions = 12
        self.device = torch.device("cpu")
        self.dt = 0.02
        self.max_episode_length = 6
        self.virtual_crouch_cfg = {"hold_start_x": 2.50, "hold_end_x": 6.50}
        self.fixed_virtual_crouch_target_z = 0.26
        self._step = 0

    def reset(self):
        n = self.num_envs
        self._step = 0
        self.base_pos = torch.tensor([[1.0, 0.0, 0.32]] * n, dtype=torch.float32)
        self.world_lin_vel = torch.tensor([[1.6, 0.0, 0.0]] * n, dtype=torch.float32)
        self.head_top_z = torch.full((n,), 0.34, dtype=torch.float32)
        self.back_top_z = torch.full((n,), 0.33, dtype=torch.float32)
        self.finished_buf = torch.zeros((n,), dtype=torch.bool)
        self.physical_fall_buf = torch.zeros((n,), dtype=torch.bool)
        return torch.zeros((n, 96), dtype=torch.float32), {}

    def compute_posture_command(self):
        return {"current_target_z": torch.full((self.num_envs,), float(self.fixed_virtual_crouch_target_z))}

    def step(self, actions):
        self._step += 1
        n = self.num_envs
        xs = [2.0, 3.5, 5.0, 6.2, 8.0, 9.1]
        x_val = xs[min(self._step - 1, len(xs) - 1)]
        tz = float(self.fixed_virtual_crouch_target_z)
        self.base_pos[:, 0] = x_val
        self.base_pos[:, 2] = tz + 0.005 if 2.5 <= x_val <= 6.5 else 0.32
        self.head_top_z[:] = self.base_pos[:, 2] + 0.08
        self.back_top_z[:] = self.base_pos[:, 2] + 0.07
        dones = torch.full((n,), x_val >= 9.0, dtype=torch.bool)
        self.finished_buf[:] = dones
        return torch.zeros((n, 96), dtype=torch.float32), torch.zeros((n,)), dones, {}


class TestStage3V41Integration(unittest.TestCase):
    def _init_v41_buffers(self, env, num_hurdles: int = 1, bar_top: float = 0.42) -> None:
        n = env.num_envs
        h = num_hurdles
        env.num_hurdles = h
        if h == 0:
            env.track.hurdle_entities = []
            env.track.hurdle_init_positions = []
        env.adaptive_height_enabled = h > 0
        env.adaptive_height_version = 4
        env.adaptive_height_cfg = {"enabled": h > 0, "version": 4, "bar_thickness_m": 0.03, "post_height_m": 0.60}
        env.bar_thickness_m = 0.03
        env.bar_depth_m = 0.025
        env.height_tracking_width_m = 0.025
        env.suppress_jump_shaping_on_high_bar = False
        env.virtual_crouch_enabled = h == 0
        env.virtual_crouch_cfg = {
            "enabled": h == 0,
            "descend_start_x": 1.50,
            "hold_start_x": 2.50,
            "hold_end_x": 6.50,
            "recover_end_x": 7.50,
            "virtual_bar_x": 5.0,
            "target_to_bar_top_offset_m": 0.14,
        }
        env.virtual_crouch_target_z = torch.full((n,), 0.28, dtype=torch.float32)
        env.fixed_virtual_crouch_target_z = None
        env.crouch_peak_excess_max = torch.zeros((n,), dtype=torch.float32)
        env.newly_crouch_peak_excess = torch.zeros((n,), dtype=torch.float32)
        if h > 0:
            env.hurdle_bar_top_z = torch.full((n, h), bar_top, dtype=torch.float32)
            env.hurdle_bar_bottom_z = torch.full((n, h), bar_top - 0.03, dtype=torch.float32)
        env.body_top_z = env.base_pos[:, 2] + 0.08
        env.prev_body_top_z = env.body_top_z.clone()
        env.body_top_vz = torch.zeros((n,), dtype=torch.float32)
        env.head_top_z = env.body_top_z.clone()
        env.back_top_z = env.base_pos[:, 2] + 0.07
        env.ep_max_x = env.base_pos[:, 0].clone()
        env.last_terminal_reason = torch.zeros((n,), dtype=torch.long)

    def test_1_fold_constant_flat_inputs_53_to_96_real_bar_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p53 = _SimpleMLPPolicy(obs_dim=53)
            ckpt_53 = os.path.join(td, "model_498.pt")
            torch.save({"model_state_dict": p53.state_dict(), "iter": 498}, ckpt_53)

            p96 = _SimpleMLPPolicy(obs_dim=96)
            opt = torch.optim.Adam(p96.parameters(), lr=5e-5)
            dummy_runner = types.SimpleNamespace(
                alg=types.SimpleNamespace(actor_critic=p96, optimizer=opt),
                current_learning_iteration=0,
            )
            out_dir = os.path.join(td, "out")
            inbox_dir = os.path.join(td, "inbox")
            expanded, rep = load_checkpoint_with_obs_expansion(
                dummy_runner,
                ckpt_53,
                device="cpu",
                reset_optimizer=True,
                output_dir=out_dir,
                audit_inbox_dir=inbox_dir,
                fold_constant_flat_inputs=True,
            )
            self.assertTrue(expanded)
            self.assertTrue(rep["fold_constant_flat_inputs"])
            self.assertLessEqual(rep["max_abs_actor_diff_rand_pad"], 1e-6)
            self.assertIsNotNone(rep["unfolded_actor_diff_reference"])
            self.assertTrue(os.path.exists(os.path.join(inbox_dir, "stage3a_v41_transfer_equivalence.json")))

            # Explicitly test virtual 42cm, real 42cm, real 46cm obs with non-[1,0,0] cols 50..52
            obs96 = torch.randn((3, 96), dtype=torch.float32)
            obs96[0, 50:53] = torch.tensor([0.15, 0.42, 1.0])
            obs96[1, 50:53] = torch.tensor([0.05, 0.42, 1.0])
            obs96[2, 50:53] = torch.tensor([0.02, 0.46, 1.0])
            obs53_flat = obs96[:, :53].clone()
            obs53_flat[:, 50] = 1.0
            obs53_flat[:, 51] = 0.0
            obs53_flat[:, 52] = 0.0
            with torch.no_grad():
                diff = torch.max(torch.abs(p96.act_inference(obs96) - p53.act_inference(obs53_flat))).item()
            self.assertLessEqual(diff, 1e-6)

    def test_2_obs96_0_1_3_hurdles_and_unified_posture_command(self) -> None:
        # 0-hurdle L0 virtual crouch (target_z=0.28 -> virtual bar_top=0.42)
        env0 = _build_hurdle_test_env(num_envs=2, num_obs=96)
        self._init_v41_buffers(env0, num_hurdles=0)
        env0.base_pos[0] = torch.tensor([4.80, 0.0, 0.28])
        env0.base_pos[1] = torch.tensor([7.20, 0.0, 0.31])  # still <= 7.50m recover_end_x
        env0._compute_observations()
        self.assertEqual(tuple(env0.obs_buf.shape), (2, 96))
        self.assertTrue(torch.isfinite(env0.obs_buf).all())
        pcmd0 = env0.compute_posture_command()
        self.assertAlmostEqual(float(pcmd0["final_target_z"][0].item()), 0.28, places=4)
        self.assertTrue(bool(pcmd0["in_crouch_window"][1].item()))  # command held until 7.50m
        self.assertAlmostEqual(float(env0.obs_buf[1, 52].item()), 1.0, places=4)

        # 1-hurdle L2 real bar 0.42m -> must match virtual 42cm final_target_z == 0.28
        env1 = _build_hurdle_test_env(num_envs=1, num_obs=96)
        self._init_v41_buffers(env1, num_hurdles=1, bar_top=0.42)
        env1.base_pos[0] = torch.tensor([4.80, 0.0, 0.28])
        env1._compute_observations()
        self.assertEqual(tuple(env1.obs_buf.shape), (1, 96))
        pcmd1 = env1.compute_posture_command()
        self.assertAlmostEqual(float(pcmd1["final_target_z"][0].item()), 0.28, places=4)

        # 3-hurdle obs96 shape & finite check
        env3 = _build_hurdle_test_env(num_envs=1, num_obs=96, hurdle_positions=[5.0, 8.5, 12.0])
        self._init_v41_buffers(env3, num_hurdles=3, bar_top=0.42)
        env3._compute_observations()
        self.assertEqual(tuple(env3.obs_buf.shape), (1, 96))
        self.assertTrue(torch.isfinite(env3.obs_buf).all())

    def test_3_v41_crouch_rewards_excess_peak_event_and_speed(self) -> None:
        self.assertIn("crouch_peak_excess", EVENT_REWARD_NAMES)
        for rname in ("crouch_height_excess", "crouch_local_excess", "crouch_speed_tracking"):
            self.assertIn(rname, REWARD_REGISTRY)
            self.assertNotIn(rname, EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=1, num_obs=96)
        self._init_v41_buffers(env, num_hurdles=0)
        env.virtual_crouch_target_z[0] = 0.26  # bar_top=0.40, ceil_bot=0.37
        env.reward_weights.update(
            {
                "crouch_height_excess": -2.5,
                "crouch_local_excess": -3.0,
                "crouch_peak_excess": -2.0,
                "crouch_speed_tracking": 3.0,
            }
        )

        # Step 1: too high (base_z=0.33 -> body_top=0.41 > 0.37-0.015=0.355) -> all 3 excess penalties fire!
        env.robot.pos[0] = torch.tensor([4.0, 0.0, 0.33])
        env.robot.vel[0] = torch.tensor([1.6, 0.0, 0.0])
        env.step(torch.zeros((1, 12)))
        _, t1 = compute_rewards(env, env.reward_weights)
        self.assertLess(float(t1["crouch_height_excess"].item()), 0.0)
        self.assertLess(float(t1["crouch_local_excess"].item()), 0.0)
        # crouch_peak_excess is EVENT_REWARD (unscaled by dt), so magnitude is large (<< -0.5)
        self.assertLess(float(t1["crouch_peak_excess"].item()), -0.5)
        self.assertGreater(float(t1["crouch_speed_tracking"].item()), 0.0)

        # Step 2: same height -> peak did not increase -> crouch_peak_excess == 0.0!
        env.step(torch.zeros((1, 12)))
        _, t2 = compute_rewards(env, env.reward_weights)
        self.assertAlmostEqual(float(t2["crouch_peak_excess"].item()), 0.0, places=6)

    def test_4_diagnose_v41_l0_curve_and_publish_dry_run(self) -> None:
        env = _MockL0Env(num_envs=4)
        trajs = {}
        for tz in (0.32, 0.26):
            row, tr = evaluate_l0_target_z(env, lambda o: torch.zeros((o.shape[0], 12)), tz, num_episodes=4, seed=35200)
            self.assertAlmostEqual(row["finish_rate"], 1.0, places=4)
            self.assertAlmostEqual(row["hold_base_z_mean"], tz + 0.005, places=3)
            trajs[tz] = tr

        with tempfile.TemporaryDirectory() as td:
            run_id = "stage3a_v41_l2_limbo_042_20261222_999999"
            inbox = os.path.join(td, "inbox")
            fake_repo = os.path.join(td, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)

            curve_png = os.path.join(inbox, "posture_tracking_curve.png")
            self.assertTrue(plot_posture_tracking_curve(trajs, curve_png, run_id))
            self.assertTrue(os.path.exists(curve_png) and os.path.getsize(curve_png) > 0)

            _atomic_write_json(os.path.join(inbox, f"{run_id}_summary.json"), {"ok": True})
            _atomic_write_json(os.path.join(inbox, "diagnose_stage3a_v41_l0.json"), {"ok": True})
            _atomic_write_json(os.path.join(inbox, "diagnose_stage3a_v41_limbo.json"), {"ok": True})
            _atomic_write_json(os.path.join(inbox, "stage3a_v41_transfer_equivalence.json"), {"ok": True})

            frames = [np.full((48, 64, 3), i * 15, dtype=np.uint8) for i in range(12)]
            kf_png = os.path.join(inbox, f"{run_id}_keyframes.png")
            self.assertTrue(save_keyframes_grid(frames, kf_png, run_id=run_id, video_fps=50, num_frames=12))
            hist_path = os.path.join(td, "training_history.json")
            with open(hist_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump([{"iteration": 1, "mean_reward": 10.0, "mean_episode_length": 150.0}], f)
            lc_png = os.path.join(inbox, f"{run_id}_learning_curve.png")
            self.assertTrue(plot_learning_curve(hist_path, lc_png, run_id, "stage3a_v41_l2_limbo_042"))
            with open(os.path.join(inbox, f"{run_id}_eval.mp4"), "wb") as f:
                f.write(b"MP4BYTES")

            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v41_l0.json",
                    "stage3a_v41_limbo.json",
                    "stage3a_v41_transfer_equivalence.json",
                    "posture_tracking_curve.png",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])


if __name__ == "__main__":
    unittest.main()
