"""CPU mock integration smoke tests for Stage 3A-v3 (no Genesis/GPU required)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
import yaml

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

from envs.hurdle_env import CONTACT_LINK_NAMES, TERMINAL_REASON_NAMES  # noqa: E402
from envs.reward_functions import REWARD_REGISTRY  # noqa: E402
from models.residual_actor_critic import ResidualActorCritic  # noqa: E402
from scripts.diagnose_stage3_v3 import (  # noqa: E402
    HEIGHT_SEED_OFFSETS,
    _atomic_write_json,
    build_v2_obs_from_v3,
    decode_terminal_reason,
    evaluate_condition,
)
from scripts.eval_and_record import plot_learning_curve, save_keyframes_grid  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from scripts.train import install_residual_actor_critic  # noqa: E402


class _MockEvalEnv:
    """Deterministic multi-env CPU mock exercising all terminal & contact codes for evaluate_condition."""

    def __init__(self, num_envs: int = 12, num_hurdles: int = 1, max_steps: int = 5) -> None:
        self.num_envs = num_envs
        self.num_hurdles = num_hurdles
        self.num_obs = 92
        self.num_actions = 12
        self.device = torch.device("cpu")
        self.dt = 0.02
        self.max_episode_length = max_steps
        self.fixed_adaptive_heights = [0.42]
        self._step_i = 0

    def reset(self):
        n, h = self.num_envs, self.num_hurdles
        self._step_i = 0
        self.base_pos = torch.zeros((n, 3), dtype=torch.float32)
        self.hurdle_initial_x = torch.full((n, h), 5.0, dtype=torch.float32)
        self.hurdle_bar_bottom_z = torch.full((n, h), float(self.fixed_adaptive_heights[0]) - 0.03, dtype=torch.float32)
        self.body_top_z = torch.full((n,), 0.34, dtype=torch.float32)
        self.episode_length_buf = torch.zeros((n,), dtype=torch.long)
        self.finished_buf = torch.zeros((n,), dtype=torch.bool)
        self.last_terminal_reason = torch.zeros((n,), dtype=torch.long)
        self.hurdle_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_over_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_under_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_indeterminate_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_physical_bar_contact = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_physical_post_contact = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_legacy_contacted = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_first_contact_link = torch.zeros((n, h), dtype=torch.long)
        self.hurdle_entry_vx_sum = torch.zeros((n, h), dtype=torch.float32)
        self.hurdle_entry_vx_cnt = torch.zeros((n, h), dtype=torch.long)
        self.hurdle_cross_vx_sum = torch.zeros((n, h), dtype=torch.float32)
        self.hurdle_cross_vx_cnt = torch.zeros((n, h), dtype=torch.long)
        obs = torch.zeros((n, self.num_obs), dtype=torch.float32)
        obs[:, 51] = float(self.fixed_adaptive_heights[0])
        obs[:, 52] = 1.0
        return obs, {}

    def step(self, actions: torch.Tensor):
        self._step_i += 1
        n = self.num_envs
        self.episode_length_buf += 1
        dones = torch.zeros((n,), dtype=torch.bool)
        extras = {}

        if self._step_i == 1:
            # Envs 0..9 reach hurdle (x = 4.9 -> dx = 0.1 <= 0.80); Envs 10..11 stay unreached (x = 1.0)
            self.base_pos[:10, 0] = 4.9
            self.base_pos[10:, 0] = 1.0
        elif self._step_i == 2:
            # Assign all 11 exclusive terminal codes across envs 0..10 and extra goal on env 11
            # Env 0: goal (1) + under_clear + entry_vx=1.50, cross_vx=1.35 -> retention=0.90
            self.finished_buf[0] = True
            self.hurdle_cleared[0, 0] = True
            self.hurdle_under_cleared[0, 0] = True
            self.hurdle_entry_vx_sum[0, 0] = 3.0
            self.hurdle_entry_vx_cnt[0, 0] = 2
            self.hurdle_cross_vx_sum[0, 0] = 2.7
            self.hurdle_cross_vx_cnt[0, 0] = 2
            self.last_terminal_reason[0] = 1

            # Env 1: physical_fall (2)
            self.last_terminal_reason[1] = 2

            # Env 2: bar_contact (3), head_proxy (1), phys=1 & legacy=1
            self.hurdle_physical_bar_contact[2, 0] = True
            self.hurdle_legacy_contacted[2, 0] = True
            self.hurdle_first_contact_link[2, 0] = 1
            self.last_terminal_reason[2] = 3

            # Env 3: post_contact (4), post_proxy (5), phys=1 & legacy=0
            self.hurdle_physical_post_contact[3, 0] = True
            self.hurdle_first_contact_link[3, 0] = 5
            self.last_terminal_reason[3] = 4

            # Env 4: bypass (5), phys=0 & legacy=1
            self.hurdle_legacy_contacted[4, 0] = True
            self.last_terminal_reason[4] = 5

            # Env 5: stall (6)
            self.last_terminal_reason[5] = 6
            # Env 6: timeout (7)
            self.last_terminal_reason[6] = 7
            # Env 7: missed_crossing (8)
            self.last_terminal_reason[7] = 8
            # Env 8: invalid_finish (9)
            self.last_terminal_reason[8] = 9
            # Env 9: out_of_lane (10)
            self.last_terminal_reason[9] = 10
            # Env 10: other (11) (UNREACHED -> must NOT enter confusion matrix)
            self.last_terminal_reason[10] = 11
            # Env 11: goal (1) with low entry_vx=1.00 (<1.30 -> excluded from successful_under_speed_retention)
            self.finished_buf[11] = True
            self.hurdle_cleared[11, 0] = True
            self.hurdle_under_cleared[11, 0] = True
            self.hurdle_entry_vx_sum[11, 0] = 1.0
            self.hurdle_entry_vx_cnt[11, 0] = 1
            self.hurdle_cross_vx_sum[11, 0] = 0.9
            self.hurdle_cross_vx_cnt[11, 0] = 1
            self.last_terminal_reason[11] = 1

            dones[:] = True
            extras["terminal_reason"] = self.last_terminal_reason.clone()

        obs = torch.zeros((n, self.num_obs), dtype=torch.float32)
        obs[:, 51] = float(self.fixed_adaptive_heights[0])
        obs[:, 52] = 1.0
        return obs, torch.zeros((n,)), dones, extras


class TestStage3V3Integration(unittest.TestCase):
    def test_1_p1_yaml_rewards_pd_and_effective_keys(self) -> None:
        cfg_path = os.path.join(REPO_ROOT, "configs", "stage3a_v3_p1_single_limbo.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # Every reward weight (including 0.0) must be registered
        rw = cfg["reward_weights"]
        unknown = [k for k in rw.keys() if k not in REWARD_REGISTRY]
        self.assertEqual(unknown, [])

        # Control gains must match parent V7-E1_3409 exactly
        self.assertAlmostEqual(float(cfg["env"]["action_scale"]), 0.25, places=6)
        self.assertAlmostEqual(float(cfg["env"]["kp"]), 25.0, places=6)
        self.assertAlmostEqual(float(cfg["env"]["kv"]), 0.60, places=6)

        # Effective YAML keys (no dead/ignored aliases)
        self.assertAlmostEqual(float(cfg["track"]["lane_width_m"]), 1.80, places=6)
        self.assertAlmostEqual(float(cfg["env"]["out_of_lane_grace_s"]), 0.20, places=6)
        self.assertAlmostEqual(float(cfg["env"]["foot_radius"]), 0.022, places=6)
        self.assertAlmostEqual(float(cfg["env"]["termination_roll_deg"]), 45.0, places=6)
        self.assertAlmostEqual(float(cfg["env"]["termination_pitch_deg"]), 50.0, places=6)
        self.assertAlmostEqual(float(cfg["eval"]["eval_init_y_range"]), 0.10, places=6)
        self.assertAlmostEqual(float(cfg["eval"]["eval_init_yaw_deg"]), 5.0, places=6)
        self.assertAlmostEqual(float(cfg["eval"]["eval_init_dof_noise"]), 0.02, places=6)
        self.assertEqual(cfg["eval"]["camera_res"], [640, 480])
        self.assertEqual(int(cfg["eval"]["record_max_steps"]), 605)
        self.assertEqual(cfg["ppo"]["policy_hidden_dims"], [512, 256, 128])

    def test_2_parent_and_v2_obs_reconstruction_grid_equivalence(self) -> None:
        ac = ResidualActorCritic(num_obs=92, parent_obs_dim=84, num_actions=12, parent_ref_height_m=0.10)
        heights = [0.10, 0.14, 0.30, 0.36, 0.42]
        sole_zs = [0.00, 0.08, 0.22, 0.35]

        for h in heights:
            for sz in sole_zs:
                obs92 = torch.zeros((1, 92), dtype=torch.float32)
                obs92[0, 51] = h
                obs92[0, 52] = 1.0
                obs92[0, 60:64] = sz / 0.15
                obs92[0, 84] = max(-1.5, min(1.5, (h - 0.20) / 0.15))

                # Independent 10cm-reference parent obs
                expected_p84 = obs92[:, :84].clone()
                expected_p84[0, 51] = 0.10
                expected_p84[0, 60:64] = max(-1.0, min(1.0, (sz - 0.10) / 0.15))
                got_p84 = ac.build_parent_obs(obs92)
                self.assertTrue(torch.allclose(got_p84, expected_p84, atol=1e-6))

                # Residual obs uses actual bar height clamped to [-1, 1]
                expected_r92 = obs92.clone()
                expected_r92[0, 60:64] = max(-1.0, min(1.0, (sz - h) / 0.15))
                got_r92 = ac.build_residual_obs(obs92)
                self.assertTrue(torch.allclose(got_r92, expected_r92, atol=1e-6))

                # Stage 3A-v2 88-dim obs reconstruction
                got_v2 = build_v2_obs_from_v3(obs92, ref_height_m=0.10)
                self.assertEqual(tuple(got_v2.shape), (1, 88))
                self.assertTrue(torch.allclose(got_v2[:, :84], expected_p84, atol=1e-6))

    def test_3_evaluate_condition_exclusive_terminals_confusion_and_speed_retention(self) -> None:
        ac = ResidualActorCritic(num_obs=92, parent_obs_dim=84, num_actions=12)
        ac.eval()
        env = _MockEvalEnv(num_envs=12, num_hurdles=1, max_steps=5)

        res = evaluate_condition(env, ac.act_inference, [0.42], num_episodes=12, seed=31200 + HEIGHT_SEED_OFFSETS[0.42])

        # Strict exclusive terminal accounting: sum == 12, all 11 codes present
        self.assertEqual(sum(res["exclusive_terminal_counts"].values()), 12)
        self.assertEqual(res["exclusive_terminal_counts"]["goal"], 2)
        for code in range(2, len(TERMINAL_REASON_NAMES)):
            self.assertEqual(res["exclusive_terminal_counts"][decode_terminal_reason(code)], 1)

        # Confusion matrix strictly over REACHED hurdles (10 reached, 2 unreached excluded)
        self.assertEqual(res["reached_hurdle_count"], 10)
        self.assertEqual(res["unreached_hurdle_count"], 2)
        cm = res["contact_confusion_matrix"]
        self.assertEqual(sum(cm.values()), 10)
        self.assertEqual(cm["phys_1_legacy_1"], 1)
        self.assertEqual(cm["phys_1_legacy_0"], 1)
        self.assertEqual(cm["phys_0_legacy_1"], 1)
        self.assertEqual(cm["phys_0_legacy_0"], 7)

        # Contact link proxy names match CONTACT_LINK_NAMES
        self.assertEqual(res["first_contact_link_counts"]["head_proxy"], 1)
        self.assertEqual(res["first_contact_link_counts"]["post_proxy"], 1)

        # Successful under speed retention includes ONLY env 0 (entry_vx=1.50 >= 1.30), excludes env 11 (1.00 < 1.30)
        self.assertEqual(res["successful_under_speed_sample_count"], 1)
        self.assertAlmostEqual(res["median_successful_under_speed_retention"], 0.9, places=4)
        self.assertAlmostEqual(res["mean_successful_under_cross_vx"], 1.35, places=4)

        # Strict JSON serialization with allow_nan=False
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "eval_out.json")
            _atomic_write_json(jpath, res)
            loaded = json.load(open(jpath, encoding="utf-8"))
            self.assertEqual(loaded["num_episodes"], 12)

    def test_4_keyframes_and_learning_curve_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            frames = [np.full((64, 96, 3), i * 20, dtype=np.uint8) for i in range(12)]
            kf_png = os.path.join(td, "test_keyframes.png")
            ok_kf = save_keyframes_grid(frames, kf_png, run_id="stage3a_v3_test", video_fps=50, num_frames=12)
            self.assertTrue(ok_kf)
            self.assertTrue(os.path.exists(kf_png) and os.path.getsize(kf_png) > 0)

            hist_path = os.path.join(td, "training_history.json")
            with open(hist_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(
                    [
                        {"iteration": 1, "mean_reward": 10.0, "mean_episode_length": 120.0},
                        {"iteration": 10, "mean_reward": 25.5, "mean_episode_length": 210.0},
                    ],
                    f,
                )
            lc_png = os.path.join(td, "test_learning_curve.png")
            ok_lc = plot_learning_curve(hist_path, lc_png, "stage3a_v3_test", "stage3a_v3_p1_single_limbo")
            self.assertTrue(ok_lc)
            self.assertTrue(os.path.exists(lc_png) and os.path.getsize(lc_png) > 0)

    def test_5_transfer_json_sha_and_publish_bundle_dry_run(self) -> None:
        with open(os.path.join(REPO_ROOT, "configs", "stage3a_v3_p1_single_limbo.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        with tempfile.TemporaryDirectory() as td:
            # 5a. Verify install_residual_actor_critic writes non-empty parent_checkpoint_sha256
            ref_ac = ResidualActorCritic(num_obs=92, parent_obs_dim=84, num_actions=12)
            parent_sd = {f"actor.{k}": v.clone() for k, v in ref_ac.parent_actor.state_dict().items()}
            parent_sd["std"] = torch.full((12,), 0.35, dtype=torch.float32)
            parent_ckpt = os.path.join(td, "model_3409.pt")
            torch.save({"model_state_dict": parent_sd, "iter": 3409}, parent_ckpt)

            dummy_runner = types.SimpleNamespace(
                alg=types.SimpleNamespace(actor_critic=None, policy=None, optimizer=None, learning_rate=1e-4),
                current_learning_iteration=0,
            )
            dummy_env = types.SimpleNamespace(num_obs=92, num_actions=12)
            out_dir = os.path.join(td, "run_out")
            inbox_dir = os.path.join(td, "inbox")
            rep = install_residual_actor_critic(
                runner=dummy_runner,
                env=dummy_env,
                cfg=cfg,
                ckpt_path=parent_ckpt,
                device="cpu",
                target_lr=1e-4,
                output_dir=out_dir,
                audit_inbox_dir=inbox_dir,
            )
            self.assertTrue(bool(rep["parent_checkpoint_sha256"]))
            self.assertEqual(rep["parent_checkpoint"], "model_3409.pt")
            self.assertTrue(rep["actor_equivalent_1e_6"])
            self.assertTrue(rep["parent_obs_recon_equivalent_1e_6"])
            self.assertTrue(rep["parent_frozen"])

            # 5b. Verify Stage 3A-v3 bundle whitelist & dry_run does NOT copy into repo reports/audit_logs
            run_id = "stage3a_v3_p1_single_limbo_20261221_999999"
            fake_repo = os.path.join(td, "repo")
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            for fname in [
                f"{run_id}_summary.json",
                "diagnose_stage3a_v3_p0.json",
                "diagnose_stage3a_v3_p1.json",
                f"{run_id}_learning_curve.png",
                f"{run_id}_keyframes.png",
                f"{run_id}_eval.mp4",
            ]:
                with open(os.path.join(inbox_dir, fname), "wb") as f:
                    f.write(b"{}" if fname.endswith(".json") else b"PNG_OR_MP4_BYTES")

            artifacts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox_dir, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(artifacts.keys()),
                {
                    "summary.json",
                    "stage3a_v3_p0.json",
                    "stage3a_v3_p1.json",
                    "stage3a_v3_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, artifacts, remote="origin", dry_run=True)
            # dry_run must NOT copy any file into fake_repo/reports/audit_logs
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])


if __name__ == "__main__":
    unittest.main()
