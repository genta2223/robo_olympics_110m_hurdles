"""CPU mock integration tests for Stage 3A-v3.1 (GatedSecondResidualActorCritic, non-saturated obs, approach_route_quality, constrained selection)."""

from __future__ import annotations

import json
import os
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

from envs.reward_functions import EVENT_REWARD_NAMES, REWARD_REGISTRY, compute_rewards  # noqa: E402
from models.residual_actor_critic import GatedSecondResidualActorCritic, ResidualActorCritic  # noqa: E402
from scripts.diagnose_stage3_v31 import select_best_v31_candidate  # noqa: E402
from scripts.eval_and_record import plot_learning_curve, save_keyframes_grid  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts  # noqa: E402
from scripts.train import install_residual_actor_critic  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env, _set_feet  # noqa: E402


class TestStage3V31Integration(unittest.TestCase):
    def test_1_gated_second_residual_frozen_teacher_zero_init_and_grad(self) -> None:
        with open(os.path.join(REPO_ROOT, "configs", "stage3a_v31_a4_gated.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        with tempfile.TemporaryDirectory() as td:
            # Build dummy v3 ResidualActorCritic teacher checkpoint (simulating model_3450.pt)
            teacher_v3 = ResidualActorCritic(num_obs=92, parent_obs_dim=84, num_actions=12)
            ckpt_path = os.path.join(td, "model_3450.pt")
            torch.save({"model_state_dict": teacher_v3.state_dict(), "iter": 3450}, ckpt_path)

            dummy_runner = types.SimpleNamespace(
                alg=types.SimpleNamespace(actor_critic=None, policy=None, optimizer=None, learning_rate=5e-5),
                current_learning_iteration=0,
            )
            dummy_env = types.SimpleNamespace(num_obs=92, num_actions=12)
            out_dir = os.path.join(td, "out")
            inbox_dir = os.path.join(td, "inbox")

            rep = install_residual_actor_critic(
                runner=dummy_runner,
                env=dummy_env,
                cfg=cfg,
                ckpt_path=ckpt_path,
                device="cpu",
                target_lr=5e-5,
                output_dir=out_dir,
                audit_inbox_dir=inbox_dir,
                run_id="stage3a_v31_a4_gated_test",
            )
            self.assertTrue(bool(rep["teacher_sha256"]))
            self.assertEqual(rep["teacher_checkpoint"], "model_3450.pt")
            self.assertLessEqual(rep["max_abs_actor_diff"], 1e-6)
            self.assertAlmostEqual(rep["initial_gate_mean"], 0.5, places=4)
            self.assertEqual(rep["teacher_trainable_params"], 0)
            self.assertTrue(os.path.exists(os.path.join(inbox_dir, "stage3a_v31_transfer_equivalence.json")))

            gated_ac: GatedSecondResidualActorCritic = dummy_runner.alg.actor_critic
            snap = dummy_runner._teacher_snapshot

            # Run backward + Adam step and verify adapter final layer gets non-zero grad while teacher stays 100% frozen
            obs92 = torch.randn((8, 92), dtype=torch.float32)
            obs92[:, 51] = 0.46
            obs92[:, 52] = 1.0
            obs92[:, 60:64] = 0.05 / 0.15
            mu = gated_ac.act_inference(obs92)
            loss = ((mu - 1.0) ** 2).mean()
            dummy_runner.alg.optimizer.zero_grad()
            loss.backward()

            adapter_last = gated_ac.adapter_net[-1]
            self.assertIsNotNone(adapter_last.weight.grad)
            self.assertGreater(float(adapter_last.weight.grad.abs().sum().item()), 0.0)
            for p in gated_ac.teacher.parameters():
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)

            dummy_runner.alg.optimizer.step()
            self.assertEqual(gated_ac.count_teacher_param_changes(snap), 0)

    def test_2_adapter_obs_non_saturation_at_high_bars(self) -> None:
        ac_abs = GatedSecondResidualActorCritic(num_obs=92, adapter_sole_z_mode="absolute_unclipped")
        ac_orig = GatedSecondResidualActorCritic(num_obs=92, adapter_sole_z_mode="original_v3")

        # At bar_top = 0.42m, sole_z in [0.00, 0.10, 0.20, 0.30] must NOT saturate to -1.0 in absolute_unclipped
        obs_soles = torch.zeros((4, 92), dtype=torch.float32)
        obs_soles[:, 51] = 0.42
        obs_soles[:, 52] = 1.0
        for i, sz in enumerate([0.00, 0.10, 0.20, 0.30]):
            obs_soles[i, 60:64] = sz / 0.15

        a_abs = ac_abs.build_adapter_obs(obs_soles)
        a_orig = ac_orig.build_adapter_obs(obs_soles)
        # In original_v3, sole_z=0.00..0.20 all saturate to -1.0 at h=0.42m
        self.assertTrue(torch.allclose(a_orig[:3, 60], torch.full((3,), -1.0)))
        # In absolute_unclipped, all 4 sole heights remain strictly distinct and > -1.0
        vals = [round(float(a_abs[i, 60].item()), 4) for i in range(4)]
        self.assertEqual(len(set(vals)), 4)
        self.assertTrue(all(v > -0.99 for v in vals))

        # Heights 0.42, 0.46, 0.50, 0.55 must remain strictly distinct in col 84
        obs_h = torch.zeros((4, 92), dtype=torch.float32)
        obs_h[:, 52] = 1.0
        for i, h in enumerate([0.42, 0.46, 0.50, 0.55]):
            obs_h[i, 51] = h
        ah_out = ac_abs.build_adapter_obs(obs_h)
        h_vals = [round(float(ah_out[i, 84].item()), 4) for i in range(4)]
        self.assertEqual(len(set(h_vals)), 4)
        self.assertTrue(h_vals[0] < h_vals[1] < h_vals[2] < h_vals[3])

    def test_3_approach_route_quality_event_reward_and_anti_loitering(self) -> None:
        self.assertIn("approach_route_quality", EVENT_REWARD_NAMES)
        self.assertIn("approach_route_quality", REWARD_REGISTRY)

        env = _build_hurdle_test_env(num_envs=1, num_obs=92)
        env.adaptive_height_enabled = True
        env.adaptive_height_version = 3
        env.adaptive_height_cfg = {"enabled": True, "version": 3, "bar_thickness_m": 0.03, "post_height_m": 0.60}
        env.bar_thickness_m = 0.03
        env.suppress_jump_shaping_on_high_bar = False
        env.hurdle_bar_top_z = torch.full((1, 1), 0.48, dtype=torch.float32)
        env.hurdle_bar_bottom_z = torch.full((1, 1), 0.45, dtype=torch.float32)
        env.hurdle_over_cleared = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_under_cleared = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_indeterminate_cleared = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_cross_base_z = torch.full((1, 1), float("nan"), dtype=torch.float32)
        env.hurdle_cross_vx = torch.zeros((1, 1), dtype=torch.float32)
        env.last_base_pos_z = env.base_pos[:, 2].clone()
        env.body_top_z = env.base_pos[:, 2] + 0.08
        env.prev_body_top_z = env.body_top_z.clone()
        env.body_top_vz = torch.zeros((1,), dtype=torch.float32)
        env.head_top_z = env.body_top_z.clone()
        env.back_top_z = env.base_pos[:, 2] + 0.07
        env.ep_max_x = torch.tensor([3.80], dtype=torch.float32)
        env.hurdle_physical_bar_contact = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_physical_post_contact = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_legacy_contacted = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_first_contact_link = torch.zeros((1, 1), dtype=torch.long)
        env.hurdle_entry_vx_sum = torch.zeros((1, 1), dtype=torch.float32)
        env.hurdle_entry_vx_cnt = torch.zeros((1, 1), dtype=torch.long)
        env.hurdle_cross_vx_sum = torch.zeros((1, 1), dtype=torch.float32)
        env.hurdle_cross_vx_cnt = torch.zeros((1, 1), dtype=torch.long)
        env.hurdle_under_overlap_seen = torch.zeros((1, 1), dtype=torch.bool)
        env.hurdle_under_overlap_clean = torch.ones((1, 1), dtype=torch.bool)
        env.newly_limbo_speed_bonus = torch.zeros((1,), dtype=torch.float32)
        env.newly_route_quality_progress = torch.zeros((1,), dtype=torch.float32)
        env.newly_approach_route_quality = torch.zeros((1,), dtype=torch.float32)
        env.newly_passage_speed_bonus = torch.zeros((1,), dtype=torch.float32)
        env.newly_recovery_bonus = torch.zeros((1,), dtype=torch.float32)
        env.last_terminal_reason = torch.zeros((1,), dtype=torch.long)
        env.reward_weights["approach_route_quality"] = 4.0

        # Forward step into dx=1.05m (x=3.95, delta=0.15 clamped to 0.06) at vx=1.4m/s -> positive & NOT scaled by dt
        env.robot.pos[0] = torch.tensor([3.95, 0.0, 0.30])
        env.robot.vel[0] = torch.tensor([1.4, 0.0, 0.0])
        _set_feet(env, [(4.05, 0.12, 0.02), (4.05, -0.12, 0.02), (3.85, 0.12, 0.02), (3.85, -0.12, 0.02)])
        env.step(torch.zeros((1, 12)))
        _, terms_fwd = compute_rewards(env, env.reward_weights)
        val_fwd = float(terms_fwd["approach_route_quality"].item())
        self.assertGreater(val_fwd, 0.05)  # would be ~0.002 if erroneously multiplied by dt=0.02

        # Loitering at same X -> strictly 0.0
        env.step(torch.zeros((1, 12)))
        _, terms_stay = compute_rewards(env, env.reward_weights)
        self.assertAlmostEqual(float(terms_stay["approach_route_quality"].item()), 0.0, places=6)

    def test_4_constrained_selection_and_media_helpers(self) -> None:
        def _mk_row(h: float, goal: float, under: float, fall: float = 0.0, ret: float | None = None):
            return {
                "heights_m": [h],
                "num_episodes": 100,
                "goal_rate": goal,
                "under_rate": under,
                "median_successful_under_speed_retention": ret,
                "exclusive_terminal_rates": {"physical_fall": fall, "bypass": 0.0},
            }

        # Case A: all candidates have 0 blue under -> NO_FEASIBLE_LIMBO_MODEL
        cands_none = {
            "teacher_3450": {
                "single_hurdle_sweep": [_mk_row(0.10, 1.0, 0.0), _mk_row(0.42, 0.0, 0.0), _mk_row(0.44, 0.0, 0.0), _mk_row(0.46, 0.0, 0.0)],
                "red_010_x3": _mk_row(0.10, 0.86, 0.0),
            }
        }
        sel_none = select_best_v31_candidate(cands_none)
        self.assertEqual(sel_none["selection_status"], "NO_FEASIBLE_LIMBO_MODEL")
        self.assertIsNone(sel_none["selected_candidate"])

        # Case B: A4 passes all constraints and beats A0
        cands_ok = {
            "A0_final": {
                "single_hurdle_sweep": [_mk_row(0.10, 0.98, 0.0), _mk_row(0.42, 0.10, 0.10, ret=0.80), _mk_row(0.44, 0.20, 0.20, ret=0.85), _mk_row(0.46, 0.30, 0.30, ret=0.88)],
                "red_010_x3": _mk_row(0.10, 0.80, 0.0),
            },
            "A4_model_3490.pt": {
                "single_hurdle_sweep": [_mk_row(0.10, 0.99, 0.0), _mk_row(0.42, 0.45, 0.45, ret=0.92), _mk_row(0.44, 0.65, 0.65, ret=0.94), _mk_row(0.46, 0.80, 0.80, ret=0.95)],
                "red_010_x3": _mk_row(0.10, 0.85, 0.0),
            },
        }
        sel_ok = select_best_v31_candidate(cands_ok)
        self.assertEqual(sel_ok["selection_status"], "FEASIBLE_SELECTED")
        self.assertEqual(sel_ok["selected_candidate"], "A4_model_3490.pt")

        # Real PNG generation & v3.1 bundle whitelist
        with tempfile.TemporaryDirectory() as td:
            frames = [np.full((48, 64, 3), i * 15, dtype=np.uint8) for i in range(12)]
            run_id = "stage3a_v31_a4_gated_20261221_999999"
            kf_png = os.path.join(td, f"{run_id}_keyframes.png")
            self.assertTrue(save_keyframes_grid(frames, kf_png, run_id=run_id, video_fps=50, num_frames=12))

            hist_path = os.path.join(td, "training_history.json")
            with open(hist_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump([{"iteration": 1, "mean_reward": 5.0, "mean_episode_length": 100.0}], f)
            lc_png = os.path.join(td, f"{run_id}_learning_curve.png")
            self.assertTrue(plot_learning_curve(hist_path, lc_png, run_id, "stage3a_v31_a4_gated"))

            for fname in [
                f"{run_id}_summary.json",
                "diagnose_stage3a_v31_d0.json",
                "diagnose_stage3a_v31_compare.json",
                "stage3a_v31_transfer_equivalence.json",
                f"{run_id}_eval.mp4",
            ]:
                with open(os.path.join(td, fname), "wb") as f:
                    f.write(b"{}" if fname.endswith(".json") else b"MP4")

            arts = collect_run_artifacts(run_id=run_id, inbox_dir=td, runs_dir=None, repo_dir=td)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v31_d0.json",
                    "stage3a_v31_compare.json",
                    "stage3a_v31_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )


if __name__ == "__main__":
    unittest.main()
