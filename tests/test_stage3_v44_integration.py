"""CPU mock integration tests for Stage 3A-v4.4 (speed recovery rewards, R0.2 delayed-return sweep, speed breakdown, HUD overlay)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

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
from scripts.diagnose_stage3_v43 import build_router_from_preset  # noqa: E402
from scripts.diagnose_stage3_v44 import (  # noqa: E402
    ROUTER_R02_DELAYED_PRESETS,
    classify_speed_failures,
    draw_hud_overlay,
    select_best_l5_limbo,
)
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env  # noqa: E402
from tests.test_stage3_v42_integration import _ConstPolicy  # noqa: E402


class TestStage3V44Integration(unittest.TestCase):
    def test_1_v44_speed_floor_and_speed_deficit_rewards(self) -> None:
        self.assertIn("v44_speed_deficit", REWARD_REGISTRY)
        self.assertNotIn("v44_speed_deficit", EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=3, num_obs=96)
        env.dt = 0.02
        env.adaptive_height_enabled = True
        env.adaptive_height_version = 4
        env.num_hurdles = 1
        env.hurdle_bar_top_z = torch.full((3, 1), 0.42, dtype=torch.float32)
        env.hurdle_bar_bottom_z = torch.full((3, 1), 0.39, dtype=torch.float32)
        env.hurdle_initial_x = torch.full((3, 1), 5.0, dtype=torch.float32)
        env.base_pos = torch.tensor([
            [4.5, 0.0, 0.33],  # in crouch window, z far from target
            [4.5, 0.0, 0.28],  # in crouch window, z will be set to exact target_z
            [1.0, 0.0, 0.32],  # outside crouch window
        ], dtype=torch.float32)
        env.base_pos[1, 2] = env.compute_posture_command()["current_target_z"][1]
        env.world_lin_vel = torch.tensor([
            [1.60, 0.0, 0.0],
            [1.60, 0.0, 0.0],
            [1.60, 0.0, 0.0],
        ], dtype=torch.float32)

        # Floor = 0.0 vs Floor = 0.50 on env 0 (z off-target while vx=1.60)
        env.v44_speed_floor = 0.0
        _, t0 = compute_rewards(env, {"crouch_speed_tracking": 3.0})
        env.v44_speed_floor = 0.50
        _, t5 = compute_rewards(env, {"crouch_speed_tracking": 3.0})
        self.assertGreater(float(t5["crouch_speed_tracking"][0]), float(t0["crouch_speed_tracking"][0]))
        self.assertAlmostEqual(float(t5["crouch_speed_tracking"][1]), float(t0["crouch_speed_tracking"][1]), places=5)
        self.assertAlmostEqual(float(t5["crouch_speed_tracking"][2]), 0.0, places=6)

        # v44_speed_deficit: passage (1.0x), approach (0.5x), outside (0.0x), scaled by dt
        env.v44_enabled = True
        env.v44_target_speed_mps = 1.48
        env.world_lin_vel[:, 0] = torch.tensor([1.28, 1.28, 1.28], dtype=torch.float32)  # deficit = (1.48-1.28)/0.20 = 1.0 -> smooth_l1 = 0.5
        env.v44_passage_mask = torch.tensor([True, False, False])
        env.v44_approach_mask = torch.tensor([False, True, False])
        _, tv = compute_rewards(env, {"v44_speed_deficit": -4.0})
        # Env 0: 0.5 * 1.0 * (-4.0) * 0.02 = -0.04
        # Env 1: 0.5 * 0.5 * (-4.0) * 0.02 = -0.02
        # Env 2: 0.0
        self.assertAlmostEqual(float(tv["v44_speed_deficit"][0]), -0.04, places=6)
        self.assertAlmostEqual(float(tv["v44_speed_deficit"][1]), -0.02, places=6)
        self.assertAlmostEqual(float(tv["v44_speed_deficit"][2]), 0.0, places=6)

    def test_2_r02_delayed_presets_speed_breakdown_selection_and_publish_dry_run(self) -> None:
        self.assertEqual(len(ROUTER_R02_DELAYED_PRESETS), 8)
        # Verify T3 (1.20m / 0.12s) delays limbo->jump return until dx <= 1.20m, whereas T0 (1.80m) commits at dx=1.50m
        t0 = build_router_from_preset(_ConstPolicy(92, 0.0), _ConstPolicy(96, 1.0), ROUTER_R02_DELAYED_PRESETS[0], 1, "cpu")
        t3 = build_router_from_preset(_ConstPolicy(92, 0.0), _ConstPolicy(96, 1.0), ROUTER_R02_DELAYED_PRESETS[3], 1, "cpu")
        t5 = build_router_from_preset(_ConstPolicy(92, 0.0), _ConstPolicy(96, 1.0), ROUTER_R02_DELAYED_PRESETS[5], 1, "cpu")

        # Put all three routers in LIMBO (gate=1.0, unlocked after passing blue bar)
        for r in (t0, t3, t5):
            r.gate[:] = 1.0
            r.target_gate[:] = 1.0
            r.committed[:] = False
            r.prev_dx[:] = 10.0

        # Red bar at dx = 1.50m: T0 and T5 commit to JUMP, T3 stays LIMBO (1.50 > 1.20)
        obs = torch.zeros((1, 96), dtype=torch.float32)
        obs[:, 50] = 1.50 / 10.0
        obs[:, 53] = 1.0
        obs[:, 52] = 1.0
        obs[:, 51] = 0.10
        t0.act(obs)
        t3.act(obs)
        t5.act(obs)
        self.assertEqual(float(t0.target_gate[0].item()), 0.0)
        self.assertEqual(float(t3.target_gate[0].item()), 1.0)
        self.assertEqual(float(t5.target_gate[0].item()), 0.0)
        # T5 (blend=0.20s, step=0.10) drops slower than T0 (blend=0.12s, step=1/6)
        self.assertGreater(float(t5.gate[0].item()), float(t0.gate[0].item()))

        # Exclusive speed-failure breakdown sum == clean_under_goal_count
        goal = np.array([True, True, True, True, True, False])
        under = np.array([True, True, True, True, True, True])
        no_c = np.array([True, True, True, True, True, True])
        ev = np.array([1.50, 1.20, 1.45, 1.70, np.nan, 1.50])
        cv = np.array([1.45, 1.45, 1.35, 1.45, 1.45, 1.45])
        bd = classify_speed_failures(goal, under, no_c, ev, cv)
        self.assertEqual(bd["clean_under_goal_count"], 5)
        self.assertEqual(sum(bd["counts"].values()), 5)
        self.assertEqual(bd["counts"]["FAST_PASS"], 1)
        self.assertEqual(bd["counts"]["ENTRY_BELOW_130"], 1)
        self.assertEqual(bd["counts"]["CROSS_BELOW_140"], 1)
        self.assertEqual(bd["counts"]["RET_BELOW_090"], 1)
        self.assertEqual(bd["counts"]["NONFINITE"], 1)
        self.assertIsNotNone(bd["quantiles"]["cross_vx"]["p50"])

        # Strict auto_reset=False check in diagnose_stage3_v44.py
        with open(os.path.join(REPO_ROOT, "scripts", "diagnose_stage3_v44.py"), "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("auto_reset=True", src)

        # L5 selection prioritizes u42 >= 0.85 & max fast_under_42
        def _mk(u42: float, fu42: float) -> dict:
            return {
                "max_fall": 0.0,
                "max_bypass": 0.01,
                "height_averages": {
                    0.40: {"under_v4_local_rate": 0.40, "fast_under_finish_rate": 0.20, "mean_retention": 0.95},
                    0.42: {"under_v4_local_rate": u42, "fast_under_finish_rate": fu42, "mean_retention": 0.96},
                    0.44: {"under_v4_local_rate": 0.95, "fast_under_finish_rate": 0.85, "mean_retention": 0.97},
                    0.46: {"under_v4_local_rate": 0.98, "fast_under_finish_rate": 0.92, "mean_retention": 0.98},
                },
            }

        sel = select_best_l5_limbo({"L5C": _mk(0.90, 0.35), "L5V": _mk(0.88, 0.58), "LOW_U42": _mk(0.75, 0.70)})
        self.assertEqual(sel["selection_status"], "DEVELOPMENT_ONLY")
        self.assertEqual(sel["selected_candidate"], "L5V")

        # Strict stage3a_v44 7+1 publish whitelist dry-run
        with tempfile.TemporaryDirectory() as tmp:
            inbox = os.path.join(tmp, "inbox")
            fake_repo = os.path.join(tmp, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            run_id = "stage3a_v44_l5v_20261222_160000"
            for fn in [
                f"{run_id}_summary.json",
                f"{run_id}_learning_curve.png",
                f"{run_id}_eval.mp4",
                f"{run_id}_keyframes.png",
                "diagnose_stage3a_v44_d0_r02.json",
                "diagnose_stage3a_v44_l5_mixed.json",
                "stage3a_v44_transfer_equivalence.json",
            ]:
                with open(os.path.join(inbox, fn), "w", encoding="utf-8") as f:
                    f.write("{}" if fn.endswith(".json") else "dummy")
            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v44_d0_r02.json",
                    "stage3a_v44_l5_mixed.json",
                    "stage3a_v44_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])

    def test_3_hud_overlay_draws_on_640x480_rgb_frame(self) -> None:
        base_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        out_jump = draw_hud_overlay(base_frame, time_s=4.32, dist_m=7.4, vel_mps=1.62, gate_val=0.0, passed_count=1, total_hurdles=3)
        out_limbo = draw_hud_overlay(base_frame, time_s=6.88, dist_m=10.2, vel_mps=1.54, gate_val=1.0, passed_count=2, total_hurdles=3)
        for out in (out_jump, out_limbo):
            self.assertEqual(out.shape, (480, 640, 3))
            self.assertEqual(out.dtype, np.uint8)
            # Top-right corner was modified by the HUD box, bottom-left remains untouched
            self.assertFalse(np.array_equal(out[:120, 440:, :], base_frame[:120, 440:, :]))
            self.assertTrue(np.array_equal(out[300:, :200, :], base_frame[300:, :200, :]))
        # JUMP (red) vs LIMBO (blue) produce distinct rendered frames
        self.assertFalse(np.array_equal(out_jump, out_limbo))


if __name__ == "__main__":
    unittest.main()
