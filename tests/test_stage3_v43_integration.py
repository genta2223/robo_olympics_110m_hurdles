"""CPU mock integration tests for Stage 3A-v4.3 (Router R0.1 directional switching, fast_under_bonus, B01-B05 & publish dry-run)."""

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
from models.expert_router import AutonomousExpertRouter  # noqa: E402
from scripts.diagnose_stage3_v43 import (  # noqa: E402
    evaluate_v43_condition,
    is_verified_ovo,
    select_best_l4_limbo,
)
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env  # noqa: E402
from tests.test_stage3_v42_integration import _ConstPolicy, _LinearCheckPolicy, _MockMixedEnv  # noqa: E402


class TestStage3V43Integration(unittest.TestCase):
    def test_1_router_r01_directional_switching_immediate_return_and_partial_reset(self) -> None:
        # Gate equivalence still <= 1e-6 with directional params
        router_eq = AutonomousExpertRouter(
            _LinearCheckPolicy(92, seed=31),
            _LinearCheckPolicy(96, seed=41),
            num_envs=2,
            device="cpu",
            dt=0.02,
            jump_to_limbo_commit_dx_m=1.80,
            jump_to_limbo_blend_time_s=0.12,
            limbo_to_jump_commit_dx_m=2.60,
            limbo_to_jump_blend_time_s=0.08,
            immediate_return_to_jump=True,
        )
        eq = router_eq.verify_gate_equivalence(device="cpu")
        self.assertTrue(eq["gate0_equivalent_1e_6"])
        self.assertTrue(eq["gate1_equivalent_1e_6"])
        self.assertTrue(eq["immediate_return_to_jump"])

        # Directional commit & blend + immediate return to jump + partial reset
        router = AutonomousExpertRouter(
            _ConstPolicy(92, 0.0),
            _ConstPolicy(96, 1.0),
            num_envs=2,
            device="cpu",
            dt=0.02,
            jump_to_limbo_commit_dx_m=1.80,
            jump_to_limbo_blend_time_s=0.12,  # 6 steps up
            limbo_to_jump_commit_dx_m=2.60,
            limbo_to_jump_blend_time_s=0.08,  # 4 steps down
            immediate_return_to_jump=True,
        )

        # At dx=2.20m (between 1.80 and 2.60): blue bar must NOT commit yet
        obs = torch.zeros((2, 96), dtype=torch.float32)
        obs[:, 50] = 2.20 / 10.0
        obs[:, 53] = 1.0
        obs[:, 52] = 1.0
        obs[:, 51] = 0.42
        router.act(obs)
        self.assertFalse(bool(router.committed[0].item()))
        self.assertEqual(float(router.gate[0].item()), 0.0)

        # At dx=1.50m: commits to LIMBO and ramps over 6 steps (0.12s)
        obs[:, 50] = 1.50 / 10.0
        for _ in range(6):
            router.act(obs)
        self.assertAlmostEqual(float(router.gate[0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(router.gate[1].item()), 1.0, places=5)

        # Target switches from blue (dx=0.10) to next red bar at dx=3.40m (> 2.60m!)
        # With immediate_return_to_jump=True, target_gate flips to 0.0 immediately and drops by 0.25/step (0.08s)
        obs_near = obs.clone()
        obs_near[:, 50] = 0.10 / 10.0
        obs_near[:, 53] = 0.10
        router.act(obs_near)

        obs_red_far = obs.clone()
        obs_red_far[:, 50] = 3.40 / 10.0
        obs_red_far[:, 53] = 1.0
        obs_red_far[:, 51] = 0.10
        router.act(obs_red_far)
        self.assertEqual(float(router.target_gate[0].item()), 0.0)
        self.assertAlmostEqual(float(router.gate[0].item()), 0.75, places=5)

        # Partial reset on env 0 only: env 0 resets to 0.0, env 1 retains 0.75
        router.reset(env_ids=torch.tensor([0], dtype=torch.long))
        self.assertEqual(float(router.gate[0].item()), 0.0)
        self.assertAlmostEqual(float(router.gate[1].item()), 0.75, places=5)

    def test_2_fast_under_bonus_event_reward_unscaled(self) -> None:
        self.assertIn("fast_under_bonus", REWARD_REGISTRY)
        self.assertIn("fast_under_bonus", EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=3, num_obs=96)
        env.dt = 0.02
        env.newly_fast_under_bonus = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
        total, terms = compute_rewards(env, {"fast_under_bonus": 2.0})
        # Event reward: NOT multiplied by dt (0.02)
        self.assertAlmostEqual(float(terms["fast_under_bonus"][0]), 2.0, places=6)
        self.assertAlmostEqual(float(terms["fast_under_bonus"][1]), 0.0, places=6)
        self.assertAlmostEqual(float(terms["fast_under_bonus"][2]), 2.0, places=6)
        self.assertTrue(torch.allclose(total, terms["fast_under_bonus"]))

    def test_3_b01_denominators_b02_three_tier_selection_b03_ovo_and_publish_dry_run(self) -> None:
        # B03 shared is_verified_ovo
        self.assertTrue(
            is_verified_ovo(
                True,
                np.array([True, False, True]),
                np.array([False, True, False]),
                np.array([False, False, False]),
                np.array([False, False, False]),
            )
        )
        self.assertFalse(
            is_verified_ovo(
                True,
                np.array([True, False, True]),
                np.array([False, True, False]),
                np.array([False, True, False]),  # bar contact invalidates O-U-O
                np.array([False, False, False]),
            )
        )

        # B01: mixed 3-hurdle [0.10, 0.42, 0.10] separates all_slots (1/3) from blue/ovo (1.0)
        env_mix = _MockMixedEnv(num_envs=4, num_hurdles=3, succeed_ovo=True)
        router = AutonomousExpertRouter(_ConstPolicy(92, 0.0), _ConstPolicy(96, 0.0), num_envs=4, device="cpu", dt=0.02)
        res = evaluate_v43_condition(env_mix, router, [0.10, 0.42, 0.10], num_episodes=4, seed=38300, router_obj=router)
        self.assertAlmostEqual(res["over_under_over_finish_rate"], 1.0, places=6)
        self.assertAlmostEqual(res["fast_ovo_finish_rate"], 1.0, places=6)
        self.assertAlmostEqual(res["fast_blue_finish_rate"], 1.0, places=6)
        self.assertAlmostEqual(res["fast_under_all_slots_rate"], round(1.0 / 3.0, 4), places=4)

        # B02: 3-tier selection (DEVELOPMENT_ONLY vs NO_FEASIBLE_MODEL vs FEASIBLE_SELECTED)
        def _mk(fu42: float, u42: float, u46: float, fall: float, bypass: float) -> dict:
            return {
                "max_fall": fall,
                "max_bypass": bypass,
                "height_averages": {
                    0.40: {"under_v4_local_rate": 0.20, "fast_under_finish_rate": 0.10, "mean_retention": 0.95},
                    0.42: {"under_v4_local_rate": u42, "fast_under_finish_rate": fu42, "mean_retention": 0.96},
                    0.44: {"under_v4_local_rate": 0.88, "fast_under_finish_rate": 0.80, "mean_retention": 0.97},
                    0.46: {"under_v4_local_rate": u46, "fast_under_finish_rate": 0.90, "mean_retention": 0.98},
                },
            }

        sel_dev = select_best_l4_limbo({
            "high_bypass_fast": _mk(0.60, 0.65, 0.95, fall=0.0, bypass=0.08),
            "clean_dev": _mk(0.45, 0.60, 0.95, fall=0.0, bypass=0.01),
        })
        self.assertEqual(sel_dev["selection_status"], "DEVELOPMENT_ONLY")
        self.assertEqual(sel_dev["selected_candidate"], "clean_dev")

        sel_none = select_best_l4_limbo({
            "falling_fast": _mk(0.70, 0.75, 0.95, fall=0.20, bypass=0.05),
            "safe_slow": _mk(0.30, 0.50, 0.92, fall=0.02, bypass=0.05),
        })
        self.assertEqual(sel_none["selection_status"], "NO_FEASIBLE_MODEL")
        self.assertEqual(sel_none["selected_candidate"], "safe_slow")

        # Strict stage3a_v43 7+1 publish whitelist dry-run
        with tempfile.TemporaryDirectory() as tmp:
            inbox = os.path.join(tmp, "inbox")
            fake_repo = os.path.join(tmp, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            run_id = "stage3a_v43_l4f_fast_under_042_20261222_040000"
            for fn in [
                f"{run_id}_summary.json",
                f"{run_id}_learning_curve.png",
                f"{run_id}_eval.mp4",
                f"{run_id}_keyframes.png",
                "diagnose_stage3a_v43_router_sweep.json",
                "diagnose_stage3a_v43_l4_mixed.json",
                "stage3a_v43_transfer_equivalence.json",
            ]:
                with open(os.path.join(inbox, fn), "w", encoding="utf-8") as f:
                    f.write("{}" if fn.endswith(".json") else "dummy")
            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v43_router_sweep.json",
                    "stage3a_v43_l4_mixed.json",
                    "stage3a_v43_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])

    def test_4_diagnose_v43_uses_auto_reset_false_and_preserves_nonzero_rates(self) -> None:
        src_path = os.path.join(REPO_ROOT, "scripts", "diagnose_stage3_v43.py")
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("auto_reset=True", src)
        self.assertIn("auto_reset=False", src)
        self.assertIn("d0_router_ablation", src)

        # Verify evaluate_v43_condition yields strictly positive goal / fast_under / fast_ovo when auto_reset=False
        env_single = _MockMixedEnv(num_envs=4, num_hurdles=1)
        res_s = evaluate_v43_condition(env_single, _ConstPolicy(96, 0.0), [0.42], num_episodes=4, seed=38100)
        self.assertGreater(res_s["goal_rate"], 0.0)
        self.assertGreater(res_s["fast_under_finish_rate"], 0.0)

        env_mix = _MockMixedEnv(num_envs=4, num_hurdles=3, succeed_ovo=True)
        router = AutonomousExpertRouter(_ConstPolicy(92, 0.0), _ConstPolicy(96, 0.0), num_envs=4, device="cpu", dt=0.02)
        res_m = evaluate_v43_condition(env_mix, router, [0.10, 0.42, 0.10], num_episodes=4, seed=38300, router_obj=router)
        self.assertGreater(res_m["goal_rate"], 0.0)
        self.assertGreater(res_m["over_under_over_finish_rate"], 0.0)
        self.assertGreater(res_m["fast_ovo_finish_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
