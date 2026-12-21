"""CPU mock integration tests for Stage 3A-v4.2 (local/predicted margin deficit rewards, AutonomousExpertRouter R0, L3 selection & publish dry-run)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest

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
from models.expert_router import AutonomousExpertRouter  # noqa: E402
from scripts.diagnose_stage3_v42 import evaluate_v42_condition, select_best_l3_limbo  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env  # noqa: E402


class _ConstPolicy:
    def __init__(self, expected_obs: int, action_val: float) -> None:
        self.expected_obs = expected_obs
        self.action_val = action_val

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        assert obs.shape[-1] == self.expected_obs, f"Expected {self.expected_obs}, got {obs.shape[-1]}"
        return torch.full((obs.shape[0], 12), self.action_val, dtype=obs.dtype, device=obs.device)


class _LinearCheckPolicy(nn.Module):
    def __init__(self, in_dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(in_dim, 12)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(12, in_dim, generator=g) * 0.1)
            self.proj.bias.copy_(torch.randn(12, generator=g) * 0.05)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.proj(obs)


class _MockMixedEnv:
    """Minimal CPU mock for evaluate_v42_condition (single or 3-hurdle)."""

    def __init__(self, num_envs: int = 4, num_hurdles: int = 3, succeed_ovo: bool = True) -> None:
        self.num_envs = num_envs
        self.num_hurdles = num_hurdles
        self.succeed_ovo = succeed_ovo
        self.device = torch.device("cpu")
        self.dt = 0.02
        self.max_episode_length = 4
        self.fixed_adaptive_heights = None
        self._step = 0

    def reset(self):
        n, h = self.num_envs, self.num_hurdles
        self._step = 0
        self.hurdle_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_over_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_under_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_under_v4_local_cleared = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_physical_bar_contact = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_physical_post_contact = torch.zeros((n, h), dtype=torch.bool)
        self.hurdle_entry_vx_sum = torch.full((n, h), 1.60, dtype=torch.float32)
        self.hurdle_entry_vx_cnt = torch.ones((n, h), dtype=torch.long)
        self.hurdle_cross_vx_sum = torch.zeros((n, h), dtype=torch.float32)
        self.hurdle_cross_vx_cnt = torch.ones((n, h), dtype=torch.long)
        self.finished_buf = torch.zeros((n,), dtype=torch.bool)
        self.last_terminal_reason = torch.zeros((n,), dtype=torch.long)
        obs = torch.zeros((n, 96), dtype=torch.float32)
        obs[:, 50] = 0.20  # dx = 2.0m
        obs[:, 52] = 1.0   # has_active
        obs[:, 51] = 0.10 if h == 3 else 0.42
        return obs, {}

    def step(self, actions):
        self._step += 1
        n, h = self.num_envs, self.num_hurdles
        dones = torch.full((n,), self._step >= 3, dtype=torch.bool)
        if self._step >= 3:
            if h == 3 and self.succeed_ovo:
                self.hurdle_cleared[:] = True
                self.hurdle_over_cleared[:, 0] = True
                self.hurdle_under_cleared[:, 1] = True
                self.hurdle_under_v4_local_cleared[:, 1] = True
                self.hurdle_over_cleared[:, 2] = True
                self.hurdle_cross_vx_sum[:] = 1.55
                self.finished_buf[:] = True
                self.last_terminal_reason[:] = 1
            elif h == 1:
                self.hurdle_cleared[:, 0] = True
                self.hurdle_under_cleared[:, 0] = True
                self.hurdle_under_v4_local_cleared[:, 0] = True
                self.hurdle_cross_vx_sum[:, 0] = torch.tensor([1.50, 1.55, 1.20, 1.60][:n])
                self.finished_buf[:] = True
                self.last_terminal_reason[:] = 1
            else:
                self.hurdle_physical_bar_contact[:, 1] = True
                self.last_terminal_reason[:] = 4
        return torch.zeros((n, 96), dtype=torch.float32), torch.zeros((n,)), dones, {"terminal_reason": self.last_terminal_reason}


class TestStage3V42Integration(unittest.TestCase):
    def test_1_v42_local_and_predicted_margin_deficit_rewards(self) -> None:
        self.assertIn("crouch_local_margin_deficit", REWARD_REGISTRY)
        self.assertIn("crouch_predicted_margin_deficit", REWARD_REGISTRY)
        self.assertNotIn("crouch_local_margin_deficit", EVENT_REWARD_NAMES)
        self.assertNotIn("crouch_predicted_margin_deficit", EVENT_REWARD_NAMES)

        env = _build_hurdle_test_env(num_envs=3, num_obs=96)
        env.dt = 0.02
        env.v42_enabled = True
        env.v42_cfg = {"enabled": True, "local_margin_target_m": 0.015, "predicted_margin_target_m": 0.015}
        env.v42_local_part_overlap = torch.tensor([
            [True, True, False],
            [True, True, True],
            [False, False, False],
        ])
        env.v42_local_part_margin = torch.tensor([
            [0.005, -0.005, 0.050],
            [0.030, 0.025, 0.020],
            [-0.010, -0.010, -0.010],
        ], dtype=torch.float32)
        env.v42_pred_approach_mask = torch.tensor([[True], [True], [False]])
        env.v42_pred_part_margin = torch.tensor([
            [0.005, 0.020, 0.020],
            [0.020, 0.020, 0.020],
            [-0.020, -0.020, -0.020],
        ], dtype=torch.float32)

        weights = {
            "crouch_local_margin_deficit": -6.0,
            "crouch_predicted_margin_deficit": -3.0,
        }
        total, terms = compute_rewards(env, weights)
        # Env 0: worst local margin = -0.005 -> deficit = 0.020/0.025 = 0.8 -> smooth_l1 = 0.32 -> *-6*0.02 = -0.0384
        self.assertAlmostEqual(float(terms["crouch_local_margin_deficit"][0]), -0.0384, places=5)
        self.assertAlmostEqual(float(terms["crouch_local_margin_deficit"][1]), 0.0, places=6)
        self.assertAlmostEqual(float(terms["crouch_local_margin_deficit"][2]), 0.0, places=6)
        # Env 0: worst pred margin = 0.005 -> deficit = 0.010/0.030 = 1/3 -> smooth_l1 = 1/18 -> *-3*0.02 = -1/300
        self.assertAlmostEqual(float(terms["crouch_predicted_margin_deficit"][0]), -1.0 / 300.0, places=5)
        self.assertAlmostEqual(float(terms["crouch_predicted_margin_deficit"][1]), 0.0, places=6)
        self.assertAlmostEqual(float(terms["crouch_predicted_margin_deficit"][2]), 0.0, places=6)
        self.assertTrue(torch.allclose(total, terms["crouch_local_margin_deficit"] + terms["crouch_predicted_margin_deficit"]))

        env.v42_enabled = False
        _, terms_off = compute_rewards(env, weights)
        self.assertEqual(float(terms_off["crouch_local_margin_deficit"].abs().max()), 0.0)
        self.assertEqual(float(terms_off["crouch_predicted_margin_deficit"].abs().max()), 0.0)

    def test_2_autonomous_expert_router_equivalence_lock_and_blending(self) -> None:
        jump_lin = _LinearCheckPolicy(92, seed=11)
        limbo_lin = _LinearCheckPolicy(96, seed=22)
        router_lin = AutonomousExpertRouter(jump_lin, limbo_lin, num_envs=2, device="cpu", dt=0.02)
        eq = router_lin.verify_gate_equivalence(device="cpu")
        self.assertTrue(eq["gate0_equivalent_1e_6"])
        self.assertTrue(eq["gate1_equivalent_1e_6"])
        self.assertLessEqual(eq["max_abs_diff_gate0_jump"], 1e-6)
        self.assertLessEqual(eq["max_abs_diff_gate1_limbo"], 1e-6)

        jump_const = _ConstPolicy(92, action_val=0.0)
        limbo_const = _ConstPolicy(96, action_val=1.0)
        router = AutonomousExpertRouter(
            jump_const,
            limbo_const,
            num_envs=2,
            device="cpu",
            dt=0.02,
            blend_time_s=0.12,
            jump_max_height_m=0.16,
            limbo_min_height_m=0.36,
            commit_dx_m=1.80,
            release_dx_m=-0.60,
        )

        # Approaching dx=1.50m (col 50 = 0.15, col 53 = 1.0 so far_dx is used)
        obs = torch.zeros((2, 96), dtype=torch.float32)
        obs[:, 50] = 1.50 / 10.0
        obs[:, 53] = 1.0
        obs[:, 52] = 1.0
        obs[0, 51] = 0.10
        obs[1, 51] = 0.42
        obs[0, 92:96] = 0.99  # Red bar -> masked to 0 in build_limbo_obs
        obs[1, 92:96] = 0.77  # Blue bar -> preserved in build_limbo_obs
        limbo_in = router.build_limbo_obs(obs)
        self.assertEqual(float(limbo_in[0, 92:96].abs().max()), 0.0)
        self.assertAlmostEqual(float(limbo_in[1, 92].item()), 0.77, places=6)

        # 6 steps = 0.12s -> gate ramps smoothly from 0.0 to 1.0 for env 1 while env 0 stays 0.0
        gates_env1 = []
        for _ in range(6):
            act = router.act(obs)
            gates_env1.append(float(router.gate[1].item()))
            self.assertAlmostEqual(float(act[0, 0].item()), 0.0, places=6)
        self.assertAlmostEqual(gates_env1[0], 1.0 / 6.0, places=5)
        self.assertAlmostEqual(gates_env1[-1], 1.0, places=5)
        self.assertTrue(bool(router.committed[1].item()))

        # Passing lock: while dx=0.10m (in near_dx), flipping height to 0.10m must NOT unlock env 1
        obs_mid = obs.clone()
        obs_mid[:, 50] = 0.10 / 10.0
        obs_mid[:, 53] = 0.10
        obs_mid[1, 51] = 0.10
        router.act(obs_mid)
        self.assertEqual(float(router.target_gate[1].item()), 1.0)
        self.assertAlmostEqual(float(router.gate[1].item()), 1.0, places=5)

        # Target switch (dx jumps from 0.10m to 1.60m, new red hurdle 0.10m): unlocks & commits to JUMP
        obs_next = obs.clone()
        obs_next[:, 50] = 1.60 / 10.0
        obs_next[:, 53] = 1.0
        obs_next[1, 51] = 0.10
        router.act(obs_next)
        self.assertEqual(float(router.target_gate[1].item()), 0.0)
        self.assertLess(float(router.gate[1].item()), 1.0)

    def test_3_fast_under_finish_selection_and_publish_dry_run(self) -> None:
        # Single 0.42m: 3 of 4 envs have cross_vx >= 1.40 & ret >= 0.90 -> fast_under_finish_rate = 0.75
        env_single = _MockMixedEnv(num_envs=4, num_hurdles=1)
        pol = _ConstPolicy(96, 0.0)
        res_single = evaluate_v42_condition(
            env_single, pol, [0.42], num_episodes=4, seed=37100, router_obj=None
        )
        self.assertAlmostEqual(res_single["under_v4_local_rate"], 1.0, places=6)
        self.assertAlmostEqual(res_single["fast_under_finish_rate"], 0.75, places=6)
        self.assertAlmostEqual(res_single["goal_rate"], 1.0, places=6)

        # Mixed 3-hurdle [0.10, 0.46, 0.10] with router
        env_mix = _MockMixedEnv(num_envs=4, num_hurdles=3, succeed_ovo=True)
        router = AutonomousExpertRouter(_ConstPolicy(92, 0.0), _ConstPolicy(96, 0.0), num_envs=4, device="cpu", dt=0.02)
        res_mix = evaluate_v42_condition(
            env_mix, router, [0.10, 0.46, 0.10], num_episodes=4, seed=37300, router_obj=router
        )
        self.assertAlmostEqual(res_mix["over_under_over_finish_rate"], 1.0, places=6)
        self.assertAlmostEqual(res_mix["per_hurdle_over_rates"][0], 1.0, places=6)
        self.assertAlmostEqual(res_mix["per_hurdle_under_rates"][1], 1.0, places=6)
        self.assertAlmostEqual(res_mix["per_hurdle_over_rates"][2], 1.0, places=6)

        # Constrained selection picks L3Q over L3C
        candidates = {
            "baseline_670": {
                "max_fall": 0.0,
                "max_bypass": 0.0,
                "height_averages": {
                    0.42: {"fast_under_finish_rate": 0.35, "under_v4_local_rate": 0.38, "mean_retention": 0.95},
                    0.44: {"fast_under_finish_rate": 0.70, "under_v4_local_rate": 0.78, "mean_retention": 0.95},
                    0.46: {"fast_under_finish_rate": 0.95, "under_v4_local_rate": 0.96, "mean_retention": 0.96},
                },
            },
            "L3C_720": {
                "max_fall": 0.0,
                "max_bypass": 0.0,
                "height_averages": {
                    0.42: {"fast_under_finish_rate": 0.48, "under_v4_local_rate": 0.50, "mean_retention": 0.93},
                    0.44: {"fast_under_finish_rate": 0.80, "under_v4_local_rate": 0.82, "mean_retention": 0.94},
                    0.46: {"fast_under_finish_rate": 0.95, "under_v4_local_rate": 0.96, "mean_retention": 0.95},
                },
            },
            "L3Q_720": {
                "max_fall": 0.0,
                "max_bypass": 0.0,
                "height_averages": {
                    0.42: {"fast_under_finish_rate": 0.64, "under_v4_local_rate": 0.66, "mean_retention": 0.94},
                    0.44: {"fast_under_finish_rate": 0.85, "under_v4_local_rate": 0.88, "mean_retention": 0.95},
                    0.46: {"fast_under_finish_rate": 0.94, "under_v4_local_rate": 0.95, "mean_retention": 0.96},
                },
            },
        }
        sel = select_best_l3_limbo(candidates)
        self.assertEqual(sel["selection_status"], "FEASIBLE_SELECTED")
        self.assertEqual(sel["selected_candidate"], "L3Q_720")

        # publish_audit_bundle dry-run with strict stage3a_v42 whitelist
        with tempfile.TemporaryDirectory() as tmp:
            inbox = os.path.join(tmp, "inbox")
            fake_repo = os.path.join(tmp, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            run_id = "stage3a_v42_l3q_local_clearance_042_20261222_010000"
            for fn in [
                f"{run_id}_summary.json",
                f"{run_id}_learning_curve.png",
                f"{run_id}_eval.mp4",
                f"{run_id}_keyframes.png",
                "diagnose_stage3a_v42_d0_router.json",
                "diagnose_stage3a_v42_l3_mixed.json",
                "stage3a_v42_transfer_equivalence.json",
            ]:
                p = os.path.join(inbox, fn)
                with open(p, "w", encoding="utf-8") as f:
                    f.write("{}" if fn.endswith(".json") else "dummy")
            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(
                set(arts.keys()),
                {
                    "summary.json",
                    "stage3a_v42_d0_router.json",
                    "stage3a_v42_l3_mixed.json",
                    "stage3a_v42_transfer_equivalence.json",
                    "learning_curve.png",
                    "keyframes.png",
                    "eval.mp4",
                },
            )
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])

    def test_4_diagnose_v42_no_undefined_limbo_policies_and_single042_callable(self) -> None:
        src_path = os.path.join(REPO_ROOT, "scripts", "diagnose_stage3_v42.py")
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("limbo_policies", src)
        self.assertIn("_record_single_042_video(cfg, best_limbo_fn,", src)


if __name__ == "__main__":
    unittest.main()
