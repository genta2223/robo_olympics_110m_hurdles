"""CPU mock integration tests for Stage 3A-v4.5 (R0.3 cruise recovery, Oracle metrics, 110m evaluator & streaming HUD)."""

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

from models.expert_router import AutonomousExpertRouter  # noqa: E402
from scripts.diagnose_stage3_v43 import build_router_from_preset  # noqa: E402
from scripts.diagnose_stage3_v45 import (  # noqa: E402
    R03_CRUISE_PRESET,
    X110_HEIGHTS_A,
    compute_oracle_metrics,
)
from scripts.evaluate_110m import (  # noqa: E402
    StreamingVideoRecorder,
    compute_110m_metrics,
    draw_110m_hud_overlay,
    interpolate_crossing_time,
)
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from tests.test_stage3_v42_integration import _ConstPolicy  # noqa: E402


class TestStage3V45Integration(unittest.TestCase):
    def test_1_r03_cruise_recovery_long_gap_and_final_bar(self) -> None:
        # 1a. R0.3 enabled: smooth recovery over 0.20s (dt=0.02 -> 0.10/step -> 10 steps to 0.0)
        r03 = build_router_from_preset(_ConstPolicy(92, 0.0), _ConstPolicy(96, 1.0), R03_CRUISE_PRESET, 2, "cpu")
        eq = r03.verify_gate_equivalence(device="cpu")
        self.assertTrue(eq["gate0_equivalent_1e_6"])
        self.assertTrue(eq["gate1_equivalent_1e_6"])
        self.assertTrue(eq["cruise_recovery_enabled"])

        # Put both envs in unlocked LIMBO state (just finished a blue bar)
        r03.gate[:] = 1.0
        r03.target_gate[:] = 1.0
        r03.committed[:] = False
        r03.prev_dx[:] = 10.0

        # Env 0: next hurdle is 9.14m away (> 4.0m long_gap_threshold_m), Red 0.10m
        # Env 1: no remaining hurdles (has_active = False)
        obs = torch.zeros((2, 96), dtype=torch.float32)
        obs[0, 50] = 9.14 / 10.0
        obs[0, 51] = 0.10
        obs[0, 52] = 1.0
        obs[0, 53] = 1.0

        obs[1, 50] = 1.0
        obs[1, 51] = 0.0
        obs[1, 52] = 0.0
        obs[1, 53] = 0.0

        r03.act(obs)
        self.assertEqual(float(r03.target_gate[0].item()), 0.0)
        self.assertEqual(float(r03.target_gate[1].item()), 0.0)
        # Step 1: gate drops by dt / recovery_blend_time_s = 0.02 / 0.20 = 0.10 -> 0.90
        self.assertAlmostEqual(float(r03.gate[0].item()), 0.90, places=5)
        self.assertAlmostEqual(float(r03.gate[1].item()), 0.90, places=5)

        for _ in range(9):
            r03.act(obs)
        self.assertAlmostEqual(float(r03.gate[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(r03.gate[1].item()), 0.0, places=5)
        self.assertFalse(bool(r03.in_cruise_recovery.any().item()))

        # 1b. Backward compatibility: default cruise_recovery_enabled=False keeps gate=1.0 on long gap
        legacy = AutonomousExpertRouter(_ConstPolicy(92, 0.0), _ConstPolicy(96, 1.0), num_envs=2, device="cpu")
        legacy.gate[:] = 1.0
        legacy.target_gate[:] = 1.0
        legacy.committed[:] = False
        legacy.prev_dx[:] = 10.0
        legacy.act(obs)
        self.assertEqual(float(legacy.target_gate[0].item()), 1.0)
        self.assertEqual(float(legacy.target_gate[1].item()), 1.0)
        self.assertAlmostEqual(float(legacy.gate[0].item()), 1.0, places=5)

    def test_2_oracle_aggregation_and_strict_config_checks(self) -> None:
        # N=4 episodes x A=5 actions
        y_ovo = np.array(
            [
                [True, False, False, False, False],  # only a0 succeeds
                [False, True, False, False, False],  # only a1 succeeds
                [False, True, True, False, False],   # a1, a2 succeed
                [False, False, False, False, False], # none succeeds
            ],
            dtype=bool,
        )
        y_fast = np.array(
            [
                [True, False, False, False, False],
                [False, False, False, False, False],
                [False, False, True, False, False],
                [False, False, False, False, False],
            ],
            dtype=bool,
        )
        y_fall = np.array(
            [
                [False, True, False, False, False],
                [False, False, False, False, False],
                [False, False, False, True, False],
                [True, True, True, True, True],
            ],
            dtype=bool,
        )
        labels = ["dx_1.20", "dx_1.40", "dx_1.60", "dx_1.80", "dx_2.00"]
        res = compute_oracle_metrics(y_ovo, y_fast, y_fall, labels)
        # Best fixed action is dx_1.40 with 2/4 = 0.50; Oracle succeeds on 3/4 = 0.75 -> gain = +0.25
        self.assertEqual(res["fixed_best_action"], "dx_1.40")
        self.assertAlmostEqual(res["fixed_best"], 0.50, places=4)
        self.assertAlmostEqual(res["oracle_ovo"], 0.75, places=4)
        self.assertAlmostEqual(res["gain"], 0.25, places=4)
        # Fast OVO: best fixed 1/4=0.25, oracle 2/4=0.50 -> gain = +0.25
        self.assertAlmostEqual(res["fixed_best_fast_ovo"], 0.25, places=4)
        self.assertAlmostEqual(res["oracle_fast_ovo"], 0.50, places=4)
        self.assertAlmostEqual(res["gain_fast_ovo"], 0.25, places=4)
        self.assertAlmostEqual(res["oracle_safe_ovo"], 0.75, places=4)

        # Verify 110m YAML parameters
        with open(os.path.join(REPO_ROOT, "configs", "stage3a_v45_x110.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertAlmostEqual(float(cfg["track"]["length_m"]), 115.0)
        self.assertAlmostEqual(float(cfg["track"]["finish_line_x"]), 110.0)
        self.assertAlmostEqual(float(cfg["env"]["episode_length_s"]), 100.0)
        self.assertAlmostEqual(float(cfg["env"]["start_x"]), -0.45)
        self.assertFalse(bool(cfg["env"]["spacing_sampling"]["enabled"]))
        self.assertEqual(len(cfg["track"]["hurdle_positions"]), 10)
        self.assertAlmostEqual(float(cfg["track"]["hurdle_positions"][0]), 13.72)
        self.assertAlmostEqual(float(cfg["track"]["hurdle_positions"][-1]), 95.98)

        # Verify no auto_reset=True in v4.5 scripts
        for rel in ("scripts/evaluate_110m.py", "scripts/diagnose_stage3_v45.py"):
            with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
                self.assertNotIn("auto_reset=True", f.read())

        # Verify notebook JSON parses cleanly and has RUN_STAGE3A_V45_SUITE = True
        with open(os.path.join(REPO_ROOT, "notebooks", "colab_runner.ipynb"), "r", encoding="utf-8") as f:
            nb = json.load(f)
        nb_text = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("RUN_STAGE3A_V45_SUITE = True", nb_text)
        self.assertIn("RUN_STAGE3A_V44_SUITE = False", nb_text)
        self.assertIn("AUTO_DISCONNECT = True", nb_text)

    def test_3_110m_metrics_null_unreached_race_time_and_streaming_hud(self) -> None:
        # 3a. Linear interpolation for race_time_s crossings
        t_start = interpolate_crossing_time(prev_x=-0.02, curr_x=0.06, prev_t=0.30, curr_t=0.32, target_x=0.0)
        self.assertIsNotNone(t_start)
        self.assertAlmostEqual(float(t_start), 0.305, places=6)

        t_fin = interpolate_crossing_time(prev_x=109.96, curr_x=110.04, prev_t=68.00, curr_t=68.02, target_x=110.0)
        self.assertIsNotNone(t_fin)
        self.assertAlmostEqual(float(t_fin), 68.01, places=6)
        self.assertIsNone(interpolate_crossing_time(prev_x=5.0, curr_x=5.1, prev_t=3.0, curr_t=3.02, target_x=110.0))

        # 3b. 10-hurdle generic judgment with unreached hurdles -> must be None (JSON null), never 0.0
        hx = [13.72, 22.86, 32.00, 41.14, 50.28, 59.42, 68.56, 77.70, 86.84, 95.98]
        heights = X110_HEIGHTS_A  # [0.10, 0.46] * 5
        # Ep 0: finishes 110m, clears all 10 cleanly & fast on all blue bars
        # Ep 1: fails at H3 (bar_contact), never reaches H4..H10 (max_x = 32.0)
        # Ep 2: fails at H1 (bar_contact), max_x = 13.7
        goal = np.array([True, False, False])
        over = np.zeros((3, 10), dtype=bool)
        under = np.zeros((3, 10), dtype=bool)
        bar_c = np.zeros((3, 10), dtype=bool)
        post_c = np.zeros((3, 10), dtype=bool)
        evx = np.full((3, 10), 1.60, dtype=np.float64)
        cvx = np.full((3, 10), 1.50, dtype=np.float64)

        # Ep 0 clears all 10 (even idx=red over, odd idx=blue under)
        over[0, 0::2] = True
        under[0, 1::2] = True
        # Ep 1 clears H1 (over), H2 (under), contacts H3
        over[1, 0] = True
        under[1, 1] = True
        bar_c[1, 2] = True
        # Ep 2 contacts H1
        bar_c[2, 0] = True

        # Make Ep 0 also stop at H7 in a separate test for strict unreached null check -> let's test both!
        # First: Ep 0 finishes, so all 10 are reached by Ep 0 -> check exact rates
        m_fin = compute_110m_metrics(
            heights_m=heights,
            hurdle_x_m=hx,
            goal=goal,
            over=over,
            under_local=under,
            bar_contact=bar_c,
            post_contact=post_c,
            entry_vx=evx,
            cross_vx=cvx,
            max_x_m=np.array([110.05, 32.0, 13.7]),
            final_x_m=np.array([110.05, 32.0, 13.7]),
            episode_time_s=np.array([68.50, 21.0, 9.0]),
            start_cross_time_s=np.array([0.305, 0.30, 0.30]),
            finish_cross_time_s=np.array([68.01, np.nan, np.nan]),
            term_reason=np.array([1, 3, 3]),
            actual_seed=43000,
        )
        self.assertAlmostEqual(m_fin["all_correct_finish_rate"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(m_fin["all_fast_finish_rate"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(m_fin["mean_hurdles_cleared"], 4.0, places=4)  # (10 + 2 + 0) / 3 = 4.0
        self.assertEqual(m_fin["reached_count_by_hurdle"][:4], [3, 2, 2, 1])
        self.assertAlmostEqual(m_fin["clean_given_reached_by_hurdle"][0], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(m_fin["clean_given_reached_by_hurdle"][1], 1.0, places=4)
        self.assertAlmostEqual(m_fin["clean_given_reached_by_hurdle"][2], 0.5, places=4)
        self.assertAlmostEqual(m_fin["race_time_s"]["mean"], round(68.01 - 0.305, 3), places=3)
        self.assertAlmostEqual(m_fin["episode_time_s"]["mean"], 68.50, places=3)

        # Second: When nobody reaches H4..H10, clean_given_reached_by_hurdle[3:] MUST be None (null)
        m_unreached = compute_110m_metrics(
            heights_m=heights,
            hurdle_x_m=hx,
            goal=np.array([False, False]),
            over=over[1:],
            under_local=under[1:],
            bar_contact=bar_c[1:],
            post_contact=post_c[1:],
            entry_vx=evx[1:],
            cross_vx=cvx[1:],
            max_x_m=np.array([32.0, 13.7]),
            final_x_m=np.array([32.0, 13.7]),
            episode_time_s=np.array([21.0, 9.0]),
            start_cross_time_s=np.array([0.30, 0.30]),
            finish_cross_time_s=np.array([np.nan, np.nan]),
            term_reason=np.array([3, 3]),
            actual_seed=43000,
        )
        self.assertEqual(m_unreached["reached_count_by_hurdle"][3:], [0] * 7)
        self.assertEqual(m_unreached["clean_given_reached_by_hurdle"][3:], [None] * 7)
        self.assertIsNone(m_unreached["race_time_s"]["mean"])

        # Third: X110-FLAT (0 hurdles)
        m_flat = compute_110m_metrics(
            heights_m=[],
            hurdle_x_m=[],
            goal=np.array([True, True]),
            over=np.zeros((2, 0), dtype=bool),
            under_local=np.zeros((2, 0), dtype=bool),
            bar_contact=np.zeros((2, 0), dtype=bool),
            post_contact=np.zeros((2, 0), dtype=bool),
            entry_vx=np.zeros((2, 0)),
            cross_vx=np.zeros((2, 0)),
            max_x_m=np.array([110.1, 110.2]),
            final_x_m=np.array([110.1, 110.2]),
            episode_time_s=np.array([65.0, 66.0]),
            start_cross_time_s=np.array([0.3, 0.3]),
            finish_cross_time_s=np.array([64.8, 65.8]),
            term_reason=np.array([1, 1]),
            mean_abs_y_m=np.array([0.05, 0.07]),
            actual_seed=43000,
        )
        self.assertEqual(m_flat["goal_rate"], 1.0)
        self.assertAlmostEqual(m_flat["mean_abs_lateral_error_m"], 0.06, places=4)

        # 3c. 110m HUD overlay & StreamingVideoRecorder (stream_write=True)
        base = np.full((480, 640, 3), 100, dtype=np.uint8)
        f_jump = draw_110m_hud_overlay(
            base, race_time_s=12.34, dist_m=20.5, finish_line_x=110.0, vel_mps=1.62,
            gate_val=0.0, passed_count=1, total_hurdles=10, next_label="H02 BLUE",
        )
        f_limbo = draw_110m_hud_overlay(
            base, race_time_s=14.10, dist_m=23.1, finish_line_x=110.0, vel_mps=1.48,
            gate_val=1.0, passed_count=2, total_hurdles=10, next_label="H03 RED",
        )
        self.assertEqual(f_jump.shape, (480, 640, 3))
        self.assertFalse(np.array_equal(f_jump[:140, 400:, :], base[:140, 400:, :]))
        self.assertFalse(np.array_equal(f_jump, f_limbo))

        # Mock streaming writer backend so CPU test runs without requiring system ffmpeg
        written_frames: list[np.ndarray] = []

        class _MockWriter:
            def append_data(self, arr: np.ndarray) -> None:
                written_frames.append(arr.copy())

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = os.path.join(tmp, "eval_110m.mp4")
            rec = StreamingVideoRecorder(out_mp4, fps=50.0, stream_write=True, keyframe_stride=2, max_keyframe_buffer=16)
            rec._writer = _MockWriter()
            rec._backend = "imageio"
            for idx in range(24):
                rec.append_frame(f_jump if idx % 2 == 0 else f_limbo)
            total_n = rec.close()
            self.assertEqual(total_n, 24)
            self.assertEqual(len(written_frames), 24)
            self.assertLessEqual(len(rec.sampled_frames), 16)

            # 3d. Strict stage3a_v45 9+1 publish whitelist dry-run
            inbox = os.path.join(tmp, "inbox")
            fake_repo = os.path.join(tmp, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            run_id = "stage3a_v45_x110_20261222_180000"
            for fn in [
                f"{run_id}_summary.json",
                f"{run_id}_eval_110m.mp4",
                f"{run_id}_keyframes_110m.png",
                f"{run_id}_eval.mp4",
                f"{run_id}_keyframes.png",
                "diagnose_stage3a_v45_d0.json",
                "diagnose_stage3a_v45_oracle.json",
                "diagnose_stage3a_v45_x110.json",
                "stage3a_v45_transfer_equivalence.json",
            ]:
                with open(os.path.join(inbox, fn), "w", encoding="utf-8") as f:
                    f.write("{}" if fn.endswith(".json") else "dummy")
            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(len(arts), 9)
            self.assertIn("eval_110m.mp4", arts)
            self.assertIn("keyframes_110m.png", arts)
            self.assertIn("stage3a_v45_oracle.json", arts)
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])


if __name__ == "__main__":
    unittest.main()
