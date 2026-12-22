"""CPU mock integration tests for Stage 3A-v4.6 (R1-A router, B37-01/02 fixes, long-approach mixture, V46 publish)."""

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

from models.return_router import (  # noqa: E402
    RETURN_DX_CANDIDATES_M,
    RETURN_FEATURE_DIM,
    ReturnDistanceRouter,
    StateDependentExpertRouter,
    T0_DEFAULT_ACTION_IDX,
    extract_return_decision_features,
)
from scripts.diagnose_stage3_v46 import select_best_jump_l  # noqa: E402
from scripts.evaluate_110m import StreamingVideoRecorder, save_110m_keyframes_grid  # noqa: E402
from scripts.publish_audit_bundle import collect_run_artifacts, update_main_json_logs  # noqa: E402
from scripts.train_return_router import train_router_supervised  # noqa: E402
from tests.test_hurdle_clearance import _build_hurdle_test_env  # noqa: E402
from tests.test_stage3_v42_integration import _ConstPolicy  # noqa: E402


class TestStage3V46Integration(unittest.TestCase):
    def test_1_return_distance_router_heads_bce_fallback_and_once_lock(self) -> None:
        torch.manual_seed(461)
        obs = torch.randn((8, 96), dtype=torch.float32)
        mu_j = torch.zeros((8, 12), dtype=torch.float32)
        mu_l = torch.ones((8, 12), dtype=torch.float32)
        feats = extract_return_decision_features(obs, mu_j, mu_l)
        self.assertEqual(feats.shape, (8, RETURN_FEATURE_DIM))

        router = ReturnDistanceRouter(input_dim=RETURN_FEATURE_DIM, hidden_dims=(128, 64), minimum_predicted_gain=0.05)
        logits = router(feats)
        self.assertEqual(set(logits.keys()), {"ovo", "fast", "fall", "bypass"})
        for k, v in logits.items():
            self.assertEqual(v.shape, (8, 5), f"head {k} shape mismatch")

        targets = {k: torch.randint(0, 2, (8, 5), dtype=torch.float32) for k in ("ovo", "fast", "fall", "bypass")}
        loss, bd = router.compute_multilabel_bce_loss(logits, targets)
        self.assertGreater(float(loss.item()), 0.0)
        self.assertAlmostEqual(bd["total"], bd["ovo"] + bd["fast"] + bd["fall"] + bd["bypass"], places=4)

        # Fallback test: force near-identical logits -> utility gain < 0.05 -> must select T0 (1.80m, idx=3)
        with torch.no_grad():
            for head in (router.head_ovo, router.head_fast, router.head_fall, router.head_bypass):
                head.weight.zero_()
                head.bias.zero_()
            router.head_ovo.bias[0] = 0.05  # sigmoid(0.05) - sigmoid(0.0) ~= 0.0125 < 0.05
        dx_fb, idx_fb, _, use_best_fb = router.select_return_dx(feats, minimum_predicted_gain=0.05)
        self.assertTrue(bool((idx_fb == T0_DEFAULT_ACTION_IDX).all().item()))
        self.assertTrue(bool((~use_best_fb).all().item()))
        self.assertAlmostEqual(float(dx_fb[0].item()), 1.80, places=5)

        # Strong gain test: make action 0 (1.20m) clearly higher utility -> must select 1.20m
        with torch.no_grad():
            router.head_ovo.bias[0] = 3.0
        dx_win, idx_win, _, use_best_win = router.select_return_dx(feats, minimum_predicted_gain=0.05)
        self.assertTrue(bool((idx_win == 0).all().item()))
        self.assertTrue(bool(use_best_win.all().item()))
        self.assertAlmostEqual(float(dx_win[0].item()), 1.20, places=5)

        # Once-per-return decision lock (no chattering across consecutive steps)
        sd_router = StateDependentExpertRouter(
            jump_fn=_ConstPolicy(92, 0.0),
            limbo_fn=_ConstPolicy(96, 1.0),
            return_router=router,
            decision_dx_m=2.20,
            num_envs=1,
            device="cpu",
            limbo_to_jump_commit_dx_m=1.80,
        )
        sd_router.gate[:] = 1.0
        sd_router.target_gate[:] = 1.0
        sd_router.committed[:] = False
        sd_router.prev_dx[:] = 10.0

        obs_step = torch.zeros((1, 96), dtype=torch.float32)
        obs_step[:, 52] = 1.0
        obs_step[:, 51] = 0.10
        obs_step[:, 53] = 1.0
        for dx_now in (2.15, 2.00, 1.85, 1.50):
            obs_step[:, 50] = dx_now / 10.0
            sd_router.act(obs_step)
        # Must decide strictly once per return and keep chosen 1.20m (not yet committed to JUMP at 1.50m)
        self.assertEqual(int(sd_router.decision_count[0].item()), 1)
        self.assertAlmostEqual(float(sd_router.env_return_dx[0].item()), 1.20, places=5)
        self.assertEqual(float(sd_router.target_gate[0].item()), 1.0)
        # At dx = 1.15m <= 1.20m, commits to JUMP (target_gate = 0.0)
        obs_step[:, 50] = 1.15 / 10.0
        sd_router.act(obs_step)
        self.assertEqual(float(sd_router.target_gate[0].item()), 0.0)
        self.assertEqual(int(sd_router.decision_count[0].item()), 1)

        # Supervised trainer smoke test on synthetic separable dataset
        rng = np.random.default_rng(462)
        x_tr = rng.normal(size=(120, RETURN_FEATURE_DIM)).astype(np.float32)
        y_tr_ovo = np.zeros((120, 5), dtype=np.float32)
        y_tr_ovo[:, 0] = (x_tr[:, 0] > 0).astype(np.float32)
        y_tr_ovo[:, 3] = (x_tr[:, 0] <= 0).astype(np.float32)
        tr_d = {"X": x_tr, "ovo": y_tr_ovo, "fast": y_tr_ovo * 0.5, "fall": np.zeros_like(y_tr_ovo), "bypass": np.zeros_like(y_tr_ovo)}
        va_d = {k: v[:30] for k, v in tr_d.items()}
        trained_net, tinfo = train_router_supervised(tr_d, va_d, max_epochs=15, batch_size=32, device="cpu")
        self.assertIsInstance(trained_net, ReturnDistanceRouter)
        self.assertGreaterEqual(tinfo["best_epoch"], 1)

    def test_2_b37_01_keyframe_labels_and_b37_02_d0_selection_fix(self) -> None:
        # B37-01: StreamingVideoRecorder preserves original frame_id & real race_time_s (not thinned buffer index)
        class _DummyWriter:
            def append_data(self, arr: np.ndarray) -> None:
                pass

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            rec = StreamingVideoRecorder(
                os.path.join(tmp, "dummy.mp4"), fps=50.0, stream_write=True, keyframe_stride=50, max_keyframe_buffer=200
            )
            rec._writer = _DummyWriter()
            rec._backend = "imageio"
            dummy_img = np.full((64, 80, 3), 80, dtype=np.uint8)
            for f_id in range(3501):
                rec.append_frame(dummy_img, race_time_s=f_id * 0.02)
            rec.close()
            self.assertEqual(rec.sampled_meta[0][0], 0)
            self.assertEqual(rec.sampled_meta[-1][0], 3500)
            self.assertAlmostEqual(rec.sampled_meta[-1][1], 70.0, places=3)

            kf_png = os.path.join(tmp, "keyframes_110m.png")
            ok, titles = save_110m_keyframes_grid(
                rec.sampled_frames, rec.sampled_meta, kf_png, run_id="test_v46", num_frames=12
            )
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(kf_png))
            self.assertEqual(len(titles), 12)
            self.assertEqual(titles[0], "t=0.00s (f=0)")
            self.assertEqual(titles[-1], "t=70.00s (f=3500)")

        # B37-02: diagnose_stage3_v45.py no longer restricts best_d0_candidate selection to T4_200_012 only
        with open(os.path.join(REPO_ROOT, "scripts", "diagnose_stage3_v45.py"), "r", encoding="utf-8") as f:
            v45_src = f.read()
        self.assertNotIn('if pname == "T4_200_012":', v45_src)
        self.assertIn("best_d0_preset", v45_src)

    def test_3_long_approach_mixture_config_jump_l_selection_and_v46_publish(self) -> None:
        # Non-destructive long_approach_mixture sampling test
        env = _build_hurdle_test_env(num_envs=200, num_obs=92)
        env.num_hurdles = 3
        env.hurdle_x_tensor = torch.tensor([13.72, 22.86, 32.00], dtype=torch.float32)
        env.use_long_approach_mixture = True
        env.long_approach_mixture_cfg = {
            "enabled": True,
            "jitter_m": 0.10,
            "layouts": [
                {"positions_m": [5.0, 8.5, 12.0], "prob": 0.45},
                {"positions_m": [13.72, 22.86, 32.00], "prob": 0.55},
            ],
        }
        torch.manual_seed(463)
        pos = env.sample_long_approach_positions(200)
        self.assertEqual(pos.shape, (200, 3))
        is_short = (pos[:, 0] >= 4.89) & (pos[:, 0] <= 5.11)
        is_long = (pos[:, 0] >= 13.61) & (pos[:, 0] <= 13.83)
        self.assertTrue(bool((is_short | is_long).all().item()))
        self.assertGreater(int(is_short.sum().item()), 50)
        self.assertGreater(int(is_long.sum().item()), 50)

        # Verify Jump-L YAML config
        with open(os.path.join(REPO_ROOT, "configs", "stage3a_v46_j1_long_approach_jump.yaml"), "r", encoding="utf-8") as f:
            j1_cfg = yaml.safe_load(f)
        self.assertTrue(str(j1_cfg["train"]["expected_parent_sha256"]).startswith("3bcf33e76582"))
        self.assertEqual(int(j1_cfg["ppo"]["max_iterations"]), 25)
        self.assertAlmostEqual(float(j1_cfg["ppo"]["learning_rate"]), 3.0e-6)
        self.assertEqual(int(j1_cfg["observations"]["num_obs"]), 92)
        self.assertTrue(bool(j1_cfg["residual_policy"]["enabled"]))
        self.assertEqual(j1_cfg["env"]["adaptive_height"]["init_bar_heights_m"], [0.10, 0.10, 0.10])

        # Verify Jump-L selection logic
        sel = select_best_jump_l(
            {
                "baseline": {
                    "j01_1372m_single": {"all_correct_finish_rate": 0.55, "exclusive_terminal_rates": {"physical_fall": 0.0}},
                    "j02_short_red3": {"all_correct_finish_rate": 0.72, "exclusive_terminal_rates": {"physical_fall": 0.01}},
                },
                "JumpL_best": {
                    "j01_1372m_single": {"all_correct_finish_rate": 0.88, "exclusive_terminal_rates": {"physical_fall": 0.01}},
                    "j02_short_red3": {"all_correct_finish_rate": 0.70, "exclusive_terminal_rates": {"physical_fall": 0.01}},
                },
                "JumpL_regressed": {
                    "j01_1372m_single": {"all_correct_finish_rate": 0.95, "exclusive_terminal_rates": {"physical_fall": 0.0}},
                    "j02_short_red3": {"all_correct_finish_rate": 0.40, "exclusive_terminal_rates": {"physical_fall": 0.0}},
                },
            }
        )
        self.assertEqual(sel["selected_candidate"], "JumpL_best")

        # Verify no auto_reset=True in v4.6 scripts
        for rel in ("scripts/train_return_router.py", "scripts/diagnose_stage3_v46.py"):
            with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
                self.assertNotIn("auto_reset=True", f.read())

        # Verify notebook has RUN_STAGE3A_V46_SUITE = True, RUN_STAGE3A_V45_SUITE = False, AUTO_DISCONNECT = True
        with open(os.path.join(REPO_ROOT, "notebooks", "colab_runner.ipynb"), "r", encoding="utf-8") as f:
            nb = json.load(f)
        nb_text = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("RUN_STAGE3A_V46_SUITE = True", nb_text)
        self.assertIn("RUN_STAGE3A_V45_SUITE = False", nb_text)
        self.assertIn("AUTO_DISCONNECT = True", nb_text)

        # Verify stage3a_v46 10+1 publish whitelist dry-run
        with tempfile.TemporaryDirectory() as tmp:
            inbox = os.path.join(tmp, "inbox")
            fake_repo = os.path.join(tmp, "repo")
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(os.path.join(fake_repo, "reports", "audit_logs"), exist_ok=True)
            run_id = "stage3a_v46_j1_long_approach_jump_20261222_235959"
            for fn in [
                f"{run_id}_summary.json",
                f"{run_id}_learning_curve.png",
                f"{run_id}_eval_110m.mp4",
                f"{run_id}_keyframes_110m.png",
                f"{run_id}_eval.mp4",
                f"{run_id}_keyframes.png",
                "diagnose_stage3a_v46_r1a.json",
                "diagnose_stage3a_v46_jump_ablation.json",
                "diagnose_stage3a_v46_x110.json",
                "stage3a_v46_transfer_equivalence.json",
            ]:
                with open(os.path.join(inbox, fn), "w", encoding="utf-8") as f:
                    f.write("{}" if fn.endswith(".json") else "dummy")
            arts = collect_run_artifacts(run_id=run_id, inbox_dir=inbox, runs_dir=None, repo_dir=fake_repo)
            self.assertEqual(len(arts), 10)
            update_main_json_logs(fake_repo, run_id, arts, remote="origin", dry_run=True)
            self.assertEqual(os.listdir(os.path.join(fake_repo, "reports", "audit_logs")), [])


if __name__ == "__main__":
    unittest.main()
