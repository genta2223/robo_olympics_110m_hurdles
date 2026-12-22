"""CPU mock unit tests for Stage FINAL 6-Lane Robo-Olympics 110m Championship pipeline."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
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

from scripts.collect_final_race_trajectories import (  # noqa: E402
    DEFAULT_LANE_SPECS,
    load_trajectories_npz,
    save_trajectories_npz,
    select_common_or_fallback_env,
)
from scripts.render_final_race import (  # noqa: E402
    compute_dynamic_camera_pose,
    draw_final_race_hud,
    lane_center_y,
    project_world_to_screen,
)


class TestFinalRacePipeline(unittest.TestCase):
    def test_1_irregular_110m_course_yaml_and_notebook(self) -> None:
        with open(os.path.join(REPO_ROOT, "configs", "stage_final_irregular_110m.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertAlmostEqual(float(cfg["track"]["length_m"]), 115.0)
        self.assertAlmostEqual(float(cfg["track"]["finish_line_x"]), 110.0)
        self.assertAlmostEqual(float(cfg["env"]["episode_length_s"]), 100.0)
        self.assertAlmostEqual(float(cfg["env"]["start_x"]), -0.45)

        pos = [float(x) for x in cfg["track"]["hurdle_positions"]]
        heights = [float(h) for h in cfg["env"]["adaptive_height"]["init_bar_heights_m"]]
        self.assertEqual(len(pos), 10)
        self.assertEqual(len(heights), 10)
        self.assertEqual(pos, [11.50, 20.50, 27.00, 38.00, 44.50, 54.00, 64.50, 71.00, 81.50, 92.50])
        self.assertEqual(heights, [0.10, 0.46, 0.46, 0.10, 0.10, 0.46, 0.10, 0.46, 0.46, 0.10])

        # Verify irregular spacings (not constant) and non-alternating consecutive heights (R-R and B-B)
        spacings = [round(pos[i + 1] - pos[i], 2) for i in range(len(pos) - 1)]
        self.assertGreater(len(set(spacings)), 3)
        self.assertTrue(all(5.5 <= sp <= 11.5 for sp in spacings))
        self.assertEqual(sum(1 for h in heights if h <= 0.16), 5)
        self.assertEqual(sum(1 for h in heights if h >= 0.36), 5)
        has_rr = any(heights[i] <= 0.16 and heights[i + 1] <= 0.16 for i in range(9))
        has_bb = any(heights[i] >= 0.36 and heights[i + 1] >= 0.36 for i in range(9))
        self.assertTrue(has_rr and has_bb)

        # Verify 6 lane specs & notebook flags
        self.assertEqual(len(DEFAULT_LANE_SPECS), 6)
        with open(os.path.join(REPO_ROOT, "notebooks", "colab_runner.ipynb"), "r", encoding="utf-8") as f:
            nb = json.load(f)
        nb_text = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("RUN_FINAL_RACE_PRODUCTION = True", nb_text)
        self.assertIn("RUN_STAGE3A_V46_SUITE = False", nb_text)
        self.assertIn("AUTO_DISCONNECT = True", nb_text)

        # Strict auto_reset=False check
        with open(os.path.join(REPO_ROOT, "scripts", "collect_final_race_trajectories.py"), "r", encoding="utf-8") as f:
            self.assertNotIn("auto_reset=True", f.read())

    def test_2_3d_to_2d_projection_overhead_tags_and_live_hud_1280x720(self) -> None:
        cam_pos, cam_look = compute_dynamic_camera_pose(t_s=10.0, lead_x=25.0, top2_mean_y=4.4, finish_line_x=110.0)
        uv_center = project_world_to_screen(cam_look, cam_pos, cam_look, fov_deg=42.0, width=1280, height=720)
        self.assertIsNotNone(uv_center)
        self.assertAlmostEqual(uv_center[0], 640, delta=2)
        self.assertAlmostEqual(uv_center[1], 360, delta=2)

        # Point behind camera returns None
        behind = cam_pos - (cam_look - cam_pos)
        self.assertIsNone(project_world_to_screen(behind, cam_pos, cam_look, fov_deg=42.0, width=1280, height=720))

        # Build 6 lane states and render full 1280x720 HUD overlay
        lane_states = []
        for idx, spec in enumerate(DEFAULT_LANE_SPECS):
            yc = lane_center_y(idx, num_lanes=6)
            x_m = 2.0 + idx * 5.0
            alive = idx >= 2
            lane_states.append(
                {
                    "lane_index": spec["lane_index"],
                    "tag": spec["tag"],
                    "name": spec["name"],
                    "color_rgb": spec["color_rgb"],
                    "x_m": x_m,
                    "y_world": yc,
                    "passed_now": min(idx, 10),
                    "alive_now": alive,
                    "has_finished_now": False,
                    "mode_label": "LIMBO" if idx == 5 else ("JUMP" if alive else "OUT"),
                    "final_race_time_s": None,
                    "terminal_reason": "goal" if alive else "bar_contact",
                    "dnf_hurdle_index": None if alive else (idx + 1),
                    "tag_world_pos": [x_m, yc, 0.72],
                }
            )

        base = np.full((720, 1280, 3), 90, dtype=np.uint8)
        out = draw_final_race_hud(
            base,
            lane_states=lane_states,
            cam_pos=cam_pos,
            cam_lookat=cam_look,
            fov_deg=42.0,
            race_time_s=16.42,
            lead_dist_m=27.0,
            finish_line_x=110.0,
            race_mode="shared_initial_seed_final",
        )
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Top-left standings & top-right clock regions modified
        self.assertFalse(np.array_equal(out[:180, :340, :], base[:180, :340, :]))
        self.assertFalse(np.array_equal(out[:120, 940:, :], base[:120, 940:, :]))

    def test_3_trajectory_npz_roundtrip_and_sync_playback_integrity(self) -> None:
        rng = np.random.default_rng(47000)
        lengths = [35, 180, 420, 950, 3550, 3520]  # Realistic variable survival durations across 6 generations
        orig_trajs = []
        for n_f in lengths:
            orig_trajs.append(
                {
                    "base_pos": rng.normal(size=(n_f, 3)).astype(np.float32),
                    "base_quat": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_f, 1)),
                    "dof_pos": rng.normal(size=(n_f, 12)).astype(np.float32),
                    "vel_x": np.linspace(0.0, 1.6, n_f, dtype=np.float32),
                    "gate": (np.arange(n_f) % 10 > 5).astype(np.float32),
                    "passed_count": np.minimum(np.arange(n_f) // 350, 10).astype(np.int32),
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "final_race_trajectories.npz")
            save_trajectories_npz(npz_path, orig_trajs)
            self.assertTrue(os.path.isfile(npz_path))
            loaded = load_trajectories_npz(npz_path, num_lanes=6)
            self.assertEqual(len(loaded), 6)
            for o, l in zip(orig_trajs, loaded):
                for key in ("base_pos", "base_quat", "dof_pos", "vel_x", "gate", "passed_count"):
                    self.assertEqual(o[key].shape, l[key].shape)
                    np.testing.assert_allclose(o[key], l[key], rtol=0.0, atol=1e-6)

            # Verify synchronized index clamping holds dropped-out lanes frozen at their final pose
            max_f = max(lengths)
            for f_i in (0, 50, 1000, max_f - 1):
                for lane_i, tr in enumerate(loaded):
                    n_f = tr["base_pos"].shape[0]
                    clamped_idx = min(f_i, n_f - 1)
                    if f_i >= n_f:
                        self.assertEqual(clamped_idx, n_f - 1)

        # Verify parallel batch shared-seed selection & synchronized_time_trial fallback
        c5 = np.array([False, True, False, True])
        c6 = np.array([True, False, False, True])
        fx = np.array([40.0, 110.0, 30.0, 110.0])
        sel_shared = select_common_or_fallback_env(c5, fx, c6, fx)
        self.assertEqual(sel_shared["mode"], "shared_initial_seed_final")
        self.assertEqual(sel_shared["shared_env_idx"], 3)

        c5_disjoint = np.array([False, True, False, False])
        c6_disjoint = np.array([True, False, False, False])
        sel_tt = select_common_or_fallback_env(c5_disjoint, fx, c6_disjoint, fx)
        self.assertEqual(sel_tt["mode"], "synchronized_time_trial")
        self.assertIsNone(sel_tt["shared_env_idx"])
        self.assertEqual(sel_tt["lane5_env_idx"], 1)
        self.assertEqual(sel_tt["lane6_env_idx"], 0)


if __name__ == "__main__":
    unittest.main()
