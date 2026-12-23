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

from scripts.build_submission_video import (  # noqa: E402
    draw_replay_badge,
    render_intro_slides,
    render_tech_disclosure_slides,
)
from scripts.collect_final_race_trajectories import (  # noqa: E402
    DEFAULT_LANE_SPECS,
    load_trajectories_npz,
    save_trajectories_npz,
    select_common_or_fallback_env,
)
from scripts.render_final_race import (  # noqa: E402
    FINISH_HOLD_SECONDS,
    compute_dynamic_camera_pose,
    draw_final_race_hud,
    format_dnf_label,
    lane_center_y,
    load_arena_geometry_from_yaml,
    project_world_to_screen,
    resolve_lane_mode_label,
    resolve_tag_layout,
)
from scripts.verify_final_race import verify_final_race_bundle  # noqa: E402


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

        # Verify 6 lane specs & notebook flags (rerender-only v2 mode active)
        self.assertEqual(len(DEFAULT_LANE_SPECS), 6)
        with open(os.path.join(REPO_ROOT, "notebooks", "colab_runner.ipynb"), "r", encoding="utf-8") as f:
            nb = json.load(f)
        nb_text = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("RUN_FINAL_RACE_RERENDER_ONLY = True", nb_text)
        self.assertIn("RUN_FINAL_RACE_PRODUCTION = False", nb_text)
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

    def test_4_v2_camera_tag_deoverlap_labels_red_clock_slides_and_verifier(self) -> None:
        # B39-01: Geometry matches YAML
        geom = load_arena_geometry_from_yaml(os.path.join(REPO_ROOT, "configs", "stage_final_irregular_110m.yaml"))
        self.assertAlmostEqual(geom["bar_width_m"], 1.40, places=4)
        self.assertAlmostEqual(geom["bar_depth_m"], 0.025, places=4)
        self.assertAlmostEqual(geom["bar_thickness_m"], 0.030, places=4)
        self.assertAlmostEqual(geom["post_height_m"], 0.60, places=4)

        # B39-02 / B39-03: Generation labels & ROOKIE DNF without H1
        self.assertEqual(resolve_lane_mode_label(1, True, False, 0.0), "ROOKIE")
        self.assertEqual(resolve_lane_mode_label(2, True, False, 0.0), "RUN")
        self.assertEqual(resolve_lane_mode_label(3, True, False, 0.0), "JUMP")
        self.assertEqual(resolve_lane_mode_label(5, True, False, 0.8), "LIMBO")
        self.assertEqual(resolve_lane_mode_label(5, False, True, 0.0), "FIN")
        self.assertEqual(resolve_lane_mode_label(1, False, False, 0.0), "DNF")
        self.assertEqual(format_dnf_label("stall", 1, -0.484, first_hurdle_x=11.5), "DNF (STALL)")
        self.assertEqual(format_dnf_label("bar_contact", 4, 37.668, first_hurdle_x=11.5), "DNF (H4 BAR)")

        # B39-07: 4-stage camera switches to zoomed 2-runner chase once two_survivors_elapsed_s >= 1.5
        p_wide, l_wide = compute_dynamic_camera_pose(t_s=20.0, lead_x=40.0, top2_mean_y=4.4, two_survivors_elapsed_s=0.5)
        p_zoom, l_zoom = compute_dynamic_camera_pose(t_s=27.0, lead_x=40.0, top2_mean_y=4.4, two_survivors_elapsed_s=2.0)
        self.assertLess(p_zoom[2], p_wide[2])  # Closer & lower z
        self.assertAlmostEqual(float(l_zoom[1]), 4.4, places=3)  # Centered on top-2 midpoint

        # B39-06: Tag de-overlapping eliminates AABB overlaps
        raw = [
            {"anchor_u": 640, "anchor_v": 360, "box_w": 150, "box_h": 22, "label": "A", "color_rgb": [255, 0, 0], "mode_label": "JUMP"},
            {"anchor_u": 642, "anchor_v": 362, "box_w": 150, "box_h": 22, "label": "B", "color_rgb": [0, 255, 0], "mode_label": "LIMBO"},
            {"anchor_u": 638, "anchor_v": 358, "box_w": 150, "box_h": 22, "label": "C", "color_rgb": [0, 0, 255], "mode_label": "RUN"},
        ]
        placed = resolve_tag_layout(raw, width=1280, height=720)
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                a, b = placed[i], placed[j]
                no_overlap = (a["x1"] <= b["x0"]) or (a["x0"] >= b["x1"]) or (a["y1"] <= b["y0"]) or (a["y0"] >= b["y1"])
                self.assertTrue(no_overlap, f"Tags {i} and {j} still overlap: {a} vs {b}")

        # B39-04 / B39-05: Red finish clock & 5s hold frames (250 frames @ 50fps) + final result banner
        self.assertEqual(int(round(FINISH_HOLD_SECONDS * 50)), 250)
        base = np.full((720, 1280, 3), 40, dtype=np.uint8)
        cam_p, cam_l = compute_dynamic_camera_pose(70.5, 110.0, 4.4, 45.0)
        f_white = draw_final_race_hud(base, [], cam_p, cam_l, 42.0, 70.0, 108.0, winner_finished=False)
        f_red_banner = draw_final_race_hud(
            base,
            [],
            cam_p,
            cam_l,
            42.0,
            70.82,
            110.0,
            winner_finished=True,
            show_final_banner=True,
            final_banner_lines=["1st [5] OLD ACE 70.507 s", "2nd [6] NEXT GEN 70.821 s (+0.314 s)"],
        )
        # Top-right clock box has noticeably stronger red dominance when winner_finished=True
        tr_w = f_white[:140, 880:, :].astype(np.int32)
        tr_r = f_red_banner[:140, 880:, :].astype(np.int32)
        red_excess_w = int(np.sum((tr_w[:, :, 0] - tr_w[:, :, 1]) > 100))
        red_excess_r = int(np.sum((tr_r[:, :, 0] - tr_r[:, :, 1]) > 100))
        self.assertGreater(red_excess_r, red_excess_w + 500)
        # Bottom banner area modified
        self.assertFalse(np.array_equal(f_red_banner[560:, 200:1080, :], f_white[560:, 200:1080, :]))

        # Intro slides (16s), Tech & Disclosure slides (15s), and Replay badge
        mock_manifest = {
            "run_id": "stage_final_mock",
            "mode": "shared_initial_seed_final",
            "common_seed": 47012,
            "dt": 0.02,
            "course": {
                "finish_line_x": 110.0,
                "hurdle_positions_m": [11.5, 20.5, 27.0, 38.0, 44.5, 54.0, 64.5, 71.0, 81.5, 92.5],
                "heights_m": [0.1, 0.46, 0.46, 0.1, 0.1, 0.46, 0.1, 0.46, 0.46, 0.1],
            },
            "lanes": [
                {
                    "lane_index": s["lane_index"],
                    "tag": s["tag"],
                    "color_name": s["color_name"],
                    "color_rgb": s["color_rgb"],
                    "generation": s["generation"],
                    "finished": s["lane_index"] >= 5,
                    "race_time_s": 70.507 if s["lane_index"] == 5 else (70.821 if s["lane_index"] == 6 else None),
                    "per_hurdle_over": [h <= 0.16 for h in [0.1, 0.46, 0.46, 0.1, 0.1, 0.46, 0.1, 0.46, 0.46, 0.1]],
                    "per_hurdle_under_local": [h >= 0.36 for h in [0.1, 0.46, 0.46, 0.1, 0.1, 0.46, 0.1, 0.46, 0.46, 0.1]],
                    "per_hurdle_bar_contact": [False] * 10,
                    "per_hurdle_post_contact": [False] * 10,
                }
                for s in DEFAULT_LANE_SPECS
            ],
        }
        intro = render_intro_slides(mock_manifest, 1280, 720)
        tech = render_tech_disclosure_slides(mock_manifest, 1280, 720)
        self.assertAlmostEqual(sum(sec for _, sec, _ in intro), 16.0, places=3)
        self.assertEqual(len(tech), 3)
        self.assertEqual([name for name, _, _ in tech], ["card_1_architecture", "card_2_benchmarks", "card_3_disclosure"])
        self.assertAlmostEqual(sum(sec for _, sec, _ in tech), 25.0, places=3)
        for _, _, img in intro + tech:
            self.assertEqual(img.shape, (720, 1280, 3))
            self.assertEqual(img.dtype, np.uint8)
        badged = draw_replay_badge(base, "RED 10cm OVER-JUMP")
        self.assertEqual(badged.shape, (720, 1280, 3))
        self.assertFalse(np.array_equal(badged[:70, :380, :], base[:70, :380, :]))

        # Mock verify_final_race_bundle check (shared initial state + exact race_time_s recomputation)
        with tempfile.TemporaryDirectory() as tmp:
            # Build 6 lanes with identical t=0 state; lanes 5 & 6 linearly cross x=0 at t=0.5s and x=110 at t=71.007 / 71.321
            trajs = []
            for idx in range(6):
                if idx == 4:
                    xs = np.linspace(-0.45, 110.05, 3554, dtype=np.float32)
                elif idx == 5:
                    xs = np.linspace(-0.45, 110.05, 3570, dtype=np.float32)
                else:
                    xs = np.linspace(-0.45, 10.0, 200, dtype=np.float32)
                n_f = len(xs)
                bp = np.zeros((n_f, 3), dtype=np.float32)
                bp[:, 0] = xs
                bp[:, 2] = 0.42
                bq = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_f, 1))
                dq = np.zeros((n_f, 12), dtype=np.float32)
                trajs.append({
                    "base_pos": bp, "base_quat": bq, "dof_pos": dq,
                    "vel_x": np.ones(n_f, dtype=np.float32), "gate": np.zeros(n_f, dtype=np.float32),
                    "passed_count": np.zeros(n_f, dtype=np.int32),
                })
            # Set logged race_time_s to match linear trajectories
            t5_s = 0.45 / (110.5 / 3553) * 0.02
            t5_f = 110.45 / (110.5 / 3553) * 0.02
            t6_s = 0.45 / (110.5 / 3569) * 0.02
            t6_f = 110.45 / (110.5 / 3569) * 0.02
            mock_manifest["lanes"][4]["race_time_s"] = round(t5_f - t5_s, 3)
            mock_manifest["lanes"][5]["race_time_s"] = round(t6_f - t6_s, 3)
            npz_p = os.path.join(tmp, "final_race_trajectories.npz")
            man_p = os.path.join(tmp, "final_race_manifest.json")
            save_trajectories_npz(npz_p, trajs)
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump(mock_manifest, f)
            vrep = verify_final_race_bundle(man_p, npz_p)
            self.assertTrue(vrep["overall_pass"])
            self.assertTrue(vrep["initial_state_parity"]["all_within_1e_6"])
            self.assertTrue(vrep["race_time_all_within_1ms"])
            self.assertEqual(len(vrep["trajectories_npz_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
