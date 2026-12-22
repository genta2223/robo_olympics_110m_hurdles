"""Stage FINAL Step 2: Synchronized 6-Lane 110m Olympic Arena Renderer with Floating Tags, Live Standings & Dynamic Camera."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from envs.hurdle_env import GO2_JOINT_NAMES  # noqa: E402
from envs.track_builder import _adaptive_bar_color  # noqa: E402
from scripts.collect_final_race_trajectories import load_trajectories_npz  # noqa: E402
from scripts.diagnose_stage3_v3 import _atomic_write_json  # noqa: E402
from scripts.evaluate_110m import StreamingVideoRecorder, save_110m_keyframes_grid  # noqa: E402

LANE_SPACING_M: float = 2.20


def lane_center_y(lane_idx_zero_based: int, num_lanes: int = 6, spacing_m: float = LANE_SPACING_M) -> float:
    """Return lateral Y center for 0-based lane index (symmetric around y=0)."""
    return (float(lane_idx_zero_based) - 0.5 * (num_lanes - 1)) * float(spacing_m)


def project_world_to_screen(
    world_pos: Sequence[float],
    cam_pos: Sequence[float],
    cam_lookat: Sequence[float],
    fov_deg: float,
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    """Project a 3D world point (x, y, z) to 2D pixel coordinates (u, v) via pinhole camera model."""
    p = np.asarray(world_pos, dtype=np.float64)
    c = np.asarray(cam_pos, dtype=np.float64)
    la = np.asarray(cam_lookat, dtype=np.float64)

    fwd = la - c
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-8:
        return None
    fwd /= fwd_norm

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-8:
        return None
    right /= r_norm
    up = np.cross(right, fwd)

    rel = p - c
    z_cam = float(np.dot(rel, fwd))
    if z_cam <= 0.10:
        return None
    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))

    f_y = (0.5 * float(height)) / math.tan(math.radians(float(fov_deg)) * 0.5)
    u = 0.5 * float(width) + (x_cam / z_cam) * f_y
    v = 0.5 * float(height) - (y_cam / z_cam) * f_y
    if u < -120 or u > width + 120 or v < -80 or v > height + 80:
        return None
    return int(round(u)), int(round(v))


def compute_dynamic_camera_pose(
    t_s: float,
    lead_x: float,
    top2_mean_y: float,
    finish_line_x: float = 110.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute target (cam_pos, cam_lookat) across 3 race phases: start panoramic -> mid side-angle -> final duel."""
    if t_s < 4.0:
        pos = np.array([lead_x - 7.5, -9.8, 4.6], dtype=np.float64)
        look = np.array([lead_x + 3.0, 0.0, 0.40], dtype=np.float64)
    elif lead_x < 90.0:
        pos = np.array([lead_x - 3.6, -10.8, 2.75], dtype=np.float64)
        look = np.array([lead_x + 2.6, 0.6, 0.35], dtype=np.float64)
    else:
        pos = np.array([lead_x - 2.3, top2_mean_y - 5.4, 1.50], dtype=np.float64)
        look = np.array([min(lead_x + 1.6, finish_line_x + 0.5), top2_mean_y, 0.32], dtype=np.float64)
    return pos, look


def _short_reason(reason: str) -> str:
    mapping = {
        "bar_contact": "BAR",
        "post_contact": "POST",
        "physical_fall": "FALL",
        "bypass": "BYP",
        "missed_crossing": "MISS",
        "stall": "STALL",
        "out_of_lane": "LANE",
        "timeout": "TIME",
    }
    return mapping.get(reason, reason.upper()[:4])


def _load_mono_font(size: int) -> Any:
    from PIL import ImageFont

    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_final_race_hud(
    frame: np.ndarray,
    lane_states: Sequence[Dict[str, Any]],
    cam_pos: Sequence[float],
    cam_lookat: Sequence[float],
    fov_deg: float,
    race_time_s: float,
    lead_dist_m: float,
    finish_line_x: float = 110.0,
    race_mode: str = "shared_initial_seed_final",
) -> np.ndarray:
    """Render 2D floating overhead tags, top-left live standings, and top-right official race HUD on RGB frame."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_tag = _load_mono_font(12)
    font_hud = _load_mono_font(15)
    font_small = _load_mono_font(13)

    # 1. Floating overhead bib tags (3D -> 2D projection)
    for st in lane_states:
        uv = project_world_to_screen(st["tag_world_pos"], cam_pos, cam_lookat, fov_deg, w, h)
        if uv is None:
            continue
        u, v = uv
        rgb = tuple(int(c) for c in st["color_rgb"])
        status_str = st["mode_label"]  # JUMP / LIMBO / OUT / FIN
        label = f"{st['tag']} | {status_str}"
        box_w = max(116, len(label) * 7 + 14)
        box_h = 22
        x0 = max(4, min(w - box_w - 4, u - box_w // 2))
        y0 = max(4, min(h - box_h - 10, v - box_h - 6))

        bg_alpha = 195 if status_str != "OUT" else 135
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=5,
            fill=(12, 15, 22, bg_alpha),
            outline=(rgb[0], rgb[1], rgb[2], 245),
            width=2,
        )
        # Small downward pointer triangle
        px = max(x0 + 6, min(x0 + box_w - 6, u))
        draw.polygon([(px - 4, y0 + box_h), (px + 4, y0 + box_h), (px, y0 + box_h + 6)], fill=(rgb[0], rgb[1], rgb[2], 235))
        text_col = (245, 248, 255, 255) if status_str != "OUT" else (180, 185, 195, 220)
        draw.text((x0 + 7, y0 + 4), label, fill=text_col, font=font_tag)

    # 2. Top-left Live Standings (1st..6th)
    ranked = sorted(
        lane_states,
        key=lambda s: (
            0 if s["has_finished_now"] else (1 if s["alive_now"] else 2),
            float(s["final_race_time_s"]) if (s["has_finished_now"] and s["final_race_time_s"] is not None) else 1e9,
            -float(s["x_m"]),
        ),
    )
    lb_x0, lb_y0 = 14, 14
    lb_w = 326
    lb_h = 34 + len(ranked) * 23 + 8
    draw.rounded_rectangle(
        [lb_x0, lb_y0, lb_x0 + lb_w, lb_y0 + lb_h],
        radius=8,
        fill=(10, 13, 20, 188),
        outline=(210, 220, 235, 130),
        width=1,
    )
    draw.text((lb_x0 + 12, lb_y0 + 8), "LIVE STANDINGS | 110m FINAL", fill=(255, 225, 115, 255), font=font_small)
    for rank_i, st in enumerate(ranked, start=1):
        ry = lb_y0 + 32 + (rank_i - 1) * 23
        rgb = tuple(int(c) for c in st["color_rgb"])
        draw.rectangle([lb_x0 + 12, ry + 3, lb_x0 + 22, ry + 15], fill=(rgb[0], rgb[1], rgb[2], 255))
        if st["has_finished_now"]:
            rt_str = f"FIN {st['final_race_time_s']:.2f}s" if st["final_race_time_s"] is not None else "FINISHED"
            r_col = (120, 255, 160, 255)
        elif st["alive_now"]:
            rt_str = f"{st['x_m']:5.1f}m ({st['passed_now']}/10)"
            r_col = (235, 240, 248, 255)
        else:
            h_tag = f"H{st['dnf_hurdle_index']}" if st.get("dnf_hurdle_index") else "OUT"
            rt_str = f"DNF ({h_tag} {_short_reason(st['terminal_reason'])})"
            r_col = (255, 125, 125, 235)
        line_txt = f"{rank_i}. {st['tag']:<12s} {rt_str}"
        draw.text((lb_x0 + 28, ry + 1), line_txt, fill=r_col, font=font_small)

    # 3. Top-right Official Race Clock & Irregular Course Banner
    tr_w = 320
    tr_h = 104
    tr_x0 = max(8, w - tr_w - 14)
    tr_y0 = 14
    draw.rounded_rectangle(
        [tr_x0, tr_y0, tr_x0 + tr_w, tr_y0 + tr_h],
        radius=8,
        fill=(10, 13, 20, 192),
        outline=(210, 220, 235, 135),
        width=1,
    )
    mode_badge = "SHARED SEED FINAL" if race_mode == "shared_initial_seed_final" else "SYNCHRONIZED TIME TRIAL"
    draw.text((tr_x0 + 12, tr_y0 + 9), f"RACE TIME: {max(0.0, float(race_time_s)):06.2f} s", fill=(255, 255, 255, 255), font=font_hud)
    draw.text((tr_x0 + 12, tr_y0 + 32), f"LEAD DIST: {max(0.0, float(lead_dist_m)):05.1f} / {int(round(finish_line_x))} m", fill=(140, 245, 255, 255), font=font_hud)
    draw.text((tr_x0 + 12, tr_y0 + 57), "IRREGULAR 110m (Non-Alternating)", fill=(255, 215, 110, 255), font=font_small)
    draw.text((tr_x0 + 12, tr_y0 + 78), f"MODE: {mode_badge}", fill=(195, 205, 220, 240), font=font_tag)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage FINAL: Render synchronized 6-lane 110m Olympic arena video.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to final_race_manifest.json")
    parser.add_argument("--trajectories", type=str, default=None, help="Path to final_race_trajectories.npz")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--fov", type=float, default=42.0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    npz_path = args.trajectories or os.path.join(os.path.dirname(os.path.abspath(args.manifest)), manifest["trajectories_npz"])
    os.makedirs(args.output_dir, exist_ok=True)

    lanes_meta = manifest["lanes"]
    num_lanes = len(lanes_meta)
    trajs = load_trajectories_npz(npz_path, num_lanes=num_lanes)
    dt = float(manifest.get("dt", 0.02))
    course = manifest["course"]
    length_m = float(course["length_m"])
    finish_x = float(course["finish_line_x"])
    hurdle_positions = list(course["hurdle_positions_m"])
    heights_m = list(course["heights_m"])

    import genesis as gs
    import torch

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        show_viewer=False,
    )

    # 1. Tartan stadium floor
    scene.add_entity(
        morph=gs.morphs.Plane(),
        surface=gs.surfaces.Default(color=(0.66, 0.21, 0.15, 1.0), roughness=0.85),
    )

    # 2. White lane boundary lines (7 lines for 6 lanes) + Start & Finish lines
    white_paint = gs.surfaces.Default(color=(0.96, 0.96, 0.96, 1.0), roughness=0.55)
    finish_paint = gs.surfaces.Default(color=(0.98, 0.85, 0.15, 1.0), roughness=0.45)
    total_width = num_lanes * LANE_SPACING_M
    half_total = total_width * 0.5
    line_len = length_m + 6.0
    line_cx = length_m * 0.5

    for b_idx in range(num_lanes + 1):
        ly = -half_total + b_idx * LANE_SPACING_M
        scene.add_entity(
            morph=gs.morphs.Box(size=(line_len, 0.05, 0.004), pos=(line_cx, ly, 0.002), fixed=True, collision=False),
            surface=white_paint,
        )
    scene.add_entity(
        morph=gs.morphs.Box(size=(0.10, total_width, 0.004), pos=(0.0, 0.0, 0.002), fixed=True, collision=False),
        surface=white_paint,
    )
    scene.add_entity(
        morph=gs.morphs.Box(size=(0.16, total_width, 0.004), pos=(finish_x, 0.0, 0.002), fixed=True, collision=False),
        surface=finish_paint,
    )

    # 3. Irregular 10 hurdles x 6 lanes (visual-only, zero physics cost)
    post_surf = gs.surfaces.Default(color=(0.82, 0.84, 0.88, 1.0), roughness=0.5)
    bar_thick = 0.03
    bar_width = 1.55
    post_h = 0.60
    for lane_i in range(num_lanes):
        yc = lane_center_y(lane_i, num_lanes=num_lanes)
        for hx, bh in zip(hurdle_positions, heights_m):
            bar_cz = max(bar_thick * 0.5, float(bh) - 0.5 * bar_thick)
            for sign in (-1.0, 1.0):
                scene.add_entity(
                    morph=gs.morphs.Box(
                        size=(0.035, 0.035, post_h),
                        pos=(float(hx), yc + sign * (bar_width * 0.5), post_h * 0.5),
                        fixed=True,
                        collision=False,
                    ),
                    surface=post_surf,
                )
            scene.add_entity(
                morph=gs.morphs.Box(
                    size=(0.028, bar_width, bar_thick),
                    pos=(float(hx), yc, bar_cz),
                    fixed=True,
                    collision=False,
                ),
                surface=gs.surfaces.Default(color=_adaptive_bar_color(float(bh)), roughness=0.4),
            )

    # 4. 6 color-coded Unitree Go2 robots (one per lane)
    robots: List[Any] = []
    for lane_i, lmeta in enumerate(lanes_meta):
        yc = lane_center_y(lane_i, num_lanes=num_lanes)
        col_rgba = tuple(float(c) for c in lmeta["color_rgba"])
        try:
            rob = scene.add_entity(
                morph=gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(-0.45, yc, 0.42), quat=(1.0, 0.0, 0.0, 0.0)),
                surface=gs.surfaces.Default(color=col_rgba, roughness=0.45),
            )
        except Exception:
            rob = scene.add_entity(
                morph=gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(-0.45, yc, 0.42), quat=(1.0, 0.0, 0.0, 0.0)),
            )
        robots.append(rob)

    cam = scene.add_camera(res=(int(args.width), int(args.height)), pos=(-7.5, -9.8, 4.6), lookat=(3.0, 0.0, 0.4), fov=float(args.fov), GUI=False)
    scene.build(n_envs=1)
    motors_dof_idx = [robots[0].get_joint(name).dof_idx_local for name in GO2_JOINT_NAMES]

    max_frames = max(int(t["base_pos"].shape[0]) for t in trajs)
    # Use earliest start_cross_t among finishing lanes for official race clock zero
    fin_starts = [float(lm["start_cross_t"]) for lm in lanes_meta if lm.get("start_cross_t") is not None]
    clock_zero_t = min(fin_starts) if fin_starts else 0.0

    mp4_path = os.path.join(args.output_dir, "final_race_110m.mp4")
    kf_path = os.path.join(args.output_dir, "final_race_keyframes.png")
    recorder = StreamingVideoRecorder(mp4_path, fps=float(args.fps), stream_write=True, keyframe_stride=max(1, max_frames // 180))

    cam_pos_smooth, cam_look_smooth = compute_dynamic_camera_pose(0.0, -0.45, 0.0, finish_line_x=finish_x)

    print(f"[FINAL RENDER] Rendering {max_frames} frames @ {args.width}x{args.height} ({args.fps}fps) -> {mp4_path}", flush=True)
    for f_i in range(max_frames):
        t_s = f_i * dt
        race_t_now = max(0.0, t_s - clock_zero_t)
        lane_states: List[Dict[str, Any]] = []

        for lane_i, (rob, tr, lmeta) in enumerate(zip(robots, trajs, lanes_meta)):
            n_f = int(tr["base_pos"].shape[0])
            idx = min(f_i, n_f - 1)
            yc = lane_center_y(lane_i, num_lanes=num_lanes)
            bp = tr["base_pos"][idx]
            bq = tr["base_quat"][idx]
            dq = tr["dof_pos"][idx]
            world_p = np.array([float(bp[0]), float(bp[1]) + yc, float(bp[2])], dtype=np.float32)

            rob.set_pos(torch.tensor(world_p, device=device, dtype=torch.float32).unsqueeze(0))
            rob.set_quat(torch.tensor(bq, device=device, dtype=torch.float32).unsqueeze(0))
            rob.set_dofs_position(
                torch.tensor(dq, device=device, dtype=torch.float32).unsqueeze(0),
                dofs_idx_local=motors_dof_idx,
            )

            still_running = f_i < (n_f - 1)
            has_finished_now = bool(lmeta["finished"]) and (not still_running)
            alive_now = still_running or has_finished_now
            if has_finished_now:
                mode_lbl = "FIN"
            elif not still_running:
                mode_lbl = "OUT"
            else:
                mode_lbl = "LIMBO" if float(tr["gate"][idx]) >= 0.5 else "JUMP"

            lane_states.append(
                {
                    "lane_index": lmeta["lane_index"],
                    "tag": lmeta["tag"],
                    "name": lmeta["name"],
                    "color_rgb": lmeta["color_rgb"],
                    "x_m": float(bp[0]),
                    "y_world": float(world_p[1]),
                    "passed_now": int(tr["passed_count"][idx]),
                    "alive_now": alive_now,
                    "has_finished_now": has_finished_now,
                    "mode_label": mode_lbl,
                    "final_race_time_s": lmeta.get("race_time_s"),
                    "terminal_reason": lmeta["terminal_reason"],
                    "dnf_hurdle_index": lmeta.get("dnf_hurdle_index"),
                    "tag_world_pos": [float(world_p[0]), float(world_p[1]), float(world_p[2]) + 0.38],
                }
            )

        # Dynamic camera tracking top-2 leaders
        by_x = sorted(lane_states, key=lambda s: float(s["x_m"]), reverse=True)
        lead_x = float(by_x[0]["x_m"])
        top2_y = float(np.mean([by_x[0]["y_world"], by_x[min(1, len(by_x) - 1)]["y_world"]]))
        tgt_pos, tgt_look = compute_dynamic_camera_pose(t_s, lead_x, top2_y, finish_line_x=finish_x)
        alpha = 0.08 if f_i > 0 else 1.0
        cam_pos_smooth = (1.0 - alpha) * cam_pos_smooth + alpha * tgt_pos
        cam_look_smooth = (1.0 - alpha) * cam_look_smooth + alpha * tgt_look

        if hasattr(scene, "visualizer") and scene.visualizer is not None:
            scene.visualizer.update()
        cam.set_pose(pos=tuple(cam_pos_smooth.tolist()), lookat=tuple(cam_look_smooth.tolist()))
        rgb = cam.render(rgb=True)[0]
        if isinstance(rgb, torch.Tensor):
            rgb = rgb.detach().cpu().numpy()

        hud_frame = draw_final_race_hud(
            np.asarray(rgb, dtype=np.uint8),
            lane_states=lane_states,
            cam_pos=cam_pos_smooth,
            cam_lookat=cam_look_smooth,
            fov_deg=float(args.fov),
            race_time_s=race_t_now,
            lead_dist_m=lead_x,
            finish_line_x=finish_x,
            race_mode=str(manifest.get("mode", "shared_initial_seed_final")),
        )
        recorder.append_frame(hud_frame, race_time_s=race_t_now)

        if f_i > 0 and f_i % 500 == 0:
            print(f"  [FINAL RENDER] frame {f_i}/{max_frames} (lead_x={lead_x:.1f}m, t={race_t_now:.1f}s)", flush=True)

    total_written = recorder.close()
    ok_kf, kf_labels = save_110m_keyframes_grid(
        recorder.sampled_frames, recorder.sampled_meta, kf_path, run_id=manifest["run_id"], num_frames=12
    )
    if not ok_kf:
        raise RuntimeError(f"Failed to save final race keyframes: {kf_path}")

    # Final standings summary JSON
    final_standings = sorted(
        lanes_meta,
        key=lambda m: (
            0 if m["finished"] else 1,
            float(m["race_time_s"]) if (m["finished"] and m["race_time_s"] is not None) else 1e9,
            -float(m["final_x_m"]),
        ),
    )
    results_payload = {
        "run_id": manifest["run_id"],
        "stage": "stage_final_irregular_110m",
        "mode": manifest["mode"],
        "common_seed": manifest.get("common_seed"),
        "base_seed": manifest.get("base_seed"),
        "course": course,
        "video_path": mp4_path,
        "keyframes_path": kf_path,
        "resolution": [int(args.width), int(args.height)],
        "fps": int(args.fps),
        "num_frames": int(total_written),
        "keyframe_labels": kf_labels,
        "standings": [
            {
                "rank": r_i,
                "lane_index": m["lane_index"],
                "tag": m["tag"],
                "generation": m["generation"],
                "color_name": m["color_name"],
                "seed_used": m["seed_used"],
                "finished": m["finished"],
                "all_correct_finish": m["all_correct_finish"],
                "race_time_s": m["race_time_s"],
                "episode_time_s": m["episode_time_s"],
                "final_x_m": m["final_x_m"],
                "passed_total": m["passed_total"],
                "terminal_reason": m["terminal_reason"],
                "dnf_hurdle_index": m.get("dnf_hurdle_index"),
            }
            for r_i, m in enumerate(final_standings, start=1)
        ],
    }
    res_path = os.path.join(args.output_dir, "final_race_results.json")
    _atomic_write_json(res_path, results_payload)

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        for p in (res_path, kf_path):
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(args.audit_inbox_dir, os.path.basename(p)))

    print(f"[FINAL RENDER] Complete! {total_written} frames -> {mp4_path} | results -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
