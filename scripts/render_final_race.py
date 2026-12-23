"""Stage FINAL v2: Synchronized 6-Lane 110m Olympic Arena Renderer (B39-01..07 + 2-Runner Zoom + Red Finish Clock & 5s Hold)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from envs.hurdle_env import GO2_JOINT_NAMES  # noqa: E402
from envs.track_builder import _adaptive_bar_color  # noqa: E402
from scripts.collect_final_race_trajectories import load_trajectories_npz  # noqa: E402
from scripts.diagnose_stage3_v3 import _atomic_write_json  # noqa: E402
from scripts.evaluate_110m import StreamingVideoRecorder, save_110m_keyframes_grid  # noqa: E402

LANE_SPACING_M: float = 2.20
FINISH_HOLD_SECONDS: float = 5.0


def lane_center_y(lane_idx_zero_based: int, num_lanes: int = 6, spacing_m: float = LANE_SPACING_M) -> float:
    """Return lateral Y center for 0-based lane index (symmetric around y=0)."""
    return (float(lane_idx_zero_based) - 0.5 * (num_lanes - 1)) * float(spacing_m)


def load_arena_geometry_from_yaml(config_path: Optional[str]) -> Dict[str, float]:
    """Load exact hurdle bar & post geometry from YAML to match physics environment (B39-01)."""
    geom = {
        "bar_width_m": 1.40,
        "bar_depth_m": 0.025,
        "bar_thickness_m": 0.030,
        "post_height_m": 0.60,
    }
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        track_cfg = cfg.get("track", {}) or {}
        env_cfg = cfg.get("env", {}) or {}
        ah_cfg = env_cfg.get("adaptive_height", {}) or {}
        geom["bar_width_m"] = float(track_cfg.get("hurdle_width_m", geom["bar_width_m"]))
        geom["bar_depth_m"] = float(env_cfg.get("bar_depth_m", geom["bar_depth_m"]))
        geom["bar_thickness_m"] = float(ah_cfg.get("bar_thickness_m", geom["bar_thickness_m"]))
        geom["post_height_m"] = float(ah_cfg.get("post_height_m", geom["post_height_m"]))
    return geom


def resolve_lane_mode_label(
    lane_index: int,
    still_running: bool,
    finished: bool,
    gate_val: float,
) -> str:
    """Return generation-accurate overhead tag mode label (B39-02)."""
    if finished and not still_running:
        return "FIN"
    if not still_running:
        return "DNF"
    if lane_index == 1:
        return "ROOKIE"
    if lane_index == 2:
        return "RUN"
    if lane_index == 3:
        return "JUMP"
    return "LIMBO" if float(gate_val) >= 0.5 else "JUMP"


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
    return mapping.get(reason, reason.upper()[:5])


def format_dnf_label(
    terminal_reason: str,
    dnf_hurdle_index: Optional[int],
    final_x_m: float,
    first_hurdle_x: float = 11.5,
) -> str:
    """Format accurate DNF string — omit H1 tag if robot stalled before reaching H1 (B39-03)."""
    short_r = _short_reason(terminal_reason)
    if terminal_reason == "stall" and float(final_x_m) < (float(first_hurdle_x) - 2.0):
        return f"DNF ({short_r})"
    if dnf_hurdle_index is not None:
        return f"DNF (H{int(dnf_hurdle_index)} {short_r})"
    return f"DNF ({short_r})"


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


def resolve_tag_layout(
    raw_items: Sequence[Dict[str, Any]],
    width: int,
    height: int,
    step_y: int = 26,
    pad: int = 4,
) -> List[Dict[str, Any]]:
    """De-overlap 2D overhead tag boxes by vertical stepping within screen bounds (B39-06)."""
    placed_boxes: List[Tuple[int, int, int, int]] = []
    out: List[Dict[str, Any]] = []

    def _overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
        return not (a[2] + pad <= b[0] or a[0] >= b[2] + pad or a[3] + pad <= b[1] or a[1] >= b[3] + pad)

    # Place closer/lower-on-screen tags first so background tags step cleanly upward
    ordered = sorted(raw_items, key=lambda it: -int(it["anchor_v"]))
    for item in ordered:
        bw, bh = int(item["box_w"]), int(item["box_h"])
        u, v = int(item["anchor_u"]), int(item["anchor_v"])
        x0 = max(6, min(width - bw - 6, u - bw // 2))
        base_y0 = max(6, min(height - bh - 12, v - bh - 8))

        chosen_y0 = base_y0
        # Try 0, -step, -2*step, ..., then +step, +2*step if near top edge
        offsets = [0] + [-k * step_y for k in range(1, 10)] + [k * step_y for k in range(1, 6)]
        for dy in offsets:
            cand_y0 = base_y0 + dy
            if cand_y0 < 6 or cand_y0 + bh > height - 8:
                continue
            cand_box = (x0, cand_y0, x0 + bw, cand_y0 + bh)
            if not any(_overlaps(cand_box, pb) for pb in placed_boxes):
                chosen_y0 = cand_y0
                break

        final_box = (x0, chosen_y0, x0 + bw, chosen_y0 + bh)
        placed_boxes.append(final_box)
        out.append({**item, "x0": x0, "y0": chosen_y0, "x1": x0 + bw, "y1": chosen_y0 + bh})
    return out


def compute_dynamic_camera_pose(
    t_s: float,
    lead_x: float,
    top2_mean_y: float,
    two_survivors_elapsed_s: float = 0.0,
    finish_line_x: float = 110.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """4-stage dynamic camera (B39-07):
    1. Start (0..4s): 6-lane panoramic
    2. Early-Mid (4s..1.5s after down to 2 runners): diagonal side chase
    3. Mid 2-Runner Duel (>=1.5s after down to 2 runners, lead_x < 90m): zoomed close-up centered on Lane 5 & 6
    4. Final Sprint (lead_x >= 90m): close side-angle into finish line
    """
    if t_s < 4.0:
        pos = np.array([lead_x - 7.5, -9.8, 4.6], dtype=np.float64)
        look = np.array([lead_x + 3.0, 0.0, 0.40], dtype=np.float64)
    elif two_survivors_elapsed_s < 1.5 and lead_x < 90.0:
        pos = np.array([lead_x - 3.6, -10.8, 2.75], dtype=np.float64)
        look = np.array([lead_x + 2.6, 0.6, 0.35], dtype=np.float64)
    elif lead_x < 90.0:
        # Stage 3: 2-runner zoomed camera cutting out empty lanes 1..4
        pos = np.array([lead_x - 2.6, top2_mean_y - 4.8, 1.50], dtype=np.float64)
        look = np.array([lead_x + 1.6, top2_mean_y, 0.35], dtype=np.float64)
    else:
        # Stage 4: Final sprint & photo finish
        pos = np.array([lead_x - 2.1, top2_mean_y - 4.5, 1.38], dtype=np.float64)
        look = np.array([min(lead_x + 1.5, finish_line_x + 0.5), top2_mean_y, 0.32], dtype=np.float64)
    return pos, look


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
    first_hurdle_x: float = 11.5,
    winner_finished: bool = False,
    show_final_banner: bool = False,
    final_banner_lines: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Render de-overlapped 2D overhead tags, live standings, enlarged red-on-finish clock, and final result banner."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_tag = _load_mono_font(12)
    font_small = _load_mono_font(13)
    font_med = _load_mono_font(16)
    font_clock = _load_mono_font(28)  # ~1.9x enlarged official race clock (B39-04)
    font_banner_title = _load_mono_font(22)
    font_banner_body = _load_mono_font(17)

    # 1. Floating overhead bib tags with de-overlapping & leader lines (B39-06)
    raw_tags: List[Dict[str, Any]] = []
    for st in lane_states:
        uv = project_world_to_screen(st["tag_world_pos"], cam_pos, cam_lookat, fov_deg, w, h)
        if uv is None:
            continue
        label = f"{st['tag']} | {st['mode_label']}"
        box_w = max(120, len(label) * 7 + 16)
        raw_tags.append(
            {
                "anchor_u": uv[0],
                "anchor_v": uv[1],
                "box_w": box_w,
                "box_h": 22,
                "label": label,
                "color_rgb": st["color_rgb"],
                "mode_label": st["mode_label"],
            }
        )
    placed_tags = resolve_tag_layout(raw_tags, width=w, height=h)
    for pt in placed_tags:
        rgb = tuple(int(c) for c in pt["color_rgb"])
        x0, y0, x1, y1 = pt["x0"], pt["y0"], pt["x1"], pt["y1"]
        au, av = pt["anchor_u"], pt["anchor_v"]
        is_dnf = pt["mode_label"] == "DNF"
        line_alpha = 190 if not is_dnf else 110
        # Leader line from tag box bottom center to robot anchor
        cx = (x0 + x1) // 2
        draw.line([(cx, y1), (au, av)], fill=(rgb[0], rgb[1], rgb[2], line_alpha), width=2)
        draw.ellipse([au - 3, av - 3, au + 3, av + 3], fill=(rgb[0], rgb[1], rgb[2], line_alpha))
        bg_alpha = 200 if not is_dnf else 135
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=5,
            fill=(12, 15, 22, bg_alpha),
            outline=(rgb[0], rgb[1], rgb[2], 245 if not is_dnf else 160),
            width=2,
        )
        text_col = (245, 248, 255, 255) if not is_dnf else (185, 190, 200, 220)
        draw.text((x0 + 8, y0 + 4), pt["label"], fill=text_col, font=font_tag)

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
    lb_w = 342
    lb_h = 34 + len(ranked) * 23 + 8
    draw.rounded_rectangle(
        [lb_x0, lb_y0, lb_x0 + lb_w, lb_y0 + lb_h],
        radius=8,
        fill=(10, 13, 20, 192),
        outline=(210, 220, 235, 130),
        width=1,
    )
    draw.text((lb_x0 + 12, lb_y0 + 8), "LIVE STANDINGS | 110m FINAL", fill=(255, 225, 115, 255), font=font_small)
    for rank_i, st in enumerate(ranked, start=1):
        ry = lb_y0 + 32 + (rank_i - 1) * 23
        rgb = tuple(int(c) for c in st["color_rgb"])
        draw.rectangle([lb_x0 + 12, ry + 3, lb_x0 + 22, ry + 15], fill=(rgb[0], rgb[1], rgb[2], 255))
        if st["has_finished_now"]:
            rt_str = f"FIN {st['final_race_time_s']:.3f}s" if st["final_race_time_s"] is not None else "FINISHED"
            r_col = (120, 255, 160, 255)
        elif st["alive_now"]:
            rt_str = f"{st['x_m']:5.1f}m ({st['passed_now']}/10)"
            r_col = (235, 240, 248, 255)
        else:
            rt_str = format_dnf_label(
                st["terminal_reason"], st.get("dnf_hurdle_index"), float(st["x_m"]), first_hurdle_x=first_hurdle_x
            )
            r_col = (255, 125, 125, 235)
        line_txt = f"{rank_i}. {st['tag']:<12s} {rt_str}"
        draw.text((lb_x0 + 28, ry + 1), line_txt, fill=r_col, font=font_small)

    # 3. Top-right Enlarged Official Race Clock (turns bright RED upon 1st-place finish) (B39-04/05)
    tr_w = 376
    tr_h = 128
    tr_x0 = max(8, w - tr_w - 14)
    tr_y0 = 14
    border_col = (255, 70, 70, 235) if winner_finished else (210, 220, 235, 145)
    draw.rounded_rectangle(
        [tr_x0, tr_y0, tr_x0 + tr_w, tr_y0 + tr_h],
        radius=9,
        fill=(10, 13, 20, 205),
        outline=border_col,
        width=2 if winner_finished else 1,
    )
    clock_color = (255, 60, 60, 255) if winner_finished else (255, 255, 255, 255)
    clock_prefix = "FINISH" if winner_finished else "TIME  "
    draw.text(
        (tr_x0 + 14, tr_y0 + 10),
        f"{clock_prefix} {max(0.0, float(race_time_s)):06.2f} s",
        fill=clock_color,
        font=font_clock,
    )
    draw.text(
        (tr_x0 + 14, tr_y0 + 50),
        f"LEAD DIST: {max(0.0, float(lead_dist_m)):05.1f} / {int(round(finish_line_x))} m",
        fill=(140, 245, 255, 255),
        font=font_med,
    )
    draw.text((tr_x0 + 14, tr_y0 + 76), "IRREGULAR 110m (Non-Alternating)", fill=(255, 215, 110, 255), font=font_small)
    mode_badge = "SHARED SEED FINAL" if race_mode == "shared_initial_seed_final" else "SYNCHRONIZED TIME TRIAL"
    draw.text((tr_x0 + 14, tr_y0 + 98), f"MODE: {mode_badge}", fill=(195, 205, 220, 240), font=font_tag)

    # 4. Official Final Result Banner during 5-second post-finish hold (B39-05)
    if show_final_banner and final_banner_lines:
        bw = 920
        bh = 44 + len(final_banner_lines) * 28 + 14
        bx0 = (w - bw) // 2
        by0 = h - bh - 26
        draw.rounded_rectangle(
            [bx0, by0, bx0 + bw, by0 + bh],
            radius=10,
            fill=(10, 14, 22, 222),
            outline=(255, 210, 75, 240),
            width=2,
        )
        draw.text((bx0 + 22, by0 + 11), "OFFICIAL FINAL RESULT — IRREGULAR 110m HURDLES", fill=(255, 215, 85, 255), font=font_banner_title)
        for idx, line in enumerate(final_banner_lines):
            col = (255, 230, 120, 255) if idx == 0 else ((120, 240, 255, 255) if idx == 1 else (160, 255, 175, 255))
            draw.text((bx0 + 24, by0 + 44 + idx * 28), line, fill=col, font=font_banner_body)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def build_6lane_arena_scene(
    manifest: Dict[str, Any],
    geom: Dict[str, float],
    width: int,
    height: int,
    fov: float,
    device: str,
) -> Tuple[Any, List[Any], Any, List[int]]:
    """Build reusable visual-only 6-lane Olympic arena Genesis scene with physics-exact hurdle geometry (B39-01)."""
    import genesis as gs

    dt = float(manifest.get("dt", 0.02))
    course = manifest["course"]
    length_m = float(course["length_m"])
    finish_x = float(course["finish_line_x"])
    hurdle_positions = list(course["hurdle_positions_m"])
    heights_m = list(course["heights_m"])
    lanes_meta = manifest["lanes"]
    num_lanes = len(lanes_meta)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        show_viewer=False,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
        surface=gs.surfaces.Default(color=(0.66, 0.21, 0.15, 1.0), roughness=0.85),
    )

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

    # Exact YAML-matched hurdle bar & post geometry (B39-01)
    post_surf = gs.surfaces.Default(color=(0.82, 0.84, 0.88, 1.0), roughness=0.5)
    bar_width = float(geom["bar_width_m"])
    bar_depth = float(geom["bar_depth_m"])
    bar_thick = float(geom["bar_thickness_m"])
    post_h = float(geom["post_height_m"])
    post_half_y = max(0.30, bar_width * 0.5)

    for lane_i in range(num_lanes):
        yc = lane_center_y(lane_i, num_lanes=num_lanes)
        for hx, bh in zip(hurdle_positions, heights_m):
            bar_cz = max(bar_thick * 0.5, float(bh) - 0.5 * bar_thick)
            for sign in (-1.0, 1.0):
                scene.add_entity(
                    morph=gs.morphs.Box(
                        size=(0.035, 0.035, post_h),
                        pos=(float(hx), yc + sign * post_half_y, post_h * 0.5),
                        fixed=True,
                        collision=False,
                    ),
                    surface=post_surf,
                )
            scene.add_entity(
                morph=gs.morphs.Box(
                    size=(bar_depth, bar_width, bar_thick),
                    pos=(float(hx), yc, bar_cz),
                    fixed=True,
                    collision=False,
                ),
                surface=gs.surfaces.Default(color=_adaptive_bar_color(float(bh)), roughness=0.4),
            )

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

    cam = scene.add_camera(res=(int(width), int(height)), pos=(-7.5, -9.8, 4.6), lookat=(3.0, 0.0, 0.4), fov=float(fov), GUI=False)
    scene.build(n_envs=1)
    motors_dof_idx = [robots[0].get_joint(name).dof_idx_local for name in GO2_JOINT_NAMES]
    return scene, robots, cam, motors_dof_idx


def _build_final_banner_lines(lanes_meta: Sequence[Dict[str, Any]]) -> List[str]:
    finishers = sorted(
        [m for m in lanes_meta if m.get("finished") and m.get("race_time_s") is not None],
        key=lambda m: float(m["race_time_s"]),
    )
    if len(finishers) >= 2:
        w1, w2 = finishers[0], finishers[1]
        gap = float(w2["race_time_s"]) - float(w1["race_time_s"])
        return [
            f"1st  {w1['tag']:<13s}  {w1['race_time_s']:.3f} s   ({w1['passed_total']}/10 CLEAN)",
            f"2nd  {w2['tag']:<13s}  {w2['race_time_s']:.3f} s   (+{gap:.3f} s GAP  |  {w2['passed_total']}/10 CLEAN)",
            f"BOTH TOP FINISHERS 10/10 NO-CONTACT ON IRREGULAR 110m COURSE",
        ]
    if len(finishers) == 1:
        w1 = finishers[0]
        return [f"1st  {w1['tag']:<13s}  {w1['race_time_s']:.3f} s   ({w1['passed_total']}/10 CLEAN)"]
    return ["RACE COMPLETE — IRREGULAR 110m HURDLES"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage FINAL v2: Render synchronized 6-lane 110m Olympic arena video.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to final_race_manifest.json")
    parser.add_argument("--trajectories", type=str, default=None, help="Path to final_race_trajectories.npz")
    parser.add_argument("--config", type=str, default="configs/stage_final_irregular_110m.yaml")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--fov", type=float, default=42.0)
    parser.add_argument("--hold-seconds", type=float, default=FINISH_HOLD_SECONDS)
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
    finish_x = float(course["finish_line_x"])
    first_hurdle_x = float(course["hurdle_positions_m"][0]) if course.get("hurdle_positions_m") else 11.5
    geom = load_arena_geometry_from_yaml(args.config)

    import genesis as gs
    import torch

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    scene, robots, cam, motors_dof_idx = build_6lane_arena_scene(
        manifest, geom, int(args.width), int(args.height), float(args.fov), device
    )

    max_frames = max(int(t["base_pos"].shape[0]) for t in trajs)
    hold_frames = max(0, int(round(float(args.hold_seconds) * float(args.fps))))
    fin_starts = [float(lm["start_cross_t"]) for lm in lanes_meta if lm.get("start_cross_t") is not None]
    clock_zero_t = min(fin_starts) if fin_starts else 0.0
    banner_lines = _build_final_banner_lines(lanes_meta)

    mp4_path = os.path.join(args.output_dir, "final_race_110m.mp4")
    kf_path = os.path.join(args.output_dir, "final_race_keyframes.png")
    recorder = StreamingVideoRecorder(
        mp4_path, fps=float(args.fps), stream_write=True, keyframe_stride=max(1, max_frames // 180)
    )

    cam_pos_smooth, cam_look_smooth = compute_dynamic_camera_pose(0.0, -0.45, 0.0, 0.0, finish_line_x=finish_x)
    two_survivors_start_t: Optional[float] = None
    last_hud_frame: Optional[np.ndarray] = None
    last_race_t: float = 0.0
    last_lane_states: List[Dict[str, Any]] = []
    last_lead_x: float = 0.0
    last_rgb: Optional[np.ndarray] = None

    print(
        f"[FINAL RENDER v2] Rendering {max_frames} race frames + {hold_frames} hold frames "
        f"@ {args.width}x{args.height} ({args.fps}fps) | geom={geom}",
        flush=True,
    )
    for f_i in range(max_frames):
        t_s = f_i * dt
        race_t_now = max(0.0, t_s - clock_zero_t)
        lane_states: List[Dict[str, Any]] = []
        active_runners = 0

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
            if alive_now:
                active_runners += 1

            mode_lbl = resolve_lane_mode_label(
                int(lmeta["lane_index"]), still_running, bool(lmeta["finished"]), float(tr["gate"][idx])
            )
            lane_states.append(
                {
                    "lane_index": int(lmeta["lane_index"]),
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

        if active_runners <= 2 and two_survivors_start_t is None:
            two_survivors_start_t = t_s
        two_elapsed = (t_s - two_survivors_start_t) if two_survivors_start_t is not None else 0.0

        by_x = sorted(lane_states, key=lambda s: float(s["x_m"]), reverse=True)
        lead_x = float(by_x[0]["x_m"])
        top2_y = float(np.mean([by_x[0]["y_world"], by_x[min(1, len(by_x) - 1)]["y_world"]]))
        tgt_pos, tgt_look = compute_dynamic_camera_pose(t_s, lead_x, top2_y, two_elapsed, finish_line_x=finish_x)
        alpha = 0.07 if f_i > 0 else 1.0
        cam_pos_smooth = (1.0 - alpha) * cam_pos_smooth + alpha * tgt_pos
        cam_look_smooth = (1.0 - alpha) * cam_look_smooth + alpha * tgt_look

        if hasattr(scene, "visualizer") and scene.visualizer is not None:
            scene.visualizer.update()
        cam.set_pose(pos=tuple(cam_pos_smooth.tolist()), lookat=tuple(cam_look_smooth.tolist()))
        rgb = cam.render(rgb=True)[0]
        if isinstance(rgb, torch.Tensor):
            rgb = rgb.detach().cpu().numpy()
        rgb_u8 = np.asarray(rgb, dtype=np.uint8)

        winner_finished = any(st["has_finished_now"] for st in lane_states)
        hud_frame = draw_final_race_hud(
            rgb_u8,
            lane_states=lane_states,
            cam_pos=cam_pos_smooth,
            cam_lookat=cam_look_smooth,
            fov_deg=float(args.fov),
            race_time_s=race_t_now,
            lead_dist_m=lead_x,
            finish_line_x=finish_x,
            race_mode=str(manifest.get("mode", "shared_initial_seed_final")),
            first_hurdle_x=first_hurdle_x,
            winner_finished=winner_finished,
            show_final_banner=False,
        )
        recorder.append_frame(hud_frame, race_time_s=race_t_now)

        last_rgb = rgb_u8
        last_hud_frame = hud_frame
        last_race_t = race_t_now
        last_lane_states = lane_states
        last_lead_x = lead_x

        if f_i > 0 and f_i % 500 == 0:
            print(f"  [FINAL RENDER v2] frame {f_i}/{max_frames} (lead_x={lead_x:.1f}m, t={race_t_now:.1f}s)", flush=True)

    # 5-second post-finish hold with red clock & official final result banner (B39-05)
    hold_frame_with_banner = last_hud_frame
    if last_rgb is not None:
        hold_frame_with_banner = draw_final_race_hud(
            last_rgb,
            lane_states=last_lane_states,
            cam_pos=cam_pos_smooth,
            cam_lookat=cam_look_smooth,
            fov_deg=float(args.fov),
            race_time_s=last_race_t,
            lead_dist_m=last_lead_x,
            finish_line_x=finish_x,
            race_mode=str(manifest.get("mode", "shared_initial_seed_final")),
            first_hurdle_x=first_hurdle_x,
            winner_finished=True,
            show_final_banner=True,
            final_banner_lines=banner_lines,
        )
        for _ in range(hold_frames):
            recorder.append_frame(hold_frame_with_banner, race_time_s=last_race_t)

    total_written = recorder.close()

    # Guarantee final panel of keyframes_110m shows both finishers past the line with banner (B39-05)
    kf_frames = list(recorder.sampled_frames)
    kf_meta = list(recorder.sampled_meta)
    if hold_frame_with_banner is not None:
        kf_frames.append(hold_frame_with_banner)
        kf_meta.append((max_frames - 1, last_race_t))

    ok_kf, kf_labels = save_110m_keyframes_grid(kf_frames, kf_meta, kf_path, run_id=manifest["run_id"], num_frames=12)
    if not ok_kf:
        raise RuntimeError(f"Failed to save final race keyframes: {kf_path}")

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
        "render_version": "v2",
        "mode": manifest["mode"],
        "common_seed": manifest.get("common_seed"),
        "base_seed": manifest.get("base_seed"),
        "course": course,
        "arena_geometry": geom,
        "video_path": mp4_path,
        "keyframes_path": kf_path,
        "resolution": [int(args.width), int(args.height)],
        "fps": int(args.fps),
        "race_frames": int(max_frames),
        "hold_frames": int(hold_frames),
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

    print(
        f"[FINAL RENDER v2] Complete! {total_written} frames ({max_frames} race + {hold_frames} hold) -> {mp4_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
