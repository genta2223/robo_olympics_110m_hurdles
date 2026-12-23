"""Stage FINAL v2: Assemble full ~2m10s YouTube submission video (Intro + Race + 0.25x Replays + Tech Disclosure)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.collect_final_race_trajectories import load_trajectories_npz  # noqa: E402
from scripts.diagnose_stage3_v3 import _atomic_write_json  # noqa: E402
from scripts.evaluate_110m import StreamingVideoRecorder  # noqa: E402
from scripts.render_final_race import (  # noqa: E402
    _load_mono_font,
    build_6lane_arena_scene,
    lane_center_y,
    load_arena_geometry_from_yaml,
)


def _make_sports_canvas(width: int, height: int) -> Any:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (12, 16, 26))
    draw = ImageDraw.Draw(img)
    # Subtle stadium accent stripes
    draw.rectangle([0, 0, width, 8], fill=(225, 65, 50))
    draw.rectangle([0, height - 8, width, height], fill=(45, 195, 245))
    draw.rectangle([0, 8, width, 12], fill=(255, 205, 55))
    return img, draw


def render_intro_slides(
    manifest: Dict[str, Any],
    width: int = 1280,
    height: int = 720,
) -> List[Tuple[str, float, np.ndarray]]:
    """Render 3 broadcast-style intro slides (total 16.0s): Title (5s), Rules (5s), 6-Lane Lineup (6s)."""
    f_xl = _load_mono_font(44)
    f_lg = _load_mono_font(28)
    f_md = _load_mono_font(20)
    f_sm = _load_mono_font(16)
    f_xs = _load_mono_font(14)

    common_seed = manifest.get("common_seed", manifest.get("base_seed", 47012))
    course = manifest["course"]
    positions = course["hurdle_positions_m"]
    heights = course["heights_m"]
    lanes = manifest["lanes"]

    slides: List[Tuple[str, float, np.ndarray]] = []

    # Slide 1: Title Card (5.0s)
    img1, d1 = _make_sports_canvas(width, height)
    d1.rounded_rectangle([90, 140, width - 90, height - 150], radius=16, fill=(18, 24, 38), outline=(255, 205, 55), width=3)
    d1.text((140, 210), "ROBO-OLYMPICS: 110m HURDLES", fill=(255, 220, 90), font=f_xl)
    d1.text((140, 285), "THE EVOLUTION FINAL", fill=(70, 225, 255), font=f_xl)
    d1.line([(140, 360), (width - 140, 360)], fill=(120, 140, 175), width=2)
    d1.text((140, 395), "6 Generations of Quadruped RL - Autonomous Jump & Limbo Specialists", fill=(235, 240, 250), font=f_md)
    d1.text((140, 445), "Unitree Go2  |  Genesis Physics  |  Irregular 110m Championship", fill=(180, 195, 215), font=f_sm)
    d1.text((140, 505), f"Shared Initial Seed: {common_seed}  (Zero Physics Modification)", fill=(135, 250, 170), font=f_sm)
    slides.append(("intro_title", 5.0, np.asarray(img1, dtype=np.uint8)))

    # Slide 2: Irregular Course Rules Diagram (5.0s)
    img2, d2 = _make_sports_canvas(width, height)
    d2.text((70, 48), "COURSE RULES - 110m / 10 IRREGULAR HURDLES (Non-Alternating)", fill=(255, 220, 90), font=f_lg)
    d2.text((70, 95), "Uneven spacings (6.5m - 11.0m) & consecutive Red-Red / Blue-Blue gates test generalization.", fill=(215, 225, 240), font=f_sm)

    # Legend boxes
    d2.rounded_rectangle([70, 148, 610, 245], radius=10, fill=(45, 20, 24), outline=(245, 75, 70), width=2)
    d2.text((92, 165), "RED BAR  (0.10 m)  ->  JUMP OVER", fill=(255, 110, 105), font=f_md)
    d2.text((92, 202), "Cleared by frozen Jump Specialist (92-dim Residual PPO)", fill=(230, 230, 235), font=f_xs)

    d2.rounded_rectangle([650, 148, 1210, 245], radius=10, fill=(18, 34, 52), outline=(65, 205, 255), width=2)
    d2.text((672, 165), "BLUE BAR (0.46 m)  ->  LIMBO UNDER", fill=(85, 220, 255), font=f_md)
    d2.text((672, 202), "Cleared by frozen Limbo Specialist (96-dim Posture Cmd)", fill=(230, 230, 235), font=f_xs)

    # Track diagram (0m .. 110m)
    tx0, tx1, ty = 85, width - 85, 480
    d2.rectangle([tx0, ty - 10, tx1, ty + 10], fill=(160, 58, 44))
    d2.line([(tx0, ty - 28), (tx0, ty + 28)], fill=(255, 255, 255), width=3)
    d2.text((tx0 - 18, ty + 36), "0m", fill=(240, 240, 240), font=f_xs)
    d2.line([(tx1, ty - 34), (tx1, ty + 34)], fill=(255, 220, 60), width=4)
    d2.text((tx1 - 36, ty + 36), "110m", fill=(255, 220, 60), font=f_xs)

    for idx, (px, ph) in enumerate(zip(positions, heights), start=1):
        ux = int(tx0 + (float(px) / 110.0) * (tx1 - tx0))
        is_blue = float(ph) >= 0.36
        bar_col = (55, 210, 255) if is_blue else (245, 75, 70)
        bar_h_px = 125 if is_blue else 45
        d2.line([(ux, ty - 10), (ux, ty - 10 - bar_h_px)], fill=(200, 205, 215), width=3)
        d2.rectangle([ux - 16, ty - 10 - bar_h_px, ux + 16, ty - 10 - bar_h_px + 10], fill=bar_col)
        d2.text((ux - 14, ty - 34 - bar_h_px), f"H{idx}", fill=bar_col, font=f_xs)
        d2.text((ux - 22, ty + 18), f"{float(px):.1f}", fill=(200, 210, 225), font=f_xs)

    d2.text((70, 585), "Autonomous Router switches Jump <-> Limbo strictly from onboard height & distance observations.", fill=(150, 245, 175), font=f_sm)
    slides.append(("intro_rules", 5.0, np.asarray(img2, dtype=np.uint8)))

    # Slide 3: 6-Lane Lineup Card (6.0s)
    img3, d3 = _make_sports_canvas(width, height)
    d3.text((70, 44), "6-LANE CHAMPIONSHIP LINEUP - EVOLUTION OF LOCOMOTION", fill=(255, 220, 90), font=f_lg)
    for i, lm in enumerate(lanes):
        ry = 112 + i * 82
        rgb = tuple(int(c) for c in lm["color_rgb"])
        d3.rounded_rectangle([70, ry, width - 70, ry + 68], radius=10, fill=(20, 26, 40), outline=rgb, width=2)
        d3.rectangle([86, ry + 14, 114, ry + 54], fill=rgb)
        d3.text((132, ry + 12), f"{lm['tag']:<14s}  ({lm['color_name']})", fill=(250, 250, 255), font=f_md)
        d3.text((132, ry + 40), f"{lm['generation']}", fill=(185, 200, 220), font=f_sm)

    d3.text(
        (70, height - 58),
        f"Independent physics rollouts synchronized on shared initial seed ({common_seed}).",
        fill=(145, 245, 180),
        font=f_sm,
    )
    slides.append(("intro_lineup", 6.0, np.asarray(img3, dtype=np.uint8)))
    return slides


def render_tech_disclosure_slides(
    manifest: Dict[str, Any],
    width: int = 1280,
    height: int = 720,
) -> List[Tuple[str, float, np.ndarray]]:
    """Render 3 broadcast-style closing cards (total 25.0s, ASCII-only symbols):
    1. card_1_architecture (8.0s)
    2. card_2_benchmarks (9.0s)
    3. card_3_disclosure (8.0s)
    """
    f_title = _load_mono_font(40)
    f_sub = _load_mono_font(24)
    f_body = _load_mono_font(24)
    f_body_sm = _load_mono_font(22)
    f_foot = _load_mono_font(17)

    common_seed = manifest.get("common_seed", manifest.get("base_seed", 47012))
    slides: List[Tuple[str, float, np.ndarray]] = []

    # Card 1: Architecture (8.0s)
    img1, d1 = _make_sports_canvas(width, height)
    d1.rounded_rectangle([64, 56, width - 64, height - 56], radius=16, fill=(18, 25, 40), outline=(75, 200, 255), width=3)
    d1.text((104, 96), "HOW THE ROBOTS LEARNED", fill=(255, 220, 90), font=f_title)
    d1.line([(104, 158), (width - 104, 158)], fill=(75, 200, 255), width=2)
    d1.text((104, 186), "Unitree Go2 | Genesis | RSL-RL PPO | 50 Hz autonomous control", fill=(115, 225, 255), font=f_sub)

    d1.rounded_rectangle([104, 248, width - 104, 568], radius=12, fill=(24, 33, 52), outline=(95, 130, 175), width=2)
    arch_lines = [
        "- JUMP: 92-dim residual policy",
        "- LIMBO: 96-dim posture policy",
        "- R0.3 Router blends two frozen experts using",
        "  hurdle height & distance",
    ]
    y_cur = 290
    for idx, line in enumerate(arch_lines):
        col = (242, 247, 255) if idx < 2 else (160, 248, 190)
        d1.text((136, y_cur), line, fill=col, font=f_body)
        y_cur += 68 if idx < 2 else 46
    d1.text((104, 600), "ROBO-OLYMPICS 110m HURDLES | CARD 1 / 3", fill=(155, 175, 205), font=f_foot)
    slides.append(("card_1_architecture", 8.0, np.asarray(img1, dtype=np.uint8)))

    # Card 2: Benchmarks (9.0s)
    img2, d2 = _make_sports_canvas(width, height)
    d2.rounded_rectangle([64, 56, width - 64, height - 56], radius=16, fill=(18, 25, 40), outline=(110, 245, 160), width=3)
    d2.text((104, 96), "BENCHMARK RESULTS", fill=(255, 220, 90), font=f_title)
    d2.line([(104, 158), (width - 104, 158)], fill=(110, 245, 160), width=2)

    # Box 1: 110m Regular Course
    d2.rounded_rectangle([104, 194, width - 104, 368], radius=12, fill=(24, 33, 52), outline=(85, 215, 255), width=2)
    d2.text((134, 224), "- Regular 110m course (X110-A): Jump-L 3474 + L5V best", fill=(120, 225, 255), font=f_body)
    d2.text((134, 290), "  36 / 200 finishes (18.0%) | Fastest finish: 70.352 s", fill=(245, 250, 255), font=f_body)

    # Box 2: 3-Hurdle Holdout
    d2.rounded_rectangle([104, 400, width - 104, 574], radius=12, fill=(24, 33, 52), outline=(130, 245, 170), width=2)
    d2.text((134, 430), "- Separate 3-hurdle holdout (400 episodes):", fill=(140, 250, 180), font=f_body)
    d2.text((134, 496), "  Fixed T0: 59.75% | R1-A: 64.00% (+4.25pt) | Oracle: 77.50%", fill=(245, 250, 255), font=f_body_sm)

    d2.text((104, 600), "ROBO-OLYMPICS 110m HURDLES | CARD 2 / 3", fill=(155, 175, 205), font=f_foot)
    slides.append(("card_2_benchmarks", 9.0, np.asarray(img2, dtype=np.uint8)))

    # Card 3: Scientific Disclosure (8.0s)
    img3, d3 = _make_sports_canvas(width, height)
    d3.rounded_rectangle([64, 56, width - 64, height - 56], radius=16, fill=(18, 25, 40), outline=(255, 205, 55), width=3)
    d3.text((104, 96), "SCIENTIFIC DISCLOSURE", fill=(255, 220, 90), font=f_title)
    d3.line([(104, 158), (width - 104, 158)], fill=(255, 205, 55), width=2)

    d3.rounded_rectangle([104, 192, width - 104, 576], radius=12, fill=(24, 33, 52), outline=(180, 155, 80), width=2)
    disc_lines = [
        "- Independent physics rollouts synchronized on a common timeline",
        f"- First shared condition where both finalists finished cleanly (ID {common_seed})",
        "- Winner and time gap were not selection criteria",
        "- Geometric contact proxies (simulation only; no real-world validation)",
        "- The final race is a selected demonstration",
    ]
    for idx, line in enumerate(disc_lines):
        col = (255, 232, 150) if idx in (1, 4) else (238, 244, 252)
        d3.text((132, 224 + idx * 66), line, fill=col, font=f_body_sm)

    d3.text((104, 600), "ROBO-OLYMPICS 110m HURDLES | CARD 3 / 3", fill=(155, 175, 205), font=f_foot)
    slides.append(("card_3_disclosure", 8.0, np.asarray(img3, dtype=np.uint8)))
    return slides


def draw_replay_badge(frame: np.ndarray, title: str, speed_tag: str = "REPLAY x0.25") -> np.ndarray:
    """Draw broadcast-style red slow-motion replay badge in the top-left corner."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_badge = _load_mono_font(18)
    f_sub = _load_mono_font(15)

    bw = max(360, len(title) * 10 + 185)
    draw.rounded_rectangle([18, 18, 18 + bw, 62], radius=8, fill=(14, 16, 24, 210), outline=(255, 70, 70, 240), width=2)
    draw.rounded_rectangle([24, 24, 178, 56], radius=6, fill=(225, 45, 45, 245))
    draw.text((34, 30), speed_tag, fill=(255, 255, 255, 255), font=f_badge)
    draw.text((190, 32), title, fill=(245, 248, 255, 255), font=f_sub)
    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def _find_crossing_frame(xs: np.ndarray, target_x: float) -> int:
    hits = np.flatnonzero(xs >= float(target_x))
    return int(hits[0]) if len(hits) > 0 else max(0, len(xs) - 1)


def _stream_copy_mp4_into_recorder(src_mp4: str, recorder: StreamingVideoRecorder) -> int:
    """Stream-decode src_mp4 frame-by-frame into recorder without loading video into RAM."""
    count = 0
    try:
        import imageio.v2 as imageio

        reader = imageio.get_reader(src_mp4)
        for frame in reader:
            recorder.append_frame(np.asarray(frame, dtype=np.uint8))
            count += 1
        reader.close()
        return count
    except Exception:
        pass

    import cv2

    cap = cv2.VideoCapture(src_mp4)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open main race video for concatenation: {src_mp4}")
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        recorder.append_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        count += 1
    cap.release()
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage FINAL v2: Build full ~2m10s submission video.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--main-video", type=str, required=True, help="Path to rendered final_race_110m.mp4")
    parser.add_argument("--trajectories", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/stage_final_irregular_110m.yaml")
    parser.add_argument("--output-video", type=str, required=True)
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

    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    npz_path = args.trajectories or os.path.join(base_dir, manifest["trajectories_npz"])
    lanes_meta = manifest["lanes"]
    num_lanes = len(lanes_meta)
    trajs = load_trajectories_npz(npz_path, num_lanes=num_lanes)
    geom = load_arena_geometry_from_yaml(args.config)
    w, h, fps = int(args.width), int(args.height), int(args.fps)

    recorder = StreamingVideoRecorder(args.output_video, fps=float(fps), stream_write=True, keyframe_stride=100)
    segment_report: List[Dict[str, Any]] = []

    # 1. Intro & Lineup Slides (16.0s)
    for name, sec, slide_rgb in render_intro_slides(manifest, width=w, height=h):
        n_f = int(round(sec * fps))
        for _ in range(n_f):
            recorder.append_frame(slide_rgb)
        segment_report.append({"segment": name, "frames": n_f, "seconds": round(n_f / fps, 2)})
    print("[SUBMISSION] Appended intro & lineup slides (16.0s).", flush=True)

    # 2. Main Race + 5s Red-Clock Hold (~76.4s)
    main_n = _stream_copy_mp4_into_recorder(args.main_video, recorder)
    segment_report.append({"segment": "main_race_with_5s_hold", "frames": main_n, "seconds": round(main_n / fps, 2)})
    print(f"[SUBMISSION] Appended main race video ({main_n} frames / {main_n / fps:.2f}s).", flush=True)

    # 3. 0.25x Slow-Motion Close-Up Replays (3 cuts, ~18s total) using saved trajectories verbatim
    import genesis as gs
    import torch

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    scene, robots, cam, motors_dof_idx = build_6lane_arena_scene(manifest, geom, w, h, float(args.fov), device)

    max_frames = max(int(t["base_pos"].shape[0]) for t in trajs)
    l5_xs = trajs[4]["base_pos"][:, 0]
    y_top2 = 0.5 * (lane_center_y(4, num_lanes) + lane_center_y(5, num_lanes))
    positions = manifest["course"]["hurdle_positions_m"]

    f_jump = _find_crossing_frame(l5_xs, float(positions[3]))  # H4 Red 10cm (38.0m)
    f_limbo = _find_crossing_frame(l5_xs, float(positions[2]))  # H3 Blue 46cm (27.0m)
    replay_cuts = [
        (
            "replay_red_jump",
            "RED 10cm OVER-JUMP (H4 CLOSE-UP)",
            max(0, f_jump - 45),
            min(max_frames, f_jump + 35),
            lambda x: ((x - 0.2, y_top2 - 3.6, 0.72), (x + 0.2, y_top2, 0.30)),
        ),
        (
            "replay_blue_limbo",
            "BLUE 46cm HIGH-SPEED LIMBO (H3 CLOSE-UP)",
            max(0, f_limbo - 45),
            min(max_frames, f_limbo + 35),
            lambda x: ((x - 0.1, y_top2 - 3.4, 0.54), (x + 0.2, y_top2, 0.25)),
        ),
        (
            "replay_photo_finish",
            "PHOTO FINISH - 0.314s GAP AT 110m LINE",
            max(0, max_frames - 65),
            max_frames,
            lambda _x: ((110.2, y_top2 - 4.4, 1.12), (110.0, y_top2, 0.32)),
        ),
    ]

    for seg_name, title, f_start, f_end, cam_fn in replay_cuts:
        written_seg = 0
        for f_i in range(f_start, f_end):
            for lane_i, (rob, tr) in enumerate(zip(robots, trajs)):
                idx = min(f_i, int(tr["base_pos"].shape[0]) - 1)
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
            lead_x = float(trajs[4]["base_pos"][min(f_i, len(l5_xs) - 1), 0])
            cpos, clook = cam_fn(lead_x)
            if hasattr(scene, "visualizer") and scene.visualizer is not None:
                scene.visualizer.update()
            cam.set_pose(pos=cpos, lookat=clook)
            rgb = cam.render(rgb=True)[0]
            if isinstance(rgb, torch.Tensor):
                rgb = rgb.detach().cpu().numpy()
            badged = draw_replay_badge(np.asarray(rgb, dtype=np.uint8), title=title, speed_tag="REPLAY x0.25")
            for _ in range(4):  # 0.25x slow motion (4 video frames per physics frame)
                recorder.append_frame(badged)
                written_seg += 1
        segment_report.append({"segment": seg_name, "frames": written_seg, "seconds": round(written_seg / fps, 2)})
        print(f"[SUBMISSION] Appended {seg_name} ({written_seg} frames / {written_seg / fps:.2f}s).", flush=True)

    # 4. Technical Summary & Scientific Disclosure Cards (25.0s, 3 slides)
    for name, sec, slide_rgb in render_tech_disclosure_slides(manifest, width=w, height=h):
        n_f = int(round(sec * fps))
        for _ in range(n_f):
            recorder.append_frame(slide_rgb)
        segment_report.append({"segment": name, "frames": n_f, "seconds": round(n_f / fps, 2)})
    print("[SUBMISSION] Appended 3 closing cards (25.0s).", flush=True)

    total_frames = recorder.close()
    meta_out = {
        "run_id": manifest.get("run_id"),
        "output_video": os.path.basename(args.output_video),
        "resolution": [w, h],
        "fps": fps,
        "total_frames": int(total_frames),
        "total_duration_s": round(total_frames / fps, 2),
        "segments": segment_report,
    }
    meta_path = os.path.join(os.path.dirname(os.path.abspath(args.output_video)), "final_submission_metadata.json")
    _atomic_write_json(meta_path, meta_out)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(meta_path, os.path.join(args.audit_inbox_dir, os.path.basename(meta_path)))
    print(f"[SUBMISSION] Complete! {total_frames} frames ({total_frames / fps:.2f}s) -> {args.output_video}", flush=True)


if __name__ == "__main__":
    main()
