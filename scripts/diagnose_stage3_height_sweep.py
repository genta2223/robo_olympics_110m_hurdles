"""Stage 3A Adaptive Hurdle-Limbo height-sweep phase-transition diagnostic & mixed-course MP4 recorder.

1. Height sweep on fixed [5.0, 8.5, 12.0] across 9 uniform heights:
   [0.08, 0.10, 0.12, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34] m (N=50 each).
2. Mixed course evaluation (Red 0.10m -> Blue 0.32m -> Yellow 0.14m, N=100).
3. Priority MP4 recording of mixed course (over-under-over finish > finish > longest distance),
   plus 12-frame keyframes PNG, learning curve PNG, and summary JSON.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import genesis as gs  # noqa: E402
import numpy as np  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from scripts.train import build_rsl_rl_cfg, find_latest_checkpoint  # noqa: E402


FIXED_POSITIONS = [5.0, 8.5, 12.0]
SWEEP_HEIGHTS_M = [0.08, 0.10, 0.12, 0.14, 0.20, 0.26, 0.30, 0.34, 0.38, 0.42]
MIXED_HEIGHTS_M = [0.10, 0.36, 0.14]  # Red (10cm Jump) -> Blue (36cm Limbo) -> Yellow/Red (14cm Jump)


def _write_json_lf(path: str, payload: Dict[str, Any], audit_inbox_dir: Optional[str] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    if audit_inbox_dir:
        os.makedirs(audit_inbox_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(audit_inbox_dir, os.path.basename(path)))


def _run_adaptive_condition(
    env: HurdleEnv,
    policy: Any,
    heights_m: List[float],
    max_steps: int,
    seed: int = 30100,
) -> Dict[str, Any]:
    """Run one parallel batch on [5.0, 8.5, 12.0] with fixed per-hurdle bar heights."""
    torch.manual_seed(seed)
    dev = env.device
    B = env.num_envs
    H = env.num_hurdles
    assert len(heights_m) == H

    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()

    active = torch.ones(B, device=dev, dtype=torch.bool)
    snap_finished = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_fall = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_ool = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_clean = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_over = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_under = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_contact = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_bypass = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_cross_rec = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_cross_vx = torch.zeros((B, H), device=dev, dtype=torch.float32)

    with torch.no_grad():
        for step_idx in range(max_steps):
            if not bool(active.any().item()):
                break
            actions = policy(obs)
            obs, _rew, dones, _extras = env.step(actions)
            just_done = active & (dones | (step_idx == max_steps - 1))
            if bool(just_done.any().item()):
                jd2 = just_done.unsqueeze(1)
                snap_finished = torch.where(just_done, env.finished_buf, snap_finished)
                snap_fall = torch.where(just_done, env.physical_fall_buf, snap_fall)
                snap_ool = torch.where(just_done, env.out_of_lane_buf, snap_ool)
                snap_clean = torch.where(jd2, env.hurdle_cleared, snap_clean)
                snap_over = torch.where(jd2, env.hurdle_over_cleared, snap_over)
                snap_under = torch.where(jd2, env.hurdle_under_cleared, snap_under)
                snap_contact = torch.where(jd2, env.hurdle_contacted, snap_contact)
                snap_bypass = torch.where(jd2, env.hurdle_bypassed, snap_bypass)
                snap_cross_rec = torch.where(jd2, env.hurdle_cross_recorded, snap_cross_rec)
                snap_cross_vx = torch.where(jd2, env.hurdle_cross_vx, snap_cross_vx)
                active = active & (~just_done)

    total_h = B * H
    vx_valid = snap_cross_vx[snap_cross_rec]
    mean_cross_vx = round(float(vx_valid.mean().item()), 4) if vx_valid.numel() > 0 else None

    per_hurdle = []
    for h_idx in range(H):
        per_hurdle.append(
            {
                "hurdle_index": h_idx + 1,
                "height_m": float(heights_m[h_idx]),
                "clean_rate": round(float(snap_clean[:, h_idx].float().mean().item()), 4),
                "over_clear_rate": round(float(snap_over[:, h_idx].float().mean().item()), 4),
                "under_clear_rate": round(float(snap_under[:, h_idx].float().mean().item()), 4),
                "contact_rate": round(float(snap_contact[:, h_idx].float().mean().item()), 4),
                "bypass_rate": round(float(snap_bypass[:, h_idx].float().mean().item()), 4),
            }
        )

    over_under_over = snap_finished & snap_over[:, 0] & snap_under[:, 1] & snap_over[:, 2]
    return {
        "num_trials": B,
        "heights_m": [float(h) for h in heights_m],
        "goal_rate": round(float(snap_finished.float().mean().item()), 4),
        "clean_clear_rate": round(float(snap_clean.float().sum().item() / total_h), 4),
        "over_clear_rate": round(float(snap_over.float().sum().item() / total_h), 4),
        "under_clear_rate": round(float(snap_under.float().sum().item() / total_h), 4),
        "contact_rate": round(float(snap_contact.float().sum().item() / total_h), 4),
        "bypass_rate": round(float(snap_bypass.float().sum().item() / total_h), 4),
        "fall_rate": round(float(snap_fall.float().mean().item()), 4),
        "out_of_lane_rate": round(float(snap_ool.float().mean().item()), 4),
        "mean_cross_vx_mps": mean_cross_vx,
        "mixed_over_under_over_rate": round(float(over_under_over.float().mean().item()), 4),
        "per_hurdle": per_hurdle,
    }


def _record_mixed_course_video(
    base_cfg: Dict[str, Any],
    ckpt_path: str,
    video_path: str,
    keyframes_path: str,
    run_id: str,
    max_steps: int,
    device: str,
    max_attempts: int = 5,
) -> Dict[str, Any]:
    """Record Red(0.10m) -> Blue(0.32m) -> Yellow(0.14m) mixed course prioritizing over-under-over finish."""
    c = copy.deepcopy(base_cfg)
    c["track"]["hurdle_positions"] = list(FIXED_POSITIONS)
    c["env"]["hurdle_x_jitter_m"] = 0.0
    c["env"]["nominal_position_probability"] = 0.0
    c["env"].setdefault("adaptive_height", {})["enabled"] = True
    c["env"]["adaptive_height"]["init_bar_heights_m"] = list(MIXED_HEIGHTS_M)

    rec_env = HurdleEnv(
        cfg=c,
        num_envs=1,
        device=device,
        show_viewer=False,
        add_camera=True,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )
    rec_env.fixed_adaptive_heights = list(MIXED_HEIGHTS_M)
    t_cfg = build_rsl_rl_cfg(c, run_id=f"{run_id}_mixed_rec")
    runner = OnPolicyRunner(rec_env, copy.deepcopy(t_cfg), log_dir=None, device=device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=device)

    best_frames: List[np.ndarray] = []
    best_rank = (-1, -1, -1.0)
    best_meta: Dict[str, Any] = {}

    for attempt in range(1, max_attempts + 1):
        torch.manual_seed(30500 + attempt)
        obs, _ = rec_env.reset()
        frames: List[np.ndarray] = []
        with torch.no_grad():
            for _ in range(max_steps):
                actions = policy(obs)
                obs, _rew, dones, _extras = rec_env.step(actions)
                if rec_env.cam is not None:
                    rec_env.update_tracking_camera(env_idx=0)
                    render_out = rec_env.cam.render(rgb=True)
                    rgb = render_out[0] if isinstance(render_out, tuple) else render_out
                    if isinstance(rgb, torch.Tensor):
                        rgb = rgb.detach().cpu().numpy()
                    if rgb is not None:
                        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
                        if rgb_u8.ndim == 3 and rgb_u8.shape[-1] == 4:
                            rgb_u8 = rgb_u8[:, :, :3]
                        frames.append(rgb_u8)
                if bool(dones[0].item()):
                    break

        finished = bool(rec_env.finished_buf[0].item())
        over = [bool(rec_env.hurdle_over_cleared[0, i].item()) for i in range(3)]
        under = [bool(rec_env.hurdle_under_cleared[0, i].item()) for i in range(3)]
        ouo = finished and over[0] and under[1] and over[2]
        dist_m = float(rec_env.base_pos[0, 0].item())
        modes = [
            "over" if over[i] else ("under" if under[i] else "fail")
            for i in range(3)
        ]
        rank = (1 if ouo else 0, 1 if finished else 0, dist_m)
        if rank > best_rank:
            best_rank = rank
            best_frames = frames
            best_meta = {
                "checkpoint_used": os.path.basename(ckpt_path),
                "attempt": attempt,
                "max_attempts": max_attempts,
                "heights_m": list(MIXED_HEIGHTS_M),
                "finished": finished,
                "over_under_over": ouo,
                "hurdle_modes": modes,
                "distance_m": round(dist_m, 3),
            }
        if ouo:
            break

    fps = min(int(base_cfg.get("eval", {}).get("video_fps", 50)), int(round(1.0 / rec_env.dt)))
    if best_frames:
        import imageio.v2 as imageio  # type: ignore
        from scripts.eval_and_record import save_keyframes_grid

        os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
        imageio.mimsave(video_path, best_frames, fps=fps)
        save_keyframes_grid(best_frames, keyframes_path, run_id=run_id, video_fps=fps, num_frames=12, cols=4)

    del runner, policy, rec_env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A Adaptive Hurdle-Limbo height-sweep & mixed-course diagnostic.")
    parser.add_argument("--config", type=str, default="configs/stage3a_adaptive_hurdle_limbo.yaml")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--sweep-num-envs", type=int, default=50)
    parser.add_argument("--mixed-num-envs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--output-json", type=str, default="reports/audit_logs/diagnose_stage3a_height_sweep.json")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_path = args.checkpoint or find_latest_checkpoint(args.run_dir)
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found in {args.run_dir}: {ckpt_path}")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    # 1. Height sweep (9 uniform heights, N=50 each)
    c_sw = copy.deepcopy(cfg)
    c_sw["track"]["hurdle_positions"] = list(FIXED_POSITIONS)
    c_sw["env"]["hurdle_x_jitter_m"] = 0.0
    c_sw["env"]["nominal_position_probability"] = 0.0
    c_sw["env"].setdefault("adaptive_height", {})["enabled"] = True

    env_sw = HurdleEnv(
        cfg=c_sw,
        num_envs=args.sweep_num_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )
    tcfg_sw = build_rsl_rl_cfg(c_sw, run_id=f"{args.run_id}_sweep")
    runner_sw = OnPolicyRunner(env_sw, copy.deepcopy(tcfg_sw), log_dir=None, device=device)
    runner_sw.load(ckpt_path)
    pol_sw = runner_sw.get_inference_policy(device=device)

    sweep_rows: List[Dict[str, Any]] = []
    for h_m in SWEEP_HEIGHTS_M:
        print(f"[stage3a-sweep] Evaluating uniform height h={h_m:.2f}m (N={args.sweep_num_envs})...")
        r = _run_adaptive_condition(env_sw, pol_sw, [h_m, h_m, h_m], args.max_steps, seed=30100)
        r["height_m"] = h_m
        sweep_rows.append(r)

    del runner_sw, pol_sw, env_sw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Mixed course evaluation (Red 0.10m -> Blue 0.32m -> Yellow 0.14m, N=100)
    env_mx = HurdleEnv(
        cfg=c_sw,
        num_envs=args.mixed_num_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )
    tcfg_mx = build_rsl_rl_cfg(c_sw, run_id=f"{args.run_id}_mixed")
    runner_mx = OnPolicyRunner(env_mx, copy.deepcopy(tcfg_mx), log_dir=None, device=device)
    runner_mx.load(ckpt_path)
    pol_mx = runner_mx.get_inference_policy(device=device)

    print(f"[stage3a-mixed] Evaluating mixed course {MIXED_HEIGHTS_M} (N={args.mixed_num_envs})...")
    mixed_res = _run_adaptive_condition(env_mx, pol_mx, MIXED_HEIGHTS_M, args.max_steps, seed=30200)

    del runner_mx, pol_mx, env_mx
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save height sweep & mixed JSON BEFORE video recording so results are never lost if rendering fails
    sweep_report = {
        "diagnostic": "stage3a_height_sweep_and_mixed",
        "run_id": args.run_id,
        "checkpoint": os.path.basename(ckpt_path),
        "checkpoint_path": ckpt_path,
        "config": args.config,
        "positions_m": list(FIXED_POSITIONS),
        "height_sweep": sweep_rows,
        "mixed_course": mixed_res,
        "video_recording": {},
    }
    _write_json_lf(args.output_json, sweep_report, args.audit_inbox_dir)

    # Print Markdown phase-transition table immediately
    print("\n### Stage 3A Height Sweep — Jump vs Limbo Phase Transition (N=50/height)")
    print("| height [m] | band | goal | over (jump) | under (limbo) | cross_vx [m/s] | contact | fall |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|")
    for r in sweep_rows:
        h = r["height_m"]
        band = "Red (Jump)" if h <= 0.14 else ("Yellow (Mid)" if h < 0.26 else "Blue (Limbo)")
        vx_s = f"{r['mean_cross_vx_mps']:.2f}" if r["mean_cross_vx_mps"] is not None else "N/A"
        print(
            f"| {h:.2f} | {band} | {r['goal_rate']:.2f} | {r['over_clear_rate']:.2f} | "
            f"{r['under_clear_rate']:.2f} | {vx_s} | {r['contact_rate']:.2f} | {r['fall_rate']:.2f} |"
        )

    # 3. Priority mixed-course MP4 recording + keyframes + learning curve + summary.json
    video_meta: Dict[str, Any] = {}
    if not args.no_video:
        mp4_path = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")
        kf_path = os.path.join(args.run_dir, f"{args.run_id}_keyframes.png")
        video_meta = _record_mixed_course_video(
            base_cfg=cfg,
            ckpt_path=ckpt_path,
            video_path=mp4_path,
            keyframes_path=kf_path,
            run_id=args.run_id,
            max_steps=args.max_steps,
            device=device,
        )
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            for p in (mp4_path, kf_path):
                if os.path.isfile(p):
                    shutil.copy2(p, os.path.join(args.audit_inbox_dir, os.path.basename(p)))

    hist_path = os.path.join(args.run_dir, "training_history.json")
    curve_path = os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png")
    if os.path.isfile(hist_path):
        from scripts.eval_and_record import plot_learning_curve

        plot_learning_curve(hist_path, curve_path, run_id=args.run_id, stage=str(cfg.get("stage", "stage3a_adaptive_hurdle_limbo")))
        if args.audit_inbox_dir and os.path.isfile(curve_path):
            shutil.copy2(curve_path, os.path.join(args.audit_inbox_dir, os.path.basename(curve_path)))

    # Re-write height sweep JSON with video_recording metadata attached
    sweep_report["video_recording"] = video_meta
    _write_json_lf(args.output_json, sweep_report, args.audit_inbox_dir)

    # Save standard run summary JSON so publish_audit_bundle.py picks up the 4-piece bundle
    summary_payload = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_adaptive_hurdle_limbo")),
        "checkpoint_used": os.path.basename(ckpt_path),
        "eval_episodes": args.mixed_num_envs,
        "mixed_course_heights_m": list(MIXED_HEIGHTS_M),
        "metrics": mixed_res,
        "height_sweep_summary": [
            {
                "height_m": r["height_m"],
                "goal_rate": r["goal_rate"],
                "over_clear_rate": r["over_clear_rate"],
                "under_clear_rate": r["under_clear_rate"],
                "mean_cross_vx_mps": r["mean_cross_vx_mps"],
                "contact_rate": r["contact_rate"],
                "fall_rate": r["fall_rate"],
            }
            for r in sweep_rows
        ],
        "video_recording": video_meta,
    }
    sum_run_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    _write_json_lf(sum_run_path, summary_payload, args.audit_inbox_dir)

    print(
        f"\n### Mixed Course [0.10m Red -> 0.36m Blue -> 0.14m Yellow/Red] (N={args.mixed_num_envs}): "
        f"goal={mixed_res['goal_rate']:.2f}, over-under-over={mixed_res['mixed_over_under_over_rate']:.2f}, "
        f"fall={mixed_res['fall_rate']:.2f}, video={video_meta}"
    )


if __name__ == "__main__":
    main()
