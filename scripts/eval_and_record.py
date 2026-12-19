"""Headless EGL evaluation, MP4 recording, and audit JSON/PNG reporting."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional

# Configure headless EGL rendering on Linux / Colab when no X display is attached
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import genesis as gs  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from scripts.train import build_rsl_rl_cfg, find_latest_checkpoint, get_action_noise_std  # noqa: E402


def infer_total_iterations(ckpt_path: str, cfg: Dict[str, Any]) -> int:
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(ckpt_path))
    if m:
        return int(m.group(1))
    return int(cfg.get("ppo", {}).get("max_iterations", 0))


def plot_learning_curve(history_path: str, png_path: str, run_id: str, stage: str) -> bool:
    """Plot training reward & episode length curves to a lightweight PNG."""
    if not os.path.exists(history_path):
        print(f"[eval] No training_history.json at {history_path}; skipping curve plot.")
        return False

    with open(history_path, "r", encoding="utf-8") as f:
        history: List[Dict[str, Any]] = json.load(f)

    if not history:
        return False

    iters = [h["iteration"] for h in history]
    rewards = [h["mean_reward"] for h in history]
    ep_lens = [h["mean_episode_length"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    axes[0].plot(iters, rewards, color="#d94e34", linewidth=2.0)
    axes[0].set_title(f"Mean Episode Reward ({stage})")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Mean Reward")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, ep_lens, color="#2b6cb0", linewidth=2.0)
    axes[1].set_title("Mean Episode Length (steps)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Steps")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Robo-Olympics 110m Hurdles | {run_id}", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig.savefig(png_path)
    plt.close(fig)
    return True


def resolve_checkpoint(run_dir: str, explicit_ckpt: Optional[str]) -> str:
    if explicit_ckpt:
        return explicit_ckpt
    latest_file = os.path.join(run_dir, "latest_checkpoint.txt")
    if os.path.exists(latest_file):
        with open(latest_file, "r", encoding="utf-8") as f:
            candidate = os.path.join(run_dir, f.read().strip())
        if os.path.exists(candidate):
            return candidate
    found = find_latest_checkpoint(run_dir)
    if found:
        return found
    raise FileNotFoundError(f"No model_*.pt checkpoint found in {run_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate policy, record MP4, and emit audit JSON/PNG.")
    parser.add_argument("--config", type=str, default="configs/stage0_smoke.yaml", help="Path to YAML config.")
    parser.add_argument("--run-id", type=str, required=True, help="Run identifier matching training run.")
    parser.add_argument("--run-dir", type=str, required=True, help="Directory holding checkpoints & video output.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint .pt path.")
    parser.add_argument("--audit-dir", type=str, default="reports/audit_logs", help="Directory for audit JSON/PNG.")
    parser.add_argument(
        "--audit-inbox-dir",
        type=str,
        default=None,
        help="Optional Drive inbox directory (e.g. /content/drive/MyDrive/PAI2_Hurdles/audit_inbox).",
    )
    parser.add_argument("--use-best", action="store_true", help="Prefer model_best.pt if present in run_dir.")
    parser.add_argument("--parent-checkpoint", type=str, default=None, help="Optional parent checkpoint path.")
    parser.add_argument("--no-eval-randomization", action="store_true", help="Disable eval reset perturbation.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Override eval episode count.")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 video recording.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda:0 if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_cfg = cfg.get("eval", {})
    stage = str(cfg.get("stage", "stage0_smoke"))
    num_episodes = int(args.num_episodes or eval_cfg.get("num_eval_episodes", 4))
    max_steps = int(eval_cfg.get("max_steps", 300))
    sim_fps = max(1, int(round(1.0 / float(cfg["env"]["dt"]))))
    video_fps = min(int(eval_cfg.get("video_fps", sim_fps)), sim_fps)

    explicit_ckpt = args.checkpoint
    if explicit_ckpt is None and args.use_best:
        best_candidate = os.path.join(args.run_dir, "model_best.pt")
        if os.path.exists(best_candidate):
            explicit_ckpt = best_candidate
    ckpt_path = resolve_checkpoint(args.run_dir, explicit_ckpt)
    total_iterations = infer_total_iterations(ckpt_path, cfg)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    parent_checkpoint = args.parent_checkpoint
    meta_path = os.path.join(args.run_dir, "run_metadata.json")
    if parent_checkpoint is None and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            parent_checkpoint = json.load(f).get("parent_checkpoint")

    record_video = not args.no_video
    randomize_reset = (not args.no_eval_randomization) and bool(eval_cfg.get("randomize_reset", True))
    env = HurdleEnv(
        cfg=cfg,
        num_envs=1,
        device=device,
        show_viewer=False,
        add_camera=record_video,
        auto_reset=False,
        randomize_reset=randomize_reset,
    )

    train_cfg = build_rsl_rl_cfg(cfg, run_id=args.run_id)
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    runner.load(ckpt_path)
    final_action_noise_std = get_action_noise_std(runner)
    policy = runner.get_inference_policy(device=device)

    goal_success_count = 0
    physical_fall_count = 0
    out_of_lane_count = 0
    timeout_count = 0
    failure_episodes: List[Dict[str, Any]] = []
    fall_trigger_counts: Dict[str, int] = {
        "roll_exceeded": 0,
        "pitch_exceeded": 0,
        "low_base_height": 0,
    }
    finish_times: List[float] = []
    episode_distances: List[float] = []
    abs_lateral_errors: List[float] = []
    abs_heading_errors_deg: List[float] = []
    forward_velocities: List[float] = []
    steady_state_velocities: List[float] = []
    steady_start_step = int(round(2.0 / env.dt))
    total_hurdles_faced = 0
    total_hurdles_geometric_pass = 0
    total_hurdles_cleared = 0
    total_hurdles_jump_cleared = 0
    total_hurdles_contacted = 0
    total_hurdles_knocked = 0
    total_hurdles_bypassed = 0
    knocked_per_episode: List[int] = []
    max_base_height = 0.0
    torque_norms: List[float] = []

    mp4_path = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")

    for ep in range(num_episodes):
        obs, _ = env.reset()
        recording_this_ep = record_video and (ep == 0) and (env.cam is not None)
        recorded_frames: List[np.ndarray] = []

        with torch.no_grad():
            for step_idx in range(max_steps):
                actions = policy(obs)
                obs, _rew, dones, _extras = env.step(actions)

                base_z = float(env.base_pos[0, 2].item())
                if base_z > max_base_height:
                    max_base_height = base_z
                torque_norms.append(float(torch.linalg.norm(env.torques[0]).item()))
                abs_lateral_errors.append(abs(float(env.base_pos[0, 1].item())))
                abs_heading_errors_deg.append(abs(math.degrees(float(env.base_yaw[0].item()))))
                vx_now = float(env.world_lin_vel[0, 0].item())
                forward_velocities.append(vx_now)
                if step_idx >= steady_start_step:
                    steady_state_velocities.append(vx_now)

                if recording_this_ep:
                    env.update_tracking_camera(env_idx=0)
                    render_out = env.cam.render(rgb=True)
                    rgb = render_out[0] if isinstance(render_out, tuple) else render_out
                    if isinstance(rgb, torch.Tensor):
                        rgb = rgb.detach().cpu().numpy()
                    if rgb is not None:
                        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
                        if rgb_u8.ndim == 3 and rgb_u8.shape[-1] == 4:
                            rgb_u8 = rgb_u8[:, :, :3]
                        recorded_frames.append(rgb_u8)

                if bool(dones[0].item()):
                    break

        if recording_this_ep and recorded_frames:
            os.makedirs(args.run_dir, exist_ok=True)
            imageio.mimsave(mp4_path, recorded_frames, fps=video_fps)
            print(f"[eval] Saved headless MP4 video ({len(recorded_frames)} frames @ {video_fps} fps): {mp4_path}")

        episode_distances.append(max(0.0, float(env.base_pos[0, 0].item() - env.start_x)))

        finished = bool(env.finished_buf[0].item())
        physical_fall = bool(env.physical_fall_buf[0].item())
        out_of_lane = bool(env.out_of_lane_buf[0].item())
        term_time_sec = float(env.episode_length_buf[0].item()) * env.dt

        if finished:
            goal_success_count += 1
            finish_times.append(term_time_sec)
        else:
            term_reason = "timeout"
            fall_trigger = None
            if physical_fall:
                physical_fall_count += 1
                term_reason = "physical_fall"
                roll_abs = abs(float(env.base_roll[0].item()))
                pitch_abs = abs(float(env.base_pitch[0].item()))
                base_h = float(env.base_pos[0, 2].item())
                triggers: List[str] = []
                if roll_abs > env.term_roll_rad:
                    fall_trigger_counts["roll_exceeded"] += 1
                    triggers.append("roll")
                if pitch_abs > env.term_pitch_rad:
                    fall_trigger_counts["pitch_exceeded"] += 1
                    triggers.append("pitch")
                if base_h < env.term_base_height:
                    fall_trigger_counts["low_base_height"] += 1
                    triggers.append("base_height")
                fall_trigger = "+".join(triggers) if triggers else "unknown"
            elif out_of_lane:
                out_of_lane_count += 1
                term_reason = "out_of_lane"
            else:
                timeout_count += 1

            failure_episodes.append(
                {
                    "episode": ep,
                    "termination_reason": term_reason,
                    "fall_trigger": fall_trigger,
                    "termination_x_m": round(float(env.base_pos[0, 0].item()), 3),
                    "termination_y_m": round(float(env.base_pos[0, 1].item()), 3),
                    "termination_time_sec": round(term_time_sec, 3),
                    "roll_deg": round(math.degrees(float(env.base_roll[0].item())), 2),
                    "pitch_deg": round(math.degrees(float(env.base_pitch[0].item())), 2),
                    "base_height_m": round(float(env.base_pos[0, 2].item()), 3),
                }
            )

        if env.num_hurdles > 0:
            geom_passed = int(env.hurdle_geometric_pass[0].sum().item())
            cleared = int(env.hurdle_cleared[0].sum().item())
            jump_cleared = int(env.hurdle_jump_cleared[0].sum().item())
            contacted = int(env.hurdle_contacted[0].sum().item())
            knocked = int(env.hurdle_knocked[0].sum().item())
            bypassed = int(env.hurdle_bypassed[0].sum().item())
            total_hurdles_faced += env.num_hurdles
            total_hurdles_geometric_pass += geom_passed
            total_hurdles_cleared += cleared
            total_hurdles_jump_cleared += jump_cleared
            total_hurdles_contacted += contacted
            total_hurdles_knocked += knocked
            total_hurdles_bypassed += bypassed
            knocked_per_episode.append(knocked)
        else:
            knocked_per_episode.append(0)

    denom = max(num_episodes, 1)
    goal_success_rate = round(goal_success_count / denom, 4)
    physical_fall_rate = round(physical_fall_count / denom, 4)
    out_of_lane_rate = round(out_of_lane_count / denom, 4)
    timeout_rate = round(timeout_count / denom, 4)

    metrics = {
        "completion_rate": goal_success_rate,
        "goal_success_rate": goal_success_rate,
        "physical_fall_rate": physical_fall_rate,
        "out_of_lane_rate": out_of_lane_rate,
        "timeout_rate": timeout_rate,
        "fall_rate": round((physical_fall_count + out_of_lane_count) / denom, 4),
        "hurdle_clear_rate": (
            round(total_hurdles_cleared / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "geometric_pass_rate": (
            round(total_hurdles_geometric_pass / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "clean_clear_rate": (
            round(total_hurdles_cleared / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "jump_clear_rate": (
            round(total_hurdles_jump_cleared / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "hurdle_contact_rate": (
            round(total_hurdles_contacted / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "hurdle_knockdown_rate": (
            round(total_hurdles_knocked / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "hurdle_bypass_rate": (
            round(total_hurdles_bypassed / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "knocked_hurdles_avg": round(float(np.mean(knocked_per_episode)), 4),
        "finish_time_sec": round(float(np.mean(finish_times)), 4) if finish_times else None,
        "mean_distance_m": round(float(np.mean(episode_distances)), 4) if episode_distances else 0.0,
        "mean_abs_lateral_error_m": round(float(np.mean(abs_lateral_errors)), 4) if abs_lateral_errors else 0.0,
        "mean_abs_heading_error_deg": (
            round(float(np.mean(abs_heading_errors_deg)), 4) if abs_heading_errors_deg else 0.0
        ),
        "mean_forward_velocity_mps": round(float(np.mean(forward_velocities)), 4) if forward_velocities else 0.0,
        "steady_state_velocity_mps": (
            round(float(np.mean(steady_state_velocities)), 4) if steady_state_velocities else None
        ),
        "max_base_height_m": round(max_base_height, 4),
        "mean_torque_norm": round(float(np.mean(torque_norms)), 4) if torque_norms else 0.0,
        "final_action_noise_std": round(final_action_noise_std, 4),
    }

    failure_summary = {
        "total_failures": len(failure_episodes),
        "physical_fall_count": physical_fall_count,
        "out_of_lane_count": out_of_lane_count,
        "timeout_count": timeout_count,
        "fall_trigger_counts": fall_trigger_counts,
        "mean_failure_x_m": (
            round(float(np.mean([f["termination_x_m"] for f in failure_episodes])), 3)
            if failure_episodes
            else None
        ),
        "mean_failure_time_sec": (
            round(float(np.mean([f["termination_time_sec"] for f in failure_episodes])), 3)
            if failure_episodes
            else None
        ),
    }

    summary = {
        "run_id": args.run_id,
        "stage": stage,
        "checkpoint_used": os.path.basename(ckpt_path),
        "parent_checkpoint": parent_checkpoint,
        "total_iterations": total_iterations,
        "eval_episodes": num_episodes,
        "eval_randomized_reset": randomize_reset,
        "reward_weights": cfg.get("reward_weights", {}),
        "metrics": metrics,
        "failure_summary": failure_summary,
        "failure_episodes": failure_episodes[:50],
    }

    os.makedirs(args.audit_dir, exist_ok=True)
    audit_json_path = os.path.join(args.audit_dir, f"{args.run_id}_summary.json")
    with open(audit_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Mirror lightweight audit JSON to run_dir on Drive
    drive_json_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    os.makedirs(args.run_dir, exist_ok=True)
    shutil.copy2(audit_json_path, drive_json_path)

    # Generate learning curve PNG in audit_dir and mirror to run_dir
    history_path = os.path.join(args.run_dir, "training_history.json")
    audit_png_path = os.path.join(args.audit_dir, f"{args.run_id}_learning_curve.png")
    curve_generated = plot_learning_curve(history_path, audit_png_path, run_id=args.run_id, stage=stage)
    if curve_generated:
        shutil.copy2(audit_png_path, os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png"))
        print(f"[eval] Saved learning curve PNG: {audit_png_path}")

    # Copy lightweight audit files into Drive audit_inbox if requested
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(audit_json_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_summary.json"))
        if curve_generated:
            shutil.copy2(audit_png_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_learning_curve.png"))
        print(f"[eval] Copied audit artifacts to inbox: {args.audit_inbox_dir}")

    print(f"[eval] Saved audit summary JSON: {audit_json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
