"""Headless EGL evaluation, MP4 recording, and audit JSON/PNG reporting."""

from __future__ import annotations

import argparse
import glob
import json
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
from scripts.train import build_rsl_rl_cfg, find_latest_checkpoint  # noqa: E402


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

    ckpt_path = resolve_checkpoint(args.run_dir, args.checkpoint)
    total_iterations = infer_total_iterations(ckpt_path, cfg)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    record_video = not args.no_video
    env = HurdleEnv(
        cfg=cfg,
        num_envs=1,
        device=device,
        show_viewer=False,
        add_camera=record_video,
        auto_reset=False,
    )

    train_cfg = build_rsl_rl_cfg(cfg, run_id=args.run_id)
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=device)

    completed_count = 0
    fall_count = 0
    finish_times: List[float] = []
    total_hurdles_faced = 0
    total_hurdles_cleared = 0
    knocked_per_episode: List[int] = []
    max_base_height = 0.0
    torque_norms: List[float] = []

    mp4_path = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")

    for ep in range(num_episodes):
        obs, _ = env.reset()
        recording_this_ep = record_video and (ep == 0) and (env.cam is not None)
        recorded_frames: List[np.ndarray] = []

        with torch.no_grad():
            for _step in range(max_steps):
                actions = policy(obs)
                obs, _rew, dones, _extras = env.step(actions)

                base_z = float(env.base_pos[0, 2].item())
                if base_z > max_base_height:
                    max_base_height = base_z
                torque_norms.append(float(torch.linalg.norm(env.torques[0]).item()))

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

        finished = bool(env.finished_buf[0].item())
        fell = bool(env.fell_buf[0].item())
        if finished:
            completed_count += 1
            finish_times.append(float(env.episode_length_buf[0].item()) * env.dt)
        if fell:
            fall_count += 1

        if env.num_hurdles > 0:
            cleared = int(env.hurdle_cleared[0].sum().item())
            knocked = int(env.hurdle_knocked[0].sum().item())
            total_hurdles_faced += env.num_hurdles
            total_hurdles_cleared += cleared
            knocked_per_episode.append(knocked)
        else:
            knocked_per_episode.append(0)

    metrics = {
        "completion_rate": round(completed_count / max(num_episodes, 1), 4),
        "hurdle_clear_rate": (
            round(total_hurdles_cleared / total_hurdles_faced, 4)
            if total_hurdles_faced > 0
            else None
        ),
        "knocked_hurdles_avg": round(float(np.mean(knocked_per_episode)), 4),
        "finish_time_sec": round(float(np.mean(finish_times)), 4) if finish_times else None,
        "fall_rate": round(fall_count / max(num_episodes, 1), 4),
        "max_base_height_m": round(max_base_height, 4),
        "mean_torque_norm": round(float(np.mean(torque_norms)), 4) if torque_norms else 0.0,
    }

    summary = {
        "run_id": args.run_id,
        "stage": stage,
        "total_iterations": total_iterations,
        "reward_weights": cfg.get("reward_weights", {}),
        "metrics": metrics,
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
    if plot_learning_curve(history_path, audit_png_path, run_id=args.run_id, stage=stage):
        shutil.copy2(audit_png_path, os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png"))
        print(f"[eval] Saved learning curve PNG: {audit_png_path}")

    print(f"[eval] Saved audit summary JSON: {audit_json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
