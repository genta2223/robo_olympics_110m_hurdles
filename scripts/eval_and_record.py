"""Headless EGL parallelized evaluation, MP4 recording, and audit JSON/PNG reporting."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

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
    parser = argparse.ArgumentParser(description="Parallelized policy evaluation, MP4 recording, and audit JSON/PNG.")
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


def save_keyframes_grid(
    frames: List[np.ndarray],
    png_path: str,
    run_id: str,
    video_fps: int = 50,
    num_frames: int = 12,
    cols: int = 4,
) -> bool:
    """Save an evenly spaced contact-sheet PNG of keyframes from RGB video frames."""
    if not frames:
        return False
    try:
        n_total = len(frames)
        k = min(max(1, num_frames), n_total)
        indices = np.linspace(0, n_total - 1, k, dtype=int).tolist()
        n_cols = min(cols, k)
        n_rows = int(math.ceil(k / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.7 * n_rows), dpi=120)
        axes_arr = np.atleast_1d(axes).ravel()
        fps_safe = max(int(video_fps), 1)
        for ax_idx, ax in enumerate(axes_arr):
            if ax_idx < len(indices):
                f_idx = indices[ax_idx]
                ax.imshow(frames[f_idx])
                ax.set_title(f"t={f_idx / fps_safe:.2f}s (f={f_idx})", fontsize=8)
            ax.axis("off")

        fig.suptitle(f"Keyframes | {run_id}", fontsize=10)
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[eval] Saved keyframes contact sheet ({k} frames): {png_path}")
        return True
    except Exception as exc:
        print(f"[eval] WARNING: Failed to generate keyframes PNG ({png_path}): {exc}")
        return False


def _record_single_episode_video(
    cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    ckpt_path: str,
    mp4_path: str,
    max_steps: int,
    video_fps: int,
    device: str,
    randomize_reset: bool,
    max_attempts: int = 5,
    keyframes_path: Optional[str] = None,
    run_id: str = "",
) -> Tuple[bool, bool, Dict[str, Any]]:
    """Record 1 representative episode (priority: all-verified finish > finish > longest distance)."""
    vid_env = HurdleEnv(
        cfg=cfg,
        num_envs=1,
        device=device,
        show_viewer=False,
        add_camera=True,
        auto_reset=False,
        randomize_reset=randomize_reset,
        use_spacing_sampling=False,
    )
    vid_runner = OnPolicyRunner(vid_env, copy.deepcopy(train_cfg), log_dir=None, device=device)
    vid_runner.load(ckpt_path)
    policy = vid_runner.get_inference_policy(device=device)

    best_frames: List[np.ndarray] = []
    best_dist = -1.0
    best_finished = False
    best_all_verified = False
    best_ver_pattern: Optional[str] = None
    best_rank = (-1, -1, -1.0)
    chosen_attempt = 1

    for attempt in range(1, max(1, max_attempts) + 1):
        obs, _ = vid_env.reset()
        frames: List[np.ndarray] = []

        with torch.no_grad():
            for _step in range(max_steps):
                actions = policy(obs)
                obs, _rew, dones, _extras = vid_env.step(actions)
                if vid_env.cam is not None:
                    vid_env.update_tracking_camera(env_idx=0)
                    render_out = vid_env.cam.render(rgb=True)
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

        finished = bool(vid_env.finished_buf[0].item())
        dist = float(vid_env.base_pos[0, 0].item() - vid_env.start_x)
        if vid_env.num_hurdles > 0:
            ver_bits = [bool(vid_env.hurdle_verified_rewarded[0, h].item()) for h in range(vid_env.num_hurdles)]
            ver_pat = "".join("1" if b else "0" for b in ver_bits)
            all_ver = finished and all(ver_bits)
        else:
            ver_pat = None
            all_ver = False

        rank = (1 if all_ver else 0, 1 if finished else 0, dist)
        if rank > best_rank:
            best_rank = rank
            best_frames = frames
            best_dist = dist
            best_finished = finished
            best_all_verified = all_ver
            best_ver_pattern = ver_pat
            chosen_attempt = attempt
        if all_ver:
            break

    mp4_saved = False
    keyframes_saved = False
    if best_frames:
        os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
        imageio.mimsave(mp4_path, best_frames, fps=video_fps)
        mp4_saved = True
        status = (
            f"ALL_VERIFIED({best_ver_pattern})"
            if best_all_verified
            else (f"SUCCESS(ver={best_ver_pattern})" if best_finished else f"best_dist={best_dist:.2f}m")
        )
        print(
            f"[eval] Saved headless MP4 video (attempt {chosen_attempt}/{max_attempts}, {status}, "
            f"{len(best_frames)} frames @ {video_fps} fps): {mp4_path}"
        )
        if keyframes_path:
            keyframes_saved = save_keyframes_grid(
                frames=best_frames,
                png_path=keyframes_path,
                run_id=run_id or os.path.basename(mp4_path),
                video_fps=video_fps,
            )

    video_meta = {
        "checkpoint_used": os.path.basename(ckpt_path),
        "attempt": chosen_attempt,
        "max_attempts": max_attempts,
        "finished": best_finished,
        "all_verified": best_all_verified,
        "verified_pattern": best_ver_pattern,
        "distance_m": round(best_dist, 3),
    }

    del vid_runner, vid_env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return mp4_saved, keyframes_saved, video_meta


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_cfg = cfg.get("eval", {})
    stage = str(cfg.get("stage", "stage0_smoke"))
    num_episodes = int(args.num_episodes or eval_cfg.get("num_eval_episodes", 4))
    max_steps = int(eval_cfg.get("max_steps", 600))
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

    # Parallelized quantitative evaluation (up to 100 envs in parallel)
    batch_envs = min(num_episodes, 100)
    eval_env = HurdleEnv(
        cfg=cfg,
        num_envs=batch_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=randomize_reset,
        use_spacing_sampling=False,
    )

    train_cfg = build_rsl_rl_cfg(cfg, run_id=args.run_id)
    runner = OnPolicyRunner(eval_env, copy.deepcopy(train_cfg), log_dir=None, device=device)
    runner.load(ckpt_path)
    final_action_noise_std = get_action_noise_std(runner)
    policy = runner.get_inference_policy(device=device)

    steady_start_step = int(round(2.0 / eval_env.dt))
    dev = eval_env.device
    num_hurdles = int(eval_env.num_hurdles)

    goal_success_count = 0
    all_clean_finish_count = 0
    all_verified_finish_count = 0
    any_bypass_episode_count = 0
    physical_fall_count = 0
    out_of_lane_count = 0
    hurdle_fail_count = 0
    invalid_finish_count = 0
    stall_count = 0
    timeout_count = 0
    failure_episodes: List[Dict[str, Any]] = []
    fall_trigger_counts: Dict[str, int] = {
        "roll_exceeded": 0,
        "pitch_exceeded": 0,
        "low_base_height": 0,
    }

    finish_times: List[float] = []
    episode_distances: List[float] = []
    ep_mean_lateral_errors: List[float] = []
    ep_mean_heading_errors_deg: List[float] = []
    ep_mean_forward_velocities: List[float] = []
    ep_mean_steady_velocities: List[float] = []
    ep_mean_torque_norms: List[float] = []
    max_base_height = 0.0

    total_hurdles_faced = 0
    total_hurdles_geometric_pass = 0
    total_hurdles_cleared = 0
    total_hurdles_jump_cleared = 0
    total_hurdles_phys_jump_landed = 0
    total_hurdles_verified = 0
    total_hurdles_clean_and_verified = 0
    total_hurdles_clean_without_verified = 0
    total_hurdles_legacy_without_verified = 0
    total_hurdles_legacy_only_cross_recorded = 0
    total_hurdles_legacy_only_support_at_cross = 0
    total_hurdles_verified_without_legacy = 0
    total_hurdles_contacted = 0
    total_hurdles_knocked = 0
    total_hurdles_bypassed = 0
    knocked_per_episode: List[int] = []
    per_h_reached = [0] * num_hurdles
    per_h_clean = [0] * num_hurdles
    per_h_verified = [0] * num_hurdles
    per_h_contact = [0] * num_hurdles
    per_h_bypass = [0] * num_hurdles
    verified_pattern_counts: Dict[str, int] = {f"{k:03b}": 0 for k in range(8)} if num_hurdles == 3 else {}

    ep_global_idx = 0
    remaining = num_episodes

    while remaining > 0:
        active_count = min(remaining, batch_envs)
        obs, _ = eval_env.reset()

        active_mask = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        active_mask[:active_count] = True

        ep_steps = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        ep_vx_sum = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        ep_steady_vx_sum = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        ep_steady_steps = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        ep_abs_lat_sum = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        ep_abs_head_sum = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        ep_torque_sum = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        ep_max_z = torch.zeros(batch_envs, device=dev, dtype=torch.float32)

        # Frozen terminal snapshots (captured at first termination for each env)
        snap_finished = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_physical_fall = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_out_of_lane = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_hurdle_fail = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_invalid_finish = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_stalled = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_x = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_has_failed_hurdle = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_failed_hurdle_x = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_all_clean_finish = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_all_verified_finish = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_any_bypass_ep = torch.zeros(batch_envs, device=dev, dtype=torch.bool)
        snap_y = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_z = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_roll = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_pitch = torch.zeros(batch_envs, device=dev, dtype=torch.float32)
        snap_geom = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_cleared = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_jump_cleared = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_phys_jump_landed = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_verified = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_clean_and_verified = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_clean_without_verified = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_legacy_without_verified = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_legacy_only_cross_rec = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_legacy_only_support = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_verified_without_legacy = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_contacted = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_knocked = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        snap_bypassed = torch.zeros(batch_envs, device=dev, dtype=torch.long)
        ep_h_reached = torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        snap_h_reached = (
            torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        )
        snap_h_clean = (
            torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        )
        snap_h_verified = (
            torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        )
        snap_h_contact = (
            torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        )
        snap_h_bypass = (
            torch.zeros((batch_envs, num_hurdles), device=dev, dtype=torch.bool) if num_hurdles > 0 else None
        )

        with torch.no_grad():
            for step_idx in range(max_steps):
                if not bool(active_mask.any().item()):
                    break

                actions = policy(obs)
                obs, _rew, dones, _extras = eval_env.step(actions)

                act_f = active_mask.to(dtype=torch.float32)
                ep_steps += active_mask.long()
                vx_now = eval_env.world_lin_vel[:, 0]
                ep_vx_sum += vx_now * act_f
                if step_idx >= steady_start_step:
                    ep_steady_vx_sum += vx_now * act_f
                    ep_steady_steps += active_mask.long()
                ep_abs_lat_sum += torch.abs(eval_env.base_pos[:, 1]) * act_f
                ep_abs_head_sum += torch.abs(eval_env.base_yaw) * (180.0 / math.pi) * act_f
                ep_torque_sum += torch.linalg.norm(eval_env.torques, dim=1) * act_f
                ep_max_z = torch.where(active_mask, torch.maximum(ep_max_z, eval_env.base_pos[:, 2]), ep_max_z)
                if num_hurdles > 0 and ep_h_reached is not None:
                    dx_all = eval_env.hurdle_initial_x - eval_env.base_pos[:, 0:1]
                    ep_h_reached |= active_mask.unsqueeze(1) & (dx_all <= 0.80)

                just_done = active_mask & (dones | (step_idx == max_steps - 1))
                if bool(just_done.any().item()):
                    snap_finished = torch.where(just_done, eval_env.finished_buf, snap_finished)
                    snap_physical_fall = torch.where(just_done, eval_env.physical_fall_buf, snap_physical_fall)
                    snap_out_of_lane = torch.where(just_done, eval_env.out_of_lane_buf, snap_out_of_lane)
                    snap_hurdle_fail = torch.where(just_done, eval_env.hurdle_fail_term_buf, snap_hurdle_fail)
                    snap_invalid_finish = torch.where(just_done, eval_env.invalid_finish_buf, snap_invalid_finish)
                    snap_stalled = torch.where(just_done, eval_env.stalled_buf, snap_stalled)
                    snap_x = torch.where(just_done, eval_env.base_pos[:, 0], snap_x)
                    snap_y = torch.where(just_done, eval_env.base_pos[:, 1], snap_y)
                    snap_z = torch.where(just_done, eval_env.base_pos[:, 2], snap_z)
                    snap_roll = torch.where(just_done, eval_env.base_roll, snap_roll)
                    snap_pitch = torch.where(just_done, eval_env.base_pitch, snap_pitch)
                    if eval_env.num_hurdles > 0:
                        h_clean = eval_env.hurdle_cleared
                        h_legacy = eval_env.hurdle_jump_cleared
                        h_phys = eval_env.hurdle_physical_jump_landed
                        h_ver = eval_env.hurdle_verified_rewarded
                        failed_mask = eval_env.hurdle_failed
                        has_failed_h = failed_mask.any(dim=1)
                        first_failed_idx = failed_mask.to(dtype=torch.long).argmax(dim=1)
                        failed_hx = eval_env.hurdle_initial_x.gather(1, first_failed_idx.unsqueeze(1)).squeeze(1)
                        snap_has_failed_hurdle = torch.where(just_done, has_failed_h, snap_has_failed_hurdle)
                        snap_failed_hurdle_x = torch.where(just_done, failed_hx, snap_failed_hurdle_x)
                        snap_all_clean_finish = torch.where(
                            just_done, eval_env.finished_buf & h_clean.all(dim=1), snap_all_clean_finish
                        )
                        snap_all_verified_finish = torch.where(
                            just_done, eval_env.finished_buf & h_ver.all(dim=1), snap_all_verified_finish
                        )
                        snap_any_bypass_ep = torch.where(
                            just_done, eval_env.hurdle_bypassed.any(dim=1), snap_any_bypass_ep
                        )
                        snap_geom = torch.where(just_done, eval_env.hurdle_geometric_pass.sum(dim=1), snap_geom)
                        snap_cleared = torch.where(just_done, h_clean.sum(dim=1), snap_cleared)
                        snap_jump_cleared = torch.where(just_done, h_legacy.sum(dim=1), snap_jump_cleared)
                        snap_phys_jump_landed = torch.where(just_done, h_phys.sum(dim=1), snap_phys_jump_landed)
                        snap_verified = torch.where(just_done, h_ver.sum(dim=1), snap_verified)
                        snap_clean_and_verified = torch.where(
                            just_done, (h_clean & h_ver).sum(dim=1), snap_clean_and_verified
                        )
                        snap_clean_without_verified = torch.where(
                            just_done, (h_clean & (~h_ver)).sum(dim=1), snap_clean_without_verified
                        )
                        h_legacy_only = h_legacy & (~h_ver)
                        h_cross_rec = eval_env.hurdle_cross_recorded
                        h_cross_sup = eval_env.hurdle_cross_support
                        snap_legacy_without_verified = torch.where(
                            just_done, h_legacy_only.sum(dim=1), snap_legacy_without_verified
                        )
                        snap_legacy_only_cross_rec = torch.where(
                            just_done, (h_legacy_only & h_cross_rec).sum(dim=1), snap_legacy_only_cross_rec
                        )
                        snap_legacy_only_support = torch.where(
                            just_done, (h_legacy_only & h_cross_rec & h_cross_sup).sum(dim=1), snap_legacy_only_support
                        )
                        snap_verified_without_legacy = torch.where(
                            just_done, (h_ver & (~h_legacy)).sum(dim=1), snap_verified_without_legacy
                        )
                        snap_contacted = torch.where(just_done, eval_env.hurdle_contacted.sum(dim=1), snap_contacted)
                        snap_knocked = torch.where(just_done, eval_env.hurdle_knocked.sum(dim=1), snap_knocked)
                        snap_bypassed = torch.where(just_done, eval_env.hurdle_bypassed.sum(dim=1), snap_bypassed)
                        jd2 = just_done.unsqueeze(1)
                        if ep_h_reached is not None and snap_h_reached is not None:
                            snap_h_reached = torch.where(jd2, ep_h_reached, snap_h_reached)
                        if snap_h_clean is not None:
                            snap_h_clean = torch.where(jd2, h_clean, snap_h_clean)
                        if snap_h_verified is not None:
                            snap_h_verified = torch.where(jd2, h_ver, snap_h_verified)
                        if snap_h_contact is not None:
                            snap_h_contact = torch.where(jd2, eval_env.hurdle_contacted, snap_h_contact)
                        if snap_h_bypass is not None:
                            snap_h_bypass = torch.where(jd2, eval_env.hurdle_bypassed, snap_h_bypass)
                    active_mask = active_mask & (~just_done)

        # Aggregate per-episode statistics (equal weight per episode)
        for i in range(active_count):
            steps_i = max(int(ep_steps[i].item()), 1)
            term_time_sec = steps_i * eval_env.dt
            ep_mean_forward_velocities.append(float(ep_vx_sum[i].item()) / steps_i)
            steady_n = int(ep_steady_steps[i].item())
            if steady_n > 0:
                ep_mean_steady_velocities.append(float(ep_steady_vx_sum[i].item()) / steady_n)
            ep_mean_lateral_errors.append(float(ep_abs_lat_sum[i].item()) / steps_i)
            ep_mean_heading_errors_deg.append(float(ep_abs_head_sum[i].item()) / steps_i)
            ep_mean_torque_norms.append(float(ep_torque_sum[i].item()) / steps_i)
            max_base_height = max(max_base_height, float(ep_max_z[i].item()))
            episode_distances.append(max(0.0, float(snap_x[i].item() - eval_env.start_x)))

            finished = bool(snap_finished[i].item())
            physical_fall = bool(snap_physical_fall[i].item())
            out_of_lane = bool(snap_out_of_lane[i].item())
            hurdle_fail = bool(snap_hurdle_fail[i].item())
            invalid_fin = bool(snap_invalid_finish[i].item())
            stalled = bool(snap_stalled[i].item())

            if eval_env.num_hurdles > 0:
                if bool(snap_all_clean_finish[i].item()):
                    all_clean_finish_count += 1
                if bool(snap_all_verified_finish[i].item()):
                    all_verified_finish_count += 1
                if bool(snap_any_bypass_ep[i].item()):
                    any_bypass_episode_count += 1

            if finished:
                goal_success_count += 1
                finish_times.append(term_time_sec)
            else:
                term_reason = "timeout"
                fall_trigger = None
                if physical_fall:
                    physical_fall_count += 1
                    term_reason = "physical_fall"
                    roll_abs = abs(float(snap_roll[i].item()))
                    pitch_abs = abs(float(snap_pitch[i].item()))
                    base_h = float(snap_z[i].item())
                    triggers: List[str] = []
                    if roll_abs > eval_env.term_roll_rad:
                        fall_trigger_counts["roll_exceeded"] += 1
                        triggers.append("roll")
                    if pitch_abs > eval_env.term_pitch_rad:
                        fall_trigger_counts["pitch_exceeded"] += 1
                        triggers.append("pitch")
                    if base_h < eval_env.term_base_height:
                        fall_trigger_counts["low_base_height"] += 1
                        triggers.append("base_height")
                    fall_trigger = "+".join(triggers) if triggers else "unknown"
                elif out_of_lane:
                    out_of_lane_count += 1
                    term_reason = "out_of_lane"
                elif hurdle_fail:
                    hurdle_fail_count += 1
                    term_reason = "hurdle_failed"
                elif invalid_fin:
                    invalid_finish_count += 1
                    term_reason = "invalid_finish"
                elif stalled:
                    stall_count += 1
                    term_reason = "stall"
                else:
                    timeout_count += 1

                rel_fail_x = (
                    round(float(snap_x[i].item() - snap_failed_hurdle_x[i].item()), 3)
                    if (eval_env.num_hurdles > 0 and bool(snap_has_failed_hurdle[i].item()))
                    else None
                )
                failure_episodes.append(
                    {
                        "episode": ep_global_idx,
                        "termination_reason": term_reason,
                        "fall_trigger": fall_trigger,
                        "termination_x_m": round(float(snap_x[i].item()), 3),
                        "relative_failure_x_m": rel_fail_x,
                        "termination_y_m": round(float(snap_y[i].item()), 3),
                        "termination_time_sec": round(term_time_sec, 3),
                        "roll_deg": round(math.degrees(float(snap_roll[i].item())), 2),
                        "pitch_deg": round(math.degrees(float(snap_pitch[i].item())), 2),
                        "base_height_m": round(float(snap_z[i].item()), 3),
                    }
                )

            if eval_env.num_hurdles > 0:
                total_hurdles_faced += eval_env.num_hurdles
                total_hurdles_geometric_pass += int(snap_geom[i].item())
                total_hurdles_cleared += int(snap_cleared[i].item())
                total_hurdles_jump_cleared += int(snap_jump_cleared[i].item())
                total_hurdles_phys_jump_landed += int(snap_phys_jump_landed[i].item())
                total_hurdles_verified += int(snap_verified[i].item())
                total_hurdles_clean_and_verified += int(snap_clean_and_verified[i].item())
                total_hurdles_clean_without_verified += int(snap_clean_without_verified[i].item())
                total_hurdles_legacy_without_verified += int(snap_legacy_without_verified[i].item())
                total_hurdles_legacy_only_cross_recorded += int(snap_legacy_only_cross_rec[i].item())
                total_hurdles_legacy_only_support_at_cross += int(snap_legacy_only_support[i].item())
                total_hurdles_verified_without_legacy += int(snap_verified_without_legacy[i].item())
                total_hurdles_contacted += int(snap_contacted[i].item())
                knocked_i = int(snap_knocked[i].item())
                total_hurdles_knocked += knocked_i
                total_hurdles_bypassed += int(snap_bypassed[i].item())
                knocked_per_episode.append(knocked_i)
                if (
                    snap_h_reached is not None
                    and snap_h_clean is not None
                    and snap_h_verified is not None
                    and snap_h_contact is not None
                    and snap_h_bypass is not None
                ):
                    for h_idx in range(num_hurdles):
                        per_h_reached[h_idx] += int(snap_h_reached[i, h_idx].item())
                        per_h_clean[h_idx] += int(snap_h_clean[i, h_idx].item())
                        per_h_verified[h_idx] += int(snap_h_verified[i, h_idx].item())
                        per_h_contact[h_idx] += int(snap_h_contact[i, h_idx].item())
                        per_h_bypass[h_idx] += int(snap_h_bypass[i, h_idx].item())
                    if num_hurdles == 3:
                        pat = "".join("1" if bool(snap_h_verified[i, h_idx].item()) else "0" for h_idx in range(3))
                        verified_pattern_counts[pat] = verified_pattern_counts.get(pat, 0) + 1
            else:
                knocked_per_episode.append(0)

            ep_global_idx += 1

        remaining -= active_count

    # Release parallel eval scene before creating single-env camera scene for MP4
    del runner, eval_env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mp4_path = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")
    keyframes_path = os.path.join(args.run_dir, f"{args.run_id}_keyframes.png")
    mp4_saved = False
    keyframes_saved = False
    video_meta: Optional[Dict[str, Any]] = None
    if record_video:
        mp4_saved, keyframes_saved, video_meta = _record_single_episode_video(
            cfg=cfg,
            train_cfg=train_cfg,
            ckpt_path=ckpt_path,
            mp4_path=mp4_path,
            max_steps=max_steps,
            video_fps=video_fps,
            device=device,
            randomize_reset=randomize_reset,
            keyframes_path=keyframes_path,
            run_id=args.run_id,
        )

    denom = max(num_episodes, 1)
    goal_success_rate = round(goal_success_count / denom, 4)
    physical_fall_rate = round(physical_fall_count / denom, 4)
    out_of_lane_rate = round(out_of_lane_count / denom, 4)
    hurdle_fail_rate = round(hurdle_fail_count / denom, 4)
    invalid_finish_rate = round(invalid_finish_count / denom, 4)
    stall_rate = round(stall_count / denom, 4)
    timeout_rate = round(timeout_count / denom, 4)

    metrics = {
        "completion_rate": goal_success_rate,
        "goal_success_rate": goal_success_rate,
        "all_clean_finish_rate": round(all_clean_finish_count / denom, 4) if num_hurdles > 0 else None,
        "all_verified_finish_rate": round(all_verified_finish_count / denom, 4) if num_hurdles > 0 else None,
        "verified_given_goal": (
            round(all_verified_finish_count / goal_success_count, 4)
            if (num_hurdles > 0 and goal_success_count > 0)
            else None
        ),
        "any_bypass_episode_rate": round(any_bypass_episode_count / denom, 4) if num_hurdles > 0 else None,
        "physical_fall_rate": physical_fall_rate,
        "out_of_lane_rate": out_of_lane_rate,
        "hurdle_fail_rate": hurdle_fail_rate,
        "invalid_finish_rate": invalid_finish_rate,
        "stall_rate": stall_rate,
        "timeout_rate": timeout_rate,
        "fall_rate": round((physical_fall_count + out_of_lane_count) / denom, 4),
        "hurdle_clear_rate": (
            round(total_hurdles_cleared / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "geometric_pass_rate": (
            round(total_hurdles_geometric_pass / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "clean_clear_rate": (
            round(total_hurdles_cleared / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "jump_clear_rate": (
            round(total_hurdles_jump_cleared / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "legacy_jump_clear_rate": (
            round(total_hurdles_jump_cleared / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "physical_jump_landed_rate": (
            round(total_hurdles_phys_jump_landed / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "verified_airborne_clear_rate": (
            round(total_hurdles_verified / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "verified_given_clean": (
            round(total_hurdles_clean_and_verified / total_hurdles_cleared, 4) if total_hurdles_cleared > 0 else None
        ),
        "clean_without_verified_rate": (
            round(total_hurdles_clean_without_verified / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "legacy_without_verified_rate": (
            round(total_hurdles_legacy_without_verified / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "legacy_only_count": total_hurdles_legacy_without_verified if total_hurdles_faced > 0 else None,
        "legacy_only_cross_recorded_count": (
            total_hurdles_legacy_only_cross_recorded if total_hurdles_faced > 0 else None
        ),
        "legacy_only_support_at_cross_rate": (
            round(total_hurdles_legacy_only_support_at_cross / total_hurdles_legacy_only_cross_recorded, 4)
            if total_hurdles_legacy_only_cross_recorded > 0
            else None
        ),
        "verified_without_legacy_rate": (
            round(total_hurdles_verified_without_legacy / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "hurdle_contact_rate": (
            round(total_hurdles_contacted / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "hurdle_knockdown_rate": (
            round(total_hurdles_knocked / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "hurdle_bypass_rate": (
            round(total_hurdles_bypassed / total_hurdles_faced, 4) if total_hurdles_faced > 0 else None
        ),
        "knocked_hurdles_avg": round(float(np.mean(knocked_per_episode)), 4),
        "finish_time_sec": round(float(np.mean(finish_times)), 4) if finish_times else None,
        "mean_distance_m": round(float(np.mean(episode_distances)), 4) if episode_distances else 0.0,
        "mean_abs_lateral_error_m": (
            round(float(np.mean(ep_mean_lateral_errors)), 4) if ep_mean_lateral_errors else 0.0
        ),
        "mean_abs_heading_error_deg": (
            round(float(np.mean(ep_mean_heading_errors_deg)), 4) if ep_mean_heading_errors_deg else 0.0
        ),
        "mean_forward_velocity_mps": (
            round(float(np.mean(ep_mean_forward_velocities)), 4) if ep_mean_forward_velocities else 0.0
        ),
        "steady_state_velocity_mps": (
            round(float(np.mean(ep_mean_steady_velocities)), 4) if ep_mean_steady_velocities else None
        ),
        "max_base_height_m": round(max_base_height, 4),
        "mean_torque_norm": round(float(np.mean(ep_mean_torque_norms)), 4) if ep_mean_torque_norms else 0.0,
        "final_action_noise_std": round(final_action_noise_std, 4),
    }

    rel_fail_xs = [f["relative_failure_x_m"] for f in failure_episodes if f.get("relative_failure_x_m") is not None]
    failure_summary = {
        "total_failures": len(failure_episodes),
        "physical_fall_count": physical_fall_count,
        "out_of_lane_count": out_of_lane_count,
        "hurdle_fail_count": hurdle_fail_count,
        "invalid_finish_count": invalid_finish_count,
        "stall_count": stall_count,
        "timeout_count": timeout_count,
        "fall_trigger_counts": fall_trigger_counts,
        "mean_failure_x_m": (
            round(float(np.mean([f["termination_x_m"] for f in failure_episodes])), 3) if failure_episodes else None
        ),
        "mean_relative_failure_x_m": (
            round(float(np.mean(rel_fail_xs)), 3) if rel_fail_xs else None
        ),
        "mean_failure_time_sec": (
            round(float(np.mean([f["termination_time_sec"] for f in failure_episodes])), 3)
            if failure_episodes
            else None
        ),
    }

    evaluation_distribution = {
        "hurdle_height_m": float(cfg.get("track", {}).get("hurdle_height_m", 0.0)),
        "hurdle_x_jitter_m": float(cfg.get("env", {}).get("hurdle_x_jitter_m", 0.0)),
        "nominal_position_probability": float(cfg.get("env", {}).get("nominal_position_probability", 0.20)),
        "num_episodes": num_episodes,
    }

    per_hurdle_metrics: List[Dict[str, Any]] = []
    for h_idx in range(num_hurdles):
        rc = per_h_reached[h_idx]
        cc = per_h_clean[h_idx]
        vc = per_h_verified[h_idx]
        per_hurdle_metrics.append(
            {
                "hurdle_index": h_idx + 1,
                "reached_count": rc,
                "clean_count": cc,
                "verified_count": vc,
                "contact_count": per_h_contact[h_idx],
                "bypass_count": per_h_bypass[h_idx],
                "clean_given_reached": round(cc / rc, 4) if rc > 0 else None,
                "verified_given_reached": round(vc / rc, 4) if rc > 0 else None,
                "verified_given_clean": round(vc / cc, 4) if cc > 0 else None,
            }
        )

    summary = {
        "run_id": args.run_id,
        "stage": stage,
        "checkpoint_used": os.path.basename(ckpt_path),
        "parent_checkpoint": parent_checkpoint,
        "total_iterations": total_iterations,
        "eval_episodes": num_episodes,
        "eval_randomized_reset": randomize_reset,
        "evaluation_distribution": evaluation_distribution,
        "reward_weights": cfg.get("reward_weights", {}),
        "metrics": metrics,
        "per_hurdle_metrics": per_hurdle_metrics,
        "verified_pattern_counts": verified_pattern_counts,
        "video_recording": video_meta,
        "failure_summary": failure_summary,
        "failure_episodes": failure_episodes,
    }

    os.makedirs(args.audit_dir, exist_ok=True)
    audit_json_path = os.path.join(args.audit_dir, f"{args.run_id}_summary.json")
    with open(audit_json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)

    drive_json_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    os.makedirs(args.run_dir, exist_ok=True)
    shutil.copy2(audit_json_path, drive_json_path)

    history_path = os.path.join(args.run_dir, "training_history.json")
    audit_png_path = os.path.join(args.audit_dir, f"{args.run_id}_learning_curve.png")
    curve_generated = plot_learning_curve(history_path, audit_png_path, run_id=args.run_id, stage=stage)
    if curve_generated:
        shutil.copy2(audit_png_path, os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png"))
        print(f"[eval] Saved learning curve PNG: {audit_png_path}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(audit_json_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_summary.json"))
        if curve_generated:
            shutil.copy2(audit_png_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_learning_curve.png"))
        if mp4_saved and os.path.exists(mp4_path):
            shutil.copy2(mp4_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_eval.mp4"))
        if keyframes_saved and os.path.exists(keyframes_path):
            shutil.copy2(keyframes_path, os.path.join(args.audit_inbox_dir, f"{args.run_id}_keyframes.png"))
        print(f"[eval] Copied audit artifacts to inbox: {args.audit_inbox_dir}")

    print(f"[eval] Saved audit summary JSON: {audit_json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
