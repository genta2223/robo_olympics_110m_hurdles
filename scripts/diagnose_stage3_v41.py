"""Stage 3A-v4.1 Phase L0 Standalone Posture Response Eval & L1/L2 Limbo Breakthrough Eval/Recorder."""

from __future__ import annotations

import argparse
import copy
import glob
import os
import re
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.diagnose_stage3_v3 import (  # noqa: E402
    CONTACT_BACKEND_META,
    _atomic_write_json,
    _seed_all,
    _sha256_file,
)
from scripts.diagnose_stage3_v4 import (  # noqa: E402
    _record_v4_priority_video,
    evaluate_v4_condition,
    load_v4_policy,
)


V41_L0_TARGETS: List[float] = [0.32, 0.30, 0.28, 0.26, 0.24]
V41_LIMBO_HEIGHTS: List[float] = [0.38, 0.40, 0.42, 0.44, 0.46, 0.48]

V41_HEIGHT_SEED_OFFSETS: Dict[float, int] = {
    0.38: 11,
    0.40: 22,
    0.42: 33,
    0.44: 44,
    0.46: 55,
    0.48: 66,
}


def evaluate_l0_target_z(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    target_z: float,
    num_episodes: int,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Evaluate L0 flat virtual-crouch policy at a fixed target_z over N parallel envs."""
    _seed_all(seed)
    env.fixed_virtual_crouch_target_z = float(target_z)
    obs, _ = env.reset()

    n_envs = int(env.num_envs)
    k = min(int(num_episodes), n_envs)
    vc_cfg = getattr(env, "virtual_crouch_cfg", {}) or {}
    h_start = float(vc_cfg.get("hold_start_x", 2.50))
    h_end = float(vc_cfg.get("hold_end_x", 6.50))

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    fall_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)

    hold_z_sum = torch.zeros(n_envs, device=env.device, dtype=torch.float32)
    hold_vx_sum = torch.zeros(n_envs, device=env.device, dtype=torch.float32)
    hold_mae_sum = torch.zeros(n_envs, device=env.device, dtype=torch.float32)
    hold_cnt = torch.zeros(n_envs, device=env.device, dtype=torch.long)

    traj: Dict[str, List[float]] = {
        "base_x": [],
        "target_base_z": [],
        "actual_base_z": [],
        "head_top_z": [],
        "back_top_z": [],
        "vx": [],
    }

    max_steps = int(env.max_episode_length) + 5
    for _ in range(max_steps):
        if bool(finished[:k].all().item()):
            break
        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, _ = env.step(actions)

        active = ~finished
        x = env.base_pos[:, 0]
        bz = env.base_pos[:, 2]
        vx = env.world_lin_vel[:, 0]
        pcmd = env.compute_posture_command()
        cur_tz = pcmd["current_target_z"]

        in_hold = active & (x >= h_start) & (x <= h_end)
        hold_z_sum += torch.where(in_hold, bz, torch.zeros_like(bz))
        hold_vx_sum += torch.where(in_hold, vx, torch.zeros_like(vx))
        hold_mae_sum += torch.where(in_hold, torch.abs(bz - cur_tz), torch.zeros_like(bz))
        hold_cnt += in_hold.long()

        if not bool(finished[0].item()):
            traj["base_x"].append(round(float(x[0].item()), 4))
            traj["target_base_z"].append(round(float(cur_tz[0].item()), 4))
            traj["actual_base_z"].append(round(float(bz[0].item()), 4))
            traj["head_top_z"].append(round(float(env.head_top_z[0].item()), 4))
            traj["back_top_z"].append(round(float(env.back_top_z[0].item()), 4))
            traj["vx"].append(round(float(vx[0].item()), 4))

        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            goal_flags |= just_done & env.finished_buf
            fall_flags |= just_done & env.physical_fall_buf
            finished |= just_done

    cnt_np = hold_cnt[:k].detach().cpu().numpy()
    valid = cnt_np > 0
    z_means = (hold_z_sum[:k].detach().cpu().numpy()[valid]) / cnt_np[valid]
    vx_means = (hold_vx_sum[:k].detach().cpu().numpy()[valid]) / cnt_np[valid]
    mae_means = (hold_mae_sum[:k].detach().cpu().numpy()[valid]) / cnt_np[valid]

    row = {
        "target_z_m": round(float(target_z), 3),
        "num_episodes": k,
        "finish_rate": round(float(goal_flags[:k].float().mean().item()), 4),
        "fall_rate": round(float(fall_flags[:k].float().mean().item()), 4),
        "hold_valid_episodes": int(np.sum(valid)),
        "hold_base_z_mean": round(float(np.mean(z_means)), 4) if len(z_means) > 0 else None,
        "hold_base_z_median": round(float(np.median(z_means)), 4) if len(z_means) > 0 else None,
        "hold_vx_mean": round(float(np.mean(vx_means)), 4) if len(vx_means) > 0 else None,
        "target_z_mae": round(float(np.mean(mae_means)), 4) if len(mae_means) > 0 else None,
    }
    return row, traj


def plot_posture_tracking_curve(
    trajectories: Dict[float, Dict[str, List[float]]],
    png_path: str,
    run_id: str,
) -> bool:
    """Plot target_base_z / actual_base_z / head_top_z / back_top_z and vx vs base_x."""
    if not trajectories:
        return False
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), dpi=130, sharex=True)
    colors = {0.32: "#4a5568", 0.30: "#3182ce", 0.28: "#38a169", 0.26: "#dd6b20", 0.24: "#e53e3e"}

    for tz, tr in sorted(trajectories.items(), reverse=True):
        if not tr.get("base_x"):
            continue
        c = colors.get(round(tz, 2), "#2b6cb0")
        bx = tr["base_x"]
        axes[0].plot(bx, tr["target_base_z"], linestyle="--", color=c, alpha=0.55, linewidth=1.2)
        axes[0].plot(bx, tr["actual_base_z"], color=c, linewidth=2.0, label=f"base_z (cmd={tz:.2f}m)")
        if abs(tz - 0.26) < 1e-3:
            axes[0].plot(bx, tr["head_top_z"], linestyle=":", color="#9b2c2c", linewidth=1.5, label="head_top_z (0.26m)")
            axes[0].plot(bx, tr["back_top_z"], linestyle="-.", color="#744210", linewidth=1.3, label="back_top_z (0.26m)")
        axes[1].plot(bx, tr["vx"], color=c, linewidth=1.8, label=f"vx (cmd={tz:.2f}m)")

    axes[0].set_ylabel("Height Z (m)")
    axes[0].set_title(f"Stage 3A-v4.1 L0 Posture Command Tracking | {run_id}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8, ncol=2)

    axes[1].set_xlabel("Track Position base_x (m)")
    axes[1].set_ylabel("Forward Velocity vx (m/s)")
    axes[1].axhline(1.60, linestyle="--", color="#718096", alpha=0.6, linewidth=1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8, ncol=3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    fig.savefig(png_path)
    plt.close(fig)
    return os.path.exists(png_path) and os.path.getsize(png_path) > 0


def _find_ckpts(run_dir: str) -> List[str]:
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    numeric: List[Tuple[int, str]] = []
    for p in ckpts:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        if m:
            numeric.append((int(m.group(1)), p))
    numeric.sort(key=lambda x: x[0])
    out = [p for _, p in numeric]
    best_p = os.path.join(run_dir, "model_best.pt")
    if os.path.exists(best_p):
        out.append(best_p)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v4.1 L0 Posture & L1/L2 Limbo Eval/Recorder.")
    parser.add_argument("--mode", choices=["l0_eval", "limbo_eval"], required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for l0_eval.")
    parser.add_argument("--l1-run-dir", type=str, default=None, help="Optional V4.1-L1 run dir for limbo_eval.")
    parser.add_argument("--run-dir", type=str, default=None, help="V4.1-L2 run dir for limbo_eval.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--curve-png", type=str, default=None, help="Output path for posture_tracking_curve.png.")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=35200)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["env"]["num_envs"] = int(args.num_episodes)
    eval_env = HurdleEnv(
        cfg=eval_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )

    if args.mode == "l0_eval":
        if not args.checkpoint or not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(f"l0_eval requires valid --checkpoint, got: {args.checkpoint}")
        pol_fn, pol_mode = load_v4_policy(args.checkpoint, cfg, eval_env.num_obs, eval_env.num_actions, device)
        rows: List[Dict[str, Any]] = []
        trajs: Dict[float, Dict[str, List[float]]] = {}
        for idx_t, tz in enumerate(V41_L0_TARGETS):
            row, tr = evaluate_l0_target_z(eval_env, pol_fn, tz, args.num_episodes, seed=int(args.seed) + idx_t * 17)
            rows.append(row)
            trajs[tz] = tr
            print(
                f"[V4.1-L0] cmd={tz:.2f}m | fin={row['finish_rate']:.2f} fall={row['fall_rate']:.2f} "
                f"hold_z={row['hold_base_z_mean']} (med={row['hold_base_z_median']}) "
                f"mae={row['target_z_mae']} vx={row['hold_vx_mean']}"
            )

        rmap = {r["target_z_m"]: r for r in rows}
        med_032 = rmap[0.32]["hold_base_z_median"]
        mean_032 = rmap[0.32]["hold_base_z_mean"]
        mean_026 = rmap[0.26]["hold_base_z_mean"]
        for r in rows:
            if med_032 is not None and r["hold_base_z_median"] is not None:
                r["actual_drop_from_032_median"] = round(float(med_032 - r["hold_base_z_median"]), 4)
            else:
                r["actual_drop_from_032_median"] = None

        crr = (
            round(float((mean_032 - mean_026) / 0.06), 4)
            if (mean_032 is not None and mean_026 is not None)
            else None
        )
        curve_path = args.curve_png or os.path.join(os.path.dirname(args.checkpoint), "posture_tracking_curve.png")
        ok_curve = plot_posture_tracking_curve(trajs, curve_path, args.run_id)
        if not ok_curve:
            raise RuntimeError(f"Failed to generate posture_tracking_curve.png at {curve_path}")

        l0_report = {
            "mode": "v41_l0_eval",
            "run_id": args.run_id,
            "checkpoint": os.path.basename(args.checkpoint),
            "checkpoint_sha256": _sha256_file(args.checkpoint),
            "policy_mode": pol_mode,
            "seed": int(args.seed),
            "num_episodes": int(args.num_episodes),
            "command_response_ratio": crr,
            "targets": rows,
            "posture_tracking_curve_path": curve_path,
        }
        _atomic_write_json(args.output_json, l0_report)
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
            shutil.copy2(curve_path, os.path.join(args.audit_inbox_dir, "posture_tracking_curve.png"))
        print(f"[V4.1-L0] Completed. command_response_ratio={crr}, curve={curve_path}")
        return

    # Mode limbo_eval: evaluate L1 final + L2 checkpoints on seed=36100 + record priority MP4
    if not args.run_dir:
        raise ValueError("--run-dir is required for --mode limbo_eval")
    eval_queue: List[Tuple[str, str]] = []
    if args.l1_run_dir and os.path.isdir(args.l1_run_dir):
        l1_ckpts = _find_ckpts(args.l1_run_dir)
        l1_num = [p for p in l1_ckpts if not p.endswith("model_best.pt")]
        if l1_num:
            eval_queue.append((f"L1_{os.path.basename(l1_num[-1])}", l1_num[-1]))
    l2_ckpts = _find_ckpts(args.run_dir)
    if not l2_ckpts:
        raise FileNotFoundError(f"No L2 checkpoints found in {args.run_dir}")
    for p in l2_ckpts:
        eval_queue.append((f"L2_{os.path.basename(p)}", p))

    limbo_report: Dict[str, Any] = {
        "mode": "v41_limbo_eval",
        "run_id": args.run_id,
        "seed": int(args.seed),
        "num_episodes": int(args.num_episodes),
        **CONTACT_BACKEND_META,
        "checkpoints": {},
        "selected_checkpoint": None,
        "recording_status": "pending",
        "video_metadata": None,
    }

    best_key: Tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0, -1.0)
    best_ckpt_path = l2_ckpts[-1]
    best_ckpt_name = f"L2_{os.path.basename(best_ckpt_path)}"

    for cname, ckpt_path in eval_queue:
        pol_fn, pol_mode = load_v4_policy(ckpt_path, cfg, eval_env.num_obs, eval_env.num_actions, device)
        rows = []
        for h_m in V41_LIMBO_HEIGHTS:
            h_seed = int(args.seed) + V41_HEIGHT_SEED_OFFSETS[round(h_m, 2)]
            r = evaluate_v4_condition(eval_env, pol_fn, [h_m], args.num_episodes, seed=h_seed)
            rows.append(r)
            print(
                f"[V4.1:{cname}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} u_v4={r['under_v4_local_rate']:.2f} "
                f"bar_c={r['physical_bar_contact_rate']:.2f} cvx={r['mean_successful_under_cross_vx']} "
                f"ret={r['median_successful_under_speed_retention']}"
            )
        rmap = {round(r["heights_m"][0], 2): r for r in rows}
        u42 = float(rmap[0.42]["under_v4_local_rate"])
        u44 = float(rmap[0.44]["under_v4_local_rate"])
        u46 = float(rmap[0.46]["under_v4_local_rate"])
        rets = [
            float(rmap[h]["median_successful_under_speed_retention"])
            for h in (0.42, 0.44, 0.46)
            if rmap[h]["median_successful_under_speed_retention"] is not None
        ]
        mean_ret = float(np.mean(rets)) if rets else 0.0
        max_fall = max(float(r["exclusive_terminal_rates"].get("physical_fall", 0.0)) for r in rows)
        rank_key = (u42, u44, u46, mean_ret, -max_fall)
        if rank_key > best_key:
            best_key = rank_key
            best_ckpt_path = ckpt_path
            best_ckpt_name = cname

        limbo_report["checkpoints"][cname] = {
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "policy_mode": pol_mode,
            "single_hurdle_sweep": rows,
            "rank_metrics": {
                "u42": u42,
                "u44": u44,
                "u46": u46,
                "mean_retention": round(mean_ret, 4),
                "max_fall": max_fall,
            },
        }

    limbo_report["selected_checkpoint"] = best_ckpt_name
    _atomic_write_json(args.output_json, limbo_report)

    summary_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v41_l2_limbo_042")),
        "checkpoint_used": best_ckpt_name,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "selected_results": limbo_report["checkpoints"][best_ckpt_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        shutil.copy2(summary_path, os.path.join(args.audit_inbox_dir, os.path.basename(summary_path)))

    hist_path = os.path.join(args.run_dir, "training_history.json")
    lc_path = os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"Expected training_history.json not found: {hist_path}")
    from scripts.eval_and_record import plot_learning_curve

    ok_lc = plot_learning_curve(hist_path, lc_path, args.run_id, str(cfg["stage"]))
    if not ok_lc or not os.path.exists(lc_path) or os.path.getsize(lc_path) == 0:
        raise RuntimeError(f"Failed to generate learning curve PNG: {lc_path}")
    if args.audit_inbox_dir:
        shutil.copy2(lc_path, os.path.join(args.audit_inbox_dir, os.path.basename(lc_path)))

    best_pol, _ = load_v4_policy(best_ckpt_path, cfg, eval_env.num_obs, eval_env.num_actions, device)
    del eval_env
    video_meta = _record_v4_priority_video(cfg, best_pol, args.run_dir, args.run_id, device)

    limbo_report["recording_status"] = "complete"
    limbo_report["video_metadata"] = video_meta
    _atomic_write_json(args.output_json, limbo_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_metadata"] = video_meta
    _atomic_write_json(summary_path, summary_payload)

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        for src in [
            args.output_json,
            summary_path,
            video_meta.get("video_path"),
            video_meta.get("keyframes_path"),
        ]:
            if src and os.path.exists(src):
                shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))
    print(f"[V4.1-L2] Completed. Selected={best_ckpt_name}, video={video_meta}")


if __name__ == "__main__":
    main()
