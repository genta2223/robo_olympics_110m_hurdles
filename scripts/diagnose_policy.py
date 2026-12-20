"""Phase 0 zero-shot policy diagnostic suite (E01, E02, E04, E07) in 100-env parallel batches."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from scripts.train import build_rsl_rl_cfg  # noqa: E402


E01_POSITIONS = [4.70, 4.75, 4.80, 4.85, 4.90, 4.95, 5.00, 5.05, 5.10, 5.15, 5.20, 5.25, 5.30]
E01_LEGACY_9_POSITIONS = [4.70, 4.85, 4.90, 4.95, 5.00, 5.05, 5.10, 5.15, 5.30]
E02_PAIRS = [
    ("LL", 4.90, 4.90),
    ("LR", 4.90, 5.10),
    ("RL", 5.10, 4.90),
    ("RR", 5.10, 5.10),
]


def _run_parallel_condition(
    env: HurdleEnv,
    policy: Any,
    max_steps: int,
    nominal_x: float,
    jitter_m: float,
    nominal_prob: float,
    presented_x: Optional[float] = None,
    seed: int = 100,
) -> Dict[str, Any]:
    """Run one 100-env parallel zero-shot evaluation condition on an existing HurdleEnv."""
    torch.manual_seed(seed)
    dev = env.device
    B = env.num_envs

    # Configure nominal hurdle X, jitter, and optional observation-only override
    hx_nom = float(nominal_x)
    _, hy, hz = env.track.hurdle_init_positions[0]
    env.track.hurdle_init_positions[0] = (hx_nom, hy, hz)
    env.hurdle_x_tensor[0] = hx_nom
    env.set_hurdle_x_jitter(jitter_m)
    env.nominal_position_probability = float(nominal_prob)
    env.diagnostic_presented_x = (
        torch.full((B,), float(presented_x), device=dev, dtype=torch.float32) if presented_x is not None else None
    )

    obs, _ = env.reset()
    active_mask = torch.ones(B, device=dev, dtype=torch.bool)
    pre_recorded = torch.zeros(B, device=dev, dtype=torch.bool)
    y_pre = torch.zeros(B, device=dev, dtype=torch.float32)

    snap_finished = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_phys_fall = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_ool = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_clean = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_jump = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_phys_jump = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_verified = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_contact = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_knock = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_bypass = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_rel_x = torch.zeros(B, device=dev, dtype=torch.float32)

    with torch.no_grad():
        for step_idx in range(max_steps):
            if not bool(active_mask.any().item()):
                break
            actions = policy(obs)
            obs, _rew, dones, _extras = env.step(actions)

            # Record signed lateral offset y_pre at 0.50m before hurdle
            crossed_pre = active_mask & (~pre_recorded) & (env.base_pos[:, 0] >= (env.hurdle_initial_x[:, 0] - 0.50))
            if bool(crossed_pre.any().item()):
                y_pre = torch.where(crossed_pre, env.base_pos[:, 1], y_pre)
                pre_recorded |= crossed_pre

            just_done = active_mask & (dones | (step_idx == max_steps - 1))
            if bool(just_done.any().item()):
                snap_finished = torch.where(just_done, env.finished_buf, snap_finished)
                snap_phys_fall = torch.where(just_done, env.physical_fall_buf, snap_phys_fall)
                snap_ool = torch.where(just_done, env.out_of_lane_buf, snap_ool)
                snap_clean = torch.where(just_done, env.hurdle_cleared[:, 0], snap_clean)
                snap_jump = torch.where(just_done, env.hurdle_jump_cleared[:, 0], snap_jump)
                snap_phys_jump = torch.where(just_done, env.hurdle_physical_jump_landed[:, 0], snap_phys_jump)
                snap_verified = torch.where(just_done, env.hurdle_verified_rewarded[:, 0], snap_verified)
                snap_contact = torch.where(just_done, env.hurdle_contacted[:, 0], snap_contact)
                snap_knock = torch.where(just_done, env.hurdle_knocked[:, 0], snap_knock)
                snap_bypass = torch.where(just_done, env.hurdle_bypassed[:, 0], snap_bypass)
                snap_rel_x = torch.where(just_done, env.base_pos[:, 0] - env.hurdle_initial_x[:, 0], snap_rel_x)
                active_mask = active_mask & (~just_done)

    # Clear override after run
    env.diagnostic_presented_x = None

    failed_mask = ~snap_finished
    mean_rel_fail_x = (
        round(float(snap_rel_x[failed_mask].mean().item()), 4) if bool(failed_mask.any().item()) else None
    )
    y_pre_count = int(pre_recorded.sum().item())
    neg_y_pre_rate = (
        round(float((y_pre[pre_recorded] < 0.0).float().mean().item()), 4) if y_pre_count > 0 else None
    )
    mean_y_pre_m = round(float(y_pre[pre_recorded].mean().item()), 4) if y_pre_count > 0 else None

    clean_count = int(snap_clean.sum().item())
    verified_given_clean = (
        round(float((snap_clean & snap_verified).sum().item()) / clean_count, 4) if clean_count > 0 else None
    )
    jump_rate = round(float(snap_jump.float().mean().item()), 4)

    return {
        "num_trials": B,
        "physical_x_m": hx_nom,
        "presented_x_m": presented_x if presented_x is not None else hx_nom,
        "hurdle_height_m": float(env.track.hurdle_height_m),
        "jitter_m": float(jitter_m),
        "goal_success_rate": round(float(snap_finished.float().mean().item()), 4),
        "clean_clear_rate": round(float(snap_clean.float().mean().item()), 4),
        "jump_clear_rate": jump_rate,
        "legacy_jump_clear_rate": jump_rate,
        "physical_jump_landed_rate": round(float(snap_phys_jump.float().mean().item()), 4),
        "verified_airborne_clear_rate": round(float(snap_verified.float().mean().item()), 4),
        "verified_given_clean": verified_given_clean,
        "clean_without_verified_rate": round(float((snap_clean & (~snap_verified)).float().mean().item()), 4),
        "legacy_without_verified_rate": round(float((snap_jump & (~snap_verified)).float().mean().item()), 4),
        "verified_without_legacy_rate": round(float((snap_verified & (~snap_jump)).float().mean().item()), 4),
        "hurdle_contact_rate": round(float(snap_contact.float().mean().item()), 4),
        "hurdle_knockdown_rate": round(float(snap_knock.float().mean().item()), 4),
        "hurdle_bypass_rate": round(float(snap_bypass.float().mean().item()), 4),
        "physical_fall_rate": round(float(snap_phys_fall.float().mean().item()), 4),
        "out_of_lane_rate": round(float(snap_ool.float().mean().item()), 4),
        "y_pre_count": y_pre_count,
        "neg_y_pre_rate": neg_y_pre_rate,
        "mean_y_pre_m": mean_y_pre_m,
        "mean_relative_failure_x_m": mean_rel_fail_x,
    }


def _print_markdown_summary(report: Dict[str, Any]) -> None:
    dh = float(report.get("diagnostic_height_m", 0.08))
    print(f"\n### E01: {dh*100:.1f}cm Position Sweep (jitter=0.0, paired seed=8100, N={report['num_trials_per_condition']} each)")
    print("| x_m | clean_clear | jump_clear | verified | contact | knockdown | y_pre_n | neg_y_pre_rate | mean_y_pre_m | rel_fail_x |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["E01_position_sweep"]:
        print(
            f"| {row['physical_x_m']:.2f} | {row['clean_clear_rate']:.2f} | {row['jump_clear_rate']:.2f} | "
            f"{row['verified_airborne_clear_rate']:.2f} | "
            f"{row['hurdle_contact_rate']:.2f} | {row['hurdle_knockdown_rate']:.2f} | "
            f"{row['y_pre_count']} | {row['neg_y_pre_rate']} | {row['mean_y_pre_m']} | {row['mean_relative_failure_x_m']} |"
        )
    s1 = report["E01_summary"]
    print(
        f"\n**E01_summary (13-pt)**: equal_pos_mean_13={s1['equal_position_mean_13']:.4f}, "
        f"bottom3_mean_13={s1['bottom3_mean_13']:.4f}, std_13={s1['position_std_13']:.4f}, "
        f"min_13={s1['min_clean_rate_13']:.4f}, max_13={s1['max_clean_rate_13']:.4f}, "
        f"gap_13={s1['position_gap_13']:.4f}"
    )
    print(
        f"**E01_summary (bands)**: left_outer={s1['left_outer_mean']:.4f}, "
        f"center_seven={s1['center_seven_mean']:.4f}, right_outer={s1['right_outer_mean']:.4f}, "
        f"outer_six={s1['outer_six_mean']:.4f}, center_outer_gap={s1['center_outer_gap']:.4f}"
    )
    print(
        f"**E01_summary (legacy 9-pt)**: equal_pos_mean={s1['equal_position_mean']:.4f}, "
        f"bottom3_mean={s1['bottom3_mean']:.4f}, std={s1['position_std']:.4f}, "
        f"min={s1['min_clean_rate']:.4f}, max={s1['max_clean_rate']:.4f}, "
        f"gap={s1['position_gap']:.4f}, weak_two_mean={s1['weak_two_mean']:.4f}, "
        f"strong_four_mean={s1['strong_four_mean']:.4f}"
    )

    e02 = report["E02_alignment_2x2"]
    print(f"\n### E02: {dh*100:.1f}cm Physical x Presented 2x2 Alignment (D_alignment = {e02['D_alignment']:.4f})")
    print("| cell | phys_x | obs_x | clean_clear | jump_clear | verified | contact |")
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for cell_name in ("LL", "LR", "RL", "RR"):
        r = e02["cells"][cell_name]
        print(
            f"| {cell_name} | {r['physical_x_m']:.2f} | {r['presented_x_m']:.2f} | "
            f"{r['clean_clear_rate']:.2f} | {r['jump_clear_rate']:.2f} | "
            f"{r['verified_airborne_clear_rate']:.2f} | {r['hurdle_contact_rate']:.2f} |"
        )

    print("\n### E04 (10cm Narrow), E07 (8cm Wide), & E10 (10cm Wide)")
    print("| test | height_m | jitter_m | clean_clear | jump_clear | verified | contact | knockdown | phys_fall | rel_fail_x |")
    print("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, r in [
        ("E04_10cm_zeroshot", report["E04_10cm_zeroshot"]),
        ("E07_8cm_jitter_030", report["E07_8cm_jitter_030"]),
        ("E10_10cm_jitter_030", report["E10_10cm_jitter_030"]),
    ]:
        print(
            f"| {label} | {r['hurdle_height_m']:.3f} | {r['jitter_m']:.2f} | {r['clean_clear_rate']:.2f} | "
            f"{r['jump_clear_rate']:.2f} | {r['verified_airborne_clear_rate']:.2f} | "
            f"{r['hurdle_contact_rate']:.2f} | {r['hurdle_knockdown_rate']:.2f} | "
            f"{r['physical_fall_rate']:.2f} | {r['mean_relative_failure_x_m']} |"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 0 zero-shot policy diagnostics (E01, E02, E04, E07).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2ab_v4b_hurdle_0080.yaml",
        help="Base YAML config matching the checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2ab_v4b_hurdle_0080_20261219_140829/model_2892.pt",
        help="Path to checkpoint .pt file to diagnose.",
    )
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per diagnostic condition.")
    parser.add_argument("--max-steps", type=int, default=600, help="Max simulation steps per trial.")
    parser.add_argument(
        "--diagnostic-height",
        type=float,
        default=0.08,
        help="Hurdle height in meters for E01 (9-point sweep) and E02 (2x2 alignment).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_model_2892_summary.json",
        help="Output summary JSON path.",
    )
    parser.add_argument(
        "--audit-inbox-dir",
        type=str,
        default=None,
        help="Optional Drive audit_inbox directory to copy the diagnostic JSON into.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda:0 if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    diag_height = float(args.diagnostic_height)
    paired_seed = 8100
    train_cfg = build_rsl_rl_cfg(base_cfg, run_id="diagnose")

    def _make_env_and_policy(height_m: float):
        cfg_h = copy.deepcopy(base_cfg)
        cfg_h["track"]["hurdle_height_m"] = float(height_m)
        cfg_h["track"]["hurdle_positions"] = [5.0]
        env_h = HurdleEnv(
            cfg=cfg_h,
            num_envs=args.num_envs,
            device=device,
            show_viewer=False,
            add_camera=False,
            auto_reset=False,
            randomize_reset=True,
        )
        runner_h = OnPolicyRunner(env_h, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner_h.load(args.checkpoint)
        policy_h = runner_h.get_inference_policy(device=device)
        return env_h, runner_h, policy_h

    def _run_e01_e02(env_h: HurdleEnv, policy_h: Any):
        print(f"[diagnose] Running E01 ({diag_height*100:.1f}cm position sweep, paired seed={paired_seed})...")
        e01_res: List[Dict[str, Any]] = []
        for x_pos in E01_POSITIONS:
            e01_res.append(
                _run_parallel_condition(
                    env=env_h,
                    policy=policy_h,
                    max_steps=args.max_steps,
                    nominal_x=x_pos,
                    jitter_m=0.0,
                    nominal_prob=1.0,
                    presented_x=None,
                    seed=paired_seed,
                )
            )
        e01_by_x = {round(r["physical_x_m"], 2): r["clean_clear_rate"] for r in e01_res}

        # 13-point stats
        rates_13 = [r["clean_clear_rate"] for r in e01_res]
        sorted_13 = sorted(rates_13)
        mean_13 = sum(rates_13) / len(rates_13)
        std_13 = math.sqrt(sum((r - mean_13) ** 2 for r in rates_13) / len(rates_13))

        # Legacy 9-point stats (for direct comparison with earlier audit logs)
        rates_9 = [e01_by_x[round(x, 2)] for x in E01_LEGACY_9_POSITIONS]
        sorted_9 = sorted(rates_9)
        mean_9 = sum(rates_9) / len(rates_9)
        std_9 = math.sqrt(sum((r - mean_9) ** 2 for r in rates_9) / len(rates_9))

        # Position band stats (left outer / center 7 / right outer)
        left_outer_mean = sum(e01_by_x[x] for x in (4.70, 4.75, 4.80)) / 3.0
        center_seven_mean = sum(e01_by_x[x] for x in (4.85, 4.90, 4.95, 5.00, 5.05, 5.10, 5.15)) / 7.0
        right_outer_mean = sum(e01_by_x[x] for x in (5.20, 5.25, 5.30)) / 3.0
        outer_six_mean = (left_outer_mean + right_outer_mean) / 2.0
        center_outer_gap = center_seven_mean - outer_six_mean

        e01_sum = {
            "paired_seed": paired_seed,
            "diagnostic_height_m": diag_height,
            "equal_position_mean_13": round(mean_13, 4),
            "bottom3_mean_13": round(sum(sorted_13[:3]) / 3.0, 4),
            "position_std_13": round(std_13, 4),
            "min_clean_rate_13": round(sorted_13[0], 4),
            "max_clean_rate_13": round(sorted_13[-1], 4),
            "position_gap_13": round(sorted_13[-1] - sorted_13[0], 4),
            "left_outer_mean": round(left_outer_mean, 4),
            "center_seven_mean": round(center_seven_mean, 4),
            "right_outer_mean": round(right_outer_mean, 4),
            "outer_six_mean": round(outer_six_mean, 4),
            "center_outer_gap": round(center_outer_gap, 4),
            "equal_position_mean": round(mean_9, 4),
            "bottom3_mean": round(sum(sorted_9[:3]) / 3.0, 4),
            "position_std": round(std_9, 4),
            "min_clean_rate": round(sorted_9[0], 4),
            "max_clean_rate": round(sorted_9[-1], 4),
            "position_gap": round(sorted_9[-1] - sorted_9[0], 4),
            "weak_two_mean": round((e01_by_x[4.85] + e01_by_x[5.30]) / 2.0, 4),
            "strong_four_mean": round(
                (e01_by_x[5.00] + e01_by_x[5.05] + e01_by_x[5.10] + e01_by_x[5.15]) / 4.0, 4
            ),
        }

        print(f"[diagnose] Running E02 ({diag_height*100:.1f}cm 2x2 alignment, paired seed={paired_seed})...")
        e02_c: Dict[str, Dict[str, Any]] = {}
        for cell_name, phys_x, obs_x in E02_PAIRS:
            e02_c[cell_name] = _run_parallel_condition(
                env=env_h,
                policy=policy_h,
                max_steps=args.max_steps,
                nominal_x=phys_x,
                jitter_m=0.0,
                nominal_prob=1.0,
                presented_x=obs_x,
                seed=paired_seed,
            )
        d_align = round(
            (
                e02_c["LL"]["clean_clear_rate"]
                + e02_c["RR"]["clean_clear_rate"]
                - e02_c["LR"]["clean_clear_rate"]
                - e02_c["RL"]["clean_clear_rate"]
            )
            / 2.0,
            4,
        )
        return e01_res, e01_sum, e02_c, d_align

    e01_results: List[Dict[str, Any]] = []
    e01_summary: Dict[str, Any] = {}
    e02_cells: Dict[str, Dict[str, Any]] = {}
    d_alignment = 0.0

    # --- Scene 1: 8cm hurdle (E07, plus E01/E02 when diagnostic_height == 0.08) ---
    env_008, runner_008, policy_008 = _make_env_and_policy(0.08)
    if abs(diag_height - 0.08) < 1e-6:
        e01_results, e01_summary, e02_cells, d_alignment = _run_e01_e02(env_008, policy_008)

    print("[diagnose] Running E07 (8cm wide jitter 0.30m)...")
    e07_result = _run_parallel_condition(
        env=env_008,
        policy=policy_008,
        max_steps=args.max_steps,
        nominal_x=5.0,
        jitter_m=0.30,
        nominal_prob=0.20,
        presented_x=None,
        seed=7000,
    )
    del runner_008, env_008
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Scene 2: 10cm hurdle (E04 narrow, E10 wide, plus E01/E02 when diagnostic_height == 0.10) ---
    env_010, runner_010, policy_010 = _make_env_and_policy(0.10)
    if abs(diag_height - 0.10) < 1e-6:
        e01_results, e01_summary, e02_cells, d_alignment = _run_e01_e02(env_010, policy_010)

    print("[diagnose] Running E04 (10cm narrow jitter 0.15m)...")
    e04_result = _run_parallel_condition(
        env=env_010,
        policy=policy_010,
        max_steps=args.max_steps,
        nominal_x=5.0,
        jitter_m=0.15,
        nominal_prob=0.20,
        presented_x=None,
        seed=4000,
    )

    print("[diagnose] Running E10 (10cm wide jitter 0.30m)...")
    e10_result = _run_parallel_condition(
        env=env_010,
        policy=policy_010,
        max_steps=args.max_steps,
        nominal_x=5.0,
        jitter_m=0.30,
        nominal_prob=0.20,
        presented_x=None,
        seed=10000,
    )
    del runner_010, env_010
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Optional Scene 3 if diagnostic_height is neither 0.08 nor 0.10 ---
    if abs(diag_height - 0.08) >= 1e-6 and abs(diag_height - 0.10) >= 1e-6:
        env_custom, runner_custom, policy_custom = _make_env_and_policy(diag_height)
        e01_results, e01_summary, e02_cells, d_alignment = _run_e01_e02(env_custom, policy_custom)
        del runner_custom, env_custom
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "checkpoint": os.path.basename(args.checkpoint),
        "checkpoint_path": args.checkpoint,
        "config": args.config,
        "diagnostic_height_m": diag_height,
        "num_trials_per_condition": args.num_envs,
        "E01_position_sweep": e01_results,
        "E01_summary": e01_summary,
        "E02_alignment_2x2": {
            "D_alignment": d_alignment,
            "cells": e02_cells,
        },
        "E04_10cm_zeroshot": e04_result,
        "E07_8cm_jitter_030": e07_result,
        "E10_10cm_jitter_030": e10_result,
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[diagnose] Saved diagnostic summary JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[diagnose] Copied diagnostic summary JSON to inbox: {inbox_dest}")

    _print_markdown_summary(report)
    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
