"""M0-R paired-seed direct comparison diagnostic between v6-B2 (parent) and M1 on 3-hurdle layouts."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Tuple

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


M0R_CONDITIONS: List[Tuple[str, str, List[float]]] = [
    ("R01", "nominal [5.0, 8.5, 12.0]", [5.0, 8.5, 12.0]),
    ("R02", "H3 -10cm [5.0, 8.5, 11.90]", [5.0, 8.5, 11.90]),
    ("R03", "H3 -5cm [5.0, 8.5, 11.95]", [5.0, 8.5, 11.95]),
    ("R04", "H3 +5cm [5.0, 8.5, 12.05]", [5.0, 8.5, 12.05]),
    ("R05", "H3 +10cm [5.0, 8.5, 12.10]", [5.0, 8.5, 12.10]),
    ("R06", "H2 -10cm [5.0, 8.4, 12.0]", [5.0, 8.4, 12.0]),
    ("R07", "H2 +10cm [5.0, 8.6, 12.0]", [5.0, 8.6, 12.0]),
]


def _run_multi3_condition(
    env: HurdleEnv,
    policy: Any,
    positions: List[float],
    max_steps: int,
    seed: int = 17100,
) -> Dict[str, Any]:
    """Run one 100-env paired-seed 3-hurdle condition with deterministic policy."""
    torch.manual_seed(seed)
    dev = env.device
    B = env.num_envs
    H = env.num_hurdles
    assert len(positions) == H, f"Expected {H} hurdle positions, got {len(positions)}"

    for h_idx, hx_nom in enumerate(positions):
        _, hy, hz = env.track.hurdle_init_positions[h_idx]
        env.track.hurdle_init_positions[h_idx] = (float(hx_nom), hy, hz)
        env.hurdle_x_tensor[h_idx] = float(hx_nom)
    env.set_hurdle_x_jitter(0.0)
    env.nominal_position_probability = 0.0
    env.diagnostic_presented_x = None

    obs, _ = env.reset()
    active_mask = torch.ones(B, device=dev, dtype=torch.bool)
    ep_h_reached = torch.zeros((B, H), device=dev, dtype=torch.bool)

    snap_finished = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_phys_fall = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_ool = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_hurdle_fail = torch.zeros(B, device=dev, dtype=torch.bool)
    snap_h_reached = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_clean = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_legacy = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_phys = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_verified = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_cross_rec = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_cross_sup = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_contact = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_knock = torch.zeros((B, H), device=dev, dtype=torch.bool)
    snap_h_bypass = torch.zeros((B, H), device=dev, dtype=torch.bool)

    with torch.no_grad():
        for step_idx in range(max_steps):
            if not bool(active_mask.any().item()):
                break
            actions = policy(obs)
            obs, _rew, dones, _extras = env.step(actions)

            dx_all = env.hurdle_initial_x - env.base_pos[:, 0:1]
            ep_h_reached |= active_mask.unsqueeze(1) & (dx_all <= 0.80)

            just_done = active_mask & (dones | (step_idx == max_steps - 1))
            if bool(just_done.any().item()):
                jd2 = just_done.unsqueeze(1)
                snap_finished = torch.where(just_done, env.finished_buf, snap_finished)
                snap_phys_fall = torch.where(just_done, env.physical_fall_buf, snap_phys_fall)
                snap_ool = torch.where(just_done, env.out_of_lane_buf, snap_ool)
                snap_hurdle_fail = torch.where(just_done, env.hurdle_fail_term_buf, snap_hurdle_fail)
                snap_h_reached = torch.where(jd2, ep_h_reached, snap_h_reached)
                snap_h_clean = torch.where(jd2, env.hurdle_cleared, snap_h_clean)
                snap_h_legacy = torch.where(jd2, env.hurdle_jump_cleared, snap_h_legacy)
                snap_h_phys = torch.where(jd2, env.hurdle_physical_jump_landed, snap_h_phys)
                snap_h_verified = torch.where(jd2, env.hurdle_verified_rewarded, snap_h_verified)
                snap_h_cross_rec = torch.where(jd2, env.hurdle_cross_recorded, snap_h_cross_rec)
                snap_h_cross_sup = torch.where(jd2, env.hurdle_cross_support, snap_h_cross_sup)
                snap_h_contact = torch.where(jd2, env.hurdle_contacted, snap_h_contact)
                snap_h_knock = torch.where(jd2, env.hurdle_knocked, snap_h_knock)
                snap_h_bypass = torch.where(jd2, env.hurdle_bypassed, snap_h_bypass)
                active_mask = active_mask & (~just_done)

    total_h = B * H
    total_clean = int(snap_h_clean.sum().item())
    total_ver = int(snap_h_verified.sum().item())
    total_clean_and_ver = int((snap_h_clean & snap_h_verified).sum().item())
    legacy_only_mask = snap_h_legacy & (~snap_h_verified)
    legacy_only_count = int(legacy_only_mask.sum().item())
    legacy_only_cross_rec_count = int((legacy_only_mask & snap_h_cross_rec).sum().item())
    legacy_only_sup_count = int((legacy_only_mask & snap_h_cross_rec & snap_h_cross_sup).sum().item())
    goal_count = int(snap_finished.sum().item())
    all_ver_count = int((snap_finished & snap_h_verified.all(dim=1)).sum().item())

    per_hurdle_metrics: List[Dict[str, Any]] = []
    for h_idx in range(H):
        rc = int(snap_h_reached[:, h_idx].sum().item())
        cc = int(snap_h_clean[:, h_idx].sum().item())
        vc = int(snap_h_verified[:, h_idx].sum().item())
        per_hurdle_metrics.append(
            {
                "hurdle_index": h_idx + 1,
                "position_x_m": float(positions[h_idx]),
                "reached_count": rc,
                "clean_count": cc,
                "verified_count": vc,
                "contact_count": int(snap_h_contact[:, h_idx].sum().item()),
                "bypass_count": int(snap_h_bypass[:, h_idx].sum().item()),
                "clean_given_reached": round(cc / rc, 4) if rc > 0 else None,
                "verified_given_reached": round(vc / rc, 4) if rc > 0 else None,
                "verified_given_clean": round(vc / cc, 4) if cc > 0 else None,
            }
        )

    verified_pattern_counts: Dict[str, int] = {f"{k:03b}": 0 for k in range(8)}
    if H == 3:
        for i in range(B):
            pat = "".join("1" if bool(snap_h_verified[i, h_idx].item()) else "0" for h_idx in range(3))
            verified_pattern_counts[pat] = verified_pattern_counts.get(pat, 0) + 1

    return {
        "num_trials": B,
        "hurdle_positions": [float(x) for x in positions],
        "goal_success_rate": round(float(snap_finished.float().mean().item()), 4),
        "all_clean_finish_rate": round(float((snap_finished & snap_h_clean.all(dim=1)).float().mean().item()), 4),
        "all_verified_finish_rate": round(all_ver_count / B, 4),
        "verified_given_goal": round(all_ver_count / goal_count, 4) if goal_count > 0 else None,
        "any_bypass_episode_rate": round(float(snap_h_bypass.any(dim=1).float().mean().item()), 4),
        "physical_fall_rate": round(float(snap_phys_fall.float().mean().item()), 4),
        "out_of_lane_rate": round(float(snap_ool.float().mean().item()), 4),
        "hurdle_fail_rate": round(float(snap_hurdle_fail.float().mean().item()), 4),
        "clean_clear_rate": round(total_clean / total_h, 4),
        "legacy_jump_clear_rate": round(float(snap_h_legacy.sum().item()) / total_h, 4),
        "physical_jump_landed_rate": round(float(snap_h_phys.sum().item()) / total_h, 4),
        "verified_airborne_clear_rate": round(total_ver / total_h, 4),
        "verified_given_clean": round(total_clean_and_ver / total_clean, 4) if total_clean > 0 else None,
        "legacy_only_count": legacy_only_count,
        "legacy_only_cross_recorded_count": legacy_only_cross_rec_count,
        "legacy_only_support_at_cross_rate": (
            round(legacy_only_sup_count / legacy_only_cross_rec_count, 4) if legacy_only_cross_rec_count > 0 else None
        ),
        "hurdle_contact_rate": round(float(snap_h_contact.sum().item()) / total_h, 4),
        "hurdle_knockdown_rate": round(float(snap_h_knock.sum().item()) / total_h, 4),
        "hurdle_bypass_rate": round(float(snap_h_bypass.sum().item()) / total_h, 4),
        "per_hurdle_metrics": per_hurdle_metrics,
        "verified_pattern_counts": verified_pattern_counts,
    }


def _fmt_pct(v: Any) -> str:
    return f"{float(v):.2f}" if v is not None else "N/A"


def _print_markdown_comparison(report: Dict[str, Any]) -> None:
    print(f"\n### M0-R Paired Comparison (seed={report['paired_seed']}, N={report['num_trials_per_condition']} each)")
    print(
        "| cond | positions | model | goal | all_ver | clean_all | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | H1 v|r | H2 v|r | H3 v|r | bypass_ep | fall |"
    )
    print("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond_id, _desc, _pos in M0R_CONDITIONS:
        pos_str = str(_pos)
        for model_key in ("v6b2_parent", "m1"):
            r = report["results"][cond_id][model_key]
            ph = r["per_hurdle_metrics"]
            print(
                f"| {cond_id} | {pos_str} | {model_key} | {r['goal_success_rate']:.2f} | "
                f"{r['all_verified_finish_rate']:.2f} | {r['clean_clear_rate']:.2f} | "
                f"{r['verified_airborne_clear_rate']:.2f} | "
                f"{_fmt_pct(ph[0]['clean_given_reached'])} | {_fmt_pct(ph[1]['clean_given_reached'])} | "
                f"{_fmt_pct(ph[2]['clean_given_reached'])} | "
                f"{_fmt_pct(ph[0]['verified_given_reached'])} | {_fmt_pct(ph[1]['verified_given_reached'])} | "
                f"{_fmt_pct(ph[2]['verified_given_reached'])} | "
                f"{r['any_bypass_episode_rate']:.2f} | {r['physical_fall_rate']:.2f} |"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0-R paired-seed comparison between v6-B2 parent and M1.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2c_m1_multi3_0100.yaml",
        help="Base 3-hurdle YAML config.",
    )
    parser.add_argument(
        "--parent-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2b_v6b2_verified_0100_20261220_073615/model_3238.pt",
        help="Parent v6-B2 checkpoint path.",
    )
    parser.add_argument(
        "--m1-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_m1_multi3_0100_20261220_111726/model_3262.pt",
        help="Stage 2C-M1 checkpoint path.",
    )
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per condition.")
    parser.add_argument("--max-steps", type=int, default=750, help="Max simulation steps per trial.")
    parser.add_argument("--seed", type=int, default=17100, help="Paired random seed for all conditions.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_m0r_v6b2_vs_m1_summary.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--audit-inbox-dir",
        type=str,
        default=None,
        help="Optional Drive audit_inbox directory to copy output JSON into.",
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

    cfg_m = copy.deepcopy(base_cfg)
    cfg_m["track"]["hurdle_positions"] = [5.0, 8.5, 12.0]
    cfg_m["track"]["hurdle_height_m"] = 0.10
    cfg_m["env"]["hurdle_x_jitter_m"] = 0.0
    cfg_m["env"]["nominal_position_probability"] = 0.0

    env = HurdleEnv(
        cfg=cfg_m,
        num_envs=args.num_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
    )

    train_cfg = build_rsl_rl_cfg(cfg_m, run_id="diagnose_m0r")

    models = [
        ("v6b2_parent", args.parent_checkpoint),
        ("m1", args.m1_checkpoint),
    ]
    results: Dict[str, Dict[str, Any]] = {cond_id: {} for cond_id, _, _ in M0R_CONDITIONS}

    for model_key, ckpt_path in models:
        print(f"\n[m0r] Loading {model_key}: {ckpt_path}")
        runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        for cond_id, desc, positions in M0R_CONDITIONS:
            print(f"[m0r] Running {cond_id} ({desc}) for {model_key} (seed={args.seed}, N={args.num_envs})...")
            results[cond_id][model_key] = _run_multi3_condition(
                env=env,
                policy=policy,
                positions=positions,
                max_steps=args.max_steps,
                seed=args.seed,
            )
        del runner, policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "diagnostic": "M0-R_multi3_paired_comparison",
        "config": args.config,
        "paired_seed": args.seed,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "checkpoints": {
            "v6b2_parent": os.path.basename(args.parent_checkpoint),
            "m1": os.path.basename(args.m1_checkpoint),
        },
        "conditions": [
            {"id": cid, "description": desc, "hurdle_positions": pos} for cid, desc, pos in M0R_CONDITIONS
        ],
        "results": results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[m0r] Saved M0-R comparison JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[m0r] Copied M0-R JSON to inbox: {inbox_dest}")

    _print_markdown_comparison(report)
    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
