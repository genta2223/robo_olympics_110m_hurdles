"""Phase A3-D0: 12-layout multi-hurdle generalization diagnostic (9 in-distribution + 3 extrapolated)."""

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
from scripts.diagnose_multi3_m0r import _run_multi3_condition  # noqa: E402
from scripts.train import build_rsl_rl_cfg  # noqa: E402


IN_DIST_LAYOUTS: List[Tuple[str, List[float]]] = [
    ("I01", [5.0, 8.45, 11.90]),
    ("I02", [5.0, 8.45, 11.95]),
    ("I03", [5.0, 8.45, 12.00]),
    ("I04", [5.0, 8.50, 11.95]),
    ("I05", [5.0, 8.50, 12.00]),
    ("I06", [5.0, 8.50, 12.05]),
    ("I07", [5.0, 8.55, 12.00]),
    ("I08", [5.0, 8.55, 12.05]),
    ("I09", [5.0, 8.55, 12.10]),
]

EXTRAP_LAYOUTS: List[Tuple[str, List[float]]] = [
    ("G06", [5.0, 8.50, 12.10]),
    ("G08", [5.0, 8.60, 12.10]),
    ("G09", [5.0, 8.60, 12.20]),
]

ALL_12_LAYOUTS: List[Tuple[str, str, List[float]]] = [
    *[(lid, "in_dist", pos) for lid, pos in IN_DIST_LAYOUTS],
    *[(lid, "extrap", pos) for lid, pos in EXTRAP_LAYOUTS],
]


def _fmt(v: Any) -> str:
    return f"{float(v):.2f}" if v is not None else "N/A"


def _print_markdown_report(report: Dict[str, Any]) -> None:
    print(
        f"\n### Phase A3-D0: 12-Layout Generalization "
        f"(ckpt={report['checkpoint']}, switch={report['hurdle_target_switch']}, "
        f"seed={report['paired_seed']}, N={report['num_trials_per_condition']})"
    )
    print(
        "| layout | group | positions | goal | all_ver | ver|goal | clean_all | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | bypass_ep | fall |"
    )
    print("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lid, grp, pos in ALL_12_LAYOUTS:
        r = report["layouts"][lid]
        ph = r["per_hurdle_metrics"]
        print(
            f"| {lid} | {grp} | {pos} | {r['goal_success_rate']:.2f} | "
            f"{r['all_verified_finish_rate']:.2f} | {_fmt(r['verified_given_goal'])} | "
            f"{r['clean_clear_rate']:.2f} | {r['verified_airborne_clear_rate']:.2f} | "
            f"{_fmt(ph[0]['clean_given_reached'])} | {_fmt(ph[1]['clean_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])} | "
            f"{r['any_bypass_episode_rate']:.2f} | {r['physical_fall_rate']:.2f} |"
        )
    s = report["summary"]
    print(
        f"\n**In-dist 9-layout summary**: mean_goal={s['in_dist_mean_goal_rate']:.4f}, "
        f"min_goal={s['in_dist_min_goal_rate']:.4f}, mean_all_ver={s['in_dist_mean_all_verified_rate']:.4f}, "
        f"min_all_ver={s['in_dist_min_all_verified_rate']:.4f}, "
        f"mean_ver_given_goal={_fmt(s['in_dist_mean_verified_given_goal'])}"
    )
    print(
        f"**Extrap 3-layout summary**: mean_goal={s['extrap_mean_goal_rate']:.4f}, "
        f"min_goal={s['extrap_min_goal_rate']:.4f}, mean_all_ver={s['extrap_mean_all_verified_rate']:.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase A3-D0 12-layout generalization diagnostic.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2c_v7a2_geometric_spacing_0100.yaml",
        help="Base 3-hurdle YAML config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a2_geometric_spacing_0100_20261220_161508/model_3361.pt",
        help="Checkpoint .pt path to evaluate.",
    )
    parser.add_argument(
        "--hurdle-target-switch",
        type=str,
        default="geometric_pass",
        choices=("clean_confirm", "geometric_pass"),
        help="Observation target switch mode.",
    )
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per layout.")
    parser.add_argument("--max-steps", type=int, default=750, help="Max simulation steps per trial.")
    parser.add_argument("--seed", type=int, default=19200, help="Paired random seed.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_v7a2_layouts_19200.json",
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
    cfg_m.setdefault("observations", {})["hurdle_target_switch"] = args.hurdle_target_switch

    env = HurdleEnv(
        cfg=cfg_m,
        num_envs=args.num_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )
    train_cfg = build_rsl_rl_cfg(cfg_m, run_id="diagnose_a3_layouts")
    runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=device)

    layout_results: Dict[str, Dict[str, Any]] = {}
    for lid, grp, positions in ALL_12_LAYOUTS:
        print(f"[a3-d0] Running {lid} ({grp}) {positions} (seed={args.seed}, N={args.num_envs})...")
        r = _run_multi3_condition(
            env=env,
            policy=policy,
            positions=positions,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        goal_rate = float(r["goal_success_rate"])
        all_ver_rate = float(r["all_verified_finish_rate"])
        r["group"] = grp
        r["verified_given_goal"] = round(all_ver_rate / goal_rate, 4) if goal_rate > 0.0 else None
        layout_results[lid] = r

    del runner, policy, env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    in_rows = [layout_results[lid] for lid, _ in IN_DIST_LAYOUTS]
    ex_rows = [layout_results[lid] for lid, _ in EXTRAP_LAYOUTS]
    in_vg = [r["verified_given_goal"] for r in in_rows if r["verified_given_goal"] is not None]

    summary = {
        "in_dist_mean_goal_rate": round(sum(r["goal_success_rate"] for r in in_rows) / len(in_rows), 4),
        "in_dist_min_goal_rate": round(min(r["goal_success_rate"] for r in in_rows), 4),
        "in_dist_mean_all_verified_rate": round(sum(r["all_verified_finish_rate"] for r in in_rows) / len(in_rows), 4),
        "in_dist_min_all_verified_rate": round(min(r["all_verified_finish_rate"] for r in in_rows), 4),
        "in_dist_mean_verified_given_goal": round(sum(in_vg) / len(in_vg), 4) if in_vg else None,
        "extrap_mean_goal_rate": round(sum(r["goal_success_rate"] for r in ex_rows) / len(ex_rows), 4),
        "extrap_min_goal_rate": round(min(r["goal_success_rate"] for r in ex_rows), 4),
        "extrap_mean_all_verified_rate": round(sum(r["all_verified_finish_rate"] for r in ex_rows) / len(ex_rows), 4),
    }

    report = {
        "diagnostic": "Phase_A3_D0_12_layout_generalization",
        "checkpoint": os.path.basename(args.checkpoint),
        "checkpoint_path": args.checkpoint,
        "config": args.config,
        "hurdle_target_switch": args.hurdle_target_switch,
        "paired_seed": args.seed,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "summary": summary,
        "layouts": layout_results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[a3-d0] Saved 12-layout diagnostic JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[a3-d0] Copied 12-layout JSON to inbox: {inbox_dest}")

    _print_markdown_report(report)
    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
