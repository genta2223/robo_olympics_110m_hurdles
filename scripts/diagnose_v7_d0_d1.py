"""V7-D0 (4-model paired comparison) & V7-D1 (hurdle_target_switch ablation) on 3-hurdle layouts."""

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


V7_LAYOUTS: List[Tuple[str, List[float]]] = [
    ("G05", [5.0, 8.5, 12.0]),
    ("G06", [5.0, 8.5, 12.1]),
    ("G08", [5.0, 8.6, 12.1]),
    ("G09", [5.0, 8.6, 12.2]),
]


def _fmt(v: Any) -> str:
    return f"{float(v):.2f}" if v is not None else "N/A"


def _print_markdown_report(report: Dict[str, Any]) -> None:
    seed = report["paired_seed"]
    n = report["num_trials_per_condition"]

    print(f"\n### V7-D0: 4-Model Paired Comparison (seed={seed}, N={n} each, switch=clean_confirm)")
    print(
        "| layout | positions | model | goal | all_ver | clean_all | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | H1 v|r | H2 v|r | H3 v|r | bypass_ep | fall |"
    )
    print("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lid, pos in V7_LAYOUTS:
        for mk in ("v6b2", "m1", "m1r", "m1r_best"):
            r = report["V7_D0"][lid][mk]
            ph = r["per_hurdle_metrics"]
            print(
                f"| {lid} | {pos} | {mk} | {r['goal_success_rate']:.2f} | "
                f"{r['all_verified_finish_rate']:.2f} | {r['clean_clear_rate']:.2f} | "
                f"{r['verified_airborne_clear_rate']:.2f} | "
                f"{_fmt(ph[0]['clean_given_reached'])} | {_fmt(ph[1]['clean_given_reached'])} | "
                f"{_fmt(ph[2]['clean_given_reached'])} | "
                f"{_fmt(ph[0]['verified_given_reached'])} | {_fmt(ph[1]['verified_given_reached'])} | "
                f"{_fmt(ph[2]['verified_given_reached'])} | "
                f"{r['any_bypass_episode_rate']:.2f} | {r['physical_fall_rate']:.2f} |"
            )

    print(f"\n### V7-D1: Observation Target Switch Ablation (seed={seed}, N={n} each)")
    print(
        "| layout | positions | model | switch | goal | all_ver | clean_all | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | bypass_ep | fall |"
    )
    print("|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lid, pos in V7_LAYOUTS:
        for mk in ("m1r", "m1r_best"):
            for sw in ("clean_confirm", "geometric_pass"):
                r = report["V7_D1"][lid][mk][sw]
                ph = r["per_hurdle_metrics"]
                print(
                    f"| {lid} | {pos} | {mk} | {sw} | {r['goal_success_rate']:.2f} | "
                    f"{r['all_verified_finish_rate']:.2f} | {r['clean_clear_rate']:.2f} | "
                    f"{r['verified_airborne_clear_rate']:.2f} | "
                    f"{_fmt(ph[0]['clean_given_reached'])} | {_fmt(ph[1]['clean_given_reached'])} | "
                    f"{_fmt(ph[2]['clean_given_reached'])} | "
                    f"{r['any_bypass_episode_rate']:.2f} | {r['physical_fall_rate']:.2f} |"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V7-D0 (4-model comparison) and V7-D1 (target switch ablation).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2c_m1r_multi3_0100.yaml",
        help="Base 3-hurdle YAML config.",
    )
    parser.add_argument(
        "--v6b2-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2b_v6b2_verified_0100_20261220_073615/model_3238.pt",
        help="v6-B2 parent checkpoint path.",
    )
    parser.add_argument(
        "--m1-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_m1_multi3_0100_20261220_111726/model_3262.pt",
        help="M1 checkpoint path.",
    )
    parser.add_argument(
        "--m1r-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_m1r_multi3_0100_20261220_143409/model_3312.pt",
        help="M1-R final checkpoint path.",
    )
    parser.add_argument(
        "--m1r-best-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_m1r_multi3_0100_20261220_143409/model_best.pt",
        help="M1-R best checkpoint path.",
    )
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per condition.")
    parser.add_argument("--max-steps", type=int, default=750, help="Max simulation steps per trial.")
    parser.add_argument("--seed", type=int, default=17100, help="Paired seed across all conditions.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_v7_d0_d1_summary.json",
        help="Output JSON path.",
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
    cfg_m.setdefault("observations", {})["hurdle_target_switch"] = "clean_confirm"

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
    train_cfg = build_rsl_rl_cfg(cfg_m, run_id="diagnose_v7_d0_d1")

    model_specs = [
        ("v6b2", args.v6b2_checkpoint),
        ("m1", args.m1_checkpoint),
        ("m1r", args.m1r_checkpoint),
        ("m1r_best", args.m1r_best_checkpoint),
    ]

    v7_d0: Dict[str, Dict[str, Any]] = {lid: {} for lid, _ in V7_LAYOUTS}
    v7_d1: Dict[str, Dict[str, Dict[str, Any]]] = {lid: {} for lid, _ in V7_LAYOUTS}

    for mk, ckpt_path in model_specs:
        print(f"\n[v7-diag] Loading {mk}: {ckpt_path}")
        runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)

        # V7-D0: clean_confirm across 4 layouts
        env.hurdle_target_switch = "clean_confirm"
        for lid, positions in V7_LAYOUTS:
            print(f"[v7-diag] V7-D0 {lid} {positions} | {mk} (switch=clean_confirm)...")
            res_cc = _run_multi3_condition(
                env=env,
                policy=policy,
                positions=positions,
                max_steps=args.max_steps,
                seed=args.seed,
            )
            v7_d0[lid][mk] = res_cc
            if mk in ("m1r", "m1r_best"):
                v7_d1[lid].setdefault(mk, {})["clean_confirm"] = res_cc

        # V7-D1: geometric_pass ablation for m1r and m1r_best
        if mk in ("m1r", "m1r_best"):
            env.hurdle_target_switch = "geometric_pass"
            for lid, positions in V7_LAYOUTS:
                print(f"[v7-diag] V7-D1 {lid} {positions} | {mk} (switch=geometric_pass)...")
                res_gp = _run_multi3_condition(
                    env=env,
                    policy=policy,
                    positions=positions,
                    max_steps=args.max_steps,
                    seed=args.seed,
                )
                v7_d1[lid][mk]["geometric_pass"] = res_gp

        del runner, policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "diagnostic": "V7_D0_D1_multi3_comparison_and_switch_ablation",
        "config": args.config,
        "paired_seed": args.seed,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "checkpoints": {mk: os.path.basename(p) for mk, p in model_specs},
        "layouts": [{"id": lid, "hurdle_positions": pos} for lid, pos in V7_LAYOUTS],
        "V7_D0": v7_d0,
        "V7_D1": v7_d1,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[v7-diag] Saved V7-D0/D1 summary JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[v7-diag] Copied V7-D0/D1 JSON to inbox: {inbox_dest}")

    _print_markdown_report(report)
    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
