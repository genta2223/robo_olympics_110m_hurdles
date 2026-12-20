"""Phase A4 integrated paired comparison suite (seed=21100, G05 [5.0, 8.5, 12.0], N=100).

Evaluates:
  1. Parent V7-A2/model_3361.pt
  2. A3-C mid (~15 iter) & final checkpoints
  3. A3-S full intermediate sweep (all saved model_*.pt + model_best.pt)
  4. A4-P (5/10/15 iter) & A4-M (5/10/15 iter) checkpoints
and selects the constrained-best A4 candidate (goal >= 0.70, fall <= 0.03, bypass <= 0.02,
maximizing all_verified_finish_rate; fallback to A4-P final checkpoint).
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import os
import re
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
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from scripts.diagnose_multi3_m0r import _run_multi3_condition  # noqa: E402
from scripts.train import build_rsl_rl_cfg  # noqa: E402


G05_POSITIONS = [5.0, 8.5, 12.0]


def _extract_iter_num(path: str) -> Optional[int]:
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else None


def _list_numeric_ckpts(run_dir: Optional[str]) -> List[Tuple[int, str]]:
    if not run_dir or not os.path.isdir(run_dir):
        return []
    out: List[Tuple[int, str]] = []
    for p in glob.glob(os.path.join(run_dir, "model_*.pt")):
        it = _extract_iter_num(p)
        if it is not None:
            out.append((it, p))
    out.sort(key=lambda t: t[0])
    return out


def _fmt(v: Any) -> str:
    return f"{float(v):.2f}" if v is not None else "N/A"


def _print_markdown_table(report: Dict[str, Any]) -> None:
    print(
        f"\n### Phase A4 Integrated Comparison "
        f"(G05={G05_POSITIONS}, switch=geometric_pass, seed={report['paired_seed']}, "
        f"N={report['num_trials_per_condition']})"
    )
    print(
        "| group | label | ckpt | goal | all_ver | ver|goal | ver_all | ver|clean | "
        "H1 c|r | H2 c|r | H3 c|r | H1 v|r | H2 v|r | H3 v|r | H1 cnt | fall | bypass | leg_sup |"
    )
    print("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in report["evaluations"]:
        r = entry["metrics"]
        ph = r["per_hurdle_metrics"]
        print(
            f"| {entry['group']} | {entry['label']} | {entry['checkpoint']} | "
            f"{r['goal_success_rate']:.2f} | {r['all_verified_finish_rate']:.2f} | "
            f"{_fmt(r['verified_given_goal'])} | {r['verified_airborne_clear_rate']:.2f} | "
            f"{_fmt(r['verified_given_clean'])} | "
            f"{_fmt(ph[0]['clean_given_reached'])} | {_fmt(ph[1]['clean_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])} | "
            f"{_fmt(ph[0]['verified_given_reached'])} | {_fmt(ph[1]['verified_given_reached'])} | "
            f"{_fmt(ph[2]['verified_given_reached'])} | "
            f"{ph[0]['contact_count']} | {r['physical_fall_rate']:.2f} | "
            f"{r['any_bypass_episode_rate']:.2f} | {_fmt(r['legacy_only_support_at_cross_rate'])} |"
        )
    sel = report.get("selected_best")
    if sel:
        print(
            f"\n**Selected Best A4 Candidate**: {sel['label']} ({sel['checkpoint']}) | "
            f"feasible={sel['constraint_feasible']} | goal={sel['goal_success_rate']:.2f}, "
            f"all_ver={sel['all_verified_finish_rate']:.2f}, fall={sel['physical_fall_rate']:.2f}, "
            f"bypass={sel['any_bypass_episode_rate']:.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase A4 integrated comparison suite (seed=21100, G05, N=100).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2c_v7a4p_preserve_0100.yaml",
        help="Base 3-hurdle YAML config.",
    )
    parser.add_argument(
        "--parent-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a2_geometric_spacing_0100_20261220_161508/model_3361.pt",
        help="Parent V7-A2 checkpoint path.",
    )
    parser.add_argument(
        "--a3c-dir",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a3c_control_0100_20261220_165207",
        help="A3-C run directory.",
    )
    parser.add_argument(
        "--a3s-dir",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a3s_verified_reallocation_0100_20261220_165207",
        help="A3-S run directory.",
    )
    parser.add_argument("--a4p-dir", type=str, default=None, help="A4-P run directory.")
    parser.add_argument("--a4m-dir", type=str, default=None, help="A4-M run directory.")
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per model.")
    parser.add_argument("--max-steps", type=int, default=750, help="Max simulation steps per trial.")
    parser.add_argument("--seed", type=int, default=21100, help="Paired random seed.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_v7a4_comparison_21100.json",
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

    # Assemble ordered candidate list: (group, label, ckpt_path, is_a4_candidate)
    candidates: List[Tuple[str, str, str, bool]] = []
    seen_paths: set[str] = set()

    def _add(group: str, label: str, path: str, is_a4: bool = False) -> None:
        if not path or not os.path.isfile(path):
            return
        norm = os.path.abspath(path)
        if norm in seen_paths:
            return
        seen_paths.add(norm)
        candidates.append((group, label, path, is_a4))

    # 1. Parent V7-A2
    _add("parent", "V7-A2_parent", args.parent_checkpoint, is_a4=False)

    # 2. A3-C (~15 iter mid + final)
    a3c_ckpts = _list_numeric_ckpts(args.a3c_dir)
    if a3c_ckpts:
        # Pick checkpoint closest to 3375 (15 iters from 3361) and the final checkpoint
        mid_a3c = min(a3c_ckpts, key=lambda t: abs(t[0] - 3375))
        _add("a3c", f"A3-C_mid_{mid_a3c[0]}", mid_a3c[1], is_a4=False)
        final_a3c = a3c_ckpts[-1]
        _add("a3c", f"A3-C_final_{final_a3c[0]}", final_a3c[1], is_a4=False)

    # 3. A3-S full intermediate sweep + model_best.pt
    for it, p in _list_numeric_ckpts(args.a3s_dir):
        _add("a3s", f"A3-S_{it}", p, is_a4=False)
    if args.a3s_dir:
        _add("a3s", "A3-S_best", os.path.join(args.a3s_dir, "model_best.pt"), is_a4=False)

    # 4. A4-P all saved numeric checkpoints (5/10/15 iter) + model_best.pt
    a4p_ckpts = _list_numeric_ckpts(args.a4p_dir)
    a4p_final_path: Optional[str] = a4p_ckpts[-1][1] if a4p_ckpts else None
    for it, p in a4p_ckpts:
        _add("a4p", f"A4-P_{it}", p, is_a4=True)
    if args.a4p_dir:
        _add("a4p", "A4-P_best", os.path.join(args.a4p_dir, "model_best.pt"), is_a4=True)

    # 5. A4-M all saved numeric checkpoints (5/10/15 iter) + model_best.pt
    for it, p in _list_numeric_ckpts(args.a4m_dir):
        _add("a4m", f"A4-M_{it}", p, is_a4=True)
    if args.a4m_dir:
        _add("a4m", "A4-M_best", os.path.join(args.a4m_dir, "model_best.pt"), is_a4=True)

    if not candidates:
        raise SystemExit("[a4-suite] ERROR: No valid checkpoints found to evaluate.")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    cfg_m = copy.deepcopy(base_cfg)
    cfg_m["track"]["hurdle_positions"] = list(G05_POSITIONS)
    cfg_m["track"]["hurdle_height_m"] = 0.10
    cfg_m["env"]["hurdle_x_jitter_m"] = 0.0
    cfg_m["env"]["nominal_position_probability"] = 0.0
    cfg_m.setdefault("observations", {})["hurdle_target_switch"] = "geometric_pass"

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
    train_cfg = build_rsl_rl_cfg(cfg_m, run_id="diagnose_v7_a4_suite")

    evaluations: List[Dict[str, Any]] = []
    for group, label, ckpt_path, is_a4 in candidates:
        print(f"[a4-suite] Evaluating {label} ({os.path.basename(ckpt_path)})...")
        runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        metrics = _run_multi3_condition(
            env=env,
            policy=policy,
            positions=G05_POSITIONS,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        evaluations.append(
            {
                "group": group,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "is_a4_candidate": is_a4,
                "metrics": metrics,
            }
        )
        del runner, policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Constrained-best selection among A4 candidates:
    # goal >= 0.70, physical_fall <= 0.03, any_bypass_episode <= 0.02 -> maximize all_verified_finish_rate
    a4_evals = [e for e in evaluations if e["is_a4_candidate"]]
    feasible = [
        e
        for e in a4_evals
        if e["metrics"]["goal_success_rate"] >= 0.70
        and e["metrics"]["physical_fall_rate"] <= 0.03
        and e["metrics"]["any_bypass_episode_rate"] <= 0.02
    ]

    selected_entry: Optional[Dict[str, Any]] = None
    constraint_feasible = False
    if feasible:
        selected_entry = max(
            feasible,
            key=lambda e: (
                e["metrics"]["all_verified_finish_rate"],
                e["metrics"]["goal_success_rate"],
                e["metrics"]["verified_airborne_clear_rate"],
            ),
        )
        constraint_feasible = True
    elif a4p_final_path:
        for e in a4_evals:
            if os.path.abspath(e["checkpoint_path"]) == os.path.abspath(a4p_final_path):
                selected_entry = e
                break
    if selected_entry is None and a4_evals:
        selected_entry = a4_evals[-1]

    selected_best = None
    if selected_entry is not None:
        sm = selected_entry["metrics"]
        selected_best = {
            "group": selected_entry["group"],
            "label": selected_entry["label"],
            "checkpoint": selected_entry["checkpoint"],
            "checkpoint_path": selected_entry["checkpoint_path"],
            "constraint_feasible": constraint_feasible,
            "goal_success_rate": sm["goal_success_rate"],
            "all_verified_finish_rate": sm["all_verified_finish_rate"],
            "physical_fall_rate": sm["physical_fall_rate"],
            "any_bypass_episode_rate": sm["any_bypass_episode_rate"],
        }

    report = {
        "diagnostic": "Phase_A4_integrated_comparison_suite",
        "layout": G05_POSITIONS,
        "hurdle_target_switch": "geometric_pass",
        "paired_seed": args.seed,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "selection_constraints": {
            "min_goal_success_rate": 0.70,
            "max_physical_fall_rate": 0.03,
            "max_any_bypass_episode_rate": 0.02,
            "objective": "maximize all_verified_finish_rate",
        },
        "selected_best_checkpoint": selected_best["checkpoint"] if selected_best else None,
        "selected_best_checkpoint_path": selected_best["checkpoint_path"] if selected_best else None,
        "selected_best": selected_best,
        "evaluations": evaluations,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[a4-suite] Saved A4 comparison JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[a4-suite] Copied A4 comparison JSON to inbox: {inbox_dest}")

    _print_markdown_table(report)


if __name__ == "__main__":
    main()
