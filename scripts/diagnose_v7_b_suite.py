"""Phase V7-B integrated diagnostic suite:
1. P23-01 holdout: A5-Q/model_3365.pt on G05, seed=22200, N=100
2. B0 (78-dim) vs B1 (84-dim) paired comparison on G05, seed=23100, N=100 (parent + +5..+25 iters)
3. B1 observation utilization ablation (O0 full 84-dim vs O1 mask 78:84 vs O2 mask spacing 78:80)
4. Parent-included constrained best model selection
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
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def _make_masked_policy(policy: Any, mask_slice: Optional[slice]) -> Callable[[torch.Tensor], torch.Tensor]:
    if mask_slice is None:
        return policy

    def _wrapped(obs: torch.Tensor) -> torch.Tensor:
        obs_m = obs.clone()
        obs_m[:, mask_slice] = 0.0
        return policy(obs_m)

    return _wrapped


def _print_markdown_report(report: Dict[str, Any]) -> None:
    p23 = report.get("P23_01_a5q_3365_holdout_22200")
    if p23 and p23.get("found"):
        r = p23["metrics"]
        ph = r["per_hurdle_metrics"]
        print(
            f"\n### P23-01 Holdout (A5-Q/model_3365.pt, G05, seed=22200, N={report['num_trials_per_condition']}): "
            f"goal={r['goal_success_rate']:.2f}, all_ver={r['all_verified_finish_rate']:.2f}, "
            f"ver={r['verified_airborne_clear_rate']:.2f}, H1/H2/H3={_fmt(ph[0]['clean_given_reached'])}/"
            f"{_fmt(ph[1]['clean_given_reached'])}/{_fmt(ph[2]['clean_given_reached'])}, "
            f"fall={r['physical_fall_rate']:.2f}, byp={r['any_bypass_episode_rate']:.2f}"
        )

    print(
        f"\n### Phase V7-B Comparison (G05={G05_POSITIONS}, seed={report['comparison_seed']}, "
        f"N={report['num_trials_per_condition']})"
    )
    print(
        "| group | obs | label | ckpt | goal | all_ver | ver|goal | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | H1 v|r | H2 v|r | H3 v|r | fall | byp | feas |"
    )
    print("|:---|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for e in report["evaluations"]:
        r = e["metrics"]
        ph = r["per_hurdle_metrics"]
        print(
            f"| {e['group']} | {e['num_obs']} | {e['label']} | {e['checkpoint']} | "
            f"{r['goal_success_rate']:.2f} | {r['all_verified_finish_rate']:.2f} | "
            f"{_fmt(r['verified_given_goal'])} | {r['verified_airborne_clear_rate']:.2f} | "
            f"{_fmt(ph[0]['clean_given_reached'])} | {_fmt(ph[1]['clean_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])} | "
            f"{_fmt(ph[0]['verified_given_reached'])} | {_fmt(ph[1]['verified_given_reached'])} | "
            f"{_fmt(ph[2]['verified_given_reached'])} | "
            f"{r['physical_fall_rate']:.2f} | {r['any_bypass_episode_rate']:.2f} | "
            f"{'YES' if e['constraint_feasible'] else 'no'} |"
        )

    abl = report.get("B1_obs_ablation")
    if abl:
        print(f"\n### B1 Observation Utilization Ablation ({abl['label']} / {abl['checkpoint']}, seed={report['comparison_seed']})")
        print("| mode | description | goal | all_ver | ver_all | H1 c|r | H2 c|r | H3 c|r | fall |")
        print("|:---|:---|---:|---:|---:|---:|---:|---:|---:|")
        for mode, desc in [
            ("O0_full84", "Full 84-dim obs"),
            ("O1_mask_new6", "Zero-mask new 6 dims [78:84]"),
            ("O2_mask_spacing", "Zero-mask spacing dims [78:80]"),
        ]:
            r = abl["results"][mode]
            ph = r["per_hurdle_metrics"]
            print(
                f"| {mode} | {desc} | {r['goal_success_rate']:.2f} | {r['all_verified_finish_rate']:.2f} | "
                f"{r['verified_airborne_clear_rate']:.2f} | {_fmt(ph[0]['clean_given_reached'])} | "
                f"{_fmt(ph[1]['clean_given_reached'])} | {_fmt(ph[2]['clean_given_reached'])} | "
                f"{r['physical_fall_rate']:.2f} |"
            )

    sel = report.get("selected_best")
    if sel:
        print(
            f"\n**Selected Best (parent-included constrained)**: {sel['label']} ({sel['checkpoint']}, obs={sel['num_obs']}) | "
            f"feasible={sel['constraint_feasible']} | goal={sel['goal_success_rate']:.2f}, "
            f"all_ver={sel['all_verified_finish_rate']:.2f}, fall={sel['physical_fall_rate']:.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V7-B integrated diagnostic suite.")
    parser.add_argument("--config-b0", type=str, default="configs/stage2c_v7b0_phase78_control_0100.yaml")
    parser.add_argument("--config-b1", type=str, default="configs/stage2c_v7b1_phase84_0100.yaml")
    parser.add_argument(
        "--parent-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a2_geometric_spacing_0100_20261220_161508/model_3361.pt",
    )
    parser.add_argument(
        "--a5q-3365-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a5q_safe_airborne_0100_20261220_182728/model_3365.pt",
    )
    parser.add_argument("--b0-dir", type=str, default=None)
    parser.add_argument("--b1-dir", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--holdout-seed", type=int, default=22200)
    parser.add_argument("--comparison-seed", type=int, default=23100)
    parser.add_argument("--output-json", type=str, default="reports/audit_logs/diagnose_v7b_comparison.json")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config_b0, "r", encoding="utf-8") as f:
        cfg_b0 = yaml.safe_load(f)
    with open(args.config_b1, "r", encoding="utf-8") as f:
        cfg_b1 = yaml.safe_load(f)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    def _make_env(base_cfg: Dict[str, Any], run_tag: str):
        c = copy.deepcopy(base_cfg)
        c["track"]["hurdle_positions"] = list(G05_POSITIONS)
        c["track"]["hurdle_height_m"] = 0.10
        c["env"]["hurdle_x_jitter_m"] = 0.0
        c["env"]["nominal_position_probability"] = 0.0
        c.setdefault("observations", {})["hurdle_target_switch"] = "geometric_pass"
        env_obj = HurdleEnv(
            cfg=c,
            num_envs=args.num_envs,
            device=device,
            show_viewer=False,
            add_camera=False,
            auto_reset=False,
            randomize_reset=True,
            use_position_mixture=False,
            use_spacing_sampling=False,
        )
        t_cfg = build_rsl_rl_cfg(c, run_id=run_tag)
        return env_obj, t_cfg

    evaluations: List[Dict[str, Any]] = []
    p23_holdout: Dict[str, Any] = {"found": False}

    # --- Scene 1: 78-dim (P23-01 holdout, parent V7-A2, and all B0 checkpoints) ---
    env78, tcfg78 = _make_env(cfg_b0, "diag_v7b_78")

    if args.a5q_3365_checkpoint and os.path.isfile(args.a5q_3365_checkpoint):
        print(f"[v7b-suite] P23-01 holdout: A5-Q/model_3365.pt (seed={args.holdout_seed})...")
        r_a5 = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        r_a5.load(args.a5q_3365_checkpoint)
        pol_a5 = r_a5.get_inference_policy(device=device)
        m_a5 = _run_multi3_condition(env78, pol_a5, G05_POSITIONS, args.max_steps, seed=args.holdout_seed)
        p23_holdout = {
            "found": True,
            "checkpoint": os.path.basename(args.a5q_3365_checkpoint),
            "seed": args.holdout_seed,
            "metrics": m_a5,
        }
        del r_a5, pol_a5

    cands_78: List[Tuple[str, str, str]] = []
    if args.parent_checkpoint and os.path.isfile(args.parent_checkpoint):
        cands_78.append(("parent", "V7-A2_parent", args.parent_checkpoint))
    for it, p in _list_numeric_ckpts(args.b0_dir):
        cands_78.append(("b0", f"V7-B0_{it}", p))

    for group, label, ckpt_path in cands_78:
        print(f"[v7b-suite] Evaluating {label} (78-dim, seed={args.comparison_seed})...")
        runner = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        m = _run_multi3_condition(env78, policy, G05_POSITIONS, args.max_steps, seed=args.comparison_seed)
        evaluations.append(
            {
                "group": group,
                "num_obs": 78,
                "config": args.config_b0,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "metrics": m,
                "constraint_feasible": False,
            }
        )
        del runner, policy

    del env78
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Scene 2: 84-dim (all B1 checkpoints + B1 observation utilization ablation) ---
    b1_ckpts = _list_numeric_ckpts(args.b1_dir)
    b1_ablation: Optional[Dict[str, Any]] = None
    if b1_ckpts:
        env84, tcfg84 = _make_env(cfg_b1, "diag_v7b_84")
        b1_evals: List[Dict[str, Any]] = []
        for it, ckpt_path in b1_ckpts:
            label = f"V7-B1_{it}"
            print(f"[v7b-suite] Evaluating {label} (84-dim, seed={args.comparison_seed})...")
            runner = OnPolicyRunner(env84, copy.deepcopy(tcfg84), log_dir=None, device=device)
            runner.load(ckpt_path)
            policy = runner.get_inference_policy(device=device)
            m = _run_multi3_condition(env84, policy, G05_POSITIONS, args.max_steps, seed=args.comparison_seed)
            entry = {
                "group": "b1",
                "num_obs": 84,
                "config": args.config_b1,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "metrics": m,
                "constraint_feasible": False,
            }
            evaluations.append(entry)
            b1_evals.append(entry)
            del runner, policy

        # Select best B1 checkpoint for observation utilization ablation
        best_b1 = max(
            b1_evals,
            key=lambda e: (
                1
                if (
                    e["metrics"]["goal_success_rate"] >= 0.75
                    and e["metrics"]["physical_fall_rate"] <= 0.03
                    and e["metrics"]["any_bypass_episode_rate"] <= 0.02
                )
                else 0,
                e["metrics"]["all_verified_finish_rate"],
                e["metrics"]["goal_success_rate"],
            ),
        )
        print(f"[v7b-suite] Running B1 observation ablation on {best_b1['label']}...")
        r_abl = OnPolicyRunner(env84, copy.deepcopy(tcfg84), log_dir=None, device=device)
        r_abl.load(best_b1["checkpoint_path"])
        pol_abl = r_abl.get_inference_policy(device=device)
        abl_res = {
            "O0_full84": best_b1["metrics"],
            "O1_mask_new6": _run_multi3_condition(
                env84, _make_masked_policy(pol_abl, slice(78, 84)), G05_POSITIONS, args.max_steps, seed=args.comparison_seed
            ),
            "O2_mask_spacing": _run_multi3_condition(
                env84, _make_masked_policy(pol_abl, slice(78, 80)), G05_POSITIONS, args.max_steps, seed=args.comparison_seed
            ),
        }
        b1_ablation = {
            "label": best_b1["label"],
            "checkpoint": best_b1["checkpoint"],
            "checkpoint_path": best_b1["checkpoint_path"],
            "results": abl_res,
        }
        del r_abl, pol_abl, env84
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Parent-included constrained best selection
    parent_eval = next((e for e in evaluations if e["group"] == "parent"), None)
    parent_goal = parent_eval["metrics"]["goal_success_rate"] if parent_eval else 0.75

    feasible: List[Dict[str, Any]] = []
    for e in evaluations:
        m = e["metrics"]
        ph = m["per_hurdle_metrics"]
        h1c = float(ph[0]["clean_given_reached"] or 0.0)
        h2c = float(ph[1]["clean_given_reached"] or 0.0)
        h3c = float(ph[2]["clean_given_reached"] or 0.0)
        ok = (
            m["goal_success_rate"] >= 0.75
            and m["goal_success_rate"] >= (parent_goal - 0.05)
            and m["physical_fall_rate"] <= 0.03
            and m["any_bypass_episode_rate"] <= 0.02
            and h1c >= 0.95
            and h2c >= 0.85
            and h3c >= 0.80
        )
        e["constraint_feasible"] = ok
        if ok:
            feasible.append(e)

    selected_entry: Optional[Dict[str, Any]] = None
    if feasible:
        selected_entry = max(
            feasible,
            key=lambda e: (
                e["metrics"]["all_verified_finish_rate"],
                e["metrics"]["goal_success_rate"],
                e["metrics"]["verified_airborne_clear_rate"],
            ),
        )
    elif parent_eval is not None:
        selected_entry = parent_eval
    elif evaluations:
        selected_entry = evaluations[-1]

    selected_best = None
    if selected_entry is not None:
        sm = selected_entry["metrics"]
        selected_best = {
            "group": selected_entry["group"],
            "num_obs": selected_entry["num_obs"],
            "config": selected_entry["config"],
            "label": selected_entry["label"],
            "checkpoint": selected_entry["checkpoint"],
            "checkpoint_path": selected_entry["checkpoint_path"],
            "constraint_feasible": selected_entry["constraint_feasible"],
            "goal_success_rate": sm["goal_success_rate"],
            "all_verified_finish_rate": sm["all_verified_finish_rate"],
            "physical_fall_rate": sm["physical_fall_rate"],
            "any_bypass_episode_rate": sm["any_bypass_episode_rate"],
        }

    report = {
        "diagnostic": "Phase_V7B_comparison_holdout_and_obs_ablation",
        "layout": G05_POSITIONS,
        "hurdle_target_switch": "geometric_pass",
        "holdout_seed": args.holdout_seed,
        "comparison_seed": args.comparison_seed,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "selection_constraints": {
            "include_parent": True,
            "min_goal_success_rate": 0.75,
            "min_goal_vs_parent_delta": -0.05,
            "max_physical_fall_rate": 0.03,
            "max_any_bypass_episode_rate": 0.02,
            "min_per_hurdle_clean": [0.95, 0.85, 0.80],
            "objective": "maximize all_verified_finish_rate",
        },
        "P23_01_a5q_3365_holdout_22200": p23_holdout,
        "selected_best_checkpoint": selected_best["checkpoint"] if selected_best else None,
        "selected_best_checkpoint_path": selected_best["checkpoint_path"] if selected_best else None,
        "selected_best_config": selected_best["config"] if selected_best else args.config_b1,
        "selected_best_b1_checkpoint_path": b1_ablation["checkpoint_path"] if b1_ablation else None,
        "selected_best": selected_best,
        "B1_obs_ablation": b1_ablation,
        "evaluations": evaluations,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    print(f"\n[v7b-suite] Saved V7-B comparison JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[v7b-suite] Copied V7-B comparison JSON to inbox: {inbox_dest}")

    _print_markdown_report(report)


if __name__ == "__main__":
    main()
