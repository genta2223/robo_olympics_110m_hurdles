"""Phase V7-D diagnostic suite:
- --mode d0      : Evaluate P1_V7A_3361 on 6 layouts (I01, I05, I09, G06, G08, G09) at seed=24200 (N=100)
                   with verified chain retention & conditional H1->H2 transitions.
- --mode compare : Evaluate P1 parent + D0 (+5..+25) + D1 (+5..+25) on G05 [5.0, 8.5, 12.0]
                   across seeds=[24100, 24200] (N=100/seed), separating `official_selected` (Gate D-1)
                   from `best_experimental_candidate` (always non-parent for 12-layout & MP4 recording).
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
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
from scripts.diagnose_v7_c_suite import (  # noqa: E402
    D0_LAYOUTS,
    DEFAULT_P1_CKPT,
    G05_POSITIONS,
    _aggregate_multi_seed_metrics,
    _aggregate_transitions,
    _fmt,
    _list_numeric_ckpts,
    _make_78_env,
    _run_multi3_condition_with_transitions,
    _sha256_file,
    _write_json_lf,
)


def compute_chain_retention_metrics(
    snap_h_verified: torch.Tensor,
    snap_finished: torch.Tensor,
) -> Dict[str, Any]:
    """Compute verified chain retention metrics from (N, 3) verified mask and (N,) finished mask."""
    n_trials = int(snap_h_verified.shape[0])
    if n_trials == 0 or snap_h_verified.shape[1] < 3:
        return {
            "num_trials": n_trials,
            "h1_verified_count": 0,
            "chain12_verified_count": 0,
            "chain123_verified_count": 0,
            "chain123_finished_count": 0,
            "chain12_verified_rate": None,
            "chain123_verified_rate": None,
            "verified_chain_retention_12": None,
            "verified_chain_retention_23": None,
            "verified_chain_finish_retention": None,
        }

    h1v = snap_h_verified[:, 0].bool()
    h2v = snap_h_verified[:, 1].bool()
    h3v = snap_h_verified[:, 2].bool()
    fin = snap_finished.bool()

    c1 = int(h1v.sum().item())
    c12 = int((h1v & h2v).sum().item())
    c123 = int((h1v & h2v & h3v).sum().item())
    c123_fin = int((h1v & h2v & h3v & fin).sum().item())

    return {
        "num_trials": n_trials,
        "h1_verified_count": c1,
        "chain12_verified_count": c12,
        "chain123_verified_count": c123,
        "chain123_finished_count": c123_fin,
        "chain12_verified_rate": round(c12 / n_trials, 4),
        "chain123_verified_rate": round(c123 / n_trials, 4),
        "verified_chain_retention_12": round(c12 / c1, 4) if c1 > 0 else None,
        "verified_chain_retention_23": round(c123 / c12, 4) if c12 > 0 else None,
        "verified_chain_finish_retention": round(c123_fin / c123, 4) if c123 > 0 else None,
    }


def _chain_from_condition_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    """Derive exact chain retention counts from verified_pattern_counts + all_verified_finish_rate."""
    n_trials = int(m["num_trials"])
    pats = m.get("verified_pattern_counts", {})
    c1 = sum(int(pats.get(p, 0)) for p in ("100", "101", "110", "111"))
    c12 = sum(int(pats.get(p, 0)) for p in ("110", "111"))
    c123 = int(pats.get("111", 0))
    c123_fin = int(round(float(m["all_verified_finish_rate"]) * n_trials))
    return {
        "num_trials": n_trials,
        "h1_verified_count": c1,
        "chain12_verified_count": c12,
        "chain123_verified_count": c123,
        "chain123_finished_count": c123_fin,
        "chain12_verified_rate": round(c12 / n_trials, 4) if n_trials > 0 else None,
        "chain123_verified_rate": round(c123 / n_trials, 4) if n_trials > 0 else None,
        "verified_chain_retention_12": round(c12 / c1, 4) if c1 > 0 else None,
        "verified_chain_retention_23": round(c123 / c12, 4) if c12 > 0 else None,
        "verified_chain_finish_retention": round(c123_fin / c123, 4) if c123 > 0 else None,
    }


def aggregate_chain_retention_metrics(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool exact numerator/denominator chain counts across layouts or seeds."""
    n_total = sum(int(x["chain_retention"]["num_trials"]) for x in items)
    c1 = sum(int(x["chain_retention"]["h1_verified_count"]) for x in items)
    c12 = sum(int(x["chain_retention"]["chain12_verified_count"]) for x in items)
    c123 = sum(int(x["chain_retention"]["chain123_verified_count"]) for x in items)
    c123_fin = sum(int(x["chain_retention"]["chain123_finished_count"]) for x in items)
    return {
        "num_trials": n_total,
        "h1_verified_count": c1,
        "chain12_verified_count": c12,
        "chain123_verified_count": c123,
        "chain123_finished_count": c123_fin,
        "chain12_verified_rate": round(c12 / n_total, 4) if n_total > 0 else None,
        "chain123_verified_rate": round(c123 / n_total, 4) if n_total > 0 else None,
        "verified_chain_retention_12": round(c12 / c1, 4) if c1 > 0 else None,
        "verified_chain_retention_23": round(c123 / c12, 4) if c12 > 0 else None,
        "verified_chain_finish_retention": round(c123_fin / c123, 4) if c123 > 0 else None,
    }


def _run_condition_with_chain(
    env: HurdleEnv,
    policy: Any,
    positions: List[float],
    max_steps: int,
    seed: int,
) -> Dict[str, Any]:
    m = _run_multi3_condition_with_transitions(env, policy, positions, max_steps, seed=seed)
    m["chain_retention"] = _chain_from_condition_metrics(m)
    return m


def _check_gate_d1(pooled_metrics: Dict[str, Any]) -> bool:
    ph = pooled_metrics.get("per_hurdle_metrics", [])
    h1_ver = ph[0].get("verified_given_reached") if len(ph) > 0 else None
    p_h2c_h1v = pooled_metrics.get("conditional_transitions", {}).get("p_h2_contact_given_h1_verified")
    if h1_ver is None or p_h2c_h1v is None:
        return False
    return (
        float(pooled_metrics["goal_success_rate"]) >= 0.45
        and float(pooled_metrics["all_verified_finish_rate"]) >= 0.15
        and float(h1_ver) >= 0.60
        and float(p_h2c_h1v) <= 0.35
        and float(pooled_metrics["physical_fall_rate"]) <= 0.05
        and float(pooled_metrics["any_bypass_episode_rate"]) <= 0.02
    )


def run_mode_d0(args: argparse.Namespace, base_cfg: Dict[str, Any], device: str) -> None:
    ckpt_path = args.p1_checkpoint
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"P1 checkpoint not found: {ckpt_path}")

    env, t_cfg = _make_78_env(base_cfg, args.num_envs, device, "diag_v7d_d0")
    sha256 = _sha256_file(ckpt_path)
    print(f"[v7d-d0] Evaluating P1_V7A_3361 ({os.path.basename(ckpt_path)}, sha={sha256[:12]}, seed={args.seed})...")

    runner = OnPolicyRunner(env, copy.deepcopy(t_cfg), log_dir=None, device=device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=device)

    layout_results: Dict[str, Dict[str, Any]] = {}
    layout_list: List[Dict[str, Any]] = []
    for lid, grp, pos in D0_LAYOUTS:
        m = _run_condition_with_chain(env, policy, pos, args.max_steps, seed=args.seed)
        m["layout_id"] = lid
        m["group"] = grp
        layout_results[lid] = m
        layout_list.append(m)

    goals = [m["goal_success_rate"] for m in layout_list]
    all_vers = [m["all_verified_finish_rate"] for m in layout_list]
    falls = [m["physical_fall_rate"] for m in layout_list]
    bypasses = [m["any_bypass_episode_rate"] for m in layout_list]

    report = {
        "diagnostic": "v7d_p1_seed24200_6layouts",
        "label": "P1_V7A_3361",
        "checkpoint": os.path.basename(ckpt_path),
        "checkpoint_path": ckpt_path,
        "sha256": sha256,
        "num_obs": 78,
        "hurdle_target_switch": "geometric_pass",
        "seed": args.seed,
        "num_trials_per_layout": args.num_envs,
        "max_steps": args.max_steps,
        "summary": {
            "mean_goal": round(sum(goals) / len(goals), 4),
            "min_goal": round(min(goals), 4),
            "mean_all_ver": round(sum(all_vers) / len(all_vers), 4),
            "mean_fall": round(sum(falls) / len(falls), 4),
            "mean_bypass": round(sum(bypasses) / len(bypasses), 4),
        },
        "conditional_transitions": _aggregate_transitions(layout_list),
        "chain_retention": aggregate_chain_retention_metrics(layout_list),
        "layouts": layout_results,
    }

    out_path = args.output_json or "reports/audit_logs/diagnose_v7d_p1_seed24200.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)

    print(f"\n### Phase D-D0: P1_V7A_3361 6-Layout Diagnostic (seed={args.seed}, N={args.num_envs}/layout)")
    print("| layout | group | goal | all_ver | c12 | c123 | ret12 | ret23 | P(H2c|H1v) | fall | byp |")
    print("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lid, grp, _pos in D0_LAYOUTS:
        m = layout_results[lid]
        ch = m["chain_retention"]
        tr = m["conditional_transitions"]
        print(
            f"| {lid} | {grp} | {m['goal_success_rate']:.2f} | {m['all_verified_finish_rate']:.2f} | "
            f"{_fmt(ch['chain12_verified_rate'])} | {_fmt(ch['chain123_verified_rate'])} | "
            f"{_fmt(ch['verified_chain_retention_12'])} | {_fmt(ch['verified_chain_retention_23'])} | "
            f"{_fmt(tr['p_h2_contact_given_h1_verified'])} | {m['physical_fall_rate']:.2f} | {m['any_bypass_episode_rate']:.2f} |"
        )


def run_mode_compare(args: argparse.Namespace, base_cfg: Dict[str, Any], device: str) -> None:
    env, t_cfg = _make_78_env(base_cfg, args.num_envs, device, "diag_v7d_compare")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    cands: List[Tuple[str, str, str, str, str]] = []
    parent_ckpt = args.parent_checkpoint or args.p1_checkpoint
    if parent_ckpt and os.path.isfile(parent_ckpt):
        cands.append(("parent", "P1_V7A_parent", parent_ckpt, args.config_d0, os.path.dirname(parent_ckpt)))
    for it, p in _list_numeric_ckpts(args.d0_dir):
        cands.append(("d0", f"V7-D0_{it}", p, args.config_d0, args.d0_dir or os.path.dirname(p)))
    for it, p in _list_numeric_ckpts(args.d1_dir):
        cands.append(("d1", f"V7-D1_{it}", p, args.config_d1, args.d1_dir or os.path.dirname(p)))

    evaluations: List[Dict[str, Any]] = []
    for group, label, ckpt_path, cfg_path, run_dir in cands:
        print(f"[v7d-compare] Evaluating {label} ({os.path.basename(ckpt_path)}) across seeds={seeds}...")
        runner = OnPolicyRunner(env, copy.deepcopy(t_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)

        per_seed: Dict[str, Dict[str, Any]] = {}
        seed_list: List[Dict[str, Any]] = []
        for sd in seeds:
            m = _run_condition_with_chain(env, policy, G05_POSITIONS, args.max_steps, seed=sd)
            per_seed[str(sd)] = m
            seed_list.append(m)

        pooled = _aggregate_multi_seed_metrics(seed_list)
        pooled["chain_retention"] = aggregate_chain_retention_metrics(seed_list)
        gate_d1 = _check_gate_d1(pooled)
        evaluations.append(
            {
                "group": group,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "sha256": _sha256_file(ckpt_path),
                "config": cfg_path,
                "run_dir": run_dir,
                "gate_d1_pass": gate_d1,
                "metrics": pooled,
                "per_seed": per_seed,
            }
        )
        del runner, policy

    # 1. official_selected: Gate D-1 pass -> max (all_ver, goal); else fallback to P1 parent
    gate_pass_all = [e for e in evaluations if e["gate_d1_pass"]]
    if gate_pass_all:
        gate_pass_all.sort(
            key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]),
            reverse=True,
        )
        official = gate_pass_all[0]
        official_reason = "gate_d1_pass_max_all_ver_then_goal"
        gate_d1_passed = True
    else:
        parents = [e for e in evaluations if e["group"] == "parent"]
        official = parents[0] if parents else evaluations[0]
        official_reason = "fallback_to_P1_parent"
        gate_d1_passed = False

    # 2. best_experimental_candidate: strictly non-parent (D0 / D1 only)
    exp_cands = [e for e in evaluations if e["group"] in ("d0", "d1")]
    safe_exp = [
        e
        for e in exp_cands
        if e["metrics"]["physical_fall_rate"] <= 0.05 and e["metrics"]["any_bypass_episode_rate"] <= 0.02
    ]
    pool_exp = safe_exp if safe_exp else exp_cands
    exp_gate = [e for e in pool_exp if e["gate_d1_pass"]]
    if exp_gate:
        exp_gate.sort(
            key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]),
            reverse=True,
        )
        best_exp = exp_gate[0]
        best_exp_reason = "exp_gate_d1_pass_max_all_ver_then_goal"
    else:
        exp_v12 = [e for e in pool_exp if e["metrics"]["all_verified_finish_rate"] >= 0.12]
        if exp_v12:
            exp_v12.sort(
                key=lambda e: (e["metrics"]["goal_success_rate"], e["metrics"]["all_verified_finish_rate"]),
                reverse=True,
            )
            best_exp = exp_v12[0]
            best_exp_reason = "exp_safe_all_ver_ge_012_max_goal"
        elif pool_exp:
            pool_exp.sort(
                key=lambda e: (e["metrics"]["goal_success_rate"], e["metrics"]["all_verified_finish_rate"]),
                reverse=True,
            )
            best_exp = pool_exp[0]
            best_exp_reason = "exp_safe_max_goal"
        else:
            best_exp = official
            best_exp_reason = "no_experimental_candidates"

    def _summarize_choice(e: Dict[str, Any], reason: str) -> Dict[str, Any]:
        return {
            "group": e["group"],
            "label": e["label"],
            "checkpoint": e["checkpoint"],
            "checkpoint_path": e["checkpoint_path"],
            "sha256": e["sha256"],
            "config": e["config"],
            "run_dir": e["run_dir"],
            "gate_d1_pass": e["gate_d1_pass"],
            "selection_reason": reason,
            "goal_success_rate": e["metrics"]["goal_success_rate"],
            "all_verified_finish_rate": e["metrics"]["all_verified_finish_rate"],
            "physical_fall_rate": e["metrics"]["physical_fall_rate"],
            "any_bypass_episode_rate": e["metrics"]["any_bypass_episode_rate"],
        }

    report = {
        "diagnostic": "v7d_d0_vs_d1_comparison",
        "num_obs": 78,
        "hurdle_target_switch": "geometric_pass",
        "layout": G05_POSITIONS,
        "seeds": seeds,
        "num_trials_per_seed": args.num_envs,
        "max_steps": args.max_steps,
        "gate_d1_criteria": {
            "min_goal_success_rate": 0.45,
            "min_all_verified_finish_rate": 0.15,
            "min_h1_verified_given_reached": 0.60,
            "max_p_h2_contact_given_h1_verified": 0.35,
            "max_physical_fall_rate": 0.05,
            "max_any_bypass_episode_rate": 0.02,
        },
        "gate_d1_passed": gate_d1_passed,
        "official_selected": _summarize_choice(official, official_reason),
        "best_experimental_candidate": _summarize_choice(best_exp, best_exp_reason),
        "best_experimental_checkpoint": best_exp["checkpoint"],
        "best_experimental_checkpoint_path": best_exp["checkpoint_path"],
        "best_experimental_config": best_exp["config"],
        "best_experimental_group": best_exp["group"],
        "best_experimental_run_dir": best_exp["run_dir"],
        "evaluations": evaluations,
    }

    out_path = args.output_json or "reports/audit_logs/diagnose_v7d_comparison.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)

    print(f"\n### Phase V7-D Comparison (G05={G05_POSITIONS}, seeds={seeds}, N={args.num_envs}/seed)")
    print(
        "| group | label | goal | all_ver | H1 c/v | H2 c/v | H3 c/v | "
        "c12 | c123 | ret12 | ret23 | P(H2c|H1v) | fall | byp | GateD1 |"
    )
    print("|:---|:---|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for e in evaluations:
        m = e["metrics"]
        ph = m["per_hurdle_metrics"]
        tr = m["conditional_transitions"]
        ch = m["chain_retention"]
        print(
            f"| {e['group']} | {e['label']} | {m['goal_success_rate']:.4f} | {m['all_verified_finish_rate']:.4f} | "
            f"{_fmt(ph[0]['clean_given_reached'])}/{_fmt(ph[0]['verified_given_reached'])} | "
            f"{_fmt(ph[1]['clean_given_reached'])}/{_fmt(ph[1]['verified_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])}/{_fmt(ph[2]['verified_given_reached'])} | "
            f"{_fmt(ch['chain12_verified_rate'])} | {_fmt(ch['chain123_verified_rate'])} | "
            f"{_fmt(ch['verified_chain_retention_12'])} | {_fmt(ch['verified_chain_retention_23'])} | "
            f"{_fmt(tr['p_h2_contact_given_h1_verified'])} | {m['physical_fall_rate']:.4f} | "
            f"{m['any_bypass_episode_rate']:.4f} | {'PASS' if e['gate_d1_pass'] else 'no'} |"
        )
    print(f"\n**official_selected**: {official['label']} ({official['checkpoint']}) [{official_reason}]")
    print(f"**best_experimental_candidate**: {best_exp['label']} ({best_exp['checkpoint']}) [{best_exp_reason}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2C V7-D diagnostic suite (d0 / compare).")
    parser.add_argument("--mode", type=str, required=True, choices=["d0", "compare"])
    parser.add_argument("--config-d0", type=str, default="configs/stage2c_v7d0_explicit_p1_control_0100.yaml")
    parser.add_argument("--config-d1", type=str, default="configs/stage2c_v7d1_explicit_p1_protect_0100.yaml")
    parser.add_argument("--p1-checkpoint", type=str, default=DEFAULT_P1_CKPT)
    parser.add_argument("--parent-checkpoint", type=str, default=None)
    parser.add_argument("--d0-dir", type=str, default=None)
    parser.add_argument("--d1-dir", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--seed", type=int, default=24200)
    parser.add_argument("--seeds", type=str, default="24100,24200")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config_d0, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    if args.mode == "d0":
        run_mode_d0(args, base_cfg, device)
    else:
        run_mode_compare(args, base_cfg, device)


if __name__ == "__main__":
    main()
