"""Phase V7-E diagnostic suite:
- --mode d0      : Recover V7-D1_3375 & V7-D1_3385 12-layout generalization (seed=19200)
                   and P0_V7A2_3361 6-layout 2nd seed (seed=24200).
- --mode compare : Compare D1_3385 parent vs E0 (78-dim) vs E1 (fixed 84-dim) on G05 (seeds=[25100, 25200]),
                   9 in-dist layouts (I01..I09) for final +25 iter E0 vs E1, and variable-layout obs ablation
                   (I01, I09, G09, seed=25100) with O0_full84 / O1_mask_new6 / O6_mask_spacing / O7_flip_spacing.
- --mode layouts : Evaluate best_experimental_candidate on 12 standard layouts + 3 short-spacing extrap layouts
                   (S01, S02, S03) at seed=19200.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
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
from scripts.diagnose_v7_c_suite import (  # noqa: E402
    D0_LAYOUTS,
    DEFAULT_P0_CKPT,
    G05_POSITIONS,
    _aggregate_multi_seed_metrics,
    _aggregate_transitions,
    _fmt,
    _list_numeric_ckpts,
    _sha256_file,
    _write_json_lf,
)
from scripts.diagnose_v7_d_suite import (  # noqa: E402
    _run_condition_with_chain,
    aggregate_chain_retention_metrics,
)
from scripts.train import build_rsl_rl_cfg  # noqa: E402


IN_DIST_9_LAYOUTS: List[Tuple[str, str, List[float]]] = [
    ("I01", "in_dist", [5.0, 8.45, 11.90]),
    ("I02", "in_dist", [5.0, 8.45, 11.95]),
    ("I03", "in_dist", [5.0, 8.45, 12.00]),
    ("I04", "in_dist", [5.0, 8.50, 11.95]),
    ("I05", "in_dist", [5.0, 8.50, 12.00]),
    ("I06", "in_dist", [5.0, 8.50, 12.05]),
    ("I07", "in_dist", [5.0, 8.55, 12.00]),
    ("I08", "in_dist", [5.0, 8.55, 12.05]),
    ("I09", "in_dist", [5.0, 8.55, 12.10]),
]

EXTRAP_3_LAYOUTS: List[Tuple[str, str, List[float]]] = [
    ("G06", "extrap", [5.0, 8.50, 12.10]),
    ("G08", "extrap", [5.0, 8.60, 12.10]),
    ("G09", "extrap", [5.0, 8.60, 12.20]),
]

SHORT_EXTRAP_3_LAYOUTS: List[Tuple[str, str, List[float]]] = [
    ("S01", "short_extrap", [5.0, 8.40, 11.80]),
    ("S02", "short_extrap", [5.0, 8.40, 11.90]),
    ("S03", "short_extrap", [5.0, 8.50, 11.90]),
]

STANDARD_12_LAYOUTS = IN_DIST_9_LAYOUTS + EXTRAP_3_LAYOUTS

ABLATION_LAYOUTS: List[Tuple[str, List[float]]] = [
    ("I01", [5.0, 8.45, 11.90]),
    ("I09", [5.0, 8.55, 12.10]),
    ("G09", [5.0, 8.60, 12.20]),
]

DEFAULT_D1_3375_CKPT = (
    "/content/drive/MyDrive/PAI2_Hurdles/runs/"
    "stage2c_v7d1_explicit_p1_protect_0100_20261221_080404/model_3375.pt"
)
DEFAULT_D1_3385_CKPT = (
    "/content/drive/MyDrive/PAI2_Hurdles/runs/"
    "stage2c_v7d1_explicit_p1_protect_0100_20261221_080404/model_3385.pt"
)


def apply_obs_ablation_transform(obs: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply Phase84 observation ablation transform without mutating the input tensor."""
    out = obs.clone()
    if mode == "O0_full84":
        return out
    if out.shape[-1] < 84:
        raise ValueError(f"Ablation mode '{mode}' requires 84-dim obs, got {tuple(out.shape)}")
    if mode == "O1_mask_new6":
        out[..., 78:84] = 0.0
        return out
    if mode == "O6_mask_spacing":
        out[..., 78] = 0.0
        return out
    if mode == "O7_flip_spacing":
        out[..., 78] = -out[..., 78]
        return out
    raise ValueError(f"Unsupported observation ablation mode: {mode}")


def _make_ablated_policy(policy: Any, mode: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if mode == "O0_full84":
        return policy

    def _wrapped(obs: torch.Tensor) -> torch.Tensor:
        return policy(apply_obs_ablation_transform(obs, mode))

    return _wrapped


def _make_env_for_obs(base_cfg: Dict[str, Any], num_obs: int, num_envs: int, device: str, run_tag: str) -> Tuple[HurdleEnv, Dict[str, Any]]:
    c = copy.deepcopy(base_cfg)
    c["track"]["hurdle_positions"] = list(G05_POSITIONS)
    c["track"]["hurdle_height_m"] = 0.10
    c["env"]["hurdle_x_jitter_m"] = 0.0
    c["env"]["nominal_position_probability"] = 0.0
    c.setdefault("observations", {})["num_obs"] = int(num_obs)
    c["observations"]["hurdle_target_switch"] = "geometric_pass"
    env_obj = HurdleEnv(
        cfg=c,
        num_envs=num_envs,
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


def _summarize_layout_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not items:
        return {}
    goals = [float(x["goal_success_rate"]) for x in items]
    all_vers = [float(x["all_verified_finish_rate"]) for x in items]
    v_given_g = [float(x["verified_given_goal"]) for x in items if x.get("verified_given_goal") is not None]
    return {
        "mean_goal_rate": round(sum(goals) / len(goals), 4),
        "min_goal_rate": round(min(goals), 4),
        "mean_all_verified_rate": round(sum(all_vers) / len(all_vers), 4),
        "min_all_verified_rate": round(min(all_vers), 4),
        "mean_verified_given_goal": round(sum(v_given_g) / len(v_given_g), 4) if v_given_g else None,
        "chain_retention": aggregate_chain_retention_metrics(items),
        "conditional_transitions": _aggregate_transitions(items),
    }


def _check_gate_e1(pooled_metrics: Dict[str, Any]) -> bool:
    ph = pooled_metrics.get("per_hurdle_metrics", [])
    if len(ph) < 3:
        return False
    h1v = ph[0].get("verified_given_reached")
    h2c = ph[1].get("clean_given_reached")
    h3c = ph[2].get("clean_given_reached")
    if h1v is None or h2c is None or h3c is None:
        return False
    return (
        float(pooled_metrics["goal_success_rate"]) >= 0.60
        and float(pooled_metrics["all_verified_finish_rate"]) >= 0.20
        and float(h1v) >= 0.60
        and float(h2c) >= 0.75
        and float(h3c) >= 0.70
        and float(pooled_metrics["physical_fall_rate"]) <= 0.03
        and float(pooled_metrics["any_bypass_episode_rate"]) <= 0.02
    )


def run_mode_d0(args: argparse.Namespace, cfg_e0: Dict[str, Any], device: str) -> None:
    env78, tcfg78 = _make_env_for_obs(cfg_e0, 78, args.num_envs, device, "diag_v7e_d0")

    # 1. V7-D1_3375 & V7-D1_3385 12-layout generalization (seed=19200)
    d1_models: Dict[str, Any] = {}
    for label, ckpt_path in [("V7-D1_3375", args.d1_3375_checkpoint), ("V7-D1_3385", args.d1_3385_checkpoint)]:
        if not ckpt_path or not os.path.isfile(ckpt_path):
            print(f"[v7e-d0] Skipping {label} (not found: {ckpt_path})")
            continue
        sha = _sha256_file(ckpt_path)
        print(f"[v7e-d0] Evaluating {label} on 12 layouts (seed=19200, sha={str(sha)[:12]})...")
        runner = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)

        lay_dict: Dict[str, Any] = {}
        in_items: List[Dict[str, Any]] = []
        ex_items: List[Dict[str, Any]] = []
        for lid, grp, pos in STANDARD_12_LAYOUTS:
            m = _run_condition_with_chain(env78, policy, pos, args.max_steps, seed=19200)
            m["layout_id"] = lid
            m["group"] = grp
            lay_dict[lid] = m
            (in_items if grp == "in_dist" else ex_items).append(m)

        in_s = _summarize_layout_group(in_items)
        ex_s = _summarize_layout_group(ex_items)
        d1_models[label] = {
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_path": ckpt_path,
            "sha256": sha,
            "summary": {
                "in_dist_mean_goal_rate": in_s["mean_goal_rate"],
                "in_dist_min_goal_rate": in_s["min_goal_rate"],
                "in_dist_mean_all_verified_rate": in_s["mean_all_verified_rate"],
                "in_dist_min_all_verified_rate": in_s["min_all_verified_rate"],
                "in_dist_mean_verified_given_goal": in_s["mean_verified_given_goal"],
                "extrap_mean_goal_rate": ex_s["mean_goal_rate"],
                "extrap_min_goal_rate": ex_s["min_goal_rate"],
                "extrap_mean_all_verified_rate": ex_s["mean_all_verified_rate"],
            },
            "in_dist_chain_retention": in_s["chain_retention"],
            "layouts": lay_dict,
        }
        del runner, policy

    d1_out = args.d0_d1_output_json or "reports/audit_logs/diagnose_v7e_d0_d1_layouts_19200.json"
    _write_json_lf(
        d1_out,
        {
            "diagnostic": "v7e_d0_d1_3375_3385_12layouts",
            "seed": 19200,
            "num_trials_per_layout": args.num_envs,
            "models": d1_models,
        },
        args.audit_inbox_dir,
    )

    # 2. P0_V7A2_3361 6-layout 2nd seed (seed=24200)
    if args.p0_checkpoint and os.path.isfile(args.p0_checkpoint):
        sha0 = _sha256_file(args.p0_checkpoint)
        print(f"[v7e-d0] Evaluating P0_V7A2_3361 on 6 layouts (seed=24200, sha={str(sha0)[:12]})...")
        runner = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        runner.load(args.p0_checkpoint)
        policy = runner.get_inference_policy(device=device)

        p0_layouts: Dict[str, Any] = {}
        p0_list: List[Dict[str, Any]] = []
        for lid, grp, pos in D0_LAYOUTS:
            m = _run_condition_with_chain(env78, policy, pos, args.max_steps, seed=24200)
            m["layout_id"] = lid
            m["group"] = grp
            p0_layouts[lid] = m
            p0_list.append(m)

        goals = [m["goal_success_rate"] for m in p0_list]
        all_vers = [m["all_verified_finish_rate"] for m in p0_list]
        falls = [m["physical_fall_rate"] for m in p0_list]
        byp = [m["any_bypass_episode_rate"] for m in p0_list]
        p0_report = {
            "diagnostic": "v7e_d0_p0_seed24200_6layouts",
            "label": "P0_V7A2_3361",
            "checkpoint": os.path.basename(args.p0_checkpoint),
            "checkpoint_path": args.p0_checkpoint,
            "sha256": sha0,
            "seed": 24200,
            "num_trials_per_layout": args.num_envs,
            "summary": {
                "mean_goal": round(sum(goals) / len(goals), 4),
                "min_goal": round(min(goals), 4),
                "mean_all_ver": round(sum(all_vers) / len(all_vers), 4),
                "mean_fall": round(sum(falls) / len(falls), 4),
                "mean_bypass": round(sum(byp) / len(byp), 4),
            },
            "conditional_transitions": _aggregate_transitions(p0_list),
            "chain_retention": aggregate_chain_retention_metrics(p0_list),
            "layouts": p0_layouts,
        }
        p0_out = args.d0_p0_output_json or "reports/audit_logs/diagnose_v7e_d0_p0_seed24200.json"
        _write_json_lf(p0_out, p0_report, args.audit_inbox_dir)
        del runner, policy


def _eval_9_in_dist_2seed(
    env: HurdleEnv,
    policy: Any,
    seeds: List[int],
    max_steps: int,
) -> Dict[str, Any]:
    per_layout: Dict[str, Any] = {}
    all_seed_items: List[Dict[str, Any]] = []
    for lid, grp, pos in IN_DIST_9_LAYOUTS:
        s_items: List[Dict[str, Any]] = []
        for sd in seeds:
            m = _run_condition_with_chain(env, policy, pos, max_steps, seed=sd)
            s_items.append(m)
            all_seed_items.append(m)
        pooled = _aggregate_multi_seed_metrics(s_items)
        pooled["chain_retention"] = aggregate_chain_retention_metrics(s_items)
        pooled["layout_id"] = lid
        pooled["group"] = grp
        per_layout[lid] = pooled

    goals = [per_layout[lid]["goal_success_rate"] for lid, _, _ in IN_DIST_9_LAYOUTS]
    all_vers = [per_layout[lid]["all_verified_finish_rate"] for lid, _, _ in IN_DIST_9_LAYOUTS]
    falls = [per_layout[lid]["physical_fall_rate"] for lid, _, _ in IN_DIST_9_LAYOUTS]
    return {
        "summary": {
            "mean_goal": round(sum(goals) / len(goals), 4),
            "min_goal": round(min(goals), 4),
            "mean_all_ver": round(sum(all_vers) / len(all_vers), 4),
            "min_all_ver": round(min(all_vers), 4),
            "mean_fall": round(sum(falls) / len(falls), 4),
            "i01_goal": per_layout["I01"]["goal_success_rate"],
            "i01_all_ver": per_layout["I01"]["all_verified_finish_rate"],
        },
        "chain_retention": aggregate_chain_retention_metrics(all_seed_items),
        "conditional_transitions": _aggregate_transitions(all_seed_items),
        "layouts": per_layout,
    }


def run_mode_compare(args: argparse.Namespace, cfg_e0: Dict[str, Any], cfg_e1: Dict[str, Any], device: str) -> None:
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    evaluations: List[Dict[str, Any]] = []

    # --- Scene 1: 78-dim (Parent D1_3385 + E0 checkpoints + E0 final 9-layout) ---
    env78, tcfg78 = _make_env_for_obs(cfg_e0, 78, args.num_envs, device, "diag_v7e_78")
    cands_78: List[Tuple[str, str, str, str]] = []
    parent_ckpt = args.parent_checkpoint or args.d1_3385_checkpoint
    if parent_ckpt and os.path.isfile(parent_ckpt):
        cands_78.append(("parent", "D1_3385_parent", parent_ckpt, os.path.dirname(parent_ckpt)))
    e0_ckpts = _list_numeric_ckpts(args.e0_dir)
    for it, p in e0_ckpts:
        cands_78.append(("e0", f"V7-E0_{it}", p, args.e0_dir or os.path.dirname(p)))

    for group, label, ckpt_path, run_dir in cands_78:
        print(f"[v7e-compare] Evaluating {label} (78-dim, G05, seeds={seeds})...")
        runner = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        per_seed = {}
        seed_list = []
        for sd in seeds:
            m = _run_condition_with_chain(env78, policy, G05_POSITIONS, args.max_steps, seed=sd)
            per_seed[str(sd)] = m
            seed_list.append(m)
        pooled = _aggregate_multi_seed_metrics(seed_list)
        pooled["chain_retention"] = aggregate_chain_retention_metrics(seed_list)
        evaluations.append(
            {
                "group": group,
                "num_obs": 78,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "sha256": _sha256_file(ckpt_path),
                "config": args.config_e0,
                "run_dir": run_dir,
                "gate_e1_pass": _check_gate_e1(pooled),
                "metrics": pooled,
                "per_seed": per_seed,
            }
        )
        del runner, policy

    e0_final_9lay: Optional[Dict[str, Any]] = None
    if e0_ckpts:
        e0_fin_it, e0_fin_p = e0_ckpts[-1]
        print(f"[v7e-compare] Evaluating E0 final (model_{e0_fin_it}.pt) on 9 in-dist layouts (seeds={seeds})...")
        runner = OnPolicyRunner(env78, copy.deepcopy(tcfg78), log_dir=None, device=device)
        runner.load(e0_fin_p)
        policy = runner.get_inference_policy(device=device)
        e0_final_9lay = _eval_9_in_dist_2seed(env78, policy, seeds, args.max_steps)
        e0_final_9lay["checkpoint"] = os.path.basename(e0_fin_p)
        del runner, policy

    del env78
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Scene 2: 84-dim (E1 checkpoints + E1 final 9-layout + E1 variable-layout ablation) ---
    e1_ckpts = _list_numeric_ckpts(args.e1_dir)
    e1_final_9lay: Optional[Dict[str, Any]] = None
    e1_ablation: Optional[Dict[str, Any]] = None
    if e1_ckpts:
        env84, tcfg84 = _make_env_for_obs(cfg_e1, 84, args.num_envs, device, "diag_v7e_84")
        e1_evals: List[Dict[str, Any]] = []
        for it, p in e1_ckpts:
            label = f"V7-E1_{it}"
            print(f"[v7e-compare] Evaluating {label} (84-dim, G05, seeds={seeds})...")
            runner = OnPolicyRunner(env84, copy.deepcopy(tcfg84), log_dir=None, device=device)
            runner.load(p)
            policy = runner.get_inference_policy(device=device)
            per_seed = {}
            seed_list = []
            for sd in seeds:
                m = _run_condition_with_chain(env84, policy, G05_POSITIONS, args.max_steps, seed=sd)
                per_seed[str(sd)] = m
                seed_list.append(m)
            pooled = _aggregate_multi_seed_metrics(seed_list)
            pooled["chain_retention"] = aggregate_chain_retention_metrics(seed_list)
            ev = {
                "group": "e1",
                "num_obs": 84,
                "label": label,
                "checkpoint": os.path.basename(p),
                "checkpoint_path": p,
                "sha256": _sha256_file(p),
                "config": args.config_e1,
                "run_dir": args.e1_dir or os.path.dirname(p),
                "gate_e1_pass": _check_gate_e1(pooled),
                "metrics": pooled,
                "per_seed": per_seed,
            }
            evaluations.append(ev)
            e1_evals.append(ev)
            del runner, policy

        # E1 final (+25 iter) 9-layout evaluation
        e1_fin_it, e1_fin_p = e1_ckpts[-1]
        print(f"[v7e-compare] Evaluating E1 final (model_{e1_fin_it}.pt) on 9 in-dist layouts (seeds={seeds})...")
        runner = OnPolicyRunner(env84, copy.deepcopy(tcfg84), log_dir=None, device=device)
        runner.load(e1_fin_p)
        policy = runner.get_inference_policy(device=device)
        e1_final_9lay = _eval_9_in_dist_2seed(env84, policy, seeds, args.max_steps)
        e1_final_9lay["checkpoint"] = os.path.basename(e1_fin_p)
        del runner, policy

        # Pick best E1 candidate for variable-layout observation ablation (I01, I09, G09, seed=25100)
        e1_gate = [e for e in e1_evals if e["gate_e1_pass"]]
        if e1_gate:
            e1_gate.sort(key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]), reverse=True)
            best_e1 = e1_gate[0]
        else:
            e1_safe = [
                e
                for e in e1_evals
                if e["metrics"]["physical_fall_rate"] <= 0.03 and e["metrics"]["any_bypass_episode_rate"] <= 0.02
            ]
            pool = e1_safe if e1_safe else e1_evals
            pool.sort(key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]), reverse=True)
            best_e1 = pool[0]

        print(f"[v7e-compare] Running variable-layout obs ablation on {best_e1['label']} (I01, I09, G09, seed={seeds[0]})...")
        runner = OnPolicyRunner(env84, copy.deepcopy(tcfg84), log_dir=None, device=device)
        runner.load(best_e1["checkpoint_path"])
        base_pol = runner.get_inference_policy(device=device)
        abl_modes = ["O0_full84", "O1_mask_new6", "O6_mask_spacing", "O7_flip_spacing"]
        abl_results: Dict[str, Dict[str, Any]] = {}
        for lid, pos in ABLATION_LAYOUTS:
            abl_results[lid] = {}
            for mode in abl_modes:
                mpol = _make_ablated_policy(base_pol, mode)
                abl_results[lid][mode] = _run_condition_with_chain(env84, mpol, pos, args.max_steps, seed=seeds[0])
        e1_ablation = {
            "label": best_e1["label"],
            "checkpoint": best_e1["checkpoint"],
            "checkpoint_path": best_e1["checkpoint_path"],
            "seed": seeds[0],
            "results": abl_results,
        }
        del runner, base_pol, env84

    # 9-layout head-to-head summary (P26-03, P26-04, Gate E-2)
    nine_layout_comparison: Optional[Dict[str, Any]] = None
    if e0_final_9lay and e1_final_9lay:
        s0 = e0_final_9lay["summary"]
        s1 = e1_final_9lay["summary"]
        delta_i01_goal = round(s1["i01_goal"] - s0["i01_goal"], 4)
        delta_mean_all_ver = round(s1["mean_all_ver"] - s0["mean_all_ver"], 4)
        delta_mean_goal = round(s1["mean_goal"] - s0["mean_goal"], 4)
        nine_layout_comparison = {
            "E0_final": e0_final_9lay,
            "E1_final": e1_final_9lay,
            "delta_E1_minus_E0": {
                "i01_goal": delta_i01_goal,
                "mean_goal": delta_mean_goal,
                "mean_all_ver": delta_mean_all_ver,
            },
            "gate_e2_pass": (delta_i01_goal >= 0.05) or (delta_mean_all_ver >= 0.03),
        }

    # Model selection: official_selected (Gate E-1) vs best_experimental_candidate (strictly non-parent)
    gate_pass_all = [e for e in evaluations if e["gate_e1_pass"]]
    if gate_pass_all:
        gate_pass_all.sort(
            key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]),
            reverse=True,
        )
        official = gate_pass_all[0]
        official_reason = "gate_e1_pass_max_all_ver_then_goal"
        gate_e1_passed = True
    else:
        parents = [e for e in evaluations if e["group"] == "parent"]
        official = parents[0] if parents else evaluations[0]
        official_reason = "fallback_to_D1_3385_parent"
        gate_e1_passed = False

    exp_cands = [e for e in evaluations if e["group"] in ("e0", "e1")]
    safe_exp = [
        e
        for e in exp_cands
        if e["metrics"]["physical_fall_rate"] <= 0.03 and e["metrics"]["any_bypass_episode_rate"] <= 0.02
    ]
    pool_exp = safe_exp if safe_exp else exp_cands
    exp_gate = [e for e in pool_exp if e["gate_e1_pass"]]
    if exp_gate:
        exp_gate.sort(
            key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]),
            reverse=True,
        )
        best_exp = exp_gate[0]
        best_exp_reason = "exp_gate_e1_pass_max_all_ver_then_goal"
    else:
        exp_v15 = [e for e in pool_exp if e["metrics"]["all_verified_finish_rate"] >= 0.15]
        if exp_v15:
            exp_v15.sort(
                key=lambda e: (e["metrics"]["goal_success_rate"], e["metrics"]["all_verified_finish_rate"]),
                reverse=True,
            )
            best_exp = exp_v15[0]
            best_exp_reason = "exp_safe_all_ver_ge_015_max_goal"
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

    def _summ(e: Dict[str, Any], reason: str) -> Dict[str, Any]:
        return {
            "group": e["group"],
            "num_obs": e["num_obs"],
            "label": e["label"],
            "checkpoint": e["checkpoint"],
            "checkpoint_path": e["checkpoint_path"],
            "sha256": e["sha256"],
            "config": e["config"],
            "run_dir": e["run_dir"],
            "gate_e1_pass": e["gate_e1_pass"],
            "selection_reason": reason,
            "goal_success_rate": e["metrics"]["goal_success_rate"],
            "all_verified_finish_rate": e["metrics"]["all_verified_finish_rate"],
            "physical_fall_rate": e["metrics"]["physical_fall_rate"],
            "any_bypass_episode_rate": e["metrics"]["any_bypass_episode_rate"],
        }

    report = {
        "diagnostic": "v7e_e0_vs_e1_comparison",
        "layout": G05_POSITIONS,
        "seeds": seeds,
        "num_trials_per_seed": args.num_envs,
        "max_steps": args.max_steps,
        "gate_e1_criteria": {
            "min_goal_success_rate": 0.60,
            "min_all_verified_finish_rate": 0.20,
            "min_h1_verified_given_reached": 0.60,
            "min_h2_clean_given_reached": 0.75,
            "min_h3_clean_given_reached": 0.70,
            "max_physical_fall_rate": 0.03,
            "max_any_bypass_episode_rate": 0.02,
        },
        "gate_e1_passed": gate_e1_passed,
        "official_selected": _summ(official, official_reason),
        "best_experimental_candidate": _summ(best_exp, best_exp_reason),
        "best_experimental_checkpoint": best_exp["checkpoint"],
        "best_experimental_checkpoint_path": best_exp["checkpoint_path"],
        "best_experimental_config": best_exp["config"],
        "best_experimental_group": best_exp["group"],
        "best_experimental_run_dir": best_exp["run_dir"],
        "nine_layout_final_comparison": nine_layout_comparison,
        "E1_variable_layout_ablation": e1_ablation,
        "evaluations": evaluations,
    }

    out_path = args.output_json or "reports/audit_logs/diagnose_v7e_comparison.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)

    print(f"\n### Phase V7-E Comparison (G05={G05_POSITIONS}, seeds={seeds}, N={args.num_envs}/seed)")
    print("| group | obs | label | goal | all_ver | H1 c/v | H2 c/v | H3 c/v | c12 | c123 | ret12 | ret23 | P(H2c|H1v) | fall | GateE1 |")
    print("|:---|---:|:---|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|:---:|")
    for e in evaluations:
        m = e["metrics"]
        ph = m["per_hurdle_metrics"]
        tr = m["conditional_transitions"]
        ch = m["chain_retention"]
        print(
            f"| {e['group']} | {e['num_obs']} | {e['label']} | {m['goal_success_rate']:.4f} | {m['all_verified_finish_rate']:.4f} | "
            f"{_fmt(ph[0]['clean_given_reached'])}/{_fmt(ph[0]['verified_given_reached'])} | "
            f"{_fmt(ph[1]['clean_given_reached'])}/{_fmt(ph[1]['verified_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])}/{_fmt(ph[2]['verified_given_reached'])} | "
            f"{_fmt(ch['chain12_verified_rate'])} | {_fmt(ch['chain123_verified_rate'])} | "
            f"{_fmt(ch['verified_chain_retention_12'])} | {_fmt(ch['verified_chain_retention_23'])} | "
            f"{_fmt(tr['p_h2_contact_given_h1_verified'])} | {m['physical_fall_rate']:.4f} | "
            f"{'PASS' if e['gate_e1_pass'] else 'no'} |"
        )
    print(f"\n**official_selected**: {official['label']} ({official['checkpoint']}) [{official_reason}]")
    print(f"**best_experimental_candidate**: {best_exp['label']} ({best_exp['checkpoint']}) [{best_exp_reason}]")


def run_mode_layouts(args: argparse.Namespace, device: str) -> None:
    if not args.config or not os.path.isfile(args.config):
        raise FileNotFoundError(f"Config not found for layouts mode: {args.config}")
    if not args.checkpoint or not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found for layouts mode: {args.checkpoint}")
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    num_obs = int(cfg.get("observations", {}).get("num_obs", 78))
    env, tcfg = _make_env_for_obs(cfg, num_obs, args.num_envs, device, "diag_v7e_layouts")

    runner = OnPolicyRunner(env, copy.deepcopy(tcfg), log_dir=None, device=device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=device)

    all_defs = STANDARD_12_LAYOUTS + SHORT_EXTRAP_3_LAYOUTS
    layouts_out: Dict[str, Any] = {}
    in_items, ex_items, short_items = [], [], []
    for lid, grp, pos in all_defs:
        m = _run_condition_with_chain(env, policy, pos, args.max_steps, seed=args.seed)
        m["layout_id"] = lid
        m["group"] = grp
        layouts_out[lid] = m
        if grp == "in_dist":
            in_items.append(m)
        elif grp == "extrap":
            ex_items.append(m)
        else:
            short_items.append(m)

    in_s = _summarize_layout_group(in_items)
    ex_s = _summarize_layout_group(ex_items)
    sh_s = _summarize_layout_group(short_items)

    report = {
        "diagnostic": "v7e_12_plus_3_short_layouts",
        "checkpoint": os.path.basename(args.checkpoint),
        "checkpoint_path": args.checkpoint,
        "sha256": _sha256_file(args.checkpoint),
        "config": args.config,
        "num_obs": num_obs,
        "hurdle_target_switch": "geometric_pass",
        "seed": args.seed,
        "num_trials_per_layout": args.num_envs,
        "summary": {
            "in_dist_mean_goal_rate": in_s["mean_goal_rate"],
            "in_dist_min_goal_rate": in_s["min_goal_rate"],
            "in_dist_mean_all_verified_rate": in_s["mean_all_verified_rate"],
            "in_dist_min_all_verified_rate": in_s["min_all_verified_rate"],
            "in_dist_mean_verified_given_goal": in_s["mean_verified_given_goal"],
            "extrap_mean_goal_rate": ex_s["mean_goal_rate"],
            "extrap_min_goal_rate": ex_s["min_goal_rate"],
            "extrap_mean_all_verified_rate": ex_s["mean_all_verified_rate"],
            "short_extrap_mean_goal_rate": sh_s["mean_goal_rate"],
            "short_extrap_min_goal_rate": sh_s["min_goal_rate"],
            "short_extrap_mean_all_verified_rate": sh_s["mean_all_verified_rate"],
        },
        "layouts": layouts_out,
    }
    out_path = args.output_json or "reports/audit_logs/diagnose_v7e_layouts_19200.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)
    print(f"[v7e-layouts] Saved 12+3 layout diagnostic to {out_path} | summary={report['summary']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2C V7-E diagnostic suite (d0 / compare / layouts).")
    parser.add_argument("--mode", type=str, required=True, choices=["d0", "compare", "layouts"])
    parser.add_argument("--config-e0", type=str, default="configs/stage2c_v7e0_d1_3385_phase78_0100.yaml")
    parser.add_argument("--config-e1", type=str, default="configs/stage2c_v7e1_d1_3385_phase84_0100.yaml")
    parser.add_argument("--config", type=str, default=None, help="Config YAML for --mode layouts.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for --mode layouts.")
    parser.add_argument("--d1-3375-checkpoint", type=str, default=DEFAULT_D1_3375_CKPT)
    parser.add_argument("--d1-3385-checkpoint", type=str, default=DEFAULT_D1_3385_CKPT)
    parser.add_argument("--p0-checkpoint", type=str, default=DEFAULT_P0_CKPT)
    parser.add_argument("--parent-checkpoint", type=str, default=None)
    parser.add_argument("--e0-dir", type=str, default=None)
    parser.add_argument("--e1-dir", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--seed", type=int, default=19200)
    parser.add_argument("--seeds", type=str, default="25100,25200")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--d0-d1-output-json", type=str, default="reports/audit_logs/diagnose_v7e_d0_d1_layouts_19200.json")
    parser.add_argument("--d0-p0-output-json", type=str, default="reports/audit_logs/diagnose_v7e_d0_p0_seed24200.json")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    if args.mode == "layouts":
        run_mode_layouts(args, device)
        return

    with open(args.config_e0, "r", encoding="utf-8") as f:
        cfg_e0 = yaml.safe_load(f)
    if args.mode == "d0":
        run_mode_d0(args, cfg_e0, device)
    else:
        with open(args.config_e1, "r", encoding="utf-8") as f:
            cfg_e1 = yaml.safe_load(f)
        run_mode_compare(args, cfg_e0, cfg_e1, device)


if __name__ == "__main__":
    main()
