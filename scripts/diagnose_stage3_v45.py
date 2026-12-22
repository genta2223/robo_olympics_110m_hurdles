"""Stage 3A-v4.5 Diagnostic: V45-D0 Cross-Compare, Counterfactual 5-Action Oracle, and 110m/10-Hurdle Preview."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.expert_router import AutonomousExpertRouter, _sha256_file  # noqa: E402
from scripts.diagnose_stage3_v3 import (  # noqa: E402
    CONTACT_BACKEND_META,
    _atomic_write_json,
)
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.diagnose_stage3_v43 import build_router_from_preset, is_verified_ovo  # noqa: E402
from scripts.diagnose_stage3_v44 import (  # noqa: E402
    _make_mixed3_cfg,
    evaluate_v44_condition,
)
from scripts.evaluate_110m import evaluate_110m_course, record_110m_hud_video  # noqa: E402

V45_D0_SEEDS = (42100, 42200)
V45_ORACLE_L3C_SEEDS = (41700, 41800)
V45_ORACLE_MAIN_SEEDS = (42300, 42400)
V45_X110_SEED = 43000

ORACLE_RETURN_DX_M: Tuple[float, ...] = (1.20, 1.40, 1.60, 1.80, 2.00)

V45_D0_ROUTER_PRESETS: List[Dict[str, Any]] = [
    {
        "name": "T0_180_012",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 1.80,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    },
    {
        "name": "T4_200_012",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 2.00,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    },
]

R03_CRUISE_PRESET: Dict[str, Any] = {
    "name": "R03_cruise_200_012_rec020",
    "jump_to_limbo_commit_dx_m": 1.80,
    "jump_to_limbo_blend_time_s": 0.12,
    "limbo_to_jump_commit_dx_m": 2.00,
    "limbo_to_jump_blend_time_s": 0.12,
    "immediate_return_to_jump": False,
    "cruise_recovery_enabled": True,
    "long_gap_threshold_m": 4.0,
    "recovery_blend_time_s": 0.20,
}

X110_HEIGHTS_A: List[float] = [0.10, 0.46] * 5  # 10 hurdles alternating Red 10cm / Blue 46cm
X110_HEIGHTS_B: List[float] = [0.10, 0.42] * 5  # 10 hurdles alternating Red 10cm / Blue 42cm


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_oracle_metrics(
    ovo_mat: np.ndarray,
    fast_ovo_mat: np.ndarray,
    fall_mat: np.ndarray,
    action_labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute exact counterfactual Oracle upper bounds from (N x A) episode-action boolean matrices."""
    y_ovo = np.asarray(ovo_mat, dtype=bool)
    y_fast = np.asarray(fast_ovo_mat, dtype=bool)
    y_fall = np.asarray(fall_mat, dtype=bool)
    if y_ovo.ndim != 2 or y_fast.shape != y_ovo.shape or y_fall.shape != y_ovo.shape:
        raise ValueError(f"Oracle matrices must have identical 2D shape; got {y_ovo.shape}, {y_fast.shape}, {y_fall.shape}")
    n_ep, n_act = y_ovo.shape
    if len(action_labels) != n_act:
        raise ValueError(f"action_labels length ({len(action_labels)}) != num_actions ({n_act})")

    y_safe = y_ovo & (~y_fall)
    per_action_ovo = np.mean(y_ovo, axis=0)
    per_action_fast = np.mean(y_fast, axis=0)
    per_action_safe = np.mean(y_safe, axis=0)
    per_action_fall = np.mean(y_fall, axis=0)

    best_idx = int(np.argmax(per_action_ovo))
    best_fast_idx = int(np.argmax(per_action_fast))
    best_safe_idx = int(np.argmax(per_action_safe))

    fixed_best = float(per_action_ovo[best_idx])
    oracle_ovo = float(np.mean(np.any(y_ovo, axis=1)))
    gain = oracle_ovo - fixed_best

    fixed_best_fast = float(per_action_fast[best_fast_idx])
    oracle_fast_ovo = float(np.mean(np.any(y_fast, axis=1)))
    gain_fast = oracle_fast_ovo - fixed_best_fast

    fixed_best_safe = float(per_action_safe[best_safe_idx])
    oracle_safe_ovo = float(np.mean(np.any(y_safe, axis=1)))
    gain_safe = oracle_safe_ovo - fixed_best_safe

    per_action_summary: Dict[str, Dict[str, float]] = {}
    for a_idx, lbl in enumerate(action_labels):
        per_action_summary[str(lbl)] = {
            "ovo": round(float(per_action_ovo[a_idx]), 4),
            "fast_ovo": round(float(per_action_fast[a_idx]), 4),
            "safe_ovo": round(float(per_action_safe[a_idx]), 4),
            "fall": round(float(per_action_fall[a_idx]), 4),
        }

    return {
        "num_episodes": int(n_ep),
        "num_actions": int(n_act),
        "action_labels": [str(x) for x in action_labels],
        "fixed_best_action": str(action_labels[best_idx]),
        "fixed_best": round(fixed_best, 4),
        "oracle_ovo": round(oracle_ovo, 4),
        "gain": round(gain, 4),
        "fixed_best_fast_action": str(action_labels[best_fast_idx]),
        "fixed_best_fast_ovo": round(fixed_best_fast, 4),
        "oracle_fast_ovo": round(oracle_fast_ovo, 4),
        "gain_fast_ovo": round(gain_fast, 4),
        "fixed_best_safe_action": str(action_labels[best_safe_idx]),
        "fixed_best_safe_ovo": round(fixed_best_safe, 4),
        "oracle_safe_ovo": round(oracle_safe_ovo, 4),
        "gain_safe_ovo": round(gain_safe, 4),
        "per_action": per_action_summary,
    }


def _rollout_mixed3_episode_outcomes(
    env: Any,
    router: AutonomousExpertRouter,
    heights_m: Sequence[float],
    num_episodes: int,
    actual_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one deterministic paired seed rollout on 3-hurdle mixed course and return per-episode (ovo, fast_ovo, fall)."""
    _seed_all(int(actual_seed))
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    router.reset(num_envs=int(env.num_envs))

    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    k = min(int(num_episodes), n_envs)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    fall_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_v4_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_bar_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_post_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    entry_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)
    cross_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)

    max_steps = int(env.max_episode_length) + 5
    for _ in range(max_steps):
        if bool(finished[:k].all().item()):
            break
        with torch.no_grad():
            actions = router.act(obs)
        obs, _, dones, extras = env.step(actions)
        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            goal_flags |= just_done & env.finished_buf
            fall_flags |= just_done & (step_tr == 2)
            over_m = torch.where(just_done.unsqueeze(1), env.hurdle_over_cleared, over_m)
            under_v4_m = torch.where(
                just_done.unsqueeze(1),
                getattr(env, "hurdle_under_v4_local_cleared", env.hurdle_under_cleared),
                under_v4_m,
            )
            phys_bar_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_bar_contact, phys_bar_m)
            phys_post_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_post_contact, phys_post_m)
            e_cnt = env.hurdle_entry_vx_cnt
            c_cnt = env.hurdle_cross_vx_cnt
            e_vx = torch.where(
                e_cnt > 0,
                env.hurdle_entry_vx_sum / torch.clamp(e_cnt.to(dtype=torch.float32), min=1.0),
                torch.full_like(env.hurdle_entry_vx_sum, float("nan")),
            )
            c_vx = torch.where(
                c_cnt > 0,
                env.hurdle_cross_vx_sum / torch.clamp(c_cnt.to(dtype=torch.float32), min=1.0),
                torch.full_like(env.hurdle_cross_vx_sum, float("nan")),
            )
            entry_vx_m = torch.where(just_done.unsqueeze(1), e_vx, entry_vx_m)
            cross_vx_m = torch.where(just_done.unsqueeze(1), c_vx, cross_vx_m)
            finished |= just_done
            done_ids = torch.nonzero(just_done, as_tuple=False).squeeze(-1)
            router.reset(env_ids=done_ids)

    if not bool(finished[:k].all().item()):
        raise RuntimeError(f"Oracle rollout ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

    g_np = goal_flags[:k].detach().cpu().numpy()
    f_np = fall_flags[:k].detach().cpu().numpy()
    over_np = over_m[:k].detach().cpu().numpy()
    under_np = under_v4_m[:k].detach().cpu().numpy()
    bar_np = phys_bar_m[:k].detach().cpu().numpy()
    post_np = phys_post_m[:k].detach().cpu().numpy()
    evx_np = entry_vx_m[:k].detach().cpu().numpy()
    cvx_np = cross_vx_m[:k].detach().cpu().numpy()

    ovo_mask = is_verified_ovo(g_np, over_np, under_np, bar_np, post_np)
    valid_spd = np.isfinite(evx_np[:, 1]) & np.isfinite(cvx_np[:, 1]) & (evx_np[:, 1] >= 1.30)
    ret_1 = np.where(valid_spd, cvx_np[:, 1] / np.maximum(evx_np[:, 1], 1e-6), 0.0)
    fast_ovo_mask = ovo_mask & valid_spd & (cvx_np[:, 1] >= 1.40) & (ret_1 >= 0.90)
    return ovo_mask.astype(bool), fast_ovo_mask.astype(bool), f_np.astype(bool)


def run_oracle_for_model(
    env: Any,
    jump_fn: Callable[[torch.Tensor], torch.Tensor],
    limbo_fn: Callable[[torch.Tensor], torch.Tensor],
    seeds: Sequence[int],
    num_episodes: int,
    device: str,
    heights_m: Sequence[float] = (0.10, 0.42, 0.10),
    return_dx_list: Sequence[float] = ORACLE_RETURN_DX_M,
) -> Dict[str, Any]:
    """Evaluate counterfactual 5-action return-distance Oracle across paired seeds."""
    action_labels = [f"dx_{dx:.2f}" for dx in return_dx_list]
    by_seed: Dict[str, Any] = {}
    all_ovo: List[np.ndarray] = []
    all_fast: List[np.ndarray] = []
    all_fall: List[np.ndarray] = []

    for sd in seeds:
        ovo_cols: List[np.ndarray] = []
        fast_cols: List[np.ndarray] = []
        fall_cols: List[np.ndarray] = []
        for dx_val in return_dx_list:
            preset = {
                "name": f"oracle_dx_{dx_val:.2f}",
                "jump_to_limbo_commit_dx_m": 1.80,
                "jump_to_limbo_blend_time_s": 0.12,
                "limbo_to_jump_commit_dx_m": float(dx_val),
                "limbo_to_jump_blend_time_s": 0.12,
                "immediate_return_to_jump": False,
            }
            router = build_router_from_preset(jump_fn, limbo_fn, preset, int(num_episodes), device)
            ovo_vec, fast_vec, fall_vec = _rollout_mixed3_episode_outcomes(
                env, router, heights_m=heights_m, num_episodes=num_episodes, actual_seed=int(sd)
            )
            ovo_cols.append(ovo_vec)
            fast_cols.append(fast_vec)
            fall_cols.append(fall_vec)

        ovo_mat = np.stack(ovo_cols, axis=1)
        fast_mat = np.stack(fast_cols, axis=1)
        fall_mat = np.stack(fall_cols, axis=1)
        all_ovo.append(ovo_mat)
        all_fast.append(fast_mat)
        all_fall.append(fall_mat)
        by_seed[str(sd)] = compute_oracle_metrics(ovo_mat, fast_mat, fall_mat, action_labels)

    pooled = compute_oracle_metrics(
        np.concatenate(all_ovo, axis=0),
        np.concatenate(all_fast, axis=0),
        np.concatenate(all_fall, axis=0),
        action_labels,
    )
    return {
        "heights_m": [round(float(h), 3) for h in heights_m],
        "actual_seeds": [int(s) for s in seeds],
        "return_dx_candidates_m": [round(float(x), 2) for x in return_dx_list],
        "pooled": pooled,
        "by_seed": by_seed,
    }


def _copy_to_inbox(paths: Sequence[str], inbox_dir: Optional[str]) -> None:
    if not inbox_dir:
        return
    os.makedirs(inbox_dir, exist_ok=True)
    for p in paths:
        if p and os.path.isfile(p):
            shutil.copy2(p, os.path.join(inbox_dir, os.path.basename(p)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v4.5 D0 Cross-Compare, Oracle, and 110m Preview.")
    parser.add_argument("--mode", choices=["d0_and_oracle", "x110_preview"], required=True)
    parser.add_argument("--config", type=str, default="configs/stage3a_v45_x110.yaml")
    parser.add_argument("--jump-checkpoint", type=str, required=True)
    parser.add_argument("--limbo-719-checkpoint", type=str, default=None)
    parser.add_argument("--limbo-l4c-best-checkpoint", type=str, default=None)
    parser.add_argument("--limbo-l5c-785-checkpoint", type=str, required=True)
    parser.add_argument("--limbo-l5c-790-checkpoint", type=str, default=None)
    parser.add_argument("--limbo-l5v-best-checkpoint", type=str, default=None)
    parser.add_argument("--d0-json", type=str, default=None)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--output-d0-json", type=str, default="reports/audit_logs/diagnose_stage3a_v45_d0.json")
    parser.add_argument("--output-oracle-json", type=str, default="reports/audit_logs/diagnose_stage3a_v45_oracle.json")
    parser.add_argument("--output-x110-json", type=str, default="reports/audit_logs/diagnose_stage3a_v45_x110.json")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--flat-episodes", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not os.path.isfile(args.jump_checkpoint):
        raise FileNotFoundError(f"Jump checkpoint not found: {args.jump_checkpoint}")
    if not os.path.isfile(args.limbo_l5c_785_checkpoint):
        raise FileNotFoundError(f"L5C_785 checkpoint not found: {args.limbo_l5c_785_checkpoint}")

    os.makedirs(args.run_dir, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    ckpt_registry: Dict[str, str] = {"L5C_785": args.limbo_l5c_785_checkpoint}
    for name, path in (
        ("L3C_719", args.limbo_719_checkpoint),
        ("L4C_best", args.limbo_l4c_best_checkpoint),
        ("L5C_790", args.limbo_l5c_790_checkpoint),
        ("L5V_best", args.limbo_l5v_best_checkpoint),
    ):
        if path and os.path.isfile(path):
            ckpt_registry[name] = path

    if args.mode == "d0_and_oracle":
        mixed_cfg = _make_mixed3_cfg(cfg, heights=[0.10, 0.42, 0.10], num_envs=int(args.num_episodes))
        mixed_env = HurdleEnv(
            cfg=mixed_cfg,
            device=device,
            show_viewer=False,
            add_camera=False,
            auto_reset=False,
            randomize_reset=True,
        )
        jump_fn, _ = load_v4_policy(args.jump_checkpoint, cfg, 92, mixed_env.num_actions, device)

        limbo_fns: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
        for cname, cpath in ckpt_registry.items():
            lfn, _ = load_v4_policy(cpath, cfg, 96, mixed_env.num_actions, device)
            limbo_fns[cname] = lfn

        # 1. V45-D0 Cross-Comparison: 5 candidates x (T0_180_012, T4_200_012) x ([0.10,0.42,0.10], [0.10,0.46,0.10])
        d0_results: Dict[str, Any] = {}
        best_d0_name = "L5C_785"
        best_d0_preset = V45_D0_ROUTER_PRESETS[0]["name"]
        best_d0_score: Tuple[float, float] = (-1.0, -1.0)

        for cname in ("L3C_719", "L4C_best", "L5C_785", "L5C_790", "L5V_best"):
            if cname not in limbo_fns:
                continue
            lfn = limbo_fns[cname]
            cpath = ckpt_registry[cname]
            by_preset: Dict[str, Any] = {}
            for preset in V45_D0_ROUTER_PRESETS:
                pname = preset["name"]
                router = build_router_from_preset(jump_fn, lfn, preset, int(args.num_episodes), device)
                m42_rows = [
                    evaluate_v44_condition(
                        mixed_env, router, [0.10, 0.42, 0.10], args.num_episodes, actual_seed=sd, router_obj=router
                    )
                    for sd in V45_D0_SEEDS
                ]
                m46_rows = [
                    evaluate_v44_condition(
                        mixed_env, router, [0.10, 0.46, 0.10], args.num_episodes, actual_seed=sd, router_obj=router
                    )
                    for sd in V45_D0_SEEDS
                ]
                mean_m42_ovo = float(np.mean([r["over_under_over_finish_rate"] for r in m42_rows]))
                mean_m42_fast = float(np.mean([r["fast_ovo_finish_rate"] for r in m42_rows]))
                mean_m46_ovo = float(np.mean([r["over_under_over_finish_rate"] for r in m46_rows]))
                mean_m46_fast = float(np.mean([r["fast_ovo_finish_rate"] for r in m46_rows]))
                print(
                    f"[V45-D0:{cname} x {pname}] m42 OVO={mean_m42_ovo:.3f} (fast={mean_m42_fast:.3f}) | "
                    f"m46 OVO={mean_m46_ovo:.3f} (fast={mean_m46_fast:.3f})",
                    flush=True,
                )
                by_preset[pname] = {
                    "preset": preset,
                    "mixed_010_042_010_by_seed": m42_rows,
                    "mixed_010_046_010_by_seed": m46_rows,
                    "mean_m42_ovo": round(mean_m42_ovo, 4),
                    "mean_m42_fast_ovo": round(mean_m42_fast, 4),
                    "mean_m46_ovo": round(mean_m46_ovo, 4),
                    "mean_m46_fast_ovo": round(mean_m46_fast, 4),
                }
                # B37-02 fix: select best candidate across BOTH T0 and T4 presets (not T4-only)
                sc = (mean_m42_ovo, mean_m42_fast)
                if sc > best_d0_score:
                    best_d0_score = sc
                    best_d0_name = cname
                    best_d0_preset = pname

            d0_results[cname] = {
                "checkpoint": os.path.basename(cpath),
                "checkpoint_sha256": _sha256_file(cpath),
                "by_preset": by_preset,
            }

        d0_report = {
            "mode": "v45_d0_cross_compare",
            "run_id": args.run_id,
            **CONTACT_BACKEND_META,
            "actual_seeds": list(V45_D0_SEEDS),
            "num_episodes_per_seed": int(args.num_episodes),
            "router_presets": V45_D0_ROUTER_PRESETS,
            "best_d0_candidate": best_d0_name,
            "best_d0_preset": best_d0_preset,
            "results": d0_results,
        }
        _atomic_write_json(args.output_d0_json, d0_report)
        _copy_to_inbox([args.output_d0_json], args.audit_inbox_dir)
        print(f"[V45-D0] Best candidate across T0/T4 on m42: {best_d0_name} x {best_d0_preset}", flush=True)

        # 2. V45-Oracle: Counterfactual 5-action return-distance upper bound
        oracle_results: Dict[str, Any] = {}
        oracle_plan: List[Tuple[str, Tuple[int, ...]]] = [
            ("L3C_719", V45_ORACLE_L3C_SEEDS),
            ("L4C_best", V45_ORACLE_MAIN_SEEDS),
            ("L5C_785", V45_ORACLE_MAIN_SEEDS),
            ("L5C_790", V45_ORACLE_MAIN_SEEDS),
        ]
        for cname, seeds in oracle_plan:
            if cname not in limbo_fns:
                continue
            ores = run_oracle_for_model(
                mixed_env,
                jump_fn,
                limbo_fns[cname],
                seeds=seeds,
                num_episodes=int(args.num_episodes),
                device=device,
                heights_m=(0.10, 0.42, 0.10),
                return_dx_list=ORACLE_RETURN_DX_M,
            )
            p = ores["pooled"]
            print(
                f"[V45-ORACLE:{cname}] fixed_best={p['fixed_best']:.3f} ({p['fixed_best_action']}) | "
                f"oracle_ovo={p['oracle_ovo']:.3f} (gain=+{p['gain']:.3f}) | "
                f"oracle_fast={p['oracle_fast_ovo']:.3f} (gain=+{p['gain_fast_ovo']:.3f}) | "
                f"oracle_safe={p['oracle_safe_ovo']:.3f}",
                flush=True,
            )
            oracle_results[cname] = {
                "checkpoint": os.path.basename(ckpt_registry[cname]),
                "checkpoint_sha256": _sha256_file(ckpt_registry[cname]),
                **ores,
            }

        oracle_report = {
            "mode": "v45_counterfactual_oracle",
            "run_id": args.run_id,
            **CONTACT_BACKEND_META,
            "return_dx_candidates_m": list(ORACLE_RETURN_DX_M),
            "blend_time_s": 0.12,
            "num_episodes_per_seed": int(args.num_episodes),
            "models": oracle_results,
        }
        _atomic_write_json(args.output_oracle_json, oracle_report)
        _copy_to_inbox([args.output_oracle_json], args.audit_inbox_dir)
        del mixed_env
        return

    # Mode: x110_preview
    best_d0_name: Optional[str] = None
    if args.d0_json and os.path.isfile(args.d0_json):
        with open(args.d0_json, "r", encoding="utf-8") as f:
            d0_data = json.load(f)
        best_d0_name = d0_data.get("best_d0_candidate")
        print(f"[V45-X110] Loaded best_d0_candidate from D0 JSON: {best_d0_name}", flush=True)

    eval_models: List[str] = ["L5C_785"]
    if best_d0_name and best_d0_name in ckpt_registry and best_d0_name not in eval_models:
        eval_models.append(best_d0_name)

    # 1. X110-FLAT (0 hurdles, 110m cruise & lateral drift check, N=20)
    flat_cfg = copy.deepcopy(cfg)
    flat_cfg["env"]["num_envs"] = int(args.flat_episodes)
    flat_cfg["track"]["hurdle_positions"] = []
    flat_cfg["env"]["adaptive_height"]["enabled"] = False
    flat_env = HurdleEnv(
        cfg=flat_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
    )
    jump_fn, _ = load_v4_policy(args.jump_checkpoint, cfg, 92, flat_env.num_actions, device)
    limbo_785_fn, _ = load_v4_policy(args.limbo_l5c_785_checkpoint, cfg, 96, flat_env.num_actions, device)

    router_flat = build_router_from_preset(jump_fn, limbo_785_fn, R03_CRUISE_PRESET, int(args.flat_episodes), device)
    eq_report = router_flat.verify_gate_equivalence(
        device=device, jump_ckpt_path=args.jump_checkpoint, limbo_ckpt_path=args.limbo_l5c_785_checkpoint
    )
    eq_path = os.path.join(args.run_dir, "stage3a_v45_transfer_equivalence.json")
    _atomic_write_json(eq_path, eq_report)

    x110_flat = evaluate_110m_course(
        flat_env, router_flat, heights_m=[], num_episodes=int(args.flat_episodes), actual_seed=V45_X110_SEED, router_obj=router_flat
    )
    print(
        f"[V45-X110-FLAT] goal={x110_flat['goal_rate']:.3f} mean_dist={x110_flat['mean_distance_m']:.1f}m "
        f"race_t={x110_flat['race_time_s']['mean']}s mean_|y|={x110_flat['mean_abs_lateral_error_m']}m",
        flush=True,
    )
    del flat_env

    # 2. X110-A (Red 10cm / Blue 46cm x 10) & X110-B (Red 10cm / Blue 42cm x 10)
    h10_cfg = copy.deepcopy(cfg)
    h10_cfg["env"]["num_envs"] = int(args.num_episodes)
    h10_env = HurdleEnv(
        cfg=h10_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
    )

    model_x110_results: Dict[str, Any] = {}
    limbo_fn_cache: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"L5C_785": limbo_785_fn}
    for mname in eval_models:
        if mname not in limbo_fn_cache:
            lfn, _ = load_v4_policy(ckpt_registry[mname], cfg, 96, h10_env.num_actions, device)
            limbo_fn_cache[mname] = lfn
        router_10 = build_router_from_preset(jump_fn, limbo_fn_cache[mname], R03_CRUISE_PRESET, int(args.num_episodes), device)
        res_a = evaluate_110m_course(
            h10_env, router_10, heights_m=X110_HEIGHTS_A, num_episodes=int(args.num_episodes), actual_seed=V45_X110_SEED, router_obj=router_10
        )
        res_b = evaluate_110m_course(
            h10_env, router_10, heights_m=X110_HEIGHTS_B, num_episodes=int(args.num_episodes), actual_seed=V45_X110_SEED, router_obj=router_10
        )
        print(
            f"[V45-X110:{mname}] X110-A goal={res_a['goal_rate']:.3f} all_ok={res_a['all_correct_finish_rate']:.3f} "
            f"cleared={res_a['mean_hurdles_cleared']:.2f}/10 dist={res_a['mean_distance_m']:.1f}m race_t={res_a['race_time_s']['mean']}s | "
            f"X110-B goal={res_b['goal_rate']:.3f} all_ok={res_b['all_correct_finish_rate']:.3f} "
            f"cleared={res_b['mean_hurdles_cleared']:.2f}/10 dist={res_b['mean_distance_m']:.1f}m",
            flush=True,
        )
        model_x110_results[mname] = {
            "checkpoint": os.path.basename(ckpt_registry[mname]),
            "checkpoint_sha256": _sha256_file(ckpt_registry[mname]),
            "x110_a_010_046": res_a,
            "x110_b_010_042": res_b,
        }

    del h10_env

    # Pick recording model: prefer highest X110-A all_correct_finish_rate (tie-break mean_distance_m)
    rec_model_name = max(
        eval_models,
        key=lambda m: (
            model_x110_results[m]["x110_a_010_046"]["all_correct_finish_rate"],
            model_x110_results[m]["x110_a_010_046"]["mean_distance_m"],
        ),
    )
    router_rec = build_router_from_preset(jump_fn, limbo_fn_cache[rec_model_name], R03_CRUISE_PRESET, 1, device)

    # Save pending JSON before recording
    x110_report: Dict[str, Any] = {
        "mode": "v45_x110_preview",
        "run_id": args.run_id,
        **CONTACT_BACKEND_META,
        "actual_seed": V45_X110_SEED,
        "router_preset": R03_CRUISE_PRESET,
        "router_equivalence": eq_report,
        "best_d0_candidate": best_d0_name,
        "recorded_model": rec_model_name,
        "x110_flat": x110_flat,
        "models": model_x110_results,
        "recording_status": "pending",
        "video_110m_metadata": None,
    }
    _atomic_write_json(args.output_x110_json, x110_report)

    summary_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v45_x110")),
        "selected_limbo": rec_model_name,
        "best_d0_candidate": best_d0_name,
        "router_preset": R03_CRUISE_PRESET,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "x110_flat": x110_flat,
        "x110_primary": model_x110_results[rec_model_name],
        "video_110m_metadata": None,
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    _copy_to_inbox([args.output_x110_json, summary_path, eq_path], args.audit_inbox_dir)

    # 3. Streaming 110m HUD Video Recording (X110-A primary)
    mp4_110_path = os.path.join(args.run_dir, f"{args.run_id}_eval_110m.mp4")
    kf_110_path = os.path.join(args.run_dir, f"{args.run_id}_keyframes_110m.png")
    video_110_meta = record_110m_hud_video(
        cfg=cfg,
        router=router_rec,
        heights_m=X110_HEIGHTS_A,
        mp4_path=mp4_110_path,
        keyframes_path=kf_110_path,
        run_id=args.run_id,
        device=device,
        seed_base=43500,
        max_attempts=10,
        stream_write=True,
    )

    # Backward-compatible aliases (eval.mp4 & keyframes.png)
    mp4_compat_path = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")
    kf_compat_path = os.path.join(args.run_dir, f"{args.run_id}_keyframes.png")
    shutil.copy2(mp4_110_path, mp4_compat_path)
    if os.path.isfile(kf_110_path):
        shutil.copy2(kf_110_path, kf_compat_path)

    x110_report["recording_status"] = "complete"
    x110_report["video_110m_metadata"] = video_110_meta
    _atomic_write_json(args.output_x110_json, x110_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_110m_metadata"] = video_110_meta
    summary_payload["video_metadata"] = video_110_meta
    _atomic_write_json(summary_path, summary_payload)

    _copy_to_inbox(
        [
            args.output_x110_json,
            summary_path,
            eq_path,
            mp4_110_path,
            kf_110_path,
            mp4_compat_path,
            kf_compat_path,
        ],
        args.audit_inbox_dir,
    )
    print(
        f"[V45-X110] Done! recorded_model={rec_model_name} finished={video_110_meta['finished']} "
        f"all_correct={video_110_meta['all_correct_finish']} final_x={video_110_meta['final_x_m']}m "
        f"race_t={video_110_meta['race_time_s']}s frames={video_110_meta['num_frames']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
