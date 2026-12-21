"""Phase V7-C diagnostic suite:
- --mode d0      : Phase C-D0 parent selection (P0_V7A2_3361 vs P1_V7A_3361 vs P2_V7A_best)
                   on 6 layouts (I01, I05, I09, G06, G08, G09), seed=24100, N=100, 78-dim geometric_pass.
- --mode compare : Phase C0 (control) vs C1 (std=0.25) 2-seed paired comparison on G05 [5.0, 8.5, 12.0],
                   seeds=[24100, 24200], N=100, with conditional H1->H2 transition analysis and Gate C-1 selection.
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
from scripts.train import build_rsl_rl_cfg  # noqa: E402


G05_POSITIONS = [5.0, 8.5, 12.0]

D0_LAYOUTS: List[Tuple[str, str, List[float]]] = [
    ("I01", "in_dist", [5.0, 8.45, 11.90]),
    ("I05", "in_dist", [5.0, 8.50, 12.00]),
    ("I09", "in_dist", [5.0, 8.55, 12.10]),
    ("G06", "extrap", [5.0, 8.50, 12.10]),
    ("G08", "extrap", [5.0, 8.60, 12.10]),
    ("G09", "extrap", [5.0, 8.60, 12.20]),
]

DEFAULT_P0_CKPT = (
    "/content/drive/MyDrive/PAI2_Hurdles/runs/"
    "stage2c_v7a2_geometric_spacing_0100_20261220_161508/model_3361.pt"
)
DEFAULT_P1_CKPT = (
    "/content/drive/MyDrive/PAI2_Hurdles/runs/"
    "stage2c_v7a_spacing_0100_20261220_152121/model_3361.pt"
)
DEFAULT_P2_CKPT = (
    "/content/drive/MyDrive/PAI2_Hurdles/runs/"
    "stage2c_v7a_spacing_0100_20261220_152121/model_best.pt"
)


def _sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _write_json_lf(path: str, payload: Dict[str, Any], audit_inbox_dir: Optional[str] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    if audit_inbox_dir:
        os.makedirs(audit_inbox_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(audit_inbox_dir, os.path.basename(path)))


def _run_multi3_condition_with_transitions(
    env: HurdleEnv,
    policy: Any,
    positions: List[float],
    max_steps: int,
    seed: int = 24100,
) -> Dict[str, Any]:
    """Run one 100-env paired-seed 3-hurdle condition with deterministic policy + H1->H2 transition stats."""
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

    # Conditional H1 -> H2 transition counts & probabilities
    h1_ver = snap_h_verified[:, 0]
    h1_clean_nonver = snap_h_clean[:, 0] & (~snap_h_verified[:, 0])
    h2_contact = snap_h_contact[:, 1]
    h2_reached = snap_h_reached[:, 1]
    h2_ver = snap_h_verified[:, 1]
    h2_clean = snap_h_clean[:, 1]

    n_h1_ver = int(h1_ver.sum().item())
    n_h2_contact_h1_ver = int((h1_ver & h2_contact).sum().item())
    n_h1_cnv = int(h1_clean_nonver.sum().item())
    n_h2_contact_h1_cnv = int((h1_clean_nonver & h2_contact).sum().item())
    n_h1_ver_h2_reach = int((h1_ver & h2_reached).sum().item())
    n_h2_ver_h1_ver_h2_reach = int((h1_ver & h2_reached & h2_ver).sum().item())
    n_h2_clean_h1_ver_h2_reach = int((h1_ver & h2_reached & h2_clean).sum().item())

    transitions = {
        "h1_verified_count": n_h1_ver,
        "h2_contact_given_h1_verified_count": n_h2_contact_h1_ver,
        "p_h2_contact_given_h1_verified": round(n_h2_contact_h1_ver / n_h1_ver, 4) if n_h1_ver > 0 else None,
        "h1_clean_nonver_count": n_h1_cnv,
        "h2_contact_given_h1_clean_nonver_count": n_h2_contact_h1_cnv,
        "p_h2_contact_given_h1_clean_nonver": round(n_h2_contact_h1_cnv / n_h1_cnv, 4) if n_h1_cnv > 0 else None,
        "h1_verified_and_h2_reached_count": n_h1_ver_h2_reach,
        "h2_verified_given_h1_verified_h2_reached_count": n_h2_ver_h1_ver_h2_reach,
        "p_h2_verified_given_h1_verified_h2_reached": (
            round(n_h2_ver_h1_ver_h2_reach / n_h1_ver_h2_reach, 4) if n_h1_ver_h2_reach > 0 else None
        ),
        "p_h2_clean_given_h1_verified_h2_reached": (
            round(n_h2_clean_h1_ver_h2_reach / n_h1_ver_h2_reach, 4) if n_h1_ver_h2_reach > 0 else None
        ),
    }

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
        "legacy_jump_clear_rate": round(float(snap_h_legacy.float().mean().item()), 4),
        "physical_jump_landed_rate": round(float(snap_h_phys.float().mean().item()), 4),
        "verified_airborne_clear_rate": round(total_ver / total_h, 4),
        "verified_given_clean": round(total_clean_and_ver / total_clean, 4) if total_clean > 0 else None,
        "legacy_only_count": legacy_only_count,
        "legacy_only_cross_recorded_count": legacy_only_cross_rec_count,
        "legacy_only_support_at_cross_rate": (
            round(legacy_only_sup_count / legacy_only_cross_rec_count, 4)
            if legacy_only_cross_rec_count > 0
            else None
        ),
        "per_hurdle_metrics": per_hurdle_metrics,
        "conditional_transitions": transitions,
        "verified_pattern_counts": verified_pattern_counts,
    }


def _aggregate_transitions(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_h1_ver = sum(int(m["conditional_transitions"]["h1_verified_count"]) for m in items)
    s_h2c_ver = sum(int(m["conditional_transitions"]["h2_contact_given_h1_verified_count"]) for m in items)
    s_h1_cnv = sum(int(m["conditional_transitions"]["h1_clean_nonver_count"]) for m in items)
    s_h2c_cnv = sum(int(m["conditional_transitions"]["h2_contact_given_h1_clean_nonver_count"]) for m in items)
    s_h1v_h2r = sum(int(m["conditional_transitions"]["h1_verified_and_h2_reached_count"]) for m in items)
    s_h2v_h1v = sum(int(m["conditional_transitions"]["h2_verified_given_h1_verified_h2_reached_count"]) for m in items)
    return {
        "h1_verified_count": s_h1_ver,
        "h2_contact_given_h1_verified_count": s_h2c_ver,
        "p_h2_contact_given_h1_verified": round(s_h2c_ver / s_h1_ver, 4) if s_h1_ver > 0 else None,
        "h1_clean_nonver_count": s_h1_cnv,
        "h2_contact_given_h1_clean_nonver_count": s_h2c_cnv,
        "p_h2_contact_given_h1_clean_nonver": round(s_h2c_cnv / s_h1_cnv, 4) if s_h1_cnv > 0 else None,
        "h1_verified_and_h2_reached_count": s_h1v_h2r,
        "h2_verified_given_h1_verified_h2_reached_count": s_h2v_h1v,
        "p_h2_verified_given_h1_verified_h2_reached": (
            round(s_h2v_h1v / s_h1v_h2r, 4) if s_h1v_h2r > 0 else None
        ),
    }


def _aggregate_multi_seed_metrics(seed_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool exact counts and mean rates across multiple paired seeds."""
    n = len(seed_metrics)
    assert n > 0
    total_trials = sum(int(m["num_trials"]) for m in seed_metrics)
    mean_keys = [
        "goal_success_rate",
        "all_clean_finish_rate",
        "all_verified_finish_rate",
        "any_bypass_episode_rate",
        "physical_fall_rate",
        "out_of_lane_rate",
        "hurdle_fail_rate",
        "clean_clear_rate",
        "legacy_jump_clear_rate",
        "physical_jump_landed_rate",
        "verified_airborne_clear_rate",
    ]
    out: Dict[str, Any] = {
        "num_trials": total_trials,
        "num_seeds": n,
        "hurdle_positions": seed_metrics[0]["hurdle_positions"],
    }
    for k in mean_keys:
        out[k] = round(sum(float(m[k]) for m in seed_metrics) / n, 4)

    goal_sum = sum(float(m["goal_success_rate"]) * int(m["num_trials"]) for m in seed_metrics)
    all_ver_sum = sum(float(m["all_verified_finish_rate"]) * int(m["num_trials"]) for m in seed_metrics)
    out["verified_given_goal"] = round(all_ver_sum / goal_sum, 4) if goal_sum > 0 else None

    H = len(seed_metrics[0]["per_hurdle_metrics"])
    pooled_ph: List[Dict[str, Any]] = []
    for h_idx in range(H):
        rc = sum(int(m["per_hurdle_metrics"][h_idx]["reached_count"]) for m in seed_metrics)
        cc = sum(int(m["per_hurdle_metrics"][h_idx]["clean_count"]) for m in seed_metrics)
        vc = sum(int(m["per_hurdle_metrics"][h_idx]["verified_count"]) for m in seed_metrics)
        ct = sum(int(m["per_hurdle_metrics"][h_idx]["contact_count"]) for m in seed_metrics)
        bp = sum(int(m["per_hurdle_metrics"][h_idx]["bypass_count"]) for m in seed_metrics)
        pooled_ph.append(
            {
                "hurdle_index": h_idx + 1,
                "position_x_m": seed_metrics[0]["per_hurdle_metrics"][h_idx]["position_x_m"],
                "reached_count": rc,
                "clean_count": cc,
                "verified_count": vc,
                "contact_count": ct,
                "bypass_count": bp,
                "clean_given_reached": round(cc / rc, 4) if rc > 0 else None,
                "verified_given_reached": round(vc / rc, 4) if rc > 0 else None,
                "verified_given_clean": round(vc / cc, 4) if cc > 0 else None,
            }
        )
    out["per_hurdle_metrics"] = pooled_ph
    out["conditional_transitions"] = _aggregate_transitions(seed_metrics)
    return out


def _make_78_env(base_cfg: Dict[str, Any], num_envs: int, device: str, run_tag: str) -> Tuple[HurdleEnv, Dict[str, Any]]:
    c = copy.deepcopy(base_cfg)
    c["track"]["hurdle_positions"] = list(G05_POSITIONS)
    c["track"]["hurdle_height_m"] = 0.10
    c["env"]["hurdle_x_jitter_m"] = 0.0
    c["env"]["nominal_position_probability"] = 0.0
    c.setdefault("observations", {})["num_obs"] = 78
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


def run_mode_d0(args: argparse.Namespace, base_cfg: Dict[str, Any], device: str) -> None:
    env, t_cfg = _make_78_env(base_cfg, args.num_envs, device, "diag_v7c_d0")

    candidates = [
        ("P0_V7A2_3361", args.p0_checkpoint),
        ("P1_V7A_3361", args.p1_checkpoint),
        ("P2_V7A_best", args.p2_checkpoint),
    ]

    results: List[Dict[str, Any]] = []
    for label, ckpt_path in candidates:
        if not ckpt_path or not os.path.isfile(ckpt_path):
            print(f"[v7c-d0] Skipping {label} (not found: {ckpt_path})")
            continue
        sha256 = _sha256_file(ckpt_path)
        print(f"[v7c-d0] Evaluating {label} ({os.path.basename(ckpt_path)}, sha256={sha256[:12]})...")
        runner = OnPolicyRunner(env, copy.deepcopy(t_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)

        layout_results: Dict[str, Dict[str, Any]] = {}
        layout_list: List[Dict[str, Any]] = []
        for lid, grp, pos in D0_LAYOUTS:
            m = _run_multi3_condition_with_transitions(env, policy, pos, args.max_steps, seed=args.seed)
            m["layout_id"] = lid
            m["group"] = grp
            layout_results[lid] = m
            layout_list.append(m)

        goals = [m["goal_success_rate"] for m in layout_list]
        all_vers = [m["all_verified_finish_rate"] for m in layout_list]
        falls = [m["physical_fall_rate"] for m in layout_list]
        bypasses = [m["any_bypass_episode_rate"] for m in layout_list]

        mean_goal = round(sum(goals) / len(goals), 4)
        min_goal = round(min(goals), 4)
        mean_all_ver = round(sum(all_vers) / len(all_vers), 4)
        mean_fall = round(sum(falls) / len(falls), 4)
        mean_bypass = round(sum(bypasses) / len(bypasses), 4)
        eligible = (
            label in ("P1_V7A_3361", "P2_V7A_best")
            and mean_goal >= 0.40
            and mean_all_ver >= 0.12
            and mean_fall <= 0.05
            and mean_bypass <= 0.03
            and min_goal >= 0.20
        )

        results.append(
            {
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "sha256": sha256,
                "summary": {
                    "mean_goal": mean_goal,
                    "min_goal": min_goal,
                    "mean_all_ver": mean_all_ver,
                    "mean_fall": mean_fall,
                    "mean_bypass": mean_bypass,
                    "eligible_high_verified_parent": eligible,
                },
                "conditional_transitions": _aggregate_transitions(layout_list),
                "layouts": layout_results,
            }
        )
        del runner, policy

    # Select high-verified parent among P1/P2 meeting eligibility; fallback to P0_V7A2_3361
    eligible_cands = [r for r in results if r["summary"]["eligible_high_verified_parent"]]
    if eligible_cands:
        eligible_cands.sort(
            key=lambda r: (r["summary"]["mean_all_ver"], r["summary"]["mean_goal"]),
            reverse=True,
        )
        selected = eligible_cands[0]
        selection_reason = "highest_mean_all_ver_among_eligible_P1_P2"
    else:
        p0_list = [r for r in results if r["label"] == "P0_V7A2_3361"]
        selected = p0_list[0] if p0_list else results[0]
        selection_reason = "fallback_to_P0_V7A2_3361"

    report = {
        "diagnostic": "v7c_d0_parent_selection",
        "num_obs": 78,
        "hurdle_target_switch": "geometric_pass",
        "seed": args.seed,
        "num_trials_per_layout": args.num_envs,
        "max_steps": args.max_steps,
        "layouts": [{"layout_id": lid, "group": grp, "positions": pos} for lid, grp, pos in D0_LAYOUTS],
        "eligibility_criteria": {
            "candidates": ["P1_V7A_3361", "P2_V7A_best"],
            "min_mean_goal": 0.40,
            "min_mean_all_ver": 0.12,
            "max_mean_fall": 0.05,
            "max_mean_bypass": 0.03,
            "min_min_goal": 0.20,
        },
        "selected_parent_label": selected["label"],
        "selected_parent_checkpoint": selected["checkpoint_path"],
        "selected_parent_sha256": selected["sha256"],
        "selection_reason": selection_reason,
        "candidates": results,
    }

    out_path = args.output_json or "reports/audit_logs/diagnose_v7c_d0_parents_24100.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)

    print("\n### Phase C-D0 Parent Selection (6 layouts: I01,I05,I09,G06,G08,G09 | seed=24100 | N=100)")
    print("| label | mean_goal | min_goal | mean_all_ver | fall | byp | P(H2c|H1v) | P(H2c|H1cnv) | P(H2v|H1v,H2r) | eligible |")
    print("|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for r in results:
        s = r["summary"]
        tr = r["conditional_transitions"]
        print(
            f"| {r['label']} | {s['mean_goal']:.4f} | {s['min_goal']:.4f} | {s['mean_all_ver']:.4f} | "
            f"{s['mean_fall']:.4f} | {s['mean_bypass']:.4f} | "
            f"{_fmt(tr['p_h2_contact_given_h1_verified'])} | {_fmt(tr['p_h2_contact_given_h1_clean_nonver'])} | "
            f"{_fmt(tr['p_h2_verified_given_h1_verified_h2_reached'])} | "
            f"{'YES' if s['eligible_high_verified_parent'] else 'no'} |"
        )
    print(f"\n**Selected Parent**: {selected['label']} -> {selected['checkpoint_path']} ({selection_reason})")


def run_mode_compare(args: argparse.Namespace, base_cfg: Dict[str, Any], device: str) -> None:
    env, t_cfg = _make_78_env(base_cfg, args.num_envs, device, "diag_v7c_compare")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    cands: List[Tuple[str, str, str, str, str]] = []
    # (group, label, ckpt_path, config_path, run_dir)
    if args.parent_checkpoint and os.path.isfile(args.parent_checkpoint):
        cands.append(
            ("parent", "V7C_parent", args.parent_checkpoint, args.config_c0, os.path.dirname(args.parent_checkpoint))
        )
    for it, p in _list_numeric_ckpts(args.c0_dir):
        cands.append(("c0", f"V7-C0_{it}", p, args.config_c0, args.c0_dir or os.path.dirname(p)))
    for it, p in _list_numeric_ckpts(args.c1_dir):
        cands.append(("c1", f"V7-C1_{it}", p, args.config_c1, args.c1_dir or os.path.dirname(p)))

    evaluations: List[Dict[str, Any]] = []
    for group, label, ckpt_path, cfg_path, run_dir in cands:
        print(f"[v7c-compare] Evaluating {label} ({os.path.basename(ckpt_path)}) across seeds={seeds}...")
        runner = OnPolicyRunner(env, copy.deepcopy(t_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)

        per_seed: Dict[str, Dict[str, Any]] = {}
        seed_list: List[Dict[str, Any]] = []
        for sd in seeds:
            m = _run_multi3_condition_with_transitions(env, policy, G05_POSITIONS, args.max_steps, seed=sd)
            per_seed[str(sd)] = m
            seed_list.append(m)

        pooled = _aggregate_multi_seed_metrics(seed_list)
        gate_c1 = (
            pooled["goal_success_rate"] >= 0.55
            and pooled["all_verified_finish_rate"] >= 0.15
            and pooled["physical_fall_rate"] <= 0.05
            and pooled["any_bypass_episode_rate"] <= 0.02
        )
        evaluations.append(
            {
                "group": group,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "sha256": _sha256_file(ckpt_path),
                "config": cfg_path,
                "run_dir": run_dir,
                "gate_c1_pass": gate_c1,
                "metrics": pooled,
                "per_seed": per_seed,
            }
        )
        del runner, policy

    # Automatic selection: Gate C-1 -> fallback (all_ver>=0.10 & fall<=0.05 max goal) -> parent
    gate_pass = [e for e in evaluations if e["gate_c1_pass"]]
    if gate_pass:
        gate_pass.sort(
            key=lambda e: (e["metrics"]["all_verified_finish_rate"], e["metrics"]["goal_success_rate"]),
            reverse=True,
        )
        selected = gate_pass[0]
        sel_reason = "gate_c1_pass_max_all_ver_then_goal"
    else:
        fb = [
            e
            for e in evaluations
            if e["metrics"]["all_verified_finish_rate"] >= 0.10 and e["metrics"]["physical_fall_rate"] <= 0.05
        ]
        if fb:
            fb.sort(
                key=lambda e: (e["metrics"]["goal_success_rate"], e["metrics"]["all_verified_finish_rate"]),
                reverse=True,
            )
            selected = fb[0]
            sel_reason = "fallback_all_ver_010_max_goal"
        else:
            parents = [e for e in evaluations if e["group"] == "parent"]
            selected = parents[0] if parents else evaluations[0]
            sel_reason = "fallback_parent"

    report = {
        "diagnostic": "v7c_c0_vs_c1_comparison",
        "num_obs": 78,
        "hurdle_target_switch": "geometric_pass",
        "layout": G05_POSITIONS,
        "seeds": seeds,
        "num_trials_per_seed": args.num_envs,
        "max_steps": args.max_steps,
        "gate_c1_criteria": {
            "min_goal_success_rate": 0.55,
            "min_all_verified_finish_rate": 0.15,
            "max_physical_fall_rate": 0.05,
            "max_any_bypass_episode_rate": 0.02,
        },
        "selection_reason": sel_reason,
        "selected_best_group": selected["group"],
        "selected_best_label": selected["label"],
        "selected_best_checkpoint": selected["checkpoint"],
        "selected_best_checkpoint_path": selected["checkpoint_path"],
        "selected_best_config": selected["config"],
        "selected_best_run_dir": selected["run_dir"],
        "selected_best": {
            "group": selected["group"],
            "label": selected["label"],
            "checkpoint": selected["checkpoint"],
            "checkpoint_path": selected["checkpoint_path"],
            "gate_c1_pass": selected["gate_c1_pass"],
            "goal_success_rate": selected["metrics"]["goal_success_rate"],
            "all_verified_finish_rate": selected["metrics"]["all_verified_finish_rate"],
            "physical_fall_rate": selected["metrics"]["physical_fall_rate"],
            "any_bypass_episode_rate": selected["metrics"]["any_bypass_episode_rate"],
        },
        "evaluations": evaluations,
    }

    out_path = args.output_json or "reports/audit_logs/diagnose_v7c_comparison.json"
    _write_json_lf(out_path, report, args.audit_inbox_dir)

    print(f"\n### Phase V7-C Comparison (G05={G05_POSITIONS}, seeds={seeds}, N={args.num_envs}/seed)")
    print(
        "| group | label | ckpt | goal | all_ver | ver|goal | H1 c/v | H2 c/v | H3 c/v | "
        "P(H2c|H1v) | P(H2c|H1cnv) | fall | byp | GateC1 |"
    )
    print("|:---|:---|:---|---:|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|:---:|")
    for e in evaluations:
        m = e["metrics"]
        ph = m["per_hurdle_metrics"]
        tr = m["conditional_transitions"]
        print(
            f"| {e['group']} | {e['label']} | {e['checkpoint']} | "
            f"{m['goal_success_rate']:.4f} | {m['all_verified_finish_rate']:.4f} | {_fmt(m['verified_given_goal'])} | "
            f"{_fmt(ph[0]['clean_given_reached'])}/{_fmt(ph[0]['verified_given_reached'])} | "
            f"{_fmt(ph[1]['clean_given_reached'])}/{_fmt(ph[1]['verified_given_reached'])} | "
            f"{_fmt(ph[2]['clean_given_reached'])}/{_fmt(ph[2]['verified_given_reached'])} | "
            f"{_fmt(tr['p_h2_contact_given_h1_verified'])} | {_fmt(tr['p_h2_contact_given_h1_clean_nonver'])} | "
            f"{m['physical_fall_rate']:.4f} | {m['any_bypass_episode_rate']:.4f} | "
            f"{'PASS' if e['gate_c1_pass'] else 'no'} |"
        )
    print(f"\n**Selected Best**: {selected['label']} ({selected['checkpoint']}) [{sel_reason}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2C V7-C diagnostic suite (d0 / compare).")
    parser.add_argument("--mode", type=str, required=True, choices=["d0", "compare"])
    parser.add_argument("--config-c0", type=str, default="configs/stage2c_v7c0_high_verified_control_0100.yaml")
    parser.add_argument("--config-c1", type=str, default="configs/stage2c_v7c1_high_verified_std025_0100.yaml")
    parser.add_argument("--p0-checkpoint", type=str, default=DEFAULT_P0_CKPT)
    parser.add_argument("--p1-checkpoint", type=str, default=DEFAULT_P1_CKPT)
    parser.add_argument("--p2-checkpoint", type=str, default=DEFAULT_P2_CKPT)
    parser.add_argument("--parent-checkpoint", type=str, default=None)
    parser.add_argument("--c0-dir", type=str, default=None)
    parser.add_argument("--c1-dir", type=str, default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--seed", type=int, default=24100)
    parser.add_argument("--seeds", type=str, default="24100,24200")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config_c0, "r", encoding="utf-8") as f:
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
