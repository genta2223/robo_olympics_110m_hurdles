"""Stage 3A-v4.3 Diagnostic, Directional Router R0.1 Sweep, L4-C vs L4-F 2-Seed Comparison & Mixed 3-Hurdle Eval."""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import re
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.expert_router import AutonomousExpertRouter, _sha256_file  # noqa: E402
from scripts.diagnose_stage3_v3 import (  # noqa: E402
    CONTACT_BACKEND_META,
    TERMINAL_REASON_NAMES,
    _atomic_write_json,
    _make_red3_cfg,
    decode_terminal_reason,
)
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.eval_and_record import save_keyframes_grid  # noqa: E402

L4_EVAL_SEEDS = (38100, 38200)
L4_EVAL_HEIGHTS = (0.38, 0.40, 0.42, 0.44, 0.46)

ROUTER_R01_SWEEP_PRESETS: List[Dict[str, Any]] = [
    {
        "name": "R0_baseline",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 1.80,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    },
    {
        "name": "R01_commit260",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 2.60,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    },
    {
        "name": "R01_imm_return",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 2.60,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": True,
    },
    {
        "name": "R01_imm_blend008",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 2.60,
        "limbo_to_jump_blend_time_s": 0.08,
        "immediate_return_to_jump": True,
    },
    {
        "name": "R01_commit300_imm",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 3.00,
        "limbo_to_jump_blend_time_s": 0.08,
        "immediate_return_to_jump": True,
    },
]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_verified_ovo(
    goal: np.ndarray,
    over: np.ndarray,
    under_local: np.ndarray,
    bar_contact: np.ndarray,
    post_contact: np.ndarray,
) -> np.ndarray:
    """Shared B03 strict over-under-over check used by both evaluation and video recording."""
    no_c = ~(np.asarray(bar_contact, dtype=bool) | np.asarray(post_contact, dtype=bool))
    goal_b = np.asarray(goal, dtype=bool)
    over_b = np.asarray(over, dtype=bool)
    under_b = np.asarray(under_local, dtype=bool)
    if over_b.ndim == 1:
        return bool(goal_b and over_b[0] and under_b[1] and over_b[2] and bool(no_c.all()))
    return goal_b & over_b[:, 0] & under_b[:, 1] & over_b[:, 2] & no_c.all(axis=1)


def build_router_from_preset(
    jump_fn: Callable[[torch.Tensor], torch.Tensor],
    limbo_fn: Callable[[torch.Tensor], torch.Tensor],
    preset: Dict[str, Any],
    num_envs: int,
    device: str | torch.device,
) -> AutonomousExpertRouter:
    return AutonomousExpertRouter(
        jump_fn=jump_fn,
        limbo_fn=limbo_fn,
        num_envs=num_envs,
        device=device,
        jump_to_limbo_commit_dx_m=float(preset.get("jump_to_limbo_commit_dx_m", 1.80)),
        jump_to_limbo_blend_time_s=float(preset.get("jump_to_limbo_blend_time_s", 0.12)),
        limbo_to_jump_commit_dx_m=float(preset.get("limbo_to_jump_commit_dx_m", 2.60)),
        limbo_to_jump_blend_time_s=float(preset.get("limbo_to_jump_blend_time_s", 0.12)),
        immediate_return_to_jump=bool(preset.get("immediate_return_to_jump", False)),
        cruise_recovery_enabled=bool(preset.get("cruise_recovery_enabled", False)),
        long_gap_threshold_m=float(preset.get("long_gap_threshold_m", 4.0)),
        recovery_blend_time_s=float(preset.get("recovery_blend_time_s", 0.20)),
    )


def evaluate_v43_condition(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    heights_m: List[float],
    num_episodes: int,
    seed: int,
    router_obj: Optional[AutonomousExpertRouter] = None,
) -> Dict[str, Any]:
    """Evaluate single or 3-hurdle course with B01 fixed denominators (fast_ovo_finish_rate & fast_blue_finish_rate)."""
    _seed_all(seed)
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    if router_obj is not None:
        router_obj.reset(num_envs=int(env.num_envs))

    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    k = min(int(num_episodes), n_envs)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    term_reason = torch.zeros(n_envs, device=env.device, dtype=torch.long)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)

    clean_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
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
            actions = policy_fn(obs)
        obs, _, dones, extras = env.step(actions)

        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            term_reason = torch.where(just_done, step_tr, term_reason)
            goal_flags |= just_done & env.finished_buf
            if n_h > 0:
                clean_m = torch.where(just_done.unsqueeze(1), env.hurdle_cleared, clean_m)
                over_m = torch.where(just_done.unsqueeze(1), env.hurdle_over_cleared, over_m)
                under_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_cleared, under_m)
                if hasattr(env, "hurdle_under_v4_local_cleared"):
                    under_v4_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_v4_local_cleared, under_v4_m)
                else:
                    under_v4_m = under_m
                if hasattr(env, "hurdle_physical_bar_contact"):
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
        if router_obj is not None and bool(dones.any().item()):
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            router_obj.reset(env_ids=done_ids)

    if not bool(finished[:k].all().item()):
        raise RuntimeError(f"evaluate_v43_condition ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

    tr_np = term_reason[:k].detach().cpu().numpy()
    term_counts: Dict[str, int] = {}
    for code, name in enumerate(TERMINAL_REASON_NAMES):
        if code == 0:
            continue
        term_counts[name] = int(np.sum(tr_np == code))
    if sum(term_counts.values()) != k:
        raise RuntimeError(f"Exclusive terminal sum mismatch: {sum(term_counts.values())} != {k}")
    term_rates = {name: round(cnt / k, 4) for name, cnt in term_counts.items()}

    g_np = goal_flags[:k].detach().cpu().numpy()
    over_np = over_m[:k].detach().cpu().numpy()
    under_np = under_v4_m[:k].detach().cpu().numpy()
    bar_c_np = phys_bar_m[:k].detach().cpu().numpy()
    post_c_np = phys_post_m[:k].detach().cpu().numpy()
    no_c_np = ~(bar_c_np | post_c_np)
    evx_np = entry_vx_m[:k].detach().cpu().numpy()
    cvx_np = cross_vx_m[:k].detach().cpu().numpy()

    valid_spd = np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    ret_mat = np.where(valid_spd, cvx_np / np.maximum(evx_np, 1e-6), 0.0)
    fast_under_mask = g_np[:, None] & under_np & no_c_np & valid_spd & (cvx_np >= 1.40) & (ret_mat >= 0.90)

    # B01: Separate all-slots average vs blue-bar-only rate vs run-level O-U-O fast finish rate
    fast_all_slots = float(np.mean(fast_under_mask))
    blue_indices = [i for i, h in enumerate(heights_m) if float(h) >= 0.36]
    fast_blue_rate: Optional[float] = (
        round(float(np.mean(fast_under_mask[:, blue_indices])), 4) if blue_indices else None
    )

    ovo_rate: Optional[float] = None
    fast_ovo_rate: Optional[float] = None
    if n_h == 3:
        ovo_mask = is_verified_ovo(g_np, over_np, under_np, bar_c_np, post_c_np)
        ovo_rate = round(float(np.mean(ovo_mask)), 4)
        if float(heights_m[0]) <= 0.16 and float(heights_m[1]) >= 0.36 and float(heights_m[2]) <= 0.16:
            fast_ovo_rate = round(float(np.mean(ovo_mask & fast_under_mask[:, 1])), 4)

    succ_under = g_np[:, None] & under_np & no_c_np & valid_spd
    succ_ret = ret_mat[succ_under]
    succ_cvx = cvx_np[succ_under]

    return {
        "heights_m": [round(float(h), 3) for h in heights_m],
        "num_episodes": k,
        "goal_rate": round(float(np.mean(g_np)), 4),
        "clean_rate": round(float(clean_m[:k].float().mean().item()), 4),
        "over_rate": round(float(np.mean(over_np)), 4),
        "under_v4_local_rate": round(float(np.mean(under_np)), 4),
        "fast_under_finish_rate": fast_blue_rate if fast_blue_rate is not None else round(fast_all_slots, 4),
        "fast_under_all_slots_rate": round(fast_all_slots, 4),
        "fast_blue_finish_rate": fast_blue_rate,
        "over_under_over_finish_rate": ovo_rate,
        "fast_ovo_finish_rate": fast_ovo_rate,
        "per_hurdle_over_rates": [round(float(np.mean(over_np[:, i])), 4) for i in range(n_h)],
        "per_hurdle_under_rates": [round(float(np.mean(under_np[:, i])), 4) for i in range(n_h)],
        "per_hurdle_contact_rates": [round(float(np.mean(~no_c_np[:, i])), 4) for i in range(n_h)],
        "physical_bar_contact_rate": round(float(np.mean(bar_c_np)), 4),
        "physical_post_contact_rate": round(float(np.mean(post_c_np)), 4),
        "median_successful_under_speed_retention": round(float(np.median(succ_ret)), 4) if len(succ_ret) > 0 else None,
        "mean_successful_under_cross_vx": round(float(np.mean(succ_cvx)), 4) if len(succ_cvx) > 0 else None,
        "successful_under_speed_sample_count": int(len(succ_ret)),
        "exclusive_terminal_counts": term_counts,
        "exclusive_terminal_rates": term_rates,
    }


def select_best_l4_limbo(candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """B02 3-tier constrained selection: FEASIBLE_SELECTED / DEVELOPMENT_ONLY / NO_FEASIBLE_MODEL.

    Never ignores max_fall or max_bypass even when falling back.
    """
    feasible: List[Tuple[Tuple[float, ...], str]] = []
    dev_only: List[Tuple[Tuple[float, ...], str]] = []
    infeasible: List[Tuple[Tuple[float, ...], str]] = []
    summary: Dict[str, Dict[str, Any]] = {}

    for cname, data in candidates.items():
        agg = data["height_averages"]
        max_fall = float(data["max_fall"])
        max_bypass = float(data["max_bypass"])
        fu42 = float(agg[0.42]["fast_under_finish_rate"])
        u40 = float(agg[0.40]["under_v4_local_rate"]) if 0.40 in agg else 0.0
        u42 = float(agg[0.42]["under_v4_local_rate"])
        u44 = float(agg[0.44]["under_v4_local_rate"])
        u46 = float(agg[0.46]["under_v4_local_rate"])
        rets = [agg[h]["mean_retention"] for h in (0.42, 0.44, 0.46) if agg[h]["mean_retention"] is not None]
        mean_ret = float(np.mean(rets)) if rets else 0.0

        is_feas = (max_fall <= 0.05) and (max_bypass == 0.0) and (u42 >= 0.50) and (u46 >= 0.90)
        is_dev = (max_fall <= 0.05) and (max_bypass <= 0.03)
        tier = "FEASIBLE_SELECTED" if is_feas else ("DEVELOPMENT_ONLY" if is_dev else "NO_FEASIBLE_MODEL")
        summary[cname] = {
            "tier": tier,
            "feasible": is_feas,
            "fast_under_42": round(fu42, 4),
            "u40": round(u40, 4),
            "u42": round(u42, 4),
            "u44": round(u44, 4),
            "u46": round(u46, 4),
            "mean_retention": round(mean_ret, 4),
            "max_fall": round(max_fall, 4),
            "max_bypass": round(max_bypass, 4),
        }
        if is_feas:
            feasible.append(((fu42, u42, u44, u46, mean_ret), cname))
        elif is_dev:
            dev_only.append(((fu42, u42, -max_bypass, u44, u46, mean_ret), cname))
        else:
            infeasible.append(((1.0 if max_fall <= 0.05 else 0.0, -max_fall, -max_bypass, fu42, u42), cname))

    if feasible:
        feasible.sort(key=lambda x: x[0], reverse=True)
        return {"selection_status": "FEASIBLE_SELECTED", "selected_candidate": feasible[0][1], "candidates": summary}
    if dev_only:
        dev_only.sort(key=lambda x: x[0], reverse=True)
        return {"selection_status": "DEVELOPMENT_ONLY", "selected_candidate": dev_only[0][1], "candidates": summary}
    infeasible.sort(key=lambda x: x[0], reverse=True)
    return {"selection_status": "NO_FEASIBLE_MODEL", "selected_candidate": infeasible[0][1], "candidates": summary}


def _make_mixed3_cfg(base_cfg: Dict[str, Any], heights: List[float], num_envs: int) -> Dict[str, Any]:
    cfg3 = _make_red3_cfg(base_cfg, num_envs=num_envs)
    cfg3["env"]["adaptive_height"]["init_bar_heights_m"] = [float(h) for h in heights]
    cfg3["env"]["adaptive_height"]["scenario_sampling"] = [{"heights_m": [float(h) for h in heights], "prob": 1.0}]
    return cfg3


def _record_mixed3_video(
    cfg: Dict[str, Any],
    router: AutonomousExpertRouter,
    run_dir: str,
    run_id: str,
    device: str,
    max_attempts: int = 12,
) -> Dict[str, Any]:
    """B03/B04 strict recording of mixed 3-hurdle [0.10, 0.42, 0.10] (fallback [0.10, 0.46, 0.10]) with auto_reset=False."""
    import imageio.v2 as imageio
    from envs.hurdle_env import HurdleEnv

    best_frames: List[np.ndarray] = []
    best_meta: Dict[str, Any] = {}
    found_ovo = False

    for heights in ([0.10, 0.42, 0.10], [0.10, 0.46, 0.10]):
        rec_cfg = _make_mixed3_cfg(cfg, heights=heights, num_envs=1)
        rec_env = HurdleEnv(
            cfg=rec_cfg, device=device, show_viewer=False, add_camera=True, auto_reset=False, randomize_reset=True
        )
        fps = float(min(int(rec_cfg["env"].get("video_fps", 50)), max(1, int(round(1.0 / rec_env.dt)))))
        for attempt in range(max_attempts):
            _seed_all(38500 + attempt + int(heights[1] * 1000))
            rec_env.fixed_adaptive_heights = [float(h) for h in heights]
            obs, _ = rec_env.reset()
            router.reset(num_envs=1)
            frames: List[np.ndarray] = []
            done = False
            step_i = 0
            while not done and step_i < rec_env.max_episode_length:
                with torch.no_grad():
                    actions = router.act(obs)
                obs, _, dones, _ = rec_env.step(actions)
                step_i += 1
                if rec_env.cam is not None:
                    bx = float(rec_env.base_pos[0, 0].item())
                    by = float(rec_env.base_pos[0, 1].item())
                    rec_env.cam.set_pose(pos=(bx - 1.6, by - 2.8, 1.15), lookat=(bx + 0.6, by, 0.30))
                    rgb = rec_env.cam.render(rgb=True)[0]
                    if isinstance(rgb, torch.Tensor):
                        rgb = rgb.detach().cpu().numpy()
                    frames.append(np.asarray(rgb, dtype=np.uint8))
                done = bool(dones[0].item())

            over_arr = rec_env.hurdle_over_cleared[0].detach().cpu().numpy()
            under_arr = rec_env.hurdle_under_v4_local_cleared[0].detach().cpu().numpy()
            bar_c_arr = rec_env.hurdle_physical_bar_contact[0].detach().cpu().numpy()
            post_c_arr = rec_env.hurdle_physical_post_contact[0].detach().cpu().numpy()
            goal = bool(rec_env.finished_buf[0].item())
            is_ovo = bool(is_verified_ovo(goal, over_arr, under_arr, bar_c_arr, post_c_arr))
            term_code = int(rec_env.last_terminal_reason[0].item())
            meta = {
                "attempt": attempt,
                "heights_m": heights,
                "verified_over_under_over": is_ovo,
                "goal_success": goal,
                "per_hurdle_over": [bool(x) for x in over_arr.tolist()],
                "per_hurdle_under_local": [bool(x) for x in under_arr.tolist()],
                "per_hurdle_bar_contact": [bool(x) for x in bar_c_arr.tolist()],
                "per_hurdle_post_contact": [bool(x) for x in post_c_arr.tolist()],
                "terminal_reason": decode_terminal_reason(term_code),
                "final_x_m": round(float(rec_env.base_pos[0, 0].item()), 3),
                "num_frames": len(frames),
            }
            if is_ovo:
                best_frames = frames
                best_meta = meta
                found_ovo = True
                break
            if not best_frames or (meta["final_x_m"] > best_meta.get("final_x_m", -1.0)):
                best_frames = frames
                best_meta = meta
        del rec_env
        if found_ovo:
            break

    if not best_frames:
        raise RuntimeError("Mixed 3-hurdle recording produced 0 frames!")

    mp4_path = os.path.join(run_dir, f"{run_id}_eval.mp4")
    kf_path = os.path.join(run_dir, f"{run_id}_keyframes.png")
    imageio.mimsave(mp4_path, best_frames, fps=fps)
    if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) == 0:
        raise RuntimeError(f"Failed to write non-empty MP4 video: {mp4_path}")
    ok_kf = save_keyframes_grid(best_frames, kf_path, run_id=run_id, video_fps=int(fps), num_frames=12)
    if not ok_kf or not os.path.exists(kf_path) or os.path.getsize(kf_path) == 0:
        raise RuntimeError(f"Failed to generate keyframes PNG: {kf_path}")

    best_meta["video_path"] = mp4_path
    best_meta["keyframes_path"] = kf_path
    return best_meta


def _record_single_042_video(
    cfg: Dict[str, Any],
    limbo_fn: Callable[[torch.Tensor], torch.Tensor],
    run_dir: str,
    run_id: str,
    device: str,
    max_attempts: int = 8,
) -> Dict[str, Any]:
    """B04 single-bar 0.42m recording with auto_reset=False and explicit track.hurdle_positions=[5.0], finish_line_x=9.0."""
    import imageio.v2 as imageio
    from envs.hurdle_env import HurdleEnv

    rec_cfg = copy.deepcopy(cfg)
    rec_cfg["env"]["num_envs"] = 1
    rec_cfg["env"]["episode_length_s"] = 10.0
    rec_cfg["track"]["hurdle_positions"] = [5.0]
    rec_cfg["track"]["finish_line_x"] = 9.0
    rec_env = HurdleEnv(
        cfg=rec_cfg, device=device, show_viewer=False, add_camera=True, auto_reset=False, randomize_reset=True
    )
    fps = float(min(int(rec_cfg["env"].get("video_fps", 50)), max(1, int(round(1.0 / rec_env.dt)))))

    best_frames: List[np.ndarray] = []
    best_meta: Dict[str, Any] = {}
    for attempt in range(max_attempts):
        _seed_all(38900 + attempt)
        rec_env.fixed_adaptive_heights = [0.42]
        obs, _ = rec_env.reset()
        frames: List[np.ndarray] = []
        done = False
        step_i = 0
        while not done and step_i < rec_env.max_episode_length:
            with torch.no_grad():
                actions = limbo_fn(obs)
            obs, _, dones, _ = rec_env.step(actions)
            step_i += 1
            if rec_env.cam is not None:
                bx = float(rec_env.base_pos[0, 0].item())
                by = float(rec_env.base_pos[0, 1].item())
                rec_env.cam.set_pose(pos=(bx - 1.5, by - 2.6, 1.05), lookat=(bx + 0.5, by, 0.30))
                rgb = rec_env.cam.render(rgb=True)[0]
                if isinstance(rgb, torch.Tensor):
                    rgb = rgb.detach().cpu().numpy()
                frames.append(np.asarray(rgb, dtype=np.uint8))
            done = bool(dones[0].item())

        cu = bool(rec_env.hurdle_under_v4_local_cleared[0, 0].item())
        no_c = not (bool(rec_env.hurdle_physical_bar_contact[0, 0].item()) or bool(rec_env.hurdle_physical_post_contact[0, 0].item()))
        goal = bool(rec_env.finished_buf[0].item())
        term_code = int(rec_env.last_terminal_reason[0].item())
        meta = {
            "attempt": attempt,
            "height_m": 0.42,
            "clean_under_local": cu and no_c,
            "goal_success": goal,
            "terminal_reason": decode_terminal_reason(term_code),
            "final_x_m": round(float(rec_env.base_pos[0, 0].item()), 3),
            "num_frames": len(frames),
        }
        if cu and no_c and goal:
            best_frames = frames
            best_meta = meta
            break
        if not best_frames or (meta["final_x_m"] > best_meta.get("final_x_m", -1.0)):
            best_frames = frames
            best_meta = meta
    del rec_env

    mp4_path = os.path.join(run_dir, f"{run_id}_eval_042.mp4")
    if best_frames:
        imageio.mimsave(mp4_path, best_frames, fps=fps)
        best_meta["video_path"] = mp4_path
    return best_meta


def _find_ckpts(run_dir: str) -> List[str]:
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    numeric: List[Tuple[int, str]] = []
    for p in ckpts:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        if m:
            numeric.append((int(m.group(1)), p))
    numeric.sort(key=lambda x: x[0])
    out = [p for _, p in numeric]
    best_p = os.path.join(run_dir, "model_best.pt")
    if os.path.exists(best_p):
        out.append(best_p)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v4.3 Router R0.1 Sweep & L4 Compare + Mixed 3-Hurdle Eval.")
    parser.add_argument(
        "--mode",
        choices=["d0_router_sweep", "d0_router_ablation", "l4_compare_and_mixed"],
        required=True,
    )
    parser.add_argument("--config", type=str, default="configs/stage3a_v43_l4f_fast_under_042.yaml")
    parser.add_argument("--jump-checkpoint", type=str, required=True)
    parser.add_argument("--limbo-checkpoint", type=str, required=True, help="Baseline L3C_model_719.pt")
    parser.add_argument("--router-sweep-json", type=str, default=None)
    parser.add_argument("--l4c-run-dir", type=str, default=None)
    parser.add_argument("--l4f-run-dir", type=str, default=None)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not os.path.isfile(args.jump_checkpoint):
        raise FileNotFoundError(f"Jump checkpoint not found: {args.jump_checkpoint}")
    if not os.path.isfile(args.limbo_checkpoint):
        raise FileNotFoundError(f"Limbo checkpoint not found: {args.limbo_checkpoint}")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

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

    if args.mode in ("d0_router_sweep", "d0_router_ablation"):
        limbo_719_fn, _ = load_v4_policy(args.limbo_checkpoint, cfg, 96, mixed_env.num_actions, device)
        sweep_results: List[Dict[str, Any]] = []
        best_preset: Dict[str, Any] = ROUTER_R01_SWEEP_PRESETS[0]
        best_score: Tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0)

        for preset in ROUTER_R01_SWEEP_PRESETS:
            router = build_router_from_preset(jump_fn, limbo_719_fn, preset, int(args.num_episodes), device)
            eq_rep = router.verify_gate_equivalence(
                device=device, jump_ckpt_path=args.jump_checkpoint, limbo_ckpt_path=args.limbo_checkpoint
            )
            mix42 = evaluate_v43_condition(mixed_env, router, [0.10, 0.42, 0.10], args.num_episodes, seed=38001, router_obj=router)
            mix46 = evaluate_v43_condition(mixed_env, router, [0.10, 0.46, 0.10], args.num_episodes, seed=38002, router_obj=router)
            red3 = evaluate_v43_condition(mixed_env, router, [0.10, 0.10, 0.10], args.num_episodes, seed=38003, router_obj=router)
            score = (
                float(mix42["over_under_over_finish_rate"] or 0.0),
                float(mix42["fast_ovo_finish_rate"] or 0.0),
                float(mix46["over_under_over_finish_rate"] or 0.0),
                float(red3["goal_rate"]),
            )
            print(
                f"[V4.3-SWEEP:{preset['name']}] mix42_ovo={score[0]:.2f} (fast_ovo={score[1]:.2f}) | "
                f"mix46_ovo={score[2]:.2f} | red3={score[3]:.2f}"
            )
            sweep_results.append({
                "preset": preset,
                "gate_equivalence": eq_rep,
                "mixed_010_042_010": mix42,
                "mixed_010_046_010": mix46,
                "red_010_x3": red3,
            })
            if score > best_score:
                best_score = score
                best_preset = preset

        report = {
            "mode": "v43_d0_router_sweep",
            "run_id": args.run_id,
            **CONTACT_BACKEND_META,
            "jump_checkpoint": os.path.basename(args.jump_checkpoint),
            "limbo_checkpoint": os.path.basename(args.limbo_checkpoint),
            "selected_router_preset": best_preset,
            "sweep_results": sweep_results,
        }
        _atomic_write_json(args.output_json, report)
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        print(f"[V4.3-SWEEP] Selected router preset: {best_preset['name']}")
        return

    # Mode: l4_compare_and_mixed
    if not args.l4c_run_dir or not args.l4f_run_dir:
        raise ValueError("--l4c-run-dir and --l4f-run-dir are required for l4_compare_and_mixed mode.")

    # Load winning R0.1 router preset from sweep JSON (or default to R01_imm_return)
    router_preset = ROUTER_R01_SWEEP_PRESETS[2]
    if args.router_sweep_json and os.path.isfile(args.router_sweep_json):
        with open(args.router_sweep_json, "r", encoding="utf-8") as f:
            sw = json.load(f)
        if isinstance(sw.get("selected_router_preset"), dict):
            router_preset = sw["selected_router_preset"]
            print(f"[V4.3] Loaded winning router preset from sweep: {router_preset.get('name')}")

    single_cfg = copy.deepcopy(cfg)
    single_cfg["env"]["num_envs"] = int(args.num_episodes)
    single_env = HurdleEnv(
        cfg=single_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
    )

    ckpt_map: Dict[str, str] = {"baseline_719": args.limbo_checkpoint}
    for p in _find_ckpts(args.l4c_run_dir):
        ckpt_map[f"L4C_{os.path.basename(p)}"] = p
    for p in _find_ckpts(args.l4f_run_dir):
        ckpt_map[f"L4F_{os.path.basename(p)}"] = p

    candidates_out: Dict[str, Dict[str, Any]] = {}
    for cname, ckpt_path in ckpt_map.items():
        pol_fn, pol_mode = load_v4_policy(ckpt_path, cfg, 96, single_env.num_actions, device)
        by_seed: Dict[str, Dict[str, Any]] = {}
        for sd in L4_EVAL_SEEDS:
            by_h: Dict[str, Any] = {}
            for h in L4_EVAL_HEIGHTS:
                by_h[str(h)] = evaluate_v43_condition(
                    single_env, pol_fn, [h], args.num_episodes, seed=sd + int(h * 100)
                )
            by_seed[str(sd)] = by_h

        height_avgs: Dict[float, Dict[str, Any]] = {}
        max_fall = 0.0
        max_bypass = 0.0
        for h in L4_EVAL_HEIGHTS:
            rows = [by_seed[str(sd)][str(h)] for sd in L4_EVAL_SEEDS]
            rets = [r["median_successful_under_speed_retention"] for r in rows if r["median_successful_under_speed_retention"] is not None]
            cvxs = [r["mean_successful_under_cross_vx"] for r in rows if r["mean_successful_under_cross_vx"] is not None]
            for r in rows:
                max_fall = max(max_fall, float(r["exclusive_terminal_rates"]["physical_fall"]))
                max_bypass = max(max_bypass, float(r["exclusive_terminal_rates"]["bypass"]))
            height_avgs[h] = {
                "under_v4_local_rate": round(float(np.mean([r["under_v4_local_rate"] for r in rows])), 4),
                "fast_under_finish_rate": round(float(np.mean([r["fast_under_finish_rate"] for r in rows])), 4),
                "goal_rate": round(float(np.mean([r["goal_rate"] for r in rows])), 4),
                "mean_retention": round(float(np.mean(rets)), 4) if rets else None,
                "mean_cross_vx": round(float(np.mean(cvxs)), 4) if cvxs else None,
            }
        print(
            f"[V4.3-L4:{cname}] u38={height_avgs[0.38]['under_v4_local_rate']:.2f} "
            f"u40={height_avgs[0.40]['under_v4_local_rate']:.2f} "
            f"u42={height_avgs[0.42]['under_v4_local_rate']:.2f} (fast={height_avgs[0.42]['fast_under_finish_rate']:.2f}) "
            f"u44={height_avgs[0.44]['under_v4_local_rate']:.2f} u46={height_avgs[0.46]['under_v4_local_rate']:.2f} "
            f"fall={max_fall:.2f} bypass={max_bypass:.2f}"
        )
        candidates_out[cname] = {
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "policy_mode": pol_mode,
            "by_seed": by_seed,
            "height_averages": height_avgs,
            "max_fall": round(max_fall, 4),
            "max_bypass": round(max_bypass, 4),
        }

    selection = select_best_l4_limbo(candidates_out)
    best_name = selection["selected_candidate"]
    best_ckpt = ckpt_map[best_name]
    best_limbo_fn, _ = load_v4_policy(best_ckpt, cfg, 96, single_env.num_actions, device)

    router_best = build_router_from_preset(jump_fn, best_limbo_fn, router_preset, int(args.num_episodes), device)
    eq_best = router_best.verify_gate_equivalence(
        device=device, jump_ckpt_path=args.jump_checkpoint, limbo_ckpt_path=best_ckpt
    )
    eq_path = os.path.join(args.l4f_run_dir, "stage3a_v43_transfer_equivalence.json")
    _atomic_write_json(eq_path, eq_best)

    mix_042 = evaluate_v43_condition(mixed_env, router_best, [0.10, 0.42, 0.10], args.num_episodes, seed=38300 + 300, router_obj=router_best)
    mix_046 = evaluate_v43_condition(mixed_env, router_best, [0.10, 0.46, 0.10], args.num_episodes, seed=38300 + 200, router_obj=router_best)
    red_010 = evaluate_v43_condition(mixed_env, router_best, [0.10, 0.10, 0.10], args.num_episodes, seed=38300 + 100, router_obj=router_best)
    print(
        f"[V4.3-MIXED:{best_name}] red3={red_010['goal_rate']:.2f} | "
        f"mix46 ovo={mix_046['over_under_over_finish_rate']} (fast_ovo={mix_046['fast_ovo_finish_rate']}) | "
        f"mix42 ovo={mix_042['over_under_over_finish_rate']} (fast_ovo={mix_042['fast_ovo_finish_rate']})"
    )

    l4_report: Dict[str, Any] = {
        "mode": "v43_l4_compare_and_mixed",
        "run_id": args.run_id,
        **CONTACT_BACKEND_META,
        "router_preset": router_preset,
        "selection": selection,
        "selected_limbo": best_name,
        "router_equivalence": eq_best,
        "router_mixed_results": {
            "red_010_x3": red_010,
            "mixed_010_046_010": mix_046,
            "mixed_010_042_010": mix_042,
        },
        "candidates": candidates_out,
        "recording_status": "pending",
        "video_metadata": None,
    }
    _atomic_write_json(args.output_json, l4_report)

    summary_path = os.path.join(args.l4f_run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v43_l4f_fast_under_042")),
        "selected_limbo": best_name,
        "selection_status": selection["selection_status"],
        "router_preset": router_preset,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "router_mixed_results": l4_report["router_mixed_results"],
        "selected_limbo_summary": selection["candidates"][best_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        for src in [args.output_json, summary_path, eq_path]:
            shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))

    hist_path = os.path.join(args.l4f_run_dir, "training_history.json")
    lc_path = os.path.join(args.l4f_run_dir, f"{args.run_id}_learning_curve.png")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"Expected training_history.json not found: {hist_path}")
    from scripts.eval_and_record import plot_learning_curve

    ok_lc = plot_learning_curve(hist_path, lc_path, args.run_id, str(cfg["stage"]))
    if not ok_lc or not os.path.exists(lc_path) or os.path.getsize(lc_path) == 0:
        raise RuntimeError(f"Failed to generate learning curve PNG: {lc_path}")
    if args.audit_inbox_dir:
        shutil.copy2(lc_path, os.path.join(args.audit_inbox_dir, os.path.basename(lc_path)))

    del single_env
    del mixed_env

    # B05: Immediately commit mixed 3-hurdle recording metadata BEFORE optional single-bar recording
    video_meta = _record_mixed3_video(cfg, router_best, args.l4f_run_dir, args.run_id, device)
    l4_report["recording_status"] = "complete"
    l4_report["video_metadata"] = video_meta
    _atomic_write_json(args.output_json, l4_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_metadata"] = video_meta
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        for src in [
            args.output_json,
            summary_path,
            video_meta.get("video_path"),
            video_meta.get("keyframes_path"),
        ]:
            if src and os.path.exists(src):
                shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))

    # Optional single-bar 0.42m recording (isolated so it can never abort main audit artifacts)
    try:
        video_042_meta = _record_single_042_video(cfg, best_limbo_fn, args.l4f_run_dir, args.run_id, device)
        l4_report["video_042_metadata"] = video_042_meta
        summary_payload["video_042_metadata"] = video_042_meta
        _atomic_write_json(args.output_json, l4_report)
        _atomic_write_json(summary_path, summary_payload)
        if args.audit_inbox_dir:
            for src in [args.output_json, summary_path, video_042_meta.get("video_path")]:
                if src and os.path.exists(src):
                    shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))
    except Exception as exc:
        print(f"[V4.3] WARNING: Optional single-042 video failed (main bundle already saved): {exc}")

    print(f"[V4.3] Completed. selected_limbo={best_name}, router={router_preset.get('name')}, video={video_meta}")


if __name__ == "__main__":
    main()
