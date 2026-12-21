"""Stage 3A-v3.1 Phase V3.1-D0 (Zero-Shot Boundary) & A0/A4 Compare, Selection, and Video Recording."""

from __future__ import annotations

import argparse
import copy
import glob
import os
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

from envs.hurdle_env import CONTACT_LINK_NAMES, TERMINAL_REASON_NAMES  # noqa: E402
from models.residual_actor_critic import GatedSecondResidualActorCritic, ResidualActorCritic  # noqa: E402
from scripts.diagnose_stage3_v3 import (  # noqa: E402
    CONTACT_BACKEND_META,
    _atomic_write_json,
    _make_red3_cfg,
    _seed_all,
    _sha256_file,
    decode_terminal_reason,
)


D0_HEIGHTS: List[float] = [0.10, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.55]
COMPARE_HEIGHTS: List[float] = [0.10, 0.42, 0.44, 0.46, 0.48, 0.50]

V31_HEIGHT_SEED_OFFSETS: Dict[float, int] = {
    0.10: 0,
    0.38: 11,
    0.40: 22,
    0.42: 33,
    0.44: 44,
    0.46: 55,
    0.48: 66,
    0.50: 77,
    0.55: 88,
}


def load_v31_policy_bundle(
    ckpt_path: str,
    cfg: Dict[str, Any],
    env_num_obs: int,
    num_actions: int,
    device: str,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Any, str]:
    """Load either GatedSecondResidualActorCritic (v3.1) or ResidualActorCritic (v3 teacher)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    res_cfg = cfg.get("residual_policy", {}) or {}
    parent_obs_dim = int(res_cfg.get("parent_obs_dim", 84))
    parent_hidden = tuple(res_cfg.get("parent_hidden_dims", [512, 256, 128]))
    res_hidden = tuple(res_cfg.get("residual_hidden_dims", [256, 256, 128]))
    critic_hidden = tuple(res_cfg.get("critic_hidden_dims", [512, 256, 128]))
    parent_ref_h = float(res_cfg.get("parent_ref_height_m", 0.10))

    if any(k.startswith("teacher.parent_actor.") for k in sd.keys()):
        ac = GatedSecondResidualActorCritic(
            num_obs=env_num_obs,
            parent_obs_dim=parent_obs_dim,
            num_actions=num_actions,
            parent_hidden_dims=parent_hidden,
            teacher_residual_hidden_dims=res_hidden,
            adapter_hidden_dims=tuple(res_cfg.get("adapter_hidden_dims", [256, 256, 128])),
            gate_hidden_dims=tuple(res_cfg.get("gate_hidden_dims", [128, 64])),
            critic_hidden_dims=critic_hidden,
            teacher_residual_scale=float(res_cfg.get("residual_scale", 0.50)),
            adapter_residual_scale=float(res_cfg.get("adapter_residual_scale", 1.00)),
            parent_ref_height_m=parent_ref_h,
            adapter_sole_z_mode=str(res_cfg.get("adapter_sole_z_mode", "absolute_unclipped")),
            gate_enabled=bool(res_cfg.get("gate_enabled", True)),
            gate_initial_bias=float(res_cfg.get("gate_initial_bias", 0.0)),
        ).to(device)
        ac.load_state_dict(sd, strict=True)
        ac.eval()
        mode = f"gated_v31_{ac.adapter_sole_z_mode}_g{int(ac.gate_enabled)}"
        return ac.act_inference, ac, mode

    if any(k.startswith("parent_actor.") for k in sd.keys()):
        ac_v3 = ResidualActorCritic(
            num_obs=env_num_obs,
            parent_obs_dim=parent_obs_dim,
            num_actions=num_actions,
            parent_hidden_dims=parent_hidden,
            residual_hidden_dims=res_hidden,
            critic_hidden_dims=critic_hidden,
            residual_scale=float(res_cfg.get("residual_scale", 0.50)),
            parent_ref_height_m=parent_ref_h,
        ).to(device)
        ac_v3.load_state_dict(sd, strict=True)
        ac_v3.eval()
        return ac_v3.act_inference, ac_v3, "residual_v3_teacher"

    raise ValueError(f"Unsupported checkpoint architecture in {ckpt_path}")


def evaluate_v31_condition(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    model_obj: Any,
    heights_m: List[float],
    num_episodes: int,
    seed: int,
) -> Dict[str, Any]:
    """Run N parallel evals with v3.1 boundary, saturation, gate, margin sample count, and speed metrics."""
    _seed_all(seed)
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()

    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    k = min(int(num_episodes), n_envs)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    term_reason = torch.zeros(n_envs, device=env.device, dtype=torch.long)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    finish_steps = torch.zeros(n_envs, device=env.device, dtype=torch.float32)

    clean_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    indet_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_bar_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_post_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    legacy_c_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    first_link_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.long)
    reached_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    entry_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)
    cross_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)
    min_env_margin = torch.full((n_envs,), float("inf"), device=env.device, dtype=torch.float32)
    first_contact_x = torch.full((n_envs,), float("nan"), device=env.device, dtype=torch.float32)

    # Approach-zone diagnostics (P30-03 foot saturation, gate activation, adapter saturation)
    foot_sat_hits = 0
    foot_sat_total = 0
    gate_sum = 0.0
    gate_cnt = 0
    res_sat_hits = 0
    res_sat_total = 0
    is_gated = isinstance(model_obj, GatedSecondResidualActorCritic)

    max_steps = int(env.max_episode_length) + 5
    for _ in range(max_steps):
        if bool(finished[:k].all().item()):
            break

        active_ep = (~finished) & (torch.arange(n_envs, device=env.device) < k)
        if n_h > 0 and bool(active_ep.any().item()):
            dx_0 = env.hurdle_initial_x[:, 0] - env.base_pos[:, 0]
            in_app = active_ep & (dx_0 >= 0.0) & (dx_0 <= 1.50)
            if bool(in_app.any().item()):
                # Check legacy v3 clamped foot margin saturation (<= -0.999)
                v3_margin = torch.clamp(obs[in_app, 60:64] - (obs[in_app, 51:52] / 0.15), -1.0, 1.0)
                foot_sat_hits += int((v3_margin <= -0.999).sum().item())
                foot_sat_total += int(v3_margin.numel())
                if is_gated:
                    with torch.no_grad():
                        g_vals = model_obj.compute_gate(obs[in_app])
                        d_vals = model_obj.compute_delta(obs[in_app])
                        gate_sum += float(g_vals.sum().item())
                        gate_cnt += int(g_vals.numel())
                        scale_safe = max(float(model_obj.adapter_residual_scale), 1e-6)
                        res_sat_hits += int((torch.abs(d_vals / scale_safe) >= 0.95).sum().item())
                        res_sat_total += int(d_vals.numel())

        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, extras = env.step(actions)

        if n_h > 0:
            dx_all = env.hurdle_initial_x - env.base_pos[:, 0:1]
            reached_m |= (~finished).unsqueeze(1) & (dx_all <= 0.80)
            if hasattr(env, "body_top_z") and hasattr(env, "hurdle_bar_bottom_z"):
                near_h = (~finished) & (torch.abs(dx_all[:, 0]) <= 0.30)
                margin_0 = env.hurdle_bar_bottom_z[:, 0] - env.body_top_z
                min_env_margin = torch.where(near_h, torch.minimum(min_env_margin, margin_0), min_env_margin)
            if hasattr(env, "hurdle_physical_bar_contact"):
                contact_any_0 = env.hurdle_physical_bar_contact[:, 0] | env.hurdle_physical_post_contact[:, 0]
                first_c_mask = (~finished) & contact_any_0 & (~torch.isfinite(first_contact_x))
                first_contact_x = torch.where(first_c_mask, env.base_pos[:, 0], first_contact_x)

        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            term_reason = torch.where(just_done, step_tr, term_reason)
            goal_flags |= just_done & env.finished_buf
            finish_steps = torch.where(just_done, env.episode_length_buf.to(dtype=torch.float32), finish_steps)
            if n_h > 0:
                clean_m = torch.where(just_done.unsqueeze(1), env.hurdle_cleared, clean_m)
                over_m = torch.where(just_done.unsqueeze(1), env.hurdle_over_cleared, over_m)
                under_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_cleared, under_m)
                if hasattr(env, "hurdle_indeterminate_cleared"):
                    indet_m = torch.where(just_done.unsqueeze(1), env.hurdle_indeterminate_cleared, indet_m)
                if hasattr(env, "hurdle_physical_bar_contact"):
                    phys_bar_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_bar_contact, phys_bar_m)
                    phys_post_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_post_contact, phys_post_m)
                    legacy_c_m = torch.where(just_done.unsqueeze(1), env.hurdle_legacy_contacted, legacy_c_m)
                    first_link_m = torch.where(just_done.unsqueeze(1), env.hurdle_first_contact_link, first_link_m)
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

    if not bool(finished[:k].all().item()):
        raise RuntimeError(f"evaluate_v31_condition ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

    tr_np = term_reason[:k].detach().cpu().numpy()
    if np.any((tr_np < 1) | (tr_np >= len(TERMINAL_REASON_NAMES))):
        raise RuntimeError(f"Invalid terminal reason code(s): {tr_np}")

    term_counts: Dict[str, int] = {}
    for code, name in enumerate(TERMINAL_REASON_NAMES):
        if code == 0:
            continue
        term_counts[name] = int(np.sum(tr_np == code))
    if sum(term_counts.values()) != k:
        raise RuntimeError(f"Exclusive terminal sum mismatch: {sum(term_counts.values())} != {k}")
    term_rates = {name: round(cnt / k, 4) for name, cnt in term_counts.items()}

    reached_np = reached_m[:k].detach().cpu().numpy()
    phys_any = (phys_bar_m[:k] | phys_post_m[:k]).detach().cpu().numpy()
    leg_any = legacy_c_m[:k].detach().cpu().numpy()
    confusion = {
        "phys_1_legacy_1": int(np.sum(reached_np & phys_any & leg_any)),
        "phys_1_legacy_0": int(np.sum(reached_np & phys_any & (~leg_any))),
        "phys_0_legacy_1": int(np.sum(reached_np & (~phys_any) & leg_any)),
        "phys_0_legacy_0": int(np.sum(reached_np & (~phys_any) & (~leg_any))),
    }
    fl_np = first_link_m[:k].detach().cpu().numpy()
    link_counts = {
        name: int(np.sum(reached_np & (fl_np == code)))
        for code, name in enumerate(CONTACT_LINK_NAMES)
        if code > 0
    }

    evx_np = entry_vx_m[:k].detach().cpu().numpy()
    cvx_np = cross_vx_m[:k].detach().cpu().numpy()
    under_np = under_m[:k].detach().cpu().numpy()
    g_mask = goal_flags[:k].detach().cpu().numpy()

    valid_evx = evx_np[np.isfinite(evx_np)]
    valid_cvx = cvx_np[np.isfinite(cvx_np)]
    succ_under_mask = under_np & g_mask[:, None] & np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    succ_under_ret = cvx_np[succ_under_mask] / evx_np[succ_under_mask]
    succ_under_cvx = cvx_np[succ_under_mask]

    mem_np = min_env_margin[:k].detach().cpu().numpy()
    valid_mem = mem_np[np.isfinite(mem_np)]
    fcx_np = first_contact_x[:k].detach().cpu().numpy()
    valid_fcx = fcx_np[np.isfinite(fcx_np)]

    return {
        "heights_m": [round(float(h), 3) for h in heights_m],
        "num_episodes": k,
        "goal_rate": round(float(goal_flags[:k].float().mean().item()), 4),
        "clean_rate": round(float(clean_m[:k].float().mean().item()), 4),
        "over_rate": round(float(over_m[:k].float().mean().item()), 4),
        "under_rate": round(float(under_m[:k].float().mean().item()), 4),
        "indeterminate_rate": round(float(indet_m[:k].float().mean().item()), 4),
        "unreached_rate": round(float((~reached_m[:k]).float().mean().item()), 4),
        "reached_hurdle_count": int(np.sum(reached_np)),
        "unreached_hurdle_count": int(np.sum(~reached_np)),
        "physical_bar_contact_rate": round(float(phys_bar_m[:k].float().mean().item()), 4),
        "physical_post_contact_rate": round(float(phys_post_m[:k].float().mean().item()), 4),
        "legacy_contact_rate": round(float(legacy_c_m[:k].float().mean().item()), 4),
        "contact_confusion_matrix": confusion,
        "first_contact_link_counts": link_counts,
        "mean_first_contact_base_x": round(float(np.mean(valid_fcx)), 4) if len(valid_fcx) > 0 else None,
        "exclusive_terminal_counts": term_counts,
        "exclusive_terminal_rates": term_rates,
        "mean_entry_vx_mps": round(float(np.mean(valid_evx)), 4) if len(valid_evx) > 0 else None,
        "mean_cross_vx_mps": round(float(np.mean(valid_cvx)), 4) if len(valid_cvx) > 0 else None,
        "median_successful_under_speed_retention": (
            round(float(np.median(succ_under_ret)), 4) if len(succ_under_ret) > 0 else None
        ),
        "mean_successful_under_cross_vx": (
            round(float(np.mean(succ_under_cvx)), 4) if len(succ_under_cvx) > 0 else None
        ),
        "successful_under_speed_sample_count": int(len(succ_under_ret)),
        "mean_min_body_envelope_margin_m": round(float(np.mean(valid_mem)), 4) if len(valid_mem) > 0 else None,
        "valid_margin_sample_count": int(len(valid_mem)),
        "unreached_margin_sample_count": int(k - len(valid_mem)),
        "foot_obs_saturation_rate": round(foot_sat_hits / foot_sat_total, 4) if foot_sat_total > 0 else None,
        "mean_gate_approach": round(gate_sum / gate_cnt, 4) if gate_cnt > 0 else None,
        "residual_saturation_rate": round(res_sat_hits / res_sat_total, 4) if res_sat_total > 0 else None,
    }


def select_best_v31_candidate(candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """30th-audit constrained selection across teacher / A0 / A4 candidates."""
    feasible: List[Tuple[Tuple[float, ...], str]] = []
    diagnostics: Dict[str, Dict[str, Any]] = {}

    for cname, data in candidates.items():
        sweep_map = {round(float(r["heights_m"][0]), 2): r for r in data["single_hurdle_sweep"]}
        red3 = data["red_010_x3"]

        red_single = float(sweep_map[0.10]["goal_rate"])
        red_triple = float(red3["goal_rate"])
        all_rows = list(sweep_map.values()) + [red3]
        max_fall = max(float(r["exclusive_terminal_rates"].get("physical_fall", 0.0)) for r in all_rows)
        max_bypass = max(float(r["exclusive_terminal_rates"].get("bypass", 0.0)) for r in all_rows)

        u42 = float(sweep_map.get(0.42, {}).get("under_rate", 0.0))
        u44 = float(sweep_map.get(0.44, {}).get("under_rate", 0.0))
        u46 = float(sweep_map.get(0.46, {}).get("under_rate", 0.0))
        target_under_cnt = sum(
            int(round(float(sweep_map[h]["under_rate"]) * int(sweep_map[h]["num_episodes"])))
            for h in (0.42, 0.44, 0.46)
            if h in sweep_map
        )
        rets = [
            float(sweep_map[h]["median_successful_under_speed_retention"])
            for h in (0.42, 0.44, 0.46)
            if h in sweep_map and sweep_map[h].get("median_successful_under_speed_retention") is not None
        ]
        mean_ret = float(np.mean(rets)) if rets else 0.0

        ok = (
            red_single >= 0.95
            and red_triple >= 0.75
            and max_fall <= 0.05
            and max_bypass == 0.0
            and target_under_cnt > 0
        )
        diagnostics[cname] = {
            "feasible": ok,
            "red_single": red_single,
            "red_triple": red_triple,
            "max_fall": max_fall,
            "max_bypass": max_bypass,
            "target_under_success_count": target_under_cnt,
            "u42": u42,
            "u44": u44,
            "u46": u46,
            "mean_retention": round(mean_ret, 4),
        }
        if ok:
            feasible.append(((u42, u44, u46, mean_ret, red_triple), cname))

    if not feasible:
        return {
            "selection_status": "NO_FEASIBLE_LIMBO_MODEL",
            "selected_candidate": None,
            "red_preservation_checkpoint": "model_3450.pt",
            "candidate_feasibility": diagnostics,
        }

    feasible.sort(key=lambda x: x[0], reverse=True)
    winner = feasible[0][1]
    return {
        "selection_status": "FEASIBLE_SELECTED",
        "selected_candidate": winner,
        "red_preservation_checkpoint": "model_3450.pt",
        "candidate_feasibility": diagnostics,
    }


def _record_v31_priority_video(
    base_cfg: Dict[str, Any],
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    run_dir: str,
    run_id: str,
    device: str,
) -> Dict[str, Any]:
    """Record priority MP4 (0.42m -> 0.44m -> 0.46m contactless under-clear finish) + 12 keyframes."""
    import imageio.v2 as imageio  # type: ignore
    from envs.hurdle_env import HurdleEnv
    from scripts.eval_and_record import save_keyframes_grid

    rec_cfg = copy.deepcopy(base_cfg)
    rec_cfg["env"]["num_envs"] = 1
    eval_cfg = rec_cfg.get("eval", {})
    fps = int(eval_cfg.get("video_fps", 50))

    best_frames: List[Any] = []
    best_meta: Dict[str, Any] = {"recorded": False}

    for target_h in (0.42, 0.44, 0.46):
        rec_cfg["env"]["adaptive_height"]["init_bar_heights_m"] = [target_h]
        rec_env = HurdleEnv(
            cfg=rec_cfg,
            device=device,
            show_viewer=False,
            add_camera=True,
            auto_reset=False,
            randomize_reset=True,
            use_position_mixture=False,
            use_spacing_sampling=False,
        )
        if rec_env.cam is None:
            raise RuntimeError("Recording camera failed to initialize (rec_env.cam is None).")
        max_steps = max(int(eval_cfg.get("record_max_steps", 605)), int(rec_env.max_episode_length) + 5)
        rec_env.fixed_adaptive_heights = [target_h]
        found_under_goal = False
        for attempt in range(10):
            _seed_all(32500 + int(round(target_h * 100)) * 20 + attempt)
            obs, _ = rec_env.reset()
            frames: List[Any] = []
            for _ in range(max_steps):
                rec_env.update_tracking_camera(env_idx=0)
                rgb, _, _, _ = rec_env.cam.render(rgb=True)
                frames.append(np.asarray(rgb, dtype=np.uint8))
                with torch.no_grad():
                    act = policy_fn(obs)
                obs, _, dones, _ = rec_env.step(act)
                if bool(dones[0].item()):
                    break
            is_goal = bool(rec_env.finished_buf[0].item())
            is_under = bool(rec_env.hurdle_under_cleared[0, 0].item())
            is_clean = bool(rec_env.hurdle_cleared[0, 0].item())
            term_code = int(rec_env.last_terminal_reason[0].item())
            meta = {
                "recorded": True,
                "bar_height_m": target_h,
                "attempt": attempt,
                "goal": is_goal,
                "clean": is_clean,
                "under_clear": is_under,
                "over_clear": bool(rec_env.hurdle_over_cleared[0, 0].item()),
                "terminal_reason": decode_terminal_reason(term_code),
                "final_x_m": round(float(rec_env.base_pos[0, 0].item()), 3),
                "num_frames": len(frames),
            }
            if is_goal and is_under and is_clean:
                best_frames = frames
                best_meta = meta
                found_under_goal = True
                break
            if not best_frames or (is_goal and not best_meta.get("goal", False)):
                best_frames = frames
                best_meta = meta
        del rec_env
        if found_under_goal:
            break

    if not best_frames:
        raise RuntimeError("Priority video recording produced 0 frames!")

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


def _find_numeric_ckpts(run_dir: str) -> List[str]:
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    numeric: List[Tuple[int, str]] = []
    for p in ckpts:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        if m:
            numeric.append((int(m.group(1)), p))
    numeric.sort(key=lambda x: x[0])
    return [p for _, p in numeric]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v3.1 D0 & A0/A4 Compare Diagnostic.")
    parser.add_argument("--mode", choices=["d0", "compare"], required=True)
    parser.add_argument("--config-a0", type=str, default="configs/stage3a_v31_a0_control.yaml")
    parser.add_argument("--config-a4", type=str, default="configs/stage3a_v31_a4_gated.yaml")
    parser.add_argument("--teacher-checkpoint", type=str, required=True, help="Frozen v3 teacher model_3450.pt")
    parser.add_argument("--secondary-checkpoint", type=str, default=None, help="Optional model_3430.pt for D0")
    parser.add_argument("--run-dir-a0", type=str, default=None)
    parser.add_argument("--run-dir-a4", type=str, default=None)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=32100)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.isfile(args.teacher_checkpoint):
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_checkpoint}")

    with open(args.config_a4, "r", encoding="utf-8") as f:
        cfg_a4 = yaml.safe_load(f)
    with open(args.config_a0, "r", encoding="utf-8") as f:
        cfg_a0 = yaml.safe_load(f)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    single_cfg = copy.deepcopy(cfg_a4)
    single_cfg["env"]["num_envs"] = int(args.num_episodes)
    single_env = HurdleEnv(
        cfg=single_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )

    if args.mode == "d0":
        models_to_eval: List[Tuple[str, str]] = [("teacher_3450", args.teacher_checkpoint)]
        if args.secondary_checkpoint and os.path.isfile(args.secondary_checkpoint):
            models_to_eval.append(("v3_3430", args.secondary_checkpoint))

        d0_report: Dict[str, Any] = {
            "mode": "v31_d0",
            "run_id": args.run_id,
            "seed": int(args.seed),
            "num_episodes": int(args.num_episodes),
            "post_height_m": float(cfg_a4["env"]["adaptive_height"].get("post_height_m", 0.60)),
            **CONTACT_BACKEND_META,
            "models": {},
        }
        for tag, ckpt_path in models_to_eval:
            pol_fn, mod_obj, pol_mode = load_v31_policy_bundle(
                ckpt_path, cfg_a4, single_env.num_obs, single_env.num_actions, device
            )
            rows: List[Dict[str, Any]] = []
            for h_m in D0_HEIGHTS:
                h_seed = int(args.seed) + V31_HEIGHT_SEED_OFFSETS[round(h_m, 2)]
                r = evaluate_v31_condition(single_env, pol_fn, mod_obj, [h_m], args.num_episodes, seed=h_seed)
                rows.append(r)
                print(
                    f"[V3.1-D0:{tag}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} over={r['over_rate']:.2f} "
                    f"under={r['under_rate']:.2f} bar_c={r['physical_bar_contact_rate']:.2f} "
                    f"sat={r['foot_obs_saturation_rate']} margin_n={r['valid_margin_sample_count']}"
                )
            d0_report["models"][tag] = {
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_sha256": _sha256_file(ckpt_path),
                "policy_mode": pol_mode,
                "single_hurdle_sweep": rows,
            }
        _atomic_write_json(args.output_json, d0_report)
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        print(f"[V3.1-D0] Saved report to {args.output_json}")
        return

    # Mode compare: Teacher 3450 vs A0 final (+25) vs A4 (+10..+50, model_best)
    if not args.run_dir_a0 or not args.run_dir_a4:
        raise ValueError("--run-dir-a0 and --run-dir-a4 are required for --mode compare")

    red3_cfg = _make_red3_cfg(cfg_a4, num_envs=args.num_episodes)
    red3_env = HurdleEnv(
        cfg=red3_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )

    eval_queue: List[Tuple[str, str, Dict[str, Any]]] = [
        ("teacher_3450", args.teacher_checkpoint, cfg_a4),
    ]
    a0_ckpts = _find_numeric_ckpts(args.run_dir_a0)
    if a0_ckpts:
        eval_queue.append((f"A0_{os.path.basename(a0_ckpts[-1])}", a0_ckpts[-1], cfg_a0))

    a4_ckpts = _find_numeric_ckpts(args.run_dir_a4)
    for p in a4_ckpts:
        eval_queue.append((f"A4_{os.path.basename(p)}", p, cfg_a4))
    a4_best = os.path.join(args.run_dir_a4, "model_best.pt")
    if os.path.exists(a4_best):
        eval_queue.append(("A4_model_best.pt", a4_best, cfg_a4))

    candidates_out: Dict[str, Dict[str, Any]] = {}
    ckpt_lookup: Dict[str, Tuple[str, Dict[str, Any]]] = {}

    for cname, ckpt_path, c_cfg in eval_queue:
        ckpt_lookup[cname] = (ckpt_path, c_cfg)
        pol_fn, mod_obj, pol_mode = load_v31_policy_bundle(
            ckpt_path, c_cfg, single_env.num_obs, single_env.num_actions, device
        )
        sweep_res: List[Dict[str, Any]] = []
        for h_m in COMPARE_HEIGHTS:
            h_seed = int(args.seed) + V31_HEIGHT_SEED_OFFSETS[round(h_m, 2)]
            r = evaluate_v31_condition(single_env, pol_fn, mod_obj, [h_m], args.num_episodes, seed=h_seed)
            sweep_res.append(r)
            print(
                f"[V3.1-CMP:{cname}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} under={r['under_rate']:.2f} "
                f"bar_c={r['physical_bar_contact_rate']:.2f} gate={r['mean_gate_approach']} "
                f"ret={r['median_successful_under_speed_retention']}"
            )
        red3_res = evaluate_v31_condition(
            red3_env, pol_fn, mod_obj, [0.10, 0.10, 0.10], args.num_episodes, seed=args.seed + 999
        )
        print(f"[V3.1-CMP:{cname}] red_010x3 | goal={red3_res['goal_rate']:.2f} over={red3_res['over_rate']:.2f}")
        candidates_out[cname] = {
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "policy_mode": pol_mode,
            "single_hurdle_sweep": sweep_res,
            "red_010_x3": red3_res,
        }

    selection = select_best_v31_candidate(candidates_out)
    compare_report: Dict[str, Any] = {
        "mode": "v31_compare",
        "run_id": args.run_id,
        "seed": int(args.seed),
        "num_episodes": int(args.num_episodes),
        **CONTACT_BACKEND_META,
        "selection": selection,
        "candidates": candidates_out,
        "recording_status": "pending",
        "video_metadata": None,
    }
    _atomic_write_json(args.output_json, compare_report)

    chosen_name = selection["selected_candidate"] or (f"A4_{os.path.basename(a4_ckpts[-1])}" if a4_ckpts else "teacher_3450")
    summary_path = os.path.join(args.run_dir_a4, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg_a4.get("stage", "stage3a_v31_a4_gated")),
        "selection_status": selection["selection_status"],
        "selected_candidate": selection["selected_candidate"],
        "recorded_candidate": chosen_name,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "selected_results": candidates_out[chosen_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        shutil.copy2(summary_path, os.path.join(args.audit_inbox_dir, os.path.basename(summary_path)))

    # Plot A4 learning curve
    hist_path = os.path.join(args.run_dir_a4, "training_history.json")
    lc_path = os.path.join(args.run_dir_a4, f"{args.run_id}_learning_curve.png")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"Expected A4 training_history.json not found: {hist_path}")
    from scripts.eval_and_record import plot_learning_curve

    ok_lc = plot_learning_curve(hist_path, lc_path, args.run_id, str(cfg_a4["stage"]))
    if not ok_lc or not os.path.exists(lc_path) or os.path.getsize(lc_path) == 0:
        raise RuntimeError(f"Failed to generate A4 learning curve PNG: {lc_path}")
    if args.audit_inbox_dir:
        shutil.copy2(lc_path, os.path.join(args.audit_inbox_dir, os.path.basename(lc_path)))

    # Record priority video (0.42m -> 0.44m -> 0.46m contactless under-clear)
    rec_ckpt, rec_cfg = ckpt_lookup[chosen_name]
    rec_pol, _, _ = load_v31_policy_bundle(rec_ckpt, rec_cfg, single_env.num_obs, single_env.num_actions, device)
    del single_env
    del red3_env
    video_meta = _record_v31_priority_video(rec_cfg, rec_pol, args.run_dir_a4, args.run_id, device)

    compare_report["recording_status"] = "complete"
    compare_report["video_metadata"] = video_meta
    _atomic_write_json(args.output_json, compare_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_metadata"] = video_meta
    _atomic_write_json(summary_path, summary_payload)

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        for src in [
            args.output_json,
            summary_path,
            video_meta.get("video_path"),
            video_meta.get("keyframes_path"),
        ]:
            if src and os.path.exists(src):
                shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))
    print(f"[V3.1-CMP] Completed. status={selection['selection_status']}, recorded={chosen_name}, video={video_meta}")


if __name__ == "__main__":
    main()
