"""Stage 3A-v3 Phase V3-P0 & V3-P1 Diagnostic, Evaluation, and Video Recording Script."""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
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

from envs.hurdle_env import CONTACT_LINK_NAMES, TERMINAL_REASON_NAMES  # noqa: E402
from models.residual_actor_critic import ResidualActorCritic  # noqa: E402


P0_SINGLE_HEIGHTS: List[float] = [0.10, 0.34, 0.36, 0.38, 0.42]
P1_SINGLE_HEIGHTS: List[float] = [0.10, 0.34, 0.36, 0.38, 0.40, 0.42]

# Unified height -> seed offset table so P0 and P1 share identical per-height seeds
HEIGHT_SEED_OFFSETS: Dict[float, int] = {
    0.10: 0,
    0.34: 17,
    0.36: 34,
    0.38: 51,
    0.40: 68,
    0.42: 85,
}

CONTACT_BACKEND_META: Dict[str, Any] = {
    "contact_backend": "multi_proxy_geometry_v3",
    "solver_contact_verified": False,
}


def decode_terminal_reason(code: int) -> str:
    """Safely decode an integer terminal reason code from tuple TERMINAL_REASON_NAMES."""
    idx = int(code)
    if 0 <= idx < len(TERMINAL_REASON_NAMES):
        return TERMINAL_REASON_NAMES[idx]
    raise ValueError(f"Invalid terminal reason code {code}; expected 0..{len(TERMINAL_REASON_NAMES) - 1}")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp_path, path)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _forward_mlp_from_sd(sd: Dict[str, torch.Tensor], prefix: str, x: torch.Tensor) -> torch.Tensor:
    layer_indices = sorted(
        {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith(f"{prefix}.") and k.endswith(".weight") and k.split(".")[1].isdigit()
        }
    )
    h = x
    for pos, idx in enumerate(layer_indices):
        w = sd[f"{prefix}.{idx}.weight"].to(device=h.device, dtype=h.dtype)
        b = sd[f"{prefix}.{idx}.bias"].to(device=h.device, dtype=h.dtype)
        h = torch.nn.functional.linear(h, w, b)
        if pos < len(layer_indices) - 1:
            h = torch.nn.functional.elu(h)
    return h


def build_v2_obs_from_v3(obs_92: torch.Tensor, ref_height_m: float = 0.10) -> torch.Tensor:
    """Reconstruct exact 88-dim Stage 3A-v2 observation from 92-dim Stage 3A-v3 observation.

    In Stage 3A-v2, col 51 was actual bar height (or 0.10m on red) and cols 60..63 were
    clamped `(sole_z - actual_h) / 0.15` (with ref_height_m fallback when inactive),
    followed by 4 trailing dims: [t_top_norm, t_bot_norm, n_top_norm, bar_type].
    Here obs_92[..., 60:64] holds unclipped `sole_z / 0.15` when active.
    """
    base_84 = obs_92[..., :84].clone()
    has_act = obs_92[..., 52] > 0.5
    actual_h = obs_92[..., 51]
    # Reconstruct v2 col 51 (ref_height_m when v2 was trained with stale 0.10m, or actual_h)
    ref_h = torch.full_like(actual_h, float(ref_height_m))
    base_84[..., 51] = torch.where(has_act, ref_h, torch.zeros_like(actual_h))
    margin_ref = torch.clamp(obs_92[..., 60:64] - (float(ref_height_m) / 0.15), -1.0, 1.0)
    base_84[..., 60:64] = torch.where(has_act.unsqueeze(-1), margin_ref, torch.zeros_like(margin_ref))

    t_top_norm = obs_92[..., 84:85]
    t_top_m = t_top_norm * 0.15 + 0.20
    t_bot_m = torch.clamp(t_top_m - 0.03, min=0.0)
    t_bot_norm = torch.where(
        has_act.unsqueeze(-1),
        torch.clamp((t_bot_m - 0.17) / 0.15, -1.5, 1.5),
        torch.zeros_like(t_bot_m),
    )
    n_top_norm = obs_92[..., 85:86]
    bar_type = torch.where(
        t_top_m <= 0.14,
        torch.full_like(t_top_m, -1.0),
        torch.where(t_top_m >= 0.26, torch.ones_like(t_top_m), torch.zeros_like(t_top_m)),
    )
    bar_type = torch.where(has_act.unsqueeze(-1), bar_type, torch.zeros_like(bar_type))
    return torch.cat([base_84, t_top_norm, t_bot_norm, n_top_norm, bar_type], dim=-1)


def load_policy_callable(
    ckpt_path: str,
    cfg: Dict[str, Any],
    env_num_obs: int,
    num_actions: int,
    device: str,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], str]:
    """Load any checkpoint (Residual 92-dim, Parent 84-dim, or Stage 3A-v2 88-dim) as a deterministic callable."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    res_cfg = cfg.get("residual_policy", {}) or {}
    parent_obs_dim = int(res_cfg.get("parent_obs_dim", 84))
    parent_hidden = tuple(res_cfg.get("parent_hidden_dims", [512, 256, 128]))
    res_hidden = tuple(res_cfg.get("residual_hidden_dims", [256, 256, 128]))
    critic_hidden = tuple(res_cfg.get("critic_hidden_dims", [512, 256, 128]))
    residual_scale = float(res_cfg.get("residual_scale", 0.50))
    parent_ref_h = float(res_cfg.get("parent_ref_height_m", 0.10))

    if any(k.startswith("parent_actor.") for k in sd.keys()):
        ac = ResidualActorCritic(
            num_obs=env_num_obs,
            parent_obs_dim=parent_obs_dim,
            num_actions=num_actions,
            parent_hidden_dims=parent_hidden,
            residual_hidden_dims=res_hidden,
            critic_hidden_dims=critic_hidden,
            residual_scale=residual_scale,
            parent_ref_height_m=parent_ref_h,
        ).to(device)
        ac.load_state_dict(sd, strict=True)
        ac.eval()
        return ac.act_inference, "residual_92"

    src_dim = int(sd["actor.0.weight"].shape[1])
    if src_dim == 84 and env_num_obs == 92:
        ac = ResidualActorCritic(
            num_obs=92,
            parent_obs_dim=84,
            num_actions=num_actions,
            parent_hidden_dims=parent_hidden,
            residual_hidden_dims=res_hidden,
            critic_hidden_dims=critic_hidden,
            residual_scale=residual_scale,
            parent_ref_height_m=parent_ref_h,
        ).to(device)
        ac.load_parent_checkpoint(ckpt_path, device=device)
        ac.eval()
        return ac.act_inference, "transferred_parent_84_to_92"

    sd_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in sd.items() if isinstance(v, torch.Tensor)}

    def _legacy_policy(obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if obs.shape[1] == src_dim:
                x = obs
            elif src_dim == 88 and obs.shape[1] == 92:
                x = build_v2_obs_from_v3(obs, ref_height_m=parent_ref_h)
            else:
                raise ValueError(f"Unsupported legacy obs conversion: env_obs={obs.shape[1]} -> ckpt_obs={src_dim}")
            return _forward_mlp_from_sd(sd_dev, "actor", x)

    return _legacy_policy, f"legacy_{src_dim}"


def evaluate_condition(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    heights_m: List[float],
    num_episodes: int,
    seed: int,
) -> Dict[str, Any]:
    """Run num_episodes parallel evaluations at fixed heights_m with strict exclusive terminal & confusion breakdown."""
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

    max_steps = int(env.max_episode_length) + 5
    for _ in range(max_steps):
        if bool(finished[:k].all().item()):
            break
        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, extras = env.step(actions)

        active_ep = ~finished
        if n_h > 0:
            dx_all = env.hurdle_initial_x - env.base_pos[:, 0:1]
            reached_m |= active_ep.unsqueeze(1) & (dx_all <= 0.80)
            if hasattr(env, "body_top_z") and hasattr(env, "hurdle_bar_bottom_z"):
                near_h = active_ep & (torch.abs(dx_all[:, 0]) <= 0.30)
                margin_0 = env.hurdle_bar_bottom_z[:, 0] - env.body_top_z
                min_env_margin = torch.where(near_h, torch.minimum(min_env_margin, margin_0), min_env_margin)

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

    # Strict termination integrity check (no fake timeout coercion)
    if not bool(finished[:k].all().item()):
        unfinished_cnt = int((~finished[:k]).sum().item())
        raise RuntimeError(f"evaluate_condition ended with {unfinished_cnt}/{k} unfinished episodes!")

    tr_np = term_reason[:k].detach().cpu().numpy()
    if np.any((tr_np < 1) | (tr_np >= len(TERMINAL_REASON_NAMES))):
        bad_vals = sorted(set(int(v) for v in tr_np[(tr_np < 1) | (tr_np >= len(TERMINAL_REASON_NAMES))]))
        raise RuntimeError(f"Invalid terminal reason code(s) detected: {bad_vals}")

    term_counts: Dict[str, int] = {}
    for code, name in enumerate(TERMINAL_REASON_NAMES):
        if code == 0:
            continue
        term_counts[name] = int(np.sum(tr_np == code))
    if sum(term_counts.values()) != k:
        raise RuntimeError(f"Exclusive terminal sum mismatch: {sum(term_counts.values())} != {k}")
    term_rates = {name: round(cnt / k, 4) for name, cnt in term_counts.items()}

    # Confusion matrix strictly over REACHED hurdles (unreached excluded from true negatives)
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
    # Speed retention strictly for successful Under-clear + Goal + entry_vx >= 1.30
    succ_under_mask = under_np & g_mask[:, None] & np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    succ_under_ret = cvx_np[succ_under_mask] / evx_np[succ_under_mask]
    succ_under_cvx = cvx_np[succ_under_mask]

    mem_np = min_env_margin[:k].detach().cpu().numpy()
    valid_mem = mem_np[np.isfinite(mem_np)]
    f_sec = finish_steps[:k].detach().cpu().numpy() * float(env.dt)
    valid_ft = f_sec[g_mask]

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
        "mean_finish_time_sec": round(float(np.mean(valid_ft)), 4) if len(valid_ft) > 0 else None,
    }


def _make_red3_cfg(base_cfg: Dict[str, Any], num_envs: int) -> Dict[str, Any]:
    """Match Stage 2C 3-hurdle regression course geometry exactly (length=20m, finish=16m, ep=18s)."""
    cfg3 = copy.deepcopy(base_cfg)
    cfg3["env"]["num_envs"] = int(num_envs)
    cfg3["env"]["episode_length_s"] = 18.0
    cfg3["env"]["spacing_sampling"] = {"enabled": False}
    cfg3["env"]["adaptive_height"]["init_bar_heights_m"] = [0.10, 0.10, 0.10]
    cfg3["env"]["adaptive_height"]["scenario_sampling"] = [{"heights_m": [0.10, 0.10, 0.10], "prob": 1.0}]
    cfg3["track"]["length_m"] = 20.0
    cfg3["track"]["hurdle_positions"] = [5.0, 8.5, 12.0]
    cfg3["track"]["finish_line_x"] = 16.0
    return cfg3


def _record_priority_video(
    base_cfg: Dict[str, Any],
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    run_dir: str,
    run_id: str,
    device: str,
) -> Dict[str, Any]:
    """Record priority MP4 (0.42m / 0.38m contactless under-clear finish) + 12-frame keyframes.png."""
    import imageio.v2 as imageio  # type: ignore
    from envs.hurdle_env import HurdleEnv
    from scripts.eval_and_record import save_keyframes_grid

    rec_cfg = copy.deepcopy(base_cfg)
    rec_cfg["env"]["num_envs"] = 1
    eval_cfg = rec_cfg.get("eval", {})
    fps = int(eval_cfg.get("video_fps", 50))

    best_frames: List[Any] = []
    best_meta: Dict[str, Any] = {"recorded": False}

    for target_h in (0.42, 0.38):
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
            _seed_all(31500 + int(round(target_h * 100)) * 20 + attempt)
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
        raise RuntimeError(f"Failed to generate keyframes contact sheet: {kf_path}")

    best_meta["video_path"] = mp4_path
    best_meta["keyframes_path"] = kf_path
    return best_meta


def _find_p1_checkpoints(run_dir: str) -> List[str]:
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
    parser = argparse.ArgumentParser(description="Stage 3A-v3 Phase P0/P1 diagnostic & recorder.")
    parser.add_argument("--mode", choices=["p0", "p1"], required=True)
    parser.add_argument("--config", type=str, default="configs/stage3a_v3_p1_single_limbo.yaml")
    parser.add_argument("--v2-checkpoint", type=str, default=None, help="Stage 3A-v2 model_3558.pt for P0.")
    parser.add_argument("--parent-checkpoint", type=str, default=None, help="Stage 2C V7-E1 model_3409.pt for P0.")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID for P1.")
    parser.add_argument("--run-dir", type=str, default=None, help="Run directory containing checkpoints for P1.")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=31200)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Pre-flight validation BEFORE gs.init
    if args.mode == "p0":
        if not args.v2_checkpoint or not os.path.isfile(args.v2_checkpoint):
            raise FileNotFoundError(f"P0 requires valid --v2-checkpoint, got: {args.v2_checkpoint}")
        if not args.parent_checkpoint or not os.path.isfile(args.parent_checkpoint):
            raise FileNotFoundError(f"P0 requires valid --parent-checkpoint, got: {args.parent_checkpoint}")
        expected_sha = (cfg.get("train") or {}).get("expected_parent_sha256")
        if expected_sha:
            actual_sha = _sha256_file(args.parent_checkpoint)
            if actual_sha.lower() != str(expected_sha).lower():
                raise RuntimeError(
                    f"Parent checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
    else:
        if not args.run_dir or not args.run_id:
            raise ValueError("--run-dir and --run-id are required for --mode p1")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    single_cfg = copy.deepcopy(cfg)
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

    red3_cfg = _make_red3_cfg(cfg, num_envs=args.num_episodes)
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

    if args.mode == "p0":
        models_to_eval: List[Tuple[str, str]] = [
            ("stage3a_v2_3558", args.v2_checkpoint),
            ("v7e1_3409_transferred", args.parent_checkpoint),
        ]
        results: Dict[str, Any] = {
            "mode": "p0",
            "config": args.config,
            "seed": int(args.seed),
            "num_episodes": int(args.num_episodes),
            **CONTACT_BACKEND_META,
            "models": {},
        }
        for tag, ckpt_path in models_to_eval:
            pol_fn, pol_mode = load_policy_callable(
                ckpt_path, cfg, env_num_obs=single_env.num_obs, num_actions=single_env.num_actions, device=device
            )
            single_res: List[Dict[str, Any]] = []
            for h_m in P0_SINGLE_HEIGHTS:
                h_seed = int(args.seed) + HEIGHT_SEED_OFFSETS[round(h_m, 2)]
                r = evaluate_condition(single_env, pol_fn, [h_m], args.num_episodes, seed=h_seed)
                single_res.append(r)
                print(
                    f"[P0:{tag}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} over={r['over_rate']:.2f} "
                    f"under={r['under_rate']:.2f} bar_c={r['physical_bar_contact_rate']:.2f} "
                    f"leg_c={r['legacy_contact_rate']:.2f} conf={r['contact_confusion_matrix']}"
                )
            red3_res = evaluate_condition(red3_env, pol_fn, [0.10, 0.10, 0.10], args.num_episodes, seed=args.seed + 999)
            print(f"[P0:{tag}] red_010x3 | goal={red3_res['goal_rate']:.2f} over={red3_res['over_rate']:.2f}")
            results["models"][tag] = {
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_sha256": _sha256_file(ckpt_path),
                "policy_mode": pol_mode,
                "single_hurdle_sweep": single_res,
                "red_010_x3": red3_res,
            }

        _atomic_write_json(args.output_json, results)
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        print(f"[P0] Saved report to {args.output_json}")
        return

    # Mode P1: evaluate all checkpoints, save P1 JSON & pending summary.json BEFORE recording
    ckpts = _find_p1_checkpoints(args.run_dir)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {args.run_dir}")

    p1_report: Dict[str, Any] = {
        "mode": "p1",
        "run_id": args.run_id,
        "config": args.config,
        "seed": int(args.seed),
        "num_episodes": int(args.num_episodes),
        **CONTACT_BACKEND_META,
        "checkpoints": {},
        "selected_checkpoint": None,
        "recording_status": "pending",
        "video_metadata": None,
    }

    best_score = -1.0
    best_ckpt_path = ckpts[-1]
    best_ckpt_name = os.path.basename(best_ckpt_path)

    for ckpt_path in ckpts:
        cname = os.path.basename(ckpt_path)
        pol_fn, pol_mode = load_policy_callable(
            ckpt_path, cfg, env_num_obs=single_env.num_obs, num_actions=single_env.num_actions, device=device
        )
        sweep_res: List[Dict[str, Any]] = []
        for h_m in P1_SINGLE_HEIGHTS:
            h_seed = int(args.seed) + HEIGHT_SEED_OFFSETS[round(h_m, 2)]
            r = evaluate_condition(single_env, pol_fn, [h_m], args.num_episodes, seed=h_seed)
            sweep_res.append(r)
            print(
                f"[P1:{cname}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} over={r['over_rate']:.2f} "
                f"under={r['under_rate']:.2f} bar_c={r['physical_bar_contact_rate']:.2f} "
                f"succ_under_ret={r['median_successful_under_speed_retention']}"
            )
        red3_res = evaluate_condition(red3_env, pol_fn, [0.10, 0.10, 0.10], args.num_episodes, seed=args.seed + 999)
        print(f"[P1:{cname}] red_010x3 | goal={red3_res['goal_rate']:.2f} over={red3_res['over_rate']:.2f}")

        high_under = [r["under_rate"] for r in sweep_res if r["heights_m"][0] >= 0.38]
        low_goal = [r["goal_rate"] for r in sweep_res if r["heights_m"][0] <= 0.10]
        score = (sum(high_under) / max(len(high_under), 1)) * 0.7 + (sum(low_goal) / max(len(low_goal), 1)) * 0.3
        if score > best_score:
            best_score = score
            best_ckpt_path = ckpt_path
            best_ckpt_name = cname

        p1_report["checkpoints"][cname] = {
            "policy_mode": pol_mode,
            "single_hurdle_sweep": sweep_res,
            "red_010_x3": red3_res,
            "selection_score": round(score, 4),
        }

    p1_report["selected_checkpoint"] = best_ckpt_name

    # Atomic save of P1 JSON and pending summary.json BEFORE recording so results are never lost
    _atomic_write_json(args.output_json, p1_report)
    summary_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v3_p1_single_limbo")),
        "checkpoint_used": best_ckpt_name,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "selected_results": p1_report["checkpoints"][best_ckpt_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        shutil.copy2(summary_path, os.path.join(args.audit_inbox_dir, os.path.basename(summary_path)))

    # Plot learning curve (must succeed when training_history.json exists)
    hist_path = os.path.join(args.run_dir, "training_history.json")
    lc_path = os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"Expected training_history.json not found: {hist_path}")
    from scripts.eval_and_record import plot_learning_curve

    ok_lc = plot_learning_curve(hist_path, lc_path, args.run_id, str(cfg["stage"]))
    if not ok_lc or not os.path.exists(lc_path) or os.path.getsize(lc_path) == 0:
        raise RuntimeError(f"Failed to generate learning curve PNG: {lc_path}")
    if args.audit_inbox_dir:
        shutil.copy2(lc_path, os.path.join(args.audit_inbox_dir, os.path.basename(lc_path)))

    # Record priority MP4 & keyframes for selected checkpoint
    best_pol, _ = load_policy_callable(
        best_ckpt_path, cfg, env_num_obs=single_env.num_obs, num_actions=single_env.num_actions, device=device
    )
    del single_env
    del red3_env
    video_meta = _record_priority_video(cfg, best_pol, args.run_dir, args.run_id, device)

    p1_report["recording_status"] = "complete"
    p1_report["video_metadata"] = video_meta
    _atomic_write_json(args.output_json, p1_report)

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
    print(f"[P1] Completed. Selected={best_ckpt_name}, video={video_meta}")


if __name__ == "__main__":
    main()
