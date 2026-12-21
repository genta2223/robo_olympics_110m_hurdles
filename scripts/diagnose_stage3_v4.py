"""Stage 3A-v4 Phase V4-D0 (3450 vs Stage1 Flat 498) & V4-L2 Limbo Specialist Evaluation & Recording."""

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
    _forward_mlp_from_sd,
    _seed_all,
    _sha256_file,
    decode_terminal_reason,
)
from scripts.train import find_stage1_flat_checkpoint  # noqa: E402


V4_D0_HEIGHTS: List[float] = [0.10, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.55]
V4_LIMBO_HEIGHTS: List[float] = [0.36, 0.38, 0.40, 0.42, 0.44, 0.46]

V4_HEIGHT_SEED_OFFSETS: Dict[float, int] = {
    0.10: 0,
    0.36: 13,
    0.38: 26,
    0.40: 39,
    0.42: 52,
    0.44: 65,
    0.46: 78,
    0.48: 91,
    0.50: 104,
    0.55: 117,
}


def load_v4_policy(
    ckpt_path: str,
    cfg: Dict[str, Any],
    env_num_obs: int,
    num_actions: int,
    device: str,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], str]:
    """Load any v4 policy (92-dim MLP limbo specialist, 53-dim Stage 1 flat parent, or v3 Residual teacher)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    res_cfg = cfg.get("residual_policy", {}) or {}

    if any(k.startswith("teacher.parent_actor.") for k in sd.keys()):
        ac_g = GatedSecondResidualActorCritic(num_obs=env_num_obs, num_actions=num_actions).to(device)
        ac_g.load_state_dict(sd, strict=True)
        ac_g.eval()
        return ac_g.act_inference, "gated_v31"

    if any(k.startswith("parent_actor.") for k in sd.keys()):
        ac_v3 = ResidualActorCritic(
            num_obs=env_num_obs,
            parent_obs_dim=int(res_cfg.get("parent_obs_dim", 84)),
            num_actions=num_actions,
            residual_scale=float(res_cfg.get("residual_scale", 0.50)),
            parent_ref_height_m=float(res_cfg.get("parent_ref_height_m", 0.10)),
        ).to(device)
        ac_v3.load_state_dict(sd, strict=True)
        ac_v3.eval()
        return ac_v3.act_inference, "residual_v3_teacher"

    src_dim = int(sd["actor.0.weight"].shape[1])
    sd_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in sd.items() if isinstance(v, torch.Tensor)}

    if src_dim == env_num_obs:
        def _mlp_92(obs: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return _forward_mlp_from_sd(sd_dev, "actor", obs)

        return _mlp_92, f"mlp_{src_dim}"

    if src_dim == 53:
        def _flat_53(obs: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                o53 = obs[:, :53].clone()
                # Stage 1 flat-track policy expects no active hurdle: col 50=1.0, col 51=0.0, col 52=0.0
                o53[:, 50] = 1.0
                o53[:, 51] = 0.0
                o53[:, 52] = 0.0
                return _forward_mlp_from_sd(sd_dev, "actor", o53)

        return _flat_53, "flat_expert_53"

    raise ValueError(f"Unsupported checkpoint obs dim {src_dim} for env_num_obs={env_num_obs}")


def evaluate_v4_condition(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    heights_m: List[float],
    num_episodes: int,
    seed: int,
) -> Dict[str, Any]:
    """Evaluate N parallel episodes with v3.1 vs v4 local-overlap under metrics and missed_crossing cause breakdown."""
    _seed_all(seed)
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()

    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    k = min(int(num_episodes), n_envs)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    term_reason = torch.zeros(n_envs, device=env.device, dtype=torch.long)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)

    clean_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_v31_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_v4_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    missed_bits_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.long)
    phys_bar_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_post_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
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

        if n_h > 0:
            dx_all = env.hurdle_initial_x - env.base_pos[:, 0:1]
            reached_m |= (~finished).unsqueeze(1) & (dx_all <= 0.80)
            if hasattr(env, "body_top_z") and hasattr(env, "hurdle_bar_bottom_z"):
                near_h = (~finished) & (torch.abs(dx_all[:, 0]) <= 0.30)
                margin_0 = env.hurdle_bar_bottom_z[:, 0] - env.body_top_z
                min_env_margin = torch.where(near_h, torch.minimum(min_env_margin, margin_0), min_env_margin)

        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            term_reason = torch.where(just_done, step_tr, term_reason)
            goal_flags |= just_done & env.finished_buf
            if n_h > 0:
                clean_m = torch.where(just_done.unsqueeze(1), env.hurdle_cleared, clean_m)
                over_m = torch.where(just_done.unsqueeze(1), env.hurdle_over_cleared, over_m)
                under_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_cleared, under_m)
                if hasattr(env, "hurdle_under_v31_cleared"):
                    under_v31_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_v31_cleared, under_v31_m)
                    under_v4_m = torch.where(just_done.unsqueeze(1), env.hurdle_under_v4_local_cleared, under_v4_m)
                if hasattr(env, "hurdle_missed_cause_bits"):
                    missed_bits_m = torch.where(just_done.unsqueeze(1), env.hurdle_missed_cause_bits, missed_bits_m)
                if hasattr(env, "hurdle_physical_bar_contact"):
                    phys_bar_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_bar_contact, phys_bar_m)
                    phys_post_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_post_contact, phys_post_m)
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
        raise RuntimeError(f"evaluate_v4_condition ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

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

    mb_np = missed_bits_m[:k].detach().cpu().numpy()
    missed_mask = tr_np[:, None] == 8  # missed_crossing code == 8
    missed_causes = {
        "total_missed_crossing": int(np.sum(missed_mask)),
        "no_base_cross": int(np.sum(missed_mask & ((mb_np & 1) != 0))),
        "global_envelope_violation": int(np.sum(missed_mask & ((mb_np & 2) != 0))),
        "local_envelope_violation": int(np.sum(missed_mask & ((mb_np & 4) != 0))),
        "feet_not_exited": int(np.sum(missed_mask & ((mb_np & 8) != 0))),
    }

    reached_np = reached_m[:k].detach().cpu().numpy()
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
    succ_under_mask = under_np & g_mask[:, None] & np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    succ_under_ret = cvx_np[succ_under_mask] / evx_np[succ_under_mask]
    succ_under_cvx = cvx_np[succ_under_mask]

    mem_np = min_env_margin[:k].detach().cpu().numpy()
    valid_mem = mem_np[np.isfinite(mem_np)]

    return {
        "heights_m": [round(float(h), 3) for h in heights_m],
        "num_episodes": k,
        "goal_rate": round(float(goal_flags[:k].float().mean().item()), 4),
        "clean_rate": round(float(clean_m[:k].float().mean().item()), 4),
        "over_rate": round(float(over_m[:k].float().mean().item()), 4),
        "under_rate": round(float(under_m[:k].float().mean().item()), 4),
        "under_v31_rate": round(float(under_v31_m[:k].float().mean().item()), 4),
        "under_v4_local_rate": round(float(under_v4_m[:k].float().mean().item()), 4),
        "physical_bar_contact_rate": round(float(phys_bar_m[:k].float().mean().item()), 4),
        "physical_post_contact_rate": round(float(phys_post_m[:k].float().mean().item()), 4),
        "first_contact_link_counts": link_counts,
        "missed_crossing_causes": missed_causes,
        "exclusive_terminal_counts": term_counts,
        "exclusive_terminal_rates": term_rates,
        "median_successful_under_speed_retention": (
            round(float(np.median(succ_under_ret)), 4) if len(succ_under_ret) > 0 else None
        ),
        "mean_successful_under_cross_vx": (
            round(float(np.mean(succ_under_cvx)), 4) if len(succ_under_cvx) > 0 else None
        ),
        "successful_under_speed_sample_count": int(len(succ_under_ret)),
        "mean_min_body_envelope_margin_m": round(float(np.mean(valid_mem)), 4) if len(valid_mem) > 0 else None,
        "valid_margin_sample_count": int(len(valid_mem)),
    }


def _record_v4_priority_video(
    base_cfg: Dict[str, Any],
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    run_dir: str,
    run_id: str,
    device: str,
) -> Dict[str, Any]:
    """Record priority MP4 (0.42m -> 0.44m -> 0.46m contactless high-speed under-clear) + 12 keyframes."""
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
            _seed_all(34500 + int(round(target_h * 100)) * 20 + attempt)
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
    parser = argparse.ArgumentParser(description="Stage 3A-v4 D0 & Limbo Specialist Eval/Recorder.")
    parser.add_argument("--mode", choices=["d0", "limbo_eval"], required=True)
    parser.add_argument("--config", type=str, default="configs/stage3a_v4_l2_limbo_042.yaml")
    parser.add_argument("--teacher-checkpoint", type=str, default=None, help="Jump teacher model_3450.pt for D0.")
    parser.add_argument("--flat-checkpoint", type=str, default="auto", help="Stage 1 flat parent model_498.pt (or 'auto').")
    parser.add_argument("--run-dir", type=str, default=None, help="V4-L2 run dir for limbo_eval.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=33000)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.mode == "d0":
        if not args.teacher_checkpoint or not os.path.isfile(args.teacher_checkpoint):
            raise FileNotFoundError(f"D0 requires valid --teacher-checkpoint, got: {args.teacher_checkpoint}")
        flat_ckpt = find_stage1_flat_checkpoint() if args.flat_checkpoint == "auto" else args.flat_checkpoint
        if not flat_ckpt or not os.path.isfile(flat_ckpt):
            raise FileNotFoundError(f"D0 requires valid --flat-checkpoint, got: {flat_ckpt}")
    else:
        if not args.run_dir:
            raise ValueError("--run-dir is required for --mode limbo_eval")
        flat_ckpt = None

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["env"]["num_envs"] = int(args.num_episodes)
    eval_env = HurdleEnv(
        cfg=eval_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )

    if args.mode == "d0":
        models_to_eval = [
            ("teacher_3450", args.teacher_checkpoint),
            ("stage1_flat_498", flat_ckpt),
        ]
        d0_report: Dict[str, Any] = {
            "mode": "v4_d0",
            "run_id": args.run_id,
            "seed": int(args.seed),
            "num_episodes": int(args.num_episodes),
            "post_height_m": float(cfg["env"]["adaptive_height"].get("post_height_m", 0.60)),
            **CONTACT_BACKEND_META,
            "models": {},
        }
        for tag, ckpt_path in models_to_eval:
            pol_fn, pol_mode = load_v4_policy(ckpt_path, cfg, eval_env.num_obs, eval_env.num_actions, device)
            rows: List[Dict[str, Any]] = []
            for h_m in V4_D0_HEIGHTS:
                h_seed = int(args.seed) + V4_HEIGHT_SEED_OFFSETS[round(h_m, 2)]
                r = evaluate_v4_condition(eval_env, pol_fn, [h_m], args.num_episodes, seed=h_seed)
                rows.append(r)
                print(
                    f"[V4-D0:{tag}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} u_v31={r['under_v31_rate']:.2f} "
                    f"u_v4={r['under_v4_local_rate']:.2f} bar_c={r['physical_bar_contact_rate']:.2f} "
                    f"missed={r['missed_crossing_causes']}"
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
        print(f"[V4-D0] Saved report to {args.output_json}")
        return

    # Mode limbo_eval: evaluate V4-L2 checkpoints on seed=34100 + record best 0.42m/0.44m/0.46m under-clear
    ckpts = _find_ckpts(args.run_dir)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {args.run_dir}")

    limbo_report: Dict[str, Any] = {
        "mode": "v4_limbo_eval",
        "run_id": args.run_id,
        "seed": int(args.seed),
        "num_episodes": int(args.num_episodes),
        **CONTACT_BACKEND_META,
        "checkpoints": {},
        "selected_checkpoint": None,
        "recording_status": "pending",
        "video_metadata": None,
    }

    best_key: Tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0, -1.0)
    best_ckpt_path = ckpts[-1]
    best_ckpt_name = os.path.basename(best_ckpt_path)

    for ckpt_path in ckpts:
        cname = os.path.basename(ckpt_path)
        pol_fn, pol_mode = load_v4_policy(ckpt_path, cfg, eval_env.num_obs, eval_env.num_actions, device)
        rows: List[Dict[str, Any]] = []
        for h_m in V4_LIMBO_HEIGHTS:
            h_seed = int(args.seed) + V4_HEIGHT_SEED_OFFSETS[round(h_m, 2)]
            r = evaluate_v4_condition(eval_env, pol_fn, [h_m], args.num_episodes, seed=h_seed)
            rows.append(r)
            print(
                f"[V4-L2:{cname}] h={h_m:.2f}m | goal={r['goal_rate']:.2f} u_v4={r['under_v4_local_rate']:.2f} "
                f"bar_c={r['physical_bar_contact_rate']:.2f} cvx={r['mean_successful_under_cross_vx']} "
                f"ret={r['median_successful_under_speed_retention']}"
            )
        rmap = {round(r["heights_m"][0], 2): r for r in rows}
        u42 = float(rmap[0.42]["under_v4_local_rate"])
        u44 = float(rmap[0.44]["under_v4_local_rate"])
        u46 = float(rmap[0.46]["under_v4_local_rate"])
        rets = [
            float(rmap[h]["median_successful_under_speed_retention"])
            for h in (0.42, 0.44, 0.46)
            if rmap[h]["median_successful_under_speed_retention"] is not None
        ]
        mean_ret = float(np.mean(rets)) if rets else 0.0
        max_fall = max(float(r["exclusive_terminal_rates"].get("physical_fall", 0.0)) for r in rows)
        rank_key = (u42, u44, u46, mean_ret, -max_fall)
        if rank_key > best_key:
            best_key = rank_key
            best_ckpt_path = ckpt_path
            best_ckpt_name = cname

        limbo_report["checkpoints"][cname] = {
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "policy_mode": pol_mode,
            "single_hurdle_sweep": rows,
            "rank_metrics": {
                "u42": u42,
                "u44": u44,
                "u46": u46,
                "mean_retention": round(mean_ret, 4),
                "max_fall": max_fall,
            },
        }

    limbo_report["selected_checkpoint"] = best_ckpt_name
    _atomic_write_json(args.output_json, limbo_report)

    summary_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v4_l2_limbo_042")),
        "checkpoint_used": best_ckpt_name,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "selected_results": limbo_report["checkpoints"][best_ckpt_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        shutil.copy2(summary_path, os.path.join(args.audit_inbox_dir, os.path.basename(summary_path)))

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

    best_pol, _ = load_v4_policy(best_ckpt_path, cfg, eval_env.num_obs, eval_env.num_actions, device)
    del eval_env
    video_meta = _record_v4_priority_video(cfg, best_pol, args.run_dir, args.run_id, device)

    limbo_report["recording_status"] = "complete"
    limbo_report["video_metadata"] = video_meta
    _atomic_write_json(args.output_json, limbo_report)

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
    print(f"[V4-L2] Completed. Selected={best_ckpt_name}, video={video_meta}")


if __name__ == "__main__":
    main()
