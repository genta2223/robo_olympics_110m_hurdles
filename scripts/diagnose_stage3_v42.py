"""Stage 3A-v4.2 D0+Router Zero-Shot, L3-C vs L3-Q Comparison, and Mixed 3-Hurdle Over-Under-Over Eval/Recorder."""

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
from models.expert_router import AutonomousExpertRouter  # noqa: E402
from scripts.diagnose_stage3_v3 import (  # noqa: E402
    CONTACT_BACKEND_META,
    _atomic_write_json,
    _make_red3_cfg,
    _seed_all,
    _sha256_file,
    decode_terminal_reason,
)
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.diagnose_stage3_v41 import evaluate_l0_target_z  # noqa: E402


L3_HEIGHTS: List[float] = [0.38, 0.40, 0.42, 0.44, 0.46]
V42_HEIGHT_OFFSETS: Dict[float, int] = {
    0.10: 0,
    0.38: 11,
    0.40: 22,
    0.42: 33,
    0.44: 44,
    0.46: 55,
    0.48: 66,
}


def evaluate_v42_condition(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    heights_m: List[float],
    num_episodes: int,
    seed: int,
    router_obj: Optional[AutonomousExpertRouter] = None,
) -> Dict[str, Any]:
    """Evaluate single or 3-hurdle mixed course with fast_under_finish_rate and per-hurdle over/under stats."""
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

    if not bool(finished[:k].all().item()):
        raise RuntimeError(f"evaluate_v42_condition ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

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

    # fast_under_finish_rate: goal & under & no_contact & entry_vx>=1.30 & cross_vx>=1.40 & ret>=0.90
    valid_spd = np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    ret_mat = np.where(valid_spd, cvx_np / np.maximum(evx_np, 1e-6), 0.0)
    fast_under_mask = g_np[:, None] & under_np & no_c_np & valid_spd & (cvx_np >= 1.40) & (ret_mat >= 0.90)
    fast_under_rate = float(np.mean(fast_under_mask[:, 0])) if n_h == 1 else float(np.mean(fast_under_mask))

    succ_under = g_np[:, None] & under_np & no_c_np & valid_spd
    succ_ret = ret_mat[succ_under]
    succ_cvx = cvx_np[succ_under]

    ovo_rate: Optional[float] = None
    if n_h == 3:
        ovo_mask = g_np & over_np[:, 0] & under_np[:, 1] & over_np[:, 2] & no_c_np.all(axis=1)
        ovo_rate = round(float(np.mean(ovo_mask)), 4)

    return {
        "heights_m": [round(float(h), 3) for h in heights_m],
        "num_episodes": k,
        "goal_rate": round(float(np.mean(g_np)), 4),
        "clean_rate": round(float(clean_m[:k].float().mean().item()), 4),
        "over_rate": round(float(np.mean(over_np)), 4),
        "under_v4_local_rate": round(float(np.mean(under_np)), 4),
        "fast_under_finish_rate": round(fast_under_rate, 4),
        "over_under_over_finish_rate": ovo_rate,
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


def select_best_l3_limbo(candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Constrained selection over 2-seed average metrics: prioritize fast_under_42, u42, u44, u46, retention."""
    feasible: List[Tuple[Tuple[float, ...], str]] = []
    summary: Dict[str, Dict[str, Any]] = {}
    for cname, data in candidates.items():
        agg = data["height_averages"]
        max_fall = float(data["max_fall"])
        max_bypass = float(data["max_bypass"])
        fu42 = float(agg[0.42]["fast_under_finish_rate"])
        u42 = float(agg[0.42]["under_v4_local_rate"])
        u44 = float(agg[0.44]["under_v4_local_rate"])
        u46 = float(agg[0.46]["under_v4_local_rate"])
        rets = [agg[h]["mean_retention"] for h in (0.42, 0.44, 0.46) if agg[h]["mean_retention"] is not None]
        mean_ret = float(np.mean(rets)) if rets else 0.0
        ok = (max_fall <= 0.05) and (max_bypass == 0.0)
        summary[cname] = {
            "feasible": ok,
            "fast_under_42": round(fu42, 4),
            "u42": round(u42, 4),
            "u44": round(u44, 4),
            "u46": round(u46, 4),
            "mean_retention": round(mean_ret, 4),
            "max_fall": round(max_fall, 4),
        }
        if ok:
            feasible.append(((fu42, u42, u44, u46, mean_ret), cname))

    if not feasible:
        best_name = max(summary.keys(), key=lambda k: (summary[k]["fast_under_42"], summary[k]["u42"]))
        return {"selection_status": "FALLBACK_BEST", "selected_candidate": best_name, "candidates": summary}
    feasible.sort(key=lambda x: x[0], reverse=True)
    return {"selection_status": "FEASIBLE_SELECTED", "selected_candidate": feasible[0][1], "candidates": summary}


def _make_mixed3_cfg(base_cfg: Dict[str, Any], heights: List[float], num_envs: int) -> Dict[str, Any]:
    cfg3 = _make_red3_cfg(base_cfg, num_envs=num_envs)
    cfg3["env"]["adaptive_height"]["init_bar_heights_m"] = [float(h) for h in heights]
    cfg3["env"]["adaptive_height"]["scenario_sampling"] = [{"heights_m": [float(h) for h in heights], "prob": 1.0}]
    return cfg3


def _record_mixed3_video(
    base_cfg: Dict[str, Any],
    router: AutonomousExpertRouter,
    run_dir: str,
    run_id: str,
    device: str,
) -> Dict[str, Any]:
    """Record priority mixed 3-hurdle [0.10, 0.42, 0.10] (fallback [0.10, 0.46, 0.10]) over-under-over MP4 + 12 keyframes."""
    import imageio.v2 as imageio  # type: ignore
    from envs.hurdle_env import HurdleEnv
    from scripts.eval_and_record import save_keyframes_grid

    eval_cfg = base_cfg.get("eval", {})
    fps = int(eval_cfg.get("video_fps", 50))
    best_frames: List[Any] = []
    best_meta: Dict[str, Any] = {"recorded": False}

    for target_heights in ([0.10, 0.42, 0.10], [0.10, 0.46, 0.10]):
        rec_cfg = _make_mixed3_cfg(base_cfg, target_heights, num_envs=1)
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
        max_steps = max(int(eval_cfg.get("record_max_steps", 905)), int(rec_env.max_episode_length) + 5)
        rec_env.fixed_adaptive_heights = list(target_heights)
        found_ovo = False
        for attempt in range(12):
            _seed_all(37500 + int(round(target_heights[1] * 100)) * 20 + attempt)
            obs, _ = rec_env.reset()
            router.reset(num_envs=1)
            frames: List[Any] = []
            for _ in range(max_steps):
                rec_env.update_tracking_camera(env_idx=0)
                rgb, _, _, _ = rec_env.cam.render(rgb=True)
                frames.append(np.asarray(rgb, dtype=np.uint8))
                with torch.no_grad():
                    act = router(obs)
                obs, _, dones, _ = rec_env.step(act)
                if bool(dones[0].item()):
                    break
            is_goal = bool(rec_env.finished_buf[0].item())
            over_list = [bool(rec_env.hurdle_over_cleared[0, i].item()) for i in range(3)]
            under_list = [bool(rec_env.hurdle_under_cleared[0, i].item()) for i in range(3)]
            is_ovo = is_goal and over_list[0] and under_list[1] and over_list[2]
            term_code = int(rec_env.last_terminal_reason[0].item())
            meta = {
                "recorded": True,
                "heights_m": target_heights,
                "attempt": attempt,
                "goal": is_goal,
                "over_under_over": is_ovo,
                "per_hurdle_over": over_list,
                "per_hurdle_under": under_list,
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
    limbo_policy: Any,
    run_dir: str,
    run_id: str,
    device: str,
    max_attempts: int = 8,
) -> Dict[str, Any]:
    """Record a single-hurdle 0.42m contactless under-clear MP4 ({run_id}_eval_042.mp4)."""
    import imageio.v2 as imageio
    from envs.hurdle_env import HurdleEnv

    rec_cfg = copy.deepcopy(cfg)
    rec_cfg["env"]["num_envs"] = 1
    rec_cfg["env"]["hurdle_positions"] = [5.0]
    rec_cfg["env"]["finish_line_x"] = 9.0
    rec_cfg["env"]["episode_length_s"] = 10.0
    rec_env = HurdleEnv(cfg=rec_cfg, device=device, show_viewer=False, add_camera=True, randomize_reset=True)
    fps = float(min(int(rec_cfg["env"].get("video_fps", 50)), max(1, int(round(1.0 / rec_env.dt)))))

    best_frames: List[np.ndarray] = []
    best_meta: Dict[str, Any] = {}
    for attempt in range(max_attempts):
        _seed_all(37900 + attempt)
        rec_env.fixed_adaptive_heights = [0.42]
        obs, _ = rec_env.reset()
        frames: List[np.ndarray] = []
        done = False
        step_i = 0
        while not done and step_i < rec_env.max_episode_length:
            with torch.no_grad():
                actions = limbo_policy(obs)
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
        goal = bool(rec_env.finished_buf[0].item())
        term_code = int(rec_env.last_terminal_reason[0].item())
        meta = {
            "attempt": attempt,
            "height_m": 0.42,
            "clean_under": cu,
            "goal_success": goal,
            "terminal_reason": decode_terminal_reason(term_code),
            "final_x_m": round(float(rec_env.base_pos[0, 0].item()), 3),
            "num_frames": len(frames),
        }
        if cu and goal:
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
    parser = argparse.ArgumentParser(description="Stage 3A-v4.2 D0+Router & L3 Compare + Mixed 3-Hurdle Eval.")
    parser.add_argument("--mode", choices=["d0_router", "l3_compare_and_mixed"], required=True)
    parser.add_argument("--config", type=str, default="configs/stage3a_v42_l3q_local_clearance_042.yaml")
    parser.add_argument("--config-l0", type=str, default="configs/stage3a_v41_l0a_command_crouch.yaml")
    parser.add_argument("--jump-checkpoint", type=str, required=True)
    parser.add_argument("--limbo-checkpoint", type=str, required=True, help="Baseline model_670.pt")
    parser.add_argument("--l3c-run-dir", type=str, default=None)
    parser.add_argument("--l3q-run-dir", type=str, default=None)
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

    mixed_cfg = _make_mixed3_cfg(cfg, [0.10, 0.46, 0.10], num_envs=args.num_episodes)
    mixed_env = HurdleEnv(
        cfg=mixed_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )

    jump_fn, _ = load_v4_policy(args.jump_checkpoint, cfg, 92, single_env.num_actions, device)
    limbo_base_fn, _ = load_v4_policy(args.limbo_checkpoint, cfg, 96, single_env.num_actions, device)

    if args.mode == "d0_router":
        # P33-01: model_670 reproducibility on unused seed=36200
        repro_rows = [
            evaluate_v42_condition(single_env, limbo_base_fn, [h], args.num_episodes, seed=36200 + V42_HEIGHT_OFFSETS[h])
            for h in (0.42, 0.44, 0.46)
        ]

        # P33-02: model_670 virtual posture command_response_ratio on seed=35200
        with open(args.config_l0, "r", encoding="utf-8") as f:
            l0_cfg = yaml.safe_load(f)
        l0_cfg["env"]["num_envs"] = int(args.num_episodes)
        l0_env = HurdleEnv(
            cfg=l0_cfg,
            device=device,
            show_viewer=False,
            add_camera=False,
            auto_reset=False,
            randomize_reset=True,
            use_position_mixture=False,
            use_spacing_sampling=False,
        )
        r032, _ = evaluate_l0_target_z(l0_env, limbo_base_fn, 0.32, args.num_episodes, seed=35200)
        r026, _ = evaluate_l0_target_z(l0_env, limbo_base_fn, 0.26, args.num_episodes, seed=35200 + 51)
        crr_670 = (
            round(float((r032["hold_base_z_mean"] - r026["hold_base_z_mean"]) / 0.06), 4)
            if (r032["hold_base_z_mean"] is not None and r026["hold_base_z_mean"] is not None)
            else None
        )
        del l0_env

        # Gate V42-0: Router R0 equivalence & zero-shot mixed 3-hurdle [0.10, 0.46, 0.10]
        router_r0 = AutonomousExpertRouter(jump_fn=jump_fn, limbo_fn=limbo_base_fn, num_envs=args.num_episodes, device=device)
        eq_rep = router_r0.verify_gate_equivalence(
            device=device, jump_ckpt_path=args.jump_checkpoint, limbo_ckpt_path=args.limbo_checkpoint
        )
        eq_path = os.path.join(os.path.dirname(os.path.abspath(args.output_json)), "stage3a_v42_transfer_equivalence.json")
        _atomic_write_json(eq_path, eq_rep)
        if args.audit_inbox_dir:
            os.makedirs(args.audit_inbox_dir, exist_ok=True)
            shutil.copy2(eq_path, os.path.join(args.audit_inbox_dir, os.path.basename(eq_path)))

        r_s010 = evaluate_v42_condition(single_env, router_r0, [0.10], args.num_episodes, seed=37300, router_obj=router_r0)
        r_s046 = evaluate_v42_condition(single_env, router_r0, [0.46], args.num_episodes, seed=37300 + 55, router_obj=router_r0)
        r_red3 = evaluate_v42_condition(mixed_env, router_r0, [0.10, 0.10, 0.10], args.num_episodes, seed=37300 + 100, router_obj=router_r0)
        r_mix46 = evaluate_v42_condition(mixed_env, router_r0, [0.10, 0.46, 0.10], args.num_episodes, seed=37300 + 200, router_obj=router_r0)

        print(
            f"[V4.2-D0] 670_repro_42={repro_rows[0]['under_v4_local_rate']:.2f} | crr_670={crr_670} | "
            f"R0 red3={r_red3['goal_rate']:.2f} | R0 mixed[0.10,0.46,0.10] goal={r_mix46['goal_rate']:.2f} "
            f"ovo={r_mix46['over_under_over_finish_rate']}"
        )

        d0_out = {
            "mode": "v42_d0_router",
            "run_id": args.run_id,
            **CONTACT_BACKEND_META,
            "p33_01_model_670_seed36200": repro_rows,
            "p33_02_model_670_command_response": {"command_response_ratio": crr_670, "target_032": r032, "target_026": r026},
            "gate_v42_0_router_equivalence": eq_rep,
            "router_r0_zero_shot": {
                "single_010": r_s010,
                "single_046": r_s046,
                "red_010_x3": r_red3,
                "mixed_010_046_010": r_mix46,
            },
        }
        _atomic_write_json(args.output_json, d0_out)
        if args.audit_inbox_dir:
            shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        return

    # Mode l3_compare_and_mixed: L3-C vs L3-Q 2-seed comparison + best_limbo Router mixed [0.10, 0.42, 0.10] + MP4
    if not args.l3c_run_dir or not args.l3q_run_dir:
        raise ValueError("--l3c-run-dir and --l3q-run-dir are required for --mode l3_compare_and_mixed")

    eval_queue: List[Tuple[str, str]] = [("baseline_670", args.limbo_checkpoint)]
    for p in _find_ckpts(args.l3c_run_dir):
        eval_queue.append((f"L3C_{os.path.basename(p)}", p))
    for p in _find_ckpts(args.l3q_run_dir):
        eval_queue.append((f"L3Q_{os.path.basename(p)}", p))

    candidates_out: Dict[str, Dict[str, Any]] = {}
    ckpt_map: Dict[str, str] = {}

    for cname, ckpt_path in eval_queue:
        ckpt_map[cname] = ckpt_path
        pol_fn, pol_mode = load_v4_policy(ckpt_path, cfg, 96, single_env.num_actions, device)
        by_seed: Dict[str, List[Dict[str, Any]]] = {}
        for sd in (37100, 37200):
            by_seed[str(sd)] = [
                evaluate_v42_condition(single_env, pol_fn, [h], args.num_episodes, seed=sd + V42_HEIGHT_OFFSETS[h])
                for h in L3_HEIGHTS
            ]
        height_avgs: Dict[float, Dict[str, Any]] = {}
        max_fall = 0.0
        max_bypass = 0.0
        for idx_h, h in enumerate(L3_HEIGHTS):
            r1 = by_seed["37100"][idx_h]
            r2 = by_seed["37200"][idx_h]
            rets = [r["median_successful_under_speed_retention"] for r in (r1, r2) if r["median_successful_under_speed_retention"] is not None]
            cvxs = [r["mean_successful_under_cross_vx"] for r in (r1, r2) if r["mean_successful_under_cross_vx"] is not None]
            max_fall = max(max_fall, r1["exclusive_terminal_rates"]["physical_fall"], r2["exclusive_terminal_rates"]["physical_fall"])
            max_bypass = max(max_bypass, r1["exclusive_terminal_rates"]["bypass"], r2["exclusive_terminal_rates"]["bypass"])
            height_avgs[h] = {
                "under_v4_local_rate": round(0.5 * (r1["under_v4_local_rate"] + r2["under_v4_local_rate"]), 4),
                "fast_under_finish_rate": round(0.5 * (r1["fast_under_finish_rate"] + r2["fast_under_finish_rate"]), 4),
                "goal_rate": round(0.5 * (r1["goal_rate"] + r2["goal_rate"]), 4),
                "mean_retention": round(float(np.mean(rets)), 4) if rets else None,
                "mean_cross_vx": round(float(np.mean(cvxs)), 4) if cvxs else None,
            }
        print(
            f"[V4.2-L3:{cname}] u40={height_avgs[0.4]['under_v4_local_rate']:.2f} "
            f"u42={height_avgs[0.42]['under_v4_local_rate']:.2f} (fast={height_avgs[0.42]['fast_under_finish_rate']:.2f}) "
            f"u44={height_avgs[0.44]['under_v4_local_rate']:.2f} u46={height_avgs[0.46]['under_v4_local_rate']:.2f} "
            f"max_fall={max_fall:.2f}"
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

    selection = select_best_l3_limbo(candidates_out)
    best_name = selection["selected_candidate"]
    best_ckpt = ckpt_map[best_name]
    best_limbo_fn, _ = load_v4_policy(best_ckpt, cfg, 96, single_env.num_actions, device)

    # Mount winning limbo expert into AutonomousExpertRouter and evaluate mixed 3-hurdle courses
    router_best = AutonomousExpertRouter(jump_fn=jump_fn, limbo_fn=best_limbo_fn, num_envs=args.num_episodes, device=device)
    eq_best = router_best.verify_gate_equivalence(
        device=device, jump_ckpt_path=args.jump_checkpoint, limbo_ckpt_path=best_ckpt
    )
    eq_path = os.path.join(args.l3q_run_dir, "stage3a_v42_transfer_equivalence.json")
    _atomic_write_json(eq_path, eq_best)

    mix_042 = evaluate_v42_condition(mixed_env, router_best, [0.10, 0.42, 0.10], args.num_episodes, seed=37300 + 300, router_obj=router_best)
    mix_046 = evaluate_v42_condition(mixed_env, router_best, [0.10, 0.46, 0.10], args.num_episodes, seed=37300 + 200, router_obj=router_best)
    red_010 = evaluate_v42_condition(mixed_env, router_best, [0.10, 0.10, 0.10], args.num_episodes, seed=37300 + 100, router_obj=router_best)
    print(
        f"[V4.2-MIXED:{best_name}] red3={red_010['goal_rate']:.2f} | "
        f"mix46 goal={mix_046['goal_rate']:.2f} ovo={mix_046['over_under_over_finish_rate']} | "
        f"mix42 goal={mix_042['goal_rate']:.2f} ovo={mix_042['over_under_over_finish_rate']}"
    )

    l3_report: Dict[str, Any] = {
        "mode": "v42_l3_compare_and_mixed",
        "run_id": args.run_id,
        **CONTACT_BACKEND_META,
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
    _atomic_write_json(args.output_json, l3_report)

    summary_path = os.path.join(args.l3q_run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": str(cfg.get("stage", "stage3a_v42_l3q_local_clearance_042")),
        "selected_limbo": best_name,
        "selection_status": selection["selection_status"],
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "router_mixed_results": l3_report["router_mixed_results"],
        "selected_limbo_summary": selection["candidates"][best_name],
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
        shutil.copy2(summary_path, os.path.join(args.audit_inbox_dir, os.path.basename(summary_path)))
        shutil.copy2(eq_path, os.path.join(args.audit_inbox_dir, os.path.basename(eq_path)))

    hist_path = os.path.join(args.l3q_run_dir, "training_history.json")
    lc_path = os.path.join(args.l3q_run_dir, f"{args.run_id}_learning_curve.png")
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
    video_meta = _record_mixed3_video(cfg, router_best, args.l3q_run_dir, args.run_id, device)
    video_042_meta = _record_single_042_video(cfg, limbo_policies[best_name], args.l3q_run_dir, args.run_id, device)

    l3_report["recording_status"] = "complete"
    l3_report["video_metadata"] = video_meta
    l3_report["video_042_metadata"] = video_042_meta
    _atomic_write_json(args.output_json, l3_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_metadata"] = video_meta
    summary_payload["video_042_metadata"] = video_042_meta
    _atomic_write_json(summary_path, summary_payload)

    if args.audit_inbox_dir:
        for src in [
            args.output_json,
            summary_path,
            video_meta.get("video_path"),
            video_meta.get("keyframes_path"),
            video_042_meta.get("video_path"),
        ]:
            if src and os.path.exists(src):
                shutil.copy2(src, os.path.join(args.audit_inbox_dir, os.path.basename(src)))
    print(f"[V4.2] Completed. selected_limbo={best_name}, video={video_meta}")


if __name__ == "__main__":
    main()
