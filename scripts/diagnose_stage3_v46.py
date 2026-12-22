"""Stage 3A-v4.6 Track B: Red-bar 110m Ablation (V46-J0) & Jump-L 110m Integrated Eval + HUD Recording (V46-X)."""

from __future__ import annotations

import argparse
import copy
import glob
import os
import re
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.expert_router import _sha256_file  # noqa: E402
from scripts.diagnose_stage3_v3 import CONTACT_BACKEND_META, _atomic_write_json  # noqa: E402
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.diagnose_stage3_v43 import build_router_from_preset  # noqa: E402
from scripts.diagnose_stage3_v45 import (  # noqa: E402
    R03_CRUISE_PRESET,
    X110_HEIGHTS_A,
    X110_HEIGHTS_B,
)
from scripts.evaluate_110m import evaluate_110m_course, record_110m_hud_video  # noqa: E402

V46_J0_SEED = 46000
V46_X110_SEEDS = (46100, 46200)
X110_HEIGHTS_RED: List[float] = [0.10] * 10


def _make_custom_course_cfg(
    base_cfg: Dict[str, Any],
    positions_m: Sequence[float],
    heights_m: Sequence[float],
    finish_line_x: float,
    episode_length_s: float,
    num_envs: int,
    num_obs: int = 92,
) -> Dict[str, Any]:
    c = copy.deepcopy(base_cfg)
    c["env"]["num_envs"] = int(num_envs)
    c["env"]["episode_length_s"] = float(episode_length_s)
    c["env"]["spacing_sampling"] = {"enabled": False}
    c["env"]["long_approach_mixture"] = {"enabled": False}
    c["observations"]["num_obs"] = int(num_obs)
    c["track"]["length_m"] = float(finish_line_x) + 5.0
    c["track"]["finish_line_x"] = float(finish_line_x)
    c["track"]["hurdle_positions"] = [float(x) for x in positions_m]
    c["env"]["adaptive_height"]["enabled"] = True
    c["env"]["adaptive_height"]["init_bar_heights_m"] = [float(h) for h in heights_m]
    c["env"]["adaptive_height"]["scenario_sampling"] = [{"heights_m": [float(h) for h in heights_m], "prob": 1.0}]
    return c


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


def _copy_to_inbox(paths: Sequence[str], inbox_dir: Optional[str]) -> None:
    if not inbox_dir:
        return
    os.makedirs(inbox_dir, exist_ok=True)
    for p in paths:
        if p and os.path.isfile(p):
            shutil.copy2(p, os.path.join(inbox_dir, os.path.basename(p)))


def select_best_jump_l(candidates: Dict[str, Dict[str, Any]], j02_min_rate: float = 0.60) -> Dict[str, Any]:
    """Select best Jump-L checkpoint maximizing J01 (13.72m) while protecting J02 (short 3-hurdle regression)."""
    passing = []
    fallback = []
    for cname, res in candidates.items():
        j01 = float(res["j01_1372m_single"]["all_correct_finish_rate"])
        j02 = float(res["j02_short_red3"]["all_correct_finish_rate"])
        fall = max(
            float(res["j01_1372m_single"]["exclusive_terminal_rates"]["physical_fall"]),
            float(res["j02_short_red3"]["exclusive_terminal_rates"]["physical_fall"]),
        )
        if j02 >= j02_min_rate and fall <= 0.05:
            passing.append(((j01, j02, -fall), cname))
        else:
            fallback.append(((j01 + 0.5 * j02, j01, j02, -fall), cname))
    if passing:
        passing.sort(key=lambda x: x[0], reverse=True)
        return {"status": "REGRESSION_SAFE_SELECTED", "selected_candidate": passing[0][1]}
    fallback.sort(key=lambda x: x[0], reverse=True)
    return {"status": "FALLBACK_SELECTED", "selected_candidate": fallback[0][1]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v4.6 Track B: J0 Red-Bar Ablation & V46-X 110m Integrated Eval.")
    parser.add_argument("--mode", choices=["jump_ablation", "x110_integrated"], required=True)
    parser.add_argument("--config", type=str, default="configs/stage3a_v45_x110.yaml")
    parser.add_argument("--jump-checkpoint", type=str, required=True, help="Baseline frozen model_3450.pt")
    parser.add_argument("--jumpl-run-dir", type=str, default=None, help="Directory containing Jump-L checkpoints")
    parser.add_argument("--limbo-l5c-785-checkpoint", type=str, default=None)
    parser.add_argument("--limbo-l5v-best-checkpoint", type=str, default=None)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.run_dir, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    if args.mode == "jump_ablation":
        # V46-J0: Zero-training red-bar failure decomposition on frozen model_3450.pt
        def _eval_j0_case(
            positions: Sequence[float],
            heights: Sequence[float],
            finish_x: float,
            ep_s: float,
            obs_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        ) -> Dict[str, Any]:
            c = _make_custom_course_cfg(cfg, positions, heights, finish_x, ep_s, int(args.num_episodes), num_obs=92)
            env = HurdleEnv(cfg=c, device=device, show_viewer=False, add_camera=False, auto_reset=False, randomize_reset=True)
            jfn, _ = load_v4_policy(args.jump_checkpoint, cfg, 92, env.num_actions, device)

            def _wrapped(obs: torch.Tensor) -> torch.Tensor:
                o = obs_transform(obs) if obs_transform is not None else obs
                return jfn(o)

            res = evaluate_110m_course(env, _wrapped, heights_m=heights, num_episodes=int(args.num_episodes), actual_seed=V46_J0_SEED)
            del env
            return res

        ablation: Dict[str, Any] = {}
        ablation["J00_single_500m"] = _eval_j0_case([5.0], [0.10], 9.0, 12.0)
        ablation["J01_single_1372m"] = _eval_j0_case([13.72], [0.10], 18.0, 20.0)
        ablation["J02_red3_500m_sp350"] = _eval_j0_case([5.0, 8.5, 12.0], [0.10, 0.10, 0.10], 16.0, 18.0)
        ablation["J03_red3_500m_sp914"] = _eval_j0_case([5.0, 14.14, 23.28], [0.10, 0.10, 0.10], 28.0, 30.0)
        ablation["J06_x110_red10"] = _eval_j0_case(cfg["track"]["hurdle_positions"], X110_HEIGHTS_RED, 110.0, 100.0)

        # J08: Swap next-bar height observation (obs[:, 85] & obs[:, 91]) on 13.72m H1 approach (0.46m vs 0.42m vs 0.10m)
        def _make_next_h_override(target_next_h: float) -> Callable[[torch.Tensor], torch.Tensor]:
            norm_h = (float(target_next_h) - 0.20) / 0.15

            def _tf(obs: torch.Tensor) -> torch.Tensor:
                o = obs.clone()
                if o.shape[-1] >= 92:
                    o[:, 85] = norm_h
                    o[:, 91] = float(target_next_h)
                return o

            return _tf

        ablation["J08_1372m_next_h010"] = _eval_j0_case([13.72, 22.86], [0.10, 0.10], 18.0, 20.0, _make_next_h_override(0.10))
        ablation["J08_1372m_next_h042"] = _eval_j0_case([13.72, 22.86], [0.10, 0.42], 18.0, 20.0, _make_next_h_override(0.42))
        ablation["J08_1372m_next_h046"] = _eval_j0_case([13.72, 22.86], [0.10, 0.46], 18.0, 20.0, _make_next_h_override(0.46))

        # J09: Center spacing_norm (obs[:, 78] = 0.0, equivalent to nominal 3.50m) on long-spacing J03 & X110-RED
        def _center_spacing(obs: torch.Tensor) -> torch.Tensor:
            o = obs.clone()
            if o.shape[-1] > 78:
                o[:, 78] = 0.0
            return o

        ablation["J09_sp914_centered_obs"] = _eval_j0_case([5.0, 14.14, 23.28], [0.10, 0.10, 0.10], 28.0, 30.0, _center_spacing)
        ablation["J09_x110_red10_centered_obs"] = _eval_j0_case(
            cfg["track"]["hurdle_positions"], X110_HEIGHTS_RED, 110.0, 100.0, _center_spacing
        )

        for k, v in ablation.items():
            h1_c = v["clean_given_reached_by_hurdle"][0] if v["clean_given_reached_by_hurdle"] else None
            print(
                f"[V46-J0:{k}] all_ok={v['all_correct_finish_rate']:.3f} H1={h1_c} "
                f"cleared={v['mean_hurdles_cleared']:.2f}/{v['num_hurdles']} dist={v['mean_distance_m']:.1f}m",
                flush=True,
            )

        report = {
            "mode": "v46_j0_jump_ablation",
            "run_id": args.run_id,
            **CONTACT_BACKEND_META,
            "actual_seed": V46_J0_SEED,
            "jump_checkpoint": os.path.basename(args.jump_checkpoint),
            "jump_sha256": _sha256_file(args.jump_checkpoint),
            "results": ablation,
        }
        _atomic_write_json(args.output_json, report)
        _copy_to_inbox([args.output_json], args.audit_inbox_dir)
        return

    # Mode: x110_integrated (V46-X)
    if not args.jumpl_run_dir or not args.limbo_l5c_785_checkpoint:
        raise ValueError("--jumpl-run-dir and --limbo-l5c-785-checkpoint are required for x110_integrated.")

    ckpt_map: Dict[str, str] = {"baseline_3450": args.jump_checkpoint}
    for p in _find_ckpts(args.jumpl_run_dir):
        ckpt_map[f"JumpL_{os.path.basename(p)}"] = p

    # 1. Evaluate all Jump-L checkpoints on J01 (13.72m single) & J02 (short red 3-hurdle regression)
    c_j01 = _make_custom_course_cfg(cfg, [13.72], [0.10], 18.0, 20.0, int(args.num_episodes), num_obs=92)
    c_j02 = _make_custom_course_cfg(cfg, [5.0, 8.5, 12.0], [0.10, 0.10, 0.10], 16.0, 18.0, int(args.num_episodes), num_obs=92)
    env_j01 = HurdleEnv(cfg=c_j01, device=device, show_viewer=False, add_camera=False, auto_reset=False, randomize_reset=True)
    env_j02 = HurdleEnv(cfg=c_j02, device=device, show_viewer=False, add_camera=False, auto_reset=False, randomize_reset=True)

    jumpl_screening: Dict[str, Any] = {}
    for cname, cpath in ckpt_map.items():
        jfn, _ = load_v4_policy(cpath, cfg, 92, env_j01.num_actions, device)
        r_j01 = evaluate_110m_course(env_j01, jfn, heights_m=[0.10], num_episodes=int(args.num_episodes), actual_seed=46051)
        r_j02 = evaluate_110m_course(env_j02, jfn, heights_m=[0.10, 0.10, 0.10], num_episodes=int(args.num_episodes), actual_seed=46052)
        print(
            f"[V46-X Screen:{cname}] J01(13.72m)={r_j01['all_correct_finish_rate']:.3f} | "
            f"J02(short3)={r_j02['all_correct_finish_rate']:.3f}",
            flush=True,
        )
        jumpl_screening[cname] = {
            "checkpoint": os.path.basename(cpath),
            "checkpoint_sha256": _sha256_file(cpath),
            "j01_1372m_single": r_j01,
            "j02_short_red3": r_j02,
        }
    del env_j01
    del env_j02

    sel = select_best_jump_l(jumpl_screening)
    best_jump_name = sel["selected_candidate"]
    best_jump_ckpt = ckpt_map[best_jump_name]
    print(f"[V46-X] Selected Jump-L: {best_jump_name} ({sel['status']})", flush=True)

    # 2. Integrated 110m/10-hurdle evaluation: Jump-L x (L5C_785, L5V_best) x R0.3_cruise on unused 2-seed [46100, 46200]
    h10_cfg = copy.deepcopy(cfg)
    h10_cfg["env"]["num_envs"] = int(args.num_episodes)
    h10_env = HurdleEnv(cfg=h10_cfg, device=device, show_viewer=False, add_camera=False, auto_reset=False, randomize_reset=True)
    best_jump_fn, _ = load_v4_policy(best_jump_ckpt, cfg, 92, h10_env.num_actions, device)

    limbo_registry: Dict[str, str] = {"L5C_785": args.limbo_l5c_785_checkpoint}
    if args.limbo_l5v_best_checkpoint and os.path.isfile(args.limbo_l5v_best_checkpoint):
        limbo_registry["L5V_best"] = args.limbo_l5v_best_checkpoint

    limbo_fns: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    x110_models_out: Dict[str, Any] = {}
    eq_report: Optional[Dict[str, Any]] = None

    for lname, lpath in limbo_registry.items():
        lfn, _ = load_v4_policy(lpath, cfg, 96, h10_env.num_actions, device)
        limbo_fns[lname] = lfn
        router = build_router_from_preset(best_jump_fn, lfn, R03_CRUISE_PRESET, int(args.num_episodes), device)
        if eq_report is None:
            eq_report = router.verify_gate_equivalence(
                device=device, jump_ckpt_path=best_jump_ckpt, limbo_ckpt_path=lpath
            )

        rows_a = [
            evaluate_110m_course(h10_env, router, X110_HEIGHTS_A, int(args.num_episodes), actual_seed=sd, router_obj=router)
            for sd in V46_X110_SEEDS
        ]
        rows_b = [
            evaluate_110m_course(h10_env, router, X110_HEIGHTS_B, int(args.num_episodes), actual_seed=sd, router_obj=router)
            for sd in V46_X110_SEEDS
        ]
        mean_a_ok = float(np.mean([r["all_correct_finish_rate"] for r in rows_a]))
        mean_a_clr = float(np.mean([r["mean_hurdles_cleared"] for r in rows_a]))
        mean_b_ok = float(np.mean([r["all_correct_finish_rate"] for r in rows_b]))
        mean_b_clr = float(np.mean([r["mean_hurdles_cleared"] for r in rows_b]))
        print(
            f"[V46-X 110m:{best_jump_name} x {lname}] X110-A ok={mean_a_ok:.3f} clr={mean_a_clr:.2f}/10 | "
            f"X110-B ok={mean_b_ok:.3f} clr={mean_b_clr:.2f}/10",
            flush=True,
        )
        x110_models_out[lname] = {
            "limbo_checkpoint": os.path.basename(lpath),
            "limbo_sha256": _sha256_file(lpath),
            "x110_a_mean_all_correct": round(mean_a_ok, 4),
            "x110_a_mean_cleared": round(mean_a_clr, 4),
            "x110_b_mean_all_correct": round(mean_b_ok, 4),
            "x110_b_mean_cleared": round(mean_b_clr, 4),
            "x110_a_by_seed": rows_a,
            "x110_b_by_seed": rows_b,
        }
    del h10_env

    eq_path = os.path.join(args.run_dir, "stage3a_v46_transfer_equivalence.json")
    if eq_report is not None:
        _atomic_write_json(eq_path, eq_report)

    # Pick best pair for 110m HUD recording (maximize X110-A all_correct, tie-break X110-B all_correct)
    rec_limbo_name = max(
        x110_models_out.keys(),
        key=lambda ln: (x110_models_out[ln]["x110_a_mean_all_correct"], x110_models_out[ln]["x110_b_mean_all_correct"]),
    )
    router_rec = build_router_from_preset(best_jump_fn, limbo_fns[rec_limbo_name], R03_CRUISE_PRESET, 1, device)

    x110_report: Dict[str, Any] = {
        "mode": "v46_x110_integrated",
        "run_id": args.run_id,
        **CONTACT_BACKEND_META,
        "x110_eval_seeds": list(V46_X110_SEEDS),
        "router_preset": R03_CRUISE_PRESET,
        "router_equivalence": eq_report,
        "jump_l_selection": sel,
        "selected_jump": best_jump_name,
        "selected_limbo": rec_limbo_name,
        "jump_l_screening": jumpl_screening,
        "x110_results": x110_models_out,
        "recording_status": "pending",
        "video_110m_metadata": None,
    }
    _atomic_write_json(args.output_json, x110_report)

    summary_path = os.path.join(args.run_dir, f"{args.run_id}_summary.json")
    summary_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "stage": "stage3a_v46_x110",
        "selected_jump": best_jump_name,
        "selected_limbo": rec_limbo_name,
        "jump_l_selection": sel,
        "router_preset": R03_CRUISE_PRESET,
        "recording_status": "pending",
        **CONTACT_BACKEND_META,
        "x110_results": x110_models_out,
        "video_110m_metadata": None,
        "video_metadata": None,
    }
    _atomic_write_json(summary_path, summary_payload)

    # Generate learning_curve.png from Jump-L training history if present
    hist_path = os.path.join(args.jumpl_run_dir, "training_history.json")
    lc_path = os.path.join(args.run_dir, f"{args.run_id}_learning_curve.png")
    if os.path.isfile(hist_path):
        from scripts.eval_and_record import plot_learning_curve

        plot_learning_curve(hist_path, lc_path, args.run_id, "stage3a_v46_j1_long_approach_jump")

    _copy_to_inbox([args.output_json, summary_path, eq_path, lc_path], args.audit_inbox_dir)

    # Record 110m HUD video with fixed B37-01 keyframes_110m.png
    mp4_110_path = os.path.join(args.run_dir, f"{args.run_id}_eval_110m.mp4")
    kf_110_path = os.path.join(args.run_dir, f"{args.run_id}_keyframes_110m.png")
    video_meta = record_110m_hud_video(
        cfg=cfg,
        router=router_rec,
        heights_m=X110_HEIGHTS_A,
        mp4_path=mp4_110_path,
        keyframes_path=kf_110_path,
        run_id=args.run_id,
        device=device,
        seed_base=46500,
        max_attempts=10,
        stream_write=True,
    )
    mp4_compat = os.path.join(args.run_dir, f"{args.run_id}_eval.mp4")
    kf_compat = os.path.join(args.run_dir, f"{args.run_id}_keyframes.png")
    shutil.copy2(mp4_110_path, mp4_compat)
    if os.path.isfile(kf_110_path):
        shutil.copy2(kf_110_path, kf_compat)

    x110_report["recording_status"] = "complete"
    x110_report["video_110m_metadata"] = video_meta
    _atomic_write_json(args.output_json, x110_report)

    summary_payload["recording_status"] = "complete"
    summary_payload["video_110m_metadata"] = video_meta
    summary_payload["video_metadata"] = video_meta
    _atomic_write_json(summary_path, summary_payload)

    _copy_to_inbox(
        [args.output_json, summary_path, eq_path, lc_path, mp4_110_path, kf_110_path, mp4_compat, kf_compat],
        args.audit_inbox_dir,
    )
    print(
        f"[V46-X] Complete! jump={best_jump_name} limbo={rec_limbo_name} finished={video_meta['finished']} "
        f"race_t={video_meta['race_time_s']}s frames={video_meta['num_frames']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
