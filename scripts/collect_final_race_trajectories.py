"""Stage FINAL Step 1: Collect pure physics rollout trajectories for 6 generational lanes on irregular 110m course.

Uses fast `num_envs=100` parallel batch screening to find a shared clean-finish initial condition for Lane 5 & Lane 6
in a single GPU pass, then records exact per-frame trajectories for the selected `target_env_idx` across all 6 lanes.
"""

from __future__ import annotations

import argparse
import copy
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
from scripts.diagnose_stage3_v3 import _atomic_write_json, decode_terminal_reason  # noqa: E402
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.diagnose_stage3_v43 import build_router_from_preset  # noqa: E402
from scripts.diagnose_stage3_v45 import R03_CRUISE_PRESET  # noqa: E402
from scripts.evaluate_110m import interpolate_crossing_time  # noqa: E402

DRIVE_RUNS_ROOT = "/content/drive/MyDrive/PAI2_Hurdles/runs"

DEFAULT_LANE_SPECS: List[Dict[str, Any]] = [
    {
        "lane_index": 1,
        "tag": "[1] ROOKIE",
        "name": "ROOKIE",
        "generation": "Stage 1 Iter 0 (Untrained)",
        "color_name": "Gray",
        "color_rgb": [155, 160, 170],
        "color_rgba": [0.58, 0.60, 0.64, 1.0],
        "policy_type": "single_53",
        "checkpoint": f"{DRIVE_RUNS_ROOT}/stage1_sprint_v3_20261219_091014/model_0.pt",
    },
    {
        "lane_index": 2,
        "tag": "[2] RUNNER",
        "name": "RUNNER",
        "generation": "Stage 1 Flat Sprint (498it)",
        "color_name": "White",
        "color_rgb": [242, 244, 250],
        "color_rgba": [0.94, 0.95, 0.98, 1.0],
        "policy_type": "single_53",
        "checkpoint": f"{DRIVE_RUNS_ROOT}/stage1_sprint_v3_1_20261219_094259/model_498.pt",
    },
    {
        "lane_index": 3,
        "tag": "[3] JUMPER",
        "name": "JUMPER",
        "generation": "Stage 3A-v3 Jump Only (3450)",
        "color_name": "Green",
        "color_rgb": [72, 218, 118],
        "color_rgba": [0.24, 0.82, 0.42, 1.0],
        "policy_type": "single_92",
        "checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v3_p1_single_limbo_20261221_124024/model_3450.pt",
    },
    {
        "lane_index": 4,
        "tag": "[4] PIONEER",
        "name": "PIONEER",
        "generation": "Early Router (3450 x Limbo 670)",
        "color_name": "Purple",
        "color_rgb": [190, 105, 255],
        "color_rgba": [0.72, 0.36, 0.98, 1.0],
        "policy_type": "router_r03",
        "jump_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v3_p1_single_limbo_20261221_124024/model_3450.pt",
        "limbo_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v41_l2_limbo_042_20261221_163351/model_670.pt",
    },
    {
        "lane_index": 5,
        "tag": "[5] OLD ACE",
        "name": "OLD ACE",
        "generation": "Stage 3A-v4.5 Ace (3450 x L5C 785)",
        "color_name": "Gold",
        "color_rgb": [255, 205, 45],
        "color_rgba": [0.98, 0.78, 0.16, 1.0],
        "policy_type": "router_r03",
        "jump_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v3_p1_single_limbo_20261221_124024/model_3450.pt",
        "limbo_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v44_l5c_20261222_063040/model_785.pt",
    },
    {
        "lane_index": 6,
        "tag": "[6] NEXT GEN",
        "name": "NEXT GEN",
        "generation": "Stage 3A-v4.6 Champ (Jump-L 3474 x L5V best)",
        "color_name": "Cyan",
        "color_rgb": [45, 225, 255],
        "color_rgba": [0.16, 0.86, 0.98, 1.0],
        "policy_type": "router_r03",
        "jump_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v46_j1_long_approach_jump_20261222_143835/model_3474.pt",
        "limbo_checkpoint": f"{DRIVE_RUNS_ROOT}/stage3a_v44_l5v_20261222_063040/model_best.pt",
    },
]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_trajectories_npz(npz_path: str, lane_trajs: Sequence[Dict[str, np.ndarray]]) -> None:
    """Save 6-lane variable-length trajectory arrays into a single compressed NPZ archive."""
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    payload: Dict[str, np.ndarray] = {}
    for idx, tr in enumerate(lane_trajs):
        for key in ("base_pos", "base_quat", "dof_pos", "vel_x", "gate", "passed_count"):
            payload[f"lane{idx}_{key}"] = np.asarray(tr[key])
    np.savez_compressed(npz_path, **payload)


def load_trajectories_npz(npz_path: str, num_lanes: int = 6) -> List[Dict[str, np.ndarray]]:
    """Load 6-lane trajectory arrays back from NPZ archive."""
    data = np.load(npz_path)
    out: List[Dict[str, np.ndarray]] = []
    for idx in range(num_lanes):
        out.append(
            {
                "base_pos": np.asarray(data[f"lane{idx}_base_pos"], dtype=np.float32),
                "base_quat": np.asarray(data[f"lane{idx}_base_quat"], dtype=np.float32),
                "dof_pos": np.asarray(data[f"lane{idx}_dof_pos"], dtype=np.float32),
                "vel_x": np.asarray(data[f"lane{idx}_vel_x"], dtype=np.float32),
                "gate": np.asarray(data[f"lane{idx}_gate"], dtype=np.float32),
                "passed_count": np.asarray(data[f"lane{idx}_passed_count"], dtype=np.int32),
            }
        )
    return out


def select_common_or_fallback_env(
    clean_l5: np.ndarray,
    final_x_l5: np.ndarray,
    clean_l6: np.ndarray,
    final_x_l6: np.ndarray,
) -> Dict[str, Any]:
    """Select first shared clean-finish env_idx for Lane 5 & Lane 6, or fallback time-trial indices."""
    c5 = np.asarray(clean_l5, dtype=bool)
    c6 = np.asarray(clean_l6, dtype=bool)
    fx5 = np.asarray(final_x_l5, dtype=np.float64)
    fx6 = np.asarray(final_x_l6, dtype=np.float64)

    both = np.flatnonzero(c5 & c6)
    if len(both) > 0:
        idx = int(both[0])
        return {
            "mode": "shared_initial_seed_final",
            "shared_env_idx": idx,
            "lane5_env_idx": idx,
            "lane6_env_idx": idx,
            "common_count": int(len(both)),
        }

    idx5 = int(np.flatnonzero(c5)[0]) if bool(np.any(c5)) else int(np.argmax(fx5))
    idx6 = int(np.flatnonzero(c6)[0]) if bool(np.any(c6)) else int(np.argmax(fx6))
    return {
        "mode": "synchronized_time_trial",
        "shared_env_idx": None,
        "lane5_env_idx": idx5,
        "lane6_env_idx": idx6,
        "common_count": 0,
    }


def _infer_dnf_hurdle_index(final_x: float, hurdle_positions: Sequence[float]) -> Optional[int]:
    if not hurdle_positions:
        return None
    dists = [abs(float(final_x) - float(hx)) for hx in hurdle_positions]
    best_i = int(np.argmin(dists))
    if dists[best_i] <= 2.5:
        return best_i + 1
    for i, hx in enumerate(hurdle_positions):
        if float(final_x) < float(hx) + 0.5:
            return i + 1
    return len(hurdle_positions)


def _build_lane_policy(
    spec: Dict[str, Any],
    cfg: Dict[str, Any],
    num_actions: int,
    num_envs: int,
    device: str,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Optional[AutonomousExpertRouter]]:
    ptype = spec["policy_type"]
    if ptype == "single_53":
        fn, _ = load_v4_policy(spec["checkpoint"], cfg, 96, num_actions, device)
        return fn, None
    if ptype == "single_92":
        jfn, _ = load_v4_policy(spec["checkpoint"], cfg, 92, num_actions, device)

        def _jump_only(obs_96: torch.Tensor) -> torch.Tensor:
            return jfn(obs_96[..., :92])

        return _jump_only, None
    if ptype == "router_r03":
        jfn, _ = load_v4_policy(spec["jump_checkpoint"], cfg, 92, num_actions, device)
        lfn, _ = load_v4_policy(spec["limbo_checkpoint"], cfg, 96, num_actions, device)
        router = build_router_from_preset(jfn, lfn, R03_CRUISE_PRESET, num_envs, device)
        return router, router
    raise ValueError(f"Unknown policy_type: {ptype}")


def screen_batch_all_correct(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    router_obj: Optional[AutonomousExpertRouter],
    heights_m: Sequence[float],
    batch_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run one parallel batch (num_envs=100, auto_reset=False) and return (all_correct_mask, final_x_arr)."""
    _seed_all(int(batch_seed))
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    if router_obj is not None:
        router_obj.reset(num_envs=n_envs)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    final_x = env.base_pos[:, 0].clone()
    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    bar_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    post_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)

    max_steps = int(env.max_episode_length) + 5
    for _ in range(max_steps):
        if bool(finished.all().item()):
            break
        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, _ = env.step(actions)
        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            goal_flags |= just_done & env.finished_buf
            final_x = torch.where(just_done, env.base_pos[:, 0], final_x)
            over_m = torch.where(just_done.unsqueeze(1), env.hurdle_over_cleared, over_m)
            under_m = torch.where(
                just_done.unsqueeze(1),
                getattr(env, "hurdle_under_v4_local_cleared", env.hurdle_under_cleared),
                under_m,
            )
            bar_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_bar_contact, bar_m)
            post_m = torch.where(just_done.unsqueeze(1), env.hurdle_physical_post_contact, post_m)
            finished |= just_done
            if router_obj is not None:
                done_ids = torch.nonzero(just_done, as_tuple=False).squeeze(-1)
                router_obj.reset(env_ids=done_ids)

    g_np = goal_flags.detach().cpu().numpy()
    over_np = over_m.detach().cpu().numpy()
    under_np = under_m.detach().cpu().numpy()
    no_c = ~(bar_m.detach().cpu().numpy() | post_m.detach().cpu().numpy())
    correct = np.ones((n_envs, n_h), dtype=bool)
    for j, h in enumerate(heights_m):
        correct[:, j] = (over_np[:, j] if float(h) <= 0.16 else under_np[:, j]) & no_c[:, j]
    all_correct = g_np & correct.all(axis=1)
    return all_correct.astype(bool), final_x.detach().cpu().numpy().astype(np.float64)


def record_target_env_from_batch(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    router_obj: Optional[AutonomousExpertRouter],
    heights_m: Sequence[float],
    hurdle_positions: Sequence[float],
    batch_seed: int,
    target_env_idx: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run batch_seed on parallel env and record full per-frame trajectory strictly for target_env_idx."""
    _seed_all(int(batch_seed))
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    n_envs = int(env.num_envs)
    ti = int(target_env_idx)
    if router_obj is not None:
        router_obj.reset(num_envs=n_envs)

    dt = float(env.dt)
    finish_x = float(env.finish_line_x)

    pos_list: List[np.ndarray] = [env.base_pos[ti].detach().cpu().numpy().astype(np.float32)]
    quat_list: List[np.ndarray] = [env.base_quat[ti].detach().cpu().numpy().astype(np.float32)]
    dof_list: List[np.ndarray] = [env.dof_pos[ti].detach().cpu().numpy().astype(np.float32)]
    vx_list: List[float] = [float(env.world_lin_vel[ti, 0].item())]
    gate_list: List[float] = [float(router_obj.gate[ti].item()) if router_obj is not None else 0.0]
    pass_list: List[int] = [0]

    prev_x = float(env.base_pos[ti, 0].item())
    start_cross_t: Optional[float] = None
    finish_cross_t: Optional[float] = None

    done = False
    step_i = 0
    while not done and step_i < int(env.max_episode_length):
        prev_t = step_i * dt
        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, _ = env.step(actions)
        step_i += 1
        curr_t = step_i * dt

        bx = float(env.base_pos[ti, 0].item())
        if start_cross_t is None:
            start_cross_t = interpolate_crossing_time(prev_x, bx, prev_t, curr_t, 0.0)
        if finish_cross_t is None:
            finish_cross_t = interpolate_crossing_time(prev_x, bx, prev_t, curr_t, finish_x)
        prev_x = bx

        passed_now = int((env.hurdle_over_cleared[ti] | env.hurdle_under_v4_local_cleared[ti]).sum().item())
        pos_list.append(env.base_pos[ti].detach().cpu().numpy().astype(np.float32))
        quat_list.append(env.base_quat[ti].detach().cpu().numpy().astype(np.float32))
        dof_list.append(env.dof_pos[ti].detach().cpu().numpy().astype(np.float32))
        vx_list.append(float(env.world_lin_vel[ti, 0].item()))
        gate_list.append(float(router_obj.gate[ti].item()) if router_obj is not None else 0.0)
        pass_list.append(passed_now)

        if router_obj is not None and bool(dones.any().item()):
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            router_obj.reset(env_ids=done_ids)
        done = bool(dones[ti].item())

    goal = bool(env.finished_buf[ti].item())
    term_code = int(env.last_terminal_reason[ti].item())
    term_name = decode_terminal_reason(term_code)
    over_l = [bool(x) for x in env.hurdle_over_cleared[ti].detach().cpu().tolist()]
    under_l = [bool(x) for x in env.hurdle_under_v4_local_cleared[ti].detach().cpu().tolist()]
    bar_c_l = [bool(x) for x in env.hurdle_physical_bar_contact[ti].detach().cpu().tolist()]
    post_c_l = [bool(x) for x in env.hurdle_physical_post_contact[ti].detach().cpu().tolist()]
    all_correct = bool(
        goal
        and all(
            (over_l[j] if float(heights_m[j]) <= 0.16 else under_l[j]) and (not bar_c_l[j]) and (not post_c_l[j])
            for j in range(len(heights_m))
        )
    )
    final_x = float(env.base_pos[ti, 0].item())
    race_time = (
        round(float(finish_cross_t - start_cross_t), 3)
        if (goal and start_cross_t is not None and finish_cross_t is not None)
        else None
    )

    traj = {
        "base_pos": np.stack(pos_list, axis=0),
        "base_quat": np.stack(quat_list, axis=0),
        "dof_pos": np.stack(dof_list, axis=0),
        "vel_x": np.asarray(vx_list, dtype=np.float32),
        "gate": np.asarray(gate_list, dtype=np.float32),
        "passed_count": np.asarray(pass_list, dtype=np.int32),
    }
    meta = {
        "seed_used": int(batch_seed) + ti,
        "batch_seed": int(batch_seed),
        "env_idx": ti,
        "finished": bool(goal),
        "all_correct_finish": bool(all_correct),
        "terminal_reason": term_name,
        "dnf_hurdle_index": None if goal else _infer_dnf_hurdle_index(final_x, hurdle_positions),
        "final_x_m": round(final_x, 3),
        "passed_total": int(pass_list[-1]),
        "episode_time_s": round(step_i * dt, 2),
        "race_time_s": race_time,
        "start_cross_t": round(float(start_cross_t), 4) if start_cross_t is not None else None,
        "finish_cross_t": round(float(finish_cross_t), 4) if finish_cross_t is not None else None,
        "num_frames": int(len(pos_list)),
        "per_hurdle_over": over_l,
        "per_hurdle_under_local": under_l,
        "per_hurdle_bar_contact": bar_c_l,
        "per_hurdle_post_contact": post_c_l,
    }
    return traj, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage FINAL: Parallel batch seed search + 6-lane trajectory collection.")
    parser.add_argument("--config", type=str, default="configs/stage_final_irregular_110m.yaml")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=47000)
    parser.add_argument("--max-batches", type=int, default=2)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    import genesis as gs
    from envs.hurdle_env import HurdleEnv

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    batch_n = int(args.batch_size)
    env_cfg = copy.deepcopy(cfg)
    env_cfg["env"]["num_envs"] = batch_n
    env = HurdleEnv(
        cfg=env_cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
    )
    heights_m = list(cfg["env"]["adaptive_height"]["init_bar_heights_m"])
    hurdle_positions = list(cfg["track"]["hurdle_positions"])

    lane_policies: List[Tuple[Callable[[torch.Tensor], torch.Tensor], Optional[AutonomousExpertRouter]]] = []
    for spec in DEFAULT_LANE_SPECS:
        p_fn, r_obj = _build_lane_policy(spec, cfg, env.num_actions, batch_n, device)
        lane_policies.append((p_fn, r_obj))

    fn5, r5 = lane_policies[4]
    fn6, r6 = lane_policies[5]

    chosen_batch_seed = int(args.seed_start)
    chosen_sel: Optional[Dict[str, Any]] = None
    for b_idx in range(int(args.max_batches)):
        b_seed = int(args.seed_start) + b_idx * batch_n
        print(f"[FINAL] Parallel batch screening (num_envs={batch_n}, batch_seed={b_seed}) for Lane 5 & Lane 6...", flush=True)
        c6, fx6 = screen_batch_all_correct(env, fn6, r6, heights_m, batch_seed=b_seed)
        c5, fx5 = screen_batch_all_correct(env, fn5, r5, heights_m, batch_seed=b_seed)
        sel = select_common_or_fallback_env(c5, fx5, c6, fx6)
        print(
            f"  [batch_seed={b_seed}] Lane5 clean={int(c5.sum())}/{batch_n} | Lane6 clean={int(c6.sum())}/{batch_n} | "
            f"shared={sel['common_count']} -> mode={sel['mode']}",
            flush=True,
        )
        chosen_batch_seed = b_seed
        chosen_sel = sel
        if sel["mode"] == "shared_initial_seed_final":
            break

    assert chosen_sel is not None
    race_mode = str(chosen_sel["mode"])
    shared_env_idx = chosen_sel["shared_env_idx"]
    base_env_idx = int(shared_env_idx) if shared_env_idx is not None else int(chosen_sel["lane6_env_idx"])

    # Record exact single-robot trajectory for each of the 6 lanes on the chosen (batch_seed, env_idx)
    all_trajs: List[Dict[str, np.ndarray]] = []
    all_lane_manifests: List[Dict[str, Any]] = []
    for idx, spec in enumerate(DEFAULT_LANE_SPECS):
        fn, robj = lane_policies[idx]
        target_idx = int(chosen_sel["lane5_env_idx"]) if idx == 4 else (
            int(chosen_sel["lane6_env_idx"]) if idx == 5 else base_env_idx
        )
        tr, meta = record_target_env_from_batch(
            env, fn, robj, heights_m, hurdle_positions, batch_seed=chosen_batch_seed, target_env_idx=target_idx
        )

        ckpts_meta = {}
        for ck_key in ("checkpoint", "jump_checkpoint", "limbo_checkpoint"):
            if ck_key in spec:
                ckpts_meta[ck_key] = os.path.basename(spec[ck_key])
                ckpts_meta[f"{ck_key}_sha256"] = _sha256_file(spec[ck_key])

        lane_entry = {
            "lane_index": spec["lane_index"],
            "tag": spec["tag"],
            "name": spec["name"],
            "generation": spec["generation"],
            "color_name": spec["color_name"],
            "color_rgb": spec["color_rgb"],
            "color_rgba": spec["color_rgba"],
            "checkpoints": ckpts_meta,
            **meta,
        }
        print(
            f"  {spec['tag']:14s} | batch={chosen_batch_seed} env={target_idx:02d} | finished={meta['finished']} "
            f"all_ok={meta['all_correct_finish']} | x={meta['final_x_m']:.2f}m | pass={meta['passed_total']}/10 | "
            f"race_t={meta['race_time_s']}s | reason={meta['terminal_reason']}",
            flush=True,
        )
        all_trajs.append(tr)
        all_lane_manifests.append(lane_entry)

    npz_path = os.path.join(args.output_dir, "final_race_trajectories.npz")
    manifest_path = os.path.join(args.output_dir, "final_race_manifest.json")
    save_trajectories_npz(npz_path, all_trajs)

    manifest = {
        "run_id": args.run_id,
        "stage": "stage_final_irregular_110m",
        "mode": race_mode,
        "common_seed": (int(chosen_batch_seed) + int(shared_env_idx)) if shared_env_idx is not None else None,
        "batch_seed": int(chosen_batch_seed),
        "batch_size": batch_n,
        "shared_env_idx": shared_env_idx,
        "base_seed": int(chosen_batch_seed) + base_env_idx,
        "dt": float(env.dt),
        "max_frames": max(int(t["base_pos"].shape[0]) for t in all_trajs),
        "course": {
            "length_m": float(cfg["track"]["length_m"]),
            "finish_line_x": float(cfg["track"]["finish_line_x"]),
            "hurdle_positions_m": [round(float(x), 2) for x in hurdle_positions],
            "heights_m": [round(float(h), 3) for h in heights_m],
            "irregular_non_alternating": True,
        },
        "lanes": all_lane_manifests,
        "trajectories_npz": os.path.basename(npz_path),
    }
    _atomic_write_json(manifest_path, manifest)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(manifest_path, os.path.join(args.audit_inbox_dir, os.path.basename(manifest_path)))
    print(f"[FINAL] Saved trajectories ({npz_path}) & manifest ({manifest_path})", flush=True)
    del env


if __name__ == "__main__":
    main()
