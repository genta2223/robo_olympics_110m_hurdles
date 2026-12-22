"""Stage 3A-v4.6 Track A: Counterfactual dataset collection, supervised training, and holdout eval for R1-A."""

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
from models.return_router import (  # noqa: E402
    RETURN_DX_CANDIDATES_M,
    RETURN_FEATURE_DIM,
    ReturnDistanceRouter,
    StateDependentExpertRouter,
    extract_return_decision_features,
)
from scripts.diagnose_stage3_v3 import CONTACT_BACKEND_META, _atomic_write_json  # noqa: E402
from scripts.diagnose_stage3_v4 import load_v4_policy  # noqa: E402
from scripts.diagnose_stage3_v43 import build_router_from_preset, is_verified_ovo  # noqa: E402
from scripts.diagnose_stage3_v44 import _make_mixed3_cfg, evaluate_v44_condition  # noqa: E402
from scripts.diagnose_stage3_v45 import compute_oracle_metrics  # noqa: E402

TRAIN_SEEDS: Tuple[int, ...] = tuple(range(44100, 45100, 100))  # 10 seeds x 100 = 1000 states
VAL_SEEDS: Tuple[int, ...] = (45100, 45200)  # 200 states
HOLDOUT_SEEDS: Tuple[int, ...] = (45300, 45400, 45500, 45600)  # 400 episodes


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rollout_branch_with_decision_capture(
    env: Any,
    jump_fn: Callable[[torch.Tensor], torch.Tensor],
    limbo_fn: Callable[[torch.Tensor], torch.Tensor],
    return_dx_m: float,
    decision_dx_m: float,
    num_episodes: int,
    actual_seed: int,
    device: str,
    heights_m: Sequence[float] = (0.10, 0.42, 0.10),
) -> Dict[str, np.ndarray]:
    """Run one counterfactual branch from exact actual_seed and capture causal features at decision_dx_m."""
    preset = {
        "name": f"branch_{return_dx_m:.2f}",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": float(return_dx_m),
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    }
    router = build_router_from_preset(jump_fn, limbo_fn, preset, int(num_episodes), device)

    _seed_all(int(actual_seed))
    env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    router.reset(num_envs=int(env.num_envs))

    n_envs = int(env.num_envs)
    n_h = int(env.num_hurdles)
    k = min(int(num_episodes), n_envs)

    captured = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    cap_feats = torch.zeros((n_envs, RETURN_FEATURE_DIM), device=env.device, dtype=torch.float32)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    fall_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    bypass_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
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
            jump_obs = router.build_jump_obs(obs)
            limbo_obs = router.build_limbo_obs(obs, jump_max_height_m=router.jump_max_height_m)
            mu_jump = jump_fn(jump_obs)
            mu_limbo = limbo_fn(limbo_obs)

            # Capture exact decision-point features just before router commits to JUMP on H3
            has_active = obs[:, 52] > 0.5
            bar_h = obs[:, 51]
            far_dx = obs[:, 50] * 10.0
            near_dx = obs[:, 53]
            dx = torch.where(has_active & (torch.abs(near_dx) < 0.95), near_dx, far_dx)
            at_decision = (
                (~finished)
                & (~captured)
                & (~router.committed)
                & (router.target_gate > 0.5)
                & has_active
                & (bar_h <= router.jump_max_height_m)
                & (dx <= decision_dx_m)
                & (dx > router.release_dx_m)
            )
            if bool(at_decision.any().item()):
                feats_now = extract_return_decision_features(obs, mu_jump, mu_limbo)
                cap_feats = torch.where(at_decision.unsqueeze(-1), feats_now, cap_feats)
                captured |= at_decision

            g = router.step_state_machine(obs)
            actions = torch.lerp(mu_jump, mu_limbo, g.unsqueeze(-1))

        obs, _, dones, extras = env.step(actions)
        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            goal_flags |= just_done & env.finished_buf
            fall_flags |= just_done & (step_tr == 2)
            bypass_flags |= just_done & (step_tr == 5)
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

    g_np = goal_flags[:k].detach().cpu().numpy()
    over_np = over_m[:k].detach().cpu().numpy()
    under_np = under_v4_m[:k].detach().cpu().numpy()
    bar_np = phys_bar_m[:k].detach().cpu().numpy()
    post_np = phys_post_m[:k].detach().cpu().numpy()
    evx_np = entry_vx_m[:k].detach().cpu().numpy()
    cvx_np = cross_vx_m[:k].detach().cpu().numpy()

    ovo_mask = is_verified_ovo(g_np, over_np, under_np, bar_np, post_np)
    valid_spd = np.isfinite(evx_np[:, 1]) & np.isfinite(cvx_np[:, 1]) & (evx_np[:, 1] >= 1.30)
    ret_1 = np.where(valid_spd, cvx_np[:, 1] / np.maximum(evx_np[:, 1], 1e-6), 0.0)
    fast_mask = ovo_mask & valid_spd & (cvx_np[:, 1] >= 1.40) & (ret_1 >= 0.90)

    return {
        "captured": captured[:k].detach().cpu().numpy().astype(bool),
        "features": cap_feats[:k].detach().cpu().numpy().astype(np.float32),
        "ovo": ovo_mask.astype(np.float32),
        "fast": fast_mask.astype(np.float32),
        "fall": fall_flags[:k].detach().cpu().numpy().astype(np.float32),
        "bypass": bypass_flags[:k].detach().cpu().numpy().astype(np.float32),
    }


def collect_counterfactual_split(
    env: Any,
    jump_fn: Callable[[torch.Tensor], torch.Tensor],
    limbo_fn: Callable[[torch.Tensor], torch.Tensor],
    seeds: Sequence[int],
    num_episodes: int,
    decision_dx_m: float,
    device: str,
) -> Dict[str, Any]:
    """Collect 5-branch counterfactual dataset across seeds and verify prefix state equivalence."""
    xs, y_ovo, y_fast, y_fall, y_byp = [], [], [], [], []
    max_prefix_diff = 0.0
    total_episodes = 0
    total_captured = 0

    for sd in seeds:
        branches = [
            _rollout_branch_with_decision_capture(
                env, jump_fn, limbo_fn, dx_m, decision_dx_m, num_episodes, int(sd), device
            )
            for dx_m in RETURN_DX_CANDIDATES_M
        ]
        cap_all = np.all([b["captured"] for b in branches], axis=0)
        total_episodes += int(len(cap_all))
        total_captured += int(np.sum(cap_all))

        if bool(np.any(cap_all)):
            ref_feat = branches[0]["features"][cap_all]
            for b in branches[1:]:
                diff = float(np.max(np.abs(b["features"][cap_all] - ref_feat)))
                if diff > max_prefix_diff:
                    max_prefix_diff = diff
            xs.append(ref_feat)
            y_ovo.append(np.stack([b["ovo"][cap_all] for b in branches], axis=1))
            y_fast.append(np.stack([b["fast"][cap_all] for b in branches], axis=1))
            y_fall.append(np.stack([b["fall"][cap_all] for b in branches], axis=1))
            y_byp.append(np.stack([b["bypass"][cap_all] for b in branches], axis=1))

    return {
        "X": np.concatenate(xs, axis=0) if xs else np.zeros((0, RETURN_FEATURE_DIM), dtype=np.float32),
        "ovo": np.concatenate(y_ovo, axis=0) if y_ovo else np.zeros((0, len(RETURN_DX_CANDIDATES_M)), dtype=np.float32),
        "fast": np.concatenate(y_fast, axis=0) if y_fast else np.zeros((0, len(RETURN_DX_CANDIDATES_M)), dtype=np.float32),
        "fall": np.concatenate(y_fall, axis=0) if y_fall else np.zeros((0, len(RETURN_DX_CANDIDATES_M)), dtype=np.float32),
        "bypass": np.concatenate(y_byp, axis=0) if y_byp else np.zeros((0, len(RETURN_DX_CANDIDATES_M)), dtype=np.float32),
        "total_episodes": total_episodes,
        "captured_episodes": total_captured,
        "prefix_max_abs_diff": max_prefix_diff,
    }


def train_router_supervised(
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    lr: float = 3e-4,
    max_epochs: int = 60,
    batch_size: int = 64,
    patience: int = 10,
    minimum_predicted_gain: float = 0.05,
    seed: int = 46001,
    device: str = "cpu",
) -> Tuple[ReturnDistanceRouter, Dict[str, Any]]:
    """Train ReturnDistanceRouter with AdamW + Early Stopping on strictly separated train/val splits."""
    _seed_all(seed)
    model = ReturnDistanceRouter(
        input_dim=int(train_data["X"].shape[1]),
        hidden_dims=(128, 64),
        candidates_m=RETURN_DX_CANDIDATES_M,
        minimum_predicted_gain=minimum_predicted_gain,
    ).to(device)

    x_tr = torch.tensor(train_data["X"], dtype=torch.float32, device=device)
    t_tr = {k: torch.tensor(train_data[k], dtype=torch.float32, device=device) for k in ("ovo", "fast", "fall", "bypass")}
    x_va = torch.tensor(val_data["X"], dtype=torch.float32, device=device)
    t_va = {k: torch.tensor(val_data[k], dtype=torch.float32, device=device) for k in ("ovo", "fast", "fall", "bypass")}

    model.set_normalization(x_tr.mean(dim=0), x_tr.std(dim=0, unbiased=False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    n_tr = int(x_tr.shape[0])

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            logits = model(x_tr[idx])
            batch_t = {k: v[idx] for k, v in t_tr.items()}
            loss, _ = model.compute_multilabel_bce_loss(logits, batch_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va)
            va_loss, va_bd = model.compute_multilabel_bce_loss(va_logits, t_va)
        if float(va_loss.item()) < best_val_loss - 1e-6:
            best_val_loss = float(va_loss.item())
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, final_tr_bd = model.compute_multilabel_bce_loss(model(x_tr), t_tr)
        _, final_va_bd = model.compute_multilabel_bce_loss(model(x_va), t_va)

    return model, {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "train_loss_breakdown": {k: round(v, 6) for k, v in final_tr_bd.items()},
        "val_loss_breakdown": {k: round(v, 6) for k, v in final_va_bd.items()},
        "train_samples": int(x_tr.shape[0]),
        "val_samples": int(x_va.shape[0]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A-v4.6 Track A: Train and evaluate ReturnDistanceRouter (R1-A).")
    parser.add_argument("--config", type=str, default="configs/stage3a_v45_x110.yaml")
    parser.add_argument("--jump-checkpoint", type=str, required=True)
    parser.add_argument("--limbo-checkpoint", type=str, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--output-json", type=str, default="reports/audit_logs/diagnose_stage3a_v46_r1a.json")
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    parser.add_argument("--decision-dx-m", type=float, default=2.20)
    parser.add_argument("--min-gain", type=float, default=0.05)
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

    mixed_cfg = _make_mixed3_cfg(cfg, heights=[0.10, 0.42, 0.10], num_envs=int(args.num_episodes))
    mixed_env = HurdleEnv(
        cfg=mixed_cfg, device=device, show_viewer=False, add_camera=False, auto_reset=False, randomize_reset=True
    )
    jump_fn, _ = load_v4_policy(args.jump_checkpoint, cfg, 92, mixed_env.num_actions, device)
    limbo_fn, _ = load_v4_policy(args.limbo_checkpoint, cfg, 96, mixed_env.num_actions, device)

    print("[V46-R1A] Collecting counterfactual training split (10 seeds x 100 ep x 5 branches)...", flush=True)
    train_data = collect_counterfactual_split(
        mixed_env, jump_fn, limbo_fn, TRAIN_SEEDS, args.num_episodes, args.decision_dx_m, device
    )
    print(
        f"[V46-R1A] Train captured={train_data['captured_episodes']}/{train_data['total_episodes']} "
        f"prefix_max_abs_diff={train_data['prefix_max_abs_diff']:.3e}",
        flush=True,
    )

    val_data = collect_counterfactual_split(
        mixed_env, jump_fn, limbo_fn, VAL_SEEDS, args.num_episodes, args.decision_dx_m, device
    )
    print(
        f"[V46-R1A] Val captured={val_data['captured_episodes']}/{val_data['total_episodes']} "
        f"prefix_max_abs_diff={val_data['prefix_max_abs_diff']:.3e}",
        flush=True,
    )

    router_net, train_info = train_router_supervised(
        train_data, val_data, lr=3e-4, max_epochs=60, minimum_predicted_gain=args.min_gain, device=device
    )
    ckpt_out = os.path.join(args.run_dir, "return_router_r1a.pt")
    torch.save(
        {
            "state_dict": router_net.state_dict(),
            "input_dim": router_net.input_dim,
            "hidden_dims": router_net.hidden_dims,
            "candidates_m": router_net.candidates_m,
            "minimum_predicted_gain": router_net.minimum_predicted_gain,
            "decision_dx_m": args.decision_dx_m,
            "jump_checkpoint": os.path.basename(args.jump_checkpoint),
            "limbo_checkpoint": os.path.basename(args.limbo_checkpoint),
        },
        ckpt_out,
    )
    print(f"[V46-R1A] Saved R1-A weights -> {ckpt_out} | train_info={train_info}", flush=True)

    # Holdout 4-way evaluation on unused seeds [45300, 45400, 45500, 45600] (400 episodes)
    t0_preset = {
        "name": "T0_180_012",
        "jump_to_limbo_commit_dx_m": 1.80,
        "jump_to_limbo_blend_time_s": 0.12,
        "limbo_to_jump_commit_dx_m": 1.80,
        "limbo_to_jump_blend_time_s": 0.12,
        "immediate_return_to_jump": False,
    }
    router_t0 = build_router_from_preset(jump_fn, limbo_fn, t0_preset, int(args.num_episodes), device)
    router_r1a = StateDependentExpertRouter(
        jump_fn=jump_fn,
        limbo_fn=limbo_fn,
        return_router=router_net,
        decision_dx_m=args.decision_dx_m,
        minimum_predicted_gain=args.min_gain,
        shuffle_features=False,
        num_envs=int(args.num_episodes),
        device=device,
        jump_to_limbo_commit_dx_m=1.80,
        jump_to_limbo_blend_time_s=0.12,
        limbo_to_jump_commit_dx_m=1.80,
        limbo_to_jump_blend_time_s=0.12,
    )
    router_shuf = StateDependentExpertRouter(
        jump_fn=jump_fn,
        limbo_fn=limbo_fn,
        return_router=router_net,
        decision_dx_m=args.decision_dx_m,
        minimum_predicted_gain=args.min_gain,
        shuffle_features=True,
        num_envs=int(args.num_episodes),
        device=device,
        jump_to_limbo_commit_dx_m=1.80,
        jump_to_limbo_blend_time_s=0.12,
        limbo_to_jump_commit_dx_m=1.80,
        limbo_to_jump_blend_time_s=0.12,
    )

    t0_rows = [
        evaluate_v44_condition(mixed_env, router_t0, [0.10, 0.42, 0.10], args.num_episodes, actual_seed=sd, router_obj=router_t0)
        for sd in HOLDOUT_SEEDS
    ]
    r1a_rows = [
        evaluate_v44_condition(mixed_env, router_r1a, [0.10, 0.42, 0.10], args.num_episodes, actual_seed=sd, router_obj=router_r1a)
        for sd in HOLDOUT_SEEDS
    ]
    shuf_rows = [
        evaluate_v44_condition(mixed_env, router_shuf, [0.10, 0.42, 0.10], args.num_episodes, actual_seed=sd, router_obj=router_shuf)
        for sd in HOLDOUT_SEEDS
    ]

    # Holdout Oracle (single pass over 4 holdout seeds x 5 branches, also checking prefix_max_abs_diff)
    all_ovo_ho, all_fast_ho, all_fall_ho = [], [], []
    holdout_prefix_diff = 0.0
    for sd in HOLDOUT_SEEDS:
        brs = [
            _rollout_branch_with_decision_capture(
                mixed_env, jump_fn, limbo_fn, dx_m, args.decision_dx_m, args.num_episodes, int(sd), device
            )
            for dx_m in RETURN_DX_CANDIDATES_M
        ]
        cap_all = np.all([b["captured"] for b in brs], axis=0)
        if bool(np.any(cap_all)):
            ref_f = brs[0]["features"][cap_all]
            for b in brs[1:]:
                holdout_prefix_diff = max(holdout_prefix_diff, float(np.max(np.abs(b["features"][cap_all] - ref_f))))
        all_ovo_ho.append(np.stack([b["ovo"] > 0.5 for b in brs], axis=1))
        all_fast_ho.append(np.stack([b["fast"] > 0.5 for b in brs], axis=1))
        all_fall_ho.append(np.stack([b["fall"] > 0.5 for b in brs], axis=1))
    holdout_oracle = compute_oracle_metrics(
        np.concatenate(all_ovo_ho, axis=0),
        np.concatenate(all_fast_ho, axis=0),
        np.concatenate(all_fall_ho, axis=0),
        [f"dx_{dx:.2f}" for dx in RETURN_DX_CANDIDATES_M],
    )
    holdout_cf = {"prefix_max_abs_diff": holdout_prefix_diff}

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "mean_ovo": round(float(np.mean([r["over_under_over_finish_rate"] for r in rows])), 4),
            "mean_fast_ovo": round(float(np.mean([r["fast_ovo_finish_rate"] for r in rows])), 4),
            "mean_fall": round(float(np.mean([r["exclusive_terminal_rates"]["physical_fall"] for r in rows])), 4),
            "mean_bypass": round(float(np.mean([r["exclusive_terminal_rates"]["bypass"] for r in rows])), 4),
            "by_seed": rows,
        }

    t0_agg = _agg(t0_rows)
    r1a_agg = _agg(r1a_rows)
    shuf_agg = _agg(shuf_rows)
    print(
        f"[V46-R1A HOLDOUT (400ep)] T0={t0_agg['mean_ovo']:.3f} | R1-A={r1a_agg['mean_ovo']:.3f} "
        f"(+{r1a_agg['mean_ovo'] - t0_agg['mean_ovo']:.3f}) | Shuffled={shuf_agg['mean_ovo']:.3f} | "
        f"Oracle={holdout_oracle['oracle_ovo']:.3f}",
        flush=True,
    )

    report = {
        "mode": "v46_r1a_supervised_router",
        "run_id": args.run_id,
        **CONTACT_BACKEND_META,
        "jump_checkpoint": os.path.basename(args.jump_checkpoint),
        "jump_sha256": _sha256_file(args.jump_checkpoint),
        "limbo_checkpoint": os.path.basename(args.limbo_checkpoint),
        "limbo_sha256": _sha256_file(args.limbo_checkpoint),
        "router_checkpoint": os.path.basename(ckpt_out),
        "router_sha256": _sha256_file(ckpt_out),
        "decision_dx_m": args.decision_dx_m,
        "minimum_predicted_gain": args.min_gain,
        "candidates_m": list(RETURN_DX_CANDIDATES_M),
        "train_seeds": list(TRAIN_SEEDS),
        "val_seeds": list(VAL_SEEDS),
        "holdout_seeds": list(HOLDOUT_SEEDS),
        "dataset_audit": {
            "train_total_episodes": train_data["total_episodes"],
            "train_captured_episodes": train_data["captured_episodes"],
            "train_prefix_max_abs_diff": train_data["prefix_max_abs_diff"],
            "val_total_episodes": val_data["total_episodes"],
            "val_captured_episodes": val_data["captured_episodes"],
            "val_prefix_max_abs_diff": val_data["prefix_max_abs_diff"],
            "holdout_prefix_max_abs_diff": holdout_cf["prefix_max_abs_diff"],
        },
        "training": train_info,
        "holdout_comparison": {
            "T0_fixed": t0_agg,
            "R1_A": r1a_agg,
            "R1_A_shuffled": shuf_agg,
            "Oracle": holdout_oracle,
            "r1a_minus_t0_ovo": round(r1a_agg["mean_ovo"] - t0_agg["mean_ovo"], 4),
            "r1a_minus_shuffled_ovo": round(r1a_agg["mean_ovo"] - shuf_agg["mean_ovo"], 4),
        },
    }
    _atomic_write_json(args.output_json, report)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))
    del mixed_env


if __name__ == "__main__":
    main()
