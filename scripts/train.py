"""PPO training entry point for Robo-Olympics 110m Hurdles (Genesis + RSL-RL)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure repository root is importable when invoked as `python scripts/train.py`
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import genesis as gs
from rsl_rl.runners import OnPolicyRunner
import torch
import yaml

from envs.hurdle_env import HurdleEnv


def build_rsl_rl_cfg(cfg: Dict[str, Any], run_id: str) -> Dict[str, Any]:
    """Convert project YAML config to RSL-RL OnPolicyRunner config dictionary."""
    ppo = cfg["ppo"]
    stage = str(cfg.get("stage", "stage0_smoke"))
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": float(ppo.get("clip_param", 0.2)),
            "desired_kl": float(ppo.get("desired_kl", 0.01)),
            "entropy_coef": float(ppo.get("entropy_coef", 0.01)),
            "gamma": float(ppo.get("gamma", 0.99)),
            "lam": float(ppo.get("lam", 0.95)),
            "learning_rate": float(ppo.get("learning_rate", 1e-3)),
            "max_grad_norm": float(ppo.get("max_grad_norm", 1.0)),
            "num_learning_epochs": int(ppo.get("num_learning_epochs", 4)),
            "num_mini_batches": int(ppo.get("num_mini_batches", 4)),
            "schedule": str(ppo.get("schedule", "adaptive")),
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "policy": {
            "class_name": "ActorCritic",
            "activation": str(ppo.get("activation", "elu")),
            "actor_hidden_dims": list(ppo.get("policy_hidden_dims", [256, 128, 64])),
            "critic_hidden_dims": list(ppo.get("critic_hidden_dims", [256, 128, 64])),
            "init_noise_std": float(ppo.get("init_noise_std", 1.0)),
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": stage,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": int(ppo.get("max_iterations", 60)),
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": run_id,
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": int(ppo.get("num_steps_per_env", 24)),
        "save_interval": int(ppo.get("save_interval", 30)),
        "empirical_normalization": False,
        "seed": int(cfg.get("seed", 42)),
    }


def _get_policy_module(runner: OnPolicyRunner) -> Any:
    return getattr(runner.alg, "actor_critic", None) or getattr(runner.alg, "policy", None)


def get_action_noise_std(runner: OnPolicyRunner) -> float:
    """Return current mean action exploration std from the actor-critic policy."""
    policy = _get_policy_module(runner)
    if policy is None:
        return 0.0
    if hasattr(policy, "std") and isinstance(policy.std, torch.Tensor):
        return float(policy.std.detach().mean().item())
    if hasattr(policy, "log_std") and isinstance(policy.log_std, torch.Tensor):
        return float(torch.exp(policy.log_std.detach()).mean().item())
    return 0.0


def clamp_action_noise_std(runner: OnPolicyRunner, min_std: float = 0.10, max_std: float = 0.80) -> float:
    """Clamp policy std (or log_std) in-place to prevent exploration noise divergence."""
    policy = _get_policy_module(runner)
    if policy is None:
        return 0.0
    with torch.no_grad():
        if hasattr(policy, "std") and isinstance(policy.std, torch.Tensor):
            policy.std.clamp_(min=min_std, max=max_std)
            return float(policy.std.mean().item())
        if hasattr(policy, "log_std") and isinstance(policy.log_std, torch.Tensor):
            policy.log_std.clamp_(min=math.log(min_std), max=math.log(max_std))
            return float(torch.exp(policy.log_std).mean().item())
    return 0.0


def _sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_expected_parent_sha256(ckpt_path: Optional[str], expected_sha256: Optional[str]) -> Optional[str]:
    """Verify parent checkpoint SHA-256 before loading; raise RuntimeError on mismatch or missing file."""
    actual = _sha256_file(ckpt_path) if ckpt_path else None
    if expected_sha256 is None or str(expected_sha256).strip() == "":
        return actual
    expected_norm = str(expected_sha256).strip().lower()
    if not ckpt_path or actual is None:
        raise RuntimeError(
            f"Parent checkpoint required by expected_parent_sha256={expected_norm}, but file not found: {ckpt_path}"
        )
    if actual.lower() != expected_norm:
        raise RuntimeError(
            f"Parent checkpoint SHA-256 mismatch for {ckpt_path}: "
            f"expected={expected_norm}, actual={actual}"
        )
    return actual


def rescale_policy_std(
    policy: Any,
    target_mean: float = 0.25,
    min_std: float = 0.10,
    max_std: float = 0.45,
    preserve_joint_ratios: bool = True,
    freeze: bool = False,
    mode: str = "scale_to_target_mean",
) -> Dict[str, Any]:
    """Rescale policy action std (or log_std) in-place to target_mean, clamped to [min_std, max_std].

    Preserves joint-wise std ratios when `preserve_joint_ratios=True` and leaves actor mean weights untouched.
    """
    if policy is None:
        raise ValueError("Policy module is None; cannot rescale action std.")
    if mode not in ("scale_to_target_mean", "uniform"):
        raise ValueError(f"Unsupported resume_action_std mode: {mode}")

    uses_std = hasattr(policy, "std") and isinstance(policy.std, torch.Tensor)
    uses_log_std = (not uses_std) and hasattr(policy, "log_std") and isinstance(policy.log_std, torch.Tensor)
    if not (uses_std or uses_log_std):
        raise ValueError("Policy has neither tensor `std` nor `log_std` parameter.")

    with torch.no_grad():
        if uses_std:
            param = policy.std
            param_name = "std"
            before = param.detach().clone().to(dtype=torch.float32)
        else:
            param = policy.log_std
            param_name = "log_std"
            before = torch.exp(param.detach().clone().to(dtype=torch.float32))

        mean_before = float(before.mean().item())
        if mode == "scale_to_target_mean" and preserve_joint_ratios and mean_before > 1e-8:
            scale = float(target_mean) / mean_before
            after = torch.clamp(before * scale, min=float(min_std), max=float(max_std))
        else:
            clamped_target = max(float(min_std), min(float(max_std), float(target_mean)))
            after = torch.full_like(before, clamped_target)

        if uses_std:
            param.copy_(after.to(device=param.device, dtype=param.dtype))
            actual_after = param.detach().to(dtype=torch.float32)
        else:
            param.copy_(torch.log(after).to(device=param.device, dtype=param.dtype))
            actual_after = torch.exp(param.detach().to(dtype=torch.float32))

    if freeze and hasattr(param, "requires_grad_"):
        param.requires_grad_(False)

    return {
        "enabled": True,
        "mode": mode,
        "param_name": param_name,
        "target_mean": float(target_mean),
        "min_std": float(min_std),
        "max_std": float(max_std),
        "preserve_joint_ratios": bool(preserve_joint_ratios),
        "freeze": bool(freeze),
        "std_before": [round(float(x), 6) for x in before.reshape(-1).cpu().tolist()],
        "std_after": [round(float(x), 6) for x in actual_after.reshape(-1).cpu().tolist()],
        "mean_before": round(mean_before, 6),
        "mean_after": round(float(actual_after.mean().item()), 6),
    }


EXPANDABLE_FIRST_LAYER_KEYS = frozenset({"actor.0.weight", "critic.0.weight"})


def expand_state_dict_obs_dim(
    ckpt_state_dict: Dict[str, torch.Tensor],
    target_state_dict: Dict[str, torch.Tensor],
    fold_constant_flat_inputs: bool = False,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Zero-pad input columns of actor.0.weight and critic.0.weight when transferring smaller obs dim.

    When `fold_constant_flat_inputs=True` (Stage 1 53-dim -> v4.1 96-dim), folds the constant flat-track
    col 50 (=1.0) contribution into `*.0.bias` and zeroes cols 50:53 and 53:, so expanded policy output
    is mathematically identical to flat Stage 1 parent even when cols 50..52 carry real hurdle values.
    """
    adapted: Dict[str, torch.Tensor] = {}
    expanded_keys: List[str] = []
    folded_bias_deltas: Dict[str, torch.Tensor] = {}

    for k, target_tensor in target_state_dict.items():
        if k not in ckpt_state_dict:
            adapted[k] = target_tensor.clone()
            continue
        src_tensor = ckpt_state_dict[k]
        if src_tensor.shape == target_tensor.shape:
            adapted[k] = src_tensor.to(device=target_tensor.device, dtype=target_tensor.dtype)
        elif (
            k in EXPANDABLE_FIRST_LAYER_KEYS
            and src_tensor.ndim == 2
            and target_tensor.ndim == 2
            and src_tensor.shape[0] == target_tensor.shape[0]
            and src_tensor.shape[1] < target_tensor.shape[1]
        ):
            new_w = torch.zeros_like(target_tensor)
            src_dev = src_tensor.to(device=target_tensor.device, dtype=target_tensor.dtype)
            if fold_constant_flat_inputs and src_tensor.shape[1] == 53:
                new_w[:, :50] = src_dev[:, :50]
                # Cols 50:53 and 53: remain strictly 0.0; fold col 50 weight into bias
                bias_key = k.replace(".weight", ".bias")
                folded_bias_deltas[bias_key] = src_dev[:, 50].clone()
                expanded_keys.append(f"{k}:{tuple(src_tensor.shape)}->{tuple(target_tensor.shape)}[folded_50]")
            else:
                new_w[:, : src_tensor.shape[1]] = src_dev
                expanded_keys.append(f"{k}:{tuple(src_tensor.shape)}->{tuple(target_tensor.shape)}")
            adapted[k] = new_w
        else:
            raise ValueError(
                f"Incompatible tensor shape for '{k}': checkpoint {tuple(src_tensor.shape)} "
                f"vs target {tuple(target_tensor.shape)}"
            )

    for bias_key, delta in folded_bias_deltas.items():
        if bias_key in adapted:
            adapted[bias_key] = adapted[bias_key] + delta.to(device=adapted[bias_key].device, dtype=adapted[bias_key].dtype)

    return adapted, expanded_keys


def _forward_mlp_from_sd(sd: Dict[str, torch.Tensor], prefix: str, x: torch.Tensor) -> torch.Tensor:
    """Evaluate sequential Linear+ELU MLP directly from state_dict keys (e.g. actor.0, actor.2, ...)."""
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


def load_checkpoint_with_obs_expansion(
    runner: OnPolicyRunner,
    ckpt_path: str,
    device: str,
    reset_optimizer: bool = False,
    output_dir: Optional[str] = None,
    audit_inbox_dir: Optional[str] = None,
    fold_constant_flat_inputs: bool = False,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Load checkpoint into runner, zero-padding actor.0/critic.0 weights if obs dim expanded.

    Supports matched optimizer state reset (`optimizer.state.clear()`) and Stage 3A-v4.1 constant-col folding.
    Returns (expanded: bool, transfer_report: Optional[dict]).
    """
    policy = _get_policy_module(runner)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_model_sd = ckpt.get("model_state_dict", ckpt)
    target_sd = policy.state_dict()

    needs_expansion = any(
        k in ckpt_model_sd and ckpt_model_sd[k].shape != target_sd[k].shape for k in target_sd.keys()
    )

    if not needs_expansion:
        runner.load(ckpt_path)
        opt_state_count = None
        if reset_optimizer and hasattr(runner.alg, "optimizer") and runner.alg.optimizer is not None:
            runner.alg.optimizer.state.clear()
            opt_state_count = len(runner.alg.optimizer.state)
            print(f"[train] Cleared Adam optimizer state for same-dim resume (state_count={opt_state_count})")
        return False, None

    adapted_sd, expanded_keys = expand_state_dict_obs_dim(
        ckpt_model_sd,
        target_sd,
        fold_constant_flat_inputs=fold_constant_flat_inputs,
    )
    policy.load_state_dict(adapted_sd, strict=True)
    runner.current_learning_iteration = int(ckpt.get("iter", 0))
    opt_state_count = 0
    if hasattr(runner.alg, "optimizer") and runner.alg.optimizer is not None:
        runner.alg.optimizer.state.clear()
        opt_state_count = len(runner.alg.optimizer.state)
    print(f"[train] Expanded checkpoint obs dimensions (fresh Adam optimizer, state_count={opt_state_count}): {expanded_keys}")

    # Verify exact functional equivalence
    src_dim = int(ckpt_model_sd["actor.0.weight"].shape[1])
    dst_dim = int(target_sd["actor.0.weight"].shape[1])
    gen = torch.Generator(device="cpu")
    gen.manual_seed(23084)
    obs_src = torch.randn((32, src_dim), generator=gen, dtype=torch.float32).to(device=device)
    extra_rand = torch.randn((32, dst_dim - src_dim), generator=gen, dtype=torch.float32).to(device=device)
    if fold_constant_flat_inputs and src_dim == 53:
        # Realistic hurdle observations (virtual 42cm, real 42cm, real 46cm) with non-[1,0,0] cols 50..52
        obs_flat_ref = obs_src.clone()
        obs_flat_ref[:, 50] = 1.0
        obs_flat_ref[:, 51] = 0.0
        obs_flat_ref[:, 52] = 0.0

        obs_dst_zero = torch.cat([obs_flat_ref, torch.zeros_like(extra_rand)], dim=-1)
        obs_dst_rand = torch.cat([obs_src, extra_rand], dim=-1)
        # Inject realistic non-[1,0,0] hurdle observations into cols 50..52
        obs_dst_rand[:10, 50] = 0.15
        obs_dst_rand[:10, 51] = 0.42
        obs_dst_rand[:10, 52] = 1.0
        obs_dst_rand[10:20, 50] = 0.05
        obs_dst_rand[10:20, 51] = 0.42
        obs_dst_rand[10:20, 52] = 1.0
        obs_dst_rand[20:, 50] = 0.02
        obs_dst_rand[20:, 51] = 0.46
        obs_dst_rand[20:, 52] = 1.0
        ref_in_53 = obs_flat_ref
    else:
        obs_dst_zero = torch.cat([obs_src, torch.zeros_like(extra_rand)], dim=-1)
        obs_dst_rand = torch.cat([obs_src, extra_rand], dim=-1)
        ref_in_53 = obs_src

    with torch.no_grad():
        parent_act = _forward_mlp_from_sd(ckpt_model_sd, "actor", ref_in_53)
        parent_val = _forward_mlp_from_sd(ckpt_model_sd, "critic", ref_in_53)
        child_act_zero = policy.act_inference(obs_dst_zero) if hasattr(policy, "act_inference") else _forward_mlp_from_sd(policy.state_dict(), "actor", obs_dst_zero)
        child_act_rand = policy.act_inference(obs_dst_rand) if hasattr(policy, "act_inference") else _forward_mlp_from_sd(policy.state_dict(), "actor", obs_dst_rand)
        child_val_rand = policy.evaluate(obs_dst_rand) if hasattr(policy, "evaluate") else _forward_mlp_from_sd(policy.state_dict(), "critic", obs_dst_rand)

        max_actor_diff_zero = float(torch.max(torch.abs(parent_act - child_act_zero)).item())
        max_actor_diff_rand = float(torch.max(torch.abs(parent_act - child_act_rand)).item())
        max_critic_diff_rand = float(torch.max(torch.abs(parent_val - child_val_rand)).item())
        critic_equiv_1e_5 = bool(torch.allclose(parent_val, child_val_rand, atol=1e-5, rtol=1e-5))

        unfolded_actor_diff = None
        if fold_constant_flat_inputs and src_dim == 53:
            unfolded_act = _forward_mlp_from_sd(ckpt_model_sd, "actor", obs_dst_rand[:, :53])
            unfolded_actor_diff = float(torch.max(torch.abs(parent_act - unfolded_act)).item())
        max_std_diff = 0.0
        if "std" in ckpt_model_sd and hasattr(policy, "std") and isinstance(policy.std, torch.Tensor):
            max_std_diff = float(
                torch.max(torch.abs(ckpt_model_sd["std"].to(device=policy.std.device) - policy.std.detach())).item()
            )
        elif "log_std" in ckpt_model_sd and hasattr(policy, "log_std") and isinstance(policy.log_std, torch.Tensor):
            p_std = torch.exp(ckpt_model_sd["log_std"].to(device=policy.log_std.device))
            c_std = torch.exp(policy.log_std.detach())
            max_std_diff = float(torch.max(torch.abs(p_std - c_std)).item())

    report = {
        "parent_checkpoint": os.path.basename(ckpt_path),
        "parent_checkpoint_sha256": _sha256_file(ckpt_path),
        "src_obs_dim": src_dim,
        "dst_obs_dim": dst_dim,
        "expanded_keys": expanded_keys,
        "max_abs_actor_diff_zero_pad": max_actor_diff_zero,
        "max_abs_actor_diff_rand_pad": max_actor_diff_rand,
        "max_abs_critic_diff_rand_pad": max_critic_diff_rand,
        "max_abs_std_diff": max_std_diff,
        "fold_constant_flat_inputs": bool(fold_constant_flat_inputs),
        "unfolded_actor_diff_reference": unfolded_actor_diff,
        "actor_equivalent_1e_6": max(max_actor_diff_zero, max_actor_diff_rand) <= 1e-6,
        "critic_equivalent_1e_6": max_critic_diff_rand <= 1e-6,
        "critic_equivalent_1e_5": critic_equiv_1e_5,
        "std_equivalent_1e_7": max_std_diff <= 1e-7,
        "optimizer_state_count": opt_state_count,
    }
    print(
        f"[train] Transfer equivalence ({src_dim}->{dst_dim}): "
        f"actor_diff={max_actor_diff_rand:.3e}, critic_diff={max_critic_diff_rand:.3e}, "
        f"std_diff={max_std_diff:.3e}, opt_state_count={opt_state_count}"
    )
    if not (
        report["actor_equivalent_1e_6"]
        and report["critic_equivalent_1e_5"]
        and report["std_equivalent_1e_7"]
        and opt_state_count == 0
    ):
        raise RuntimeError(f"Transfer equivalence check failed: {report}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_fnames = ["v7e_transfer_equivalence.json", "v7b_transfer_equivalence.json"]
        inbox_fname = "v7e_transfer_equivalence.json"
        if dst_dim == 88:
            out_fnames.append("stage3a_transfer_equivalence.json")
            inbox_fname = "stage3a_transfer_equivalence.json"
        elif dst_dim == 92:
            out_fnames = ["stage3a_v4_transfer_equivalence.json"]
            inbox_fname = "stage3a_v4_transfer_equivalence.json"
        elif dst_dim == 96:
            out_fnames = ["stage3a_v41_transfer_equivalence.json"]
            inbox_fname = "stage3a_v41_transfer_equivalence.json"
        for fname in out_fnames:
            with open(os.path.join(output_dir, fname), "w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
        if audit_inbox_dir:
            os.makedirs(audit_inbox_dir, exist_ok=True)
            with open(os.path.join(audit_inbox_dir, inbox_fname), "w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=2)
                f.write("\n")

    return True, report


def install_residual_actor_critic(
    runner: OnPolicyRunner,
    env: HurdleEnv,
    cfg: Dict[str, Any],
    ckpt_path: str,
    device: str,
    target_lr: float,
    output_dir: Optional[str] = None,
    audit_inbox_dir: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Install frozen-parent + trainable-residual (or frozen-complete-teacher gated v3.1) ActorCritic."""
    from models.residual_actor_critic import GatedSecondResidualActorCritic, ResidualActorCritic

    res_cfg = cfg.get("residual_policy", {}) or {}
    ppo_cfg = cfg.get("ppo", {}) or {}
    parent_obs_dim = int(res_cfg.get("parent_obs_dim", 84))
    parent_hidden = tuple(res_cfg.get("parent_hidden_dims", [512, 256, 128]))
    res_hidden = tuple(res_cfg.get("residual_hidden_dims", [256, 256, 128]))
    critic_hidden = tuple(res_cfg.get("critic_hidden_dims", [512, 256, 128]))
    residual_scale = float(res_cfg.get("residual_scale", 0.50))
    parent_ref_h = float(res_cfg.get("parent_ref_height_m", 0.10))
    init_noise_std = float(ppo_cfg.get("init_noise_std", 0.5))

    if bool(res_cfg.get("freeze_complete_teacher", False)):
        gated_ac = GatedSecondResidualActorCritic(
            num_obs=int(env.num_obs),
            parent_obs_dim=parent_obs_dim,
            num_actions=int(env.num_actions),
            parent_hidden_dims=parent_hidden,
            teacher_residual_hidden_dims=res_hidden,
            adapter_hidden_dims=tuple(res_cfg.get("adapter_hidden_dims", [256, 256, 128])),
            gate_hidden_dims=tuple(res_cfg.get("gate_hidden_dims", [128, 64])),
            critic_hidden_dims=critic_hidden,
            init_noise_std=init_noise_std,
            teacher_residual_scale=residual_scale,
            adapter_residual_scale=float(res_cfg.get("adapter_residual_scale", 1.00)),
            parent_ref_height_m=parent_ref_h,
            adapter_sole_z_mode=str(res_cfg.get("adapter_sole_z_mode", "absolute_unclipped")),
            gate_enabled=bool(res_cfg.get("gate_enabled", True)),
            gate_initial_bias=float(res_cfg.get("gate_initial_bias", 0.0)),
        ).to(device)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        equiv = gated_ac.load_teacher_checkpoint(ckpt_path, device=device)
        teacher_sha = equiv.get("teacher_sha256") or _sha256_file(ckpt_path)
        if not teacher_sha:
            raise RuntimeError(f"Failed to compute teacher_sha256 for {ckpt_path}")

        if hasattr(runner.alg, "actor_critic"):
            runner.alg.actor_critic = gated_ac
        if hasattr(runner.alg, "policy"):
            runner.alg.policy = gated_ac
        runner.current_learning_iteration = int(ckpt.get("iter", 0))

        trainable_params = list(gated_ac.trainable_parameters())
        teacher_param_ids = {id(p) for p in gated_ac.teacher.parameters()}
        if any(id(p) in teacher_param_ids for p in trainable_params):
            raise RuntimeError("Frozen teacher parameter leaked into trainable optimizer parameters!")
        runner.alg.optimizer = torch.optim.Adam(trainable_params, lr=target_lr)
        if hasattr(runner.alg, "learning_rate"):
            runner.alg.learning_rate = target_lr
        runner._teacher_snapshot = gated_ac.snapshot_teacher_params()

        equiv_report = {
            **equiv,
            "run_id": run_id,
            "teacher_checkpoint": os.path.basename(ckpt_path),
            "teacher_sha256": teacher_sha,
            "loaded_mode": "frozen_residual_teacher",
            "optimizer_state_count": len(runner.alg.optimizer.state),
        }
        print(
            f"[train] Installed GatedSecondResidualActorCritic (teacher={equiv_report['teacher_checkpoint']}, "
            f"sole_mode={gated_ac.adapter_sole_z_mode}, gate={gated_ac.gate_enabled}, "
            f"scale={gated_ac.adapter_residual_scale}, init_gate={equiv_report['initial_gate_mean']:.4f}, "
            f"max_diff={equiv_report['max_abs_actor_diff']:.3e}, frozen_teacher_params={equiv_report['frozen_teacher_param_count']})"
        )
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            fname = "stage3a_v31_transfer_equivalence.json"
            with open(os.path.join(output_dir, fname), "w", encoding="utf-8", newline="\n") as f:
                json.dump(equiv_report, f, indent=2)
                f.write("\n")
            if audit_inbox_dir:
                os.makedirs(audit_inbox_dir, exist_ok=True)
                with open(os.path.join(audit_inbox_dir, fname), "w", encoding="utf-8", newline="\n") as f:
                    json.dump(equiv_report, f, indent=2)
                    f.write("\n")
        return equiv_report

    residual_ac = ResidualActorCritic(
        num_obs=int(env.num_obs),
        parent_obs_dim=parent_obs_dim,
        num_actions=int(env.num_actions),
        parent_hidden_dims=parent_hidden,
        residual_hidden_dims=res_hidden,
        critic_hidden_dims=critic_hidden,
        residual_scale=residual_scale,
        parent_ref_height_m=parent_ref_h,
        init_noise_std=init_noise_std,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_sd = ckpt.get("model_state_dict", ckpt)
    is_residual_ckpt = any(k.startswith("parent_actor.") for k in ckpt_sd.keys())

    if is_residual_ckpt:
        residual_ac.load_state_dict(ckpt_sd, strict=True)
        residual_ac.freeze_parent()
        load_info = {
            "loaded_mode": "residual_checkpoint",
            "parent_iter": int(ckpt.get("iter", 0)),
        }
        equiv_report = {
            "parent_checkpoint": os.path.basename(ckpt_path),
            "parent_checkpoint_sha256": _sha256_file(ckpt_path),
            "loaded_mode": "residual_checkpoint",
            "parent_frozen": all(not p.requires_grad for p in residual_ac.parent_actor.parameters()),
            "residual_scale": residual_scale,
            "num_obs": int(env.num_obs),
            "parent_obs_dim": parent_obs_dim,
        }
    else:
        equiv = residual_ac.load_parent_checkpoint(ckpt_path, device=device)
        parent_sha = equiv.get("parent_checkpoint_sha256") or _sha256_file(ckpt_path)
        if not parent_sha:
            raise RuntimeError(f"Failed to compute parent_checkpoint_sha256 for {ckpt_path}")
        equiv_report = {
            **equiv,
            "parent_checkpoint": os.path.basename(ckpt_path),
            "parent_checkpoint_sha256": parent_sha,
            "loaded_mode": "frozen_parent_zero_init_residual",
            "parent_obs_dim": parent_obs_dim,
            "dst_obs_dim": int(env.num_obs),
            "residual_scale": residual_scale,
            "parent_ref_height_m": parent_ref_h,
        }
        if not equiv["actor_equivalent_1e_6"] or not equiv.get("parent_obs_recon_equivalent_1e_6", True) or not equiv["parent_frozen"]:
            raise RuntimeError(f"Residual zero-init equivalence check failed: {equiv_report}")
        assert equiv_report["parent_checkpoint_sha256"], "parent_checkpoint_sha256 must be non-empty"

    # Swap policy onto runner.alg
    if hasattr(runner.alg, "actor_critic"):
        runner.alg.actor_critic = residual_ac
    if hasattr(runner.alg, "policy"):
        runner.alg.policy = residual_ac
    runner.current_learning_iteration = int(ckpt.get("iter", 0))

    # Rebuild Adam optimizer strictly over trainable parameters (parent_actor excluded)
    trainable_params = list(residual_ac.trainable_parameters())
    parent_param_ids = {id(p) for p in residual_ac.parent_actor.parameters()}
    if any(id(p) in parent_param_ids for p in trainable_params):
        raise RuntimeError("Frozen parent_actor parameter leaked into trainable optimizer parameters!")
    runner.alg.optimizer = torch.optim.Adam(trainable_params, lr=target_lr)
    if hasattr(runner.alg, "learning_rate"):
        runner.alg.learning_rate = target_lr

    equiv_report["optimizer_state_count"] = len(runner.alg.optimizer.state)
    equiv_report["trainable_param_count"] = sum(p.numel() for p in trainable_params)
    equiv_report["frozen_parent_param_count"] = sum(p.numel() for p in residual_ac.parent_actor.parameters())

    print(
        f"[train] Installed ResidualActorCritic ({parent_obs_dim}->{env.num_obs}, scale={residual_scale}): "
        f"mode={equiv_report['loaded_mode']}, max_diff={equiv_report.get('max_abs_actor_diff', 0.0):.3e}, "
        f"frozen_parent_params={equiv_report['frozen_parent_param_count']}, "
        f"trainable_params={equiv_report['trainable_param_count']}, opt_state={equiv_report['optimizer_state_count']}"
    )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fname = "stage3a_v3_transfer_equivalence.json"
        with open(os.path.join(output_dir, fname), "w", encoding="utf-8", newline="\n") as f:
            json.dump(equiv_report, f, indent=2)
            f.write("\n")
        if audit_inbox_dir:
            os.makedirs(audit_inbox_dir, exist_ok=True)
            with open(os.path.join(audit_inbox_dir, fname), "w", encoding="utf-8", newline="\n") as f:
                json.dump(equiv_report, f, indent=2)
                f.write("\n")

    return equiv_report


class HistoryOnPolicyRunner(OnPolicyRunner):
    """OnPolicyRunner wrapper with noise clamping, curriculum jitter, best checkpoints, and JSON history."""

    def __init__(
        self,
        *args: Any,
        history_path: str,
        min_noise_std: float = 0.10,
        max_noise_std: float = 0.80,
        curriculum_cfg: Optional[Dict[str, Any]] = None,
        best_warmup_iters: int = 25,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.history_path = history_path
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)
        self.curriculum_cfg = curriculum_cfg or {}
        self.curriculum_stages: List[Dict[str, Any]] = list(self.curriculum_cfg.get("stages", []))
        self.curriculum_stage_idx = 0
        self.curriculum_consecutive_hits = 0
        self.best_warmup_iters = int(best_warmup_iters)
        self.session_iter_count = 0
        self.history: List[Dict[str, Any]] = []
        self.best_mean_reward = float("-inf")
        self.best_iteration = -1
        self.best_clean_clear_rate = -1.0
        self.best_clean_iteration = -1

        if self.curriculum_stages and hasattr(self.env, "set_hurdle_x_jitter"):
            init_jitter = float(self.curriculum_stages[0].get("jitter_m", 0.0))
            self.env.set_hurdle_x_jitter(init_jitter)
            print(
                f"[curriculum] Initialized stage {self.curriculum_stages[0].get('name', '0')} "
                f"(hurdle_x_jitter_m={init_jitter:.2f}m)"
            )

    def _maybe_update_curriculum(self, mean_clean_clear: float) -> None:
        if not self.curriculum_stages or not hasattr(self.env, "set_hurdle_x_jitter"):
            return
        if self.curriculum_stage_idx >= len(self.curriculum_stages) - 1:
            return
        # Check promotion every 25 session iterations
        if self.session_iter_count % 25 != 0:
            return

        next_stage = self.curriculum_stages[self.curriculum_stage_idx + 1]
        min_iter = int(next_stage.get("min_session_iter", 0))
        promote_rate = float(next_stage.get("promote_clean_clear_rate", 0.85))

        if mean_clean_clear >= promote_rate:
            self.curriculum_consecutive_hits += 1
        else:
            self.curriculum_consecutive_hits = 0

        # Require BOTH minimum iteration count AND 2 consecutive threshold hits
        if self.session_iter_count >= min_iter and self.curriculum_consecutive_hits >= 2:
            self.curriculum_stage_idx += 1
            self.curriculum_consecutive_hits = 0
            new_jitter = float(next_stage.get("jitter_m", 0.0))
            self.env.set_hurdle_x_jitter(new_jitter)
            print(
                f"[curriculum] Promoted to {next_stage.get('name', self.curriculum_stage_idx)} "
                f"at session_iter={self.session_iter_count} (clean_clear={mean_clean_clear:.3f}) "
                f"-> hurdle_x_jitter_m={new_jitter:.2f}m"
            )

    def log(self, locs: Dict[str, Any], width: int = 80, pad: int = 35) -> None:
        # Clamp policy action noise std after each PPO update to prevent divergence
        clamped_std = clamp_action_noise_std(self, self.min_noise_std, self.max_noise_std)
        super().log(locs, width=width, pad=pad)

        self.session_iter_count += 1
        if hasattr(self.env, "get_episode_stats"):
            stats = self.env.get_episode_stats()
            mean_reward = float(stats["mean_reward"])
            mean_ep_len = float(stats["mean_episode_length"])
            mean_clean_clear = float(stats.get("mean_clean_clear_rate", 0.0))
        else:
            rewbuffer = locs.get("rewbuffer")
            lenbuffer = locs.get("lenbuffer")
            mean_reward = float(statistics.mean(rewbuffer)) if rewbuffer else 0.0
            mean_ep_len = float(statistics.mean(lenbuffer)) if lenbuffer else 0.0
            mean_clean_clear = 0.0

        self._maybe_update_curriculum(mean_clean_clear)

        it = int(locs.get("it", len(self.history)))
        cur_jitter = float(getattr(self.env, "hurdle_x_jitter_m", 0.0))
        event_counts = self.env.consume_iter_event_counts() if hasattr(self.env, "consume_iter_event_counts") else {}
        if self.session_iter_count <= 5 and event_counts:
            print(
                f"[events] iter={self.session_iter_count} | "
                f"clean={event_counts.get('clean_per_hurdle')} | "
                f"legacy={event_counts.get('legacy_per_hurdle')} | "
                f"verified={event_counts.get('verified_per_hurdle')} | "
                f"finish={event_counts.get('finish_bonus_count')} | "
                f"saq_sum={event_counts.get('safe_airborne_quality_sum')}"
            )
        entry = {
            "iteration": it,
            "session_iteration": self.session_iter_count,
            "mean_reward": mean_reward,
            "mean_episode_length": mean_ep_len,
            "mean_clean_clear_rate": mean_clean_clear,
            "hurdle_x_jitter_m": cur_jitter,
            "action_noise_std": clamped_std,
            "value_loss": float(locs.get("mean_value_loss", 0.0)),
            "surrogate_loss": float(locs.get("mean_surrogate_loss", 0.0)),
            "event_counts": event_counts,
        }
        self.history.append(entry)

        # Guard best checkpoint saving with minimum warmup iterations in this session
        if self.log_dir and self.session_iter_count >= self.best_warmup_iters:
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.best_iteration = it
                self.save(os.path.join(self.log_dir, "model_best.pt"))
            if getattr(self.env, "num_hurdles", 0) > 0 and mean_clean_clear > self.best_clean_clear_rate:
                self.best_clean_clear_rate = mean_clean_clear
                self.best_clean_iteration = it
                self.save(os.path.join(self.log_dir, "model_best_clean.pt"))

        if len(self.history) % 10 == 0:
            self.save_history()

    def save_history(self) -> None:
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)


def sync_all_rngs(seed: int) -> None:
    """Synchronize Python, NumPy, and PyTorch (CPU + CUDA) RNGs to an exact seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_physical_prefill(
    env: Any,
    runner: Any,
    prefill_cfg: Dict[str, Any],
    device: str,
    output_dir: str | None = None,
) -> Dict[str, Any]:
    """Run frozen-policy physical prefill to disperse parallel envs across the track before iter 1.

    Does NOT update actor/critic/optimizer/normalizer or write into PPO rollout storage,
    and does NOT reset envs after prefill (only clears rolling episode stats & event counters).
    """
    steps = max(1, int(prefill_cfg.get("steps", 512)))
    reset_seed = int(prefill_cfg.get("reset_seed", 25051))
    deterministic = bool(prefill_cfg.get("deterministic_policy", True))
    sync_rng = bool(prefill_cfg.get("sync_rng_before_prefill", True))

    if sync_rng:
        sync_all_rngs(reset_seed)
        if hasattr(env, "reset"):
            env.reset()

    # Freeze modules in eval() mode during prefill so running stats/normalizers are not mutated
    tracked_modules = []
    for attr_owner, attr_name in [
        (getattr(runner, "alg", None), "actor_critic"),
        (runner, "obs_normalizer"),
        (runner, "critic_obs_normalizer"),
    ]:
        mod = getattr(attr_owner, attr_name, None) if attr_owner is not None else None
        if mod is not None and hasattr(mod, "training") and hasattr(mod, "eval"):
            tracked_modules.append((mod, bool(mod.training)))
            mod.eval()

    try:
        policy_det = runner.get_inference_policy(device=device)
        policy_mod = _get_policy_module(runner) if not deterministic else None
        gen = torch.Generator(device="cpu")
        gen.manual_seed(reset_seed)
        reset_at = torch.randint(0, steps, (env.num_envs,), generator=gen, dtype=torch.long)

        for t in range(steps):
            to_reset = torch.nonzero(reset_at == t, as_tuple=False).flatten()
            if len(to_reset) > 0:
                env.reset_idx(to_reset.to(device=env.device))
                if hasattr(env, "_compute_observations"):
                    env._compute_observations()
            obs, _ = env.get_observations()
            if deterministic or policy_mod is None or not hasattr(policy_mod, "act"):
                actions = policy_det(obs)
            else:
                actions = policy_mod.act(obs)
            env.step(actions)
    finally:
        for mod, was_training in tracked_modules:
            mod.train(was_training)

    # Clear rolling stats and event counters WITHOUT resetting environment physical state
    if hasattr(env, "clear_episode_stats"):
        env.clear_episode_stats()

    x = env.base_pos[:, 0].detach().cpu()
    ep_len = env.episode_length_buf.to(dtype=torch.float32).detach().cpu()
    h_xs = [float(p[0]) for p in getattr(env.track, "hurdle_init_positions", [])]
    h1 = h_xs[0] if len(h_xs) >= 1 else 5.0
    h2 = h_xs[1] if len(h_xs) >= 2 else 8.5
    h3 = h_xs[2] if len(h_xs) >= 3 else 12.0

    actual_zones: Optional[Dict[str, int]] = None
    if hasattr(env, "hurdle_initial_x") and getattr(env, "num_hurdles", 0) >= 3:
        hx_act = env.hurdle_initial_x.detach().cpu()
        actual_zones = {
            "before_h1": int((x < hx_act[:, 0]).sum().item()),
            "between_h1_h2": int(((x >= hx_act[:, 0]) & (x < hx_act[:, 1])).sum().item()),
            "between_h2_h3": int(((x >= hx_act[:, 1]) & (x < hx_act[:, 2])).sum().item()),
            "beyond_h3": int((x >= hx_act[:, 2]).sum().item()),
        }

    stats: Dict[str, Any] = {
        "enabled": True,
        "steps": steps,
        "reset_seed": reset_seed,
        "deterministic_policy": deterministic,
        "num_envs": int(env.num_envs),
        "zone_counts": {
            "before_h1": int((x < h1).sum().item()),
            "between_h1_h2": int(((x >= h1) & (x < h2)).sum().item()),
            "between_h2_h3": int(((x >= h2) & (x < h3)).sum().item()),
            "beyond_h3": int((x >= h3).sum().item()),
        },
        "zone_counts_actual_hurdles": actual_zones,
        "base_x_min": round(float(x.min().item()), 4),
        "base_x_mean": round(float(x.mean().item()), 4),
        "base_x_std": round(float(x.std().item()), 4),
        "base_x_max": round(float(x.max().item()), 4),
        "episode_length_mean": round(float(ep_len.mean().item()), 2),
    }
    print(
        f"[prefill] Completed {steps} physical steps (seed={reset_seed}) | "
        f"zones={stats['zone_counts']} | "
        f"x: min={stats['base_x_min']:.2f}, mean={stats['base_x_mean']:.2f}, "
        f"std={stats['base_x_std']:.2f}, max={stats['base_x_max']:.2f}"
    )
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        prefill_path = os.path.join(output_dir, "physical_prefill_stats.json")
        with open(prefill_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    return stats


def find_latest_checkpoint(run_dir: str) -> str | None:
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not ckpts:
        return None

    def _iter_num(path: str) -> int:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    numeric_ckpts = [c for c in ckpts if _iter_num(c) >= 0]
    if not numeric_ckpts:
        return None
    numeric_ckpts.sort(key=_iter_num)
    return numeric_ckpts[-1]


def find_stage1_flat_checkpoint(runs_root: str = "/content/drive/MyDrive/PAI2_Hurdles/runs") -> str:
    """Auto-discover Stage 1 flat-sprint parent checkpoint (preferring model_498.pt) in Drive runs_root."""
    if not os.path.isdir(runs_root):
        raise FileNotFoundError(f"Stage 1 runs directory not found: {runs_root}")
    # 1. Exact preference: stage1*/model_498.pt
    preferred = sorted(glob.glob(os.path.join(runs_root, "stage1*", "model_498.pt")))
    if preferred:
        chosen = preferred[-1]
        print(f"[train] Auto-discovered Stage 1 flat parent: {chosen} (sha256={_sha256_file(chosen)})")
        return chosen
    # 2. Fallback: highest-iteration model_*.pt under any stage1* run
    all_s1 = glob.glob(os.path.join(runs_root, "stage1*", "model_*.pt"))
    numeric: List[Tuple[int, str]] = []
    for p in all_s1:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        if m:
            numeric.append((int(m.group(1)), p))
    if not numeric:
        raise FileNotFoundError(f"No Stage 1 flat-sprint checkpoint (stage1*/model_*.pt) found under {runs_root}")
    numeric.sort(key=lambda x: (x[0], x[1]))
    chosen = numeric[-1][1]
    print(f"[train] Auto-discovered Stage 1 flat parent (fallback): {chosen} (sha256={_sha256_file(chosen)})")
    return chosen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Unitree Go2 Hurdles policy with PPO.")
    parser.add_argument("--config", type=str, default="configs/stage0_smoke.yaml", help="Path to YAML config.")
    parser.add_argument("--run-id", type=str, default=None, help="Unique run identifier.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for checkpoints and logs (e.g., /content/drive/MyDrive/PAI2_Hurdles/runs/{run_id}).",
    )
    parser.add_argument("--max-iterations", type=int, default=None, help="Override PPO max_iterations.")
    parser.add_argument("--num-envs", type=int, default=None, help="Override parallel env count.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt path to resume from.")
    parser.add_argument("--teacher-checkpoint", type=str, default=None, help="Alias for --resume (v3.1 frozen teacher).")
    parser.add_argument("--reset-optimizer", action="store_true", help="Clear Adam optimizer state after resume.")
    parser.add_argument("--audit-inbox-dir", type=str, default=None, help="Optional Drive audit_inbox directory.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda:0 if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.teacher_checkpoint and not args.resume:
        args.resume = args.teacher_checkpoint
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    stage = str(cfg.get("stage", "stage0_smoke"))
    run_id = args.run_id or f"{stage}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    if args.max_iterations is not None:
        cfg["ppo"]["max_iterations"] = int(args.max_iterations)
    if args.num_envs is not None:
        cfg["env"]["num_envs"] = int(args.num_envs)

    output_dir = args.output_dir or os.path.join("runs", run_id)
    os.makedirs(output_dir, exist_ok=True)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    with open(os.path.join(output_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    train_section = cfg.get("train", {})
    train_randomize_reset = bool(train_section.get("randomize_reset", False))
    train_use_position_mixture = bool(train_section.get("use_position_mixture", False))
    train_init_at_random_ep_len = bool(train_section.get("init_at_random_ep_len", True))
    train_best_warmup_iters = int(train_section.get("best_warmup_iters", 10))
    train_reset_optimizer = bool(args.reset_optimizer or train_section.get("reset_optimizer_state", False))
    train_physical_prefill = dict(train_section.get("physical_prefill", {}))
    train_resume_action_std = dict(train_section.get("resume_action_std", {}))
    train_expected_parent_sha256 = train_section.get("expected_parent_sha256")
    train_load_mode = str(train_section.get("load_mode", ""))
    train_fold_flat = bool(train_section.get("fold_constant_flat_inputs", train_load_mode == "expand_flat_expert_v41"))
    if train_load_mode in ("expand_flat_expert", "expand_flat_expert_v41") and (not args.resume or args.resume == "auto"):
        args.resume = find_stage1_flat_checkpoint()

    # Fail-fast reward_weights registry validation BEFORE Genesis init
    from envs.reward_functions import REWARD_REGISTRY

    unknown_rewards = [k for k in (cfg.get("reward_weights") or {}).keys() if k not in REWARD_REGISTRY]
    if unknown_rewards:
        raise KeyError(f"Unknown reward_weights key(s) in {args.config}: {unknown_rewards}")

    # Fail-fast SHA-256 guard BEFORE Genesis init or checkpoint load
    verified_parent_sha256 = verify_expected_parent_sha256(args.resume, train_expected_parent_sha256)
    if train_expected_parent_sha256 and verified_parent_sha256:
        print(f"[train] Verified parent checkpoint SHA-256: {verified_parent_sha256}")

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    env = HurdleEnv(
        cfg=cfg,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=True,
        randomize_reset=train_randomize_reset,
        use_position_mixture=train_use_position_mixture,
        use_spacing_sampling=True,
    )
    train_cfg = build_rsl_rl_cfg(cfg, run_id=run_id)
    history_path = os.path.join(output_dir, "training_history.json")

    ppo_cfg = cfg.get("ppo", {})
    runner = HistoryOnPolicyRunner(
        env,
        train_cfg,
        log_dir=output_dir,
        device=device,
        history_path=history_path,
        min_noise_std=float(ppo_cfg.get("min_noise_std", 0.10)),
        max_noise_std=float(ppo_cfg.get("max_noise_std", 0.80)),
        curriculum_cfg=cfg.get("curriculum", {}),
        best_warmup_iters=train_best_warmup_iters,
    )

    parent_checkpoint = None
    parent_checkpoint_sha256 = None
    transfer_report = None
    effective_learning_rate = float(ppo_cfg.get("learning_rate", 3.0e-4))
    optimizer_state_count = None
    resume_std_report: Dict[str, Any] = {"enabled": False}

    if args.resume:
        parent_checkpoint = args.resume
        parent_checkpoint_sha256 = verify_expected_parent_sha256(args.resume, train_expected_parent_sha256)
        target_lr = float(ppo_cfg.get("learning_rate", 3.0e-4))
        effective_learning_rate = target_lr
        residual_enabled = bool(cfg.get("residual_policy", {}).get("enabled", False))

        if residual_enabled:
            print(f"[train] Installing ResidualActorCritic from parent: {args.resume}")
            transfer_report = install_residual_actor_critic(
                runner=runner,
                env=env,
                cfg=cfg,
                ckpt_path=args.resume,
                device=device,
                target_lr=target_lr,
                output_dir=output_dir,
                audit_inbox_dir=args.audit_inbox_dir,
                run_id=run_id,
            )
            expanded = True
            optimizer_state_count = len(runner.alg.optimizer.state)
        else:
            print(f"[train] Resuming from checkpoint: {args.resume} (reset_optimizer={train_reset_optimizer})")
            # Steps 1-3: load checkpoint -> restore Actor/Critic -> clear Adam optimizer state if enabled
            expanded, transfer_report = load_checkpoint_with_obs_expansion(
                runner,
                args.resume,
                device=device,
                reset_optimizer=train_reset_optimizer,
                output_dir=output_dir,
                audit_inbox_dir=args.audit_inbox_dir,
                fold_constant_flat_inputs=train_fold_flat,
            )

            # Step 4: Explicitly override learning_rate from YAML so optimizer doesn't keep stale LR
            if hasattr(runner.alg, "learning_rate"):
                runner.alg.learning_rate = target_lr
            applied_lrs: List[float] = []
            if hasattr(runner.alg, "optimizer") and runner.alg.optimizer is not None:
                for pg in runner.alg.optimizer.param_groups:
                    pg["lr"] = target_lr
                    applied_lrs.append(float(pg["lr"]))
                optimizer_state_count = len(runner.alg.optimizer.state)
            print(
                f"[train] Applied YAML learning_rate after resume: {target_lr} "
                f"(obs_expanded={expanded}, alg.learning_rate={getattr(runner.alg, 'learning_rate', None)}, "
                f"optimizer_lrs={applied_lrs}, optimizer_state_count={optimizer_state_count})"
            )

        # Step 5: Optional action std rescaling strictly AFTER resume + Adam reset + LR apply, BEFORE prefill
        if train_resume_action_std.get("enabled", False):
            policy_mod = _get_policy_module(runner)
            resume_std_report = rescale_policy_std(
                policy=policy_mod,
                target_mean=float(train_resume_action_std.get("target_mean", 0.25)),
                min_std=float(ppo_cfg.get("min_noise_std", 0.10)),
                max_std=float(ppo_cfg.get("max_noise_std", 0.45)),
                preserve_joint_ratios=bool(train_resume_action_std.get("preserve_joint_ratios", True)),
                freeze=bool(train_resume_action_std.get("freeze", False)),
                mode=str(train_resume_action_std.get("mode", "scale_to_target_mean")),
            )
            print(
                f"[train] Rescaled policy action std ({resume_std_report['param_name']}): "
                f"mean {resume_std_report['mean_before']:.4f} -> {resume_std_report['mean_after']:.4f} "
                f"(target={resume_std_report['target_mean']:.4f}, freeze={resume_std_report['freeze']})"
            )
        else:
            policy_mod = _get_policy_module(runner)
            if policy_mod is not None:
                if hasattr(policy_mod, "std") and isinstance(policy_mod.std, torch.Tensor):
                    cur_s = policy_mod.std.detach().to(dtype=torch.float32)
                elif hasattr(policy_mod, "log_std") and isinstance(policy_mod.log_std, torch.Tensor):
                    cur_s = torch.exp(policy_mod.log_std.detach().to(dtype=torch.float32))
                else:
                    cur_s = None
                if cur_s is not None:
                    cur_list = [round(float(x), 6) for x in cur_s.reshape(-1).cpu().tolist()]
                    cur_mean = round(float(cur_s.mean().item()), 6)
                    resume_std_report = {
                        "enabled": False,
                        "std_before": cur_list,
                        "std_after": cur_list,
                        "mean_before": cur_mean,
                        "mean_after": cur_mean,
                    }

    # Step 6: Deterministic physical prefill (strictly after std rescaling, before PPO iter 1)
    prefill_stats = None
    if train_physical_prefill.get("enabled", False):
        prefill_stats = run_physical_prefill(
            env=env,
            runner=runner,
            prefill_cfg=train_physical_prefill,
            device=device,
            output_dir=output_dir,
        )
        # Never overwrite physical prefill episode lengths with random dummy ep_len
        train_init_at_random_ep_len = False

    run_meta = {
        "run_id": run_id,
        "stage": stage,
        "parent_checkpoint": parent_checkpoint,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "expected_parent_sha256": train_expected_parent_sha256,
        "config_path": args.config,
        "train_randomize_reset": train_randomize_reset,
        "train_use_position_mixture": train_use_position_mixture,
        "train_use_spacing_sampling": bool(getattr(env, "use_spacing_sampling", False)),
        "hurdle_target_switch": str(getattr(env, "hurdle_target_switch", "clean_confirm")),
        "train_init_at_random_ep_len": train_init_at_random_ep_len,
        "train_best_warmup_iters": train_best_warmup_iters,
        "train_reset_optimizer_state": train_reset_optimizer,
        "optimizer_state_count": optimizer_state_count,
        "effective_learning_rate": effective_learning_rate,
        "resume_action_std": resume_std_report,
        "transfer_equivalence": transfer_report,
        "physical_prefill": prefill_stats,
        "num_obs": env.num_obs,
    }
    with open(os.path.join(output_dir, "run_metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(run_meta, f, indent=2)

    max_iters = int(cfg["ppo"]["max_iterations"])
    print(
        f"[train] Starting run_id={run_id} | stage={stage} | envs={env.num_envs} | obs={env.num_obs} | "
        f"iters={max_iters} | randomize_reset={train_randomize_reset} | "
        f"use_position_mixture={train_use_position_mixture} | "
        f"init_at_random_ep_len={train_init_at_random_ep_len} | dir={output_dir}"
    )
    runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=train_init_at_random_ep_len)
    runner.save_history()

    final_iter = int(getattr(runner, "current_learning_iteration", max_iters))
    final_ckpt = os.path.join(output_dir, f"model_{final_iter}.pt")
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)

    latest = find_latest_checkpoint(output_dir) or final_ckpt
    with open(os.path.join(output_dir, "latest_checkpoint.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.basename(latest))

    best_ckpt = os.path.join(output_dir, "model_best.pt")
    if os.path.exists(best_ckpt):
        print(
            f"[train] Best reward checkpoint: {best_ckpt} "
            f"(iter={runner.best_iteration}, mean_reward={runner.best_mean_reward:.3f})"
        )
    best_clean_ckpt = os.path.join(output_dir, "model_best_clean.pt")
    if os.path.exists(best_clean_ckpt):
        print(
            f"[train] Best clean-clear checkpoint: {best_clean_ckpt} "
            f"(iter={runner.best_clean_iteration}, clean_clear_rate={runner.best_clean_clear_rate:.3f})"
        )

    final_std = float(get_action_noise_std(runner))
    run_meta["final_action_noise_std"] = round(final_std, 6)
    if hasattr(runner, "_teacher_snapshot"):
        pol_after = _get_policy_module(runner)
        if hasattr(pol_after, "count_teacher_param_changes"):
            n_changed = int(pol_after.count_teacher_param_changes(runner._teacher_snapshot))
            run_meta["teacher_changed_params"] = n_changed
            if n_changed != 0:
                raise RuntimeError(f"Frozen teacher parameters mutated during training: {n_changed} tensors changed!")
            print("[train] Verified frozen teacher immutability after training: teacher_changed_params=0")
    with open(os.path.join(output_dir, "run_metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(run_meta, f, indent=2)
        f.write("\n")

    print(f"[train] Finished. Latest checkpoint: {latest}")
    print(f"[train] Final action_noise_std: {final_std:.4f}")
    print(f"[train] Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
