"""PPO training entry point for Robo-Olympics 110m Hurdles (Genesis + RSL-RL)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, List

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
            "num_learning_epochs": int(ppo.get("num_learning_epochs", 5)),
            "num_mini_batches": int(ppo.get("num_mini_batches", 4)),
            "schedule": "adaptive",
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


class HistoryOnPolicyRunner(OnPolicyRunner):
    """Thin OnPolicyRunner wrapper that persists per-iteration learning metrics to JSON."""

    def __init__(self, *args: Any, history_path: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.history_path = history_path
        self.history: List[Dict[str, Any]] = []

    def log(self, locs: Dict[str, Any], width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        if hasattr(self.env, "get_episode_stats"):
            stats = self.env.get_episode_stats()
            mean_reward = float(stats["mean_reward"])
            mean_ep_len = float(stats["mean_episode_length"])
        else:
            rewbuffer = locs.get("rewbuffer")
            lenbuffer = locs.get("lenbuffer")
            mean_reward = float(statistics.mean(rewbuffer)) if rewbuffer else 0.0
            mean_ep_len = float(statistics.mean(lenbuffer)) if lenbuffer else 0.0

        entry = {
            "iteration": int(locs.get("it", len(self.history))),
            "mean_reward": mean_reward,
            "mean_episode_length": mean_ep_len,
            "value_loss": float(locs.get("mean_value_loss", 0.0)),
            "surrogate_loss": float(locs.get("mean_surrogate_loss", 0.0)),
        }
        self.history.append(entry)
        if len(self.history) % 10 == 0:
            self.save_history()

    def save_history(self) -> None:
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)


def find_latest_checkpoint(run_dir: str) -> str | None:
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not ckpts:
        return None

    def _iter_num(path: str) -> int:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    ckpts.sort(key=_iter_num)
    return ckpts[-1]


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
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda:0 if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    # Save exact config snapshot for reproducibility
    with open(os.path.join(output_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    env = HurdleEnv(cfg=cfg, device=device, show_viewer=False, add_camera=False, auto_reset=True)
    train_cfg = build_rsl_rl_cfg(cfg, run_id=run_id)
    history_path = os.path.join(output_dir, "training_history.json")

    runner = HistoryOnPolicyRunner(
        env,
        train_cfg,
        log_dir=output_dir,
        device=device,
        history_path=history_path,
    )

    if args.resume:
        print(f"[train] Resuming from checkpoint: {args.resume}")
        runner.load(args.resume)

    max_iters = int(cfg["ppo"]["max_iterations"])
    print(f"[train] Starting run_id={run_id} | stage={stage} | envs={env.num_envs} | iters={max_iters} | dir={output_dir}")
    runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=True)
    runner.save_history()

    # Ensure final checkpoint is saved explicitly
    final_ckpt = os.path.join(output_dir, f"model_{max_iters}.pt")
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)

    latest = find_latest_checkpoint(output_dir) or final_ckpt
    with open(os.path.join(output_dir, "latest_checkpoint.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.basename(latest))

    print(f"[train] Finished. Latest checkpoint: {latest}")
    print(f"[train] Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
