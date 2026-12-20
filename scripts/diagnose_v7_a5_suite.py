"""Phase A5-D0 (3365 checkpoint identity forensics) & A5 integrated 2-seed comparison suite."""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.hurdle_env import HurdleEnv  # noqa: E402
from scripts.diagnose_multi3_m0r import _run_multi3_condition  # noqa: E402
from scripts.train import build_rsl_rl_cfg  # noqa: E402


G05_POSITIONS = [5.0, 8.5, 12.0]
A5_SEEDS = [21100, 22100]


def _extract_iter_num(path: str) -> Optional[int]:
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else None


def _list_numeric_ckpts(run_dir: Optional[str]) -> List[Tuple[int, str]]:
    if not run_dir or not os.path.isdir(run_dir):
        return []
    out: List[Tuple[int, str]] = []
    for p in glob.glob(os.path.join(run_dir, "model_*.pt")):
        it = _extract_iter_num(p)
        if it is not None:
            out.append((it, p))
    out.sort(key=lambda t: t[0])
    return out


def _hash_tensors(obj: Any, prefix: str = "") -> str:
    h = hashlib.sha256()

    def _walk(x: Any, key_path: str) -> None:
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            h.update(key_path.encode("utf-8"))
            h.update(str(t.shape).encode("utf-8"))
            h.update(str(t.dtype).encode("utf-8"))
            h.update(t.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x.keys(), key=str):
                _walk(x[k], f"{key_path}.{k}")
        elif isinstance(x, (list, tuple)):
            for idx, v in enumerate(x):
                _walk(v, f"{key_path}[{idx}]")
        else:
            h.update(f"{key_path}={x!r}".encode("utf-8"))

    _walk(obj, prefix)
    return h.hexdigest()


def run_a5_d0_3365_forensics(
    ckpt_map: Dict[str, Optional[str]],
    env: HurdleEnv,
    train_cfg: Dict[str, Any],
    device: str,
) -> Dict[str, Any]:
    """Verify P22-01: compare actor/critic/optimizer tensor hashes & max abs actor output diff on model_3365.pt."""
    entries: Dict[str, Any] = {}
    outputs: Dict[str, torch.Tensor] = {}

    gen = torch.Generator(device="cpu")
    gen.manual_seed(22001)
    probe_obs = torch.randn((16, env.num_obs), generator=gen, dtype=torch.float32).to(device=device)

    for label, path in ckpt_map.items():
        if not path or not os.path.isfile(path):
            entries[label] = {"found": False}
            continue
        ckpt = torch.load(path, map_location="cpu")
        msd = ckpt.get("model_state_dict", {})
        actor_sd = {k: v for k, v in msd.items() if k.startswith("actor") or k == "std" or k == "log_std"}
        critic_sd = {k: v for k, v in msd.items() if k.startswith("critic")}
        opt_sd = ckpt.get("optimizer_state_dict", {})

        runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner.load(path)
        policy = runner.get_inference_policy(device=device)
        with torch.no_grad():
            outputs[label] = policy(probe_obs).detach().cpu()
        del runner, policy

        entries[label] = {
            "found": True,
            "checkpoint": os.path.basename(path),
            "iter": ckpt.get("iter"),
            "actor_sha256": _hash_tensors(actor_sd, "actor"),
            "critic_sha256": _hash_tensors(critic_sd, "critic"),
            "optimizer_sha256": _hash_tensors(opt_sd, "optimizer"),
        }

    pairwise: Dict[str, Any] = {}
    labels = [k for k in ckpt_map.keys() if k in outputs]
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            max_diff = float(torch.max(torch.abs(outputs[a] - outputs[b])).item())
            pairwise[f"{a}_vs_{b}"] = {
                "actor_hash_equal": entries[a]["actor_sha256"] == entries[b]["actor_sha256"],
                "critic_hash_equal": entries[a]["critic_sha256"] == entries[b]["critic_sha256"],
                "optimizer_hash_equal": entries[a]["optimizer_sha256"] == entries[b]["optimizer_sha256"],
                "max_abs_actor_output_diff": max_diff,
                "identical_within_1e_7": max_diff <= 1e-7,
            }

    return {"checkpoints": entries, "pairwise": pairwise}


def _avg_two_seed_metrics(m_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(len(m_list), 1)
    avg_goal = sum(m["goal_success_rate"] for m in m_list) / n
    avg_all_ver = sum(m["all_verified_finish_rate"] for m in m_list) / n
    avg_clean = sum(m["clean_clear_rate"] for m in m_list) / n
    avg_ver = sum(m["verified_airborne_clear_rate"] for m in m_list) / n
    avg_fall = sum(m["physical_fall_rate"] for m in m_list) / n
    avg_byp = sum(m["any_bypass_episode_rate"] for m in m_list) / n
    h_clean = [
        round(
            sum(
                float(m["per_hurdle_metrics"][h]["clean_given_reached"] or 0.0)
                for m in m_list
            )
            / n,
            4,
        )
        for h in range(3)
    ]
    h_ver = [
        round(
            sum(
                float(m["per_hurdle_metrics"][h]["verified_given_reached"] or 0.0)
                for m in m_list
            )
            / n,
            4,
        )
        for h in range(3)
    ]
    leg_sups = [m["legacy_only_support_at_cross_rate"] for m in m_list if m["legacy_only_support_at_cross_rate"] is not None]
    return {
        "goal_success_rate": round(avg_goal, 4),
        "all_verified_finish_rate": round(avg_all_ver, 4),
        "verified_given_goal": round(avg_all_ver / avg_goal, 4) if avg_goal > 0 else None,
        "clean_clear_rate": round(avg_clean, 4),
        "verified_airborne_clear_rate": round(avg_ver, 4),
        "physical_fall_rate": round(avg_fall, 4),
        "any_bypass_episode_rate": round(avg_byp, 4),
        "h_clean_given_reached": h_clean,
        "h_verified_given_reached": h_ver,
        "legacy_only_support_at_cross_rate": round(sum(leg_sups) / len(leg_sups), 4) if leg_sups else None,
    }


def _fmt(v: Any) -> str:
    return f"{float(v):.2f}" if v is not None else "N/A"


def _print_markdown_report(report: Dict[str, Any]) -> None:
    print(f"\n### Phase A5-D0: model_3365.pt Identity Forensics")
    for pair, info in report["A5_D0_3365_identity"]["pairwise"].items():
        print(
            f"- {pair}: actor_hash_eq={info['actor_hash_equal']}, "
            f"critic_hash_eq={info['critic_hash_equal']}, opt_hash_eq={info['optimizer_hash_equal']}, "
            f"max_diff={info['max_abs_actor_output_diff']:.3e} (<=1e-7: {info['identical_within_1e_7']})"
        )

    print(
        f"\n### Phase A5 Integrated 2-Seed Comparison "
        f"(G05={G05_POSITIONS}, seeds={report['seeds']}, N={report['num_trials_per_condition']} each)"
    )
    print(
        "| group | label | ckpt | goal_avg | all_ver_avg | ver|goal | ver_all | "
        "H1 c|r | H2 c|r | H3 c|r | H1 v|r | H2 v|r | H3 v|r | fall | byp | leg_sup | feas |"
    )
    print("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for e in report["evaluations"]:
        a = e["avg_metrics"]
        hc = a["h_clean_given_reached"]
        hv = a["h_verified_given_reached"]
        print(
            f"| {e['group']} | {e['label']} | {e['checkpoint']} | "
            f"{a['goal_success_rate']:.2f} | {a['all_verified_finish_rate']:.2f} | "
            f"{_fmt(a['verified_given_goal'])} | {a['verified_airborne_clear_rate']:.2f} | "
            f"{hc[0]:.2f} | {hc[1]:.2f} | {hc[2]:.2f} | "
            f"{hv[0]:.2f} | {hv[1]:.2f} | {hv[2]:.2f} | "
            f"{a['physical_fall_rate']:.2f} | {a['any_bypass_episode_rate']:.2f} | "
            f"{_fmt(a['legacy_only_support_at_cross_rate'])} | {'YES' if e['constraint_feasible'] else 'no'} |"
        )

    sel = report.get("selected_best")
    if sel:
        print(
            f"\n**Selected Best (parent-included constrained)**: {sel['label']} ({sel['checkpoint']}) | "
            f"feasible={sel['constraint_feasible']} | goal={sel['goal_success_rate']:.4f}, "
            f"all_ver={sel['all_verified_finish_rate']:.4f}, fall={sel['physical_fall_rate']:.4f}, "
            f"bypass={sel['any_bypass_episode_rate']:.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase A5-D0 forensics & A5 2-seed integrated comparison.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage2c_v7a5q_safe_airborne_0100.yaml",
        help="Base 3-hurdle YAML config.",
    )
    parser.add_argument(
        "--parent-checkpoint",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a2_geometric_spacing_0100_20261220_161508/model_3361.pt",
        help="Parent V7-A2 checkpoint path.",
    )
    parser.add_argument(
        "--a3s-3365",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a3s_verified_reallocation_0100_20261220_165207/model_3365.pt",
        help="A3-S model_3365.pt path for A5-D0.",
    )
    parser.add_argument(
        "--a4p-3365",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a4p_preserve_0100_20261220_173448/model_3365.pt",
        help="A4-P model_3365.pt path for A5-D0.",
    )
    parser.add_argument(
        "--a4m-3365",
        type=str,
        default="/content/drive/MyDrive/PAI2_Hurdles/runs/stage2c_v7a4m_midpoint_0100_20261220_173448/model_3365.pt",
        help="A4-M model_3365.pt path for A5-D0.",
    )
    parser.add_argument("--a5c-dir", type=str, default=None, help="A5-C run directory.")
    parser.add_argument("--a5q-dir", type=str, default=None, help="A5-Q run directory.")
    parser.add_argument("--num-envs", type=int, default=100, help="Parallel trials per seed.")
    parser.add_argument("--max-steps", type=int, default=750, help="Max simulation steps per trial.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/audit_logs/diagnose_v7a5_comparison.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--audit-inbox-dir",
        type=str,
        default=None,
        help="Optional Drive audit_inbox directory to copy output JSON into.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda:0 if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    candidates: List[Tuple[str, str, str]] = []
    seen: set[str] = set()

    def _add(group: str, label: str, path: Optional[str]) -> None:
        if not path or not os.path.isfile(path):
            return
        norm = os.path.abspath(path)
        if norm in seen:
            return
        seen.add(norm)
        candidates.append((group, label, path))

    # Parent is ALWAYS in the candidate set
    _add("parent", "V7-A2_parent", args.parent_checkpoint)
    for it, p in _list_numeric_ckpts(args.a5c_dir):
        _add("a5c", f"A5-C_{it}", p)
    for it, p in _list_numeric_ckpts(args.a5q_dir):
        _add("a5q", f"A5-Q_{it}", p)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    backend = gs.gpu if device.startswith("cuda") and torch.cuda.is_available() else gs.cpu
    gs.init(backend=backend, logging_level="warning")

    cfg_m = copy.deepcopy(base_cfg)
    cfg_m["track"]["hurdle_positions"] = list(G05_POSITIONS)
    cfg_m["track"]["hurdle_height_m"] = 0.10
    cfg_m["env"]["hurdle_x_jitter_m"] = 0.0
    cfg_m["env"]["nominal_position_probability"] = 0.0
    cfg_m.setdefault("observations", {})["hurdle_target_switch"] = "geometric_pass"

    env = HurdleEnv(
        cfg=cfg_m,
        num_envs=args.num_envs,
        device=device,
        show_viewer=False,
        add_camera=False,
        auto_reset=False,
        randomize_reset=True,
        use_position_mixture=False,
        use_spacing_sampling=False,
    )
    train_cfg = build_rsl_rl_cfg(cfg_m, run_id="diagnose_v7_a5_suite")

    # 1. Phase A5-D0: 3365 identity forensics
    print("[a5-suite] Running Phase A5-D0 (model_3365.pt identity forensics)...")
    a5_d0 = run_a5_d0_3365_forensics(
        ckpt_map={"a3s_3365": args.a3s_3365, "a4p_3365": args.a4p_3365, "a4m_3365": args.a4m_3365},
        env=env,
        train_cfg=train_cfg,
        device=device,
    )

    # 2. Phase A5 2-seed comparison
    evaluations: List[Dict[str, Any]] = []
    for group, label, ckpt_path in candidates:
        print(f"[a5-suite] Evaluating {label} ({os.path.basename(ckpt_path)}) on seeds {A5_SEEDS}...")
        runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), log_dir=None, device=device)
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        per_seed: Dict[str, Any] = {}
        seed_metrics_list: List[Dict[str, Any]] = []
        for s in A5_SEEDS:
            m = _run_multi3_condition(
                env=env,
                policy=policy,
                positions=G05_POSITIONS,
                max_steps=args.max_steps,
                seed=s,
            )
            per_seed[str(s)] = m
            seed_metrics_list.append(m)
        avg_m = _avg_two_seed_metrics(seed_metrics_list)
        evaluations.append(
            {
                "group": group,
                "label": label,
                "checkpoint": os.path.basename(ckpt_path),
                "checkpoint_path": ckpt_path,
                "avg_metrics": avg_m,
                "per_seed": per_seed,
                "constraint_feasible": False,
            }
        )
        del runner, policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Parent-included constrained selection
    parent_eval = next((e for e in evaluations if e["group"] == "parent"), None)
    parent_goal = parent_eval["avg_metrics"]["goal_success_rate"] if parent_eval else 0.75

    feasible: List[Dict[str, Any]] = []
    for e in evaluations:
        a = e["avg_metrics"]
        hc = a["h_clean_given_reached"]
        ok = (
            a["goal_success_rate"] >= 0.75
            and a["goal_success_rate"] >= (parent_goal - 0.05)
            and a["physical_fall_rate"] <= 0.03
            and a["any_bypass_episode_rate"] <= 0.02
            and hc[0] >= 0.95
            and hc[1] >= 0.85
            and hc[2] >= 0.80
        )
        e["constraint_feasible"] = ok
        if ok:
            feasible.append(e)

    selected_entry: Optional[Dict[str, Any]] = None
    if feasible:
        selected_entry = max(
            feasible,
            key=lambda e: (
                e["avg_metrics"]["all_verified_finish_rate"],
                e["avg_metrics"]["goal_success_rate"],
                e["avg_metrics"]["verified_airborne_clear_rate"],
            ),
        )
    elif parent_eval is not None:
        selected_entry = parent_eval
    elif evaluations:
        selected_entry = evaluations[-1]

    selected_best = None
    if selected_entry is not None:
        sa = selected_entry["avg_metrics"]
        selected_best = {
            "group": selected_entry["group"],
            "label": selected_entry["label"],
            "checkpoint": selected_entry["checkpoint"],
            "checkpoint_path": selected_entry["checkpoint_path"],
            "constraint_feasible": selected_entry["constraint_feasible"],
            "goal_success_rate": sa["goal_success_rate"],
            "all_verified_finish_rate": sa["all_verified_finish_rate"],
            "physical_fall_rate": sa["physical_fall_rate"],
            "any_bypass_episode_rate": sa["any_bypass_episode_rate"],
        }

    report = {
        "diagnostic": "Phase_A5_D0_and_2seed_comparison_suite",
        "layout": G05_POSITIONS,
        "hurdle_target_switch": "geometric_pass",
        "seeds": A5_SEEDS,
        "num_trials_per_condition": args.num_envs,
        "max_steps": args.max_steps,
        "selection_constraints": {
            "include_parent": True,
            "min_goal_success_rate": 0.75,
            "min_goal_vs_parent_delta": -0.05,
            "max_physical_fall_rate": 0.03,
            "max_any_bypass_episode_rate": 0.02,
            "min_per_hurdle_clean": [0.95, 0.85, 0.80],
            "objective": "maximize all_verified_finish_rate",
        },
        "A5_D0_3365_identity": a5_d0,
        "selected_best_checkpoint": selected_best["checkpoint"] if selected_best else None,
        "selected_best_checkpoint_path": selected_best["checkpoint_path"] if selected_best else None,
        "selected_best": selected_best,
        "evaluations": evaluations,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[a5-suite] Saved A5 comparison JSON: {args.output_json}")

    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        inbox_dest = os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json))
        shutil.copy2(args.output_json, inbox_dest)
        print(f"[a5-suite] Copied A5 comparison JSON to inbox: {inbox_dest}")

    _print_markdown_report(report)


if __name__ == "__main__":
    main()
