"""Stage FINAL Pre-Submission Verifier: Check initial-state parity, race_time_s interpolation, and NPZ SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _load_trajectories_npz(npz_path: str, num_lanes: int = 6) -> List[Dict[str, np.ndarray]]:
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


def _interpolate_crossing_time(
    prev_x: float,
    curr_x: float,
    prev_t: float,
    curr_t: float,
    target_x: float,
) -> Optional[float]:
    if prev_x < target_x <= curr_x:
        dx = curr_x - prev_x
        if dx <= 1e-12:
            return float(curr_t)
        return float(prev_t + ((target_x - prev_x) / dx) * (curr_t - prev_t))
    return None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _recompute_race_time_from_traj(
    base_pos: np.ndarray,
    dt: float,
    finish_line_x: float,
) -> Optional[float]:
    xs = np.asarray(base_pos[:, 0], dtype=np.float64)
    start_t: Optional[float] = None
    finish_t: Optional[float] = None
    for i in range(1, len(xs)):
        prev_t = (i - 1) * dt
        curr_t = i * dt
        if start_t is None:
            start_t = _interpolate_crossing_time(float(xs[i - 1]), float(xs[i]), prev_t, curr_t, 0.0)
        if finish_t is None:
            finish_t = _interpolate_crossing_time(float(xs[i - 1]), float(xs[i]), prev_t, curr_t, float(finish_line_x))
    if start_t is None or finish_t is None:
        return None
    return float(finish_t - start_t)


def verify_final_race_bundle(
    manifest_path: str,
    npz_path: str,
    results_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify initial-state equality across all 6 lanes, 10/10 clean finishes, race_time_s parity, and NPZ SHA-256."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    results: Optional[Dict[str, Any]] = None
    if results_path and os.path.isfile(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    lanes_meta: List[Dict[str, Any]] = list(manifest["lanes"])
    num_lanes = len(lanes_meta)
    trajs = _load_trajectories_npz(npz_path, num_lanes=num_lanes)
    dt = float(manifest.get("dt", 0.02))
    finish_x = float(manifest["course"]["finish_line_x"])
    heights_m = [float(h) for h in manifest["course"]["heights_m"]]

    # 1. Initial-state parity across all 6 lanes (when shared_initial_seed_final)
    ref_pos0 = trajs[0]["base_pos"][0]
    ref_quat0 = trajs[0]["base_quat"][0]
    ref_dof0 = trajs[0]["dof_pos"][0]

    max_pos0_diff = 0.0
    max_quat0_diff = 0.0
    max_dof0_diff = 0.0
    for tr in trajs[1:]:
        max_pos0_diff = max(max_pos0_diff, float(np.max(np.abs(tr["base_pos"][0] - ref_pos0))))
        max_quat0_diff = max(max_quat0_diff, float(np.max(np.abs(tr["base_quat"][0] - ref_quat0))))
        max_dof0_diff = max(max_dof0_diff, float(np.max(np.abs(tr["dof_pos"][0] - ref_dof0))))

    init_parity_ok = (max_pos0_diff <= 1e-6) and (max_quat0_diff <= 1e-6) and (max_dof0_diff <= 1e-6)

    # 2. Per-lane clean-pass & race_time_s recomputation verification
    lane_checks: List[Dict[str, Any]] = []
    all_finishers_clean = True
    max_race_time_err_s = 0.0

    for lmeta, tr in zip(lanes_meta, trajs):
        recomp_rt = _recompute_race_time_from_traj(tr["base_pos"], dt=dt, finish_line_x=finish_x)
        logged_rt = lmeta.get("race_time_s")
        rt_err: Optional[float] = None
        rt_match = True

        if lmeta.get("finished"):
            if recomp_rt is None or logged_rt is None:
                rt_match = False
            else:
                rt_err = abs(float(recomp_rt) - float(logged_rt))
                max_race_time_err_s = max(max_race_time_err_s, rt_err)
                rt_match = rt_err < 1e-3

            over_l = list(lmeta.get("per_hurdle_over", []))
            under_l = list(lmeta.get("per_hurdle_under_local", []))
            bar_c = list(lmeta.get("per_hurdle_bar_contact", []))
            post_c = list(lmeta.get("per_hurdle_post_contact", []))
            clean_10 = (
                len(heights_m) == len(over_l) == len(under_l) == len(bar_c) == len(post_c)
                and all(
                    (bool(over_l[j]) if heights_m[j] <= 0.16 else bool(under_l[j]))
                    and (not bool(bar_c[j]))
                    and (not bool(post_c[j]))
                    for j in range(len(heights_m))
                )
            )
            if not clean_10:
                all_finishers_clean = False
        else:
            clean_10 = False

        lane_checks.append(
            {
                "lane_index": int(lmeta["lane_index"]),
                "tag": str(lmeta["tag"]),
                "finished": bool(lmeta["finished"]),
                "clean_10_verified": bool(clean_10),
                "logged_race_time_s": logged_rt,
                "recomputed_race_time_s": round(recomp_rt, 6) if recomp_rt is not None else None,
                "race_time_abs_err_s": round(rt_err, 6) if rt_err is not None else None,
                "race_time_match_1ms": bool(rt_match),
                "num_frames": int(tr["base_pos"].shape[0]),
            }
        )

    race_time_all_ok = all(c["race_time_match_1ms"] for c in lane_checks)
    results_consistent = True
    if results is not None:
        res_by_lane = {int(s["lane_index"]): s for s in results.get("standings", [])}
        for c in lane_checks:
            rs = res_by_lane.get(c["lane_index"])
            if rs is None or rs.get("race_time_s") != c["logged_race_time_s"]:
                results_consistent = False

    overall_pass = bool(
        (init_parity_ok if manifest.get("mode") == "shared_initial_seed_final" else True)
        and all_finishers_clean
        and race_time_all_ok
        and results_consistent
    )

    return {
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "common_seed": manifest.get("common_seed"),
        "overall_pass": overall_pass,
        "trajectories_npz": os.path.basename(npz_path),
        "trajectories_npz_sha256": _sha256_file(npz_path),
        "initial_state_parity": {
            "max_abs_diff_base_pos_0": max_pos0_diff,
            "max_abs_diff_base_quat_0": max_quat0_diff,
            "max_abs_diff_dof_pos_0": max_dof0_diff,
            "all_within_1e_6": init_parity_ok,
        },
        "all_finishers_clean_10_of_10": all_finishers_clean,
        "max_race_time_abs_err_s": round(max_race_time_err_s, 6),
        "race_time_all_within_1ms": race_time_all_ok,
        "results_json_consistent": results_consistent,
        "lane_checks": lane_checks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Stage FINAL trajectories, initial states, and race_time_s.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--trajectories", type=str, default=None)
    parser.add_argument("--results", type=str, default=None)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--audit-inbox-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.manifest, "r", encoding="utf-8") as f:
        m = json.load(f)
    npz_path = args.trajectories or os.path.join(base_dir, m["trajectories_npz"])
    results_path = args.results or os.path.join(base_dir, "final_race_results.json")

    report = verify_final_race_bundle(args.manifest, npz_path, results_path if os.path.isfile(results_path) else None)
    _atomic_write_json(args.output_json, report)
    if args.audit_inbox_dir:
        os.makedirs(args.audit_inbox_dir, exist_ok=True)
        shutil.copy2(args.output_json, os.path.join(args.audit_inbox_dir, os.path.basename(args.output_json)))

    print(
        f"[FINAL VERIFY] overall_pass={report['overall_pass']} | init_parity_1e6={report['initial_state_parity']['all_within_1e_6']} "
        f"| max_rt_err={report['max_race_time_abs_err_s']:.6f}s | npz_sha256={report['trajectories_npz_sha256'][:16]}...",
        flush=True,
    )
    if not report["overall_pass"]:
        raise RuntimeError(f"Stage FINAL pre-submission verification FAILED: {report}")


if __name__ == "__main__":
    main()
