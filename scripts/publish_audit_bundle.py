"""Aggregate latest evaluation artifacts from Google Drive and publish to GitHub audit-latest branch.

- Copies lightweight text JSONs (summary.json / diagnose JSON) into main's reports/audit_logs/ and commits/pushes if changed.
- Builds an isolated orphan branch (default: `audit-latest`) in a temporary directory with fixed paths under `latest/`:
    latest/summary.json
    latest/learning_curve.png
    latest/keyframes.png
    latest/eval.mp4
    latest/diagnose_summary.json  (when available)
    latest/manifest.json
  and force-pushes it to origin without touching `main`'s working tree or history.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def discover_drive_root() -> Optional[str]:
    """Auto-discover local Google Drive PAI2_Hurdles folder on Windows/Linux/macOS."""
    candidates: List[str] = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if os.path.exists(root):
                candidates.append(os.path.join(root, "マイドライブ", "PAI2_Hurdles"))
                candidates.append(os.path.join(root, "My Drive", "PAI2_Hurdles"))
    home = os.path.expanduser("~")
    candidates.extend(
        [
            os.path.join(home, "Google Drive", "PAI2_Hurdles"),
            os.path.join(home, "My Drive", "PAI2_Hurdles"),
            "/content/drive/MyDrive/PAI2_Hurdles",
        ]
    )
    for path in candidates:
        if os.path.isdir(path):
            return path
    return None


def discover_latest_run_id(inbox_dir: Optional[str], runs_dir: Optional[str]) -> Optional[str]:
    """Find the most recently modified run_id from inbox_dir or runs_dir."""
    best_run_id: Optional[str] = None
    best_mtime = -1.0

    search_patterns: List[str] = []
    if inbox_dir and os.path.isdir(inbox_dir):
        search_patterns.append(os.path.join(inbox_dir, "*_summary.json"))
    if runs_dir and os.path.isdir(runs_dir):
        search_patterns.append(os.path.join(runs_dir, "*", "*_summary.json"))

    for pat in search_patterns:
        for path in glob.glob(pat):
            fname = os.path.basename(path)
            if fname.startswith("diagnose_"):
                continue
            if not fname.endswith("_summary.json"):
                continue
            mtime = os.path.getmtime(path)
            if mtime > best_mtime:
                best_mtime = mtime
                best_run_id = fname[: -len("_summary.json")]
    return best_run_id


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_frames_from_mp4(mp4_path: str, num_frames: int = 12) -> Tuple[List[Any], float]:
    """Decode evenly spaced RGB frames from an MP4 using imageio, cv2, or ffmpeg CLI."""
    # 1. Try imageio
    try:
        import imageio.v2 as imageio  # type: ignore
        import numpy as np

        reader = imageio.get_reader(mp4_path)
        meta = reader.get_meta_data() or {}
        fps = float(meta.get("fps", 50.0))
        all_frames = [frame for frame in reader]
        reader.close()
        if all_frames:
            k = min(num_frames, len(all_frames))
            idxs = np.linspace(0, len(all_frames) - 1, k, dtype=int).tolist()
            return [(idx, all_frames[idx]) for idx in idxs], fps
    except Exception:
        pass

    # 2. Try OpenCV
    try:
        import cv2  # type: ignore
        import numpy as np

        cap = cv2.VideoCapture(mp4_path)
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frames_out = []
            if total > 0:
                k = min(num_frames, total)
                idxs = np.linspace(0, total - 1, k, dtype=int).tolist()
                for idx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        frames_out.append((idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            cap.release()
            if frames_out:
                return frames_out, fps
    except Exception:
        pass

    # 3. Try ffmpeg CLI
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            from PIL import Image
            import numpy as np

            with tempfile.TemporaryDirectory(prefix="kf_ffmpeg_") as tmp_dir:
                out_pat = os.path.join(tmp_dir, "frame_%04d.png")
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", mp4_path, "-vf", "fps=2", out_pat],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                pngs = sorted(glob.glob(os.path.join(tmp_dir, "frame_*.png")))
                if pngs:
                    k = min(num_frames, len(pngs))
                    idxs = np.linspace(0, len(pngs) - 1, k, dtype=int).tolist()
                    frames_out = [(i, np.asarray(Image.open(pngs[i]).convert("RGB"))) for i in idxs]
                    return frames_out, 2.0
        except Exception:
            pass

    return [], 50.0


def generate_keyframes_from_mp4(mp4_path: str, png_path: str, run_id: str, num_frames: int = 12, cols: int = 4) -> bool:
    """Generate a keyframes contact-sheet PNG from an existing MP4 file."""
    indexed_frames, fps = _extract_frames_from_mp4(mp4_path, num_frames=num_frames)
    if not indexed_frames:
        print(
            "[publish] WARNING: Could not decode MP4 locally to generate keyframes.png "
            "(install imageio[ffmpeg], opencv-python, or ffmpeg). Continuing without keyframes.png."
        )
        return False

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        k = len(indexed_frames)
        n_cols = min(cols, k)
        n_rows = int(math.ceil(k / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.7 * n_rows), dpi=120)
        axes_arr = np.atleast_1d(axes).ravel()
        fps_safe = max(fps, 1.0)
        for ax_idx, ax in enumerate(axes_arr):
            if ax_idx < k:
                f_idx, img = indexed_frames[ax_idx]
                ax.imshow(img)
                ax.set_title(f"t={f_idx / fps_safe:.2f}s (f={f_idx})", fontsize=8)
            ax.axis("off")

        fig.suptitle(f"Keyframes | {run_id}", fontsize=10)
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[publish] Generated keyframes PNG on the fly ({k} frames): {png_path}")
        return True
    except Exception as exc:
        print(f"[publish] WARNING: Failed to render keyframes PNG: {exc}")
        return False


def collect_run_artifacts(
    run_id: str,
    inbox_dir: Optional[str],
    runs_dir: Optional[str],
    repo_dir: str,
) -> Dict[str, Tuple[str, str]]:
    """Collect artifacts for run_id. Returns {target_name: (abs_path, sanitized_relpath)}."""
    run_subdir = os.path.join(runs_dir, run_id) if runs_dir else None
    repo_audit_dir = os.path.join(repo_dir, "reports", "audit_logs")

    def _find_first(candidates: List[Tuple[Optional[str], str]]) -> Optional[Tuple[str, str]]:
        for base_dir, fname in candidates:
            if not base_dir:
                continue
            full = os.path.join(base_dir, fname)
            if os.path.isfile(full):
                if run_subdir and os.path.abspath(base_dir) == os.path.abspath(run_subdir):
                    rel = f"runs/{run_id}/{fname}"
                elif inbox_dir and os.path.abspath(base_dir) == os.path.abspath(inbox_dir):
                    rel = f"audit_inbox/{fname}"
                else:
                    rel = f"reports/audit_logs/{fname}"
                return full, rel
        return None

    found: Dict[str, Tuple[str, str]] = {}

    specs = {
        "summary.json": f"{run_id}_summary.json",
        "learning_curve.png": f"{run_id}_learning_curve.png",
        "eval.mp4": f"{run_id}_eval.mp4",
        "keyframes.png": f"{run_id}_keyframes.png",
        "eval_110m.mp4": f"{run_id}_eval_110m.mp4",
        "keyframes_110m.png": f"{run_id}_keyframes_110m.png",
    }
    for target_name, fname in specs.items():
        hit = _find_first([(run_subdir, fname), (inbox_dir, fname), (repo_audit_dir, fname)])
        if hit:
            found[target_name] = hit

    # Optional diagnostic JSON
    diag_candidates: List[Tuple[Optional[str], str]] = [
        (run_subdir, f"diagnose_{run_id}_summary.json"),
        (inbox_dir, f"diagnose_{run_id}_summary.json"),
        (repo_audit_dir, f"diagnose_{run_id}_summary.json"),
    ]
    diag_hit = _find_first(diag_candidates)
    if diag_hit:
        found["diagnose_summary.json"] = diag_hit

    # Optional M0-R paired multi-hurdle diagnostic JSON
    m0r_fname = "diagnose_m0r_v6b2_vs_m1_summary.json"
    m0r_hit = _find_first([(run_subdir, m0r_fname), (inbox_dir, m0r_fname), (repo_audit_dir, m0r_fname)])
    if m0r_hit:
        found["m0r_summary.json"] = m0r_hit

    # Optional V7-D0/D1 diagnostic JSON
    v7_fname = "diagnose_v7_d0_d1_summary.json"
    v7_hit = _find_first([(run_subdir, v7_fname), (inbox_dir, v7_fname), (repo_audit_dir, v7_fname)])
    if v7_hit:
        found["v7_d0_d1_summary.json"] = v7_hit

    # Optional V7-A switch diagnostic JSON
    v7a_sw_fname = "diagnose_v7a_switch_3361_3348.json"
    v7a_sw_hit = _find_first([(run_subdir, v7a_sw_fname), (inbox_dir, v7a_sw_fname), (repo_audit_dir, v7a_sw_fname)])
    if v7a_sw_hit:
        found["v7a_switch_summary.json"] = v7a_sw_hit

    # Optional V7-A2 12-layout diagnostic JSON
    a3_lay_fname = "diagnose_v7a2_layouts_19200.json"
    a3_lay_hit = _find_first([(run_subdir, a3_lay_fname), (inbox_dir, a3_lay_fname), (repo_audit_dir, a3_lay_fname)])
    if a3_lay_hit:
        found["v7a2_layouts_19200.json"] = a3_lay_hit

    # Optional V7-A4 comparison & 12-layout diagnostic JSONs
    a4_cmp_fname = "diagnose_v7a4_comparison_21100.json"
    a4_cmp_hit = _find_first([(run_subdir, a4_cmp_fname), (inbox_dir, a4_cmp_fname), (repo_audit_dir, a4_cmp_fname)])
    if a4_cmp_hit:
        found["v7a4_comparison_21100.json"] = a4_cmp_hit

    a4_lay_fname = "diagnose_v7a4_layouts_19200.json"
    a4_lay_hit = _find_first([(run_subdir, a4_lay_fname), (inbox_dir, a4_lay_fname), (repo_audit_dir, a4_lay_fname)])
    if a4_lay_hit:
        found["v7a4_layouts_19200.json"] = a4_lay_hit

    # Optional V7-A5 comparison & 12-layout diagnostic JSONs
    a5_cmp_fname = "diagnose_v7a5_comparison.json"
    a5_cmp_hit = _find_first([(run_subdir, a5_cmp_fname), (inbox_dir, a5_cmp_fname), (repo_audit_dir, a5_cmp_fname)])
    if a5_cmp_hit:
        found["v7a5_comparison.json"] = a5_cmp_hit

    a5_lay_fname = "diagnose_v7a5_layouts_19200.json"
    a5_lay_hit = _find_first([(run_subdir, a5_lay_fname), (inbox_dir, a5_lay_fname), (repo_audit_dir, a5_lay_fname)])
    if a5_lay_hit:
        found["v7a5_layouts_19200.json"] = a5_lay_hit

    a5_pe_fname = "stage2c_v7a5_prefill_and_events.json"
    a5_pe_hit = _find_first([(run_subdir, a5_pe_fname), (inbox_dir, a5_pe_fname), (repo_audit_dir, a5_pe_fname)])
    if a5_pe_hit:
        found["v7a5_prefill_and_events.json"] = a5_pe_hit

    # Optional V7-B comparison, 12-layout, and transfer equivalence JSONs
    for tgt_name, src_fname in [
        ("v7b_comparison.json", "diagnose_v7b_comparison.json"),
        ("v7b_layouts_19200.json", "diagnose_v7b_layouts_19200.json"),
        ("v7b_transfer_equivalence.json", "v7b_transfer_equivalence.json"),
        ("v7c_d0_parents_24100.json", "diagnose_v7c_d0_parents_24100.json"),
        ("v7c_comparison.json", "diagnose_v7c_comparison.json"),
        ("v7c_layouts_19200.json", "diagnose_v7c_layouts_19200.json"),
        ("v7d_p1_seed24200.json", "diagnose_v7d_p1_seed24200.json"),
        ("c1_3370_layouts_19200.json", "diagnose_c1_3370_layouts_19200.json"),
        ("v7d_comparison.json", "diagnose_v7d_comparison.json"),
        ("v7d_layouts_19200.json", "diagnose_v7d_layouts_19200.json"),
        ("v7d_run_metadata_summary.json", "stage2c_v7d_run_metadata_summary.json"),
        ("v7e_d0_d1_layouts_19200.json", "diagnose_v7e_d0_d1_layouts_19200.json"),
        ("v7e_d0_p0_seed24200.json", "diagnose_v7e_d0_p0_seed24200.json"),
        ("v7e_transfer_equivalence.json", "v7e_transfer_equivalence.json"),
        ("v7e_comparison.json", "diagnose_v7e_comparison.json"),
        ("v7e_layouts_19200.json", "diagnose_v7e_layouts_19200.json"),
        ("v7e_run_metadata_summary.json", "stage2c_v7e_run_metadata_summary.json"),
        ("stage3a_height_sweep.json", "diagnose_stage3a_height_sweep.json"),
        ("stage3a_transfer_equivalence.json", "stage3a_transfer_equivalence.json"),
        ("stage3a_v3_p0.json", "diagnose_stage3a_v3_p0.json"),
        ("stage3a_v3_p1.json", "diagnose_stage3a_v3_p1.json"),
        ("stage3a_v3_transfer_equivalence.json", "stage3a_v3_transfer_equivalence.json"),
        ("stage3a_v31_d0.json", "diagnose_stage3a_v31_d0.json"),
        ("stage3a_v31_compare.json", "diagnose_stage3a_v31_compare.json"),
        ("stage3a_v31_transfer_equivalence.json", "stage3a_v31_transfer_equivalence.json"),
        ("stage3a_v4_d0.json", "diagnose_stage3a_v4_d0.json"),
        ("stage3a_v4_limbo.json", "diagnose_stage3a_v4_limbo.json"),
        ("stage3a_v4_transfer_equivalence.json", "stage3a_v4_transfer_equivalence.json"),
        ("stage3a_v41_l0.json", "diagnose_stage3a_v41_l0.json"),
        ("stage3a_v41_limbo.json", "diagnose_stage3a_v41_limbo.json"),
        ("stage3a_v41_transfer_equivalence.json", "stage3a_v41_transfer_equivalence.json"),
        ("posture_tracking_curve.png", "posture_tracking_curve.png"),
        ("stage3a_v42_d0_router.json", "diagnose_stage3a_v42_d0_router.json"),
        ("stage3a_v42_l3_mixed.json", "diagnose_stage3a_v42_l3_mixed.json"),
        ("stage3a_v42_transfer_equivalence.json", "stage3a_v42_transfer_equivalence.json"),
        ("stage3a_v43_router_sweep.json", "diagnose_stage3a_v43_router_sweep.json"),
        ("stage3a_v43_l4_mixed.json", "diagnose_stage3a_v43_l4_mixed.json"),
        ("stage3a_v43_transfer_equivalence.json", "stage3a_v43_transfer_equivalence.json"),
        ("stage3a_v44_d0_r02.json", "diagnose_stage3a_v44_d0_r02.json"),
        ("stage3a_v44_l5_mixed.json", "diagnose_stage3a_v44_l5_mixed.json"),
        ("stage3a_v44_transfer_equivalence.json", "stage3a_v44_transfer_equivalence.json"),
        ("stage3a_v45_d0.json", "diagnose_stage3a_v45_d0.json"),
        ("stage3a_v45_oracle.json", "diagnose_stage3a_v45_oracle.json"),
        ("stage3a_v45_x110.json", "diagnose_stage3a_v45_x110.json"),
        ("stage3a_v45_transfer_equivalence.json", "stage3a_v45_transfer_equivalence.json"),
        ("stage3a_v46_r1a.json", "diagnose_stage3a_v46_r1a.json"),
        ("stage3a_v46_jump_ablation.json", "diagnose_stage3a_v46_jump_ablation.json"),
        ("stage3a_v46_x110.json", "diagnose_stage3a_v46_x110.json"),
        ("stage3a_v46_transfer_equivalence.json", "stage3a_v46_transfer_equivalence.json"),
    ]:
        hit = _find_first([(run_subdir, src_fname), (inbox_dir, src_fname), (repo_audit_dir, src_fname)])
        if hit:
            found[tgt_name] = hit

    # Stage 3A-v4.6 strict whitelist (10 collected files + manifest.json = 11 required files)
    if run_id.startswith("stage3a_v46"):
        v46_required = (
            "summary.json",
            "stage3a_v46_r1a.json",
            "stage3a_v46_jump_ablation.json",
            "stage3a_v46_x110.json",
            "stage3a_v46_transfer_equivalence.json",
            "learning_curve.png",
            "eval_110m.mp4",
            "keyframes_110m.png",
            "eval.mp4",
            "keyframes.png",
        )
        missing = [k for k in v46_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.6 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v46_required}

    # Stage 3A-v4.5 strict whitelist (9 collected files + manifest.json = 10 required files; 0 PPO iters -> no learning_curve)
    elif run_id.startswith("stage3a_v45"):
        v45_required = (
            "summary.json",
            "stage3a_v45_d0.json",
            "stage3a_v45_oracle.json",
            "stage3a_v45_x110.json",
            "stage3a_v45_transfer_equivalence.json",
            "eval_110m.mp4",
            "keyframes_110m.png",
            "eval.mp4",
            "keyframes.png",
        )
        missing = [k for k in v45_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.5 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v45_required}

    # Stage 3A-v4.4 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v44"):
        v44_required = (
            "summary.json",
            "stage3a_v44_d0_r02.json",
            "stage3a_v44_l5_mixed.json",
            "stage3a_v44_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v44_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.4 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v44_required}

    # Stage 3A-v4.3 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v43"):
        v43_required = (
            "summary.json",
            "stage3a_v43_router_sweep.json",
            "stage3a_v43_l4_mixed.json",
            "stage3a_v43_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v43_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.3 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v43_required}

    # Stage 3A-v4.2 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v42"):
        v42_required = (
            "summary.json",
            "stage3a_v42_d0_router.json",
            "stage3a_v42_l3_mixed.json",
            "stage3a_v42_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v42_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.2 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v42_required}

    # Stage 3A-v4.1 strict whitelist (8 collected files + manifest.json = 9 required files)
    elif run_id.startswith("stage3a_v41"):
        v41_required = (
            "summary.json",
            "stage3a_v41_l0.json",
            "stage3a_v41_limbo.json",
            "stage3a_v41_transfer_equivalence.json",
            "posture_tracking_curve.png",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v41_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4.1 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v41_required}

    # Stage 3A-v4 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v4"):
        v4_required = (
            "summary.json",
            "stage3a_v4_d0.json",
            "stage3a_v4_limbo.json",
            "stage3a_v4_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v4_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v4 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v4_required}

    # Stage 3A-v3.1 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v31"):
        v31_required = (
            "summary.json",
            "stage3a_v31_d0.json",
            "stage3a_v31_compare.json",
            "stage3a_v31_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v31_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v3.1 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v31_required}

    # Stage 3A-v3 strict whitelist (7 collected files + manifest.json = 8 required files)
    elif run_id.startswith("stage3a_v3"):
        v3_required = (
            "summary.json",
            "stage3a_v3_p0.json",
            "stage3a_v3_p1.json",
            "stage3a_v3_transfer_equivalence.json",
            "learning_curve.png",
            "keyframes.png",
            "eval.mp4",
        )
        missing = [k for k in v3_required if k not in found]
        if missing:
            raise FileNotFoundError(
                f"Stage 3A-v3 bundle missing required artifact(s) for {run_id}: {missing}"
            )
        found = {k: found[k] for k in v3_required}

    return found


def parse_github_owner_repo(remote_url: str) -> Optional[Tuple[str, str]]:
    """Extract (owner, repo) from https or ssh GitHub remote URL."""
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", remote_url.strip())
    if not m:
        return None
    return m.group(1), m.group(2)


def _git_output(repo_dir: str, args: List[str]) -> str:
    res = subprocess.run(
        ["git", "-C", repo_dir, *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def update_main_json_logs(
    repo_dir: str,
    run_id: str,
    artifacts: Dict[str, Tuple[str, str]],
    remote: str,
    dry_run: bool = False,
) -> List[str]:
    """Copy lightweight text JSONs to reports/audit_logs/ on main and commit/push if changed."""
    audit_dir = os.path.join(repo_dir, "reports", "audit_logs")
    os.makedirs(audit_dir, exist_ok=True)
    copied_relpaths: List[str] = []

    mapping = {
        "summary.json": f"{run_id}_summary.json",
        "diagnose_summary.json": f"diagnose_{run_id}_summary.json",
        "m0r_summary.json": "diagnose_m0r_v6b2_vs_m1_summary.json",
        "v7_d0_d1_summary.json": "diagnose_v7_d0_d1_summary.json",
        "v7a_switch_summary.json": "diagnose_v7a_switch_3361_3348.json",
        "v7a2_layouts_19200.json": "diagnose_v7a2_layouts_19200.json",
        "v7a4_comparison_21100.json": "diagnose_v7a4_comparison_21100.json",
        "v7a4_layouts_19200.json": "diagnose_v7a4_layouts_19200.json",
        "v7a5_comparison.json": "diagnose_v7a5_comparison.json",
        "v7a5_layouts_19200.json": "diagnose_v7a5_layouts_19200.json",
        "v7a5_prefill_and_events.json": "stage2c_v7a5_prefill_and_events.json",
        "v7b_comparison.json": "diagnose_v7b_comparison.json",
        "v7b_layouts_19200.json": "diagnose_v7b_layouts_19200.json",
        "v7b_transfer_equivalence.json": "v7b_transfer_equivalence.json",
        "v7c_d0_parents_24100.json": "diagnose_v7c_d0_parents_24100.json",
        "v7c_comparison.json": "diagnose_v7c_comparison.json",
        "v7c_layouts_19200.json": "diagnose_v7c_layouts_19200.json",
        "v7d_p1_seed24200.json": "diagnose_v7d_p1_seed24200.json",
        "c1_3370_layouts_19200.json": "diagnose_c1_3370_layouts_19200.json",
        "v7d_comparison.json": "diagnose_v7d_comparison.json",
        "v7d_layouts_19200.json": "diagnose_v7d_layouts_19200.json",
        "v7d_run_metadata_summary.json": "stage2c_v7d_run_metadata_summary.json",
        "v7e_d0_d1_layouts_19200.json": "diagnose_v7e_d0_d1_layouts_19200.json",
        "v7e_d0_p0_seed24200.json": "diagnose_v7e_d0_p0_seed24200.json",
        "v7e_transfer_equivalence.json": "v7e_transfer_equivalence.json",
        "v7e_comparison.json": "diagnose_v7e_comparison.json",
        "v7e_layouts_19200.json": "diagnose_v7e_layouts_19200.json",
        "v7e_run_metadata_summary.json": "stage2c_v7e_run_metadata_summary.json",
        "stage3a_height_sweep.json": "diagnose_stage3a_height_sweep.json",
        "stage3a_transfer_equivalence.json": "stage3a_transfer_equivalence.json",
        "stage3a_v3_p0.json": "diagnose_stage3a_v3_p0.json",
        "stage3a_v3_p1.json": "diagnose_stage3a_v3_p1.json",
        "stage3a_v3_transfer_equivalence.json": "stage3a_v3_transfer_equivalence.json",
        "stage3a_v31_d0.json": "diagnose_stage3a_v31_d0.json",
        "stage3a_v31_compare.json": "diagnose_stage3a_v31_compare.json",
        "stage3a_v31_transfer_equivalence.json": "stage3a_v31_transfer_equivalence.json",
        "stage3a_v4_d0.json": "diagnose_stage3a_v4_d0.json",
        "stage3a_v4_limbo.json": "diagnose_stage3a_v4_limbo.json",
        "stage3a_v4_transfer_equivalence.json": "stage3a_v4_transfer_equivalence.json",
        "stage3a_v41_l0.json": "diagnose_stage3a_v41_l0.json",
        "stage3a_v41_limbo.json": "diagnose_stage3a_v41_limbo.json",
        "stage3a_v41_transfer_equivalence.json": "stage3a_v41_transfer_equivalence.json",
        "stage3a_v42_d0_router.json": "diagnose_stage3a_v42_d0_router.json",
        "stage3a_v42_l3_mixed.json": "diagnose_stage3a_v42_l3_mixed.json",
        "stage3a_v42_transfer_equivalence.json": "stage3a_v42_transfer_equivalence.json",
        "stage3a_v43_router_sweep.json": "diagnose_stage3a_v43_router_sweep.json",
        "stage3a_v43_l4_mixed.json": "diagnose_stage3a_v43_l4_mixed.json",
        "stage3a_v43_transfer_equivalence.json": "stage3a_v43_transfer_equivalence.json",
        "stage3a_v44_d0_r02.json": "diagnose_stage3a_v44_d0_r02.json",
        "stage3a_v44_l5_mixed.json": "diagnose_stage3a_v44_l5_mixed.json",
        "stage3a_v44_transfer_equivalence.json": "stage3a_v44_transfer_equivalence.json",
        "stage3a_v45_d0.json": "diagnose_stage3a_v45_d0.json",
        "stage3a_v45_oracle.json": "diagnose_stage3a_v45_oracle.json",
        "stage3a_v45_x110.json": "diagnose_stage3a_v45_x110.json",
        "stage3a_v45_transfer_equivalence.json": "stage3a_v45_transfer_equivalence.json",
        "stage3a_v46_r1a.json": "diagnose_stage3a_v46_r1a.json",
        "stage3a_v46_jump_ablation.json": "diagnose_stage3a_v46_jump_ablation.json",
        "stage3a_v46_x110.json": "diagnose_stage3a_v46_x110.json",
        "stage3a_v46_transfer_equivalence.json": "stage3a_v46_transfer_equivalence.json",
    }
    for key, dest_fname in mapping.items():
        if key not in artifacts:
            continue
        src_path, _ = artifacts[key]
        dest_path = os.path.join(audit_dir, dest_fname)
        if not dry_run and os.path.abspath(src_path) != os.path.abspath(dest_path):
            shutil.copy2(src_path, dest_path)
        copied_relpaths.append(f"reports/audit_logs/{dest_fname}")

    if not copied_relpaths or dry_run:
        return copied_relpaths

    status = _git_output(repo_dir, ["status", "--porcelain", "--", *copied_relpaths])
    if not status:
        print("[publish] Main reports/audit_logs JSONs already up to date; skipping main commit.")
        return copied_relpaths

    subprocess.run(["git", "-C", repo_dir, "add", "--", *copied_relpaths], check=True)
    subprocess.run(
        ["git", "-C", repo_dir, "commit", "-m", f"chore(audit): sync lightweight JSON logs for {run_id}"],
        check=True,
    )
    subprocess.run(["git", "-C", repo_dir, "push", remote, "main"], check=True)
    print(f"[publish] Committed and pushed JSON logs to main: {copied_relpaths}")
    return copied_relpaths


def publish_orphan_bundle(
    repo_dir: str,
    run_id: str,
    artifacts: Dict[str, Tuple[str, str]],
    branch: str = "audit-latest",
    remote: str = "origin",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Publish artifacts into an orphan branch under `latest/` using an isolated temporary git repo."""
    remote_url = _git_output(repo_dir, ["remote", "get-url", remote])
    git_user_name = _git_output(repo_dir, ["config", "user.name"])
    git_user_email = _git_output(repo_dir, ["config", "user.email"])

    with tempfile.TemporaryDirectory(prefix="audit_bundle_", ignore_cleanup_errors=True) as tmp_dir:
        latest_dir = os.path.join(tmp_dir, "latest")
        os.makedirs(latest_dir, exist_ok=True)

        files_manifest: Dict[str, Dict[str, Any]] = {}
        total_size = 0

        for target_name, (src_path, sanitized_rel) in sorted(artifacts.items()):
            dest_path = os.path.join(latest_dir, target_name)
            if target_name.endswith(".json"):
                with open(src_path, "r", encoding="utf-8") as sf:
                    raw_text = sf.read().replace("\r\n", "\n")
                with open(dest_path, "w", encoding="utf-8", newline="\n") as df:
                    df.write(raw_text)
            else:
                shutil.copy2(src_path, dest_path)
            size_bytes = os.path.getsize(dest_path)
            total_size += size_bytes
            files_manifest[target_name] = {
                "source": sanitized_rel,
                "size_bytes": size_bytes,
                "sha256": _sha256_file(dest_path),
            }

        # Generate keyframes.png on the fly if missing and eval.mp4 is present
        if "keyframes.png" not in files_manifest and "eval.mp4" in files_manifest:
            kf_dest = os.path.join(latest_dir, "keyframes.png")
            mp4_dest = os.path.join(latest_dir, "eval.mp4")
            if generate_keyframes_from_mp4(mp4_dest, kf_dest, run_id=run_id):
                size_bytes = os.path.getsize(kf_dest)
                total_size += size_bytes
                files_manifest["keyframes.png"] = {
                    "source": f"generated_from(runs/{run_id}/{run_id}_eval.mp4)",
                    "size_bytes": size_bytes,
                    "sha256": _sha256_file(kf_dest),
                }

        manifest = {
            "run_id": run_id,
            "published_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "branch": branch,
            "total_size_bytes": total_size,
            "files": files_manifest,
        }
        manifest_path = os.path.join(latest_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=2)
        manifest_size = os.path.getsize(manifest_path)
        manifest["manifest_size_bytes"] = manifest_size
        manifest["total_size_with_manifest_bytes"] = total_size + manifest_size

        if not dry_run:
            subprocess.run(["git", "init", "-b", branch], cwd=tmp_dir, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.name", git_user_name], cwd=tmp_dir, check=True)
            subprocess.run(["git", "config", "user.email", git_user_email], cwd=tmp_dir, check=True)
            subprocess.run(["git", "remote", "add", remote, remote_url], cwd=tmp_dir, check=True)
            subprocess.run(["git", "add", "-A"], cwd=tmp_dir, check=True)
            subprocess.run(
                ["git", "commit", "-m", f"chore(audit-bundle): publish latest audit artifacts for {run_id}"],
                cwd=tmp_dir,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(["git", "push", "-f", remote, branch], cwd=tmp_dir, check=True)

        owner_repo = parse_github_owner_repo(remote_url)
        raw_urls: Dict[str, str] = {}
        if owner_repo:
            owner, repo = owner_repo
            base_raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/latest"
            for fname in [*sorted(files_manifest.keys()), "manifest.json"]:
                raw_urls[fname] = f"{base_raw}/{fname}"

        return {
            "manifest": manifest,
            "raw_urls": raw_urls,
            "remote_url": remote_url,
            "branch": branch,
            "dry_run": dry_run,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect latest run artifacts from Google Drive and publish to GitHub audit-latest branch."
    )
    parser.add_argument("--run-id", type=str, default=None, help="Target run_id (default: latest found in Drive).")
    parser.add_argument("--inbox-dir", type=str, default=None, help="Path to Google Drive audit_inbox directory.")
    parser.add_argument("--runs-dir", type=str, default=None, help="Path to Google Drive runs directory.")
    parser.add_argument("--repo-dir", type=str, default=REPO_ROOT, help="Path to local git repository.")
    parser.add_argument("--branch", type=str, default="audit-latest", help="Target orphan branch name.")
    parser.add_argument("--remote", type=str, default="origin", help="Git remote name.")
    parser.add_argument("--skip-main", action="store_true", help="Do not commit/push JSON logs to main.")
    parser.add_argument("--dry-run", action="store_true", help="Build bundle locally and print URLs without pushing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    drive_root = discover_drive_root()
    inbox_dir = args.inbox_dir or (os.path.join(drive_root, "audit_inbox") if drive_root else None)
    runs_dir = args.runs_dir or (os.path.join(drive_root, "runs") if drive_root else None)

    run_id = args.run_id or discover_latest_run_id(inbox_dir=inbox_dir, runs_dir=runs_dir)
    if not run_id:
        raise SystemExit(
            "[publish] ERROR: Could not auto-detect run_id. Pass --run-id and/or --runs-dir / --inbox-dir."
        )

    artifacts = collect_run_artifacts(
        run_id=run_id,
        inbox_dir=inbox_dir,
        runs_dir=runs_dir,
        repo_dir=args.repo_dir,
    )
    if "summary.json" not in artifacts:
        raise SystemExit(f"[publish] ERROR: summary.json not found for run_id={run_id}.")

    if not args.skip_main:
        update_main_json_logs(
            repo_dir=args.repo_dir,
            run_id=run_id,
            artifacts=artifacts,
            remote=args.remote,
            dry_run=args.dry_run,
        )

    result = publish_orphan_bundle(
        repo_dir=args.repo_dir,
        run_id=run_id,
        artifacts=artifacts,
        branch=args.branch,
        remote=args.remote,
        dry_run=args.dry_run,
    )

    manifest = result["manifest"]
    total_kb = manifest["total_size_with_manifest_bytes"] / 1024.0
    print(f"\n=== Audit Bundle Published ({'DRY-RUN' if args.dry_run else args.branch}) ===")
    print(f"run_id     : {run_id}")
    print(f"total_size : {total_kb:.1f} KB ({manifest['total_size_with_manifest_bytes']:,} bytes)")
    print("\nGitHub Raw URLs (ready to paste for third-party audit):")
    for fname, url in result["raw_urls"].items():
        size_b = manifest["files"][fname]["size_bytes"] if fname in manifest["files"] else manifest["manifest_size_bytes"]
        print(f"- {fname} ({size_b / 1024.0:.1f} KB): {url}")


if __name__ == "__main__":
    main()
