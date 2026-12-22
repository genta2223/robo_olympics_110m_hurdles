"""110m / 10-Hurdle generic evaluation, race_time_s interpolation, and streaming HUD video recorder."""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.expert_router import AutonomousExpertRouter
from scripts.diagnose_stage3_v3 import TERMINAL_REASON_NAMES, decode_terminal_reason
from scripts.eval_and_record import save_keyframes_grid


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def interpolate_crossing_time(
    prev_x: float,
    curr_x: float,
    prev_t: float,
    curr_t: float,
    target_x: float,
) -> Optional[float]:
    """Return linearly interpolated crossing time when forward-crossing target_x, else None."""
    if prev_x < target_x <= curr_x:
        dx = curr_x - prev_x
        if dx <= 1e-12:
            return float(curr_t)
        alpha = (target_x - prev_x) / dx
        return float(prev_t + alpha * (curr_t - prev_t))
    return None


def compute_110m_metrics(
    heights_m: Sequence[float],
    hurdle_x_m: Sequence[float],
    goal: np.ndarray,
    over: np.ndarray,
    under_local: np.ndarray,
    bar_contact: np.ndarray,
    post_contact: np.ndarray,
    entry_vx: np.ndarray,
    cross_vx: np.ndarray,
    max_x_m: np.ndarray,
    final_x_m: np.ndarray,
    episode_time_s: np.ndarray,
    start_cross_time_s: np.ndarray,
    finish_cross_time_s: np.ndarray,
    term_reason: np.ndarray,
    mean_abs_y_m: Optional[np.ndarray] = None,
    actual_seed: int = 0,
    finish_line_x: float = 110.0,
) -> Dict[str, Any]:
    """Pure-NumPy generic N-hurdle (0..10+) evaluator with null-preserving reached rates and race_time_s."""
    g_np = np.asarray(goal, dtype=bool)
    k = int(g_np.shape[0])
    h_arr = np.asarray([float(h) for h in heights_m], dtype=np.float64)
    hx_arr = np.asarray([float(x) for x in hurdle_x_m], dtype=np.float64)
    n_h = int(len(h_arr))

    max_x_np = np.asarray(max_x_m, dtype=np.float64)
    final_x_np = np.asarray(final_x_m, dtype=np.float64)
    ep_t_np = np.asarray(episode_time_s, dtype=np.float64)
    st_t_np = np.asarray(start_cross_time_s, dtype=np.float64)
    fn_t_np = np.asarray(finish_cross_time_s, dtype=np.float64)
    tr_np = np.asarray(term_reason, dtype=np.int64)

    term_counts: Dict[str, int] = {}
    for code, name in enumerate(TERMINAL_REASON_NAMES):
        if code == 0:
            continue
        term_counts[name] = int(np.sum(tr_np == code))
    if sum(term_counts.values()) != k:
        raise RuntimeError(f"110m exclusive terminal sum mismatch: {sum(term_counts.values())} != {k}")
    term_rates = {name: round(cnt / max(k, 1), 4) for name, cnt in term_counts.items()}

    # Race time (x=0.0m -> x=finish_line_x) for valid finished runs
    valid_race = g_np & np.isfinite(st_t_np) & np.isfinite(fn_t_np) & (fn_t_np >= st_t_np)
    race_times = fn_t_np[valid_race] - st_t_np[valid_race]
    ep_times_goal = ep_t_np[g_np]

    if n_h == 0:
        all_correct_mask = g_np
        out: Dict[str, Any] = {
            "actual_seed": int(actual_seed),
            "num_episodes": k,
            "num_hurdles": 0,
            "finish_line_x": float(finish_line_x),
            "heights_m": [],
            "hurdle_positions_m": [],
            "goal_rate": round(float(np.mean(g_np)), 4),
            "all_correct_finish_rate": round(float(np.mean(all_correct_mask)), 4),
            "all_fast_finish_rate": None,
            "mean_hurdles_cleared": 0.0,
            "mean_distance_m": round(float(np.mean(final_x_np)), 3),
            "max_distance_m": round(float(np.max(max_x_np)), 3) if k > 0 else 0.0,
            "reached_count_by_hurdle": [],
            "clean_given_reached_by_hurdle": [],
            "episode_time_s": {
                "finished_count": int(np.sum(g_np)),
                "mean": round(float(np.mean(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
                "median": round(float(np.median(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
                "min": round(float(np.min(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
            },
            "race_time_s": {
                "finished_count": int(len(race_times)),
                "mean": round(float(np.mean(race_times)), 3) if len(race_times) > 0 else None,
                "median": round(float(np.median(race_times)), 3) if len(race_times) > 0 else None,
                "min": round(float(np.min(race_times)), 3) if len(race_times) > 0 else None,
            },
            "mean_abs_lateral_error_m": (
                round(float(np.mean(mean_abs_y_m)), 4) if mean_abs_y_m is not None and len(mean_abs_y_m) > 0 else None
            ),
            "exclusive_terminal_counts": term_counts,
            "exclusive_terminal_rates": term_rates,
        }
        return out

    over_np = np.asarray(over, dtype=bool)
    under_np = np.asarray(under_local, dtype=bool)
    bar_c_np = np.asarray(bar_contact, dtype=bool)
    post_c_np = np.asarray(post_contact, dtype=bool)
    no_c_np = ~(bar_c_np | post_c_np)
    evx_np = np.asarray(entry_vx, dtype=np.float64)
    cvx_np = np.asarray(cross_vx, dtype=np.float64)

    expected_red = h_arr <= 0.16
    expected_blue = h_arr >= 0.36

    correct_pass = np.zeros((k, n_h), dtype=bool)
    for j in range(n_h):
        if expected_red[j]:
            correct_pass[:, j] = over_np[:, j] & no_c_np[:, j]
        elif expected_blue[j]:
            correct_pass[:, j] = under_np[:, j] & no_c_np[:, j]
        else:
            correct_pass[:, j] = (over_np[:, j] | under_np[:, j]) & no_c_np[:, j]

    valid_spd = np.isfinite(evx_np) & np.isfinite(cvx_np) & (evx_np >= 1.30)
    ret_mat = np.where(valid_spd, cvx_np / np.maximum(evx_np, 1e-6), 0.0)
    fast_blue_pass = correct_pass & valid_spd & (cvx_np >= 1.40) & (ret_mat >= 0.90)

    all_correct_mask = g_np & correct_pass.all(axis=1)
    blue_indices = [j for j in range(n_h) if bool(expected_blue[j])]
    if blue_indices:
        all_fast_mask = all_correct_mask & fast_blue_pass[:, blue_indices].all(axis=1)
        all_fast_rate: Optional[float] = round(float(np.mean(all_fast_mask)), 4)
    else:
        all_fast_rate = None

    # Reached count & conditional clean rate (never 0-fill when unreached -> None / JSON null)
    reached_counts: List[int] = []
    clean_given_reached: List[Optional[float]] = []
    for j in range(n_h):
        reached_j = (max_x_np >= (hx_arr[j] - 0.50)) | correct_pass[:, j] | bar_c_np[:, j] | post_c_np[:, j]
        r_cnt = int(np.sum(reached_j))
        reached_counts.append(r_cnt)
        if r_cnt == 0:
            clean_given_reached.append(None)
        else:
            c_cnt = int(np.sum(correct_pass[:, j] & reached_j))
            clean_given_reached.append(round(c_cnt / r_cnt, 4))

    return {
        "actual_seed": int(actual_seed),
        "num_episodes": k,
        "num_hurdles": n_h,
        "finish_line_x": float(finish_line_x),
        "heights_m": [round(float(h), 3) for h in heights_m],
        "hurdle_positions_m": [round(float(x), 2) for x in hurdle_x_m],
        "goal_rate": round(float(np.mean(g_np)), 4),
        "all_correct_finish_rate": round(float(np.mean(all_correct_mask)), 4),
        "all_fast_finish_rate": all_fast_rate,
        "mean_hurdles_cleared": round(float(np.mean(np.sum(correct_pass, axis=1))), 4),
        "mean_distance_m": round(float(np.mean(final_x_np)), 3),
        "max_distance_m": round(float(np.max(max_x_np)), 3) if k > 0 else 0.0,
        "reached_count_by_hurdle": reached_counts,
        "clean_given_reached_by_hurdle": clean_given_reached,
        "episode_time_s": {
            "finished_count": int(np.sum(g_np)),
            "mean": round(float(np.mean(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
            "median": round(float(np.median(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
            "min": round(float(np.min(ep_times_goal)), 3) if len(ep_times_goal) > 0 else None,
        },
        "race_time_s": {
            "finished_count": int(len(race_times)),
            "mean": round(float(np.mean(race_times)), 3) if len(race_times) > 0 else None,
            "median": round(float(np.median(race_times)), 3) if len(race_times) > 0 else None,
            "min": round(float(np.min(race_times)), 3) if len(race_times) > 0 else None,
        },
        "mean_abs_lateral_error_m": (
            round(float(np.mean(mean_abs_y_m)), 4) if mean_abs_y_m is not None and len(mean_abs_y_m) > 0 else None
        ),
        "exclusive_terminal_counts": term_counts,
        "exclusive_terminal_rates": term_rates,
    }


def evaluate_110m_course(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    heights_m: Sequence[float],
    num_episodes: int,
    actual_seed: int,
    router_obj: Optional[AutonomousExpertRouter] = None,
) -> Dict[str, Any]:
    """Run vectorized 110m evaluation (auto_reset=False, exact actual_seed) with race_time_s interpolation."""
    _seed_all(int(actual_seed))
    n_h = int(env.num_hurdles)
    if n_h > 0:
        env.fixed_adaptive_heights = [float(h) for h in heights_m]
    obs, _ = env.reset()
    if router_obj is not None:
        router_obj.reset(num_envs=int(env.num_envs))

    n_envs = int(env.num_envs)
    k = min(int(num_episodes), n_envs)
    dt = float(env.dt)
    finish_x = float(env.finish_line_x)

    finished = torch.zeros(n_envs, device=env.device, dtype=torch.bool)
    term_reason = torch.zeros(n_envs, device=env.device, dtype=torch.long)
    goal_flags = torch.zeros(n_envs, device=env.device, dtype=torch.bool)

    prev_x = env.base_pos[:, 0].clone()
    max_x = env.base_pos[:, 0].clone()
    final_x = env.base_pos[:, 0].clone()
    abs_y_sum = torch.zeros(n_envs, device=env.device, dtype=torch.float32)
    step_cnt = torch.zeros(n_envs, device=env.device, dtype=torch.long)

    start_cross_t = torch.full((n_envs,), float("nan"), device=env.device, dtype=torch.float32)
    finish_cross_t = torch.full((n_envs,), float("nan"), device=env.device, dtype=torch.float32)

    over_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    under_v4_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_bar_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    phys_post_m = torch.zeros((n_envs, n_h), device=env.device, dtype=torch.bool)
    entry_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)
    cross_vx_m = torch.full((n_envs, n_h), float("nan"), device=env.device, dtype=torch.float32)

    max_steps = int(env.max_episode_length) + 5
    for step_i in range(1, max_steps + 1):
        if bool(finished[:k].all().item()):
            break
        prev_t = (step_i - 1) * dt
        curr_t = step_i * dt

        with torch.no_grad():
            actions = policy_fn(obs)
        obs, _, dones, extras = env.step(actions)

        active_now = ~finished
        curr_x = env.base_pos[:, 0]
        max_x = torch.where(active_now, torch.maximum(max_x, curr_x), max_x)
        abs_y_sum = torch.where(active_now, abs_y_sum + torch.abs(env.base_pos[:, 1]), abs_y_sum)
        step_cnt = torch.where(active_now, step_cnt + 1, step_cnt)

        # Vectorized linear interpolation for x=0.0m and x=finish_line_x forward crossings
        dx_step = torch.clamp(curr_x - prev_x, min=1e-9)
        cross_start = active_now & torch.isnan(start_cross_t) & (prev_x < 0.0) & (curr_x >= 0.0)
        if bool(cross_start.any().item()):
            t_interp = prev_t + ((0.0 - prev_x) / dx_step) * dt
            start_cross_t = torch.where(cross_start, t_interp, start_cross_t)

        cross_finish = active_now & torch.isnan(finish_cross_t) & (prev_x < finish_x) & (curr_x >= finish_x)
        if bool(cross_finish.any().item()):
            t_interp = prev_t + ((finish_x - prev_x) / dx_step) * dt
            finish_cross_t = torch.where(cross_finish, t_interp, finish_cross_t)

        just_done = dones & (~finished)
        if bool(just_done.any().item()):
            step_tr = extras.get("terminal_reason", env.last_terminal_reason)
            term_reason = torch.where(just_done, step_tr, term_reason)
            goal_flags |= just_done & env.finished_buf
            final_x = torch.where(just_done, curr_x, final_x)
            if n_h > 0:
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

        if router_obj is not None and bool(just_done.any().item()):
            done_ids = torch.nonzero(just_done, as_tuple=False).squeeze(-1)
            router_obj.reset(env_ids=done_ids)
        prev_x = curr_x.clone()

    if not bool(finished[:k].all().item()):
        raise RuntimeError(f"evaluate_110m_course ended with {int((~finished[:k]).sum().item())}/{k} unfinished!")

    mean_abs_y = (abs_y_sum[:k] / torch.clamp(step_cnt[:k].to(dtype=torch.float32), min=1.0)).detach().cpu().numpy()
    hurdle_x_list = (
        [float(x) for x in env.hurdle_x_tensor.detach().cpu().tolist()] if n_h > 0 else []
    )

    return compute_110m_metrics(
        heights_m=heights_m,
        hurdle_x_m=hurdle_x_list,
        goal=goal_flags[:k].detach().cpu().numpy(),
        over=over_m[:k].detach().cpu().numpy(),
        under_local=under_v4_m[:k].detach().cpu().numpy(),
        bar_contact=phys_bar_m[:k].detach().cpu().numpy(),
        post_contact=phys_post_m[:k].detach().cpu().numpy(),
        entry_vx=entry_vx_m[:k].detach().cpu().numpy(),
        cross_vx=cross_vx_m[:k].detach().cpu().numpy(),
        max_x_m=max_x[:k].detach().cpu().numpy(),
        final_x_m=final_x[:k].detach().cpu().numpy(),
        episode_time_s=(step_cnt[:k].to(dtype=torch.float32) * dt).detach().cpu().numpy(),
        start_cross_time_s=start_cross_t[:k].detach().cpu().numpy(),
        finish_cross_time_s=finish_cross_t[:k].detach().cpu().numpy(),
        term_reason=term_reason[:k].detach().cpu().numpy(),
        mean_abs_y_m=mean_abs_y,
        actual_seed=actual_seed,
        finish_line_x=finish_x,
    )


def draw_110m_hud_overlay(
    frame: np.ndarray,
    race_time_s: float,
    dist_m: float,
    finish_line_x: float,
    vel_mps: float,
    gate_val: float,
    passed_count: int,
    total_hurdles: int,
    next_label: str,
) -> np.ndarray:
    """Draw semi-transparent top-right 110m HUD box (TIME / DIST / VEL / MODE / PASS / NEXT)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGBA")
    w, _ = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font = None
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, 14)
                break
            except Exception:
                font = None
    if font is None:
        font = ImageFont.load_default()

    is_limbo = float(gate_val) >= 0.5
    mode_str = "LIMBO" if is_limbo else "JUMP"
    mode_color = (77, 166, 255, 255) if is_limbo else (255, 85, 85, 255)
    next_color = (77, 166, 255, 255) if "BLUE" in next_label else (
        (255, 100, 100, 255) if "RED" in next_label else (200, 255, 200, 255)
    )

    lines = [
        (f"TIME: {max(0.0, float(race_time_s)):05.2f} s", (255, 255, 255, 255)),
        (f"DIST: {float(dist_m):05.1f}/{int(round(finish_line_x))}m", (235, 235, 235, 255)),
        (f"VEL : {float(vel_mps):04.2f} m/s", (140, 255, 160, 255)),
        (f"MODE: {mode_str}", mode_color),
        (f"PASS: {int(passed_count):02d}/{int(total_hurdles):02d}", (255, 225, 120, 255)),
        (f"NEXT: {next_label}", next_color),
    ]

    pad_x, pad_y, line_h = 10, 8, 19
    box_w = 212
    box_h = pad_y * 2 + line_h * len(lines)
    x0 = max(4, w - box_w - 10)
    y0 = 10
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=6,
        fill=(10, 12, 18, 180),
        outline=(220, 220, 220, 115),
        width=1,
    )
    for idx, (text, color) in enumerate(lines):
        draw.text((x0 + pad_x, y0 + pad_y + idx * line_h), text, fill=color, font=font)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


class StreamingVideoRecorder:
    """Memory-safe frame-by-frame MP4 writer (`stream_write=True`) with bounded keyframe reservoir."""

    def __init__(
        self,
        output_path: str,
        fps: float = 50.0,
        stream_write: bool = True,
        keyframe_stride: int = 20,
        max_keyframe_buffer: int = 300,
    ) -> None:
        self.output_path = output_path
        self.fps = float(fps)
        self.stream_write = bool(stream_write)
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.max_keyframe_buffer = max(12, int(max_keyframe_buffer))
        self.frame_count = 0
        self.sampled_frames: List[np.ndarray] = []
        self.sampled_meta: List[Tuple[int, float]] = []  # (orig_frame_id, race_time_s)
        self._writer: Any = None
        self._backend: str = "none"
        self._frames_in_ram: List[np.ndarray] = []

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if self.stream_write:
            self._open_writer()

    def _open_writer(self) -> None:
        # 1. Prefer imageio streaming writer
        try:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(self.output_path, fps=self.fps)
            self._backend = "imageio"
            return
        except Exception:
            self._writer = None

        # 2. Fallback to OpenCV VideoWriter (initialized lazily on first frame when shape is known)
        try:
            import cv2  # noqa: F401

            self._backend = "cv2_lazy"
            return
        except Exception:
            self._backend = "fallback_ram"

    def append_frame(self, rgb_frame: np.ndarray, race_time_s: Optional[float] = None) -> None:
        arr = np.asarray(rgb_frame, dtype=np.uint8)
        if self.stream_write:
            if self._backend == "imageio" and self._writer is not None:
                self._writer.append_data(arr)
            elif self._backend in ("cv2_lazy", "cv2"):
                import cv2

                if self._backend == "cv2_lazy":
                    h, w = arr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    self._writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
                    self._backend = "cv2"
                self._writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            else:
                self._frames_in_ram.append(arr)
        else:
            self._frames_in_ram.append(arr)

        # Keep a tiny bounded sample + exact (orig_frame_id, race_time_s) for 12-panel keyframes (B37-01)
        if self.frame_count % self.keyframe_stride == 0:
            t_val = float(race_time_s) if race_time_s is not None else (self.frame_count / max(self.fps, 1.0))
            self.sampled_frames.append(arr)
            self.sampled_meta.append((int(self.frame_count), t_val))
            if len(self.sampled_frames) > self.max_keyframe_buffer:
                self.sampled_frames = self.sampled_frames[::2]
                self.sampled_meta = self.sampled_meta[::2]
                self.keyframe_stride *= 2
        self.frame_count += 1

    def close(self) -> int:
        if self._backend == "imageio" and self._writer is not None:
            self._writer.close()
            self._writer = None
        elif self._backend == "cv2" and self._writer is not None:
            self._writer.release()
            self._writer = None
        elif self._frames_in_ram:
            import imageio.v2 as imageio

            imageio.mimsave(self.output_path, self._frames_in_ram, fps=self.fps)
            self._frames_in_ram.clear()
        return self.frame_count


def format_110m_keyframe_title(orig_frame_id: int, race_time_s: float) -> str:
    """Format exact original frame index and race time label for 110m keyframe panels (B37-01)."""
    return f"t={max(0.0, float(race_time_s)):.2f}s (f={int(orig_frame_id)})"


def save_110m_keyframes_grid(
    frames: Sequence[np.ndarray],
    frame_meta: Sequence[Tuple[int, float]],
    png_path: str,
    run_id: str,
    num_frames: int = 12,
    cols: int = 4,
) -> Tuple[bool, List[str]]:
    """Save a 12-panel keyframe contact-sheet PNG using exact original frame_id and race_time_s (B37-01)."""
    if not frames or len(frames) != len(frame_meta):
        return False, []
    try:
        import math
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_total = len(frames)
        k = min(max(1, int(num_frames)), n_total)
        indices = np.linspace(0, n_total - 1, k, dtype=int).tolist()
        n_cols = min(int(cols), k)
        n_rows = int(math.ceil(k / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.7 * n_rows), dpi=120)
        axes_arr = np.atleast_1d(axes).ravel()
        titles: List[str] = []
        for ax_idx, ax in enumerate(axes_arr):
            if ax_idx < len(indices):
                s_idx = indices[ax_idx]
                orig_f, race_t = frame_meta[s_idx]
                title = format_110m_keyframe_title(orig_f, race_t)
                titles.append(title)
                ax.imshow(frames[s_idx])
                ax.set_title(title, fontsize=8)
            ax.axis("off")

        fig.suptitle(f"Keyframes 110m | {run_id}", fontsize=10)
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        return True, titles
    except Exception as exc:
        print(f"[eval_110m] WARNING: Failed to generate 110m keyframes PNG ({png_path}): {exc}")
        return False, []


def _format_next_label(
    base_x: float,
    hurdle_x: Sequence[float],
    heights_m: Sequence[float],
) -> str:
    for idx, (hx, hh) in enumerate(zip(hurdle_x, heights_m)):
        if base_x <= float(hx) + 0.25:
            tag = "BLUE" if float(hh) >= 0.36 else ("RED" if float(hh) <= 0.16 else "MID")
            return f"H{idx + 1:02d} {tag}"
    return "FINISH"


def record_110m_hud_video(
    cfg: Dict[str, Any],
    router: AutonomousExpertRouter,
    heights_m: Sequence[float],
    mp4_path: str,
    keyframes_path: str,
    run_id: str,
    device: str,
    seed_base: int = 43500,
    max_attempts: int = 10,
    stream_write: bool = True,
) -> Dict[str, Any]:
    """Record 110m HUD video via streaming MP4 writer (first finished run, or farthest run with finished=False)."""
    import copy
    from envs.hurdle_env import HurdleEnv

    rec_cfg = copy.deepcopy(cfg)
    rec_cfg["env"]["num_envs"] = 1
    rec_cfg["env"]["adaptive_height"]["init_bar_heights_m"] = [float(h) for h in heights_m]
    rec_cfg["env"]["adaptive_height"]["scenario_sampling"] = [
        {"heights_m": [float(h) for h in heights_m], "prob": 1.0}
    ]
    rec_env = HurdleEnv(
        cfg=rec_cfg,
        device=device,
        show_viewer=False,
        add_camera=True,
        auto_reset=False,
        randomize_reset=True,
    )
    fps = float(min(int(rec_cfg.get("eval", {}).get("video_fps", 50)), max(1, int(round(1.0 / rec_env.dt)))))
    hurdle_x_list = [float(x) for x in rec_env.hurdle_x_tensor.detach().cpu().tolist()] if rec_env.num_hurdles > 0 else []
    finish_x = float(rec_env.finish_line_x)

    best_meta: Dict[str, Any] = {}
    best_tmp_mp4: Optional[str] = None
    best_kf_samples: List[np.ndarray] = []
    best_kf_meta: List[Tuple[int, float]] = []

    with tempfile.TemporaryDirectory(prefix="x110_rec_") as tmp_dir:
        for attempt in range(max_attempts):
            _seed_all(int(seed_base) + attempt)
            if rec_env.num_hurdles > 0:
                rec_env.fixed_adaptive_heights = [float(h) for h in heights_m]
            obs, _ = rec_env.reset()
            router.reset(num_envs=1)

            tmp_mp4 = os.path.join(tmp_dir, f"attempt_{attempt}.mp4")
            recorder = StreamingVideoRecorder(tmp_mp4, fps=fps, stream_write=stream_write, keyframe_stride=25)

            prev_x = float(rec_env.base_pos[0, 0].item())
            start_cross_t: Optional[float] = None
            finish_cross_t: Optional[float] = None
            done = False
            step_i = 0

            while not done and step_i < rec_env.max_episode_length:
                prev_t = step_i * rec_env.dt
                with torch.no_grad():
                    actions = router.act(obs)
                obs, _, dones, _ = rec_env.step(actions)
                step_i += 1
                curr_t = step_i * rec_env.dt

                bx = float(rec_env.base_pos[0, 0].item())
                by = float(rec_env.base_pos[0, 1].item())
                vx = float(rec_env.world_lin_vel[0, 0].item())

                if start_cross_t is None:
                    start_cross_t = interpolate_crossing_time(prev_x, bx, prev_t, curr_t, 0.0)
                if finish_cross_t is None:
                    finish_cross_t = interpolate_crossing_time(prev_x, bx, prev_t, curr_t, finish_x)
                prev_x = bx

                race_t_now = (curr_t - start_cross_t) if start_cross_t is not None else 0.0
                if rec_env.num_hurdles > 0:
                    passed = int((rec_env.hurdle_over_cleared[0] | rec_env.hurdle_under_v4_local_cleared[0]).sum().item())
                else:
                    passed = 0

                if rec_env.cam is not None:
                    rec_env.cam.set_pose(pos=(bx - 1.6, by - 2.8, 1.15), lookat=(bx + 0.6, by, 0.30))
                    rgb = rec_env.cam.render(rgb=True)[0]
                    if isinstance(rgb, torch.Tensor):
                        rgb = rgb.detach().cpu().numpy()
                    next_lbl = _format_next_label(bx, hurdle_x_list, heights_m)
                    hud_frame = draw_110m_hud_overlay(
                        np.asarray(rgb, dtype=np.uint8),
                        race_time_s=race_t_now,
                        dist_m=bx,
                        finish_line_x=finish_x,
                        vel_mps=vx,
                        gate_val=float(router.gate[0].item()),
                        passed_count=passed,
                        total_hurdles=len(heights_m),
                        next_label=next_lbl,
                    )
                    recorder.append_frame(hud_frame, race_time_s=race_t_now)
                done = bool(dones[0].item())

            n_frames = recorder.close()
            goal = bool(rec_env.finished_buf[0].item())
            term_code = int(rec_env.last_terminal_reason[0].item())
            final_x = float(rec_env.base_pos[0, 0].item())
            race_time_final = (
                round(float(finish_cross_t - start_cross_t), 3)
                if (goal and start_cross_t is not None and finish_cross_t is not None)
                else None
            )
            if rec_env.num_hurdles > 0:
                over_l = [bool(x) for x in rec_env.hurdle_over_cleared[0].detach().cpu().tolist()]
                under_l = [bool(x) for x in rec_env.hurdle_under_v4_local_cleared[0].detach().cpu().tolist()]
                bar_c_l = [bool(x) for x in rec_env.hurdle_physical_bar_contact[0].detach().cpu().tolist()]
                post_c_l = [bool(x) for x in rec_env.hurdle_physical_post_contact[0].detach().cpu().tolist()]
                all_correct = bool(
                    goal
                    and all(
                        (over_l[j] if float(heights_m[j]) <= 0.16 else under_l[j]) and (not bar_c_l[j]) and (not post_c_l[j])
                        for j in range(len(heights_m))
                    )
                )
            else:
                over_l, under_l, bar_c_l, post_c_l = [], [], [], []
                all_correct = goal

            meta = {
                "attempt": attempt,
                "heights_m": [round(float(h), 3) for h in heights_m],
                "hud_enabled": True,
                "stream_write": bool(stream_write),
                "finished": bool(goal),
                "all_correct_finish": bool(all_correct),
                "terminal_reason": decode_terminal_reason(term_code),
                "final_x_m": round(final_x, 3),
                "episode_time_s": round(step_i * rec_env.dt, 2),
                "race_time_s": race_time_final,
                "num_frames": int(n_frames),
                "per_hurdle_over": over_l,
                "per_hurdle_under_local": under_l,
                "per_hurdle_bar_contact": bar_c_l,
                "per_hurdle_post_contact": post_c_l,
            }

            is_better = (
                best_tmp_mp4 is None
                or (all_correct and not best_meta.get("all_correct_finish", False))
                or (goal and not best_meta.get("finished", False))
                or (goal == best_meta.get("finished", False) and final_x > best_meta.get("final_x_m", -1e9))
            )
            if is_better:
                if best_tmp_mp4 and os.path.exists(best_tmp_mp4):
                    os.remove(best_tmp_mp4)
                best_tmp_mp4 = tmp_mp4
                best_meta = meta
                best_kf_samples = list(recorder.sampled_frames)
                best_kf_meta = list(recorder.sampled_meta)
            elif os.path.exists(tmp_mp4):
                os.remove(tmp_mp4)

            if all_correct:
                break

        del rec_env

        if not best_tmp_mp4 or not os.path.exists(best_tmp_mp4):
            raise RuntimeError("110m HUD recording produced no video file!")

        os.makedirs(os.path.dirname(os.path.abspath(mp4_path)), exist_ok=True)
        shutil.copy2(best_tmp_mp4, mp4_path)
        if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) == 0:
            raise RuntimeError(f"Failed to write non-empty 110m MP4 video: {mp4_path}")

        if best_kf_samples:
            ok_kf, kf_titles = save_110m_keyframes_grid(
                best_kf_samples, best_kf_meta, keyframes_path, run_id=run_id, num_frames=12
            )
            if not ok_kf or not os.path.exists(keyframes_path) or os.path.getsize(keyframes_path) == 0:
                raise RuntimeError(f"Failed to generate 110m keyframes PNG: {keyframes_path}")
            best_meta["keyframe_labels"] = kf_titles

    best_meta["video_path"] = mp4_path
    best_meta["keyframes_path"] = keyframes_path
    return best_meta
