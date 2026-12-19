# AGENTS.md — Robo-Olympics 110m Hurdles Operational Rules

This document defines mandatory engineering, privacy, and repository management rules for all human and AI contributors working on `robo_olympics_110m_hurdles`.

## 1. Privacy & Submission Compliance (STRICT)
- **Zero Personal Information**: Never include personal names, real email addresses, local user paths containing personal identifiers, API keys, or tokens in any code, markdown, config, JSON log, plot, or rendered video.
- **Git Identity (Repo-Local Only)**:
  - `git config user.name "genta2223"`
  - `git config user.email "genta2223@users.noreply.github.com"`

## 2. Storage Separation (GitHub vs. Google Drive)
- **GitHub (`genta2223/robo_olympics_110m_hurdles`)**:
  - Track ONLY source code (`envs/`, `scripts/`, `configs/`, `notebooks/`), documentation (`AGENTS.md`, `README.md`), and lightweight audit artifacts in `reports/audit_logs/` (`*_summary.json`, `*_learning_curve.png`).
- **Google Drive (`/content/drive/MyDrive/PAI2_Hurdles/runs/{run_id}/`)**:
  - Save ALL heavy artifacts directly to Drive during Colab execution:
    - Model checkpoints (`.pt`, `.pth`)
    - Evaluation videos (`.mp4`, `.gif`)
    - Raw TensorBoard event logs and large rollout buffers
  - Heavy extensions are strictly ignored via `.gitignore`. Never force-add binary checkpoints or videos.

## 3. Architecture & Code Discipline
- **Thin Notebook Rule**: `notebooks/colab_runner.ipynb` is an execution-only runner (Drive mount -> `git clone`/`git pull` -> `scripts/train.py` -> `scripts/eval_and_record.py`). Never write environment, reward, or training logic inside notebook cells.
- **Config-Driven Experiments**: All curriculum parameters, hurdle layouts, PPO hyperparameters, and reward weights live in `configs/*.yaml`. Never hardcode reward weights inside `envs/hurdle_env.py`.
- **Modular Rewards**: All reward terms live in `envs/reward_functions.py` as pure, independently testable functions mapped by name from `configs/*.yaml`.
- **Physics Realism**: Hurdles must be dynamic L-shaped rigid bodies that tip forward upon leg contact (never static invisible walls). Always measure and log knockdown counts and clearance rates.

## 4. Standard Audit Metrics Schema
Every evaluation run via `scripts/eval_and_record.py` must emit `reports/audit_logs/{run_id}_summary.json` containing:
- `run_id`, `stage`, `total_iterations`, `reward_weights`
- `metrics`:
  - `completion_rate`
  - `hurdle_clear_rate`
  - `knocked_hurdles_avg`
  - `finish_time_sec`
  - `fall_rate`
  - `max_base_height_m`
  - `mean_torque_norm`

## 5. Curriculum Progression
1. **Stage 0 (`stage0_smoke.yaml`)**: Pipeline verification (50–100 iter, 2 hurdles @ 0.05 m). Verify GPU training, headless EGL MP4 recording, and Drive/JSON output.
2. **Stage 1 (`stage1_sprint.yaml`)**: High-speed flat-track sprinting on the tartan lane without hurdles.
3. **Stage 2+ (Future)**: Progressive hurdle height & spacing curriculum up to full Robo-Olympics 110m Hurdles race.
