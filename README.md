# Robo-Olympics: 110m Hurdles — The Evolution Final

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/genta2223/robo_olympics_110m_hurdles/blob/main/notebooks/colab_runner.ipynb)

**Physical AI 応用編 2 最終課題** — **Genesis** 物理エンジンと **RSL-RL PPO** を用いた Unitree Go2（12 DoF 4 脚ロボット）による **異種障害物 110m ハードル自律走破（赤 10cm 跳躍 / 青 46cm・42cm 高速リンボーくぐり）** および **6 世代進化決勝レース** の完全リポジトリです。

- **提出用フル尺動画（1280×720 / 50fps / 2分05.4秒）**: `[YouTube URL 貼り付け位置]`
- **最終提出レポート**: [final_submission/final_report.md](final_submission/final_report.md) / [final_submission/final_report.pdf](final_submission/final_report.pdf)

![Stage FINAL 6レーン不規則 110m 決勝 12コマキーフレーム](final_submission/assets/final_race_keyframes.png)

---

## Stage FINAL：6 レーン不規則 110m 決勝レース結果

過学習の疑いを払拭するため、**非交互の高さ順（赤赤・青青連続あり）** かつ **不規則な間隔（6.5m〜11.0m）** の 10 台 110m コース（`configs/stage_final_irregular_110m.yaml`）上で、6 世代のモデルを共通初期シード **`common_seed = 47012`**（`batch_seed = 47000, batch_size = 100, env_idx = 12`）から独立物理ロールアウトし、共通時間軸で同期再生しました。

| 順位 | レーン / タグ | カラー | 世代・構成 | 完走タイム (`race_time_s`) | 通過台数 | 到達距離 | 結果 / DNF 理由 |
| :---: | :--- | :--- | :--- | ---: | :---: | ---: | :--- |
| **1** | `[5] OLD ACE` | Gold | Stage 3A-v4.5 (`3450 × L5C 785 × R0.3`) | **70.507 s** | **10 / 10** | 110.020 m | **GOAL（10/10 CLEAN）** |
| **2** | `[6] NEXT GEN` | Cyan | Stage 3A-v4.6 (`Jump-L 3474 × L5V best × R0.3`) | **70.821 s** (+0.314 s) | **10 / 10** | 110.027 m | **GOAL（10/10 CLEAN）** |
| **3** | `[4] PIONEER` | Purple | Early Router (`3450 × Limbo 670 × R0.3`) | — | 3 / 10 | 37.668 m | DNF (`H4 BAR`) |
| **4** | `[3] JUMPER` | Green | Stage 3A-v3 Jump Only (`3450`, Router なし) | — | 1 / 10 | 20.179 m | DNF (`H2 BAR`) |
| **5** | `[2] RUNNER` | White | Stage 1 Flat Sprint (`model_498`) | — | 0 / 10 | 11.373 m | DNF (`H1 BAR`) |
| **6** | `[1] ROOKIE` | Gray | Stage 1 Iter 0 (`model_0`, 未学習) | — | 0 / 10 | -0.484 m | DNF (`STALL`) |

- **提出前自動検証**（`scripts/verify_final_race.py` → `reports/audit_logs/final_verification.json`）：
  - `overall_pass = true` / 6 レーン初期状態最大誤差 = `0.0`（`<= 1e-6`） / 完走者 10/10 無接触検証 PASS / 線形補間 `race_time_s` 再計算誤差 `0.000467 s`（`< 1 ms`）

---

## 技術ハイライト

1. **凍結専門家分離＋連続ゲート凸結合（`models/expert_router.py`）**
   - 跳躍専門家（92 次元残差 PPO）と姿勢指令駆動リンボー専門家（96 次元 MLP）の重みを完全凍結し、機体搭載の次バー距離・高さ観測のみから連続ゲート $g_t \in [0, 1]$ で行動を凸結合 $a_t = (1-g_t)\pi_{\text{Jump}} + g_t\pi_{\text{Limbo}}$。
   - 長間隔（`dx > 4.0 m`）および最終台通過後に通常巡航へ滑らかに復帰する **`R0.3_cruise`** を実装。
2. **反実仮想教師あり状態依存 Router `R1-A`（`models/return_router.py`, `scripts/train_return_router.py`）**
   - 3 台混合 `[0.10, 0.42, 0.10]` の 5 分岐反実仮想 Oracle が **77.50%（+17.50 pt）** の上限を示したことから、判定点（`dx = 2.20 m`）の 32 次元因果特徴から 4 ヘッドマルチラベル BCE で復帰距離を予測する `ReturnDistanceRouter` を学習。
   - 未使用 400 ep holdout にて `T0` 固定（`59.75%`）→ **`R1-A`（`64.00%`, +4.25 pt）**、特徴シャッフル対照（`61.25%`）比 **+2.75 pt** を実証（分岐前一致 `prefix_max_abs_diff = 0.0`）。
3. **110m 赤バー原因分解 `V46-J0` ＆ 長助走適応 `Jump-L`（`scripts/diagnose_stage3_v46.py`）**
   - 5.0m 単台 `98.0%` → 13.72m 単台 `56.0%`、3.5m 間隔 3 台 `80.0%` → 9.14m 間隔 3 台 `36.0%` という長助走・長間隔劣化を特定。
   - 短・長距離混合カリキュラム（`configs/stage3a_v46_j1_long_approach_jump.yaml`）で 25 iter 適応した `Jump-L (model_3474.pt)` により、短距離回帰ゼロ（`79% → 79%`）のまま 110m 混合 **`X110-A`（赤 10cm / 青 46cm × 10 台）完走率を 9.0% → 18.0%（36/200、2.0 倍）** へ改善。

---

## リポジトリ構成

```text
robo_olympics_110m_hurdles/
├── README.md
├── AGENTS.md
├── requirements.txt
├── configs/                                  # Stage 0〜FINAL YAML 設定群
│   ├── stage3a_v45_x110.yaml                 # 公式 110m / 10 台交互コース設定
│   ├── stage3a_v46_j1_long_approach_jump.yaml# Jump-L 長助走・長間隔適応設定
│   └── stage_final_irregular_110m.yaml       # 不規則・非交互 110m 決勝コース設定
├── envs/                                     # Genesis 物理環境・トラック・モジュール化報酬
│   ├── hurdle_env.py
│   ├── track_builder.py
│   └── reward_functions.py
├── models/                                   # 残差ポリシー・自律 Router・R1-A 状態依存 Router
│   ├── residual_actor_critic.py
│   ├── expert_router.py
│   └── return_router.py
├── scripts/                                  # 学習・診断・110m 評価・決勝生成・自動検証
│   ├── train.py
│   ├── train_return_router.py
│   ├── evaluate_110m.py
│   ├── diagnose_stage3_v45.py
│   ├── diagnose_stage3_v46.py
│   ├── collect_final_race_trajectories.py
│   ├── render_final_race.py
│   ├── build_submission_video.py
│   └── verify_final_race.py
├── notebooks/
│   └── colab_runner.ipynb                    # Colab GPU 実行専用ランナー（自動切断対応）
├── tests/                                    # CPU モック結合テスト含む全 101 ユニットテスト
├── reports/audit_logs/                       # 軽量定量監査 JSON ログ群
└── final_submission/                         # 最終提出レポート（Markdown / PDF）および図版
    ├── final_report.md
    ├── final_report.pdf
    └── assets/
```

---

## 再現コマンド ＆ テスト実行

### ローカル CPU ユニットテスト（全 101 件）
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### Stage FINAL 提出前自動検証（純粋 NumPy・ローカル実行可能）
```bash
python scripts/verify_final_race.py \
  --manifest path/to/final_race_manifest.json \
  --output-json path/to/final_verification.json
```

### Google Colab GPU での実行
1. 上部の **Open in Colab** バッジから `notebooks/colab_runner.ipynb` を開き、ランタイムを **GPU（T4 / L4 / A100）** に設定。
2. `RUN_FINAL_RACE_RERENDER_ONLY = True`（保存済み軌跡からの再レンダリング＆提出動画生成）または `RUN_FINAL_RACE_PRODUCTION = True`（軌跡収集＋6 レーンレンダリング）を選択して全セルを実行。

### 実行環境・主要依存ライブラリ
- Python 3.11+ / PyTorch (CUDA 12.x)
- `genesis-world>=0.2.1`, `rsl-rl-lib==2.2.4`, `pyyaml>=6.0`, `numpy>=1.24.0`, `matplotlib>=3.7.0`, `imageio[ffmpeg]>=2.31.0`, `Pillow`, `tensorboard>=2.14.0`

---

## 科学的開示（Scientific Disclosure）

1. **独立ロールアウトの同期再生**：決勝 6 レーンは各モデルの独立物理ロールアウトを共通時間軸で同期再生したものであり、レーン間の物理干渉はありません。
2. **公平な決勝シード選定**：決勝シード（`batch_seed=47000, batch_size=100, env_idx=12, common_seed=47012`）は `OLD ACE` / `NEXT GEN` 両完走の最初の共通初期条件を自動採用しており、勝者やタイム差による選別は行っていません。
3. **接触判定の前提**：接触判定は多リンク幾何学的代理判定（`multi_proxy_geometry_v3`, `solver_contact_verified=false`）であり、実機検証および全リンク接触ソルバ検証は未実施です。
4. **状態依存 Router `R1-A` の適用範囲**：`R1-A`（`59.75% → 64.00%`, 400 ep holdout）は 3 台混合ベンチマークでの検証成果であり、110m 決勝および `X110-A/B` では長距離巡航復帰対応の `R0.3_cruise` を使用しています。
5. **110m 完走率の母集団条件**：110m 混合コース `X110-A` の完走率 `18.0% (36/200)` は規則的交互コースでの評価値であり、不規則決勝コースの母集団完走率は未測定です。

---

## ストレージ分離 ＆ プライバシーポリシー
- **GitHub**: ソースコード、設定 YAML、軽量監査 JSON、最終レポート（Markdown / PDF）および図版のみ管理。
- **Google Drive**: 大容量チェックポイント（`.pt`）、動画（`.mp4`）、生ログを保存（`.gitignore` により Git 管理外）。
- 個人情報（氏名・所属・メールアドレス・ローカル絶対パス等）および API キーはリポジトリ内に一切含まれていません。
