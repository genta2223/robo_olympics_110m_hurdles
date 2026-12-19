# Robo-Olympics: Quadruped 110m Hurdles (Genesis + PPO)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/genta2223/robo_olympics_110m_hurdles/blob/main/notebooks/colab_runner.ipynb)

Physical AI 応用編2 最終課題として、**Genesis** 物理エンジンと **PPO (RSL-RL)** を用いた Unitree Go2 による「4脚ロボット版 110mハードル走（Robo-Olympics）」を構築するプロジェクトです。

## 特徴
- **物理的に倒れるL字ハードル剛体**: 固定壁ではなく、ロボットの脚が当たると前方（進行方向）へ倒れるL字型の動的剛体として実装し、転倒数・クリア率を自動計測します。
- **陸上トラック環境**: 赤いタータン風トラック、レーン白線、スタート／フィニッシュラインを再現。
- **ハードル認識観測**: ロボット固有状態（姿勢・角速度・関節角／角速度・前ステップ行動）に加え、「次のハードルまでの相対距離・高さ」を観測ベクトルに含みます。
- **ヘッドレス録画 & 自動監査レポート**: Google Colab のヘッドレス GPU（EGL）環境でサイド追従カメラ視点の MP4 録画と、定量評価 JSON・学習曲線 PNG を自動生成します。

## ディレクトリ構成

```text
robo_olympics_110m_hurdles/
├── AGENTS.md                  # 運用・プライバシー・データ分離ルール
├── README.md
├── .gitignore
├── requirements.txt
├── configs/
│   ├── stage0_smoke.yaml      # 疎通確認用（60 iter・ハードル高さ0.05m×2台）
│   └── stage1_sprint.yaml     # Stage 1: 平地高速スプリント設定
├── envs/
│   ├── __init__.py
│   ├── track_builder.py       # 赤いタータン風トラック＋白線＋L字ハードル剛体生成
│   ├── hurdle_env.py          # Unitree Go2 ベクトル化強化学習環境
│   └── reward_functions.py    # 設定YAML駆動のモジュール化報酬関数群
├── scripts/
│   ├── train.py               # PPO学習（チェックポイントをGoogle Driveへ自動保存）
│   └── eval_and_record.py     # ヘッドレスEGL MP4録画＋監査JSON・学習曲線PNG生成
├── notebooks/
│   └── colab_runner.ipynb     # Colab GPU実行専用ランナー
└── reports/
    └── audit_logs/            # 軽量な監査JSON・学習曲線PNG置き場
```

## クイックスタート（Google Colab GPU）
1. 上部の **Open in Colab** バッジから `notebooks/colab_runner.ipynb` を開きます。
2. ランタイムのタイプを **GPU（T4 / L4 / A100）** に設定します。
3. セルを上から順に実行すると、以下が一括で完了します：
   - Google Drive マウント（保存先: `/content/drive/MyDrive/PAI2_Hurdles/runs/{run_id}/`）
   - リポジトリの clone / pull および依存パッケージのインストール
   - `configs/stage0_smoke.yaml` による PPO スモークテスト学習
   - ヘッドレス EGL による評価ロールアウト、MP4 録画、監査 JSON・学習曲線 PNG の出力

## ストレージ分離ポリシー
- **GitHub**: コード、設定 YAML、軽量な評価 JSON・学習曲線 PNG のみ管理。
- **Google Drive**: `.pt` / `.pth` チェックポイント、`.mp4` / `.gif` 動画、大容量ログを保存（`.gitignore` により Git 管理から除外）。
