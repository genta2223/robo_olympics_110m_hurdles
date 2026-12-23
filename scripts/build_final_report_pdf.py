"""Generate formatted 8-page A4 Japanese PDF for final_submission/final_report.pdf."""

from __future__ import annotations

import os
import unicodedata
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(REPO_ROOT, "final_submission", "assets")
OUT_PDF = os.path.join(REPO_ROOT, "final_submission", "final_report.pdf")


def _find_jp_fonts() -> tuple[FontProperties, FontProperties]:
    candidates = [
        (r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\YuGothB.ttc"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf", "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"),
    ]
    for reg, bold in candidates:
        if os.path.isfile(reg) and os.path.isfile(bold):
            return FontProperties(fname=reg), FontProperties(fname=bold)
    return FontProperties(family="sans-serif"), FontProperties(family="sans-serif", weight="bold")


FONT_REG, FONT_BOLD = _find_jp_fonts()

# A4 portrait in inches (210mm x 297mm)
A4_W, A4_H = 8.27, 11.69
TOTAL_PAGES = 8

C_NAVY = "#13233A"
C_BLUE = "#1E5AA8"
C_CYAN = "#0E7490"
C_TEXT = "#1E293B"
C_MUTED = "#475569"
C_BG_LIGHT = "#F1F5F9"
C_BG_WARN = "#FFFBEB"
C_BORDER = "#CBD5E1"
C_WARN_BORDER = "#D97706"


def new_page(page_num: int, total_pages: int = TOTAL_PAGES):
    fig = plt.figure(figsize=(A4_W, A4_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    if page_num > 1:
        ax.plot([6, 94], [95.2, 95.2], color=C_BORDER, lw=0.8)
        ax.text(
            6,
            96.0,
            "Robo-Olympics: 110m Hurdles — The Evolution Final (Final Technical Report)",
            fontproperties=FONT_REG,
            fontsize=7.5,
            color=C_MUTED,
            va="bottom",
        )

    ax.plot([6, 94], [4.2, 4.2], color=C_BORDER, lw=0.8)
    ax.text(
        6,
        2.7,
        "Physical AI 応用編 2 最終課題 | Unitree Go2 / Genesis / RSL-RL PPO",
        fontproperties=FONT_REG,
        fontsize=7.5,
        color=C_MUTED,
    )
    ax.text(94, 2.7, f"{page_num} / {total_pages}", fontproperties=FONT_BOLD, fontsize=8.0, color=C_NAVY, ha="right")
    return fig, ax


def draw_h1(ax, y: float, title: str) -> float:
    ax.add_patch(FancyBboxPatch((6, y - 0.6), 1.0, 2.5, boxstyle="round,pad=0.05", facecolor=C_BLUE, edgecolor="none"))
    ax.text(8.0, y + 0.55, title, fontproperties=FONT_BOLD, fontsize=13.0, color=C_NAVY, va="center")
    ax.plot([6, 94], [y - 1.0, y - 1.0], color=C_BLUE, lw=1.0, alpha=0.5)
    return y - 3.0


def draw_h2(ax, y: float, title: str) -> float:
    ax.text(6, y, title, fontproperties=FONT_BOLD, fontsize=10.5, color=C_BLUE, va="top")
    return y - 2.3


def wrap_cjk(text: str, max_units: int = 104) -> List[str]:
    """Wrap mixed Japanese/ASCII text by display width (full-width=2, half-width=1)."""
    lines: List[str] = []
    for raw in text.split("\n"):
        if not raw.strip():
            lines.append("")
            continue
        cur = ""
        cur_w = 0
        for ch in raw:
            w = 2 if unicodedata.east_asian_width(ch) in ("W", "F", "A") else 1
            if cur_w + w > max_units and cur:
                lines.append(cur.rstrip())
                cur = ch.lstrip() if ch == " " else ch
                cur_w = 0 if not cur else w
            else:
                cur += ch
                cur_w += w
        if cur:
            lines.append(cur.rstrip())
    return lines


def draw_paragraph(
    ax,
    y: float,
    text: str,
    max_units: int = 104,
    fontsize: float = 8.8,
    line_h: float = 1.95,
    x: float = 6.0,
    color: str = C_TEXT,
) -> float:
    for ln in wrap_cjk(text, max_units=max_units):
        if ln:
            ax.text(x, y, ln, fontproperties=FONT_REG, fontsize=fontsize, color=color, va="top")
        y -= line_h
    return y - 0.6


def draw_bullets(
    ax,
    y: float,
    items: Sequence[str],
    max_units: int = 100,
    fontsize: float = 8.6,
    line_h: float = 1.90,
    x: float = 7.2,
    item_gap: float = 0.35,
) -> float:
    for item in items:
        wrapped = wrap_cjk(item, max_units=max_units)
        for idx, ln in enumerate(wrapped):
            prefix = "・" if idx == 0 else "  "
            ax.text(x, y, prefix + ln, fontproperties=FONT_REG, fontsize=fontsize, color=C_TEXT, va="top")
            y -= line_h
        y -= item_gap
    return y - 0.35


def draw_table(
    ax,
    y_top: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    fontsize: float = 7.6,
    row_h: float = 2.6,
    header_h: float = 2.8,
) -> float:
    x0 = 6.0
    total_w = sum(col_widths)
    ax.add_patch(
        FancyBboxPatch((x0, y_top - header_h), total_w, header_h, boxstyle="square,pad=0", facecolor=C_NAVY, edgecolor=C_NAVY, lw=0.5)
    )
    cx = x0
    for h, cw in zip(headers, col_widths):
        ax.text(cx + 0.7, y_top - header_h * 0.5, h, fontproperties=FONT_BOLD, fontsize=fontsize, color="white", va="center")
        cx += cw

    y = y_top - header_h
    for r_idx, row in enumerate(rows):
        n_lines = max(cell.count("\n") + 1 for cell in row)
        rh = row_h + (n_lines - 1) * 1.40
        bg = "#FFFFFF" if r_idx % 2 == 0 else C_BG_LIGHT
        ax.add_patch(FancyBboxPatch((x0, y - rh), total_w, rh, boxstyle="square,pad=0", facecolor=bg, edgecolor=C_BORDER, lw=0.4))
        cx = x0
        for cell, cw in zip(row, col_widths):
            fp = FONT_BOLD if (r_idx == 0 and cell.startswith("1")) or "**" in cell else FONT_REG
            txt = cell.replace("**", "")
            ax.text(cx + 0.7, y - rh * 0.5, txt, fontproperties=fp, fontsize=fontsize, color=C_TEXT, va="center")
            cx += cw
        y -= rh
    return y - 1.5


def draw_image_box(fig, rect: List[float], img_path: str, caption: str, ax_main, cap_y: float) -> None:
    img = Image.open(img_path).convert("RGB")
    ax_img = fig.add_axes(rect)
    ax_img.imshow(img)
    ax_img.axis("off")
    if caption:
        ax_main.text(50, cap_y, caption, fontproperties=FONT_REG, fontsize=8.0, color=C_MUTED, ha="center", va="top")


def build_pdf() -> None:
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    with PdfPages(OUT_PDF) as pdf:
        # ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ====================
        fig, ax = new_page(1)
        ax.add_patch(FancyBboxPatch((6, 78.5), 88, 16.5, boxstyle="round,pad=0.6", facecolor=C_NAVY, edgecolor="none"))
        ax.text(10, 91.2, "PHYSICAL AI 応用編 2 最終課題 技術レポート", fontproperties=FONT_BOLD, fontsize=9.5, color="#38BDF8")
        ax.text(10, 86.2, "Robo-Olympics: 110m Hurdles — The Evolution Final", fontproperties=FONT_BOLD, fontsize=15.5, color="white")
        ax.text(10, 82.0, "4脚ロボット（Unitree Go2）による異種障害物 110m ハードル自律走破と専門家分離制御", fontproperties=FONT_REG, fontsize=9.8, color="#E2E8F0")
        ax.text(10, 79.4, "Platform: Genesis Physics Engine / RSL-RL PPO  |  Final Seed: 47012  |  Run: stage_final_irregular_110m_20261222_183122", fontproperties=FONT_REG, fontsize=7.6, color="#94A3B8")

        cards = [
            ("単台 42cm リンボー", "94.0%", "L4C_best クリア率\nL5C_785 fast 39.5%"),
            ("3台混合 R1-A (400ep)", "64.00%", "vs T0 +4.25pt\nvs シャッフル +2.75pt"),
            ("110m 混合 X110-A", "18.0%", "36 / 200 完走\n最速 70.352 s"),
            ("不規則 110m 決勝", "70.507 s", "OLD ACE vs NEXT GEN\n0.314秒差 (10/10)"),
        ]
        for i, (label, big, sub) in enumerate(cards):
            cx = 6 + i * 22.4
            ax.add_patch(FancyBboxPatch((cx, 62.5), 20.8, 13.5, boxstyle="round,pad=0.4", facecolor=C_BG_LIGHT, edgecolor=C_BLUE, lw=0.9))
            ax.text(cx + 1.2, 74.2, label, fontproperties=FONT_BOLD, fontsize=7.6, color=C_BLUE, va="top")
            ax.text(cx + 1.2, 70.6, big, fontproperties=FONT_BOLD, fontsize=13.5, color=C_NAVY, va="top")
            ax.text(cx + 1.2, 66.2, sub, fontproperties=FONT_REG, fontsize=7.2, color=C_MUTED, va="top")

        y = 58.8
        y = draw_h1(ax, y, "要旨（Executive Summary）")
        y = draw_paragraph(
            ax,
            y,
            "本研究では、GPU 並列物理エンジン Genesis と RSL-RL PPO を用いて、4脚ロボット（Unitree Go2）が「低い赤バー（0.10 m）は跳躍で越え、高い青バー（0.46 m / 0.42 m）は低姿勢リンボーで高速にくぐり抜ける」異種障害物混在 110m ハードルコース（10 台）を自律走破する制御システムを構築した。",
            fontsize=8.8,
        )
        y = draw_paragraph(
            ax,
            y,
            "単一残差ポリシーによる両立学習（Stage 3A-v3）が跳躍とくぐりの勾配干渉で限界を示したため、① 凍結 Jump 専門家（92 次元残差 PPO）と ② 独立育成した姿勢指令駆動 Limbo 専門家（96 次元 MLP）を分離し、機体搭載観測のみから連続ゲート g∈[0,1] を制御して行動を凸結合する自律 Router へ設計を転換した。段階的な診断・アブレーションと継続的な定量検証を経て、以下を達成した：",
            fontsize=8.8,
        )
        y = draw_bullets(
            ax,
            y,
            [
                "単台 42cm リンボー克服：独立 Limbo 専門家 L4C_best で単台 0.42m クリア率 94.0%、L5C_model_785 で高速通過率 fast_under_42 39.5%（u42=89.5%, fall=0.0%）を達成。",
                "反実仮想 Router R1-A の holdout 評価：3台混合 [0.10, 0.42, 0.10] の 5 分岐反実仮想 Oracle が 77.50%（最良固定 1.20m 60.00% 比 +17.50pt、固定 T0 1.80m 59.75% 比 +17.75pt）を示したことを受け ReturnDistanceRouter (R1-A) を学習。未使用 400 ep で固定 T0 を +4.25pt、特徴シャッフル対照（61.25%）を +2.75pt 上回る 64.00% を記録。",
                "長助走・長間隔の定量分解と Jump-L 適応：V46-J0（seed=46000）で長助走・長間隔での成功率低下と横偏差増大を確認。25 iter 適応した Jump-L は選抜比較（seed=46051/46052）で J01 を 54%→64%（到達条件付き 64/99=64.65%）へ改善し、X110-A で 36/200（18.0%、最速 70.352 s）を達成（※v4.5 の 9/100 とは異なる評価集合・標本数間の比較であり Jump-L 単独の因果効果としては未確定）。",
                "Stage FINAL 6 レーン不規則 110m 決勝：規則的な交互配置への依存度を検討するため、赤・青の連続区間を含む非交互・不規則間隔の 110m コースを設計。共通初期シード 47012（初期誤差 0.0）で独立物理ロールアウト＆二段階同期レンダリングを実施し、OLD ACE（70.507 s）と NEXT GEN（70.821 s）が 0.314 秒差で 10/10 無接触完走した。",
            ],
            fontsize=8.3,
            line_h=1.82,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 2: SEC 1 & SEC 2 ====================
        fig, ax = new_page(2)
        y = 92.5
        y = draw_h1(ax, y, "1. 研究背景・目的")
        y = draw_paragraph(
            ax,
            y,
            "4脚ロボットの強化学習による高速移動（ロコモーション）は近年急速に進展しているが、単一の移動様式（平地走行のみ、または跳躍のみ）の最適化に留まる研究が多い。現実の非構造化環境では、障害物の幾何形状に応じて「上を跳び越える（Over）」と「下をくぐり抜ける（Under）」といった質的に異なる全身運動を、速度を落とさず自律的に切り替える能力が求められる。",
        )
        y = draw_bullets(
            ax,
            y,
            [
                "異種運動様式の自律切替：外部ラベル付与を行わず、機体観測（次バーまでの相対距離・高さ）のみから跳躍とリンボーを滑らかに切り替える制御アーキテクチャの確立。",
                "長距離 110m・10 台連続走破へのスケーリング：短距離（1〜3 台）で獲得した局所技能を公式 110m 競技場スケール（10 台、長助走・長間隔）へ展開する際のボトルネック定量分解と解消。",
                "科学的誠実性を備えた進化の可視化：初期個体から最新世代までの 6 世代を非交互・不規則間隔の 110m コース上で同一初期条件から走らせ、物理改ざんゼロの二段階同期レンダリングと自動検証により再現可能に提示。",
            ],
        )

        y -= 1.0
        y = draw_h1(ax, y, "2. 実験環境・タスク設計")
        y = draw_h2(ax, y, "2.1 シミュレータ・ロボット仕様・評価プロトコル")
        y = draw_bullets(
            ax,
            y,
            [
                "物理エンジン / ロボット：Genesis（GPU ベクトル化剛体物理、Newton ソルバ）/ Unitree Go2（12 DoF, PD 位置制御 kp=25.0, kv=0.60, action_scale=0.25）。",
                "制御周期 / 学習：dt = 0.02 s（50 Hz）, substeps = 2。RSL-RL PPO（Actor/Critic [512, 256, 128], ELU）。",
                "厳密評価プロトコル：全定量評価は auto_reset=False・高さ別 seed オフセットなし（actual_seed 明記）で実施し、終了理由を 11 種の排他的カテゴリ（goal, physical_fall, bar_contact, post_contact, bypass, stall, timeout 等）で 100% 計上。",
            ],
        )

        y = draw_h2(ax, y, "2.2 観測空間・代理接触判定・速度維持基準")
        y = draw_bullets(
            ax,
            y,
            [
                "段階的観測拡張：Stage 1 平地 53 次元 → Jump 専門家 92 次元（4 脚位置/接地/余剰高さ・着地履歴・間隔 spacing_norm・対象/次台高さ）→ Limbo 専門家 96 次元（92 次元＋明示的姿勢目標指令 4 次元：current_target_z, target_vz, time_to_transition, in_crouch_window）。",
                "代理接触判定（multi_proxy_geometry_v3）：頭部・背中・胴体・脚部・足先の多リンク空間包絡とバー・左右支柱の幾何交差を毎ステップ判定。物理ソルバ接触力テンソル直接検証は solver_contact_verified=false として全評価ログ JSON に明記。",
                "高速くぐり基準（fast_under）：entry_vx >= 1.30 m/s、cross_vx >= 1.40 m/s、速度維持率 cross_vx/entry_vx >= 0.90 を満たす無接触完走を別途計測。",
            ],
        )

        y = draw_h2(ax, y, "2.3 コース仕様（規則 110m と不規則決勝 110m）")
        y = draw_bullets(
            ax,
            y,
            [
                "公式 110m 評価コース（X110-A / B, stage3a_v45_x110.yaml）：スタート x=-0.45m、計時区間 x=0.0m→110.0m（線形補間で race_time_s 算出）、10 台等間隔 [13.72, 22.86, ..., 95.98]m（台間 9.14m、最終台後直線 約 14.0m）。X110-A は赤 0.10m / 青 0.46m 交互。",
                "不規則決勝コース（stage_final_irregular_110m.yaml）：規則的な交互配置への依存度を検討するため、赤・青の連続区間を含む非交互・不規則間隔（6.5m〜11.0m）の 110m コースを設計。配置 [11.5, 20.5, 27.0, 38.0, 44.5, 54.0, 64.5, 71.0, 81.5, 92.5]m（最終台後直線 17.5m）、高さ [0.10, 0.46, 0.46, 0.10, 0.10, 0.46, 0.10, 0.46, 0.46, 0.10]m。",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 3: SEC 3 & SEC 4 ====================
        fig, ax = new_page(3)
        y = 92.5
        y = draw_h1(ax, y, "3. 段階的技能獲得と設計転換")
        y = draw_paragraph(
            ax,
            y,
            "本研究は 6 つの主要マイルストーンを経て制御アーキテクチャを進化させた。単一ネットワークでの異種障害物両立（Stage 3A-v3）が勾配干渉で破綻した経験から、専門家分離＋自律 Router へと大きく舵を切ったことが最大のブレークスルーとなった。",
        )
        y = draw_table(
            ax,
            y,
            headers=["フェーズ", "主な設計・施策", "代表成果・知見"],
            rows=[
                ["Stage 1", "平地高速スプリント\n(53 次元)", "model_498.pt で安定走行を獲得\n(110m 平地完走率 100%, 横誤差 0.043m)"],
                ["Stage 2C /\n3A-v3", "赤 10cm 跳躍 92 次元残差 PPO\n(凍結親 84 次元維持)", "model_3450.pt が 5m 赤単台 98%・3台 80%\n単一残差での青バー両立は勾配干渉で破綻"],
                ["Stage 3A-\nv4.1〜v4.3", "独立 Limbo 専門家 (96 次元)\n＋自律 Router R0 / R0.1", "跳躍とくぐりを完全分離。\nL4C_best が単台 42cm リンボー 94.0% 達成"],
                ["Stage 3A-\nv4.4", "速度回復報酬 (L5-C/S/V)\n＋遅延復帰スイープ R0.2", "L5C_785 が fast_under_42 39.5% (+10pt)\nL5V_best が混合 3 台 m42 OVO 64.5%"],
                ["Stage 3A-\nv4.5", "反実仮想 Oracle 測定\n＋R0.3_cruise＋110m 初プレビュー", "Oracle 上限 +17.50pt (対最良固定) 発見\n110m 混合 X110-A 初完走 (9/100, 70.121s)"],
                ["Stage 3A-\nv4.6", "Track A: 状態依存 Router R1-A\nTrack B: V46-J0 ＆ Jump-L 適応", "R1-A が 400ep で T0 比 +4.25pt (64.00%)\nX110-A 36/200 (18.0%, 最速 70.352s)"],
            ],
            col_widths=[14.5, 31.0, 42.5],
            fontsize=7.3,
            row_h=2.5,
        )

        y -= 0.5
        y = draw_h1(ax, y, "4. 専門家分離アーキテクチャと自律 Router")
        y = draw_h2(ax, y, "4.1 凍結専門家＋連続ゲート凸結合")
        y = draw_paragraph(
            ax,
            y,
            "跳躍専門家 π_Jump(o_92) とリンボー専門家 π_Limbo(o_96) の重みを完全凍結し、Router が出力する連続ゲート g_t ∈ [0, 1] により行動を凸結合する：  a_t = (1 - g_t) * π_Jump(o_92) + g_t * π_Limbo(o_96)。全実験で verify_gate_equivalence により g=0 で Jump 単体、g=1 で Limbo 単体との最大出力差が 0.0（<= 1e-6）であることを自動検証した。",
        )

        y = draw_h2(ax, y, "4.2 長距離巡航復帰 R0.3_cruise")
        y = draw_paragraph(
            ax,
            y,
            "短間隔 3 台（台間 3.5m）向けの R0.2 では青バー通過後にしゃがみ姿勢を保持していたため、110m の 9.14m 間隔や最終台後の直線区間（規則 X110: 約 14.0m / 不規則決勝: 17.5m）で巡航速度が低下した。そこで R0.3_cruise を導入し、青バー通過確定後（~committed かつ target_gate > 0.5）に ① 次の有効バーが存在しない、または ② 次バー距離 dx > 4.0 m のとき、target_gate = 0.0（通常巡航姿勢）へ recovery_blend_time_s = 0.20 s で滑らかに復帰させた。",
        )

        y = draw_h2(ax, y, "4.3 状態依存復帰 Router R1-A（3 台混合ベンチマーク）")
        y = draw_bullets(
            ax,
            y,
            [
                "因果的 32 次元特徴：判定点 decision_dx_m = 2.20 m で取得可能な角速度・投影重力・直前行動・横偏差・方位誤差・並進速度・base_z・4 脚接地・Jump/Limbo 行動差（L2, L∞）・次々台距離 far_dx_norm のみを使用（将来結果・seed・ID 禁止）。",
                "ネットワーク＆学習：MLP(128, 64, ELU)＋4 マルチラベル BCE ヘッド（p_ovo, p_fast, p_fall, p_bypass × 5 復帰距離 [1.20..2.00]m）。1,000 初期状態×5 分岐（分岐前一致 prefix_max_abs_diff = 0.0 を検証）で AdamW (lr=3e-4) 学習。",
                "安全推論規則：効用 U = p_ovo + 0.15*p_fast - 2.0*p_fall - 2.0*p_bypass を計算し、最良候補と T0 (1.80m) の差が 0.05 未満なら T0 へフォールバック。1 復帰につき 1 回のみ決定しチャタリングを禁止。",
            ],
            fontsize=8.3,
            line_h=1.80,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 4: SEC 5.1 & 5.2 ====================
        fig, ax = new_page(4)
        y = 92.5
        y = draw_h1(ax, y, "5. 主要実験結果とアブレーション")
        y = draw_h2(ax, y, "5.1 42cm 単台・混合 3 台の評価推移（Stage 3A-v4.2〜v4.5）")
        y = draw_table(
            ax,
            y,
            headers=["モデル", "単台0.42m\nunder", "単台0.42m\nfast", "単台0.42m\nVx (m/s)", "混合 m42\nOVO (T0)", "混合 m42\nfast_OVO", "混合 m46\nOVO (T0)"],
            rows=[
                ["L3C_719 (v4.2)", "70.5%", "40.0%", "1.484", "56.5%", "**28.0%**", "66.5%"],
                ["L4C_best (v4.3)", "**94.0%**", "33.0%", "1.395", "57.0%", "19.0%", "**74.5%**"],
                ["L5C_785 (v4.4)", "89.5%", "39.5%", "1.400", "59.0%", "20.0%", "65.5%"],
                ["L5C_790 (v4.4)", "91.0%", "38.5%", "1.403", "62.5%", "21.0%", "68.5%"],
                ["L5V_best (v4.4)", "87.5%", "**43.5%**", "**1.413**", "**64.5%**", "25.0%", "66.5%"],
            ],
            col_widths=[19.0, 11.5, 11.5, 11.5, 11.5, 11.5, 11.5],
            fontsize=7.6,
            row_h=2.5,
            header_h=3.6,
        )

        y -= 0.5
        y = draw_h2(ax, y, "5.2 反実仮想 Oracle 対 R1-A（未使用 400 ep Holdout）")
        y = draw_paragraph(
            ax,
            y,
            "Jump 3450 × L5C_785、コース [0.10, 0.42, 0.10]、holdout_seeds = [45300..45600]（計 400 ep、全分割 prefix_max_abs_diff = 0.0）における比較結果を下表に示す。R1-A は未使用 400 エピソードにおいて固定 T0 を +4.25 pt、特徴シャッフル対照を +2.75 pt 上回った。",
        )
        y = draw_table(
            ax,
            y,
            headers=["ポリシー", "Holdout OVO", "vs T0 固定", "vs シャッフル", "fast_OVO", "Fall", "Bypass"],
            rows=[
                ["T0_fixed (1.80 m)", "59.75%", "—", "-1.50 pt", "21.75%", "0.50%", "1.75%"],
                ["Best_fixed (1.20 m)", "60.00%", "+0.25 pt", "-1.25 pt", "—", "—", "—"],
                ["R1_A_shuffled (特徴シャッフル)", "61.25%", "+1.50 pt", "—", "22.00%", "1.00%", "1.75%"],
                ["**R1_A (状態依存 Router)**", "**64.00%**", "**+4.25 pt**", "**+2.75 pt**", "**24.00%**", "**0.50%**", "**1.25%**"],
                ["Oracle (5分岐反実仮想上限)", "**77.50%**", "+17.75 pt", "+16.25 pt", "29.50%", "—", "—"],
            ],
            col_widths=[27.0, 11.5, 10.5, 11.5, 10.0, 8.5, 9.0],
            fontsize=7.5,
            row_h=2.5,
        )
        y = draw_paragraph(
            ax,
            y,
            "注：Oracle の改善幅は、最良固定 1.20 m（60.00%）比で +17.50 pt、固定 T0 1.80 m（59.75%）比で +17.75 pt である。R1-A は安全性指標（Fall 0.50%, Bypass 1.25%）を悪化させることなく OVO・fast_OVO の双方で最良の固定戦略を上回った。",
            fontsize=8.0,
            line_h=1.75,
            color=C_MUTED,
        )

        draw_image_box(
            fig,
            [0.06, 0.08, 0.88, 0.30],
            os.path.join(ASSETS_DIR, "fig_ablation_and_r1a.png"),
            "図 1: (左) V46-J0 長助走・長間隔アブレーション結果（seed=46000, N=100） / (右) V46-R1A 未使用 400 ep Holdout 比較",
            ax,
            7.2,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 5: SEC 5.3 (V46-J0 & JUMP-L) ====================
        fig, ax = new_page(5)
        y = 92.5
        y = draw_h2(ax, y, "5.3 V46-J0 110m 赤バー原因分解と Jump-L 適応効果")
        y = draw_paragraph(
            ax,
            y,
            "Stage 3A-v4.5 の 110m 初評価では青バー（96〜100%）に対し赤バー（55〜69%）が主要ドロップ要因であった。学習ゼロの V46-J0（seed=46000, 各 N=100）により原因を分解した結果、長助走・長間隔条件で成功率の低下と横偏差の増大（|y|: 0.103 m → 0.231 m）を確認した。進入時の歩容位相の変化も性能低下に寄与した可能性がある（間隔観測の中心化 J09 だけでは解決せず）。",
        )
        y = draw_table(
            ax,
            y,
            headers=["条件 (seed=46000, N=100)", "内容", "完走率", "H1 成功率", "Bar Contact", "平均横誤差 |y|"],
            rows=[
                ["J00_single_500m", "5.00m 赤単台 (model_3450)", "**98.0%**", "98.0%", "2.0%", "0.1028 m"],
                ["J01_single_1372m", "13.72m 赤単台 (model_3450)", "**56.0%**", "58.0%", "40.0%", "**0.2311 m**"],
                ["J02_red3_500m_sp350", "5.0m 赤 3 台・3.5m 間隔", "**80.0%**", "99.0%", "15.0%", "0.1010 m"],
                ["J03_red3_500m_sp914", "5.0m 赤 3 台・9.14m 間隔", "**36.0%**", "99.0%", "54.0%", "0.1763 m"],
                ["J06_x110_red10", "110m 赤 10 台 (model_3450)", "3.0%", "60.0%", "89.0%", "0.2395 m"],
                ["J09_x110_red10_centered", "赤 10 台＋間隔中心化 (obs[78]=0)", "0.0%", "53.0%", "89.0%", "0.2411 m"],
            ],
            col_widths=[23.0, 26.5, 9.0, 9.5, 10.0, 10.0],
            fontsize=7.3,
            row_h=2.4,
        )

        y = draw_paragraph(
            ax,
            y,
            "これを受け、短距離 [5.0, 8.5, 12.0]m（45%）と長距離 [13.72, 22.86, 32.00]m（55%）を混合抽選（ジッタ ±0.10m）するカリキュラムで model_3450.pt を 25 iter 追加学習した Jump-L (model_3474.pt) を育成した：",
        )
        y = draw_bullets(
            ax,
            y,
            [
                "選抜比較（J01: seed=46051, J02: seed=46052, 各 N=100）：J01（13.72m 赤単台）が 54.0% → 64.0%（全試行 64/100 = 64.0%、到達条件付き 64/99 = 64.65%、+10.0 pt）、J02（短距離赤 3 台）は 79.0% → 79.0%（回帰ゼロ）。※上表 J0 診断の 56.0% は seed=46000 での測定値。",
                "110m 混合 X110-A（未使用 2-seed [46100, 46200], 計 200 ep）：Jump-L × L5C_785 が 31/200（15.5%、最速 70.139 s）、Jump-L × L5V_best が 36/200（18.0%、平均クリア 3.67/10、最速 70.352 s）を達成。",
                "比較上の注意：v4.5 の 9.0%（9/100）から v4.6 の 18.0%（36/200）への変化は異なる評価集合・標本数間の比較であり、Jump-L 単独の因果効果としては確定していない。",
            ],
            fontsize=8.3,
            line_h=1.80,
        )

        draw_image_box(
            fig,
            [0.08, 0.08, 0.84, 0.25],
            os.path.join(ASSETS_DIR, "jump_l_learning_curve.png"),
            "図 2: Jump-L（V46-J1, +25 iter, lr=3e-6, 凍結親残差維持）の学習曲線",
            ax,
            7.2,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 6: SEC 6.1 & 6.2 ====================
        fig, ax = new_page(6)
        y = 92.5
        y = draw_h1(ax, y, "6. Stage FINAL：6 レーン不規則 110m 決勝レース")
        y = draw_h2(ax, y, "6.1 二段階同期レンダリングと提出前自動検証")
        y = draw_paragraph(
            ax,
            y,
            "公平性と物理的誠実性を両立するため、① 各世代モデルを本来の観測次元・推論ラッパーのまま独立に物理ロールアウトして軌跡を保存し（num_envs=100 並列バッチで Lane 5 / Lane 6 がともに 10/10 無接触完走する最初の共通初期条件 batch_seed=47000, env_idx=12, common_seed=47012 を自動特定）、② 物理ステップを回さず単一 6 レーン競技場シーンでフレーム同期再生する二段階構成を採用した。",
        )
        y = draw_bullets(
            ax,
            y,
            [
                "6 レーン初期状態一致（verify_final_race.py）：base_pos[0], base_quat[0], dof_pos[0] の最大絶対誤差 = 0.0（<= 1e-6）。",
                "完走・計時検証：完走 2 体ともに全 10 台の期待動作（赤 Over / 青 Under）無接触を確認。線形補間 race_time_s の再計算最大誤差 = 0.000467 s（< 1 ms）、overall_pass = true。",
                "軌跡アーカイブ SHA-256：5c1523c1bd6f0e1901c24328518665bd07527ea1a2fc2a2c6c3fbcc2240be71d。",
            ],
            fontsize=8.3,
            line_h=1.80,
        )

        y = draw_h2(ax, y, "6.2 決勝レース結果一覧（共通初期シード 47012）")
        y = draw_table(
            ax,
            y,
            headers=["順位", "レーン / タグ", "カラー", "世代・構成", "完走タイム", "通過", "到達距離", "結果 / DNF"],
            rows=[
                ["**1**", "[5] OLD ACE", "Gold", "v4.5 (3450 x L5C 785 x R0.3)", "**70.507 s**", "10/10", "110.02 m", "**GOAL**"],
                ["**2**", "[6] NEXT GEN", "Cyan", "v4.6 (Jump-L 3474 x L5V x R0.3)", "**70.821 s**", "10/10", "110.03 m", "**GOAL (+0.314s)**"],
                ["3", "[4] PIONEER", "Purple", "初期統合 (3450 x Limbo 670)", "—", "3/10", "37.67 m", "DNF (H4 BAR)"],
                ["4", "[3] JUMPER", "Green", "Jump 単体 (3450, Router なし)", "—", "1/10", "20.18 m", "DNF (H2 BAR)"],
                ["5", "[2] RUNNER", "White", "Stage 1 平地走行 (model_498)", "—", "0/10", "11.37 m", "DNF (H1 BAR)"],
                ["6", "[1] ROOKIE", "Gray", "Stage 1 — Initial checkpoint\n(iter 0)", "—", "0/10", "-0.48 m", "DNF (STALL)"],
            ],
            col_widths=[5.5, 14.5, 7.5, 25.5, 9.5, 6.5, 8.5, 10.5],
            fontsize=7.0,
            row_h=2.4,
        )

        draw_image_box(
            fig,
            [0.06, 0.08, 0.88, 0.30],
            os.path.join(ASSETS_DIR, "fig_110m_progress_and_final.png"),
            "図 3: (左) 規則 110m X110-A 完走率推移（※異なる評価集合・標本数間の比較） / (右) Stage FINAL 6 レーン到達距離（seed 47012）",
            ax,
            7.2,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 7: FINAL KEYFRAMES & VIDEO STRUCTURE ====================
        fig, ax = new_page(7)
        y = 92.5
        y = draw_h2(ax, y, "6.3 提出用フル尺動画構成（final_submission_video.mp4）")
        y = draw_paragraph(
            ax,
            y,
            "提出用フル尺動画（1280×720, 50 fps）は、① 冒頭イントロ＆コース図解＆6 レーン選手紹介（16.0 s）→ ② 決勝レース本編＋2 体専用寄りカメラ＋1 位ゴール時赤色大型クロック＆5 秒公式結果バナーホールド（76.4 s）→ ③ 0.25 倍速側面接写リプレイ 3 カット（H4 赤跳躍 / H3 青くぐり / 0.314 秒差ゴール、18.0 s）→ ④ 技術概要・ベンチマーク・科学的開示スライド（25.0 s）で構成される。",
        )

        draw_image_box(
            fig,
            [0.05, 0.30, 0.90, 0.46],
            os.path.join(ASSETS_DIR, "final_race_keyframes.png"),
            "図 4: Stage FINAL v2 6 レーン不規則 110m 決勝 12 コマキーフレーム（t=0.00s〜70.84s, 元動画フレーム番号・実レースタイム表記）",
            ax,
            28.8,
        )

        ax.add_patch(FancyBboxPatch((6, 6.6), 88, 19.6, boxstyle="round,pad=0.5", facecolor=C_BG_LIGHT, edgecolor=C_CYAN, lw=1.0))
        ax.text(8.0, 24.8, "Stage FINAL v2 映像・検証ハイライト", fontproperties=FONT_BOLD, fontsize=9.5, color=C_CYAN, va="top")
        draw_bullets(
            ax,
            22.0,
            [
                "物理・描画幾何一致：bar_width=1.40m, bar_depth=0.025m, bar_thickness=0.030m, post_height=0.60m を YAML から直接読込。",
                "4 段階ダイナミックカメラ：6 レーン全景 → 斜め後方追走 → 生存 2 体専用寄りカメラ（Lane 5 & 6 中点追従）→ ゴール接写。",
                "頭上ゼッケンタグ重なり回避（AABB 段階オフセット＋引き出し線）および 1 位ゴール時赤色大型クロック＋5 秒公式結果バナーホールド。",
                "使用 BGM クレジット：OpenTracks『サイバーファンクション』（https://opentracks.com/bgm/detail/13870）。",
            ],
            fontsize=8.1,
            line_h=1.75,
            x=8.2,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== PAGE 8: VERIFICATION TABLE & SEC 7 (DISCLOSURE & FUTURE WORK) ====================
        fig, ax = new_page(8)
        y = 92.5
        y = draw_h2(ax, y, "6.4 主要検証メトリクスと再現性チェックリスト")
        y = draw_table(
            ax,
            y,
            headers=["検証項目", "対象", "検証結果 / 値", "根拠ファイル"],
            rows=[
                ["共通初期状態一致", "決勝 6 レーン (seed 47012)", "max_abs_diff = 0.0 (<= 1e-6 PASS)", "final_verification.json"],
                ["完走・計時再計算", "OLD ACE / NEXT GEN", "10/10 無接触 PASS / 誤差 0.000467 s", "final_verification.json"],
                ["ゲート等価性検証", "g=0 (Jump) / g=1 (Limbo)", "max_abs_diff = 0.0 (<= 1e-6 PASS)", "diagnose_stage3a_v46_*.json"],
                ["反実仮想分岐一致", "R1-A 全分割 (1,600×5)", "prefix_max_abs_diff = 0.0", "diagnose_stage3a_v46_r1a.json"],
                ["自動テストスイート", "CPU モック結合含む全件", "101 / 101 PASS (OK)", "tests/test_*.py"],
                ["個人情報・PII 検査", "全コード・JSON・PDF", "露出 0 件 (GitHub Public 準拠)", "AGENTS.md / README.md"],
            ],
            col_widths=[17.5, 21.5, 27.0, 22.0],
            fontsize=7.2,
            row_h=2.25,
            header_h=2.5,
        )

        y -= 0.4
        y = draw_h1(ax, y, "7. 科学的開示・限界・今後の課題")
        y = draw_h2(ax, y, "7.1 科学的開示（Scientific Disclosure）")

        box_top = y + 0.3
        box_h = 15.2
        ax.add_patch(
            FancyBboxPatch(
                (6, box_top - box_h),
                88,
                box_h,
                boxstyle="round,pad=0.45",
                facecolor=C_BG_WARN,
                edgecolor=C_WARN_BORDER,
                lw=1.1,
            )
        )
        ax.text(8.0, box_top - 1.0, "評価条件・前提の要約", fontproperties=FONT_BOLD, fontsize=8.6, color="#92400E", va="top")
        draw_paragraph(
            ax,
            box_top - 3.3,
            "本映像・本報告の決勝 6 レーンは、各モデルを本来の環境で独立に物理ロールアウトした軌跡を共通時間軸で同期再生したものであり、レーン間の物理干渉はない。決勝に用いた初期条件（ID 47012）は両決勝モデルがともに無接触完走した最初の共通条件であり、勝者やタイム差を選別基準としていない。また決勝レースは代表的な成功事例（selected demonstration）であり、規則的 110m コース（X110-A）における母集団完走率は 36/200 (18.0%)、不規則決勝コースの母集団完走率は未測定である。接触判定はシミュレーション上の多リンク幾何代理判定（multi_proxy_geometry_v3）に基づいており、実機検証および全リンク接触ソルバ検証は未実施である。",
            max_units=108,
            fontsize=7.6,
            line_h=1.62,
            x=8.0,
            color="#451A03",
        )

        y = box_top - box_h - 1.8
        y = draw_bullets(
            ax,
            y,
            [
                "1. 独立ロールアウトの同期再生：決勝 6 レーンは各モデルの独立物理ロールアウトを共通時間軸で同期再生（レーン間物理干渉なし）。",
                "2. 公平なシード選定：batch_seed=47000, batch_size=100, env_idx=12, common_seed=47012 は両決勝モデル完走の最初の共通初期条件（勝者・タイム差選別なし）。",
                "3. 接触判定の前提：多リンク幾何学的代理判定（multi_proxy_geometry_v3, solver_contact_verified=false）。実機・全リンク接触ソルバ検証は未実施。",
                "4. Router の適用範囲：状態依存 Router R1-A（59.75%→64.00%, 400 ep holdout）は 3 台混合ベンチマークでの検証成果であり、110m 決勝および X110-A/B では R0.3_cruise を使用。",
                "5. 110m 完走率の母集団条件：X110-A の完走率 18.0% (36/200) は規則的交互コースでの評価値であり、不規則決勝コースの母集団完走率は未測定。",
            ],
            max_units=106,
            fontsize=7.7,
            line_h=1.58,
            item_gap=0.20,
        )

        y -= 0.4
        y = draw_h2(ax, y, "7.2 今後の課題（Limitations & Future Work）")
        draw_bullets(
            ax,
            y,
            [
                "110m 完走率のさらなる向上：Jump-L の学習拡張と長距離巡航中の横ドリフト抑制により、赤バー到達条件付き成功率（現在 62〜79%）を 90% 超へ引き上げる。",
                "長距離対応の学習型 Router（R1-B）：3 台混合で評価した反実仮想教師あり Router R1-A を R0.3_cruise と統合し、長距離 10 台の不規則間隔でも最適復帰タイミングを選択可能にする。",
                "ソルバ接触検証と Sim-to-Real 転移：Genesis 全リンク接触力テンソル直接検証とドメインランダマイゼーション（摩擦・質量・遅延）による実機 Unitree Go2 への転移検証。",
            ],
            max_units=106,
            fontsize=7.8,
            line_h=1.60,
            item_gap=0.20,
        )
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Generated {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")


if __name__ == "__main__":
    build_pdf()
