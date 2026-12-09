"""Step 2 learning curves: loss on the step-1 evaluation positions for several last-shot runs.

python scripts/plot_last_shot_runs.py runs/last_shot/ls_A_scratch runs/last_shot/ls_B_init_v3 ... --out fig.png
Left: evaluation loss (step-1 best - greedy policy's expected score; lower is better) with the
step-1 references (heuristic, bear_v3). Right: fraction of evaluation shots that are draws
stopping short of the house.
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
LABELS = {"ls_A_scratch": "A 初期状態から", "ls_B_init_v3": "B v3 から続けて", "ls_C_small_std": "C ぶれ小さめ", "ls_A_1500": "A (1500 回まで)"}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel("更新回数 (1 回 = 4096 投)", fontsize=9, color=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ref = None
    for c, run in zip(COLORS, a.runs):
        name = os.path.basename(os.path.normpath(run))
        rows = [r for r in csv.DictReader(open(os.path.join(run, "metrics.csv"))) if r["eval_loss"]]
        it = [int(r["iter"]) for r in rows]
        lab = LABELS.get(name, name)
        for ax, key in ((axs[0], "eval_loss"), (axs[1], "eval_draw_short")):
            y = [float(r[key]) for r in rows]
            ax.plot(it, y, color=c, linewidth=2, marker="o", markersize=3, label=lab)
            ax.annotate(lab, (it[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
        ref = ref or json.load(open(os.path.join(run, "config.json"))).get("step1_losses")
    if ref:
        for key, lab in (("heuristic", "ルールベース"), ("bear_v3", "v3 (16 投で学習)")):
            if key in ref:
                axs[0].axhline(ref[key], color=GRAY, linewidth=1, linestyle="--")
                axs[0].annotate(f"{lab} {ref[key]:.2f}", (0, ref[key]), xytext=(2, 3), textcoords="offset points",
                                fontsize=8, color=INK2)
    style(axs[0], "最後の 1 投の損失 (評価 1000 局面, 小さいほど良い, 最善 = 0)")
    style(axs[1], "ハウスに残らないドローの割合 (評価)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axs:
        ax.set_xlim(0, max(ax.get_xlim()[1], 330) * 1.08)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
