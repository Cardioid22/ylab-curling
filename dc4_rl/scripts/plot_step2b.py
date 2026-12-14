"""Step 2b: grid vs stone-relative actions, constant vs decaying learning rate (last-shot runs).

python scripts/plot_step2b.py --out results/step2b_actions_lr.png
Left: evaluation loss (5-point moving average of the evaluations every 20 iterations).
Right: approximate KL of each update (20-iteration moving average, log scale).
ls_A_1500 is ls_A_scratch (iterations 1-300) followed by ls_A_long (301-1500) in one metrics.csv.
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
RUNS = [  # (dir, label, color, linestyle, width)
    ("ls_A_1500", "A マス目・学習率一定", BLUE, "-", 2),
    ("ls_A_anneal", "A マス目・学習率を下げる", BLUE, "--", 2),
    ("ls_S_stone", "S 石を狙う・学習率一定", ORANGE, "-", 2),
    ("ls_S_anneal", "S 石を狙う・学習率を下げる", ORANGE, "--", 2),
    ("ls_S_seed1", "S 石を狙う・学習率一定 (別の乱数)", ORANGE, ":", 2),
]


def smooth(y, k):
    h = k // 2
    return [sum(y[max(0, i - h):i + h + 1]) / len(y[max(0, i - h):i + h + 1]) for i in range(len(y))]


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
    ap.add_argument("--root", default="runs/last_shot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for d, lab, c, ls, w in RUNS:
        rows = list(csv.DictReader(open(f"{a.root}/{d}/metrics.csv")))
        ev = [r for r in rows if r["eval_loss"]]
        axs[0].plot([int(r["iter"]) for r in ev], smooth([float(r["eval_loss"]) for r in ev], 5),
                    color=c, linestyle=ls, linewidth=w, label=lab)
        axs[1].plot([int(r["iter"]) for r in rows], smooth([max(float(r["approx_kl"]), 1e-5) for r in rows], 20),
                    color=c, linestyle=ls, linewidth=w, label=lab)
    ref = json.load(open(f"{a.root}/ls_S_stone/config.json"))["step1_losses"]
    axs[0].axhline(ref["heuristic"], color=GRAY, linewidth=1, linestyle="--")
    axs[0].annotate(f"ルールベース {ref['heuristic']:.2f}", (1500, ref["heuristic"]), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=INK2, ha="right")
    style(axs[0], "最後の 1 投の損失 (評価 1000 局面, 5 点移動平均, 小さいほど良い)")
    style(axs[1], "1 回の更新での方策の変化 (KL, 20 回移動平均)")
    axs[1].set_yscale("log")
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
