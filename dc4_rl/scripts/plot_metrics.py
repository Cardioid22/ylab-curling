"""Learning curves of a PPO run: python scripts/plot_metrics.py runs/ppo/<name> [--out fig.png]

Small multiples sharing the x axis (updates, with the cumulative number of ends on top):
evaluation vs baselines (mean end score, 95% band), discrete entropy, continuous std,
clip fraction and approximate KL (with the warning thresholds), explained variance of the value net.
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"


def load(run):
    rows = list(csv.DictReader(open(os.path.join(run, "metrics.csv"), encoding="utf-8")))
    num = lambda k: np.array([float(r[k]) if r.get(k, "") != "" else np.nan for r in rows])
    cfg = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
    return rows, num, cfg


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows, num, cfg = load(a.run)
    it = num("iter")
    ends_per_iter = cfg.get("ends_per_iter", 1)
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]

    fig, axs = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    fig.patch.set_facecolor("white")

    ax = axs[0, 0]
    for key, color, label in (("eval_random", ORANGE, "対ランダム"), ("eval_heuristic", BLUE, "対手作り")):
        y, h = num(key), num(key + "_ci")
        m = ~np.isnan(y)
        ax.fill_between(it[m], (y - h)[m], (y + h)[m], color=color, alpha=0.15, linewidth=0)
        ax.plot(it[m], y[m], color=color, linewidth=2, marker="o", markersize=3, label=label)
        ax.annotate(label, (it[m][-1], y[m][-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax, "評価: エンドの平均得点 (95% 区間, 貪欲な手)")

    ax = axs[0, 1]
    ax.plot(it, num("entropy"), color=BLUE, linewidth=2)
    style(ax, "離散の選択のエントロピー (最大 log 324 = 5.78)")

    ax = axs[1, 0]
    ax.plot(it, num("std_mean"), color=BLUE, linewidth=2)
    style(ax, "連続値の標準偏差 (4 次元の平均)")

    ax = axs[1, 1]
    ax.plot(it, num("explained_var"), color=BLUE, linewidth=2)
    style(ax, "価値ネットの説明率 (explained variance)")

    for ax, key, thr, title in ((axs[2, 0], "clipfrac", cfg.get("warn_clipfrac"), "クリップされた割合 (clipfrac)"),
                                (axs[2, 1], "approx_kl", cfg.get("warn_kl"), "新旧の方策の差 (KL の近似)")):
        ax.plot(it, num(key), color=BLUE, linewidth=2)
        if thr is not None:
            ax.axhline(thr, color=GRAY, linewidth=1, linestyle="--")
            ax.annotate(f"警告の閾値 {thr}", (it[0], thr), xytext=(2, 3), textcoords="offset points",
                        fontsize=8, color=INK2)
        warn = np.array([bool(r.get("warning")) for r in rows])
        if warn.any():
            ax.plot(it[warn], num(key)[warn], linestyle="none", marker="o", markersize=3,
                    markerfacecolor="white", markeredgecolor=ORANGE, label="警告が出た回")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax, title)
        ax.set_xlabel("更新回数", fontsize=9, color=INK2)

    for ax in axs[0]:
        top = ax.secondary_xaxis("top", functions=(lambda x: x * ends_per_iter / 1000, lambda e: e * 1000 / ends_per_iter))
        top.set_xlabel(r"累計エンド数 [$\times 10^3$]", fontsize=8, color=INK2)
        top.tick_params(colors=INK2, labelsize=8)
    fig.suptitle(f"{os.path.basename(os.path.normpath(a.run))}  (1 回の更新 = {ends_per_iter} エンド, commit {str(cfg.get('git_commit'))[:7]})",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = a.out or os.path.join(a.run, "learning_curves.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
