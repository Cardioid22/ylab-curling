"""Example boards from scripts/last_shot_regret.py: where a policy loses the most at the last shot.

python scripts/plot_last_shot_examples.py runs/analysis/last_shot/<name> --policy bear_v3 --top 6 [--hammer 0]

One row per position: before the last shot | after the best shot | after the policy's shot.
The two "after" boards are the shot without execution noise; titles give the expected end score
(noise included) of each shot from the shooter's view. The shooter's stones are red.
"""
import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import rules  # noqa: E402
from dcrl.actions import Action  # noqa: E402
from dcrl.env import dcsim  # noqa: E402

RED, YELLOW, INK, GRAY = "#ec4647", "#f2a600", "#191919", "#8a8a8a"


def board(ax, pos, present, shooter_team, title, moved=None):
    for r, c in ((1.829, "#cce3fd"), (1.219, "#ffffff"), (0.610, "#f6c9c9"), (0.152, "#ffffff")):
        ax.add_patch(plt.Circle((0, rules.TEE_Y), r, color=c, zorder=0))
    ax.add_patch(plt.Circle((0, rules.TEE_Y), 1.829, fill=False, color="#9dc8f7", lw=0.8))
    ax.axhline(rules.TEE_Y, color="#d0d0d0", lw=0.6)
    ax.axvline(0, color="#d0d0d0", lw=0.6)
    for i in np.flatnonzero(present):
        c = RED if i // 8 == shooter_team else YELLOW
        ax.add_patch(plt.Circle(pos[i], rules.STONE_RADIUS, color=c, ec=INK if moved is not None and i == moved else "white",
                                lw=1.5 if moved is not None and i == moved else 0.8, zorder=3))
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(35.6, 41.3)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d0d0d0")
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--policy", default="bear_v3")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--hammer", type=int, choices=[0, 1], help="only positions where this team has the hammer")
    ap.add_argument("--policies", default="heuristic,bear_v1,bear_v2,bear_v3",
                    help="order of the policies in positions.npz shots (as given to last_shot_regret.py)")
    ap.add_argument("--out")
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    z = np.load(os.path.join(a.run, "positions.npz"))
    rows = list(csv.DictReader(open(os.path.join(a.run, "positions.csv"), encoding="utf-8")))
    pi = a.policies.split(",").index(a.policy)
    idx = [i for i, r in enumerate(rows) if a.hammer is None or int(r["hammer"]) == a.hammer]
    idx.sort(key=lambda i: -float(rows[i][f"{a.policy}_loss"]))
    idx = idx[: a.top]
    fig, axs = plt.subplots(len(idx), 3, figsize=(9, 3.1 * len(idx)))
    axs = np.atleast_2d(axs)
    for row, i in enumerate(idx):
        r = rows[i]
        pos, pr, h = z["pos"][i], z["present"][i], int(z["hammer"][i])
        sh = rules.slot(h, 7)
        # the best shot's spin is not stored; take the spin whose noiseless result scores higher
        cands = [Action(ccw, float(r["best_tx"]), float(r["best_ty"]), float(r["best_speed"])).velocity()
                 for ccw in (False, True)] if r["best_kind"] != "policy" else []
        outs = [dcsim.simulate(pos, pr, sh, *c) for c in cands]
        def sc(o):
            t, p = rules.score_end(np.asarray(o[0]), np.asarray(o[1]))
            return 0 if t is None else (p if t == h else -p)
        ob = max(outs, key=sc) if outs else None
        op = dcsim.simulate(pos, pr, sh, *[float(x) for x in z["shots"][i][pi]])
        before = int(r["before"])
        board(axs[row, 0], pos, pr, h, f"最後の1投の前 (今 {before:+d})")
        if ob is not None:
            board(axs[row, 1], np.asarray(ob[0]), np.asarray(ob[1]), h,
                  f"最善 ({r['best_kind']}): 期待 {float(r['best']):+.2f}", moved=sh)
        board(axs[row, 2], np.asarray(op[0]), np.asarray(op[1]), h,
              f"{a.policy} ({r[f'{a.policy}_kind']}): 期待 {float(r[f'{a.policy}_value']):+.2f}", moved=sh)
    fig.suptitle(f"最後の1投で {a.policy} が多く失点した局面 (赤 = 投げる側, 黒枠 = 投げた石, ぶれなしで描画)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    out = a.out or os.path.join(a.run, f"examples_{a.policy}.png")
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
