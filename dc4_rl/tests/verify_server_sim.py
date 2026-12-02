"""Compare dc4_rl (dcsim + dcrl.rules) with the DC4 server simulator (simulator.so).

1) python tests/verify_server_sim.py make  --n 2000 --out runs/verify   (Windows/Linux with dcsim)
2) python tests/verify_server_sim.py server --dir runs/verify             (inside the DC4 server image,
                                                                           PYTHONPATH = server root)
3) python tests/verify_server_sim.py compare --dir runs/verify

Each case: random board (0..14 stones in play), random delivery index 0..15, random lead team,
draw or hit computed with the official CalculateShot, random spin direction and |omega| in [pi/6, pi/2],
rule = free guard zone (0) or no-tick (1). No execution noise: both sides get the same velocity.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

STONE_R = 0.145
HOG_Y = 32.004
TEE_Y = 38.405


def _random_board(rng, n_stones, shooter_slot):
    pos = np.zeros((16, 2), np.float64)
    present = np.zeros(16, bool)
    free = [i for i in range(16) if i != shooter_slot]
    rng.shuffle(free)
    placed = []
    for i in free[:n_stones]:
        for _ in range(200):
            x = rng.uniform(-2.375 + STONE_R + 0.01, 2.375 - STONE_R - 0.01)
            y = rng.uniform(HOG_Y + STONE_R + 0.05, 40.234 + STONE_R - 0.01)
            if rng.random() < 0.6:   # crowd the house and the guard zone
                x = rng.normal(0, 0.8)
                y = rng.normal(37.5, 1.5)
                if not (-2.2 < x < 2.2 and HOG_Y + STONE_R + 0.05 < y < 40.3):
                    continue
            if all(math.hypot(x - px, y - py) > 2 * STONE_R + 0.005 for px, py in placed):
                pos[i] = (x, y); present[i] = True; placed.append((x, y))
                break
    return pos, present


def make(args):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from dcrl import rules
    from dcrl.env import dcsim
    rng = np.random.default_rng(args.seed)
    cases = {k: [] for k in ("pos", "present", "shot", "team", "lead", "rule", "v", "our_pos", "our_present", "our_foul")}
    for _ in range(args.n):
        shot = int(rng.integers(16)); lead = int(rng.integers(2))
        team = lead if shot % 2 == 0 else 1 - lead
        thrown = team * 8 + shot // 2
        pos, present = _random_board(rng, int(rng.integers(0, 15)), thrown)
        ccw = bool(rng.integers(2))
        live = np.flatnonzero(present)
        if len(live) and rng.random() < 0.5:   # hit a stone
            tx, ty = pos[rng.choice(live)]
            speed = float(rng.uniform(0.5, 3.5))
        else:                                   # draw / guard
            tx, ty = rng.uniform(-1.8, 1.8), rng.uniform(33.0, 40.0)
            speed = 0.0
        try:
            vx, vy, w = dcsim.calculate_shot(float(tx), float(ty), speed, ccw)
        except Exception:
            continue
        w = math.copysign(rng.uniform(math.pi / 6, math.pi / 2), w)
        rule = int(rng.integers(2))
        out_pos, out_present, _ = dcsim.simulate(pos.astype(np.float32), present, thrown, vx, vy, w)
        setup = rules.EndSetup(hammer=1 - lead, rule="fgz" if rule == 0 else "no_tick")
        foul = rules.rule_foul(setup, shot, team, pos, present, out_pos, out_present)
        if foul:
            out_pos, out_present = pos.astype(np.float32), present.copy()
        for k, v in (("pos", pos), ("present", present), ("shot", shot), ("team", team), ("lead", lead),
                     ("rule", rule), ("v", (vx, vy, w)), ("our_pos", out_pos), ("our_present", out_present),
                     ("our_foul", foul)):
            cases[k].append(v)
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "cases.npz"), **{k: np.array(v) for k, v in cases.items()})
    print("cases:", len(cases["shot"]))


def server(args):
    from src.simulator import StoneSimulator   # DC4 server
    d = dict(np.load(os.path.join(args.dir, "cases.npz")))   # materialise once (npz reads lazily)
    sim = StoneSimulator()
    out_pos = []
    n = len(d["shot"])
    lo, hi = args.start, (n if args.stop < 0 else min(args.stop, n))
    import time
    t0 = time.time()
    for i in range(lo, hi):
        if (i - lo) % 500 == 0:
            print(f"  {i - lo}/{hi - lo}  {time.time() - t0:.0f}s", flush=True)
        flat = np.where(d["present"][i][:, None], d["pos"][i], 0.0).reshape(-1).astype(np.float64)
        vx, vy, w = (float(x) for x in d["v"][i])
        shot = int(d["shot"][i])
        res, _ = sim.simulator(flat, shot, vx, vy, w, int(d["team"][i]), shot // 2, int(d["rule"][i]))
        out_pos.append(np.asarray(res).reshape(16, 2))
    name = "server.npz" if (lo, hi) == (0, n) else f"server_{lo}_{hi}.npz"
    np.savez(os.path.join(args.dir, name), pos=np.array(out_pos))
    print("server cases:", len(out_pos), "->", name)


def merge(args):
    import glob
    parts = sorted(glob.glob(os.path.join(args.dir, "server_*_*.npz")), key=lambda p: int(p.split("_")[-2]))
    pos = np.concatenate([np.load(p)["pos"] for p in parts])
    np.savez(os.path.join(args.dir, "server.npz"), pos=pos)
    print("merged", [os.path.basename(p) for p in parts], "->", len(pos))


def compare(args):
    d = dict(np.load(os.path.join(args.dir, "cases.npz")))
    s = np.load(os.path.join(args.dir, "server.npz"))["pos"]
    s_present = np.any(s != 0.0, axis=2)
    n = len(d["shot"])
    pres_mismatch = np.any(s_present != d["our_present"], axis=1)
    err = np.where(s_present & d["our_present"], np.hypot(*(s - d["our_pos"]).transpose(2, 0, 1)), 0.0).max(axis=1)
    # did the server restore the board (foul)?
    restored = np.all(np.isclose(np.where(d["present"][:, :, None], d["pos"], 0.0), s, atol=1e-6), axis=(1, 2))
    print(f"cases {n}")
    print(f"presence mismatch: {pres_mismatch.sum()}  ({pres_mismatch.mean():.2%})")
    print(f"max position error over matched stones: median {np.median(err)*1000:.3f} mm, "
          f"p99 {np.quantile(err, .99)*1000:.3f} mm, max {err.max()*1000:.3f} mm")
    for rule in (0, 1):
        for shot in range(8):
            m = (d["rule"] == rule) & (d["shot"] == shot)
            if m.sum() == 0:
                continue
            print(f"rule {rule} shot {shot}: n={m.sum():4d} our_foul={d['our_foul'][m].sum():3d} "
                  f"server_restored={restored[m].sum():3d} mismatch={pres_mismatch[m].sum():3d}")
    bad = np.flatnonzero(pres_mismatch | (err > args.tol))
    print("cases over tolerance:", len(bad), "first:", bad[:20].tolist())
    for i in bad[:5]:
        print(f"  case {i}: shot {d['shot'][i]} team {d['team'][i]} rule {d['rule'][i]} our_foul {d['our_foul'][i]} "
              f"server_restored {restored[i]} err {err[i]*1000:.2f} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "server", "merge", "compare"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=-1)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/verify")
    ap.add_argument("--dir", default="runs/verify")
    ap.add_argument("--tol", type=float, default=0.001)
    args = ap.parse_args()
    {"make": make, "server": server, "merge": merge, "compare": compare}[args.mode](args)
