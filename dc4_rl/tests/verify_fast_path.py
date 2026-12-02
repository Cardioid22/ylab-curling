"""Fast path vs plain official simulator: results must be bit-identical.

python tests/verify_fast_path.py --n 3000
Random boards (0..14 stones), draws / guards / hits with random spin and |omega|,
compares final positions, presence, step counts and recorded trajectories, and reports the speed-up.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl.env import dcsim  # noqa: E402
from tests.verify_server_sim import _random_board  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--traj-every", type=int, default=7, help="check trajectories on every k-th case")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cases = []
    while len(cases) < a.n:
        shot = int(rng.integers(16)); team = int(rng.integers(2)); thrown = team * 8 + shot // 2
        pos, present = _random_board(rng, int(rng.integers(0, 15)), thrown)
        live = np.flatnonzero(present)
        kind = rng.random()
        if len(live) and kind < 0.45:
            tx, ty = pos[rng.choice(live)]; speed = float(rng.uniform(0.3, 3.8))
        elif kind < 0.55:   # wide / long shots that leave the sheet
            tx, ty = rng.uniform(-2.6, 2.6), rng.uniform(39.5, 41.5); speed = float(rng.uniform(0, 2))
        else:
            tx, ty = rng.uniform(-1.8, 1.8), rng.uniform(32.5, 40.0); speed = 0.0
        try:
            vx, vy, w = dcsim.calculate_shot(float(tx), float(ty), speed, bool(rng.integers(2)))
        except Exception:
            continue
        w = math.copysign(rng.uniform(math.pi / 6, math.pi / 2), w)
        cases.append((pos.astype(np.float32), present, thrown, vx, vy, w))

    t_fast = t_slow = 0.0
    bad = []
    for k, (pos, present, thrown, vx, vy, w) in enumerate(cases):
        rec = 100 if k % a.traj_every == 0 else 0
        t = time.perf_counter(); f = dcsim.simulate(pos, present, thrown, vx, vy, w, 0.001, rec, True); t_fast += time.perf_counter() - t
        t = time.perf_counter(); s = dcsim.simulate(pos, present, thrown, vx, vy, w, 0.001, rec, False); t_slow += time.perf_counter() - t
        same = (np.array_equal(f[0], s[0]) and np.array_equal(f[1], s[1]) and f[2] == s[2]
                and (not rec or f[3] == s[3]))
        if not same:
            err = float(np.max(np.hypot(*(f[0] - s[0]).T)))
            bad.append((k, err, bool(np.array_equal(f[1], s[1]))))
    n = len(cases)
    print(f"cases {n}: identical {n - len(bad)}, different {len(bad)}")
    for k, err, pres in bad[:10]:
        print(f"  case {k}: max position diff {err * 1000:.4f} mm, presence equal {pres}")
    print(f"time per shot: plain {t_slow / n * 1000:.2f} ms, fast {t_fast / n * 1000:.2f} ms, speed-up x{t_slow / t_fast:.1f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
