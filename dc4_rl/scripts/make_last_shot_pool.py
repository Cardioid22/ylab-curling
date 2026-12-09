"""Positions just before the last shot of an end (shot index 15, the hammer team to throw), for step 2.

python scripts/make_last_shot_pool.py --pairs "ppo:runs/ppo/bear_v3/final.pt:sample|heuristic;heuristic|heuristic" \
    --ends 20000 --seed 100 --out runs/pool/last_shot_train.npz

--pairs: "A|B" pairs separated by ";" (policy names as in dcrl.policies.make). Each pair plays --ends
ends, A has the hammer in even ends. Seeds must differ from the evaluation positions of step 1
(scripts/last_shot_regret.py, seed 11) so the evaluation boards are not in the training pool.
Output npz: pos (N,16,2), present (N,16), hammer (N,), pair (N,), and the pair names.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import policies, rules  # noqa: E402
from dcrl.env import EndEnv  # noqa: E402

LAST = rules.SHOTS_PER_END - 1


def play(args):
    a_name, b_name, rule, seed, k = args
    rng = np.random.default_rng([seed, k, 1])
    env = EndEnv(seed=int(np.random.default_rng([seed, k, 2]).integers(2**31)))
    pol = {0: policies.make(a_name), 1: policies.make(b_name)}
    hammer = 0 if k % 2 == 0 else 1
    st = env.reset(rules.EndSetup(hammer=hammer, rule=rule))
    while st.shot < LAST:
        action, _ = pol[st.to_move](st, rng)
        st, _, _ = env.step(*action.velocity())
    return st.pos.copy(), st.present.copy(), hammer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ends", type=int, default=10000, help="ends per pair")
    ap.add_argument("--rule", default="fgz")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pairs = [p.split("|") for p in a.pairs.split(";") if p.strip()]
    t0 = time.time()
    P, PR, H, PAIR = [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for pi, (pa, pb) in enumerate(pairs):
            jobs = [(pa, pb, a.rule, a.seed + 1000 * pi, k) for k in range(a.ends)]
            for pos, pr, h in ex.map(play, jobs, chunksize=16):
                P.append(pos); PR.append(pr); H.append(h); PAIR.append(pi)
            print(f"pair {pi} {pa} | {pb}: {a.ends} ends ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, pos=np.stack(P).astype(np.float32), present=np.stack(PR), hammer=np.array(H, np.int8),
                        pair=np.array(PAIR, np.int16), pair_names=np.array([f"{x}|{y}" for x, y in pairs]),
                        seed=a.seed)
    print(f"{len(P)} positions -> {a.out}")


if __name__ == "__main__":
    main()
