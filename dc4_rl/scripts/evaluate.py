"""Fixed evaluation protocol: policy A vs policy B over single ends.

python scripts/evaluate.py --a heuristic --b random --ends 1000 --rule fgz --seed 0 [--logs 3] [--workers 8]

- End k uses seed (seed, k); A has the hammer in even ends and B in odd ends (half each).
- Reported from A's view: mean end score with a 95% confidence interval (normal approximation,
  overall and by hammer), and the rates of scoring / blank / conceding.
- Results go to runs/eval/<a>_vs_<b>_<rule>_s<seed>.json; --logs N also saves the first N ends
  as a viewer log (scripts/view.py).
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import policies, rules  # noqa: E402
from dcrl.env import EndEnv  # noqa: E402
from dcrl.gamelog import GameLog  # noqa: E402


def play_end(args):
    a_name, b_name, rule, seed, k, keep_log = args
    rng = np.random.default_rng([seed, k, 1])
    env = EndEnv(seed=int(np.random.default_rng([seed, k, 2]).integers(2**31)), record_every=100 if keep_log else 0)
    pol = {0: policies.make(a_name), 1: policies.make(b_name)}   # A plays team 0
    hammer = 0 if k % 2 == 0 else 1
    st = env.reset(rules.EndSetup(hammer=hammer, rule=rule))
    shots, r, fouls = [], None, 0
    while not st.done:
        shot = st.shot
        action, info = pol[st.to_move](st, rng)
        st, r, inf = env.step(*action.velocity())
        fouls += int(inf["foul"])
        if keep_log:
            bp, bpr = inf["before"]
            shots.append((shot, inf["team"], inf["slot"], inf["intended"], inf["actual"], inf["foul"],
                          bp, bpr, st.pos.copy(), st.present.copy(), inf["trajectory"],
                          {**info, **action.as_dict(), "policy": pol[inf["team"]].name}))
    return {"k": k, "a_hammer": hammer == 0, "score_a": float(r[0]), "fouls": fouls, "shots": shots}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))


def summarize(scores):
    s = np.asarray(scores, float)
    m, h = ci95(s)
    return {"n": int(len(s)), "mean": round(m, 4), "ci95": round(h, 4),
            "score_rate": round(float((s > 0).mean()), 4), "blank_rate": round(float((s == 0).mean()), 4),
            "concede_rate": round(float((s < 0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="heuristic")
    ap.add_argument("--b", default="random")
    ap.add_argument("--ends", type=int, default=1000)
    ap.add_argument("--rule", default="fgz", choices=["fgz", "no_tick"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="runs/eval")
    a = ap.parse_args()

    t0 = time.time()
    jobs = [(a.a, a.b, a.rule, a.seed, k, k < a.logs) for k in range(a.ends)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(play_end, jobs, chunksize=8))
    res.sort(key=lambda r: r["k"])
    sc = [r["score_a"] for r in res]
    out = {"a": a.a, "b": a.b, "rule": a.rule, "seed": a.seed, "ends": a.ends,
           "all": summarize(sc),
           "a_with_hammer": summarize([r["score_a"] for r in res if r["a_hammer"]]),
           "a_without_hammer": summarize([r["score_a"] for r in res if not r["a_hammer"]]),
           "fouls_per_end": round(float(np.mean([r["fouls"] for r in res])), 4),
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.a}_vs_{a.b}_{a.rule}_s{a.seed}"
    with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump({**out, "scores_a": sc}, f, ensure_ascii=False, indent=1)
    if a.logs:
        log = GameLog(teams=(a.a, a.b), rule=a.rule, note=f"evaluate.py seed {a.seed}, each end independent")
        for r in res[:a.logs]:
            log.begin_end(r["k"], 0 if r["a_hammer"] else 1)
            for s in r["shots"]:
                log.add_shot(*s)
            log.finish_end([max(r["score_a"], 0), max(-r["score_a"], 0)])
        log.save(os.path.join(a.out, name + "_game.json"))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
