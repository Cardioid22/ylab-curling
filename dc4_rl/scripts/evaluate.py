"""Fixed evaluation protocol: policy A vs policy B over single ends, or over full games (--games).

Games (--games N): 10 ends + extra ends as on the DC4 server (src/routers/match.py): the team that
scores throws first in the next end (the other team gets the hammer); after a blank end the hammer
stays; team1 has the hammer in the first end; tied after 10 ends -> extra ends until someone scores
(capped at --max-extra, then a draw). A plays team0 in even games and team1 in odd games.
Reported from A's view: win / draw / loss rates (win rate with a 95% interval), mean final score
difference. The policies get no game context (score, ends left) yet.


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


def play_game(args):
    a_name, b_name, rule, seed, g, keep_log, n_ends, max_extra = args
    rng = np.random.default_rng([seed, g, 3])
    env = EndEnv(seed=int(np.random.default_rng([seed, g, 4]).integers(2**31)), record_every=100 if keep_log else 0)
    a_team = 0 if g % 2 == 0 else 1
    pol = {a_team: policies.make(a_name), 1 - a_team: policies.make(b_name)}
    hammer, total, ends = 1, [0, 0], []
    e = 0
    while True:
        if e >= n_ends and total[0] != total[1]:
            break
        if e >= n_ends + max_extra:
            break
        st = env.reset(rules.EndSetup(hammer=hammer, rule=rule))
        shots, r = [], None
        while not st.done:
            shot = st.shot
            action, info = pol[st.to_move](st, rng)
            st, r, inf = env.step(*action.velocity())
            if keep_log:
                bp, bpr = inf["before"]
                shots.append((shot, inf["team"], inf["slot"], inf["intended"], inf["actual"], inf["foul"],
                              bp, bpr, st.pos.copy(), st.present.copy(), inf["trajectory"],
                              {**info, **action.as_dict(), "policy": pol[inf["team"]].name}))
        pts = [max(int(r[0]), 0), max(int(r[1]), 0)]
        ends.append({"end": e, "hammer": hammer, "score": pts, "shots": shots})
        total[0] += pts[0]; total[1] += pts[1]
        if pts[0] > 0:
            hammer = 1
        elif pts[1] > 0:
            hammer = 0
        e += 1
        if e > n_ends and (pts[0] or pts[1]):
            break
    diff_a = (total[0] - total[1]) * (1 if a_team == 0 else -1)
    return {"g": g, "a_team": a_team, "total": total, "diff_a": diff_a, "n_ends": len(ends),
            "ends": ends if keep_log else None}


def safe_name(text):
    """File-name friendly form of a policy spec such as ppo:runs/ppo/x/final.pt."""
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text.replace("ppo:", "ppo-"))


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def run_games(a):
    t0 = time.time()
    jobs = [(a.a, a.b, a.rule, a.seed, g, g < a.logs, a.n_ends, a.max_extra) for g in range(a.games)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(play_game, jobs, chunksize=2))
    res.sort(key=lambda r: r["g"])
    d = np.array([r["diff_a"] for r in res], float)
    win, draw = int((d > 0).sum()), int((d == 0).sum())
    lo, hi = wilson(win + 0.5 * draw, len(d))
    m, h = ci95(d)
    out = {"mode": "game", "a": a.a, "b": a.b, "rule": a.rule, "seed": a.seed, "games": a.games,
           "win_rate": round(win / len(d), 4), "draw_rate": round(draw / len(d), 4),
           "loss_rate": round(float((d < 0).mean()), 4),
           "points_rate": round((win + 0.5 * draw) / len(d), 4), "points_rate_ci95": [round(lo, 4), round(hi, 4)],
           "score_diff_mean": round(m, 3), "score_diff_ci95": round(h, 3),
           "extra_end_games": int(sum(r["n_ends"] > a.n_ends for r in res)),
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    name = safe_name(f"game_{a.a}_vs_{a.b}_{a.rule}_s{a.seed}")
    with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump({**out, "diff_a": d.tolist()}, f, ensure_ascii=False, indent=1)
    for r in res[:a.logs]:
        teams = (a.a, a.b) if r["a_team"] == 0 else (a.b, a.a)
        log = GameLog(teams=teams, rule=a.rule, note=f"evaluate.py --games, game {r['g']}, seed {a.seed}")
        for en in r["ends"]:
            log.begin_end(en["end"], en["hammer"])
            for s_ in en["shots"]:
                log.add_shot(*s_)
            log.finish_end(en["score"])
        log.save(os.path.join(a.out, f"{name}_g{r['g']}.json"))
    print(json.dumps(out, ensure_ascii=False, indent=1))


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
    ap.add_argument("--games", type=int, default=0, help="play this many full games instead of single ends")
    ap.add_argument("--n-ends", type=int, default=10)
    ap.add_argument("--max-extra", type=int, default=4)
    a = ap.parse_args()
    if a.games:
        return run_games(a)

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
    name = safe_name(f"{a.a}_vs_{a.b}_{a.rule}_s{a.seed}")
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
