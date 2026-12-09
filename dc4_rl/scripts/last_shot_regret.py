"""Step 1 of the narrowed study: points lost at the LAST shot of an end (2026-12, supervisor comments).

The hammer team's last shot (shot index 15) ends the end: no reply follows, so the best expected
score can be found by brute force. For each collected position we report, from the shooter's view:
  best      : expected end score of the best candidate shot (execution noise included)
  <policy>  : expected end score of the shot that policy chooses in the same position
  loss      : best - <policy>  (points lost by that policy's last-shot decision)
and the value net's prediction V(s) of each PPO model, to compare with the computed values.

Positions: play ends A vs B (A has the hammer in even ends) and stop before shot 15.

Candidates (both spins, |omega| = pi/2):
  draws : target grid x in [-2, 2], y in [36.4, 40.2] (house front edge and beyond), step 0.2 m
  hits  : each stone in play, aimed at its centre and +-0.07 / +-0.14 m sideways,
          passing speed 0.5 / 1.0 / 2.0 / 3.0 / 3.8 m/s
  plus the shots of every evaluated policy.
Evaluation (common random numbers within a stage):
  stage 1: every candidate, n1 noise samples -> keep the top k
  stage 2: top k + policy shots, n2 samples   -> best candidate
  stage 3: best + policy shots, n3 FRESH samples -> the reported values (no selection bias;
           "best" is the best candidate found, so the true optimum is at least this good and
           the reported loss is a lower bound of the true loss)

python scripts/last_shot_regret.py --a ppo:runs/ppo/bear_v3/final.pt --b heuristic --ends 1000 \
    --policies heuristic,ppo:runs/ppo/bear_v1/final.pt,ppo:runs/ppo/bear_v2/final.pt,ppo:runs/ppo/bear_v3/final.pt \
    --name v3_vs_heuristic --workers 32 --threads 4
Output: runs/analysis/last_shot/<name>/ (positions.csv, summary.json, positions.npz).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import policies, rules  # noqa: E402
from dcrl.actions import Action  # noqa: E402
from dcrl.env import EndEnv, dcsim  # noqa: E402

LAST = rules.SHOTS_PER_END - 1
HIT_SPEEDS = (0.5, 1.0, 2.0, 3.0, 3.8)
HIT_OFFSETS = (-0.14, -0.07, 0.0, 0.07, 0.14)


# ---------------------------------------------------------------- positions
def collect(args):
    """Play end k of A vs B up to the last shot. Returns the position and each policy's shot."""
    a_name, b_name, rule, seed, k, pol_names = args
    rng = np.random.default_rng([seed, k, 1])
    env = EndEnv(seed=int(np.random.default_rng([seed, k, 2]).integers(2**31)))
    pol = {0: policies.make(a_name), 1: policies.make(b_name)}
    hammer = 0 if k % 2 == 0 else 1
    st = env.reset(rules.EndSetup(hammer=hammer, rule=rule))
    while st.shot < LAST:
        action, _ = pol[st.to_move](st, rng)
        st, _, _ = env.step(*action.velocity())
    shots, kinds, values = [], [], []
    for name in pol_names:
        p = policies.make(name)
        act, info = p(st, np.random.default_rng([seed, k, 5]))
        shots.append(act.velocity())
        kinds.append("hit" if act.target_speed > 0 else "draw")
        values.append(info.get("value", float("nan")))
    return {"k": k, "hammer": hammer, "pos": st.pos.copy(), "present": st.present.copy(),
            "shots": shots, "kinds": kinds, "values": values}


# ---------------------------------------------------------------- scoring
def end_score(pos, present, team):
    """Vectorised score_end seen from `team`. pos (B,16,2), present (B,16) -> (B,)."""
    d = np.hypot(pos[..., 0], pos[..., 1] - rules.TEE_Y)
    d = np.where(present, d, np.inf)
    order = np.argsort(d, axis=1, kind="stable")
    ds = np.take_along_axis(d, order, 1)
    tm = order // 8
    ok = (ds <= rules.SCORE_DISTANCE) & (tm == tm[:, :1])
    pts = np.cumprod(ok, axis=1).sum(1)
    sign = np.where(tm[:, 0] == team, 1, -1)
    return sign * pts


def noisy(shots, eps):
    """shots (C,3), eps (n,2) of (speed, angle) noise -> (C*n, 3), candidate-major."""
    vx, vy, w = shots[:, 0:1], shots[:, 1:2], shots[:, 2:3]
    sp = np.minimum(np.hypot(vx, vy), rules.MAX_SPEED) + eps[None, :, 0]
    sp = np.maximum(sp, 0.0)
    an = np.arctan2(vy, vx) + eps[None, :, 1]
    w = np.broadcast_to(w, sp.shape)
    return np.stack([sp * np.cos(an), sp * np.sin(an), w], -1).reshape(-1, 3).astype(np.float32)


def expected(pos, present, shooter, team, shots, eps, threads):
    """Mean end score (shooter's view) of each candidate shot, averaged over the noise samples eps."""
    C, n = len(shots), len(eps)
    v = noisy(np.asarray(shots, np.float64), eps)
    B = C * n
    out_p, out_pr = dcsim.simulate_batch(np.broadcast_to(pos, (B, 16, 2)).astype(np.float32),
                                         np.broadcast_to(present, (B, 16)).copy(),
                                         np.full(B, shooter, np.int32), v, threads)
    return end_score(out_p, out_pr, team).reshape(C, n).mean(1)


_DRAWS = None


def draw_shots():
    global _DRAWS
    if _DRAWS is None:
        xs = np.round(np.arange(-2.0, 2.0001, 0.2), 3)
        ys = np.round(np.arange(36.4, 40.2001, 0.2), 3)
        sh, meta = [], []
        for ccw in (False, True):
            for x in xs:
                for y in ys:
                    sh.append(Action(ccw, float(x), float(y), 0.0).velocity())
                    meta.append(("draw", ccw, float(x), float(y), 0.0))
        _DRAWS = (sh, meta)
    return _DRAWS


def hit_shots(pos, present):
    sh, meta = [], []
    for i in np.flatnonzero(present):
        x, y = float(pos[i, 0]), float(pos[i, 1])
        if y < 32.0:
            continue
        for ccw in (False, True):
            for dx in HIT_OFFSETS:
                for s in HIT_SPEEDS:
                    sh.append(Action(ccw, x + dx, y, s).velocity())
                    meta.append(("hit", ccw, x + dx, y, s))
    return sh, meta


def analyse(args):
    p, n1, n2, n3, top, seed, threads = args
    pos, present, hammer = p["pos"], p["present"], p["hammer"]
    shooter = rules.slot(hammer, LAST // 2)
    rng = np.random.default_rng([seed, p["k"], 9])
    gen = lambda n: np.stack([rng.normal(0, rules.SPEED_STD, n), rng.normal(0, rules.ANGLE_STD, n)], 1)
    ds, dm = draw_shots()
    hs, hm = hit_shots(pos, present)
    cand, meta = ds + hs, dm + hm
    pol = [tuple(s) for s in p["shots"]]
    m1 = expected(pos, present, shooter, hammer, cand, gen(n1), threads)
    keep = list(np.argsort(-m1, kind="stable")[:top])
    s2 = [cand[i] for i in keep] + pol
    m2 = expected(pos, present, shooter, hammer, s2, gen(n2), threads)
    j = int(np.argmax(m2))
    best_shot = s2[j]
    best_meta = meta[keep[j]] if j < len(keep) else ("policy", None, None, None, None)
    m3 = expected(pos, present, shooter, hammer, [best_shot] + pol, gen(n3), threads)
    before = int(end_score(pos[None], present[None], hammer)[0])
    n_house = int(sum(present[i] and math.hypot(pos[i, 0], pos[i, 1] - rules.TEE_Y) < rules.SCORE_DISTANCE
                      for i in range(16)))
    return {"k": p["k"], "hammer": hammer, "before": before, "n_house": n_house,
            "best": float(m3[0]), "pol": [float(x) for x in m3[1:]], "best_kind": best_meta[0],
            "best_target": best_meta[2:5], "stage1_best": float(m1.max()), "n_cand": len(cand)}


# ---------------------------------------------------------------- report
def short(name):
    if name.startswith("ppo:"):
        return os.path.basename(os.path.dirname(name[4:])) or name
    return name


def summarize(rows, names, a_name, b_name):
    def stats(x):
        x = np.asarray(x, float)
        if len(x) == 0:
            return None
        h = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
        return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "ci95": round(float(h), 3)}

    out = {}
    groups = {"all": rows,
              f"hammer={short(a_name)}": [r for r in rows if r["hammer"] == 0],
              f"hammer={short(b_name)}": [r for r in rows if r["hammer"] == 1]}
    for g, rs in groups.items():
        if not rs:
            continue
        e = {"best": stats([r["best"] for r in rs])}
        for i, n in enumerate(names):
            loss = [r["best"] - r["pol"][i] for r in rs]
            e[short(n)] = {"value": stats([r["pol"][i] for r in rs]), "loss": stats(loss),
                           "loss>=0.5": round(float(np.mean(np.array(loss) >= 0.5)), 3),
                           "chose_hit": round(float(np.mean([r["kinds"][i] == "hit" for r in rs])), 3)}
        e["best_is_hit"] = round(float(np.mean([r["best_kind"] == "hit" for r in rs])), 3)
        out[g] = e
    # by the situation before the last shot (shooter's view: who is counting)
    sit = {}
    for lab, cond in (("opp_counting", lambda r: r["before"] < 0), ("blank_now", lambda r: r["before"] == 0),
                      ("own_counting", lambda r: r["before"] > 0)):
        rs = [r for r in rows if cond(r)]
        if rs:
            sit[lab] = {"n": len(rs), "best": round(float(np.mean([r["best"] for r in rs])), 3),
                        **{short(n): round(float(np.mean([r["best"] - r["pol"][i] for r in rs])), 3)
                           for i, n in enumerate(names)}}
    out["loss_by_situation"] = sit
    # value nets vs the computed values
    vn = {}
    for i, n in enumerate(names):
        v = np.array([r["values"][i] for r in rows], float)
        if np.all(np.isnan(v)):
            continue
        own = np.array([r["pol"][i] for r in rows])
        best = np.array([r["best"] for r in rows])
        vn[short(n)] = {"mae_vs_own_shot": round(float(np.abs(v - own).mean()), 3),
                        "corr_vs_own_shot": round(float(np.corrcoef(v, own)[0, 1]), 3),
                        "mae_vs_best": round(float(np.abs(v - best).mean()), 3),
                        "mean_pred": round(float(v.mean()), 3), "mean_own": round(float(own.mean()), 3)}
    out["value_net"] = vn
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="ppo:runs/ppo/bear_v3/final.pt")
    ap.add_argument("--b", default="heuristic")
    ap.add_argument("--policies", default="heuristic,ppo:runs/ppo/bear_v3/final.pt")
    ap.add_argument("--ends", type=int, default=1000)
    ap.add_argument("--rule", default="fgz")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n1", type=int, default=8)
    ap.add_argument("--n2", type=int, default=64)
    ap.add_argument("--n3", type=int, default=256)
    ap.add_argument("--top", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=1, help="simulator threads per worker")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="runs/analysis/last_shot")
    a = ap.parse_args()
    names = [x.strip() for x in a.policies.split(",") if x.strip()]
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        pos = list(ex.map(collect, [(a.a, a.b, a.rule, a.seed, k, names) for k in range(a.ends)], chunksize=4))
        t1 = time.time()
        print(f"collected {len(pos)} positions in {t1 - t0:.0f} s", flush=True)
        res = list(ex.map(analyse, [(p, a.n1, a.n2, a.n3, a.top, a.seed, a.threads) for p in pos], chunksize=1))
    print(f"analysed in {time.time() - t1:.0f} s", flush=True)
    rows = []
    for p, r in zip(pos, res):
        rows.append({**r, "kinds": p["kinds"], "values": p["values"]})
    np.savez_compressed(os.path.join(out, "positions.npz"), pos=np.stack([p["pos"] for p in pos]),
                        present=np.stack([p["present"] for p in pos]), hammer=np.array([p["hammer"] for p in pos]),
                        shots=np.array([p["shots"] for p in pos], np.float32), k=np.array([p["k"] for p in pos]))
    with open(os.path.join(out, "positions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "hammer", "before", "n_house", "best", "best_kind", "best_tx", "best_ty", "best_speed"]
                   + [f"{short(n)}_{c}" for n in names for c in ("value", "loss", "kind", "vpred")])
        for r in rows:
            w.writerow([r["k"], r["hammer"], r["before"], r["n_house"], round(r["best"], 4), r["best_kind"],
                        *[None if x is None else round(x, 3) for x in r["best_target"]]]
                       + [x for i in range(len(names)) for x in
                          (round(r["pol"][i], 4), round(r["best"] - r["pol"][i], 4), r["kinds"][i],
                           None if np.isnan(r["values"][i]) else round(r["values"][i], 4))])
    summ = {"config": {**vars(a), "seconds": round(time.time() - t0, 1)},
            "positions_from": f"{short(a.a)} (team0, hammer in even ends) vs {short(a.b)}",
            **summarize(rows, names, a.a, a.b)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
