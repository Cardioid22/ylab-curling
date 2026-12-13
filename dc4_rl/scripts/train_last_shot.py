"""Step 2: PPO on the LAST shot of an end only (one decision per episode).

python scripts/train_last_shot.py --name ls_a --pool runs/pool/last_shot_train.npz \
    --eval runs/analysis/last_shot/v3_vs_heuristic --iters 300 --batch 4096 --threads 120

Why (supervisor comments 2026-12-07; step 1 results): at the last shot no reply follows, so the
best expected score is known (step 1). Training on this decision alone tells whether the current
policy network and action representation can learn a precise shot at all, separated from the
16-shot credit assignment.

Episode: a position from the pool (board before shot 15, the hammer team to throw) -> one shot with
execution noise -> reward = end score seen from the shooter. No bootstrapping: advantage = R - V(s).
The network, features and action decoding are the same as the full-end PPO (dcrl.ppo_model), so
a checkpoint can be compared with or initialised from bear_v*.pt (--init).

Evaluation (every --eval-every iterations): the greedy policy on the 1000 step-1 positions
(never in the training pool), each shot evaluated with --eval-samples noise samples (common random
numbers per position). Reported: mean expected score, loss = step-1 best - that score (heuristic
1.27, bear_v3 1.60 on the same positions), the fraction of hits, of draws that stop short of the
house, and the value net's error against the computed expected score.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from dcrl import rules  # noqa: E402
from dcrl.env import EndState, dcsim  # noqa: E402
from dcrl.features import observe  # noqa: E402
from dcrl import stone_model  # noqa: E402
from dcrl.ppo_model import ActorCritic, decode  # noqa: E402
from last_shot_regret import end_score  # noqa: E402

LAST = rules.SHOTS_PER_END - 1


def observe_all(pos, present, hammer, rule="fgz"):
    return np.stack([observe(EndState(rules.EndSetup(hammer=int(h), rule=rule), p.copy(), q.copy(), shot=LAST))
                     for p, q, h in zip(pos, present, hammer)]).astype(np.float32)


def _velocities(args):
    d, u, obs = args
    out = np.empty((len(d), 3), np.float64)
    kinds = np.empty(len(d), bool)
    for i in range(len(d)):
        a = decode(int(d[i]), u[i]) if obs is None else stone_model.decode(int(d[i]), u[i], obs[i])
        out[i] = a.velocity()
        kinds[i] = a.target_speed > 0
    return out, kinds


POOL = None  # process pool for the (pure Python) action -> release velocity step, set by --decode-workers


def velocities(d, u, obs=None):
    """obs is needed (and given) only for stone-relative actions."""
    if POOL is None or len(d) < 256:
        return _velocities((d, u, obs))
    n = POOL._max_workers
    os_ = np.array_split(obs, n) if obs is not None else [None] * n
    parts = [(dd, uu, oo) for dd, uu, oo in zip(np.array_split(d, n), np.array_split(u, n), os_) if len(dd)]
    res = list(POOL.map(_velocities, parts))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def simulate(pos, present, hammer, shots, eps, threads):
    """Each row i: shots[i] with noise eps[i] (B,2). Returns (end score from the shooter, thrown stone in house)."""
    sp = np.minimum(np.hypot(shots[:, 0], shots[:, 1]), rules.MAX_SPEED) + eps[:, 0]
    sp = np.maximum(sp, 0.0)
    an = np.arctan2(shots[:, 1], shots[:, 0]) + eps[:, 1]
    v = np.stack([sp * np.cos(an), sp * np.sin(an), shots[:, 2]], 1).astype(np.float32)
    shooter = (hammer.astype(np.int32) * 8 + LAST // 2).astype(np.int32)
    op, opr = dcsim.simulate_batch(pos.astype(np.float32), present.copy(), shooter, v, threads)
    score = end_score(op, opr, hammer)
    d = np.hypot(op[np.arange(len(op)), shooter, 0], op[np.arange(len(op)), shooter, 1] - rules.TEE_Y)
    in_house = opr[np.arange(len(op)), shooter] & (d <= rules.SCORE_DISTANCE)
    return score.astype(np.float32), in_house


def evaluate(model, ev, n, threads, seed):
    obs = torch.as_tensor(ev["obs"])
    with torch.no_grad():
        logits, mu, v = model(obs)
    d = logits.argmax(-1).numpy()
    u = mu[torch.arange(len(d)), torch.as_tensor(d)].numpy()
    shots, hit = velocities(d, u, ev["obs"] if getattr(model, "actions", "grid") == "stone" else None)
    rng = np.random.default_rng(seed)
    E = len(d)
    eps = np.stack([rng.normal(0, rules.SPEED_STD, (E, n)), rng.normal(0, rules.ANGLE_STD, (E, n))], -1)
    rep = lambda x: np.repeat(x, n, axis=0)
    sc, inh = simulate(rep(ev["pos"]), rep(ev["present"]), rep(ev["hammer"]), rep(shots), eps.reshape(-1, 2), threads)
    val = sc.reshape(E, n).mean(1)
    inh = inh.reshape(E, n).mean(1)
    vp = v.numpy()
    out = {"eval_value": float(val.mean()), "eval_loss": float((ev["best"] - val).mean()),
           "eval_hit": float(hit.mean()), "eval_draw_short": float(((~hit) & (inh < 0.5)).mean()),
           "eval_v_mae": float(np.abs(vp - val).mean()), "eval_v_corr": float(np.corrcoef(vp, val)[0, 1])}
    for h in (0, 1):
        m = ev["hammer"] == h
        out[f"eval_loss_h{h}"] = float((ev["best"][m] - val[m]).mean())
    return out


def load_eval(path, rule):
    z = np.load(os.path.join(path, "positions.npz"))
    rows = list(csv.DictReader(open(os.path.join(path, "positions.csv"), encoding="utf-8")))
    best = np.array([float(r["best"]) for r in rows], np.float32)
    ev = {"pos": z["pos"], "present": z["present"], "hammer": z["hammer"].astype(np.int64), "best": best}
    ev["obs"] = observe_all(ev["pos"], ev["present"], ev["hammer"], rule)
    ref = {k: round(float(np.mean([float(r[f"{k}_loss"]) for r in rows])), 3)
           for k in ("heuristic", "bear_v1", "bear_v2", "bear_v3") if f"{k}_loss" in rows[0]}
    return ev, ref


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--eval", default="runs/analysis/last_shot/v3_vs_heuristic")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4096, help="episodes (= shots) per iteration")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--actions", choices=["grid", "stone"], default="grid",
                    help="grid: hits aim at a grid cell (dcrl.ppo_model); stone: hits name a stone (dcrl.stone_model)")
    ap.add_argument("--init", help="initialise from a checkpoint (e.g. runs/ppo/bear_v3/final.pt)")
    ap.add_argument("--init-log-std", type=float, default=-0.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anneal-lr", action="store_true")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--rule", default="fgz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode-workers", type=int, default=1, help="processes for decoding actions (the slow part)")
    ap.add_argument("--start-iter", type=int, default=0, help="offset for logged iterations when continuing a run")
    ap.add_argument("--out", default="runs/last_shot")
    a = ap.parse_args()
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.torch_threads)
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    z = np.load(a.pool)
    pool = {"pos": z["pos"], "present": z["present"], "hammer": z["hammer"].astype(np.int64)}
    pool["obs"] = observe_all(pool["pos"], pool["present"], pool["hammer"], a.rule)
    ev, ref = load_eval(a.eval, a.rule)
    print(f"pool {len(pool['obs'])} positions, eval {len(ev['obs'])} positions ({time.time() - t0:.0f} s); "
          f"step-1 losses on the eval positions: {ref}", flush=True)

    model = (stone_model.StoneActorCritic if a.actions == "stone" else ActorCritic)(a.hidden, a.init_log_std)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
    optim = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    json.dump({**vars(a), "git_commit": git_commit(), "pool_size": len(pool["obs"]), "step1_losses": ref,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(out, "config.json"), "w"), indent=1)
    fields = ["iter", "episodes", "seconds", "lr", "reward", "hit", "draw_short", "entropy", "std_mean", "approx_kl",
              "clipfrac", "value_loss", "explained_var", "grad_steps", "eval_value", "eval_loss", "eval_loss_h0",
              "eval_loss_h1", "eval_hit", "eval_draw_short", "eval_v_mae", "eval_v_corr"]
    log = os.path.join(out, "metrics.csv")
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    def save(path, it):
        torch.save({"state_dict": model.state_dict(), "hidden": a.hidden, "iter": it, "kind": "last_shot", "actions": a.actions}, path)

    global POOL
    if a.decode_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        POOL = ProcessPoolExecutor(a.decode_workers)
    episodes = a.start_iter * a.batch
    for it in range(1, a.iters + 1):
        t1 = time.time()
        idx = rng.integers(len(pool["obs"]), size=a.batch)
        obs = torch.as_tensor(pool["obs"][idx])
        with torch.no_grad():
            logits, mu, v = model(obs)
            dist = torch.distributions.Categorical(logits=logits)
            d = dist.sample()
            m = mu[torch.arange(a.batch), d]
            u = m + model.log_std.exp() * torch.randn_like(m)
            old_logp, _, _ = model.log_prob(obs, d, u)
        shots, hit = velocities(d.numpy(), u.numpy(), pool["obs"][idx] if a.actions == "stone" else None)
        eps = np.stack([rng.normal(0, rules.SPEED_STD, a.batch), rng.normal(0, rules.ANGLE_STD, a.batch)], 1)
        R, inh = simulate(pool["pos"][idx], pool["present"][idx], pool["hammer"][idx], shots, eps, a.threads)
        episodes += a.batch
        ret = torch.as_tensor(R)
        adv = ret - v
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        lr_now = a.lr * (1.0 - (it - 1) / a.iters) if a.anneal_lr else a.lr
        for g in optim.param_groups:
            g["lr"] = lr_now
        kls, clips, vls, ents, steps, stop = [], [], [], [], 0, False
        for _ in range(a.epochs):
            if stop:
                break
            perm = torch.randperm(a.batch)
            for s in range(0, a.batch, a.minibatch):
                j = perm[s:s + a.minibatch]
                logp, ent, vv = model.log_prob(obs[j], d[j], u[j])
                ratio = (logp - old_logp[j]).exp()
                pg = -torch.min(ratio * adv_n[j], ratio.clamp(1 - a.clip, 1 + a.clip) * adv_n[j]).mean()
                vl = 0.5 * ((vv - ret[j]) ** 2).mean()
                loss = pg + a.vf * vl - a.ent * ent.mean()
                optim.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
                optim.step(); steps += 1
                with torch.no_grad():
                    lr_ = logp - old_logp[j]
                    kl = float(((lr_.exp() - 1) - lr_).mean())
                kls.append(kl); clips.append(float(((ratio - 1).abs() > a.clip).float().mean()))
                vls.append(vl.item()); ents.append(ent.mean().item())
                if a.target_kl is not None and kl > a.target_kl:
                    stop = True
                    break
        ev_var = float(1 - (ret - v).var() / (ret.var() + 1e-8))
        row = {"iter": it + a.start_iter, "episodes": episodes, "seconds": round(time.time() - t1, 1), "lr": round(lr_now, 7),
               "reward": round(float(R.mean()), 3), "hit": round(float(hit.mean()), 3),
               "draw_short": round(float(((~hit) & (~inh)).mean()), 3), "entropy": round(float(np.mean(ents)), 3),
               "std_mean": round(model.log_std.exp().mean().item(), 3), "approx_kl": round(float(np.mean(kls)), 4),
               "clipfrac": round(float(np.mean(clips)), 3), "value_loss": round(float(np.mean(vls)), 3),
               "explained_var": round(ev_var, 3), "grad_steps": steps}
        if it % a.eval_every == 0 or it == 1 or it == a.iters:
            row.update({k: round(v_, 3) for k, v_ in evaluate(model, ev, a.eval_samples, a.threads, a.seed + 7).items()})
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])
        print(" ".join(f"{k}={row[k]}" for k in fields if k in row), flush=True)
        if it % 50 == 0:
            save(os.path.join(out, f"iter_{it + a.start_iter:04d}.pt"), it + a.start_iter)
    save(os.path.join(out, "final.pt"), a.iters + a.start_iter)
    if POOL is not None:
        POOL.shutdown()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
