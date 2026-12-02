"""PPO self-play on single ends of DigitalCurling4 (standard rules).

python scripts/train_ppo.py --name local_test --iters 30 --ends-per-iter 128 --workers 8

Each iteration:
  1. workers play `ends-per-iter` ends with the current policy. With probability `opp-past`
     an end is played against a past snapshot (only the learner's moves are trained on);
     otherwise both teams use the current policy and both teams' moves are trained on.
  2. advantages: GAE over each team's own decisions in the end (gamma = 1, lambda = `lam`);
     the only reward is the end score seen from that team, at its last decision.
  3. PPO update (clip, value loss, entropy bonus on the discrete choice only), Adam.
     The continuous part gets no entropy bonus (--ent-cont 0), as in the PPO paper's continuous
     control experiments and CleanRL's continuous PPO; see REFERENCES.md.
     A warning is printed (and written to metrics.csv) when the clip fraction or the approximate
     KL of an update exceeds --warn-clipfrac / --warn-kl.
Every `eval-every` iterations the greedy policy is evaluated with scripts/evaluate.py's protocol
against the random and heuristic baselines. Everything needed to reproduce a run (config, git
commit, seeds) is written to runs/ppo/<name>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from dcrl import rules  # noqa: E402
from dcrl.env import EndEnv  # noqa: E402
from dcrl.features import observe  # noqa: E402
from dcrl.ppo_model import N_CONT, ActorCritic, decode  # noqa: E402

_cache: dict = {}


def load_model(path: str, hidden: int) -> ActorCritic:
    key = (path, os.path.getmtime(path))
    if _cache.get(path, (None,))[0] != key:
        torch.set_num_threads(1)
        m = ActorCritic(hidden)
        m.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
        m.eval()
        _cache[path] = (key, m)
    return _cache[path][1]


def rollout(job):
    """Play n ends. Returns training samples of the learner and per-end statistics."""
    cur_path, opp_path, hidden, n_ends, seed, rule, lam = job
    model = load_model(cur_path, hidden)
    opp = load_model(opp_path, hidden) if opp_path else None
    rng = np.random.default_rng(seed)
    env = EndEnv(seed=int(rng.integers(2**31)))
    buf = {k: [] for k in ("obs", "d", "u", "logp", "v", "adv", "ret")}
    stats = []
    for _ in range(n_ends):
        hammer = int(rng.integers(2))
        learner = int(rng.integers(2))
        st = env.reset(rules.EndSetup(hammer=hammer, rule=rule))
        traj = {0: [], 1: []}
        fouls = 0
        r = None
        while not st.done:
            team = st.to_move
            trained = opp is None or team == learner
            m = model if trained else opp
            obs = observe(st)
            d, u, logp, v = m.act(obs, rng)
            st, r, info = env.step(*decode(d, u).velocity())
            fouls += int(info["foul"])
            if trained:
                traj[team].append((obs, d, u, logp, v))
        for team, steps in traj.items():
            if not steps:
                continue
            vals = np.array([s[4] for s in steps] + [0.0], np.float32)
            rew = np.zeros(len(steps), np.float32)
            rew[-1] = r[team]
            adv = np.zeros(len(steps), np.float32)
            last = 0.0
            for t in reversed(range(len(steps))):
                delta = rew[t] + vals[t + 1] - vals[t]
                last = delta + lam * last
                adv[t] = last
            for t, s in enumerate(steps):
                buf["obs"].append(s[0]); buf["d"].append(s[1]); buf["u"].append(s[2])
                buf["logp"].append(s[3]); buf["v"].append(s[4])
                buf["adv"].append(adv[t]); buf["ret"].append(adv[t] + vals[t])
        stats.append({"vs_past": opp is not None, "score_team0": float(r[0]), "hammer": hammer,
                      "learner": learner, "fouls": fouls})
    return {k: np.array(v) for k, v in buf.items()}, stats


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--ends-per-iter", type=int, default=256)
    ap.add_argument("--ends-per-job", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01, help="entropy coefficient for the discrete choice")
    ap.add_argument("--ent-cont", type=float, default=0.0, help="entropy coefficient for the continuous part")
    ap.add_argument("--warn-clipfrac", type=float, default=0.3)
    ap.add_argument("--warn-kl", type=float, default=0.05)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--opp-past", type=float, default=0.2, help="fraction of ends against past snapshots")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-ends", type=int, default=200)
    ap.add_argument("--rule", default="fgz", choices=["fgz", "no_tick"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--out", default="runs/ppo")
    a = ap.parse_args()

    out = os.path.join(a.out, a.name)
    os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(a), "git_commit": git_commit(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.torch_threads)
    rng = np.random.default_rng(a.seed)
    model = ActorCritic(a.hidden)
    optim = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    cur_path = os.path.abspath(os.path.join(out, "current.pt"))
    snapshots: list[str] = []

    def save(path, it):
        torch.save({"state_dict": model.state_dict(), "hidden": a.hidden, "iter": it}, path)

    import evaluate as ev  # scripts/evaluate.py (same directory)
    log_path = os.path.join(out, "metrics.csv")
    fields = ["iter", "ends_total", "shots_total", "samples", "seconds", "self_score_hammer", "vs_past_score", "fouls_per_end", "entropy",
              "approx_kl", "clipfrac", "value_loss", "explained_var", "std_mean",
              "eval_random", "eval_random_ci", "eval_heuristic", "eval_heuristic_ci", "warning"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    ends_total = shots_total = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for it in range(1, a.iters + 1):
            t0 = time.time()
            save(cur_path, it)
            n_jobs = max(1, a.ends_per_iter // a.ends_per_job)
            jobs = []
            for _ in range(n_jobs):
                opp = snapshots[int(rng.integers(len(snapshots)))] if snapshots and rng.random() < a.opp_past else None
                jobs.append((cur_path, opp, a.hidden, a.ends_per_job, int(rng.integers(2**31)), a.rule, a.lam))
            results = list(pool.map(rollout, jobs))
            data = {k: np.concatenate([r[0][k] for r in results]) for k in results[0][0]}
            stats = [s for r in results for s in r[1]]
            ends_total += len(stats)
            shots_total += len(stats) * rules.SHOTS_PER_END

            obs = torch.as_tensor(data["obs"]); d = torch.as_tensor(data["d"]).long()
            u = torch.as_tensor(data["u"]).float().view(-1, N_CONT)
            old_logp = torch.as_tensor(data["logp"]).float(); adv = torch.as_tensor(data["adv"]).float()
            ret = torch.as_tensor(data["ret"]).float(); old_v = torch.as_tensor(data["v"]).float()
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            n = len(d)
            kls, clips, vls, ents = [], [], [], []
            for _ in range(a.epochs):
                perm = torch.randperm(n)
                for s in range(0, n, a.minibatch):
                    idx = perm[s:s + a.minibatch]
                    logp, ent, v = model.log_prob(obs[idx], d[idx], u[idx])
                    ratio = (logp - old_logp[idx]).exp()
                    pg = -torch.min(ratio * adv_n[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * adv_n[idx]).mean()
                    vl = 0.5 * ((v - ret[idx]) ** 2).mean()
                    loss = pg + a.vf * vl - a.ent * ent.mean() - a.ent_cont * model.gaussian_entropy()
                    optim.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
                    optim.step()
                    with torch.no_grad():
                        kls.append(((ratio - 1) - (logp - old_logp[idx])).mean().item())
                        clips.append(((ratio - 1).abs() > a.clip).float().mean().item())
                        vls.append(vl.item()); ents.append(ent.mean().item())
            ev_var = float(1 - np.var(data["ret"] - data["v"]) / (np.var(data["ret"]) + 1e-8))

            selfplay = [s for s in stats if not s["vs_past"]]
            hammer_view = [s["score_team0"] if s["hammer"] == 0 else -s["score_team0"] for s in selfplay]
            past = [s["score_team0"] if s["learner"] == 0 else -s["score_team0"] for s in stats if s["vs_past"]]
            row = {"iter": it, "ends_total": ends_total, "shots_total": shots_total, "samples": n,
                   "seconds": round(time.time() - t0, 1),
                   "self_score_hammer": round(float(np.mean(hammer_view)), 3) if hammer_view else "",
                   "vs_past_score": round(float(np.mean(past)), 3) if past else "",
                   "fouls_per_end": round(float(np.mean([s["fouls"] for s in stats])), 3),
                   "entropy": round(float(np.mean(ents)), 3), "approx_kl": round(float(np.mean(kls)), 4),
                   "clipfrac": round(float(np.mean(clips)), 3), "value_loss": round(float(np.mean(vls)), 3),
                   "explained_var": round(ev_var, 3), "std_mean": round(float(model.log_std.detach().exp().mean()), 3)}

            warn = []
            if np.mean(clips) > a.warn_clipfrac:
                warn.append(f"clipfrac {np.mean(clips):.3f} > {a.warn_clipfrac}")
            if np.mean(kls) > a.warn_kl:
                warn.append(f"approx_kl {np.mean(kls):.4f} > {a.warn_kl}")
            if warn:
                row["warning"] = "; ".join(warn)
                print(f"WARNING iter {it}: " + "; ".join(warn) + " (updates may be too large)", flush=True)

            if it % a.snapshot_every == 0:
                p = os.path.abspath(os.path.join(out, "snapshots", f"iter_{it:04d}.pt"))
                save(p, it)
                snapshots.append(p)
            if it % a.eval_every == 0 or it == a.iters:
                p = os.path.abspath(os.path.join(out, "snapshots", f"iter_{it:04d}.pt"))
                if not os.path.exists(p):
                    save(p, it)
                for b in ("random", "heuristic"):
                    jobs = [(f"ppo:{p}", b, a.rule, 1000 + a.seed, k, False) for k in range(a.eval_ends)]
                    sc = [r["score_a"] for r in pool.map(ev.play_end, jobs, chunksize=8)]
                    m, h = ev.ci95(sc)
                    row[f"eval_{b}"] = round(m, 3); row[f"eval_{b}_ci"] = round(h, 3)
            row["seconds"] = round(time.time() - t0, 1)
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            print(" ".join(f"{k}={v}" for k, v in row.items() if v != ""), flush=True)
    save(os.path.join(out, "final.pt"), a.iters)


if __name__ == "__main__":
    main()
