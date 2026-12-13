"""Step 2 diagnostics: where the greedy last-shot policy loses (hits / draws that leave the house, by who counts).

python scripts/last_shot_draw_breakdown.py runs/last_shot/ls_A_long/final.pt [more checkpoints]
"""
import sys, os, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from dcrl import rules
from dcrl.env import dcsim
from dcrl import stone_model
from dcrl.ppo_model import ActorCritic, decode
from train_last_shot import load_eval
ev, _ = load_eval("runs/analysis/last_shot/v3_vs_heuristic", "fgz")
for name in sys.argv[1:]:
    ck = torch.load(name, map_location="cpu"); stone = ck.get("actions") == "stone"
    m = (stone_model.StoneActorCritic if stone else ActorCritic)(ck.get("hidden", 256)); m.load_state_dict(ck["state_dict"])
    with torch.no_grad(): lg, mu, v = m(torch.as_tensor(ev["obs"]))
    d = lg.argmax(-1).numpy(); u = mu[torch.arange(len(d)), torch.as_tensor(d)].numpy()
    acts = [stone_model.decode(int(a), b, o) if stone else decode(int(a), b) for a, b, o in zip(d, u, ev["obs"])]
    draw = np.array([a.target_speed == 0 for a in acts])
    tdist = np.array([np.hypot(a.tx, a.ty - rules.TEE_Y) for a in acts])
    ty = np.array([a.ty for a in acts])
    V = np.array([a.velocity() for a in acts], np.float32)
    H = ev["hammer"]; shooter = (H * 8 + 7).astype(np.int32)
    op, opr = dcsim.simulate_batch(ev["pos"].astype(np.float32), ev["present"].copy(), shooter, V, 8)
    i = np.arange(len(d))
    fd = np.hypot(op[i, shooter, 0], op[i, shooter, 1] - rules.TEE_Y)
    inh = opr[i, shooter] & (fd <= rules.SCORE_DISTANCE)
    moved = (np.abs(op - ev["pos"]).sum(-1) > 1e-3) & ev["present"]; moved[i, shooter] = False
    touched = moved.any(1)
    short = draw & ~inh
    print(name, "draws", draw.sum(), "draws not in house (noiseless)", short.sum())
    print("  of those: target outside house", (short & (tdist > rules.SCORE_DISTANCE)).sum(),
          "| target inside house but touched a stone", (short & (tdist <= rules.SCORE_DISTANCE) & touched).sum(),
          "| target inside, no contact", (short & (tdist <= rules.SCORE_DISTANCE) & ~touched).sum())
    tgt_out = short & (tdist > rules.SCORE_DISTANCE)
    print("  outside-house targets: in front of house (ty<tee)", (tgt_out & (ty < rules.TEE_Y)).sum(), "behind/side", (tgt_out & (ty >= rules.TEE_Y)).sum(),
          "| median target dist from tee %.2f m" % np.median(tdist[tgt_out]) if tgt_out.any() else "")
    # does the shooter count before the shot? (opponent counting?)
    bd = np.where(ev["present"], np.hypot(ev["pos"][..., 0], ev["pos"][..., 1] - rules.TEE_Y), np.inf)
    first = bd.argmin(1); opp_count = (bd[i, first] <= rules.SCORE_DISTANCE) & ((first // 8) != H)
    own_count = (bd[i, first] <= rules.SCORE_DISTANCE) & ((first // 8) == H)
    print("  short draws when: opponent counting", (short & opp_count).sum(), "| own counting", (short & own_count).sum(), "| house empty", (short & ~opp_count & ~own_count).sum())
    print("  final stone distance for short draws, median %.2f m" % np.median(fd[short & opr[i, shooter]]) if (short & opr[i, shooter]).any() else "", "| shooter removed from play", (short & ~opr[i, shooter]).sum())
    # loss per category with noise (32 samples)
    n = 32; rng = np.random.default_rng(7)
    eps = np.stack([rng.normal(0, rules.SPEED_STD, (len(d), n)), rng.normal(0, rules.ANGLE_STD, (len(d), n))], -1).reshape(-1, 2)
    from train_last_shot import simulate
    rep = lambda x: np.repeat(x, n, 0)
    sc, _ = simulate(rep(ev["pos"]), rep(ev["present"]), rep(H), rep(V.astype(np.float64)), eps, 8)
    loss = ev["best"] - sc.reshape(-1, n).mean(1)
    for lab, msk in (("short draw, own counting", short & own_count), ("short draw, opp counting", short & opp_count),
                     ("other draws", draw & ~short), ("hits", ~draw)):
        print(f"  {lab:26s} n={msk.sum():4d} mean loss {loss[msk].mean():.2f}  share of total loss {loss[msk].sum()/loss.sum():.0%}")
