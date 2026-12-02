"""Targeted cases: an opponent stone beside the house near the tee line, hit out during shots 0-4."""
import sys, math, os, numpy as np
sys.path.insert(0, '.')
from dcrl import rules
from dcrl.env import dcsim
rng = np.random.default_rng(7)
K = {k: [] for k in ("pos","present","shot","team","lead","rule","v","our_pos","our_present","our_foul")}
while len(K["shot"]) < 1500:
    shot = int(rng.integers(5)); lead = int(rng.integers(2)); team = lead if shot % 2 == 0 else 1 - lead
    thrown = team * 8 + shot // 2; opp = 1 - team
    pos = np.zeros((16, 2)); pr = np.zeros(16, bool)
    side = rng.choice([-1, 1])
    y = rules.TEE_Y + rng.uniform(-0.30, 0.30)
    r_out = rules.HOUSE_RADIUS + rules.STONE_RADIUS
    xmin = math.sqrt(max(r_out**2 - (y - rules.TEE_Y)**2, 0)) + 0.01
    if xmin > 2.2: continue
    x = side * rng.uniform(xmin, 2.2)
    j = opp * 8 + int(rng.integers(8))
    pos[j] = (x, y); pr[j] = True
    try:
        vx, vy, w = dcsim.calculate_shot(float(x), float(y), float(rng.uniform(2.0, 3.5)), bool(rng.integers(2)))
    except Exception:
        continue
    rule = int(rng.integers(2))
    op, opr, _ = dcsim.simulate(pos.astype(np.float32), pr, thrown, vx, vy, w)
    for k, v in (("pos",pos),("present",pr),("shot",shot),("team",team),("lead",lead),("rule",rule),("v",(vx,vy,w)),
                 ("our_pos",op),("our_present",opr),("our_foul",False)):
        K[k].append(v)
os.makedirs('runs/verify_edge', exist_ok=True)
np.savez('runs/verify_edge/cases.npz', **{k: np.array(v) for k, v in K.items()})
removed = sum(1 for i in range(1500) if not K["our_present"][i][np.flatnonzero(K["present"][i])[0]])
print("cases 1500, target removed in", removed)
