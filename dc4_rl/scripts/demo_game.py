"""Play a game between two simple scripted policies and write a viewer log.

python scripts/demo_game.py --ends 4 --out runs/demo/game.json [--view]
The policies are only for checking the environment and the viewer (not baselines).
"""
import argparse, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import rules
from dcrl.env import EndEnv, dcsim
from dcrl.gamelog import GameLog


def scripted(state, rng):
    """Draw / guard / hit chosen at random; hits aim at the opponent stone closest to the tee."""
    team = state.to_move
    opp = [i for i in range(16) if state.present[i] and i // 8 != team]
    r = rng.random()
    if opp and r < 0.4:
        d = [np.hypot(state.pos[i][0], state.pos[i][1] - rules.TEE_Y) for i in opp]
        tx, ty = state.pos[opp[int(np.argmin(d))]]
        speed, kind = rng.uniform(1.0, 3.0), "hit"
    elif r < 0.6:
        tx, ty, speed, kind = rng.uniform(-0.8, 0.8), rng.uniform(34.5, 36.0), 0.0, "guard"
    else:
        tx, ty, speed, kind = rng.uniform(-1.2, 1.2), rng.uniform(37.6, 39.2), 0.0, "draw"
    ccw = bool(rng.integers(2))
    vx, vy, w = dcsim.calculate_shot(float(tx), float(ty), float(speed), ccw)
    return (vx, vy, w), {"kind": kind, "target": [round(float(tx), 3), round(float(ty), 3)], "target_speed": round(float(speed), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ends", type=int, default=4)
    ap.add_argument("--rule", default="fgz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/demo/game.json")
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    env = EndEnv(seed=a.seed, record_every=100)
    log = GameLog(teams=("scripted A", "scripted B"), rule=a.rule, note="demo of the environment and viewer")
    hammer = 1
    for e in range(a.ends):
        st = env.reset(rules.EndSetup(hammer=hammer, rule=a.rule))
        log.begin_end(e, hammer)
        r = None
        while not st.done:
            shot = st.shot
            v, info = scripted(st, rng)
            st, r, inf = env.step(*v)
            bp, bpr = inf["before"]
            log.add_shot(shot, inf["team"], inf["slot"], inf["intended"], inf["actual"], inf["foul"],
                         bp, bpr, st.pos, st.present, inf["trajectory"], info)
        score = [max(int(r[0]), 0), max(int(r[1]), 0)]
        log.finish_end(score)
        if score[0] > 0: hammer = 1          # scoring team loses the hammer
        elif score[1] > 0: hammer = 0        # blank end: hammer stays
        print(f"end {e}: {score}")
    path = log.save(a.out)
    print("saved", path)
    if a.view:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "view.py"), path])


if __name__ == "__main__":
    main()
