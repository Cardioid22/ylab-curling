"""Basic checks of the standard-curling end environment. Run: python tests/test_env.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dcrl import rules
from dcrl.env import EndEnv, dcsim


def test_scoring():
    pos = np.zeros((16, 2), np.float32); pr = np.zeros(16, bool)
    pos[0] = (0, 38.405); pos[8] = (0.3, 38.405); pos[1] = (0.6, 38.405); pr[[0, 8, 1]] = True
    assert rules.score_end(pos, pr) == (0, 1)
    pr[8] = False
    assert rules.score_end(pos, pr) == (0, 2)
    pos[[0, 1]] = (0, 35.0)
    assert rules.score_end(pos, pr) == (None, 0)


def _guard_then_hit(rule, hit_shot_index):
    """Lead puts a centre guard; later the hammer team hits it out."""
    env = EndEnv(seed=0, noise=False)
    st = env.reset(rules.EndSetup(hammer=1, rule=rule))
    while st.shot < hit_shot_index - 1:
        vx, vy, w = dcsim.calculate_shot(0.0, 35.0, 0.0, True)   # centre guards by both teams
        st, _, _ = env.step(vx, vy, w)
    assert st.to_move == 1
    vx, vy, w = dcsim.calculate_shot(0.0, 35.0, 3.0, True)       # hard hit on the centre line
    return env.step(vx, vy, w)


def test_fgz_foul_and_after():
    st, _, info = _guard_then_hit("fgz", 2)                     # delivery index 1
    assert info["foul"] and st.present.sum() == 1               # board restored, thrown stone removed
    st, _, info = _guard_then_hit("fgz", 6)                     # delivery index 5: rule no longer applies
    assert not info["foul"]


def test_lead_throws_first():
    env = EndEnv(seed=0)
    st = env.reset(rules.EndSetup(hammer=1))
    assert st.to_move == 0
    assert rules.shooter_slot(st.setup, 15) == (1, 15)


def test_full_end_random():
    for rule in ("fgz", "no_tick"):
        env = EndEnv(seed=1)
        rng = np.random.default_rng(1)
        st = env.reset(rules.EndSetup(rule=rule))
        r = None
        while not st.done:
            vx, vy, w = dcsim.calculate_shot(rng.uniform(-1.8, 1.8), rng.uniform(34, 40), rng.uniform(0, 1), bool(rng.integers(2)))
            st, r, _ = env.step(vx, vy, w)
        assert st.shot == 16 and r is not None and r[0] == -r[1]


def test_action_grid_covers_area():
    """Every target in the aiming area can be reached by some cell + offset (no gaps between cells)."""
    from dcrl.ppo_model import GRID_X, GRID_Y, N_CELL, decode
    xs, ys = [], []
    for cell in range(N_CELL):
        for c in np.linspace(-1, 1, 41):
            a = decode(cell, [c, c, 0.0, 0.0])            # spin cw, stop
            xs.append(a.tx); ys.append(a.ty)
    xs, ys = np.unique(np.round(xs, 4)), np.unique(np.round(ys, 4))
    assert np.max(np.diff(ys)) < 0.06 and np.max(np.diff(xs)) < 0.06
    assert ys.min() <= GRID_Y[0] and ys.max() >= GRID_Y[-1]
    a = decode(0, [0, 0, 0, 0])
    assert (a.tx, a.ty) == (GRID_X[0], GRID_Y[0])        # u = 0 aims at the grid point itself


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
