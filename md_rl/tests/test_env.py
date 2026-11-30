"""Basic checks of the mixed doubles end environment. Run: python tests/test_env.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mdrl import rules
from mdrl.env import EndEnv, mdsim


def test_positioned_stones():
    s = rules.EndSetup(hammer=1, pattern=0)
    pos, pr = rules.positioned_stones(s)
    assert pr.sum() == 2
    assert tuple(pos[rules.slot(1, 0)]) == (0.0, np.float32(38.870))   # hammer: house stone
    assert pos[rules.slot(0, 0)][1] < 36                                # lead: guard


def test_scoring():
    pos = np.zeros((16, 2), np.float32); pr = np.zeros(16, bool)
    pos[0] = (0, 38.405); pos[8] = (0.3, 38.405); pos[1] = (0.6, 38.405); pr[[0, 8, 1]] = True
    assert rules.score_end(pos, pr) == (0, 1)
    pr[8] = False
    assert rules.score_end(pos, pr) == (0, 2)
    pos[[0, 1]] = (0, 35.0)
    assert rules.score_end(pos, pr) == (None, 0)


def test_draw_and_foul():
    env = EndEnv(seed=0, noise=False)
    st = env.reset(rules.EndSetup(hammer=1))
    assert st.to_move == 0                       # lead throws first
    # shot 0: hard hit on the lead's own guard on the centre line -> removes it -> modified FGZ foul
    vx, vy, w = mdsim.calculate_shot(0.0, 35.35, 3.0, True)
    st, r, info = env.step(vx, vy, w)
    assert info["foul"], "removing a stone with the first delivery must be a foul"
    assert st.present.sum() == 2                 # board restored, thrown stone removed
    # shot 1: hammer draws to the button
    vx, vy, w = mdsim.calculate_shot(0.0, rules.TEE_Y, 0.0, False)
    st, r, info = env.step(vx, vy, w)
    assert not info["foul"] and st.present.sum() == 3


def test_full_end_random():
    env = EndEnv(seed=1)
    rng = np.random.default_rng(1)
    st = env.reset()
    r = None
    while not st.done:
        vx, vy, w = mdsim.calculate_shot(rng.uniform(-1.8, 1.8), rng.uniform(34, 40), rng.uniform(0, 1), bool(rng.integers(2)))
        st, r, _ = env.step(vx, vy, w)
    assert r is not None and r[0] == -r[1]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
