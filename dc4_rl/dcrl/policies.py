"""Baseline policies. Each policy maps (EndState, rng) -> (Action, info dict).

RandomPolicy     : uniform over the action space (lower bound).
HeuristicPolicy  : a short hand-written rule, described in one sentence for the paper:
    "If the opponent is counting, take out its stone closest to the tee; otherwise, if we are
     counting and stones remain, guard our shot stone; otherwise draw to the button."
"""
from __future__ import annotations

import numpy as np

from . import rules
from .actions import X_MAX, X_MIN, Y_MAX, Y_MIN, Action

BUTTON = (0.0, rules.TEE_Y)
TAKEOUT_SPEED = 3.0        # speed at the target stone for a takeout
GUARD_DISTANCE = 3.0       # guard placed this far in front of the stone it protects


class RandomPolicy:
    name = "random"

    def __call__(self, st, rng):
        hit = rng.random() < 0.5
        a = Action(ccw=bool(rng.integers(2)), tx=float(rng.uniform(X_MIN, X_MAX)), ty=float(rng.uniform(Y_MIN, Y_MAX)),
                   target_speed=float(rng.uniform(0.5, 3.5)) if hit else 0.0,
                   omega_abs=float(rng.uniform(rules.MIN_ABS_OMEGA, rules.MAX_ABS_OMEGA)))
        return a, {"kind": "random"}


def _distances(st):
    d = np.hypot(st.pos[:, 0], st.pos[:, 1] - rules.TEE_Y)
    return np.where(st.present, d, np.inf)


class HeuristicPolicy:
    name = "heuristic"

    def __call__(self, st, rng):
        team = st.to_move
        scorer, _ = rules.score_end(st.pos, st.present)
        d = _distances(st)
        spin = bool(rng.integers(2))
        if scorer is not None and scorer != team:
            opp = [i for i in range(16) if st.present[i] and i // 8 != team]
            j = min(opp, key=lambda i: d[i])
            x, y = st.pos[j]
            return Action(spin, float(x), float(y), TAKEOUT_SPEED), {"kind": "takeout", "stone": int(j)}
        if scorer == team and st.shot < rules.SHOTS_PER_END - 2:
            own = [i for i in range(16) if st.present[i] and i // 8 == team]
            j = min(own, key=lambda i: d[i])
            x, y = st.pos[j]
            return Action(spin, float(x), float(max(y - GUARD_DISTANCE, Y_MIN + 0.5))), {"kind": "guard", "stone": int(j)}
        return Action(spin, *BUTTON), {"kind": "draw"}


class PPOPolicy:
    """Trained PPO policy. Name format: "ppo:<checkpoint path>[:sample]" (greedy by default)."""
    _models: dict = {}

    def __init__(self, path: str, greedy: bool = True):
        import os
        import torch
        from .ppo_model import ActorCritic
        key = (path, os.path.getmtime(path))
        if key not in PPOPolicy._models:
            torch.set_num_threads(1)
            ck = torch.load(path, map_location="cpu")
            m = ActorCritic(ck.get("hidden", 256))
            m.load_state_dict(ck["state_dict"])
            m.eval()
            PPOPolicy._models[key] = m
        self.model = PPOPolicy._models[key]
        self.greedy = greedy
        self.name = "ppo"

    def __call__(self, st, rng):
        from .features import observe
        from .ppo_model import decode
        d, u, logp, v = self.model.act(observe(st), rng, greedy=self.greedy)
        return decode(d, u), {"kind": "ppo", "d": int(d), "value": round(v, 3)}


POLICIES = {"random": RandomPolicy, "heuristic": HeuristicPolicy}


def make(name: str):
    if name.startswith("ppo:"):
        spec = name[4:]
        greedy = True
        if spec.endswith(":sample"):
            spec, greedy = spec[: -len(":sample")], False
        return PPOPolicy(spec, greedy)
    return POLICIES[name]()
