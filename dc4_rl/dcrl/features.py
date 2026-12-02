"""Observation of an end state from the point of view of the team to move.

Per team (own first, then opponent): up to 8 stones in play, sorted by distance to the tee,
each [x / 2.4, (y - tee) / 4, distance / 4, in house, in free guard zone, present] (padded with 0).
Global: [shot / 15, own stones left / 8, mover has the hammer, rule is no-tick].
"""
from __future__ import annotations

import numpy as np

from . import rules

PER_STONE = 6
OBS_DIM = 2 * 8 * PER_STONE + 4


def observe(st) -> np.ndarray:
    team = st.to_move
    out = np.zeros(OBS_DIM, np.float32)
    d_all = np.hypot(st.pos[:, 0], st.pos[:, 1] - rules.TEE_Y)
    for side, t in enumerate((team, 1 - team)):
        idx = [i for i in range(t * 8, t * 8 + 8) if st.present[i]]
        idx.sort(key=lambda i: d_all[i])
        for k, i in enumerate(idx):
            x, y = float(st.pos[i][0]), float(st.pos[i][1])
            base = (side * 8 + k) * PER_STONE
            out[base:base + PER_STONE] = (x / 2.4, (y - rules.TEE_Y) / 4.0, d_all[i] / 4.0,
                                          float(rules._in_house((x, y))), float(rules._in_fgz((x, y))), 1.0)
    g = 2 * 8 * PER_STONE
    own_left = sum(1 for s in range(st.shot, rules.SHOTS_PER_END) if rules.shooter_slot(st.setup, s)[0] == team)
    out[g:g + 4] = (st.shot / 15.0, own_left / 8.0, float(st.setup.hammer == team), float(st.setup.rule == "no_tick"))
    return out
