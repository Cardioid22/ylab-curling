"""One end of standard curling (DigitalCurling4, 16 shots) as an RL episode.

Both teams are driven from outside (self-play). After each shot the environment
reports whose turn it is. At the end of the end, each team's reward is the
end score seen from that team (+points for the scorer, -points for the other).

Angular velocity convention: simulator convention (counter-clockwise positive).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

from . import rules

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "build", "Release"), os.path.join(_HERE, "..", "build")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import dcsim  # noqa: E402


@dataclass
class EndState:
    setup: rules.EndSetup
    pos: np.ndarray
    present: np.ndarray
    shot: int = 0
    fouls: list = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.shot >= rules.SHOTS_PER_END

    @property
    def to_move(self) -> int:
        return rules.shooter_slot(self.setup, self.shot)[0]


class EndEnv:
    def __init__(self, seed: int | None = None, noise: bool = True, seconds_per_frame: float = 0.001,
                 record_every: int = 0):
        """record_every > 0: return the trajectory (every record_every physics steps; 100 = 0.1 s)."""
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.dt = seconds_per_frame
        self.record_every = record_every
        self.state: EndState | None = None

    def reset(self, setup: rules.EndSetup | None = None) -> EndState:
        setup = setup or rules.EndSetup()
        pos = np.zeros((16, 2), np.float32)
        present = np.zeros(16, bool)
        self.state = EndState(setup, pos, present)
        return self.state

    def step(self, vx: float, vy: float, omega: float):
        """Deliver one stone. Returns (state, rewards[2] or None, info)."""
        s = self.state
        assert s is not None and not s.done
        team, thrown = rules.shooter_slot(s.setup, s.shot)
        intended = (vx, vy, omega)
        if self.noise:
            vx, vy, omega = rules.apply_noise(vx, vy, omega, self.rng)
        else:
            omega = rules.clamp_omega(omega)
        before_pos, before_present = s.pos.copy(), s.present.copy()
        out = dcsim.simulate(before_pos, before_present, thrown, vx, vy, omega, self.dt, self.record_every)
        pos, present = out[0], out[1]
        trajectory = out[3] if self.record_every > 0 else None
        foul = rules.rule_foul(s.setup, s.shot, team, before_pos, before_present, pos, present)
        if foul:
            pos, present = before_pos, before_present.copy()
            present[thrown] = False
            s.fouls.append(s.shot)
        s.pos, s.present = np.asarray(pos, np.float32), np.asarray(present, bool)
        s.shot += 1
        rewards = None
        if s.done:
            scorer, points = rules.score_end(s.pos, s.present)
            rewards = np.zeros(2, np.float32)
            if scorer is not None:
                rewards[scorer] = points
                rewards[1 - scorer] = -points
        return s, rewards, {"team": team, "slot": thrown, "foul": foul, "intended": intended,
                            "actual": (vx, vy, omega), "before": (before_pos, before_present),
                            "trajectory": trajectory}
