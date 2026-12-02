"""Action representation shared by all policies (baselines and PPO).

An action is (spin, target point, speed at the target, |angular velocity|).
The official inverse model SimulatorFCV1::CalculateShot turns (target, speed at the target, spin)
into the release velocity; |angular velocity| is then set separately (DC4 allows pi/6 .. pi/2).
  - target_speed = 0  : the stone stops at the target (draw / guard)
  - target_speed > 0  : the stone passes the target with that speed (hit / tap)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import rules
from .env import dcsim

# Area a policy may aim at (sheet coordinates, metres)
X_MIN, X_MAX = -2.0, 2.0
Y_MIN, Y_MAX = 32.5, 40.2
MAX_TARGET_SPEED = 3.8


@dataclass
class Action:
    ccw: bool                 # spin direction (simulator convention: counter-clockwise positive)
    tx: float
    ty: float
    target_speed: float = 0.0
    omega_abs: float = rules.MAX_ABS_OMEGA

    def velocity(self) -> tuple[float, float, float]:
        """Release (vx, vy, omega). Falls back to a slower shot if the inverse model rejects it."""
        tx = min(max(self.tx, X_MIN), X_MAX)
        ty = min(max(self.ty, Y_MIN), Y_MAX)
        speed = min(max(self.target_speed, 0.0), MAX_TARGET_SPEED)
        for _ in range(8):
            try:
                vx, vy, w = dcsim.calculate_shot(tx, ty, speed, self.ccw)
                break
            except ValueError:
                speed *= 0.7
        else:
            vx, vy, w = dcsim.calculate_shot(tx, ty, 0.0, self.ccw)
        omega = math.copysign(min(max(self.omega_abs, rules.MIN_ABS_OMEGA), rules.MAX_ABS_OMEGA), w)
        return vx, vy, omega

    def as_dict(self) -> dict:
        return {"spin": "ccw" if self.ccw else "cw", "target": [round(self.tx, 3), round(self.ty, 3)],
                "target_speed": round(self.target_speed, 3), "omega_abs": round(self.omega_abs, 3)}
