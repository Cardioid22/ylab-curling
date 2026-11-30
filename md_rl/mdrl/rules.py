"""Mixed doubles rules of DigitalCurling4 (one end).

Sources (DigitalCurling4-Server, commit ec06aae):
  - src/domain/match_rules.py      : positioned stones, scoring
  - src/services/match_db.py       : end setup (who is hammer, power play)
  - src/routers/match.py           : execution noise, throw order, 10 shots per end
World Curling mixed doubles rule for the "modified free guard zone":
  no stone may be removed from play before the 4th delivered stone of an end.
  (The DC4 server applies it inside the closed simulator.so; to be verified.)

Stone layout used here (16 slots, same as the simulator):
  team t uses slots t*8 + k. k = 0 is the positioned stone, k = 1..5 are delivered stones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TEE_Y = 38.405
HOUSE_RADIUS = 1.829
STONE_RADIUS = 0.145
SCORE_DISTANCE = HOUSE_RADIUS + STONE_RADIUS

SHOTS_PER_END = 10          # 5 delivered stones per team
MODIFIED_FGZ_SHOTS = 3      # shots 0, 1, 2 may not remove any stone

# Execution noise of the default DC4 players (src/main.py)
SPEED_STD = 0.0076
ANGLE_STD = 0.0018
MAX_SPEED = 4.0
MIN_ABS_OMEGA = math.pi / 6
MAX_ABS_OMEGA = math.pi / 2

# Positioned stones (src/domain/match_rules.py)
MD_HOUSE_STONE = (0.0, 38.870)
MD_POWER_PLAY_HOUSE = (1.219, 38.260)
_GUARD_MARKS_Y = (35.205, 34.595, 33.985, 33.375)
MD_GUARD_STONE_Y = tuple(round(y + s * STONE_RADIUS, 3) for y in _GUARD_MARKS_Y for s in (1.0, -1.0))
MD_POWER_PLAY_GUARD = tuple((round(MD_POWER_PLAY_HOUSE[0] * y / TEE_Y, 3), y) for y in MD_GUARD_STONE_Y)


def slot(team: int, k: int) -> int:
    return team * 8 + k


@dataclass
class EndSetup:
    hammer: int = 1                 # team that throws second and owns the house stone
    power_play: str | None = None   # None, "left" or "right"
    pattern: int = 0                # 0..7, guard position

    @property
    def lead(self) -> int:
        return 1 - self.hammer


def positioned_stones(setup: EndSetup) -> tuple[np.ndarray, np.ndarray]:
    """Initial board of an end: hammer gets the house stone, lead gets the guard."""
    pos = np.zeros((16, 2), np.float32)
    present = np.zeros(16, bool)
    if setup.power_play in ("left", "right"):
        sign = -1.0 if setup.power_play == "left" else 1.0
        house = (sign * MD_POWER_PLAY_HOUSE[0], MD_POWER_PLAY_HOUSE[1])
        gx, gy = MD_POWER_PLAY_GUARD[setup.pattern]
        guard = (sign * gx, gy)
    else:
        house = MD_HOUSE_STONE
        guard = (0.0, MD_GUARD_STONE_Y[setup.pattern])
    pos[slot(setup.hammer, 0)] = house
    pos[slot(setup.lead, 0)] = guard
    present[slot(setup.hammer, 0)] = True
    present[slot(setup.lead, 0)] = True
    return pos, present


def shooter_slot(setup: EndSetup, shot: int) -> tuple[int, int]:
    """(team, slot) of the stone delivered at shot index 0..9. The lead throws first."""
    team = setup.lead if shot % 2 == 0 else setup.hammer
    return team, slot(team, shot // 2 + 1)


def modified_fgz_foul(shot: int, before: np.ndarray, after: np.ndarray, thrown: int) -> bool:
    """True if a stone that was in play is removed before the 4th delivered stone."""
    if shot >= MODIFIED_FGZ_SHOTS:
        return False
    was = before.copy()
    was[thrown] = False
    return bool(np.any(was & ~after))


def score_end(pos: np.ndarray, present: np.ndarray) -> tuple[int | None, int]:
    """(scoring team, points). (None, 0) for a blank end."""
    d = np.hypot(pos[:, 0], pos[:, 1] - TEE_Y)
    d = np.where(present, d, np.inf)
    order = np.argsort(d, kind="stable")
    if not np.isfinite(d[order[0]]) or d[order[0]] > SCORE_DISTANCE:
        return None, 0
    team = int(order[0] // 8)
    points = 0
    for i in order:
        if d[i] > SCORE_DISTANCE or int(i // 8) != team:
            break
        points += 1
    return team, points


def apply_noise(vx: float, vy: float, omega: float, rng: np.random.Generator) -> tuple[float, float, float]:
    """Execution noise as the DC4 server applies it (speed and release angle)."""
    speed = math.hypot(vx, vy)
    angle = math.atan2(vy, vx)
    speed = max(min(speed, MAX_SPEED) + rng.normal(0.0, SPEED_STD), 0.0)
    angle = angle + rng.normal(0.0, ANGLE_STD)
    return speed * math.cos(angle), speed * math.sin(angle), clamp_omega(omega)


def clamp_omega(omega: float) -> float:
    sign = 1.0 if omega >= 0 else -1.0
    return sign * min(max(abs(omega), MIN_ABS_OMEGA), MAX_ABS_OMEGA)
