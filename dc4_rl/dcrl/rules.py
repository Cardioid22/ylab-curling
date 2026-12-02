"""Standard (4-player) curling rules of DigitalCurling4, one end.

Sources:
  DigitalCurling4-Server (commit ec06aae)
    - src/routers/match.py        : execution noise, throw order, 16 shots per end
    - src/domain/match_rules.py   : scoring
    - src/main.py                 : default player noise (all players identical)
  DigitalCurling core library (commit bc62fe3)
    - src/core/include/digitalcurling/rules/free_guard_zone.hpp
    - src/core/include/digitalcurling/rules/no_tick_shot.hpp
The DC4 server applies these rules inside the closed simulator.so. Checked
against it (tests/verify_server_sim.py, 2026-12):
  - the rules cover deliveries 0..4 of an end (World Curling five-rock rule)
  - free guard zone: a foul only when an opponent's guard is REMOVED from play
    (moving it out of the zone is allowed; same as DigitalCurling3, unlike the
    core header free_guard_zone.hpp)
  - free guard zone = outside the house with the stone centre short of the tee line
  - no-tick: the free guard zone rule above AND the no-tick condition
  - on a foul the board returns to the pre-shot state and the delivered stone is removed

Stone slots (same as the simulator, 16 slots): team t uses slots t*8 + k,
k = 0..7 is the k-th stone the team delivers in the end.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TEE_Y = 38.405
HOUSE_RADIUS = 1.829
STONE_RADIUS = 0.145
SCORE_DISTANCE = HOUSE_RADIUS + STONE_RADIUS

SHOTS_PER_END = 16          # 8 stones per team
RULE_SHOTS = 5              # deliveries 0..4 are covered by FGZ / no-tick

# Execution noise of the default DC4 players (src/main.py)
SPEED_STD = 0.0076
ANGLE_STD = 0.0018
MAX_SPEED = 4.0
MIN_ABS_OMEGA = math.pi / 6
MAX_ABS_OMEGA = math.pi / 2


def slot(team: int, k: int) -> int:
    return team * 8 + k


@dataclass
class EndSetup:
    hammer: int = 1                 # team that throws second (DC4: team1 in the first end)
    rule: str = "fgz"               # "fgz" (free guard zone) or "no_tick"
    rule_shots: int = RULE_SHOTS

    @property
    def lead(self) -> int:
        return 1 - self.hammer


def shooter_slot(setup: EndSetup, shot: int) -> tuple[int, int]:
    """(team, slot) of the stone delivered at shot index 0..15. The non-hammer team throws first."""
    team = setup.lead if shot % 2 == 0 else setup.hammer
    return team, slot(team, shot // 2)


def _in_house(p) -> bool:
    return math.hypot(p[0], p[1] - TEE_Y) < HOUSE_RADIUS + STONE_RADIUS


def _in_fgz(p) -> bool:
    # DC4 server: outside the house and the stone CENTRE short of the tee line
    # (the core header free_guard_zone.hpp uses the front edge; 1500 boundary cases decided this)
    return (not _in_house(p)) and p[1] < TEE_Y


def _on_center_line(p) -> bool:
    return abs(p[0]) < STONE_RADIUS


def rule_foul(setup: EndSetup, shot: int, team: int,
              before_pos, before_present, after_pos, after_present) -> bool:
    """Free guard zone / no-tick check as the DC4 server applies it (see module docstring)."""
    if shot >= setup.rule_shots:
        return False
    if setup.rule not in ("fgz", "no_tick"):
        raise ValueError(setup.rule)
    opp = 1 - team
    for k in range(8):
        i = slot(opp, k)
        if not before_present[i]:
            continue
        p = before_pos[i]
        if not _in_fgz(p):
            continue
        if not after_present[i]:
            return True                                  # guard removed (both rules)
        if setup.rule == "no_tick" and _on_center_line(p) and not _on_center_line(after_pos[i]):
            return True                                  # centre-line guard ticked off the line
    return False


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
