"""Game log format read by viewer/index.html ("dc4_rl.game/1").

{
  "format": "dc4_rl.game/1",
  "meta": {"teams": ["team0 name", "team1 name"], "rule": "fgz", "created": "...", ...},
  "ends": [
    {"end": 0, "hammer": 1, "score": [0, 2],          # points of team0, team1 in this end
     "shots": [
       {"shot": 0, "team": 0, "slot": 0,
        "intended": {"vx": .., "vy": .., "omega": .., "speed": .., "angle": ..},
        "actual":   {... same keys, after execution noise ...},
        "foul": false,
        "before": [[x, y] | null] * 16, "after": [[x, y] | null] * 16,
        "trajectory": [[t, [[slot, x, y], ...]], ...],   # moving stones, every 0.1 s (optional)
        "info": {...}                                    # free form (policy outputs etc.)
       }, ...]}
  ]
}
Angular velocity is in the simulator convention (counter-clockwise positive).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os

import numpy as np


def _board(pos, present):
    return [[round(float(p[0]), 4), round(float(p[1]), 4)] if ok else None for p, ok in zip(pos, present)]


def _shot_params(vx, vy, omega):
    return {"vx": round(float(vx), 5), "vy": round(float(vy), 5), "omega": round(float(omega), 5),
            "speed": round(math.hypot(vx, vy), 5), "angle": round(math.atan2(vy, vx), 6)}


class GameLog:
    def __init__(self, teams=("team0", "team1"), rule="fgz", **meta):
        self.data = {"format": "dc4_rl.game/1",
                     "meta": {"teams": list(teams), "rule": rule,
                              "created": _dt.datetime.now().isoformat(timespec="seconds"), **meta},
                     "ends": []}

    def begin_end(self, end: int, hammer: int):
        self.data["ends"].append({"end": end, "hammer": hammer, "score": [0, 0], "shots": []})

    def add_shot(self, shot, team, slot, intended, actual, foul, before_pos, before_present,
                 after_pos, after_present, trajectory=None, info=None):
        rec = {"shot": int(shot), "team": int(team), "slot": int(slot),
               "intended": _shot_params(*intended), "actual": _shot_params(*actual), "foul": bool(foul),
               "before": _board(before_pos, before_present), "after": _board(after_pos, after_present)}
        if trajectory is not None:
            rec["trajectory"] = [[round(float(t), 2), [[int(i), round(float(x), 4), round(float(y), 4)] for i, x, y in fr]]
                                 for t, fr in trajectory]
        if info:
            rec["info"] = info
        self.data["ends"][-1]["shots"].append(rec)

    def finish_end(self, score):
        self.data["ends"][-1]["score"] = [int(score[0]), int(score[1])]

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, separators=(",", ":"))
        return path
