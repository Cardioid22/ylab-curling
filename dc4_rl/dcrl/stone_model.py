"""Policy / value network with stone-relative hits ("which stone to hit"), step 2 of 2026-12.

Same as dcrl.ppo_model except for the hit actions. Draws are unchanged (spin x 9 x 9 grid cell +
offset inside the cell). Hits no longer aim at a grid cell: the discrete choice names a stone in
the observation (own stones 0..7, opponent stones 8..15, each team sorted by distance to the tee,
the same order as dcrl.features.observe), and the continuous part says how to hit it.

Discrete choice d:
  d <  N_DRAW          : draw, (spin, cell) = divmod(d, N_CELL)
  d >= N_DRAW          : hit,  (spin, slot) = divmod(d - N_DRAW, N_SLOT); empty slots are masked out
The hit logits get a fixed offset (kind_offset) so that an untrained net throws draws and hits
half and half, as the grid model does.
Continuous part u (4 numbers, Gaussian, one mean vector per discrete choice):
  draw: u0, u1 = offset inside the cell (as in ppo_model), u2 unused, u3 = |angular velocity|
  hit : u0 = sideways offset from the stone centre, -1..1 -> -HIT_DX..HIT_DX (0 = full hit,
        +-2 stone radii = just touching), u1 unused, u2 = speed at the stone (HIT_SPEED),
        u3 = |angular velocity|
The aim point (stone x + offset, stone y) and the speed go through the same inverse model as the
grid hits (Action.velocity), so the hit candidates of the step-1 brute force (offsets 0, +-0.07,
+-0.14 m, speeds 0.5..3.8) are all inside this action space.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import rules
from .actions import Action
from .features import OBS_DIM, PER_STONE
from .ppo_model import GRID_X, GRID_Y, HIT_SPEED, N_CELL, N_CONT, X_HI, X_LO, Y_HI, Y_LO

N_SLOT = 16
N_DRAW = 2 * N_CELL
N_HIT = 2 * N_SLOT
N_DISC = N_DRAW + N_HIT
HIT_DX = 2 * rules.STONE_RADIUS


def slot_xy(obs: np.ndarray, slot: int) -> tuple[float, float]:
    b = slot * PER_STONE
    return float(obs[b]) * 2.4, float(obs[b + 1]) * 4.0 + rules.TEE_Y


def decode(d: int, u, obs: np.ndarray) -> Action:
    d = int(d)
    c = np.clip(np.asarray(u, np.float64), -1.0, 1.0)
    omega = rules.MIN_ABS_OMEGA + (c[3] + 1) / 2 * (rules.MAX_ABS_OMEGA - rules.MIN_ABS_OMEGA)
    if d < N_DRAW:
        spin, cell = divmod(d, N_CELL)
        ix, iy = divmod(cell, len(GRID_Y))
        tx = GRID_X[ix] + c[0] * (X_HI[ix] if c[0] > 0 else X_LO[ix])
        ty = GRID_Y[iy] + c[1] * (Y_HI[iy] if c[1] > 0 else Y_LO[iy])
        return Action(ccw=bool(spin), tx=float(tx), ty=float(ty), target_speed=0.0, omega_abs=float(omega))
    spin, slot = divmod(d - N_DRAW, N_SLOT)
    x, y = slot_xy(obs, slot)
    speed = HIT_SPEED[0] + (c[2] + 1) / 2 * (HIT_SPEED[1] - HIT_SPEED[0])
    return Action(ccw=bool(spin), tx=x + c[0] * HIT_DX, ty=y, target_speed=float(speed), omega_abs=float(omega))


def slot_mask(obs: torch.Tensor) -> torch.Tensor:
    """(B, OBS_DIM) -> (B, N_DISC) bool, True = allowed (draws always, hits only on present stones)."""
    present = obs[:, PER_STONE - 1:N_SLOT * PER_STONE:PER_STONE] > 0.5          # (B, 16)
    draws = torch.ones(obs.shape[0], N_DRAW, dtype=torch.bool, device=obs.device)
    return torch.cat([draws, present, present], 1)


def kind_offset(mask: torch.Tensor) -> torch.Tensor:
    """Fixed (not learned) logit offset so that, with equal raw logits, draws and hits each get half of the
    probability, as in the grid model (81 draw cells vs 81 hit cells per spin). Without it a board with
    4 stones would start with 8 hit options against 162 draws (5 %), and hits would hardly be explored."""
    n_hit = mask[:, N_DRAW:].sum(1, keepdim=True).clamp(min=1).float()
    off = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
    off[:, N_DRAW:] = math.log(N_DRAW) - torch.log(n_hit)
    return off


def cont_mask(d: torch.Tensor) -> torch.Tensor:
    hit = (d >= N_DRAW).float()
    m = torch.ones(d.shape[0], N_CONT, dtype=torch.float32, device=d.device)
    m[:, 1] = 1.0 - hit
    m[:, 2] = hit
    return m


class StoneActorCritic(nn.Module):
    actions = "stone"

    def __init__(self, hidden: int = 256, init_log_std: float = -0.5):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.logits = nn.Linear(hidden, N_DISC)
        self.mu = nn.Linear(hidden, N_DISC * N_CONT)
        self.value = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((N_CONT,), init_log_std))
        for m in (self.logits, self.mu):
            nn.init.orthogonal_(m.weight, 0.01)
            nn.init.zeros_(m.bias)

    def forward(self, obs):
        h = self.trunk(obs)
        mask = slot_mask(obs)
        logits = (self.logits(h) + kind_offset(mask)).masked_fill(~mask, -1e9)
        return logits, self.mu(h).view(-1, N_DISC, N_CONT), self.value(obs).squeeze(-1)

    def log_prob(self, obs, d, u):
        logits, mu, v = self(obs)
        logp_d = torch.log_softmax(logits, -1).gather(1, d[:, None]).squeeze(1)
        mu_d = mu[torch.arange(d.shape[0]), d]
        std = self.log_std.exp()
        lp_u = (-0.5 * ((u - mu_d) / std) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)) * cont_mask(d)
        ent = torch.distributions.Categorical(logits=logits).entropy()
        return logp_d + lp_u.sum(-1), ent, v

    def gaussian_entropy(self):
        return (0.5 + 0.5 * math.log(2 * math.pi) + self.log_std).sum()

    @torch.no_grad()
    def act(self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False):
        """Sample (or take the mode of) an action. Returns (d, u, log pi(d, u | s), V(s))."""
        o = torch.as_tensor(obs[None])
        logits, mu, v = self(o)
        lg = torch.log_softmax(logits[0], -1).numpy().astype(np.float64)
        p = np.exp(lg)
        d = int(np.argmax(lg)) if greedy else int(rng.choice(N_DISC, p=p / p.sum()))
        m = mu[0, d].numpy().astype(np.float64)
        log_std = self.log_std.numpy().astype(np.float64)
        u = m if greedy else m + np.exp(log_std) * rng.standard_normal(N_CONT)
        mask = cont_mask(torch.tensor([d]))[0].numpy().astype(np.float64)
        lp_u = (-0.5 * ((u - m) / np.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)) * mask
        return d, u.astype(np.float32), float(lg[d] + lp_u.sum()), float(v[0])
