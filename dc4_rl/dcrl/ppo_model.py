"""Policy / value network for PPO with a hybrid (discrete + continuous) action.

Discrete choice d = (spin, kind, cell):
  spin  : cw / ccw
  kind  : 0 = stop at the target (draw / guard), 1 = pass the target with some speed (hit)
  cell  : 9 x 9 grid of target points over the play area (GRID_X x GRID_Y)
Continuous part u (4 numbers, Gaussian, one mean vector per discrete choice):
  u0, u1 : offset of the target inside the cell: -1 .. 0 .. +1 maps to the midpoint with the
           previous grid point .. the grid point .. the midpoint with the next grid point, so
           neighbouring cells meet and every point of the area can be aimed at
  u2     : speed at the target for a hit (0.5 .. 3.8); not used (masked) for kind = 0
  u3     : |angular velocity| (pi/6 .. pi/2)
log pi(a|s) = log p(d|s) + sum_j mask_j * log N(u_j | mu_j(s, d), sigma_j)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import rules
from .actions import Action
from .features import OBS_DIM

GRID_X = np.linspace(-2.0, 2.0, 9)
GRID_Y = np.array([33.0, 34.0, 35.0, 36.0, 36.9, 37.6, 38.4, 39.2, 40.0])


def _half_widths(g):
    """Distance from each grid point to the midpoint with its lower / upper neighbour."""
    d = np.diff(g) / 2
    return np.concatenate([[d[0]], d]), np.concatenate([d, [d[-1]]])


X_LO, X_HI = _half_widths(GRID_X)
Y_LO, Y_HI = _half_widths(GRID_Y)
N_CELL = len(GRID_X) * len(GRID_Y)
N_DISC = 2 * 2 * N_CELL
N_CONT = 4
HIT_SPEED = (0.5, 3.8)


def decode(d: int, u) -> Action:
    spin, rest = divmod(int(d), 2 * N_CELL)
    kind, cell = divmod(rest, N_CELL)
    ix, iy = divmod(cell, len(GRID_Y))
    c = np.clip(np.asarray(u, np.float64), -1.0, 1.0)
    tx = GRID_X[ix] + c[0] * (X_HI[ix] if c[0] > 0 else X_LO[ix])
    ty = GRID_Y[iy] + c[1] * (Y_HI[iy] if c[1] > 0 else Y_LO[iy])
    speed = HIT_SPEED[0] + (c[2] + 1) / 2 * (HIT_SPEED[1] - HIT_SPEED[0]) if kind == 1 else 0.0
    omega = rules.MIN_ABS_OMEGA + (c[3] + 1) / 2 * (rules.MAX_ABS_OMEGA - rules.MIN_ABS_OMEGA)
    return Action(ccw=bool(spin), tx=float(tx), ty=float(ty), target_speed=float(speed), omega_abs=float(omega))


def cont_mask(d: torch.Tensor) -> torch.Tensor:
    """(B,) discrete index -> (B, N_CONT) mask; the speed dimension only counts for hits."""
    kind = (d % (2 * N_CELL)) // N_CELL
    m = torch.ones(d.shape[0], N_CONT, dtype=torch.float32, device=d.device)
    m[:, 2] = kind.float()
    return m


class ActorCritic(nn.Module):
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
        return self.logits(h), self.mu(h).view(-1, N_DISC, N_CONT), self.value(obs).squeeze(-1)

    def log_prob(self, obs, d, u):
        logits, mu, v = self(obs)
        logp_d = torch.log_softmax(logits, -1).gather(1, d[:, None]).squeeze(1)
        mu_d = mu[torch.arange(d.shape[0]), d]
        std = self.log_std.exp()
        lp_u = (-0.5 * ((u - mu_d) / std) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)) * cont_mask(d)
        ent = torch.distributions.Categorical(logits=logits).entropy()          # discrete part only
        return logp_d + lp_u.sum(-1), ent, v

    def gaussian_entropy(self):
        """Entropy of the continuous part (state independent); not used in the loss by default."""
        return (0.5 + 0.5 * math.log(2 * math.pi) + self.log_std).sum()

    @torch.no_grad()
    def act(self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False):
        """Sample (or take the mode of) an action. Returns (d, u, log pi(d, u | s), V(s))."""
        logits, mu, v = self(torch.as_tensor(obs[None]))
        lg = torch.log_softmax(logits[0], -1).numpy().astype(np.float64)
        p = np.exp(lg)
        d = int(np.argmax(lg)) if greedy else int(rng.choice(N_DISC, p=p / p.sum()))
        m = mu[0, d].numpy().astype(np.float64)
        log_std = self.log_std.numpy().astype(np.float64)
        u = m if greedy else m + np.exp(log_std) * rng.standard_normal(N_CONT)
        mask = np.ones(N_CONT)
        mask[2] = float(((d % (2 * N_CELL)) // N_CELL) == 1)
        lp_u = (-0.5 * ((u - m) / np.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)) * mask
        return d, u.astype(np.float32), float(lg[d] + lp_u.sum()), float(v[0])
