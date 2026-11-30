"""Sanity check and speed of the FCV1 binding."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build", "Release"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import dcsim

pos = np.zeros((16, 2), np.float32); present = np.zeros(16, bool)
for ccw in (True, False):
    vx, vy, w = dcsim.calculate_shot(0.0, dcsim.TEE_Y, 0.0, ccw)
    p, pr, steps = dcsim.simulate(pos, present, 0, vx, vy, w)
    print(f"draw to tee ccw={ccw}: v=({vx:.4f},{vy:.4f}) w={w:.4f} -> stop {p[0]} present={pr[0]} steps={steps}")

# effect of |omega| (DC4 allows pi/6..pi/2): same velocity, different spin magnitude
vx, vy, w = dcsim.calculate_shot(0.0, dcsim.TEE_Y, 0.0, True)
for mag in (np.pi/6, np.pi/3, np.pi/2):
    p, pr, _ = dcsim.simulate(pos, present, 0, vx, vy, mag)
    print(f"|w|={mag:.3f}: stop x={p[0,0]:+.3f} y={p[0,1]:.3f}")

# speed: single-thread draws with random targets
rng = np.random.default_rng(0)
N = 200
shots = [dcsim.calculate_shot(rng.uniform(-1.5, 1.5), rng.uniform(36.5, 40.0), 0.0, bool(rng.integers(2))) for _ in range(N)]
t = time.perf_counter()
for s in shots:
    dcsim.simulate(pos, present, 0, *s)
dt = time.perf_counter() - t
print(f"single thread: {dt/N*1000:.2f} ms/shot")

B = 2000
P = np.zeros((B, 16, 2), np.float32); PR = np.zeros((B, 16), bool)
S = np.array([shots[i % N] for i in range(B)], np.float32); SH = np.zeros(B, np.int32)
for nt in (1, os.cpu_count()):
    t = time.perf_counter(); dcsim.simulate_batch(P, PR, SH, S, n_threads=nt); dt = time.perf_counter() - t
    print(f"batch threads={nt}: {B/dt:.0f} shots/s")
