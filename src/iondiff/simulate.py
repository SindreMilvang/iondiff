"""Brownian dynamics of non-interacting particles (overdamped Langevin).

Units are whatever you choose, as long as they are consistent. Reduced units
(D = 1) are the default: lengths in sqrt(D t0), times in t0.
"""

import numpy as np


def euler_maruyama_step(x, drift, D, dt, rng):
    """One step of dx = drift dt + sqrt(2 D) dW

    x : (N, d) positions
    drift: (d,) velocity

    returns a NEW (N, d) array
    """
    noise = rng.standard_normal(x.shape)
    return x + drift*dt + np.sqrt(2*D*dt)*noise

def simulate(n_particles=1000, dim=2, D=1.0, drift=None, dt=0.01, n_steps=100, seed=0):
    """Simulate independent particles, all starting at the origin.

    Returns:

    times : (n_steps + 1,)
    positions : (n_steps + 1, n_particles, dim)
    """
    drift = np.zeros(dim) if drift is None else np.asarray(drift, dtype=float)
    if D < 0 or dt <= 0:
            raise ValueError("need D >= 0 and dt > 0")
    if drift.shape != (dim,):
        raise ValueError(f"drift must have shape ({dim},), got {drift.shape}")

    rng = np.random.default_rng(seed) # created ONCE, the only source of randomness
    times = dt * np.arange(n_steps + 1)
    x = np.zeros((n_steps + 1, n_particles, dim))
    for n in range(n_steps):
        x[n+1] = euler_maruyama_step(x[n], drift, D, dt, rng)
    return times, x

