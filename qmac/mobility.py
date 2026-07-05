"""3D Gauss-Markov mobility.

The whole trace is generated up front from a seed. That is deliberate: the
benchmark needs Q-MAC and CSMA to see *exactly* the same node positions at
every slot, otherwise you're comparing luck, not protocols.
"""

import numpy as np


def generate_traces(cfg):
    """Returns positions with shape (n_slots, n_drones, 3)."""
    rng = np.random.default_rng(cfg.seed)
    n, T = cfg.n_drones, cfg.n_slots
    ax, ay, az = cfg.area

    pos = np.empty((T, n, 3))
    pos[0, :, 0] = rng.uniform(0, ax, n)
    pos[0, :, 1] = rng.uniform(0, ay, n)
    pos[0, :, 2] = rng.uniform(cfg.min_altitude, az, n)

    # velocity vector per drone, updated with the classic Gauss-Markov recursion
    vel = rng.normal(0, cfg.speed_sigma, (n, 3))
    mean_vel = rng.normal(0, cfg.mean_speed / np.sqrt(3), (n, 3))

    a = cfg.alpha
    noise_scale = np.sqrt(1 - a * a) * cfg.speed_sigma

    lo = np.array([0.0, 0.0, cfg.min_altitude])
    hi = np.array([ax, ay, az])

    for t in range(1, T):
        vel = a * vel + (1 - a) * mean_vel + noise_scale * rng.normal(0, 1, (n, 3))
        pos[t] = pos[t - 1] + vel * cfg.mobility_dt

        # reflect off the arena walls instead of teleporting
        for axis in range(3):
            under = pos[t, :, axis] < lo[axis]
            over = pos[t, :, axis] > hi[axis]
            pos[t, under, axis] = 2 * lo[axis] - pos[t, under, axis]
            pos[t, over, axis] = 2 * hi[axis] - pos[t, over, axis]
            vel[under | over, axis] *= -1
            mean_vel[under | over, axis] *= -1

    return pos
