"""Radio propagation.

Free-space path loss plus log-normal shadowing. Nothing exotic -- the point
is that link quality is a continuous function of distance, so links flicker
in and out as drones move, which is exactly the failure mode the MAC layer
has to survive.
"""

import numpy as np


class Channel:
    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        # 32.44 constant is for d in km, f in MHz
        self._fspl_const = 32.44 + 20 * np.log10(cfg.freq_mhz)

    def rx_power(self, positions):
        """Pairwise received power matrix (dBm) for the current slot."""
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        dist = np.maximum(dist, 1.0)  # avoid the near-field singularity

        pl = self._fspl_const + 20 * np.log10(dist / 1000.0)
        shadow = self.rng.normal(0, self.cfg.shadowing_sigma_db, pl.shape)
        shadow = (shadow + shadow.T) / 2  # keep the channel reciprocal
        return self.cfg.tx_power_dbm - pl + shadow

    def matrices(self, positions):
        """Returns (link, interference) boolean matrices.

        link[i,j]      -> i and j can actually exchange packets
        interference[i,j] -> a transmission from i is strong enough at j to
                             corrupt whatever j is trying to receive, even if
                             it can't be decoded.
        """
        rx = self.rx_power(positions)
        link = rx >= self.cfg.rx_sensitivity_dbm
        interf = rx >= (self.cfg.rx_sensitivity_dbm - self.cfg.interference_margin_db)
        return link, interf
