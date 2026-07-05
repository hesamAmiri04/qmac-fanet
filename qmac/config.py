"""Central place for simulation knobs.

I kept everything in one dataclass so a benchmark run can just clone the
config, flip the protocol name, and re-run on the same mobility trace.
"""

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    # swarm / arena
    n_drones: int = 14
    area: tuple = (500.0, 500.0, 120.0)   # metres (x, y, z)
    min_altitude: float = 20.0

    # Gauss-Markov mobility
    alpha: float = 0.85          # memory factor (0 = random walk, 1 = straight line)
    mean_speed: float = 12.0     # m/s -- fast quadcopters, this is what breaks CSMA
    speed_sigma: float = 3.0
    mobility_dt: float = 0.05    # seconds per slot (mobility updated every slot)

    # radio / PHY
    tx_power_dbm: float = 14.0
    freq_mhz: float = 2400.0
    rx_sensitivity_dbm: float = -78.0     # link exists above this
    interference_margin_db: float = 6.0   # weaker signals can still trash a reception
    shadowing_sigma_db: float = 2.0

    # traffic
    packet_rate: float = 0.06    # probability a node generates a packet each slot
    queue_limit: int = 24
    packet_ttl_slots: int = 900

    # routing
    route_refresh_slots: int = 40

    # Q-learning
    lr: float = 0.12
    gamma: float = 0.92
    eps_start: float = 0.35
    eps_min: float = 0.02
    eps_decay: float = 0.9994    # per decision, per agent

    # CSMA/CA baseline
    cw_min: int = 4
    cw_max: int = 64

    # run control
    n_slots: int = 16000
    seed: int = 7
    snapshot_slots: tuple = (500, 8000, 15500)

    def clone(self, **overrides):
        d = self.__dict__.copy()
        d.update(overrides)
        return SimConfig(**d)
