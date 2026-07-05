#!/usr/bin/env python3
"""Run Q-MAC and CSMA/CA on the exact same mobility trace, print a summary
table and drop three figures into results/.

    python run_benchmark.py            # defaults
    python run_benchmark.py --drones 20 --slots 30000 --seed 3
"""

import argparse
import time
import numpy as np

from qmac.config import SimConfig
from qmac.mobility import generate_traces
from qmac.simulator import Simulation
from qmac import visualize


def summarize(name, s):
    coll = s.collisions_slot.sum()
    tx = s.tx_slot.sum()
    med = np.median(s.e2e_delays) if s.e2e_delays else float("nan")
    print(f"  {name:8s}  generated={s.generated:5d}  delivered={s.delivered:5d}  "
          f"PDR={s.pdr:5.1%}  collisions={coll:5d} ({coll / max(tx, 1):5.1%} of tx)  "
          f"median e2e delay={med:.0f} slots")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drones", type=int, default=None)
    p.add_argument("--slots", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = SimConfig()
    if args.drones: cfg = cfg.clone(n_drones=args.drones)
    if args.slots:  cfg = cfg.clone(n_slots=args.slots)
    if args.seed is not None: cfg = cfg.clone(seed=args.seed)

    print(f"generating mobility trace: {cfg.n_drones} drones, {cfg.n_slots} slots ...")
    traces = generate_traces(cfg)

    results = {}
    sims = {}
    for proto in ("qmac", "csma"):
        t0 = time.time()
        sim = Simulation(cfg, traces, proto)
        results[proto] = sim.run()
        sims[proto] = sim
        print(f"{proto} run finished in {time.time() - t0:.1f}s")

    print("\n=== results ===")
    summarize("Q-MAC", results["qmac"])
    summarize("CSMA/CA", results["csma"])

    q, c = results["qmac"], results["csma"]
    if c.pdr > 0:
        cr_q = q.collisions_slot.sum() / max(q.tx_slot.sum(), 1)
        cr_c = c.collisions_slot.sum() / max(c.tx_slot.sum(), 1)
        print(f"\n  PDR gain: {(q.pdr / c.pdr - 1):+.1%}   "
              f"collision rate per tx: {cr_c:.1%} -> {cr_q:.1%}   "
              f"median delay: {np.median(c.e2e_delays):.0f} -> {np.median(q.e2e_delays):.0f} slots")

    print("\nrendering figures -> results/")
    visualize.plot_topology(sims["qmac"].snapshots, cfg.area, "results/topology_snapshots.png")
    visualize.plot_benchmark(q, c, cfg, "results/benchmark.png")
    visualize.plot_learning(sims["qmac"].agents, "results/qmac_learning.png")
    print("done.")


if __name__ == "__main__":
    main()
