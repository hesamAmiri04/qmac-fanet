"""Plots.

Three figures come out of a benchmark run:
  topology_snapshots.png  -- the swarm at three moments, links + a highlighted
                             multi-hop route that visibly re-routes over time
  benchmark.png           -- Q-MAC vs CSMA/CA on identical mobility
  qmac_learning.png       -- reward curve + what the agents actually learned
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import mac

QMAC_C = "#c2410c"
CSMA_C = "#475569"


def _rolling(x, w=400):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid")


# ----------------------------------------------------------------------
# topology / self-healing

def plot_topology(snapshots, area, path):
    fig = plt.figure(figsize=(16, 5.5))
    for k, (t, pos, link, demo) in enumerate(snapshots):
        ax = fig.add_subplot(1, len(snapshots), k + 1, projection="3d")

        # links
        n = pos.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                if link[i, j]:
                    ax.plot(*zip(pos[i], pos[j]), color="#94a3b8",
                            lw=0.7, alpha=0.55, zorder=1)

        # the demo route, drawn on top
        if demo:
            for a, b in zip(demo[:-1], demo[1:]):
                ax.plot(*zip(pos[a], pos[b]), color=QMAC_C, lw=2.6, zorder=3)
            ax.scatter(*pos[demo[0]], s=130, color="#16a34a", zorder=4,
                       edgecolors="k", label="src")
            ax.scatter(*pos[demo[-1]], s=130, color="#dc2626", zorder=4,
                       edgecolors="k", label="dst")

        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=45, color="#1d4ed8",
                   depthshade=False, zorder=2)
        for i in range(n):
            ax.text(pos[i, 0], pos[i, 1], pos[i, 2] + 6, str(i), fontsize=7)

        hops = max(len(demo) - 1, 0)
        ax.set_title(f"slot {t}   ({hops} hops)" if demo
                     else f"slot {t}   (route broken)", fontsize=11)
        ax.set_xlim(0, area[0]); ax.set_ylim(0, area[1]); ax.set_zlim(0, area[2])
        ax.set_xlabel("x [m]", fontsize=8); ax.set_ylabel("y [m]", fontsize=8)
        ax.set_zlabel("z [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0:
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Self-healing topology: same src/dst pair, route recomputed as the swarm moves",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# benchmark

def plot_benchmark(res_q, res_c, cfg, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # rolling link-layer throughput
    ax = axes[0, 0]
    ax.plot(_rolling(res_q.success_slot), color=QMAC_C, label="Q-MAC")
    ax.plot(_rolling(res_c.success_slot), color=CSMA_C, label="CSMA/CA")
    ax.set_title("Throughput (successful transmissions, rolling mean)")
    ax.set_xlabel("slot"); ax.set_ylabel("packets / slot")
    ax.legend(); ax.grid(alpha=0.3)

    # rolling collision rate
    ax = axes[0, 1]
    ax.plot(_rolling(res_q.collisions_slot), color=QMAC_C, label="Q-MAC")
    ax.plot(_rolling(res_c.collisions_slot), color=CSMA_C, label="CSMA/CA")
    ax.set_title("Collisions (rolling mean)")
    ax.set_xlabel("slot"); ax.set_ylabel("collisions / slot")
    ax.legend(); ax.grid(alpha=0.3)

    # cumulative end-to-end deliveries
    ax = axes[1, 0]
    ax.plot(np.cumsum(res_q.delivered_slot), color=QMAC_C, label="Q-MAC")
    ax.plot(np.cumsum(res_c.delivered_slot), color=CSMA_C, label="CSMA/CA")
    ax.set_title("Cumulative end-to-end deliveries")
    ax.set_xlabel("slot"); ax.set_ylabel("packets delivered")
    ax.legend(); ax.grid(alpha=0.3)

    # summary bars
    ax = axes[1, 1]
    labels = ["PDR", "collision rate\n(per tx)", "median e2e\ndelay (norm.)"]
    def triple(r):
        coll = r.collisions_slot.sum() / max(r.tx_slot.sum(), 1)
        med = np.median(r.e2e_delays) if r.e2e_delays else 0
        return [r.pdr, coll, med]
    vq, vc = triple(res_q), triple(res_c)
    # normalise delay so it fits on the same axis
    dmax = max(vq[2], vc[2], 1)
    vq[2] /= dmax; vc[2] /= dmax

    x = np.arange(3); w = 0.36
    bq = ax.bar(x - w / 2, vq, w, color=QMAC_C, label="Q-MAC")
    bc = ax.bar(x + w / 2, vc, w, color=CSMA_C, label="CSMA/CA")
    ax.bar_label(bq, fmt="%.2f", fontsize=8)
    ax.bar_label(bc, fmt="%.2f", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Summary (lower is better except PDR)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")

    fig.suptitle(f"Q-MAC vs CSMA/CA -- {cfg.n_drones} drones, identical Gauss-Markov mobility, seed {cfg.seed}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# what did the agents learn

def plot_learning(agents, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=[1.2, 1])

    # rolling reward, averaged across agents
    ax = axes[0]
    max_len = max(len(a.reward_log) for a in agents)
    acc = np.zeros(max_len); cnt = np.zeros(max_len)
    for a in agents:
        r = np.asarray(a.reward_log)
        acc[:len(r)] += r; cnt[:len(r)] += 1
    mean_r = acc / np.maximum(cnt, 1)
    ax.plot(_rolling(mean_r, 500), color=QMAC_C)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_title("Mean reward per decision (rolling, all agents)")
    ax.set_xlabel("decision #"); ax.set_ylabel("reward")
    ax.grid(alpha=0.3)

    # learned greedy policy: which action wins in each state
    ax = axes[1]
    qmean = np.mean([a.q for a in agents], axis=0)
    # collapse to the 8 (sensed x last_outcome) combos, max over queue pressure
    grid = np.zeros((2 * 4, 3))
    for s in range(2 * 4):
        grid[s] = qmean[s * 3:(s + 1) * 3].mean(axis=0)
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(3)); ax.set_xticklabels(mac.ACTION_NAMES, fontsize=8)
    outc = ["success", "collision", "defer", "none"]
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"{'idle' if s // 4 == 0 else 'busy'} / last={outc[s % 4]}"
                        for s in range(8)], fontsize=8)
    for s in range(8):
        ax.scatter(np.argmax(grid[s]), s, marker="*", s=110,
                   color="k", zorder=3)
    ax.set_title("Mean Q-values (star = greedy action)")
    fig.colorbar(im, ax=ax, shrink=0.85)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
