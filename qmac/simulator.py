"""The actual simulation loop.

Slotted time. Every slot:
  1. drones move (positions come from the pre-generated trace)
  2. links are re-evaluated, routes refreshed on a timer
  3. traffic is generated
  4. every agent senses the channel and decides: transmit or hold
  5. simultaneous transmissions in range of the same receiver collide
  6. agents get their feedback (this is where Q-MAC learns)

The same loop runs both protocols; only the agent class changes.
"""

import numpy as np
from collections import deque

from .channel import Channel
from .routing import next_hop_table, route
from . import mac


class Stats:
    def __init__(self, n_slots):
        self.generated = 0
        self.delivered = 0
        self.dropped_queue = 0
        self.dropped_ttl = 0
        self.collisions_slot = np.zeros(n_slots, dtype=np.int32)
        self.success_slot = np.zeros(n_slots, dtype=np.int32)      # link-level hops
        self.delivered_slot = np.zeros(n_slots, dtype=np.int32)    # end-to-end
        self.tx_slot = np.zeros(n_slots, dtype=np.int32)
        self.e2e_delays = []

    @property
    def pdr(self):
        return self.delivered / max(self.generated, 1)


class Simulation:
    def __init__(self, cfg, traces, protocol):
        self.cfg = cfg
        self.traces = traces
        self.protocol = protocol
        self.rng = np.random.default_rng(cfg.seed + 1000)  # decoupled from mobility
        self.channel = Channel(cfg, np.random.default_rng(cfg.seed + 2000))

        agent_cls = mac.QMacAgent if protocol == "qmac" else mac.CsmaCaAgent
        self.agents = [agent_cls(cfg, np.random.default_rng(cfg.seed + 3000 + i))
                       for i in range(cfg.n_drones)]

        self.queues = [deque() for _ in range(cfg.n_drones)]
        self.stats = Stats(cfg.n_slots)
        self.snapshots = []   # (slot, positions, link_matrix, example_route)

    # ------------------------------------------------------------------

    def run(self):
        cfg = self.cfg
        prev_tx = set()
        table = None
        link = interf = None

        for t in range(cfg.n_slots):
            pos = self.traces[t]
            link, interf = self.channel.matrices(pos)

            if table is None or t % cfg.route_refresh_slots == 0:
                table = next_hop_table(link)

            self._generate_traffic(t)

            # --- sensing: did anything transmit last slot within earshot? ---
            sensed = np.full(cfg.n_drones, mac.IDLE)
            for j in prev_tx:
                sensed[interf[j]] = mac.BUSY

            # --- decisions ---
            transmitters = {}   # node -> (receiver, packet)
            deferred = []
            for i, agent in enumerate(self.agents):
                q = self.queues[i]
                if not q:
                    agent.decide(sensed[i], 0)
                    continue
                dst = q[0][0]
                nxt = table[i, dst]
                if nxt == -1:
                    continue    # no route right now; packet waits for topology to heal
                if agent.decide(sensed[i], len(q)):
                    transmitters[i] = (int(nxt), q[0])
                    self.stats.tx_slot[t] += 1
                else:
                    deferred.append(i)

            # --- resolve the slot ---
            outcomes = self._resolve(t, transmitters, link, interf)

            # --- feedback ---
            tx_now = set(transmitters)
            sensed_next = np.full(cfg.n_drones, mac.IDLE)
            for j in tx_now:
                sensed_next[interf[j]] = mac.BUSY

            for i, out in outcomes.items():
                self.agents[i].feedback(out, sensed_next[i], len(self.queues[i]))
            for i in deferred:
                self.agents[i].feedback(mac.OUT_DEFER, sensed_next[i], len(self.queues[i]))

            prev_tx = tx_now

            if t % 120 == 0:
                self._expire_ttl(t)

            if t in cfg.snapshot_slots:
                self._take_snapshot(t, pos, link, table)

        return self.stats

    # ------------------------------------------------------------------

    def _generate_traffic(self, t):
        cfg = self.cfg
        births = self.rng.random(cfg.n_drones) < cfg.packet_rate
        for i in np.flatnonzero(births):
            self.stats.generated += 1
            if len(self.queues[i]) >= cfg.queue_limit:
                self.stats.dropped_queue += 1
                continue
            dst = int(self.rng.integers(cfg.n_drones - 1))
            if dst >= i:
                dst += 1
            self.queues[i].append((dst, t))

    def _resolve(self, t, transmitters, link, interf):
        outcomes = {}
        for i, (rx, pkt) in transmitters.items():
            ok = True
            if rx in transmitters:
                ok = False                      # receiver is busy talking (half duplex)
            elif not link[i, rx]:
                ok = False                      # link died since the route was computed
            else:
                for j in transmitters:
                    if j != i and interf[j, rx]:
                        ok = False              # somebody else is shouting over us
                        break

            if ok:
                outcomes[i] = mac.OUT_SUCCESS
                self.stats.success_slot[t] += 1
                self.queues[i].popleft()
                dst, birth = pkt
                if rx == dst:
                    self.stats.delivered += 1
                    self.stats.delivered_slot[t] += 1
                    self.stats.e2e_delays.append(t - birth)
                elif len(self.queues[rx]) < self.cfg.queue_limit:
                    self.queues[rx].append(pkt)
                else:
                    self.stats.dropped_queue += 1
            else:
                outcomes[i] = mac.OUT_COLLISION
                self.stats.collisions_slot[t] += 1
        return outcomes

    def _expire_ttl(self, t):
        ttl = self.cfg.packet_ttl_slots
        for q in self.queues:
            while q and t - q[0][1] > ttl:
                q.popleft()
                self.stats.dropped_ttl += 1

    def _take_snapshot(self, t, pos, link, table):
        # pick a demo route between the two drones furthest apart, so the
        # topology plots have an interesting multi-hop path to highlight
        d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
        src, dst = np.unravel_index(np.argmax(d), d.shape)
        demo = route(table, link, int(src), int(dst))
        self.snapshots.append((t, pos.copy(), link.copy(), demo))
