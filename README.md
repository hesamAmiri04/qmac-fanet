# Q-MAC: Multi-Agent RL Medium Access Control for Drone Swarms

An event-driven FANET simulator where every drone runs its own Q-learning
agent to decide *when to transmit*. No central coordinator, no parameter
sharing between agents, no global channel schedule. Each drone only sees
what it can physically sense: is the channel busy, did my last packet get
through, how backed up is my queue. That's the whole state.

The baseline it's benchmarked against is textbook CSMA/CA with binary
exponential backoff, run on the exact same mobility trace. Same seed, same
positions at every slot. Any difference in the numbers is the MAC protocol,
not luck.

## Why CSMA falls apart here

Drones at 12 m/s tear through each other's radio range in seconds. Two
things go wrong:

1. **Hidden terminals everywhere.** Carrier sensing only tells you about
   transmitters *you* can hear. In a sparse 3D swarm, the node that kills
   your packet is usually one you can't hear at all. CSMA's answer
   (double the contention window and pray) punishes the victim, not the
   cause.
2. **Backoff state goes stale.** By the time a node has crawled through a
   CW=64 backoff, the topology that caused the collision is gone. The
   protocol is always fighting the previous network.

Q-MAC sidesteps both by learning a *policy* instead of following a fixed
rule: which local observations actually predict a successful transmission
around here, lately. When the answer changes (it does, constantly), the
Q-values drift with it.

## Results

One run, 14 drones, 16,000 slots, seed 7:

| metric | CSMA/CA | Q-MAC |
|---|---|---|
| packet delivery ratio | 24.5% | **52.0%** (+112%) |
| collision rate per tx | 63.7% | **50.1%** |
| median end-to-end delay | 708 slots | **264 slots** |

The interesting part isn't just that Q-MAC wins, it's *how*. Look at
`results/qmac_learning.png`: the agents converge on transmitting
aggressively after a success on an idle channel, and taking the long
backoff right after a collision. Nobody told them that. It falls out of a
three-line reward function (+1 success, -1 collision, small tax for
sitting on a queue).

## Project layout

```
qmac/
  config.py      all the knobs in one dataclass
  mobility.py    3D Gauss-Markov traces, pre-generated so both protocols
                 fly the identical paths
  channel.py     free-space path loss + log-normal shadowing; produces the
                 link matrix (can decode) and interference matrix (can jam)
  mac.py         QMacAgent and CsmaCaAgent behind the same 2-method interface
  routing.py     hop-count BFS routing, rebuilt every 40 slots -- this is
                 what makes the topology "self-heal" around dead links
  simulator.py   the slotted loop: move, sense, decide, collide, learn
  visualize.py   the three output figures
run_benchmark.py
```

## Running it

Needs numpy and matplotlib, nothing else.

```
python run_benchmark.py
python run_benchmark.py --drones 20 --slots 30000 --seed 3
```

Takes a few seconds and writes three PNGs into `results/`:

- **topology_snapshots.png** -- the swarm at three moments in time. The
  orange path is the route between the same two far-apart drones,
  recomputed as links break. You can watch it go 5 hops, then 2, then 3.
- **benchmark.png** -- throughput, collisions, cumulative deliveries and a
  summary bar chart, both protocols overlaid.
- **qmac_learning.png** -- mean reward per decision (should climb and
  cross zero) and a heatmap of the learned Q-values per state, with the
  greedy action starred.

## Design notes, honestly

- The state space is tiny (24 states) on purpose. A bigger state means
  slower convergence, and in a network this dynamic the environment shifts
  faster than a large table can fill in. Small and reactive beats big and
  stale.
- Collisions are modelled at the *receiver*, using a separate interference
  matrix with a 6 dB margin below decode sensitivity. That's what actually
  creates the hidden terminal problem; if you only check links you never
  see it.
- Q-MAC still collides half the time. The channel is genuinely
  oversubscribed at this traffic load; the win comes from colliding on the
  *right* slots and never wasting an idle one. Drop `packet_rate` in the
  config and the gap narrows -- CSMA is fine when nobody is talking.
- Rewards for a slot are only applied after that slot resolves, so agents
  learn from real outcomes (implicit ACKs), not from what they hoped
  would happen.
