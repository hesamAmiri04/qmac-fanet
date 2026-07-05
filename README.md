# Multi-Agent Reinforcement Learning MAC Protocol for FANETs (Q-MAC)

## Project Overview

This project is an advanced, event-driven network simulation designed to solve a critical bottleneck in autonomous drone swarms: channel contention and packet collisions in highly dynamic environments.

Traditional Medium Access Control (MAC) protocols (like Carrier-Sense Multiple Access) fail in Flying Ad-Hoc Networks (FANETs) due to the high speed of the drones, the "hidden terminal problem," and rapidly breaking network links. This project implements a decentralized Multi-Agent Reinforcement Learning (MARL) framework where each drone acts as an autonomous AI agent. Using Q-Learning, individual drones learn optimal transmission strategies and dynamic channel back-off timing based on localized network feedback, significantly increasing the swarm's throughput without requiring a centralized coordinator.

## Technical Features

- **AI-Driven Channel Allocation:** Replaced rigid, static exponential back-off algorithms with a Reinforcement Learning agent executing a custom reward system based on channel states (Idle, Busy, Collision).
- **Cross-Layer Optimization:** Integrates physical/link-layer metrics (3D Gauss-Markov mobility, signal attenuation, Euclidean distance) with network routing parameters to maximize packet delivery ratios.
- **Self-Healing Topology:** Built a dynamic graph visualization that demonstrates how the multi-hop routing framework automatically recalculates data paths when highly mobile drone nodes drop links or encounter severe interference.
- **Comparative Benchmarking Engine:** Features a simulation framework that tests the custom AI-MAC model against standard legacy protocols under identical mobility paths to isolate performance gains.

## Results

One benchmark run (14 drones, 16,000 slots, identical Gauss-Markov mobility for both protocols):

| Metric | CSMA/CA | Q-MAC |
|---|---|---|
| Packet delivery ratio | 24.5% | **52.0%** (+112%) |
| Collision rate per transmission | 63.7% | **50.1%** |
| Median end-to-end delay | 708 slots | **264 slots** |

![Benchmark results](results/benchmark.png)
![Self-healing topology](results/topology_snapshots.png)
![Learned Q-MAC policy](results/qmac_learning.png)

## Running it

Needs Python 3 with numpy and matplotlib, nothing else.

    pip3 install numpy matplotlib
    python3 run_benchmark.py
    python3 run_benchmark.py --drones 20 --slots 30000 --seed 3

Takes a few seconds and writes the three figures into results/.
