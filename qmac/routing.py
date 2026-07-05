"""Hop-count routing over whatever links currently exist.

Rebuilt every `route_refresh_slots`. When a drone flies out of range the
next rebuild simply routes around it -- that is the "self-healing" part.
It's plain BFS because with 14 nodes anything fancier is showing off.
"""

from collections import deque
import numpy as np


def next_hop_table(link_matrix):
    """table[src, dst] = neighbour to forward to, or -1 if unreachable."""
    n = link_matrix.shape[0]
    table = np.full((n, n), -1, dtype=int)

    for dst in range(n):
        # BFS backwards from the destination
        parent_dist = np.full(n, -1)
        parent_dist[dst] = 0
        q = deque([dst])
        while q:
            u = q.popleft()
            for v in np.flatnonzero(link_matrix[u]):
                if parent_dist[v] == -1:
                    parent_dist[v] = parent_dist[u] + 1
                    q.append(v)

        # next hop from any src = any neighbour one step closer to dst
        for src in range(n):
            if src == dst or parent_dist[src] == -1:
                continue
            for v in np.flatnonzero(link_matrix[src]):
                if parent_dist[v] == parent_dist[src] - 1:
                    table[src, dst] = v
                    break
    return table


def route(table, link_matrix, src, dst, max_hops=None):
    """Trace the full path for visualisation. Returns [] if broken."""
    if max_hops is None:
        max_hops = table.shape[0]
    path = [src]
    cur = src
    for _ in range(max_hops):
        nxt = table[cur, dst]
        if nxt == -1:
            return []
        path.append(int(nxt))
        if nxt == dst:
            return path
        cur = nxt
    return []
