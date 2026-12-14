"""
Most-likely transmission routes between cities.

Edge model (taken directly from the simulator's exposure formula)
  The simulator exposes city j to  beta_j * sum_i C[j, i] * I_i / N_i  per day. So one
  infectious person in city i causes, per infectious period T,

      mu_ij = beta_j * S_j * C[j, i] * T / N_i        expected new infections in city j,

  computed separately for each mode (air, sea) from that mode's matrix, with today's
  travel scales, season and hygiene. The probability that this person seeds j at all is

      p_ij = 1 - exp(-(mu_air + mu_sea))

  and the cost of the hop is  -ln p_ij.  A route's cost is the sum of its hops, so the
  cheapest route is the most probable single chain of seedings (hops assumed independent).

Search
  Dijkstra (A* with a zero heuristic: with edge costs that are log-probabilities there is no
  cheap admissible estimate better than 0 on a graph this small). Alternative routes come
  from Yen's k-shortest-simple-paths (networkx).

This is in the spirit of the "effective distance" idea of Brockmann & Helbing, Science (2013),
"The Hidden Geometry of Complex, Network-Driven Contagion Phenomena": shortest paths on
-log(probability) edge weights approximate how contagion actually travels through a network.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np


MODES = ("air", "sea", "land")


@dataclass
class Hop:
    """One leg of a route: from city, to city and the travel mode."""
    src: int
    dst: int
    prob: float          # probability one infectious person in src seeds dst
    mode_code: int       # dominant mode of that exposure: 0 air, 1 sea, 2 land

    @property
    def mode(self) -> str:
        """Name of the travel mode of this leg (air, sea or land)."""
        return MODES[self.mode_code]


@dataclass
class Route:
    """A best path between two cities with its overall probability."""
    hops: list[Hop]
    prob: float          # product of hop probabilities

    @property
    def cities(self) -> list[int]:
        """City names along the route."""
        return [self.hops[0].src] + [h.dst for h in self.hops] if self.hops else []


def hop_probabilities(world, kind: str = "seed") -> tuple[np.ndarray, np.ndarray]:
    """
    (p, mode), both n x n with entry [i, j] = city i -> city j; `mode` holds the dominant travel mode
    of that link (0 air, 1 sea, 2 land).
    Uses the world's CURRENT conditions, so closing flights changes the routes.

    kind="seed" (default): p[i, j] = chance ONE infectious person in i seeds j (see module docstring).
        Validated: its route cost ranks cities by real arrival day (Spearman ~0.95).
    kind="flux": p[i, j] = share of city j's incoming travel contacts that come from i
        (rows of the travel matrix, normalised). Captures hubs: a chain through a big, well
        connected city beats a weak direct link.
        Tested and NOT better than the seed model here (it orders arrivals worse, rank ~0.5).
    Neither beats "everything is seeded directly by the origin" at naming the exact parent:
    early on the origin has far more infectious people than anyone else. For a prediction that
    accounts for who is infected right now, use next_seeders().
    """
    d, c = world.disease, world.conditions
    if kind == "flux":
        if world.layered:
            a = (world.air_eff * c.air_scale * c.mixing_scale).T       # [i, j] = air weight j <- i
            sh = (world.sea_eff * c.sea_scale * c.mixing_scale).T
            ld = (world.land_eff * c.land_scale * c.mixing_scale).T
        else:
            off = world.base_mixing - np.diag(np.diag(world.base_mixing))
            a, sh, ld = (off * c.mixing_scale).T, np.zeros_like(off), np.zeros_like(off)
        tot = a + sh + ld
        np.fill_diagonal(tot, 0.0)
        inflow = tot.sum(axis=0, keepdims=True)                     # total travel inflow into each j
        p = np.divide(tot, inflow, out=np.zeros_like(tot), where=inflow > 0)
        return p, np.argmax(np.stack([a, sh, ld]), axis=0)
    N = np.maximum(world.pop - world.D, 1).astype(float)
    beta_S = world.beta() * world.S                         # indexed by destination j
    T = d.infectious_days
    n = world.n

    def mu_for(M, scale):
        """Convert a mixing matrix into per-day hop probabilities for one travel mode."""
        return (M * scale * c.mixing_scale).T * beta_S[None, :] * T / N[:, None]   # [i, j] = M[j, i] ...

    if world.layered:
        mu_air = mu_for(world.air_eff, c.air_scale)
        mu_sea = mu_for(world.sea_eff, c.sea_scale)
        mu_land = mu_for(world.land_eff, c.land_scale)
    else:                                                   # legacy single matrix, counted as "air"
        off = world.base_mixing - np.diag(np.diag(world.base_mixing))
        mu_air, mu_sea, mu_land = mu_for(off, c.mixing_scale), np.zeros((n, n)), np.zeros((n, n))
    for m_ in (mu_air, mu_sea, mu_land):
        np.fill_diagonal(m_, 0.0)
    mu = mu_air + mu_sea + mu_land
    p = 1.0 - np.exp(-mu)
    return p, np.argmax(np.stack([mu_air, mu_sea, mu_land]), axis=0)


def _graph(p: np.ndarray) -> nx.DiGraph:
    """Build the weighted graph of hop probabilities used for the shortest-path search."""
    G = nx.DiGraph()
    n = p.shape[0]
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if i != j and p[i, j] > 0:
                G.add_edge(i, j, weight=-math.log(p[i, j]))
    return G


def most_likely_tree(p: np.ndarray, origin: int, hop_penalty: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Dijkstra from `origin`. Returns (chain_prob, parent): chain_prob[j] is the probability of the
    most likely seeding chain origin -> ... -> j, parent[j] its last hop's source (-1 for origin
    or unreachable). hop_penalty=1 gives Brockmann & Helbing's effective distance, d = 1 - ln P.
    """
    n = p.shape[0]
    cost = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=int)
    cost[origin] = 0.0
    heap = [(0.0, origin)]
    while heap:
        c, u = heapq.heappop(heap)
        if c > cost[u]:
            continue
        for v in range(n):
            if v != u and p[u, v] > 0:
                nc = c + hop_penalty - math.log(p[u, v])
                if nc < cost[v]:
                    cost[v], parent[v] = nc, u
                    heapq.heappush(heap, (nc, v))
    return np.exp(-cost), parent


def route_to(p: np.ndarray, mode: np.ndarray, origin: int, target: int, k: int = 3) -> list[Route]:
    """The k most likely distinct routes origin -> target (best first)."""
    if origin == target:
        return []
    G = _graph(p)
    routes = []
    try:
        for path in nx.shortest_simple_paths(G, origin, target, weight="weight"):
            hops = [Hop(a, b, float(p[a, b]), int(mode[a, b])) for a, b in zip(path, path[1:])]
            routes.append(Route(hops, float(np.prod([h.prob for h in hops]))))
            if len(routes) >= k:
                break
    except nx.NetworkXNoPath:
        pass
    return routes


def describe(route: Route, names: list[str]) -> str:
    """Describe a route as readable text."""
    parts = [names[route.hops[0].src]]
    for h in route.hops:
        parts.append(f"-({h.mode} {h.prob:.1%})-> {names[h.dst]}")
    return " ".join(parts) + f"   [chain {route.prob:.2%}]"


def next_seeders(world) -> dict[int, tuple[int, float, str]]:
    """
    Live forecast for every city with no infection yet: which currently infected city is most
    likely to seed it, and with what probability.
        {city: (best_source, share_of_its_seeding_risk, 'air' | 'sea' | 'land')}
    The weights are exactly the ones the simulator samples from (mixing * prevalence), so this
    is the best possible single-city guess for the next seeding event.
    """
    mix = world._effective_mixing()
    N = np.maximum(world.pop - world.D, 1)
    prev = world.I / N
    c = world.conditions
    out = {}
    for j in np.flatnonzero(world.cum_infections == 0):
        w = mix[j] * prev
        w[j] = 0.0
        if w.sum() <= 0:
            continue
        i = int(np.argmax(w))
        if world.layered:
            m = [world.air_eff[j, i] * c.air_scale, world.sea_eff[j, i] * c.sea_scale, world.land_eff[j, i] * c.land_scale]
            mode = MODES[int(np.argmax(m))]
        else:
            mode = "air"
        out[int(j)] = (i, float(w[i] / w.sum()), mode)
    return out