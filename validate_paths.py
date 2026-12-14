"""
Does the most-likely-route search predict what the simulator actually does?

For every origin city and disease, run stochastic simulations and compare
  (1) PARENT: the predicted parent of each city (last hop of the most likely chain) with the
      city that actually seeded it (World.first_source);
  (2) ORDER: the predicted chain probability with the real first-infection day (Spearman rank).
Baselines for (1): "everything seeded directly by the origin", and a random infected city.

    python3 validate_paths.py
"""

import numpy as np
from scipy.stats import spearmanr

from pathfinding import hop_probabilities, most_likely_tree
from presets import DISEASES, demo_cities, load_network
from simulator import Conditions, World

DAYS, RUNS = 150, 40


def run(disease, kind, hop_penalty):
    """Run the route checks and print the results."""
    net, cities = load_network(), demo_cities()
    names = [c.name for c in cities]
    n = len(cities)
    hit = {"model": 0, "origin": 0, "random": 0}
    total = 0
    rhos = []
    rng = np.random.default_rng(0)
    for o in range(n):
        w0 = World(cities, DISEASES[disease], Conditions(), air=net["air"], sea=net["sea"], seed=0)
        w0.reset(patient_zero=o, initial_infected=10)
        p, _ = hop_probabilities(w0, kind)
        prob, parent = most_likely_tree(p, o, hop_penalty)
        days_all = []
        for s in range(RUNS):
            w = World(cities, DISEASES[disease], Conditions(), air=net["air"], sea=net["sea"], seed=1000 * o + s)
            w.reset(seed=1000 * o + s, patient_zero=o, initial_infected=10)
            w.step(DAYS)
            for c in range(n):
                if c == o or w.first_source[c] < 0:
                    continue
                total += 1
                hit["model"] += int(w.first_source[c] == parent[c])
                hit["origin"] += int(w.first_source[c] == o)
                earlier = [k for k in range(n) if k != c and w.first_infection_day[k] >= 0
                           and w.first_infection_day[k] <= w.first_infection_day[c]]
                hit["random"] += int(rng.choice(earlier) == w.first_source[c]) if earlier else 0
            d = np.where(w.first_infection_day < 0, DAYS, w.first_infection_day).astype(float)
            days_all.append(d)
        mean_day = np.mean(days_all, axis=0)
        mask = np.arange(n) != o
        rhos.append(spearmanr(-np.log(prob[mask]), mean_day[mask])[0])
    return {k: v / total for k, v in hit.items()}, float(np.mean(rhos)), total


def live_forecast(disease, runs=25):
    """Day by day: forecast the seeder of every uninfected city, then check it at its first infection."""
    from pathfinding import next_seeders
    net, cities = load_network(), demo_cities()
    n = len(cities)
    rng = np.random.default_rng(1)
    hit = hit_origin = total = 0
    top_share = []
    for o in range(n):
        for s in range(runs):
            w = World(cities, DISEASES[disease], Conditions(), air=net["air"], sea=net["sea"], seed=7000 + 100 * o + s)
            w.reset(seed=7000 + 100 * o + s, patient_zero=o, initial_infected=10)
            for _ in range(DAYS):
                before = w.first_source.copy()
                forecast = next_seeders(w)
                w.step(1)
                for j in np.flatnonzero((before < 0) & (w.first_source >= 0)):
                    if j in forecast:
                        total += 1
                        hit += int(forecast[j][0] == w.first_source[j])
                        hit_origin += int(w.first_source[j] == o)
                        top_share.append(forecast[j][1])
    return hit / total, hit_origin / total, float(np.mean(top_share)), total


if __name__ == "__main__":
    print(f"{DAYS} days, {RUNS} runs per origin, 12 origins. 'parent match' = predicted last hop equals the true seeder")
    variants = [("seed (1 person)", "seed", 0.0), ("flux share", "flux", 0.0), ("flux + hop penalty 1", "flux", 1.0)]
    print(f"{'disease':10s}{'variant':24s}{'parent match':>14s}{'origin-only':>13s}{'random':>9s}{'rank corr':>11s}")
    for d in ("influenza", "covid", "measles", "cholera"):
        for label, kind, pen in variants:
            hit, rho, tot = run(d, kind, pen)
            print(f"{d:10s}{label:24s}{hit['model']:>14.0%}{hit['origin']:>13.0%}{hit['random']:>9.0%}{rho:>11.2f}")

    print()
    print(f"{'live forecast (who seeds each uninfected city next)':54s}{'accuracy':>10s}{'origin-only':>13s}{'mean stated prob':>18s}")
    for d in ("influenza", "covid", "measles", "cholera"):
        acc, org, share, tot = live_forecast(d)
        print(f"{d:54s}{acc:>10.0%}{org:>13.0%}{share:>18.0%}   (n={tot})")