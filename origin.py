"""
Where should the plague start? (the "choose your starting country" decision)

A small supervised model, trained on simulated games:

  1. For every disease and every city, play several full games with the trained plague agent
     starting there and record the return.   (collect)
  2. Describe each (disease, city) with a few features, several of them from the PATHFINDING module:
         reach      sum over cities of the probability of the most likely seeding chain from this
                    city (Dijkstra on -ln p edges): "how much of the network can this city seed?"
         log_pop    log population            hub   air-travel connectivity of the city
         sanit      sanitation                oral  (1 - sanitation) x the disease's fecal-oral share
     plus a per-disease intercept.
  3. Fit ridge regression (closed form, numpy) from features to return.      (fit)
  4. Rank the cities by predicted return: the AI picks the best; the player sees the ranking.

The model is saved as data/origin_model.json. Honest limits: it was fit on a few dozen
(disease, city) averages, ignores the sliders and the season, and is checked with
leave-one-city-out cross-validation (printed by main()). Without a saved model, rank() falls back to
the pathfinding `reach` score alone.
"""

from __future__ import annotations

import json
import os

import numpy as np

from env import OutbreakEnv
from pathfinding import hop_probabilities, most_likely_tree
from presets import DISEASES

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(ROOT, "data", "origin_model.json")
FEATURES = ["reach", "log_pop", "hub", "sanit", "oral", "land"]


def features(disease: str, env: OutbreakEnv | None = None) -> np.ndarray:
    """(n_cities, len(FEATURES)) raw feature matrix for one disease at neutral conditions."""
    env = env or OutbreakEnv(defender="none")
    env.reset(seed=0, options=dict(disease=disease, start_city=0, hygiene=0.0, air_scale=1.0, sea_scale=1.0))
    w = env.world
    p, _ = hop_probabilities(w, "seed")
    rows = []
    air_out = env.network["air"].sum(axis=1) if env.network else np.ones(env.n)
    land_out = env.network["land"].sum(axis=1) if env.network else np.zeros(env.n)
    oral = DISEASES[disease].oral_share
    for i, c in enumerate(env.cities):
        prob, _ = most_likely_tree(p, i)
        reach = float(prob.sum() - prob[i])                  # expected number of other cities reached
        rows.append([reach, np.log(c.population), float(air_out[i] / air_out.mean()),
                     c.sanitation, (1.0 - c.sanitation) * oral, float(land_out[i] / max(land_out.mean(), 1e-9))])
    return np.array(rows)


def collect(plague_model, episodes: int = 6, seed: int = 4242, progress=None) -> dict:
    """{disease: [mean return for each city]} from the trained agent (the slow step: a few minutes)."""
    env = OutbreakEnv(defender="scripted")
    out = {}
    total, done = len(DISEASES) * env.n * episodes, 0
    for d in DISEASES:
        out[d] = []
        for city in range(env.n):
            rets = []
            for k in range(episodes):
                obs, _ = env.reset(seed=seed + k, options=dict(disease=d, start_city=city, hygiene=0.2))
                total_r, term, trunc = 0.0, False, False
                while not (term or trunc):
                    a, _ = plague_model.predict(obs, action_masks=env.action_masks(), deterministic=True)
                    obs, r, term, trunc, _ = env.step(int(a))
                    total_r += r
                rets.append(total_r)
                done += 1
                if progress:
                    progress(done, total)
            out[d].append(float(np.mean(rets)))
    return out


def _design(feats: dict, diseases: list[str], mu=None, sd=None):
    """Build the ridge-regression design matrix (features plus a bias column)."""
    X = np.vstack([feats[d] for d in diseases])
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    onehot = np.vstack([np.tile(np.eye(len(DISEASES))[list(DISEASES).index(d)], (len(feats[d]), 1)) for d in diseases])
    return np.hstack([Z, onehot]), mu, sd


def fit(returns: dict, ridge: float = 1.0) -> dict:
    """Fit the ridge model and report leave-one-city-out cross-validation."""
    diseases = list(DISEASES)
    feats = {d: features(d) for d in diseases}
    X, mu, sd = _design(feats, diseases)
    y = np.concatenate([returns[d] for d in diseases])
    A = X.T @ X + ridge * np.eye(X.shape[1])
    wts = np.linalg.solve(A, X.T @ y)
    # leave-one-city-out cross-validation: how well does it rank a city it has never seen?
    n = len(returns[diseases[0]])
    preds = np.zeros_like(y)
    for hold in range(n):
        idx = np.array([k * n + hold for k in range(len(diseases))])
        keep = np.setdiff1d(np.arange(len(y)), idx)
        w_h = np.linalg.solve(X[keep].T @ X[keep] + ridge * np.eye(X.shape[1]), X[keep].T @ y[keep])
        preds[idx] = X[idx] @ w_h
    cv_corr = float(np.corrcoef(preds, y)[0, 1])
    # does the model pick a good city? compare its top choice with the true best, per disease
    regret = []
    for k, d in enumerate(diseases):
        sl = slice(k * n, (k + 1) * n)
        regret.append(float(y[sl].max() - y[sl][np.argmax(preds[sl])]))
    return dict(features=FEATURES, weights=wts.tolist(), mu=mu.tolist(), sd=sd.tolist(), diseases=diseases,
                cv_correlation=cv_corr, cv_mean_regret=float(np.mean(regret)),
                train_returns=returns, ridge=ridge)


def save(model: dict, path: str = MODEL_FILE) -> None:
    """Save the fitted start-city model to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(model, open(path, "w"), indent=1)


def load(path: str = MODEL_FILE) -> dict | None:
    """Load the fitted start-city model from JSON."""
    return json.load(open(path)) if os.path.exists(path) else None


def rank(disease: str, model: dict | None = None, env: OutbreakEnv | None = None):
    """[(city index, predicted return or reach score)] best first, and a label saying which was used."""
    F = features(disease, env)
    model = model if model is not None else load()
    if model is None:
        order = np.argsort(-F[:, 0])
        return [(int(i), float(F[i, 0])) for i in order], "pathfinding reach score"
    mu, sd = np.array(model["mu"]), np.array(model["sd"])
    onehot = np.eye(len(DISEASES))[list(DISEASES).index(disease)]
    X = np.hstack([(F - mu) / sd, np.tile(onehot, (len(F), 1))])
    pred = X @ np.array(model["weights"])
    order = np.argsort(-pred)
    return [(int(i), float(pred[i])) for i in order], "learned origin model"


def main():
    """Collect rollouts, fit the start-city advisor and print its quality."""
    from sb3_contrib import MaskablePPO
    from train import PLAGUE_PATH
    model = MaskablePPO.load(PLAGUE_PATH)
    print("collecting rollouts ...", flush=True)
    ret = collect(model, episodes=5, progress=lambda a, b: print(f"  {a}/{b}", flush=True) if a % 60 == 0 else None)
    m = fit(ret)
    save(m)
    print(f"leave-one-city-out correlation {m['cv_correlation']:.2f}, mean regret of the chosen city {m['cv_mean_regret']:.3f}")
    names = [c.name for c in OutbreakEnv(defender="none").cities]
    for d in DISEASES:
        r, how = rank(d, m)
        print(d, "->", ", ".join(f"{names[i]} ({v:.2f})" for i, v in r[:3]))


if __name__ == "__main__":
    main()