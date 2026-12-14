"""
Train the two agents and compare them with simple baselines.

  plague agent  MaskablePPO choosing which traits to buy / sell        -> models/plague_agent.zip
  cure director MaskablePPO choosing research, surveillance, closures  -> models/cure_director.zip

They are trained alternately (a simple form of self-play):
    round 0   plague vs scripted / random directors, then director vs the new plague agent
    round 1+  plague vs the latest director (mixed with the others), then director vs the new plague agent
Mixing opponents keeps each agent from overfitting to one opponent.

    python3 train.py --rounds 2 --plague-steps 150000 --director-steps 100000
    python3 train.py --eval-only
The game's menu can also train both agents (no terminal needed): see train_agents().
"""

import argparse
import os
import shutil
import time

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from defender_env import DefenderEnv
from env import OutbreakEnv, WAIT
from presets import DISEASES

ROOT = os.path.dirname(os.path.abspath(__file__))
PLAGUE_PATH = os.path.join(ROOT, "models", "plague_agent")
DIRECTOR_PATH = os.path.join(ROOT, "models", "cure_director")

PPO_KW = dict(n_steps=1024, batch_size=256, n_epochs=8, gamma=0.995, gae_lambda=0.95,
              learning_rate=3e-4, ent_coef=0.01,
              policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))


def model_policy(model):
    """MaskablePPO -> callable(obs, mask) -> action, used as the opponent inside an environment."""
    return lambda obs, mask: int(model.predict(obs, action_masks=mask, deterministic=False)[0])


def make_plague_env(director_model=None):
    """Build one plague-training environment."""
    env = OutbreakEnv(randomize=True, defender="mixed", allow_selling=True)
    if director_model is not None:
        env.defender_policy = model_policy(director_model)
    return ActionMasker(env, lambda e: e.unwrapped.action_masks())


def make_director_env(plague_model=None):
    """Build one director-training environment."""
    return ActionMasker(DefenderEnv(plague_model=plague_model), lambda e: e.unwrapped.action_masks())


# --------------------------------------------------------------------------
# Baselines and evaluation
# --------------------------------------------------------------------------

def always_wait(env, mask):
    """Baseline policy: never act."""
    return WAIT


def make_random_masked(seed):
    """Baseline policy: random legal action."""
    rng = np.random.default_rng(seed)
    return lambda env, mask: int(rng.choice(np.flatnonzero(mask)))


def cheapest_first(env, mask):
    """Buy the cheapest affordable trait (never sells)."""
    buys = np.flatnonzero(mask[1:1 + env.n_traits]) + 1
    if len(buys) == 0:
        return WAIT
    price = env.prices()
    return int(buys[np.argmin([price[a - 1] for a in buys])])


def run_episode(env, policy, seed, options=None):
    """Play one episode with a policy and return its statistics."""
    obs, info = env.reset(seed=seed, options=options)
    total, term, trunc = 0.0, False, False
    while not (term or trunc):
        a = policy(env, env.action_masks(), obs)
        obs, r, term, trunc, info = env.step(a)
        total += r
    return total, info


def eval_options(seed):
    """Held-out difficulty settings (the player's sliders), identical for every policy."""
    rng = np.random.default_rng(seed)
    return dict(hygiene=float(rng.uniform(0, 1)),
                air_scale=float(np.exp(rng.uniform(np.log(0.3), np.log(3)))),
                sea_scale=float(np.exp(rng.uniform(np.log(0.3), np.log(3)))),
                land_scale=float(np.exp(rng.uniform(np.log(0.3), np.log(4)))),
                start_day=int(rng.integers(0, 365)), start_city=int(rng.integers(0, 14)))


def evaluate(policies, director="scripted", director_model=None, n_per_disease=20, base_seed=10_000):
    """{policy name: {disease: (plague return, ever infected, cure completed fraction, mean day)}}"""
    env = OutbreakEnv(defender="policy" if director_model is not None else director)
    if director_model is not None:
        env.defender_policy = lambda obs, mask: int(director_model.predict(obs, action_masks=mask, deterministic=True)[0])
    rows = {}
    for name, make_policy in policies.items():
        per = {}
        for d in DISEASES:
            policy, rets, infs, cures, days = make_policy(), [], [], [], []
            for k in range(n_per_disease):
                s = base_seed + k
                ret, info = run_episode(env, policy, s, dict(disease=d, **eval_options(s)))
                rets.append(ret); infs.append(info["ever_infected_frac"])
                cures.append(info["cure"] >= 1.0); days.append(info["day"])
            per[d] = (np.mean(rets), np.mean(infs), np.mean(cures), np.mean(days))
        rows[name] = per
    return rows


def print_table(rows, title):
    """Print the evaluation table."""
    ds = list(DISEASES)
    print(f"\n{title}")
    print(f"{'policy':16s}" + "".join(f"{d:>24s}" for d in ds) + f"{'MEAN':>9s}")
    print(f"{'':16s}" + "".join(f"{'return / infected / cured':>24s}" for _ in ds))
    for name, pd in rows.items():
        cells = "".join(f"{pd[d][0]:>8.2f} /{pd[d][1]:>5.0%} /{pd[d][2]:>4.0%}" for d in ds)
        print(f"{name:16s}{cells}{np.mean([pd[d][0] for d in ds]):>9.2f}")


# --------------------------------------------------------------------------
# Training (used by play.py in a thread, and by the command line)
# --------------------------------------------------------------------------

class _Progress(BaseCallback):
    """Publishes progress into a shared dict and stops early when asked."""

    def __init__(self, progress, should_stop, base=0):
        """Create the progress callback."""
        super().__init__()
        self.progress, self.should_stop, self.base = progress, should_stop, base

    def _on_step(self) -> bool:
        """Called each training step: report progress and allow stopping."""
        self.progress["steps"] = self.base + self.num_timesteps
        buf = self.model.ep_info_buffer
        if buf:
            self.progress["mean_return"] = float(np.mean([e["r"] for e in buf]))
        return not self.should_stop()


def _save(model, path):
    """Save a model checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path + ".zip"):
        shutil.copy(path + ".zip", os.path.join(os.path.dirname(path), f"backup_{os.path.basename(path)}_{int(time.time())}.zip"))
    model.save(path)


def _fit(make_env, steps, seed, progress, should_stop, base, phase, n_envs, init_from=None):
    """Train a model for some steps, saving progress."""
    progress["phase"] = phase
    vec = make_vec_env(make_env, n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv)
    model = MaskablePPO("MlpPolicy", vec, seed=seed, verbose=0, **PPO_KW)
    if init_from is not None:                        # continue from the previous round's weights
        model.set_parameters(init_from.get_parameters())
    model.learn(int(steps), callback=_Progress(progress, should_stop, base), reset_num_timesteps=True)
    vec.close()
    return model


def train_agents(plague_steps, director_steps=None, rounds=2, plague_path=None, director_path=None,
                 progress=None, should_stop=lambda: False, n_envs=4, seed=0):
    """
    Train both agents alternately in THIS process. Returns True when both were saved, False if cancelled
    (nothing is replaced when cancelled; earlier files are kept as backups when replaced).
    progress: dict updated with "phase", "round", "steps" (overall), "total", "mean_return".
    plague_steps / director_steps are PER ROUND.
    """
    director_steps = plague_steps if director_steps is None else director_steps
    plague_path = plague_path or PLAGUE_PATH
    director_path = director_path or DIRECTOR_PATH
    progress = progress if progress is not None else {}
    total = rounds * (plague_steps + director_steps)
    progress.update(steps=0, total=int(total), round=0, rounds=rounds)
    plague = director = None
    base = 0
    for r in range(rounds):
        progress["round"] = r + 1
        plague = _fit(lambda: make_plague_env(director), plague_steps, seed + r, progress, should_stop, base,
                      "plague agent vs the cure director", n_envs, init_from=plague)
        base += plague_steps
        if should_stop():
            return False
        director = _fit(lambda: make_director_env(plague), director_steps, seed + 100 + r, progress, should_stop, base,
                        "cure director vs the plague agent", n_envs, init_from=director)
        base += director_steps
        if should_stop():
            return False
        if r < rounds - 1:                           # checkpoint so a long run is not lost if interrupted
            plague.save(plague_path + "_checkpoint")
            director.save(director_path + "_checkpoint")
    _save(plague, plague_path)
    _save(director, director_path)
    return True


def train_agent(steps, path=None, progress=None, should_stop=lambda: False, n_envs=4, seed=0):
    """Compatibility wrapper: train both agents, `steps` split evenly over 2 rounds x 2 agents."""
    per = max(int(steps) // 4, 1000)
    d = os.path.dirname(path) if path else None
    return train_agents(per, per, 2, plague_path=path, director_path=os.path.join(d, "cure_director") if d else None,
                        progress=progress, should_stop=should_stop, n_envs=n_envs, seed=seed)


# --------------------------------------------------------------------------

def main():
    """Command-line entry point for training and evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--plague-steps", type=int, default=150_000, help="per round")
    ap.add_argument("--director-steps", type=int, default=100_000, help="per round")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=16)
    args = ap.parse_args()

    if not args.eval_only:
        t0 = time.time()
        progress = {}
        import threading
        done = threading.Event()

        def report():
            """Report progress to the caller."""
            while not done.wait(30):
                print(f"  [{time.time() - t0:5.0f}s] round {progress.get('round')}/{args.rounds} "
                      f"{progress.get('phase')}: {progress.get('steps', 0):,}/{progress.get('total', 0):,} "
                      f"mean return {progress.get('mean_return', float('nan')):.2f}", flush=True)
        threading.Thread(target=report, daemon=True).start()
        train_agents(args.plague_steps, args.director_steps, args.rounds, progress=progress,
                     n_envs=args.envs, seed=args.seed)
        done.set()

    plague = MaskablePPO.load(PLAGUE_PATH)
    director = MaskablePPO.load(DIRECTOR_PATH)
    agent = lambda: (lambda e, m, o: int(plague.predict(o, action_masks=m, deterministic=True)[0]))
    policies = {
        "always_wait": lambda: (lambda e, m, o: always_wait(e, m)),
        "random_masked": lambda: (lambda rng=make_random_masked(1): (lambda e, m, o: rng(e, m)))(),
        "cheapest_first": lambda: (lambda e, m, o: cheapest_first(e, m)),
        "plague agent": agent,
    }
    n = args.eval_episodes
    print_table(evaluate(policies, "none", n_per_disease=n), "Plague return vs NO director (cure at its slow base rate)")
    print_table(evaluate(policies, "scripted", n_per_disease=n), "Plague return vs the SCRIPTED director")
    print_table(evaluate(policies, director_model=director, n_per_disease=n), "Plague return vs the TRAINED director (lower = director wins)")


if __name__ == "__main__":
    main()