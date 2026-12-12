"""
Train a MaskablePPO agent on OutbreakEnv and compare it to simple baselines.

    python3 train.py --steps 400000
    python3 train.py --eval-only            # reuse models/maskable_ppo.zip

Training uses randomize=True (random disease, hygiene, travel, season and defender
difficulty each episode) plus defender="random" (airports/ports close and reopen
during the game) so the agent learns to cope with a human defender. Evaluation uses a fixed
grid of held-out seeds.
"""

import argparse
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env import OutbreakEnv, WAIT
from presets import DISEASES

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "maskable_ppo")   # suffixed with _sell or _nosell


def make_train_env(allow_selling=True):
    # ActionMasker exposes env.action_masks() to MaskablePPO
    return ActionMasker(OutbreakEnv(randomize=True, defender="random", allow_selling=allow_selling),
                        lambda e: e.unwrapped.action_masks())


# --------------------------------------------------------------------------
# Baselines (same interface: policy(env, mask) -> action)
# --------------------------------------------------------------------------

def always_wait(env, mask):
    return WAIT

def make_random_masked(seed):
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
    obs, info = env.reset(seed=seed, options=options)
    total, term, trunc = 0.0, False, False
    while not (term or trunc):
        mask = env.action_masks()
        a = policy(env, mask, obs)
        obs, r, term, trunc, info = env.step(a)
        total += r
    return total, info


def evaluate(policies, n_per_disease=25, base_seed=10_000, allow_selling=True):
    """Fixed grid: each disease x several slider settings, same seeds for every policy."""
    rows = {}
    env = OutbreakEnv(allow_selling=allow_selling)
    for name, make_policy in policies.items():
        per_disease = {}
        for d in DISEASES:
            rets, infs, deads = [], [], []
            policy = make_policy()
            for k in range(n_per_disease):
                s = base_seed + k
                rng = np.random.default_rng(s)
                opts = dict(disease=d, hygiene=float(rng.uniform(0, 1)),
                            air_scale=float(np.exp(rng.uniform(np.log(0.3), np.log(3)))),
                            sea_scale=float(np.exp(rng.uniform(np.log(0.3), np.log(3)))),
                            cure_scale=float(np.exp(rng.uniform(np.log(0.6), np.log(2.5)))),
                            reaction_scale=float(np.exp(rng.uniform(np.log(0.5), np.log(2)))),
                            surveillance=float(np.exp(rng.uniform(np.log(0.5), np.log(2)))),
                            start_day=int(rng.integers(0, 365)))
                ret, info = run_episode(env, policy, s, opts)
                rets.append(ret); infs.append(info["ever_infected_frac"]); deads.append(info["dead"])
            per_disease[d] = (np.mean(rets), np.mean(infs), np.mean(deads))
        rows[name] = per_disease
    return rows


def print_table(rows):
    diseases = list(DISEASES)
    print(f"\n{'policy':16s}" + "".join(f"{d:>22s}" for d in diseases) + f"{'MEAN':>10s}")
    print(f"{'':16s}" + "".join(f"{'return / infected':>22s}" for _ in diseases))
    for name, pd in rows.items():
        cells = "".join(f"{pd[d][0]:>11.2f} /{pd[d][1]:>8.0%}" for d in diseases)
        mean = np.mean([pd[d][0] for d in diseases])
        print(f"{name:16s}{cells}{mean:>10.2f}")


# --------------------------------------------------------------------------
# In-app training (used by play.py; no terminal needed)
# --------------------------------------------------------------------------

class _Progress(BaseCallback):
    """Publishes progress into a shared dict and stops early when asked."""

    def __init__(self, progress, should_stop):
        super().__init__()
        self.progress, self.should_stop = progress, should_stop

    def _on_step(self) -> bool:
        self.progress["steps"] = self.num_timesteps
        buf = self.model.ep_info_buffer
        if buf:
            self.progress["mean_return"] = float(np.mean([e["r"] for e in buf]))
        return not self.should_stop()


def train_agent(steps, path=None, progress=None, should_stop=lambda: False, n_envs=4, seed=0):
    """
    Train a MaskablePPO agent (selling enabled) in THIS process and save it to `path`.
    Returns True if training finished and was saved, False if it was cancelled.
    `progress` is a dict updated with "steps" and "mean_return"; `should_stop()` cancels.
    An existing agent at `path` is kept as models/backup_<time>.zip before being replaced.
    """
    import shutil
    import time as _time

    path = path or (MODEL_PATH + "_sell")
    progress = progress if progress is not None else {}
    vec = make_vec_env(make_train_env, n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv,
                       env_kwargs=dict(allow_selling=True))
    model = MaskablePPO(
        "MlpPolicy", vec, seed=seed, verbose=0,
        n_steps=1024, batch_size=256, n_epochs=8,
        gamma=0.995, gae_lambda=0.95, learning_rate=3e-4, ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
    )
    progress.update(steps=0, total=int(steps))
    model.learn(int(steps), callback=_Progress(progress, should_stop))
    vec.close()
    if should_stop():
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path + ".zip"):
        shutil.copy(path + ".zip", os.path.join(os.path.dirname(path), f"backup_{int(_time.time())}.zip"))
    model.save(path)
    return True


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sell", action="store_true", help="disable the sell actions")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=25)
    args = ap.parse_args()

    sell = not args.no_sell
    path = MODEL_PATH + ("_sell" if sell else "_nosell")
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    if not args.eval_only:
        vec = make_vec_env(make_train_env, n_envs=args.envs, seed=args.seed,
                           vec_env_cls=SubprocVecEnv, env_kwargs=dict(allow_selling=sell))
        model = MaskablePPO(
            "MlpPolicy", vec, seed=args.seed, verbose=0,
            n_steps=1024, batch_size=256, n_epochs=8,
            gamma=0.995, gae_lambda=0.95, learning_rate=3e-4,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        )
        t0 = time.time()
        chunk = max(args.steps // 8, 1)
        done = 0
        while done < args.steps:
            model.learn(chunk, reset_num_timesteps=False)
            done += chunk
            # quick progress read: mean return on a few fresh episodes
            env = OutbreakEnv(randomize=True, defender="random", allow_selling=sell)
            rets = [run_episode(env, lambda e, m, o: int(model.predict(o, action_masks=m, deterministic=True)[0]), 777 + i)[0]
                    for i in range(15)]
            print(f"  {done:>8,d} steps  {time.time() - t0:5.0f}s  mean return {np.mean(rets):.3f}", flush=True)
        model.save(path)
        vec.close()

    model = MaskablePPO.load(path)
    agent = lambda: (lambda e, m, o: int(model.predict(o, action_masks=m, deterministic=True)[0]))

    policies = {
        "always_wait":   lambda: (lambda e, m, o: always_wait(e, m)),
        "random_masked": lambda: (lambda rng=make_random_masked(1): (lambda e, m, o: rng(e, m)))(),
        "cheapest_first": lambda: (lambda e, m, o: cheapest_first(e, m)),
        "MaskablePPO":   agent,
    }
    print_table(evaluate(policies, n_per_disease=args.eval_episodes, allow_selling=sell))


if __name__ == "__main__":
    main()
