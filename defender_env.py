"""
Gymnasium environment for the SECOND agent: the cure director (the authorities).

The plague side is played by a frozen policy (a trained plague agent, or a simple heuristic),
and the director learns to beat it. The director's reward is the negative of the plague's
reward (fewer infections and deaths is better), plus a bonus when the cure is finished.

    obs      env.OutbreakEnv.defender_obs()   what the authorities can see (cases above the detection
                                              floor, open airports and ports, funds, research level, ...)
    actions  0 wait, 1 fund research, 2 boost surveillance, 3 hygiene campaign,
             4+i toggle airport i, 4+n+i toggle port i      (masked by funds and limits)

Training the two agents against each other alternately (train.py) is a simple form of self-play.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env import OutbreakEnv, WAIT


def heuristic_plague(kind: str, seed: int = 0):
    """Plague opponents that need no training: 'cheapest' (buy the cheapest affordable trait) or 'random'."""
    rng = np.random.default_rng(seed)

    def cheapest(obs, mask, env):
        """Heuristic plague policy: always buy the cheapest legal trait."""
        buys = np.flatnonzero(mask[1:1 + env.n_traits]) + 1
        if len(buys) == 0:
            return WAIT
        price = env.prices()
        return int(buys[np.argmin([price[a - 1] for a in buys])])

    def rand(obs, mask, env):
        """Heuristic plague policy: random legal move, or wait half the time."""
        return int(rng.choice(np.flatnonzero(mask))) if rng.random() < 0.5 else WAIT

    return cheapest if kind == "cheapest" else rand


class DefenderEnv(gym.Env):
    """Gymnasium environment for the cure AI: it plays the director while a plague policy plays the disease."""
    metadata = {"render_modes": []}

    def __init__(self, plague_model=None, **env_kwargs):
        """plague_model: a loaded MaskablePPO (frozen), or None to alternate the heuristic plagues."""
        super().__init__()
        kw = dict(randomize=True, defender="external", allow_selling=True)
        kw.update(env_kwargs)
        self.core = OutbreakEnv(**kw)
        self.plague_model = plague_model
        self.action_space = spaces.Discrete(self.core.n_def_actions)
        self.observation_space = spaces.Box(-1.0, 10.0, shape=(self.core.def_obs_dim,), dtype=np.float32)
        self._plague_pick = None
        self._heur = [heuristic_plague("cheapest"), heuristic_plague("random", 1)]
        self._episode = 0

    def action_masks(self) -> np.ndarray:
        """Boolean mask of legal director moves (required by MaskablePPO)."""
        return self.core.defender_masks()

    def reset(self, *, seed=None, options=None):
        """Start a new game and pick which plague opponent this episode uses."""
        super().reset(seed=seed)
        self._plague_obs, info = self.core.reset(seed=int(self.np_random.integers(0, 2**31 - 1)), options=options)
        self._episode += 1
        # with a model: mostly the model, sometimes a heuristic so the director does not overfit to it
        use_model = self.plague_model is not None and self.np_random.random() < 0.7
        self._plague_pick = "model" if use_model else int(self.np_random.integers(len(self._heur)))
        return self.core.defender_obs(), info

    def _plague_action(self) -> int:
        """Choose the plague's move for this step from the opponent policy (model or heuristic)."""
        obs, mask = self.core._obs(), self.core.action_masks()
        if self._plague_pick == "model":
            a, _ = self.plague_model.predict(obs, action_masks=mask, deterministic=False)
            return int(a)
        return self._heur[self._plague_pick](obs, mask, self.core)

    def step(self, action):
        """Apply the director's move, let the plague move, and return the director's reward (negative plague reward)."""
        reward = 0.0
        if not self.core.apply_defender(int(action)):
            reward -= 0.01
        obs, plague_r, term, trunc, info = self.core.step(self._plague_action())
        reward += -plague_r
        if term and self.core.cure >= 1.0:
            reward += 1.0                      # finished the cure
        return self.core.defender_obs(), float(reward), term, trunc, info