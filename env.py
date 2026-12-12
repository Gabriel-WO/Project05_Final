"""
Gymnasium environment around simulator.World, with action masking, an escalating
trait economy (buying, selling) and an optional pygame renderer.

Each env step = one decision followed by `days_per_step` simulated days.
  action 0            -> wait
  action 1 + i        -> buy TRAITS[i]            (if legal)
  action 1 + T + i    -> sell TRAITS[i]           (only when allow_selling=True)

Economy
  price_i = round(base_cost_i * (1 + growth[tier_i] * (n_owned + sell_weight * n_sold)))
  * Higher tiers have a higher base cost AND a higher growth rate.
  * Selling refunds `sell_refund` of what you paid, and counts as `sell_weight`
    permanent notches of price inflation (net: one notch worse than before the
    sale, since the trait stops counting as owned).
  * A trait can't be sold while another owned trait requires it.

Use `MaskablePPO` from sb3-contrib: it calls `env.action_masks()` itself.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from presets import DISEASES, demo_cities, load_network
from simulator import City, Conditions, Modifiers, World, gravity_mixing
from traits import TIER_GROWTH, TRAITS, Trait

WAIT = 0

_MULTIPLICATIVE = ("transmissibility", "incubation", "infectious",
                   "lethality", "oral", "respiratory")

DEFAULT_REWARD_WEIGHTS = {
    "infection": 1.0,      # per fraction of world population newly infected
    "death": 20.0,         # per fraction of world population newly dead
    "reach": 0.5,          # per fraction of cities newly reached
    "response": 0.1,       # penalty per unit increase in government response
    "illegal": 0.01,       # penalty if an unmasked agent picks an illegal action
    "extinct": 1.0,        # terminal penalty (scaled by how much was missed)
    "cured": 0.5,          # terminal penalty: cure completed
}


class OutbreakEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        disease: str = "influenza",
        cities: list[City] | None = None,
        hygiene: float = 0.0,
        air_scale: float = 1.0,
        sea_scale: float = 1.0,
        cure_scale: float = 1.0,
        reaction_scale: float = 1.0,
        surveillance: float = 1.0,
        defender: str = "none",
        start_day: int = 0,
        days_per_step: int = 7,
        max_days: int = 540,
        randomize: bool = False,
        traits: list[Trait] | None = None,
        allow_selling: bool = True,
        sell_refund: float = 0.5,
        sell_weight: float = 2.0,
        reward_weights: dict | None = None,
        cure_days: float = 40.0,
        render_mode: str | None = None,
    ):
        super().__init__()
        assert render_mode in (None, *self.metadata["render_modes"])
        self.render_mode = render_mode

        self.cities = cities or demo_cities()
        self.n = len(self.cities)
        self.traits = traits or TRAITS
        self.n_traits = len(self.traits)
        self._trait_idx = {t.name: i for i, t in enumerate(self.traits)}
        # travel network: real air + sea layers if data/network.json exists and the cities are
        # the demo cities, otherwise the legacy gravity model (air_scale then scales everything)
        self.network = load_network() if cities is None else None
        self.layered = self.network is not None
        self.mixing = None if self.layered else gravity_mixing(self.cities)

        # economy
        self.allow_selling = allow_selling
        self.sell_refund = sell_refund
        self.sell_weight = sell_weight
        self.base_cost = np.array([t.cost for t in self.traits], dtype=np.float64)
        self.tier_growth = np.array([TIER_GROWTH[t.tier] for t in self.traits])
        # dependents[i] = indices of traits that require trait i
        self._dependents = [[j for j, tj in enumerate(self.traits) if t.name in tj.requires]
                            for t in self.traits]

        self.default_disease = disease
        # defender / difficulty inputs (the player can change these live to make the AI's job harder)
        #   cure_scale     x speed of cure research        reaction_scale  x how fast authorities react
        #   surveillance   x how easily the outbreak is noticed
        assert defender in ("none", "random")
        self.defender = defender      # "random": scripted closures during training; "none": a human (or nobody) decides
        self.default_user = dict(hygiene=hygiene, air_scale=air_scale, sea_scale=sea_scale,
                                 cure_scale=cure_scale, reaction_scale=reaction_scale,
                                 surveillance=surveillance, start_day=start_day)
        self.days_per_step = days_per_step
        self.cure_days = cure_days      # days to finish the cure at max awareness and max severity
        self.max_days = max_days
        self.randomize = randomize
        self.w = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}

        # action 0 = wait, 1..T = buy trait i-1, T+1..2T = sell trait i-T-1
        self.n_actions = 1 + self.n_traits * (2 if allow_selling else 1)
        self.action_space = spaces.Discrete(self.n_actions)

        # obs = [infected frac per city (n), immune/dead frac per city (n),
        #        owned flags (T), current prices (T), globals (G)]
        self._n_globals = 24
        obs_dim = 2 * self.n + 2 * self.n_traits + self._n_globals + 2 * self.n   # + closure flags
        self.observation_space = spaces.Box(-1.0, 10.0, shape=(obs_dim,), dtype=np.float32)

        self.world: World | None = None
        self._pop_total = float(sum(c.population for c in self.cities))
        self._screen = None
        self._clock = None
        self._font = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        disease = options.get("disease", self.default_disease)
        user = dict(self.default_user)
        if self.randomize:
            disease = options.get("disease", str(rng.choice(list(DISEASES))))
            user["hygiene"] = float(rng.uniform(0.0, 1.0))
            user["air_scale"] = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
            user["sea_scale"] = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
            user["cure_scale"] = float(np.exp(rng.uniform(np.log(0.6), np.log(2.5))))
            user["reaction_scale"] = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
            user["surveillance"] = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
            user["start_day"] = int(rng.integers(0, 365))
        for k in user:
            if k in options:
                user[k] = options[k]
        start_city = int(options.get("start_city", rng.integers(0, self.n)))

        self.user = user
        self.disease_name = disease
        cond = Conditions(hygiene=user["hygiene"], air_scale=user["air_scale"],
                          sea_scale=user["sea_scale"], start_day=user["start_day"])
        net = self.network or {}
        self.world = World(self.cities, DISEASES[disease], cond, mixing=self.mixing,
                           air=net.get("air"), sea=net.get("sea"),
                           seed=int(rng.integers(0, 2**31 - 1)))
        self.world.reset(patient_zero=start_city, initial_infected=10)

        self.unlocked = np.zeros(self.n_traits, dtype=bool)
        self.paid = np.zeros(self.n_traits)      # price paid for each owned trait
        self.n_sold = 0
        self.points = 5.0
        self.awareness = 0.0
        self.response = 0.0
        self.cure = 0.0
        self._recompute_modifiers()
        self._apply_response()
        return self._obs(), self._info()

    def step(self, action: int):
        action = int(action)
        reward = 0.0
        illegal = False

        if action != WAIT:
            if self.action_masks()[action]:
                if action <= self.n_traits:
                    self._buy(action - 1)
                else:
                    self._sell(action - 1 - self.n_traits)
            else:
                illegal = True
                reward -= self.w["illegal"]

        if self.defender == "random":
            self._random_defender()
        w = self.world
        cum0 = w.cum_infections.sum()
        dead0 = w.D.sum()
        reached0 = (w.cum_infections > 0).sum()
        response0 = self.response
        terminated = False

        for _ in range(self.days_per_step):
            self._apply_response()
            before = w.cum_infections.copy()
            w.step(1)
            self._update_government()
            self._earn_points(before)
            if (w.E.sum() + w.I.sum()) == 0:
                # dying out early is a failure; burning out after infecting
                # nearly everyone is not, so scale by what was missed
                missed = 1.0 - w.cum_infections.sum() / self._pop_total
                reward -= self.w["extinct"] * missed
                terminated = True
                break
            if self.cure >= 1.0:
                reward -= self.w["cured"]
                terminated = True
                break

        reward += self.w["infection"] * (w.cum_infections.sum() - cum0) / self._pop_total
        reward += self.w["death"] * (w.D.sum() - dead0) / self._pop_total
        reward += self.w["reach"] * ((w.cum_infections > 0).sum() - reached0) / self.n
        reward -= self.w["response"] * max(0.0, self.response - response0)

        truncated = (not terminated) and w.day >= self.max_days
        info = self._info()
        info["illegal_action"] = illegal

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    # Economy and action masking
    # ------------------------------------------------------------------

    def prices(self) -> np.ndarray:
        """Current price of every trait (what buying it would cost right now)."""
        effective = self.unlocked.sum() + self.sell_weight * self.n_sold
        return np.rint(self.base_cost * (1.0 + self.tier_growth * effective)).astype(np.int64)

    def refunds(self) -> np.ndarray:
        """Points returned if each owned trait were sold now (0 for unowned)."""
        return np.where(self.unlocked, np.rint(self.sell_refund * self.paid), 0).astype(np.int64)

    def action_masks(self) -> np.ndarray:
        """Boolean vector, True where the action is legal right now."""
        T = self.n_traits
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[WAIT] = True
        price = self.prices()
        for i, t in enumerate(self.traits):
            owned = self.unlocked[i]
            affordable = self.points >= price[i]
            prereqs = all(self.unlocked[self._trait_idx[p]] for p in t.requires)
            mask[1 + i] = (not owned) and affordable and prereqs
            if self.allow_selling:
                needed_by_owned = any(self.unlocked[j] for j in self._dependents[i])
                mask[1 + T + i] = owned and not needed_by_owned
        return mask

    def set_closure(self, city: int, mode: str, closed: bool) -> None:
        """Defender control: close/open a city's airport (mode "air") or port ("sea")."""
        arr = self.world.air_open if mode == "air" else self.world.sea_open
        arr[city] = 0.0 if closed else 1.0

    def _random_defender(self) -> None:
        """Scripted opponent for training: now and then closes or reopens an airport or port."""
        rng = self.np_random
        if rng.random() < 0.12:
            w = self.world
            i, mode = int(rng.integers(self.n)), ("air", "sea")[int(rng.integers(2))]
            arr = w.air_open if mode == "air" else w.sea_open
            n_closed = int((w.air_open == 0).sum() + (w.sea_open == 0).sum())
            self.set_closure(i, mode, closed=bool(arr[i] == 1 and n_closed < 6))

    def action_name(self, action: int) -> str:
        if action == WAIT:
            return "wait"
        if action <= self.n_traits:
            return f"buy:{self.traits[action - 1].name}"
        return f"sell:{self.traits[action - 1 - self.n_traits].name}"

    def _buy(self, i: int) -> None:
        price = self.prices()[i]
        self.points -= price
        self.paid[i] = price
        self.unlocked[i] = True
        self._recompute_modifiers()

    def _sell(self, i: int) -> None:
        self.points += self.refunds()[i]
        self.unlocked[i] = False
        self.paid[i] = 0.0
        self.n_sold += 1
        self._recompute_modifiers()

    def _recompute_modifiers(self) -> None:
        """Rebuild all trait effects from the owned set (so selling undoes cleanly)."""
        m = Modifiers()
        visibility = cure_speed = 1.0
        for t, owned in zip(self.traits, self.unlocked):
            if not owned:
                continue
            for key, val in t.effects.items():
                if key in _MULTIPLICATIVE:
                    setattr(m, key, getattr(m, key) * val)
                elif key == "heat_tolerance":
                    m.heat_tolerance = min(1.0, m.heat_tolerance + val)
                elif key == "visibility":
                    visibility *= val
                elif key == "cure_speed":
                    cure_speed *= val
                else:
                    raise KeyError(f"unknown trait effect '{key}' in {t.name}")
        self.world.modifiers = m
        self.visibility = visibility
        self.cure_speed = cure_speed

    # ------------------------------------------------------------------
    # Game mechanics
    # ------------------------------------------------------------------

    def _earn_points(self, cum_before: np.ndarray) -> None:
        w = self.world
        new_inf = (w.cum_infections - cum_before).sum() / self._pop_total
        newly_reached = ((cum_before == 0) & (w.cum_infections > 0)).sum()
        self.points += 0.3 + 40.0 * math.sqrt(max(new_inf, 0.0)) + 4.0 * newly_reached

    def _apply_response(self) -> None:
        """Government response feeds back into the user's sliders."""
        c = self.world.conditions
        c.hygiene = min(1.0, self.user["hygiene"] + 0.5 * self.response)
        if self.layered:
            # authorities restrict flights faster than shipping
            c.air_scale = self.user["air_scale"] * (1.0 - 0.8 * self.response)
            c.sea_scale = self.user["sea_scale"] * (1.0 - 0.5 * self.response)
        else:
            c.mixing_scale = self.user["air_scale"] * (1.0 - 0.8 * self.response)

    def severity(self) -> float:
        """
        0..1 severity index from the *effective* IFR (disease + current traits).
        sqrt scaling so a doubling of lethality is felt, but a very deadly
        disease saturates: ~0.2 for flu-like, 1.0 at IFR >= 2% (cholera-like).
        """
        return min(1.0, math.sqrt(self.world.disease.ifr / 0.02))

    def _update_government(self) -> None:
        """
        Scripted opponent, reactive to how severe the plague is.

        awareness (detection): deaths alarm people directly; mere prevalence only
            alarms in proportion to severity, so a mild, widespread plague stays
            under the radar. Trait `visibility` scales the whole signal.
        response: lagged follow-up of awareness (travel cuts, hygiene campaigns).
        cure: progresses only once the plague is noticed, and faster the more
            severe it is, so mild-and-spreading is the safe way to start and
            severity is something to buy late.
        """
        w = self.world
        sev = self.severity()
        dead_frac = w.D.sum() / self._pop_total
        inf_frac = (w.E.sum() + w.I.sum()) / self._pop_total
        signal = self.visibility * self.user["surveillance"] * (3000.0 * dead_frac + 5.0 * inf_frac * sev)
        raw = 1.0 - math.exp(-signal)
        self.awareness = max(self.awareness * 0.995, raw)
        self.response += min(1.0, 0.05 * self.user["reaction_scale"]) * (self.awareness - self.response)
        urgency = 0.2 + 0.8 * sev
        self.cure += self.cure_speed * self.user["cure_scale"] * self.awareness * urgency / self.cure_days

    # ------------------------------------------------------------------
    # Observation / info
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        w = self.world
        pop = w.pop.astype(np.float64)
        inf = (w.E + w.I) / pop
        imm = (w.R + w.D) / pop
        d = w.base_disease
        doy = 2 * math.pi * w.day_of_year() / 365.0
        g = np.array([
            self.points / 100.0,
            w.day / self.max_days,
            math.sin(doy), math.cos(doy),
            self.awareness, self.response, self.cure,
            (w.cum_infections > 0).sum() / self.n,
            (w.E.sum() + w.I.sum()) / self._pop_total,
            w.D.sum() / self._pop_total * 50.0,
            self.user["hygiene"],
            self.user["air_scale"] / 3.0,
            self.user["sea_scale"] / 3.0,
            d.r0 / 20.0,
            d.incubation_days / 20.0,
            d.infectious_days / 20.0,
            min(d.ifr * 20.0, 1.0),
            d.oral_share,
            d.seasonality,
            self.n_sold / 5.0,
            self.severity(),
            self.user["cure_scale"] / 3.0,
            self.user["reaction_scale"] / 3.0,
            self.user["surveillance"] / 3.0,
        ])
        assert len(g) == self._n_globals
        obs = np.concatenate([inf, imm, self.unlocked.astype(np.float64),
                              self.prices() / 100.0, g, w.air_open, w.sea_open])
        return np.clip(obs, -1.0, 10.0).astype(np.float32)

    def _info(self) -> dict:
        w = self.world
        return {
            "day": w.day,
            "disease": self.disease_name,
            "points": self.points,
            "awareness": self.awareness,
            "response": self.response,
            "cure": self.cure,
            "ever_infected_frac": float(w.cum_infections.sum() / self._pop_total),
            "dead": int(w.D.sum()),
            "cities_reached": int((w.cum_infections > 0).sum()),
            "unlocked": [t.name for t, u in zip(self.traits, self.unlocked) if u],
            "n_sold": self.n_sold,
            "closed_air": [self.cities[i].name for i in np.flatnonzero(w.air_open == 0)],
            "closed_sea": [self.cities[i].name for i in np.flatnonzero(w.sea_open == 0)],
        }

    # ------------------------------------------------------------------
    # pygame rendering (lazy import so training never needs a display)
    # ------------------------------------------------------------------

    MAP_W, MAP_H, SIDE_W = 760, 480, 240

    def render(self):
        if self.render_mode is None or self.world is None:
            return None
        import pygame

        if self._screen is None:
            pygame.display.init()   # not pygame.init(): we don't need audio
            pygame.font.init()
            self._font = pygame.font.SysFont("dejavusans", 13)
            size = (self.MAP_W + self.SIDE_W, self.MAP_H)
            if self.render_mode == "human":
                self._screen = pygame.display.set_mode(size)
                pygame.display.set_caption("Outbreak sim")
                self._clock = pygame.time.Clock()
            else:
                self._screen = pygame.Surface(size)

        s, f = self._screen, self._font
        s.fill((18, 24, 38))

        # map: equirectangular, lat 80N..60S
        def project(lat, lon):
            x = (lon + 180.0) / 360.0 * self.MAP_W
            y = (80.0 - lat) / 140.0 * self.MAP_H
            return int(x), int(y)

        w = self.world
        pop = w.pop.astype(np.float64)
        inf = (w.E + w.I) / pop
        for i, c in enumerate(self.cities):
            x, y = project(c.lat, c.lon)
            frac = float(np.sqrt(min(inf[i] * 20.0, 1.0)))     # sqrt: make small outbreaks visible
            col = (int(60 + 195 * frac), int(190 - 150 * frac), int(90 - 60 * frac))
            r = int(4 + 9 * math.sqrt(c.population / 3.7e7))
            pygame.draw.circle(s, col, (x, y), r)
            pygame.draw.circle(s, (230, 230, 240), (x, y), r, 1)
            s.blit(f.render(c.name, True, (170, 180, 200)), (x + r + 3, y - 7))

        # sidebar
        x0 = self.MAP_W + 12
        lines = [
            f"{self.disease_name}   day {w.day}",
            f"points {self.points:5.1f}",
            f"infected {(w.E.sum() + w.I.sum()):,}",
            f"dead {w.D.sum():,}",
        ]
        for k, line in enumerate(lines):
            s.blit(f.render(line, True, (225, 230, 240)), (x0, 10 + 18 * k))
        for k, (label, val, col) in enumerate([
            ("awareness", self.awareness, (230, 170, 60)),
            ("response", self.response, (90, 150, 230)),
            ("cure", self.cure, (230, 80, 80)),
        ]):
            y = 92 + 24 * k
            s.blit(f.render(label, True, (170, 180, 200)), (x0, y))
            pygame.draw.rect(s, (45, 52, 70), (x0 + 80, y + 2, 130, 11))
            pygame.draw.rect(s, col, (x0 + 80, y + 2, int(130 * min(val, 1.0)), 11))
        mask = self.action_masks()
        price, refund = self.prices(), self.refunds()
        for i, t in enumerate(self.traits):
            y = 180 + 17 * i
            if self.unlocked[i]:
                col, label = (110, 220, 130), f"{t.name} (+{refund[i]})"
            elif mask[1 + i]:
                col, label = (230, 230, 240), f"{t.name} ({price[i]})"
            else:
                col, label = (95, 102, 120), f"{t.name} ({price[i]})"
            s.blit(f.render(label, True, col), (x0, y))

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(s)), (1, 0, 2))

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None
