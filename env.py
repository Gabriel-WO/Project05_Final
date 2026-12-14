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

Two-sided game
  The plague side (above) is one agent. The authorities are a second agent, the "cure director":
  every step it spends research FUNDS on
      1 research   faster cure           2 surveillance   notice the outbreak sooner
      3 campaign   hygiene campaign     4.. close / reopen a city's airport or port
  Funds come from public concern (awareness), so the director is nearly broke until the plague is
  noticed, and every closed airport or port costs upkeep. See defender_env.DefenderEnv for the
  gym wrapper used to train it; here the director can also be scripted, random or a loaded model.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from presets import DISEASES, demo_cities, load_network
from simulator import City, Conditions, Modifiers, World, gravity_mixing
from gene_traits import TIER_GROWTH, TRAITS, Trait

WAIT = 0

_MULTIPLICATIVE = ("transmissibility", "incubation", "infectious",
                   "lethality", "oral", "respiratory", "land")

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
    """Gymnasium environment for the plague AI: buy/sell traits, wait, and survive the cure director."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        disease: str = "influenza",
        cities: list[City] | None = None,
        hygiene: float = 0.0,
        air_scale: float = 1.0,
        sea_scale: float = 1.0,
        land_scale: float = 1.0,
        cure_scale: float = 1.0,
        reaction_scale: float = 1.0,
        surveillance: float = 1.0,
        defender: str = "scripted",
        start_day: int = 0,
        days_per_step: int = 7,
        max_days: int = 720,
        randomize: bool = False,
        traits: list[Trait] | None = None,
        allow_selling: bool = True,
        sell_refund: float = 0.15,
        sell_weight: float = 2.0,
        reward_weights: dict | None = None,
        cure_days: float = 300.0,
        render_mode: str | None = None,
    ):
        """Create the world, trait economy and (optional) cure director from the given settings."""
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
        assert defender in ("none", "scripted", "random", "policy", "mixed", "external")
        # "none": no director (cure crawls at its base rate); "scripted": rule-based director;
        # "random": random legal actions; "policy": self.defender_policy(obs, mask) -> action (a trained agent);
        # "mixed": pick one of scripted / random / policy per episode (training the plague agent);
        # "external": defender_env.DefenderEnv applies the director's actions itself
        self.defender = defender
        self.defender_policy = None
        self.default_user = dict(hygiene=hygiene, air_scale=air_scale, sea_scale=sea_scale, land_scale=land_scale,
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
        self._n_globals = 27
        obs_dim = 2 * self.n + 2 * self.n_traits + self._n_globals + 2 * self.n   # + closure flags
        self.observation_space = spaces.Box(-1.0, 10.0, shape=(obs_dim,), dtype=np.float32)

        # cure director: 0 wait, 1 research, 2 surveillance, 3 campaign, 4+i toggle air i, 4+n+i toggle sea i
        self.n_def_actions = 4 + 2 * self.n
        self.def_obs_dim = 3 * self.n + 12
        net = self.network or {}
        ports = net.get("ports") or {}
        self._has_port = np.array([ports.get(c.name) is not None if ports else True for c in self.cities])

        self.world: World | None = None
        self._pop_total = float(sum(c.population for c in self.cities))
        self._screen = None
        self._clock = None
        self._font = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start a new game: new world, starting city, points and traits."""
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
            user["land_scale"] = float(np.exp(rng.uniform(np.log(0.3), np.log(4.0))))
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
                          sea_scale=user["sea_scale"], land_scale=user["land_scale"], start_day=user["start_day"])
        net = self.network or {}
        self.world = World(self.cities, DISEASES[disease], cond, mixing=self.mixing,
                           air=net.get("air"), sea=net.get("sea"), land=net.get("land"),
                           seed=int(rng.integers(0, 2**31 - 1)))
        self.world.reset(patient_zero=start_city, initial_infected=10)

        self.unlocked = np.zeros(self.n_traits, dtype=bool)
        self.paid = np.zeros(self.n_traits)      # price paid for each owned trait
        self.n_sold = 0
        self.points = 5.0
        self.awareness = 0.0
        self.response = 0.0
        self.cure = 0.0
        self.funds = 10.0
        self.research_level = 0
        self.surv_level = 0
        self.campaigns = 0
        mode = self.defender
        if mode == "mixed":
            mode = str(rng.choice(["scripted", "random"] + (["policy", "policy"] if self.defender_policy else [])))
        if mode == "policy" and self.defender_policy is None:
            mode = "scripted"
        self._def_mode = mode
        self.defender_history = []         # every director decision (incl. waiting) with its reason, for the viewer
        self.defender_events = []          # (day, text) of the director's actions, for the viewer's news feed
        self.origin_city = start_city
        self._recompute_modifiers()
        self._apply_response()
        return self._obs(), self._info()

    def step(self, action: int):
        """Apply the plague's action, then simulate one decision interval (a week) and return the usual Gymnasium tuple."""
        ctx = self.step_begin(action)
        return self._advance_run(ctx)

    def _advance_run(self, ctx: dict):
        """Simulate the days of one interval in one go (used by step)."""
        terminated = False
        for _ in range(self.days_per_step):
            terminated = self.sim_day(ctx)
            if terminated:
                break
        return self._advance_end(ctx, terminated)

    def step_begin(self, action: int) -> dict:
        """Apply the plague's choice and the director's move; the caller then plays the days (see sim_day)."""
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

        self._defender_turn()
        return self._advance_begin(reward, illegal)

    def _advance(self, reward: float, illegal: bool):
        """Simulate one decision interval (days_per_step days) and score it for the plague side."""
        ctx = self._advance_begin(reward, illegal)
        terminated = False
        for _ in range(self.days_per_step):
            terminated = self.sim_day(ctx)
            if terminated:
                break
        return self._advance_end(ctx, terminated)

    # The three pieces below let the viewer play a decision interval one day at a time.
    def _advance_begin(self, reward: float, illegal: bool) -> dict:
        """Start a decision interval: remember counters so rewards can be computed at the end."""
        w = self.world
        return dict(reward=reward, illegal=illegal, cum0=w.cum_infections.sum(), dead0=w.D.sum(),
                    reached0=(w.cum_infections > 0).sum(), response0=self.response)

    def sim_day(self, ctx: dict) -> bool:
        """Advance exactly one day. Returns True if the episode ended (extinct or cured)."""
        w = self.world
        self._apply_response()
        before = w.cum_infections.copy()
        w.step(1)
        self._update_government()
        self._update_funds()
        self._earn_points(before)
        if (w.E.sum() + w.I.sum()) == 0:
            # dying out early is a failure; burning out after infecting
            # nearly everyone is not, so scale by what was missed
            missed = 1.0 - w.cum_infections.sum() / self._pop_total
            ctx["reward"] -= self.w["extinct"] * missed
            return True
        if self.cure >= 1.0:
            ctx["reward"] -= self.w["cured"]
            return True
        return False

    def _advance_end(self, ctx: dict, terminated: bool):
        """Finish a decision interval: compute the reward, the observation and the done flags."""
        w = self.world
        reward = ctx["reward"]
        reward += self.w["infection"] * (w.cum_infections.sum() - ctx["cum0"]) / self._pop_total
        reward += self.w["death"] * (w.D.sum() - ctx["dead0"]) / self._pop_total
        reward += self.w["reach"] * ((w.cum_infections > 0).sum() - ctx["reached0"]) / self.n
        reward -= self.w["response"] * max(0.0, self.response - ctx["response0"])

        truncated = (not terminated) and w.day >= self.max_days
        info = self._info()
        info["illegal_action"] = ctx["illegal"]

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
        # devolving gives back only a token 2-4 points (sell_refund of the price, clipped)
        return np.where(self.unlocked, np.clip(np.rint(self.sell_refund * self.paid), 2, 4), 0).astype(np.int64)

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

    # ------------------------------------------------------------------
    # Cure director (the second agent)
    # ------------------------------------------------------------------

    MAX_RESEARCH, MAX_SURV, MAX_CAMPAIGNS, MAX_CLOSED = 4, 3, 3, 8
    CLOSE_COST, CAMPAIGN_COST = 5.0, 10.0

    def research_cost(self) -> float:
        """DNA-style funds needed for the next research level."""
        return 8.0 * (self.research_level + 1)

    def surveillance_cost(self) -> float:
        """Funds needed for the next surveillance level."""
        return 8.0 * (self.surv_level + 1)

    def n_closed(self) -> int:
        """Number of airports and ports the director currently has closed."""
        return int((self.world.air_open == 0).sum() + (self.world.sea_open == 0).sum())

    def defender_masks(self) -> np.ndarray:
        """Boolean mask of legal director moves."""
        n, w = self.n, self.world
        m = np.zeros(self.n_def_actions, dtype=bool)
        m[0] = True
        m[1] = self.research_level < self.MAX_RESEARCH and self.funds >= self.research_cost()
        m[2] = self.surv_level < self.MAX_SURV and self.funds >= self.surveillance_cost()
        m[3] = self.campaigns < self.MAX_CAMPAIGNS and self.funds >= self.CAMPAIGN_COST
        can_close = self.funds >= self.CLOSE_COST and self.n_closed() < self.MAX_CLOSED
        m[4:4 + n] = (w.air_open == 0) | can_close
        m[4 + n:4 + 2 * n] = ((w.sea_open == 0) | can_close) & self._has_port
        return m

    def apply_defender(self, a: int) -> bool:
        """Carry out one director action. Returns False (and does nothing) if it was illegal."""
        a = int(a)
        if a == 0:
            return True
        if not self.defender_masks()[a]:
            return False
        n, w = self.n, self.world
        if a == 1:
            self.funds -= self.research_cost()
            self.research_level += 1
        elif a == 2:
            self.funds -= self.surveillance_cost()
            self.surv_level += 1
        elif a == 3:
            self.funds -= self.CAMPAIGN_COST
            self.campaigns += 1
        else:
            arr, i = (w.air_open, a - 4) if a < 4 + n else (w.sea_open, a - 4 - n)
            if arr[i] == 1:
                self.funds -= self.CLOSE_COST
                arr[i] = 0.0
            else:
                arr[i] = 1.0
        return True

    def defender_action_name(self, a: int) -> str:
        """Human-readable name of a director move."""
        n = self.n
        if a == 0:
            return "wait"
        if a == 1:
            return "fund cure research"
        if a == 2:
            return "boost surveillance"
        if a == 3:
            return "hygiene campaign"
        if a < 4 + n:
            i = a - 4
            return f"{'reopen' if self.world.air_open[i] == 0 else 'close'} airport: {self.cities[i].name}"
        i = a - 4 - n
        return f"{'reopen' if self.world.sea_open[i] == 0 else 'close'} port: {self.cities[i].name}"

    def detected(self) -> np.ndarray:
        """Per-city prevalence the authorities can see (cases below the detection floor are invisible)."""
        w = self.world
        prev = (w.E + w.I) / w.pop.astype(np.float64)
        floor = 2e-5 / (self.user["surveillance"] * (1 + 0.5 * self.surv_level))
        return np.where(prev > floor, prev, 0.0)

    def defender_obs(self) -> np.ndarray:
        """Observation vector seen by the cure director (detected cases, funds, cure, closures...)."""
        w = self.world
        doy = 2 * math.pi * w.day_of_year() / 365.0
        seen = self.detected()
        g = np.array([
            self.funds / 50.0, self.research_level / self.MAX_RESEARCH, self.surv_level / self.MAX_SURV,
            self.campaigns / self.MAX_CAMPAIGNS, self.awareness, self.response, min(self.cure, 1.0),
            w.day / self.max_days, math.sin(doy), math.cos(doy),
            (seen > 0).sum() / self.n, w.D.sum() / self._pop_total * 50.0,
        ])
        obs = np.concatenate([np.sqrt(seen * 10.0), w.air_open, w.sea_open, g])
        return np.clip(obs, -1.0, 10.0).astype(np.float32)

    def _scripted_defender(self, mask: np.ndarray) -> int:
        """Rule-based director: fund research first, then surveillance, then close the worst airports."""
        n, w = self.n, self.world
        if mask[1]:
            return 1
        if self.awareness < 0.3 and mask[2]:
            return 2
        if self.awareness > 0.35:
            seen = self.detected()
            for i in np.argsort(-seen):
                if seen[i] <= 0:
                    break
                if w.air_open[i] == 1 and mask[4 + i] and self.funds >= self.CLOSE_COST + 5:
                    return 4 + int(i)
        if self.funds < 2 and self.n_closed() > 0:               # can't afford upkeep: reopen one
            for i in range(n):
                if w.air_open[i] == 0:
                    return 4 + i
        return 0

    def _defender_turn(self) -> None:
        """Let the director pick (and apply) its weekly move, and record it with a reason."""
        mode = self._def_mode
        if mode in ("none", "external"):
            return
        mask = self.defender_masks()
        self._last_def_name = None
        if mode == "scripted":
            a = self._scripted_defender(mask)
        elif mode == "policy":
            try:
                a = int(self.defender_policy(self.defender_obs(), mask))
            except Exception:                                    # noqa: BLE001  fall back rather than crash a game
                a = self._scripted_defender(mask)
        else:                                                    # random legal action, mostly waiting
            a = 0
            if self.np_random.random() < 0.3:
                a = int(self.np_random.choice(np.flatnonzero(mask)))
        name = self.defender_action_name(a)
        why = self.defender_why(a)
        if self.apply_defender(a) and a != 0:
            self.defender_events.append((self.world.day, name))
        self.defender_history.append((self.world.day, name if a else "wait", why))
        del self.defender_history[:-40]

    def defender_why(self, a: int) -> str:
        """A short plain-language reason for a director move (for display only)."""
        seen = self.detected()
        top = int(np.argmax(seen)) if seen.max() > 0 else -1
        n = self.n
        if a == 0:
            if seen.max() == 0:
                return "no outbreak detected yet"
            if self.funds < 5:
                return f"saving funds ({self.funds:.0f} available)"
            return "holding funds for a better moment"
        if a == 1:
            return f"cure progress {self.cure:.0%}; more research speeds it up"
        if a == 2:
            return f"only {int((seen > 0).sum())} of {n} cities visible to it; spots outbreaks earlier"
        if a == 3:
            return f"{(self.world.I.sum() / self._pop_total):.1%} of people infected; lowers spread everywhere"
        i = (a - 4) if a < 4 + n else (a - 4 - n)
        c = self.cities[i].name
        if (self.world.air_open if a < 4 + n else self.world.sea_open)[i] == 0:
            return f"{c} is no longer a hot spot"
        return f"{c}: {seen[i]:.2%} infected, cutting its links slows the spread"

    def _update_funds(self) -> None:
        """Daily: public concern funds the response; each closed airport / port costs upkeep."""
        income = (1.0 + 6.0 * self.awareness) / 7.0
        upkeep = 0.5 * self.n_closed() / 7.0
        self.funds = min(60.0, max(0.0, self.funds + income - upkeep))

    def action_name(self, action: int) -> str:
        """Human-readable name of a plague action."""
        if action == WAIT:
            return "wait"
        if action <= self.n_traits:
            return f"buy:{self.traits[action - 1].name}"
        return f"sell:{self.traits[action - 1 - self.n_traits].name}"

    def _buy(self, i: int) -> None:
        """Buy a trait: pay its price and apply its effects."""
        price = self.prices()[i]
        self.points -= price
        self.paid[i] = price
        self.unlocked[i] = True
        self._recompute_modifiers()

    def _sell(self, i: int) -> None:
        """Devolve a trait: refund a few points and remove its effects."""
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
        """Award DNA points for new infections and newly reached cities."""
        w = self.world
        new_inf = (w.cum_infections - cum_before).sum() / self._pop_total
        newly_reached = ((cum_before == 0) & (w.cum_infections > 0)).sum()
        self.points += 0.25 + 32.0 * math.sqrt(max(new_inf, 0.0)) + 3.5 * newly_reached

    def _apply_response(self) -> None:
        """Government response feeds back into the user's sliders."""
        c = self.world.conditions
        c.hygiene = min(1.0, self.user["hygiene"] + 0.3 * self.response + 0.1 * self.campaigns)
        if self.layered:
            # authorities restrict flights most, then shipping, then overland travel
            c.air_scale = self.user["air_scale"] * (1.0 - 0.6 * self.response)
            c.sea_scale = self.user["sea_scale"] * (1.0 - 0.4 * self.response)
            c.land_scale = self.user["land_scale"] * (1.0 - 0.3 * self.response)
        else:
            c.mixing_scale = self.user["air_scale"] * (1.0 - 0.6 * self.response)

    def severity(self) -> float:
        """
        0..1 severity index from the *effective* IFR (disease + current traits).
        sqrt scaling so a doubling of lethality is felt, but a very deadly
        disease saturates: ~0.2 for flu-like, 1.0 at IFR >= 2% (cholera-like).
        """
        return min(1.0, math.sqrt(self.world.disease.ifr / 0.02))

    AWARE_K = 24.0

    def _update_government(self) -> None:
        """
        Scripted public reaction, driven ONLY by how many people are infected and how severe the
        disease is (traits matter only through those two things).

        awareness: 1 - exp(-K * surveillance * infected_fraction * (0.15 + 0.85 * severity)).
            A mild plague is noticed only once a large share of people are infected; a deadly one
            is noticed while still small. It rises within about a week and decays slowly.
        response: slow follow-up of awareness (travel cuts, hygiene campaigns), about 50 days of lag.
        cure: progresses only once the plague is noticed, faster the more severe it is, and faster
            with the cure director's research funding.
        """
        w = self.world
        sev = self.severity()
        alive = max(self._pop_total - w.D.sum(), 1.0)
        inf_frac = (w.E.sum() + w.I.sum()) / alive
        signal = self.AWARE_K * self.user["surveillance"] * (1 + 0.5 * self.surv_level) * inf_frac * (0.15 + 0.85 * sev)
        raw = 1.0 - math.exp(-signal)
        if raw > self.awareness:
            self.awareness += 0.15 * (raw - self.awareness)
        else:
            self.awareness *= 0.997
        self.response += min(1.0, 0.02 * self.user["reaction_scale"]) * (self.awareness - self.response)
        urgency = 0.2 + 0.8 * sev
        research = 1.0 + 0.5 * self.research_level            # the director's funding multiplies the base rate
        self.cure += self.cure_speed * self.user["cure_scale"] * research * self.awareness * urgency / self.cure_days

    # ------------------------------------------------------------------
    # Observation / info
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        """Build the observation vector for the plague agent."""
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
            self.research_level / self.MAX_RESEARCH,
            self.surv_level / self.MAX_SURV,
            self.user["land_scale"] / 3.0,
            self.user["cure_scale"] / 3.0,
            self.user["reaction_scale"] / 3.0,
            self.user["surveillance"] / 3.0,
        ])
        assert len(g) == self._n_globals
        obs = np.concatenate([inf, imm, self.unlocked.astype(np.float64),
                              self.prices() / 100.0, g, w.air_open, w.sea_open])
        return np.clip(obs, -1.0, 10.0).astype(np.float32)

    def _info(self) -> dict:
        """Collect the summary numbers returned with every step."""
        w = self.world
        return {
            "day": w.day,
            "disease": self.disease_name,
            "points": self.points,
            "awareness": self.awareness,
            "response": self.response,
            "cure": self.cure,
            "ever_infected_frac": float(min(1.0, w.cum_infections.sum() / self._pop_total)),
            "dead": int(w.D.sum()),
            "cities_reached": int((w.cum_infections > 0).sum()),
            "unlocked": [t.name for t, u in zip(self.traits, self.unlocked) if u],
            "n_sold": self.n_sold,
            "funds": self.funds,
            "research_level": self.research_level,
            "surv_level": self.surv_level,
            "campaigns": self.campaigns,
            "origin": self.origin_city,
            "closed_air": [self.cities[i].name for i in np.flatnonzero(w.air_open == 0)],
            "closed_sea": [self.cities[i].name for i in np.flatnonzero(w.sea_open == 0)],
        }

    # ------------------------------------------------------------------
    # pygame rendering (lazy import so training never needs a display)
    # ------------------------------------------------------------------

    MAP_W, MAP_H, SIDE_W = 760, 480, 240

    def render(self):
        """Draw the game with the built-in simple renderer (human render mode)."""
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
            """Project a latitude/longitude to a pixel on the simple renderer's map."""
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
        """Release rendering resources."""
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None