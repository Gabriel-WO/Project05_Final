"""
Core epidemic simulator: stochastic metapopulation SEIRD.

No pygame / RL dependencies. The pygame front end and the Gym wrapper both
sit on top of World.

Compartments per city: S, E, I, R, D
  S -> E   force of infection (route-weighted, seasonal, hygiene-adjusted)
  E -> I   rate sigma  (1 / incubation period)
  I -> R/D rate gamma  (1 / infectious period), fraction `ifr` die

Cities are coupled through a row-stochastic mixing matrix C, where C[i, j] is
the fraction of city i's contacts that happen with people from city j.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Disease:
    """Epidemiological parameters of one disease (R0, incubation, infectious period, fatality, waning...)."""
    name: str
    r0: float                 # basic reproduction number (fully susceptible, neutral conditions)
    incubation_days: float    # mean latent period (E -> I)
    infectious_days: float    # mean infectious period (I -> R/D)
    ifr: float                # infection fatality ratio, 0..1
    oral_share: float = 0.0   # fraction of transmission via fecal-oral / water route (rest is respiratory/contact)
    seasonality: float = 0.0  # amplitude of seasonal forcing on the respiratory route, 0..1
    waning_days: float = 0.0  # mean days until immunity fades (R -> S); 0 = lasting immunity
    blurb: str = ""           # one-paragraph description shown in the game

    @property
    def sigma(self) -> float:
        """Rate of leaving the exposed state (1 / incubation days)."""
        return 1.0 / self.incubation_days

    @property
    def gamma(self) -> float:
        """Recovery rate (1 / infectious days)."""
        return 1.0 / self.infectious_days

    @property
    def beta0(self) -> float:
        """Baseline transmission rate (R0 x recovery rate)."""
        return self.r0 * self.gamma


@dataclass
class Modifiers:
    """
    Multipliers applied on top of the base disease. This is the hook the
    mutation/trait system will use later: each unlocked trait just edits these.
    """
    transmissibility: float = 1.0   # scales beta
    incubation: float = 1.0         # scales incubation period
    infectious: float = 1.0         # scales infectious period
    lethality: float = 1.0          # scales IFR
    oral: float = 1.0               # scales the fecal-oral route only
    respiratory: float = 1.0        # scales the respiratory route only
    heat_tolerance: float = 0.0     # 0..1, dampens the seasonal swing
    land: float = 1.0               # scales the overland (road / rail / animal) travel layer


@dataclass
class City:
    """One modelled city: location, population, sanitation, airport and port."""
    name: str
    lat: float
    lon: float
    population: int
    sanitation: float = 0.5   # 0 (poor WASH) .. 1 (excellent)


@dataclass
class Conditions:
    """User-adjustable environment inputs."""
    hygiene: float = 0.0           # 0 = baseline behaviour, 1 = very strict hand/food hygiene
    start_day: int = 0             # day of year the sim starts on (0 = Jan 1)
    mixing_scale: float = 1.0      # global multiplier on inter-city travel (both layers)
    air_scale: float = 1.0         # multiplier on the air layer (only when air/sea matrices are given)
    sea_scale: float = 1.0         # multiplier on the sea layer
    land_scale: float = 1.0        # multiplier on the overland layer (user-controlled: there is no land-travel dataset)
    stochastic: bool = True


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def gravity_mixing(cities: list[City], home_fraction: float = 0.95,
                   distance_exponent: float = 1.5) -> np.ndarray:
    """
    Row-stochastic mixing matrix from a gravity model.
    Placeholder until real flight/commute data (OpenFlights) replaces it.
    `home_fraction` of each city's contacts stay local.
    """
    n = len(cities)
    lat = np.array([c.lat for c in cities])
    lon = np.array([c.lon for c in cities])
    pop = np.array([c.population for c in cities], dtype=float)

    dist = _haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(dist, np.inf)

    w = pop[None, :] / np.maximum(dist, 50.0) ** distance_exponent
    np.fill_diagonal(w, 0.0)
    row = w.sum(axis=1, keepdims=True)
    w = np.divide(w, row, out=np.zeros_like(w), where=row > 0)

    mix = (1.0 - home_fraction) * w
    # whatever isn't travel stays home (equals home_fraction when n > 1, 1.0 when n == 1)
    mix[np.arange(n), np.arange(n)] = 1.0 - mix.sum(axis=1)
    return mix


class World:
    """The stochastic SEIRD world: cities, mixing layers and daily transitions."""
    def __init__(self, cities: list[City], disease: Disease,
                 conditions: Conditions | None = None,
                 mixing: np.ndarray | None = None, seed: int | None = None,
                 air: np.ndarray | None = None, sea: np.ndarray | None = None,
                 land: np.ndarray | None = None):
        """
        Travel coupling, either
          * `mixing`: one row-stochastic matrix (legacy gravity model), or
          * `air` and `sea`: off-diagonal matrices, entry [i, j] = fraction of city i's
            contacts that happen with city j by that mode. Each layer is scaled by
            Conditions.air_scale / sea_scale; the rest of each row stays at home.
        """
        self.cities = cities
        self.base_disease = disease
        self.conditions = conditions or Conditions()
        self.modifiers = Modifiers()
        self.air, self.sea = air, sea
        self.layered = air is not None or sea is not None
        if self.layered:
            zeros = np.zeros((len(cities), len(cities)))
            self.air = zeros if air is None else np.asarray(air, dtype=float)
            self.sea = zeros if sea is None else np.asarray(sea, dtype=float)
            self.land = zeros if land is None else np.asarray(land, dtype=float)
            self.base_mixing = None
        else:
            self.base_mixing = mixing if mixing is not None else gravity_mixing(cities)

        self.n = len(cities)
        self.pop = np.array([c.population for c in cities], dtype=np.int64)
        self.sanitation = np.array([c.sanitation for c in cities])
        self.lat = np.array([c.lat for c in cities])

        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    # ---- lifecycle -------------------------------------------------------

    def reset(self, seed: int | None = None, patient_zero: int | None = 0,
              initial_infected: int = 10) -> None:
        """Reset populations and the clock; no infection yet."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.day = 0
        self.modifiers = Modifiers()
        self.S = self.pop.copy()
        self.E = np.zeros(self.n, dtype=np.int64)
        self.I = np.zeros(self.n, dtype=np.int64)
        self.R = np.zeros(self.n, dtype=np.int64)
        self.D = np.zeros(self.n, dtype=np.int64)
        self.cum_infections = np.zeros(self.n, dtype=np.int64)
        self.first_infection_day = np.full(self.n, -1, dtype=np.int64)
        self.first_source = np.full(self.n, -1, dtype=np.int64)   # which city seeded each city (-1 = origin/none)
        self.first_mode = np.full(self.n, -1, dtype=np.int64)     # 0 = air, 1 = sea, 2 = land
        self.origin = -1 if patient_zero is None else int(patient_zero)
        self.air_open = np.ones(self.n)      # 1 = airport open, 0 = closed (defender control)
        self.sea_open = np.ones(self.n)      # 1 = port open, 0 = closed
        self._attr_rng = np.random.default_rng(None if seed is None else seed + 7919)
        if patient_zero is not None:
            self.seed_infection(patient_zero, initial_infected)

    def seed_infection(self, city: int, count: int) -> None:
        """Place the first infections in one city."""
        count = int(min(count, self.S[city]))
        self.S[city] -= count
        self.I[city] += count
        self.cum_infections[city] += count
        if self.first_infection_day[city] < 0:
            self.first_infection_day[city] = self.day

    # ---- effective parameters -------------------------------------------

    @property
    def disease(self) -> Disease:
        """Disease with current trait modifiers applied."""
        m, d = self.modifiers, self.base_disease
        return replace(
            d,
            incubation_days=d.incubation_days * m.incubation,
            infectious_days=d.infectious_days * m.infectious,
            ifr=min(1.0, d.ifr * m.lethality),
        )

    def day_of_year(self) -> int:
        """Day of the year (0-364), used for seasons."""
        return (self.conditions.start_day + self.day) % 365

    def seasonal_factor(self) -> np.ndarray:
        """
        Per-city multiplier on the respiratory route. Peaks in local winter;
        amplitude shrinks toward the tropics.
        """
        d = self.base_disease
        amp = d.seasonality * np.clip(np.abs(self.lat) / 50.0, 0.0, 1.0)
        amp = amp * (1.0 - self.modifiers.heat_tolerance)
        # northern winter peak ~ day 20 (late Jan); southern ~ day 202 (late Jul)
        peak = np.where(self.lat >= 0, 20.0, 202.0)
        phase = 2 * np.pi * (self.day_of_year() - peak) / 365.0
        return 1.0 + amp * np.cos(phase)

    def hygiene_factors(self) -> tuple[np.ndarray, float]:
        """
        (oral_factor per city, respiratory_factor).
        Placeholder functional forms: calibrate against WASH-intervention
        meta-analyses later. Both equal ~1 at hygiene=0, sanitation=0.5.
        """
        h = self.conditions.hygiene
        oral = (1.0 - 0.5 * h) * (1.5 - self.sanitation)
        resp = 1.0 - 0.1 * h   # handwashing barely moves respiratory spread
        return oral, resp

    def beta(self) -> np.ndarray:
        """Per-city transmission rate for today."""
        d, m = self.disease, self.modifiers
        oral_f, resp_f = self.hygiene_factors()
        seas = self.seasonal_factor()

        resp_route = (1.0 - d.oral_share) * seas * resp_f * m.respiratory
        oral_route = d.oral_share * oral_f * m.oral
        return d.beta0 * m.transmissibility * (resp_route + oral_route)

    # ---- dynamics -------------------------------------------------------

    def step(self, days: int = 1) -> dict:
        """Advance the world by a number of days."""
        for _ in range(days):
            self._step_once()
        return self.snapshot()

    def _step_once(self) -> None:
        """Advance the world by exactly one day."""
        d = self.disease
        N = np.maximum(self.pop - self.D, 1)               # living population
        prevalence = self.I / N                             # I_j / N_j

        mix = self._effective_mixing()
        # exposure of city i = beta_i * sum_j C_ij * prevalence_j
        lam = self.beta() * (mix @ prevalence)
        p_inf = 1.0 - np.exp(-lam)
        p_inc = 1.0 - np.exp(-d.sigma)
        p_rec = 1.0 - np.exp(-d.gamma)

        p_wan = 0.0 if d.waning_days <= 0 else 1.0 - np.exp(-1.0 / d.waning_days)
        if self.conditions.stochastic:
            new_E = self.rng.binomial(self.S, p_inf)
            new_S = self.rng.binomial(self.R, p_wan) if p_wan > 0 else 0
            new_I = self.rng.binomial(self.E, p_inc)
            leaving = self.rng.binomial(self.I, p_rec)
            new_D = self.rng.binomial(leaving, d.ifr)
        else:
            new_S = np.round(self.R * p_wan).astype(np.int64) if p_wan > 0 else 0
            new_E = np.round(self.S * p_inf).astype(np.int64)
            new_I = np.round(self.E * p_inc).astype(np.int64)
            leaving = np.round(self.I * p_rec).astype(np.int64)
            new_D = np.round(leaving * d.ifr).astype(np.int64)

        new_R = leaving - new_D

        first_hit = (self.cum_infections == 0) & (new_E > 0)
        if first_hit.any():
            self._attribute_first(first_hit, mix, prevalence)

        self.S -= new_E
        self.E += new_E - new_I
        self.I += new_I - leaving
        self.R += new_R - new_S                       # immunity fades: R -> S
        self.S += new_S
        self.D += new_D
        self.cum_infections += new_E

        self.day += 1
        newly_hit = (self.first_infection_day < 0) & (self.cum_infections > 0)
        self.first_infection_day[newly_hit] = self.day

    @property
    def air_eff(self) -> np.ndarray:
        """Air layer with closed airports removed (a route needs both ends open)."""
        return self.air * np.outer(self.air_open, self.air_open)

    @property
    def sea_eff(self) -> np.ndarray:
        """Effective sea mixing after closures and government response."""
        return self.sea * np.outer(self.sea_open, self.sea_open)

    @property
    def land_eff(self) -> np.ndarray:
        """Overland layer including the trait multiplier (borders are not closable in this version)."""
        return self.land * self.modifiers.land

    def _attribute_first(self, first_hit: np.ndarray, mix: np.ndarray, prevalence: np.ndarray) -> None:
        """
        For cities infected for the first time today, sample which city seeded them (and by
        which mode) in proportion to each source's contribution to that city's exposure.
        Uses a separate RNG, so the epidemic itself is unchanged by this bookkeeping.
        """
        c = self.conditions
        for i in np.flatnonzero(first_hit):
            w = mix[i] * prevalence
            w[i] = 0.0
            if w.sum() <= 0:
                continue
            j = int(self._attr_rng.choice(self.n, p=w / w.sum()))
            self.first_source[i] = j
            if self.layered:
                m = np.array([self.air_eff[i, j] * c.air_scale, self.sea_eff[i, j] * c.sea_scale,
                              self.land_eff[i, j] * c.land_scale])
                self.first_mode[i] = int(self._attr_rng.choice(3, p=m / m.sum())) if m.sum() > 0 else 0
            else:
                self.first_mode[i] = 0

    def _effective_mixing(self) -> np.ndarray:
        """Apply the travel scales to off-diagonal travel; the remainder of each row stays home."""
        if self.layered:
            c = self.conditions
            off = (self.air_eff * c.air_scale + self.sea_eff * c.sea_scale + self.land_eff * c.land_scale) * c.mixing_scale
            tot = off.sum(axis=1)
            off = off / np.maximum(tot, 1.0)[:, None]          # rows never exceed 1
            return off + np.diag(1.0 - off.sum(axis=1))
        s = self.conditions.mixing_scale
        if s == 1.0:
            return self.base_mixing
        mix = self.base_mixing.copy()
        diag = np.diag(mix).copy()
        off = mix - np.diag(diag)
        off *= s
        out = off + np.diag(np.maximum(0.0, 1.0 - off.sum(axis=1)))
        return out

    # ---- observation -----------------------------------------------------

    def snapshot(self) -> dict:
        """Copy of the current state for logging."""
        return {
            "day": self.day,
            "S": self.S.copy(), "E": self.E.copy(), "I": self.I.copy(),
            "R": self.R.copy(), "D": self.D.copy(),
            "total_infected": int(self.I.sum() + self.E.sum()),
            "total_dead": int(self.D.sum()),
            "cities_reached": int((self.cum_infections > 0).sum()),
        }

    def check_conservation(self) -> bool:
        """Check that people are neither created nor lost."""
        total = self.S + self.E + self.I + self.R + self.D
        return bool(np.all(total == self.pop))