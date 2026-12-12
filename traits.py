"""
Abstract "trait" system for the outbreak game.

Traits are deliberately NOT genomic: each one is a bounded multiplier on the
simulator's parameters, with a trade-off, so the agent has real decisions to
make. Values are game-balance placeholders; ranges should eventually be
grounded in the spread of parameters seen across real pathogens.

Pricing
  Every trait has a `tier` (1 = basic, 2 = advanced, 3 = late-game).
  Higher tiers start more expensive (`cost` is the base price) AND get more
  expensive faster as you accumulate traits (TIER_GROWTH). See
  OutbreakEnv.prices() for the formula.

Effect keys
  Simulator modifiers (see simulator.Modifiers):
    transmissibility, incubation, infectious, lethality, oral, respiratory  -> multiplicative
    heat_tolerance                                                            -> additive (capped at 1)
  Environment-level (see env.OutbreakEnv):
    visibility   multiplies how noticeable the outbreak is to the authorities
    cure_speed   multiplies how fast the cure progresses
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trait:
    name: str
    cost: int                  # base price, before escalation
    effects: dict
    requires: tuple = ()
    description: str = ""
    tier: int = 1


# price multiplier added per "effective owned trait", by tier
TIER_GROWTH = {1: 0.04, 2: 0.07, 3: 0.11}

TRAITS: list[Trait] = [
    # --- respiratory route -------------------------------------------------
    Trait("airborne_1", 15, {"respiratory": 1.25}, (),
          "Easier spread through the air", tier=1),
    Trait("airborne_2", 30, {"respiratory": 1.30, "visibility": 1.10}, ("airborne_1",),
          "Much easier airborne spread; slightly more noticeable", tier=2),

    # --- fecal-oral / water route -------------------------------------------
    Trait("waterborne_1", 15, {"oral": 1.30}, (),
          "Better persistence in water and food", tier=1),
    Trait("waterborne_2", 30, {"oral": 1.35, "visibility": 1.10}, ("waterborne_1",),
          "Spreads through water systems much more easily", tier=2),

    # --- environment adaptation ---------------------------------------------
    Trait("climate_tolerance_1", 20, {"heat_tolerance": 0.4}, (),
          "Less seasonal swing in transmission", tier=1),
    Trait("climate_tolerance_2", 35, {"heat_tolerance": 0.4}, ("climate_tolerance_1",),
          "Almost season-independent", tier=2),

    # --- timing / stealth ---------------------------------------------------
    Trait("long_latency", 15, {"incubation": 1.4, "visibility": 0.7}, (),
          "Longer silent phase: harder to detect, slower to ramp", tier=1),
    Trait("rapid_onset", 15, {"incubation": 0.7, "visibility": 1.15}, (),
          "Faster onset: quicker spread, more noticeable", tier=1),
    Trait("hardy_host", 20, {"infectious": 1.3, "lethality": 0.8}, (),
          "Hosts stay infectious longer and are healthier", tier=1),

    # --- severity -----------------------------------------------------------
    Trait("severity_1", 20, {"lethality": 2.0, "visibility": 1.4}, (),
          "More severe illness; much more noticeable", tier=1),
    Trait("severity_2", 40, {"lethality": 2.5, "visibility": 1.5}, ("severity_1",),
          "Very severe illness; very noticeable", tier=2),
    Trait("mild_course", 10, {"lethality": 0.5, "visibility": 0.6}, (),
          "Milder illness; far less noticeable", tier=1),

    # --- late-game: countering the response -----------------------------------
    Trait("treatment_resistance", 55, {"cure_speed": 0.6}, ("hardy_host",),
          "Slows the cure's progress", tier=3),
    Trait("transmission_boost", 55, {"transmissibility": 1.2, "infectious": 0.9},
          ("airborne_1",),
          "Broad boost to spread at the cost of a shorter infectious window", tier=3),
]

TRAIT_INDEX = {t.name: i for i, t in enumerate(TRAITS)}