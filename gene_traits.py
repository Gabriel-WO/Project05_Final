"""
Abstract "trait" system for the outbreak game.

Traits are deliberately NOT genomic: each one is a bounded multiplier on the simulator's parameters.
They only change two things (by design):
  * INFECTIVITY: how easily and how widely the disease spreads
        transmissibility, respiratory, oral, incubation, infectious, heat_tolerance, land
  * SEVERITY: how deadly it is                      lethality
They do NOT change how visible the outbreak is or how fast the cure goes. Awareness is computed
from how many people are infected and how severe the disease is (see OutbreakEnv._update_government).

Pricing
  Every trait has a `tier` (1 = basic, 2 = advanced, 3 = late-game). Higher tiers start more
  expensive AND get more expensive faster as you own more traits (TIER_GROWTH). With every trait
  owned the most expensive one costs about 45-50 points. Devolving refunds only 2-4 points.
  See OutbreakEnv.prices() for the formula.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trait:
    """One purchasable trait: its base price, multiplicative effects, prerequisites and tier."""
    name: str
    cost: int                  # base price, before escalation
    effects: dict
    requires: tuple = ()
    description: str = ""
    tier: int = 1


# price multiplier added per "effective owned trait", by tier
TIER_GROWTH = {1: 0.010, 2: 0.015, 3: 0.020}

TRAITS: list[Trait] = [
    # --- respiratory route -------------------------------------------------
    Trait("airborne_1", 10, {"respiratory": 1.25}, (),
          "Easier spread through the air", tier=1),
    Trait("airborne_2", 20, {"respiratory": 1.30}, ("airborne_1",),
          "Much easier airborne spread", tier=2),

    # --- fecal-oral / water route -------------------------------------------
    Trait("waterborne_1", 10, {"oral": 1.30}, (),
          "Better persistence in water and food", tier=1),
    Trait("waterborne_2", 20, {"oral": 1.35}, ("waterborne_1",),
          "Spreads through water systems much more easily", tier=2),

    # --- overland route (roads, rail, markets, animals) ----------------------
    Trait("overland_1", 10, {"land": 1.8}, (),
          "Travels along roads and rail between neighbouring cities", tier=1),
    Trait("overland_2", 20, {"land": 2.0}, ("overland_1",),
          "Spreads through markets and long-distance transport", tier=2),
    Trait("reservoir_host", 32, {"land": 1.6, "infectious": 1.15}, ("overland_1",),
          "Persists in animals and spills over along trade routes", tier=3),

    # --- environment adaptation / timing ---------------------------------------
    Trait("climate_tolerance_1", 12, {"heat_tolerance": 0.4}, (),
          "Less seasonal swing in transmission", tier=1),
    Trait("climate_tolerance_2", 22, {"heat_tolerance": 0.4}, ("climate_tolerance_1",),
          "Almost season-independent", tier=2),
    Trait("rapid_onset", 10, {"incubation": 0.7}, (),
          "Shorter incubation: faster spread", tier=1),
    Trait("hardy_host", 12, {"infectious": 1.3, "lethality": 0.8}, (),
          "Hosts stay infectious longer and are healthier", tier=1),
    Trait("transmission_boost", 32, {"transmissibility": 1.2, "infectious": 0.9}, ("airborne_1",),
          "Broad boost to spread at the cost of a shorter infectious window", tier=3),

    # --- severity -----------------------------------------------------------
    Trait("mild_course", 8, {"lethality": 0.5}, (),
          "Milder illness: far fewer deaths, so it draws less attention", tier=1),
    Trait("severity_1", 14, {"lethality": 2.0}, (),
          "More severe illness: more deaths, so it draws more attention", tier=1),
    Trait("severity_2", 26, {"lethality": 2.5}, ("severity_1",),
          "Very severe illness", tier=2),

    # --- symptoms: cheap, easy to reach. Each makes the illness a bit more severe and/or easier to pass on
    Trait("coughing", 6, {"respiratory": 1.10, "lethality": 1.15}, (),
          "Droplets carry further; illness is a bit harsher", tier=1),
    Trait("sneezing", 10, {"respiratory": 1.15}, ("coughing",),
          "A stronger burst of airborne spread", tier=1),
    Trait("fever", 6, {"lethality": 1.30}, (),
          "The body is under more strain", tier=1),
    Trait("nausea", 6, {"oral": 1.10, "lethality": 1.15}, (),
          "More contamination, a harsher illness", tier=1),
    Trait("rash", 6, {"lethality": 1.20}, (),
          "A clearly more severe illness", tier=1),
    Trait("fatigue", 6, {"infectious": 1.10, "lethality": 1.10}, (),
          "People stay in contact longer, and are sicker", tier=1),
    Trait("inflammation", 14, {"lethality": 1.5}, ("fever",),
          "The illness becomes serious", tier=2),
    Trait("pneumonia", 16, {"lethality": 1.8, "respiratory": 1.08}, ("coughing",),
          "Much more severe, a little more airborne", tier=2),
    Trait("dehydration", 14, {"lethality": 1.6, "oral": 1.08}, ("nausea",),
          "Much more severe, a little more waterborne", tier=2),
    Trait("organ_stress", 24, {"lethality": 2.0}, ("inflammation",),
          "The most severe symptom", tier=3),

    # --- extra spread routes (cheap) --------------------------------------------
    Trait("contact_spread", 8, {"transmissibility": 1.10}, (),
          "Spreads through everyday contact", tier=1),
    Trait("surface_survival", 10, {"transmissibility": 1.10, "oral": 1.10}, ("contact_spread",),
          "Survives on surfaces and in water for longer", tier=2),
    Trait("persistent_carriage", 10, {"infectious": 1.2}, (),
          "People stay infectious for longer", tier=1),
    Trait("vector_transmission", 12, {"land": 1.3, "oral": 1.10}, ("overland_1",),
          "Carried by animals and insects along roads", tier=2),
]

TRAIT_INDEX = {t.name: i for i, t in enumerate(TRAITS)}