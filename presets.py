"""
Disease presets and a demo world.

!! PLACEHOLDER VALUES !!
Everything here is rounded from commonly cited literature ranges so the
simulator has something sensible to run on. None of it is calibrated yet.
Next step is replacing each number with a sourced estimate (and a citation
in a comment): WHO/CDC for disease parameters, WorldPop/UN for population,
World Bank WASH indicators for sanitation, OpenFlights for the travel network.
"""

from simulator import City, Disease

DISEASES = {
    # R0 ~1.3-1.8, latent ~2d, infectious ~4d, IFR ~0.1%, strongly seasonal
    "influenza": Disease("influenza", r0=1.6, incubation_days=2.0,
                         infectious_days=4.0, ifr=0.001,
                         oral_share=0.0, seasonality=0.35),
    # R0 ~12-18, latent ~10d, infectious ~8d, very contagious, weakly seasonal
    "measles": Disease("measles", r0=14.0, incubation_days=10.0,
                       infectious_days=8.0, ifr=0.002,
                       oral_share=0.0, seasonality=0.10),
    # R0 ~1.5-3 (context dependent), incubation ~1.5d, mostly waterborne
    "cholera": Disease("cholera", r0=2.0, incubation_days=1.5,
                       infectious_days=5.0, ifr=0.02,
                       oral_share=0.95, seasonality=0.05),
    # ancestral-strain-like: R0 ~2.5-3, incubation ~5d, infectious ~7d
    "covid": Disease("covid", r0=2.8, incubation_days=5.0,
                     infectious_days=7.0, ifr=0.006,
                     oral_share=0.0, seasonality=0.20),
}

# name, lat, lon, population (approx. metro, millions), sanitation 0..1 (rough guess)
_CITY_ROWS = [
    ("New York",      40.71,  -74.01, 19_500_000, 0.95),
    ("Mexico City",   19.43,  -99.13, 21_800_000, 0.75),
    ("Sao Paulo",    -23.55,  -46.63, 22_400_000, 0.70),
    ("London",        51.51,   -0.13,  9_500_000, 0.97),
    ("Lagos",          6.52,    3.38, 15_900_000, 0.30),
    ("Cairo",         30.04,   31.24, 21_300_000, 0.65),
    ("Moscow",        55.76,   37.62, 12_600_000, 0.90),
    ("Delhi",         28.61,   77.21, 32_000_000, 0.40),
    ("Dhaka",         23.81,   90.41, 22_500_000, 0.35),
    ("Beijing",       39.90,  116.41, 21_500_000, 0.80),
    ("Tokyo",         35.68,  139.69, 37_000_000, 0.98),
    ("Sydney",       -33.87,  151.21,  5_300_000, 0.97),
]


def demo_cities() -> list[City]:
    return [City(n, la, lo, p, s) for n, la, lo, p, s in _CITY_ROWS]


# --------------------------------------------------------------------------
# Real air + sea network (built by build_network.py from OpenFlights and the
# Global Shipping Lanes dataset; see SOURCES.md for citations and caveats)
# --------------------------------------------------------------------------

import os as _os
NETWORK_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data", "network.json")


def load_network(path: str = NETWORK_PATH) -> dict | None:
    """Returns {"air": ndarray, "sea": ndarray, "sea_paths": [...], "ports": {...}, "airports": {...}}
    or None if the file has not been built (callers then fall back to the gravity model)."""
    import json
    import os

    import numpy as np

    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    names = [r[0] for r in _CITY_ROWS]
    if d["cities"] != names:
        raise ValueError(f"{path} was built for {d['cities']}, but presets has {names}; rerun build_network.py")
    d["air"] = np.array(d["air"])
    d["sea"] = np.array(d["sea"])
    return d
