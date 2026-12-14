"""
Build the real air + sea connectivity layers for the demo cities.

    python3 build_network.py            # reads data/raw/*, writes data/network.json

Inputs (see SOURCES.md for citations, licenses and caveats)
  data/raw/airports.dat, data/raw/routes.dat   OpenFlights (ODbL; route data frozen June 2014)
  data/raw/Shipping_Lanes_v1.geojson           Benden 2022, georeferenced from a 2012 CIA map

What is real and what is assumed
  REAL:     which airports are linked by scheduled routes (as of 2014);
            the geometry and topology of the major shipping lanes.
  ASSUMED:  which airports/port stand for each city (CITY_GATEWAYS below),
            that route-record counts are a proxy for traffic (no passenger volumes
            exist in the data), the one-stop discount, the air/sea split and the
            overall off-home contact fraction. All are parameters at the top of this file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from presets import _CITY_ROWS

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "network.json"

# ---- modelling assumptions (all documented in SOURCES.md) -----------------
OFF_HOME_TOTAL = 0.05      # fraction of a city's contacts that are outside the city (legacy value)
AIR_SHARE = 0.85           # share of those outside contacts that travel by air
SEA_SHARE = 0.15           # ... and by sea (via gateway ports)
ONE_STOP_TARGET = 0.30     # on city pairs with direct service, one-stop itineraries add ~30% on average
HUB_CLIP = (0.25, 3.0)     # per-city scaling of outside contacts by airport route volume
LANE_SNAP_DEG = 2.0        # lane vertices on different lanes closer than this are treated as one junction
LANE_TYPE_COST = {"Major": 1.0, "Middle": 1.2, "Minor": 1.5}   # prefer major lanes
SEA_DISTANCE_EXPONENT = 1.0
SEA_NEIGHBOURS_EXPORTED = 3   # sea paths kept per city for drawing

# Overland layer: NO dataset behind this. It is a placeholder the player can scale (the "land travel"
# slider and the overland traits). Cities on the same landmass are linked with weight
#     sqrt(population of the other city) * exp(-distance / LAND_DECAY_KM),
# rescaled so that the average city that has any land link sends LAND_MEAN_ROW of its contacts overland.
LAND_MEAN_ROW = 0.010
LAND_DECAY_KM = 1200.0
LAND_GROUPS = {   # landmass each city sits on; islands (Tokyo, Sydney) have no land links
    "Americas": ["New York", "Mexico City", "Sao Paulo"],
    "Afro-Eurasia": ["London", "Lagos", "Cairo", "Moscow", "Delhi", "Dhaka", "Beijing", "Johannesburg", "Nairobi"],
}

# city -> airports (IATA) and one gateway port (name, lat, lon). Port coordinates are
# approximate and chosen by the author as each metro's main container gateway.
CITY_GATEWAYS = {
    "New York":    dict(airports=["JFK", "EWR", "LGA"], port=("Port of New York and New Jersey", 40.67, -74.15)),
    "Mexico City": dict(airports=["MEX"],               port=("Manzanillo", 19.05, -104.32)),
    "Sao Paulo":   dict(airports=["GRU", "CGH", "VCP"], port=("Santos", -23.98, -46.30)),
    "London":      dict(airports=["LHR", "LGW", "STN", "LTN", "LCY"], port=("London Gateway / Tilbury", 51.50, 0.45)),
    "Lagos":       dict(airports=["LOS"],               port=("Apapa", 6.44, 3.36)),
    "Cairo":       dict(airports=["CAI"],               port=("Port Said", 31.26, 32.30)),
    "Moscow":      dict(airports=["SVO", "DME", "VKO"], port=None),   # inland: no sea gateway modelled
    "Delhi":       dict(airports=["DEL"],               port=("Nhava Sheva (Mumbai)", 18.95, 72.95)),
    "Dhaka":       dict(airports=["DAC"],               port=("Chittagong", 22.31, 91.80)),
    "Beijing":     dict(airports=["PEK"],               port=("Tianjin", 38.99, 117.75)),   # PKX opened 2019: not in 2014 data
    "Tokyo":       dict(airports=["HND", "NRT"],        port=("Yokohama", 35.45, 139.65)),
    "Sydney":      dict(airports=["SYD"],               port=("Port Botany", -33.97, 151.22)),
    "Johannesburg": dict(airports=["JNB"],              port=("Durban", -29.87, 31.03)),
    "Nairobi":     dict(airports=["NBO"],               port=("Mombasa", -4.05, 39.67)),
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/lon points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def sha256(path: Path) -> str:
    """SHA-256 hash of a file, recorded so the data can be verified."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Air
# --------------------------------------------------------------------------

def build_air(cities):
    """Build the air-travel mixing matrix from OpenFlights routes (route counts plus a one-stop discount)."""
    airports = {}
    with open(RAW / "airports.dat", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            iata = row[4]
            if iata and iata != r"\N":
                airports[iata] = (float(row[6]), float(row[7]), row[1])

    counts = defaultdict(int)
    n_rows = n_used = 0
    with open(RAW / "routes.dat", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            n_rows += 1
            src, dst, codeshare, stops = row[2], row[4], row[6], row[7]
            if codeshare == "Y" or stops != "0" or src == r"\N" or dst == r"\N":
                continue                      # drop codeshares (double counting) and multi-stop records
            counts[(src, dst)] += 1
            n_used += 1
    codes = sorted({c for pair in counts for c in pair})
    idx = {c: k for k, c in enumerate(codes)}
    A = np.zeros((len(codes), len(codes)))
    for (a, b), v in counts.items():
        A[idx[a], idx[b]] += v
    sym = (A + A.T) / 2.0                     # undirected route-record count
    print(f"routes.dat: {n_rows} rows, {n_used} direct non-codeshare records, {len(codes)} airports with service")

    # validate the airport-to-city mapping
    city_air = []
    for name, lat, lon, *_ in cities:
        rows = []
        for code in CITY_GATEWAYS[name]["airports"]:
            assert code in airports, f"{code} missing from airports.dat"
            assert code in idx, f"{code} has no routes in routes.dat (opened after 2014?)"
            alat, alon, aname = airports[code]
            d = haversine_km(lat, lon, alat, alon)
            assert d < 80, f"{code} is {d:.0f} km from {name}"
            rows.append(idx[code])
        city_air.append(rows)
        print(f"  {name:12s} airports {CITY_GATEWAYS[name]['airports']} (max {max(haversine_km(lat, lon, *airports[c][:2]) for c in CITY_GATEWAYS[name]['airports']):.0f} km from centre)")

    n = len(cities)
    direct = np.zeros((n, n))
    onestop = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for a in city_air[i]:
                for b in city_air[j]:
                    direct[i, j] += sym[a, b]
                    k_mask = np.ones(len(codes), bool); k_mask[[a, b]] = False
                    onestop[i, j] += np.minimum(sym[a], sym[b])[k_mask].sum()

    has_direct = direct > 0
    ratios = onestop[has_direct] / direct[has_direct]
    delta = ONE_STOP_TARGET / float(np.mean(ratios))
    air_w = direct + delta * onestop
    print(f"  pairs with direct service: {int(has_direct.sum() / 2)}/{n * (n - 1) // 2} | one-stop discount delta = {delta:.4f} "
          f"(so connections add ~{ONE_STOP_TARGET:.0%} on average where direct service exists)")

    hub = np.array([sym[rows].sum() for rows in city_air])
    hub_factor = np.clip(hub / hub.mean(), *HUB_CLIP)
    air = np.zeros((n, n))
    for i in range(n):
        row = air_w[i]
        assert row.sum() > 0
        air[i] = OFF_HOME_TOTAL * AIR_SHARE * hub_factor[i] * row / row.sum()
    info = dict(direct=direct, onestop=onestop, delta=delta, hub=hub, hub_factor=hub_factor,
                n_routes_rows=n_rows, n_routes_used=n_used)
    return air, info


# --------------------------------------------------------------------------
# Sea
# --------------------------------------------------------------------------

def build_sea(cities):
    """Build the sea-travel mixing matrix by routing between ports over the shipping-lane graph."""
    gj = json.load(open(RAW / "Shipping_Lanes_v1.geojson"))
    pts, node_edges, line_id = [], [], []
    lid = 0
    for feat in gj["features"]:
        ftype = feat["properties"]["Type"]
        geom = feat["geometry"]
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        for line in lines:
            base = len(pts)
            pts += [(c[0], c[1]) for c in line]
            line_id += [lid] * len(line)
            lid += 1
            node_edges += [(base + k, base + k + 1, ftype) for k in range(len(line) - 1)]
    P = np.array(pts)
    G = nx.Graph()
    for a, b, t in node_edges:
        w = haversine_km(P[a][1], P[a][0], P[b][1], P[b][0]) * LANE_TYPE_COST[t]
        if G.has_edge(a, b):
            w = min(w, G[a][b]["weight"])
        G.add_edge(a, b, weight=w)
    tree = cKDTree(P)
    n_snapped = 0
    for a, b in tree.query_pairs(LANE_SNAP_DEG):
        if line_id[a] != line_id[b] and not G.has_edge(a, b):
            G.add_edge(a, b, weight=haversine_km(P[a][1], P[a][0], P[b][1], P[b][0]) * 1.5)   # junction links at "Minor" cost
            n_snapped += 1
    print(f"shipping lanes: {len(node_edges)} segments, {len(P)} vertices, {n_snapped} snapped junction links, "
          f"{nx.number_connected_components(G)} component(s)")

    n = len(cities)
    port_node, access_km = {}, {}
    for i, (name, *_rest) in enumerate(cities):
        port = CITY_GATEWAYS[name]["port"]
        if port is None:
            continue
        _, plat, plon = port
        d, k = tree.query([plon, plat])
        km = haversine_km(plat, plon, P[k][1], P[k][0])
        assert km < 1500, f"{port[0]} is {km:.0f} km from the nearest lane vertex"
        print(f"  {name:12s} gateway {port[0]:32s} feeder leg to nearest lane: {km:5.0f} km")
        port_node[i], access_km[i] = int(k), km

    dist = np.full((n, n), np.inf)
    straight = np.zeros((n, n))
    paths = {}
    for i in port_node:
        lengths, node_paths = nx.single_source_dijkstra(G, port_node[i], weight="weight")
        for j in port_node:
            if i == j or port_node[j] not in lengths:
                continue
            dist[i, j] = lengths[port_node[j]] + access_km[i] + access_km[j]
            paths[(i, j)] = node_paths[port_node[j]]
            straight[i, j] = haversine_km(cities[i][1], cities[i][2], cities[j][1], cities[j][2])
    sea = np.zeros((n, n))
    pop = np.array([c[3] for c in cities], dtype=float)
    for i in port_node:
        w = np.zeros(n)
        for j in port_node:
            if j != i and np.isfinite(dist[i, j]):
                w[j] = pop[j] / (dist[i, j] / 1000.0) ** SEA_DISTANCE_EXPONENT
        if w.sum() > 0:
            sea[i] = OFF_HOME_TOTAL * SEA_SHARE * w / w.sum()

    # polylines (lon, lat) for the nearest few sea neighbours per city, for drawing
    sea_paths = []
    for i in port_node:
        nbrs = [j for j in np.argsort(-sea[i])[:SEA_NEIGHBOURS_EXPORTED] if sea[i, j] > 0]
        for j in nbrs:
            key = (min(i, j), max(i, j))
            if any(sp["pair"] == [int(key[0]), int(key[1])] for sp in sea_paths):
                continue
            node_list = paths[key] if key in paths else paths[(j, i)][::-1]
            coords = [P[k] for k in node_list][::2] + [P[node_list[-1]]]
            plat_i, plon_i = CITY_GATEWAYS[cities[key[0]][0]]["port"][1:]
            plat_j, plon_j = CITY_GATEWAYS[cities[key[1]][0]]["port"][1:]
            line = [[plon_i, plat_i]] + [[round(float(c[0]), 3), round(float(c[1]), 3)] for c in coords] + [[plon_j, plat_j]]
            sea_paths.append(dict(pair=[int(key[0]), int(key[1])], km=round(float(dist[key[0], key[1]]), 0), line=line))
    return sea, dict(dist=dist, straight=straight, access_km=access_km, paths=sea_paths, n_components=nx.number_connected_components(G))


# --------------------------------------------------------------------------
# Land (assumed, see LAND_* above)
# --------------------------------------------------------------------------

def build_land(cities):
    """Build the assumed overland mixing matrix: cities on one landmass, weighted by population and distance."""
    names = [c[0] for c in cities]
    n = len(cities)
    raw = np.zeros((n, n))
    for group in LAND_GROUPS.values():
        for a in group:
            for b in group:
                if a == b:
                    continue
                i, j = names.index(a), names.index(b)
                d = haversine_km(cities[i][1], cities[i][2], cities[j][1], cities[j][2])
                raw[i, j] = math.sqrt(cities[j][3]) * math.exp(-d / LAND_DECAY_KM)
    linked = raw.sum(axis=1) > 0
    scale = LAND_MEAN_ROW * linked.sum() / raw.sum(axis=1)[linked].sum()
    return raw * scale


def main():
    """Build data/network.json from the raw datasets and print a short sanity report."""
    cities = _CITY_ROWS
    print("== air ==")
    air, ai = build_air(cities)
    print("\n== sea ==")
    sea, si = build_sea(cities)

    names = [c[0] for c in cities]
    land = build_land(cities)
    print("\n== sanity ==")
    print("overland contact share per city:", ", ".join(f"{nm} {land[i].sum():.3f}" for i, nm in enumerate([c[0] for c in cities])))
    print("strongest air partners (share of that city's air contacts):")
    for i, nm in enumerate(names):
        order = np.argsort(-air[i])[:3]
        print(f"  {nm:12s} " + ", ".join(f"{names[j]} {air[i, j] / air[i].sum():.0%}" for j in order) + f" | hub x{ai['hub_factor'][i]:.2f}")
    print("sea route length vs straight line (ratio should be >= ~1):")
    for i, j in [(0, 3), (2, 4), (3, 11), (9, 10), (0, 10)]:
        print(f"  {names[i]:12s}-> {names[j]:12s} {si['dist'][i, j]:8,.0f} km by lane vs {si['straight'][i, j]:8,.0f} km straight  (x{si['dist'][i, j] / si['straight'][i, j]:.2f})")
    unreach = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
               if CITY_GATEWAYS[names[i]]["port"] and CITY_GATEWAYS[names[j]]["port"] and not np.isfinite(si["dist"][i, j])]
    print("unreachable port pairs:", unreach or "none")
    print(f"row sums (air+sea off-home share): min {(air + sea).sum(1).min():.3f}, max {(air + sea).sum(1).max():.3f}")

    out = dict(
        cities=names,
        air=air.round(7).tolist(),
        sea=sea.round(7).tolist(),
        land=land.round(7).tolist(),
        sea_paths=si["paths"],
        ports={nm: CITY_GATEWAYS[nm]["port"] for nm in names},
        airports={nm: CITY_GATEWAYS[nm]["airports"] for nm in names},
        params=dict(OFF_HOME_TOTAL=OFF_HOME_TOTAL, AIR_SHARE=AIR_SHARE, SEA_SHARE=SEA_SHARE,
                    ONE_STOP_TARGET=ONE_STOP_TARGET, one_stop_delta=ai["delta"], HUB_CLIP=HUB_CLIP,
                    LANE_SNAP_DEG=LANE_SNAP_DEG, LANE_TYPE_COST=LANE_TYPE_COST,
                    SEA_DISTANCE_EXPONENT=SEA_DISTANCE_EXPONENT),
        provenance={p.name: sha256(p) for p in (RAW / "airports.dat", RAW / "routes.dat", RAW / "Shipping_Lanes_v1.geojson")},
    )
    OUT.write_text(json.dumps(out))
    print(f"\nwrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()