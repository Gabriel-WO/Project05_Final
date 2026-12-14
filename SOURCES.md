# Data sources, licenses and caveats

Accessed 2026-12-09. Raw files are in `data/raw/`; `build_network.py` turns them into
`data/network.json`, which records SHA-256 hashes of each input under `provenance`.

## Cited sources

### 1. Flights: OpenFlights airport and route data
- **What:** `airports.dat` (7,698 airports) and `routes.dat` (67,663 route records).
- **Where:** OpenFlights, "Airport, airline and route data", <https://openflights.org/data>.
  Files fetched from <https://github.com/jpatokal/openflights/tree/master/data>.
- **License (as stated on the data page):** the Airport, Airline, Plane and Route Databases
  are made available under the **Open Database License (ODbL)**; individual contents fall under
  the Database Contents License. The page asks that you acknowledge the source and license
  derived works that you make public under a free license.
- **Currency warning (from the same page):** *"The third-party that OpenFlights uses for route
  data ceased providing updates in June 2014"*, and the data is of historical value only. All
  air connectivity here is therefore **a 2014 snapshot**. (For example, Beijing Daxing, opened 2019,
  is absent, so Beijing is represented by PEK only.)
- **Fields used:** source/destination IATA codes, codeshare flag, number of stops.
  Codeshares and multi-stop records are dropped. 53,055 direct records remain, covering
  3,189 airports.
- **Not in the data:** passenger counts, flight frequencies or seat capacity. Route-record
  counts are used as a *proxy* for traffic.

### 2. Shipping: Global Shipping Lanes
- **Citation (requested by the author):** Benden, P. (2022). *Global Shipping Lanes* [Data set].
  Zenodo. <https://doi.org/10.5281/zenodo.6361763>
- **Repository:** <https://github.com/newzealandpaul/Shipping-Lanes>, file
  `data/Shipping_Lanes_v1.geojson` (3 multi-line features, 239 polylines, 28,766 vertices; attribute
  `Type` is `Major`, `Middle` or `Minor`).
- **Provenance (per its README):** routes georeferenced from the *Map of The Worlds Oceans,
  October 2012* by the Central Intelligence Agency, <https://www.loc.gov/item/2013591571/>,
  with corrections by the author.
- **License:** the `LICENSE` file is **CC BY 4.0, excluding Statista**. The README text calls it
  a "custom Creative Commons Attribution-ShareAlike 4.0" license but links to the CC BY 4.0
  page, so the repository is internally inconsistent. Treat it conservatively: attribute, and
  keep any redistributed derivative (`data/network.json` embeds simplified lane polylines)
  under the same terms.
- **What the author says about `Type`:** it designates the importance of a lane and
  "does correspond somewhat with traffic". It is **not** a traffic volume.

### 3. Method reference (route search)
- Brockmann, D. and Helbing, D. (2013). "The Hidden Geometry of Complex, Network-Driven Contagion
  Phenomena", *Science*. Record: <https://agris.fao.org/search/en/records/65df64bf0f3e94b9e5d81b89>.
  (Volume and pages not verified here.) `pathfinding.py` uses the same idea, shortest paths on
  -log(probability) edge weights, but with edge probabilities taken from this simulator's own
  exposure formula rather than their flux-share definition (both are implemented; see
  `validate_paths.py` for how each performed).

## What is real, what is assumed

| Part of the model | Status |
|---|---|
| Which airports are linked by scheduled direct routes | **Real (OpenFlights, 2014)** |
| Shape and connectivity of the major sea lanes | **Real (Benden 2022 / CIA 2012 map)** |
| Which airports and which port belong to each city | Author's choice (`CITY_GATEWAYS` in `build_network.py`); airports checked to exist, have routes, and lie within 80 km of the city centre |
| Route counts as a proxy for traffic | Assumption |
| One-stop connections through other airports | Included with a discount (delta = 0.0075 per one-stop itinerary) set so that, where direct service exists, connections add about 30% on average. The 30% is an assumption |
| Each city's outside contacts scaled by airport route volume | Assumption (clipped to 0.25x-3x the mean) |
| 5% of contacts are outside the home city; 85% of those by air, 15% by sea | Assumptions (the 5% is the earlier placeholder) |
| Sea weights = destination population / lane distance | Assumption (no port-traffic data used) |
| City populations, sanitation scores, disease parameters | **Still placeholders. Not sourced** (see "Next") |

## Known limitations

- **The lane map is a schematic of open-ocean routes.** Coverage near some coasts is thin, so
  gateway ports connect through straight "feeder" legs counted in the route length:
  Chittagong 1,353 km, Apapa (Lagos) 639 km, Manzanillo (Mexico City) 375 km, Santos
  341 km, London 88 km, Nhava Sheva 47 km, New York/New Jersey 28 km, Port Said 25 km,
  Tianjin 18 km, Sydney 17 km, Yokohama 12 km. Veracruz was rejected as Mexico City's port
  because the nearest lane was 766 km away; Manzanillo was used instead.
- **Lanes were joined where vertices of different lanes lie within 2 degrees.** At 1 degree
  the network split into two parts and the South Atlantic had no crossing (Santos-Lagos came out
  at 2.6x the straight-line distance, 1.5x at 2 degrees). Some routes are still long, e.g. New
  York to Yokohama is 25,000 km by lane graph (2.3x straight line).
- **Land travel is not modelled at all** (no road, rail or border links), only air and sea. With
  12 widely spaced metros this mostly matters for neighbours such as Delhi and Dhaka, and it
  would need a finer node set (countries or regions) plus a land-border source.
- **Route forecasts** (`validate_paths.py`): the per-person seeding probability ranks cities by real
  arrival day well (Spearman about 0.95), but no static route tree beats "everything seeded directly
  by the origin" at naming the exact parent. The live forecast (who seeds each uninfected city next,
  given current prevalence) is calibrated: stated probability 75-88% vs observed accuracy 76-89%.
- **Moscow has no sea gateway** in this model (inland), so it only connects by air.
- **Travel is instantaneous mixing**, not individual journeys, so ships carry infection with no
  voyage delay, and arrival times (days to weeks) are faster than reality. The overall
  size of travel is not calibrated against any real spread event.
- Airport mapping uses 2014 data, so any city served mostly by newer routes is understated.

## Next, to remove the remaining placeholders
City populations (UN World Urbanization Prospects), sanitation (WHO/UNICEF Joint Monitoring
Programme), disease parameters (published R0, incubation and infectious periods). These hosts were
not reachable from the build environment, so none of those figures is cited yet.

## Map outlines (added)

- **Natural Earth 1:110m admin-0 countries** (public domain), taken from the sample data bundled with `geopandas` 0.14
  (`naturalearth_lowres`), simplified and stored as `data/land.json`. Used only to draw the world map.
  Source: https://www.naturalearthdata.com/ . The shading of a country shows the infection level of the
  nearest modelled city (within 4,500 km), not a per-country simulation.

## Game-mechanic assumptions (not from data)

- **Cure director** (the second agent): funds, research levels, surveillance levels, hygiene campaigns and the cost
  of closing an airport or port are game-balance numbers, not estimates of real public-health budgets.
  The cure base time (`cure_days = 200`) was tuned for game pacing.
- **Start-city advisor**: a ridge-regression model fit on simulated games (see `origin.py`), so it reflects this
  simulator and its placeholder inputs, not real-world outbreak origins.

## Assumptions added in this version (not from datasets yet)
- **Overland layer**: no dataset. Cities on the same landmass are linked with weight sqrt(pop) * exp(-distance/1200 km), scaled so an average linked city sends 1% of contacts overland. Controlled by the land-travel slider and overland traits. Replace with real border-crossing / road data when you have it.
- **Johannesburg and Nairobi**: population and sanitation are placeholders.
- **Waning immunity** (influenza 300 d, cholera 300 d, covid 240 d, measles none): placeholders.
- **Awareness**: raw = 1 - exp(-24 * surveillance * (1 + 0.5 * level) * infected_fraction * (0.15 + 0.85 * severity)), smoothed daily; severity = min(1, sqrt(IFR/0.02)). A game mechanic, not a measured quantity.
- **Trait costs and refunds** are game-balance numbers.
