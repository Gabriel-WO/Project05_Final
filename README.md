# Outbreak Sim

**Project04_FINAL | ADV Machine Learning & AI**

## The question
*Can an A\*-style search, a reinforcement-learning agent and a supervised model be combined in one game so that two AIs
compete over a realistic travel network, and what does each technique actually contribute?*

The project is a Plague Inc.-style strategy game. An epidemic spreads between 14 major cities over a real air-route
network, a real shipping-lane network and an overland layer. A plague agent (reinforcement learning) chooses how the
disease evolves, a cure director (reinforcement learning) responds, route search (A\*/Dijkstra) explains how the disease
travels, and a ridge-regression advisor (supervised ML) recommends start cities. You can play the plague yourself or
watch the AI do it.

## Approach in one paragraph
Build a stochastic epidemic simulator on real network data, wrap it as a Gymnasium environment, train two MaskablePPO
agents against each other, use path search both as a visualisation and as a feature for a small supervised model, and
evaluate everything against simple baselines. Where I lacked data I used clearly labelled placeholders (see `SOURCES.md`).

## How to play
1. Run `play.py` (double-click `Play.command` / `Play.bat`, or press Run in any editor). Needs Python 3.10+. If a
   package is missing, a dialog offers to install it. No terminal is required.
2. In the menu pick a **disease** (influenza, measles, cholera, covid) and **who plays the plague**: *AI* or *Me*. Press **PLAY**.
3. **Choose a start city.** The ranking on the left lists the best starting cities for that disease; or let the AI pick.
4. **Evolve.** Spend DNA points on traits (transmission, overland, symptoms, severity, adaptation). Hover a trait to see
   its effect on the four bars: Infectivity, Lethality, Duration and Resilience. Devolving a trait refunds a few points.
   DNA points are earned as the infection grows and reaches new cities.
5. **Watch the outbreak.** Planes, ships and land links carry the disease; vehicles turn red when an end of the route is
   infected. A cure AI watches the world, raises awareness, funds research and closes airports and ports. You win by
   infecting the world before the cure completes.

Keys and buttons: pause/step, a speed chevron (1, 2 or 4 days per second), toggles for Routes, Forecast, Graph,
Disease (D), World settings and Cure AI (C, a log of the cure AI's moves with reasons), `E` for the evolve screen.
The **World** panel changes hygiene, air/sea/land travel, season, and how strongly the authorities react.
The menu also has **Train the AIs** and **Data sources and caveats**.

## How the AI is used
The project has three learned or searched components. Details and data caveats are in `SOURCES.md`.

| Component | Method | What it does |
|---|---|---|
| Pathfinding | Dijkstra (A* with a zero heuristic) and Yen's k-best paths over -ln(p) edge costs | Finds the most likely infection routes. Drives the route overlay, the forecast, and a feature for the advisor. Based on the effective distance idea of Brockmann and Helbing (2013). |
| Plague agent | Reinforcement learning: MaskablePPO (sb3-contrib) | Every 7 days buys or devolves one of 29 traits, or waits. Illegal moves are masked out. |
| Cure director | Reinforcement learning: MaskablePPO | Every 7 days waits, funds research, boosts surveillance, runs a hygiene campaign, or closes/reopens an airport or port. |
| Start-city advisor | Supervised ML: ridge regression | Predicts how well each start city does, from pathfinding reach, population, hub score, sanitation, oral route and land connectivity. Checked with leave-one-city-out cross-validation. |

**Rewards.** The plague agent gets +1.0 per share of the world newly infected, +20.0 per share newly dead, +0.5 per
share of cities newly reached, minus 0.1 per rise in government response, minus 0.5 if the cure completes, a penalty if the
disease dies out early, and minus 0.01 for an illegal move. The cure director gets the negative of that reward, plus 1 when
the cure completes (a zero-sum game).

**Training.** The two agents train in alternating rounds of self-play, each against a mix of frozen learned opponents and
simple scripted or random ones, with randomized disease, start city, season, hygiene and travel settings. Hyperparameters
are in `train.py` (`PPO_KW`). Trained policies are saved in `models/`, and the advisor in `data/origin_model.json`.

**What the cure director sees.** Detected cases per city (surveillance improves this), public awareness, funds, cure
progress and its own closures. It does not see the plague's traits.

## The model of the world
A stochastic SEIRD (susceptible, exposed, infectious, recovered, dead) metapopulation model with daily binomial draws.
Exposure of city i is `beta_i * sum_j C_ij * I_j / N_j`, where `C` blends air, sea and overland mixing. Seasonality acts on
the respiratory route, hygiene on the oral route, and immunity wanes at a disease-specific rate. Public awareness grows with
the infected share and the severity of the disease; the government response lags awareness; and the cure speed depends on
awareness, research and severity. Traits change only infectivity, lethality, incubation, infectious period and resilience.

## Files
| File | Purpose |
|---|---|
| `play.py` | Launcher and menu: disease and player choice, in-app training, data and caveats page. |
| `viewer.py` | The game screen: map, evolve screen, panels, animation and input. |
| `gfx.py` | Drawing layer: antialiased shapes, fonts and scaling so the game stays sharp at any window size. |
| `simulator.py` | The SEIRD epidemic model and travel mixing. |
| `env.py` | Gymnasium environment for the plague agent: actions, masks, rewards, trait economy, awareness and the cure rules. |
| `defender_env.py` | Gymnasium environment for the cure director, with plague-model or scripted opponents. |
| `gene_traits.py` | The 29 traits, their costs, prerequisites and effects. (Not named `traits.py`, which a PyPI package can shadow.) |
| `presets.py` | The four diseases, their parameters and descriptions, and the 14 cities. |
| `pathfinding.py` | Dijkstra, Yen's k-best paths and effective-distance helpers. |
| `origin.py` | Start-city advisor: features, ridge regression, rollouts and cross-validation. |
| `train.py` | Self-play training, baselines (always wait, random, cheapest-first) and evaluation. |
| `build_network.py` | Builds `data/network.json` from the raw datasets in `data/raw/`. |
| `validate_paths.py` | Sanity checks for the path search against the network. |
| `data/` | `network.json` (air, sea and land mixing), `land.json` (map shapes), `origin_model.json` (advisor), `raw/` (source files). |
| `models/` | Trained plague agent and cure director (`.zip`). |
| `SOURCES.md` | Data sources, licenses, assumptions and placeholders. |
| `requirements.txt` | Python packages: pygame, numpy, gymnasium, networkx; torch and sb3-contrib for the AI; scipy for data building. |

## Data and limitations
Real data: OpenFlights airports and routes (2014 snapshot), Benden's global shipping lanes, Natural Earth country shapes.
Assumed or placeholder: overland travel, city populations and sanitation, disease parameters, immunity waning, the
awareness and cure mechanics, trait costs and the reward weights. Route counts stand in for passenger traffic. The advisor
is validated against the same simulator it learned from, so it shows consistency, not real-world accuracy. See `SOURCES.md`.

## Retraining
After changing the city list, traits or observations, retrain from the menu (**Train the AIs**) or run `python train.py`;
old models no longer fit when the observation size changes.

## Results
Mean plague-agent return per game, averaged over four diseases (12 games each):

| Policy | vs scripted cure AI | vs trained cure AI |
|---|---|---|
| Always wait | 1.2 | 1.2 |
| Random legal move | 1.4 | 1.4 |
| Cheapest trait first | 2.7 | 2.3 |
| **Trained plague agent** | **10.0** | **9.9** |

- The trained agent clearly beats every baseline. Part of that gap comes from my reward design: the death weight of 20 made
  cheap lethal symptoms very strong. Returns are only comparable within the same reward setup.
- The trained cure director is only about as good as my scripted one. It did not clearly learn a better strategy.
- Start-city advisor: leave-one-city-out correlation 0.99, mean regret 0.16 (on a scale of about 20). This is validated
  against the same simulator it was trained on, so it shows consistency, not real-world accuracy.
- Negative or unclear findings: self-play ran only a few rounds, there is no evidence of convergence to an equilibrium, and the
  samples are small. See the limitations in `SOURCES.md`.

## Documented assistance and resources
**AI assistance (honest disclosure).** I built this project in a long conversation with Claude (Anthropic), a coding
assistant. Claude wrote most of the first-draft code and documentation under my direction, and ran training and tests in
its own sandbox. I chose the topic and the direction, decided what to change at each step (for example the trait economy,
the awareness mechanic, the colours, the slower pace and the interface), and reviewed and ran the game on my own machine.
Claude also explained the algorithms to me. Because Claude produced much of the code, I am responsible for understanding it
well enough to explain and defend it, and the sections above and the slides are written for that purpose.

## AI Use

I used **Claude (Anthropic)** to help build this project.

**Other resources.** OpenFlights (airports and routes, ODbL), Benden's Global Shipping Lanes (Zenodo), Natural Earth,
Brockmann and Helbing (2013) for effective distance, and the Plague Inc. game and wiki as design inspiration. Libraries:
pygame, numpy, gymnasium, networkx, PyTorch, stable-baselines3 and sb3-contrib, scipy. No code was copied from classmates.