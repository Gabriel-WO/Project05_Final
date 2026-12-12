# Outbreak sim

A Plague Inc.-style game on a real air and shipping network with two trained AIs: a plague agent that picks traits to evolve,
and a cure director that funds research, boosts surveillance and closes airports and ports. You choose where the plague
starts, evolve it on a pausing evolve screen (or watch the AI do it), and change the world and the authorities' strength.

## Run it (no terminal)
- **Windows:** double-click `Play.bat`, or right-click `play.py` > Open with > Python.
- **Mac:** double-click `Play.command` (first time: right-click > Open).
- **Any editor (IDLE, VS Code, Thonny, PyCharm):** open `play.py` and press Run.

First launch: if a package is missing, a dialog offers to install it. Needs Python 3.10+.

## In the app
- **PLAY**: pick a disease and who plays the plague (the AI or you).
- **Install AI support**: installs PyTorch and sb3-contrib (large download).
- **Train the AIs**: trains both agents against each other inside the app (progress bar, cancel), then the start-city advisor. Old agents are backed up.
- **How it works**: how pathfinding, reinforcement learning and supervised ML fit together.
- **Data sources and caveats**: contents of `SOURCES.md`.

Populations, sanitation and disease parameters are placeholders until you add cited datasets (see `SOURCES.md`).
Land travel is not modeled yet. Errors are written to `error.log`.

## Files
`play.py` launcher, `viewer.py` game screen, `env.py` plague-side Gymnasium env (+ the director's rules), `defender_env.py` the cure
director's env, `simulator.py` epidemic model, `pathfinding.py` route search, `origin.py` start-city advisor (ridge regression),
`gene_traits.py` the 29 traits, `train.py` training, `build_network.py` builds `data/network.json` from `data/raw/`.
Note: the traits file is `gene_traits.py` because a PyPI package named `traits` can shadow a file called `traits.py`.

## What changed in this version
- Window opens at about 70% of your desktop and is resizable; the game is drawn on a fixed canvas and scaled.
- Slower, gentler cure and response; immunity wanes (R to S), so epidemics do not burn out so fast.
- Trait prices: cheapest 8, most expensive about 32 at the start and about 49 after owning everything. Devolve refunds 2-4 points.
- Overland (land) transmission: 14 cities (Johannesburg and Nairobi added), a "land travel" slider (0-5x) and three overland traits.
- Each disease has a short description shown in the menu and on the start-city screen.
- Awareness = f(share infected, severity). Traits only change infectivity and severity.

Delete your old `models/*.zip` before running: the observation size changed, so use the new zips.

## Latest changes
- 14 new cheap traits: symptoms (coughing, sneezing, fever, nausea, rash, fatigue, inflammation, pneumonia, dehydration, organ stress) and extra spread routes. They only change infectivity and severity. Prices run from 6 to about 51 with everything owned.
- Game speed is in days per second (default 2, range 0.5-16). The AI still decides once a week.
- Brighter theme, larger text, a bigger default window.
- **Cure AI panel** (key C): goal, reward, moves, what it can see, and a log of every move with a reason.
- Retrain after replacing files (Menu > Train), or use the included models.