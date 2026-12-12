# Outbreak sim

A Plague Inc.-style game on a real air and shipping network. An AI agent (MaskablePPO) picks traits to buy and sell;
you can take over, change the world (hygiene, flights, shipping, season), and watch the most likely infection routes.

## Run it (no terminal)
- **Windows:** double-click `Play.bat`, or right-click `play.py` > Open with > Python.
- **Mac:** double-click `Play.command` (first time: right-click > Open).
- **Any editor (IDLE, VS Code, Thonny, PyCharm):** open `play.py` and press Run.

First launch: if a package is missing, a dialog offers to install it. Needs Python 3.10+.

## In the app
- **PLAY**: pick a disease and who plays the plague (the AI or you).
- **Install AI support**: installs PyTorch and sb3-contrib (large download).
- **Train AI agent**: trains a new agent inside the app, with progress and cancel. The old agent is backed up.
- **Data sources and caveats**: contents of `SOURCES.md`.

Populations, sanitation and disease parameters are placeholders until you add cited datasets (see `SOURCES.md`).
Land travel is not modeled yet. Errors are written to `error.log`.

## Files
`play.py` launcher, `viewer.py` game screen, `env.py` Gymnasium env, `simulator.py` epidemic model,
`pathfinding.py` route search, `train.py` training, `build_network.py` builds `data/network.json` from `data/raw/`.
