"""
Outbreak sim: the one file to run. Double-click it, or press "Run" in any editor. No terminal needed.

  * Start menu: pick a disease and who plays the plague (the trained AI, or you).
  * Play: choose where the plague starts, evolve it (the game pauses), and fight the cure director.
  * Train: teach both AIs (plague agent + cure director) from inside the app, with a progress bar.
  * Install: if PyTorch is missing, a button installs the AI packages for you.
  * How it works / Data sources: what the project does, and where the data comes from.

If a required package is missing the first time you run this, a small dialog offers to install it.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

REQUIRED = [("pygame", "pygame"), ("numpy", "numpy"), ("gymnasium", "gymnasium"), ("networkx", "networkx")]
AI_PACKAGES = ["torch", "sb3-contrib"]


# --------------------------------------------------------------------------
# Start-up helpers that must work before pygame is available
# --------------------------------------------------------------------------

def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _dialog(title: str, text: str, ask: bool = False) -> bool:
    """Show a message box without ever importing tkinter into this process.

    macOS: a native dialog through osascript (Tk can abort the whole program on some Macs).
    Elsewhere: tkinter in a throw-away subprocess, so a Tk failure cannot take the game down.
    Falls back to printing."""
    try:
        if sys.platform == "darwin":
            esc = lambda t: str(t).replace("\\", "\\\\").replace('"', '\\"')
            buttons = '{"No", "Yes"} default button "Yes"' if ask else '{"OK"} default button "OK"'
            script = f'display dialog "{esc(text)}" with title "{esc(title)}" buttons {buttons}'
            r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
            return r.returncode == 0 and (not ask or "Yes" in r.stdout)
        code = ("import sys, tkinter\nfrom tkinter import messagebox\nr = tkinter.Tk(); r.withdraw()\n"
                "t, m, ask = sys.argv[1], sys.argv[2], sys.argv[3] == '1'\n"
                "ok = messagebox.askyesno(t, m) if ask else (messagebox.showinfo(t, m) or True)\n"
                "sys.exit(0 if ok else 3)")
        r = subprocess.run([sys.executable, "-c", code, title, text, "1" if ask else "0"], timeout=600)
        if r.returncode in (0, 3):
            return r.returncode == 0
        raise RuntimeError("dialog failed")
    except Exception:                                   # noqa: BLE001
        print(f"{title}\n{text}")
        return False


def bootstrap() -> None:
    """Make sure the required packages exist; offer to install them if not, then restart."""
    missing = [pip for mod, pip in REQUIRED if not _have(mod)]
    if not missing:
        return
    cmd = f"{sys.executable} -m pip install " + " ".join(missing)
    if not _dialog("Outbreak sim: first-time setup",
                   f"This game needs these Python packages: {', '.join(missing)}.\n\nInstall them now? "
                   "(needs an internet connection; takes about a minute)", ask=True):
        _dialog("Outbreak sim", "To install them yourself, run:\n\n" + cmd)
        sys.exit(1)
    result = subprocess.run([sys.executable, "-m", "pip", "install", *missing], capture_output=True, text=True)
    if result.returncode != 0:
        _dialog("Outbreak sim: install failed", (result.stderr or result.stdout)[-1200:] + "\n\nTry running:\n" + cmd)
        sys.exit(1)
    importlib.invalidate_caches()
    os.execv(sys.executable, [sys.executable] + sys.argv)       # restart with the new packages


bootstrap()

import pygame                                           # noqa: E402

from presets import DISEASES, load_network              # noqa: E402
from viewer import (AMBER, BG, BLUE, DIM, FAINT, FONT_NAMES, GREEN, H, RED, TEXT, W,   # noqa: E402
                    Viewer, make_screen, present, to_canvas_event, wrap_text)
import gfx  # noqa: E402

PLAGUE_ZIP = os.path.join(HERE, "models", "plague_agent.zip")
DIRECTOR_ZIP = os.path.join(HERE, "models", "cure_director.zip")
SOURCES_MD = os.path.join(HERE, "SOURCES.md")
PANEL = (22, 50, 108)

ABOUT = """# What this project is
A Plague Inc.-style game whose opponents are trained with machine learning. Two AI agents play against each other on a real air and shipping network: a PLAGUE AGENT that decides which traits to evolve and when, and a CURE DIRECTOR that decides how to fund research, raise surveillance, and close airports and ports. You can play the plague yourself against the cure director, or change the world and the director's strength to make the plague agent's job harder.

# 1. Pathfinding (search)
Travel between cities is a weighted graph built from real flight routes (OpenFlights), shipping lanes, and an assumed overland layer (roads, rail, animals) that you control with the land-travel slider and the overland traits. Every edge gets the cost -ln p, where p is the chance that one infectious person in city A seeds city B. Dijkstra's algorithm (A* with a zero heuristic) then finds the most likely chain of cities the outbreak will travel through, and Yen's k-shortest-paths gives the runner-up routes. This is the same idea as the 'effective distance' of Brockmann and Helbing (Science, 2013). The game uses it for the route forecast, the 'click a city' routes, and as a feature in the start-city advisor. The sea layer is also a shortest-path problem over real shipping lanes.

# 2. Reinforcement learning
Each agent is a neural-network policy trained with MaskablePPO (proximal policy optimization). The plague agent's actions are buy / sell / wait on 29 traits (spread routes, overland, symptoms, severity, adaptation); the cure director's are research, surveillance, hygiene campaign, and closing or reopening each airport and port. Action masks forbid illegal moves (not enough points, missing prerequisite, no funds). The two agents are trained alternately, a simple form of self-play: each round, one agent trains against a frozen copy of the other, mixed with scripted and random opponents so it does not overfit. Rewards come from infections, deaths and reach (plague) and their negatives plus finishing the cure (director).\n\nWHAT THE CURE AI IS TRAINED TO DO: finish the cure while keeping infections and deaths low. Once a week it picks one move (wait, fund research, boost surveillance, hygiene campaign, close or reopen one airport or port). It only sees the cases it has detected, awareness, funds, cure progress and its own closures. In the game, press C (or the Cure AI button) to see its goal and every move it makes with a short reason.

# 3. Machine learning (supervised)
The start-city advisor is a ridge-regression model. Features describe each (disease, city): how far the pathfinding says it can seed the network, population, air connectivity, sanitation and the disease's fecal-oral share. It is fit on the returns the trained plague agent actually achieved from each starting city, and checked with leave-one-city-out cross-validation.

# How the pieces connect
Search gives the graph of likely routes and the advisor's best feature. The simulator (a stochastic SEIRD metapopulation model) turns the network and the disease into epidemics. Reinforcement learning chooses actions inside that simulator. The supervised model learns from the RL agent's results which starting cities are strongest. The cure director is the RL agent that learns to counter the plague agent, so improving one makes the other's training harder.

# Honest limits
Populations, sanitation and disease parameters are still placeholders until cited datasets are added. There is no land-travel dataset, so the overland layer is an assumption you can scale. Awareness is computed only from how many people are infected and how severe the disease is; traits change only infectivity and severity. Country shading on the map shows the infection of the nearest modelled city. The start-city advisor is fit on a few dozen averages and ignores the sliders and season. See Data sources for citations.
"""


# --------------------------------------------------------------------------
# Small UI toolkit
# --------------------------------------------------------------------------

class Btn:
    def __init__(self, rect, label, key, enabled=True, selected=False):
        self.rect, self.label, self.key = pygame.Rect(rect), label, key
        self.enabled, self.selected = enabled, selected


def draw_btn(screen, font, b: Btn, mouse):
    hover = b.enabled and b.rect.collidepoint(mouse)
    fill = (50, 112, 205) if b.selected else ((44, 84, 156) if hover else (30, 60, 120))
    gfx.rect(screen, fill, b.rect, border_radius=8)
    gfx.rect(screen, BLUE if (hover or b.selected) else FAINT, b.rect, 2 if b.selected else 1, border_radius=8)
    surf = font.render(b.label, True, TEXT if b.enabled else FAINT)
    r = surf.get_rect(center=(int(b.rect.centerx * gfx.SC), int(b.rect.centery * gfx.SC)))
    screen.blit(surf, r)


def wrap(font, text, width):
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        if para.startswith("#"):
            lines.append(para)
            continue
        cur = ""
        for w in para.split():
            trial = (cur + " " + w).strip()
            if font.size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


class BackgroundJob:
    """A worker thread with a log and progress the UI can read without blocking."""

    def __init__(self):
        self.log: list[str] = []
        self.progress: dict = {}
        self.stop = False
        self.done = False
        self.ok = False
        self.error = ""
        self.started = time.time()
        self.thread: threading.Thread | None = None

    def start(self, target):
        def run():
            try:
                self.ok = bool(target(self))
            except Exception as exc:                    # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                self.log.append(traceback.format_exc()[-600:])
            finally:
                self.done = True
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()


def ai_status():
    """(usable, one-line status). Does not import torch (that takes seconds)."""
    if not (_have("torch") and _have("sb3_contrib")):
        return False, "AI needs PyTorch + sb3-contrib: use 'Install AI support'"
    if not os.path.exists(PLAGUE_ZIP):
        return False, "no trained agents yet: use 'Train the AIs'"
    director = "trained cure director" if os.path.exists(DIRECTOR_ZIP) else "scripted cure director (train one)"
    return True, f"plague agent ready, {director}"


# --------------------------------------------------------------------------
# The app
# --------------------------------------------------------------------------

class App:
    def __init__(self):
        make_screen()
        pygame.display.set_caption("Outbreak sim")
        self.clock = pygame.time.Clock()
        mk = lambda n, b=False: gfx.Font(n, b)
        self.f_s, self.f_m, self.f_l, self.f_xl, self.f_xxl = mk(14), mk(17), mk(22, True), mk(32, True), mk(52, True)
        self.state = "menu"
        self.disease = "influenza"
        self.ai_choice = True
        self.viewer: Viewer | None = None
        self.mouse = (0, 0)
        self.buttons: list[Btn] = []
        self.message = ""
        self.train_steps = 200_000
        self.job: BackgroundJob | None = None
        self.scroll = 0
        self.doc_lines: list[str] = []
        self.doc_title = ""
        self.running = True

    # ---------------------------------------------------------------- actions

    def click(self, key: str):
        if key.startswith("disease:"):
            self.disease = key.split(":", 1)[1]
        elif key == "who:ai":
            self.ai_choice = True
        elif key == "who:me":
            self.ai_choice = False
        elif key == "play":
            self.start_play()
        elif key == "train":
            self.state, self.job, self.message = "train", None, ""
        elif key == "install":
            self.state, self.job = "install", None
        elif key == "sources":
            self.open_doc("DATA SOURCES AND CAVEATS", open(SOURCES_MD, encoding="utf-8").read()
                          if os.path.exists(SOURCES_MD) else "SOURCES.md was not found next to play.py.")
        elif key == "about":
            self.open_doc("HOW IT WORKS", ABOUT)
        elif key == "quit":
            self.running = False
        elif key == "back":
            if self.job and not self.job.done:
                self.job.stop = True
            self.state = "menu"
        elif key.startswith("steps:"):
            self.train_steps = int(key.split(":", 1)[1])
        elif key == "train_go":
            self.start_training()
        elif key == "train_cancel" and self.job:
            self.job.stop = True
        elif key == "install_go":
            self.start_install()

    def start_play(self):
        gfx.begin_frame()
        self.screen.fill(BG)
        t = self.f_xl.render("loading...", True, TEXT)
        self.screen.blit(t, t.get_rect(center=(int(W // 2 * gfx.SC), int(H // 2 * gfx.SC))))
        present(self.screen)
        usable, _ = ai_status()
        try:
            self.viewer = Viewer(model_path=PLAGUE_ZIP, director_path=DIRECTOR_ZIP, disease=self.disease,
                                 use_ai=self.ai_choice and usable, screen=self.screen, embedded=True)
            self.state = "play"
        except Exception as exc:                        # noqa: BLE001
            self.message = f"could not start: {type(exc).__name__}: {exc}"
            self.state = "menu"

    def open_doc(self, title, text):
        text = text.replace("`", "").replace("**", "").replace("<", "").replace(">", "")
        self.doc_title, self.doc_lines = title, wrap(self.f_m, text, W - 320)
        self.scroll, self.state = 0, "doc"

    def start_training(self):
        if self.job and not self.job.done:
            return
        total = self.train_steps
        per = max(total // 4, 2000)                         # 2 rounds x (plague + director)

        def work(job: BackgroundJob):
            import train                                    # imports torch / sb3 (slow, so inside the thread)
            job.log.append("training both agents: plague agent and cure director")
            ok = train.train_agents(per, per, 2, progress=job.progress, should_stop=lambda: job.stop)
            if not ok:
                job.log.append("cancelled; nothing was changed")
                return False
            job.log.append("saved both agents")
            job.progress["phase"] = "learning the start-city advisor (rollouts + ridge regression)"
            try:
                import origin
                from sb3_contrib import MaskablePPO
                model = MaskablePPO.load(train.PLAGUE_PATH)
                ret = origin.collect(model, episodes=3, progress=lambda a, b: job.progress.update(adv=a, adv_total=b))
                m = origin.fit(ret)
                origin.save(m)
                job.log.append(f"advisor saved (cross-validated correlation {m['cv_correlation']:.2f})")
            except Exception as exc:                        # noqa: BLE001
                job.log.append(f"advisor skipped: {type(exc).__name__}: {exc}")
            return True

        self.job = BackgroundJob()
        self.job.progress.update(steps=0, total=total)
        self.job.start(work)

    def start_install(self):
        if self.job and not self.job.done:
            return

        def work(job: BackgroundJob):
            cmd = [sys.executable, "-m", "pip", "install", *AI_PACKAGES]
            job.log.append("running: " + " ".join(cmd))
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                job.log.append(line.rstrip()[:150])
                if job.stop:
                    proc.terminate()
                    return False
            importlib.invalidate_caches()
            return proc.wait() == 0

        self.job = BackgroundJob()
        self.job.start(work)

    # ---------------------------------------------------------------- events

    def handle_event(self, ev):
        if ev.type == pygame.QUIT:
            self.running = False
            return
        if ev.type == pygame.MOUSEMOTION:
            self.mouse = ev.pos
        if self.state == "play" and self.viewer:
            if not self.viewer.handle_event(ev):
                self.running = False
            return
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                if self.state != "menu":
                    self.click("back")
            elif self.state == "doc":
                step = {pygame.K_DOWN: 3, pygame.K_UP: -3, pygame.K_PAGEDOWN: 20, pygame.K_PAGEUP: -20}.get(ev.key)
                if step:
                    self.scroll = max(0, self.scroll + step)
        elif ev.type == pygame.MOUSEWHEEL and self.state == "doc":
            self.scroll = max(0, self.scroll - ev.y * 3)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for b in self.buttons:
                if b.enabled and b.rect.collidepoint(ev.pos):
                    self.click(b.key)
                    break

    # ---------------------------------------------------------------- drawing

    @property
    def screen(self):
        return gfx.canvas()

    def text(self, s, pos, font=None, color=TEXT, anchor="tl"):
        surf = (font or self.f_m).render(s, True, color)
        r = surf.get_rect()
        setattr(r, {"tl": "topleft", "tc": "midtop", "tr": "topright", "mc": "center"}[anchor],
                (int(pos[0] * gfx.SC), int(pos[1] * gfx.SC)))
        self.screen.blit(surf, r)

    def draw_buttons(self):
        for b in self.buttons:
            draw_btn(self.screen, self.f_m, b, self.mouse)

    def draw_menu(self):
        usable, ai_text = ai_status()
        have_ai_pkgs = _have("torch") and _have("sb3_contrib")
        self.text("OUTBREAK SIM", (120, 60), self.f_xxl)
        self.text("A plague AI and a cure AI fight over a real air and shipping network. Play the plague yourself, or make the AI's job harder.",
                  (122, 130), self.f_m, DIM)
        self.text("DISEASE", (120, 190), self.f_s, FAINT)
        self.text("WHO PLAYS THE PLAGUE?", (120, 290), self.f_s, FAINT)
        self.buttons = [Btn((120 + k * 148, 214, 140, 46), d.title(), f"disease:{d}", selected=(d == self.disease))
                        for k, d in enumerate(DISEASES)]
        self.buttons += [Btn((120, 314, 260, 46), "The trained AI", "who:ai", enabled=usable, selected=self.ai_choice and usable),
                         Btn((390, 314, 260, 46), "Me", "who:me", selected=not (self.ai_choice and usable))]
        if not usable:
            self.text(ai_text, (122, 368), self.f_s, AMBER)
        self.buttons += [Btn((120, 410, 360, 64), "PLAY", "play"),
                         Btn((120, 494, 360, 46), "Train the AIs", "train", enabled=have_ai_pkgs),
                         Btn((120, 548, 360, 46), "Install AI support (PyTorch)", "install", enabled=not have_ai_pkgs),
                         Btn((120, 602, 360, 46), "How it works", "about"),
                         Btn((120, 656, 360, 46), "Data sources and caveats", "sources"),
                         Btn((120, 710, 360, 46), "Quit", "quit")]
        self.draw_buttons()
        if self.message:
            self.text(self.message, (120, 780), self.f_s, RED)

        box = pygame.Rect(740, 190, 740, 566)
        gfx.rect(self.screen, PANEL, box, border_radius=10)
        d = DISEASES[self.disease]
        self.text(self.disease.upper(), (box.x + 24, box.y + 18), self.f_l, AMBER)
        stats = (f"R0 {d.r0:g}   incubation {d.incubation_days:g} d   infectious {d.infectious_days:g} d   "
                 f"fatality {d.ifr:.1%}   {'immunity fades' if d.waning_days else 'lasting immunity'}")
        self.text(stats, (box.x + 24, box.y + 48), self.f_s, DIM)
        y = box.y + 76
        for line in wrap_text(self.f_m, d.blurb, box.w - 48):
            self.text(line, (box.x + 24, y), self.f_m, TEXT)
            y += 24
        y += 14
        net = load_network()
        lines = [
            ("STATUS", FAINT),
            (f"AIs: {'ready - ' + ai_text if usable else ai_text}", GREEN if usable else AMBER),
            ("Travel: real flights (OpenFlights, 2014) + shipping lanes + an assumed overland layer" if net else
             "Travel: simple distance model (data/network.json not found)", GREEN if net else AMBER),
            ("", TEXT),
            ("HOW A GAME GOES", FAINT),
            ("1.  Pick where the outbreak starts (click a city, or let the advisor choose).", TEXT),
            ("2.  Press E to evolve traits. The game pauses while you shop.", TEXT),
            ("3.  Awareness rises with infected people and severity. The Cure AI then", TEXT),
            ("     funds research and closes airports and ports. Press C to watch its moves.", TEXT),
            ("4.  World button: hygiene, travel, season and the Cure AI's strength.", TEXT),
            ("", TEXT),
            ("KEYS", FAINT),
            ("Space pause   E evolve   N +1 day   Up/Down speed   C Cure AI   W world", DIM),
            ("G graph   L routes   P forecast   M who plays   R restart   Esc menu", DIM),
        ]
        for k, (s_, c) in enumerate(lines):
            self.text(s_, (box.x + 24, y + k * 25), self.f_m if c != FAINT else self.f_s, c)

    def draw_train(self):
        self.text("TRAIN THE AIs", (120, 60), self.f_xl)
        self.text("Trains the plague agent and the cure director against each other (2 rounds), then learns the start-city advisor. "
                  "Times are rough and depend on your computer.", (122, 110), self.f_s, DIM)
        job = self.job
        running = bool(job and not job.done)
        self.buttons = []
        for k, (steps, label) in enumerate(((60_000, "Quick   (60k steps, a few minutes)"), (200_000, "Standard   (200k steps)"),
                                            (480_000, "Thorough   (480k steps, longer)"))):
            self.buttons.append(Btn((120, 160 + k * 60, 420, 48), label, f"steps:{steps}", enabled=not running,
                                    selected=self.train_steps == steps))
        self.buttons += [Btn((120, 360, 200, 52), "Start", "train_go", enabled=not running),
                         Btn((340, 360, 200, 52), "Cancel", "train_cancel", enabled=running),
                         Btn((120, 430, 420, 48), "Back to menu", "back")]
        self.draw_buttons()
        box = pygame.Rect(600, 160, 880, 420)
        gfx.rect(self.screen, PANEL, box, border_radius=10)
        if not job:
            self.text("Press Start. Your current agents are backed up before they are replaced.", (box.x + 24, box.y + 24), self.f_m, DIM)
            return
        p = job.progress
        steps, total = p.get("steps", 0), max(p.get("total", 1), 1)
        frac = min(steps / total, 1.0)
        gfx.rect(self.screen, (40, 72, 134), (box.x + 24, box.y + 28, 830, 26), border_radius=6)
        gfx.rect(self.screen, BLUE, (box.x + 24, box.y + 28, int(830 * frac), 26), border_radius=6)
        elapsed = time.time() - job.started
        eta = (elapsed / frac - elapsed) if frac > 0.02 and not job.done else 0
        self.text(f"{steps:,} / {total:,} steps   ({frac:.0%})", (box.x + 24, box.y + 68), self.f_m)
        if p.get("phase"):
            rnd = f"round {p.get('round', 1)}/{p.get('rounds', 2)}: " if "adv" not in p else ""
            self.text(f"{rnd}{p['phase']}", (box.x + 24, box.y + 98), self.f_m, AMBER)
        if "adv_total" in p:
            self.text(f"advisor rollouts {p['adv']}/{p['adv_total']}", (box.x + 24, box.y + 126), self.f_s, DIM)
        self.text(f"elapsed {elapsed / 60:.1f} min" + (f"   about {eta / 60:.1f} min left" if eta else ""), (box.x + 24, box.y + 150), self.f_s, DIM)
        if "mean_return" in p:
            self.text(f"mean episode return in the current phase: {p['mean_return']:.2f}", (box.x + 24, box.y + 174), self.f_s, DIM)
        for k, line in enumerate(job.log[-6:]):
            self.text(line, (box.x + 24, box.y + 220 + k * 22), self.f_s, DIM)
        if job.done:
            if job.error:
                self.text("Training failed: " + job.error, (box.x + 24, box.y + 370), self.f_m, RED)
            elif job.ok:
                self.text("Done. Go back to the menu and press PLAY.", (box.x + 24, box.y + 370), self.f_m, GREEN)
            else:
                self.text("Cancelled.", (box.x + 24, box.y + 370), self.f_m, AMBER)

    def draw_install(self):
        self.text("INSTALL AI SUPPORT", (120, 60), self.f_xl)
        self.text("Installs PyTorch and sb3-contrib with pip (a large download, several hundred MB). Needs an internet connection.",
                  (122, 110), self.f_s, DIM)
        job = self.job
        running = bool(job and not job.done)
        self.buttons = [Btn((120, 160, 200, 52), "Install", "install_go", enabled=not running), Btn((340, 160, 200, 52), "Back", "back")]
        self.draw_buttons()
        box = pygame.Rect(120, 240, 1360, 560)
        gfx.rect(self.screen, PANEL, box, border_radius=10)
        if job:
            for k, line in enumerate(job.log[-20:]):
                self.text(line, (box.x + 20, box.y + 16 + k * 24), self.f_s, DIM)
            if job.done:
                msg, col = (("Installed. Go back and press 'Train the AIs'.", GREEN) if job.ok
                            else ("Install failed or was cancelled; see the log above. " + job.error, RED))
                self.text(msg, (box.x + 20, box.bottom - 40), self.f_m, col)

    def draw_doc(self):
        self.buttons = [Btn((120, 24, 140, 40), "Back", "back")]
        self.draw_buttons()
        self.text(self.doc_title, (290, 28), self.f_l)
        top, line_h = 90, 24
        visible = (H - top - 30) // line_h
        self.scroll = min(self.scroll, max(0, len(self.doc_lines) - visible))
        for k, line in enumerate(self.doc_lines[self.scroll:self.scroll + visible]):
            head = line.startswith("#")
            self.text(line.lstrip("# ") if head else line, (160, top + k * line_h), self.f_l if head else self.f_m,
                      AMBER if head else TEXT)
        self.text("scroll: mouse wheel, Up/Down, PageUp/PageDown", (W - 40, 34), self.f_s, FAINT, "tr")

    # ---------------------------------------------------------------- main loop

    def run(self):
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                self.handle_event(to_canvas_event(ev))
            if self.state == "play" and self.viewer:
                if self.viewer.want_menu:
                    self.viewer.want_menu, self.state, self.viewer = False, "menu", None
                    continue
                self.viewer.mouse = self.mouse
                self.viewer.update(dt)
                self.viewer.draw()
                continue
            gfx.begin_frame()
            self.screen.fill(BG)
            getattr(self, f"draw_{self.state}")()
            present(self.screen)
        pygame.quit()


def main():
    try:
        App().run()
    except Exception:                                     # noqa: BLE001
        err = traceback.format_exc()
        with open(os.path.join(HERE, "error.log"), "w", encoding="utf-8") as f:
            f.write(err)
        _dialog("Outbreak sim crashed", "Sorry, something went wrong. Details were saved to error.log:\n\n" + err[-900:])
        raise


if __name__ == "__main__":
    main()