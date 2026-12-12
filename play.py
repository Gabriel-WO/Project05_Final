"""
Outbreak sim: the one file to run. Double-click it, or press "Run" in any editor. No terminal needed.

  * Start menu: pick a disease and who plays the plague (the trained AI, or you).
  * Play: the map, traits, sliders, routes and forecast (see the buttons under the map).
  * Train: teach a new AI agent from inside the app (a progress bar, cancel any time).
  * Install: if PyTorch is missing, a button installs the AI packages for you.
  * Data sources: the citations and caveats for the flight and shipping data.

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
    """Show a message with tkinter if it exists (askyesno when ask=True); otherwise print."""
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        try:
            return bool(messagebox.askyesno(title, text) if ask else messagebox.showinfo(title, text) or True)
        finally:
            root.destroy()
    except Exception:                                   # noqa: BLE001  (no tkinter / no display)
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
from viewer import (BG, BLUE, DIM, FAINT, FONT_NAMES, GREEN, H, RED, TEXT, W, AMBER,   # noqa: E402
                    Viewer, make_screen)

MODEL_ZIP = os.path.join(HERE, "models", "maskable_ppo_sell.zip")
SOURCES_MD = os.path.join(HERE, "SOURCES.md")
PANEL = (22, 29, 46)


# --------------------------------------------------------------------------
# Small UI toolkit
# --------------------------------------------------------------------------

class Btn:
    def __init__(self, rect, label, key, enabled=True, selected=False):
        self.rect, self.label, self.key = pygame.Rect(rect), label, key
        self.enabled, self.selected = enabled, selected


def draw_btn(screen, font, b: Btn, mouse, big=False):
    hover = b.enabled and b.rect.collidepoint(mouse)
    fill = (46, 72, 112) if b.selected else ((38, 48, 72) if hover else (26, 33, 52))
    pygame.draw.rect(screen, fill, b.rect, border_radius=8)
    pygame.draw.rect(screen, BLUE if (hover or b.selected) else FAINT, b.rect, 2 if b.selected else 1, border_radius=8)
    surf = font.render(b.label, True, TEXT if b.enabled else FAINT)
    screen.blit(surf, surf.get_rect(center=b.rect.center))


def wrap(font, text, width):
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        indent = len(para) - len(para.lstrip())
        words, cur = para.split(), " " * min(indent, 8)
        for w in words:
            trial = (cur + " " + w).strip() if cur.strip() else cur + w
            if font.size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = "    " + w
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
    if not os.path.exists(MODEL_ZIP):
        return False, "no trained agent yet: use 'Train AI agent'"
    return True, "trained agent found (models/maskable_ppo_sell.zip)"


# --------------------------------------------------------------------------
# The app
# --------------------------------------------------------------------------

class App:
    def __init__(self, model_path=None):
        self.screen = make_screen()
        pygame.display.set_caption("Outbreak sim")
        self.clock = pygame.time.Clock()
        mk = lambda n, b=False: pygame.font.SysFont(FONT_NAMES, n, bold=b)
        self.f_s, self.f_m, self.f_l, self.f_xl, self.f_xxl = mk(13), mk(15), mk(20, True), mk(30, True), mk(46, True)
        self.model_path = model_path or MODEL_ZIP
        self.state = "menu"
        self.disease = "influenza"
        self.ai_choice = True
        self.viewer: Viewer | None = None
        self.mouse = (0, 0)
        self.buttons: list[Btn] = []
        self.message = ""
        self.train_steps = 60_000
        self.job: BackgroundJob | None = None
        self.scroll = 0
        self.sources_lines: list[str] = []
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
            self.open_sources()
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
        self.screen.fill(BG)
        t = self.f_xl.render("loading...", True, TEXT)
        self.screen.blit(t, t.get_rect(center=(W // 2, H // 2)))
        pygame.display.flip()
        usable, _ = ai_status()
        try:
            self.viewer = Viewer(model_path=self.model_path, disease=self.disease, use_ai=self.ai_choice and usable,
                                 screen=self.screen, embedded=True)
            self.state = "play"
        except Exception as exc:                        # noqa: BLE001
            self.message = f"could not start: {type(exc).__name__}: {exc}"
            self.state = "menu"

    def open_sources(self):
        try:
            text = open(SOURCES_MD, encoding="utf-8").read()
        except OSError:
            text = "SOURCES.md was not found next to play.py."
        text = text.replace("`", "").replace("**", "").replace("<", "").replace(">", "")
        self.sources_lines = wrap(self.f_s, text, W - 200)
        self.scroll, self.state = 0, "sources"

    def start_training(self):
        if self.job and not self.job.done:
            return
        steps = self.train_steps

        def work(job: BackgroundJob):
            import train                                  # imports torch / sb3 (slow, so inside the thread)
            job.log.append("training started")
            ok = train.train_agent(steps, path=self.model_path[:-4], progress=job.progress,
                                   should_stop=lambda: job.stop)
            job.log.append("saved the new agent" if ok else "cancelled; nothing was changed")
            return ok

        self.job = BackgroundJob()
        self.job.progress.update(steps=0, total=steps)
        self.job.start(work)

    def start_install(self):
        if self.job and not self.job.done:
            return

        def work(job: BackgroundJob):
            cmd = [sys.executable, "-m", "pip", "install", *AI_PACKAGES]
            job.log.append("running: " + " ".join(cmd))
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                job.log.append(line.rstrip()[:140])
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
                self.click("back") if self.state != "menu" else None
            elif self.state == "sources":
                step = {pygame.K_DOWN: 3, pygame.K_UP: -3, pygame.K_PAGEDOWN: 20, pygame.K_PAGEUP: -20}.get(ev.key)
                if step:
                    self.scroll = max(0, self.scroll + step)
        elif ev.type == pygame.MOUSEWHEEL and self.state == "sources":
            self.scroll = max(0, self.scroll - ev.y * 3)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for b in self.buttons:
                if b.enabled and b.rect.collidepoint(ev.pos):
                    self.click(b.key)
                    break

    # ---------------------------------------------------------------- drawing

    def text(self, s, pos, font=None, color=TEXT, anchor="tl"):
        surf = (font or self.f_m).render(s, True, color)
        r = surf.get_rect()
        setattr(r, {"tl": "topleft", "tc": "midtop", "tr": "topright", "mc": "center"}[anchor], pos)
        self.screen.blit(surf, r)

    def draw_buttons(self):
        for b in self.buttons:
            draw_btn(self.screen, self.f_m, b, self.mouse)

    def draw_menu(self):
        usable, ai_text = ai_status()
        self.text("OUTBREAK SIM", (80, 50), self.f_xxl)
        self.text("An AI plays the plague on a real air and shipping network. You can take over, or fight it.",
                  (82, 112), self.f_m, DIM)
        self.text("DISEASE", (80, 160), self.f_s, FAINT)
        self.text("WHO PLAYS THE PLAGUE?", (80, 250), self.f_s, FAINT)
        self.buttons = [Btn((80 + k * 136, 182, 128, 42), d.title(), f"disease:{d}", selected=(d == self.disease))
                        for k, d in enumerate(DISEASES)]
        self.buttons += [Btn((80, 272, 230, 42), "The trained AI", "who:ai", enabled=usable, selected=self.ai_choice and usable),
                         Btn((320, 272, 230, 42), "Me", "who:me", selected=not (self.ai_choice and usable))]
        if not usable:
            self.text(ai_text, (82, 322), self.f_s, AMBER)
        self.buttons += [Btn((80, 360, 300, 60), "PLAY", "play"),
                         Btn((80, 440, 300, 42), "Train AI agent", "train", enabled=_have("torch") and _have("sb3_contrib")),
                         Btn((80, 490, 300, 42), "Install AI support (PyTorch)", "install",
                             enabled=not (_have("torch") and _have("sb3_contrib"))),
                         Btn((80, 540, 300, 42), "Data sources and caveats", "sources"),
                         Btn((80, 590, 300, 42), "Quit", "quit")]
        self.draw_buttons()
        if self.message:
            self.text(self.message, (80, 645), self.f_s, RED)

        box = pygame.Rect(640, 160, 560, 500)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=10)
        net = load_network()
        lines = [
            ("STATUS", FAINT),
            (f"AI: {'ready' if usable else ai_text}", GREEN if usable else AMBER),
            ("Travel: real flights (OpenFlights, 2014) + real shipping lanes" if net else
             "Travel: simple distance model (data/network.json not found)", GREEN if net else AMBER),
            ("", TEXT),
            ("IN THE GAME", FAINT),
            ("Buttons under the map: pause, step, speed, reset, next disease,", TEXT),
            ("who plays, show routes, route forecast, back to this menu.", TEXT),
            ("Sliders: hygiene, flights, shipping and season change the world live.", TEXT),
            ("Click a trait to buy or sell it (when you play the plague).", TEXT),
            ("Click a city to see the most likely routes to it.", TEXT),
            ("Keys: Space pause, N step, Up/Down speed, R reset, Tab disease,", DIM),
            ("M who plays, L routes, P forecast, S screenshot, Esc menu.", DIM),
            ("", TEXT),
            ("The AI is a MaskablePPO agent trained in this simulator.", DIM),
            ("Populations, sanitation and disease numbers are placeholders;", DIM),
            ("see Data sources for what is real and what is assumed.", DIM),
        ]
        for k, (s, c) in enumerate(lines):
            self.text(s, (box.x + 20, box.y + 18 + k * 26), self.f_m if c != FAINT else self.f_s, c)

    def draw_train(self):
        self.text("TRAIN AI AGENT", (80, 50), self.f_xl)
        self.text("The agent learns by playing thousands of simulated games. Estimates are for a typical laptop; yours may differ.",
                  (82, 100), self.f_s, DIM)
        job = self.job
        running = bool(job and not job.done)
        self.buttons = []
        for k, (steps, label) in enumerate(((60_000, "Quick  (60k steps, ~3 min)"), (150_000, "Standard  (150k, ~8 min)"),
                                            (450_000, "Thorough  (450k, ~25 min)"))):
            self.buttons.append(Btn((80, 140 + k * 54, 340, 44), label, f"steps:{steps}", enabled=not running,
                                    selected=self.train_steps == steps))
        self.buttons += [Btn((80, 320, 160, 48), "Start", "train_go", enabled=not running),
                         Btn((260, 320, 160, 48), "Cancel", "train_cancel", enabled=running),
                         Btn((80, 390, 340, 44), "Back to menu", "back", enabled=True)]
        self.draw_buttons()
        box = pygame.Rect(480, 140, 720, 320)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=10)
        if not job:
            self.text("Press Start. The current agent is backed up before it is replaced.", (box.x + 20, box.y + 20), self.f_m, DIM)
            return
        p = job.progress
        steps, total = p.get("steps", 0), max(p.get("total", 1), 1)
        frac = min(steps / total, 1.0)
        pygame.draw.rect(self.screen, (40, 48, 68), (box.x + 20, box.y + 24, 680, 22), border_radius=6)
        pygame.draw.rect(self.screen, BLUE, (box.x + 20, box.y + 24, int(680 * frac), 22), border_radius=6)
        elapsed = time.time() - job.started
        eta = (elapsed / frac - elapsed) if frac > 0.02 and not job.done else 0
        self.text(f"{steps:,} / {total:,} steps   ({frac:.0%})", (box.x + 20, box.y + 60), self.f_m)
        self.text(f"elapsed {elapsed / 60:.1f} min" + (f"   about {eta / 60:.1f} min left" if eta else ""), (box.x + 20, box.y + 86), self.f_s, DIM)
        if "mean_return" in p:
            self.text(f"mean episode return so far: {p['mean_return']:.2f}   (higher is better; random play is about 0.6)",
                      (box.x + 20, box.y + 112), self.f_s, DIM)
        for k, line in enumerate(job.log[-6:]):
            self.text(line, (box.x + 20, box.y + 150 + k * 20), self.f_s, DIM)
        if job.done:
            if job.error:
                self.text("Training failed: " + job.error, (box.x + 20, box.y + 280), self.f_m, RED)
            elif job.ok:
                self.text("Done. Go back to the menu and press PLAY with the trained AI.", (box.x + 20, box.y + 280), self.f_m, GREEN)
            else:
                self.text("Cancelled.", (box.x + 20, box.y + 280), self.f_m, AMBER)

    def draw_install(self):
        self.text("INSTALL AI SUPPORT", (80, 50), self.f_xl)
        self.text("Installs PyTorch and sb3-contrib with pip (a large download, several hundred MB). Needs an internet connection.",
                  (82, 100), self.f_s, DIM)
        job = self.job
        running = bool(job and not job.done)
        self.buttons = [Btn((80, 140, 160, 48), "Install", "install_go", enabled=not running),
                        Btn((260, 140, 160, 48), "Back", "back")]
        self.draw_buttons()
        box = pygame.Rect(80, 220, 1120, 440)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=10)
        if job:
            for k, line in enumerate(job.log[-18:]):
                self.text(line, (box.x + 16, box.y + 14 + k * 22), self.f_s, DIM)
            if job.done:
                msg, col = (("Installed. Go back and press 'Train AI agent' (or PLAY if you already have an agent).", GREEN)
                            if job.ok else ("Install failed or was cancelled; see the log above. " + job.error, RED))
                self.text(msg, (box.x + 16, box.bottom - 34), self.f_m, col)

    def draw_sources(self):
        self.buttons = [Btn((80, 20, 140, 36), "Back", "back")]
        self.draw_buttons()
        top, line_h = 74, 19
        visible = (H - top - 20) // line_h
        self.scroll = min(self.scroll, max(0, len(self.sources_lines) - visible))
        for k, line in enumerate(self.sources_lines[self.scroll:self.scroll + visible]):
            head = line.startswith("#")
            self.text(line.lstrip("# ") if head else line, (100, top + k * line_h), self.f_m if head else self.f_s,
                      AMBER if head else TEXT)
        self.text("scroll: mouse wheel, Up/Down, PageUp/PageDown", (W - 40, 30), self.f_s, FAINT, "tr")

    # ---------------------------------------------------------------- main loop

    def run(self):
        t0 = time.time()
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                self.handle_event(ev)
            if self.state == "play" and self.viewer:
                if self.viewer.want_menu:
                    self.viewer.want_menu, self.state, self.viewer = False, "menu", None
                    continue
                self.viewer.mouse = self.mouse
                self.viewer.update(dt)
                self.viewer.draw(time.time() - t0)
                continue
            self.screen.fill(BG)
            getattr(self, f"draw_{self.state}")()
            pygame.display.flip()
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
