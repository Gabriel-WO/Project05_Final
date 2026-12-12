"""
Interactive pygame viewer for the outbreak environment.

    python3 viewer.py                                  # AI plays if a model is found
    python3 viewer.py --model models/maskable_ppo_sell.zip --disease cholera
    python3 viewer.py --no-ai                          # manual play only

Controls
  SPACE        pause / resume            N      advance one step while paused
  UP / DOWN    speed up / slow down      R      reset (same sliders)
  TAB          next disease              M      toggle AI / manual
  L            show / hide routes        S      save screenshot      ESC/Q  quit
  P            route forecast overlay (gold arrows = likeliest next seeder, #n = predicted arrival
               order); click a city on the map to list the most likely routes to it
  Mouse        drag the sliders (hygiene, flights, shipping, season) at any time;
               click a trait to buy it, click an owned trait to sell it
               (purchases you make are instant; the clock only moves on steps)

The sliders feed the environment live, and the AI sees them in its observation,
so you can watch it adapt (or fail to) when you change the season or hygiene.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pygame

from env import OutbreakEnv, WAIT
from pathfinding import describe, hop_probabilities, most_likely_tree, next_seeders, route_to
from presets import DISEASES

ROOT = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
MAP = pygame.Rect(0, 0, 820, 480)
PANEL_X = 840
SPEEDS = [0.5, 1, 2, 4, 8, 16]

BG = (14, 18, 30)
OCEAN = (17, 24, 40)
GRID = (30, 39, 58)
TEXT = (226, 231, 242)
DIM = (120, 129, 150)
FAINT = (74, 82, 102)
GREEN = (110, 220, 130)
AMBER = (232, 176, 70)
RED = (232, 84, 84)
BLUE = (96, 156, 236)
PURPLE = (176, 132, 232)
TRACK = (40, 48, 68)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def date_label(doy: int) -> str:
    m = int(np.searchsorted(_CUM, doy % 365, side="right") - 1)
    return f"{MONTHS[m]} {int(doy % 365 - _CUM[m]) + 1}"


class Slider:
    def __init__(self, rect, label, vmin, vmax, fmt):
        self.rect, self.label, self.vmin, self.vmax, self.fmt = pygame.Rect(rect), label, vmin, vmax, fmt
        self.dragging = False

    def value_at(self, x):
        t = (x - self.rect.x) / self.rect.w
        return self.vmin + min(max(t, 0.0), 1.0) * (self.vmax - self.vmin)

    def hit(self, pos):
        return self.rect.inflate(16, 20).collidepoint(pos)


FONT_NAMES = "dejavusans,segoeui,arial,helvetica,liberationsans"


def make_screen():
    """The one window the whole app uses. SCALED lets it shrink to fit small displays."""
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    except pygame.error:
        screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Outbreak sim")
    return screen


class Viewer:
    def __init__(self, model_path=None, disease="influenza", seed=None, use_ai=True,
                 screen=None, embedded=False):
        pygame.font.init()
        self.screen = screen or make_screen()
        self.embedded = embedded          # True when run from the launcher (ESC returns to its menu)
        self.want_menu = False
        self.clock = pygame.time.Clock()
        self.f_s = pygame.font.SysFont(FONT_NAMES, 12)
        self.f_m = pygame.font.SysFont(FONT_NAMES, 14)
        self.f_l = pygame.font.SysFont(FONT_NAMES, 20, bold=True)
        self.f_xl = pygame.font.SysFont(FONT_NAMES, 30, bold=True)

        self.env = OutbreakEnv(allow_selling=True)
        self.T = self.env.n_traits
        self.model_status = "manual play (AI off)"
        self.model = self._load_model(model_path) if use_ai else None
        self.mode = "AI" if self.model else "MANUAL"
        self.buttons: list[tuple[pygame.Rect, str]] = []
        self.disease = disease
        self.rng = np.random.default_rng(seed)

        self.hygiene, self.air, self.sea = 0.2, 1.0, 1.0
        self.start_day = 0
        self.show_routes = True
        self.forecast_on = False          # [P] route forecast overlay
        self.target = None                # city picked by clicking on the map
        self.forecast, self.arrival_rank, self.city_px = {}, {}, []
        self.fc_hits = [0, 0]             # forecast matched / total seedings
        self.sliders = {
            "hygiene": Slider((PANEL_X + 100, 286, 260, 6), "hygiene", 0.0, 1.0, lambda v: f"{v:.2f}"),
            "air": Slider((PANEL_X + 100, 314, 260, 6), "flights", 0.0, 3.0, lambda v: f"x{v:.2f}"),
            "sea": Slider((PANEL_X + 100, 342, 260, 6), "shipping", 0.0, 3.0, lambda v: f"x{v:.2f}"),
            "season": Slider((PANEL_X + 100, 370, 260, 6), "season", 0.0, 364.0, lambda v: date_label(int(v))),
        }
        self._build_route_geometry()
        self.paused = False
        self.speed_i = 1
        self.accum = 0.0
        self.trait_rects: list[pygame.Rect] = []
        self.hover_trait = None
        self.mouse = (0, 0)
        self.reset()

    # ------------------------------------------------------------------ setup

    def _load_model(self, path):
        z = path or os.path.join(ROOT, "models", "maskable_ppo_sell.zip")
        z = z if z.endswith(".zip") else z + ".zip"
        if not os.path.exists(z):
            self.model_status = "no trained agent found (train one from the menu)"
            return None
        try:
            from sb3_contrib import MaskablePPO
        except Exception:                                   # noqa: BLE001
            self.model_status = "the AI needs PyTorch + sb3-contrib (install from the menu)"
            return None
        try:
            model = MaskablePPO.load(z)
        except Exception as exc:                            # noqa: BLE001
            self.model_status = f"could not load the agent ({type(exc).__name__}); retrain it from the menu"
            return None
        self.model_status = "trained agent loaded"
        return model

    def _build_route_geometry(self):
        """Pixel-space geometry for flight arcs (top partners per city) and real shipping lanes."""
        e = self.env
        self.air_arcs, self.sea_lines = [], []
        net = e.network
        if net is None:
            return
        air = net["air"]
        seen = set()
        for i in range(e.n):
            for j in np.argsort(-air[i])[:3]:
                key = (min(i, int(j)), max(i, int(j)))
                if key in seen:
                    continue
                seen.add(key)
                wgt = max(air[key[0], key[1]], air[key[1], key[0]])
                a = self.project(e.cities[key[0]].lat, e.cities[key[0]].lon)
                b = self.project(e.cities[key[1]].lat, e.cities[key[1]].lon)
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                dx, dy = b[0] - a[0], b[1] - a[1]
                ctrl = (mx, my - 0.18 * math.hypot(dx, dy))        # arc bows upward on screen
                pts = [((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * ctrl[0] + t * t * b[0],
                        (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * ctrl[1] + t * t * b[1]) for t in np.linspace(0, 1, 28)]
                self.air_arcs.append(dict(i=key[0], j=key[1], pts=pts, w=float(wgt)))
        wmax = max((a["w"] for a in self.air_arcs), default=1.0)
        for a in self.air_arcs:
            a["width"] = 1 + int(round(2.5 * a["w"] / wmax))
        for sp in net["sea_paths"]:
            piece, pieces = [], []
            prev = None
            for lon, lat in sp["line"]:
                if prev is not None and abs(lon - prev) > 180:      # antimeridian: start a new piece
                    pieces.append(piece); piece = []
                piece.append(self.project(lat, lon)); prev = lon
            pieces.append(piece)
            for pc in pieces:
                if len(pc) > 1:
                    seg = [math.hypot(pc[k + 1][0] - pc[k][0], pc[k + 1][1] - pc[k][1]) for k in range(len(pc) - 1)]
                    self.sea_lines.append(dict(i=sp["pair"][0], j=sp["pair"][1], pts=pc, seg=seg, total=sum(seg)))

    @staticmethod
    def _along(pts, seg, total, frac):
        d = frac * total
        for k, s in enumerate(seg):
            if d <= s or k == len(seg) - 1:
                t = 0.0 if s == 0 else min(d / s, 1.0)
                return (pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t)
            d -= s

    def reset(self):
        opts = dict(disease=self.disease, hygiene=self.hygiene, air_scale=self.air, sea_scale=self.sea,
                    start_day=self.start_day, start_city=int(self.rng.integers(0, self.env.n)))
        self.obs, _ = self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)), options=opts)
        self.hist = []          # (day, ever, now, awareness, response, cure)
        self.log: list[tuple[str, tuple]] = []
        self.seen_cities = set(np.flatnonzero(self.env.world.cum_infections > 0).tolist())
        self.milestones = {"aware": 0, "cure": 0}
        self.outcome = None
        self.accum = 0.0
        self._record()
        self.fc_hits = [0, 0]
        self.target = None
        self._refresh_paths()
        self._log(f"day 0: {self.disease} appears in {self.env.cities[next(iter(self.seen_cities))].name}", AMBER)

    # ------------------------------------------------------------------ logic

    def _log(self, msg, color=TEXT):
        self.log.append((msg, color))
        self.log = self.log[-10:]

    def _refresh_paths(self):
        """Recompute the route forecast from the current state (cheap: 12 cities)."""
        w = self.env.world
        self.forecast = next_seeders(w)
        self._p, self._share = hop_probabilities(w, "seed")
        if w.origin >= 0:
            prob, _ = most_likely_tree(self._p, w.origin)
            order = [int(j) for j in np.argsort(-prob) if j != w.origin and w.cum_infections[j] == 0]
            self.arrival_rank = {j: k + 1 for k, j in enumerate(order)}

    def _record(self):
        e, w = self.env, self.env.world
        self.hist.append((w.day, w.cum_infections.sum() / e._pop_total,
                          (w.E.sum() + w.I.sum()) / e._pop_total,
                          e.awareness, e.response, e.cure))

    def _after_step(self):
        e, w = self.env, self.env.world
        self._record()
        for i in np.flatnonzero(w.cum_infections > 0):
            if i not in self.seen_cities:
                self.seen_cities.add(int(i))
                src = int(w.first_source[i])
                if src >= 0:
                    mode = "air" if w.first_mode[i] == 0 else "sea"
                    guess = self.forecast.get(int(i))
                    ok = guess is not None and guess[0] == src
                    self.fc_hits[0] += int(ok)
                    self.fc_hits[1] += 1
                    self._log(f"day {w.day}: {e.cities[i].name} <- {e.cities[src].name} ({mode})", GREEN if ok else AMBER)
                else:
                    self._log(f"day {w.day}: reached {e.cities[i].name}", RED)
        self._refresh_paths()
        for key, val, label in (("aware", e.awareness, "authorities alerted"), ("cure", e.cure, "cure research")):
            while self.milestones[key] < 3 and val >= 0.25 * (self.milestones[key] + 1):
                self.milestones[key] += 1
                self._log(f"day {w.day}: {label} {25 * self.milestones[key]}%", BLUE)

    def _finish(self, term, trunc):
        w, e = self.env.world, self.env
        if e.cure >= 1.0:
            self.outcome = ("CURE COMPLETED", BLUE, "The plague was defeated.")
        elif term:
            self.outcome = ("OUTBREAK DIED OUT", AMBER, "It burned out.")
        else:
            self.outcome = ("TIME UP", DIM, f"Reached day {w.day}.")
        self._log(f"day {w.day}: {self.outcome[0].lower()}", self.outcome[1])

    def agent_action(self) -> int:
        if self.mode == "AI" and self.model is not None:
            try:
                a, _ = self.model.predict(self.obs, action_masks=self.env.action_masks(), deterministic=True)
                return int(a)
            except Exception as exc:                        # noqa: BLE001  e.g. agent trained on a different env
                self.model, self.mode = None, "MANUAL"
                self.model_status = f"agent does not fit this version ({type(exc).__name__}); retrain it"
                self._log("agent unusable: switched to manual", RED)
        return WAIT

    def step_once(self):
        if self.outcome:
            return
        a = self.agent_action()
        price = self.env.prices()
        refund = self.env.refunds()
        day = self.env.world.day
        self.forecast = next_seeders(self.env.world)      # forecast made before the week is simulated
        if 1 <= a <= self.T:
            self._log(f"day {day}: AI buys {self.env.traits[a - 1].name} (-{price[a - 1]})", GREEN)
        elif a > self.T:
            i = a - 1 - self.T
            self._log(f"day {day}: AI sells {self.env.traits[i].name} (+{refund[i]})", AMBER)
        self.obs, _, term, trunc, _ = self.env.step(a)
        self._after_step()
        if term or trunc:
            self._finish(term, trunc)

    def player_click_trait(self, i):
        e = self.env
        mask = e.action_masks()
        day = e.world.day
        if e.unlocked[i] and mask[1 + self.T + i]:
            r = e.refunds()[i]
            e._sell(i)
            self._log(f"day {day}: you sell {e.traits[i].name} (+{r})", AMBER)
        elif (not e.unlocked[i]) and mask[1 + i]:
            p = e.prices()[i]
            e._buy(i)
            self._log(f"day {day}: you buy {e.traits[i].name} (-{p})", GREEN)
        else:
            return
        self.obs = e._obs()

    def _do(self, action):
        """Every toolbar button; the keyboard shortcuts call the same things."""
        if action == "pause":
            self.paused = not self.paused
        elif action == "step":
            self.step_once()
        elif action == "slower":
            self.speed_i = max(self.speed_i - 1, 0)
        elif action == "faster":
            self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)
        elif action == "reset":
            self.reset()
        elif action == "disease":
            names = list(DISEASES)
            self.disease = names[(names.index(self.disease) + 1) % len(names)]
            self.reset()
        elif action == "mode" and self.model is not None:
            self.mode = "MANUAL" if self.mode == "AI" else "AI"
        elif action == "routes":
            self.show_routes = not self.show_routes
        elif action == "forecast":
            self.forecast_on = not self.forecast_on
        elif action == "menu":
            self.want_menu = True

    def update(self, dt):
        """Advance the simulation in real time (called every frame)."""
        if self.paused or self.outcome:
            return
        self.accum += dt * SPEEDS[self.speed_i]
        while self.accum >= 1.0:
            self.accum -= 1.0
            self.step_once()

    def draw_toolbar(self):
        defs = [("Resume" if self.paused else "Pause", "pause", False), ("Step", "step", False),
                ("Slower", "slower", False), ("Faster", "faster", False), ("Reset", "reset", False),
                ("Disease >", "disease", False), (f"Play: {'AI' if self.mode == 'AI' else 'You'}", "mode", self.model is None),
                ("Routes", "routes", self.show_routes), ("Forecast", "forecast", self.forecast_on), ("Menu", "menu", False)]
        self.buttons = []
        for k, (label, action, on) in enumerate(defs):
            rect = pygame.Rect(10 + k * 81, 484, 78, 20)
            self.buttons.append((rect, action))
            disabled = action == "mode" and self.model is None
            hover = rect.collidepoint(self.mouse) and not disabled
            fill = (46, 72, 112) if (on and action in ("routes", "forecast")) else ((38, 48, 72) if hover else (26, 33, 52))
            pygame.draw.rect(self.screen, fill, rect, border_radius=5)
            pygame.draw.rect(self.screen, FAINT if not hover else BLUE, rect, 1, border_radius=5)
            self.text(label, rect.center, self.f_s, FAINT if disabled else TEXT, "mc")

    def apply_slider(self, name, value):
        e = self.env
        if name == "hygiene":
            self.hygiene = e.user["hygiene"] = float(value)
        elif name == "air":
            self.air = e.user["air_scale"] = float(value)
        elif name == "sea":
            self.sea = e.user["sea_scale"] = float(value)
        elif name == "season":
            self.start_day = int((value - e.world.day) % 365)
            e.user["start_day"] = e.world.conditions.start_day = self.start_day
        self.obs = e._obs()
        self._refresh_paths()

    # ------------------------------------------------------------------ events

    def handle_event(self, ev) -> bool:
        """Returns False when the app should quit."""
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                if self.embedded:
                    self.want_menu = True
                    return True
                return False
            elif ev.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif ev.key == pygame.K_n:
                self.step_once()
            elif ev.key == pygame.K_r:
                self.reset()
            elif ev.key == pygame.K_UP:
                self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)
            elif ev.key == pygame.K_DOWN:
                self.speed_i = max(self.speed_i - 1, 0)
            elif ev.key == pygame.K_TAB:
                names = list(DISEASES)
                self.disease = names[(names.index(self.disease) + 1) % len(names)]
                self.reset()
            elif ev.key == pygame.K_l:
                self.show_routes = not self.show_routes
            elif ev.key == pygame.K_p:
                self.forecast_on = not self.forecast_on
            elif ev.key == pygame.K_m and self.model is not None:
                self.mode = "MANUAL" if self.mode == "AI" else "AI"
            elif ev.key == pygame.K_s:
                path = os.path.join(ROOT, "screenshot.png")
                pygame.image.save(self.screen, path)
                self._log("saved screenshot.png", DIM)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, action in self.buttons:
                if rect.collidepoint(ev.pos):
                    self._do(action)
                    return True
            for name, s in self.sliders.items():
                if s.hit(ev.pos):
                    s.dragging = True
                    self.apply_slider(name, s.value_at(ev.pos[0]))
                    return True
            for i, r in enumerate(self.trait_rects):
                if r.collidepoint(ev.pos):
                    self.player_click_trait(i)
            if MAP.collidepoint(ev.pos):                     # click a city: show routes to it
                for i, (x, y, r) in enumerate(self.city_px):
                    if math.hypot(ev.pos[0] - x, ev.pos[1] - y) <= r + 4:
                        self.target = None if self.target == i else i
                        self.forecast_on = True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            for s in self.sliders.values():
                s.dragging = False
        elif ev.type == pygame.MOUSEMOTION:
            self.mouse = ev.pos
            for name, s in self.sliders.items():
                if s.dragging:
                    self.apply_slider(name, s.value_at(ev.pos[0]))
        return True

    # ------------------------------------------------------------------ drawing

    def text(self, s, pos, font=None, color=TEXT, anchor="tl"):
        surf = (font or self.f_m).render(s, True, color)
        r = surf.get_rect()
        setattr(r, {"tl": "topleft", "tr": "topright", "tc": "midtop", "ml": "midleft", "mr": "midright", "mc": "center"}[anchor], pos)
        self.screen.blit(surf, r)
        return r

    def bar(self, x, y, w, val, color, label, right=None):
        self.text(label, (x, y - 1), self.f_s, DIM)
        pygame.draw.rect(self.screen, TRACK, (x + 80, y + 2, w, 10), border_radius=4)
        pygame.draw.rect(self.screen, color, (x + 80, y + 2, int(w * min(max(val, 0), 1)), 10), border_radius=4)
        if right:
            self.text(right, (x + 80 + w + 8, y - 1), self.f_s, DIM)

    @staticmethod
    def project(lat, lon):
        x = MAP.x + (lon + 180.0) / 360.0 * MAP.w
        y = MAP.y + 24 + (80.0 - lat) / 140.0 * (MAP.h - 40)
        return int(x), int(y)

    def draw_map(self, t):
        e, w = self.env, self.env.world
        pygame.draw.rect(self.screen, OCEAN, MAP)
        for lon in range(-150, 181, 30):
            x, _ = self.project(0, lon)
            pygame.draw.line(self.screen, GRID, (x, MAP.y + 24), (x, MAP.bottom - 16))
        for lat in range(-60, 81, 20):
            _, y = self.project(lat, 0)
            pygame.draw.line(self.screen, GRID, (MAP.x, y), (MAP.right, y))
        pop = w.pop.astype(np.float64)
        inf = (w.E + w.I) / pop
        dead = w.D / pop
        pos = [self.project(c.lat, c.lon) for c in e.cities]

        # travel links with moving dots (carrying infection when an end is infected)
        if e.layered:
            if self.show_routes:
                air_on = w.conditions.air_scale > 0.05
                sea_on = w.conditions.sea_scale > 0.05
                for ln in self.sea_lines:                       # real shipping lanes
                    pygame.draw.lines(self.screen, (40, 82, 108) if sea_on else (28, 40, 54), False, ln["pts"], 1)
                    if sea_on and (inf[ln["i"]] > 5e-4 or inf[ln["j"]] > 5e-4):
                        fwd = inf[ln["i"]] >= inf[ln["j"]]
                        ph = (t * 0.06 + (ln["i"] * 7 + ln["j"] * 3) % 10 / 10.0) % 1.0
                        x, y = self._along(ln["pts"], ln["seg"], ln["total"], ph if fwd else 1 - ph)
                        pygame.draw.circle(self.screen, (96, 200, 236), (int(x), int(y)), 3)
                for arc in self.air_arcs:                       # flight links (OpenFlights)
                    pygame.draw.lines(self.screen, (66, 80, 120) if air_on else (34, 40, 58), False, arc["pts"], arc["width"])
                    i, j = arc["i"], arc["j"]
                    if air_on and (inf[i] > 5e-4 or inf[j] > 5e-4):
                        pts = arc["pts"]
                        ph = (t * 0.35 + (i * 7 + j * 3) % 10 / 10.0) % 1.0
                        k = int(ph * (len(pts) - 1)) if inf[i] >= inf[j] else int((1 - ph) * (len(pts) - 1))
                        pygame.draw.circle(self.screen, (240, 150, 110), (int(pts[k][0]), int(pts[k][1])), 3)
        else:
            mix = e.mixing
            for i in range(e.n):
                row = mix[i].copy(); row[i] = 0
                for j in np.argsort(row)[-2:]:
                    pygame.draw.line(self.screen, GRID, pos[i], pos[j])

        hover = None
        for i, c in enumerate(e.cities):
            x, y = pos[i]
            frac = float(math.sqrt(min(inf[i] * 12.0, 1.0)))
            col = (int(60 + 180 * frac), int(190 - 140 * frac), int(100 - 60 * frac))
            r = int(5 + 11 * math.sqrt(c.population / 3.7e7))
            if inf[i] > 1e-3:                                   # pulse ring
                pr = r + 3 + int(5 * abs(math.sin(t * 2 + i)))
                pygame.draw.circle(self.screen, (col[0], col[1] // 2, col[2] // 2), (x, y), pr, 1)
            pygame.draw.circle(self.screen, col, (x, y), r)
            if dead[i] > 1e-5:
                pygame.draw.circle(self.screen, (24, 14, 20), (x, y), max(2, int(r * min(1.0, dead[i] * 150))))
            pygame.draw.circle(self.screen, (232, 234, 244), (x, y), r, 1)
            self.text(c.name, (x + r + 4, y - 9), self.f_s, TEXT)
            self.text(f"{inf[i]:.1%}", (x + r + 4, y + 3), self.f_s, DIM)
            if math.hypot(self.mouse[0] - x, self.mouse[1] - y) <= r + 4:
                hover = i
        self.city_px = [(pos[i][0], pos[i][1], int(5 + 11 * math.sqrt(c.population / 3.7e7)))
                        for i, c in enumerate(e.cities)]
        self.text("circle = % infected, dark core = deaths  |  orange dots: flights (OpenFlights, 2014), "
                  "blue dots: ships   [L] routes  [P] forecast  click a city", (10, 6), self.f_s, FAINT)
        if self.forecast_on:
            self.draw_forecast(pos)
        if hover is not None:
            self.draw_city_tooltip(hover)

    def draw_forecast(self, pos):
        """Who is most likely to seed each uninfected city next, arrival ranking, and routes to a picked city."""
        e, w = self.env, self.env.world
        names = [c.name for c in e.cities]
        for j, (i, pr, air) in self.forecast.items():       # gold arrows: likeliest next seeder
            a, b = pos[i], pos[j]
            pygame.draw.line(self.screen, (232, 190, 80), a, b, 1 + int(3 * pr))
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            self.text(f"{pr:.0%} {'air' if air >= 0.5 else 'sea'}", (mx, my - 6), self.f_s, (232, 190, 80), "tc")
        for j, rank in self.arrival_rank.items():            # predicted arrival order among uninfected cities
            x, y = pos[j]
            self.text(f"#{rank}", (x, y - 26), self.f_s, (232, 190, 80), "tc")
        if self.target is not None and w.origin >= 0 and self.target != w.origin:
            routes = route_to(self._p, self._share, w.origin, self.target, k=3)
            if routes:                                       # best route highlighted along its hops
                pts = [pos[c] for c in routes[0].cities]
                pygame.draw.lines(self.screen, (255, 225, 120), False, pts, 4)
            box = pygame.Rect(10, 396, 560, 18 + 17 * (len(routes) + 1))
            veil = pygame.Surface(box.size, pygame.SRCALPHA)
            veil.fill((12, 16, 28, 215))
            self.screen.blit(veil, box.topleft)
            self.text(f"routes {names[w.origin]} -> {names[self.target]}  (hop = chance one infectious person seeds the next city)",
                      (box.x + 8, box.y + 5), self.f_s, DIM)
            for k, r in enumerate(routes):
                self.text(describe(r, names), (box.x + 8, box.y + 23 + 17 * k), self.f_s, (255, 225, 120) if k == 0 else TEXT)
        hits, tot = self.fc_hits
        if tot:
            self.text(f"live forecast matched {hits}/{tot} seedings so far", (MAP.right - 10, MAP.bottom - 18), self.f_s, GREEN, "tr")

    def draw_city_tooltip(self, i):
        w, c = self.env.world, self.env.cities[i]
        lines = [c.name, f"pop {c.population:,}", f"S {w.S[i]:,}", f"E {w.E[i]:,}   I {w.I[i]:,}",
                 f"R {w.R[i]:,}   D {w.D[i]:,}", f"sanitation {c.sanitation:.2f}"]
        box = pygame.Rect(0, 0, 190, 12 + 17 * len(lines))
        box.topleft = (min(self.mouse[0] + 14, MAP.right - box.w - 4), min(self.mouse[1] + 10, MAP.bottom - box.h - 4))
        pygame.draw.rect(self.screen, (24, 30, 48), box, border_radius=6)
        pygame.draw.rect(self.screen, FAINT, box, 1, border_radius=6)
        for k, ln in enumerate(lines):
            self.text(ln, (box.x + 8, box.y + 6 + 17 * k), self.f_m if k == 0 else self.f_s, TEXT if k == 0 else DIM)

    def draw_graph(self):
        r = pygame.Rect(14, 506, 540, 196)
        pygame.draw.rect(self.screen, (20, 26, 42), r, border_radius=6)
        for k in range(5):
            y = r.y + 10 + k * (r.h - 30) // 4
            pygame.draw.line(self.screen, GRID, (r.x + 34, y), (r.right - 8, y))
            self.text(f"{100 - 25 * k}%", (r.x + 30, y), self.f_s, FAINT, "mr")
        series = [("ever infected", 1, AMBER), ("infected now", 2, RED), ("awareness", 3, PURPLE), ("cure", 5, BLUE)]
        x0, x1 = r.x + 38, r.right - 10
        ytop, ybot = r.y + 10, r.bottom - 20
        maxd = max(120.0, self.hist[-1][0] * 1.1)       # x-axis grows with the run
        for name, col_i, color in series:
            pts = [(x0 + (h[0] / maxd) * (x1 - x0), ybot - min(max(h[col_i], 0), 1) * (ybot - ytop)) for h in self.hist]
            if len(pts) > 1:
                pygame.draw.lines(self.screen, color, False, pts, 2)
        self.text(f"day 0 - {int(maxd)}", (r.right - 10, r.y + 2), self.f_s, FAINT, "tr")
        for k, (name, _, color) in enumerate(series):
            lx = r.x + 40 + k * 118
            pygame.draw.line(self.screen, color, (lx, r.bottom - 10), (lx + 14, r.bottom - 10), 3)
            self.text(name, (lx + 18, r.bottom - 17), self.f_s, DIM)

    def draw_log(self):
        r = pygame.Rect(570, 506, 250, 196)
        pygame.draw.rect(self.screen, (20, 26, 42), r, border_radius=6)
        self.text("event log", (r.x + 10, r.y + 6), self.f_s, FAINT)
        for k, (msg, color) in enumerate(self.log[-10:]):
            self.text(msg, (r.x + 10, r.y + 24 + 17 * k), self.f_s, color)

    def draw_panel(self):
        e, w = self.env, self.env.world
        x = PANEL_X
        self.text(self.disease.upper(), (x, 10), self.f_xl, TEXT)
        self.text(f"day {w.day}  -  {date_label(w.day_of_year())}", (x + 410, 18), self.f_m, DIM, "tr")
        speed = "paused" if self.paused else f"{SPEEDS[self.speed_i]:g} steps/s"
        self.text(f"mode: {self.mode}   {speed}   (1 step = {e.days_per_step} days)", (x, 50), self.f_s, DIM)
        self.text(f"{e.points:5.0f} points", (x, 68), self.f_l, GREEN)
        self.text(f"sold so far: {e.n_sold}   visibility x{e.visibility:.2f}", (x + 410, 74), self.f_s, DIM, "tr")

        self.bar(x, 106, 250, e.awareness, AMBER, "awareness", f"{e.awareness:.0%}")
        self.bar(x, 128, 250, e.response, BLUE, "response", f"{e.response:.0%}")
        self.bar(x, 150, 250, e.cure, RED, "cure", f"{min(e.cure, 1.0):.0%}")
        self.bar(x, 172, 250, e.severity(), PURPLE, "severity", f"{e.severity():.2f}")

        inf_now = int(w.E.sum() + w.I.sum())
        self.text(f"infected now  {inf_now:,}", (x, 204), self.f_m)
        self.text(f"ever infected {w.cum_infections.sum() / e._pop_total:.1%}   dead {int(w.D.sum()):,}", (x, 224), self.f_m)
        self.text(f"cities reached {int((w.cum_infections > 0).sum())}/{e.n}", (x, 244), self.f_m)

        # sliders
        for name, s in self.sliders.items():
            if name == "season" and not s.dragging:
                val = w.day_of_year()
            else:
                val = {"hygiene": self.hygiene, "air": self.air, "sea": self.sea,
                       "season": w.day_of_year()}[name]
            self.text(s.label, (x, s.rect.y - 8), self.f_m, TEXT)
            pygame.draw.rect(self.screen, TRACK, s.rect, border_radius=3)
            tx = s.rect.x + int((val - s.vmin) / (s.vmax - s.vmin) * s.rect.w)
            pygame.draw.circle(self.screen, TEXT, (tx, s.rect.centery), 8)
            self.text(s.fmt(val), (s.rect.right + 14, s.rect.y - 8), self.f_m, DIM)

        # traits
        self.text("traits   (click: buy / sell)", (x, 398), self.f_s, FAINT)
        mask = e.action_masks()
        price, refund = e.prices(), e.refunds()
        self.trait_rects = []
        self.hover_trait = None
        for i, t in enumerate(e.traits):
            row = pygame.Rect(x - 4, 414 + i * 19, 420, 19)
            self.trait_rects.append(row)
            if row.collidepoint(self.mouse):
                self.hover_trait = i
                pygame.draw.rect(self.screen, (28, 36, 58), row, border_radius=4)
            missing = [p for p in t.requires if not e.unlocked[e._trait_idx[p]]]
            if e.unlocked[i]:
                col = GREEN
                right = f"sell +{refund[i]}" if mask[1 + self.T + i] else "needed"
            elif mask[1 + i]:
                col, right = TEXT, f"{price[i]}"
            elif missing:
                col, right = FAINT, "needs " + missing[0]
            else:
                col, right = (150, 120, 70), f"{price[i]}"
            self.text(t.name, (x + 2, row.y + 2), self.f_s, col)
            self.text(f"T{t.tier}", (x + 190, row.y + 2), self.f_s, FAINT)
            self.text(right, (row.right - 8, row.y + 2), self.f_s, col if e.unlocked[i] or mask[1 + i] else DIM, "tr")
        if self.hover_trait is not None:
            t = e.traits[self.hover_trait]
            fx = ", ".join(f"{k} x{v:g}" if k != "heat_tolerance" else f"{k} +{v:g}" for k, v in t.effects.items())
            self.text(f"{t.description}  [{fx}]", (x, 698), self.f_s, DIM)

    def draw_outcome(self):
        if not self.outcome:
            return
        title, color, sub = self.outcome
        veil = pygame.Surface((MAP.w, MAP.h), pygame.SRCALPHA)
        veil.fill((8, 10, 18, 190))
        self.screen.blit(veil, MAP.topleft)
        cx = MAP.centerx
        self.text(title, (cx, 170), self.f_xl, color, "tc")
        w, e = self.env.world, self.env
        self.text(sub, (cx, 214), self.f_m, TEXT, "tc")
        self.text(f"ever infected {w.cum_infections.sum() / e._pop_total:.1%}   dead {int(w.D.sum()):,}   "
                  f"traits owned {int(e.unlocked.sum())}", (cx, 242), self.f_m, DIM, "tc")
        self.text("press R to restart, TAB for another disease", (cx, 280), self.f_s, DIM, "tc")

    def draw(self, t=0.0):
        self.screen.fill(BG)
        self.draw_map(t)
        self.draw_toolbar()
        self.draw_graph()
        self.draw_log()
        self.draw_panel()
        self.draw_outcome()
        pygame.display.flip()

    # ------------------------------------------------------------------ main loop

    def run(self):
        running = True
        t0 = time.time()
        while running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                running = self.handle_event(ev) and running
            self.update(dt)
            self.draw(time.time() - t0)
        pygame.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--disease", default="influenza", choices=list(DISEASES))
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    Viewer(args.model, args.disease, args.seed, use_ai=not args.no_ai).run()


if __name__ == "__main__":
    main()
