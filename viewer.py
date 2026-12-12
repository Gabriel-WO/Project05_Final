"""
Plague Inc.-style pygame front end for the outbreak game.

  1. CHOOSE where the plague starts (you click a city, or the AI advisor picks one).
  2. PLAY: the map runs in real time. Click EVOLVE (or press E) to open the evolve screen: the game
     pauses while you buy or sell traits. When the AI plays the plague, you watch the same screen open,
     the AI pick a trait, and the game resume.
  3. The cure director (a second AI) fights back: it funds research, boosts surveillance, runs hygiene
     campaigns and closes airports and ports. Its moves show up in the news feed and on the map.

Keys: SPACE pause - E evolve - N step - UP/DOWN speed - R restart - TAB next disease - M who plays
      L routes - P forecast - W world & difficulty panel - G graph - A advisor - S screenshot - ESC back
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pygame

from env import OutbreakEnv, WAIT
from pathfinding import describe, hop_probabilities, most_likely_tree, next_seeders, route_to
from presets import DISEASES

ROOT = os.path.dirname(os.path.abspath(__file__))
PLAGUE_ZIP = os.path.join(ROOT, "models", "plague_agent.zip")
DIRECTOR_ZIP = os.path.join(ROOT, "models", "cure_director.zip")

W, H = 1600, 900
TOP, BOT = 52, 100
SCALE = W / 350.0                                   # px per degree: lon -170..180 fills the width
MAP_Y0 = TOP + (H - TOP - BOT - 138 * SCALE) / 2    # lat 80N .. 58S, centred between the bars
SPEEDS = [0.5, 1, 2, 4, 8, 16]                      # simulated days per second

BG = (22, 38, 66)
OCEAN = (30, 62, 104)
LAND = (86, 112, 122)
LAND_EDGE = (140, 168, 178)
TEXT = (230, 235, 245)
DIM = (176, 188, 210)
FAINT = (126, 142, 170)
GREEN = (110, 220, 130)
AMBER = (240, 184, 72)
RED = (232, 72, 72)
BLUE = (96, 164, 240)
PURPLE = (176, 132, 232)
TRACK = (58, 76, 110)
PANEL = (30, 48, 80)
GOLD = (255, 214, 96)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
FONT_NAMES = "dejavusans,segoeui,arial,helvetica,liberationsans"

CATEGORIES = [
    ("TRANSMISSION", ["airborne_1", "airborne_2", "waterborne_1", "waterborne_2", "contact_spread",
                      "surface_survival", "transmission_boost"]),
    ("OVERLAND", ["overland_1", "overland_2", "vector_transmission", "reservoir_host"]),
    ("SYMPTOMS", ["coughing", "sneezing", "fever", "nausea", "rash", "fatigue"]),
    ("SEVERITY", ["mild_course", "severity_1", "inflammation", "pneumonia", "dehydration", "severity_2", "organ_stress"]),
    ("ADAPTATION", ["climate_tolerance_1", "climate_tolerance_2", "rapid_onset", "hardy_host", "persistent_carriage"]),
]
EFFECT_NAMES = {"respiratory": "air spread", "oral": "water spread", "land": "land spread", "infectious": "infectious days",
                "incubation": "incubation", "lethality": "deadliness", "transmissibility": "spread",
                "heat_tolerance": "season-proof"}


def date_label(doy: int) -> str:
    m = int(np.searchsorted(_CUM, doy % 365, side="right") - 1)
    return f"{MONTHS[m]} {int(doy % 365 - _CUM[m]) + 1}"


def pretty(name: str) -> str:
    return name.replace("_", " ").title().replace(" 1", " I").replace(" 2", " II")


def wrap_text(font, text, width):
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if font.size(trial)[0] <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def fmt_num(x: float) -> str:
    x = float(x)
    if x >= 1e9:
        return f"{x / 1e9:.2f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def project(lat, lon):
    return int((lon + 170.0) * SCALE), int(MAP_Y0 + (80.0 - lat) * SCALE)


_WINDOW = None


def make_screen():
    """
    The one window the whole app uses. Everything is drawn on a fixed 1600x900 canvas that is scaled to
    the real window each frame, so the window can be any size (it opens at ~70% of your screen and can be
    resized or maximised).
    """
    global _WINDOW
    pygame.display.init()
    pygame.font.init()
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:                                   # noqa: BLE001
        dw, dh = 1366, 768
    k = min(0.92 * dw / W, 0.84 * dh / H, 1.0)
    size = (max(640, int(W * k)), max(360, int(H * k)))
    try:
        _WINDOW = pygame.display.set_mode(size, pygame.RESIZABLE)
    except pygame.error:
        _WINDOW = pygame.display.set_mode(size)
    pygame.display.set_caption("Outbreak sim")
    return pygame.Surface((W, H))


def _fit_rect():
    ww, wh = _WINDOW.get_size()
    k = min(ww / W, wh / H)
    w, h = int(W * k), int(H * k)
    return pygame.Rect((ww - w) // 2, (wh - h) // 2, w, h)


def present(canvas):
    """Scale the canvas into the window (keeping the aspect ratio) and show it."""
    if _WINDOW is None:
        pygame.display.flip()
        return
    r = _fit_rect()
    _WINDOW.fill((0, 0, 0))
    _WINDOW.blit(pygame.transform.smoothscale(canvas, r.size), r.topleft)
    pygame.display.flip()


def to_canvas_event(ev):
    """Mouse events arrive in window pixels; convert their position to canvas coordinates."""
    if _WINDOW is None or ev.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        return ev
    r = _fit_rect()
    d = dict(ev.dict)
    d["pos"] = (int((ev.pos[0] - r.x) * W / max(r.w, 1)), int((ev.pos[1] - r.y) * H / max(r.h, 1)))
    return pygame.event.Event(ev.type, d)


class Slider:
    def __init__(self, rect, label, vmin, vmax, fmt, key):
        self.rect, self.label, self.vmin, self.vmax, self.fmt, self.key = pygame.Rect(rect), label, vmin, vmax, fmt, key
        self.dragging = False

    def value_at(self, x):
        t = (x - self.rect.x) / self.rect.w
        return self.vmin + min(max(t, 0.0), 1.0) * (self.vmax - self.vmin)

    def hit(self, pos):
        return self.rect.inflate(16, 22).collidepoint(pos)


def _haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class Viewer:
    def __init__(self, model_path=None, disease="influenza", seed=None, use_ai=True,
                 screen=None, embedded=False, director_path=None):
        pygame.font.init()
        self.screen = screen or make_screen()
        self.embedded = embedded
        self.want_menu = False
        self.clock = pygame.time.Clock()
        mk = lambda n, b=False: pygame.font.SysFont(FONT_NAMES, n, bold=b)
        self.f_s, self.f_m, self.f_l, self.f_xl, self.f_xxl = mk(15), mk(17), mk(22, True), mk(32, True), mk(46, True)
        self.f_b = mk(16, True)

        self.disease = disease
        self.rng = np.random.default_rng(seed)
        self.mouse = (0, 0)
        self.t = 0.0
        self.hits: list[tuple[pygame.Rect, str]] = []

        # agents
        self.plague_model = self.director_model = None
        self.status_plague = "manual play (AI off)"
        self.status_director = "scripted"
        self.plague_model = self._load(model_path or PLAGUE_ZIP, "plague agent")
        self.director_model = self._load(director_path or DIRECTOR_ZIP, "cure director", quiet=True)
        self.plague_mode = "AI" if (self.plague_model and use_ai) else "YOU"

        self.env = OutbreakEnv(allow_selling=True, defender="policy" if self.director_model else "scripted")
        if self.director_model:
            self.env.defender_policy = lambda obs, mask: int(
                self.director_model.predict(obs, action_masks=mask, deterministic=True)[0])
        self.T = self.env.n_traits
        self._adv_env = OutbreakEnv(defender="none")
        self._advisor_cache: dict = {}

        self.opts = dict(hygiene=0.2, air_scale=1.0, sea_scale=1.0, land_scale=1.0, start_day=0,
                         cure_scale=1.0, reaction_scale=1.0, surveillance=1.0)
        self.show_routes = True
        self.forecast_on = False
        self.show_graph = False
        self.show_world = False
        self.show_advisor = True
        self.ai_show_evolve = True
        self.target = None
        self.paused = False
        self.speed_i = 2                                    # 2 days per second
        self.window = None          # the decision interval being played one day at a time
        self.show_ai = False
        self.accum = 0.0
        self.anim = None            # the AI's evolve screen sequence
        self.phase = "choose"
        self.feed: list[tuple[float, str, tuple]] = []
        self.city_px: list = []
        self.fc_hits = [0, 0]
        self.forecast, self.arrival_rank = {}, {}
        self.milestones = {"aware": 0, "cure": 0}
        self._load_land()
        self._build_route_geometry()
        self._make_sliders()
        self.reset()

    # ------------------------------------------------------------------ setup

    def _load(self, path, what, quiet=False):
        path = path if path.endswith(".zip") else path + ".zip"
        status, model = None, None
        if not os.path.exists(path):
            status = f"no trained {what} yet"
        else:
            try:
                from sb3_contrib import MaskablePPO
                model = MaskablePPO.load(path)
            except ImportError:
                status = f"{what}: needs PyTorch + sb3-contrib"
            except Exception as exc:                        # noqa: BLE001
                status = f"{what} does not fit this version ({type(exc).__name__}); retrain"
        if what == "plague agent":
            self.status_plague = "trained agent loaded" if model else (status or "")
        else:
            self.status_director = "trained AI" if model else "scripted"
        return model

    def _load_land(self):
        """Country outlines (Natural Earth, public domain) projected once; shaded by the nearest modelled city."""
        self.countries = []
        self.land_dirty, self.land_surface = True, None
        path = os.path.join(ROOT, "data", "land.json")
        if not os.path.exists(path):
            return
        cities = OutbreakEnv(defender="none").cities
        for c in json.load(open(path))["countries"]:
            rings = [[project(lat, lon) for lon, lat in ring] for ring in c["rings"]]
            big = max(c["rings"], key=len)
            lon = sum(p[0] for p in big) / len(big)
            lat = sum(p[1] for p in big) / len(big)
            best, bd = -1, 4500.0
            for i, ct in enumerate(cities):
                d = _haversine(lat, lon, ct.lat, ct.lon)
                if d < bd:
                    best, bd = i, d
            self.countries.append((best, rings))

    def _build_route_geometry(self):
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
                a = project(e.cities[key[0]].lat, e.cities[key[0]].lon)
                b = project(e.cities[key[1]].lat, e.cities[key[1]].lon)
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                dx, dy = b[0] - a[0], b[1] - a[1]
                ctrl = (mx, my - 0.18 * math.hypot(dx, dy))
                pts = [((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * ctrl[0] + t * t * b[0],
                        (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * ctrl[1] + t * t * b[1]) for t in np.linspace(0, 1, 36)]
                self.air_arcs.append(dict(i=key[0], j=key[1], pts=pts, w=float(wgt)))
        self.land_links = []
        land = net.get("land")
        if land is not None:
            lm = max(float(land.max()), 1e-9)
            for i in range(e.n):
                for j in range(i + 1, e.n):
                    w_ = max(land[i, j], land[j, i])
                    if w_ > 0.0006:
                        a = project(e.cities[i].lat, e.cities[i].lon)
                        b = project(e.cities[j].lat, e.cities[j].lon)
                        self.land_links.append(dict(i=i, j=j, a=a, b=b, width=1 + int(2 * w_ / lm)))
        wmax = max((a["w"] for a in self.air_arcs), default=1.0)
        for a in self.air_arcs:
            a["width"] = 1 + int(round(1.6 * a["w"] / wmax))
        for sp in net["sea_paths"]:
            piece, pieces, prev = [], [], None
            for lon, lat in sp["line"]:
                if prev is not None and abs(lon - prev) > 180:
                    pieces.append(piece)
                    piece = []
                piece.append(project(lat, lon))
                prev = lon
            pieces.append(piece)
            for pc in pieces:
                if len(pc) > 1:
                    seg = [math.hypot(pc[k + 1][0] - pc[k][0], pc[k + 1][1] - pc[k][1]) for k in range(len(pc) - 1)]
                    self.sea_lines.append(dict(i=sp["pair"][0], j=sp["pair"][1], pts=pc, seg=seg, total=sum(seg)))

    def _make_sliders(self):
        x, w = 160, 190
        y0 = TOP + 58
        S = lambda k, lab, lo, hi, f, key: Slider((x, y0 + k * 34, w, 6), lab, lo, hi, f, key)
        self.sliders = {
            "hygiene": S(0, "hygiene", 0.0, 1.0, lambda v: f"{v:.2f}", "hygiene"),
            "air": S(1, "flights", 0.0, 3.0, lambda v: f"x{v:.2f}", "air_scale"),
            "sea": S(2, "shipping", 0.0, 3.0, lambda v: f"x{v:.2f}", "sea_scale"),
            "land": S(3, "land travel", 0.0, 5.0, lambda v: f"x{v:.2f}", "land_scale"),
            "season": S(4, "season", 0.0, 364.0, lambda v: date_label(int(v)), "start_day"),
            "cure": S(6, "cure speed", 0.3, 3.0, lambda v: f"x{v:.2f}", "cure_scale"),
            "react": S(7, "gov. reaction", 0.3, 3.0, lambda v: f"x{v:.2f}", "reaction_scale"),
            "survey": S(8, "surveillance", 0.3, 3.0, lambda v: f"x{v:.2f}", "surveillance"),
        }

    @staticmethod
    def _along(pts, seg, total, frac):
        d = frac * total
        for k, s in enumerate(seg):
            if d <= s or k == len(seg) - 1:
                t = 0.0 if s == 0 else min(d / s, 1.0)
                return (pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t)
            d -= s

    # ------------------------------------------------------------------ game flow

    def _env_options(self, start_city):
        return dict(self.opts, disease=self.disease, start_city=int(start_city))

    def reset(self):
        """Back to the start-location screen (same sliders)."""
        self.phase = "choose"
        self.anim = None
        self.outcome = None
        self.paused = False
        self.choose_t = 0.0
        self.target = None
        self.hist, self.feed = [], []
        self.seen_cities: set = set()
        self.origin = -1
        self.obs, _ = self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)), options=self._env_options(0))
        self.advisor = self._advisor()
        self.land_dirty = True
        self._note(f"Choose where the {self.disease} begins", AMBER)

    def _advisor(self):
        if self.disease not in self._advisor_cache:
            try:
                import origin
                self._advisor_cache[self.disease] = origin.rank(self.disease, env=self._adv_env)
            except Exception:                               # noqa: BLE001
                self._advisor_cache[self.disease] = ([(i, 0.0) for i in range(self.env.n)], "no advisor")
        return self._advisor_cache[self.disease]

    def begin(self, city: int):
        """Start the outbreak in `city`."""
        self.origin = int(city)
        self.obs, _ = self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)), options=self._env_options(city))
        self.hist, self.feed = [], []
        self.seen_cities = {int(city)}
        self.milestones = {"aware": 0, "cure": 0}
        self.outcome = None
        self.accum = 0.0
        self.window = None
        self.fc_hits = [0, 0]
        self.forecast, self.arrival_rank = {}, {}
        self._record()
        self._refresh_paths()
        self.phase = "play"
        self.paused = False
        self.land_dirty = True
        self._note(f"Day 0: {self.disease} appears in {self.env.cities[city].name}", AMBER)

    def _note(self, msg, color=TEXT):
        self.feed.append((time.time(), msg, color))
        self.feed = self.feed[-40:]

    def _refresh_paths(self):
        w = self.env.world
        self.forecast = next_seeders(w)
        self._p, self._share = hop_probabilities(w, "seed")
        if w.origin >= 0:
            prob, _ = most_likely_tree(self._p, w.origin)
            order = [int(j) for j in np.argsort(-prob) if j != w.origin and w.cum_infections[j] == 0]
            self.arrival_rank = {j: k + 1 for k, j in enumerate(order)}

    def _record(self):
        e, w = self.env, self.env.world
        self.hist.append((w.day, w.cum_infections.sum() / e._pop_total, (w.E.sum() + w.I.sum()) / e._pop_total,
                          e.awareness, e.response, e.cure))

    def _announce_director(self):
        e = self.env
        for day, text in e.defender_events:
            self._note(f"Day {day}: AUTHORITIES {text}", BLUE)
        e.defender_events = []

    def _after_step(self):
        e, w = self.env, self.env.world
        self._record()
        for i in np.flatnonzero(w.cum_infections > 0):
            if int(i) not in self.seen_cities:
                self.seen_cities.add(int(i))
                src = int(w.first_source[i])
                if src >= 0:
                    mode = ("flight", "ship", "overland travel")[int(w.first_mode[i]) if w.first_mode[i] >= 0 else 0]
                    guess = self.forecast.get(int(i))
                    ok = guess is not None and guess[0] == src
                    self.fc_hits[0] += int(ok)
                    self.fc_hits[1] += 1
                    self._note(f"Day {w.day}: {self.disease} reaches {e.cities[i].name} by {mode} from {e.cities[src].name}",
                               GREEN if ok else AMBER)
                else:
                    self._note(f"Day {w.day}: {self.disease} reaches {e.cities[i].name}", RED)
        self._refresh_paths()
        for key, val, label in (("aware", e.awareness, "Authorities alerted"), ("cure", e.cure, "Cure research")):
            while self.milestones[key] < 3 and val >= 0.25 * (self.milestones[key] + 1):
                self.milestones[key] += 1
                self._note(f"Day {w.day}: {label} {25 * self.milestones[key]}%", BLUE if key == "cure" else AMBER)
        self.land_dirty = True

    def _finish(self, term):
        w, e = self.env.world, self.env
        if e.cure >= 1.0:
            self.outcome = ("CURE COMPLETED", BLUE, "Humanity wins: the cure was finished.")
        elif term:
            self.outcome = ("OUTBREAK DIED OUT", AMBER, "The disease burned out before it could finish the job.")
        else:
            self.outcome = ("TIME UP", DIM, f"The simulation reached day {w.day}.")
        self.phase = "over"

    # ---- agents -----------------------------------------------------------

    def agent_action(self) -> int:
        if self.plague_mode == "AI" and self.plague_model is not None:
            try:
                a, _ = self.plague_model.predict(self.obs, action_masks=self.env.action_masks(), deterministic=True)
                return int(a)
            except Exception as exc:                        # noqa: BLE001 agent trained on another version
                self.plague_model, self.plague_mode = None, "YOU"
                self.status_plague = f"agent does not fit this version ({type(exc).__name__}); retrain it"
                self._note("The plague agent is unusable: you play now", RED)
        return WAIT

    def step_once(self, action=None):
        """One decision interval. For the AI, a purchase first plays the evolve-screen sequence."""
        if self.outcome or self.phase != "play":
            return
        a = self.agent_action() if action is None else action
        if a != WAIT and self.plague_mode == "AI" and self.ai_show_evolve:
            self.anim = dict(action=a, t=0.0, committed=False)
            self.phase = "ai_evolve"
            return
        self._commit(a)

    def tick_day(self):
        """Advance the game by one day (a new decision interval starts every 7 days)."""
        if self.window is None:
            self.step_once()
            if self.window is None:
                return
        e, wd = self.env, self.window
        term = e.sim_day(wd["ctx"])
        wd["left"] -= 1
        self._after_step()
        if term or wd["left"] <= 0:
            self.window = None
            self.obs, _, term, trunc, _ = e._advance_end(wd["ctx"], term)
            if term or trunc:
                self._finish(term)

    def _commit(self, a):
        e = self.env
        price, refund, day = e.prices(), e.refunds(), e.world.day
        who = "AI" if self.plague_mode == "AI" else "You"
        self.forecast = next_seeders(e.world)
        if 1 <= a <= self.T:
            self._note(f"Day {day}: {who} evolve{'s' if who == 'AI' else ''}: {pretty(e.traits[a - 1].name)} (-{price[a - 1]})", GREEN)
        elif a > self.T:
            i = a - 1 - self.T
            self._note(f"Day {day}: {who} devolve{'s' if who == 'AI' else ''}: {pretty(e.traits[i].name)} (+{refund[i]})", AMBER)
        ctx = e.step_begin(a)
        self.window = dict(ctx=ctx, left=e.days_per_step)
        self._announce_director()

    def player_click_trait(self, i):
        e = self.env
        mask = e.action_masks()
        day = e.world.day
        if e.unlocked[i] and mask[1 + self.T + i]:
            r = e.refunds()[i]
            e._sell(i)
            self._note(f"Day {day}: you devolve {pretty(e.traits[i].name)} (+{r})", AMBER)
        elif (not e.unlocked[i]) and mask[1 + i]:
            p = e.prices()[i]
            e._buy(i)
            self._note(f"Day {day}: you evolve {pretty(e.traits[i].name)} (-{p})", GREEN)
        else:
            return
        self.obs = e._obs()

    def update(self, dt):
        self.t += dt
        if self.phase == "choose":
            self.choose_t += dt
            if self.plague_mode == "AI" and self.choose_t > 2.6:
                self.begin(self.advisor[0][0][0])
            return
        if self.phase == "ai_evolve" and self.anim:
            a = self.anim
            a["t"] += dt * SPEEDS[self.speed_i] ** 0.5
            if not a["committed"] and a["t"] > 1.1:
                a["committed"] = True
                self._commit(a["action"])
            if a["committed"] and a["t"] > 2.0:
                self.anim = None
                if self.phase == "ai_evolve":
                    self.phase = "over" if self.outcome else "play"
            return
        if self.phase != "play" or self.paused:
            return
        self.accum += dt * SPEEDS[self.speed_i]
        while self.accum >= 1.0 and self.phase == "play":
            self.accum -= 1.0
            self.tick_day()

    # ------------------------------------------------------------------ input

    def _do(self, key):
        if key == "pause":
            self.paused = not self.paused
        elif key == "step" and self.phase == "play":
            self.tick_day()
        elif key == "cureai":
            self.show_ai = not self.show_ai
        elif key == "slower":
            self.speed_i = max(self.speed_i - 1, 0)
        elif key == "faster":
            self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)
        elif key == "reset":
            self.reset()
        elif key == "disease":
            names = list(DISEASES)
            self.disease = names[(names.index(self.disease) + 1) % len(names)]
            self.reset()
        elif key == "mode" and self.plague_model is not None:
            self.plague_mode = "YOU" if self.plague_mode == "AI" else "AI"
        elif key == "routes":
            self.show_routes = not self.show_routes
        elif key == "forecast":
            self.forecast_on = not self.forecast_on
        elif key == "world":
            self.show_world = not self.show_world
        elif key == "graph":
            self.show_graph = not self.show_graph
        elif key == "advisor":
            self.show_advisor = not self.show_advisor
        elif key == "menu":
            self.want_menu = True
        elif key == "evolve" and self.phase in ("play", "over") and self.plague_mode == "YOU":
            self.phase = "evolve"
        elif key == "evolve_close" and self.phase == "evolve":
            self.phase = "over" if self.outcome else "play"
        elif key == "ai_skip" and self.phase == "ai_evolve":
            self.ai_show_evolve = False
            if self.anim and not self.anim["committed"]:
                self._commit(self.anim["action"])
            self.anim = None
            if self.phase == "ai_evolve":
                self.phase = "over" if self.outcome else "play"
        elif key.startswith("trait:") and self.phase == "evolve":
            self.player_click_trait(int(key[6:]))
        elif key == "pick_best" and self.phase == "choose":
            self.begin(self.advisor[0][0][0])

    def apply_slider(self, name, value):
        e = self.env
        s = self.sliders[name]
        if name == "season":
            self.opts["start_day"] = int((value - e.world.day) % 365)
            e.user["start_day"] = e.world.conditions.start_day = self.opts["start_day"]
        else:
            self.opts[s.key] = float(value)
            e.user[s.key] = float(value)
        self.obs = e._obs()
        if self.phase != "choose":
            self._refresh_paths()

    def handle_event(self, ev) -> bool:
        """Returns False when the app should quit."""
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                if self.phase == "evolve":
                    self._do("evolve_close")
                elif self.embedded:
                    self.want_menu = True
                else:
                    return False
            elif k == pygame.K_SPACE:
                self.paused = not self.paused
            elif k == pygame.K_e:
                self._do("evolve_close" if self.phase == "evolve" else "evolve")
            elif k == pygame.K_c:
                self._do("cureai")
            elif k == pygame.K_n:
                self._do("step")
            elif k == pygame.K_r:
                self.reset()
            elif k == pygame.K_UP:
                self._do("faster")
            elif k == pygame.K_DOWN:
                self._do("slower")
            elif k == pygame.K_TAB:
                self._do("disease")
            elif k == pygame.K_l:
                self._do("routes")
            elif k == pygame.K_p:
                self._do("forecast")
            elif k == pygame.K_w:
                self._do("world")
            elif k == pygame.K_g:
                self._do("graph")
            elif k == pygame.K_a:
                self._do("advisor")
            elif k == pygame.K_m:
                self._do("mode")
            elif k == pygame.K_s:
                pygame.image.save(self.screen, os.path.join(ROOT, "screenshot.png"))
                self._note("saved screenshot.png", DIM)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, key in reversed(self.hits):
                if rect.collidepoint(ev.pos):
                    self._do(key)
                    return True
            if self.phase in ("evolve", "ai_evolve"):
                return True
            if self.show_world:
                for name, s in self.sliders.items():
                    if s.hit(ev.pos):
                        s.dragging = True
                        self.apply_slider(name, s.value_at(ev.pos[0]))
                        return True
            for i, (x, y, r) in enumerate(self.city_px):
                if math.hypot(ev.pos[0] - x, ev.pos[1] - y) <= r + 6:
                    if self.phase == "choose":
                        if self.plague_mode == "YOU":
                            self.begin(i)
                    else:
                        self.target = None if self.target == i else i
                        self.forecast_on = True
                    return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            for s in self.sliders.values():
                s.dragging = False
        elif ev.type == pygame.MOUSEMOTION:
            self.mouse = ev.pos
            for name, s in self.sliders.items():
                if s.dragging:
                    self.apply_slider(name, s.value_at(ev.pos[0]))
        return True

    # ------------------------------------------------------------------ drawing helpers

    def text(self, s, pos, font=None, color=TEXT, anchor="tl"):
        surf = (font or self.f_m).render(s, True, color)
        r = surf.get_rect()
        setattr(r, {"tl": "topleft", "tr": "topright", "tc": "midtop", "ml": "midleft", "mr": "midright",
                    "mc": "center", "bl": "bottomleft"}[anchor], pos)
        self.screen.blit(surf, r)
        return r

    def veil(self, rect, color=PANEL, alpha=215, radius=10, border=None):
        rect = pygame.Rect(rect)
        s = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=radius)
        if border:
            pygame.draw.rect(s, (*border, 255), s.get_rect(), 1, border_radius=radius)
        self.screen.blit(s, rect.topleft)

    def button(self, rect, label, key, on=False, disabled=False, font=None, accent=None):
        rect = pygame.Rect(rect)
        hover = rect.collidepoint(self.mouse) and not disabled
        fill = (46, 76, 120) if on else ((34, 46, 72) if hover else (22, 32, 52))
        pygame.draw.rect(self.screen, fill, rect, border_radius=6)
        pygame.draw.rect(self.screen, accent or (BLUE if (hover or on) else FAINT), rect, 1, border_radius=6)
        self.text(label, rect.center, font or self.f_s, FAINT if disabled else TEXT, "mc")
        if not disabled:
            self.hits.append((rect, key))

    def meter(self, rect, val, color, label, right=""):
        rect = pygame.Rect(rect)
        pygame.draw.rect(self.screen, TRACK, rect, border_radius=5)
        pygame.draw.rect(self.screen, color, (rect.x, rect.y, int(rect.w * min(max(val, 0), 1)), rect.h), border_radius=5)
        self.text(label, (rect.x + 8, rect.centery), self.f_b, TEXT, "ml")
        if right:
            self.text(right, (rect.right - 8, rect.centery), self.f_b, TEXT, "mr")

    # ------------------------------------------------------------------ map

    def draw_land(self):
        e, w = self.env, self.env.world
        if self.land_dirty or self.land_surface is None:
            surf = pygame.Surface((W, H))
            surf.fill(OCEAN)
            inf = (w.E + w.I) / w.pop.astype(np.float64) if self.phase != "choose" else np.zeros(e.n)
            for lon in range(-150, 181, 30):
                x = project(0, lon)[0]
                pygame.draw.line(surf, (14, 28, 46), (x, TOP), (x, H - BOT))
            for lat in range(-60, 81, 20):
                y = project(lat, 0)[1]
                pygame.draw.line(surf, (14, 28, 46), (0, y), (W, y))
            for city, rings in self.countries:
                f = math.sqrt(min(inf[city] * 12.0, 1.0)) if city >= 0 else 0.0
                col = tuple(int(LAND[k] + (c - LAND[k]) * f) for k, c in enumerate((196, 38, 52)))
                for ring in rings:
                    if len(ring) > 2:
                        pygame.draw.polygon(surf, col, ring)
                        pygame.draw.lines(surf, LAND_EDGE, True, ring, 1)
            self.land_surface, self.land_dirty = surf, False
        self.screen.blit(self.land_surface, (0, 0))

    def draw_map(self):
        e, w = self.env, self.env.world
        t = self.t
        self.draw_land()
        pop = w.pop.astype(np.float64)
        choosing = self.phase == "choose"
        inf = np.zeros(e.n) if choosing else (w.E + w.I) / pop
        dead = np.zeros(e.n) if choosing else w.D / pop
        pos = [project(c.lat, c.lon) for c in e.cities]
        air_ok, sea_ok = w.air_open, w.sea_open

        if e.layered and self.show_routes:
            air_on = w.conditions.air_scale > 0.05
            sea_on = w.conditions.sea_scale > 0.05
            for ln in self.sea_lines:
                shut = sea_ok[ln["i"]] == 0 or sea_ok[ln["j"]] == 0
                pygame.draw.lines(self.screen, (28, 40, 56) if (shut or not sea_on) else (38, 84, 112), False, ln["pts"], 1)
                if sea_on and not shut and (inf[ln["i"]] > 5e-4 or inf[ln["j"]] > 5e-4):
                    fwd = inf[ln["i"]] >= inf[ln["j"]]
                    ph = (t * 0.05 + (ln["i"] * 7 + ln["j"] * 3) % 10 / 10.0) % 1.0
                    x, y = self._along(ln["pts"], ln["seg"], ln["total"], ph if fwd else 1 - ph)
                    pygame.draw.polygon(self.screen, (110, 210, 245), [(x, y - 4), (x + 4, y), (x, y + 4), (x - 4, y)])
            land_on = w.conditions.land_scale > 0.05
            for lk in self.land_links:
                i, j = lk["i"], lk["j"]
                (x0, y0), (x1, y1) = lk["a"], lk["b"]
                steps = max(int(math.hypot(x1 - x0, y1 - y0) / 14), 2)
                col = (120, 150, 70) if land_on else (44, 52, 40)
                for s_ in range(0, steps, 2):                          # dashed line
                    t0, t1 = s_ / steps, min((s_ + 1) / steps, 1.0)
                    pygame.draw.line(self.screen, col, (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                                     (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1), lk["width"])
                if land_on and (inf[i] > 5e-4 or inf[j] > 5e-4):
                    ph = (t * 0.12 + (i * 5 + j * 3) % 10 / 10.0) % 1.0
                    ph = ph if inf[i] >= inf[j] else 1 - ph
                    cx, cy = x0 + (x1 - x0) * ph, y0 + (y1 - y0) * ph
                    pygame.draw.rect(self.screen, (200, 225, 110), (cx - 3, cy - 3, 6, 6))
            for arc in self.air_arcs:
                i, j = arc["i"], arc["j"]
                shut = air_ok[i] == 0 or air_ok[j] == 0
                pygame.draw.lines(self.screen, (34, 40, 56) if (shut or not air_on) else (70, 86, 128), False, arc["pts"], arc["width"])
                if air_on and not shut and (inf[i] > 5e-4 or inf[j] > 5e-4):
                    pts = arc["pts"]
                    ph = (t * 0.3 + (i * 7 + j * 3) % 10 / 10.0) % 1.0
                    fwd = inf[i] >= inf[j]
                    k = max(1, min(len(pts) - 2, int((ph if fwd else 1 - ph) * (len(pts) - 1))))
                    (x0, y0), (x1, y1) = pts[k - 1], pts[k + 1]
                    ang = math.atan2(y1 - y0, x1 - x0) if fwd else math.atan2(y0 - y1, x0 - x1)
                    cx, cy = pts[k]
                    tri = [(cx + 7 * math.cos(ang), cy + 7 * math.sin(ang)),
                           (cx + 4 * math.cos(ang + 2.5), cy + 4 * math.sin(ang + 2.5)),
                           (cx + 4 * math.cos(ang - 2.5), cy + 4 * math.sin(ang - 2.5))]
                    pygame.draw.polygon(self.screen, (255, 168, 120), tri)

        self.city_px = []
        hover = None
        adv_rank = {c: k + 1 for k, (c, _) in enumerate(self.advisor[0])} if (self.show_advisor and choosing) else {}
        ai_pick = self.advisor[0][0][0] if choosing and self.plague_mode == "AI" and self.choose_t > 1.2 else None
        for i, c in enumerate(e.cities):
            x, y = pos[i]
            frac = float(math.sqrt(min(inf[i] * 12.0, 1.0)))
            r = int(6 + 12 * math.sqrt(c.population / 3.7e7))
            col = (210, 220, 235) if choosing else (int(70 + 175 * frac), int(200 - 150 * frac), int(110 - 70 * frac))
            if inf[i] > 1e-3:
                pr = r + 4 + int(7 * abs(math.sin(t * 2 + i)))
                pygame.draw.circle(self.screen, (col[0], col[1] // 3, col[2] // 3), (x, y), pr, 2)
            pygame.draw.circle(self.screen, col, (x, y), r)
            if dead[i] > 1e-5:
                pygame.draw.circle(self.screen, (22, 12, 18), (x, y), max(2, int(r * min(1.0, dead[i] * 150))))
            pygame.draw.circle(self.screen, (240, 242, 250), (x, y), r, 1)
            if i == self.origin and not choosing:
                self.text("*", (x, y - r - 22), self.f_xl, GOLD, "tc")
            self.text(c.name if choosing else f"{c.name}  {inf[i]:.1%}", (x + r + 6, y - 9), self.f_m, TEXT)
            if air_ok[i] == 0:
                self._x_mark(x - r - 10, y - r - 4, RED)
            if sea_ok[i] == 0 and e._has_port[i]:
                self._x_mark(x - r - 10, y + r + 4, BLUE)
            self.city_px.append((x, y, r))
            if i in adv_rank and adv_rank[i] <= 3:
                self.text(f"#{adv_rank[i]}", (x, y + r + 4), self.f_b, GOLD, "tc")
            if ai_pick == i:
                pygame.draw.circle(self.screen, GOLD, (x, y), r + 10 + int(4 * math.sin(t * 8)), 3)
            near = math.hypot(self.mouse[0] - x, self.mouse[1] - y) <= r + 6
            if choosing and self.plague_mode == "YOU" and near:
                pygame.draw.circle(self.screen, GOLD, (x, y), r + 8, 2)
            if near:
                hover = i
            if self.target == i:
                pygame.draw.circle(self.screen, GOLD, (x, y), r + 9, 2)
        if self.forecast_on and not choosing:
            self.draw_forecast(pos)
        if hover is not None and self.phase not in ("evolve", "ai_evolve"):
            self.draw_city_tooltip(hover)

    def _x_mark(self, x, y, col):
        pygame.draw.line(self.screen, col, (x - 5, y - 5), (x + 5, y + 5), 3)
        pygame.draw.line(self.screen, col, (x - 5, y + 5), (x + 5, y - 5), 3)

    def draw_forecast(self, pos):
        e, w = self.env, self.env.world
        names = [c.name for c in e.cities]
        for j, (i, pr, mode) in self.forecast.items():
            a, b = pos[i], pos[j]
            pygame.draw.line(self.screen, (232, 190, 80), a, b, 1 + int(3 * pr))
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            self.text(f"{pr:.0%} {mode}", (mx, my - 6), self.f_s, (232, 190, 80), "tc")
        for j, rank in self.arrival_rank.items():
            x, y = pos[j]
            self.text(f"#{rank}", (x, y - 30), self.f_b, (232, 190, 80), "tc")
        if self.target is not None and w.origin >= 0 and self.target != w.origin:
            routes = route_to(self._p, self._share, w.origin, self.target, k=3)
            if routes:
                pygame.draw.lines(self.screen, (255, 225, 120), False, [pos[c] for c in routes[0].cities], 4)
            box = pygame.Rect(16, H - BOT - 22 - 20 * (len(routes) + 1) - 12, 760, 18 + 20 * (len(routes) + 1))
            self.veil(box, alpha=225, border=FAINT)
            self.text(f"Most likely routes {names[w.origin]} -> {names[self.target]}  (pathfinding: Dijkstra on -ln p)",
                      (box.x + 10, box.y + 6), self.f_s, DIM)
            for k, r in enumerate(routes):
                self.text(describe(r, names), (box.x + 10, box.y + 26 + 20 * k), self.f_s, GOLD if k == 0 else TEXT)
        hits, tot = self.fc_hits
        if tot:
            self.text(f"live forecast matched {hits}/{tot} seedings", (W - 16, H - BOT - 24), self.f_s, GREEN, "tr")

    def draw_city_tooltip(self, i):
        w, c = self.env.world, self.env.cities[i]
        lines = [c.name, f"population {c.population:,}", f"healthy {w.S[i]:,}", f"infected {w.E[i] + w.I[i]:,}",
                 f"recovered {w.R[i]:,}   dead {w.D[i]:,}", f"sanitation {c.sanitation:.2f}"]
        if self.phase == "choose":
            r, how = self.advisor
            pred = dict(r).get(i)
            if pred is not None and how != "no advisor":
                lines.append(f"advisor score {pred:.2f}")
        box = pygame.Rect(0, 0, 240, 16 + 20 * len(lines))
        box.topleft = (min(self.mouse[0] + 16, W - box.w - 6), min(self.mouse[1] + 12, H - BOT - box.h - 6))
        self.veil(box, (20, 28, 46), 240, 8, FAINT)
        for k, ln in enumerate(lines):
            self.text(ln, (box.x + 10, box.y + 8 + 20 * k), self.f_b if k == 0 else self.f_s, TEXT if k == 0 else DIM)

    # ------------------------------------------------------------------ bars and panels

    def draw_top(self):
        e, w = self.env, self.env.world
        choosing = self.phase == "choose"
        pygame.draw.rect(self.screen, (16, 28, 52), (0, 0, W, TOP))
        pygame.draw.line(self.screen, FAINT, (0, TOP), (W, TOP))
        self.text(self.disease.upper(), (16, 5), self.f_l, TEXT)
        if not choosing:
            self.text(f"day {w.day}   {date_label(w.day_of_year())}", (16, 31), self.f_s, DIM)
        counters = [("INFECTED", fmt_num(0 if choosing else w.E.sum() + w.I.sum()), RED),
                    ("DEAD", fmt_num(0 if choosing else w.D.sum()), TEXT),
                    ("EVER INFECTED", "0%" if choosing else f"{w.cum_infections.sum() / e._pop_total:.0%}", AMBER),
                    ("CITIES", f"0/{e.n}" if choosing else f"{int((w.cum_infections > 0).sum())}/{e.n}", GREEN)]
        for k, (lab, val, col) in enumerate(counters):
            x = 250 + k * 125
            self.text(lab, (x, 6), self.f_s, FAINT)
            self.text(val, (x, 22), self.f_l, col)
        speed = "paused" if self.paused else f"{SPEEDS[self.speed_i]:g} d/s"
        defs = [("Resume" if self.paused else "Pause", "pause", self.paused, False), ("+1 day", "step", False, self.phase != "play"),
                ("Slower", "slower", False, False), (speed, "noop", False, True), ("Faster", "faster", False, False),
                ("Routes", "routes", self.show_routes, False), ("Forecast", "forecast", self.forecast_on, False),
                ("World", "world", self.show_world, False), ("Cure AI", "cureai", self.show_ai, False), ("Graph", "graph", self.show_graph, False),
                (f"Plays: {'AI' if self.plague_mode == 'AI' else 'You'}", "mode", False, self.plague_model is None),
                ("Reset", "reset", False, False), ("Menu", "menu", False, False)]
        x = 748
        for label, key, on, dis in defs:
            wd = 80 if key == "mode" else (66 if key in ("cureai", "forecast") else 58)
            self.button((x, 10, wd, 32), label, key, on, dis)
            x += wd + 3

    def draw_bottom(self):
        e = self.env
        w_ = e.world
        y0 = H - BOT
        pygame.draw.rect(self.screen, (16, 28, 52), (0, y0, W, BOT))
        pygame.draw.line(self.screen, FAINT, (0, y0), (W, y0))
        can = self.phase in ("play", "over", "evolve") and self.plague_mode == "YOU"
        affordable = bool(e.action_masks()[1:1 + self.T].any()) if self.phase != "choose" else False
        r = pygame.Rect(18, y0 + 14, 250, 72)
        glow = 3 + int(2 * abs(math.sin(self.t * 4))) if (can and affordable) else 1
        pygame.draw.rect(self.screen, (28, 70, 48) if can else (44, 58, 86), r, border_radius=10)
        pygame.draw.rect(self.screen, GREEN if (can and affordable) else FAINT, r, glow, border_radius=10)
        self.text("EVOLVE  [E]" if self.plague_mode == "YOU" else "AI EVOLVES", (r.centerx, r.y + 8), self.f_l, TEXT, "tc")
        self.text(f"{e.points:.0f} DNA points" if self.phase != "choose" else "-", (r.centerx, r.y + 40), self.f_l, GREEN, "tc")
        if can:
            self.hits.append((r, "evolve"))
        mx = 300
        self.meter((mx, y0 + 14, 560, 26), min(e.cure, 1.0), BLUE, "CURE", f"{min(e.cure, 1.0):.0%}")
        self.meter((mx, y0 + 50, 272, 22), e.awareness, AMBER, "aware", f"{e.awareness:.0%}")
        self.meter((mx + 288, y0 + 50, 272, 22), e.response, (150, 120, 220), "response", f"{e.response:.0%}")
        infected_pct = (w_.E.sum() + w_.I.sum()) / max(e._pop_total - w_.D.sum(), 1)
        self.text(f"awareness comes from  infected {infected_pct:.1%}  x  severity {e.severity():.2f}      traits {int(e.unlocked.sum())}/{self.T}",
                  (mx, y0 + 78), self.f_s, DIM)
        card = pygame.Rect(900, y0 + 10, W - 916, BOT - 20)
        self.veil(card, (30, 48, 84), 255, 8, (90, 130, 190))
        self.text(f"CURE DIRECTOR  ({self.status_director})", (card.x + 12, card.y + 4), self.f_b, BLUE)
        dots = lambda n, m: "".join("#" if k < n else "-" for k in range(m))
        self.text(f"funds {e.funds:4.0f}    research [{dots(e.research_level, e.MAX_RESEARCH)}]    "
                  f"surveillance [{dots(e.surv_level, e.MAX_SURV)}]    campaigns {e.campaigns}", (card.x + 12, card.y + 26), self.f_s, TEXT)
        closed = int((e.world.air_open == 0).sum()), int((e.world.sea_open == 0).sum())
        self.text(f"closed airports {closed[0]}   closed ports {closed[1]}   (red X = airport, blue X = port)",
                  (card.x + 12, card.y + 44), self.f_s, DIM)
        hist = getattr(e, "defender_history", [])
        if hist:
            d_, nm, why = hist[-1]
            self.text(f"last move: {nm}  -  {why}", (card.x + 12, card.y + 61), self.f_s, GOLD if nm != "wait" else DIM)
        else:
            self.text("waiting for the outbreak to be noticed...  (press C for the Cure AI panel)", (card.x + 12, card.y + 61), self.f_s, DIM)

    def draw_feed(self):
        now = time.time()
        shown = [(t0, m, c) for t0, m, c in self.feed if now - t0 < 14][-6:]
        for k, (t0, msg, col) in enumerate(reversed(shown)):
            a = int(255 * max(0.0, min(1.0, (14 - (now - t0)) / 4)))
            surf = self.f_m.render(msg, True, col)
            surf.set_alpha(a)
            bg = pygame.Surface((surf.get_width() + 16, surf.get_height() + 6), pygame.SRCALPHA)
            bg.fill((14, 24, 46, int(a * 0.85)))
            y = TOP + 12 + k * 28
            self.screen.blit(bg, (W - bg.get_width() - 12, y))
            self.screen.blit(surf, (W - surf.get_width() - 20, y + 3))

    def draw_world_panel(self):
        e = self.env
        r = pygame.Rect(16, TOP + 12, 400, 392)
        self.veil(r, alpha=235, border=FAINT)
        self.text("WORLD", (r.x + 16, r.y + 10), self.f_b, DIM)
        self.text("AUTHORITIES  (higher = harder for you)", (r.x + 16, self.sliders["cure"].rect.y - 36), self.f_b, DIM)
        vals = {"hygiene": self.opts["hygiene"], "air": self.opts["air_scale"], "sea": self.opts["sea_scale"],
                "land": self.opts["land_scale"], "season": e.world.day_of_year(), "cure": self.opts["cure_scale"], "react": self.opts["reaction_scale"],
                "survey": self.opts["surveillance"]}
        for name, s in self.sliders.items():
            self.text(s.label, (r.x + 16, s.rect.y - 9), self.f_m, TEXT)
            pygame.draw.rect(self.screen, TRACK, s.rect, border_radius=3)
            tx = s.rect.x + int((vals[name] - s.vmin) / (s.vmax - s.vmin) * s.rect.w)
            pygame.draw.circle(self.screen, TEXT, (tx, s.rect.centery), 8)
            self.text(s.fmt(vals[name]), (s.rect.right + 14, s.rect.y - 9), self.f_m, DIM)
        self.text("Both AIs see these settings.", (r.x + 16, r.bottom - 26), self.f_s, FAINT)

    def draw_graph(self):
        if len(self.hist) < 2:
            return
        r = pygame.Rect(W - 560, H - BOT - 262, 544, 236)
        self.veil(r, alpha=235, border=FAINT)
        x0, x1, ytop, ybot = r.x + 44, r.right - 12, r.y + 14, r.bottom - 28
        for k in range(5):
            y = ytop + k * (ybot - ytop) // 4
            pygame.draw.line(self.screen, (30, 40, 62), (x0, y), (x1, y))
            self.text(f"{100 - 25 * k}%", (x0 - 6, y), self.f_s, FAINT, "mr")
        series = [("ever infected", 1, AMBER), ("infected now", 2, RED), ("awareness", 3, PURPLE), ("cure", 5, BLUE)]
        maxd = max(120.0, self.hist[-1][0] * 1.1)
        for name, ci, color in series:
            pts = [(x0 + h[0] / maxd * (x1 - x0), ybot - min(max(h[ci], 0), 1) * (ybot - ytop)) for h in self.hist]
            pygame.draw.lines(self.screen, color, False, pts, 2)
        for k, (name, _, color) in enumerate(series):
            lx = r.x + 46 + k * 120
            pygame.draw.line(self.screen, color, (lx, r.bottom - 12), (lx + 14, r.bottom - 12), 3)
            self.text(name, (lx + 18, r.bottom - 19), self.f_s, DIM)
        self.text(f"day 0 - {int(maxd)}", (r.right - 12, r.y + 2), self.f_s, FAINT, "tr")

    def draw_choose(self):
        e = self.env
        blurb = wrap_text(self.f_s, DISEASES[self.disease].blurb, 880)
        self.veil((W // 2 - 460, TOP + 16, 920, 78 + 17 * len(blurb)), alpha=235, border=GOLD)
        self.text(f"WHERE DOES THE {self.disease.upper()} BEGIN?", (W // 2, TOP + 24), self.f_l, GOLD, "tc")
        if self.plague_mode == "YOU":
            msg = "Click a city to start the outbreak there."
        else:
            best = self.advisor[0][0][0]
            msg = f"The AI is choosing: {e.cities[best].name}" if self.choose_t > 1.2 else "The AI is comparing starting cities..."
        self.text(msg, (W // 2, TOP + 54), self.f_m, TEXT, "tc")
        for li, line in enumerate(blurb):
            self.text(line, (W // 2, TOP + 82 + 17 * li), self.f_s, DIM, "tc")
        r, how = self.advisor
        box = pygame.Rect(16, H - BOT - 330, 314, 44 + 26 * 5)
        self.veil(box, alpha=235, border=FAINT)
        self.text(f"ADVISOR ({how})", (box.x + 12, box.y + 8), self.f_b, DIM)
        for k, (c, v) in enumerate(r[:5]):
            self.text(f"{k + 1}. {e.cities[c].name}", (box.x + 16, box.y + 36 + 26 * k), self.f_m, GOLD if k == 0 else TEXT)
            self.text(f"{v:.2f}", (box.right - 16, box.y + 36 + 26 * k), self.f_m, DIM, "tr")
        self.button((box.x, box.bottom + 8, 150, 34), "Hide advisor" if self.show_advisor else "Show advisor", "advisor")
        if self.plague_mode == "YOU":
            self.button((box.x + 164, box.bottom + 8, 150, 34), "Let the AI pick", "pick_best", accent=GOLD)

    def draw_evolve(self):
        """The evolve screen: the game is paused behind it. Used by the player and, as a replay, for the AI."""
        e = self.env
        ai = self.phase == "ai_evolve"
        self.hits = []
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((10, 18, 34, 205))
        self.screen.blit(veil, (0, 0))
        panel = pygame.Rect(50, 18, W - 100, H - 36)
        self.veil(panel, (26, 42, 72), 250, 14, FAINT)
        title = "THE AI IS EVOLVING THE DISEASE" if ai else "EVOLVE  -  the game is paused"
        self.text(title, (panel.x + 24, panel.y + 16), self.f_xl, GOLD if ai else TEXT)
        self.text(f"{e.points:.0f} DNA points", (panel.right - 24, panel.y + 22), self.f_xl, GREEN, "tr")
        mask = e.action_masks()
        price, refund = e.prices(), e.refunds()
        pick = None
        if ai and self.anim:
            a = self.anim["action"]
            pick = (a - 1) if a <= self.T else (a - 1 - self.T)
        cw, ch, gap = (panel.w - 48 - 4 * 14) // 5, 96, 5
        idx = {t.name: i for i, t in enumerate(e.traits)}
        for ci, (cat, names) in enumerate(CATEGORIES):
            cx = panel.x + 24 + ci * (cw + 14)
            self.text(cat, (cx, panel.y + 62), self.f_b, DIM)
            for k, nm in enumerate(names):
                i = idx[nm]
                t = e.traits[i]
                rect = pygame.Rect(cx, panel.y + 86 + k * (ch + gap), cw, ch)
                owned = bool(e.unlocked[i])
                missing = [p_ for p_ in t.requires if not e.unlocked[e._trait_idx[p_]]]
                buyable, sellable = bool(mask[1 + i]), bool(mask[1 + self.T + i])
                if owned:
                    fill, edge = (24, 66, 44), GREEN
                elif buyable:
                    fill, edge = (40, 64, 108), BLUE
                else:
                    fill, edge = (36, 50, 78), FAINT
                hover = rect.collidepoint(self.mouse) and not ai
                pygame.draw.rect(self.screen, tuple(min(255, c + 10) for c in fill) if hover else fill, rect, border_radius=10)
                pygame.draw.rect(self.screen, edge, rect, 2 if (owned or buyable) else 1, border_radius=10)
                if pick == i:
                    grow = 10 + int(4 * math.sin(self.t * 10))
                    pygame.draw.rect(self.screen, GOLD, rect.inflate(grow, grow), 4, border_radius=14)
                    if self.anim and self.anim.get("committed"):
                        self.text("DONE", (rect.centerx, rect.y - 14), self.f_b, GOLD, "tc")
                self.text(pretty(t.name), (rect.x + 10, rect.y + 5), self.f_b, TEXT if (owned or buyable) else DIM)
                self.text(f"T{t.tier}", (rect.right - 10, rect.y + 7), self.f_s, FAINT, "tr")
                for li, line in enumerate(wrap_text(self.f_s, t.description, cw - 20)[:2]):
                    self.text(line, (rect.x + 10, rect.y + 25 + li * 15), self.f_s, DIM)
                fx = "  ".join(f"{EFFECT_NAMES.get(k, k)} " + (f"+{v:g}" if k == "heat_tolerance" else f"x{v:g}")
                               for k, v in t.effects.items())
                self.text(fx, (rect.x + 10, rect.y + 59), self.f_s, (170, 190, 230))
                if owned:
                    status, scol = ((f"EVOLVED  devolve +{refund[i]}" if sellable else "EVOLVED  (needed by another)"), GREEN)
                elif buyable:
                    status, scol = f"cost {price[i]}", GOLD
                elif missing:
                    status, scol = "needs " + pretty(missing[0]), FAINT
                else:
                    status, scol = f"cost {price[i]}  (not enough points)", (190, 130, 80)
                self.text(status, (rect.x + 10, rect.bottom - 21), self.f_s, scol)
                if not ai:
                    self.hits.append((rect, f"trait:{i}"))
        if ai:
            self.text("Watching the AI choose. The game resumes in a moment.", (panel.x + 24, panel.bottom - 36), self.f_m, DIM)
            self.button((panel.right - 190, panel.bottom - 48, 166, 34), "Skip these screens", "ai_skip")
        else:
            self.text("Prices rise with every trait you own or have devolved. Devolving refunds only 2-4 points.",
                      (panel.x + 24, panel.bottom - 36), self.f_s, DIM)
            self.button((panel.right - 190, panel.bottom - 48, 166, 34), "Resume game  [E]", "evolve_close", accent=GREEN)

    def draw_outcome(self):
        if not self.outcome:
            return
        title, color, sub = self.outcome
        w, e = self.env.world, self.env
        box = pygame.Rect(W // 2 - 380, 250, 760, 260)
        self.veil(box, (8, 12, 22), 240, 14, color)
        self.text(title, (W // 2, box.y + 28), self.f_xxl, color, "tc")
        self.text(sub, (W // 2, box.y + 100), self.f_m, TEXT, "tc")
        self.text(f"ever infected {w.cum_infections.sum() / e._pop_total:.0%}    dead {int(w.D.sum()):,}    "
                  f"day {w.day}    traits {int(e.unlocked.sum())}", (W // 2, box.y + 132), self.f_m, DIM, "tc")
        self.button((W // 2 - 190, box.y + 190, 180, 44), "Play again", "reset", font=self.f_m, accent=GREEN)
        self.button((W // 2 + 10, box.y + 190, 180, 44), "Next disease", "disease", font=self.f_m)

    def draw_ai_panel(self):
        """What the cure AI is trained to do, plus every move it has made against the disease."""
        e = self.env
        r = pygame.Rect(W - 520, TOP + 196, 504, H - BOT - TOP - 206)
        self.veil(r, (22, 38, 70), 245, 12, (90, 130, 190))
        x, y = r.x + 16, r.y + 10
        self.text("THE CURE AI  -  what it is trained to do", (x, y), self.f_b, BLUE)
        y += 28
        notes = [
            ("Goal", "Finish the cure and keep people alive. It is a second reinforcement-learning agent (MaskablePPO) "
                     "that was trained against the disease AI."),
            ("Reward", "The opposite of the disease AI's reward: every infection, death and newly reached city costs it, "
                       "and it gets a bonus when the cure completes."),
            ("Moves", "Once a week it picks one: wait, fund research, boost surveillance, hygiene campaign, "
                      "or close / reopen one airport or port. Closures cost upkeep, so it must choose where."),
            ("Sees", "Only the cases it has detected in each city (surveillance helps), awareness, funds, "
                     "cure progress and its own closures. Not your traits."),
        ]
        for head, body in notes:
            self.text(head, (x, y), self.f_s, GOLD)
            for li, line in enumerate(wrap_text(self.f_s, body, r.w - 90)):
                self.text(line, (x + 62, y + li * 15), self.f_s, TEXT)
                y_end = y + (li + 1) * 15
            y = y_end + 6
        y += 2
        pygame.draw.line(self.screen, FAINT, (x, y), (r.right - 16, y))
        y += 8
        self.text("ITS MOVES SO FAR  (newest first)", (x, y), self.f_b, BLUE)
        y += 26
        hist = list(getattr(e, "defender_history", []))[::-1]
        if not hist:
            self.text("Nothing yet: it is waiting for the outbreak to be detected.", (x, y), self.f_s, DIM)
        for day, name, why in hist:
            if y > r.bottom - 36:
                break
            act = name != "wait"
            self.text(f"day {day}", (x, y), self.f_s, DIM)
            self.text(name, (x + 62, y), self.f_b if act else self.f_s, GOLD if act else DIM)
            lines = wrap_text(self.f_s, why, r.w - 90)[:2]
            for li, line in enumerate(lines):
                self.text(line, (x + 62, y + 18 + li * 15), self.f_s, TEXT if act else FAINT)
            y += 22 + 15 * len(lines) + 6

    def draw(self, t=None):
        self.hits = []
        self.screen.fill(BG)
        self.draw_map()
        self.draw_top()
        self.draw_bottom()
        if self.show_graph:
            self.draw_graph()
        self.draw_feed()
        if self.phase == "choose":
            self.draw_choose()
        if self.show_world:
            self.draw_world_panel()
        if self.show_ai:
            self.draw_ai_panel()
        self.draw_outcome()
        if self.phase in ("evolve", "ai_evolve"):
            self.draw_evolve()
        present(self.screen)

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                running = self.handle_event(to_canvas_event(ev)) and running
            self.update(dt)
            self.draw()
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