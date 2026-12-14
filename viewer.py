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
import gfx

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
SPEEDS = [1, 2, 4]                                   # simulated days per second (one, two or three chevrons)

BG = (10, 26, 48)
OCEAN = (14, 48, 84)
LAND = (62, 120, 82)
LAND_EDGE = (34, 76, 56)
TEXT = (238, 243, 249)
DIM = (150, 176, 204)
FAINT = (96, 122, 152)
GREEN = (98, 190, 96)
AMBER = (226, 162, 50)
RED = (208, 54, 58)
BLUE = (64, 142, 202)
PURPLE = (150, 108, 206)
TRACK = (26, 54, 86)
PANEL = (18, 44, 76)
GOLD = (236, 192, 72)
BTN = (30, 68, 110)                                 # buttons: normal, hover, switched on
BTN_HOT = (42, 94, 144)
BTN_ON = (46, 128, 190)
BAR = (8, 22, 40)                                   # top and bottom bars
GRID = (22, 66, 102)
VEH = (232, 240, 248)                               # planes, ships and land carriers: white, red when infected
VEH_HOT = (220, 44, 50)
VEH_EDGE = (10, 24, 44)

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
def heat(f, base):
    """Colour for infection level f (0..1): fades smoothly from the base colour (green) to red."""
    stops = [(0.0, base), (1.0, (186, 30, 38))]
    f = min(max(f, 0.0), 1.0)
    for (f0, c0), (f1, c1) in zip(stops, stops[1:]):
        if f <= f1:
            t = (f - f0) / (f1 - f0)
            return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))
    return stops[-1][1]


def date_label(doy: int) -> str:
    """Format a day number as a calendar date."""
    m = int(np.searchsorted(_CUM, doy % 365, side="right") - 1)
    return f"{MONTHS[m]} {int(doy % 365 - _CUM[m]) + 1}"


def pretty(name: str) -> str:
    """Turn a trait name like airborne_1 into 'Airborne I'."""
    return name.replace("_", " ").title().replace(" 1", " I").replace(" 2", " II")


def wrap_text(font, text, width):
    """Wrap text to a width in design-grid units."""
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
    """Format a large number compactly (1.2M)."""
    x = float(x)
    if x >= 1e9:
        return f"{x / 1e9:.2f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def project(lat, lon):
    """Project latitude/longitude to a map pixel."""
    return int((lon + 170.0) * SCALE), int(MAP_Y0 + (80.0 - lat) * SCALE)


def make_screen():
    """Open the one window the whole app uses (about 90% of your screen; resizable). Returns the drawing surface."""
    pygame.display.init()
    pygame.font.init()
    gfx.make_window()
    return gfx.canvas()


def present(_canvas=None):
    """Show the finished frame."""
    gfx.present()


to_canvas_event = gfx.to_canvas_event


class Slider:
    """A horizontal slider in the World panel."""
    def __init__(self, rect, label, vmin, vmax, fmt, key):
        """Create the slider."""
        self.rect, self.label, self.vmin, self.vmax, self.fmt, self.key = pygame.Rect(rect), label, vmin, vmax, fmt, key
        self.dragging = False

    def value_at(self, x):
        """Convert a mouse x position to a slider value."""
        t = (x - self.rect.x) / self.rect.w
        return self.vmin + min(max(t, 0.0), 1.0) * (self.vmax - self.vmin)

    def hit(self, pos):
        """True if the point is on the slider."""
        return self.rect.inflate(16, 22).collidepoint(pos)


def _haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class Viewer:
    """The game screen: map, bars, panels and the evolve screen."""
    def __init__(self, model_path=None, disease="influenza", seed=None, use_ai=True,
                 screen=None, embedded=False, director_path=None):
        """Set up the world, the AIs, sliders and screen state."""
        pygame.font.init()
        if pygame.display.get_surface() is None:
            make_screen()
        self.embedded = embedded
        self.want_menu = False
        self.clock = pygame.time.Clock()
        mk = lambda n, b=False: gfx.Font(n, b)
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
        self.show_disease = False
        self.hover_trait = None      # trait under the mouse (or being picked by the AI) on the evolve screen
        self.show_world = False
        self.show_advisor = True
        self.ai_show_evolve = True
        self.target = None
        self.paused = False
        self.speed_i = 1                                    # two chevrons: 2 days per second
        self.new_ema = 0.0          # smoothed new infections per day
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
        """Load the saved plague agent and cure director if they exist."""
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
        """Precompute route and link geometry for drawing."""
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
        """Create the World-panel sliders."""
        x, w = 150, 190
        y0 = TOP + 58
        S = lambda k, lab, lo, hi, f, key: Slider((x, y0 + k * 34, w, 6), lab, lo, hi, f, key)
        self.sliders = {
            "hygiene": S(0, "Hygiene", 0.0, 1.0, lambda v: f"{v:.2f}", "hygiene"),
            "air": S(1, "Flights", 0.0, 3.0, lambda v: f"x{v:.2f}", "air_scale"),
            "sea": S(2, "Shipping", 0.0, 3.0, lambda v: f"x{v:.2f}", "sea_scale"),
            "land": S(3, "Land travel", 0.0, 5.0, lambda v: f"x{v:.2f}", "land_scale"),
            "season": S(4, "Season", 0.0, 364.0, lambda v: date_label(int(v)), "start_day"),
            "cure": S(6, "Cure speed", 0.3, 3.0, lambda v: f"x{v:.2f}", "cure_scale"),
            "react": S(7, "Reaction", 0.3, 3.0, lambda v: f"x{v:.2f}", "reaction_scale"),
            "survey": S(8, "Surveillance", 0.3, 3.0, lambda v: f"x{v:.2f}", "surveillance"),
        }

    @staticmethod
    def _along(pts, seg, total, frac):
        """Point a fraction of the way along a polyline."""
        d = frac * total
        for k, s in enumerate(seg):
            if d <= s or k == len(seg) - 1:
                t = 0.0 if s == 0 else min(d / s, 1.0)
                return (pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t)
            d -= s

    # ------------------------------------------------------------------ game flow

    def _env_options(self, start_city):
        """Settings (season, hygiene, land travel...) passed to the environment."""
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
        """Rank starting cities with the advisor model."""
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
        self.new_ema = 0.0
        self.fc_hits = [0, 0]
        self.forecast, self.arrival_rank = {}, {}
        self._record()
        self._refresh_paths()
        self.phase = "play"
        self.paused = False
        self.land_dirty = True
        self._note(f"Day 0: {self.disease} appears in {self.env.cities[city].name}", AMBER)

    def _note(self, msg, color=TEXT):
        """Add a message to the news feed."""
        self.feed.append((time.time(), msg, color))
        self.feed = self.feed[-40:]

    def _refresh_paths(self):
        """Recompute the best infection paths for the overlay."""
        w = self.env.world
        self.forecast = next_seeders(w)
        self._p, self._share = hop_probabilities(w, "seed")
        if w.origin >= 0:
            prob, _ = most_likely_tree(self._p, w.origin)
            order = [int(j) for j in np.argsort(-prob) if j != w.origin and w.cum_infections[j] == 0]
            self.arrival_rank = {j: k + 1 for k, j in enumerate(order)}

    def _record(self):
        """Record the current numbers for the graph."""
        e, w = self.env, self.env.world
        self.hist.append((w.day, w.cum_infections.sum() / e._pop_total, (w.E.sum() + w.I.sum()) / e._pop_total,
                          e.awareness, e.response, e.cure))

    def _announce_director(self):
        """Post the cure AI's latest moves to the news feed."""
        e = self.env
        for day, text in e.defender_events:
            self._note(f"Day {day}: AUTHORITIES {text}", BLUE)
        e.defender_events = []

    def _after_step(self):
        """Update feed, milestones and graph after a simulated day."""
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
        if self.env.world.day % 3 == 0:
            self.land_dirty = True

    def _finish(self, term):
        """End the game and show the outcome."""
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
        """Ask the plague agent for its next action."""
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
        before = e.world.cum_infections.sum()
        term = e.sim_day(wd["ctx"])
        self.new_ema += 0.2 * (max(e.world.cum_infections.sum() - before, 0.0) - self.new_ema)
        wd["left"] -= 1
        self._after_step()
        if term or wd["left"] <= 0:
            self.window = None
            self.obs, _, term, trunc, _ = e._advance_end(wd["ctx"], term)
            if term or trunc:
                self._finish(term)

    def _commit(self, a):
        """Start a decision interval with the chosen plague action."""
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
        """Buy or devolve the trait that was clicked."""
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
        """Advance animations and the simulation by dt seconds."""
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
        """Run a button action by key."""
        if key == "pause":
            self.paused = not self.paused
        elif key == "step" and self.phase == "play":
            self.tick_day()
        elif key == "disease_panel":
            self.show_disease = not self.show_disease
        elif key == "cureai":
            self.show_ai = not self.show_ai
        elif key == "speed":
            self.speed_i = (self.speed_i + 1) % len(SPEEDS)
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
        """Apply a slider change to the world."""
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
            elif k == pygame.K_d:
                self._do("disease_panel")
            elif k == pygame.K_c:
                self._do("cureai")
            elif k == pygame.K_n:
                self._do("step")
            elif k == pygame.K_r:
                self.reset()
            elif k == pygame.K_UP:
                self._do("speed")
            elif k == pygame.K_DOWN:
                self._do("speed")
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

    @property
    def screen(self):
        """The surface everything is drawn on this frame."""
        return gfx.canvas()

    # ------------------------------------------------------------------ drawing helpers

    def text(self, s, pos, font=None, color=TEXT, anchor="tl", shadow=False):
        """Draw text at a design-grid position (anchor: tl, tr, tc, ml, mr, mc, bl). Returns its design-grid rect."""
        font = font or self.f_m
        surf = font.render(s, True, color)
        sc = gfx.SC
        r = surf.get_rect()
        setattr(r, {"tl": "topleft", "tr": "topright", "tc": "midtop", "ml": "midleft", "mr": "midright",
                    "mc": "center", "bl": "bottomleft"}[anchor], (int(round(pos[0] * sc)), int(round(pos[1] * sc))))
        if shadow:
            sh = font.render(s, True, (6, 16, 30))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):
                self.screen.blit(sh, r.move(dx, dy))
        self.screen.blit(surf, r)
        return pygame.Rect(r.x / sc, r.y / sc, r.w / sc, r.h / sc)

    def veil(self, rect, color=PANEL, alpha=215, radius=10, border=None):
        """Draw a rounded translucent panel."""
        rect = pygame.Rect(rect)
        s = gfx.surface(rect.w, rect.h, alpha=True)
        gfx.rect(s, (*color, alpha), (0, 0, rect.w, rect.h), border_radius=radius)
        if border:
            gfx.rect(s, (*border, 255), (0, 0, rect.w, rect.h), 1, border_radius=radius)
        gfx.blit(self.screen, s, rect.topleft)

    def button(self, rect, label, key, on=False, disabled=False, font=None, accent=None, icon=None):
        """Draw a rounded button (text or a drawn icon) and register it for hit-testing."""
        rect = pygame.Rect(rect)
        hover = rect.collidepoint(self.mouse) and not disabled
        fill = BTN_ON if on else (BTN_HOT if hover else BTN)
        if disabled:
            fill = (22, 44, 70)
        gfx.rect(self.screen, fill, rect, border_radius=rect.h // 2 if rect.h <= 40 else 8)
        if accent:
            gfx.rect(self.screen, accent, rect, 2, border_radius=rect.h // 2 if rect.h <= 40 else 8)
        col = FAINT if disabled else TEXT
        if icon:
            self.draw_icon(icon, rect.centerx, rect.centery, col)
        else:
            self.text(label, rect.center, font or self.f_s, col, "mc")
        if not disabled:
            self.hits.append((rect, key))

    def draw_icon(self, kind, cx, cy, col):
        """Small vector icons for the playback buttons: pause, play, step and speed chevrons (kind 'speed:N')."""
        if kind == "pause":
            gfx.rect(self.screen, col, (cx - 6, cy - 7, 4, 14), border_radius=1)
            gfx.rect(self.screen, col, (cx + 2, cy - 7, 4, 14), border_radius=1)
        elif kind == "play":
            gfx.polygon(self.screen, col, [(cx - 5, cy - 8), (cx - 5, cy + 8), (cx + 7, cy)])
        elif kind == "step":
            gfx.polygon(self.screen, col, [(cx - 7, cy - 7), (cx - 7, cy + 7), (cx + 3, cy)])
            gfx.rect(self.screen, col, (cx + 5, cy - 7, 3, 14), border_radius=1)
        elif kind.startswith("speed:"):
            n = int(kind.split(":")[1])
            x0 = cx - (n * 10 + 4) / 2 + 2
            for k in range(n):
                x = x0 + k * 10
                gfx.lines(self.screen, col, False, [(x, cy - 7), (x + 7, cy), (x, cy + 7)], 3)

    def meter(self, rect, val, color, label, right=""):
        """Draw a labelled progress bar."""
        rect = pygame.Rect(rect)
        gfx.rect(self.screen, TRACK, rect, border_radius=5)
        gfx.rect(self.screen, color, (rect.x, rect.y, int(rect.w * min(max(val, 0), 1)), rect.h), border_radius=5)
        self.text(label, (rect.x + 8, rect.centery), self.f_b, TEXT, "ml")
        if right:
            self.text(right, (rect.right - 8, rect.centery), self.f_b, TEXT, "mr")

    # ------------------------------------------------------------------ map

    def draw_land(self):
        """Draw the country shapes shaded by infection."""
        e, w = self.env, self.env.world
        if self.land_dirty or self.land_surface is None or self._land_sc != gfx.SC:
            self._land_sc = gfx.SC
            surf = gfx.surface(W, H)
            surf.fill(OCEAN)
            inf = (w.E + w.I) / w.pop.astype(np.float64) if self.phase != "choose" else np.zeros(e.n)
            for lon in range(-150, 181, 30):
                x = project(0, lon)[0]
                gfx.line(surf, GRID, (x, TOP), (x, H - BOT))
            for lat in range(-60, 81, 20):
                y = project(lat, 0)[1]
                gfx.line(surf, GRID, (0, y), (W, y))
            for city, rings in self.countries:
                f = min(inf[city] * 40.0, 1.0) ** 0.8 if city >= 0 else 0.0
                col = heat(f, LAND)
                for ring in rings:
                    if len(ring) > 2:
                        gfx.polygon(surf, col, ring)
                        gfx.lines(surf, LAND_EDGE, True, ring, 1)
            self.land_surface, self.land_dirty = surf, False
        self.screen.blit(self.land_surface, (0, 0))

    def draw_map(self):
        """Draw cities, routes, links and closures on the map."""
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
                hot = inf[ln["i"]] > 5e-4 or inf[ln["j"]] > 5e-4
                gfx.lines(self.screen, (40, 76, 114) if (shut or not sea_on) else ((214, 60, 60) if hot else (86, 190, 214)), False, ln["pts"], 2 if hot and not shut and sea_on else 1)
                if sea_on and not shut:
                    fwd = inf[ln["i"]] >= inf[ln["j"]]
                    ph = (t * 0.05 + (ln["i"] * 7 + ln["j"] * 3) % 10 / 10.0) % 1.0
                    x, y = self._along(ln["pts"], ln["seg"], ln["total"], ph if fwd else 1 - ph)
                    gfx.polygon(self.screen, VEH_HOT if hot else VEH, [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)])
                    gfx.lines(self.screen, VEH_EDGE, True, [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)], 1)
            land_on = w.conditions.land_scale > 0.05
            for lk in self.land_links:
                i, j = lk["i"], lk["j"]
                (x0, y0), (x1, y1) = lk["a"], lk["b"]
                steps = max(int(math.hypot(x1 - x0, y1 - y0) / 14), 2)
                hot = land_on and (inf[i] > 5e-4 or inf[j] > 5e-4)
                col = (214, 70, 60) if hot else ((158, 204, 108) if land_on else (60, 96, 80))
                for s_ in range(0, steps, 2):                          # dashed line
                    t0, t1 = s_ / steps, min((s_ + 1) / steps, 1.0)
                    gfx.line(self.screen, col, (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                                     (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1), lk["width"])
                if land_on:
                    ph = (t * 0.12 + (i * 5 + j * 3) % 10 / 10.0) % 1.0
                    ph = ph if inf[i] >= inf[j] else 1 - ph
                    cx, cy = x0 + (x1 - x0) * ph, y0 + (y1 - y0) * ph
                    gfx.rect(self.screen, VEH_HOT if hot else VEH, (cx - 4, cy - 4, 8, 8))
                    gfx.rect(self.screen, VEH_EDGE, (cx - 4, cy - 4, 8, 8), 1)
            for arc in self.air_arcs:
                i, j = arc["i"], arc["j"]
                shut = air_ok[i] == 0 or air_ok[j] == 0
                hot = inf[i] > 5e-4 or inf[j] > 5e-4
                gfx.lines(self.screen, (52, 86, 128) if (shut or not air_on) else ((214, 60, 60) if hot else (128, 178, 228)), False, arc["pts"], arc["width"] + (1 if hot and not shut and air_on else 0))
                if air_on and not shut:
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
                    gfx.polygon(self.screen, VEH_HOT if hot else VEH, tri)
                    gfx.lines(self.screen, VEH_EDGE, True, tri, 1)

        self.city_px = []
        hover = None
        adv_rank = {c: k + 1 for k, (c, _) in enumerate(self.advisor[0])} if (self.show_advisor and choosing) else {}
        ai_pick = self.advisor[0][0][0] if choosing and self.plague_mode == "AI" and self.choose_t > 1.2 else None
        for i, c in enumerate(e.cities):
            x, y = pos[i]
            frac = float(min(inf[i] * 40.0, 1.0) ** 0.8)
            r = int(6 + 12 * math.sqrt(c.population / 3.7e7))
            col = (210, 220, 235) if choosing else heat(frac, (120, 214, 120))
            if inf[i] > 1e-3:
                pr = r + 4 + int(7 * abs(math.sin(t * 2 + i)))
                gfx.circle(self.screen, (col[0], col[1] // 3, col[2] // 3), (x, y), pr, 2)
            gfx.circle(self.screen, col, (x, y), r)
            if dead[i] > 1e-5:
                gfx.circle(self.screen, (22, 12, 18), (x, y), max(2, int(r * min(1.0, dead[i] * 150))))
            gfx.circle(self.screen, (240, 242, 250), (x, y), r, 1)
            if i == self.origin and not choosing:
                self.text("*", (x, y - r - 22), self.f_xl, GOLD, "tc")
            self.text(c.name if choosing else f"{c.name}  {inf[i]:.1%}", (x + r + 6, y - 9), self.f_m, TEXT, shadow=True)
            if air_ok[i] == 0:
                self._x_mark(x - r - 10, y - r - 4, RED)
            if sea_ok[i] == 0 and e._has_port[i]:
                self._x_mark(x - r - 10, y + r + 4, BLUE)
            self.city_px.append((x, y, r))
            if i in adv_rank and adv_rank[i] <= 3:
                self.text(f"#{adv_rank[i]}", (x, y + r + 4), self.f_b, GOLD, "tc")
            if ai_pick == i:
                gfx.circle(self.screen, GOLD, (x, y), r + 10 + int(4 * math.sin(t * 8)), 3)
            near = math.hypot(self.mouse[0] - x, self.mouse[1] - y) <= r + 6
            if choosing and self.plague_mode == "YOU" and near:
                gfx.circle(self.screen, GOLD, (x, y), r + 8, 2)
            if near:
                hover = i
            if self.target == i:
                gfx.circle(self.screen, GOLD, (x, y), r + 9, 2)
        if self.forecast_on and not choosing:
            self.draw_forecast(pos)
        if hover is not None and self.phase not in ("evolve", "ai_evolve"):
            self.draw_city_tooltip(hover)

    def _x_mark(self, x, y, col):
        """Draw an X mark for a closed airport or port."""
        gfx.line(self.screen, col, (x - 5, y - 5), (x + 5, y + 5), 3)
        gfx.line(self.screen, col, (x - 5, y + 5), (x + 5, y - 5), 3)

    def draw_forecast(self, pos):
        """Draw the forecast overlay."""
        e, w = self.env, self.env.world
        names = [c.name for c in e.cities]
        for j, (i, pr, mode) in self.forecast.items():
            a, b = pos[i], pos[j]
            gfx.line(self.screen, (232, 190, 80), a, b, 1 + int(3 * pr))
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            self.text(f"{pr:.0%} {mode}", (mx, my - 6), self.f_s, (232, 190, 80), "tc")
        for j, rank in self.arrival_rank.items():
            x, y = pos[j]
            self.text(f"#{rank}", (x, y - 30), self.f_b, (232, 190, 80), "tc")
        if self.target is not None and w.origin >= 0 and self.target != w.origin:
            routes = route_to(self._p, self._share, w.origin, self.target, k=3)
            if routes:
                gfx.lines(self.screen, (255, 225, 120), False, [pos[c] for c in routes[0].cities], 4)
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
        """Draw the hover tooltip for a city."""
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
        """Draw the top bar."""
        e, w = self.env, self.env.world
        choosing = self.phase == "choose"
        gfx.rect(self.screen, BAR, (0, 0, W, TOP))
        gfx.line(self.screen, FAINT, (0, TOP), (W, TOP))
        self.text(self.disease.upper(), (16, 5), self.f_l, TEXT)
        if not choosing:
            self.text(f"day {w.day}   {date_label(w.day_of_year())}", (16, 31), self.f_s, DIM)
        counters = [("INFECTED", fmt_num(0 if choosing else w.E.sum() + w.I.sum()), RED),
                    ("DEAD", fmt_num(0 if choosing else w.D.sum()), TEXT),
                    ("NEW / DAY", "0" if choosing else fmt_num(self.new_ema), AMBER),
                    ("CITIES", f"0/{e.n}" if choosing else f"{int((w.cum_infections > 0).sum())}/{e.n}", GREEN)]
        for k, (lab, val, col) in enumerate(counters):
            x = 250 + k * 98
            self.text(lab, (x, 6), self.f_s, FAINT)
            self.text(val, (x, 22), self.f_l, col)
        playing = not self.paused
        step_off = self.phase != "play"
        gx = [("pause", "pause", "pause" if playing else "play", 42), ("step", "step", "step", 42),
              ("speed", "speed", f"speed:{self.speed_i + 1}", 62)]
        toggles = [("Routes", "routes", self.show_routes), ("Forecast", "forecast", self.forecast_on),
                   ("Graph", "graph", self.show_graph), ("Disease", "disease_panel", self.show_disease),
                   ("World", "world", self.show_world), ("Cure AI", "cureai", self.show_ai)]
        tail = [("AI plays" if self.plague_mode == "AI" else "You play", "mode", False, self.plague_model is None),
                ("Restart", "reset", False, False), ("Menu", "menu", False, False)]
        pad = 24
        wid = lambda s: int(self.f_s.size(s)[0]) + pad
        total = sum(g[3] + 6 for g in gx) + 22 + sum(wid(t[0]) + 6 for t in toggles) + 22 + sum(wid(t[0]) + 6 for t in tail) - 6
        x, y, h = W - 14 - total, 9, 34
        for key, act, icon, wd in gx:
            self.button((x, y, wd, h), "", act, False, key == "step" and step_off, icon=icon)
            x += wd + 6
        x += 16
        for label, key, on in toggles:
            self.button((x, y, wid(label), h), label, key, on)
            x += wid(label) + 6
        x += 16
        for label, key, on, dis in tail:
            self.button((x, y, wid(label), h), label, key, on, dis)
            x += wid(label) + 6

    def draw_bottom(self):
        """Draw the bottom bar: evolve button, cure meters and the cure AI card."""
        e = self.env
        w_ = e.world
        y0 = H - BOT
        gfx.rect(self.screen, BAR, (0, y0, W, BOT))
        gfx.line(self.screen, FAINT, (0, y0), (W, y0))
        can = self.phase in ("play", "over", "evolve") and self.plague_mode == "YOU"
        affordable = bool(e.action_masks()[1:1 + self.T].any()) if self.phase != "choose" else False
        r = pygame.Rect(18, y0 + 14, 250, 72)
        glow = 3 + int(2 * abs(math.sin(self.t * 4))) if (can and affordable) else 1
        gfx.rect(self.screen, (34, 118, 78) if can else (26, 54, 92), r, border_radius=10)
        gfx.rect(self.screen, GREEN if (can and affordable) else FAINT, r, glow, border_radius=10)
        self.text("EVOLVE  [E]" if self.plague_mode == "YOU" else "AI EVOLVES", (r.centerx, r.y + 8), self.f_l, TEXT, "tc")
        self.text(f"{e.points:.0f} DNA points" if self.phase != "choose" else "-", (r.centerx, r.y + 31), self.f_l, GREEN, "tc")
        if self.phase != "choose":
            self.text(f"{int(e.unlocked.sum())} of {self.T} traits", (r.centerx, r.y + 54), self.f_s, DIM, "tc")
        if can:
            self.hits.append((r, "evolve"))
        mx = 300
        self.meter((mx, y0 + 14, 560, 26), min(e.cure, 1.0), BLUE, "CURE", f"{min(e.cure, 1.0):.0%}")
        self.meter((mx, y0 + 50, 272, 22), e.awareness, AMBER, "aware", f"{e.awareness:.0%}")
        self.meter((mx + 288, y0 + 50, 272, 22), e.response, (150, 120, 220), "response", f"{e.response:.0%}")
        card = pygame.Rect(900, y0 + 10, W - 916, BOT - 20)
        self.veil(card, (22, 58, 98), 255, 8, BLUE)
        self.text("CURE AI", (card.x + 12, card.y + 4), self.f_b, BLUE)
        dots = lambda n, m: "".join("#" if k < n else "-" for k in range(m))
        self.text(f"Funds {e.funds:.0f}   |   Research {e.research_level}/{e.MAX_RESEARCH}   |   "
                  f"Surveillance {e.surv_level}/{e.MAX_SURV}   |   Campaigns {e.campaigns}", (card.x + 12, card.y + 26), self.f_s, TEXT)
        closed = int((e.world.air_open == 0).sum()), int((e.world.sea_open == 0).sum())
        self.text(f"Closed: {closed[0]} airports, {closed[1]} ports   (marked X on the map)",
                  (card.x + 12, card.y + 44), self.f_s, DIM)
        hist = getattr(e, "defender_history", [])
        if hist:
            d_, nm, why = hist[-1]
            self.text(f"Last move: {nm} - {why}", (card.x + 12, card.y + 61), self.f_s, GOLD if nm != "wait" else DIM)
        else:
            self.text("Waiting for the outbreak to be noticed.", (card.x + 12, card.y + 61), self.f_s, DIM)

    def draw_feed(self):
        """Draw the news feed."""
        now = time.time()
        shown = [(t0, m, c) for t0, m, c in self.feed if now - t0 < 14][-6:]
        for k, (t0, msg, col) in enumerate(reversed(shown)):
            a = int(255 * max(0.0, min(1.0, (14 - (now - t0)) / 4)))
            surf = self.f_m.render(msg, True, col)
            surf.set_alpha(a)
            sw, sh = surf.get_width() / gfx.SC, surf.get_height() / gfx.SC
            bg = gfx.surface(sw + 16, sh + 6, alpha=True)
            bg.fill((10, 26, 48, int(a * 0.88)))
            y = TOP + 12 + k * 28
            gfx.blit(self.screen, bg, (W - sw - 28, y))
            gfx.blit(self.screen, surf, (W - sw - 20, y + 3))

    def draw_world_panel(self):
        """Draw the World settings panel."""
        e = self.env
        r = pygame.Rect(16, TOP + 12, 400, 352)
        self.veil(r, alpha=235, border=FAINT)
        self.text("WORLD", (r.x + 16, r.y + 10), self.f_b, DIM)
        self.text("CURE AI SETTINGS", (r.x + 16, self.sliders["cure"].rect.y - 36), self.f_b, DIM)
        vals = {"hygiene": self.opts["hygiene"], "air": self.opts["air_scale"], "sea": self.opts["sea_scale"],
                "land": self.opts["land_scale"], "season": e.world.day_of_year(), "cure": self.opts["cure_scale"], "react": self.opts["reaction_scale"],
                "survey": self.opts["surveillance"]}
        for name, s in self.sliders.items():
            self.text(s.label, (r.x + 16, s.rect.y - 9), self.f_m, TEXT)
            gfx.rect(self.screen, (78, 124, 170), s.rect, border_radius=3)
            tx = s.rect.x + int((vals[name] - s.vmin) / (s.vmax - s.vmin) * s.rect.w)
            gfx.circle(self.screen, TEXT, (tx, s.rect.centery), 8)
            self.text(s.fmt(vals[name]), (r.right - 18, s.rect.y - 9), self.f_m, DIM, "tr")


    def disease_stats(self):
        """Current Infectivity, Lethality, Duration and Resilience of the plague as bar fractions (0..1).
        Returns [(label, fraction, colour)]. Each bar is scaled so the starting disease sits in the lower part."""
        w = self.env.world
        d0, m = w.base_disease, w.modifiers
        mix = (1.0 - d0.oral_share) * m.respiratory + d0.oral_share * m.oral
        land = 1.0 + 0.25 * (m.land - 1.0)
        inf = d0.r0 * m.transmissibility * mix * land
        leth = min(1.0, d0.ifr * m.lethality)
        dur = d0.infectious_days * m.infectious
        return [("Infectivity", min(inf / (d0.r0 * 5.0), 1.0), RED),
                ("Lethality", min(leth / max(d0.ifr * 12.0, 0.01), 1.0), PURPLE),
                ("Duration", min(dur / (d0.infectious_days * 3.0), 1.0), AMBER),
                ("Resilience", min(m.heat_tolerance, 1.0), GREEN)]

    def draw_disease_bars(self, x, y, width, gap=34, after=None):
        """The stat bars stacked vertically. `after` is an optional preview from stats_if_toggled."""
        for k, item in enumerate(self.disease_stats()):
            self._stat_bar(x, y + k * gap, width, item, after[k] if after else None)

    def stats_if_toggled(self, i):
        """Stats the plague would have if trait i were bought (or devolved, if owned). Nothing is changed."""
        e = self.env
        was = bool(e.unlocked[i])
        e.unlocked[i] = not was
        e._recompute_modifiers()
        s = self.disease_stats()
        e.unlocked[i] = was
        e._recompute_modifiers()
        return s

    def _stat_bar(self, x, y, width, item, after=None):
        """One labelled bar. With a preview, a bright segment shows a gain and a dark one a loss."""
        label, frac, col = item
        self.text(label, (x, y), self.f_s, TEXT)
        by = y + 22
        gfx.rect(self.screen, TRACK, (x, by, width, 10), border_radius=5)
        keep = min(frac, after[1]) if after else frac
        if keep > 0.005:
            gfx.rect(self.screen, col, (x, by, max(10, width * keep), 10), border_radius=5)
        if after and abs(after[1] - frac) > 1e-4:
            lo, hi = sorted((frac, after[1]))
            seg = (x + width * lo, by, max(4, width * (hi - lo)), 10)
            gfx.rect(self.screen, TEXT if after[1] > frac else (10, 22, 40), seg, border_radius=4)
            gfx.rect(self.screen, col, seg, 1, border_radius=4)

    def draw_disease_panel(self):
        """The Disease panel: how infective, lethal and long-lasting the plague is right now."""
        r = pygame.Rect(16, H - BOT - 196, 300, 180)
        self.veil(r, alpha=240, border=FAINT)
        self.draw_disease_bars(r.x + 18, r.y + 16, r.w - 36, gap=40)

    def draw_graph(self):
        """Draw the history graph."""
        if len(self.hist) < 2:
            return
        r = pygame.Rect(W - 560, H - BOT - 262, 544, 236)
        self.veil(r, alpha=235, border=FAINT)
        x0, x1, ytop, ybot = r.x + 44, r.right - 12, r.y + 14, r.bottom - 28
        for k in range(5):
            y = ytop + k * (ybot - ytop) // 4
            gfx.line(self.screen, (30, 40, 62), (x0, y), (x1, y))
            self.text(f"{100 - 25 * k}%", (x0 - 6, y), self.f_s, FAINT, "mr")
        series = [("infected now", 2, RED), ("awareness", 3, PURPLE), ("cure", 5, BLUE)]
        maxd = max(120.0, self.hist[-1][0] * 1.1)
        for name, ci, color in series:
            pts = [(x0 + h[0] / maxd * (x1 - x0), ybot - min(max(h[ci], 0), 1) * (ybot - ytop)) for h in self.hist]
            gfx.lines(self.screen, color, False, pts, 2)
        for k, (name, _, color) in enumerate(series):
            lx = r.x + 46 + k * 120
            gfx.line(self.screen, color, (lx, r.bottom - 12), (lx + 14, r.bottom - 12), 3)
            self.text(name, (lx + 18, r.bottom - 19), self.f_s, DIM)
        self.text(f"day 0 - {int(maxd)}", (r.right - 12, r.y + 2), self.f_s, FAINT, "tr")

    def draw_choose(self):
        """Draw the start-city choice screen."""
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
        self.text("BEST STARTING CITIES", (box.x + 12, box.y + 8), self.f_b, DIM)
        for k, (c, v) in enumerate(r[:5]):
            self.text(f"{k + 1}. {e.cities[c].name}", (box.x + 16, box.y + 36 + 26 * k), self.f_m, GOLD if k == 0 else TEXT)
            self.text(f"{v:.2f}", (box.right - 16, box.y + 36 + 26 * k), self.f_m, DIM, "tr")
        self.button((box.x, box.bottom + 8, 150, 34), "Hide ranking" if self.show_advisor else "Show ranking", "advisor")
        if self.plague_mode == "YOU":
            self.button((box.x + 164, box.bottom + 8, 150, 34), "Let the AI pick", "pick_best", accent=GOLD)

    def draw_evolve(self):
        """The evolve screen (the game waits behind it). Used by the player and, as a replay, for the AI."""
        e = self.env
        ai = self.phase == "ai_evolve"
        self.hits = []
        veil = gfx.surface(W, H, alpha=True)
        veil.fill((8, 16, 46, 200))
        gfx.blit(self.screen, veil, (0, 0))
        panel = pygame.Rect(50, 18, W - 100, H - 36)
        self.veil(panel, (16, 38, 68), 250, 14, FAINT)
        title = "EVOLVE"
        self.text(title, (panel.x + 24, panel.y + 18), self.f_xl, TEXT)
        self.text(f"{e.points:.0f} DNA points", (panel.right - 24, panel.y + 22), self.f_xl, GREEN, "tr")
        prev = self.stats_if_toggled(self.hover_trait) if self.hover_trait is not None else None
        for k, item in enumerate(self.disease_stats()):
            self._stat_bar(panel.x + 330 + k * 232, panel.y + 18, 200, item, prev[k] if prev else None)
        self.hover_trait = None
        mask = e.action_masks()
        price, refund = e.prices(), e.refunds()
        pick = None
        if ai and self.anim:
            a = self.anim["action"]
            pick = (a - 1) if a <= self.T else (a - 1 - self.T)
        cw, ch, gap = (panel.w - 48 - 4 * 18) // 5, 94, 8
        idx = {t.name: i for i, t in enumerate(e.traits)}
        for ci, (cat, names) in enumerate(CATEGORIES):
            cx = panel.x + 24 + ci * (cw + 18)
            self.text(cat, (cx + 4, panel.y + 74), self.f_s, DIM)
            for k, nm in enumerate(names):
                i = idx[nm]
                t = e.traits[i]
                rect = pygame.Rect(cx, panel.y + 98 + k * (ch + gap), cw, ch)
                owned = bool(e.unlocked[i])
                missing = [p_ for p_ in t.requires if not e.unlocked[e._trait_idx[p_]]]
                buyable, sellable = bool(mask[1 + i]), bool(mask[1 + self.T + i])
                hover = rect.collidepoint(self.mouse) and not ai
                if owned:
                    fill, edge = (30, 108, 74), GREEN
                elif buyable:
                    fill, edge = (32, 84, 140), BLUE
                else:
                    fill, edge = (20, 40, 68), (50, 76, 108)
                gfx.rect(self.screen, tuple(min(255, c + 16) for c in fill) if hover else fill, rect, border_radius=12)
                gfx.rect(self.screen, edge, rect, 2 if (owned or buyable) else 1, border_radius=12)
                if pick == i:
                    grow = 10 + int(4 * math.sin(self.t * 10))
                    gfx.rect(self.screen, GOLD, rect.inflate(grow, grow), 4, border_radius=16)
                lit = owned or buyable
                self.text(pretty(t.name), (rect.x + 14, rect.y + 11), self.f_b, TEXT if lit else DIM)
                if owned:
                    tag, tcol = "Evolved", GREEN
                else:
                    tag, tcol = str(price[i]), (GOLD if buyable else (140, 110, 96))
                self.text(tag, (rect.right - 14, rect.y + 11), self.f_b if not owned else self.f_s, tcol, "tr")
                for li, line in enumerate(wrap_text(self.f_s, t.description, cw - 28)[:2]):
                    self.text(line, (rect.x + 14, rect.y + 36 + li * 16), self.f_s, DIM if lit else FAINT)
                note = None
                if owned and hover and sellable:
                    note, ncol = f"Click to devolve  +{refund[i]}", GREEN
                elif missing and not owned:
                    note, ncol = "Requires " + pretty(missing[0]), FAINT
                if note:
                    self.text(note, (rect.x + 14, rect.bottom - 20), self.f_s, ncol)
                if (rect.collidepoint(self.mouse) and not ai) or (ai and i == pick and not owned):
                    self.hover_trait = i
                if not ai:
                    self.hits.append((rect, f"trait:{i}"))
        self.text("Prices rise as you evolve. Devolving refunds 2-4 points.",
                  (panel.x + 24, panel.bottom - 36), self.f_s, DIM)
        self.button((panel.right - 190, panel.bottom - 48, 166, 34), "Resume  [E]", "ai_skip" if ai else "evolve_close", accent=GREEN)

    def draw_outcome(self):
        """Draw the win or lose box."""
        if not self.outcome:
            return
        title, color, sub = self.outcome
        w, e = self.env.world, self.env
        box = pygame.Rect(W // 2 - 380, 250, 760, 260)
        self.veil(box, (14, 34, 64), 245, 14, color)
        self.text(title, (W // 2, box.y + 28), self.f_xxl, color, "tc")
        self.text(sub, (W // 2, box.y + 100), self.f_m, TEXT, "tc")
        self.text(f"dead {int(w.D.sum()):,}     cities reached {int((w.cum_infections > 0).sum())}/{e.n}     "
                  f"day {w.day}     traits {int(e.unlocked.sum())}", (W // 2, box.y + 132), self.f_m, DIM, "tc")
        self.button((W // 2 - 190, box.y + 190, 180, 44), "Play again", "reset", font=self.f_m, accent=GREEN)
        self.button((W // 2 + 10, box.y + 190, 180, 44), "Next disease", "disease", font=self.f_m)

    def draw_ai_panel(self):
        """Every move the cure AI has made, with a short reason."""
        e = self.env
        r = pygame.Rect(W - 520, TOP + 196, 504, H - BOT - TOP - 206)
        self.veil(r, (16, 42, 74), 245, 12, BLUE)
        x, y = r.x + 16, r.y + 10
        self.text("CURE AI MOVES", (x, y), self.f_b, BLUE)
        y += 28
        hist = list(getattr(e, "defender_history", []))[::-1]
        if not hist:
            self.text("Waiting for the outbreak to be detected.", (x, y), self.f_s, DIM)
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
        """Draw one complete frame."""
        gfx.begin_frame()
        self.hits = []
        self.screen.fill(BG)
        self.draw_map()
        self.draw_top()
        self.draw_bottom()
        if self.show_disease and self.phase != "choose":
            self.draw_disease_panel()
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
        """Run the game loop."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                running = self.handle_event(to_canvas_event(ev)) and running
            self.update(dt)
            self.draw()
        pygame.quit()


def main():
    """Entry point for running the viewer directly."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--disease", default="influenza", choices=list(DISEASES))
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    Viewer(args.model, args.disease, args.seed, use_ai=not args.no_ai).run()


if __name__ == "__main__":
    main()