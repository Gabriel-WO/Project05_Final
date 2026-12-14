"""
Resolution-independent drawing for the game.

All screens are laid out on a 1600x900 "design" grid. Instead of drawing at that size and shrinking the
picture (which makes text and lines look grainy), everything is drawn directly at the real window size:
every coordinate, line width and font size is multiplied by SC (the window scale) as it is drawn.
"""
import pygame
import pygame.gfxdraw as gd

W, H = 1600, 900
SC = 1.0                    # drawing scale: the canvas is always at least 1920x1080 (SC >= 1.2)
FIT = 1.0                   # window scale: what the canvas is shrunk to when shown in a smaller window
MIN_SC = 1.2
_canvas = None
_off = (0, 0)
_ratio = (1.0, 1.0)         # window-event pixels -> drawing pixels (differs from 1 on some high-DPI setups)
FONT_NAMES = "dejavusans,segoeui,arial,helvetica,liberationsans"


def S(v):
    """Scale a design-grid length to real pixels."""
    return int(round(v * SC))


def make_window():
    """Open the resizable window (about 90% of the desktop) and set up the drawing canvas."""
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:                                   # noqa: BLE001
        dw, dh = 1366, 768
    k = min(0.92 * dw / W, 0.84 * dh / H, 1.2)
    size = (max(800, int(W * k)), max(450, int(H * k)))
    try:
        pygame.display.set_mode(size, pygame.RESIZABLE)
    except pygame.error:
        pygame.display.set_mode(size)
    pygame.display.set_caption("Outbreak sim")
    begin_frame()


def begin_frame():
    """Call once per frame: follows the window size (and returns the surface to draw on).
    The picture is drawn at 1080p or larger and, if the window is smaller, shrunk smoothly when shown,
    which also smooths jagged edges."""
    global SC, FIT, _canvas, _off, _ratio
    win = pygame.display.get_surface()
    ww, wh = win.get_size()
    FIT = min(ww / W, wh / H)
    sc = max(FIT, MIN_SC)
    size = (int(W * sc), int(H * sc))
    if _canvas is None or _canvas.get_size() != size:
        SC = sc
        _canvas = pygame.Surface(size)
    shown = (max(1, int(W * FIT)), max(1, int(H * FIT)))
    _off = ((ww - shown[0]) // 2, (wh - shown[1]) // 2)
    try:
        gw, gh = pygame.display.get_window_size()
        _ratio = (ww / max(gw, 1), wh / max(gh, 1))
    except Exception:                                   # noqa: BLE001
        _ratio = (1.0, 1.0)
    return _canvas


def canvas():
    """The surface everything is drawn on this frame."""
    return _canvas if _canvas is not None else begin_frame()


def present():
    """Show the finished canvas in the window (smoothly shrunk if the window is smaller than the canvas)."""
    win = pygame.display.get_surface()
    win.fill((0, 0, 0))
    shown = (max(1, int(W * FIT)), max(1, int(H * FIT)))
    img = _canvas if _canvas.get_size() == shown else pygame.transform.smoothscale(_canvas, shown)
    win.blit(img, _off)
    pygame.display.flip()


def to_logical(pos):
    """Convert window pixels to design-grid coordinates."""
    return (int((pos[0] * _ratio[0] - _off[0]) / FIT), int((pos[1] * _ratio[1] - _off[1]) / FIT))


def to_canvas_event(ev):
    """Return a mouse event with its position converted to design-grid coordinates."""
    if ev.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) or _canvas is None:
        return ev
    d = dict(ev.dict)
    d["pos"] = to_logical(ev.pos)
    return pygame.event.Event(ev.type, d)


# ---------------------------------------------------------------- fonts

class Font:
    """A font given in design pixels; it renders at the real size so text stays sharp."""
    _cache: dict = {}

    def __init__(self, size, bold=False):
        """Remember the design-grid size and weight; the real size is chosen at render time."""
        self.size_, self.bold = size, bold

    def _px(self):
        """Pick (and cache) the real pygame font for the current window scale."""
        key = (max(6, int(round(self.size_ * SC))), self.bold)
        f = Font._cache.get(key)
        if f is None:
            f = Font._cache[key] = pygame.font.SysFont(FONT_NAMES, key[0], bold=key[1])
        return f

    def render(self, s, aa=True, color=(255, 255, 255)):
        """Render text sharply at the real size."""
        return self._px().render(s, True, color)

    def size(self, s):
        """Text size in design-grid units."""
        w, h = self._px().size(s)
        return (w / SC, h / SC)

    def get_height(self):
        """Line height in design-grid units."""
        return self._px().get_height() / SC


# ---------------------------------------------------------------- shapes (design coordinates)

def _r(r):
    """Scale a design-grid rect to a pixel rect."""
    r = pygame.Rect(r)
    x0, y0 = int(round(r.x * SC)), int(round(r.y * SC))
    return pygame.Rect(x0, y0, max(1, int(round((r.x + r.w) * SC)) - x0), max(1, int(round((r.y + r.h) * SC)) - y0))


def _w(w):
    """Scale a line width (never below 1 pixel unless it is 0)."""
    return 0 if w == 0 else max(1, int(round(w * SC)))


def _p(p):
    """Scale a design-grid point to pixels."""
    return (p[0] * SC, p[1] * SC)


def rect(surf, color, r, width=0, border_radius=0):
    """Draw a rectangle given in design-grid coordinates."""
    pygame.draw.rect(surf, color, _r(r), _w(width), border_radius=int(border_radius * SC))


def line(surf, color, a, b, width=1):
    """Draw an antialiased line given in design-grid coordinates."""
    w = _w(width) or 1
    if w <= 1:
        pygame.draw.aaline(surf, color, _p(a), _p(b))
    else:
        pygame.draw.line(surf, color, _p(a), _p(b), w)


def lines(surf, color, closed, pts, width=1):
    """Draw connected antialiased lines given in design-grid coordinates."""
    P = [_p(p) for p in pts]
    if len(P) < 2:
        return
    w = _w(width) or 1
    if w > 1:
        pygame.draw.lines(surf, color, closed, P, w)
    pygame.draw.aalines(surf, color, closed, P)


def polygon(surf, color, pts, width=0):
    """Draw an antialiased polygon given in design-grid coordinates."""
    P = [(int(round(x)), int(round(y))) for x, y in (_p(p) for p in pts)]
    if len(P) < 3:
        return
    if width == 0:
        gd.filled_polygon(surf, P, color)
        gd.aapolygon(surf, P, color)
    else:
        pygame.draw.polygon(surf, color, P, _w(width))
        gd.aapolygon(surf, P, color)


def circle(surf, color, center, radius, width=0):
    """Draw an antialiased circle given in design-grid coordinates."""
    cx, cy, r = int(center[0] * SC), int(center[1] * SC), max(1, int(round(radius * SC)))
    if width == 0:
        gd.filled_circle(surf, cx, cy, r, color)
        gd.aacircle(surf, cx, cy, r, color)
    else:
        w = _w(width)
        pygame.draw.circle(surf, color, (cx, cy), r, w)
        gd.aacircle(surf, cx, cy, r, color)
        if w > 1:
            gd.aacircle(surf, cx, cy, max(1, r - w), color)


def surface(w, h, alpha=False):
    """A scratch surface of design size (w, h)."""
    return pygame.Surface((max(1, S(w)), max(1, S(h))), pygame.SRCALPHA if alpha else 0)


def blit(dst, src, pos):
    """Blit a surface at a design-grid position."""
    dst.blit(src, (int(round(pos[0] * SC)), int(round(pos[1] * SC))))