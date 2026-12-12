"""
Resolution-independent drawing for the game.

All screens are laid out on a 1600x900 "design" grid. Instead of drawing at that size and shrinking the
picture (which makes text and lines look grainy), everything is drawn directly at the real window size:
every coordinate, line width and font size is multiplied by SC (the window scale) as it is drawn.
"""
import pygame

W, H = 1600, 900
SC = 1.0
_canvas = None
_off = (0, 0)
_ratio = (1.0, 1.0)         # window-event pixels -> drawing pixels (differs from 1 on some high-DPI setups)
FONT_NAMES = "dejavusans,segoeui,arial,helvetica,liberationsans"


def S(v):
    return int(round(v * SC))


def make_window():
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:                                   # noqa: BLE001
        dw, dh = 1366, 768
    k = min(0.92 * dw / W, 0.84 * dh / H, 1.0)
    size = (max(800, int(W * k)), max(450, int(H * k)))
    try:
        pygame.display.set_mode(size, pygame.RESIZABLE)
    except pygame.error:
        pygame.display.set_mode(size)
    pygame.display.set_caption("Outbreak sim")
    begin_frame()


def begin_frame():
    """Call once per frame: follows the window size (and returns the surface to draw on)."""
    global SC, _canvas, _off, _ratio
    win = pygame.display.get_surface()
    ww, wh = win.get_size()
    sc = min(ww / W, wh / H)
    size = (max(1, int(W * sc)), max(1, int(H * sc)))
    if _canvas is None or _canvas.get_size() != size:
        SC = sc
        _canvas = pygame.Surface(size)
    _off = ((ww - size[0]) // 2, (wh - size[1]) // 2)
    try:
        gw, gh = pygame.display.get_window_size()
        _ratio = (ww / max(gw, 1), wh / max(gh, 1))
    except Exception:                                   # noqa: BLE001
        _ratio = (1.0, 1.0)
    return _canvas


def canvas():
    return _canvas if _canvas is not None else begin_frame()


def present():
    win = pygame.display.get_surface()
    win.fill((0, 0, 0))
    win.blit(_canvas, _off)
    pygame.display.flip()


def to_logical(pos):
    return (int((pos[0] * _ratio[0] - _off[0]) / SC), int((pos[1] * _ratio[1] - _off[1]) / SC))


def to_canvas_event(ev):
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
        self.size_, self.bold = size, bold

    def _px(self):
        key = (max(6, int(round(self.size_ * SC))), self.bold)
        f = Font._cache.get(key)
        if f is None:
            f = Font._cache[key] = pygame.font.SysFont(FONT_NAMES, key[0], bold=key[1])
        return f

    def render(self, s, aa=True, color=(255, 255, 255)):
        return self._px().render(s, True, color)

    def size(self, s):
        w, h = self._px().size(s)
        return (w / SC, h / SC)

    def get_height(self):
        return self._px().get_height() / SC


# ---------------------------------------------------------------- shapes (design coordinates)

def _r(r):
    r = pygame.Rect(r)
    x0, y0 = int(round(r.x * SC)), int(round(r.y * SC))
    return pygame.Rect(x0, y0, max(1, int(round((r.x + r.w) * SC)) - x0), max(1, int(round((r.y + r.h) * SC)) - y0))


def _w(w):
    return 0 if w == 0 else max(1, int(round(w * SC)))


def _p(p):
    return (p[0] * SC, p[1] * SC)


def rect(surf, color, r, width=0, border_radius=0):
    pygame.draw.rect(surf, color, _r(r), _w(width), border_radius=int(border_radius * SC))


def line(surf, color, a, b, width=1):
    pygame.draw.line(surf, color, _p(a), _p(b), _w(width) or 1)


def lines(surf, color, closed, pts, width=1):
    pygame.draw.lines(surf, color, closed, [_p(p) for p in pts], _w(width) or 1)


def polygon(surf, color, pts, width=0):
    pygame.draw.polygon(surf, color, [_p(p) for p in pts], _w(width))


def circle(surf, color, center, radius, width=0):
    pygame.draw.circle(surf, color, (int(center[0] * SC), int(center[1] * SC)), max(1, int(round(radius * SC))), _w(width))


def surface(w, h, alpha=False):
    """A scratch surface of design size (w, h)."""
    return pygame.Surface((max(1, S(w)), max(1, S(h))), pygame.SRCALPHA if alpha else 0)


def blit(dst, src, pos):
    dst.blit(src, (int(round(pos[0] * SC)), int(round(pos[1] * SC))))
