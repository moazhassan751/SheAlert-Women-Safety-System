"""Rebuild the SheAlert logo as clean vectors from the approved picture.

Usage (from shealert_android/):  python docs/brand/trace_logo.py
Reads   docs/brand/shealert_logo_reference.png  (the approved logo, 216 x 202 px)
Writes  docs/brand/shealert_logo.svg       full colour: shield, white inside, profile, white curve
        docs/brand/shealert_mark_mono.svg  one colour with see-through holes (themed and notification icons)
Then run make_icons.py to turn these into the app's drawables.

How: the shield is fitted as exact symmetric geometry (straight top edges, cubic sides) to the picture's
edges; the woman's profile and the white curve are traced from the picture at 8x and smoothed.
Needs numpy, scipy, Pillow and contourpy (all in the project .venv).
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import contourpy

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = Image.open(os.path.join(HERE, "shealert_logo_reference.png")).convert("RGB")
UP = 8            # tracing resolution: 8 px per source px
K = UP / 4        # work space is 4 units per source px
SIG, EPS, OPEN = 4.0, 1.5, 5  # smoothing, simplification tolerance, sliver removal (work units)
STOPS = [(0, "#2A1B78"), (0.2, "#3E1E80"), (0.4, "#67248A"), (0.6, "#A1308E"), (0.8, "#DF3D8F"), (1, "#FF6291")]
GRAD = (216, 520.4, 763, 265.3)   # gradient line in work units (fitted to the picture's colours, rms 6.9/255)

a = np.asarray(SRC).astype(float)
sat = a.max(2) - a.min(2)                       # coloured = saturated; the background is near-white
coloured4 = np.asarray(Image.fromarray(sat.astype(np.uint8)).resize((SRC.width * 4, SRC.height * 4), Image.LANCZOS)) > 60


# ---- 1. fit the shield (outer and inner edge) ----
def shield_poly(p, cx, n=400):
    _, yp, w, yk, yt, a1, b1, c2x, c2y = p
    P, Kc, T = np.array([cx, yp]), np.array([cx + w, yk]), np.array([cx, yt])
    C1, C2 = np.array([cx + w + a1, yk + b1]), np.array([cx + c2x, yt - c2y])
    t = np.linspace(0, 1, n)[:, None]
    right = np.vstack([P + (Kc - P) * t, (1 - t) ** 3 * Kc + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t * t * C2 + t ** 3 * T])
    left = right[::-1].copy(); left[:, 0] = 2 * cx - left[:, 0]
    return np.vstack([right, left])


def edge_points():
    c = coloured4; outer, inner = [], []
    for y in range(60, 780, 4):
        xs = np.where(c[y])[0]
        if not len(xs): continue
        outer += [(xs[0], y), (xs[-1], y)]
        row = c[y].astype(int)
        on = np.where(np.diff(row) == 1)[0]; off = np.where(np.diff(row) == -1)[0]
        if 230 <= y <= 715 and len(on): inner.append((on[-1] + 1, y))
        if 230 <= y <= 400 and len(off): inner.append((off[0] + 1, y))
    for x in range(130, 760, 4):
        ys = np.where(c[:, x])[0]
        if not len(ys): continue
        if 130 < x < 750: outer.append((x, ys[0]))
        off = np.where(np.diff(c[:, x].astype(int)) == -1)[0]
        if 195 < x < 690 and len(off) and off[0] < 260: inner.append((x, off[0] + 1))
    return np.array(outer, float), np.array(inner, float)


def fit(pts, p0):
    loss = lambda p: np.mean(cKDTree(shield_poly(p, p[0])).query(pts)[0] ** 2)
    r = minimize(loss, p0, method="Powell", options={"maxiter": 20000, "xtol": 1e-3, "ftol": 1e-6})
    r = minimize(loss, r.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-3, "fatol": 1e-6})
    return r.x, np.sqrt(r.fun)


outer_pts, inner_pts = edge_points()
OUTER, e1 = fit(outer_pts, [441, 40, 331, 176, 792, 0, 280, 250, 110])
INNER, e2 = fit(inner_pts, [441, 118, 259, 226, 722, 0, 220, 190, 90])
CX = (OUTER[0] + INNER[0]) / 2
print(f"shield fit: outer rms {e1:.2f}, inner rms {e2:.2f} (work units, 4 per source px)")

# ---- 2. trace the profile and the white curve at 8x ----
Hh, Ww = SRC.height * UP, SRC.width * UP
big = np.asarray(Image.fromarray(sat.astype(np.uint8)).resize((Ww, Hh), Image.BICUBIC)).astype(float)
coloured = ndimage.gaussian_filter(big, SIG) > 60


def raster(poly):
    m = Image.new("L", (Ww, Hh), 0)
    ImageDraw.Draw(m).polygon([((x + 2) * K - 0.5, (y + 2) * K - 0.5) for x, y in poly], fill=1)
    return np.asarray(m).astype(bool)


def disk(r):
    g = np.mgrid[-r:r + 1, -r:r + 1]
    return g[0] ** 2 + g[1] ** 2 <= r * r


IN, OUT = raster(shield_poly(INNER, CX, 800)), raster(shield_poly(OUTER, CX, 800))
# The white curve: white pixels inside the shield, split from the big white area at its two thin joins
# (where it leaves the top of the head and where it meets the bottom tip).
W = ~coloured & ndimage.binary_dilation(IN, iterations=3)
joins = np.zeros_like(W)
for x0, x1, y0, y1 in [(380, 500, 700, 740), (548, 580, 180, 196)]:
    joins[int((y0 + 2) * K):int((y1 + 2) * K), int((x0 + 2) * K):int((x1 + 2) * K)] = True
lab, n = ndimage.label(W & ~joins)
sizes = ndimage.sum(W, lab, range(1, n + 1))
CURVE = lab == np.argsort(sizes)[::-1][1] + 1
CURVE = ndimage.binary_dilation(CURVE, iterations=1) | (ndimage.binary_dilation(CURVE, structure=disk(int(10 * K))) & joins & W)
CURVE &= ndimage.binary_erosion(OUT, iterations=int(8 * K))
# The profile: coloured pixels inside the shield. Thin slivers along the top and right edges come from the
# picture's blur and are removed; low on the left, where the hair runs into the border, nothing is removed.
# The figure is then pushed out under the border so its edge there is hidden.
FIG = coloured & IN
opened = ndimage.binary_opening(FIG, structure=disk(int(OPEN * K)))
yy, xx = np.mgrid[0:Hh, 0:Ww]
FIG = np.where(((yy / K - 2) > 430) & ((xx / K - 2) < CX), FIG, opened)
FIG |= ndimage.binary_dilation(FIG, structure=disk(int(22 * K))) & ~IN & OUT
MONO = ((OUT & ~IN) | FIG) & ~CURVE


def rdp(p, eps):
    if len(p) < 3: return p
    s, e = p[0], p[-1]; d = e - s; n_ = np.hypot(*d); v = p - s
    dist = np.abs(d[0] * v[:, 1] - d[1] * v[:, 0]) / n_ if n_ > 0 else np.hypot(v[:, 0], v[:, 1])
    i = np.argmax(dist)
    if dist[i] > eps: return np.vstack([rdp(p[:i + 1], eps)[:-1], rdp(p[i:], eps)])
    return np.vstack([s, e])


def loops(mask, eps):
    f = ndimage.gaussian_filter(mask.astype(float), 1.2)
    for L in contourpy.contour_generator(z=f).lines(0.5):
        L = (L + 0.5) / K - 2
        if len(L) >= 30: yield rdp(np.vstack([L, L[:1]]), eps)[:-1]


# ---- 3. write the SVGs in a 100 x 112 box ----
op = shield_poly(OUTER, CX, 800)
x0, x1, y0, y1 = op[:, 0].min(), op[:, 0].max(), op[:, 1].min(), op[:, 1].max()
S = min(100 / (x1 - x0), 112 / (y1 - y0))
TX, TY = 50 - S * (x0 + x1) / 2, 56 - S * (y0 + y1) / 2
P = lambda x, y: f"{x * S + TX:.2f},{y * S + TY:.2f}"


def smooth_d(pts):
    """Closed polyline -> cubic path through the points, sharp where it turns more than 55 degrees."""
    n_ = len(pts)
    def turn(i):
        v1, v2 = pts[i] - pts[i - 1], pts[(i + 1) % n_] - pts[i]
        return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.hypot(*v1) * np.hypot(*v2) + 1e-9), -1, 1)))
    tan = [None if turn(i) > 55 else (pts[(i + 1) % n_] - pts[i - 1]) / 2 for i in range(n_)]
    d = "M" + P(*pts[0])
    for i in range(n_):
        j = (i + 1) % n_; step = pts[j] - pts[i]
        t0 = tan[i] if tan[i] is not None else step; t1 = tan[j] if tan[j] is not None else step
        d += " C" + P(*(pts[i] + t0 / 3)) + " " + P(*(pts[j] - t1 / 3)) + " " + P(*pts[j])
    return d + "Z"


def shield_d(p):
    _, yp, w, yk, yt, a1, b1, c2x, c2y = p; cx = CX
    return (f"M{P(cx, yp)} L{P(cx + w, yk)} C{P(cx + w + a1, yk + b1)} {P(cx + c2x, yt - c2y)} {P(cx, yt)} "
            f"C{P(cx - c2x, yt - c2y)} {P(cx - w - a1, yk + b1)} {P(cx - w, yk)} Z")


poly_d = lambda pts: "M" + " L".join(P(*q) for q in pts) + "Z"
stops = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in STOPS)
gx1, gy1 = P(*GRAD[:2]).split(","); gx2, gy2 = P(*GRAD[2:]).split(",")
fig_d = " ".join(smooth_d(L) for L in loops(FIG, EPS))
curve_d = " ".join(smooth_d(L) for L in loops(CURVE, EPS))
mono_d = " ".join(poly_d(L) for L in loops(MONO, 0.5))
open(os.path.join(HERE, "shealert_logo.svg"), "w").write(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 112">
  <!-- SheAlert logo, rebuilt from shealert_logo_reference.png by trace_logo.py. -->
  <defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{gx1}" y1="{gy1}" x2="{gx2}" y2="{gy2}">{stops}</linearGradient></defs>
  <path id="shield" fill="url(#g)" d="{shield_d(OUTER)}"/>
  <path id="inside" fill="#fff" d="{shield_d(INNER)}"/>
  <path id="profile" fill="url(#g)" fill-rule="evenodd" d="{fig_d}"/>
  <path id="curve" fill="#fff" d="{curve_d}"/>
</svg>
''')
open(os.path.join(HERE, "shealert_mark_mono.svg"), "w").write(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 112"><path id="mark" fill="#2A1E5C" fill-rule="evenodd" d="{mono_d}"/></svg>\n')
print("wrote shealert_logo.svg and shealert_mark_mono.svg")
