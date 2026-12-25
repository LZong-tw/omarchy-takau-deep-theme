#!/usr/bin/env python3
"""Kaohsiung "Manhattan" from the Shoushan Lovers' Observatory -- animated wallpaper,
drawn entirely by code (no photo pixels).

Usage (python = /home/lzong/.cache/takau-deep/venv/bin/python):
  render.py still  OUT.png [phase]     one 2560x1600 frame (8 bit, dithered)
  render.py sheet  OUTDIR              full still, half size, crops of the key areas
  render.py loop   OUTDIR              8 phases contact sheet + difference images
  render.py video  OUT.mp4 [nframes] [crf]   2560x1600 24 fps 16 s HEVC Main10 loop

Projection: cylindrical, x piecewise linear in bearing 62..176 deg seen from the
lookout (22.62542 N 120.27422 E, eye 68 m), 85 Sky Tower at 0.585 of the width.
The vertical scale is 42 px/deg (about 1.7x the horizontal one) and every building
is drawn with its real proportions at that scale: the city lies far and low, the
horizon at half height, with the harbour channel opening to the right of 85.

The static scene is rasterised once with numpy/OpenCV at 2x (silhouette masks +
an emission canvas, strictly back to front).  Each frame then adds the moving
parts on the CPU: drifting cloud deck, harbour ripples and reflection streaks,
ships on a conveyor, cars on the avenue, the Ferris wheel, and a per-light gain
(twinkle, windows switching, aviation beacons, Port Terminal crown hue) looked
up from a code map.  Everything is a function of phase = frame/384 with whole
numbers of cycles, so the loop is exact.  Deterministic (fixed seeds).
"""
import os, sys, subprocess, time, math
import numpy as np
import cv2

cv2.setNumThreads(3)
W, H = 2560, 1600
HOR = 800.0
FPS, SECONDS = 24, 16
NFRAMES = FPS * SECONDS
SS = 2
SEED = 8500
EYE = 68.0
PXDEG = 42.0
KM = 2400.0                     # px per metre at 1 m (57.3 * PXDEG: same scale up and down)
f32 = np.float32


def lin(hexs):
    c = np.array([int(hexs[i:i + 2], 16) for i in (1, 3, 5)], f32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(f32)


ABYSS = lin('#06141c')
DARK = lin('#04101a')
HORC = lin('#0c2430')
TEAL = lin('#0d3440')
CYAN = lin('#4fd6d2')
AMBER = lin('#f2b35e')
CORAL = lin('#f27a5e')
BLUE = lin('#5aa9e0')
WARMW = np.array([1.0, 0.78, 0.50], f32)
COOLW = np.array([0.55, 0.90, 0.95], f32)
GOLD = np.array([1.0, 0.62, 0.20], f32)
RED = CORAL * np.array([1.0, 0.55, 0.55], f32)
SIL = ABYSS * 0.42
FACE = np.array([0.0045, 0.0125, 0.0175], f32)
ROOF = np.array([0.0080, 0.0200, 0.0260], f32)
EG = 6.0


BX_B = [62.0, 118.9, 135.0, 151.0, 176.0]
BX_X = [0.0, 0.585 * W, 0.72 * W, 0.84 * W, 1.0 * W]


def bx(bearing):
    return float(np.interp(bearing, BX_B, BX_X))


X85 = bx(118.9)


def ybase(D):
    return HOR + PXDEG * math.degrees(math.atan(EYE / D))


def dist_of_y(y):
    return EYE / math.tan(math.radians(max(y - HOR, 0.5) / PXDEG))


def mscale(D):
    """px per metre for an object at distance D (same horizontally and vertically)."""
    return KM / D


# harbour: far waterline, near quay line, seaward edge of Cijin (x in px)
YTOP_P = np.array([(1610, 863), (1749, 855), (1845, 836), (2000, 827), (2150, 818), (2300, 846), (2440, 866), (2590, 880)], f32)
YBOT_P = np.array([(1610, 892), (1749, 906), (1845, 922), (2000, 946), (2150, 968), (2350, 990), (2590, 1000)], f32)
CT_P = np.array([(2150, 813), (2300, 826), (2440, 838), (2590, 846)], f32)
XW0 = 1610.0
XVP = 2150.0                    # the channel recedes towards the 2nd harbour entrance here
XSEA = 2178.0                   # open sea from here to the right
WB0, WB1 = 770, 900             # rows kept for the mirrored far shore


def ytop(x):
    return np.interp(x, YTOP_P[:, 0], YTOP_P[:, 1])


def ybot(x):
    return np.interp(x, YBOT_P[:, 0], YBOT_P[:, 1])


def ctop(x):
    return np.interp(x, CT_P[:, 0], CT_P[:, 1])


AV_FAR = (X85 - 170.0, 897.0)
AV_NEAR = (X85 - 290.0, 1262.0)


def av_x(y):
    return AV_FAR[0] + (AV_NEAR[0] - AV_FAR[0]) * (y - AV_FAR[1]) / (AV_NEAR[1] - AV_FAR[1])


def av_hw(y):
    return 6.0 * mscale(dist_of_y(y)) + 0.8


AV_END = 1190.0                 # the hill hides the avenue below this row


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vnoise(rng, w, h, cx, cy):
    g = rng.random((cy + 3, cx + 3)).astype(f32)
    big = cv2.resize(g, (w + 2 * (w // cx + 1), h + 2 * (h // cy + 1)), interpolation=cv2.INTER_CUBIC)
    oy, ox = h // cy + 1, w // cx + 1
    return big[oy:oy + h, ox:ox + w]


def fbm1(rng, n, cells, octs=5, gain=0.5):
    out = np.zeros(n, f32)
    a, tot = 1.0, 0.0
    for o in range(octs):
        c = cells * 2 ** o
        g = rng.random(c + 3).astype(f32)
        xs = np.linspace(1, c + 1, n)
        i = np.floor(xs).astype(int)
        f = xs - i
        f = f * f * (3 - 2 * f)
        out += a * (g[i] * (1 - f) + g[i + 1] * f)
        tot += a
        a *= gain
    return out / tot


def sky_rgb(X, Y):
    t = np.clip((HOR - Y) / HOR, 0, 1)
    zen = DARK * 0.72
    k = np.exp(-t * 3.0)
    col = zen[None, None, :] + (HORC * 1.05 - zen)[None, None, :] * k[..., None]
    gx = 1.0 * np.exp(-((X - 1380.0) / 640.0) ** 2) + 0.75 * np.exp(-((X - 2050.0) / 380.0) ** 2) + 0.25
    g = gx * np.exp(-t * 6.5)
    col = col + g[..., None] * (AMBER * 0.012 + TEAL * 0.36 + BLUE * 0.030)[None, None, :]
    g2 = gx * np.exp(-t * 24.0)
    col = col + g2[..., None] * (AMBER * 0.066)[None, None, :]
    return col.astype(f32)


# ----------------------------------------------------------------------------
# the static bake
# ----------------------------------------------------------------------------
class Bake:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.M = np.zeros((H * SS, W * SS), np.uint8)
        self.E = np.zeros((H * SS, W * SS, 3), np.uint16)
        self.code = np.zeros((H, W), np.uint8)
        X = (np.arange(W, dtype=f32) + 0.5)[None, :]
        Y = (np.arange(H, dtype=f32) + 0.5)[:, None]
        self.C = np.empty((H, W, 3), f32)
        self.C[:int(HOR)] = sky_rgb(X, Y[:int(HOR)])
        self.C[int(HOR):] = sky_rgb(X, np.array([[HOR - 1.0]], f32))
        self.hazecol = sky_rgb(X, np.array([[HOR - 6.0]], f32))[0] * 0.9
        self.Cf = np.zeros((H, W, 3), f32)
        self.Af = np.zeros((H, W), f32)
        self.Asil = np.zeros((H, W), f32)
        self.fg = False
        self.road = np.zeros((H, W), f32)
        self.q = []
        self.d0, self.d1 = H, 0
        self.dyn = dict(beacons=[])
        # light codes -------------------------------------------------------
        r = np.random.default_rng(SEED + 7)
        self.tw_n = r.integers(1, 4, 256).astype(f32)
        self.tw_phi = r.random(256).astype(f32)
        self.tw_amp = r.uniform(0.05, 0.085, 256).astype(f32)
        self.tw_amp[151:181] = r.uniform(0.07, 0.11, 30)
        self.tw_n[151:181] = r.integers(2, 5, 30)
        # both 2 s fades of a switching window start and end inside the loop
        self.sw_t = np.stack([r.uniform(0.03, 0.42, 256), r.uniform(0.50, 0.85, 256)], 1).astype(f32)
        self.next_beacon = 221

    # --- code helpers ---------------------------------------------------------
    def tw(self, p=0.35):
        r = self.rng
        u = r.random()
        if u < p:
            return int(r.integers(1, 151))
        if u < p + 0.022:
            return int(r.integers(181, 221))
        return 0

    def shim(self):
        return int(self.rng.integers(151, 181))

    def beacon(self):
        c = self.next_beacon
        self.next_beacon = 221 + (self.next_beacon - 221 + 7) % 30
        return c

    # --- mask drawing (immediate) -------------------------------------------
    def _dirty(self, y0, y1):
        self.d0 = min(self.d0, int(math.floor(y0)) - 2)
        self.d1 = max(self.d1, int(math.ceil(y1)) + 2)

    @staticmethod
    def _pt(x, y):
        return (int(round((x * SS - 0.5) * 16)), int(round((y * SS - 0.5) * 16)))

    def mrect(self, x0, x1, y0, y1):
        a, b = int(round(x0 * SS)), int(round(x1 * SS))
        c, d = int(round(y0 * SS)), int(round(y1 * SS))
        if b <= a:
            b = a + 1
        if d <= c:
            d = c + 1
        self.M[max(c, 0):max(d, 0), max(a, 0):max(b, 0)] = 255
        self._dirty(y0, y1)

    def mpoly(self, pts):
        a = np.array([self._pt(x, y) for x, y in pts], np.int32)
        cv2.fillPoly(self.M, [a], 255, lineType=cv2.LINE_AA, shift=4)
        ys = [p[1] for p in pts]
        self._dirty(min(ys), max(ys))

    def mline(self, a, b, t):
        cv2.line(self.M, self._pt(*a), self._pt(*b), 255, thickness=max(1, int(round(t * SS))),
                 lineType=cv2.LINE_AA, shift=4)
        self._dirty(min(a[1], b[1]) - t, max(a[1], b[1]) + t)

    def mcirc(self, x, y, r):
        cv2.circle(self.M, self._pt(x, y), int(round(r * SS * 16)), 255, -1, cv2.LINE_AA, shift=4)
        self._dirty(y - r, y + r)

    # --- emission drawing (deferred until the layer's mask has occluded) -----
    @staticmethod
    def ecol(c, i):
        v = np.clip(np.asarray(c, f32) * i / EG, 0, 1) * 65535
        return (float(v[0]), float(v[1]), float(v[2]))

    def _setcode(self, x0, x1, y0, y1, c):
        self.code[max(int(math.floor(y0)), 0):int(math.ceil(y1)), max(int(math.floor(x0)), 0):int(math.ceil(x1))] = c

    def _win(self, x0, x1, y0, y1, col, code):
        a, b = int(round(x0 * SS)), int(round(x1 * SS))
        c, d = int(round(y0 * SS)), int(round(y1 * SS))
        if b <= a:
            b = a + 1
        if d <= c:
            d = c + 1
        if a < 0 or c < 0:
            return
        self.E[c:d, a:b] = col
        self._setcode(x0, x1, y0, y1, code)

    def win(self, x0, x1, y0, y1, c, i, code=0):
        self.q.append((self._win, (x0, x1, y0, y1, self.ecol(c, i), code)))

    def _grad(self, x0, x1, y0, y1, c, i0, i1):
        a, b = max(int(round(x0 * SS)), 0), min(int(round(x1 * SS)), W * SS)
        cc, d = max(int(round(y0 * SS)), 0), min(int(round(y1 * SS)), H * SS)
        if b <= a or d <= cc:
            return
        g = np.linspace(i0, i1, d - cc, dtype=f32)[:, None, None] * (np.asarray(c, f32) / EG * 65535)[None, None, :]
        sl = self.E[cc:d, a:b]
        sl[:] = np.minimum(sl.astype(np.float32) + g, 65535).astype(np.uint16)

    def grad(self, x0, x1, y0, y1, c, i0, i1):
        self.q.append((self._grad, (x0, x1, y0, y1, c, i0, i1)))

    def _lamp(self, x, y, r, col, code):
        cv2.circle(self.E, self._pt(x, y), int(round(r * SS * 16)), col, -1, cv2.LINE_AA, shift=4)
        if code:
            self._setcode(x - r - 0.5, x + r + 0.5, y - r - 0.5, y + r + 0.5, code)

    def lamp(self, x, y, r, c, i, code=0):
        self.q.append((self._lamp, (x, y, r, self.ecol(c, i), code)))

    def halo(self, x, y, r, c, i, code=0):
        """a lamp with a wider faint disc under it (both carry the code)."""
        self.lamp(x, y, r * 2.6, c, i * 0.10, code)
        self.lamp(x, y, r, c, i, code)

    def _epoly(self, pts, col, code):
        a = np.array([self._pt(x, y) for x, y in pts], np.int32)
        cv2.fillPoly(self.E, [a], col, lineType=cv2.LINE_AA, shift=4)
        if code:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            self._setcode(min(xs), max(xs), min(ys), max(ys), code)

    def epoly(self, pts, c, i, code=0):
        self.q.append((self._epoly, (pts, self.ecol(c, i), code)))

    def _eline(self, a, b, t, col, code):
        cv2.line(self.E, self._pt(*a), self._pt(*b), col, thickness=max(1, int(round(t * SS))),
                 lineType=cv2.LINE_AA, shift=4)
        if code:
            self._setcode(min(a[0], b[0]) - t, max(a[0], b[0]) + t, min(a[1], b[1]) - t, max(a[1], b[1]) + t, code)

    def eline(self, a, b, t, c, i, code=0):
        self.q.append((self._eline, (a, b, t, self.ecol(c, i), code)))

    def _ecirc(self, x, y, r, col):
        cv2.circle(self.E, self._pt(x, y), int(round(r * SS * 16)), col, -1, cv2.LINE_AA, shift=4)

    def ecirc(self, x, y, r, c, i):
        self.q.append((self._ecirc, (x, y, r, self.ecol(c, i))))

    # --- layer commit ----------------------------------------------------------
    def commit(self, haze, col=None, sil=1.0):
        y0, y1 = max(self.d0, 0), min(self.d1, H)
        if y1 > y0:
            Ms = self.M[y0 * SS:y1 * SS]
            self.E[y0 * SS:y1 * SS][Ms > 96] = 0
            m = cv2.resize(Ms, (W, y1 - y0), interpolation=cv2.INTER_AREA).astype(f32) / 255.0
            self.code[y0:y1][m > 0.3] = 0
            self.road[y0:y1] *= (1 - m)
            if col is None:
                c = (SIL * sil)[None, None, :] * (1 - haze) + self.hazecol[None, :, :] * haze
            else:
                c = np.asarray(col, f32)[None, None, :]
            m3 = m[..., None]
            if self.fg:
                self.Cf[y0:y1] = self.Cf[y0:y1] * (1 - m3) + c * m3
                self.Af[y0:y1] += (1 - self.Af[y0:y1]) * m
            else:
                self.C[y0:y1] += (c - self.C[y0:y1]) * m3
            self.Asil[y0:y1] += (1 - self.Asil[y0:y1]) * m
            Ms[:] = 0
        for fn, a in self.q:
            fn(*a)
        self.q = []
        self.d0, self.d1 = H, 0

    # ---------------------------------------------------------------------------
    # buildings
    # ---------------------------------------------------------------------------
    def windows(self, x0, x1, ytop_, yb, s, base, p, dim, near_clip=None, style=0, glass=None):
        rng = self.rng
        fp = 3.2 * s
        bp = rng.uniform(2.8, 3.9) * s
        if fp < 2.0:
            fp, bp, tiny = 2.0, max(bp, 2.0), True
        else:
            tiny = False
        nf = int((yb - ytop_ - 0.3 * fp) / fp)
        nb = int((x1 - x0 - 0.3 * bp) / bp)
        if nf <= 0 or nb <= 0:
            return
        xo = x0 + (x1 - x0 - nb * bp) / 2
        m = rng.random((nf, nb)) < p
        if style == 1 and nf > 4:                       # a few fully lit floors (offices, hotels)
            for _ in range(int(rng.integers(1, 3))):
                m[rng.integers(0, nf)] |= rng.random(nb) < 0.8
        stair = int(rng.integers(0, nb)) if (nb >= 3 and rng.random() < 0.45) else -1
        ww, wh = (bp * 0.56, fp * 0.46) if not tiny else (1.0, 1.0)
        big = ww >= 7.0
        for f in range(nf):
            wy = ytop_ + 0.3 * fp + f * fp
            if near_clip is not None and wy > near_clip:
                break
            for b in range(nb):
                if b == stair:
                    if rng.random() < 0.8:
                        wx = xo + b * bp + bp * 0.36
                        self.win(wx, wx + max(bp * 0.26, 0.8), wy, wy + wh, COOLW, 0.35 * dim, 0)
                    continue
                wx = xo + b * bp + bp * 0.22
                if not m[f, b]:
                    if glass is not None and not tiny and ww >= 2.2:
                        self.win(wx, wx + ww, wy, wy + wh, glass[0], glass[1] * (1.9 if rng.random() < 0.12 else 1.0))
                    continue
                it = rng.uniform(0.25, 1.0) ** 1.5 * dim * (0.75 if tiny else 1.0)
                c = base if rng.random() < 0.8 else (WARMW if rng.random() < 0.6 else COOLW)
                cd = self.tw(0.30)
                if big:
                    g = max(1.0, ww * 0.08)
                    self.win(wx, wx + ww / 2 - g / 2, wy, wy + wh, c, it, cd)
                    self.win(wx + ww / 2 + g / 2, wx + ww, wy, wy + wh, c, it * rng.uniform(0.6, 1.0), cd)
                else:
                    self.win(wx, wx + ww, wy, wy + wh, c, it, cd)

    def building(self, x0, w, yb, fl, D, haze, kind='res', crown=None, lit=1.0, wide_roof=True):
        """generic block seen slightly from above: face, roof strip, rooftop clutter, windows."""
        rng = self.rng
        s = mscale(D)
        h = fl * 3.2 * s + rng.uniform(0.3, 1.6) * s
        x1 = x0 + w
        if x1 > X85 - 215 and x0 < X85 + 70 and D < 2990:       # keep the Music Center and the legs of 85 in view
            cap = 886.0 if D < 2040 else 808.0
            if D >= 2040 and x1 > X85 - 40 and x0 < X85 + 40:      # the opening between the legs of 85
                cap = 828.0
            if yb - h < cap:
                h = max(yb - cap - rng.uniform(0, 8), 2 * 3.2 * s)
                fl = int(h / (3.2 * s))
        if x1 > 1612 and x0 < 1716 and D < 3000:              # keep the Exhibition Center roof in view
            cap = 868.0 + rng.uniform(0, 10)
            if yb - h < cap:
                h = max(yb - cap, 1.2 * 3.2 * s)
                fl = max(1, int(h / (3.2 * s)))
        if kind == 'near' and x0 > XW0 - 30:               # low Hamasen blocks: keep the harbour in view
            xm = min(x0 + w / 2, W - 1)
            band = float(ybot(xm) - ytop(xm))
            cap = float(ybot(xm)) - (rng.uniform(2, 0.10 * band) if rng.random() < 0.93 else rng.uniform(0.15, 0.30) * band)
            if yb - h < cap:
                h = max(yb - cap, 1.2 * 3.2 * s)
                fl = max(1, int(h / (3.2 * s)))
        top = yb - h
        dep = math.atan(EYE / D)
        rd = min(rng.uniform(9, 15) * s * math.sin(dep) * 1.6, w * 0.5)
        self.mrect(x0, x1, top - rd, yb + 3)
        nbx = int(rng.integers(0, 3)) if w > 6 else 0
        boxes = []
        for _ in range(nbx):
            bw = rng.uniform(2.2, 4.5) * s
            bh = rng.uniform(1.8, 3.4) * s
            bxx = rng.uniform(x0, max(x0 + 0.1, x1 - bw))
            self.mrect(bxx, bxx + bw, top - rd - bh, top - rd * 0.5)
            boxes.append((bxx, bw, bh))
        setback = None
        if fl >= 20:
            r = rng.random()
            if r < 0.45:
                ins = w * rng.uniform(0.12, 0.24)
                sh = rng.uniform(2, 6) * 3.2 * s
                self.mrect(x0 + ins, x1 - ins, top - sh, top)
                setback = (x0 + ins, x1 - ins, top - sh)
                if rng.random() < 0.5:
                    self.mline(((x0 + x1) / 2, top - sh), ((x0 + x1) / 2, top - sh - rng.uniform(5, 16) * s), max(0.5, 0.35 * s))
            elif r < 0.7:
                self.mline((x0 + w * rng.uniform(0.3, 0.7), top), (x0 + w * rng.uniform(0.3, 0.7), top - rng.uniform(6, 18) * s), max(0.5, 0.3 * s))
        tin = None
        if fl <= 6 and s > 1.8 and rng.random() < 0.40:           # tin-roof penthouse, as on every Taiwanese rooftop
            ta, tb = x0 + w * rng.uniform(0.0, 0.25), x1 - w * rng.uniform(0.0, 0.25)
            thh = rng.uniform(2.0, 3.0) * s
            sl = rng.uniform(-0.5, 0.5) * s
            tin = [(ta, top - rd * 0.6), (ta, top - rd - thh - sl), (tb, top - rd - thh + sl), (tb, top - rd * 0.6)]
            self.mpoly(tin)
        vis = 1.0 - 0.55 * haze
        nearf = 0.30 + 0.70 * float(sstep(450.0, 1700.0, D))
        amb = rng.uniform(0.50, 1.25) * vis * nearf      # the nearest blocks stay dark
        fcol = FACE + AMBER * 0.0045 * rng.random() ** 2.5 + (TEAL * 0.05 if rng.random() < 0.25 else 0)
        if s > 1.6 and rng.random() < 0.14:                  # a wall lit by a sodium street lamp
            fcol = FACE * 0.8 + AMBER * rng.uniform(0.008, 0.018)
        self.win(x0, x1, top, yb + 3, fcol, amb)
        if rd > 0.7:
            self.win(x0, x1, top - rd, top, ROOF, rng.uniform(0.6, 1.6) * vis * nearf)
        if tin:
            self.epoly(tin, ROOF * 0.6 + CORAL * 0.004 * rng.random(), rng.uniform(0.9, 1.9) * vis * nearf)
            self.win(tin[0][0], tin[3][0], top - rd * 0.6 - 1.2 * s, top - rd * 0.6, FACE, amb * 0.5)
        for (bxx, bw, bh) in boxes:
            self.win(bxx, bxx + bw, top - rd - bh, top - rd * 0.5, FACE, amb * 1.25)
            if s > 2.5 and rng.random() < 0.3:      # stainless water tank catching a street lamp
                self.win(bxx + bw * 0.3, bxx + bw * 0.6, top - rd - bh, top - rd - bh + max(1.0, bh * 0.25), COOLW, 0.08)
        if setback:
            self.win(setback[0], setback[1], setback[2], top, FACE, amb * 0.9)
        side = rng.random()
        if side < 0.55 and w > 5:
            sw = w * rng.uniform(0.22, 0.42)
            if side < 0.28:
                self.win(x0, x0 + sw, top, yb + 3, fcol, amb * 0.45)
            else:
                self.win(x1 - sw, x1, top, yb + 3, fcol, amb * 0.45)
        gh = min(h, 11.0 * s)
        self.grad(x0, x1, yb - gh, yb + 3, AMBER, 0.0, rng.uniform(0.010, 0.034) * vis)
        r = rng.random()
        base = AMBER if r < 0.55 else (WARMW if r < 0.83 else COOLW)
        if fl >= 16 and rng.random() < 0.5:
            base = COOLW if rng.random() < 0.6 else WARMW
        p = rng.choice([0.03, 0.08, 0.16, 0.30], p=[0.28, 0.36, 0.26, 0.10]) * lit * (0.55 if s > 4.0 else (0.8 if s > 2.4 else (1.1 if s > 1.5 else 1.0)))
        glass = (fcol, amb * rng.choice([0.38, 0.55, 1.45]))
        dim = (0.55 + 0.45 * vis) * (1.0 if s > 1.2 else 0.8)
        self.windows(x0 + 0.5 * s, x1 - 0.5 * s, top + 0.3 * s, yb + 2, s, base, p, dim, style=1 if fl >= 12 and rng.random() < 0.4 else 0, glass=glass)
        if fl >= 20:
            r = rng.random()
            if r < 0.16 or crown == 'gold':
                cc = GOLD if (crown == 'gold' or rng.random() < 0.6) else COOLW
                ct = top if not setback else setback[2]
                xa, xb = (x0, x1) if not setback else (setback[0], setback[1])
                self.win(xa, xb, ct, ct + max(1.0, 1.2 * s), cc, 0.42 * vis)
                self.grad(xa, xb, ct, ct + 5 * 3.2 * s, cc, 0.05 * vis, 0.0)
            if fl >= 28:
                ct = (top if not setback else setback[2]) - 1.2
                self.halo((x0 + x1) / 2, ct, max(0.6, 0.45 * s), RED, 2.2, self.beacon())
        elif kind != 'port' and s > 1.3 and rng.random() < 0.07:
            sc = [CORAL, CYAN, BLUE, COOLW][int(rng.integers(0, 4))]
            sy = yb - rng.uniform(3, 7) * s
            if rng.random() < 0.5:
                self.win(x0 + w * 0.15, x0 + w * 0.75, sy, sy + max(1.0, 0.9 * s), sc, 0.55 * vis, self.tw(0.5))
            else:
                sx = x0 + w * rng.uniform(0.1, 0.8)
                self.win(sx, sx + max(1.0, 0.8 * s), sy - 5 * s, sy, sc, 0.5 * vis, self.tw(0.5))
        return top

    def floors(self, x, D, zone):
        rng = self.rng
        r = rng.random()
        if zone == 'down':
            # a sea of 5-15 storey blocks with scattered towers, denser around Hi-Lai and 85
            env = 0.72 + 0.30 * math.exp(-((x - (X85 - 350)) / 230) ** 2) + 0.34 * math.exp(-((x - (X85 - 30)) / 200) ** 2) \
                + 0.12 * math.exp(-((x - 420) / 300) ** 2)
            env *= 1.0 if D < 6000 else 0.8
            if r < 0.06:
                return 0
            if r < 0.60:
                f = rng.integers(5, 13)
            elif r < 0.85:
                f = rng.integers(13, 22)
            elif r < 0.96:
                f = rng.integers(22, 32)
            else:
                f = rng.integers(32, 42)
            return max(3, int(f * min(env, 1.1)))
        if zone == 'yan':
            if r < 0.09:
                return 0
            if r < 0.70:
                return int(rng.integers(3, 7))
            if r < 0.94:
                return int(rng.integers(6, 11))
            return int(rng.integers(12, 17))
        if zone == 'near':
            if D < 540:                     # under the canopy line: a few roofs between the trees
                return 0 if r < 0.70 else int(rng.integers(2, 4))
            if D < 760:
                if r < 0.22:
                    return 0
                if r < 0.90:
                    return int(rng.integers(2, 5))
                return int(rng.integers(4, 7))
            if r < 0.12:
                return 0
            if r < 0.84:
                return int(rng.integers(2, 6))
            if r < 0.975:
                return int(rng.integers(5, 9))
            return int(rng.integers(9, 13))
        if zone == 'port':
            if r < 0.34:
                return 0
            if r < 0.90:
                return int(rng.integers(2, 4))
            return int(rng.integers(4, 7))
        if zone == 'cijin':
            if r < 0.45:
                return 0
            if r < 0.96:
                return int(rng.integers(2, 4))
            return int(rng.integers(4, 6))
        return 0

    def zone(self, x, yb, D):
        if x < XW0:
            return 'down' if D >= 1900 else ('yan' if D >= 1150 else 'near')
        if yb <= ytop(x) - 1:
            if x < bx(131.0):
                return 'down'
            if x < XVP:
                return 'port'
            if yb >= ctop(x):
                return 'cijin'
            return 'port' if x < XSEA else None
        if yb >= ybot(x) + 2:
            return 'yan' if D >= 1150 else 'near'
        return None

    RIMC = TEAL * 0.46 + HORC * 0.26 + CYAN * 0.006 + AMBER * 0.010

    def trees(self, tr, haze, rim=1.0, sil=0.60):
        """tree crowns (x, y, R): domes of leaf discs, dark, with a rim of city light on the upper leaves."""
        rng = self.rng
        if not tr:
            return
        leaves = []
        for (x, y, Rr) in tr:
            for _ in range(max(5, int(Rr * 1.7))):
                an = rng.uniform(0, 2 * math.pi)
                rr = Rr * rng.random() ** 0.6
                lx, ly = x + rr * math.cos(an) * 1.2, y + rr * math.sin(an) * 0.75
                r = max(0.8, Rr * rng.uniform(0.26, 0.48))
                self.mcirc(lx, ly, r)
                leaves.append((lx, ly, r, max(0.0, -math.sin(an)) * (rr / Rr)))
        self.commit(haze * 0.7, sil=sil)
        for (lx, ly, r, e) in leaves:
            if e > 0.22 and rng.random() < 0.75:
                an = rng.uniform(math.pi * 1.15, math.pi * 1.85)
                self.ecirc(lx + r * 0.8 * math.cos(an), ly + r * 0.8 * math.sin(an), max(0.5, r * 0.20), self.RIMC,
                           rim * e * rng.uniform(0.4, 1.4))
        self.commit(0)

    def row_trees(self, D, yb0, ybn, haze):
        """street and courtyard trees between the low blocks, denser towards the hill."""
        rng = self.rng
        s = mscale(D)
        dens = 0.45 + 1.1 * float(sstep(1500.0, 560.0, D))
        tr = []
        x = rng.uniform(0, 60)
        while x < W:
            y = yb0 + rng.uniform(0.3, 1.0) * (ybn - yb0)
            z = self.zone(x, y, D)
            on_av = AV_FAR[1] < y < AV_NEAR[1] and abs(x - av_x(y)) < av_hw(y) * 1.05
            if z in ('near', 'yan') and not on_av:
                for _ in range(int(rng.integers(1, 3 + int(3 * dens)))):
                    Rr = rng.uniform(2.2, 5.2) * s
                    tr.append((x + rng.uniform(-6, 6) * s, y - Rr * 0.5 + rng.uniform(-1, 1) * s, Rr))
            x += rng.uniform(9, 34) * s / dens
        self.trees(tr, haze)

    def city_row(self, D, Dn):
        rng = self.rng
        s = mscale(D)
        yb0 = ybase(D)
        ybn = ybase(Dn)
        haze = 0.78 * (1 - math.exp(-D / 4300.0))
        # ground between this row and the next one
        xs = np.arange(-8, W + 16, 8.0)
        seg = []
        for xx in xs:
            z = self.zone(xx, yb0, D)
            if z is not None:
                seg.append(xx)
            if (z is None or xx == xs[-1]) and seg:
                self.mrect(seg[0] - 4, seg[-1] + 4, yb0 - 1, ybn + 2)
                seg = []
        in_av = AV_FAR[1] - 4 <= yb0 <= AV_NEAR[1]
        x = -rng.uniform(0, 30) * s
        lamps = []
        while x < W + 10:
            wm = rng.uniform(9, 24)
            yb = yb0 + rng.uniform(-0.25, 0.35) * (ybn - yb0)
            z = self.zone(x + wm * s / 2, yb, D)
            if z is None:
                x += 14
                continue
            fl = self.floors(x, D, z)
            if fl >= 14:
                wm = rng.uniform(17, 32)
            elif fl <= 5 and z in ('near', 'yan', 'cijin'):
                wm = rng.uniform(4.6, 11.0)
            elif z in ('near', 'yan'):
                wm = rng.uniform(10, 22)
            if z == 'port' and fl < 8:
                wm = rng.uniform(24, 80)
            w = wm * s
            z2 = self.zone(x + w, yb, D)
            if z2 is None or fl == 0:
                x += w * rng.uniform(0.25, 0.7)
                continue
            if in_av:
                ax, ah = av_x(yb), av_hw(yb)
                pk = (ax - ah - 8 * s) if 930 < yb < 1110 else (ax - ah)       # park left of the avenue
                if x + w > pk and x < ax + ah:
                    x = ax + ah + rng.uniform(0, 1.0) * s
                    continue
            self.building(x, w, yb, fl, D, haze, kind=z, lit=1.0)
            if z == 'port' and rng.random() < 0.5:
                lamps.append((x + w * rng.random(), yb - fl * 3.2 * s - rng.uniform(1, 5) * s, 1))
            x += w + (rng.uniform(0.0, 1.4) * s if rng.random() < 0.82 else rng.uniform(3, 9) * s)
        # street lamps in front of the row (mostly hidden by the next one)
        x = rng.uniform(0, 20)
        while x < W:
            z = self.zone(x, yb0 + 1, D)
            if z is not None:
                yy = yb0 + rng.uniform(0.2, 0.9) * (ybn - yb0) + 1
                lamps.append((x, yy, 2 if z in ('port', 'cijin') else 0))
            x += rng.uniform(11, 26) * max(s, 0.55) * (0.6 if D > 2500 and x > XW0 else 1.0)
        self.commit(haze)
        if D < 1700:
            self.row_trees(D, yb0, ybn, haze)
        for (lx, ly, t) in lamps:
            if t == 0:
                c = AMBER if rng.random() < 0.85 else COOLW
                self.halo(lx, ly, max(0.5, 0.30 * s), c, rng.uniform(1.0, 2.6), self.tw(0.5))
            elif t == 1:
                self.halo(lx, ly, max(0.55, 0.5 * s), AMBER, rng.uniform(1.6, 3.4), self.shim())
            else:
                c = AMBER if rng.random() < 0.8 else (COOLW if rng.random() < 0.7 else CYAN)
                self.halo(lx, ly, max(0.5, 0.42 * s), c, rng.uniform(1.2, 3.0), self.shim())
        if in_av:
            self.avenue(yb0, ybn)
        self.commit(haze)

    def avenue(self, y0, y1):
        """road surface, trees of the park, two rows of street lights between rows y0..y1."""
        rng = self.rng
        y0 = max(y0, AV_FAR[1])
        if y1 <= y0:
            return
        pts = [(av_x(y0) - av_hw(y0), y0 - 1), (av_x(y0) + av_hw(y0), y0 - 1),
               (av_x(y1) + av_hw(y1), y1 + 2), (av_x(y1) - av_hw(y1), y1 + 2)]
        self.mpoly(pts)
        self.commit(0.08)
        rm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(rm, [np.array([(int(x * 16), int(y * 16)) for x, y in pts], np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
        np.maximum(self.road, rm.astype(f32) / 255.0, out=self.road)
        f = sstep(905, 1010, (y0 + y1) / 2)
        lc = (COOLW * 0.55 + AMBER * 0.45) * (1 - f) + AMBER * f
        self.epoly(pts, lc, 0.024)
        hw0, hw1 = av_hw(y0), av_hw(y1)
        self.epoly([(av_x(y0) - hw0 * 0.45, y0 - 1), (av_x(y0) + hw0 * 0.45, y0 - 1),
                    (av_x(y1) + hw1 * 0.45, y1 + 2), (av_x(y1) - hw1 * 0.45, y1 + 2)], lc, 0.038)
        self.commit(0.08)
        # street lights of this stretch (sodium, every fifth one white), then the canopy that half hides them
        D0 = dist_of_y(AV_FAR[1]) - 20
        k0 = max(0, int(math.ceil((D0 - dist_of_y(y0)) / 34.0)))
        k = k0
        while True:
            D = D0 - 34.0 * k
            if D < 300:
                break
            y = ybase(D)
            if y >= y1 or y > AV_END:
                break
            sl = mscale(D)
            for j, sg in enumerate((-1, 1)):
                kk = 2 * k + j
                c = COOLW * 0.8 + AMBER * 0.2 if kk % 5 == 2 else AMBER
                self.halo(av_x(y) + sg * av_hw(y) * 0.86, y - 3.0 * sl, max(0.6, min(0.20 * sl, 1.25)), c, 2.3, int(1 + (kk * 13) % 150))
            k += 1
        self.commit(0)
        s = mscale(dist_of_y((y0 + y1) / 2))
        park = 930 < y0 < 1110
        tr = []
        for sg in (-1, 1):
            n = int(rng.integers(2, 5)) + (4 if (park and sg < 0) else 0)
            for _ in range(n):
                ty = rng.uniform(y0, y1)
                off = av_hw(ty) * rng.uniform(1.0, 1.55) + (rng.uniform(0, 7) * s if (park and sg < 0) else 0)
                Rr = rng.uniform(2.4, 4.4) * s
                tr.append((av_x(ty) + sg * off, ty - Rr * 0.6, Rr))
        self.trees(tr, 0.30, rim=1.6, sil=1.5)
        if park:
            xa = av_x(y0) - av_hw(y0) - 9 * s
            for _ in range(4):
                tx = rng.uniform(xa, av_x(y0) - av_hw(y0) * 1.3)
                self.halo(tx, rng.uniform(y0, y1), max(0.6, 0.3 * s), AMBER if rng.random() < 0.8 else COOLW, 1.3, self.tw(0.5))
        self.commit(0.08)

    # ---------------------------------------------------------------------------
    # landmarks
    # ---------------------------------------------------------------------------
    def tower85(self):
        """85 Sky Tower seen from Shoushan (WNW, a little oblique), drawn 1.15x as the hero: two leg
        blocks with the tall opening between them and the lit sky bridge across its top, wings ending
        in scalloped, edge-lit shoulders, the shaft, a stepped gold crown and the needle.  The far
        (right) wing is narrower, lower and dimmer."""
        rng = self.rng
        cx, yg = X85, ybase(3000.0)
        RH = 1.15 * 347.5 * mscale(3000.0)

        def Y(f):
            return yg - f * RH
        yr, ytip = Y(1.0), Y(1.088)
        hwS, hwL, hwR, g = 0.080 * RH, 0.160 * RH, 0.142 * RH, 0.040 * RH
        fv, fsl, fsr, fc = 0.360, 0.545, 0.525, 0.972

        def wing(xs_, xo, f):
            """top edge from the shaft side xs_ to the outer corner xo: sagging, with up-turned ends."""
            pts = []
            for i in range(13):
                u = i / 12.0
                lift = 0.006 * RH * (2 * u - 1) ** 2 + 0.008 * RH * u ** 2
                pts.append((xs_ + (xo - xs_) * u, Y(f) - lift))
            return pts
        wl = wing(cx - hwS + 1, cx - hwL, fsl)
        wr = wing(cx + hwS - 1, cx + hwR, fsr)
        self.mpoly([(cx - hwS + 1, yg)] + wl + [(cx - hwL - 2, yg)])
        self.mpoly([(cx + hwS - 1, yg)] + wr + [(cx + hwR + 2, yg)])
        self.mrect(cx - hwS, cx + hwS, Y(fc), Y(fv))
        self.mrect(cx - hwS, cx - g, Y(fv) - 1, yg)
        self.mrect(cx + g, cx + hwS, Y(fv) - 1, yg)
        steps = ((fc, 0.988, 0.064), (0.988, 1.0, 0.046))
        for (f0, f1, hw) in steps:
            self.mrect(cx - hw * RH, cx + hw * RH, Y(f1), Y(f0) + 0.5)
        pyr = [(cx - 0.034 * RH, yr + 0.5), (cx + 0.034 * RH, yr + 0.5), (cx + 0.024 * RH, Y(1.016)), (cx - 0.024 * RH, Y(1.016))]   # low lit cap
        self.mpoly(pyr)
        self.mrect(cx - 1.2, cx + 1.2, Y(1.028), Y(1.015))
        self.mline((cx, Y(1.027)), (cx, ytip), 0.9)
        self.commit(0.10, sil=0.75)
        self.dyn['t85'] = (cx, yg, yr, ytip, hwL)
        # facade: faint vertical ribs, the near (left) wing and the shaft catch more light
        p = 3.4
        for i in range(int((hwL + hwR) / p)):
            xx = cx - hwL + 1.0 + i * p
            dx = xx + 0.7 - cx
            if abs(dx) < hwS - 1:
                y0, y1, ii = Y(fc) + 2, (Y(fv) - 2 if abs(dx) < g + 1 else yg), 1.35
            elif dx < 0:
                y0, y1, ii = Y(fsl) + 3, yg, 1.10
            else:
                y0, y1, ii = Y(fsr) + 3, yg, 0.60
            self.win(xx, xx + 1.5, y0, y1, FACE, ii)
        # the opening: city glow seen through it, lit reveals, and the sky bridge
        self.grad(cx - g, cx + g, Y(fv), yg, HORC * 0.8 + AMBER * 0.25, 0.030, 0.085)
        self.win(cx - g - 1.6, cx - g, Y(fv), yg, ROOF, 2.6)
        self.win(cx + g, cx + g + 1.2, Y(fv), yg, ROOF, 1.4)
        self.win(cx - g - 1.6, cx + g + 1.2, Y(fv) - 1.6, Y(fv), WARMW, 0.60)
        self.win(cx - g * 1.7, cx + g * 1.7, Y(fv + 0.016) - 1.0, Y(fv + 0.016), AMBER, 0.22)
        self.win(cx - g * 1.7, cx + g * 1.7, Y(fv + 0.030) - 1.0, Y(fv + 0.030), AMBER, 0.12)
        # scalloped shoulders traced by edge lights
        EDGE = AMBER * 0.7 + WARMW * 0.3
        for (wp, ii) in ((wl, 0.62), (wr, 0.40)):
            for a, b_ in zip(wp[:-1], wp[1:]):
                self.eline((a[0], a[1] + 0.8), (b_[0], b_[1] + 0.8), 0.7, EDGE, ii)
            self.grad(min(wp[0][0], wp[-1][0]), max(wp[0][0], wp[-1][0]), wp[0][1] + 2, wp[0][1] + 0.07 * RH, EDGE, 0.030 * ii, 0.0)
        self.grad(cx - hwL, cx + hwR, Y(0.26), yg, AMBER, 0.0, 0.020)
        # light strips on the corners and the glazed slot down the middle of the shaft
        STR = WARMW * 0.65 + GOLD * 0.35
        for (xx, wd, a, b_, i0, i1) in ((cx - hwS, 1.5, Y(fc), Y(fsl), 0.34, 0.10), (cx + hwS - 1.5, 1.5, Y(fc), Y(fsr), 0.22, 0.06),
                                        (cx - hwL, 1.4, wl[-1][1] + 3, yg, 0.17, 0.04), (cx + hwR - 1.4, 1.4, wr[-1][1] + 3, yg, 0.10, 0.02)):
            self.grad(xx, xx + wd, a, b_, STR, i0, i1)
        self.grad(cx - 0.020 * RH, cx + 0.020 * RH, Y(fc) + 4, Y(fv + 0.05), CYAN * 0.35 + TEAL, 0.050, 0.008)
        fp = RH / 85.0
        for f in range(2, 84):
            wy = Y(fc) + f * fp
            if wy > yg - 6:
                break
            a, b_ = (cx - hwS, cx + hwS)
            if wy > Y(fsl) + 4:
                a = cx - hwL
            if wy > Y(fsr) + 4:
                b_ = cx + hwR
            for j in range(int((b_ - a - 3) / p)):
                wx = a + 1.1 + j * p
                dx = wx + 0.7 - cx
                if abs(dx) < g + 1.5 and wy > Y(fv) - 3:
                    continue
                pr = 0.030 if abs(dx) < hwS else (0.055 if dx < 0 else 0.035)
                if rng.random() < pr:
                    c = AMBER if rng.random() < 0.6 else (WARMW if rng.random() < 0.5 else COOLW)
                    self.win(wx, wx + 1.4, wy, wy + max(1.0, fp * 0.5), c, rng.uniform(0.25, 0.85) ** 1.4 * (1.0 if dx < hwS else 0.7), self.tw(0.3))
        for (ff, ii) in ((0.70, 0.10), (0.46, 0.09)):
            self.win(cx - hwS + 2, cx + hwS - 2, Y(ff), Y(ff) + 1.0, AMBER, ii)
        # crown: gold-lit setbacks, the pyramid lantern, the needle
        for k, (f0, f1, hw) in enumerate(steps):
            self.grad(cx - hw * RH, cx + hw * RH, Y(f1), Y(f0), GOLD, 0.05 + 0.06 * k, 0.015)
            self.win(cx - hw * RH, cx + hw * RH, Y(f1), Y(f1) + 1.1, WARMW * 0.6 + GOLD * 0.4, 0.36 + 0.12 * k)
        self.epoly(pyr, GOLD, 0.70)
        self.win(cx - 0.034 * RH, cx + 0.034 * RH, yr - 1.0, yr + 0.2, WARMW, 0.9)
        self.win(cx - 0.8, cx + 0.8, Y(1.028), Y(1.015), WARMW, 1.0)
        self.halo(cx, ytip - 0.5, 1.15, RED, 3.2, self.beacon())
        for (xx, yy) in ((cx - hwL + 1.5, wl[-1][1] - 1.5), (cx + hwR - 1.5, wr[-1][1] - 1.5), (cx - hwS + 1.5, Y(fc) - 1.5), (cx + hwS - 1.5, Y(fc) - 1.5)):
            self.halo(xx, yy, 1.0, RED, 2.4, self.beacon())
        self.commit(0)

    def twin(self):
        rng = self.rng
        cx, yg, yt = X85 - 96.0, ybase(3050.0), 612.0
        hw = 28.0
        self.mrect(cx - hw, cx + hw, yt + 10, yg)
        self.mrect(cx - hw + 4, cx + hw - 4, yt + 4, yt + 11)
        self.mrect(cx - hw + 9, cx + hw - 9, yt, yt + 5)
        self.mline((cx - 4, yt), (cx - 4, yt - 12), 0.9)
        self.commit(0.12, sil=0.85)
        p = 3.3
        for i in range(int(2 * hw / p)):
            xx = cx - hw + 1 + i * p
            self.win(xx, xx + 1.5, yt + 11, yg, FACE, 1.6 if i % 4 else 0.9)
        self.win(cx + hw * 0.4, cx + hw, yt + 11, yg, FACE, 0.6)
        self.grad(cx - hw, cx + hw, yt + 10, yt + 70, COOLW, 0.030, 0.0)
        self.grad(cx - hw, cx + hw, yg - 80, yg, AMBER, 0.0, 0.018)
        for f in range(1, 70):
            wy = yt + 13 + f * 3.2
            if wy > yg - 4:
                break
            for b_ in range(int(2 * hw / p) - 1):
                if rng.random() < 0.05:
                    wx = cx - hw + 1 + b_ * p
                    self.win(wx, wx + 1.5, wy, wy + 1.5, COOLW if rng.random() < 0.5 else AMBER, rng.uniform(0.2, 0.8) ** 1.3, self.tw(0.3))
        self.win(cx - hw + 4, cx + hw - 4, yt + 9.6, yt + 10.8, COOLW, 0.45)
        self.win(cx - hw + 9, cx + hw - 9, yt + 3.6, yt + 4.6, AMBER, 0.35)
        self.halo(cx - 4, yt - 13, 0.9, RED, 2.2, self.beacon())
        self.commit(0)

    def hilai(self):
        rng = self.rng
        cx, yg, yt = X85 - 356.0, ybase(2450.0), 640.0
        hw = 30.0
        self.mrect(cx - hw, cx + hw, yt + 8, yg)
        self.mrect(cx - hw - 2.5, cx + hw + 2.5, yt + 4, yt + 9)
        self.mrect(cx - hw + 3, cx + hw - 3, yt, yt + 5)
        self.mrect(cx - 8, cx + 8, yt - 6, yt + 1)
        self.mline((cx, yt - 6), (cx, yt - 16), 0.9)
        self.commit(0.22)
        # the hotel is washed in gold from the top down (kept below the crown of 85)
        self.win(cx - hw, cx + hw, yt + 8, yg, FACE, 1.0)
        p = 4.2
        for i in range(int(2 * hw / p)):
            xx = cx - hw + 1 + i * p
            self.grad(xx, xx + 2.2, yt + 9, yt + 150, GOLD, 0.060 if i % 2 == 0 else 0.028, 0.0)
        self.grad(cx - hw, cx + hw, yt + 8, yt + 36, GOLD, 0.10, 0.0)
        self.win(cx - hw - 2.5, cx + hw + 2.5, yt + 4, yt + 8, GOLD, 0.40)
        self.win(cx - hw + 3, cx + hw - 3, yt, yt + 4, GOLD, 0.34)
        self.win(cx - 8, cx + 8, yt - 6, yt, GOLD, 0.22)
        self.win(cx - hw - 2.5, cx + hw + 2.5, yt + 3.2, yt + 4.2, WARMW, 0.8)
        self.grad(cx - hw, cx + hw, yg - 80, yg, AMBER, 0.0, 0.02)
        for f in range(4, 70):
            wy = yt + 10 + f * 3.3
            if wy > yg - 3:
                break
            for b_ in range(int(2 * hw / p)):
                if rng.random() < 0.09:
                    wx = cx - hw + 1 + b_ * p + 2.5
                    self.win(wx, wx + 1.4, wy, wy + 1.6, WARMW, rng.uniform(0.3, 0.9), self.tw(0.3))
        self.halo(cx, yt - 17, 1.0, RED, 2.4, self.beacon())
        self.commit(0)

    def led_tower(self, x0, w, yt, yg, col, acc):
        rng = self.rng
        self.mrect(x0, x0 + w, yt, yg)
        self.mrect(x0 + w * 0.2, x0 + w * 0.8, yt - 4, yt)
        self.commit(0.2)
        self.win(x0, x0 + w, yt, yg, FACE, 0.9)
        n = int(w / 3.2)
        for i in range(n):
            xx = x0 + 1.0 + i * (w - 2) / n
            self.grad(xx, xx + 1.0, yt + 2, yg, col, 0.17, 0.06)
        self.win(x0, x0 + w, yt, yt + 1.2, acc, 0.5)
        self.win(x0, x0 + 1.0, yt, yg, acc, 0.2)
        for f in range(60):
            wy = yt + 5 + f * 3.4
            if wy > yg - 2:
                break
            if rng.random() < 0.3:
                self.win(x0 + 2, x0 + w - 2, wy, wy + 0.9, col, 0.16, self.tw(0.6))
        self.commit(0)

    def music_center(self):
        """Kaohsiung Music Center at the Love River mouth: the two concave lattice towers that stand in
        front of the legs of 85 in every photo from the hill, and the low reef-like halls beside them."""
        yb_ = ybase(2000.0)
        col, acc = BLUE * 0.55 + COOLW * 0.30, CORAL * 0.85 + BLUE * 0.15

        def tower(cx, yt, wt, wwst, wb, lean):
            hh = yb_ - yt

            def hwf(t):
                return wt * (1 - t) ** 2.0 + wwst + wb * t ** 2.0

            def xc(t):
                return cx + lean * t
            n = 16
            Lp = [(xc(i / n) - hwf(i / n), yt + hh * i / n) for i in range(n + 1)]
            Rp = [(xc(i / n) + hwf(i / n), yt + hh * i / n) for i in range(n + 1)]
            pts = Lp + Rp[::-1]
            self.mpoly(pts)
            self.commit(0.18)
            self.epoly(pts, FACE, 1.5)
            nrow = max(4, int(hh / 6.5))
            for r in range(nrow):
                t0, t1 = r / nrow, (r + 1) / nrow
                y0, y1 = yt + hh * t0, yt + hh * t1
                a0, b0 = xc(t0) - hwf(t0), xc(t0) + hwf(t0)
                a1, b1 = xc(t1) - hwf(t1), xc(t1) + hwf(t1)
                m = max(2, int(round((b0 - a0) / 6.5)))
                fade = 1 - 0.6 * t0
                c, ii = (acc, 0.24) if t0 < 0.38 else (col, 0.25)
                for i in range(m + 1):
                    u0 = a0 + (b0 - a0) * i / m
                    for sg in (-0.5, 0.5):
                        v = (i + sg) / m
                        if v < -0.01 or v > 1.01:
                            continue
                        self.eline((u0, y0), (a1 + (b1 - a1) * v, y1), 0.5, c, ii * fade)
            self.eline(Lp[0], Rp[0], 0.8, acc, 0.4)
            self.commit(0)
        tower(X85 - 58, 770.0, 1.5, 9.5, 20, -7)
        tower(X85 - 112, 812.0, 0.5, 4.0, 17, 3)
        # the low halls
        xa, xb = X85 - 200, X85 - 136
        prof = [(xa + (xb - xa) * i / 11, yb_ - 13 - 4 * math.sin(i * 0.55) - 3 * math.sin(i * 0.21 + 1)) for i in range(12)]
        self.mpoly([(xa, yb_)] + prof + [(xb, yb_)])
        self.commit(0.16)
        for (x, y) in prof:
            self.lamp(x, y + 1.2, 0.7, BLUE, 1.1, self.tw(0.6))
            self.lamp(x + 2.5, y + 5, 0.6, COOLW, 0.5, self.tw(0.6))
        self.commit(0)

    def exhibition(self):
        """Kaohsiung Exhibition Center: a long low wave roof on the far side of the basin."""
        x0, x1 = 1622.0, 1704.0
        yb_ = float(ytop((x0 + x1) / 2)) + 3
        prof = []
        for i in range(0, 26):
            u = i / 25
            prof.append((x0 + u * (x1 - x0), yb_ - 25 + 4.5 * math.sin(u * math.pi * 2.0 + 0.6) - 4 * math.sin(u * math.pi)))
        self.mpoly([(x0, yb_)] + prof + [(x1, yb_)])
        self.commit(0.30)
        for (x, y) in prof:
            self.lamp(x, y + 0.9, 0.65, COOLW, 1.3, 0)
        for r in range(1, 4):
            for i, (x, y) in enumerate(prof):
                if (i + r) % 2 == 0:
                    self.lamp(x, y + 1.5 + r * 4.2, 0.6, COOLW, 0.45, self.tw(0.4))
        self.commit(0)

    def port_terminal(self):
        """Port Cruise Terminal: a slim dark body that flares at the foot, and a two-tier X-braced
        crown outlined in LEDs (cyan <-> amber once per loop)."""
        cx = bx(128.6) + 16
        yb_ = float(ytop(cx)) + 3
        ytb, ym, yc = 789.0, 770.0, 752.0
        body = [(cx - 21, yb_), (cx - 15, yb_ - 24), (cx - 13, ytb), (cx + 13, ytb), (cx + 15, yb_ - 24), (cx + 21, yb_)]
        self.mpoly(body)
        segs = []
        for (ya, yb2, ha, hb) in ((ytb, ym, 14.0, 14.8), (ym, yc, 14.8, 15.6)):
            xa = [cx - ha + 2 * ha * i / 3 for i in range(4)]
            xb = [cx - hb + 2 * hb * i / 3 for i in range(4)]
            for i in range(4):
                segs.append(((xa[i], ya), (xb[i], yb2), 1.0))
            segs.append(((xb[0] - 1, yb2), (xb[3] + 1, yb2), 1.0))
            for i in range(3):
                segs.append(((xa[i], ya), (xb[i + 1], yb2), 0.7))
                segs.append(((xa[i + 1], ya), (xb[i], yb2), 0.7))
        for (a, b_, t) in segs:
            self.mline(a, b_, t)
        self.commit(0.30)
        self.epoly(body, FACE, 1.3)
        CR = 251
        for (a, b_, t) in segs:
            self.eline(a, b_, 0.5, CYAN, 0.95 if t >= 1.0 else 0.62, CR)
        bxs = (int(yc - 3), int(ytb + 1), int(cx - 22), int(cx + 22))
        self.q.append((lambda: self.code.__setitem__((slice(bxs[0], bxs[1]), slice(bxs[2], bxs[3])),
                                                      np.where(self.code[bxs[0]:bxs[1], bxs[2]:bxs[3]] == 0, 0, CR)), ()))
        self.win(cx - 13, cx + 13, ytb, ytb + 1.5, AMBER, 1.3)
        for i in range(5):
            self.win(cx - 10.5 + i * 4.7, cx - 9.0 + i * 4.7, ytb + 7, yb_ - 26, FACE, 1.7)
        self.grad(cx - 20, cx + 20, yb_ - 22, yb_, COOLW, 0.0, 0.05)
        self.commit(0)

    def ferris_base(self):
        cx, cy, r = bx(135.1), 795.0, 11.5
        yb_ = float(ytop(cx))
        self.mrect(cx - 42, cx + 22, 811, yb_ + 2)            # Dream Mall under the wheel
        self.mline((cx - 7, 812), (cx, cy), 0.8)
        self.mline((cx + 7, 812), (cx, cy), 0.8)
        self.commit(0.48)
        self.dyn['ferris'] = (cx, cy, r)
        for i in range(13):
            self.win(cx - 40 + i * 4.8, cx - 38 + i * 4.8, 814, 815.5, COOLW if i % 3 else CYAN, 0.5, self.tw(0.5))
        self.commit(0)

    def crane(self, x0, yb_, s, d, boom_up, dimf=0.6):
        rng = self.rng

        def q(u, v):
            return (x0 + d * u * s, yb_ - v * s)
        t = max(0.5, 0.020 * s)
        segs = []

        def ml(a, b, th):
            self.mline(a, b, th)
            segs.append((a, b))
        gy = 0.56
        for u in (-0.115, 0.115):
            ml(q(u, 0), q(u, gy), t * 1.2)
        ml(q(-0.115, 0.045), q(0.115, 0.045), t)
        ml(q(-0.115, 0.27), q(0.115, 0.27), t)
        ml(q(-0.115, 0.27), q(0.115, gy - 0.02), t * 0.6)
        ml(q(0.115, 0.27), q(-0.115, gy - 0.02), t * 0.6)
        gt = 0.042
        ua, ub = -0.44, 0.15
        ml(q(ua, gy), q(ub, gy), t)
        ml(q(ua, gy + gt), q(ub, gy + gt), t)
        xa, xb = sorted((q(-0.36, 0)[0], q(-0.17, 0)[0]))
        self.mrect(xa, xb, yb_ - (gy + gt + 0.075) * s, yb_ - (gy + gt) * s)
        apex = q(0.09, 1.0)
        ml(q(0.115, gy + gt), apex, t * 0.9)
        ml(q(-0.115, gy + gt), apex, t * 0.8)
        ml(apex, q(ua + 0.02, gy + gt), t * 0.5)
        L = 0.70
        ang = math.radians(78.0 if boom_up else 0.0)
        hx, hy = 0.15, gy + gt * 0.5
        ca, sa = math.cos(ang), math.sin(ang)

        def bq(l, o):
            return q(hx + l * ca - o * sa, hy + l * sa + o * ca)
        ml(bq(0, -gt / 2), bq(L, -gt / 2), t * 0.9)
        ml(bq(0, gt / 2), bq(L, gt * 0.2), t * 0.9)
        for l in (0.36, 0.66):
            ml(apex, bq(l, gt * 0.3), t * 0.5)
        for (a, b) in segs:          # floodlit steel: a thin lit outline
            self.eline(a, b, 0.5, AMBER * 0.6 + WARMW * 0.4, 0.13 * dimf)
        lr = max(0.55, 0.012 * s)
        fl = [q(u, gy - 0.012) for u in (-0.40, -0.28, -0.12, 0.0, 0.12)]
        for u in (-0.115, 0.115):
            fl.append(q(u, 0.28))
            fl.append(q(u, 0.10))
        for l in ((0.2, 0.42, 0.62) if boom_up else (0.12, 0.3, 0.48, 0.64)):
            fl.append(bq(l, -gt * 0.9))
        for (fx, fy) in fl:
            self.lamp(fx, fy, lr, AMBER, rng.uniform(1.2, 3.0) * dimf, self.shim())
        top = bq(L, 0.0) if boom_up else q(0.09, 1.03)
        self.halo(top[0], top[1] - 0.6, 0.8, RED, 2.2, self.beacon())

    def hero_tower(self, x0, w, yt, D, crown=None, yg=None):
        """an explicit tall tower with its top at yt."""
        yb_ = ybase(D) if yg is None else yg
        s = mscale(D)
        fl = max(8, int((yb_ - yt) / (3.2 * s)))
        haze = 0.78 * (1 - math.exp(-D / 4300.0))
        self.building(x0, w, yb_, fl, D, haze, kind='res', crown=crown, lit=0.8)
        self.commit(haze)

    def slab(self, x0, w, yt, yb_, haze=0.11, k=0.66):
        """a near 14-18 storey residential slab with a real window grid (k: px scale)."""
        rng = self.rng
        bp_, fp = 11.5 * k * rng.uniform(0.92, 1.12), 12.4 * k
        self.mrect(x0, x0 + w, yt, yb_)
        self.mrect(x0 - 2, x0 + w + 2, yt - 3, yt + 1)
        for u in (0.18, 0.62):
            self.mrect(x0 + w * u, x0 + w * (u + 0.2), yt - 13 * k, yt)
        self.mline((x0 + w * 0.28, yt - 13 * k), (x0 + w * 0.28, yt - 26 * k), 0.8)
        self.commit(haze)
        amb = rng.uniform(0.9, 1.2)
        self.win(x0, x0 + w, yt, yb_, FACE, amb)
        self.win(x0 - 2, x0 + w + 2, yt - 3, yt + 1, ROOF, 1.2)
        for u in (0.18, 0.62):
            self.win(x0 + w * u, x0 + w * (u + 0.2), yt - 13 * k, yt - 3, FACE, amb * 1.2)
        sw = w * 0.22
        self.win(x0 + w - sw, x0 + w, yt, yb_, FACE, amb * 0.5)
        nb = int((w - sw - 4) / bp_)
        nf = int((yb_ - yt - 4) / fp)
        plit = rng.uniform(0.20, 0.40)
        base = AMBER if rng.random() < 0.6 else WARMW
        stair = nb // 2
        for f in range(nf):
            wy = yt + 4 + f * fp
            self.win(x0 + 2, x0 + w - sw - 2, wy + 7.4 * k, wy + 7.4 * k + 1.0, ROOF, 1.5)       # balcony slab edge
            for b_ in range(nb):
                wx = x0 + 3 + b_ * bp_
                if b_ == stair:
                    self.win(wx + 3 * k, wx + 6 * k, wy + 0.5, wy + 6.5 * k, COOLW, 0.30)
                    continue
                if rng.random() < plit:
                    c = base if rng.random() < 0.75 else (COOLW if rng.random() < 0.5 else WARMW)
                    it = rng.uniform(0.3, 1.0) ** 1.3
                    cd = self.tw(0.3)
                    self.win(wx, wx + 3.6 * k, wy + 0.8 * k, wy + 6.4 * k, c, it, cd)
                    self.win(wx + 4.4 * k, wx + 8.0 * k, wy + 0.8 * k, wy + 6.4 * k, c, it * rng.uniform(0.5, 1.0), cd)
            for j in range(int(sw / (9 * k))):                                     # the side face, dimmer
                if rng.random() < 0.18:
                    wx = x0 + w - sw + 2 + j * 9 * k
                    self.win(wx, wx + 3.4 * k, wy + 1 * k, wy + 6 * k, base, rng.uniform(0.15, 0.5), self.tw(0.3))
        self.halo(x0 + w * 0.28, yt - 26 * k - 1, 0.8, RED, 1.6, self.beacon())
        self.commit(0)

    # ---------------------------------------------------------------------------
    def sea_and_far(self):
        rng = self.rng
        # the open Taiwan Strait beyond Cijin: darker than the sky at the horizon
        self.mpoly([(XVP - 130, HOR + 0.6), (W + 4, HOR + 0.6), (W + 4, 852), (XVP - 130, 852)])
        self.grad(XVP - 130, W, HOR + 0.6, HOR + 16, HORC + AMBER * 0.05, 0.55, 0.0)
        self.commit(0, col=self.hazecol[int(0.9 * W)] * 0.50)
        # the far land beyond the 2nd harbour entrance, tapering into the sea
        self.mpoly([(XVP - 330, 816), (XVP - 250, 808.5), (XVP - 120, 805.5), (XVP - 20, 803.6), (XVP + 70, 802.4), (XSEA + 110, 801.0), (XSEA + 190, 800.6),
                    (XSEA + 110, 802.2), (XVP + 70, 805.5), (XVP - 20, 811.0), (XVP - 120, 816)])
        self.commit(0.50)
        # Cijin: a low dark strip across the harbour, its windbreak trees a soft ragged line
        xs = np.arange(XVP - 16, W + 14, 5.0)
        bump = fbm1(rng, len(xs), 14, 3, 0.6)
        top = [(float(x), float(ctop(x)) - 1.0 - 6.5 * float(b) * min(1.0, (x - XVP + 16) / 150.0)) for x, b in zip(xs, bump)]
        self.mpoly(top + [(float(x), float(ytop(x)) + 2) for x in xs[::-1]])
        self.commit(0.34, sil=0.8)
        # ships at anchor on the horizon
        self.sea_ships = []
        for x in (2206, 2238, 2276, 2301, 2343, 2384, 2420, 2452):
            x = x + rng.uniform(-7, 7)
            L = rng.uniform(7, 16)
            y = HOR + 0.6 + rng.uniform(0.0, 4.0) * (x - XSEA) / 300.0
            self.mrect(x - L / 2, x + L / 2, y - 1.6, y + 0.6)
            self.mrect(x - L / 2, x - L / 2 + L * 0.22, y - 3.2, y - 1.4)
            self.sea_ships.append((x, y, L))
        self.commit(0.50)
        for (x, y, L) in self.sea_ships:
            self.lamp(x - L / 2 + L * 0.12, y - 3.6, 0.6, COOLW * 0.5 + WARMW * 0.5, 1.9, 0)
            self.lamp(x + L * 0.4, y - 2.2, 0.5, AMBER, 1.1, 0)
            if L > 10:
                self.lamp(x, y - 1.9, 0.5, AMBER, 0.8, self.tw(0.8))
        self.commit(0)

    def cranes(self):
        """the container gantries of the port, small and far along the channel."""
        for k, (x, s, up) in enumerate(((2128, 34, True), (2100, 38, False), (2068, 42, False), (2030, 47, True),
                                         (1988, 52, False), (1944, 57, False), (1898, 62, True))):
            self.crane(float(x), float(ytop(x)) + 1.5, s, -1, up, dimf=0.95)
        self.commit(0.40, sil=0.8)

    def shore_lights(self):
        """lamps along the far waterline (piers, Cijin waterfront): the sources of the reflection streaks."""
        rng = self.rng
        x = XW0 + 6
        while x < W:
            cij = x > XVP + 20
            y = float(ytop(x)) - rng.uniform(1.0, 4.0)
            r = rng.random()
            c = AMBER if r < 0.62 else (COOLW if r < 0.85 else (CYAN if r < 0.93 else CORAL))
            self.halo(x, y, rng.uniform(0.6, 1.0), c, rng.uniform(1.2, 2.8) if cij else rng.uniform(1.6, 4.0), self.shim() if rng.random() < 0.6 else 0)
            x += rng.uniform(12, 36) if cij else rng.uniform(8, 28)
        self.commit(0)

    def water_base(self):
        xs = np.linspace(XW0, W + 8, 60)
        pts = [(x, float(ytop(x))) for x in xs] + [(x, float(ybot(x)) + 6) for x in xs[::-1]]
        self.mpoly(pts)
        y0, y1 = max(self.d0, 0), min(self.d1, H)
        self.wy0, self.wy1 = y0, y1
        self.wmask = cv2.resize(self.M[y0 * SS:y1 * SS], (W, y1 - y0), interpolation=cv2.INTER_AREA).astype(f32) / 255.0
        self.commit(0, col=ABYSS * 0.62 + TEAL * 0.11)

    def near_shore(self):
        rng = self.rng
        # quay edge
        xs = np.linspace(XW0, W + 8, 60)
        pts = [(x, float(ybot(x))) for x in xs] + [(x, float(ybot(x)) + 14) for x in xs[::-1]]
        self.mpoly(pts)
        # KW2 and the Penglai warehouses: long low gabled roofs
        WH = ((1905, 1990), (2008, 2086), (2132, 2236), (2262, 2392), (2412, 2500))
        for (xa, xb) in WH:
            ya, yb_ = float(ybot(xa)), float(ybot(xb))
            self.mpoly([(xa, ya + 6), (xa, ya - 9), (xa + 6, ya - 14), (xb - 6, yb_ - 14), (xb, yb_ - 9), (xb, yb_ + 6)])
        # Dagang Bridge: a thin white-lit span at water level
        bxc = bx(130.6)
        byy = float(ybot(bxc)) - 3
        self.mline((bxc - 30, byy), (bxc + 30, byy), 1.0)
        self.commit(0.10)
        for (xa, xb) in WH:
            ya, yb_ = float(ybot(xa)), float(ybot(xb))
            self.epoly([(xa, ya - 9), (xa + 6, ya - 14), (xb - 6, yb_ - 14), (xb, yb_ - 9)], ROOF, 1.3)
            self.epoly([(xa, ya + 4), (xa, ya - 9), (xb, yb_ - 9), (xb, yb_ + 4)], FACE, 1.4)
            n = int((xb - xa) / 10)
            for i in range(n):
                x = xa + 4 + i * 10
                y = ya + (yb_ - ya) * (x - xa) / (xb - xa)
                if rng.random() < 0.6:
                    self.win(x, x + 3.6, y - 6.5, y - 3, AMBER if rng.random() < 0.8 else COOLW, rng.uniform(0.3, 1.0), self.tw(0.4))
        for i in range(-5, 6):
            self.lamp(bxc + i * 5.5, byy - 1.0 - 3.4 * (1 - (i / 5.5) ** 2), 0.6, COOLW, 1.5, self.tw(0.5))
        self.eline((bxc - 30, byy - 0.6), (bxc + 30, byy - 0.6), 0.5, COOLW, 0.7)
        x = XW0 + 10
        while x < W:
            self.halo(x, float(ybot(x)) - 2.0, 1.0, AMBER if rng.random() < 0.8 else COOLW, rng.uniform(1.5, 3.0), self.tw(0.5))
            x += rng.uniform(22, 46)
        self.commit(0)

    def hill(self):
        """Shoushan slope: tree canopy silhouettes with a faint rim of city light on the leaves."""
        rng = self.rng
        n = W // 4 + 1
        xs = np.linspace(0, W, n)
        prof = 1158 + 30 * (fbm1(rng, n, 6, 5, 0.55) - 0.5) * 2
        prof -= 165 * sstep(0.30 * W, 0.03 * W, xs) ** 1.2
        prof += 16 * sstep(0.62 * W, 1.0 * W, xs)
        prof += 14 * np.exp(-((xs - av_x(1170.0)) / 220) ** 2)
        pts = [(-4, float(prof[0]) + 14)] + [(x, y + 14) for x, y in zip(xs[::3], prof[::3])] + [(W + 4, float(prof[-1]) + 14), (W + 4, H + 4), (-4, H + 4)]
        self.mpoly(pts)
        leaves = []          # (y, x, r, bright)
        # tree crowns: domes built from many small leaf clusters
        x = -40.0
        while x < W + 40:
            R = rng.uniform(26, 64)
            yp = float(np.interp(x, xs, prof))
            cy = yp + R * rng.uniform(0.15, 0.6)
            for _ in range(int(R * 4.0)):
                an = rng.uniform(math.pi, 2 * math.pi)
                rr = R * rng.random() ** 0.45
                lx, ly = x + rr * math.cos(an) * 1.15, cy + rr * math.sin(an) * 0.85
                r = rng.uniform(2.2, 6.0)
                self.mcirc(lx, ly, r)
                edge = (rr / R) ** 3 * max(0.0, -math.sin(an)) ** 0.7
                leaves.append((ly, lx, r, edge))
            x += R * rng.uniform(0.55, 1.25)
        # ragged fill along the profile
        for x in np.arange(-10, W + 10, 2.5):
            yp = float(np.interp(x, xs, prof))
            r = rng.uniform(2, 6)
            ly = yp + rng.uniform(2, 18)
            self.mcirc(x, ly, r)
            leaves.append((ly, x, r, 0.25))
        self.commit(0.0, sil=0.85)
        RIM = TEAL * 0.46 + HORC * 0.26 + CYAN * 0.006 + AMBER * 0.008
        for (y, x, r, e) in leaves:
            if e > 0.12:
                a = 1.15 * e * rng.uniform(0.3, 1.3)
                for _ in range(2):
                    an = rng.uniform(math.pi * 1.1, math.pi * 1.9)
                    self.ecirc(x + r * 0.75 * math.cos(an), y + r * 0.75 * math.sin(an), rng.uniform(0.7, 1.7), RIM, a)
        # crowns further down the slope: only the upper rims catch the light
        for i in range(260):
            x = rng.uniform(-30, W + 30)
            yp = float(np.interp(x, xs, prof))
            dpt = rng.random() ** 1.3
            y = yp + 40 + dpt * (H - yp) * 0.75
            R = rng.uniform(26, 70) * (1 + 0.6 * dpt)
            a = 0.85 * (1 - dpt) ** 2.0 * rng.uniform(0.4, 1.2) * (1.0 - 0.8 * sstep(1400, 1540, y))
            if a < 0.02:
                continue
            for _ in range(int(R * 1.1)):
                an = rng.uniform(math.pi * 1.08, math.pi * 1.92)
                rr = R * rng.uniform(0.80, 1.0)
                e = max(0.0, -math.sin(an)) ** 1.5
                self.ecirc(x + rr * math.cos(an) * 1.15, y + rr * math.sin(an) * 0.8 + rng.uniform(-3, 3), rng.uniform(0.7, 1.6), RIM, a * e * rng.uniform(0.3, 1.0))
        self.commit(0)

    def stars(self):
        rng = self.rng
        for i in range(34):
            x = rng.uniform(0.07 * W, 0.93 * W)
            y = rng.uniform(70, 300)
            self.lamp(x, y, 0.55, COOLW, rng.uniform(0.05, 0.28) ** 1.2, int(rng.integers(1, 151)))
        self.commit(0)

    # ---------------------------------------------------------------------------
    def build(self):
        t0 = time.time()
        rng = self.rng
        self.stars()
        self.sea_and_far()
        Ds = [12500.0]
        while Ds[-1] > 400:
            Ds.append(Ds[-1] * (0.90 if Ds[-1] > 5200 else 0.925))
        specials = [
            (5200, self.cranes),
            (4700, self.ferris_base),
            (3400, lambda: self.hero_tower(150, 30, 744, 3400, 'gold')),
            (3350, lambda: self.hero_tower(905, 28, 708, 3350)),
            (3300, lambda: self.hero_tower(318, 27, 718, 3300)),
            (3250, lambda: self.hero_tower(560, 28, 702, 3250)),
            (3200, lambda: self.hero_tower(742, 25, 730, 3200)),
            (3150, lambda: self.hero_tower(1012, 26, 740, 3150, 'gold')),
            (3120, lambda: self.hero_tower(1790, 22, 768, 3120)),
            (3100, self.exhibition),
            (3050, self.twin),
            (3000, self.tower85),
            (2900, lambda: self.hero_tower(1586, 24, 744, 2900)),
            (2700, lambda: self.led_tower(X85 - 236, 22, 738, ybase(2700), BLUE, CORAL)),
            (2600, self.port_terminal),
            (2450, self.hilai),
            (2300, lambda: self.hero_tower(X85 - 300, 25, 724, 2300)),
            (2150, lambda: self.hero_tower(820, 24, 752, 2150)),
            (2050, self.music_center),
        ]
        si = 0
        water_done = False
        for k in range(len(Ds) - 1):
            D, Dn = Ds[k], Ds[k + 1]
            while si < len(specials) and specials[si][0] >= D:
                specials[si][1]()
                self.commit(0)
                si += 1
            if D < 2500 and not water_done:
                self.shore_lights()
                self.Ebg = cv2.resize(self.E[WB0 * SS:WB1 * SS], (W, WB1 - WB0), interpolation=cv2.INTER_AREA)
                self.water_base()
                self.fg = True
                self.near_shore()
                water_done = True
            if D < 1010 and not getattr(self, 'slabs_done', False):
                for (x0, w, yt, kk) in ((1418, 50, 868, 0.58), (1512, 58, 850, 0.66), (1642, 62, 846, 0.66), (1762, 50, 890, 0.60)):
                    self.slab(float(x0), w, yt, 972, k=kk)
                self.slabs_done = True
            self.city_row(D, Dn)
        self.hill()
        print('bake geometry %.1fs' % (time.time() - t0), file=sys.stderr)


# ----------------------------------------------------------------------------
# ships (sprites baked once, drawn each frame)
# ----------------------------------------------------------------------------
SPW, SPH, SPS = 104, 40, 6      # sprite canvas in px at scale 1, supersampling
SPWL = 33.0                     # waterline row inside the sprite


def ship_sprite(kind, rng):
    a = np.zeros((SPH * SPS, SPW * SPS), np.uint8)
    e = np.zeros((SPH * SPS, SPW * SPS, 3), f32)

    def P(pts):
        return np.array([(int(x * SPS * 16), int(y * SPS * 16)) for x, y in pts], np.int32)

    def poly(pts):
        cv2.fillPoly(a, [P(pts)], 255, lineType=cv2.LINE_AA, shift=4)

    def lampe(x, y, r, c, i):
        cv2.circle(e, (int(x * SPS * 16), int(y * SPS * 16)), int(r * 1.5 * SPS * 16), tuple(float(v) for v in np.asarray(c) * i), -1, cv2.LINE_AA, shift=4)

    def rim(pts, c, i):
        cv2.polylines(e, [P(pts)], False, tuple(float(v) for v in np.asarray(c) * i), max(1, int(SPS * 0.45)), cv2.LINE_AA, shift=4)

    wl = SPWL
    if kind == 0:       # container feeder, bow to the left
        poly([(4, wl - 7), (8, wl), (98, wl), (99, wl - 8), (20, wl - 8), (12, wl - 7)])
        x = 22.0
        while x < 78:
            t = int(rng.integers(1, 5))
            poly([(x, wl - 8), (x + 5.2, wl - 8), (x + 5.2, wl - 8 - t * 2.3), (x, wl - 8 - t * 2.3)])
            x += 5.6
        poly([(82, wl - 8), (95, wl - 8), (95, wl - 22), (82, wl - 22)])
        poly([(80.5, wl - 22), (96.5, wl - 22), (96.5, wl - 24), (80.5, wl - 24)])
        poly([(90, wl - 24), (93.5, wl - 24), (93.5, wl - 29), (90, wl - 29)])
        poly([(86, wl - 24), (86.8, wl - 24), (86.8, wl - 33), (86, wl - 33)])
        poly([(10, wl - 7), (10.8, wl - 7), (10.8, wl - 16), (10, wl - 16)])
        for r in range(4):
            for c in range(5):
                if rng.random() < 0.55:
                    lampe(84 + c * 2.3, wl - 20.5 + r * 3.0, 0.55, WARMW, rng.uniform(0.8, 2.0))
        lampe(86.4, wl - 33.5, 0.9, COOLW, 5.0)
        lampe(10.4, wl - 16.5, 0.8, COOLW, 3.5)
        lampe(83, wl - 23, 0.75, np.array([0.15, 1.0, 0.45]), 2.6)
        for x in (26, 40, 54, 68, 78):
            lampe(x, wl - 9.2 - 2.3 * 4, 0.6, AMBER, 2.2)
        rim([(4, wl - 7.3), (12, wl - 7.3), (20, wl - 8.3), (99, wl - 8.3)], COOLW * 0.6 + WARMW * 0.4, 0.30)
        rim([(80.5, wl - 24.2), (96.5, wl - 24.2)], WARMW, 0.35)
    elif kind == 1:     # bulk carrier / tanker, bow to the right
        poly([(4, wl - 9), (5, wl), (94, wl), (100, wl - 9), (90, wl - 7), (24, wl - 7)])
        poly([(7, wl - 9), (22, wl - 9), (22, wl - 21), (7, wl - 21)])
        poly([(5.5, wl - 21), (23.5, wl - 21), (23.5, wl - 23), (5.5, wl - 23)])
        poly([(10, wl - 23), (14, wl - 23), (14, wl - 29), (10, wl - 29)])
        poly([(17, wl - 23), (17.8, wl - 23), (17.8, wl - 32), (17, wl - 32)])
        for x in (38, 56, 74):
            poly([(x, wl - 7), (x + 0.9, wl - 7), (x + 0.9, wl - 15), (x, wl - 15)])
            poly([(x, wl - 15), (x + 9, wl - 11.5), (x + 9, wl - 10.8), (x, wl - 14)])
        poly([(92, wl - 8), (92.8, wl - 8), (92.8, wl - 17), (92, wl - 17)])
        for r in range(3):
            for c in range(6):
                if rng.random() < 0.6:
                    lampe(9 + c * 2.3, wl - 19.5 + r * 3.2, 0.55, WARMW, rng.uniform(0.8, 2.0))
        lampe(17.4, wl - 32.5, 0.9, COOLW, 5.0)
        lampe(92.4, wl - 17.5, 0.8, COOLW, 3.5)
        lampe(21, wl - 22, 0.75, CORAL * np.array([1, 0.5, 0.5]), 3.0)
        for x in (38.4, 56.4, 74.4):
            lampe(x, wl - 15.6, 0.6, AMBER, 2.4)
        rim([(4, wl - 9.3), (24, wl - 7.3), (90, wl - 7.3), (100, wl - 9.3)], COOLW * 0.6 + WARMW * 0.4, 0.30)
        rim([(5.5, wl - 23.2), (23.5, wl - 23.2)], WARMW, 0.35)
    return a, e


# ----------------------------------------------------------------------------
# renderer
# ----------------------------------------------------------------------------
class Renderer:
    def __init__(self):
        b = Bake()
        b.build()
        t0 = time.time()
        rng = np.random.default_rng(SEED + 1)
        E1 = cv2.resize(b.E, (W, H), interpolation=cv2.INTER_AREA)
        self.b0, self.b1 = 60, H
        nz = np.nonzero(b.code.any(axis=1))[0]
        self.b0, self.b1 = int(nz.min()), int(nz.max()) + 1
        E1f = E1.astype(f32) * (EG / 65535.0)
        del b.E, b.M, E1
        src = np.maximum(E1f - 0.06, 0)
        bloom = cv2.GaussianBlur(src, (0, 0), 1.3) * 0.45
        bloom += cv2.GaussianBlur(src, (0, 0), 4.0) * 0.10
        sm = cv2.resize(src, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        b3 = cv2.GaussianBlur(sm, (0, 0), 4.5) * 0.12 + cv2.GaussianBlur(sm, (0, 0), 18.0) * 0.13
        bloom += cv2.resize(b3, (W, H), interpolation=cv2.INTER_CUBIC)
        Yc = (np.arange(H, dtype=f32) + 0.5)[:, None]
        bloom *= np.clip((Yc - 40.0) / 160.0, 0, 1)[..., None]            # keep the top bar clean
        del src, sm, b3
        # --- water set-up -----------------------------------------------------------
        self.wy0, self.wy1 = b.wy0, b.wy1
        self.wx0 = int(XW0) - 4
        wy0, wy1, wx0 = self.wy0, self.wy1, self.wx0
        ww, wh = W - wx0, wy1 - wy0
        xs = np.arange(wx0, W, dtype=f32) + 0.5
        yt = ytop(xs).astype(f32)
        self.w_yt = yt
        Yw = (np.arange(wy0, wy1, dtype=f32) + 0.5)[:, None]
        Xw = xs[None, :]
        d = np.maximum(Yw - yt[None, :], 0.0)
        self.w_d = d
        # light arriving from just above the far shore, column by column
        Sbg = b.C[WB0:WB1] + b.Ebg.astype(f32) * (EG / 65535.0)
        hh = np.arange(0, 44)
        yy = np.clip(np.floor(yt[None, :] - 1.0 - hh[:, None]).astype(int) - WB0, 0, WB1 - WB0 - 1)
        xx = np.broadcast_to(np.arange(wx0, W)[None, :], yy.shape)
        col = np.maximum(Sbg[yy, xx] - 0.05, 0) * np.exp(-hh / 16.0)[:, None, None].astype(f32)
        L = col.sum(0) / 3.4
        L = cv2.GaussianBlur(L[None], (0, 0), 0.9, sigmaY=0.01)[0]
        self.w_L = np.ascontiguousarray(L, f32)
        self.w_Lwide = cv2.GaussianBlur(L[None], (0, 0), 30.0, sigmaY=0.01)[0]
        self.w_src = Sbg
        del b.Ebg
        z = 50.0 / np.maximum(Yw - (HOR - 6.0), 4.0)
        Xn = (Xw - XVP) / 420.0 * z
        NWV = 14
        lam = 0.16 * (0.006 / 0.16) ** (np.arange(NWV) / (NWV - 1))
        ang = rng.uniform(-1.1, 1.1, NWV)
        kk = 2 * np.pi / lam
        self.w_ph = np.stack([(kk[i] * math.sin(ang[i])) * Xn + (kk[i] * math.cos(ang[i])) * np.broadcast_to(z, Xn.shape)
                              + rng.uniform(0, 6.28) for i in range(NWV)]).astype(f32)
        self.w_cyc = (np.clip(np.round(0.55 / np.sqrt(lam)), 1, 3) * np.where(rng.random(NWV) < 0.75, 1, -1)).astype(f32)
        self.w_amp = (lam ** 0.25).astype(f32)
        self.w_split = 6
        self.w_amp[:6] /= np.sqrt(np.sum(self.w_amp[:6] ** 2) / 2)
        self.w_amp[6:] /= np.sqrt(np.sum(self.w_amp[6:] ** 2) / 2)
        self.w_X = np.broadcast_to(Xw, (wh, ww)).astype(f32)
        self.w_vis = (b.wmask[:, wx0:] * (1 - b.Af[wy0:wy1, wx0:]))[..., None]
        self.w_fall = (np.exp(-d / 30.0) * (1 - np.exp(-d / 1.5)) + 0.010)[..., None].astype(f32)
        self.w_mfall = (0.18 + 0.82 * np.exp(-d / 26.0))[..., None].astype(f32)
        # --- clouds -----------------------------------------------------------------
        self.cl = []
        for (v, cells, wgt, lo, hi) in ((20.0, ((4, 6), (8, 13), (17, 27), (35, 55)), 1.0, 0.50, 0.74),
                                        (12.0, ((3, 4), (6, 9), (13, 19), (27, 39)), 0.7, 0.52, 0.78)):
            dlt = v * SECONDS / 2.0
            cw = W // 2 + int(2 * dlt) + 8
            ch = 400
            s = np.zeros((ch, cw), f32)
            a = 1.0
            for (cx, cy) in cells:
                s += a * vnoise(rng, cw, ch, max(2, int(cx * cw / 1280)), cy)
                a *= 0.5
            s /= 1.875
            self.cl.append((s, dlt, wgt, lo, hi))
        Xc = (np.arange(W, dtype=f32) + 0.5)[None, :]
        t = np.clip((HOR - Yc[:800]) / HOR, 0, 1)
        env = sstep(0.01, 0.16, t) * sstep(0.95, 0.60, t)
        gx = 0.30 + 1.0 * np.exp(-((Xc - 1380.0) / 720.0) ** 2) + 0.7 * np.exp(-((Xc - 2050.0) / 450.0) ** 2)
        cc = (env * (0.55 + 0.45 * np.exp(-t * 2.0)))[..., None] * (TEAL * 0.075)[None, None, :] \
            + (env * gx * np.exp(-t * 3.4))[..., None] * (AMBER * 0.014 + TEAL * 0.10 + BLUE * 0.012)[None, None, :]
        self.cloudcol = (cc * (1 - b.Asil[:800])[..., None]).astype(f32)
        # --- static composite -------------------------------------------------------
        self.BG = b.C
        self.road = b.road
        self.Af = b.Af
        S0 = b.C * (1 - b.Af)[..., None] + b.Cf + bloom + E1f
        del b.Cf, bloom
        # vignette towards the lower corners (multiplies everything)
        Xc2 = (Xc / W - 0.5) * 1.05
        Yv = np.maximum(Yc / H - 0.5, 0.0)
        self.vig = (1.0 - 0.30 * sstep(0.38, 0.84, np.sqrt(Xc2 ** 2 + Yv ** 2))).astype(f32)[..., None]
        self.S0 = S0
        self.E1 = np.ascontiguousarray(E1f[self.b0:self.b1])
        self.code = np.ascontiguousarray(b.code[self.b0:self.b1])
        del E1f
        self.bk = b
        # --- gain table ----------------------------------------------------------------
        self.crown_ratio = (AMBER * 1.0) / np.maximum(CYAN, 1e-3)
        # --- ships -----------------------------------------------------------------------
        srng = np.random.default_rng(SEED + 3)
        self.sprites = [ship_sprite(0, srng), ship_sprite(1, srng)]
        self.hullcol = ABYSS * 1.1 + TEAL * 0.16          # a little lighter than the water, never a black hole
        # cars on the avenue: three conveyors per direction with different spacings
        self.car_sets = [(150.0, 0.13, +1), (230.0, 0.57, +1), (310.0, 0.31, +1), (170.0, 0.71, -1), (250.0, 0.22, -1), (330.0, 0.48, -1)]
        self.av_D0, self.av_D1 = dist_of_y(AV_END), dist_of_y(AV_FAR[1] + 2)
        self.sea_y = HOR + 0.2
        GRN, PRT = np.array([0.15, 1.0, 0.45], f32), CORAL * np.array([1.0, 0.5, 0.5], f32)
        self.navl = [[(86.4, SPWL - 33.5, COOLW, 2.6), (10.4, SPWL - 16.5, COOLW, 1.6), (83.0, SPWL - 23.0, GRN, 1.3), (54.0, SPWL - 18.5, AMBER, 0.9), (30.0, SPWL - 18.5, AMBER, 0.7), (72.0, SPWL - 18.5, AMBER, 0.7), (90.0, SPWL - 14.0, WARMW, 1.0)],
                     [(17.4, SPWL - 32.5, COOLW, 2.6), (92.4, SPWL - 17.5, COOLW, 1.6), (21.0, SPWL - 22.0, PRT, 1.6), (56.4, SPWL - 15.6, AMBER, 0.9), (38.4, SPWL - 15.6, AMBER, 0.7), (74.4, SPWL - 15.6, AMBER, 0.7), (14.0, SPWL - 14.0, WARMW, 1.0)]]
        print('bake post %.1fs' % (time.time() - t0), file=sys.stderr)

    # --- per-frame parts ----------------------------------------------------------------
    def gains(self, ph):
        b = self.bk
        g = np.zeros((256, 3), f32)
        c = np.arange(256)
        tw = b.tw_amp * np.sin(2 * np.pi * (b.tw_n * ph + b.tw_phi))
        g[1:181] = tw[1:181, None]
        T = 2.0 / SECONDS

        def S(t0):
            return sstep(0.0, 1.0, (ph - t0) / T)
        s = S(b.sw_t[:, 0]) - S(b.sw_t[:, 1])
        typeA = (c % 2 == 0)
        sw = np.where(typeA, -s, -1.0 + s)
        g[181:221] = sw[181:221, None]
        bc = 0.25 + 0.75 * (0.5 + 0.5 * np.cos(2 * np.pi * (8 * ph + b.tw_phi))) ** 1.5
        g[221:251] = (bc - 1.0)[221:251, None]
        w = 0.5 - 0.5 * math.cos(2 * np.pi * ph)
        g[251] = (1 - w) + w * self.crown_ratio - 1.0
        return g

    def clouds(self, ph):
        out = None
        for (s, dlt, wgt, lo, hi) in self.cl:
            sh = dlt * ph
            w = ph
            acc = []
            for off in (dlt - sh, 2 * dlt - sh):
                Mx = np.array([[1, 0, -off], [0, 1, 0]], f32)
                acc.append(cv2.warpAffine(s, Mx, (W // 2, 400), flags=cv2.INTER_LINEAR))
            raw = 0.5 + ((1 - w) * (acc[0] - 0.5) + w * (acc[1] - 0.5)) / math.sqrt((1 - w) ** 2 + w ** 2)
            c = sstep(lo, hi, raw) * wgt
            out = c if out is None else out + c
        return cv2.resize(out, (W, 800), interpolation=cv2.INTER_LINEAR)

    def ripple(self, ph):
        lo = np.zeros(self.w_ph.shape[1:], f32)
        hi = np.zeros_like(lo)
        for i in range(len(self.w_cyc)):
            v = np.cos(self.w_ph[i] + f32(2 * np.pi * self.w_cyc[i] * ph)) * self.w_amp[i]
            if i < self.w_split:
                lo += v
            else:
                hi += v
        return lo, hi

    def water(self, ph):
        lo, hi = self.ripple(ph)
        ww = lo.shape[1]
        # long broken streaks under every light of the far shore
        xi = np.clip(np.arange(ww, dtype=f32)[None, :] + 1.0 * lo + 0.25 * hi, 0, ww - 1.001)
        i0 = xi.astype(np.int32)
        fr = (xi - i0)[..., None]
        Ls = self.w_L[i0] * (1 - fr) + self.w_L[i0 + 1] * fr
        dash = cv2.blur(np.clip(0.58 + 0.18 * hi + 0.15 * lo, 0.12, 1.3), (1, 5))[..., None]
        out = Ls * self.w_fall * dash * 0.42
        # the mirrored far shore, wobbling
        my = (self.w_yt[None, :] - 1.5 - 0.42 * self.w_d - (0.8 + 0.022 * self.w_d) * hi) - WB0
        mir = cv2.remap(self.w_src, (self.w_X - 0.5 + 0.8 * lo).astype(f32), np.clip(my, 0, WB1 - WB0 - 1).astype(f32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        out += mir * self.w_mfall * 0.20
        # sheen of the sky glow on the facets
        gl = np.clip(0.22 * lo + 0.14 * hi, -0.5, 1.5)[..., None]
        out += (self.w_Lwide[None, :, :] * 0.022 + TEAL * 0.030) * (0.55 + gl) * (0.35 + 0.65 * np.exp(-self.w_d / 90.0))[..., None]
        return out * np.array([0.84, 0.95, 0.97], f32), (lo, hi)

    def splat(self, F, x, y, sig, col, vis_af=True, mask=None):
        r = int(math.ceil(sig * 3.5)) + 1
        xi, yi = int(math.floor(x)), int(math.floor(y))
        x0, x1, y0, y1 = xi - r, xi + r + 1, yi - r, yi + r + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return
        gx = np.exp(-((np.arange(x0, x1) + 0.5 - x) ** 2) / (2 * sig * sig)).astype(f32)
        gy = np.exp(-((np.arange(y0, y1) + 0.5 - y) ** 2) / (2 * sig * sig)).astype(f32)
        g = gy[:, None] * gx[None, :]
        if mask is not None:
            g = g * mask[y0:y1, x0:x1]
        elif vis_af:
            g = g * (1 - self.Af[y0:y1, x0:x1])
        F[y0:y1, x0:x1] += g[..., None] * np.asarray(col, f32)[None, None, :]

    def lane_mask(self, yl):
        """Columns where the waterline row is open water, softened: 0 where land is in the way."""
        cache = self.__dict__.setdefault('_lane_masks', {})
        if yl not in cache:
            r = int(round(yl)) + 1 - self.wy0
            m = self.bk.wmask[r].astype(f32)
            m = cv2.GaussianBlur(m[None], (0, 0), 6.0, sigmaY=0.01)[0]
            cache[yl] = np.clip((m - 0.35) / 0.5, 0.0, 1.0).astype(f32)
        return cache[yl]

    def draw_ship(self, F, spr, x, y, s, flip, fade, rip, wadd, cm=None):
        """x: centre, y: waterline row, s: scale, cm: per-column visibility (the ship passing behind land)."""
        a8, e = spr
        tw, th = max(4, int(round(SPW * s * 3))), max(3, int(round(SPH * s * 3)))
        a = cv2.resize(a8, (tw, th), interpolation=cv2.INTER_AREA).astype(f32) / 255.0
        em = cv2.resize(e, (tw, th), interpolation=cv2.INTER_AREA)
        if flip:
            a, em = a[:, ::-1], em[:, ::-1]
        # place on a 3x canvas with sub-pixel offset
        px0 = x - SPW * s / 2
        py0 = y - SPWL * s
        ix, iy = int(math.floor(px0)) - 1, int(math.floor(py0)) - 1
        cw, ch = int(math.ceil(SPW * s)) + 4, int(math.ceil(SPH * s)) + 4
        Mx = np.array([[1, 0, (px0 - ix) * 3], [0, 1, (py0 - iy) * 3]], f32)
        a = cv2.warpAffine(np.ascontiguousarray(a), Mx, (cw * 3, ch * 3), flags=cv2.INTER_LINEAR)
        em = cv2.warpAffine(np.ascontiguousarray(em), Mx, (cw * 3, ch * 3), flags=cv2.INTER_LINEAR)
        a = cv2.resize(a, (cw, ch), interpolation=cv2.INTER_AREA) * fade
        em = cv2.resize(em, (cw, ch), interpolation=cv2.INTER_AREA) * (fade * (1.0 + 1.2 * max(0.0, 1.0 - s)))
        em = em + cv2.GaussianBlur(em, (0, 0), 1.4) * 0.7
        x0, y0 = ix, iy
        x1, y1 = x0 + cw, y0 + ch
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        sa = a[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0][..., None]
        se = em[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        if cm is not None:
            sa = sa * cm[None, cx0:cx1, None]
            se = se * cm[None, cx0:cx1, None]
        vis = (1 - self.Af[cy0:cy1, cx0:cx1])[..., None]
        under = self.BG[cy0:cy1, cx0:cx1] + wadd(cy0, cy1, cx0, cx1)
        F[cy0:cy1, cx0:cx1] += (sa * (self.hullcol - under) + se) * vis
        # reflection: the sprite's lights smeared down the water, broken by the ripples
        rh = int(ch * 2.4)
        ry0 = int(math.floor(y)) + 1
        ry1 = min(ry0 + rh, self.wy1)
        if ry1 - ry0 < 3 or cx0 < self.wx0:
            return
        colsum = cv2.GaussianBlur(em[:int(SPWL * s) + 2].sum(0)[None], (0, 0), 2.2, sigmaY=0.01)[0] * 0.05                      # (cw,3)
        hull = a[:int(SPWL * s) + 2].max(0)
        colsum = colsum[cx0 - x0:cx1 - x0]
        hull = hull[cx0 - x0:cx1 - x0]
        lo, hi = rip
        sl = (slice(ry0 - self.wy0, ry1 - self.wy0), slice(cx0 - self.wx0, cx1 - self.wx0))
        dd = (np.arange(ry0, ry1, dtype=f32) - y)[:, None]
        fall = np.exp(-dd / (rh * 0.45))
        dash = np.clip(0.62 + 0.18 * hi[sl] + 0.15 * lo[sl], 0.12, 1.3)
        vis = (self.w_vis[sl])
        if cm is not None:
            colsum = colsum * cm[cx0:cx1, None]
            hull = hull * cm[cx0:cx1]
        refl = colsum[None, :, :] * (fall * dash)[..., None]
        shade = (hull[None, :] * np.exp(-dd / (6.0 * s + 2)) * 0.55)[..., None]
        F[ry0:ry1, cx0:cx1] += (refl - shade * wadd(ry0, ry1, cx0, cx1)) * vis

    def frame(self, phase):
        ph = float(phase % 1.0)
        F = self.S0.copy()
        F[:800] += self.clouds(ph)[..., None] * self.cloudcol
        wy0, wy1, wx0 = self.wy0, self.wy1, self.wx0
        wat, rip = self.water(ph)
        F[wy0:wy1, wx0:] += wat * self.w_vis

        def wadd(y0, y1, x0, x1):
            out = np.zeros((y1 - y0, x1 - x0, 3), f32)
            a0, a1 = max(y0, wy0), min(y1, wy1)
            b0, b1 = max(x0, wx0), min(x1, W)
            if a1 > a0 and b1 > b0:
                out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = wat[a0 - wy0:a1 - wy0, b0 - wx0:b1 - wx0] * self.bk.wmask[a0 - wy0:a1 - wy0, b0:b1][..., None]
            return out
        # ships on the channel. The sprites are seen broadside, so each ship keeps one
        # distance and moves along its own length, across the view: the near lane
        # westbound (bow left), the far lane eastbound (bow right), drawn first. They come in past
        # the right edge and leave behind the land at the left end of the water.
        # Each ship moves one spacing per loop, so the loop is seamless.
        for (yl, dirn, spr, n, off) in ((873.0, +1, 1, 3, 0.60), (905.0, -1, 0, 2, 0.15)):   # far lane first, so the near ships cover it
            s = (yl - 789.4) / 154.6 * 1.12
            cm = self.lane_mask(yl)
            xa, xb = 1540.0, W + SPW * s * 0.6
            for i in range(n):
                u = ((i + off + dirn * ph) / n) % 1.0
                x = xa + u * (xb - xa)
                self.draw_ship(F, self.sprites[spr], x, yl, s, False, 1.0, rip, wadd, cm)
                kk = float(np.clip(1.4 - s, 0.5, 1.0)) * 1.5
                sg = max(0.85, 0.9 * s)
                for (lx, ly, c, ii) in self.navl[spr]:
                    lxx = x + (lx - SPW / 2) * s
                    if 0 <= lxx < W:
                        self.splat(F, lxx, yl + (ly - SPWL) * s, sg, np.asarray(c, f32) * ii * kk * float(cm[int(lxx)]))
                xs_, dr = (x + SPW * s * 0.47, 1.0) if spr == 0 else (x - SPW * s * 0.47, -1.0)
                for j in range(1, 7):
                    wx = xs_ + dr * j * 7.0 * s
                    if 0 <= wx < W:
                        self.splat(F, wx, yl + 0.8, max(0.7, 1.1 * s), COOLW * (0.12 * (1 - j / 7.0)) * float(cm[int(wx)]))
        # one ship under way on the sea horizon
        for i in range(2):
            u = ((i + ph) / 2.0) % 1.0
            x = XSEA + 40.0 + 200.0 * u
            f = math.sin(math.pi * u) ** 2
            self.splat(F, x, self.sea_y - 3.0, 0.8, WARMW * 1.6 * f)
            self.splat(F, x + 6, self.sea_y - 1.6, 0.7, np.array([0.2, 1.0, 0.5], f32) * 0.7 * f)
        # Ferris wheel: the dots advance one spoke spacing per loop
        fx, fy, fr = self.bk.dyn['ferris']
        NSP = 18
        for i in range(NSP):
            an = 2 * np.pi * (i + ph) / NSP
            w = 0.5 + 0.5 * math.cos(2 * np.pi * (i + ph) / 2.0)
            col = CYAN * w + AMBER * (1 - w)
            self.splat(F, fx + fr * math.cos(an), fy + fr * math.sin(an), 0.7, col * 0.95)
            self.splat(F, fx + fr * 0.5 * math.cos(an), fy + fr * 0.5 * math.sin(an), 0.6, col * 0.22)
        # cars on the avenue
        for (sp, off, dirn) in self.car_sets:
            n = int((self.av_D1 - self.av_D0) / sp) + 2
            for i in range(-1, n + 1):
                D = self.av_D0 + ((i + off + dirn * ph) * sp)
                if D > self.av_D1 or D < self.av_D0:
                    continue
                y = ybase(D)
                s = mscale(D)
                f = float(sstep(self.av_D1, self.av_D1 - 180, D) * sstep(self.av_D0, self.av_D0 + 60, D))
                lane = (-0.30 if dirn > 0 else 0.30) * av_hw(y) * (1 + 0.5 * off)
                x = av_x(y) + lane
                if dirn < 0:      # coming towards us: headlights
                    for dx in (-0.8, 0.8):
                        self.splat(F, x + dx * s, y - 0.8 * s, max(0.6, min(0.20 * s, 1.5)), WARMW * 0.95 * f, False, self.road)
                else:             # tail lights
                    for dx in (-0.8, 0.8):
                        self.splat(F, x + dx * s, y - 0.8 * s, max(0.55, min(0.17 * s, 1.3)), RED * 0.85 * f, False, self.road)
        # twinkle, switching windows, beacons, crown hue
        g = self.gains(ph)
        F[self.b0:self.b1] += self.E1 * g[self.code]
        F *= self.vig
        np.maximum(F, 0, out=F)
        c = 1.0 - np.exp(-F)
        return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(f32)

    def close(self):
        pass


# ----------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------
_drng = np.random.default_rng(SEED + 2)
DITH = (_drng.random((H, W, 3), f32) + _drng.random((H, W, 3), f32) - 1.0)
DITHC = (_drng.random((2, H // 2, W // 2), f32) + _drng.random((2, H // 2, W // 2), f32) - 1.0)


def to_png8(rgb):
    return np.clip(np.rint(rgb * 255.0 + DITH * 0.5), 0, 255).astype(np.uint8)


def to_yuv10(rgb):
    """float R'G'B' -> BT.709 limited-range 10-bit 4:2:0 planes, statically dithered."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yv = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - yv) / 1.8556
    cr = (r - yv) / 1.5748
    Y = np.clip(np.rint(64.0 + 876.0 * yv + DITH[..., 0] * 0.5), 64, 940).astype('<u2')
    cb = cb.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    cr = cr.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    U = np.clip(np.rint(512.0 + 896.0 * cb + DITHC[0] * 0.5), 64, 960).astype('<u2')
    V = np.clip(np.rint(512.0 + 896.0 * cr + DITHC[1] * 0.5), 64, 960).astype('<u2')
    return Y.tobytes() + U.tobytes() + V.tobytes()


def save_png(path, rgb8):
    cv2.imwrite(path, cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])


def save_jpg(path, rgb8):
    cv2.imwrite(path, cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])


CROPS = dict(manhattan=(840, 400, 1240, 800), tower=(1238, 430, 520, 470), skyline_left=(60, 560, 1040, 400),
             port=(1560, 700, 1000, 320), harbour=(1840, 740, 720, 320), avenue=(960, 840, 720, 400),
             slabs=(1460, 770, 620, 260), hill=(0, 900, 1100, 700), foreground=(1000, 880, 1300, 420), sky=(700, 0, 1100, 420))


def main():
    mode = sys.argv[1]
    if mode == 'still':
        R = Renderer()
        ph = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        t = time.time()
        f = R.frame(ph)
        print('frame %.2fs' % (time.time() - t), file=sys.stderr)
        save_png(sys.argv[2], to_png8(f))
    elif mode == 'sheet':
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        R = Renderer()
        t = time.time()
        f0 = to_png8(R.frame(0.0))
        print('frame %.2fs' % (time.time() - t), file=sys.stderr)
        save_png(out + '/full.png', f0)
        save_jpg(out + '/half.jpg', cv2.resize(f0, (1280, 800), interpolation=cv2.INTER_AREA))
        for k, (x, y, w, h) in CROPS.items():
            save_png(out + '/crop_%s.png' % k, f0[y:y + h, x:x + w])
        save_png(out + '/zoom_harbour_2x.png', cv2.resize(f0[770:1020, 2060:2560], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        q = cv2.resize(f0[420:900, 1238:1758], (130, 120), interpolation=cv2.INTER_AREA)
        save_png(out + '/tower_quarter.png', q)
        save_png(out + '/tower_quarter_x4.png', cv2.resize(q, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
        save_jpg(out + '/quarter.jpg', cv2.resize(f0, (640, 400), interpolation=cv2.INTER_AREA))
        save_png(out + '/zoom_landmarks_2x.png', cv2.resize(f0[700:960, 1230:1900], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        # the solid silhouette of 85 and its neighbours (for comparing the outline with the photos)
        x, y, w, h = CROPS['tower']
        sil = (255 - np.clip(R.bk.Asil[y:y + h, x:x + w] * 255, 0, 255)).astype(np.uint8)
        cv2.imwrite(out + '/sil_tower.png', cv2.resize(sil, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    elif mode == 'loop':
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        R = Renderer()
        n = 8
        t = time.time()
        fr = [R.frame(i / n) for i in range(n)]
        print('frame time %.2fs' % ((time.time() - t) / n), file=sys.stderr)
        th = [cv2.resize(to_png8(f), (640, 400), interpolation=cv2.INTER_AREA) for f in fr]
        save_jpg(out + '/contact.jpg', np.vstack([np.hstack(th[0:4]), np.hstack(th[4:8])]))
        x, y, w, h = CROPS['harbour']
        save_jpg(out + '/harbour_phases.jpg', np.vstack([to_png8(f)[y:y + h, x:x + w] for f in (fr[0], fr[2], fr[4])]))
        a = R.frame(0.0)
        b = R.frame(1.0 / NFRAMES)
        c = R.frame(1.0 - 1.0 / NFRAMES)
        e = R.frame(1.0 - 1e-6)
        print('max |f1-f0| %.4f   max |f383-f0| %.4f   mean %.5f %.5f   seam max |f(1-1e-6)-f0| %.6f' % (
            np.abs(b - a).max(), np.abs(c - a).max(), np.abs(b - a).mean(), np.abs(c - a).mean(), np.abs(e - a).max()), file=sys.stderr)
        dd = np.abs(b - a).max(2)
        iy, ix = np.unravel_index(dd.argmax(), dd.shape)

        def st(x, y, w, h):
            qq = dd[y:y + h, x:x + w]
            return '%.5f / %.4f' % (qq.mean(), np.percentile(qq, 99.9))
        print('1-frame step: argmax at x=%d y=%d;  mean / p99.9  water %s   city %s   avenue %s' % (
            ix, iy, st(2000, 850, 540, 130), st(300, 820, 900, 250), st(1150, 900, 160, 260)), file=sys.stderr)
        d1 = np.clip(np.abs(b - a) * 30.0, 0, 1)
        save_jpg(out + '/diff_1frame_x30.jpg', cv2.resize((d1 * 255).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_AREA))
    elif mode == 'video':
        out = sys.argv[2]
        nfr = int(sys.argv[3]) if len(sys.argv) > 3 else NFRAMES
        crf = sys.argv[4] if len(sys.argv) > 4 else '8'
        R = Renderer()
        x265 = 'keyint=%d:min-keyint=%d:scenecut=0:open-gop=0:aq-mode=3:aq-strength=1.0:rc-lookahead=4:bframes=3:ref=2:ipratio=1.0:pbratio=1.0:cutree=0:' \
               'pools=3:frame-threads=1:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:log-level=warning' % (NFRAMES, NFRAMES)
        # the colour tags go on the INPUT: given only on the output, ffmpeg converts the
        # untagged raw frames from an assumed matrix to BT.709 and shifts every colour.
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '%dx%d' % (W, H),
               '-r', str(FPS), '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
               '-i', '-', '-an', '-c:v', 'libx265', '-preset', 'medium', '-crf', crf, '-profile:v', 'main10',
               '-pix_fmt', 'yuv420p10le', '-x265-params', x265, '-tag:v', 'hvc1', '-movflags', '+faststart', out]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(nfr):
            p.stdin.write(to_yuv10(R.frame(i / NFRAMES)))
            if i % 24 == 0:
                print('frame %d/%d  %.0fs' % (i, nfr, time.time() - t0), file=sys.stderr, flush=True)
        p.stdin.close()
        rc = p.wait()
        print('ffmpeg rc', rc, 'total %.0fs' % (time.time() - t0), file=sys.stderr)
        sys.exit(rc)


if __name__ == '__main__':
    main()
