#!/usr/bin/env python3
"""Kaixuan overpass at night ("Kaohsiung Manhattan") -- animated wallpaper, drawn entirely by code.

View from the crest of the Zhongshan-Kaixuan overpass (Qianzhen, Kaohsiung) looking
north-west down Zhongshan Rd toward 85 Sky Tower and the Asia New Bay towers.

Usage (python = the Python of a virtual environment with the packages in source/README.md):
  render.py still OUT.png [phase]     one 2560x1600 frame (8 bit, dithered)
  render.py sheet OUTDIR              frame 0, crops, contact sheet, loop/flash checks
  render.py preview OUT.mp4 [step] [div]
  render.py video OUT.mp4 [nframes] [crf]   2560x1600 24 fps HEVC Main10, seamless 16 s loop

Deterministic (fixed seeds).  The static scene is rasterised once with numpy/OpenCV
at 2x and reduced; each frame then adds the moving parts (traffic, aviation lights,
a few windows, drifting haze), all functions of phase = frame / 384 with whole
numbers of cycles, so the loop is exact.
"""
import os, sys, subprocess, time
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

W, H = 2560, 1600
FPS, SECONDS = 24, 16
NFRAMES = FPS * SECONDS
SS = 2
W2, H2 = W * SS, H * SS
SEED = 85
f32 = np.float32

# camera: vanishing point of the road, focal length (hfov ~41 deg), eye height above the deck
VPX, VPY = 1400.0, 900.0
DVX, DVY = 1440.0, 740.0   # where the vanishing point sits in the "design" coordinates the skyline is written in
S_FAR = 1.3                # the skyline is drawn in design coordinates and scaled by this about the vanishing point
F = 3423.0 * S_FAR
EYE = 3.0
XF = False                 # True while the far scene (design coordinates) is being drawn
# road layout (metres, X to the right of the camera, Z ahead)
X_MED = -2.3            # double yellow
X_DW = 1.9              # double white on our side
X_EDGE_R, X_PAR_R = 5.6, 6.6
X_DW_L = -5.85
X_EDGE_L, X_PAR_L = -8.2, -8.75
Z_BRIDGE = 300.0
LAMP_Z = [38.0, 105.0, 160.0, 215.0, 270.0]      # chosen so that no lamp head crosses the shaft of 85
LAMP_H = 8.5


def lin(hexs):
    c = np.array([int(hexs[i:i + 2], 16) for i in (1, 3, 5)], f32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(f32)


ABYSS = lin('#06141c')
DARK = lin('#04101a')
TEAL = lin('#0d3440')
CYAN = lin('#4fd6d2')
AMBER = lin('#f2b35e')
CORAL = lin('#f27a5e')
BLUE = lin('#5aa9e0')
GOLD = lin('#f2e6c8')
WARMW = np.array([1.0, 0.78, 0.50], f32)
COOLW = np.array([0.62, 0.90, 0.95], f32)
LAMPW = lin('#ffe9c4')
RED = np.array([1.0, 0.10, 0.06], f32)
SIL = ABYSS * 0.42
PSCALE = 0.48
MIRY = int(VPY) + 6        # rows above this are what the damp road mirrors
RESI = ((AMBER, 0.52), (WARMW, 0.36), (COOLW, 0.10), (CYAN, 0.02))


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def drop(Z):
    """how far the road surface lies below the crest plane (the ramp descends ahead)."""
    return 1.2 * sstep(18.0, 150.0, Z) + 5.7 * sstep(60.0, 520.0, Z)


def proj(X, Y, Z):
    Z = np.asarray(Z, np.float64)
    return VPX + F * X / Z, VPY + F * (EYE + drop(Z) - Y) / Z


# ----------------------------------------------------------------------------
# vector helpers: coordinates are output pixels (floats), rasterised at SS x
# ----------------------------------------------------------------------------
SH = 4


def fx(x):
    return VPX + S_FAR * (x - DVX) if XF else x


def fy(y):
    return VPY + S_FAR * (y - DVY) if XF else y


def fs():
    return S_FAR if XF else 1.0


def _pt(x, y):
    x, y = fx(x), fy(y)
    return (int(round((x * SS - 0.5) * 16)), int(round((y * SS - 0.5) * 16)))


def poly(img, pts, val=255):
    a = np.array([_pt(x, y) for x, y in pts], np.int32)
    cv2.fillPoly(img, [a], val, lineType=cv2.LINE_AA, shift=SH)


def rect(img, x0, x1, y0, y1, val=255):
    poly(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], val)


def line(img, a, b, t, val=255):
    """line of true width t px (thin lines become quads so they keep sub-pixel weight)."""
    (xa, ya), (xb, yb) = a, b
    dx, dy = xb - xa, yb - ya
    n = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ox, oy = -dy / n * t / 2, dx / n * t / 2
    poly(img, [(xa + ox, ya + oy), (xb + ox, yb + oy), (xb - ox, yb - oy), (xa - ox, ya - oy)], val)


def circle(img, x, y, r, val=255):
    cv2.circle(img, _pt(x, y), max(1, int(round(r * fs() * SS * 16))), val, -1, cv2.LINE_AA, shift=SH)


def ecol(c, i):
    v = np.asarray(c, f32) * i
    return (float(v[0]), float(v[1]), float(v[2]))


def erect(E, x0, x1, y0, y1, c, i):
    a = np.array([_pt(x0, y0), _pt(x1, y0), _pt(x1, y1), _pt(x0, y1)], np.int32)
    cv2.fillPoly(E, [a], ecol(c, i), lineType=cv2.LINE_AA, shift=SH)


def epoly(E, pts, c, i):
    a = np.array([_pt(x, y) for x, y in pts], np.int32)
    cv2.fillPoly(E, [a], ecol(c, i), lineType=cv2.LINE_AA, shift=SH)


def elamp(E, x, y, r, c, i):
    """small round light; below ~0.5 px radius the energy is kept by dimming instead."""
    r = r * fs()
    rr = max(r, 0.45)
    cv2.circle(E, _pt(x, y), max(1, int(round(rr * SS * 16))), ecol(c, i * (r / rr) ** 2), -1, cv2.LINE_AA, shift=SH)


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


def sky_rgb(x, y):
    """x: [1,w], y: [h,1] output px.  linear RGB."""
    t = np.clip((VPY - y) / VPY, 0, 1)
    zen = DARK * 0.80
    hor = lin('#1f4a54')
    k = np.exp(-t * 1.75) * 1.12
    col = zen[None, None, :] + (hor - zen)[None, None, :] * k[..., None]
    g1 = np.exp(-((x - 1250.0) / 760.0) ** 2) * np.exp(-t * 5.5)
    g2 = np.exp(-((x - 1700.0) / 420.0) ** 2) * np.exp(-t * 9.0)
    g3 = np.exp(-((x - 620.0) / 520.0) ** 2) * np.exp(-t * 9.0)
    dome = AMBER * 0.016 + TEAL * 0.42 + CYAN * 0.010
    col = col + (g1 * 1.5 + g2 * 0.7 + g3 * 0.7)[..., None] * dome[None, None, :]
    return col.astype(f32)


# ----------------------------------------------------------------------------
# the static scene
# ----------------------------------------------------------------------------
class Bake:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.C = np.zeros((H2, W2, 3), f32)
        self.E = np.zeros((H2, W2, 3), f32)
        self.HM = np.zeros((H2, W2), np.uint8)      # how much the drifting haze shows in front (255 = far)
        self.ID = np.zeros((H2, W2), np.uint8)
        self.nid = 0
        self.cands = []                             # windows that may switch during the loop
        self.beacons = []
        xs = (np.arange(W2, dtype=f32) + 0.5) / SS
        self.hazecol = sky_rgb(xs[None, :], np.array([[VPY - 88.0]], f32))[0]      # [W2,3]

    def mask(self):
        return np.zeros((H2, W2), np.uint8)

    def flush(self, m, hz, extra=None, hv=1.0, ground=0.30, tint=None, flat=None):
        """paint the silhouette m: its colour sits between SIL and the horizon haze."""
        x, y, w, h = cv2.boundingRect(m)
        self.nid += 1
        if w == 0:
            return self.nid
        sl = (slice(y, y + h), slice(x, x + w))
        a = m[sl].astype(f32) / 255.0
        X = ((np.arange(x, x + w, dtype=f32) + 0.5) / SS)[None, :]
        Y = ((np.arange(y, y + h, dtype=f32) + 0.5) / SS)[:, None]
        if XF:
            X = (X - VPX) / S_FAR + DVX
            Y = (Y - VPY) / S_FAR + DVY
        self._bb = (x, y)
        if flat is not None:
            col = flat(X, Y) if callable(flat) else np.asarray(flat, f32)[None, None, :]
        else:
            hzv = hz + (1 - hz) * ground * np.exp(-np.clip(770.0 - Y, 0, None) / 70.0)
            base = SIL if tint is None else SIL * np.asarray(tint, f32)
            col = base[None, None, :] * (1 - hzv)[..., None] + self.hazecol[None, x:x + w, :] * (0.62 * hzv)[..., None]
            if extra is not None:
                col = col + extra(X, Y) * (1 - 0.7 * hz)
        self.C[sl] += (col - self.C[sl]) * a[..., None]
        self.E[sl] *= (1 - a)[..., None]
        self.HM[sl] = (self.HM[sl] * (1 - a) + 255.0 * hv * a).astype(np.uint8)
        self.ID[sl][a > 0.5] = self.nid
        return self.nid

    # -- window grids ---------------------------------------------------------
    def windows(self, x0, x1, y0, y1, fp, bp, p, dim, bid, pal=None, wf=0.56, hf=0.48, cand=0.0, lit_floor=0.12,
                stair=0.0, runs=0.0):
        rng = self.rng
        nf = int((y1 - y0) / fp)
        nb = int((x1 - x0) / bp)
        if nf <= 0 or nb <= 0:
            return
        if pal is None:
            pal = ((AMBER, 0.50), (WARMW, 0.30), (COOLW, 0.17), (CYAN, 0.03))
        cols = [c for c, _ in pal]
        pr = np.array([q for _, q in pal])
        pr = pr / pr.sum()
        xo = x0 + ((x1 - x0) - nb * bp) / 2
        m = rng.random((nf, nb)) < p * PSCALE * (0.4 + 1.2 * rng.random((nf, 1))) * (0.5 + rng.random((1, nb)))            # some floors busier
        if rng.random() < lit_floor and nf > 4:
            m[rng.integers(0, nf)] |= rng.random(nb) < 0.7
        ci = rng.choice(len(cols), p=pr, size=(nf, nb))
        if runs > 0:                                  # office floors: contiguous lit stretches of one colour
            for f in range(nf):
                if rng.random() < runs:
                    L = int(rng.integers(max(2, nb // 4), nb + 1))
                    s0 = int(rng.integers(0, nb - L + 1))
                    m[f, s0:s0 + L] |= rng.random(L) < 0.8
                    ci[f, s0:s0 + L] = rng.choice(len(cols), p=pr)
        scol = None
        if stair > 0 and nb > 5:
            scol = int(rng.integers(1, nb - 1))
        for f in range(nf):
            for b in range(nb):
                wx = xo + b * bp + bp * (1 - wf) / 2
                wy = y0 + f * fp + fp * (1 - hf) / 2
                r = (wx, wx + bp * wf, wy, wy + fp * hf)
                if scol is not None and b == scol:
                    if rng.random() < stair:
                        erect(self.E, r[0] + bp * 0.1, r[1] - bp * 0.1, r[2], r[3], COOLW, 0.16 * dim)
                    continue
                c = cols[ci[f, b]]
                i = rng.uniform(0.25, 1.0) ** 1.5 * dim
                if cand > 0 and rng.random() < cand:
                    self.cands.append(dict(r=(fx(r[0]), fx(r[1]), fy(r[2]), fy(r[3])), col=c, i=max(i, 0.45 * dim), on=bool(m[f, b]), bid=bid))
                    continue
                if m[f, b]:
                    erect(self.E, *r, c, i)

    # -- generic tower ----------------------------------------------------------
    def tower(self, x0, x1, top, hz, fp=6.0, bp=5.0, p=0.2, dim=0.8, base=790.0, crown='flat', split=None,
              tint=None, pal=None, hv=1.0, cand=0.0, tone=1.0, stair=0.0, m=None, wf=0.56, runs=0.0, pvar=True):
        rng = self.rng
        own = m is None
        if own:
            m = self.mask()
        w = x1 - x0
        rect(m, x0, x1, top, base)
        if crown == 'step':
            ins = w * rng.uniform(0.16, 0.3)
            rect(m, x0 + ins, x1 - ins, top - rng.uniform(5, 11), top)
        elif crown == 'step2':
            rect(m, x0 + w * 0.12, x1 - w * 0.12, top - 6, top)
            rect(m, x0 + w * 0.3, x1 - w * 0.3, top - 13, top)
        elif crown == 'mast':
            xc = x0 + w * rng.uniform(0.3, 0.7)
            rect(m, xc - 5, xc + 5, top - 5, top)
            line(m, (xc, top), (xc, top - rng.uniform(14, 26)), 1.0)
        elif crown == 'gable':
            poly(m, [(x0, top), (x0 + w * 0.5, top - w * 0.28), (x1, top)])
        elif crown == 'tanks':
            for k in range(int(w / 9)):
                if rng.random() < 0.6:
                    tx = x0 + 2 + k * 9
                    rect(m, tx, tx + 5.5, top - rng.uniform(3, 6), top)
        elif crown == 'towers':            # twin stair cores, typical apartment slab
            for u in (0.18, 0.82) if w > 40 else (0.5,):
                rect(m, x0 + w * u - 6, x0 + w * u + 6, top - 9, top)
                poly(m, [(x0 + w * u - 7, top - 9), (x0 + w * u, top - 15), (x0 + w * u + 7, top - 9)])
        sp = x0 + w * split if split is not None else None

        def extra(X, Y):
            bands = 0.5 + 0.5 * np.cos((Y - top) * (2 * np.pi / fp))
            ribs = 0.5 + 0.5 * np.cos((X - x0) * (2 * np.pi / bp))
            side = np.ones_like(X) if sp is None else np.where(X < sp, 1.25, 0.6)
            wash = (0.45 + 0.35 * bands + 0.2 * ribs) * side * tone
            return (wash * 0.040)[..., None] * (TEAL * 1.1 + CYAN * 0.03)[None, None, :] + np.zeros((Y.shape[0], 1, 1), f32)
        if not own:
            return m, extra
        bid = self.flush(m, hz, extra, hv=hv, tint=tint)
        if pvar:
            p = p * float(rng.choice([0.15, 0.45, 1.0, 1.7], p=[0.2, 0.3, 0.3, 0.2]))      # some blocks nearly dark, some busy
        self.windows(x0 + 2, x1 - 2, top + 3, base, fp, bp, p, dim, bid, pal=pal, cand=cand, stair=stair, wf=wf, runs=runs)
        return bid

    # -- landmarks --------------------------------------------------------------
    def sky85(self):
        """85 Sky Tower seen from the south-east, almost side-on (measured against telephoto photos taken from
        the overpass): a slender shaft (visible shaft height about 2.7x its width), the wings only showing as
        narrow steps at 0.54 of the roof height, a dark slot low between the legs, and a small crown: two
        chamfered setbacks, a short lit cap and a needle reaching 1.09x the roof height (378 m / 347.5 m)."""
        cx = 1062.0
        m = self.mask()
        GROUND = 740.0                                   # design horizon = foot of the tower
        RH = 544.0                                       # roof height in design pixels
        Y_R = GROUND - RH                                # 196: roof
        TIP = GROUND - 1.088 * RH                        # 148: needle tip
        Y_SH = GROUND - 0.54 * RH                        # 446: top of the wings
        Y_SLOT = GROUND - 0.37 * RH                      # 539: top of the opening between the legs
        BASE = 800.0
        SW, LW, GW = 46.0, 64.0, 9.0                     # shaft, wing, slot half-widths
        T1, T2, T3 = Y_R - 7.0, Y_R - 13.0, Y_R - 24.0   # setback tops, cap top
        Y_N = Y_R + 30.0                                 # top lit band of the shaft
        Y_CR = Y_R
        for sg in (-1, 1):
            rect(m, cx + sg * SW, cx + sg * LW, Y_SH, BASE)                 # narrow wing step on each side
            rect(m, cx + sg * (LW - 5), cx + sg * LW, Y_SH - 4, Y_SH)       # raised outer corner of the wing
        rect(m, cx - SW, cx + SW, Y_R, BASE)                                # shaft, full width to the roof
        for sg in (-1, 1):                                                  # chamfered top corners
            poly(m, [(cx + sg * SW, Y_R + 6), (cx + sg * (SW - 6), Y_R), (cx + sg * SW, Y_R)], 0)
        rect(m, cx - 0.78 * SW, cx + 0.78 * SW, T1, Y_R + 0.5)              # first setback
        rect(m, cx - 0.56 * SW, cx + 0.56 * SW, T2, T1 + 0.5)               # second setback
        poly(m, [(cx - 0.40 * SW, T2 + 0.5), (cx - 0.30 * SW, T3), (cx + 0.30 * SW, T3), (cx + 0.40 * SW, T2 + 0.5)])  # cap
        rect(m, cx - 3.0, cx + 3.0, T3 - 8, T3 + 0.5)                       # mast base
        line(m, (cx, T3 - 7), (cx, TIP), 1.3)                               # needle
        rect(m, cx - GW, cx + GW, Y_SLOT, BASE + 4, 0)                      # the dark slot between the legs

        def extra(X, Y):
            u = (X - cx) / SW
            ribs = 0.5 + 0.5 * np.cos(u * 2 * np.pi * 6.5)
            bands = 0.5 + 0.5 * np.cos(Y * (2 * np.pi / 6.0))
            side = 0.75 + 0.4 * np.tanh(u * 2.0)
            wash = (0.35 + 0.65 * ribs) * (0.70 + 0.30 * bands) * side
            shaft = (Y < Y_SH)
            panel = ((np.abs(u) < 0.62) & (Y > Y_N + 20) & (Y < Y_SH - 6)).astype(f32)
            cham = (shaft & (np.abs(u) > 0.84)).astype(f32)
            inner = ((np.abs(X - cx) < GW + 5.0) & (Y > Y_SLOT)).astype(f32)
            legs = (Y >= Y_SH).astype(f32)
            wash = wash * (1.0 + 0.45 * panel) * (1.0 - 0.45 * cham) * (1.0 - 0.1 * legs) * (1.0 - 0.55 * inner)
            col = (wash * 0.088)[..., None] * (TEAL * 1.0 + CYAN * 0.05)[None, None, :]
            fl = sstep(0.05, 0.8, u) * sstep(Y_SH, 300.0, Y) * (Y > Y_R) * (Y < Y_SH)
            col = col + (fl * (0.5 + 0.5 * ribs) * 0.020)[..., None] * CYAN[None, None, :]
            cap = sstep(Y_N + 6.0, Y_R, Y) * (Y < Y_N + 6.0) * (Y > T3) * (0.6 + 0.4 * side)
            col = col + (cap * 0.030)[..., None] * (COOLW * 0.5 + GOLD * 0.5)[None, None, :]
            return col
        bid = self.flush(m, 0.26, extra, ground=0.30)
        E = self.E
        offp = ((COOLW, 0.5), (WARMW, 0.3), (AMBER, 0.2))
        # shaft: hotel floors in the middle, sparse higher up
        self.windows(cx - SW + 8, cx + SW - 8, 320, Y_SH - 8, 6.0, 5.2, 0.10, 0.72, bid, lit_floor=0, runs=0.16)
        self.windows(cx - SW + 8, cx + SW - 8, Y_N + 4, 318, 6.0, 5.2, 0.04, 0.55, bid, lit_floor=0, runs=0.07)
        self.windows(cx - SW + 10, cx + SW - 10, Y_R + 6, Y_N - 3, 6.0, 5.2, 0.10, 0.5, bid, pal=offp, lit_floor=0, runs=0.3)
        for sg in (-1, 1):                                                  # legs (offices)
            xa, xb = sorted((cx + sg * (GW + 3), cx + sg * (SW - 3)))
            self.windows(xa, xb, Y_SH + 4, 700, 6.0, 5.2, 0.08, 0.66, bid, pal=offp, lit_floor=0, runs=0.18)
            xa, xb = sorted((cx + sg * (SW + 2), cx + sg * (LW - 2)))
            self.windows(xa, xb, Y_SH + 6, 700, 6.0, 5.0, 0.10, 0.5, bid, pal=offp, lit_floor=0)
        # floodlit crown: gold ledges on the setbacks, a warm cap, the lit mast base
        erect(E, cx - 0.78 * SW, cx + 0.78 * SW, Y_R - 0.6, Y_R + 0.8, GOLD * 0.6 + COOLW * 0.4, 0.55)
        erect(E, cx - 0.76 * SW, cx + 0.76 * SW, T1 + 1.4, Y_R - 0.8, GOLD, 0.12)
        erect(E, cx - 0.56 * SW, cx + 0.56 * SW, T1 - 0.6, T1 + 0.8, GOLD * 0.5 + COOLW * 0.5, 0.50)
        erect(E, cx - 0.54 * SW, cx + 0.54 * SW, T2 + 1.4, T1 - 0.8, GOLD, 0.10)
        epoly(E, [(cx - 0.39 * SW, T2 + 0.2), (cx - 0.30 * SW, T3 + 0.4), (cx + 0.30 * SW, T3 + 0.4), (cx + 0.39 * SW, T2 + 0.2)], GOLD * 0.85 + AMBER * 0.15, 0.40)
        erect(E, cx - 2.6, cx + 2.6, T3 - 7.5, T3, GOLD * 0.7 + COOLW * 0.3, 0.40)
        erect(E, cx - SW, cx + SW, Y_N - 0.2, Y_N + 0.9, COOLW, 0.16)
        for sg in (-1, 1):
            xa, xb = sorted((cx + sg * SW, cx + sg * LW))
            erect(E, xa, xb, Y_SH - 0.3, Y_SH + 0.7, COOLW, 0.13)
        self.beacons.append(dict(x=cx, y=TIP - 0.5, sig=1.4, col=RED, i=2.2, per=4, phi=0.10))
        for sg in (-1, 1):
            self.beacons.append(dict(x=cx + sg * (LW - 3), y=Y_SH - 7, sig=1.15, col=RED, i=1.2, per=4, phi=0.55 + 0.1 * sg))

    def changgu(self):
        m = self.mask()
        x0, x1, top = 872.0, 978.0, 336.0
        cx = (x0 + x1) / 2
        rect(m, x0 + 4, x1 - 4, 348, 800)
        poly(m, [(x0 + 4, 348), (x0 + 13, 328), (x1 - 13, 328), (x1 - 4, 348)])
        rect(m, x0 + 24, x1 - 24, 313, 328)
        poly(m, [(x0 + 24, 313), (x0 + 34, top), (x1 - 34, top), (x1 - 24, 313)])
        rect(m, cx - 4, cx + 4, top - 7, top)
        line(m, (cx, top), (cx, top - 24), 1.1)

        def extra(X, Y):
            u = (X - x0) / (x1 - x0)
            face = np.where(u < 0.22, 1.5, np.where(u > 0.78, 0.45, 0.95))
            ribs = 0.5 + 0.5 * np.cos((X - x0) * (2 * np.pi / 9.3))
            bands = 0.5 + 0.5 * np.cos(Y * (2 * np.pi / 6.2))
            return ((0.3 + 0.5 * ribs + 0.2 * bands) * face * 0.040)[..., None] * (TEAL + BLUE * 0.03)[None, None, :]
        bid = self.flush(m, 0.36, extra)
        self.windows(x0 + 8, x1 - 8, 352, 700, 6.2, 9.3 / 2, 0.055, 0.6, bid, pal=((COOLW, 0.6), (WARMW, 0.25), (AMBER, 0.15)),
                     lit_floor=0.9)
        erect(self.E, x0 + 14, x1 - 14, 328.5, 329.6, COOLW, 0.14)
        self.beacons.append(dict(x=cx, y=top - 25, sig=1.3, col=RED, i=1.7, per=4, phi=0.80))

    def theone(self):
        m = self.mask()
        x0, x1 = 1340.0, 1463.0
        xs = 1394.0                                   # the edge between the two visible faces
        D = 38.0
        poly(m, [(x0, 800), (x0, 266 + D), (x0 + 9, 247 + D), (x0 + 12, 236 + D), (xs, 229 + D), (x1 - 12, 240 + D), (x1 - 9, 250 + D),
                 (x1, 268 + D), (x1, 800)])

        def extra(X, Y):
            left = X < xs
            bands = 0.5 + 0.5 * np.cos(Y * (2 * np.pi / 5.3))
            ribs = 0.5 + 0.5 * np.cos((X - xs) * (2 * np.pi / np.where(left, 6.0, 7.6)))
            face = np.where(left, 1.55, 0.62)
            sheen = 1.0 + 0.5 * sstep(556.0, 278.0, Y)             # glass picks up the sky higher up
            col = ((0.42 + 0.40 * bands + 0.18 * ribs) * face * sheen * 0.045)[..., None] * (TEAL * 0.9 + CYAN * 0.045 + BLUE * 0.02)[None, None, :]
            edge = np.exp(-((X - xs) / 1.2) ** 2) * 0.03
            return col + edge[..., None] * COOLW[None, None, :] * np.ones_like(Y)[..., None]
        bid = self.flush(m, 0.34, extra)
        pal = ((WARMW, 0.45), (AMBER, 0.30), (COOLW, 0.25))
        self.windows(x0 + 3, xs - 2, 272 + D, 700, 5.3, 6.0, 0.05, 0.62, bid, pal=pal, lit_floor=0, runs=0.10)
        self.windows(xs + 2, x1 - 3, 274 + D, 700, 5.3, 7.6, 0.035, 0.45, bid, pal=pal, lit_floor=0, runs=0.07)
        # thin cool crown band along the slanted top
        E = self.E
        epoly(E, [(x0 + 12, 237.6 + D), (xs, 230.6 + D), (xs, 232.4 + D), (x0 + 12, 239.4 + D)], COOLW, 0.45)
        epoly(E, [(xs, 230.6 + D), (x1 - 12, 241.6 + D), (x1 - 12, 243.4 + D), (xs, 232.4 + D)], COOLW, 0.24)
        epoly(E, [(x0 + 1, 266 + D), (x0 + 9.5, 248 + D), (x0 + 11, 248.6 + D), (x0 + 2.4, 266.6 + D)], COOLW, 0.20)
        self.beacons.append(dict(x=xs, y=227.5 + D, sig=1.4, col=RED, i=2.0, per=4, phi=0.35))

    def twin(self):
        """Pou Chen twin slab: two dark glass shafts with chamfered tops and a recessed, darker joint between them."""
        m = self.mask()
        top, ch = 316.0, 17.0
        boxes = ((1564.0, 1681.0), (1699.0, 1815.0))
        for a, b in boxes:
            poly(m, [(a, 800), (a, top + 24), (a + 15, top), (b - 15, top), (b, top + 24), (b, 800)])
            c = (a + b) / 2
            rect(m, c - 14, c + 14, top - 4, top)
            line(m, (c - 6, top - 4), (c - 6, top - 15), 1.0)
        rect(m, 1680.0, 1700.0, top + 34, 800)

        def extra(X, Y):
            col = np.zeros((Y.shape[0], X.shape[1]), f32)
            for a, b in boxes:
                ins = (X >= a) & (X <= b)
                face = np.where(X < a + ch, 1.45, np.where(X > b - ch, 0.5, 0.95))
                col = np.where(ins, face, col)
            col = np.where((X > 1681.0) & (X < 1699.0), 0.10, col)          # the joint stays almost black
            bands = 0.5 + 0.5 * np.cos((Y - top) * (2 * np.pi / 10.4))
            ribs = 0.5 + 0.5 * np.cos((X - 1564.0) * (2 * np.pi / 6.6))
            roof = 1.0 + 0.5 * sstep(top + 26.0, top, Y)
            v = col * roof * (0.30 + 0.45 * bands ** 2 + 0.25 * ribs) * 0.040
            return v[..., None] * (TEAL * 0.9 + BLUE * 0.06 + CYAN * 0.02)[None, None, :]
        bid = self.flush(m, 0.12, extra, hv=0.35, ground=0.22)
        E = self.E
        rng = self.rng
        pal = ((COOLW, 0.50), (lin('#bfe0f5'), 0.22), (WARMW, 0.18), (AMBER, 0.10))
        for a, b in boxes:
            self.windows(a + ch + 2, b - ch - 2, top + 34, 720, 10.4, 6.6, 0.03, 0.42, bid, pal=pal, wf=0.66, hf=0.5, cand=0.012,
                         lit_floor=0, runs=0.14)
            self.windows(a + 3, a + ch - 1, top + 34, 720, 10.4, 4.4, 0.05, 0.42, bid, pal=pal, wf=0.6, lit_floor=0)
            self.windows(b - ch + 1, b - 3, top + 34, 720, 10.4, 4.4, 0.035, 0.3, bid, pal=pal, wf=0.6, lit_floor=0)
            # a few dim warm windows left on under the roof (the real top floors glow amber; kept quiet here)
            x = a + 17.0                             # the top two floors glow amber, a continuous quiet band
            while x < b - 20:
                erect(E, x, x + 5.6, top + 7.0, top + 11.5, AMBER * 0.85 + WARMW * 0.15, rng.uniform(0.15, 0.23))
                erect(E, x, x + 5.6, top + 14.0, top + 18.5, AMBER * 0.85 + WARMW * 0.15, rng.uniform(0.08, 0.15))
                x += 6.6
            epoly(E, [(a + 15, top - 0.3), (b - 15, top - 0.3), (b - 15, top + 0.6), (a + 15, top + 0.6)], COOLW, 0.07)
            self.beacons.append(dict(x=a + 15 if a < 1600 else b - 15, y=top - 2, sig=1.2, col=RED, i=1.2, per=4, phi=0.2 + 0.25 * (a > 1600)))

    def csc(self):
        """China Steel HQ: stacked cube modules, each face crossed by a big X brace."""
        m = self.mask()
        x0, x1, top = 484.0, 590.0, 424.0
        mh, pinch = 54.0, 6.5
        cx = (x0 + x1) / 2
        ys = [top + k * mh for k in range(6)]
        for ya in ys:
            yb = ya + mh
            poly(m, [(x0 + pinch, ya), (x1 - pinch, ya), (x1, ya + mh / 2), (x1 - pinch, yb), (x0 + pinch, yb), (x0, ya + mh / 2)])
        rect(m, cx - 15, cx + 15, top - 4, top)
        br = self.mask()
        for ya in ys:
            yb = ya + mh
            for (p, q) in (((x0 + pinch, ya), (x1 - pinch, yb)), ((x1 - pinch, ya), (x0 + pinch, yb)),
                           ((x0 + pinch, ya), (x1 - pinch, ya)), ((x0 + pinch, ya), (x0, ya + mh / 2)),
                           ((x0, ya + mh / 2), (x0 + pinch, yb)), ((x1 - pinch, ya), (x1, ya + mh / 2)),
                           ((x1, ya + mh / 2), (x1 - pinch, yb)), ((cx, ya), (cx, yb))):
                line(br, p, q, 1.25)

        def extra(X, Y):
            bands = 0.5 + 0.5 * np.cos((Y - top) * (2 * np.pi / 6.0))
            side = np.where(X < cx, 1.25, 0.7)
            x_, y_ = self._bb
            b = br[y_:y_ + Y.shape[0], x_:x_ + X.shape[1]].astype(f32) / 255.0
            v = (0.35 + 0.65 * bands) * side * 0.026 + b * 0.105 * side
            return v[..., None] * (TEAL * 0.8 + COOLW * 0.035)[None, None, :]
        bid = self.flush(m, 0.24, extra)
        self.windows(x0 + 10, x1 - 10, top + 4, 700, 6.0, 5.5, 0.012, 0.42, bid, pal=((COOLW, 0.7), (WARMW, 0.3)), lit_floor=0, runs=0.06)
        self.beacons.append(dict(x=x0 + pinch + 3, y=top - 1, sig=1.2, col=RED, i=1.0, per=8, phi=0.15))

    def checker(self):
        m = self.mask()
        x0, x1, top = 990.0, 1046.0, 520.0
        rect(m, x0, x1, top, 800)
        rect(m, x0 + 14, x1 - 20, top - 7, top)

        def extra(X, Y):
            cxn = np.floor((X - x0) / 14.0)
            cyn = np.floor((Y - top) / 12.0)
            chk = ((cxn + cyn) % 2 == 0).astype(f32)
            return ((0.25 + 0.75 * chk) * 0.085)[..., None] * (TEAL * 0.8 + GOLD * 0.045)[None, None, :]
        bid = self.flush(m, 0.26, extra)
        self.windows(x0 + 2, x1 - 2, top + 3, 700, 6.0, 14.0 / 3, 0.20, 0.7, bid, cand=0.01)

    def pylon(self):
        """the red-and-white lattice mast right of the twin towers: slim, mostly silhouette, one steady lamp."""
        m = self.mask()
        cx = 2076.0
        yb, yt = 800.0, 352.0

        def hw(y):
            return 1.6 + 3.2 * (y - yt) / (yb - yt)
        y = yb
        while y > yt + 2:
            y2 = max(yt, y - hw(y) * 2.4)
            line(m, (cx - hw(y), y), (cx - hw(y2), y2), 0.8)
            line(m, (cx + hw(y), y), (cx + hw(y2), y2), 0.8)
            line(m, (cx - hw(y), y), (cx + hw(y2), y2), 0.45)
            line(m, (cx + hw(y), y), (cx - hw(y2), y2), 0.45)
            y = y2
        line(m, (cx, yt), (cx, yt - 14), 0.8)
        self.flush(m, 0.34, hv=0.6)
        elamp(self.E, cx, yt - 15.0, 1.2, RED, 0.75)

    # -- vegetation -------------------------------------------------------------
    def trees(self, topfun, x0, x1, rr, hz, hv, seed, warm=(), bottom=1100.0, tone=1.0):
        """a wall of tree crowns: many overlapping leaf clumps, each lit a little from above."""
        rng = np.random.default_rng(seed)
        m = self.mask()
        T = self.mask()
        x = x0
        pts = []
        clumps = []
        while x < x1:
            R = rng.uniform(*rr)
            ty = topfun(x) + rng.uniform(-0.25, 0.25) * R
            cy = ty + R * 0.85
            for k in range(int(rng.integers(14, 24))):
                a = rng.uniform(0, 2 * np.pi)
                d = rng.random() ** 0.5
                c = (cy - R * 0.62 * d * np.sin(a), x + R * 1.05 * d * np.cos(a), R * rng.uniform(0.20, 0.42))
                circle(m, c[1], c[0], c[2])
                clumps.append(c)
            rect(m, x - R * 0.9, x + R * 0.9, cy, cy + R * 0.9)
            pts.append((x, cy + R * 0.5))
            x += R * rng.uniform(0.9, 1.5)
        pts = [(x0 - 80, pts[0][1])] + pts + [(x1 + 80, pts[-1][1]), (x1 + 80, bottom), (x0 - 80, bottom)]
        poly(m, pts)
        for i in range(int((x1 - x0) * 0.9)):
            xx = rng.uniform(x0, x1)
            R = rng.uniform(*rr)
            clumps.append((topfun(xx) + R * rng.uniform(0.8, 9.0), xx, R * rng.uniform(0.20, 0.40)))
        for (cy, cx, r) in sorted(clumps):
            v = float(rng.uniform(0.25, 1.0))
            circle(T, cx, cy, r, int(255 * v * 0.42))
            circle(T, cx - 0.10 * r, cy - 0.24 * r, r * 0.74, int(255 * v * 0.72))
            circle(T, cx - 0.16 * r, cy - 0.42 * r, r * 0.42, int(255 * v))
        x_, y_, w_, h_ = cv2.boundingRect(m)
        ytop = (y_ / SS - VPY) / S_FAR + DVY if XF else y_ / SS

        def extra(X, Y):
            xi, yi = self._bb
            t = T[yi:yi + Y.shape[0], xi:xi + X.shape[1]].astype(f32) / 255.0
            a = m[yi:yi + Y.shape[0], xi:xi + X.shape[1]].astype(f32) / 255.0
            up = np.zeros_like(a)
            up[8:] = a[:-8]
            rim = np.clip(a - cv2.GaussianBlur(up, (0, 0), 3.0), 0, 1)       # the crown tops catch the sky glow
            depth = np.exp(-np.clip(Y - ytop - 40.0, 0, None) / 170.0)
            v = t ** 1.5 * (0.35 + 0.65 * depth) * 0.030 * tone + rim * (0.3 + 0.7 * t) * 0.040 * tone
            col = v[..., None] * (TEAL * 1.25 + CYAN * 0.035)[None, None, :]
            for (wx, wy, wr, wa) in warm:                                     # light spilled by a lamp nearby
                g = np.exp(-(((X - wx) / wr) ** 2 + ((Y - wy) / wr) ** 2)) * wa
                col = col + (g * (0.25 + 0.75 * t))[..., None] * (LAMPW * 0.5 + AMBER * 0.5)[None, None, :]
            return col
        self.flush(m, hz, extra, hv=hv, ground=0.0)
        del T
        return m

    def palm(self, m, x, yb, hgt, rng):
        lean = rng.uniform(-0.08, 0.08)
        xt, yt = x + lean * hgt, yb - hgt
        line(m, (x, yb), (x + lean * hgt * 0.4, yb - hgt * 0.5), 3.0)
        line(m, (x + lean * hgt * 0.4, yb - hgt * 0.5), (xt, yt), 2.4)
        L = hgt * 0.42
        for k in range(11):
            a = np.pi * (k + rng.uniform(-0.3, 0.3)) / 10.0
            prev = (xt, yt)
            for j in range(1, 9):
                t = j / 8.0
                p = (xt + L * t * np.cos(a), yt - L * t * np.sin(a) * 0.55 + L * 0.75 * t * t)
                line(m, prev, p, 2.0 * (1 - 0.7 * t))
                ll = L * 0.22 * (1 - 0.6 * t)
                line(m, p, (p[0] + ll * 0.25 * np.cos(a), p[1] + ll), 0.9)
                line(m, ((p[0] + prev[0]) / 2, (p[1] + prev[1]) / 2),
                     ((p[0] + prev[0]) / 2 + ll * 0.25 * np.cos(a), (p[1] + prev[1]) / 2 + ll), 0.9)
                prev = p

    # -- the deck -----------------------------------------------------------------
    def strip(self, m, Xa, Xb, Z0, Z1, Y=0.0, n=48, val=255):
        Z = np.geomspace(Z0, Z1, n)
        xa, ya = proj(Xa, Y, Z)
        xb, yb = proj(Xb, Y, Z)
        pts = list(zip(xa, ya)) + list(zip(xb[::-1], yb[::-1]))
        poly(m, pts, val)

    def wall(self, m, X, Ya, Yb, Z0, Z1, n=48):
        Z = np.geomspace(Z0, Z1, n)
        xa, ya = proj(X, Ya, Z)
        xb, yb = proj(X, Yb, Z)
        poly(m, list(zip(xa, ya)) + list(zip(xb[::-1], yb[::-1])))

    def pools(self, X, Z):
        """lamp light arriving on the deck at (X, Z), ~1 under a lamp."""
        out = np.zeros(np.broadcast(X, Z).shape, f32)
        for zk in [-13.0, 9.0] + LAMP_Z:
            for xp, d in ((X_PAR_L, 1), (X_PAR_R, -1)):
                out += np.exp(-((X - (xp + d * 2.4)) ** 2 / (2 * 4.6 ** 2) + (Z - zk) ** 2 / (2 * 6.5 ** 2))).astype(f32)
        far = sstep(Z_BRIDGE - 60, Z_BRIDGE + 60, Z)
        return out * (1 - far) + 0.55 * far

    def deck(self):
        rng = self.rng
        ZN = 5.0
        m = self.mask()
        Z = np.geomspace(ZN, 1650.0, 90)
        xa, ya = proj(X_PAR_L, 0, Z)
        xb, yb = proj(X_PAR_R, 0, Z)
        poly(m, list(zip(xa, ya)) + list(zip(xb[::-1], yb[::-1])))
        # paint markings into masks
        yel, wht = self.mask(), self.mask()
        for dx in (-0.16, 0.16):
            self.strip(yel, X_MED + dx - 0.07, X_MED + dx + 0.07, ZN, 1500.0)
            self.strip(wht, X_DW + dx - 0.07, X_DW + dx + 0.07, ZN, Z_BRIDGE + 40)
            self.strip(wht, X_DW_L + dx - 0.07, X_DW_L + dx + 0.07, ZN, Z_BRIDGE + 40)
        self.strip(wht, X_EDGE_R - 0.08, X_EDGE_R + 0.08, ZN, 1500.0)
        self.strip(wht, X_EDGE_L - 0.08, X_EDGE_L + 0.08, ZN, 1500.0)
        z = Z_BRIDGE + 44
        while z < 1400:                                    # dashed lane lines on the avenue beyond the ramp
            self.strip(wht, X_DW - 0.07, X_DW + 0.07, z, z + 4, n=3)
            self.strip(wht, X_DW_L - 0.07, X_DW_L + 0.07, z, z + 4, n=3)
            z += 10.0
        # inverse projection for the deck rows
        Zt = np.geomspace(4.0, 2500.0, 4000)
        pyt = np.maximum.accumulate((VPY + F * (EYE + drop(Zt)) / Zt)[::-1])   # increasing with index
        Ztr = Zt[::-1]
        x, y, w, h = cv2.boundingRect(m)
        self.nid += 1
        tex1 = rng.random((1024, 1024)).astype(f32)
        tex2 = gaussian_filter(rng.random((1024, 1024)).astype(f32), 6.0, mode='wrap')
        tex2 = (tex2 - tex2.mean()) / tex2.std()
        AMB = np.array([0.0020, 0.0068, 0.0100], f32)
        POOL = np.array([0.0125, 0.0200, 0.0212], f32)
        Xpx = ((np.arange(x, x + w, dtype=f32) + 0.5) / SS)[None, :]
        for r0 in range(y, y + h, 200):
            r1 = min(y + h, r0 + 200)
            sl = (slice(r0, r1), slice(x, x + w))
            Ypx = ((np.arange(r0, r1, dtype=np.float64) + 0.5) / SS)
            Zr = np.interp(Ypx, pyt, Ztr).astype(f32)[:, None]
            Xr = (Xpx - VPX) * Zr / F
            ill = self.pools(Xr, Zr)
            # grain (fades where a texel would be smaller than a pixel), patches, wheel paths
            a1 = np.clip((F * EYE / Zr ** 2) / 60.0, 0, 1)
            g1 = cv2.remap(tex1, np.mod(Xr * 60.0, 1023.0), np.mod(Zr * 60.0, 1023.0) + np.zeros_like(Xr), cv2.INTER_LINEAR)
            g2 = cv2.remap(tex2, np.mod(Xr * 9.0 + 300, 1023.0), np.mod(Zr * 3.0, 1023.0) + np.zeros_like(Xr), cv2.INTER_LINEAR)
            wear = np.zeros_like(Xr)
            for lc in (-7.05, -4.2, -0.2, 3.75):
                for wp in (-0.85, 0.85):
                    wear += np.exp(-((Xr - lc - wp) / 0.42) ** 2)
            tex = 1.0 + 0.16 * (g1 - 0.5) * a1 + 0.05 * g2 * np.clip(40.0 / Zr, 0, 1) + 0.07 * wear
            col = (AMB[None, None, :] + ill[..., None] * POOL[None, None, :]) * tex[..., None]
            lum = 0.10 + ill
            ym = yel[sl].astype(f32)[..., None] / 255.0
            wm = wht[sl].astype(f32)[..., None] / 255.0
            mk = (0.85 + 0.15 * g2)[..., None]
            col = col + (AMBER * 0.30 * mk * lum[..., None] - col) * ym * 0.92
            col = col + (np.array([0.125, 0.158, 0.164], f32) * mk * lum[..., None] - col) * wm * 0.92
            hzv = (1 - np.exp(-Zr / 2200.0))[..., None] * 0.9
            col = col * (1 - hzv) + self.hazecol[None, x:x + w, :] * 0.8 * hzv
            a = m[sl].astype(f32)[..., None] / 255.0
            self.C[sl] += (col - self.C[sl]) * a
            self.E[sl] *= (1 - a)
            self.HM[sl] = (self.HM[sl] * (1 - a[..., 0]) + 255.0 * 0.5 * sstep(300.0, 900.0, Zr) * a[..., 0]).astype(np.uint8)
            self.ID[sl][a[..., 0] > 0.5] = self.nid
        self.deckmask = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(f32) / 255.0
        del yel, wht

        # parapets (New Jersey barrier + tube rail) on the bridge
        for xp in (X_PAR_L, X_PAR_R):
            sg = 1.0 if xp < 0 else -1.0
            for (ya, yb_, shade) in ((0.0, 0.82, 1.0), (0.82, 0.90, 1.9)):
                pm = self.mask()
                self.wall(pm, xp, ya, yb_, ZN, Z_BRIDGE)

                def flat(X, Y, xp=xp, shade=shade, ya=ya):
                    Zp = F * abs(xp) / np.maximum(np.abs(X - VPX), 1.0)
                    ill = self.pools(np.float32(xp + sg * 0.5), Zp.astype(f32))
                    v = (0.22 + ill) * shade
                    hzv = (1 - np.exp(-Zp / 2200.0))[..., None]
                    c = v[..., None] * np.array([0.0058, 0.0092, 0.0100], f32)[None, None, :]
                    return (c * (1 - hzv) + self.hazecol[int(X[0, 0] * SS):int(X[0, 0] * SS) + X.shape[1]][None] * 0.8 * hzv) + np.zeros((Y.shape[0], 1, 1), f32)
                self.flush(pm, 0, flat=flat, hv=0.0)
            pm = self.mask()
            Zs = np.geomspace(ZN, Z_BRIDGE, 60)
            xa, ya = proj(xp, 1.22, Zs)
            xb, yb = proj(xp, 1.14, Zs)
            poly(pm, list(zip(xa, ya)) + list(zip(xb[::-1], yb[::-1])))
            z = 6.0
            while z < Z_BRIDGE:
                px0, py0 = proj(xp, 0.9, z)
                px1, py1 = proj(xp, 1.2, z)
                line(pm, (float(px0), float(py0)), (float(px1), float(py1)), max(0.7, 0.07 * F / z))
                z += 2.5

            def flat(X, Y, xp=xp):
                Zp = F * abs(xp) / np.maximum(np.abs(X - VPX), 1.0)
                ill = self.pools(np.float32(xp + sg * 0.5), Zp.astype(f32))
                return ((0.25 + ill) * 1.5)[..., None] * np.array([0.0075, 0.012, 0.0135], f32)[None, None, :] + np.zeros((Y.shape[0], 1, 1), f32)
            self.flush(pm, 0, flat=flat, hv=0.0)

    def lamps(self):
        """the overpass lamps: slim off-white poles with a ribbed collar, a long curved blade on open struts
        leaning in over the road, and a smaller second blade below it; in converging pairs."""
        E = self.E
        for zk in LAMP_Z[::-1]:
            for xp in (X_PAR_L, X_PAR_R):
                d = 1.0 if xp < 0 else -1.0
                s = F / zk
                dim = float(np.exp(-zk / 700.0))
                near = 0.5 if zk < 60 else 1.0              # the big first pair is kept quiet

                def q(u, v):
                    px, py = proj(xp + d * u, v, zk)
                    return (float(px), float(py))
                pole, head = self.mask(), self.mask()
                Ht = LAMP_H
                thin = 0.72 if zk < 60 else 1.0             # the near pair is drawn slimmer
                line(pole, q(0, 0.85), q(0, Ht + 0.25), max(1.0, 0.15 * s * thin))
                line(pole, q(0, 0.85), q(0, 1.9), max(1.2, 0.21 * s * thin))
                for yy in np.arange(Ht * 0.50, Ht * 0.62, 0.20):               # ribbed collar
                    line(pole, q(0, yy), q(0, yy + 0.11), max(1.2, 0.25 * s * thin))
                # one swept leaf / sail: pointed at both ends, about 3.5 : 1, rising toward the road
                ks = 0.76 if zk < 60 else 1.0
                LL, TH, rise = 3.1 * ks, 0.44 * ks, 0.75 * ks
                us = np.linspace(0.0, 1.0, 17)
                cxl = -0.25 + LL * us
                cyl = Ht - 0.10 + rise * us - 0.22 * np.sin(np.pi * us)        # a slight belly
                th = TH * np.sin(np.pi * us) ** 0.75
                poly(head, [q(x_, y_ + 0.62 * t_) for x_, y_, t_ in zip(cxl, cyl, th)] +
                     [q(x_, y_ - 0.38 * t_) for x_, y_, t_ in zip(cxl[::-1], cyl[::-1], th[::-1])])
                w = max(0.7, 0.045 * s)
                line(pole, q(0, Ht - 0.55), q(0.75, float(np.interp(0.75, cxl, cyl)) - 0.1), w)       # stay under the leaf
                i0, i1 = 5, 13
                l1 = (q(cxl[i0], cyl[i0] - 0.38 * th[i0]), q(cxl[i1], cyl[i1] - 0.38 * th[i1]))
                # the small second lamp on a short plain arm
                line(pole, q(0, Ht - 2.15), q(0.95, Ht - 2.0), w)
                poly(head, [q(0.8, Ht - 1.93), q(1.55, Ht - 1.86), q(1.62, Ht - 1.95), q(0.85, Ht - 2.05)])
                l2 = (q(0.9, Ht - 2.04), q(1.55, Ht - 1.96))
                hx, hy = q(0.9, Ht)

                def flat_pole(X, Y, hy=hy, dim=dim, base=q(0, 0.85)[1], xc=q(0, 0)[0], s=s):
                    t = np.clip((base - Y) / max(1.0, base - hy), 0, 1)
                    v = (0.55 + 0.45 * t) * dim * (0.45 + 0.55 * near) * (0.8 - 0.3 * d * np.tanh((X - xc) / max(0.5, 0.05 * s)))   # lit from the road side
                    return v[..., None] * np.array([0.085, 0.108, 0.112], f32)[None, None, :]

                def flat_head(X, Y, dim=dim * (0.5 + 0.5 * near), near=near):
                    return (np.array([0.060, 0.075, 0.078], f32) * dim * (0.45 if near < 1 else 1.0))[None, None, :] + np.zeros((Y.shape[0], X.shape[1], 1), f32)
                self.flush(pole, 0, flat=flat_pole, hv=0.0)
                self.flush(head, 0, flat=flat_head, hv=0.0)
                # LED strips under the blades
                for (a_, b_), wdt, col, amp in ((l1, 0.060 if near == 1 else 0.042, LAMPW * 0.8 + AMBER * 0.2, 1.1), (l2, 0.030, COOLW * 0.6 + LAMPW * 0.4, 0.8)):
                    th = max(wdt * s, 0.9)
                    epoly(E, [a_, b_, (b_[0], b_[1] + th * near ** 0.5), (a_[0], a_[1] + th * near ** 0.5)], col, amp * min(1.0, wdt * s / th) * dim * near)
        # street lamps of the avenue beyond the ramp: two strings of pearls into the vanishing point
        z = Z_BRIDGE + 30.0
        k = 0
        while z < 1560:
            for xp in (-13.0, 8.6):
                px, py = proj(xp, 8.0, z)
                dim = float(np.exp(-z / 600.0))
                elamp(E, float(px), float(py), 0.11 * F / z, LAMPW * 0.8 + AMBER * 0.2, 1.5 * dim)
            z += 44.0
            k += 1

    # -- everything --------------------------------------------------------------
    def build(self):
        rng = self.rng
        t0 = time.time()
        C, E = self.C, self.E
        xs = (np.arange(W2, dtype=f32) + 0.5) / SS
        ys = (np.arange(H2, dtype=f32) + 0.5) / SS
        yh = int((VPY + 90) * SS)
        C[:yh] = sky_rgb(xs[None, :], ys[:yh, None])
        C[yh:] = C[yh - 1][None]
        self.HM[:] = 255
        # thin strata of cloud, lit faintly from the city below
        cl = np.zeros((yh // 2, W2 // 2), f32)
        a = 1.0
        for cxn, cyn in ((5, 9), (11, 20), (23, 44), (47, 90)):
            cl += a * vnoise(rng, W2 // 2, yh // 2, cxn, cyn)
            a *= 0.5
        cl = np.clip((cl / 1.875 - 0.50) / 0.22, 0, 1)
        cl = cl * cl * (3 - 2 * cl)
        cl = cv2.resize(cl, (W2, yh), interpolation=cv2.INTER_LINEAR)
        tt = ((VPY - ys[:yh]) / VPY)[:, None]
        env = np.clip((tt - 0.16) / 0.14, 0, 1) * np.clip((0.86 - tt) / 0.32, 0, 1)
        glowx = 0.6 + 0.8 * np.exp(-((xs[None, :] - 1250.0) / 900.0) ** 2)
        C[:yh] += (cl * env * glowx * np.exp(-tt * 2.0))[..., None] * (TEAL * 0.20 + AMBER * 0.003)[None, None, :]
        for i in range(40):                            # a few faint stars, kept away from the top bar
            x, y = rng.uniform(0, W), rng.uniform(110, 520)
            if cl[int(y * SS), min(W2 - 1, int(x * SS))] * env[int(y * SS), 0] < 0.05:
                elamp(E, x, y, 0.5, COOLW, rng.uniform(0.03, 0.2) ** 1.2)
        del cl

        global XF
        XF = True                                      # from here to the trees: design coordinates
        # --- Shoushan, very faint behind the skyline ---------------------------
        x1 = np.arange(0, W + 2, 2, dtype=f32)
        prof = 668 - 150 * np.exp(-np.abs((x1 - 668) / 210.0) ** 2.0) * (0.84 + 0.30 * fbm1(rng, len(x1), 7, 5)) - 22 * np.exp(-((x1 - 470) / 120.0) ** 2)
        m = self.mask()
        poly(m, list(zip(x1, prof)) + [(W + 2, 800), (-2, 800)])
        self.flush(m, 0.66, ground=0.0)

        # --- far, low city across the whole width ------------------------------
        m = self.mask()
        blds = []
        x = -6.0
        while x < W:
            w = rng.uniform(16, 46)
            cw = float(np.exp(-((x - 1290.0) / 420.0) ** 2))
            top = 640 + rng.uniform(-24, 22) - 108 * cw
            if rng.random() > 0.12:
                rect(m, x, x + w, top, 800)
                if rng.random() < 0.4:
                    rect(m, x + w * 0.25, x + w * 0.75, top - rng.uniform(3, 7), top)
                blds.append((x, x + w, top, cw))
            x += w + rng.uniform(-3, 5)
        bid = self.flush(m, 0.60)
        for (a_, b_, top, cw) in blds:
            self.windows(a_ + 1.5, b_ - 1.5, top + 2, 700, 4.6, 4.2, rng.choice([0.04, 0.09, 0.16]) * (0.25 + 0.75 * cw), 0.26, bid, lit_floor=0.03,
                         pal=((AMBER, 0.6), (WARMW, 0.3), (COOLW, 0.1)))

        # --- the tall ones, far to near -----------------------------------------
        self.sky85()
        self.changgu()
        # low hazy blocks at the far left (item 1)
        self.theone()
        # mid cluster left of the dark tower: light-coloured 30-storey residential towers
        warm = (1.5, 1.25, 1.05)
        for (a_, b_, top, cr, sp) in ((716, 770, 424, 'towers', 0.55), (772, 824, 414, 'step2', 0.5), (826, 882, 420, 'towers', 0.4)):
            self.tower(a_, b_, top, 0.36, fp=5.4, bp=5.4, p=0.09, dim=0.45, crown=cr, split=sp, tint=warm, tone=1.7,
                       cand=0.012, stair=0.6, pal=RESI, pvar=False)
        # between 85 and The One
        for (a_, b_, top, cr, p_) in ((1128, 1176, 452, 'step', 0.25), (1170, 1238, 396, 'step2', 0.14), (1196, 1244, 470, 'tanks', 0.3),
                                      (1242, 1311, 416, 'mast', 0.18), (1300, 1345, 462, 'step', 0.3)):
            self.tower(a_, b_, top, 0.36, fp=5.2, bp=4.8, p=p_ * 0.5, dim=0.50, crown=cr, split=0.45, cand=0.01, tone=1.3,
                       pal=((COOLW, 0.45), (WARMW, 0.35), (AMBER, 0.20)))
        self.checker()
        # residential slabs with stepped crowns (item 3)
        # China Steel HQ (moved in from further left so that it stays in this tighter frame) and low blocks beside it
        self.csc()
        for (a_, b_, top, cr) in ((340, 398, 606, 'tanks'), (404, 470, 596, 'tanks'), (596, 640, 612, 'tanks')):
            self.tower(a_, b_, top, 0.30, fp=6.4, bp=6.0, p=0.07, dim=0.40, crown=cr, split=0.5, tint=(1.3, 1.15, 1.0),
                       tone=1.2, stair=0.5, pal=RESI, pvar=False)
        # in front of The One / right of it
        for (a_, b_, top, cr, p_) in ((1384, 1440, 470, 'step', 0.3), (1436, 1500, 452, 'towers', 0.32), (1500, 1566, 488, 'tanks', 0.26)):
            self.tower(a_, b_, top, 0.22, fp=6.2, bp=5.8, p=p_ * 0.6, dim=0.65, crown=cr, split=0.5, cand=0.012, stair=0.7)
        # reddish apartment blocks on the right (item 14)
        red = (1.7, 1.05, 0.95)
        for (a_, b_, top, cr) in ((1826, 1884, 566, 'tanks'), (1930, 2006, 590, 'tanks'), (2010, 2092, 578, 'towers'), (2096, 2170, 598, 'gable'),
                                  (2176, 2262, 590, 'tanks'), (2270, 2340, 604, 'tanks'), (2346, 2440, 596, 'tanks')):
            self.tower(a_, b_, top, 0.22, fp=7.6, bp=6.6, p=0.10, dim=0.50, crown=cr, split=0.5, tint=red, tone=1.2,
                       stair=0.5, hv=0.7, pal=RESI, pvar=False)
        self.twin()
        self.pylon()

        # --- the end of the avenue: low street clutter, a gantry -----------------
        m = self.mask()
        x = 1090.0
        blds = []
        while x < 1580:
            w = rng.uniform(22, 60)
            top = 668 + rng.uniform(-26, 22) + 30 * np.exp(-((x - 1440) / 60.0) ** 2)
            rect(m, x, x + w, top, 800)
            blds.append((x, x + w, top))
            x += w + rng.uniform(-2, 6)
        bid = self.flush(m, 0.15, hv=0.6)
        for (a_, b_, top) in blds:
            self.windows(a_ + 2, b_ - 2, top + 3, 760, 6.4, 5.8, float(rng.choice([0.02, 0.07, 0.2])), 0.55, bid, lit_floor=0.2)
        m = self.mask()
        line(m, (1404, 706), (1476, 706), 2.2)
        line(m, (1404, 706), (1404, 742), 1.8)
        line(m, (1476, 706), (1476, 742), 1.8)
        rect(m, 1424, 1452, 696, 705)
        self.flush(m, 0.30, hv=0.5)
        erect(E, 1425.5, 1450.5, 697.5, 703.5, lin('#2e9a86'), 0.16)
        for (x, y, c, i) in ((1418, 712, CYAN * np.array([0.5, 1.0, 0.7], f32), 0.9), (1462, 712, CYAN * np.array([0.5, 1.0, 0.7], f32), 0.9)):
            elamp(E, x, y, 1.0, c, i)

        # --- trees: a low ragged band at the foot of the city, then the dark carpet of crowns and roofs
        #     that the overpass looks down on (all below the horizon) ---------------------------------
        nl = fbm1(rng, 4096, 9, 5)

        def nz(x):
            return float(nl[int(np.clip(x / W, 0, 0.999) * 4095)])

        def top_far(x):
            n = float(np.clip(0.5 + 3.0 * (nz(x) - 0.5), 0.0, 1.0))
            gap = 16.0 * sstep(0.56, 0.70, n) + 12.0 * sstep(0.40, 0.30, n)          # places where the band drops away
            corr = float(np.exp(-((x - DVX) / 170.0) ** 2))
            return 634.0 + 70.0 * corr + (40.0 + 6.0 * corr) * (n - 0.5) + gap * (0.6 + 0.4 * corr) + 22.0 * np.exp(-((x - DVX) / 90.0) ** 2)
        spots = []
        for i in range(34):
            x = rng.uniform(340, 2300)
            if 1330 < x < 1540:
                continue
            spots.append((x, 742.0 + rng.uniform(4, 120) ** 1.0, rng.uniform(0.6, 1.1), rng.uniform(0.25, 0.9)))
        wl = [(x, y + 5, 20.0, 0.010 * i) for (x, y, r, i) in spots]
        self.trees(top_far, 300, 2320, (7, 26), 0.20, 0.45, 11, warm=wl, bottom=1160, tone=0.9)

        def top_near(x):
            return 772.0 + 26.0 * (nz(x * 0.6 + 500) - 0.5) + 0.05 * abs(x - DVX)
        self.trees(top_near, 300, 2320, (15, 32), 0.05, 0.0, 21, warm=wl, bottom=1160, tone=0.8)
        for (x, y, r, i) in spots:                     # street lamps glimpsed among the trees
            elamp(E, x, y, r, AMBER * 0.7 + LAMPW * 0.3, i * (0.5 if y > 790 else 1.0))
        for b in self.beacons:
            b['x'], b['y'], b['sig'] = fx(b['x']), fy(b['y']), b['sig'] * S_FAR
        XF = False

        # what the damp asphalt will mirror: the scene so far, before anything standing on the deck
        yh = MIRY * SS
        sn = cv2.resize(C[:yh], (W, MIRY), interpolation=cv2.INTER_AREA)
        se = cv2.resize(E[:yh], (W, MIRY), interpolation=cv2.INTER_AREA)
        self.snap = sn + se + cv2.GaussianBlur(se, (0, 0), 2.0) * 0.6
        # --- deck, parapets, lamps ----------------------------------------------------
        self.deck()
        self.lamps()
        print('bake %.1fs' % (time.time() - t0), file=sys.stderr)

    def finish(self):
        """2x -> 1x, bloom, vignette.  Returns base image, haze mask, deck mask, dynamic lists."""
        C = cv2.resize(self.C, (W, H), interpolation=cv2.INTER_AREA)
        del self.C
        e = cv2.resize(self.E, (W, H), interpolation=cv2.INTER_AREA)
        idm = self.ID
        bloom = e + cv2.GaussianBlur(e, (0, 0), 1.1) * 0.55 + cv2.GaussianBlur(e, (0, 0), 3.6) * 0.30
        sm = cv2.resize(e, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        b3 = cv2.GaussianBlur(sm, (0, 0), 4.0) * 0.26 + cv2.GaussianBlur(sm, (0, 0), 14.0) * 0.30 + cv2.GaussianBlur(sm, (0, 0), 40.0) * 0.16
        bloom += cv2.resize(b3, (W, H), interpolation=cv2.INTER_CUBIC)
        ys = (np.arange(H, dtype=f32) + 0.5)[:, None]
        bloom *= np.clip((ys - 36.0) / 110.0, 0, 1)[..., None]             # keep the bar area clean
        # specular smear of the lamp heads on the asphalt
        refl = np.zeros((H, W), f32)
        xs = (np.arange(W, dtype=f32) + 0.5)[None, :]
        for zk in LAMP_Z[:4]:
            for xp in (X_PAR_L, X_PAR_R):
                d = 1.0 if xp < 0 else -1.0
                px, py0 = proj(xp + d * 1.0, 0.0, zk)
                _, py1 = proj(xp + d * 1.0, -LAMP_H, zk)
                s = F / zk
                yc, sy = float(py0 + (py1 - py0) * 0.42), float((py1 - py0) * 0.30)
                refl += np.exp(-0.5 * ((ys - yc) / sy) ** 2) * np.exp(-0.5 * ((xs - float(px)) / (0.55 * s)) ** 2) * float(np.exp(-zk / 160.0))
        C += (refl * self.deckmask)[..., None] * (LAMPW * 0.030)[None, None, :]
        C += bloom
        # damp asphalt: the skyline mirrored about the horizon, smeared along the view direction
        y0 = MIRY
        src = np.clip(np.rint(2 * VPY - 1 - np.arange(y0, H)).astype(int), 0, MIRY - 1)
        M = np.minimum(self.snap[src], 1.0)
        tb = sstep(0.0, 330.0, ys[y0:] - y0)[..., None]                    # rougher (longer smear) toward the viewer
        M = cv2.GaussianBlur(M, (0, 0), sigmaX=1.6, sigmaY=11.0) * (1 - tb) * 0.6 + cv2.GaussianBlur(M, (0, 0), sigmaX=3.5, sigmaY=38.0) * (0.4 + 0.2 * tb) \
            + cv2.GaussianBlur(M, (0, 0), sigmaX=6.0, sigmaY=90.0) * (0.4 * tb)
        rr = np.random.default_rng(SEED + 9)
        tx = vnoise(rr, W, H - y0, 640, 14) * 0.6 + vnoise(rr, W, H - y0, 90, 6) * 0.4
        fres = 0.17 * np.exp(-(ys[y0:] - y0) / 260.0) + 0.035
        C[y0:] += M * (self.deckmask[y0:] * fres * (0.55 + 0.9 * tx))[..., None]
        del self.snap
        np.maximum(C, 0, out=C)
        q = np.hypot((xs / W - 0.5) * 1.05, np.maximum(ys / H - 0.50, 0.0) * 1.1)
        C *= (1.0 - 0.42 * sstep(0.34, 0.80, q))[..., None]
        C *= (1.0 - 0.16 * sstep(1350.0, 1600.0, ys))[..., None]
        hm = cv2.resize(self.HM, (W, H), interpolation=cv2.INTER_AREA).astype(f32) / 255.0
        # choose the windows that switch: visible, well inside the frame, spread out
        rng = np.random.default_rng(SEED + 5)
        good = []
        for c in self.cands:
            x0, x1, y0, y1 = c['r']
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (140 < cx < W - 140 and 150 < cy < VPY - 60):
                continue
            if idm[int(cy * SS), int(cx * SS)] != c['bid'] or idm[int(y1 * SS), int(x0 * SS)] != c['bid']:
                continue
            good.append(c)
        rng.shuffle(good)
        chosen = []
        for c in good:
            cx = (c['r'][0] + c['r'][1]) / 2
            if all(abs(cx - (o['r'][0] + o['r'][1]) / 2) > 130 for o in chosen):
                chosen.append(c)
            if len(chosen) == 9:
                break
        rest = [c for c in good if not any(c is o for o in chosen)]
        for c in rest:                               # the others simply stay as they are
            if c['on']:
                x0, x1, y0, y1 = c['r']
                p = win_patch(x0, x1, y0, y1, c['col'], c['i'])
                p[2][:] *= 1.0
                C[p[1]:p[1] + p[2].shape[0], p[0]:p[0] + p[2].shape[1]] += p[2]
        wins = []
        for k, c in enumerate(chosen):
            x0, x1, y0, y1 = c['r']
            p = win_patch(x0, x1, y0, y1, c['col'], c['i'])
            ta = (k + rng.uniform(0.1, 0.9)) / len(chosen)
            tb = (ta + rng.uniform(0.3, 0.6)) % 1.0
            wins.append(dict(p=p, ta=ta, tb=tb, on=c['on']))
        print('switching windows: %d of %d candidates' % (len(wins), len(good)), file=sys.stderr)
        return C, hm, self.deckmask, wins, self.beacons


def win_patch(x0, x1, y0, y1, col, i):
    """a small pre-bloomed image of one window: (ox, oy, rgb patch)."""
    pad = 7
    ox, oy = int(np.floor(x0)) - pad, int(np.floor(y0)) - pad
    w, h = int(np.ceil(x1)) + pad - ox, int(np.ceil(y1)) + pad - oy
    xs = np.arange(w) + ox
    ys = np.arange(h) + oy
    cx = np.clip(np.minimum(xs + 1, x1) - np.maximum(xs, x0), 0, 1)
    cy = np.clip(np.minimum(ys + 1, y1) - np.maximum(ys, y0), 0, 1)
    a = (cy[:, None] * cx[None, :]).astype(f32)
    a = a + cv2.GaussianBlur(a, (0, 0), 1.1) * 0.55 + cv2.GaussianBlur(a, (0, 0), 3.0) * 0.25
    return [ox, oy, a[..., None] * (np.asarray(col, f32) * i)[None, None, :]]


# ----------------------------------------------------------------------------
# per-frame renderer
# ----------------------------------------------------------------------------
def add_gauss(img, x, y, sx, sy, col, mask=None, ext=3.6):
    x0, x1 = int(np.floor(x - ext * sx)), int(np.ceil(x + ext * sx)) + 1
    y0, y1 = int(np.floor(y - ext * sy)), int(np.ceil(y + ext * sy)) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    e0 = float(np.exp(-0.5 * ext * ext))                # taper to exactly zero at the cut-off
    gx = (np.maximum(np.exp(-0.5 * ((np.arange(x0, x1) + 0.5 - x) / sx) ** 2) - e0, 0) / (1 - e0)).astype(f32)
    gy = (np.maximum(np.exp(-0.5 * ((np.arange(y0, y1) + 0.5 - y) / sy) ** 2) - e0, 0) / (1 - e0)).astype(f32)
    g = gy[:, None] * gx[None, :]
    if mask is not None:
        g = g * mask[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += g[..., None] * np.asarray(col, f32)[None, None, :]


class Renderer:
    def __init__(self):
        b = Bake()
        b.build()
        self.base, self.hm, self.deckmask, self.wins, self.beacons = b.finish()
        del b
        rng = np.random.default_rng(SEED + 1)
        # drifting haze: two layers of soft noise at 1/4 resolution over rows 330..790
        self.hy0, self.hy1 = 372, 988
        hh, hw = (self.hy1 - self.hy0) // 4, W // 4
        self.hpad = 40
        self.hn = []
        for (cx, cy, drift) in ((5, 3, 26.0), (11, 6, -17.0)):
            n = vnoise(rng, hw + 2 * self.hpad, hh, cx, cy) * 0.65 + vnoise(rng, hw + 2 * self.hpad, hh, cx * 3, cy * 2) * 0.35
            n = np.clip((n - 0.38) / 0.36, 0, 1)
            self.hn.append((n * n * (3 - 2 * n), drift))
        ys = (np.arange(self.hy0, self.hy1, dtype=f32) + 0.5)[:, None]
        env = sstep(400.0, 570.0, ys) * sstep(984.0, 850.0, ys)
        self.henv = env * self.hm[self.hy0:self.hy1]
        self.hcol = lin('#2f6f78') * 0.55
        # traffic: each lane carries a pattern of cars of length P that advances exactly P per loop
        self.lanes = [
            dict(X=-4.2, P=224.0, dir=-1, offs=(58.0, 126.0, 201.0), fade=(4.5, 8.5)),
            dict(X=-7.05, P=198.0, dir=-1, offs=(92.0, 180.0), fade=(4.5, 8.5)),
            dict(X=-0.2, P=246.0, dir=1, offs=(160.0, 14.0), fade=(85.0, 140.0)),     # our own lane: only well ahead
            dict(X=3.75, P=208.0, dir=1, offs=(70.0, 138.0, 190.0), fade=(4.5, 8.5)),
        ]
        crng = np.random.default_rng(SEED + 3)
        for ln in self.lanes:
            ln['cars'] = [dict(off=o, dx=crng.uniform(-0.25, 0.25), w=crng.uniform(1.66, 1.86), hgt=crng.uniform(1.42, 1.72),
                               warm=crng.uniform(0, 1), br=crng.uniform(0.8, 1.1)) for o in ln['offs']]

    # one car's lights / body at depth Z
    def car(self, img, ln, c, Z, wgt, body=True, lights=True):
        X = ln['X'] + c['dx']
        s = F / Z
        toward = ln['dir'] < 0
        f0, f1 = ln['fade']
        vis = float(sstep(f0, f1, Z) * sstep(1560.0, 1250.0, Z) * np.exp(-Z / 1700.0))
        if vis <= 0.003:
            return
        hw = c['w'] / 2
        gx, gy = proj(X, 0.0, Z)
        gx, gy = float(gx), float(gy)
        if not lights:
            return
        if toward:
            col = (LAMPW * (1 - 0.35 * c['warm']) + COOLW * 0.35 * c['warm']) * c['br']
            ly, lr, amp = 0.68, 0.085, 2.6
        else:
            col = RED * c['br']
            ly, lr, amp = 0.88, 0.065, 1.5
        st = min(lr * s, 6.5)                           # near lamps stop growing...
        ang = np.arctan2(abs(X), Z)                     # ...and we leave their beam as the car passes beside us
        vis *= float(np.exp(-(ang / (0.26 if toward else 0.55)) ** 2))
        sg_ = max(st, 0.85)
        k = float(np.clip(lr * s / sg_, 0.0, 1.0)) ** 2 * amp * vis * wgt     # far lamps keep their energy, not their peak
        for sgn in (-1, 1):
            px, py = proj(X + sgn * (hw - 0.22), ly, Z)
            px, py = float(px), float(py)
            add_gauss(img, px, py, sg_ * (2.3 if not toward else 1.0), sg_ * (0.75 if not toward else 1.0), col * k)
            add_gauss(img, px, py, sg_ * 2.6 + 0.6, sg_ * (2.0 if not toward else 2.6) + 0.6, col * k * (0.05 if not toward else 0.05))
            if s > 3.0:
                add_gauss(img, px, py, sg_ * 5 + 1.5, sg_ * 5 + 1.5, col * k * (0.010 if toward else 0.007), ext=3.1)
        # light on the road: streak of the lamps, and for headlights the beam pool ahead of the car
        if s > 2.2:
            _, m1 = proj(X, -ly * 1.6, Z)
            sy = max(1.5, (float(m1) - gy) * 0.55)
            add_gauss(img, gx, gy + sy * 0.9, hw * 0.9 * s, sy, col * (0.050 if toward else 0.030) * vis * wgt * min(1.0, s / 8.0),
                      mask=self.deckmask, ext=2.8)
            if toward:
                _, pa = proj(X, 0, max(Z - 3.0, 2.6))
                _, pb = proj(X, 0, max(Z - 16.0, 2.5))
                yc, sy = (float(pa) + float(pb)) / 2, max(1.5, (float(pb) - float(pa)) / 2.6)
                add_gauss(img, gx + (gx - VPX) * 0.02, yc, 1.25 * s, sy, LAMPW * 0.030 * vis * wgt * min(1.0, s / 8.0),
                          mask=self.deckmask, ext=2.6)

    def body(self, img, ln, c, Zs):
        """dark body of one car, averaged over the exposure (Zs) so that near cars smear instead of strobing."""
        Z = float(np.mean(Zs))
        s = F / Z
        if s <= 7.0:
            return
        f0, f1 = ln['fade']
        vis = float(sstep(f0, f1, Z) * sstep(1560.0, 1250.0, Z) * np.exp(-Z / 1700.0))
        if vis <= 0.003:
            return
        toward = ln['dir'] < 0
        X = ln['X'] + c['dx']
        hw, hg = c['w'] / 2, c['hgt']
        sets = []
        for z in Zs:
            end = [proj(X + u * hw, v, z) for u, v in ((-0.90, 0.17), (-0.99, 0.32), (-1, 0.80), (-0.93, 0.95), (-0.70, hg - 0.06), (-0.58, hg),
                                                        (0.58, hg), (0.70, hg - 0.06), (0.93, 0.95), (1, 0.80), (0.99, 0.32), (0.90, 0.17))]
            wheels = [[proj(X + sg * hw * 0.80 + du, v, z) for du, v in ((-0.11, 0.30), (0.11, 0.30), (0.11, 0.0), (-0.11, 0.0))] for sg in (-1, 1)]
            gl = [[proj(X + u * hw, v, z) for u, v in ((-0.82, 0.99), (-0.63, hg - 0.09), (0.63, hg - 0.09), (0.82, 0.99))]]
            side = None
            if abs(X) > hw + 0.3:
                Xs = X - np.sign(X) * hw
                prof = ((0.0, 0.22), (0.0, 0.88), (1.05, 0.96), (1.9, hg), (3.5, hg), (4.25, 1.0), (4.4, 0.86), (4.4, 0.22)) if toward else \
                       ((0.0, 0.22), (0.0, 0.90), (0.45, 1.0), (1.15, hg), (2.8, hg), (3.6, 0.98), (4.4, 0.84), (4.4, 0.22))
                side = [proj(Xs, v, z + dz) for dz, v in prof]
                gl.append([proj(Xs, v, z + dz) for dz, v in (((1.25, 1.02), (2.0, hg - 0.10), (3.4, hg - 0.10), (4.0, 1.02)) if toward else
                                                              ((0.65, 1.04), (1.25, hg - 0.10), (2.7, hg - 0.10), (3.4, 1.02)))])
                for wz in (0.85, 3.45):               # wheels seen from the side
                    wc = proj(Xs, 0.31, z + wz)
                    r = 0.33 * F / (z + wz)
                    wheels.append([(float(wc[0]) + r * 0.45 * np.cos(t), float(wc[1]) + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 14)[:-1]])
            # seen from above: the far end of the body (roof and bonnet close the gap between the two ends)
            far = [proj(X + u * hw, v, z + 4.4) for u, v in ((-0.96, 0.25), (-1, 0.80), (-0.60, hg), (0.60, hg), (1, 0.80), (0.96, 0.25))]
            sets.append((end, wheels, gl, side, far))
        allp = [(float(px), float(py)) for st in sets for pl in ([st[0], st[4]] + st[1] + ([st[3]] if st[3] else [])) for px, py in pl]
        x0, x1 = int(np.floor(min(q[0] for q in allp))) - 2, int(np.ceil(max(q[0] for q in allp))) + 3
        y0, y1 = int(np.floor(min(q[1] for q in allp))) - 2, int(np.ceil(max(q[1] for q in allp))) + 3
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 <= cx0 or cy1 <= cy0:
            return

        def ipts(pl):
            return np.array([[int(round(np.clip(float(px) - cx0 - 0.5, -3e4, 3e4) * 16)), int(round(np.clip(float(py) - cy0 - 0.5, -3e4, 3e4) * 16))]
                             for px, py in pl], np.int32)
        shp = (cy1 - cy0, cx1 - cx0)
        A = np.zeros(shp, f32)        # coverage
        S = np.zeros(shp, f32)        # the lamp-lit flank
        G = np.zeros(shp, f32)        # glass
        mk = np.zeros(shp, np.uint8)
        n = len(sets)
        for end, wheels, gl, side, far in sets:
            mk[:] = 0
            if side:
                cv2.fillPoly(mk, [ipts(side)], 255, lineType=cv2.LINE_AA, shift=4)
                S += mk
            cv2.fillPoly(mk, [ipts(end)], 255, lineType=cv2.LINE_AA, shift=4)
            cv2.fillPoly(mk, [cv2.convexHull(np.concatenate([ipts(end), ipts(far)]))], 255, lineType=cv2.LINE_AA, shift=4)
            for wl in wheels:
                cv2.fillPoly(mk, [ipts(wl)], 255, lineType=cv2.LINE_AA, shift=4)
            A += mk
            if s > 12.0:
                mk[:] = 0
                for g in gl:
                    cv2.fillPoly(mk, [ipts(g)], 255, lineType=cv2.LINE_AA, shift=4)
                G += mk
        k = 1.0 / (255.0 * n)
        A *= k
        S *= k
        G *= k
        al = (A * float(sstep(f0, f1, Z)) * min(1.0, (s - 7.0) / 6.0))[..., None]      # opaque: lights behind must not shine through
        yy = (np.arange(cy0, cy1, dtype=f32) + 0.5)[:, None]
        roof = float(proj(X, hg, Z)[1])
        belt = float(proj(X, 0.92, Z)[1])
        sheen = np.exp(-((yy - roof - 0.04 * s) / max(1.0, 0.035 * s)) ** 2) * 0.020 * A + np.exp(-((yy - belt) / max(1.0, 0.025 * s)) ** 2) * 0.006 * A + np.exp(-((yy - belt) / max(1.0, 0.03 * s)) ** 2) * 0.004 * S
        ill = float(self.ill_at(X, Z))
        tone = (0.0013 + S * (0.0005 + 0.0016 * ill) * np.clip((yy - roof) / max(1.0, belt - roof + 0.5 * s), 0.3, 1.0))
        bc = tone[..., None] * np.array([0.85, 1.9, 2.5], f32)[None, None, :] + sheen[..., None] * np.array([0.5, 0.9, 1.0], f32)[None, None, :]
        roi = img[cy0:cy1, cx0:cx1]
        roi += (bc - roi) * al
        gg = G * (0.45 + 0.9 * np.clip((belt - yy) / max(1.0, belt - roof), 0, 1))          # the glass mirrors the sky, more toward the roof
        roi += gg[..., None] * (np.array([0.0085, 0.0210, 0.0250], f32) * vis)[None, None, :]
        gx, gy = proj(X, 0.0, Z)
        add_gauss(img, float(gx), float(gy) + 0.03 * s, hw * 1.05 * s, max(1.0, 0.16 * s), -self.base_shadow * vis, mask=self.deckmask)

    def ill_at(self, X, Z):
        out = 0.0
        for zk in [-13.0, 9.0] + LAMP_Z:
            for xp, d in ((X_PAR_L, 1), (X_PAR_R, -1)):
                out += np.exp(-((X - (xp + d * 2.4)) ** 2 / (2 * 4.6 ** 2) + (Z - zk) ** 2 / (2 * 6.5 ** 2)))
        return min(out, 1.5) if Z < Z_BRIDGE else 0.55

    base_shadow = np.array([0.012, 0.016, 0.016], f32)

    def frame(self, phase):
        ph = float(phase % 1.0)
        img = self.base.copy()
        # haze: constant drift, cross-faded with itself one loop earlier
        hw, hh = W // 4, (self.hy1 - self.hy0) // 4
        acc = np.zeros((hh, hw), f32)
        for n, drift in self.hn:
            for (shift, wgt) in ((drift * ph, 1 - ph), (drift * (ph - 1.0), ph)):
                M = np.array([[1, 0, self.hpad + shift], [0, 1, 0]], np.float64)     # source x = x + pad + shift (stays inside the padded noise)
                acc += wgt * cv2.warpAffine(n, M, (hw, hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        a = cv2.resize(acc * 0.5, (W, self.hy1 - self.hy0), interpolation=cv2.INTER_CUBIC) * self.henv * 0.24
        band = img[self.hy0:self.hy1]
        band += (self.hcol[None, None, :] - band) * a[..., None]
        # windows that switch once on and once off during the loop (0.5 s fades)
        fd = 0.5 / SECONDS
        for w in self.wins:
            def edge(t0):
                d = (ph - t0) % 1.0
                return sstep(0.0, fd, d)
            ta, tb = w['ta'], w['tb']
            d_ab = (tb - ta) % 1.0
            d = (ph - ta) % 1.0
            s = float(sstep(0.0, fd, d) * (1.0 - sstep(d_ab, d_ab + fd, d)))
            # (the off fade always ends before the loop wraps back to ta: d_ab + fd < 1)
            if not w['on']:
                s = s
            else:
                s = 1.0 - s
            if s > 0.002:
                ox, oy, p = w['p']
                img[oy:oy + p.shape[0], ox:ox + p.shape[1]] += p * s
        # aviation lights: slow sin^2 breathing, never off
        for b in self.beacons:
            n = SECONDS / b['per']
            v = 0.22 + 0.78 * np.sin(np.pi * (n * ph + b['phi'])) ** 2
            c = b['col'] * (b['i'] * v)
            add_gauss(img, b['x'], b['y'], b['sig'], b['sig'], c)
            add_gauss(img, b['x'], b['y'], b['sig'] * 3.5, b['sig'] * 3.5, c * 0.10)
            add_gauss(img, b['x'], b['y'], b['sig'] * 10, b['sig'] * 10, c * 0.012, ext=3.1)
        # traffic, far to near
        items = []
        for ln in self.lanes:
            for c in ln['cars']:
                basez = (c['off'] + ln['dir'] * ln['P'] * ph) % ln['P']
                k = 0
                while basez + k * ln['P'] < 1560.0:
                    items.append((basez + k * ln['P'], ln, c))
                    k += 1
        items.sort(key=lambda it: -it[0])
        dph = 1.0 / NFRAMES
        for Z, ln, c in items:
            if Z < 2.8:
                continue
            v = ln['P'] * dph                                   # metres per frame
            X = ln['X'] + c['dx']
            spd = abs(F * X / Z - F * X / max(Z - v, 2.0)) + abs(F * EYE / Z - F * EYE / max(Z - v, 2.0))
            nsub = int(np.clip(round(spd / 2.5), 1, 20))
            zs = [Z + ln['dir'] * v * ((j + 0.5) / nsub - 0.5) for j in range(nsub)]     # exposure = one whole frame
            zs = [z for z in zs if z > 2.6]
            if not zs:
                continue
            self.body(img, ln, c, zs)
            for zz in zs:
                self.car(img, ln, c, zz, 1.0 / len(zs), body=False)
        np.maximum(img, 0, out=img)
        c = 1.0 - np.exp(-img)
        return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(f32)


# ----------------------------------------------------------------------------
# output helpers (same encoding as the other Takau Deep wallpapers)
# ----------------------------------------------------------------------------
_drng = np.random.default_rng(SEED + 2)
DITH = (_drng.random((H, W, 3), f32) + _drng.random((H, W, 3), f32) - 1.0)   # static TPDF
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


CROPS = dict(skyline=(500, 110, 1560, 800), tower85=(660, 110, 600, 760), twin=(1500, 240, 600, 660), road=(960, 820, 900, 520),
             left=(0, 500, 900, 760), right=(1660, 500, 900, 760), deck=(0, 1050, 1500, 550), vp=(1180, 800, 460, 290), lamp=(300, 180, 480, 1020), csc=(60, 380, 760, 560))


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
        a = R.frame(0.0)
        f0 = to_png8(a)
        save_png(out + '/full.png', f0)
        save_png(out + '/half.png', cv2.resize(f0, (1280, 800), interpolation=cv2.INTER_AREA))
        for k, (x, y, w, h) in CROPS.items():
            save_png(out + '/crop_%s.png' % k, f0[y:y + h, x:x + w])
        save_png(out + '/phase037.png', cv2.resize(to_png8(R.frame(0.37)), (1280, 800), interpolation=cv2.INTER_AREA))
        n = 8
        t = time.time()
        th = [cv2.resize(to_png8(R.frame(i / n)), (640, 400), interpolation=cv2.INTER_AREA) for i in range(n)]
        print('frame time %.2fs' % ((time.time() - t) / n), file=sys.stderr)
        save_png(out + '/contact.png', np.vstack([np.hstack(th[0:4]), np.hstack(th[4:8])]))
        b = R.frame(1.0 / NFRAMES)
        z = R.frame(1.0 - 1.0 / NFRAMES)
        e = R.frame(1.0)
        d1 = np.abs(b - a)
        dz = np.abs(a - z)
        print('loop check: |f(1)-f(0)| max %.6f ; step 0->1 max %.4f mean %.6f ; step 383->0 max %.4f mean %.6f'
              % (float(np.abs(e - a).max()), float(d1.max()), float(d1.mean()), float(dz.max()), float(dz.mean())), file=sys.stderr)
        save_png(out + '/diff_1frame_x30.png', cv2.resize((np.clip(d1 * 30, 0, 1) * 255).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_AREA))
        c = R.frame(0.25)
        save_png(out + '/diff_quarter_x4.png', cv2.resize((np.clip(np.abs(c - a) * 4, 0, 1) * 255).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_AREA))
    elif mode == 'preview':
        out = sys.argv[2]
        step = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        div = int(sys.argv[4]) if len(sys.argv) > 4 else 2
        R = Renderer()
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W // div, H // div),
               '-r', str(FPS // step), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '2', out]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(0, NFRAMES, step):
            f = to_png8(R.frame(i / NFRAMES))
            p.stdin.write(cv2.resize(f, (W // div, H // div), interpolation=cv2.INTER_AREA).tobytes())
        p.stdin.close()
        p.wait()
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
