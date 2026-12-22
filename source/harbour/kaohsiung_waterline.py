#!/usr/bin/env python3
"""Kaohsiung Harbour at the waterline -- animated wallpaper, drawn entirely by code.

Usage (python = the Python of a virtual environment with the packages in source/README.md):
  kaohsiung_waterline.py still  OUT.png [phase]        one 2560x1600 frame (8 bit, dithered)
  kaohsiung_waterline.py sheet  OUTDIR                 stills, crops, contact sheet, diffs
  kaohsiung_waterline.py landmarks OUTDIR              frame 0 + full-resolution crops of the landmarks
  kaohsiung_waterline.py bake   OUT.png                the far scene only (2x, no GL), for checking shapes
  kaohsiung_waterline.py preview OUT.mp4 [step] [div]  small quick preview (x264)
  kaohsiung_waterline.py video  OUT.mp4 [nframes]      full 2560x1600 HEVC Main10 loop

Everything is deterministic (fixed seeds).  The view is a composite in the real
left-to-right order seen from the Third Canal looking east: Pier-2 warehouses, Dagang
Bridge, Kaohsiung Music Center, 85 Sky Tower (see "geometry of the view").
The static far scene (sky, city, landmarks, canal banks) is rasterised once with numpy/OpenCV at 4x and kept
at 2x; a fragment shader then draws every frame: the far scene, its wave-broken
reflection, the meniscus and the deep water.  All motion is a function of
phase = frame / N with whole numbers of cycles, so the loop is exact.
"""
import os, sys, subprocess, time
import numpy as np
import cv2
import moderngl

W, H = 2560, 1600
HOR = 536.0            # horizon row (px from top)
WL0 = 728.0            # mean waterline row
FPS = 24
SECONDS = 16
NFRAMES = FPS * SECONDS
SS = 4                 # supersampling of the vector bake
W4, H4 = W * SS, int(HOR) * SS
W2, H2 = W * 2, int(HOR) * 2
SEED = 85


def lin(hexs):
    c = np.array([int(hexs[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


ABYSS = lin('#06141c')
TEAL = lin('#0d3440')
CYAN = lin('#4fd6d2')
AMBER = lin('#f2b35e')
CORAL = lin('#f27a5e')
WARMW = np.array([1.0, 0.78, 0.50], np.float32)
COOLW = np.array([0.55, 0.90, 0.95], np.float32)
EG = 6.0               # emission value represented by 65535

# ----------------------------------------------------------------------------
# vector drawing helpers (coordinates: x in px, h = px above the horizon)
# ----------------------------------------------------------------------------
SH = 4


def _pt(x, h):
    return (int(round((x * SS - 0.5) * 16)), int(round(((HOR - h) * SS - 0.5) * 16)))


def poly(img, pts, val=255):
    a = np.array([_pt(x, h) for x, h in pts], np.int32)
    cv2.fillPoly(img, [a], val, lineType=cv2.LINE_AA, shift=SH)


def rect(img, x0, x1, h0, h1, val=255):
    poly(img, [(x0, h0), (x1, h0), (x1, h1), (x0, h1)], val)


def line(img, a, b, t, val=255):
    cv2.line(img, _pt(*a), _pt(*b), val, thickness=max(1, int(round(t * SS))),
             lineType=cv2.LINE_AA, shift=SH)


def ecol(c, i):
    v = np.clip(np.asarray(c, np.float32) * i / EG, 0, 1) * 65535
    return (float(v[0]), float(v[1]), float(v[2]))


def lamp(E, x, h, r, c, i):
    cv2.circle(E, _pt(x, h), int(round(r * SS * 16)), ecol(c, i), -1, cv2.LINE_AA, shift=SH)


def erect(E, x0, x1, h0, h1, c, i):
    a = np.array([_pt(x0, h0), _pt(x1, h0), _pt(x1, h1), _pt(x0, h1)], np.int32)
    cv2.fillPoly(E, [a], ecol(c, i), lineType=cv2.LINE_AA, shift=SH)


def vnoise(rng, w, h, cx, cy):
    g = rng.random((cy + 3, cx + 3)).astype(np.float32)
    big = cv2.resize(g, (w + 2 * (w // cx + 1), h + 2 * (h // cy + 1)), interpolation=cv2.INTER_CUBIC)
    oy, ox = h // cy + 1, w // cx + 1
    return big[oy:oy + h, ox:ox + w]


def fbm1(rng, n, cells, octs=5, gain=0.5):
    out = np.zeros(n, np.float32)
    a, tot = 1.0, 0.0
    for o in range(octs):
        c = cells * 2 ** o
        g = rng.random(c + 3).astype(np.float32)
        xs = np.linspace(1, c + 1, n)
        i = np.floor(xs).astype(int)
        f = xs - i
        f = f * f * (3 - 2 * f)
        out += a * (g[i] * (1 - f) + g[i + 1] * f)
        tot += a
        a *= gain
    return out / tot


# ----------------------------------------------------------------------------
# the static far scene
# ----------------------------------------------------------------------------
def sky_rgb(x, h):
    """x: [1,W] or scalar array, h: [H,1].  linear RGB."""
    t = np.clip(h / HOR, 0, 1)
    zen = ABYSS * 0.80
    hor = TEAL * 0.80 + ABYSS * 0.3
    k = np.exp(-t * 3.6)
    col = zen[None, None, :] + (hor - zen)[None, None, :] * k[..., None]
    # light domes over the city behind the bay and over Yancheng (left)
    g1 = np.exp(-((x - 1420.0) / 660.0) ** 2) * np.exp(-t * 7.5)
    g2 = np.exp(-((x - 600.0) / 520.0) ** 2) * np.exp(-t * 9.0)
    g3 = np.exp(-((x - 1250.0) / 900.0) ** 2) * np.exp(-t * 14.0)
    g1 = g1 + 1.0 * np.exp(-((x - T85_X) / 300.0) ** 2) * np.exp(-t * 3.2)
    dome = (AMBER * 0.016 + TEAL * 0.25)
    col = col + (g1 * 1.9 + g2 * 1.0 + g3 * 0.8)[..., None] * dome[None, None, :]
    return col.astype(np.float32)


def crane(mask, E, dyn, rng, x0, s, d, boom_up, haze_dim=1.0, beacon=False):
    """Ship-to-shore gantry crane in side view. s = height of the A-frame apex."""
    def q(u, v):
        return (x0 + d * u * s, v * s)
    t = 0.020 * s
    gy = 0.56
    # legs, sill, portal beam, bracing
    for u in (-0.115, 0.115):
        line(mask, q(u, 0), q(u, gy), t * 1.15)
        rect(mask, x0 + d * u * s - t * 1.3, x0 + d * u * s + t * 1.3, 0, 0.035 * s)
    line(mask, q(-0.115, 0.045), q(0.115, 0.045), t * 0.9)
    line(mask, q(-0.115, 0.27), q(0.115, 0.27), t * 0.9)
    line(mask, q(-0.115, 0.27), q(0.115, gy - 0.02), t * 0.55)
    line(mask, q(0.115, 0.27), q(-0.115, gy - 0.02), t * 0.55)
    line(mask, q(-0.115, 0.045), q(0.0, 0.27), t * 0.4)
    line(mask, q(0.115, 0.045), q(0.0, 0.27), t * 0.4)
    # main girder + backreach (a truss: two chords and diagonals)
    gt = 0.042
    ua, ub = -0.44, 0.15
    line(mask, q(ua, gy), q(ub, gy), t * 0.9)
    line(mask, q(ua, gy + gt), q(ub, gy + gt), t * 0.9)
    n = 12
    for i in range(n):
        u0 = ua + (ub - ua) * i / n
        u1 = ua + (ub - ua) * (i + 1) / n
        line(mask, q(u0, gy), q(u1, gy + gt), t * 0.3)
        line(mask, q(u1, gy + gt), q(u1, gy), t * 0.3)
    # machinery house, apex frame
    rect(mask, min(q(-0.36, 0)[0], q(-0.17, 0)[0]), max(q(-0.36, 0)[0], q(-0.17, 0)[0]),
         (gy + gt) * s, (gy + gt + 0.075) * s)
    apex = q(0.09, 1.0)
    line(mask, q(0.115, gy + gt), apex, t * 0.8)
    line(mask, q(-0.115, gy + gt), apex, t * 0.7)
    line(mask, q(-0.115, gy + gt), q(-0.02, 0.80), t * 0.35)
    line(mask, q(0.115, gy + gt), q(-0.02, 0.80), t * 0.35)
    line(mask, apex, q(ua + 0.02, gy + gt), t * 0.32)           # backstay
    line(mask, apex, q(0.09, 1.07), t * 0.3)                     # mast
    # boom
    L = 0.70
    ang = np.deg2rad(78.0 if boom_up else 0.0)
    hx, hy = 0.15, gy + gt * 0.5
    ca, sa = np.cos(ang), np.sin(ang)

    def bq(l, o):
        return q(hx + l * ca - o * sa, hy + l * sa + o * ca)
    line(mask, bq(0, -gt / 2), bq(L, -gt / 2), t * 0.8)
    line(mask, bq(0, gt / 2), bq(L, gt * 0.2), t * 0.8)
    nb = 14
    for i in range(nb):
        l0, l1 = L * i / nb, L * (i + 1) / nb
        line(mask, bq(l0, -gt / 2), bq(l1, gt / 2 * (1 - 0.8 * (i + 1) / nb) + 0.0), t * 0.28)
    for l in (0.36, 0.66):
        line(mask, apex, bq(L * l / 0.70, gt * 0.3), t * 0.28)   # forestays
    if not boom_up:
        # trolley, cab and hoist ropes with spreader
        ut = 0.40
        rect(mask, min(q(ut - 0.03, 0)[0], q(ut + 0.03, 0)[0]), max(q(ut - 0.03, 0)[0], q(ut + 0.03, 0)[0]),
             (gy - 0.045) * s, (gy - 0.005) * s)
        for du in (-0.02, 0.02):
            line(mask, q(ut + du, gy - 0.04), q(ut + du, 0.30), t * 0.16)
        rect(mask, min(q(ut - 0.045, 0)[0], q(ut + 0.045, 0)[0]), max(q(ut - 0.045, 0)[0], q(ut + 0.045, 0)[0]),
             0.285 * s, 0.30 * s)
    else:
        rect(mask, min(q(0.02, 0)[0], q(0.07, 0)[0]), max(q(0.02, 0)[0], q(0.07, 0)[0]),
             (gy - 0.045) * s, (gy - 0.005) * s)
    # lights: sodium floods under the girder and on the legs, beacons
    lr = max(0.42, 0.0045 * s)
    fl = []
    for u in (-0.40, -0.28, -0.12, 0.0, 0.12):
        fl.append(q(u, gy - 0.012))
    for u in (-0.115, 0.115):
        fl.append(q(u, 0.27 + 0.012))
        fl.append(q(u * 1.0, 0.10))
    if boom_up:
        for l in (0.2, 0.42, 0.62):
            fl.append(bq(l, -gt * 0.9))
    else:
        for l in (0.12, 0.3, 0.48, 0.64):
            fl.append(bq(l, -gt * 0.9))
    for (fx, fh) in fl:
        lamp(E, fx, fh, lr, AMBER, rng.uniform(1.2, 3.2) * haze_dim)
    lamp(E, *q(-0.26, gy + gt + 0.04), lr * 0.8, WARMW, 1.2 * haze_dim)
    top = bq(L, 0.0) if boom_up else q(0.09, 1.07)
    if beacon:
        dyn.append(dict(x=top[0], h=top[1] + 0.6, sig=0.85, col=CORAL * np.array([1.0, 0.75, 0.75]),
                        i=3.2, mode=1, n=5, phi=rng.random(), amp=0.0))
    else:
        lamp(E, top[0], top[1] + 0.5, lr * 0.75, CORAL, 1.6 * haze_dim)
    if boom_up:
        a2 = q(0.09, 1.07)
        lamp(E, a2[0], a2[1] + 0.4, lr * 0.65, CORAL, 1.1 * haze_dim)


def city(mask, E, rng, xa, xb, hfun, wr, gap_p, dim, win=1.0, lit=1.0):
    x = xa
    while x < xb:
        w = rng.uniform(*wr)
        if rng.random() < gap_p:
            x += w * 0.6
            continue
        h = hfun(x + w / 2) * rng.uniform(0.42, 1.0)
        if h < 3:
            x += w
            continue
        rect(mask, x, x + w, 0, h)
        style = rng.integers(0, 6)
        xc = x + w / 2
        if style == 1 and w > 9:
            ins = w * rng.uniform(0.15, 0.3)
            rect(mask, x + ins, x + w - ins, h, h + rng.uniform(2, 7))
        elif style == 2:
            line(mask, (xc + rng.uniform(-w / 4, w / 4), h), (xc + rng.uniform(-w / 4, w / 4), h + rng.uniform(5, 16)), 0.45)
        elif style == 3 and w > 7:
            tx = x + rng.uniform(1, w - 5)
            rect(mask, tx, tx + rng.uniform(2.5, 4.5), h, h + rng.uniform(1.5, 3.5))
        elif style == 4 and w > 12:
            rect(mask, x + w * 0.1, x + w * 0.9, h, h + 1.5)
            rect(mask, x + w * 0.3, x + w * 0.7, h, h + 3.5)
        # windows
        fp = rng.uniform(2.7, 3.5) * win
        bp = rng.uniform(2.5, 3.8) * win
        p = rng.choice([0.02, 0.06, 0.12, 0.26], p=[0.30, 0.38, 0.22, 0.10]) * lit
        r = rng.random()
        base = AMBER if r < 0.58 else (WARMW if r < 0.86 else COOLW)
        nf = int((h - 2.5) / fp)
        nbay = int((w - 1.6) / bp)
        if nf > 0 and nbay > 0:
            m = rng.random((nf, nbay)) < p
            if rng.random() < 0.18 and nf > 3:            # a lit floor or two
                m[rng.integers(0, nf)] |= rng.random(nbay) < 0.75
            x0 = x + (w - nbay * bp) / 2
            for f, b in zip(*np.nonzero(m)):
                wx = x0 + b * bp + bp * 0.22
                wh = 1.6 + f * fp
                erect(E, wx, wx + bp * 0.56, wh, wh + fp * 0.46, base, rng.uniform(0.25, 1.0) ** 1.5 * dim)
        if h > 70 and rng.random() < 0.7:
            lamp(E, xc, h + 1.0, 0.45, CORAL, 0.9 * dim)
        x += w + rng.uniform(-1.0, 2.5)


# ----------------------------------------------------------------------------
# geometry of the view
#
# A composite, not one photograph.  The left-to-right ORDER is the real one seen from the
# Penglai side of the Third Canal looking east (ref dagang-bridge/yam1.jpg): Pier-2 warehouses,
# Dagang Bridge, Kaohsiung Music Center, the city of Lingya, 85 Sky Tower.  The Music Center is
# seen from the west as in yam1 / views/nsq9 (tall tower left, low tower right, hall behind on
# the left) -- NOT the mirrored postcard view from the Love River bay.  Two liberties: the bridge
# is turned broadside and set further away (so 85 Sky Tower stays the tallest thing), and the far
# container cranes on the right are closer than in life.
# ----------------------------------------------------------------------------
PXDEG = 38.0
VIEW_C = 110.0


def bx(deg):
    return W / 2 + (deg - VIEW_C) * PXDEG


T85_X = 1900.0
T85_H = 8.8 * PXDEG            # roof, px above the water line
T85_FS = 0.93                  # horizontal squeeze of the wide face (slightly off face-on)
T85_SLOT = 0.042               # half width of the hollow slot (wiki01: slot = 18 % of the face width)
MC_HX, MC_HH = 1300.0, 166.0         # Music Center high tower (about half of 85's roof in frame)
MC_LX, MC_LH = 1386.0, 110.0         # low tower
MC_SX = 0.86                         # horizontal scale of the tower outlines
HALL_HW, HALL_H, HALL_WALL = 96.0, 56.0, 27.0
HALL_X = MC_HX - 12.0 - HALL_HW      # the dome meets the left flank of the high tower
BR_XA, BR_XB = 585.0, 955.0    # deck ends of the swing span
BR_X = BR_XA + 0.42 * (BR_XB - BR_XA)   # mast on the pivot pier: spans 42.5 m + 55 m
BR_DECK = 15.0                 # deck top above the water line (px)
BR_TOP = 180.0                 # mast tip (50 m; the span is 97.5 m)
QUAY = 10.5                    # quay wall height
PINK = lin('#e04fc8')
VIOLET = lin('#8f7bff')
WHITE = lin('#d3e6e6')
LEDG = np.array([0.55, 1.0, 0.78], np.float32)     # pale green-white of the eave LEDs
REDB = CORAL * np.array([1.0, 0.75, 0.75], np.float32)
NEUW = lin('#e8f0ee')


def eline(E, a, b, t, c, i):
    cv2.line(E, _pt(*a), _pt(*b), ecol(c, i), thickness=max(1, int(round(t * SS))),
             lineType=cv2.LINE_AA, shift=SH)


def epolyline(E, pts, t, c, i):
    a = np.array([_pt(x, h) for x, h in pts], np.int32)
    cv2.polylines(E, [a], False, ecol(c, i), thickness=max(1, int(round(t * SS))),
                  lineType=cv2.LINE_AA, shift=SH)


def disc(img, x, h, r, val=255):
    cv2.circle(img, _pt(x, h), int(round(r * SS * 16)), val, -1, cv2.LINE_AA, shift=SH)


def eave(u0, v0, u1, v1, n=9, p=2.3):
    """Concave up-curled eave from the flat end (u0, v0) to the horn tip (u1, v1)."""
    t = np.linspace(0, 1, n)
    return [(u0 + (u1 - u0) * a, v0 + (v1 - v0) * a ** p) for a in t]


def t85_shapes():
    """85 Sky Tower, wide face.  Units of roof height; returns polygons and LED polylines.
    Measured on refs wiki01 / wiki_night: podium to 0.12, slot 0.12-0.355, wing tops sweep from 0.53
    at the shaft up to 0.575 at the outer corner (inside the wall line), shaft parapet concave."""
    cx, Hh = T85_X, T85_H

    def P(u, v):
        return (cx + u * Hh * T85_FS, v * Hh)
    polys, leds, tips = [], [], []
    for s in (-1, 1):
        # the wing: slot side, then a concave sweep over its full width up to the outer corner
        e1 = eave(0.092, 0.537, 0.232, 0.575, 14, 2.7)
        polys.append([P(s * T85_SLOT, 0), P(s * 0.232, 0)] + [P(s * u, v) for u, v in e1[::-1]]
                     + [P(s * 0.092, 0.355), P(s * T85_SLOT, 0.355)])
        leds.append([P(s * u, v) for u, v in e1])
        tips.append(P(s * 0.229, 0.575))
        tips.append(P(s * 0.090, 0.966))
    polys.append([P(-0.275, 0), P(0.275, 0), P(0.275, 0.105), P(0.245, 0.12), P(-0.245, 0.12), P(-0.275, 0.105)])   # podium
    # shaft + transfer floors, ending in a shallow concave parapet that rises to both corners
    ua = np.linspace(-0.092, 0.092, 17)
    par = [(u, 0.946 + 0.021 * abs(u / 0.092) ** 3.0) for u in ua]
    polys.append([P(-0.092, 0.355), P(0.092, 0.355)] + [P(u, v) for u, v in par[::-1]])
    leds.append([P(u, v) for u, v in par])
    # the low roof behind the parapet: small, set back, unlit
    polys.append([P(-0.058, 0.94), P(0.058, 0.94), P(0.012, 0.992), P(-0.012, 0.992)])
    return polys, leds, tips, P


def hexgrid(X, Y, size):
    """Flat-top hexagon grid. Returns distance to the cell edge (px), cell hash in [0,1), local dx, dy."""
    q = (2.0 / 3.0 * X) / size
    r = (-1.0 / 3.0 * X + np.sqrt(3.0) / 3.0 * Y) / size
    x3, z3 = q, r
    y3 = -x3 - z3
    rx, ry, rz = np.rint(x3), np.rint(y3), np.rint(z3)
    dxq, dyq, dzq = np.abs(rx - x3), np.abs(ry - y3), np.abs(rz - z3)
    fx = (dxq > dyq) & (dxq > dzq)
    fz = (~fx) & (dzq > dyq)
    rx = np.where(fx, -ry - rz, rx)
    rz = np.where(fz, -rx - ry, rz)
    cxh = size * 1.5 * rx
    cyh = size * np.sqrt(3.0) * (rz + rx / 2.0)
    dx, dy = X - cxh, Y - cyh
    d = np.maximum(np.abs(dy), np.maximum(np.abs(0.866025 * dx + 0.5 * dy), np.abs(0.866025 * dx - 0.5 * dy)))
    hsh = np.modf(np.abs(np.sin(rx * 127.1 + rz * 311.7 + 1.3) * 43758.5453))[0]
    return size * 0.866025 - d, hsh.astype(np.float32), dx, dy


def trigrid(X, Y, per, lw):
    """Triangular lattice (three line families, parallel to the edges of hexgrid). 1 on a line."""
    out = 0.0
    for f in (Y, 0.866025 * X + 0.5 * Y, 0.866025 * X - 0.5 * Y):
        a = f / per
        d = np.abs(a - np.rint(a)) * per
        out = np.maximum(out, np.clip(1.0 - (d - lw * 0.5) / 0.6, 0, 1))
    return out


# Music Center from the west (refs dagang-bridge/yam1, views/nsq9).  Each tower is a stack of
# hexagonal-prism blocks: straight edges only (vertical, horizontal, 60 deg chamfers), with
# step-backs.  (dx, h) in px from the tower foot; bands = (h0, h1, x of the prism's front corner).
MC_TOWERS = (
    (MC_HX, ((-30, 0), (-30, 41), (-39, 49), (-39, 82), (-48, 97), (-48, 139), (-32, 166), (20, 166),
             (20, 155), (40, 155), (53, 133), (53, 101), (43, 84), (43, 56), (34, 48), (34, 0)),
     ((0, 46, 8), (46, 83, 14), (83, 166, 24))),
    (MC_LX, ((-26, 0), (-26, 38), (-33, 45), (-33, 78), (-15, 110), (12, 110), (25, 88), (25, 75),
             (40, 66), (40, 41), (52, 33), (52, 0)),
     ((0, 36, 30), (36, 70, 20), (70, 110, 6))),
)
# hexagonal openings: a staggered column down the head of the tall tower, two on the low tower
# (tower, dx, h, size, kind 1 white / 2 gold)
MC_WIN = tuple((0, (2.0 if k % 2 == 0 else 12.5), 156.0 - 10.6 * k, 5.3, 2 if k in (1, 6) else 1) for k in range(9)) \
    + ((1, 3.0, 92.0, 7.6, 2), (1, -8.4, 85.4, 7.6, 2))


def desat(c, k, g=1.0):
    lum = float(c @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    return ((c * (1 - k) + lum * k) * g).astype(np.float32)

MCP = desat(PINK, 0.30, 0.80)       # Music Center wash: magenta / violet, toned down for the theme
MCV = desat(VIOLET, 0.30, 0.80)


def hexpts(x, h, size):
    return [(x + size * np.cos(k * np.pi / 3), max(0.0, h + size * np.sin(k * np.pi / 3))) for k in range(6)]


def build_scene():
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    xs2 = (np.arange(W2, dtype=np.float32) + 0.5) / 2.0
    hs2 = (np.arange(H2, dtype=np.float32) + 0.5) / 2.0       # row j <-> height above horizon
    X = xs2[None, :]
    Hh_ = hs2[:, None]
    C = sky_rgb(X, Hh_)
    # thin strata of cloud, lit faintly from below
    cl = np.zeros((H2, W2), np.float32)
    a = 1.0
    for cxn, cyn in ((5, 7), (11, 16), (23, 34), (47, 70)):
        cl += a * vnoise(rng, W2, H2, cxn, cyn)
        a *= 0.5
    cl /= 1.875
    cl = np.clip((cl - 0.50) / 0.22, 0, 1)
    cl = cl * cl * (3 - 2 * cl)
    tt = Hh_ / HOR
    env = np.clip((tt - 0.10) / 0.12, 0, 1) * np.clip((0.80 - tt) / 0.30, 0, 1)
    cl = cl * env
    glowx = 0.55 + 0.9 * np.exp(-((X - 1750.0) / 800.0) ** 2) + 0.4 * np.exp(-((X - 700.0) / 600.0) ** 2)
    C += (cl * glowx * np.exp(-tt * 2.2))[..., None] * (TEAL * 0.22 + AMBER * 0.0035)[None, None, :]
    hazecol = sky_rgb(X, np.array([[3.0]], np.float32))[0]     # [W2,3]
    sil = ABYSS * 0.42

    E = np.zeros((H4, W4, 3), np.uint16)
    Ex = np.zeros((H2, W2, 3), np.float32)       # procedural emission at 2x (row 0 = horizon)
    dyn = []

    def flush(mask, haze, extra=None, ground=0.35):
        m2 = cv2.resize(mask, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m2 = m2[::-1]                                         # row 0 = horizon
        hz = haze + (1 - haze) * ground * np.exp(-Hh_ / 24.0)
        col = sil[None, None, :] * (1 - hz)[..., None] + hazecol[None, :, :] * hz[..., None]
        if extra is not None:
            col = col + extra
        C[:] = C + (col - C) * m2[..., None]
        Ex[:] = Ex * (1.0 - m2)[..., None]
        return m2

    def occlude(mask):
        E[mask > 96] = 0

    def win2(x0, x1, h0, h1):
        """Window of the 2x grid: slices and coordinate arrays (px, height)."""
        i0, i1 = max(0, int(x0 * 2)), min(W2, int(x1 * 2) + 1)
        j0, j1 = max(0, int(h0 * 2)), min(H2, int(h1 * 2) + 1)
        return (slice(j0, j1), slice(i0, i1)), xs2[None, i0:i1], hs2[j0:j1, None]

    x1 = np.arange(W4, dtype=np.float32) / SS

    # --- far ridge (the hills far to the east; Shoushan is behind the viewer) ---
    pr = 10 + 26 * fbm1(rng, W4, 5, 6, 0.55) ** 1.3 + 1.2 * fbm1(rng, W4, 300, 3)
    pr *= 0.55 + 0.45 * np.exp(-((x1 - 1250) / 1100) ** 2)
    m = np.zeros((H4, W4), np.uint8)
    pts = np.stack([x1, np.maximum(pr, 0)], 1)
    a_ = np.array([_pt(x, h) for x, h in pts[::2]] + [_pt(W + 2, -2), _pt(-2, -2)], np.int32)
    cv2.fillPoly(m, [a_], 255, lineType=cv2.LINE_AA, shift=SH)
    flush(m, 0.62)
    slot_hw = T85_SLOT * T85_H * T85_FS
    # --- far city ----------------------------------------------------------
    def env_far(x):
        return 10 + 30 * np.exp(-((x - 1760) / 620) ** 2) + 8 * np.exp(-((x - 380) / 380) ** 2)
    m = np.zeros((H4, W4), np.uint8)
    city(m, E, rng, 0, 2560, env_far, (6, 19), 0.10, 0.55, win=0.8, lit=0.9)
    flush(m, 0.62)
    # --- mid city with a few taller towers ----------------------------------
    def env_mid(x):
        return 22 + 42 * np.exp(-((x - 1790) / 380) ** 2) + 16 * np.exp(-((x - 250) / 300) ** 2)
    m = np.zeros((H4, W4), np.uint8)
    Ebak = E.copy()
    E[:] = 0
    city(m, E, rng, 0, 2560, env_mid, (8, 26), 0.16, 0.85, win=1.0)
    for (tx, tw, th) in ((1664, 26, 128), (1724, 20, 96), (2026, 24, 122), (2086, 19, 88), (1560, 22, 100),
                         (1498, 18, 72), (2172, 22, 84), (2252, 18, 70), (318, 26, 100), (436, 20, 84),
                         (196, 22, 78), (60, 20, 66), (2404, 22, 76), (1028, 18, 62)):
        city(m, E, rng, tx, tx + tw - 1, lambda x, th=th: th / 0.9, (tw, tw + 0.1), 0.0, 0.9, win=1.0, lit=0.8)
    # nothing of the near city stands in the slot of 85 Sky Tower: the sky and the far lights show through
    sr0, sr1 = int((HOR - 0.36 * T85_H) * SS), int((HOR - 0.115 * T85_H) * SS)
    sc0, sc1 = int((T85_X - slot_hw - 3) * SS), int((T85_X + slot_hw + 3) * SS)
    m[sr0:sr1, sc0:sc1] = 0
    E[sr0:sr1, sc0:sc1] = 0
    keep = m <= 96
    np.maximum(E, Ebak * keep[..., None].astype(np.uint16), out=E)
    del Ebak, keep
    flush(m, 0.40)
    (sj, si), swx, swh = win2(T85_X - slot_hw, T85_X + slot_hw, 0.12 * T85_H, 0.355 * T85_H)
    C[sj, si] += (0.5 + 0.5 * np.exp(-(swh - 0.12 * T85_H) / 40.0))[..., None] * (TEAL * 0.025 + AMBER * 0.004)[None, None, :]

    # --- 85 Sky Tower -------------------------------------------------------
    polys, leds, tips, P = t85_shapes()
    m = np.zeros((H4, W4), np.uint8)
    for p in polys:
        poly(m, p)
    # the hollow slot between the legs (podium roof up to the transfer floors)
    poly(m, [P(-T85_SLOT, 0.12), P(T85_SLOT, 0.12), P(T85_SLOT, 0.355), P(-T85_SLOT, 0.355)], 0)
    cx, TH = T85_X, T85_H
    line(m, (cx, 0.98 * TH), (cx, 1.088 * TH), 0.5)
    line(m, (cx, 0.98 * TH), (cx, 1.045 * TH), 1.0)
    for v, hw in ((1.004, 2.2), (1.018, 1.8), (1.032, 1.4)):
        rect(m, cx - hw, cx + hw, v * TH - 0.45, v * TH + 0.45)
    occlude(m)
    # facade: dark teal glass, bronze mullions, lighter panels on the legs, dark mechanical bands
    u = (X - cx) / (TH * T85_FS)
    v = Hh_ / TH
    au = np.abs(u)
    mull = 0.5 + 0.5 * np.cos((X - cx) * 2 * np.pi / 3.3)
    floors = 0.5 + 0.5 * np.cos(v * 2 * np.pi * 85.0 / 2.0)
    shaft = (au < 0.092) & (v > 0.355)
    band = (au < 0.062) & (v > 0.43)                           # bronze centre band of the shaft
    panel = (au > 0.050) & (au < 0.205) & (v > 0.15) & (v < 0.44) & (np.abs(au - 0.128) > 0.009)
    mech = ((np.abs(v - 0.372) < 0.017) | (np.abs(v - 0.555) < 0.008) | (np.abs(v - 0.705) < 0.008)
            | (np.abs(v - 0.865) < 0.007)) & (au < 0.092) | ((np.abs(v - 0.30) < 0.007) & (au > 0.04))
    side = 0.80 + 0.20 * np.tanh(-u * 7.0)                     # the west-facing side catches the harbour light
    wash = (0.45 + 0.55 * mull) * (0.80 + 0.20 * floors) * side * np.where(mech, 0.25, 1.0)
    glass = 0.045 + 0.12 * shaft + 0.05 * panel
    extra = (wash * glass)[..., None] * (TEAL * 1.0 + CYAN * 0.05)[None, None, :] \
        + (wash * band * 0.012)[..., None] * AMBER[None, None, :]
    # green wash on the pyramid roof and the top of the shaft
    pyr = 0.07 * (v > 0.968) * (v < 0.99) * (au < 0.05)
    topw = np.clip((v - 0.84) / 0.10, 0, 1) ** 2 * (v <= 0.968)
    # floodlights on the leg roofs wash the foot of the free shaft green
    upl = np.exp(-np.clip(v - 0.535, 0, 1) / 0.10) * ((v > 0.535) & (au < 0.092))
    topw = topw + 1.6 * upl
    extra = extra + (pyr * 0.30 + topw * 0.035 * (0.5 + 0.5 * mull))[..., None] * (CYAN * 0.55 + LEDG * 0.30)[None, None, :]
    extra = extra + (np.exp(-Hh_ / 16.0) * 0.012)[..., None] * AMBER[None, None, :]
    # the free shaft is floodlit green-cyan from the leg roofs, brightest on one half of the face
    flood = ((u > 0.006) & (au < 0.092) & (v > 0.555) & (v < 0.945)) * (0.38 + 0.62 * np.exp(-np.clip(v - 0.555, 0, 1) / 0.20))
    extra = extra + (flood * (0.62 + 0.38 * mull) * (0.85 + 0.15 * floors) * np.where(mech, 0.45, 1.0))[..., None] \
        * (CYAN * 0.105 + LEDG * 0.012)[None, None, :]
    pod = ((v < 0.12) & (au < 0.275)).astype(np.float32)             # pale beige podium, dimly lit by the street
    extra = extra * (1 - 0.6 * pod)[..., None] + (pod * 0.020 * (0.6 + 0.4 * mull))[..., None] * (AMBER * 0.6 + WHITE * 0.4)[None, None, :]
    extra = extra * (au < 0.3)[..., None]
    flush(m, 0.07, extra.astype(np.float32), ground=0.15)
    del extra, wash, glass, mull, floors, u, v, au, pod
    for b in range(-20, 21):                                   # a few warm podium windows
        for f in range(1, 5):
            if abs(b) > 2 and rng.random() < 0.13:
                wx = cx + b * 0.0125 * TH * T85_FS
                erect(E, wx - 0.9, wx + 0.9, f * 0.024 * TH, f * 0.024 * TH + 1.6, AMBER, rng.uniform(0.15, 0.6))
    # a mostly dark building: a few short rows of lit windows, on the floor grid
    fp = TH / 85.0
    for s in (-1, 1):
        for f in range(12, 44):
            if rng.random() < 0.20:
                n = int(rng.integers(2, 6))
                b0 = int(rng.integers(0, 13 - n))
                c = COOLW if rng.random() < 0.55 else AMBER
                bi = rng.uniform(0.3, 0.8)
                for b in range(b0, b0 + n):
                    wx = cx + s * (0.054 + 0.0125 * b) * TH * T85_FS
                    erect(E, wx - 0.8, wx + 0.8, f * fp + 0.5, f * fp + 2.1, c, bi * rng.uniform(0.6, 1.0))
    for f in range(46, 79):
        if rng.random() < 0.15:
            n = int(rng.integers(2, 6))
            b0 = int(rng.integers(-5, 6 - n))
            c = COOLW if rng.random() < 0.6 else AMBER
            bi = rng.uniform(0.3, 0.8)
            for b in range(b0, b0 + n):
                wx = cx + b * 0.0155 * TH * T85_FS
                erect(E, wx - 0.8, wx + 0.8, f * fp + 0.5, f * fp + 2.1, c, bi * rng.uniform(0.6, 1.0))
    # LED lines on the curled eaves, the lit spire, red aircraft lights
    for pl in leds:
        epolyline(E, [(x, h + 0.4) for x, h in pl], 0.32, LEDG * 0.5 + WHITE * 0.5, 1.0)
    eline(E, (cx, 0.99 * TH), (cx, 1.085 * TH), 0.36, COOLW, 0.9)
    for (x, h) in tips:
        lamp(E, x, h + 0.9, 0.42, CORAL, 1.1)
    dyn.append(dict(x=cx, h=1.092 * TH, sig=0.8, col=REDB, i=3.0, mode=1, n=4, phi=0.37, amp=0.0))

    # --- Kaohsiung Music Center --------------------------------------------
    # hall: a shallow hexagon-tiled lens roof on a ring of V struts with lit glass behind,
    # joined to the left flank of the high tower
    m = np.zeros((H4, W4), np.uint8)
    xx = np.linspace(-HALL_HW, HALL_HW, 60)

    def hroof(d):
        return HALL_WALL + 2.5 + (HALL_H - HALL_WALL - 2.5) * np.clip(1 - (d / HALL_HW) ** 2, 0, 1) ** 0.75
    poly(m, [(HALL_X - HALL_HW + 9, 0), (HALL_X - HALL_HW - 3, HALL_WALL)] + [(HALL_X + d, hroof(d)) for d in xx]
         + [(HALL_X + HALL_HW + 3, HALL_WALL), (HALL_X + HALL_HW - 9, 0)])
    occlude(m)
    sl, wx_, wh_ = win2(HALL_X - HALL_HW - 5, HALL_X + HALL_HW + 5, 0, HALL_H + 2)
    capw = np.zeros((H2, W2), np.float32)
    capw[sl] = (wh_ > HALL_WALL) * (0.55 + 0.45 * np.clip((wh_ - HALL_WALL) / (HALL_H - HALL_WALL), 0, 1))
    m2 = flush(m, 0.14, capw[..., None] * (WHITE * 0.085 + VIOLET * 0.014)[None, None, :])
    del capw
    edge, hsh, _, _ = hexgrid(wx_ - HALL_X, (wh_ - HALL_WALL) * 2.6, 27.0)
    ln = np.clip(1.0 - (np.abs(edge) - 0.5) / 0.9, 0, 1) * (wh_ > HALL_WALL + 3.5)
    wallm = (wh_ < HALL_WALL) & (wh_ > QUAY)
    tz = (wh_ - QUAY) / (HALL_WALL - QUAY)                                   # 0 at the quay, 1 under the roof
    zig = np.abs(((wx_ - HALL_X) / 8.0) % 2.0 - 1.0)                        # V struts of the wall
    vs = np.clip(1.0 - np.abs(tz - zig) * (HALL_WALL - QUAY) / 1.3, 0, 1) * wallm
    rimh = np.clip(1.0 - np.abs(wh_ - (HALL_WALL + 1.2)) / 1.1, 0, 1)
    glassg = wallm * (0.085 + 0.05 * (1 - tz))
    Ex[sl] += m2[sl][..., None] * (ln[..., None] * AMBER * 0.17 + vs[..., None] * (WHITE * 0.22 + MCP * 0.10)
                                   + rimh[..., None] * WHITE * 0.20
                                   + glassg[..., None] * (WARMW * 0.85 + MCP * 0.15) * (1 - 0.7 * vs[..., None]))
    # towers: stacks of faceted hexagonal-prism blocks, a white triangulated lattice washed from
    # inside (magenta at the top, violet, teal at the foot)
    m = np.zeros((H4, W4), np.uint8)
    for ox, pts_, _ in MC_TOWERS:
        poly(m, [(ox + dx0 * MC_SX, h0) for dx0, h0 in pts_])
    occlude(m)
    m2 = flush(m, 0.10, (MCV * 0.010)[None, None, :])
    MCT = desat(CYAN, 0.25, 0.50)
    for ti, (ox, pts_, bands) in enumerate(MC_TOWERS):
        th_ = max(h0 for _, h0 in pts_)
        sl, wx_, wh_ = win2(ox - (50 if ti == 0 else 34), ox + (48 if ti == 0 else 50), 0, th_ + 2)   # the two windows must not overlap
        lx, ly = wx_ - ox, wh_ + 0.0 * wx_
        g = np.clip(ly / MC_HH, 0, 1)
        a1 = np.clip(g / 0.42, 0, 1)[..., None]
        a2 = np.clip((g - 0.42) / 0.50, 0, 1)[..., None]
        col = (MCT[None, None, :] * (1 - a1) + MCV[None, None, :] * a1) * (1 - a2) + MCP[None, None, :] * a2
        tri = np.zeros_like(ly)
        side = np.ones_like(ly)
        blk = np.ones_like(ly)
        seam = np.zeros_like(ly)
        for bi, (h0, h1, cxb) in enumerate(bands):
            inb = (ly >= h0) & (ly < h1)
            cxs = cxb * MC_SX
            t_ = trigrid(lx - cxs, ly - h0, 7.6, 0.85)                       # the lattice starts again on every block
            tri = np.where(inb, t_, tri)
            side = np.where(inb, np.where(lx > cxs, 0.40, 1.0), side)        # the face turned away from the light
            blk = np.where(inb, (1.0, 0.72, 0.92, 0.8)[(bi + ti) % 4], blk)
            seam = np.maximum(seam, inb * np.clip(1.0 - np.abs(lx - cxs) / 0.8, 0, 1))        # prism corner
            seam = np.maximum(seam, np.clip(1.0 - np.abs(ly - h1 + 0.8) / 0.9, 0, 1) * (ly < h1))   # block top
            seam = np.maximum(seam, np.clip(1.0 - np.abs(ly - h0 - 0.8) / 0.9, 0, 1) * (ly >= h0) * (h0 > 0))
        upl = 0.80 + 0.35 * np.exp(-ly / 40.0)                             # uplights at the foot
        wash = (0.092 * blk * side * upl)[..., None] * col
        lat = ((tri * 0.15 + seam * 0.30) * (0.55 + 0.45 * side))[..., None] * (col * 0.50 + WHITE[None, None, :] * 0.50)
        em = (wash + lat).astype(np.float32)
        for (tw_, dx0, hc, size, kind) in MC_WIN:
            if tw_ != ti:
                continue
            qx, qy = lx - dx0, ly - hc
            d = np.maximum(np.abs(qy), np.maximum(np.abs(0.866025 * qx + 0.5 * qy), np.abs(0.866025 * qx - 0.5 * qy)))
            e_ = size * 0.866025 - d
            r_ = np.clip(1.0 - (e_ - 0.7) / 0.7, 0, 1)
            cw = NEUW if kind == 1 else AMBER
            val = (r_ * (0.55 if kind == 1 else 0.75) + 0.05)[..., None] * cw[None, None, :]
            em = np.where((e_ > 0)[..., None], val.astype(np.float32), em)
        Ex[sl] += m2[sl][..., None] * em
    for ox, pts_, _ in MC_TOWERS:                                       # the lit outer edges of the blocks
        epolyline(E, [(ox + dx0 * MC_SX, h0) for dx0, h0 in pts_], 0.28, WHITE * 0.6 + MCP * 0.4, 0.26)
    # slow breathing of the LED wash
    dyn.append(dict(x=MC_HX, h=0.62 * MC_HH, sig=14.0, col=MCP, i=0.009, mode=0, n=1, phi=0.10, amp=0.55))
    dyn.append(dict(x=MC_LX, h=0.50 * MC_LH, sig=11.0, col=MCV, i=0.009, mode=0, n=2, phi=0.55, amp=0.50))

    # --- far cranes of the container terminals to the south (right) ----------
    m = np.zeros((H4, W4), np.uint8)
    Etmp = np.zeros_like(E)
    for (x0, s, up) in ((2196, 60, True), (2262, 66, True), (2330, 62, False), (2392, 68, True)):
        crane(m, Etmp, dyn, rng, x0, s, -1, up, haze_dim=0.5)
    occlude(m)
    np.maximum(E, Etmp, out=E)
    flush(m, 0.46)

    # --- Dagang Bridge -----------------------------------------------------
    # side view (refs dagang-bridge/playturn8, bobby1, forgemind_night1): low flat deck, a straight
    # lattice mast on the pivot pier, and the canopy: two white ribbons that rise steeply on the
    # short arm, peak just past the mast and run down the long arm in an S, crossing near its end.
    xm, dk = BR_X, BR_DECK
    BL = BR_XB - BR_XA
    mh = BR_TOP - dk
    xpk, xs_, xe_, CANH = xm + 0.06 * BL, xm - 0.21 * BL, xm + 0.53 * BL, 0.26 * mh

    def wing(x, x0, xp, x1, pl, pr):
        x = np.asarray(x, np.float32)
        s_ = np.clip((x - x0) / (xp - x0), 0, 1)
        r_ = np.clip((x - xp) / (x1 - xp), 0, 1)
        left = (s_ * s_ * (3 - 2 * s_)) ** pl
        right = (0.5 + 0.5 * np.cos(np.pi * r_)) ** pr
        return np.where(x < xp, left, right)

    def fA(x):                       # near ribbon: full height, S-curve with its inflection half way down the tail
        return wing(x, xs_, xpk, xe_, 0.80, 1.0)

    def fB(x):                       # far ribbon: lower at the hump, higher along the tail -> they cross
        return 0.74 * wing(x, xs_ + 0.06 * BL, xpk - 0.05 * BL, xe_ - 0.02 * BL, 1.0, 0.52)

    def topA(x):
        return dk + 1.5 + CANH * fA(x)

    def lowA(x):
        return topA(x) - (1.1 + 0.26 * CANH * fA(x) ** 1.6)

    def topB(x):
        return dk + 1.5 + CANH * fB(x)

    def lowB(x):
        return topB(x) - (0.9 + 0.10 * CANH * (fB(x) / 0.74) ** 1.6)
    # deck girder: thin, deepest at the pivot, a hair of camber
    m_deck = np.zeros((H4, W4), np.uint8)
    xd = np.linspace(BR_XA, BR_XB, 80)
    sd = np.where(xd < xm, (xd - xm) / (xm - BR_XA), (xd - xm) / (BR_XB - xm))
    dtop = dk + 2.0 * (1 - sd ** 2) - 2.0          # slight camber, highest at the pivot
    dbot = dtop - (2.6 + 3.6 * (1 - np.abs(sd)) ** 1.5)
    poly(m_deck, list(zip(xd, dtop)) + list(zip(xd[::-1], dbot[::-1])))
    for xr in np.arange(BR_XA + 3, BR_XB - 2, 6.0):                    # railing posts
        hr_ = float(np.interp(xr, xd, dtop))
        line(m_deck, (xr, hr_ - 0.5), (xr, hr_ + 3.4), 0.25)
    # pivot pier: a short dark drum with a fender ring at the water
    m_pier = np.zeros((H4, W4), np.uint8)
    rect(m_pier, xm - 14, xm + 14, 0, dk - 5)
    cv2.ellipse(m_pier, _pt(xm, 2.2), (int(21 * SS * 16), int(2.6 * SS * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, shift=SH)
    rect(m_pier, xm - 7, xm + 7, dk - 6, dk - 2)
    # canopy ribbons
    xc_ = np.linspace(xs_, xe_, 200)
    m_canB = np.zeros((H4, W4), np.uint8)
    poly(m_canB, list(zip(xc_, topB(xc_))) + list(zip(xc_[::-1], lowB(xc_[::-1]))))
    m_canA = np.zeros((H4, W4), np.uint8)
    poly(m_canA, list(zip(xc_, topA(xc_))) + list(zip(xc_[::-1], lowA(xc_[::-1]))))
    # the open two-level viewing platform under the hump: two thin round slabs on posts
    KB = BL / 420.0
    PLX, PLA = xm - 3.0, 41.0 * KB
    plat = ((dk + 19.5 * KB, PLA, 3.4), (dk + 4.0, PLA + 8.0, 3.0))
    m_plat = np.zeros((H4, W4), np.uint8)
    for (ph_, pa_, pb_) in plat:
        cv2.ellipse(m_plat, _pt(PLX, ph_), (int(pa_ * SS * 16), int(pb_ * SS * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, shift=SH)
    for xr in (-26, -13, 13, 26):
        line(m_plat, (PLX + xr, dk), (PLX + xr, dk + 19.5 * KB), 0.4)
    for xr in np.arange(-30, 31, 6.0):                                     # railing of the upper level
        line(m_plat, (PLX + xr, dk + 19.5 * KB), (PLX + xr, dk + 19.5 * KB + 4.0), 0.25)
    # mast: lattice column of four tubes, tapering into a needle
    m_mast = np.zeros((H4, W4), np.uint8)
    h_t = dk + 0.80 * mh
    for off in (-4.8, -1.6, 1.6, 4.8):
        line(m_mast, (xm + off, dk), (xm + off * 0.8, h_t), 0.6)
        line(m_mast, (xm + off * 0.8, h_t), (xm, BR_TOP - 5), 0.55)
    line(m_mast, (xm, h_t), (xm, BR_TOP), 0.6)
    hb = dk + 0.27 * mh
    while hb < h_t - 5:
        wb = 4.8 * (1 - 0.2 * (hb - dk) / (h_t - dk))
        line(m_mast, (xm - wb, hb), (xm + wb, hb + 9), 0.28)
        line(m_mast, (xm + wb, hb), (xm - wb, hb + 9), 0.28)
        line(m_mast, (xm - wb, hb), (xm + wb, hb), 0.28)
        hb += 9.0
    m_all = np.maximum(np.maximum(m_deck, m_pier), np.maximum(np.maximum(m_canA, m_canB), np.maximum(m_plat, m_mast)))
    occlude(m_all)
    del m_all
    vg = np.clip(1.0 - np.abs(Hh_ - (dk + 0.52 * mh)) / (0.60 * mh), 0.25, 1.0)
    flush(m_mast, 0.0, (vg[..., None] * WHITE[None, None, :] * 0.55).astype(np.float32), ground=0.0)
    flush(m_pier, 0.0, (WHITE * 0.035)[None, None, :], ground=0.25)
    flush(m_plat, 0.0, (WHITE * 0.20)[None, None, :], ground=0.0)
    flush(m_deck, 0.0, (WHITE * 0.20)[None, None, :], ground=0.0)
    cb = fA(X)
    flush(m_canB, 0.0, ((0.26 + 0.20 * fB(X) / 0.74)[..., None] * WHITE[None, None, :]).astype(np.float32), ground=0.0)
    shade = (0.50 + 0.50 * cb) * (0.74 + 0.26 * np.clip((topA(X) - Hh_) / np.maximum(topA(X) - lowA(X), 1.0), 0, 1))
    flush(m_canA, 0.0, (shade[..., None] * WHITE[None, None, :] * 0.80).astype(np.float32), ground=0.0)
    E[m_canA > 96] = 0
    del m_deck, m_pier, m_canA, m_canB, m_plat, m_mast, shade, cb, vg
    # cool white LED strips: deck edge and railing, rims of both platform levels, edges of the ribbons
    for k in range(len(xd) - 1):                  # dimmer towards both tips
        fade = 0.35 + 0.65 * (1.0 - abs(float(sd[k]))) ** 0.8
        eline(E, (xd[k], dtop[k] + 0.3), (xd[k + 1], dtop[k + 1] + 0.3), 0.34, NEUW, 1.15 * fade)
        eline(E, (xd[k], dtop[k] + 3.6), (xd[k + 1], dtop[k + 1] + 3.6), 0.25, NEUW, 0.28 * fade)
    for (ph_, pa_, pb_), pi_ in zip(plat, (0.85, 0.55)):
        cv2.ellipse(E, _pt(PLX, ph_), (int(pa_ * SS * 16), int(pb_ * SS * 16)), 0, 0, 180, ecol(NEUW, pi_),
                    max(1, int(round(0.32 * SS))), cv2.LINE_AA, shift=SH)      # the near rim
        cv2.ellipse(E, _pt(PLX, ph_), (int(pa_ * SS * 16), int(pb_ * SS * 16)), 0, 180, 360, ecol(NEUW, pi_ * 0.35),
                    max(1, int(round(0.25 * SS))), cv2.LINE_AA, shift=SH)
    epolyline(E, list(zip(xc_, topA(xc_) + 0.1)), 0.30, NEUW, 0.55)
    epolyline(E, [(x, h) for x, h in zip(xc_, topB(xc_) + 0.1) if x > xpk + 0.30 * (xe_ - xpk)], 0.26, NEUW, 0.34)
    epolyline(E, [(x, h) for x, h in zip(xc_, lowA(xc_) - 0.2) if xs_ + 30 < x < xpk + 50], 0.28, NEUW, 0.40)
    # stays: four long ones to the long (right) arm, three steeper backstays to the short arm
    LR, LL_ = BR_XB - xm, xm - BR_XA
    for k, (fa, land) in enumerate(((0.50, 0.35 * LR), (0.62, 0.55 * LR), (0.74, 0.75 * LR), (0.86, 0.95 * LR),
                                    (0.54, -0.42 * LL_), (0.70, -0.68 * LL_), (0.85, -0.93 * LL_))):
        a0 = (xm, dk + fa * mh)
        a1 = (xm + land, float(np.interp(xm + land, xd, dtop)) + 3.4)
        mid = (a0[0] + (a1[0] - a0[0]) * 0.45, a0[1] + (a1[1] - a0[1]) * 0.45)
        eline(E, a0, mid, 0.25, WHITE, 0.62)
        eline(E, mid, a1, 0.25, WHITE, 0.36)
    # floodlights part way up the mast, red light at the tip
    hfl = dk + 0.50 * mh
    lamp(E, xm, hfl, 1.05, COOLW, 4.6)
    lamp(E, xm, hfl + 7.0, 0.5, COOLW, 2.0)
    dyn.append(dict(x=xm, h=hfl, sig=1.3, col=COOLW, i=1.1, mode=0, n=5, phi=0.2, amp=0.22))
    dyn.append(dict(x=xm, h=BR_TOP + 1.0, sig=0.75, col=REDB, i=2.6, mode=1, n=6, phi=0.71, amp=0.0))
    lamp(E, xm, BR_TOP + 1.0, 0.36, CORAL, 0.5)

    # --- waterfront: Pier-2 warehouses (left), the Zhenai pier quay, sheds and far cranes (right) ----
    m = np.zeros((H4, W4), np.uint8)
    Etmp[:] = 0
    MCA, MCB = HALL_X - HALL_HW - 8, MC_LX + 52 * MC_SX + 8          # the Music Center's stretch of quay
    SH0 = 2050.0

    def bank_h(x):
        if x < BR_XA:
            return 27 + 46 * ((BR_XA - x) / BR_XA) ** 1.5
        if x < SH0:
            return 30.0
        return 27 + 54 * ((x - SH0) / (W - SH0)) ** 1.5

    def shed(x, w, h, kind):
        eh = h * (0.74 if kind == 0 else 1.0)
        if kind == 0:      # long warehouse, hipped / gabled roof
            poly(m, [(x, 0), (x + w, 0), (x + w, eh), (x + w - h * 0.5, h), (x + h * 0.5, h), (x, eh)])
            nd = max(1, int(w / rng.uniform(22, 34)))
            for i in range(nd):
                dxx = x + (i + 0.5) * w / nd
                if rng.random() < 0.7:
                    erect(Etmp, dxx - 2.2, dxx + 2.2, QUAY + 0.8, QUAY + (eh - QUAY) * 0.5, AMBER, rng.uniform(0.15, 0.6))
                if rng.random() < 0.75:
                    lamp(Etmp, dxx + w / nd * 0.5, eh * 0.84, 0.45, AMBER, rng.uniform(0.8, 2.2))
            if rng.random() < 0.5:   # string lights along the eave
                for sx_ in np.arange(x + 3, x + w - 3, 3.6):
                    lamp(Etmp, sx_, eh * 0.70 + 1.2 * np.sin(sx_ * 0.35), 0.30, WARMW, rng.uniform(0.25, 0.6))
        else:              # two / three storey concrete block with lit windows
            rect(m, x, x + w, 0, eh)
            nf = max(2, int((eh - QUAY) / 13))
            fpp = (eh - QUAY - 4) / nf
            c = AMBER if rng.random() < 0.7 else COOLW
            for f in range(nf):
                for bxx in np.arange(x + 3, x + w - 5, 7.0):
                    if rng.random() < 0.45:
                        erect(Etmp, bxx, bxx + 3.6, QUAY + 3 + f * fpp + fpp * 0.25, QUAY + 3 + f * fpp + fpp * 0.70, c,
                              rng.uniform(0.15, 0.8))

    def trees(xa, xb, hmax):
        x = xa
        while x < xb:
            r = rng.uniform(5, 9)
            h = rng.uniform(0.6, 1.0) * hmax
            line(m, (x, 0), (x, h - r * 0.5), 0.7)
            for i in range(5):
                disc(m, x + rng.uniform(-r, r) * 0.8, h - r * 0.4 + rng.uniform(-r, r) * 0.45, r * rng.uniform(0.55, 0.9))
            x += r * rng.uniform(1.1, 2.0)

    x = -20.0
    while x < BR_XA - 30:
        h = bank_h(x) * rng.uniform(0.85, 1.08)
        w = rng.uniform(80, 170) * (0.55 + 0.6 * (BR_XA - x) / BR_XA)
        w = min(w, BR_XA - 6 - x)
        shed(x, w, h, 0 if rng.random() < 0.78 else 1)
        if 300 < x < 430:                  # the big red art panel on one warehouse
            erect(Etmp, x + w * 0.2, x + w * 0.55, QUAY + 2, h * 0.66, AMBER * 0.7 + CORAL * 0.3, 0.035)
        x += w + rng.uniform(2, 14)
    # low park trees on the quay between the bridge and the hall, and along the bay front
    trees(BR_XB + 26, MCA - 4, 25)
    trees(MCB + 6, MCB + 70, 24)
    trees(1790, 1872, 23)
    trees(1930, 2040, 24)
    # yachts moored in the bay: thin masts with a masthead light
    x = MCB + 96.0
    while x < 1770:
        hm = rng.uniform(22, 38)
        line(m, (x, 0), (x, hm), 0.3)
        rect(m, x - rng.uniform(5, 9), x + rng.uniform(4, 8), 0, QUAY + 3.2)
        lamp(Etmp, x, hm + 0.4, 0.32, COOLW, rng.uniform(0.25, 0.7))
        x += rng.uniform(12, 34)
    x = SH0
    while x < W:
        h = bank_h(x) * rng.uniform(0.9, 1.06)
        w = rng.uniform(110, 210) * (0.6 + 0.6 * (x - SH0) / (W - SH0))
        shed(x, w, h, 0 if x < 2260 else 1)
        x += w + rng.uniform(3, 16)
    # lamp masts along the quays
    x = rng.uniform(5, 30)
    while x < W:
        if BR_XA - 10 < x < BR_XB + 10 or MCA < x < MCB or abs(x - T85_X) < 16:
            x += 40
            continue
        hm = max(bank_h(x) * rng.uniform(0.50, 0.78), QUAY + 7)
        line(m, (x, 0), (x, hm), 0.34)
        if rng.random() < 0.14:
            dyn.append(dict(x=x, h=hm + 0.4, sig=0.5, col=AMBER, i=rng.uniform(0.8, 1.6), mode=0,
                            n=int(rng.integers(3, 9)), phi=rng.random(), amp=rng.uniform(0.2, 0.4)))
        else:
            lamp(Etmp, x, hm + 0.4, 0.5, AMBER if rng.random() < 0.85 else COOLW, rng.uniform(0.7, 2.4))
        x += rng.uniform(26, 64)
    # far shore of the bay, seen under the bridge
    x = BR_XA + 16
    while x < BR_XB - 16:
        if abs(x - BR_X) > 26 and rng.random() < 0.7:
            lamp(Etmp, x, 1.8, 0.32, AMBER if rng.random() < 0.8 else COOLW, rng.uniform(0.15, 0.6))
        x += rng.uniform(6, 20)
    occlude(m)
    np.maximum(E, Etmp, out=E)
    del Etmp
    flush(m, 0.08, ground=0.5)
    # the quay walls: both ends of the bridge rest on them
    m = np.zeros((H4, W4), np.uint8)
    rect(m, -2, BR_XA + 12, -2, QUAY)
    rect(m, BR_XB - 12, W + 2, -2, QUAY)
    occlude(m)
    flush(m, 0.05, (WHITE * 0.016 + AMBER * 0.004)[None, None, :], ground=0.3)
    x = 3.0
    while x < W:                                   # lights along the quay edge
        if not (BR_XA + 10 < x < BR_XB - 10):
            near = min(abs(x - BR_XA), abs(x - BR_XB)) < 90 or MCA < x < MCB
            if near:
                lamp(E, x, QUAY + 0.6, 0.34, NEUW, rng.uniform(0.5, 0.9))
            elif rng.random() < 0.8:
                c = AMBER if rng.random() < 0.9 else (CYAN if rng.random() < 0.5 else CORAL)
                lamp(E, x, QUAY + 0.6, 0.36, c, rng.uniform(0.2, 1.0))
        x += rng.uniform(7, 12) if (min(abs(x - BR_XA), abs(x - BR_XB)) < 90 or MCA < x < MCB) else rng.uniform(7, 26)

    # --- a few faint stars, well below the bar --------------------------------
    for i in range(46):
        x = rng.uniform(0, W)
        h = rng.uniform(150, 452)
        b = rng.uniform(0.03, 0.22) ** 1.2
        if cl[min(H2 - 1, int(h * 2)), min(W2 - 1, int(x * 2))] > 0.05:
            continue
        if abs(x - T85_X) < 90 and h < 380:
            continue
        if rng.random() < 0.2:
            dyn.append(dict(x=x, h=h, sig=0.5, col=COOLW, i=b * 1.3, mode=0, n=int(rng.integers(5, 12)),
                            phi=rng.random(), amp=0.45))
        else:
            lamp(E, x, h, 0.36, COOLW, b)

    # every animated light must make a whole number of cycles per loop
    for d in dyn:
        assert float(d['n']) == int(d['n']) and d['n'] >= 1, d

    # --- emission -> 2x, bloom ------------------------------------------------
    e2 = cv2.resize(E, (W2, H2), interpolation=cv2.INTER_AREA)[::-1].astype(np.float32) * (EG / 65535.0)
    del E
    e2 += Ex
    del Ex
    bloom = e2 * 1.0
    bloom += cv2.GaussianBlur(e2, (0, 0), 1.6) * 0.55
    bloom += cv2.GaussianBlur(e2, (0, 0), 5.0) * 0.30
    sm = cv2.resize(e2, (W2 // 4, H2 // 4), interpolation=cv2.INTER_AREA)
    b3 = cv2.GaussianBlur(sm, (0, 0), 5.0) * 0.30 + cv2.GaussianBlur(sm, (0, 0), 20.0) * 0.42
    bloom += cv2.resize(b3, (W2, H2), interpolation=cv2.INTER_CUBIC)
    # keep the bar area clean: bloom fades out towards the very top
    bloom *= np.clip((HOR - 40 - Hh_) / 120.0, 0, 1)[..., None]
    C += bloom
    C = np.maximum(C, 0)
    print('bake %.1fs, dynamic lights %d' % (time.time() - t0, len(dyn)), file=sys.stderr)
    return np.ascontiguousarray(C, np.float32), dyn


# ----------------------------------------------------------------------------
# shaders
# ----------------------------------------------------------------------------
COMMON = """
const float W = 2560.0, H = 1600.0, HOR = 536.0, WL0 = 728.0, TAU = 6.28318530718;
uniform float uPhase;
float waterline(float x) {
    float p = uPhase * TAU;
    return WL0 + 4.6 * sin(x * TAU / 2130.0 + p + 0.6) + 2.8 * sin(x * TAU / 905.0 - 2.0 * p + 2.1)
               + 1.5 * sin(x * TAU / 417.0 + 3.0 * p + 4.0) + 0.75 * sin(x * TAU / 181.0 - 5.0 * p + 1.0)
               + 0.35 * sin(x * TAU / 83.0 + 7.0 * p + 2.7);
}
"""

VS_QUAD = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

FS_COPY = """
#version 330
uniform sampler2D uB;
out vec4 o;
void main() { o = texelFetch(uB, ivec2(gl_FragCoord.xy), 0); }
"""

# dynamic far lights (twinklers, beacons) drawn into the 2x far-scene texture
VS_LIGHT = """
#version 330
uniform float uPhase;
in vec2 in_corner;
in vec2 i_pos;      // x, h
in float i_sig;
in vec3 i_col;
in vec4 i_par;      // amp, n, phi, mode
out vec2 v_r;
out vec3 v_col;
out float v_sig;
const float TAU = 6.28318530718;
void main() {
    float half_ = i_sig * 16.0 + 5.0;
    vec2 p = i_pos + in_corner * half_;
    v_r = in_corner * half_;
    v_sig = i_sig;
    float a = TAU * (i_par.y * uPhase + i_par.z);
    float m;
    if (i_par.w < 0.5) m = 1.0 + i_par.x * (0.65 * sin(a) + 0.35 * sin(a * 2.0 + 1.3 + i_par.z * 40.0));
    else m = 0.05 + 0.95 * pow(0.5 + 0.5 * cos(a), 5.0);
    v_col = i_col * m;
    gl_Position = vec4(p.x / 2560.0 * 2.0 - 1.0, p.y / 536.0 * 2.0 - 1.0, 0.0, 1.0);
}
"""
FS_LIGHT = """
#version 330
in vec2 v_r; in vec3 v_col; in float v_sig;
out vec4 o;
void main() {
    float r2 = dot(v_r, v_r);
    float s2 = v_sig * v_sig;
    float edge = v_sig * 16.0 + 5.0;
    float win = clamp(1.0 - r2 / (edge * edge), 0.0, 1.0);
    float g = exp(-r2 / (2.0 * s2)) + 0.10 * exp(-r2 / (2.0 * s2 * 9.0)) + 0.022 * win * win / (1.0 + r2 / (s2 * 16.0));
    o = vec4(v_col * g, 0.0);
}
"""

FS_MAIN = """
#version 330
""" + COMMON + """
#define NW 20
uniform sampler2D uA;
uniform vec4 uWk[NW];    // kx, kz, temporal cycles, phase
uniform float uWa[NW];
uniform vec3 cAbyss, cTeal, cCyan, cAmber, cCoral;
uniform vec2 uCS;        // cos, sin of the loop angle (computed in double on the CPU)
out vec4 fragColor;

float hash1(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
    vec3 i = floor(p), f = p - i;      // not fract(): the driver's fract() disagrees with floor() just below a lattice plane
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = mix(mix(mix(hash1(i), hash1(i + vec3(1,0,0)), f.x), mix(hash1(i + vec3(0,1,0)), hash1(i + vec3(1,1,0)), f.x), f.y),
                  mix(mix(hash1(i + vec3(0,0,1)), hash1(i + vec3(1,0,1)), f.x), mix(hash1(i + vec3(0,1,1)), hash1(i + vec3(1,1,1)), f.x), f.y), f.z);
    return a;
}
// 4D value noise: (x, y, z, w)
float noise4(vec4 p) {
    float iw = floor(p.w), fw = p.w - iw;
    fw = fw * fw * (3.0 - 2.0 * fw);
    return mix(noise3(p.xyz + iw * vec3(17.13, 31.71, 47.37)), noise3(p.xyz + (iw + 1.0) * vec3(17.13, 31.71, 47.37)), fw);
}
vec2 uvA(float x, float h) { return vec2(x / W, h / HOR); }

// light arriving at the surface at column x (blurred far scene just above the horizon)
vec3 column(float x) {
    return textureLod(uA, uvA(x, 16.0), 6.0).rgb * 0.6 + textureLod(uA, uvA(x, 60.0), 7.0).rgb * 0.4;
}

vec3 surface(float x, float y) {
    float d = max(y - HOR, 0.25);
    float z = 192.0 / d;
    float X = (x - 1280.0) / 1500.0 * z;
    float footZ = z / d, footX = z / 1500.0;
    vec2 s = vec2(0.0);
    float r2 = 0.0;
    for (int i = 0; i < NW; i++) {
        vec2 k = uWk[i].xy;
        float ph = k.x * X + k.y * z + TAU * uWk[i].z * uPhase + uWk[i].w;
        float q = k.y * footZ, qx = k.x * footX;
        float at = exp(-0.30 * (q * q + qx * qx));
        vec2 dir = normalize(k);
        float a = uWa[i];
        s += a * dir * cos(ph) * at;
        r2 += 0.5 * a * a * (1.0 - at * at) * dir.y * dir.y;
    }
    float SV = 15.0 + 0.10 * d;             // px of image shift per unit slope
    float sig = sqrt(r2) * SV;              // unresolved ripples -> vertical streak
    float hm = d + s.y * SV;
    float xm = x + s.x * SV * 0.22;
    const int NT = 21;
    float spacing = sig * 4.4 / float(NT);
    float lod = clamp(log2(max(spacing * 2.0, 1.0)) - 0.3, 0.0, 2.6);
    vec3 acc = vec3(0.0); float wsum = 0.0;
    for (int k = 0; k < NT; k++) {
        float t = (float(k) + 0.5) / float(NT) * 2.0 - 1.0;
        float w = exp(-0.5 * 4.84 * t * t);
        float h = hm + t * 2.2 * sig;
        h = max(abs(h), 0.6);
        acc += w * textureLod(uA, uvA(xm, h), lod).rgb;
        wsum += w;
    }
    vec3 R = acc / wsum;
    float fres = mix(0.92, 0.50, smoothstep(20.0, 200.0, d));
    vec3 body = cTeal * 0.11 + cAbyss * 0.35;
    // facets tilted towards the viewer show the dark water body instead of the sky
    float tilt = smoothstep(0.2, 1.4, s.y);
    vec3 col = R * fres * vec3(0.82, 0.93, 0.95) * (1.0 - 0.45 * tilt) + body * (1.0 - fres * 0.6);
    return col;
}

vec3 deep(float x, float y, float wl) {
    float s = y - wl;
    float D = max(s, 0.0) / (H - WL0);
    float cr = uCS.x, sr = uCS.y;
    vec3 colL = column(x);
    float lum = dot(colL, vec3(0.3, 0.6, 0.1));
    // body: scattering falls off with depth
    vec3 col = cAbyss * 0.80 + cTeal * (0.30 * exp(-D * 5.0) + 0.20 * exp(-D * 1.7));
    // big soft murk so the gradient is not flat
    float murk = noise3(vec3(x / 620.0, y / 380.0, 3.7)) * 0.6 + noise3(vec3(x / 230.0 + 9.0, y / 170.0, 1.2)) * 0.4;
    col *= 0.86 + 0.28 * murk;
    // glow of the harbour lights leaking below the surface (red is absorbed first)
    vec3 leak = colL * vec3(0.55, 0.9, 0.85);
    col += leak * 0.55 * exp(-D * 9.0) + vec3(lum) * cTeal * 6.0 * exp(-D * 3.6);
    // light shafts: a fan from far above, noise looped on a circle
    vec2 vp = vec2(2250.0, WL0 - 3100.0);
    vec2 v = vec2(x, y) - vp;
    float u = v.x / v.y;
    float uu = u + 0.0045 * sin(TAU * uPhase + D * 2.2) + 0.0020 * sin(2.0 * TAU * uPhase + 1.7 + u * 11.0);
    float xs = vp.x + u * (WL0 - vp.y);
    vec3 cs = column(xs);
    float ls = dot(cs, vec3(0.3, 0.6, 0.1));
    float n1 = noise3(vec3(uu * 34.0, cr * 0.30 + 4.0, sr * 0.30 + 9.37));
    float n2 = noise3(vec3(uu * 115.0 + 17.0, cr * 0.45 + 2.0, sr * 0.45 + 6.41));
    float n3 = noise3(vec3(uu * 390.0 + 31.0, cr * 0.60 + 8.0, sr * 0.60 + 1.53));
    float n4 = noise3(vec3(uu * 1150.0 + 5.0, cr * 0.70 + 3.0, sr * 0.70 + 7.29));
    float sh = smoothstep(0.42, 0.85, n1) * (0.30 + 0.70 * n2) * (0.40 + 0.60 * n3) * (0.65 + 0.35 * n4);
    sh += 0.35 * smoothstep(0.55, 0.9, n2) * n3 * smoothstep(0.3, 0.6, n1);
    float len = 0.55 + 0.9 * noise3(vec3(uu * 60.0 + 50.0, cr * 0.3 + 2.45, sr * 0.3 + 5.61));
    float fall = exp(-D * 3.4 / len) * smoothstep(0.0, 0.035, D);
    vec3 shcol = mix(cTeal * 2.2, cCyan * 0.30, 0.45) + cs * vec3(0.5, 0.8, 0.7) * 0.8;
    col += shcol * sh * fall * (0.20 + 6.0 * ls);
    // shimmer of the surface seen from just below: caustic filaments
    if (s < 150.0) {
        float e = exp(-max(s, 0.0) / 30.0);
        float sq = 1.0 + s / 26.0;
        vec2 wp = vec2(noise3(vec3(x / 160.0, s / 40.0 + 3.0, cr * 0.5 + sr * 0.3)), noise3(vec3(x / 190.0 + 40.0, s / 50.0, sr * 0.5 - cr * 0.3 + 7.0))) - 0.5;
        vec4 q = vec4(x / (64.0 * sq) + 0.2 * sin(TAU * uPhase) + wp.x * 0.7, s / (24.0 * sq) + 1.5 + wp.y * 0.45, cr * 0.7 + 5.23, sr * 0.7 + 5.57);
        float c1 = noise4(q);
        float c2 = noise4(vec4(q.xy * 1.7 + 11.0, cr * 0.9 + 2.31, sr * 0.9 + 8.43));
        float fil = pow(1.0 - abs(2.0 * c1 - 1.0), 5.0) * 0.8 + pow(1.0 - abs(2.0 * c2 - 1.0), 6.0) * 0.30;
        col += (cTeal * 1.1 + cCyan * 0.07 + colL * vec3(0.9, 0.85, 0.7) * 1.8) * fil * e * 0.34;
        col += (cTeal * 0.40 + colL * 0.5) * e * e * 0.4;
    }
    return col;
}

void main() {
    float x = gl_FragCoord.x;
    float y = H - gl_FragCoord.y;
    float wl = waterline(x);
    float s = y - wl;
    vec3 col;
    if (y < HOR) {
        col = texture(uA, uvA(x, HOR - y)).rgb;
    } else if (s < 6.0) {
        col = surface(x, y);
        // thin mist line where the water meets the quay
        float d = y - HOR;
        col = mix(col, texture(uA, uvA(x, 1.0)).rgb * 0.8, 0.5 * exp(-d / 1.2));
        // the water climbing the lens: darker, slightly green
        float cl = smoothstep(-30.0, -1.0, s);
        col = mix(col, col * vec3(0.50, 0.66, 0.66) + cTeal * 0.05, cl);
    }
    if (s > -6.0) {
        vec3 dc = deep(x, y, wl);
        // meniscus
        float th = 3.3 + 1.3 * sin(x * TAU / 611.0 + TAU * uPhase * 2.0) + 0.7 * sin(x * TAU / 233.0 - TAU * uPhase * 3.0 + 1.0);
        vec3 colL = column(x);
        float body = smoothstep(-th - 1.0, -th + 0.4, s) * (1.0 - smoothstep(th * 0.7, th * 0.7 + 2.2, s));
        vec3 men = cAbyss * 0.42;
        vec3 base = (s < 0.0) ? col : dc;
        if (s >= 6.0) base = dc; else if (s > 0.0) base = dc;
        base = mix(base, men, body * 0.88);
        // bright rim on the upper edge, softer one underneath
        float glint = 0.55 + 0.45 * sin(x * TAU / 47.0 + 3.0 * TAU * uPhase + 2.0 * sin(x * TAU / 331.0));
        float rim = exp(-pow((s + th + 0.2) / 0.85, 2.0));
        float rim2 = exp(-pow((s - th * 0.7 - 1.6) / 1.6, 2.0));
        vec3 rc = cTeal * 0.9 + cCyan * 0.045 + colL * vec3(1.0, 0.95, 0.85) * 5.0;
        base += rc * (rim * (0.35 + 0.65 * glint) * 0.60 + rim2 * 0.16);
        col = base;
    }
    // gentle vignette, only towards the lower corners
    vec2 q = vec2((x / W - 0.5) * 1.05, max(y / H - 0.5, 0.0));
    col *= 1.0 - 0.30 * smoothstep(0.35, 0.80, length(q));
    fragColor = vec4(col, 1.0);
}
"""

# plankton / marine snow: instanced additive sprites in the deep
VS_PLK = """
#version 330
""" + COMMON + """
in vec2 in_corner;
in vec2 i_p0;
in vec2 i_vel;
in vec4 i_par;     // size, brightness, life offset, cycles
in vec4 i_col;     // rgb, kind (0 point, 1 bokeh)
in vec4 i_wob;     // wobble amp x, y, n, phase
out vec2 v_r; out vec3 v_col; out float v_size; out float v_kind; out vec2 v_pos;
void main() {
    float f = fract(uPhase * i_par.w + i_par.z);
    float env = sin(3.14159265 * f); env = env * env;
    vec2 p = i_p0 + i_vel * (f - 0.5)
           + i_wob.xy * vec2(sin(TAU * (i_wob.z * uPhase + i_wob.w)), cos(TAU * ((i_wob.z + 1.0) * uPhase + i_wob.w * 1.7)));
    float half_ = (i_col.w > 0.5) ? i_par.x * 1.25 + 2.0 : i_par.x * 4.5 + 2.0;
    v_r = in_corner * half_;
    vec2 q = p + v_r;
    v_pos = q;
    v_size = i_par.x; v_kind = i_col.w;
    // slow bioluminescent breathing
    float br = 0.75 + 0.25 * sin(TAU * (3.0 * uPhase + i_wob.w * 5.0));
    v_col = i_col.rgb * i_par.y * env * br;
    gl_Position = vec4(q.x / W * 2.0 - 1.0, 1.0 - q.y / H * 2.0, 0.0, 1.0);
}
"""
FS_PLK = """
#version 330
""" + COMMON + """
in vec2 v_r; in vec3 v_col; in float v_size; in float v_kind; in vec2 v_pos;
out vec4 o;
void main() {
    float r = length(v_r);
    float g;
    if (v_kind > 0.5) {
        float e = 1.0 - smoothstep(v_size - 1.6, v_size + 0.6, r);
        g = e * (0.72 + 0.28 * smoothstep(v_size * 0.55, v_size, r));
    } else {
        g = exp(-r * r / (2.0 * v_size * v_size)) + 0.06 * exp(-r * r / (2.0 * v_size * v_size * 9.0));
    }
    float s = v_pos.y - waterline(v_pos.x);
    g *= smoothstep(6.0, 40.0, s);
    o = vec4(v_col * g, 0.0);
}
"""

FS_ENC = """
#version 330
uniform sampler2D uS;
out vec4 o;
void main() {
    vec3 c = texelFetch(uS, ivec2(gl_FragCoord.xy), 0).rgb;
    c = 1.0 - exp(-max(c, 0.0));                       // soft shoulder for the lamp cores
    vec3 lo = c * 12.92, hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    o = vec4(mix(lo, hi, step(vec3(0.0031308), c)), 1.0);
}
"""


class Renderer:
    def __init__(self):
        self.B, dyn = build_scene()
        rng = np.random.default_rng(SEED + 1)
        ctx = self.ctx = moderngl.create_standalone_context(backend='egl', require=330)
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        corner = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        # far scene textures
        Bt = np.concatenate([self.B, np.ones((H2, W2, 1), np.float32)], 2)
        self.texB = ctx.texture((W2, H2), 4, Bt.tobytes(), dtype='f2' if False else 'f4')
        del Bt
        self.texB.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.texA = ctx.texture((W2, H2), 4, dtype='f2')
        self.texA.repeat_x = False
        self.texA.repeat_y = False
        self.fboA = ctx.framebuffer([self.texA])
        self.texS = ctx.texture((W, H), 4, dtype='f2')
        self.fboS = ctx.framebuffer([self.texS])
        self.texO = ctx.texture((W, H), 4, dtype='f4')
        self.fboO = ctx.framebuffer([self.texO])
        self.texS.filter = (moderngl.NEAREST, moderngl.NEAREST)
        # programs
        self.p_copy = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_COPY)
        self.p_light = ctx.program(vertex_shader=VS_LIGHT, fragment_shader=FS_LIGHT)
        self.p_main = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_MAIN)
        self.p_plk = ctx.program(vertex_shader=VS_PLK, fragment_shader=FS_PLK)
        self.p_enc = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_ENC)
        self.v_copy = ctx.vertex_array(self.p_copy, [(quad, '2f', 'in_pos')])
        self.v_main = ctx.vertex_array(self.p_main, [(quad, '2f', 'in_pos')])
        self.v_enc = ctx.vertex_array(self.p_enc, [(quad, '2f', 'in_pos')])
        # dynamic lights
        L = np.array([[d['x'], d['h'], d['sig'], *(np.asarray(d['col']) * d['i']), d['amp'], d['n'], d['phi'], d['mode']]
                      for d in dyn], 'f4')
        self.nL = len(L)
        lb = ctx.buffer(L.tobytes())
        self.v_light = ctx.vertex_array(self.p_light, [(corner, '2f', 'in_corner'),
                                                       (lb, '2f 1f 3f 4f/i', 'i_pos', 'i_sig', 'i_col', 'i_par')])
        # waves (seeded): wavelengths from long swell to fine ripples
        NW = 20
        lam = 0.80 * (0.016 / 0.80) ** (np.arange(NW) / (NW - 1))
        ang = rng.uniform(-0.95, 0.95, NW)
        ang[:3] = rng.uniform(-0.35, 0.35, 3)
        k = 2 * np.pi / lam
        ncyc = np.maximum(1, np.round(1.45 / np.sqrt(lam))) * np.where(rng.random(NW) < 0.8, 1, -1)
        amp = lam ** 0.22
        amp /= np.sqrt(np.sum(amp ** 2) / 2)
        wk = np.stack([k * np.sin(ang), k * np.cos(ang), ncyc, rng.uniform(0, 2 * np.pi, NW)], 1).astype('f4')
        self.p_main['uWk'].write(wk.tobytes())
        self.p_main['uWa'].write(amp.astype('f4').tobytes())
        for n, c in (('cAbyss', ABYSS), ('cTeal', TEAL), ('cCyan', CYAN), ('cAmber', AMBER), ('cCoral', CORAL)):
            if n in self.p_main:
                self.p_main[n].value = tuple(float(v) for v in c)
        # plankton
        P = []
        NP = 620
        dens = vnoise(rng, 256, 100, 6, 3) * 0.65 + vnoise(rng, 256, 100, 17, 8) * 0.35
        dens = np.clip((dens - dens.min()) / (dens.max() - dens.min()), 0, 1) ** 1.6
        ncoral = 0
        while len(P) < NP:
            x = rng.uniform(-40, W + 40)
            dd = rng.random() ** 0.75
            y = WL0 + 30 + dd * (H - WL0 - 10)
            if rng.random() > 0.12 + 0.88 * dens[int(dd * 99), int(np.clip(x / W, 0, 0.999) * 255)]:
                continue
            r = rng.random()
            life_cyc = 1.0 if rng.random() < 0.7 else 2.0
            if r < 0.80:      # fine marine snow / plankton, sharp
                size = rng.uniform(0.55, 1.05)
                br = rng.uniform(0.02, 0.22) ** 1.3 * 2.2
                col = CYAN * 0.8 + TEAL * 2.0 if rng.random() < 0.75 else COOLW * 0.5
                kind = 0.0
            elif r < 0.955:   # brighter bioluminescent points
                size = rng.uniform(0.9, 1.6)
                br = rng.uniform(0.25, 0.85)
                col = CYAN
                if ncoral < 3 and rng.random() < 0.04 and 0.15 < dd < 0.8:
                    col = CORAL; ncoral += 1
                kind = 0.0
            else:             # near, out-of-focus discs
                size = rng.uniform(5.0, 15.0)
                br = rng.uniform(0.010, 0.028)
                col = CYAN * 0.8 + TEAL
                kind = 1.0
            sp = (22.0 + 60.0 * rng.random()) * (1.0 + 2.0 * kind) / life_cyc
            a = rng.uniform(-0.5, 0.5) + (np.pi if rng.random() < 0.25 else 0.0)
            vel = (sp * np.cos(a) * 1.2, sp * np.sin(a) * 0.5 - sp * 0.12)
            fade = 0.55 + 0.45 * np.exp(-dd * 1.6)
            P.append([x, y, vel[0], vel[1], size, br * fade, rng.random(), life_cyc, col[0], col[1], col[2], kind,
                      rng.uniform(1, 5) * (1 + 2 * kind), rng.uniform(1, 4) * (1 + 2 * kind), float(rng.integers(1, 4)), rng.random()])
        P = np.array(P, 'f4')
        self.nP = len(P)
        pb = ctx.buffer(P.tobytes())
        self.v_plk = ctx.vertex_array(self.p_plk, [(corner, '2f', 'in_corner'),
                                                   (pb, '2f 2f 4f 4f 4f/i', 'i_p0', 'i_vel', 'i_par', 'i_col', 'i_wob')])
        self.tiles = [(tx * 640, ty * 400, 640, 400) for ty in range(4) for tx in range(4)]

    def frame(self, phase):
        ctx = self.ctx
        ph = float(phase % 1.0)
        # 1. far scene + dynamic lights -> A (2x), mipmapped
        self.fboA.use()
        ctx.disable(moderngl.BLEND)
        self.texB.use(0)
        self.p_copy['uB'].value = 0
        self.v_copy.render(moderngl.TRIANGLE_STRIP)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.p_light['uPhase'].value = ph
        self.v_light.render(moderngl.TRIANGLE_STRIP, instances=self.nL)
        ctx.disable(moderngl.BLEND)
        self.texA.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.texA.build_mipmaps()
        ctx.finish()
        # 2. main pass in tiles
        self.fboS.use()
        self.texA.use(0)
        self.p_main['uA'].value = 0
        self.p_main['uPhase'].value = ph
        self.p_main['uCS'].value = (float(np.cos(2 * np.pi * ph)), float(np.sin(2 * np.pi * ph)))
        for t in self.tiles:
            self.fboS.scissor = t
            self.v_main.render(moderngl.TRIANGLE_STRIP)
            ctx.finish()
        self.fboS.scissor = None
        # 3. plankton
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.p_plk['uPhase'].value = ph
        self.v_plk.render(moderngl.TRIANGLE_STRIP, instances=self.nP)
        ctx.disable(moderngl.BLEND)
        # 4. encode
        self.fboO.use()
        self.texS.use(0)
        self.p_enc['uS'].value = 0
        self.v_enc.render(moderngl.TRIANGLE_STRIP)
        ctx.finish()
        a = np.frombuffer(self.fboO.read(components=3, dtype='f4'), np.float32).reshape(H, W, 3)
        return a[::-1]

    def close(self):
        self.ctx.release()


# ----------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------
_drng = np.random.default_rng(SEED + 2)
DITH = (_drng.random((H, W, 3), np.float32) + _drng.random((H, W, 3), np.float32) - 1.0)   # static TPDF
DITHC = (_drng.random((2, H // 2, W // 2), np.float32) + _drng.random((2, H // 2, W // 2), np.float32) - 1.0)


def to_png8(rgb):
    return np.clip(np.rint(rgb * 255.0 + DITH * 0.5 + 0.0), 0, 255).astype(np.uint8)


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


LM_CROPS = dict(sky85=(1710, 150, 380, 640), music=(1060, 320, 480, 480), bridge=(520, 290, 500, 460),
                all3=(470, 140, 1640, 720))


def main():
    mode = sys.argv[1]
    if mode == 'still':
        R = Renderer()
        ph = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        t = time.time()
        f = R.frame(ph)
        print('frame %.2fs' % (time.time() - t), file=sys.stderr)
        save_png(sys.argv[2], to_png8(f))
        R.close()
    elif mode == 'bake':
        Bk, _ = build_scene()
        c = 1.0 - np.exp(-Bk[::-1])
        c = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
        x0, x1_ = (int(sys.argv[3]) * 2, int(sys.argv[4]) * 2) if len(sys.argv) > 4 else (0, W2)
        save_png(sys.argv[2], np.clip(np.rint(c[:, x0:x1_] * 255), 0, 255).astype(np.uint8))
    elif mode == 'landmarks':
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        R = Renderer()
        f0 = to_png8(R.frame(0.0))
        save_png(out + '/full.png', f0)
        save_png(out + '/half.png', cv2.resize(f0, (1280, 800), interpolation=cv2.INTER_AREA))
        for k, (x, y, w, h) in LM_CROPS.items():
            save_png(out + '/crop_%s.png' % k, f0[y:y + h, x:x + w])
        R.close()
    elif mode == 'sheet':
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        R = Renderer()
        f0 = to_png8(R.frame(0.0))
        save_png(out + '/full.png', f0)
        save_png(out + '/half.png', cv2.resize(f0, (1280, 800), interpolation=cv2.INTER_AREA))
        crops = dict(tower=(900, 130, 1100, 700), left=(60, 250, 1100, 620), right=(1460, 300, 1100, 500),
                     deepL=(200, 700, 1100, 700), deepR=(1400, 800, 1100, 700), topbar=(700, 0, 1100, 300))
        for k, (x, y, w, h) in crops.items():
            save_png(out + '/crop_%s.png' % k, f0[y:y + h, x:x + w])
        # contact sheet across the loop + difference images
        n = 8
        t = time.time()
        fr = [R.frame(i / n) for i in range(n)]
        print('frame time %.2fs' % ((time.time() - t) / n), file=sys.stderr)
        th = [cv2.resize(to_png8(f), (640, 400), interpolation=cv2.INTER_AREA) for f in fr]
        sheet = np.vstack([np.hstack(th[0:4]), np.hstack(th[4:8])])
        save_png(out + '/contact.png', sheet)
        a = R.frame(0.0)
        b = R.frame(1.0 / NFRAMES)
        c = R.frame(0.25)
        d1 = np.clip(np.abs(b - a) * 30.0, 0, 1)
        d2 = np.clip(np.abs(c - a) * 4.0, 0, 1)
        save_png(out + '/diff_1frame_x30.png', cv2.resize((d1 * 255).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_AREA))
        save_png(out + '/diff_quarter_x4.png', cv2.resize((d2 * 255).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_AREA))
        R.close()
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
        R.close()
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
        R.close()
        print('ffmpeg rc', rc, 'total %.0fs' % (time.time() - t0), file=sys.stderr)
        sys.exit(rc)


if __name__ == '__main__':
    main()
