#!/usr/bin/env python3
"""Kaohsiung Harbour at the waterline -- animated wallpaper, drawn entirely by code.

Usage (python = a venv with the packages in source/README.md):
  kaohsiung_waterline.py still  OUT.png [phase]        one 2560x1600 frame (8 bit, dithered)
  kaohsiung_waterline.py sheet  OUTDIR                 stills, crops, contact sheet, diffs
  kaohsiung_waterline.py preview OUT.mp4 [step] [div]  small quick preview (x264)
  kaohsiung_waterline.py video  OUT.mp4 [nframes]      full 2560x1600 HEVC Main10 loop

Everything is deterministic (fixed seeds).  The static far scene (sky, hills,
city, 85 Sky Tower, cranes) is rasterised once with numpy/OpenCV at 4x and kept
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
    # light domes over the city (right) and the port (left)
    g1 = np.exp(-((x - 1830.0) / 620.0) ** 2) * np.exp(-t * 7.5)
    g2 = np.exp(-((x - 520.0) / 520.0) ** 2) * np.exp(-t * 9.0)
    g3 = np.exp(-((x - 1250.0) / 900.0) ** 2) * np.exp(-t * 14.0)
    dome = (AMBER * 0.016 + TEAL * 0.25)
    col = col + (g1 * 1.9 + g2 * 1.3 + g3 * 0.8)[..., None] * dome[None, None, :]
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


TOWER_X, TOWER_H = 1838.0, 322.0
TOWER_W = TOWER_H * 0.345


def tower_parts():
    cx, Hh, Wd = TOWER_X, TOWER_H, TOWER_W
    g = 0.25 * Wd
    parts = []
    # wings (outer shoulders stepped down), full height to 0.41H
    for sgn in (-1, 1):
        xi, xo = cx + sgn * g / 2, cx + sgn * Wd / 2
        xs = cx + sgn * (Wd / 2 - 0.085 * Wd)
        parts.append([(xi, 0), (xo, 0), (xo, 0.365 * Hh), (xs, 0.365 * Hh), (xs, 0.41 * Hh), (xi, 0.41 * Hh)])
    # bridge that closes the tall gap (slightly chamfered underside)
    ch = 0.03 * Wd
    parts.append([(cx - g / 2, 0.325 * Hh - ch), (cx - g / 2 + ch, 0.325 * Hh), (cx + g / 2 - ch, 0.325 * Hh),
                  (cx + g / 2, 0.325 * Hh - ch), (cx + g / 2, 0.42 * Hh), (cx - g / 2, 0.42 * Hh)])
    steps = [(0.41, 0.435, 0.385), (0.435, 0.46, 0.335), (0.46, 0.775, 0.288), (0.775, 0.82, 0.250),
             (0.82, 0.862, 0.208), (0.862, 0.90, 0.162), (0.90, 0.935, 0.118), (0.935, 0.965, 0.078)]
    for h0, h1, hw in steps:
        parts.append([(cx - hw * Wd, h0 * Hh), (cx + hw * Wd, h0 * Hh), (cx + hw * Wd, h1 * Hh), (cx - hw * Wd, h1 * Hh)])
    parts.append([(cx - 0.05 * Wd, 0.965 * Hh), (cx + 0.05 * Wd, 0.965 * Hh), (cx + 0.012 * Wd, 1.012 * Hh), (cx - 0.012 * Wd, 1.012 * Hh)])
    return parts, steps, g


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
    glowx = 0.55 + 0.9 * np.exp(-((X - 1830.0) / 800.0) ** 2) + 0.5 * np.exp(-((X - 500.0) / 600.0) ** 2)
    C += (cl * glowx * np.exp(-tt * 2.2))[..., None] * (TEAL * 0.22 + AMBER * 0.0035)[None, None, :]
    hazecol = sky_rgb(X, np.array([[3.0]], np.float32))[0]     # [W2,3]
    sil = ABYSS * 0.42

    E = np.zeros((H4, W4, 3), np.uint16)
    dyn = []

    def flush(mask, haze, extra=None, ground=0.35):
        m2 = cv2.resize(mask, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m2 = m2[::-1]                                         # row 0 = horizon
        hz = haze + (1 - haze) * ground * np.exp(-Hh_ / 24.0)
        col = sil[None, None, :] * (1 - hz)[..., None] + hazecol[None, :, :] * hz[..., None]
        if extra is not None:
            col = col + extra
        C[:] = C + (col - C) * m2[..., None]
        return m2

    def occlude(mask):
        E[mask > 96] = 0

    x1 = np.arange(W4, dtype=np.float32) / SS

    def ridge(prof, haze, tex=0.6):
        m = np.zeros((H4, W4), np.uint8)
        prof = np.maximum(prof, 0)
        pts = np.stack([x1, prof], 1)
        a_ = np.array([_pt(x, h) for x, h in pts[::2]] + [_pt(W + 2, -2), _pt(-2, -2)], np.int32)
        cv2.fillPoly(m, [a_], 255, lineType=cv2.LINE_AA, shift=SH)
        occlude(m)
        flush(m, haze)
        return prof

    # --- far ridge -------------------------------------------------------
    pr = 16 + 36 * fbm1(rng, W4, 5, 6, 0.55) ** 1.3 + 1.2 * fbm1(rng, W4, 300, 3)
    pr *= 0.55 + 0.45 * np.exp(-((x1 - 1250) / 1100) ** 2)
    ridge(pr, 0.62)
    # --- Shoushan on the left, a low headland on the right -----------------
    sh = 96 * np.exp(-np.abs((x1 - 330) / 430) ** 2.4) + 46 * np.exp(-((x1 - 880) / 240) ** 2)
    sh = sh * (0.80 + 0.36 * fbm1(rng, W4, 9, 6, 0.55)) + 1.6 * fbm1(rng, W4, 500, 3) - 3
    sh += 34 * np.exp(-np.abs((x1 - 2470) / 190) ** 2.2) * (0.8 + 0.3 * fbm1(rng, W4, 14, 5))
    sh = ridge(sh, 0.30)
    # hill lights: a road, scattered houses, a mast, a lighthouse
    for i in range(170):
        x = rng.uniform(0, 1150)
        hh = sh[int(x * SS)]
        if hh < 6:
            continue
        h = rng.uniform(1, hh * 0.55) * rng.random() ** 0.8
        c = AMBER if rng.random() < 0.8 else WARMW
        if rng.random() < 0.10:
            dyn.append(dict(x=x, h=h, sig=0.55, col=c, i=rng.uniform(0.4, 0.9), mode=0,
                            n=int(rng.integers(3, 9)), phi=rng.random(), amp=rng.uniform(0.25, 0.5)))
        else:
            lamp(E, x, h, rng.uniform(0.32, 0.5), c, rng.uniform(0.15, 0.8))
    mx = 352.0
    mh = sh[int(mx * SS)]
    m = np.zeros((H4, W4), np.uint8)
    line(m, (mx, mh - 1), (mx, mh + 30), 0.5)
    line(m, (mx - 1.5, mh - 1), (mx, mh + 14), 0.3)
    line(m, (mx + 1.5, mh - 1), (mx, mh + 14), 0.3)
    lx = 2478.0
    lh = sh[int(lx * SS)]
    rect(m, lx - 1.6, lx + 1.6, lh - 1, lh + 11)
    rect(m, lx - 2.4, lx + 2.4, lh + 8.6, lh + 9.4)
    flush(m, 0.3)
    lamp(E, mx, mh + 30.5, 0.5, CORAL, 1.5)
    lamp(E, mx, mh + 16, 0.4, CORAL, 0.7)
    dyn.append(dict(x=lx, h=lh + 10.2, sig=0.8, col=WARMW, i=2.2, mode=0, n=2, phi=0.3, amp=0.45))
    for i in range(34):
        x = rng.uniform(2330, 2560)
        hh = sh[int(min(x, W - 1) * SS)]
        if hh > 5:
            lamp(E, x, rng.uniform(1, hh * 0.5), 0.36, AMBER, rng.uniform(0.15, 0.6))

    # --- far city ----------------------------------------------------------
    def env_far(x):
        return 10 + 34 * np.exp(-((x - 1800) / 520) ** 2) + 12 * np.exp(-((x - 1150) / 300) ** 2)
    m = np.zeros((H4, W4), np.uint8)
    city(m, E, rng, 640, 2420, env_far, (6, 19), 0.10, 0.55, win=0.8, lit=0.9)
    occlude_m = m.copy()
    # windows were drawn before occlusion test of the same layer -> fine (they sit on it)
    flush(m, 0.62)
    # --- mid city with a few taller towers ----------------------------------
    def env_mid(x):
        return 14 + 52 * np.exp(-((x - 1860) / 380) ** 2) + 16 * np.exp(-((x - 1300) / 260) ** 2)
    m = np.zeros((H4, W4), np.uint8)
    Ebak = E.copy()
    E[:] = 0
    city(m, E, rng, 760, 2380, env_mid, (8, 26), 0.16, 0.85, win=1.0)
    for (tx, tw, th) in ((1596, 22, 128), (1668, 17, 96), (2012, 26, 150), (2096, 19, 104), (1468, 20, 84), (2190, 16, 76)):
        city(m, E, rng, tx, tx + tw - 1, lambda x, th=th: th / 0.9, (tw, tw + 0.1), 0.0, 0.9, win=1.0, lit=0.8)
    keep = m <= 96
    np.maximum(E, Ebak * keep[..., None].astype(np.uint16), out=E)
    del Ebak, keep, occlude_m
    flush(m, 0.40)

    # --- 85 Sky Tower -------------------------------------------------------
    parts, steps, gap = tower_parts()
    m = np.zeros((H4, W4), np.uint8)
    for p in parts:
        poly(m, p)
    line(m, (TOWER_X, 1.0 * TOWER_H), (TOWER_X, 1.105 * TOWER_H), 0.55)
    line(m, (TOWER_X, 1.0 * TOWER_H), (TOWER_X, 1.05 * TOWER_H), 0.95)
    occlude(m)
    # facade: vertical ribs, floor bands, soft up-lighting on the crown
    u = (X - TOWER_X) / TOWER_W
    v = Hh_ / TOWER_H
    ribs = 0.5 + 0.5 * np.cos(u * 2 * np.pi * 15.0)
    bands = 0.5 + 0.5 * np.cos(v * 2 * np.pi * 85.0 / 5.0)
    crown = np.clip((v - 0.70) / 0.28, 0, 1) ** 1.5
    shaft = np.clip((v - 0.41) / 0.1, 0, 1)
    side = 0.75 + 0.25 * np.tanh(u * 9.0)                       # one face catches more city light
    wash = (0.35 + 0.65 * ribs) * (0.8 + 0.2 * bands) * side
    extra = (wash * (0.055 + 0.050 * shaft))[..., None] * (TEAL * 1.0 + CYAN * 0.06)[None, None, :] \
        + (wash * crown * 0.060)[..., None] * (AMBER * 0.9)[None, None, :]
    # warm base glow from the streets
    extra = extra + (np.exp(-Hh_ / 16.0) * 0.012)[..., None] * AMBER[None, None, :]
    extra = extra * (np.abs(u) < 0.6)[..., None]
    flush(m, 0.20, extra.astype(np.float32), ground=0.25)
    del extra
    cx = TOWER_X
    fp = TOWER_H / 85.0
    # windows: wings (offices), shaft (hotel) -- sparse
    for sgn in (-1, 1):
        xi, xo = cx + sgn * gap / 2, cx + sgn * TOWER_W / 2
        xa, xb = min(xi, xo) + 1.2, max(xi, xo) - 1.2
        bp = 2.55
        nb = int((xb - xa) / bp)
        for f in range(2, 30):
            for b in range(nb):
                if rng.random() < 0.045:
                    wx = xa + b * bp
                    c = AMBER if rng.random() < 0.7 else WARMW
                    erect(E, wx, wx + 1.4, f * fp + 0.6, f * fp + 2.2, c, rng.uniform(0.2, 0.9) ** 1.4)
    hw = 0.288 * TOWER_W
    nb = int((2 * hw - 2.4) / 2.55)
    for f in range(40, 65):
        for b in range(nb):
            if rng.random() < 0.05:
                wx = cx - hw + 1.3 + b * 2.55
                c = AMBER if rng.random() < 0.75 else COOLW
                erect(E, wx, wx + 1.4, f * fp + 0.6, f * fp + 2.2, c, rng.uniform(0.2, 0.9) ** 1.4)
    # sky-lobby light bands and crown accents
    for (hb, hwf, ii) in ((0.413, 0.375, 0.10), (0.437, 0.325, 0.08), (0.777, 0.24, 0.13), (0.822, 0.20, 0.15),
                          (0.864, 0.155, 0.17), (0.902, 0.11, 0.19), (0.937, 0.07, 0.22)):
        erect(E, cx - hwf * TOWER_W, cx + hwf * TOWER_W, hb * TOWER_H, hb * TOWER_H + 0.55, AMBER, ii)
    erect(E, cx - gap / 2 + 1.0, cx + gap / 2 - 1.0, 0.318 * TOWER_H, 0.318 * TOWER_H + 0.5, COOLW, 0.25)
    dyn.append(dict(x=cx, h=1.108 * TOWER_H, sig=0.8, col=CORAL * np.array([1.0, 0.75, 0.75]), i=3.0,
                    mode=1, n=4, phi=0.37, amp=0.0))
    lamp(E, cx, 1.05 * TOWER_H, 0.4, CORAL, 0.9)
    for sgn in (-1, 1):
        lamp(E, cx + sgn * (TOWER_W / 2 - 1), 0.368 * TOWER_H, 0.4, CORAL, 0.8)

    # --- small far cranes on the right ---------------------------------------
    m = np.zeros((H4, W4), np.uint8)
    Etmp = np.zeros_like(E)
    for (x0, s, up) in ((2262, 58, True), (2318, 60, False), (2372, 57, True)):
        crane(m, Etmp, dyn, rng, x0, s, -1, up, haze_dim=0.55)
    occlude(m)
    np.maximum(E, Etmp, out=E)
    flush(m, 0.42)

    # --- quay: sheds, container stacks, lamp masts ---------------------------
    m = np.zeros((H4, W4), np.uint8)
    Etmp[:] = 0
    rect(m, -2, W + 2, -2, 2.2)
    x = 0.0
    while x < W:
        r = rng.random()
        if r < 0.30:                       # shed
            w = rng.uniform(28, 70)
            h = rng.uniform(5, 10)
            poly(m, [(x, 0), (x + w, 0), (x + w, h), (x + w / 2, h + rng.uniform(0.5, 2.5)), (x, h)])
            if rng.random() < 0.6:
                erect(Etmp, x + 2, x + w - 2, h * 0.45, h * 0.45 + 0.5, AMBER, rng.uniform(0.08, 0.3))
            x += w + rng.uniform(2, 30)
        elif r < 0.70 and (x < 1150 or x > 2150):   # container stacks
            n = int(rng.integers(3, 12))
            for i in range(n):
                tiers = int(rng.integers(1, 6))
                rect(m, x, x + 7.6, 0, 2.2 + tiers * 2.35)
                x += 8.0
            x += rng.uniform(3, 20)
        else:
            x += rng.uniform(10, 50)
    # lamp masts
    x = rng.uniform(5, 30)
    while x < W:
        port = x < 1180 or x > 2160
        hm = rng.uniform(22, 31) if port else rng.uniform(6, 11)
        line(m, (x, 0), (x, hm), 0.42 if port else 0.3)
        if port:
            rect(m, x - 2.0, x + 2.0, hm - 0.4, hm + 0.5)
            for dx in (-1.4, 0.0, 1.4):
                lamp(Etmp, x + dx, hm - 0.9, 0.5, AMBER, rng.uniform(1.6, 3.6))
        else:
            if rng.random() < 0.12:
                dyn.append(dict(x=x, h=hm + 0.4, sig=0.5, col=AMBER, i=rng.uniform(0.8, 1.6), mode=0,
                                n=int(rng.integers(3, 9)), phi=rng.random(), amp=rng.uniform(0.2, 0.4)))
            else:
                lamp(Etmp, x, hm + 0.4, 0.45, AMBER if rng.random() < 0.85 else COOLW, rng.uniform(0.5, 1.8))
        x += rng.uniform(34, 62) if port else rng.uniform(13, 34)
    # quay-edge lights very close to the water
    x = 3.0
    while x < W:
        if rng.random() < 0.8:
            c = AMBER if rng.random() < 0.9 else (CYAN if rng.random() < 0.5 else CORAL)
            lamp(Etmp, x, 2.9, 0.36, c, rng.uniform(0.2, 1.0))
        x += rng.uniform(7, 26)
    # --- the big cranes on the left -----------------------------------------
    for k, (x0, s, up) in enumerate(((208, 150, True), (356, 158, False), (512, 154, True), (690, 166, False), (905, 142, True))):
        crane(m, Etmp, dyn, rng, x0, s, 1, up, beacon=(k == 3))
    # a moored feeder ship under the cranes
    sx0, sx1 = 395.0, 835.0
    poly(m, [(sx0, 0), (sx1 + 6, 0), (sx1 + 20, 13.5), (sx1 - 2, 13.5), (sx1 - 2, 12), (sx0 + 4, 12), (sx0 - 3, 13)])
    xx = sx0 + 62
    while xx < sx1 - 30:
        tiers = int(rng.integers(1, 6))
        if not (xx > 610 and xx < 640):
            rect(m, xx, xx + 9.4, 12, 12.4 + tiers * 3.6)
        xx += 9.9
    rect(m, sx0 + 12, sx0 + 46, 12, 39)
    rect(m, sx0 + 8, sx0 + 50, 39, 42)
    rect(m, sx0 + 20, sx0 + 30, 42, 50)
    line(m, (sx0 + 34, 42), (sx0 + 34, 60), 0.45)
    line(m, (sx1 + 8, 13), (sx1 + 8, 24), 0.4)
    for f in range(5):
        for b in range(10):
            if rng.random() < 0.22:
                erect(Etmp, sx0 + 14 + b * 3.1, sx0 + 15.3 + b * 3.1, 15.5 + f * 4.6, 16.6 + f * 4.6, WARMW, rng.uniform(0.1, 0.5))
    lamp(Etmp, sx0 + 34, 60.5, 0.5, WARMW, 2.2)
    lamp(Etmp, sx1 + 8, 24.4, 0.42, COOLW, 1.3)
    lamp(Etmp, sx0 + 29, 44.5, 0.4, np.array([0.2, 1.0, 0.45], np.float32), 0.7)
    for i in range(9):
        lamp(Etmp, sx0 + 70 + i * 40 + rng.uniform(-6, 6), 13.2, 0.36, AMBER, rng.uniform(0.3, 0.9))
    occlude(m)
    np.maximum(E, Etmp, out=E)
    del Etmp
    hullx = np.exp(-Hh_ / 14.0) * ((X > sx0 - 3) & (X < sx1 + 20)) * 0.016
    flush(m, 0.10, (hullx[..., None] * AMBER[None, None, :]).astype(np.float32), ground=0.5)

    # --- a few faint stars, well below the bar --------------------------------
    for i in range(46):
        x = rng.uniform(0, W)
        h = rng.uniform(150, 452)
        b = rng.uniform(0.03, 0.22) ** 1.2
        if cl[min(H2 - 1, int(h * 2)), min(W2 - 1, int(x * 2))] > 0.05:
            continue
        if rng.random() < 0.2:
            dyn.append(dict(x=x, h=h, sig=0.5, col=COOLW, i=b * 1.3, mode=0, n=int(rng.integers(5, 12)),
                            phi=rng.random(), amp=0.45))
        else:
            lamp(E, x, h, 0.36, COOLW, b)

    # --- emission -> 2x, bloom ------------------------------------------------
    e2 = cv2.resize(E, (W2, H2), interpolation=cv2.INTER_AREA)[::-1].astype(np.float32) * (EG / 65535.0)
    del E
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
    elif mode == 'sheet':
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        R = Renderer()
        f0 = to_png8(R.frame(0.0))
        save_png(out + '/full.png', f0)
        save_png(out + '/half.png', cv2.resize(f0, (1280, 800), interpolation=cv2.INTER_AREA))
        crops = dict(tower=(1500, 130, 1100, 700), cranes=(60, 250, 1100, 620), mid=(900, 380, 1100, 500),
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
