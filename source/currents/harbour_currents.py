#!/usr/bin/env python3
"""Harbour Currents -- an animated bathymetric-print wallpaper, drawn entirely by code.

A harbour mouth, a long narrow sandbar island and a submarine canyon are described as
analytic / polygon geometry.  From it we derive a depth field (contours), a divergence-free
stream function (currents), thousands of streamlines, and light that travels along them.
The flow field is stationary; only the phase of the light moves, with an integer number of
cycles per loop, so the loop is exactly periodic.

  still:  python harbour_currents.py still  --t 0.30 --out frame.png [--scale 0.5]
  video:  python harbour_currents.py video  --out harbour-currents.mp4 [--scale 1] [--seconds 16]

Everything is seeded; the same command gives the same picture.
"""
import argparse, hashlib, os, subprocess, sys, time
import numpy as np

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
import numba as nb
import cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import moderngl

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")

W, H = 2560, 1600          # the picture, in "world" pixels
MARG = 200                 # fields extend this far past every edge
GW, GH = W + 2 * MARG, H + 2 * MARG
FPS = 24
SEED = 20261220

# palette (sRGB hex) ---------------------------------------------------------------
def srgb_to_lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def hexlin(h):
    return srgb_to_lin([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])

ABYSS = hexlin("#06141c")
TEAL = hexlin("#0d3440")
CYAN = hexlin("#4fd6d2")
AMBER = hexlin("#f2b35e")
CORAL = hexlin("#f27a5e")

# =====================================================================================
#  geometry
# =====================================================================================
def catmull(pts, n_per=24, closed=False):
    p = np.asarray(pts, np.float64)
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    t = np.linspace(0, 1, n_per, endpoint=False)[:, None]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out = np.vstack(out)
    if not closed:
        out = np.vstack([out, p[-2]])
    return out

def resample(poly, step):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / step), 2)
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, poly[:, 0]), np.interp(si, s, poly[:, 1])], 1)

def tangents(poly):
    t = np.gradient(poly, axis=0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)

def geometry():
    """All land polygons (world px, y down).  Sea is to the upper-left."""
    rng = np.random.default_rng(SEED + 1)
    spine = resample(catmull([(1040, 1900), (1200, 1668), (1375, 1432), (1560, 1212),
                              (1752, 1022), (1925, 878), (2030, 806)]), 6.0)
    tan = tangents(spine)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)          # points to the harbour side
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))])
    sL = s[-1]
    # sandbar half-width: thin, with slow wobble, narrowing to the tip
    wob = ndi.gaussian_filter1d(rng.standard_normal(len(s)), 14) * 26
    hw = 21 + wob + 9 * np.sin(s / 310.0 + 1.0)
    hw = np.clip(hw, 13, 34) * np.clip((sL - s) / 190.0, 0, 1) ** 0.55 + 7
    sea = spine - nrm * (hw * 0.85)[:, None]
    har = spine + nrm * (hw * 1.15)[:, None]
    tip = spine[-1] + tan[-1] * 9
    island = np.vstack([sea, tip[None], har[::-1]])

    # mainland: lagoon shore = spine offset to the harbour side, then a headland north
    off = 132 + 34 * np.sin(s / 420.0 + 0.4) + ndi.gaussian_filter1d(rng.standard_normal(len(s)), 20) * 40
    shore = spine + nrm * off[:, None]
    shore = shore[s < sL - 150]
    head = catmull([shore[-1], (2118, 866), (2132, 800), (2104, 742), (2100, 690), (2128, 618),
                    (2196, 540), (2290, 470), (2400, 410), (2540, 356), (2680, 318), (2900, 280)], 20)
    coast = np.vstack([shore, head[1:]])
    mainland = np.vstack([coast, [(2900, 2200)], [(800, 2200)]])

    # breakwaters at the mouth: two thin jetties pointing seaward (WNW)
    def jetty(a, b, w):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = (b - a) / np.linalg.norm(b - a); n = np.array([-t[1], t[0]])
        return np.array([a + n * w, b + n * w * 0.8, b + t * w * 0.9, b - n * w * 0.8, a - n * w])
    bw_s = jetty((2028, 804), (1940, 752), 3.6)
    bw_n = jetty((2102, 738), (2010, 676), 3.6)

    # dock basins cut into the mainland shore of the lagoon
    basins = []
    sh_s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(shore, axis=0), axis=1))])
    sh_t = tangents(shore); sh_n = np.stack([-sh_t[:, 1], sh_t[:, 0]], 1)
    pos = 250.0
    while pos < sh_s[-1] - 120:
        i = int(np.searchsorted(sh_s, pos))
        c, t, n = shore[i], sh_t[i], sh_n[i]
        wdt = rng.uniform(9, 15); dep = rng.uniform(46, 96)
        basins.append(np.array([c - t * wdt - n * 14, c + t * wdt - n * 14,
                                c + t * wdt + n * dep, c - t * wdt + n * dep]))
        pos += rng.uniform(52, 96) if rng.random() > 0.25 else rng.uniform(150, 230)

    # canyon axis: leaves the mouth, swings south-west parallel to the island, fans out
    axis = resample(catmull([(2075, 770), (2000, 716), (1900, 672), (1770, 668), (1625, 722),
                             (1470, 806), (1300, 846), (1120, 872), (940, 948), (760, 1052),
                             (560, 1104), (350, 1140), (140, 1236), (-90, 1340), (-320, 1420)], 24), 4.0)
    lamps = dict(bw=[bw_s[1:4].mean(0), bw_n[1:4].mean(0)], tip=spine[-1] - tan[-1] * 6)
    return dict(island=island, mainland=mainland, bw_s=bw_s, bw_n=bw_n, basins=basins,
                axis=axis, spine=spine, shore=shore, lamps=lamps)

# =====================================================================================
#  fields
# =====================================================================================
@nb.njit(parallel=True, cache=True)
def _sd_band(edges, px, py):
    out = np.empty(px.shape[0], np.float32)
    for k in nb.prange(px.shape[0]):
        x, y = px[k], py[k]
        best = 1e30; inside = False
        for e in range(edges.shape[0]):
            ax, ay, bx, by = edges[e, 0], edges[e, 1], edges[e, 2], edges[e, 3]
            dx, dy = bx - ax, by - ay
            t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-20)
            t = min(1.0, max(0.0, t))
            qx, qy = ax + t * dx - x, ay + t * dy - y
            dd = qx * qx + qy * qy
            if dd < best:
                best = dd
            if (ay > y) != (by > y):
                if x < ax + (y - ay) * dx / dy:
                    inside = not inside
        out[k] = -np.sqrt(best) if inside else np.sqrt(best)
    return out

def sdf_polys(polys, band=7.0):
    """Signed distance (negative inside) to a union of disjoint polygons, exact near the edge."""
    mask = np.zeros((GH, GW), np.uint8)
    for p in polys:
        q = np.round((np.asarray(p) + MARG - 0.5) * 16).astype(np.int32)
        cv2.fillPoly(mask, [q], 1, lineType=cv2.LINE_8, shift=4)
    d = (ndi.distance_transform_edt(mask == 0) - ndi.distance_transform_edt(mask == 1)).astype(np.float32)
    yy, xx = np.nonzero(np.abs(d) < band)
    edges = np.vstack([np.hstack([np.asarray(p), np.roll(np.asarray(p), -1, axis=0)]) for p in polys])
    d[yy, xx] = _sd_band(edges.astype(np.float64), xx - MARG + 0.5, yy - MARG + 0.5)
    return d

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def noise(rng, shape, sigma):
    n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="reflect")
    return n / n.std()

def build_fields():
    g = geometry()
    rng = np.random.default_rng(SEED + 2)
    d_main = sdf_polys([g["mainland"]])
    d_isl = sdf_polys([g["island"]])
    d_bws = sdf_polys([g["bw_s"]])
    d_bwn = sdf_polys([g["bw_n"]])
    d_bas = sdf_polys(g["basins"])
    d_m = np.maximum(np.minimum(d_main, d_bwn), -d_bas)        # mainland side
    d_i = np.minimum(d_isl, d_bws)                             # island side
    d = np.minimum(d_m, d_i)                                   # > 0 in water

    def half(a):                                               # 2 px grid by block mean
        return a.reshape(GH // 2, 2, GW // 2, 2).mean((1, 3))
    d2, dm2, di2 = half(d), half(d_m), half(d_i)
    h2, w2 = d2.shape
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    X = xx * 2 + 1 - MARG; Y = yy * 2 + 1 - MARG
    dpos = np.maximum(d2, 0)

    # canyon coordinates: distance r, signed side, arclength s in 0..1
    ax = g["axis"]
    at = tangents(ax)
    sa = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ax, axis=0), axis=1))]); sa /= sa[-1]
    r, idx = cKDTree(ax).query(np.stack([X.ravel(), Y.ravel()], 1), workers=2)
    r = r.reshape(h2, w2).astype(np.float32); idx = idx.reshape(h2, w2)
    s = sa[idx].astype(np.float32)
    side = np.sign((X - ax[idx, 0]) * at[idx, 1] - (Y - ax[idx, 1]) * at[idx, 0]).astype(np.float32)
    s = ndi.gaussian_filter(s, 10)
    cw = 30 + 230 * s ** 1.15                                   # canyon half-width
    ca = 0.06 + 0.36 * s ** 0.70                                # canyon depth

    n_big = noise(rng, (h2, w2), 150); n_mid = noise(rng, (h2, w2), 55); n_sm = noise(rng, (h2, w2), 20)
    # meandering thalweg: perturb the cross-canyon coordinate
    rs = r * side + (10 + 60 * s) * n_mid * 0.5
    z = 0.06 * (1 - np.exp(-dpos / 140)) + 0.94 * (1 - np.exp(-dpos / 860))
    off = smoothstep(0, 60, dpos)
    z += off * ca * np.exp(-(rs / cw) ** 2)
    z_flow = z + off * smoothstep(40, 400, dpos) * 0.022 * n_big     # a calmer surface steers the currents
    z += off * smoothstep(40, 400, dpos) * (0.030 * n_big + 0.010 * n_mid + 0.003 * n_sm)
    # side gullies feeding the canyon
    gul = np.maximum(0, noise(rng, (h2, w2), 34)) ** 2
    z += off * 0.018 * gul * np.exp(-(rs / (2.4 * cw)) ** 2)
    z = z.astype(np.float32)

    # land elevation, for a few dim land contours (a hill on the headland)
    hill = np.exp(-(((X - 2290) / 190) ** 2 + ((Y - 760) / 250) ** 2))
    elev = (np.maximum(-d2, 0) / 520 + 0.34 * hill * smoothstep(0, 60, -d2)
            + 0.05 * noise(rng, (h2, w2), 70) * smoothstep(10, 120, -d2)).astype(np.float32)

    # composition: where the eye is allowed to find detail
    topfade = smoothstep(84, 360, Y)
    f_coast = np.exp(-dpos / 330)
    f_can = np.exp(-(r / (2.3 * cw + 60)) ** 2) * (1 - 0.50 * s)
    f_corner = smoothstep(-700, 2300, X * 0.45 + Y * 1.0) * 0.12
    focus = np.clip(np.maximum(f_coast, f_can) * 0.92 + f_corner + 0.035, 0, 1) * topfade
    env = smoothstep(-0.15, 0.55, (X / W) * 0.5 + (Y / H) * 0.75 - 0.45)     # keep the upper left quiet
    focus = focus * (0.22 + 0.78 * env)
    focus = np.where(d2 < 0, topfade, focus).astype(np.float32)

    # stream function ---------------------------------------------------------------
    ramp = smoothstep(0, 64, dpos)
    wm = np.maximum(di2, 0) / (np.maximum(di2, 0) + np.maximum(dm2, 0) + 1e-3)
    wm = ndi.gaussian_filter(wm, 5)
    psi_j = (1.0 - 0.45 * s) * cw * 0.7 * np.tanh(rs / (0.7 * cw))
    n_psi = noise(rng, (h2, w2), 120); n_psi2 = noise(rng, (h2, w2), 45)
    def vel(p):
        gy, gx = np.gradient(p, 2.0)
        return gy, -gx
    ii = ((ax[:, 1] + MARG) / 2).astype(int).clip(0, h2 - 1); jj = ((ax[:, 0] + MARG) / 2).astype(int).clip(0, w2 - 1)
    # the jet runs seaward along the canyon axis; a broad offshore drift runs with the shelf current
    vx, vy = vel(ramp * psi_j)
    sj = 1.0 if np.mean(vx[ii, jj] * at[:, 0] + vy[ii, jj] * at[:, 1]) > 0 else -1.0
    vx, vy = vel(ramp * z_flow)
    sel = (d2 > 100) & (d2 < 600)
    tdir = np.array([-0.80, 0.60])
    if vx[sel].mean() * tdir[0] + vy[sel].mean() * tdir[1] < 0:
        tdir = -tdir
    psi_bg = tdir[0] * Y - tdir[1] * X
    psi = ramp * (0.80 * 860 * z_flow + sj * 1.25 * psi_j + 0.30 * psi_bg
                  + 0.20 * 120 * n_psi + 0.05 * 45 * n_psi2)
    vx, vy = vel(wm)
    k = 6
    sgn = np.sign(vx[ii[k], jj[k]] * at[k, 0] + vy[ii[k], jj[k]] * at[k, 1]) or 1.0
    psi = psi + sgn * 78.0 * wm
    vx, vy = vel(psi.astype(np.float32))
    sp = np.hypot(vx, vy)
    med = np.median(sp[(d2 > 80) & (focus > 0.3)])
    return dict(psi=(psi / med).astype(np.float32), d=d.astype(np.float32), z=z, focus=focus, elev=elev, vx=(vx / med).astype(np.float32),
                vy=(vy / med).astype(np.float32), s=s.astype(np.float32), r=r, cw=cw.astype(np.float32),
                d2=d2.astype(np.float32))

# =====================================================================================
#  streamlines
# =====================================================================================
@nb.njit(cache=True)
def _bil(a, x, y):
    gx = (x + MARG - 1.0) * 0.5; gy = (y + MARG - 1.0) * 0.5
    h, w = a.shape
    if gx < 0: gx = 0.0
    if gy < 0: gy = 0.0
    if gx > w - 1.001: gx = w - 1.001
    if gy > h - 1.001: gy = h - 1.001
    i = int(gx); j = int(gy); fx = gx - i; fy = gy - j
    return (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy

@nb.njit(cache=True)
def _trace(vx, vy, d2, seeds, length, ds, v0, smin, smax):
    n = seeds.shape[0]
    cap = 0
    for i in range(n):
        cap += int(length[i] / ds) + 4
    P = np.empty((cap, 3), np.float32)
    start = np.empty(n + 1, np.int64)
    tmp = np.empty((2, 4096, 3), np.float32)
    cnt = 0
    for i in range(n):
        start[i] = cnt
        half = int(length[i] / ds / 2) + 1
        m = np.zeros(2, np.int64)
        for dirn in range(2):
            sg = 1.0 if dirn == 0 else -1.0
            x = seeds[i, 0]; y = seeds[i, 1]; tau = 0.0
            for k in range(half):
                ux = _bil(vx, x, y); uy = _bil(vy, x, y); sp = np.sqrt(ux * ux + uy * uy)
                if sp < 1e-4: break
                mx = x + sg * 0.5 * ds * ux / sp; my = y + sg * 0.5 * ds * uy / sp
                ux = _bil(vx, mx, my); uy = _bil(vy, mx, my); sp = np.sqrt(ux * ux + uy * uy)
                if sp < 1e-4: break
                x += sg * ds * ux / sp; y += sg * ds * uy / sp
                if x < -MARG + 4 or x > W + MARG - 4 or y < -MARG + 4 or y > H + MARG - 4: break
                if _bil(d2, x, y) < 2.5: break
                tau += sg * ds / (min(smax, max(smin, sp)) * v0)
                tmp[dirn, m[dirn], 0] = x; tmp[dirn, m[dirn], 1] = y; tmp[dirn, m[dirn], 2] = tau
                m[dirn] += 1
        for k in range(m[1] - 1, -1, -1):
            P[cnt] = tmp[1, k]; cnt += 1
        P[cnt, 0] = seeds[i, 0]; P[cnt, 1] = seeds[i, 1]; P[cnt, 2] = 0.0; cnt += 1
        for k in range(m[0]):
            P[cnt] = tmp[0, k]; cnt += 1
    start[n] = cnt
    return P[:cnt], start

def build_lines(F, loop_s):
    rng = np.random.default_rng(SEED + 3)
    d2, focus = F["d2"], F["focus"]
    h2, w2 = d2.shape

    def seeds(n, dens):
        out = np.empty((0, 2), np.float32)
        dens = dens / dens.max()
        while len(out) < n:
            p = np.stack([rng.uniform(-60, W + 60, n * 4), rng.uniform(40, H + 60, n * 4)], 1)
            j = ((p[:, 0] + MARG) / 2).astype(int); i = ((p[:, 1] + MARG) / 2).astype(int)
            keep = rng.random(n * 4) < dens[i, j]
            out = np.vstack([out, p[keep].astype(np.float32)])
        return out[:n]

    water = (d2 > 5)
    dens_top = water * (0.035 + focus ** 1.25)
    dens_deep = water * (0.10 + focus) * (d2 > 60)
    layers = []
    #        n     length range     ds   layer id
    spec = [(13500, (140, 1500), 4.0, 0), (2600, (700, 2400), 6.0, 1)]
    for n, (l0, l1), ds, lid in spec:
        sd = seeds(n, dens_top if lid == 0 else dens_deep)
        length = np.exp(rng.uniform(np.log(l0), np.log(l1), n)).astype(np.float32)
        v0 = 58.0 if lid == 0 else 40.0                          # px / s at median flow
        P, start = _trace(F["vx"], F["vy"], d2, sd, length, ds, v0, 0.42, 1.9)
        layers.append((P, start, lid))
    # merge, drop stubs
    Ps, par, inst = [], [], []
    lid_run = 0
    for P, start, lid in layers:
        for i in range(len(start) - 1):
            a, b = start[i], start[i + 1]
            if b - a < (30 if lid == 0 else 40):
                continue
            p = P[a:b]
            tau = (p[:, 2] - p[0, 2]) / loop_s                 # in loops, starting at 0
            u = np.linspace(0, 1, b - a, dtype=np.float32)
            Ps.append((p[:, :2], tau, u, lid_run, lid))
            lid_run += 1
    n_lines = lid_run
    psi_f = F["psi"]
    psi_at = lambda q: psi_f[int(np.clip((q[1] + MARG) / 2, 0, h2 - 1)), int(np.clip((q[0] + MARG) / 2, 0, w2 - 1))]
    tot = sum(len(p[0]) - 1 for p in Ps)
    I = np.empty((tot, 9), np.float32)
    prm = np.zeros((2, n_lines, 4), np.float32)
    tau_rng = np.zeros((n_lines, 2), np.float32)
    vstart = np.zeros(n_lines + 1, np.int64)
    V = np.empty((tot + n_lines, 4), np.float32)                # x, y, tau, u  (for particle lookup)
    c = 0; cv = 0
    r = np.random.default_rng(SEED + 4)
    j = None
    for xy, tau, u, li, lid in Ps:
        m = len(xy) - 1
        I[c:c + m, 0:2] = xy[:-1]; I[c:c + m, 2:4] = xy[1:]
        I[c:c + m, 4] = tau[:-1]; I[c:c + m, 5] = tau[1:]
        I[c:c + m, 6] = u[:-1]; I[c:c + m, 7] = u[1:]; I[c:c + m, 8] = li
        c += m
        V[cv:cv + m + 1, 0:2] = xy; V[cv:cv + m + 1, 2] = tau; V[cv:cv + m + 1, 3] = u
        vstart[li] = cv; cv += m + 1
        tau_rng[li] = (tau[0], tau[-1])
        # --- per-line parameters
        span = tau[-1]
        k = r.choice([1, 2, 3], p=[0.50, 0.36, 0.14]) if lid == 0 else 1
        # loosely coherent phase: neighbouring lines pulse together, like shoals
        mid = xy[len(xy) // 2]
        coh = 0.5 + 0.5 * np.sin(mid[0] * 0.0041 + 1.3) * np.cos(mid[1] * 0.0052 - 0.4)
        phase = (0.55 * coh + r.random()) % 1.0
        pv = psi_at(mid)
        rib = 0.5 + 0.5 * np.sin(pv / 9.0 + 2.0 * np.sin(pv / 31.0) + 1.7 * np.sin(pv / 77.0 + 1.0))
        bright = float(np.exp(r.normal(0, 0.60))) * (0.22 + 1.25 * rib ** 2.2)
        tint = r.random()
        acc = 0.0
        ra = r.random()
        if lid == 0 and ra < 0.007: acc = 1.0                    # coral
        elif lid == 0 and ra < 0.011: acc = 2.0                  # amber
        width = (0.85 + 0.6 * r.random() ** 2) if lid == 0 else (4.5 + 5.0 * r.random())
        tail = (0.030 + 0.050 * r.random()) * k if lid == 0 else 0.16
        part = 1.0 if (lid == 0 and r.random() < 0.16) else 0.0
        prm[0, li] = (phase, k, bright, tint)
        prm[1, li] = (width, tail, acc + 4.0 * lid, part)
    vstart[n_lines] = cv
    return dict(inst=I, prm=prm, V=V, vstart=vstart, tau_rng=tau_rng, n_lines=n_lines)

def cached(name, fn, *a):
    os.makedirs(CACHE, exist_ok=True)
    src = open(__file__, "rb").read().split(b"#  stream" + b"lines" if name == "fields" else b"#  rend" + b"ering")[0]
    key = hashlib.md5(src + repr(a).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f"{name}-{key}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    for f in os.listdir(CACHE):
        if f.startswith(name + "-"):
            os.remove(os.path.join(CACHE, f))
    t0 = time.time()
    out = fn(*a)
    np.savez(path, **out)
    print(f"[{name}] built in {time.time() - t0:.1f}s", file=sys.stderr)
    return out

# =====================================================================================
#  rendering
# =====================================================================================
VS_FULL = """
#version 330
in vec2 in_c;
out vec2 v_uv;
uniform vec4 u_rect;   // sub-rectangle of the target, in 0..1 (x0,y0,x1,y1)
void main(){ v_uv = mix(u_rect.xy, u_rect.zw, in_c); gl_Position = vec4(in_c*2.0-1.0, 0.0, 1.0); }
"""

GLSL_COMMON = """
const vec2 ORG = vec2(-%(MARG)d.0);
const vec2 GSZ = vec2(%(GW)d.0, %(GH)d.0);
const vec3 ABYSS = vec3(%(ABYSS)s);
const vec3 TEAL  = vec3(%(TEAL)s);
const vec3 CYAN  = vec3(%(CYAN)s);
const vec3 AMBER = vec3(%(AMBER)s);
const vec3 CORAL = vec3(%(CORAL)s);
vec4 bicubic(sampler2D t, vec2 uv){
    vec2 ts = vec2(textureSize(t, 0));
    vec2 p = uv*ts - 0.5; vec2 f = fract(p); p -= f;
    vec2 f2 = f*f, f3 = f2*f;
    vec2 w0 = (1.0 - 3.0*f + 3.0*f2 - f3)/6.0;
    vec2 w1 = (4.0 - 6.0*f2 + 3.0*f3)/6.0;
    vec2 w2 = (1.0 + 3.0*f + 3.0*f2 - 3.0*f3)/6.0;
    vec2 w3 = f3/6.0;
    vec2 s0 = w0 + w1, s1 = w2 + w3;
    vec2 o0 = (p - 0.5 + w1/s0)/ts + 0.5/ts, o1 = (p + 1.5 + w3/s1)/ts + 0.5/ts;
    return (texture(t, vec2(o0.x, o0.y))*s0.x + texture(t, vec2(o1.x, o0.y))*s1.x)*s0.y
         + (texture(t, vec2(o0.x, o1.y))*s0.x + texture(t, vec2(o1.x, o1.y))*s1.x)*s1.y;
}
"""

# ---- static background: depth tint, terraces, contours, coast, land -------------------
FS_BG = """
#version 330
%(COMMON)s
in vec2 v_uv;
out vec4 o;
uniform sampler2D u_sdf;   // land signed distance, 1 px grid
uniform sampler2D u_fld;   // z, focus, land elevation, canyon s   (2 px grid)
uniform float u_px;        // world size of one render pixel
uniform float u_opx;       // world size of one OUTPUT pixel
float iso(float v, float interval, float g, float hw){
    float fr = abs(fract(v/interval - 0.5) - 0.5)*interval;
    float dist = fr/max(g, 1e-7);
    return 1.0 - smoothstep(hw - 0.6*u_px, hw + 0.6*u_px, dist);
}
float lineAt(float dist, float hw){ return 1.0 - smoothstep(hw - 0.6*u_px, hw + 0.6*u_px, abs(dist)); }
void main(){
    vec2 wp = v_uv*vec2(%(W)d.0, %(H)d.0);
    vec2 guv = (wp - ORG)/GSZ;
    float d = bicubic(u_sdf, guv).r;
    vec4 f = bicubic(u_fld, guv);
    float z = f.r, focus = f.g, elev = f.b;
    vec2 gz = vec2(dFdx(z), dFdy(z))/u_px;
    float g = length(gz);
    float gE = length(vec2(dFdx(elev), dFdy(elev)))/u_px;
    float top = smoothstep(84.0, 360.0, wp.y);
    float P = u_opx;                                   // one output pixel

    // ---------- water: stepped depth tint, like stacked sheets of glass
    const float I1 = 0.016666667, I5 = 0.083333333;
    float t5 = z/I5, fl = fract(t5);
    float zq = mix(z, (floor(t5) + 0.5)*I5, 0.55);
    float lit = pow(1.0 - smoothstep(0.0, 0.92, zq), 2.2);
    vec3 col = mix(ABYSS*0.86, TEAL*1.02, lit*(0.25 + 0.75*focus));
    // soft shadow thrown onto the deeper sheet below each index contour
    float flat_ = smoothstep(1.0/9000.0, 1.0/2500.0, g);
    float ddW = fl*I5/max(g, 1e-7);
    col *= 1.0 - 0.46*flat_*exp(-ddW/(22.0*P))*(0.35 + 0.65*focus);
    float duW = (1.0 - fl)*I5/max(g, 1e-7);
    col += TEAL*0.10*flat_*exp(-duW/(5.0*P))*focus;
    // relief shading, light from the upper left
    vec2 ld = normalize(vec2(-0.6, -0.8));
    float sh = dot(gz, ld)/(g + 1.0/600.0);
    col *= 1.0 + 0.36*sh*smoothstep(0.0, 1.0/900.0, g)*focus;

    // ---------- contours
    float deepfade = mix(1.0, 0.42, smoothstep(0.1, 0.95, z));
    float c1 = iso(z, I1, g, 0.33*P)*flat_;
    float c5 = iso(z, I5, g, 0.70*P)*flat_;
    float cm = (0.050 + 0.95*focus)*deepfade;
    col += mix(TEAL, CYAN, 0.55)*0.27*c1*cm;
    col += mix(TEAL, CYAN, 0.85)*0.56*c5*cm;
    // classic chart "water-lining" just off the shore
    float wl = lineAt(d - 5.0, 0.36*P)*0.34 + lineAt(d - 11.5, 0.33*P)*0.20 + lineAt(d - 20.0, 0.30*P)*0.11;
    col += CYAN*0.30*wl*focus;

    // ---------- faint graticule crosses, the registration marks of a print
    vec2 q = mod(wp + vec2(160.0, 160.0), 320.0) - 160.0;
    float cr = max(lineAt(q.x, 0.34*P)*step(abs(q.y), 6.5), lineAt(q.y, 0.34*P)*step(abs(q.x), 6.5));
    col += CYAN*0.050*cr*(0.25 + 0.75*focus)*top;

    // ---------- land
    float land = smoothstep(0.6*u_px, -0.6*u_px, d);
    vec3 lc = ABYSS*0.80 + TEAL*0.16*smoothstep(0.0, 0.5, elev);
    float hd = (wp.x + wp.y)*0.70710678;
    float hatch = lineAt(mod(hd, 7.0) - 3.5, 0.30*P)*smoothstep(-4.0, -9.0, d);
    lc += TEAL*0.42*hatch*exp(d/260.0);
    float e1 = iso(elev, 0.05, gE, 0.36*P)*smoothstep(1.0/9000.0, 1.0/2500.0, gE)*smoothstep(-6.0, -14.0, d);
    lc += mix(TEAL, CYAN, 0.25)*0.26*e1;
    lc += CYAN*0.10*lineAt(d + 4.5, 0.30*P);
    col = mix(col, lc, land);
    col += CYAN*0.62*lineAt(d, 0.66*P);                     // the coastline itself

    col = mix(ABYSS, col, top);
    o = vec4(col, 1.0);
}
"""

FS_RESOLVE = """
#version 330
out vec4 o;
uniform sampler2D u_tex; uniform int u_n; uniform ivec2 u_org;
void main(){
    ivec2 b = (ivec2(gl_FragCoord.xy) - u_org)*u_n;
    vec4 a = vec4(0.0);
    for(int j=0;j<u_n;j++) for(int i=0;i<u_n;i++) a += texelFetch(u_tex, b + ivec2(i,j), 0);
    o = a/float(u_n*u_n);
}
"""

# ---- streamlines ------------------------------------------------------------------
VS_LINE = """
#version 330
%(COMMON)s
in vec2 in_c;
in vec4 in_p;      // p0, p1
in vec4 in_t;      // tau0, tau1, u0, u1
in float in_id;
uniform sampler2D u_prm;
uniform sampler2D u_fld;
uniform float u_s;          // device px per world px
out float v_dist; out float v_tau; out float v_u; out float v_hw;
flat out vec4 v_a; flat out vec4 v_b;
out float v_focus; out float v_z;
void main(){
    int id = int(in_id + 0.5);
    v_a = texelFetch(u_prm, ivec2(id & 2047, 2*(id >> 11)), 0);
    v_b = texelFetch(u_prm, ivec2(id & 2047, 2*(id >> 11) + 1), 0);
    float layer = floor(v_b.z/4.0);
    float w = v_b.x;
    float hw = (layer < 0.5) ? max(w*0.5, 0.5/u_s) + 1.0/u_s : w*1.6;
    vec2 t = normalize(in_p.zw - in_p.xy); vec2 n = vec2(-t.y, t.x);
    vec2 p = mix(in_p.xy, in_p.zw, in_c.x) + n*in_c.y*hw;
    v_dist = in_c.y*hw; v_hw = w;
    v_tau = mix(in_t.x, in_t.y, in_c.x); v_u = mix(in_t.z, in_t.w, in_c.x);
    vec4 f = texture(u_fld, (p - ORG)/GSZ);
    v_focus = f.g; v_z = f.r;
    gl_Position = vec4(p/vec2(%(W)d.0, %(H)d.0)*2.0 - 1.0, 0.0, 1.0);
}
"""

FS_LINE = """
#version 330
%(COMMON)s
in float v_dist; in float v_tau; in float v_u; in float v_hw;
flat in vec4 v_a; flat in vec4 v_b;
in float v_focus; in float v_z;
uniform float u_s; uniform float u_t; uniform int u_mode;   // 0 static print, 1 travelling light
out vec4 o;
void main(){
    float phase = v_a.x, k = v_a.y, bright = v_a.z, tint = v_a.w;
    float layer = floor(v_b.z/4.0), acc = v_b.z - 4.0*layer, tail = v_b.y;
    float cov;
    if(layer < 0.5){
        float w = v_hw*u_s;                                    // width in device px
        float hw = max(w, 1.0)*0.5;
        cov = clamp(hw + 0.5 - abs(v_dist)*u_s, 0.0, 1.0)*min(w, 1.0);
    } else {
        float sg = v_hw*0.5; cov = exp(-v_dist*v_dist/(2.0*sg*sg));
    }
    float taper = smoothstep(0.0, 0.16, v_u)*smoothstep(1.0, 0.70, v_u);
    float deep = smoothstep(0.15, 0.95, v_z);
    vec3 c = mix(mix(TEAL*2.4, CYAN, 0.55), CYAN, tint*tint);
    c = mix(c, mix(TEAL*2.2, CYAN, 0.30), deep*0.7);
    if(acc > 1.5) c = AMBER; else if(acc > 0.5) c = CORAL;
    float m = v_focus*taper*cov*mix(1.0, 0.45, deep);
    float a;
    if(u_mode == 0){
        a = (layer < 0.5) ? 0.0100*bright : 0.0036*bright;
        if(acc > 0.5) a *= 0.8;
    } else {
        float x = fract(v_tau*k - u_t + phase);                // 1- at the head, falling behind it
        float fw = max(fwidth(v_tau*k), 1e-6);
        float head = smoothstep(0.0, 1.5*fw, 1.0 - x) ;
        float e = exp(-(1.0 - x)/tail);
        a = (layer < 0.5) ? (0.26*e*e + 0.07*e)*head*bright : 0.012*e*head*bright;
        if(acc > 0.5) a *= 1.25;
    }
    o = vec4(c*a*m, 1.0);
}
"""

# ---- particles and lamps -----------------------------------------------------------
VS_SPR = """
#version 330
in vec2 in_c;
in vec4 in_s;     // x, y, radius(world px), intensity
in vec3 in_col;
uniform float u_s;
out vec2 v_q; out vec3 v_col; out float v_r;
void main(){
    float ext = in_s.z*9.0 + 2.0/u_s;
    vec2 p = in_s.xy + in_c*ext;
    v_q = in_c*ext; v_col = in_col*in_s.w; v_r = in_s.z;
    gl_Position = vec4(p/vec2(%(W)d.0, %(H)d.0)*2.0 - 1.0, 0.0, 1.0);
}
"""
FS_SPR = """
#version 330
in vec2 v_q; in vec3 v_col; in float v_r;
out vec4 o;
void main(){
    float d = length(v_q)/v_r;
    float core = exp(-d*d*1.1);
    float halo = 0.055/(1.0 + d*d*0.55);                 // inverse-square falloff of a point light
    halo *= smoothstep(9.0, 4.0, d);
    o = vec4(v_col*(core + halo), 1.0);
}
"""

# ---- bloom ------------------------------------------------------------------------
FS_DOWN = """
#version 330
in vec2 v_uv; out vec4 o; uniform sampler2D u_tex;
void main(){
    vec2 ts = 1.0/vec2(textureSize(u_tex, 0));
    o = 0.25*(texture(u_tex, v_uv + ts*vec2(-0.5,-0.5)) + texture(u_tex, v_uv + ts*vec2(0.5,-0.5))
            + texture(u_tex, v_uv + ts*vec2(-0.5,0.5)) + texture(u_tex, v_uv + ts*vec2(0.5,0.5)));
}
"""
FS_BLUR = """
#version 330
in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec2 u_dir;
void main(){
    vec2 ts = u_dir/vec2(textureSize(u_tex, 0));
    const float w[5] = float[5](0.2270270, 0.1945946, 0.1216216, 0.0540541, 0.0162162);
    vec4 a = texture(u_tex, v_uv)*w[0];
    for(int i=1;i<5;i++){ a += (texture(u_tex, v_uv + ts*float(i)) + texture(u_tex, v_uv - ts*float(i)))*w[i]; }
    o = a;
}
"""
FS_BAKE = """
#version 330
%(COMMON)s
in vec2 v_uv; out vec4 o;
uniform sampler2D u_bg; uniform sampler2D u_l; uniform sampler2D u_b4; uniform sampler2D u_b16;
void main(){
    vec3 c = texture(u_bg, v_uv).rgb + texture(u_l, v_uv).rgb
           + 0.14*bicubic(u_b4, v_uv).rgb + 0.10*bicubic(u_b16, v_uv).rgb;
    o = vec4(c, 1.0);
}
"""
FS_COMP = """
#version 330
%(COMMON)s
in vec2 v_uv; out vec4 o;
uniform sampler2D u_base; uniform sampler2D u_l; uniform sampler2D u_b4; uniform sampler2D u_b16;
vec3 oetf(vec3 c){ return mix(12.92*c, 1.055*pow(max(c, 1e-6), vec3(1.0/2.4)) - 0.055, step(0.0031308, c)); }
void main(){
    vec3 c = texture(u_base, v_uv).rgb + texture(u_l, v_uv).rgb
           + 0.50*bicubic(u_b4, v_uv).rgb + 0.42*bicubic(u_b16, v_uv).rgb;
    // gentle shoulder so nothing ever clips or glares
    const float K = 0.42;
    c = mix(c, K + (0.80 - K)*(1.0 - exp(-(c - K)/(0.80 - K))), step(K, c));
    o = vec4(oetf(c), 1.0);
}
"""
# ---- BT.709 limited range 10 bit, dithered with one fixed pattern ---------------------
FS_Y = """
#version 330
out float o; uniform sampler2D u_tex; uniform sampler2D u_dith;
void main(){
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(u_tex, p, 0).rgb;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    vec2 n = texelFetch(u_dith, p & 255, 0).rg;
    o = floor(clamp(64.0 + 876.0*y + (n.x + n.y - 1.0), 64.0, 940.0) + 0.5)/65535.0;
}
"""
FS_C = """
#version 330
out vec2 o; uniform sampler2D u_tex; uniform sampler2D u_dith;
void main(){
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 ts = 1.0/vec2(textureSize(u_tex, 0));
    // 4:2:0, chroma co-sited with the left luma column, centred between the two rows
    vec2 b = vec2(float(2*p.x) + 0.5, float(2*p.y) + 1.0);
    vec3 c = 0.5*(texture(u_tex, (b + vec2(-0.5, 0.0))*ts).rgb + texture(u_tex, (b + vec2(0.5, 0.0))*ts).rgb);
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    vec2 cc = vec2((c.b - y)/1.8556, (c.r - y)/1.5748);
    vec2 n1 = texelFetch(u_dith, (p + ivec2(97, 41)) & 255, 0).rg;
    vec2 n2 = texelFetch(u_dith, (p + ivec2(13, 171)) & 255, 0).rg;
    vec2 n = vec2(n1.x + n1.y, n2.x + n2.y) - 1.0;
    o = floor(clamp(512.0 + 896.0*cc + n, 64.0, 960.0) + 0.5)/65535.0;
}
"""

def dither_pattern():
    """A fixed 256x256 two-channel blue-ish noise tile (high-passed white noise, rank-equalised)."""
    rng = np.random.default_rng(SEED + 9)
    out = np.empty((256, 256, 2), np.float32)
    for c in range(2):
        n = rng.random((256, 256))
        for _ in range(3):
            n = n - ndi.gaussian_filter(n, 1.4, mode="wrap")
            n = np.argsort(np.argsort(n.ravel())).reshape(256, 256) / 65536.0
        out[..., c] = n
    return out


class Renderer:
    def __init__(self, scale=1.0, ss=3, loop_s=16.0, verbose=True):
        self.s = scale
        self.w, self.h = int(round(W * scale)), int(round(H * scale))
        assert self.w % 16 == 0 and self.h % 16 == 0
        self.loop_s = loop_s
        self.log = (lambda *a: print(*a, file=sys.stderr, flush=True)) if verbose else (lambda *a: None)
        F = cached("fields", build_fields)
        L = cached("lines", build_lines_cached, loop_s)
        self.F, self.L = F, L
        self.geo = geometry()
        ctx = self.ctx = moderngl.create_standalone_context(backend="egl", require=330)
        ctx.disable(moderngl.DEPTH_TEST)
        fmt = dict(MARG=MARG, GW=GW, GH=GH, W=W, H=H,
                   **{n: ",".join(f"{v:.7f}" for v in c) for n, c in
                      dict(ABYSS=ABYSS, TEAL=TEAL, CYAN=CYAN, AMBER=AMBER, CORAL=CORAL).items()})
        fmt["COMMON"] = GLSL_COMMON % fmt
        P = lambda vs, fs: ctx.program(vertex_shader=vs % fmt if "%(" in vs else vs,
                                       fragment_shader=fs % fmt if "%(" in fs else fs)
        self.quad = ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes())
        self.quadc = ctx.buffer(np.array([0, -1, 1, -1, 0, 1, 1, 1], "f4").tobytes())
        self.quads = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.p_bg, self.p_res = P(VS_FULL, FS_BG), P(VS_FULL, FS_RESOLVE)
        self.p_line, self.p_spr = P(VS_LINE, FS_LINE), P(VS_SPR, FS_SPR)
        self.p_down, self.p_blur = P(VS_FULL, FS_DOWN), P(VS_FULL, FS_BLUR)
        self.p_bake, self.p_comp = P(VS_FULL, FS_BAKE), P(VS_FULL, FS_COMP)
        self.p_y, self.p_c = P(VS_FULL, FS_Y), P(VS_FULL, FS_C)
        self.v = {n: ctx.vertex_array(p, [(self.quad, "2f", "in_c")]) for n, p in
                  dict(bg=self.p_bg, res=self.p_res, down=self.p_down, blur=self.p_blur, bake=self.p_bake,
                       comp=self.p_comp, y=self.p_y, c=self.p_c).items()}
        for p in (self.p_bg, self.p_res, self.p_down, self.p_blur, self.p_bake, self.p_comp, self.p_y, self.p_c):
            if p.get("u_rect", None) is not None:
                p["u_rect"].value = (0, 0, 1, 1)

        def tex(size, comps, data=None, dtype="f2", linear=True, repeat=False):
            t = ctx.texture(size, comps, data, dtype=dtype)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR) if linear else (moderngl.NEAREST, moderngl.NEAREST)
            t.repeat_x = t.repeat_y = repeat
            return t
        self.t_sdf = tex((GW, GH), 1, F["d"].tobytes(), "f4")
        fld = np.stack([F["z"], F["focus"], F["elev"], F["s"]], -1).astype("f4")
        self.t_fld = tex((GW // 2, GH // 2), 4, fld.tobytes(), "f4")
        nl = int(L["n_lines"]); rows = (nl + 2047) // 2048
        pt = np.zeros((rows * 2, 2048, 4), "f4")
        for r_ in range(rows):
            seg = L["prm"][:, r_ * 2048:(r_ + 1) * 2048]
            pt[2 * r_, :seg.shape[1]] = seg[0]; pt[2 * r_ + 1, :seg.shape[1]] = seg[1]
        self.t_prm = tex((2048, rows * 2), 4, pt.tobytes(), "f4", linear=False)
        self.t_dith = tex((256, 256), 2, dither_pattern().tobytes(), "f4", linear=False, repeat=True)
        w, h = self.w, self.h
        mk = lambda sz, c=4, dt="f2": tex(sz, c, None, dt)
        self.t_bg, self.t_base, self.t_l, self.t_fin = mk((w, h)), mk((w, h)), mk((w, h)), mk((w, h))
        self.t_h2 = mk((w // 2, h // 2)); self.t_h4 = mk((w // 4, h // 4)); self.t_h4b = mk((w // 4, h // 4))
        self.t_h8 = mk((w // 8, h // 8)); self.t_h16 = mk((w // 16, h // 16)); self.t_h16b = mk((w // 16, h // 16))
        self.t_y = mk((w, h), 1, "nu2"); self.t_c = mk((w // 2, h // 2), 2, "nu2")
        self.fb = {n: ctx.framebuffer([t]) for n, t in
                   dict(bg=self.t_bg, base=self.t_base, l=self.t_l, fin=self.t_fin, h2=self.t_h2, h4=self.t_h4,
                        h4b=self.t_h4b, h8=self.t_h8, h16=self.t_h16, h16b=self.t_h16b, y=self.t_y, c=self.t_c).items()}

        # line instances, in chunks so that no single draw is long
        I = L["inst"]
        self.line_vaos = []
        CH = 220000
        for a in range(0, len(I), CH):
            b = ctx.buffer(I[a:a + CH].tobytes())
            vao = ctx.vertex_array(self.p_line, [(self.quadc, "2f", "in_c"),
                                                 (b, "4f 4f 1f /i", "in_p", "in_t", "in_id")])
            self.line_vaos.append((vao, len(I[a:a + CH])))
        self.spr_buf = ctx.buffer(reserve=60000 * 7 * 4, dynamic=True)
        self.spr_vao = ctx.vertex_array(self.p_spr, [(self.quads, "2f", "in_c"),
                                                     (self.spr_buf, "4f 3f /i", "in_s", "in_col")])
        self._particle_tables()
        self._lamps()
        self._bake(ss)

    # ------------------------------------------------------------------
    def _particle_tables(self):
        L = self.L
        prm = L["prm"]
        sel = np.nonzero(prm[1, :, 3] > 0.5)[0]
        self.pt_line = sel
        self.pt_phase = prm[0, sel, 0].astype(np.float64); self.pt_k = prm[0, sel, 1].astype(np.float64)
        self.pt_bright = prm[0, sel, 2]; self.pt_acc = prm[1, sel, 2] % 4
        self.pt_t0 = L["tau_rng"][sel, 0].astype(np.float64); self.pt_t1 = L["tau_rng"][sel, 1].astype(np.float64)
        V = L["V"]; vs = L["vstart"]
        lid = np.repeat(np.arange(L["n_lines"]), np.diff(vs))
        self.gtau = V[:, 2].astype(np.float64) + lid * 64.0      # globally monotonic key
        rng = np.random.default_rng(SEED + 5)
        self.pt_size = (1.05 + 1.1 * rng.random(len(sel)) ** 2.2).astype(np.float32)
        f = self.F["focus"]
        self.focus_at = lambda x, y: f[np.clip(((y + MARG) / 2).astype(int), 0, f.shape[0] - 1),
                                       np.clip(((x + MARG) / 2).astype(int), 0, f.shape[1] - 1)]

    def _lamps(self):
        g = self.geo
        rng = np.random.default_rng(SEED + 6)
        lamps = []   # x, y, radius, intensity, colour, cycles, phase
        for p in g["lamps"]["bw"]:
            lamps.append((p[0], p[1], 2.6, 1.00, AMBER, 2, rng.random()))
        lamps.append((*g["lamps"]["tip"], 2.0, 0.55, AMBER, 1, rng.random()))
        sh = g["shore"]
        for i in rng.choice(np.arange(40, len(sh) - 20), 7, replace=False):
            t = sh[min(i + 1, len(sh) - 1)] - sh[i - 1]; t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            q = sh[i] + n * rng.uniform(5, 9)
            lamps.append((q[0], q[1], 1.5, 0.34 + 0.25 * rng.random(), AMBER, int(rng.integers(1, 3)), rng.random()))
        ax = g["axis"]
        for i, sdn in ((34, 1), (62, -1), (96, 1)):                # channel buoys beside the fairway
            t = ax[i + 1] - ax[i - 1]; t /= np.linalg.norm(t); n = np.array([-t[1], t[0]])
            q = ax[i] + n * sdn * 30
            lamps.append((q[0], q[1], 1.7, 0.62, CORAL, 3, rng.random()))
        self.lamps = lamps

    # ------------------------------------------------------------------
    def _full(self, name, target, **uni):
        p = self.v[name].program
        self.fb[target].use()
        ti = 0
        for k, val in uni.items():
            if isinstance(val, moderngl.Texture):
                val.use(ti); p[k].value = ti; ti += 1
            else:
                p[k].value = val
        self.v[name].render(moderngl.TRIANGLE_STRIP)

    def _bloom(self):
        self.ctx.disable(moderngl.BLEND)
        self._full("down", "h2", u_tex=self.t_l)
        self._full("down", "h4", u_tex=self.t_h2)
        self._full("blur", "h4b", u_tex=self.t_h4, u_dir=(1.0, 0.0))
        self._full("blur", "h4", u_tex=self.t_h4b, u_dir=(0.0, 1.0))
        self._full("down", "h8", u_tex=self.t_h4)
        self._full("down", "h16", u_tex=self.t_h8)
        self._full("blur", "h16b", u_tex=self.t_h16, u_dir=(1.0, 0.0))
        self._full("blur", "h16", u_tex=self.t_h16b, u_dir=(0.0, 1.0))

    def _draw_lines(self, mode, t):
        ctx = self.ctx
        self.fb["l"].use(); self.fb["l"].clear(0, 0, 0, 0)
        ctx.enable(moderngl.BLEND); ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        p = self.p_line
        self.t_prm.use(0); p["u_prm"].value = 0
        self.t_fld.use(1); p["u_fld"].value = 1
        p["u_s"].value = self.s; p["u_t"].value = t; p["u_mode"].value = mode
        for vao, n in self.line_vaos:
            if os.environ.get("HC_NOLINES"):
                break
            vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
            ctx.finish()

    def _bake(self, ss):
        ctx = self.ctx
        t0 = time.time()
        # supersampled background, tile by tile, in strips
        tw, th = self.w, self.h
        t_tile = ctx.texture((tw, th), 4, dtype="f2"); t_tile.filter = (moderngl.NEAREST, moderngl.NEAREST)
        fb_tile = ctx.framebuffer([t_tile])
        ctx.disable(moderngl.BLEND)
        self.t_sdf.use(0); self.t_fld.use(1)
        self.p_bg["u_sdf"].value = 0; self.p_bg["u_fld"].value = 1
        self.p_bg["u_px"].value = 1.0 / (self.s * ss); self.p_bg["u_opx"].value = 1.0 / self.s
        cw, ch = tw // ss, th // ss
        strips = 8
        for y0 in range(0, th, ch):
            for x0 in range(0, tw, cw):                        # output px origin of this tile
                fb_tile.use()
                self.t_sdf.use(0); self.t_fld.use(1)
                self.p_bg["u_rect"].value = (x0 / tw, y0 / th, (x0 + tw / ss) / tw, (y0 + th / ss) / th)
                for k in range(strips):
                    fb_tile.scissor = (0, k * th // strips, tw, (k + 1) * th // strips - k * th // strips)
                    self.v["bg"].render(moderngl.TRIANGLE_STRIP)
                    ctx.finish()
                fb_tile.scissor = None
                self.fb["bg"].use()
                self.fb["bg"].scissor = (x0, y0, min(cw, tw - x0), min(ch, th - y0))
                t_tile.use(0)
                self.p_res["u_tex"].value = 0; self.p_res["u_n"].value = ss; self.p_res["u_org"].value = (x0, y0)
                self.v["res"].render(moderngl.TRIANGLE_STRIP)
                self.fb["bg"].scissor = None
                ctx.finish()
        t_tile.release(); fb_tile.release()
        # static streamline print + its soft glow
        self._draw_lines(0, 0.0)
        self._bloom()
        self._full("bake", "base", u_bg=self.t_bg, u_l=self.t_l, u_b4=self.t_h4, u_b16=self.t_h16)
        ctx.finish()
        self.log(f"[bake] {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    def _sprites(self, t):
        """Glowing particles riding at the head of each light pulse, plus the lamps."""
        k, ph = self.pt_k, self.pt_phase
        rows = []
        for j in range(0, 5):
            n = np.ceil(k * self.pt_t0 - t + ph) + j
            tau = (n + t - ph) / k
            ok = tau < self.pt_t1
            if not ok.any():
                break
            li = self.pt_line[ok]
            key = tau[ok] + li * 64.0
            i = np.clip(np.searchsorted(self.gtau, key), 1, len(self.gtau) - 1)
            g0, g1 = self.gtau[i - 1], self.gtau[i]
            f = np.clip((key - g0) / np.maximum(g1 - g0, 1e-12), 0, 1)[:, None]
            v = self.L["V"][i - 1] * (1 - f) + self.L["V"][i] * f
            u = v[:, 3]
            tp = np.clip(u / 0.16, 0, 1); tp = tp * tp * (3 - 2 * tp)
            tq = np.clip((1 - u) / 0.30, 0, 1); tq = tq * tq * (3 - 2 * tq)
            inten = 0.55 * self.pt_bright[ok] * tp * tq * self.focus_at(v[:, 0], v[:, 1])
            acc = self.pt_acc[ok]
            col = np.where(acc[:, None] > 1.5, AMBER, np.where(acc[:, None] > 0.5, CORAL,
                                                               0.25 * TEAL + 0.85 * CYAN))
            inten = np.where(acc > 0.5, inten * 1.35, inten)
            rows.append(np.column_stack([v[:, 0], v[:, 1], self.pt_size[ok], inten, col]))
        for (x, y, r, a, col, cyc, ph0) in self.lamps:
            breathe = 0.80 + 0.20 * np.sin(2 * np.pi * (cyc * t + ph0))
            rows.append(np.array([[x, y, r, a * breathe * 1.5, *col]]))
        S = np.vstack(rows).astype("f4")
        S = S[S[:, 3] > 0.004]
        self.spr_buf.write(S.tobytes())
        self.fb["l"].use()
        self.p_spr["u_s"].value = self.s
        self.spr_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(S))
        return len(S)

    def frame(self, t):
        """Render loop phase t in [0,1) into the final (gamma-encoded) texture."""
        t = float(t) % 1.0
        self._draw_lines(1, t)
        self.nspr = self._sprites(t)
        self.ctx.finish()
        self._bloom()
        self._full("comp", "fin", u_base=self.t_base, u_l=self.t_l, u_b4=self.t_h4, u_b16=self.t_h16)
        self.ctx.finish()

    def read_rgb(self):
        a = np.frombuffer(self.fb["fin"].read(components=3, dtype="f2"), np.float16)
        return a.reshape(self.h, self.w, 3).astype(np.float32)

    def read_yuv(self):
        self._full("y", "y", u_tex=self.t_fin, u_dith=self.t_dith)
        self._full("c", "c", u_tex=self.t_fin, u_dith=self.t_dith)
        y = self.fb["y"].read(components=1, dtype="nu2")
        c = np.frombuffer(self.fb["c"].read(components=2, dtype="nu2"), np.uint16).reshape(-1, 2)
        return y + np.ascontiguousarray(c[:, 0]).tobytes() + np.ascontiguousarray(c[:, 1]).tobytes()


def build_lines_cached(loop_s):
    return build_lines(cached("fields", build_fields), loop_s)


def save_png(rgb, path):
    d = dither_pattern()
    th, tw = rgb.shape[:2]
    n = np.tile(d, (th // 256 + 1, tw // 256 + 1, 1))[:th, :tw]
    tp = (n[..., 0] + n[..., 1] - 1.0)[..., None]
    out = np.clip(np.floor(rgb * 255.0 + tp + 0.5), 0, 255).astype(np.uint8)
    cv2.imwrite(path, out[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 6])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["still", "video"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--t", type=float, nargs="*", default=[0.3])
    ap.add_argument("--seconds", type=float, default=16.0, help="loop length")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=0, help="render only this many frames (previews)")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--crf", type=float, default=17.0)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--x265", default="", help="extra x265 params, appended")
    a = ap.parse_args()
    R = Renderer(a.scale, a.ss, a.seconds)
    if a.mode == "still":
        for i, t in enumerate(a.t):
            R.frame(t)
            out = a.out if len(a.t) == 1 else a.out.replace(".png", f"-{i:02d}.png")
            save_png(R.read_rgb(), out)
            print(out, "sprites", R.nspr)
        return
    n = int(round(a.seconds * FPS))
    idx = list(range(a.first, n, a.step))
    if a.count:
        idx = idx[:a.count]
    tmp = a.out + ".part.mp4"
    x265 = (f"pools={a.threads}:frame-threads=2:aq-mode=3:aq-strength=0.9:psy-rd=1.0:psy-rdoq=0.6:"
            f"deblock=-1,-1:no-sao=1:keyint={n}:min-keyint={n}:scenecut=0:open-gop=0:rc-lookahead=40:bframes=6:"
            f"ipratio=2.3:pbratio=1.10:qcomp=0.75:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited")
    if a.x265:
        x265 += ":" + a.x265
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y",
           "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{R.w}x{R.h}", "-r", str(FPS),
           # tag the INPUT too, or ffmpeg converts our BT.709 planes as if they were BT.601
           "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-i", "-",
           "-an", "-c:v", "libx265", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p10le",
           "-profile:v", "main10", "-tag:v", "hvc1", "-x265-params", x265,
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-movflags", "+faststart", tmp]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for j, i in enumerate(idx):
            R.frame(i / n)
            ff.stdin.write(R.read_yuv())
            if j % 24 == 0:
                print(f"frame {j}/{len(idx)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        ff.stdin.close()
        rc = ff.wait()
    except BaseException:
        ff.kill(); ff.wait()
        raise
    if rc != 0:
        sys.exit(rc)
    os.replace(tmp, a.out)
    print(a.out, f"{os.path.getsize(a.out) / 1e6:.2f} MB", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
