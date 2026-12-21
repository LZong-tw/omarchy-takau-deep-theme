#!/usr/bin/env python
"""whale-fall: a code-drawn, seamlessly looping deep-sea wallpaper.

Everything is procedural (fixed seeds).  Rendered with moderngl (headless EGL):
  pass 1  background: water gradient, rippled surface seen from below, harbour lamps
  pass 2  meshes (MSAA): humpback whale (lofted, bent in the vertex shader), ship hull
  pass 3  plankton point sprites (depth tested against the whale)
  pass 4  composite, light shafts, top-bar mask, sRGB encode
Frames go to ffmpeg as dithered 10-bit BT.709 YUV 4:2:0.

usage:
  whale_fall.py still  OUT.png [--frame I] [--scale S] [--lift G]
  whale_fall.py video  OUT.mp4 [--scale S] [--step K] [--first A --count C] [--crf Q]
"""
import sys, os, argparse, subprocess, math, time
import numpy as np
import moderngl
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
import cv2

W0, H0 = 2560, 1600
FPS = 24
LOOP_S = 16.0
NFRAMES = int(FPS * LOOP_S)          # 384
BEATS = 2                            # tail beats per loop (8 s each)
SEED = 20261220

# ---------------------------------------------------------------- palette
def hex2lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

ABYSS = hex2lin('#06141c'); TEAL = hex2lin('#0d3440'); CYAN = hex2lin('#4fd6d2')
AMBER = hex2lin('#f2b35e'); CORAL = hex2lin('#f27a5e')
def v3(c): return 'vec3(%.6f,%.6f,%.6f)' % tuple(c)

# ---------------------------------------------------------------- camera / scene
FOVY = math.radians(40.0); TANH = math.tan(FOVY / 2)
PITCH = math.radians(18.0)
CAM_F = np.array([0, math.sin(PITCH), -math.cos(PITCH)])
CAM_R = np.array([1.0, 0, 0])
CAM_U = np.array([0, math.cos(PITCH), math.sin(PITCH)])
ASPECT = W0 / H0
SURF_H = 90.0                        # surface height above the camera, metres
WL = 13.0                            # whale length, metres
S_C = 0.47                           # body s that sits at the local origin
YAW = math.radians(float(os.environ.get('WF_YAW', 32.0)))             # head swung toward the camera
WHALE_UV = (0.585, 0.300)            # screen position (x right, y up) of whale origin
WHALE_DIST = 25.0
U_AMP = 0.050                        # tail amplitude (fraction of length)
LAMBDA = 1.25                        # body wave length (fraction of length)
ROLL = float(os.environ.get('WF_ROLL', 48.0))
PITCHW = float(os.environ.get('WF_PITCH', 5.0))
U_S = 0.085                          # water speed along the body, lengths / second

def ray(u, v):
    d = CAM_F + (u * 2 - 1) * ASPECT * TANH * CAM_R + (v * 2 - 1) * TANH * CAM_U
    return d / np.linalg.norm(d)

def view_proj():
    V = np.eye(4); V[0, :3] = CAM_R; V[1, :3] = CAM_U; V[2, :3] = -CAM_F
    n, f = 2.0, 900.0
    P = np.zeros((4, 4)); P[0, 0] = 1 / (ASPECT * TANH); P[1, 1] = 1 / TANH
    P[2, 2] = -(f + n) / (f - n); P[2, 3] = -2 * f * n / (f - n); P[3, 2] = -1
    return P @ V

def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 'x': return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y': return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def whale_matrix(ph):
    """ph in [0,1): slow one-per-loop bob so the whale only roughly holds station."""
    a = 2 * math.pi * ph
    R = rot('y', math.pi + YAW) @ rot('z', math.radians(PITCHW + 1.0 * math.sin(a + 1.0))) @ rot('x', math.radians(ROLL + 1.2 * math.sin(a)))
    p = ray(*WHALE_UV) * WHALE_DIST + np.array([0.25 * math.sin(a + 2.0), 0.22 * math.sin(a), 0])
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
    return M

# ---------------------------------------------------------------- swimming wave (numpy twin of GLSL)
def amp(s):
    s = np.asarray(s, np.float64)
    h = np.maximum(0.25 - s, 0) / 0.25
    tl = np.maximum(s - 0.25, 0) / 0.75
    return 0.004 + 0.007 * h * h + U_AMP * tl * tl
def disp(s, ph):
    return WL * amp(s) * np.sin(2 * np.pi * s / LAMBDA - ph)

GLSL_WAVE = """
const float WL=%f; const float S_C=%f; const float LAMBDA=%f; const float U_AMP=%f;
float amp(float s){ float h=max(0.25-s,0.0)/0.25; float tl=max(s-0.25,0.0)/0.75; return 0.004+0.007*h*h+U_AMP*tl*tl; }
float disp(float s,float ph){ return WL*amp(s)*sin(6.2831853*s/LAMBDA-ph); }
""" % (WL, S_C, LAMBDA, U_AMP)

# ---------------------------------------------------------------- humpback profiles (fractions of length)
_w = PchipInterpolator([0, .004, .012, .04, .10, .18, .26, .34, .45, .55, .65, .75, .85, .93, .98, 1.0, 1.3],
                       [0, .012, .022, .041, .060, .077, .089, .094, .089, .074, .054, .036, .021, .013, .010, .008, .008])
_yt = PchipInterpolator([0, .004, .012, .05, .12, .17, .195, .23, .30, .40, .50, .60, .70, .80, .90, .97, 1.0, 1.3],
                        [0, .006, .011, .022, .038, .055, .064, .066, .077, .085, .082, .071, .056, .041, .027, .016, .008, .008])
_yb = PchipInterpolator([0, .004, .012, .04, .10, .18, .28, .38, .48, .58, .68, .78, .88, .96, 1.0, 1.3],
                        [-.001, -.010, -.019, -.043, -.071, -.092, -.106, -.105, -.092, -.070, -.050, -.036, -.025, -.015, -.008, -.008])
def prof(s):
    w, yt, yb = _w(s), _yt(s), _yb(s)
    yt = yt + 0.0055 * np.exp(-((s - 0.635) / 0.035) ** 2)          # dorsal hump
    k = np.clip((s - 0.15) / 0.2, 0, 1); k = k * k * (3 - 2 * k)
    yc = yb + (0.70 - 0.20 * k) * (yt - yb)                          # height of greatest width
    return w, yt, yb, yc
def section(s, th):
    """body surface point (y,z) for station s, angle th (0 top, pi/2 right, pi bottom)."""
    w, yt, yb, yc = prof(s)
    c, sn = np.cos(th), np.sin(th)
    head = np.clip(1 - (s - 0.02) / 0.2, 0, 1)
    et = 2.0 + 0.9 * head                                           # flatter rostrum
    ac = np.abs(c)
    y = np.where(c > 0, yc + (yt - yc) * ac ** (2 / et), yc - (yc - yb) * ac ** (2 / 2.1))
    z = w * np.sign(sn) * np.abs(sn) ** (2 / 2.15)
    return y, z
def mouth_th(s):
    """angle of the mouth line (per side) as a function of s."""
    x = np.clip(s / 0.215, 0, 1)
    return np.radians(86 + 8 * x + 20 * np.clip((x - 0.74) / 0.26, 0, 1) ** 2)

def wrapa(x):
    return (x + np.pi) % (2 * np.pi) - np.pi

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

rng0 = np.random.default_rng(SEED)
# tubercles: (s, th, radius, height) in length units
TUB = []
for i in range(8): TUB.append((0.018 + 0.019 * i, 0.0, 0.0050, 0.0034))
for side in (-1, 1):
    for i in range(9): TUB.append((0.012 + 0.017 * i + 0.004 * rng0.random(), side * (0.55 + 0.03 * i), 0.0046, 0.0030))
    for i in range(7): TUB.append((0.010 + 0.016 * i + 0.004 * rng0.random(), side * (1.95 + 0.08 * rng0.random()), 0.0048, 0.0030))
    for i in range(5): TUB.append((0.008 + 0.012 * i, side * (2.55 + 0.1 * rng0.random()), 0.0042, 0.0026))
TUB.append((0.004, math.pi, 0.007, 0.004))
NPLEAT = 13
EYE_S, EYE_TH = 0.226, math.radians(99)
PL0, PL1 = math.radians(116), math.pi

def height_map(S, TH):
    """fine relief displaced along the normal (length units)."""
    thf = np.where(TH > np.pi, 2 * np.pi - TH, TH)
    sgn = np.where(TH > np.pi, -1.0, 1.0)
    w, yt, yb, yc = prof(S)
    rloc = np.maximum(0.5 * (w + 0.5 * (yt - yb)), 0.004)
    h = np.zeros_like(S)
    # ventral pleats
    x = (thf - PL0) / (PL1 - PL0) * NPLEAT + 0.16 * np.sin(S * 31.0 + thf * 5.0) + 0.10 * np.sin(S * 77.0 - thf * 9.0)
    fr = x - np.floor(x) - 0.5
    grooves = np.exp(-(fr / 0.16) ** 2)
    ends = 0.47 + 0.09 * np.sin(np.floor(x) * 2.4 + 1.0)
    pm = smooth(PL0 - 0.02, PL0 + 0.05, thf) * smooth(0.012, 0.05, S) * (1 - smooth(ends - 0.06, ends, S))
    h -= 0.0030 * grooves * pm
    h += 0.0007 * pm * (1 - grooves)
    # tubercles
    scol = S[:, 0] if S.shape[0] > 1 and S[0, 0] != S[-1, 0] else S[0]
    for (ts, tt, tr, thh) in TUB:
        sel = np.nonzero(np.abs(scol - ts) < 4 * tr)[0]
        if len(sel) == 0: continue
        sl = (slice(sel[0], sel[-1] + 1), slice(None)) if scol is not S[0] else (slice(None), slice(sel[0], sel[-1] + 1))
        dth = wrapa(TH[sl] - tt)
        d2 = ((S[sl] - ts) / tr) ** 2 + (dth * rloc[sl] / tr) ** 2
        h[sl] += thh * np.exp(-d2)
    # mouth: lower lip stands proud of the rostrum, with a groove between
    m = mouth_th(S); mm = smooth(0.0, 0.01, S) * (1 - smooth(0.212, 0.222, S))
    dm = (thf - m) * rloc
    h -= 0.0024 * np.exp(-(dm / 0.0016) ** 2) * mm
    h += 0.0022 * smooth(0.0, 0.004, dm) * (1 - smooth(0.004, 0.022, dm)) * mm
    # eye bulge + socket
    for sd in (-1, 1):
        d2 = ((S - EYE_S) / 0.0085) ** 2 + (((thf - EYE_TH) * rloc) / 0.0085) ** 2
        h += 0.0024 * np.exp(-d2) * (sgn == sd)
    # blowholes: paired slits behind a splash guard
    for sd in (-1, 1):
        d2 = ((S - 0.196) / 0.008) ** 2 + (((wrapa(TH) - sd * 0.10) * rloc) / 0.0022) ** 2
        h -= 0.0016 * np.exp(-d2)
    # knuckles along the peduncle ridge
    kn = smooth(0.66, 0.70, S) * (1 - smooth(0.92, 0.96, S)) * np.exp(-(wrapa(TH) * rloc / 0.006) ** 2)
    h += 0.0016 * kn * (0.5 + 0.5 * np.sin(S * 2 * np.pi * 42))
    return h

# ---------------------------------------------------------------- mesh helpers
def grid_normals(P, wrap_j, center=None):
    di = np.gradient(P, axis=0)
    if wrap_j:
        dj = (np.roll(P[:, :-1], -1, 1) - np.roll(P[:, :-1], 1, 1)); dj = np.concatenate([dj, dj[:, :1]], 1)
    else:
        dj = np.gradient(P, axis=1)
    n = np.cross(di, dj)
    ln = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    bad = ln[..., 0] < 1e-10
    if bad.any():                      # degenerate tips: borrow the neighbour ring
        for i in np.unique(np.nonzero(bad)[0]):
            j = i + 1 if i + 1 < P.shape[0] else i - 1
            n[i] = n[j]
    return n
def grid_indices(ni, nj, base=0):
    i, j = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing='ij')
    a = i * nj + j; b = a + nj
    idx = np.stack([a, b, a + 1, a + 1, b, b + 1], -1).reshape(-1)
    return (idx + base).astype('i4')
def orient(P, n, C):
    """flip normals so they point away from reference points C."""
    sgn = np.sign(np.sum(n * (P - C), axis=-1, keepdims=True)); sgn[sgn == 0] = 1
    return n * sgn

S_MAX = 0.992
def build_body(ns=1100, nt=768):
    u = np.linspace(0, 1, ns); s = (0.75 * u + 0.25 * u * u) * S_MAX
    s[0] = 0.0004
    th = np.linspace(0, 2 * np.pi, nt + 1)
    S, TH = np.meshgrid(s, th, indexing='ij')
    y, z = section(S, TH)
    P = np.stack([-S, y, z], -1)                    # local x = -s (head forward), length units
    n = grid_normals(P, True)
    w, yt, yb, yc = prof(S)
    C = np.stack([-S, yc, np.zeros_like(S)], -1)
    n = orient(P, n, C)
    P = P + n * height_map(S, TH)[..., None]
    n = orient(P, grid_normals(P, True), C)
    sfr = S.copy(); off = P.copy(); off[..., 0] = P[..., 0] + S        # dx relative to the frame
    uv = np.stack([S / S_MAX, TH / (2 * np.pi)], -1)
    return pack(sfr, np.zeros_like(S), off, n, uv, 0.0), grid_indices(ns, nt + 1)

def pack(sfr, lag, off, n, uv, part):
    v = np.concatenate([sfr[..., None], lag[..., None], off, n, uv, np.full(sfr.shape + (1,), part)], -1)
    return v.reshape(-1, 11).astype('f4')

def naca(xc, tau):
    return 5 * tau * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4)

PEC_S, PEC_TH = 0.300, math.radians(121)
_pc = PchipInterpolator([0, .12, .3, .5, .7, .85, .95, 1.0], [.046, .066, .076, .070, .056, .041, .026, .003])
PEC_KNOBS = [0.20, 0.33, 0.45, 0.56, 0.66, 0.75, 0.83, 0.90, 0.955]
def pec_shape(u):
    chord = _pc(u)
    le = -0.075 * u ** 1.7 + 0.012 * u
    for k in PEC_KNOBS:
        le = le + 0.0042 * np.exp(-((u - k) / 0.028) ** 2)
    chord = chord + 0.0018 * np.sin(u * 46 + 1.0) * smooth(0.45, 0.8, u) * (1 - smooth(0.97, 1.0, u))
    return chord, le
def pec_frame(side):
    """joint position (length units, local) and rotation taking fin axes (chord fwd, thick, span) to body."""
    y, z = section(np.float64(PEC_S), np.float64(PEC_TH))
    joint = np.array([-PEC_S, float(y) + 0.004, side * (float(z) - 0.012)])
    sweep = math.radians(30 if side < 0 else 44); droop = math.radians(-10 if side < 0 else 58); twist = math.radians(-14)
    R = rot('x', side * droop) @ rot('y', -side * sweep) @ rot('z', twist)
    if side < 0: R = R @ np.diag([1.0, 1.0, -1.0])
    return joint, R
PEC_LEN = 0.305
def pec_local(u, xc, tsign, side):
    """point on the flipper surface in whale-local length units (rest pose)."""
    chord, le = pec_shape(u)
    tau = 0.21 - 0.09 * u
    X = le - chord * xc
    Y = tsign * naca(xc, tau) * chord + 0.030 * u ** 2.2 - 0.004 * u
    Z = PEC_LEN * u
    joint, R = pec_frame(side)
    return joint + np.stack([X, Y, Z], -1) @ R.T
def build_pec(side, nu=220, nphi=128):
    u = np.linspace(0, 1, nu) ** 0.9
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    U, PHI = np.meshgrid(u, phi, indexing='ij')
    xc = (1 - np.cos(PHI)) / 2
    P = pec_local(U, xc, np.sign(np.sin(PHI)), side)
    # small leading-edge knobs as relief
    n = grid_normals(P, True)
    C = pec_local(U, np.full_like(U, 0.4), 0 * U, side)
    n = orient(P, n, C)
    joint, R = pec_frame(side)
    uv = np.stack([U, PHI / (2 * np.pi)], -1)
    sfr = np.full_like(U, PEC_S)
    off = P.copy(); off[..., 0] += PEC_S
    return pack(sfr, np.zeros_like(U), off, n, uv, 1.0 if side > 0 else 2.0), grid_indices(nu, nphi + 1)

FL_HALF = 0.172
def fluke_edges(a):
    le = 0.922 + 0.092 * a ** 1.5
    chord = 0.108 * np.maximum(1 - a ** 1.8, 0) ** 0.80 * (1 - 0.30 * np.exp(-(a / 0.10) ** 2))
    chord = chord * (1 + 0.035 * np.sin(a * 58 + 0.6) * smooth(0.08, 0.3, a) * (1 - smooth(0.9, 1.0, a)))
    return le, chord
def build_fluke(nv=260, nphi=96):
    v = np.linspace(-1, 1, nv); v = np.sign(v) * np.abs(v) ** 0.9
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    V, PHI = np.meshgrid(v, phi, indexing='ij')
    a = np.abs(V)
    le, chord = fluke_edges(a)
    xc = (1 - np.cos(PHI)) / 2
    tau = 0.17 - 0.07 * a
    S = le + chord * xc
    Y = np.sign(np.sin(PHI)) * naca(xc, tau) * np.maximum(chord, 0.004) + 0.006 * (1 - a) - 0.010 * a ** 2
    Z = V * FL_HALF
    P = np.stack([-S, Y, Z], -1)
    n = grid_normals(P, True)
    C = np.stack([-(le + 0.4 * chord), 0.006 * (1 - a) - 0.010 * a ** 2, Z], -1)
    n = orient(P, n, C)
    off = P.copy(); off[..., 0] = 0
    uv = np.stack([V * 0.5 + 0.5, PHI / (2 * np.pi)], -1)
    return pack(S, 0.07 * a ** 2, off, n, uv, 3.0), grid_indices(nv, nphi + 1)

def build_dorsal(nu=80, nv=40):
    """low falcate fin on the hump: u along the base, v up; two sides."""
    s0, s1, hgt = 0.612, 0.672, 0.021
    verts = []; idx = []; base = 0
    for side in (-1, 1):
        u = np.linspace(0, 1, nu); v = np.linspace(0, 1, nv)
        U, V = np.meshgrid(u, v, indexing='ij')
        lead = 0.98 * V ** 0.62                         # leading edge rakes aft
        trail = 1.0 - 0.16 * np.sin(np.pi * V) + 0.14 * V ** 2             # concave trailing edge, hooked tip
        X = lead + (trail - lead) * U
        S = s0 + (s1 - s0) * X
        thick = 0.0032 * (1 - V) ** 0.7 * np.sin(np.pi * np.clip(U, 0, 1)) ** 0.6 + 0.0002
        w, yt, yb, yc = prof(S)
        Y = yt - 0.004 + hgt * V + 0.004
        Z = side * thick
        P = np.stack([-S, Y, Z], -1)
        n = grid_normals(P, False)
        n = orient(P, n, np.stack([-S, Y, np.zeros_like(S)], -1) - np.array([0, 0, side * 1e-4]))
        off = P.copy(); off[..., 0] = 0
        uv = np.stack([U, V], -1)
        verts.append(pack(S, np.zeros_like(S), off, n, uv, 4.0)); idx.append(grid_indices(nu, nv, base)); base += nu * nv
    return np.concatenate(verts), np.concatenate(idx)

def build_hull():
    """small coaster seen from underneath: lofted hull, keel skeg, rudder. metres, x forward, y up (0 = waterline)."""
    Lh, B, D = 32.0, 7.6, 3.1
    nx, nt = 120, 48
    x = np.linspace(-0.5, 0.5, nx); t = np.linspace(-1, 1, nt)
    X, T = np.meshgrid(x, t, indexing='ij')
    f = X + 0.5
    hb = B / 2 * np.minimum(1, (np.clip(1 - f, 0, 1) / 0.34)) ** 0.62 * (0.80 + 0.20 * smooth(0.0, 0.28, f))
    dr = D * (0.62 + 0.38 * smooth(0.0, 0.25, f)) * (1 - 0.55 * smooth(0.86, 1.0, f) ** 2)
    Z = hb * T
    Y = -dr * (1 - np.abs(T) ** 3.4) + 0.6        # carries a little above the waterline
    P = np.stack([X * Lh, Y, Z], -1)
    n = grid_normals(P, False); n = orient(P, n, np.stack([X * Lh, np.full_like(X, 2.0), 0 * X], -1))
    vs = [pack(0 * X, 0 * X, P, n, np.stack([f, T * .5 + .5], -1), 5.0)]; ix = [grid_indices(nx, nt)]; base = nx * nt
    def box(c, h):
        nonlocal base
        c = np.array(c, float); h = np.array(h, float)
        for ax in range(3):
            for sg in (-1, 1):
                a1, a2 = (ax + 1) % 3, (ax + 2) % 3
                q = []
                for u_, v_ in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    p = c.copy(); p[ax] += sg * h[ax]; p[a1] += u_ * h[a1]; p[a2] += v_ * h[a2]; q.append(p)
                q = np.array(q); nn = np.zeros(3); nn[ax] = sg
                vs.append(pack(np.zeros(4), np.zeros(4), q, np.tile(nn, (4, 1)), np.zeros((4, 2)), 5.0))
                ix.append(np.array([0, 1, 2, 2, 1, 3], 'i4') + base); base += 4
    box((-Lh * 0.455, -D * 0.62, 0), (0.75, 1.15, 0.09))          # rudder
    box((-Lh * 0.40, -D * 0.70, 0), (0.9, 0.5, 0.16))             # shaft bossing
    box((-Lh * 0.425, -D * 0.72, 0), (0.07, 0.95, 0.95))          # propeller disc
    box((0.0, -D * 0.38 - 0.45, 0), (Lh * 0.36, 0.22, 0.10))      # bar keel
    box((Lh * 0.12, -D * 0.2, B * 0.36), (Lh * 0.16, 0.05, 0.22)) # bilge keels
    box((Lh * 0.12, -D * 0.2, -B * 0.36), (Lh * 0.16, 0.05, 0.22))
    return np.concatenate(vs), np.concatenate(ix)

# ---------------------------------------------------------------- textures (all seeded)
def fbm(shape, sigmas, rng, wrap=('wrap', 'reflect'), gain=0.55):
    out = np.zeros(shape, np.float32); a = 1.0; tot = 0
    for sg in sigmas:
        n = rng.standard_normal(shape).astype(np.float32)
        n = gaussian_filter(n, sg, mode=wrap); n /= n.std() + 1e-9
        out += a * n; tot += a * a; a *= gain
    return out / math.sqrt(tot)

def tex_body(tw=4096, th_=2048):
    rng = np.random.default_rng(SEED + 1)
    s = (np.arange(tw) + 0.5) / tw * S_MAX; th = (np.arange(th_) + 0.5) / th_ * 2 * np.pi
    S, TH = np.meshgrid(s.astype('f4'), th.astype('f4'))
    thf = np.where(TH > np.pi, 2 * np.pi - TH, TH)
    lo = fbm((th_ // 4, tw // 4), [40, 18, 8], rng); lo = cv2.resize(lo, (tw, th_), interpolation=cv2.INTER_CUBIC)
    mid = fbm((th_ // 2, tw // 2), [10, 4.5, 2], rng); mid = cv2.resize(mid, (tw, th_), interpolation=cv2.INTER_CUBIC)
    fine = fbm((th_, tw), [2.2, 1.0], rng)
    # countershading: white throat and belly with a ragged margin, dark aft
    thb = math.radians(112) + 0.16 * lo + 0.05 * mid + 0.5 * smooth(0.5, 0.82, S)
    belly = smooth(-0.05, 0.05, thf - thb + 0.02 * fine)
    belly *= 1 - 0.65 * smooth(0.55, 0.85, S) * smooth(-0.3, 0.6, lo)
    belly = np.maximum(belly, 0.75 * smooth(0.9, 1.6, lo + 0.5 * mid) * smooth(1.2, 2.0, thf))   # stray white patches
    alb = 0.085 + 0.50 * belly
    alb *= 1 + 0.22 * mid + 0.10 * fine + 0.10 * lo
    # pleat shadows
    x = (thf - PL0) / (PL1 - PL0) * NPLEAT + 0.16 * np.sin(S * 31.0 + thf * 5.0) + 0.10 * np.sin(S * 77.0 - thf * 9.0); fr = x - np.floor(x) - 0.5
    ends = 0.47 + 0.09 * np.sin(np.floor(x) * 2.4 + 1.0)
    pm = smooth(PL0 - 0.02, PL0 + 0.05, thf) * smooth(0.012, 0.05, S) * (1 - smooth(ends - 0.06, ends, S))
    alb *= 1 - 0.55 * np.exp(-(fr / 0.13) ** 2) * pm
    # mouth line, eye, blowholes
    w, yt, yb, yc = prof(S); rloc = np.maximum(0.5 * (w + 0.5 * (yt - yb)), 0.004)
    dm = (thf - mouth_th(S)) * rloc
    mm = smooth(0.0, 0.006, S) * (1 - smooth(0.212, 0.222, S))
    alb *= 1 - 0.7 * np.exp(-(dm / 0.0012) ** 2) * mm
    alb += 0.10 * smooth(0.0, 0.002, dm) * (1 - smooth(0.002, 0.014, dm)) * mm          # pale lower lip
    de = np.sqrt(((S - EYE_S) / 1.0) ** 2 + ((thf - EYE_TH) * rloc) ** 2)
    alb = alb * (1 - 0.5 * np.exp(-(de / 0.011) ** 2)) + 0.13 * np.exp(-((de - 0.0064) / 0.0016) ** 2)
    alb *= 1 - 0.95 * np.exp(-(de / 0.0042) ** 4)
    eye = np.exp(-(de / 0.0040) ** 4)
    for sd in (-1, 1):
        d2 = ((S - 0.196) / 0.008) ** 2 + (((wrapa(TH) - sd * 0.10) * rloc) / 0.002) ** 2
        alb *= 1 - 0.8 * np.exp(-d2)
    # scars, rake marks, barnacle rings (drawn in texel space)
    layer = np.zeros((th_, tw), np.float32)
    for _ in range(420):
        x0 = rng.uniform(0.02, 0.97) * tw; y0 = rng.uniform(0, 1) * th_
        ln = rng.gamma(2.0, 28); ang = rng.normal(0, 0.45) + (math.pi / 2 if rng.random() < 0.15 else 0)
        k = rng.integers(1, 4) if rng.random() < 0.3 else 1
        for j in range(k):
            ox, oy = -math.sin(ang) * j * 7, math.cos(ang) * j * 7
            p0 = (int(x0 + ox), int(y0 + oy)); p1 = (int(x0 + ox + ln * math.cos(ang)), int(y0 + oy + ln * math.sin(ang)))
            cv2.line(layer, p0, p1, float(rng.uniform(0.3, 1.0)), 1, cv2.LINE_AA)
    for _ in range(260):
        x0 = rng.uniform(0.0, 0.97) ** 1.6 * tw; y0 = rng.uniform(0, 1) * th_
        r = int(rng.uniform(3, 9))
        cv2.circle(layer, (int(x0), int(y0)), r, float(rng.uniform(0.3, 0.9)), 1, cv2.LINE_AA)
        if rng.random() < 0.5: cv2.circle(layer, (int(x0), int(y0)), max(r - 3, 1), float(rng.uniform(0.2, 0.6)), -1, cv2.LINE_AA)
    # barnacle clusters on the chin and tubercles
    for (ts, tt, tr, thh) in TUB:
        for _ in range(7):
            x0 = (ts + rng.normal(0, tr * 0.7)) / S_MAX * tw; y0 = ((tt + rng.normal(0, 0.05)) % (2 * np.pi)) / (2 * np.pi) * th_
            cv2.circle(layer, (int(x0), int(y0)), int(rng.uniform(1, 4)), float(rng.uniform(0.5, 1.0)), -1, cv2.LINE_AA)
    layer = gaussian_filter(layer, 0.6)
    alb = alb + 0.17 * layer * (0.4 + alb * 2)
    alb = np.clip(alb, 0.01, 1.0)
    out = np.stack([alb, eye, np.clip(0.5 + 0.25 * fine, 0, 1)], -1)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype('u1')

def tex_fin(kind, tw=2048, th_=1024):
    """kind 'pec': largely white flipper with dark mottling at the base and knob barnacles.
       kind 'fluke': dark above, white-patterned below, scratched."""
    rng = np.random.default_rng(SEED + (2 if kind == 'pec' else 3))
    u = (np.arange(tw) + 0.5) / tw; v = (np.arange(th_) + 0.5) / th_
    U, V = np.meshgrid(u, v)
    lo = cv2.resize(fbm((th_ // 4, tw // 4), [30, 12, 5], rng), (tw, th_), interpolation=cv2.INTER_CUBIC)
    mid = cv2.resize(fbm((th_ // 2, tw // 2), [8, 3.5, 1.6], rng), (tw, th_), interpolation=cv2.INTER_CUBIC)
    fine = fbm((th_, tw), [1.8, 0.9], rng)
    xc = (1 - np.cos(V * 2 * np.pi)) / 2          # 0 leading edge, 1 trailing
    upper = V < 0.5
    if kind == 'pec':
        dark = smooth(0.05, -0.25, U - 0.22 + 0.22 * lo) * np.where(upper, 1.0, 0.45)
        dark = np.maximum(dark, 0.8 * smooth(1.0, 1.8, lo + 0.4 * mid) * np.where(upper, 1.0, 0.3))
        dark = np.maximum(dark, 0.7 * smooth(0.12, 0.0, xc + 0.05 * mid) * np.where(upper, 0.8, 0.2) * smooth(0.9, 0.3, U))
        alb = np.where(upper, 0.46, 0.56) - 0.38 * dark
    else:
        a = np.abs(U * 2 - 1)
        white = smooth(0.25, -0.15, a - 0.55 + 0.25 * lo) * smooth(0.95, 0.55, xc + 0.15 * lo) * smooth(0.02, 0.2, xc)
        alb = np.where(upper, 0.085 + 0.03 * lo, 0.09 + 0.42 * white)
    alb = alb * (1 + 0.2 * mid + 0.1 * fine)
    layer = np.zeros((th_, tw), np.float32)
    for _ in range(260):
        x0 = rng.uniform(0, 1) * tw; y0 = rng.uniform(0, 1) * th_
        ln = rng.gamma(2.0, 30); ang = rng.normal(0, 0.6)
        cv2.line(layer, (int(x0), int(y0)), (int(x0 + ln * math.cos(ang)), int(y0 + ln * math.sin(ang))), float(rng.uniform(0.3, 1)), 1, cv2.LINE_AA)
    for _ in range(140):
        x0 = rng.uniform(0, 1) * tw; y0 = (rng.normal(0, 0.05) % 1.0) * th_ if rng.random() < 0.6 else rng.uniform(0, 1) * th_
        cv2.circle(layer, (int(x0), int(y0)), int(rng.uniform(2, 6)), float(rng.uniform(0.4, 1)), 1 if rng.random() < 0.6 else -1, cv2.LINE_AA)
    layer = gaussian_filter(layer, 0.6)
    sgn = np.where(alb > 0.3, -1.0, 1.0)          # dark scars on white skin, pale on dark
    alb = np.clip(alb + sgn * 0.16 * layer, 0.01, 1)
    out = np.stack([alb, np.zeros_like(alb), np.clip(0.5 + 0.25 * fine, 0, 1)], -1)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype('u1')

def tex_streak(tw=1024, th_=512):
    """tileable streak noise for the bioluminescent boundary layer (R: long streaks, G: sparkle)."""
    rng = np.random.default_rng(SEED + 4)
    a = gaussian_filter(rng.standard_normal((th_, tw)).astype(np.float32), (2.2, 26), mode='wrap'); a /= a.std()
    b = gaussian_filter(rng.standard_normal((th_, tw)).astype(np.float32), (5, 60), mode='wrap'); b /= b.std()
    st = smooth(0.6, 2.2, a + 0.6 * b)
    c = gaussian_filter(rng.standard_normal((th_, tw)).astype(np.float32), (0.8, 2.5), mode='wrap'); c /= c.std()
    sp = smooth(1.9, 3.2, c)
    return (np.clip(np.stack([st, sp, 0 * st], -1), 0, 1) * 255 + 0.5).astype('u1')

def cached(name, fn):
    import hashlib
    src = open(__file__).read()
    a = src.index('# ---------------------------------------------------------------- humpback profiles'); b = src.index('def cached(')
    key = hashlib.md5(src[a:b].encode()).hexdigest()[:12]
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work', 'cache'); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, '%s_%s.npz' % (name, key))
    if os.path.exists(f):
        z = np.load(f); return tuple(z[k] for k in z.files) if len(z.files) > 1 else z[z.files[0]]
    r = fn()
    for old in os.listdir(d):
        if old.startswith(name + '_'): os.remove(os.path.join(d, old))
    np.savez(f, *r) if isinstance(r, tuple) else np.savez(f, r)
    return r

# ---------------------------------------------------------------- surface waves and lamps
def make_waves(n=30):
    rng = np.random.default_rng(SEED + 5)
    lam = np.exp(np.linspace(math.log(0.9), math.log(16.0), n))
    k = 2 * np.pi / lam
    ang = math.radians(35) + rng.normal(0, 1.15, n)
    slope = 0.046 * (lam / 3.0) ** 0.12
    om = np.maximum(1, np.round(LOOP_S * np.sqrt(9.81 * k) / (2 * np.pi) * 0.22))     # whole cycles per loop
    om *= np.where(rng.random(n) < 0.12, -1, 1)
    ph = rng.uniform(0, 2 * np.pi, n)
    return np.stack([k * np.cos(ang), k * np.sin(ang), slope, om, ph, k], -1)
WAVES = make_waves()

def plane_pt(u, v):
    d = ray(u, v); return d * (SURF_H / d[1])
SHIP_UV = (0.735, 0.868); SHIP_HEAD = math.radians(205)
SHIP_P = plane_pt(*SHIP_UV)
def lamps():
    hd = np.array([math.cos(SHIP_HEAD), 0, -math.sin(SHIP_HEAD)])
    L = []
    # (plane point, colour, patch radius R, gain)
    L.append((SHIP_P + hd * 9 + np.array([-7.0, 0, 3.0]), AMBER, 26.0, 1.0))      # deck lamp, bow side
    L.append((SHIP_P - hd * 11 + np.array([-6.0, 0, 5.0]), AMBER, 22.0, 0.8))     # stern lamp
    L.append((SHIP_P - hd * 6 + np.array([5.0, 0, -10.0]), CORAL, 17.0, 1.0))      # port running light
    for (u, v, g, R) in ((0.585, 0.842, 0.85, 24), (0.505, 0.822, 0.7, 22), (0.440, 0.806, 0.55, 20), (0.90, 0.80, 0.45, 20)):
        L.append((plane_pt(u, v), AMBER, float(R), g))
    return L
LAMPS = lamps()

# ---------------------------------------------------------------- shaders
GLSL_CAM = """
uniform vec2 u_res; uniform float u_ph;
const vec3 CAM_R=%s; const vec3 CAM_U=%s; const vec3 CAM_F=%s; const float TANH=%f; const float ASPECT=%f;
const vec3 ABYSS=%s; const vec3 TEAL=%s; const vec3 CYAN=%s; const vec3 AMBER=%s; const vec3 CORAL=%s;
const float SURF_H=%f;
vec3 viewray(vec2 uv){ return normalize(CAM_F+(uv.x*2.0-1.0)*ASPECT*TANH*CAM_R+(uv.y*2.0-1.0)*TANH*CAM_U); }
vec3 water(vec2 uv){
  float y=uv.y;
  float g=smoothstep(0.0,0.78,y)*(1.0-0.80*smoothstep(0.80,0.965,y));
  vec3 c=mix(ABYSS*0.80,TEAL*0.50,g);
  vec2 d=(uv-vec2(0.66,0.80))/vec2(0.42,0.24);
  c+=TEAL*0.42*exp(-dot(d,d))*(1.0-smoothstep(0.86,0.965,y));
  d=(uv-vec2(0.56,0.36))/vec2(0.46,0.30);
  c+=TEAL*0.20*exp(-dot(d,d));
  return c;
}
float topmask(float y){ return 1.0-smoothstep(0.84,0.955,y); }
""" % (v3(CAM_R), v3(CAM_U), v3(CAM_F), TANH, ASPECT, v3(ABYSS), v3(TEAL), v3(CYAN), v3(AMBER), v3(CORAL), SURF_H)

VS_QUAD = "#version 330\nin vec2 in_p; out vec2 uv; void main(){ uv=in_p*0.5+0.5; gl_Position=vec4(in_p,0,1);}"

NW = len(WAVES); NL = len(LAMPS)
FS_BG = "#version 330\n" + GLSL_CAM + """
in vec2 uv; out vec4 o;
uniform vec4 u_w1[%d]; uniform vec2 u_w2[%d];
uniform vec3 u_lp[%d]; uniform vec4 u_lc[%d];
uniform vec3 u_ship;
const int NW=%d; const int NL=%d;
vec3 grad(vec2 p, float fp){            // xy slope, z laplacian-ish
  vec3 g=vec3(0.0);
  for(int i=0;i<NW;i++){
    float k=u_w2[i].y;
    float a=u_w1[i].z*exp(-0.5*k*k*fp*fp);
    float th=dot(u_w1[i].xy,p)-6.2831853*u_w1[i].w*u_ph+u_w2[i].x;
    float c=cos(th);
    g.xy+=a*c*u_w1[i].xy/k; g.z+=-a*k*sin(th);
  }
  return g;
}
vec3 surface(vec2 q){
  vec3 d=viewray(q);
  if(d.y<0.12) return vec3(0.0);
  float t=SURF_H/d.y; vec3 P=d*t;
  float fp=t/(u_res.y/(2.0*TANH))/d.y*0.9;
  vec3 g=grad(P.xz,fp);
  float fog=exp(-t/170.0);
  vec2 hd=(q-vec2(0.665,0.832))/vec2(0.30,0.088);
  float lit=exp(-pow(dot(hd,hd),0.85));            // harbour glow pooling on the water
  // night glow seen through the ripples: each facet lit from one side, crests catching more
  float f=dot(g.xy,normalize(vec2(0.8,-0.6)));
  float sheen=smoothstep(-0.20,0.30,f);
  float crest=smoothstep(0.02,0.40,f);
  float foc=smoothstep(0.25,1.3,g.z);              // focusing lines
  vec3 c=TEAL*(0.55*sheen*sheen+1.5*crest*crest+0.9*foc)*(0.03+1.0*lit);
  c+=CYAN*0.030*crest*lit;
  // harbour lamps broken into glitter
  for(int j=0;j<NL;j++){
    vec2 r=(P.xz-u_lp[j].xz)/u_lp[j].y;
    vec2 e=g.xy*1.0-r;
    float gl=exp(-dot(e,e)/0.0032)+0.10*exp(-dot(e,e)/0.03);
    c+=u_lc[j].rgb*u_lc[j].a*gl*1.9;
    c+=u_lc[j].rgb*u_lc[j].a*0.035*exp(-dot(r,r)*2.2);
  }
  return c*fog;
}
void main(){
  vec3 c=water(uv);
  vec2 px=1.0/u_res;
  vec3 s=vec3(0.0);
  if(uv.y>0.49) for(int i=0;i<3;i++) for(int j=0;j<3;j++) s+=surface(uv+(vec2(i,j)-1.0)*px/3.0);
  s/=9.0;
  float edge=smoothstep(0.50,0.62,uv.y);
  c+=s*topmask(uv.y)*edge;
  o=vec4(c,1.0);
}
""" % (NW, NW, NL, NL, NW, NL)

VS_MESH = "#version 330\n" + GLSL_WAVE + """
in float in_s; in float in_lag; in vec3 in_off; in vec3 in_n; in vec2 in_uv; in float in_part;
uniform mat4 u_vp; uniform mat4 u_model; uniform float u_beat; uniform vec3 u_jR; uniform vec3 u_jL; uniform vec2 u_flap;
uniform int u_mode;
out vec3 v_w; out vec3 v_n; out vec2 v_uv; out float v_part; out float v_s; out vec3 v_loc;
vec3 rotx(vec3 p,float a){ float c=cos(a),s=sin(a); return vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z); }
void main(){
  vec3 off=in_off; vec3 n=in_n; vec3 loc;
  if(u_mode==1){ loc=in_off; }
  else{
    if(in_part>0.5 && in_part<2.5){
      vec3 j=(in_part<1.5)?u_jR:u_jL; float a=((in_part<1.5)?u_flap.x:u_flap.y)*(0.35+0.9*in_uv.x);
      vec3 rel=vec3(in_off.x-in_s,in_off.y,in_off.z)-j;
      rel=rotx(rel,a); n=rotx(n,a);
      off=rel+j; off.x+=in_s;
    }
    float se=in_s+in_lag; float e=0.004;
    float y=disp(se,u_beat);
    float dydx=-(disp(se+e,u_beat)-disp(se-e,u_beat))/(2.0*e*WL);
    float al=atan(dydx); float c=cos(al),s=sin(al);
    vec3 o=off*WL;
    loc=vec3((S_C-in_s)*WL,y,0.0)+vec3(c*o.x-s*o.y,s*o.x+c*o.y,o.z);
    n=vec3(c*n.x-s*n.y,s*n.x+c*n.y,n.z);
  }
  vec4 w=u_model*vec4(loc,1.0);
  v_w=w.xyz; v_n=mat3(u_model)*n; v_uv=in_uv; v_part=in_part; v_s=in_s; v_loc=loc;
  gl_Position=u_vp*w;
}
"""

FS_MESH = "#version 330\n" + GLSL_CAM + """
in vec3 v_w; in vec3 v_n; in vec2 v_uv; in float v_part; in float v_s; in vec3 v_loc;
uniform sampler2D t_body; uniform sampler2D t_pec; uniform sampler2D t_fluke; uniform sampler2D t_streak;
uniform int u_mode; uniform float u_beat; uniform float u_dbg;
out vec4 o;
float caust(vec2 p,float ph){
  float a=sin(p.x*1.7+p.y*0.6+6.2831853*ph)+sin(p.x*0.9-p.y*1.9-6.2831853*ph+1.3)+sin(p.x*2.6+p.y*2.1+6.2831853*2.0*ph+4.0)+sin(-p.x*1.3+p.y*3.1+6.2831853*ph+2.2);
  return pow(clamp(0.5+0.25*a,0.0,1.0),3.0);
}
void main(){
  vec3 N=normalize(v_n); vec3 V=normalize(-v_w);
  if(dot(N,V)<0.0) N=-N;
  float dist=length(v_w);
  if(u_mode==1){                                   // ship hull: a dark body under the lit surface
    float up=0.5-0.5*N.y;
    float wl=smoothstep(-2.6,-0.1,v_w.y-SURF_H);
    vec3 c=TEAL*0.17*(0.25+0.75*up*up)+ABYSS*0.25+AMBER*0.022*wl*wl*(0.3+0.7*abs(N.z))+TEAL*0.10*pow(1.0-abs(dot(N,V)),3.0);
    float a=smoothstep(0.75,0.25,v_w.y-SURF_H+0.55);
    o=vec4(c*a,a); return;
  }
  vec3 tx; float white;
  if(v_part<0.5) tx=texture(t_body,v_uv).rgb;
  else if(v_part<2.5) tx=texture(t_pec,v_uv).rgb;
  else if(v_part<3.5) tx=texture(t_fluke,v_uv).rgb;
  else tx=vec3(0.085,0.0,0.5);
  float alb=tx.r*(0.90+0.2*tx.b);
  float isfl=step(2.5,v_part)*step(v_part,3.5); float isfin=step(0.5,v_part);
  alb=mix(alb,alb*0.76+0.085,isfl);                 // flukes: lift the dark margin so the lobes separate from the water
  // downwelling light: soft dome from above plus a shaft key from high on the right
  vec3 Lk=normalize(vec3(0.38,0.90,0.22));
  float dome=pow(0.5+0.5*N.y,1.6);
  float key=max(0.0,(dot(N,Lk)+0.15)/1.15);
  float ca=caust(v_w.xz*0.55,u_ph)*max(N.y,0.0);
  float up=0.5-0.5*N.y;                             // faint light scattered back from below
  vec3 Lf=normalize(vec3(-0.30,-0.72,0.62)); float fill=max(0.0,(dot(N,Lf)+0.30)/1.30);
  vec3 E=TEAL*(2.4*dome+5.5*key*key*(0.75+0.9*ca))+(TEAL*1.50+CYAN*0.040)*pow(fill,1.25)*(0.55+0.45*up)+TEAL*0.16;
  vec3 c=alb*E*(1.0+0.12*isfin);
  // wet-skin sheen
  vec3 Hh=normalize(Lk+V); float sp=pow(max(dot(N,Hh),0.0),38.0);
  c+=TEAL*1.1*sp*(0.6+0.4*tx.b)+CYAN*0.03*sp;
  // eye: dark, with a tiny wet glint
  c=mix(c,ABYSS*0.3,tx.g*0.9*step(v_part,0.5));
  // bioluminescent boundary layer: streaks sliding aft, strongest where we look along the skin
  float rim=pow(1.0-max(dot(N,V),0.0),2.2);
  vec2 suv=(v_part<0.5)?vec2(v_uv.x*3.0-3.0*u_ph,v_uv.y*2.0):vec2(v_uv.x*1.0+v_s*3.0-3.0*u_ph,v_uv.y*2.0+0.37*v_part);
  vec2 st=texture(t_streak,suv).rg;
  vec2 st2=texture(t_streak,suv*vec2(2.0,3.0)+vec2(-3.0*u_ph,0.31)).rg;
  float aft=smoothstep(0.02,0.5,v_s);
  float glow=(0.16+0.84*rim)*(0.55*st.r+0.35*st2.r+0.9*st2.g)*(0.35+0.65*aft)+0.10*rim*rim;
  c+=CYAN*0.165*glow*u_dbg*(1.0-0.55*isfin);
  c+=TEAL*(0.34+0.50*isfl)*pow(rim,1.6)*isfin;       // faint continuous edge light on fins and flukes
  float T=exp(-dist*0.0135);
  o=vec4(c*T,T);
}
"""

VS_PT = "#version 330\n" + """
in vec3 in_p; in vec4 in_c; in float in_size; in float in_world;
uniform mat4 u_vp; uniform mat4 u_model; uniform float u_fpx; uniform float u_scale; uniform float u_halo;
out vec4 v_c; out float v_soft;
void main(){
  vec4 w=(in_world>0.5)?vec4(in_p,1.0):u_model*vec4(in_p,1.0);
  gl_Position=u_vp*w;
  float dist=length(w.xyz);
  float px=in_size*u_fpx/dist;                    // diameter in pixels
  float minpx=2.6*u_scale;
  float fog=exp(-dist*0.0135);
  float e=min(1.0,(px*px)/(minpx*minpx));
  gl_PointSize=max(px,minpx);
  v_c=vec4(in_c.rgb*in_c.a*e*fog,1.0);
  if(u_halo>0.5){ gl_PointSize=(max(px,minpx)*5.0+10.0*u_scale)*(1.0-in_world*0.45); v_c.rgb*=0.022*(1.0-in_world*0.5); }
  v_soft=clamp(px/(6.0*u_scale),0.0,1.0);
}
"""
FS_PT = "#version 330\n" + """
in vec4 v_c; in float v_soft; out vec4 o;
void main(){
  vec2 d=gl_PointCoord*2.0-1.0; float r2=dot(d,d);
  if(r2>1.0) discard;
  float g=exp(-r2*4.5)*(1.0-r2);
  o=vec4(v_c.rgb*g,0.0);
}
"""

FS_COMP = "#version 330\n" + GLSL_CAM + """
in vec2 uv; out vec4 o;
uniform sampler2D t_bg; uniform sampler2D t_mesh;
float h1(float x,float ph){
  float a=0.0;
  a+=0.50*sin(x*23.0+6.2831853*ph+0.4)+0.42*sin(x*41.0-6.2831853*ph+2.1)+0.34*sin(x*67.0+6.2831853*2.0*ph+4.4);
  a+=0.26*sin(x*113.0-6.2831853*ph+1.0)+0.20*sin(x*191.0+6.2831853*2.0*ph+3.3)+0.14*sin(x*307.0-6.2831853*3.0*ph+5.2)+0.09*sin(x*521.0+6.2831853*2.0*ph+0.7);
  return a;
}
void main(){
  vec3 bg=texture(t_bg,uv).rgb; vec4 m=texture(t_mesh,uv);
  // light shafts fanning down from the harbour glow
  vec2 ap=vec2(0.80,1.42);
  vec2 d=(uv-ap)*vec2(ASPECT,1.0);
  float ang=atan(d.x,-d.y); float r=length(d);
  float n=h1(ang,u_ph); float n2=h1(ang*0.37+1.7,u_ph*1.0+0.3);
  float sh=smoothstep(0.15,1.25,n+0.55*n2)*0.75+0.25*smoothstep(-0.6,0.9,n2);
  float fall=exp(-max(r-0.45,0.0)*1.55)*smoothstep(0.02,0.42,uv.y)*topmask(uv.y)*smoothstep(0.985,0.90,uv.y);
  float cone=exp(-pow((ang+0.20)/0.42,2.0));
  vec3 shaft=TEAL*0.62*sh*fall*cone;
  vec3 c=(bg+shaft*0.9)*(1.0-m.a)+m.rgb+shaft*0.38*m.a;
  // settle the top 4 percent to a plain dark tone for the bar
  float tm=smoothstep(0.905,0.958,uv.y);
  c=mix(c,water(vec2(0.5,0.985)),tm);
  // gentle vignette
  vec2 q=uv-0.5; c*=1.0-0.30*dot(q,q)*1.6;
  o=vec4(c,1.0);
}
"""

# ---------------------------------------------------------------- plankton
class Plankton:
    def __init__(self):
        rng = np.random.default_rng(SEED + 7)
        # ---- A: boundary-layer sparks sliding along the skin, then shed into the wake
        n = 11000
        self.a_s0 = rng.beta(1.7, 1.25, n) * 1.02 - 0.02
        lines = rng.uniform(0, 2 * np.pi, 46)
        th = np.where(rng.random(n) < 0.85, lines[rng.integers(0, 46, n)] + rng.normal(0, 0.014, n), rng.uniform(0, 2 * np.pi, n))
        self.a_th = th
        self.a_cyc = rng.choice([2, 3, 4], n, p=[0.45, 0.35, 0.20]).astype(np.float64)
        self.a_phi = rng.random(n)
        self.a_off = 0.003 + 0.010 * rng.random(n) ** 2
        self.a_grow = rng.gamma(2.0, 0.018, n)
        self.a_dir = rng.normal(0, 1, (n, 2))
        self.a_size = 0.016 + 0.03 * rng.random(n) ** 3
        self.a_bri = rng.gamma(1.6, 0.5, n)
        self.a_tw = rng.integers(3, 9, n).astype(np.float64); self.a_twp = rng.random(n)
        col = np.tile(CYAN, (n, 1)); mixv = rng.random(n)[:, None]
        col = col * (0.72 + 0.28 * mixv) + np.array([0.0, 0.03, 0.05]) * (1 - mixv)
        co = rng.random(n) < 0.012
        col[co] = CORAL * 1.2
        self.a_col = col
        # ---- B: tip-vortex filaments from fluke tips and flipper tips
        m = 2600
        self.b_src = rng.choice(4, m, p=[0.36, 0.36, 0.14, 0.14])
        self.b_mph = rng.uniform(0, 2 * np.pi, 4); self.b_jit = rng.normal(0, 1, (m, 2))
        self.b_cyc = rng.choice([2, 3], m).astype(np.float64)
        self.b_phi = rng.random(m)
        self.b_r = np.abs(rng.normal(0, 0.006, m)); self.b_ang = rng.uniform(0, 2 * np.pi, m)
        self.b_size = 0.016 + 0.026 * rng.random(m) ** 3
        self.b_bri = rng.gamma(1.6, 0.55, m)
        self.b_tw = rng.integers(3, 9, m).astype(np.float64); self.b_twp = rng.random(m)
        # ---- C: ambient plankton drifting past, world space
        k = 4600
        z = -(9 + 75 * rng.random(k) ** 1.3)
        half = -z * TANH * 1.25
        self.c_p0 = np.stack([rng.uniform(-1, 1, k) * half * ASPECT, rng.uniform(-0.2, 1.0, k) * 2 * half - half * 0.8 + (-z) * math.tan(PITCH), z], -1)
        hd = np.array([math.cos(YAW), 0.02, -math.sin(YAW)])           # tail-ward: the water slides aft
        self.c_v = hd[None] * (0.36 + 0.14 * rng.random(k))[:, None] + rng.normal(0, 0.03, (k, 3))
        self.c_phi = rng.random(k)
        self.c_size = 0.012 + 0.03 * rng.random(k) ** 4
        self.c_bri = rng.gamma(1.3, 0.50, k) * (0.4 + 0.6 * rng.random(k))
        col = np.tile(CYAN * 0.55 + TEAL * 2.0, (k, 1))
        bright = rng.random(k) < 0.07; col[bright] = CYAN; self.c_bri[bright] *= 3.0
        co = rng.random(k) < 0.006; col[co] = CORAL; self.c_bri[co] = 1.3
        am = rng.random(k) < 0.004; col[am] = AMBER; self.c_bri[am] = 1.0
        self.c_col = col
        self.c_wob = rng.uniform(0, 2 * np.pi, (k, 2)); self.c_tw = rng.integers(1, 5, k).astype(np.float64)
        self.n = n + m + k

    def frame(self, ph, flap):
        beat = 2 * np.pi * BEATS * ph
        t = ph * LOOP_S
        out = []
        # ---- A
        age = (ph * self.a_cyc + self.a_phi) % 1.0
        life = LOOP_S / self.a_cyc
        s = self.a_s0 + U_S * age * life
        sb = np.minimum(s, 0.985)
        y, z = section(sb, self.a_th)
        w, yt, yb, yc = prof(sb)
        rad = np.stack([y - yc * 0.5, z], -1); rl = np.linalg.norm(rad, axis=1, keepdims=True) + 1e-6; radn = rad / rl
        past = np.maximum(s - 0.985, 0)
        spread = self.a_off + self.a_grow * (age * life) ** 0.8 * 0.10 + past * 0.10 * np.abs(self.a_dir[:, 0])
        oy = y + radn[:, 0] * spread + self.a_dir[:, 0] * past * 0.05
        oz = z + radn[:, 1] * spread + self.a_dir[:, 1] * past * 0.09
        # the wake keeps the height the tail had when that water left it
        beat_eff = beat - 2 * np.pi * BEATS * (past / U_S) / LOOP_S
        se = np.minimum(s, 1.0)
        yd = disp(se, beat_eff)
        e = 0.004; al = np.arctan(-(disp(se + e, beat_eff) - disp(se - e, beat_eff)) / (2 * e * WL)) * (past < 1e-9)
        ox = np.zeros_like(s)
        lx = (S_C - s) * WL + (np.cos(al) * ox - np.sin(al) * oy) * WL
        ly = yd + (np.sin(al) * ox + np.cos(al) * oy) * WL
        lz = oz * WL
        env = smooth(0.0, 0.04, age) * np.exp(-age * 2.6) * smooth(1.0, 0.8, age)
        env = env * (0.22 + 0.78 * smooth(0.97, 0.80, s))             # thin out over peduncle and flukes: keep the tail readable
        tw = 0.65 + 0.35 * np.sin(2 * np.pi * (self.a_tw * ph + self.a_twp))
        a = self.a_bri * env * tw * 1.25
        out.append(np.concatenate([np.stack([lx, ly, lz], -1), self.a_col, a[:, None], self.a_size[:, None], np.zeros((len(s), 1))], 1))
        # ---- B: positions of the four tips at the time each particle was shed
        age = (ph * self.b_cyc + self.b_phi) % 1.0
        life = LOOP_S / self.b_cyc
        ph_b = ph - age * life / LOOP_S
        beat_b = 2 * np.pi * BEATS * ph_b
        P = np.zeros((len(age), 3))
        for src in range(4):
            mk = self.b_src == src
            if src < 2:                                                  # fluke tips
                side = -1 if src == 0 else 1; a_ = 0.985
                le, ch = fluke_edges(np.float64(a_)); s_t = float(le + ch); lag = 0.07 * a_ * a_
                yd = disp(s_t + lag, beat_b[mk]); yoff = (0.006 * (1 - a_) - 0.010 * a_ * a_) * WL
                P[mk, 0] = (S_C - s_t) * WL; P[mk, 1] = yd + yoff; P[mk, 2] = side * a_ * FL_HALF * WL
            else:                                                        # flipper tips
                side = -1 if src == 2 else 1
                tip = pec_local(np.float64(0.985), np.float64(0.6), 0.0, side)
                joint, R = pec_frame(side)
                fl = flap_angles(ph_b[mk])[0 if side > 0 else 1] * (0.35 + 0.9 * 0.985)
                rel = tip - joint
                cy, sy = np.cos(fl), np.sin(fl)
                ry = cy * rel[1] - sy * rel[2]; rz = sy * rel[1] + cy * rel[2]
                yd = disp(PEC_S, beat_b[mk])
                P[mk, 0] = (S_C - PEC_S) * WL + (rel[0] + joint[0] + PEC_S) * WL
                P[mk, 1] = yd + (ry + joint[1]) * WL; P[mk, 2] = (rz + joint[2]) * WL
        back = U_S * WL * age * life
        swirl = self.b_ang + 5.0 * age
        sec = age * life
        rr = (self.b_r + 0.0035 * sec + 0.0010 * sec * sec) * WL
        mph = self.b_mph[self.b_src]
        mend = 0.020 * WL * (sec / 4.0) ** 1.5                       # slow wander that grows down the trail
        P[:, 0] -= back
        P[:, 1] += rr * np.cos(swirl) + mend * np.sin(0.55 * back + 2 * np.pi * ph + mph) + self.b_jit[:, 0] * 0.004 * WL * sec
        P[:, 2] += rr * np.sin(swirl) + mend * np.cos(0.41 * back - 2 * np.pi * ph + 1.7 * mph) + self.b_jit[:, 1] * 0.004 * WL * sec
        env = smooth(0.10, 1.1, sec) * np.exp(-sec * 0.55) * smooth(1.0, 0.7, age) * np.where(self.b_src < 2, 1.15, 0.8)   # trail starts just behind a clean tip
        tw = 0.65 + 0.35 * np.sin(2 * np.pi * (self.b_tw * ph + self.b_twp))
        a = self.b_bri * env * tw * 1.15
        colB = np.tile(CYAN, (len(age), 1))
        out.append(np.concatenate([P, colB, a[:, None], self.b_size[:, None], np.zeros((len(age), 1))], 1))
        # ---- C
        age = (ph + self.c_phi) % 1.0
        p = self.c_p0 + self.c_v * ((age - 0.5) * LOOP_S)[:, None]
        p[:, 1] += 0.12 * np.sin(2 * np.pi * ph + self.c_wob[:, 0]); p[:, 0] += 0.08 * np.sin(2 * np.pi * ph + self.c_wob[:, 1])
        env = np.sin(np.pi * age) ** 2 * (0.7 + 0.3 * np.sin(2 * np.pi * (self.c_tw * ph) + self.c_wob[:, 0]))
        out.append(np.concatenate([p, self.c_col, (self.c_bri * env)[:, None], self.c_size[:, None], np.ones((len(age), 1))], 1))
        return np.concatenate(out).astype('f4')

def flap_angles(ph):
    """slow sculling of the flippers, one cycle per loop, different phases (radians)."""
    ph = np.asarray(ph, np.float64)
    return (math.radians(5.0) * np.sin(2 * np.pi * ph + 0.6), math.radians(6.0) * np.sin(2 * np.pi * ph + 2.4))

# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, scale=1.0, msaa=4):
        self.W = int(round(W0 * scale)); self.H = int(round(H0 * scale)); self.scale = scale
        ctx = self.ctx = moderngl.create_standalone_context(backend='egl', require=330)
        W, H = self.W, self.H
        self.bg_tex = ctx.texture((W, H), 4, dtype='f2'); self.bg_fbo = ctx.framebuffer([self.bg_tex])
        self.ms_col = ctx.renderbuffer((W, H), 4, samples=msaa, dtype='f2')
        self.ms_dep = ctx.depth_renderbuffer((W, H), samples=msaa)
        self.ms_fbo = ctx.framebuffer([self.ms_col], self.ms_dep)
        self.mesh_tex = ctx.texture((W, H), 4, dtype='f2'); self.mesh_fbo = ctx.framebuffer([self.mesh_tex])
        self.out_tex = ctx.texture((W, H), 4, dtype='f2'); self.out_fbo = ctx.framebuffer([self.out_tex])
        for t in (self.bg_tex, self.mesh_tex): t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        self.p_bg = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_BG)
        self.p_comp = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_COMP)
        self.p_mesh = ctx.program(vertex_shader=VS_MESH, fragment_shader=FS_MESH)
        self.p_pt = ctx.program(vertex_shader=VS_PT, fragment_shader=FS_PT)
        self.v_bg = ctx.vertex_array(self.p_bg, [(quad, '2f', 'in_p')])
        self.v_comp = ctx.vertex_array(self.p_comp, [(quad, '2f', 'in_p')])
        # meshes
        t0 = time.time()
        parts = [cached('body', build_body), cached('pecR', lambda: build_pec(1)), cached('pecL', lambda: build_pec(-1)), cached('fluke', build_fluke), cached('dorsal', build_dorsal)]
        vs = []; ix = []; base = 0
        for v, i in parts:
            vs.append(v); ix.append(i + base); base += len(v)
        vb = ctx.buffer(np.concatenate(vs).tobytes()); ib = ctx.buffer(np.concatenate(ix).astype('i4').tobytes())
        del parts, vs, ix
        fmt = '1f 1f 3f 3f 2f 1f'; names = ['in_s', 'in_lag', 'in_off', 'in_n', 'in_uv', 'in_part']
        self.v_whale = ctx.vertex_array(self.p_mesh, [(vb, fmt, *names)], ib)
        hv, hi = build_hull()
        self.v_hull = ctx.vertex_array(self.p_mesh, [(ctx.buffer(hv.tobytes()), fmt, *names)], ctx.buffer(hi.tobytes()))
        def tex(a, rep):
            t = ctx.texture((a.shape[1], a.shape[0]), 3, a.tobytes()); t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 16.0
            t.repeat_x, t.repeat_y = rep
            return t
        self.t_body = tex(cached('tbody', tex_body), (False, True)); self.t_pec = tex(cached('tpec', lambda: tex_fin('pec')), (False, True))
        self.t_fluke = tex(cached('tfluke', lambda: tex_fin('fluke')), (False, True)); self.t_streak = tex(cached('tstreak', tex_streak), (True, True))
        self.pl = Plankton()
        self.pt_buf = ctx.buffer(reserve=self.pl.n * 9 * 4)
        self.v_pt = ctx.vertex_array(self.p_pt, [(self.pt_buf, '3f 4f 1f 1f', 'in_p', 'in_c', 'in_size', 'in_world')])
        # static uniforms
        self.vp = view_proj().astype('f4')
        self.p_bg['u_w1'].write(WAVES[:, :4].astype('f4').tobytes()); self.p_bg['u_w2'].write(WAVES[:, 4:6].astype('f4').tobytes())
        self.p_bg['u_lp'].write(np.array([[l[0][0], l[2], l[0][2]] for l in LAMPS], 'f4').tobytes())
        self.p_bg['u_lc'].write(np.array([list(l[1]) + [l[3]] for l in LAMPS], 'f4').tobytes())
        if 'u_ship' in self.p_bg: self.p_bg['u_ship'].value = tuple(SHIP_P)
        for p in (self.p_bg, self.p_comp, self.p_mesh):
            if 'u_res' in p: p['u_res'].value = (W, H)
        Rh = rot('y', SHIP_HEAD); Mh = np.eye(4); Mh[:3, :3] = Rh; Mh[:3, 3] = SHIP_P
        self.hull_model = Mh.astype('f4')
        jR, _ = pec_frame(1); jL, _ = pec_frame(-1)
        self.p_mesh['u_jR'].value = tuple(jR); self.p_mesh['u_jL'].value = tuple(jL)
        self.p_mesh['u_vp'].write(self.vp.T.tobytes()); self.p_pt['u_vp'].write(self.vp.T.tobytes())
        self.p_pt['u_fpx'].value = H / (2 * TANH); self.p_pt['u_scale'].value = max(scale, 0.5)
        import gc; gc.collect()
        print('setup %.1fs' % (time.time() - t0), file=sys.stderr)

    def render(self, i):
        ctx = self.ctx; W, H = self.W, self.H
        ph = (i % NFRAMES) / NFRAMES
        beat = 2 * math.pi * BEATS * ph
        M = whale_matrix(ph).astype('f4')
        # pass 1: background in tiles
        self.bg_fbo.use(); ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.p_bg['u_ph'].value = ph
        edges = [0, H // 2 - 8] + [H // 2 - 8 + (H - (H // 2 - 8)) * k // 10 for k in range(1, 11)]
        for y0, y1 in zip(edges[:-1], edges[1:]):
            self.bg_fbo.scissor = (0, y0, W, y1 - y0); self.v_bg.render(moderngl.TRIANGLE_STRIP); ctx.finish()
        self.bg_fbo.scissor = None
        # pass 2: meshes
        self.ms_fbo.use(); self.ms_fbo.clear(0, 0, 0, 0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        pm = self.p_mesh
        pm['u_ph'].value = ph; pm['u_beat'].value = beat
        pm['u_dbg'].value = 0.0 if os.environ.get('WF_NOGLOW') else 1.0
        fl = flap_angles(ph); pm['u_flap'].value = (float(fl[0]), float(fl[1]))
        self.t_body.use(0); self.t_pec.use(1); self.t_fluke.use(2); self.t_streak.use(3)
        pm['t_body'].value = 0; pm['t_pec'].value = 1; pm['t_fluke'].value = 2; pm['t_streak'].value = 3
        pm['u_mode'].value = 1; pm['u_model'].write(self.hull_model.T.tobytes()); self.v_hull.render()
        pm['u_mode'].value = 0; pm['u_model'].write(M.T.tobytes()); self.v_whale.render(); ctx.finish()
        # pass 3: plankton, additive, depth-tested but not written
        pts = self.pl.frame(ph, fl)
        if os.environ.get('WF_NOPTS'): pts[:, 6] = 0
        self.pt_buf.write(pts.tobytes())
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE); ctx.blend_func = (moderngl.ONE, moderngl.ONE, moderngl.ZERO, moderngl.ONE)
        self.ms_fbo.depth_mask = False
        self.p_pt['u_model'].write(M.T.tobytes())
        self.p_pt['u_halo'].value = 1.0; self.v_pt.render(moderngl.POINTS); ctx.finish()
        self.p_pt['u_halo'].value = 0.0; self.v_pt.render(moderngl.POINTS); ctx.finish()
        self.ms_fbo.depth_mask = True; ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.copy_framebuffer(self.mesh_fbo, self.ms_fbo)
        # pass 4: composite
        self.out_fbo.use()
        self.bg_tex.use(0); self.mesh_tex.use(1)
        self.p_comp['t_bg'].value = 0; self.p_comp['t_mesh'].value = 1; self.p_comp['u_ph'].value = ph
        self.v_comp.render(moderngl.TRIANGLE_STRIP); ctx.finish()
        a = np.frombuffer(self.out_fbo.read(components=3, dtype='f2'), 'f2').reshape(H, W, 3)[::-1].astype(np.float32)
        return a                                      # linear light, top row first

# ---------------------------------------------------------------- output encoding
def oetf(x):
    x = np.clip(x, 0, 1, dtype=np.float32)
    hi = np.power(x, np.float32(1 / 2.4)); hi *= np.float32(1.055); hi -= np.float32(0.055)
    lo = x * np.float32(12.92)
    np.copyto(hi, lo, where=x <= 0.0031308)
    return hi

class Dither:
    """fixed triangular-pdf pattern (high-passed so it is fine-grained); static, so it costs the encoder nothing."""
    def __init__(self, W, H):
        rng = np.random.default_rng(SEED + 9)
        def hp(shape):
            a = rng.random(shape, dtype=np.float32) - 0.5; b = rng.random(shape, dtype=np.float32) - 0.5
            return a + b
        self.y = hp((H, W)); self.c = hp((2, H // 2, W // 2))
        if os.environ.get('WF_NODITHER'): self.y *= 0; self.c *= 0
        self.rgb = None; self._hp = hp
        return
        self.rgb = None; self._hp = hp
    def yuv10(self, lin):
        e = oetf(lin)
        r, g, b = e[..., 0], e[..., 1], e[..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        cb = (b - y) / 1.8556; cr = (r - y) / 1.5748
        H, W = y.shape
        cb = cb.reshape(H // 2, 2, W // 2, 2).mean((1, 3)); cr = cr.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        Y = np.clip(np.floor(64 + 876 * y + 0.5 + self.y), 64, 940).astype('<u2')
        Cb = np.clip(np.floor(512 + 896 * cb + 0.5 + self.c[0]), 64, 960).astype('<u2')
        Cr = np.clip(np.floor(512 + 896 * cr + 0.5 + self.c[1]), 64, 960).astype('<u2')
        return Y.tobytes() + Cb.tobytes() + Cr.tobytes()
    def rgb8(self, lin, lift=1.0):
        e = oetf(lin * lift)
        if self.rgb is None: self.rgb = self._hp(e.shape)
        return np.clip(np.floor(e * 255 + 0.5 + self.rgb), 0, 255).astype('u1')

X265_EXTRA = ''

def rss_mb(pid):
    try:
        for l in open('/proc/%d/status' % pid):
            if l.startswith('VmRSS'): return int(l.split()[1]) / 1024
    except Exception: pass
    return 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['still', 'video', 'sheet'])
    ap.add_argument('out')
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--lift', type=float, default=1.0)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--count', type=int, default=NFRAMES)
    ap.add_argument('--crf', type=float, default=15.0)
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--frames', default='')
    a = ap.parse_args()
    R = Renderer(a.scale)
    D = Dither(R.W, R.H)
    if a.mode == 'still':
        frames = [int(x) for x in a.frames.split(',')] if a.frames else [a.frame]
        for f in frames:
            t0 = time.time(); lin = R.render(f)
            out = a.out if len(frames) == 1 else a.out.replace('.png', '_%03d.png' % f)
            cv2.imwrite(out, D.rgb8(lin, a.lift)[..., ::-1])
            print('frame %d %.2fs -> %s' % (f, time.time() - t0, out), file=sys.stderr)
        return
    idx = list(range(a.first, a.first + a.count, a.step))
    fps = FPS / a.step
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '%dx%d' % (R.W, R.H),
           '-r', '%g' % fps, '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-i', '-',
           '-an', '-c:v', 'libx265', '-preset', a.preset, '-crf', '%g' % a.crf, '-pix_fmt', 'yuv420p10le', '-profile:v', 'main10',
           '-x265-params', 'log-level=error:pools=3:frame-threads=1:rc-lookahead=8:ref=2:bframes=3:aq-mode=3:aq-strength=0.9:no-sao=1:deblock=-1,-1:psy-rd=1.0:psy-rdoq=0.6:keyint=%d:min-keyint=%d:open-gop=0:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited%s' % (len(idx), len(idx), os.environ.get('WF_X265', X265_EXTRA)),
           '-tag:v', 'hvc1', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
           '-movflags', '+faststart', a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    pk_py = pk_ff = 0.0
    for n, f in enumerate(idx):
        p.stdin.write(D.yuv10(R.render(f)))
        if n % 8 == 0: pk_py = max(pk_py, rss_mb(os.getpid())); pk_ff = max(pk_ff, rss_mb(p.pid))
        if n % 24 == 0: print('frame %d/%d %.1fs  rss python %.0f MB, ffmpeg %.0f MB' % (n, len(idx), time.time() - t0, pk_py, pk_ff), file=sys.stderr, flush=True)
    p.stdin.close()
    while p.poll() is None: pk_ff = max(pk_ff, rss_mb(p.pid)); time.sleep(0.5)
    rc = p.returncode
    print('done rc=%d %.1fs  peak rss python %.0f MB, ffmpeg %.0f MB' % (rc, time.time() - t0, pk_py, pk_ff), file=sys.stderr)
    sys.exit(rc)

if __name__ == '__main__':
    main()
