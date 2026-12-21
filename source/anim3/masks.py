#!/usr/bin/env python
"""Build all masks / light layers for the Cijin lighthouse animation from source.png itself.
Deterministic (fixed seed). Output: work/layers.npz + overlay previews in work/."""
import cv2, numpy as np, os
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2560, 1600
rng = np.random.default_rng(20261220)
bgr = cv2.imread(f'{HERE}/source.png', cv2.IMREAD_COLOR)
assert bgr.shape == (H, W, 3)
rgb = bgr[..., ::-1].astype(np.float32) / 255.0
R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
lum = 0.2126 * R + 0.7152 * G + 0.0722 * B
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
HORIZON = 1238.0

# ---------------------------------------------------------------- water
# Water is blue/teal dominant; rock, land, breakwater are neutral or warm.
sm = cv2.GaussianBlur(rgb, (0, 0), 2.0)
teal = (sm[..., 2] - sm[..., 0]) > 26 / 255.0   # water B-R >= 32/255, wet rock <= 21/255
water = teal & (yy > HORIZON + 1)
water = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
# keep the big connected component(s) only, fill pin holes that are not rocks
n, lab, stats, _ = cv2.connectedComponentsWithStats(water, 8)
keep = np.zeros_like(water)
for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] > 4000:
        keep[lab == i] = 1
inv = 1 - keep
inv[:int(HORIZON) + 2] = 0
n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
for i in range(1, n):
    x0, y0, w0, h0, a0 = stats[i]
    if a0 < 500:                              # small non-water specks inside water = warm reflections/sparkles
        keep[lab == i] = 1
    elif x0 + w0 < 1450 and y0 > HORIZON:     # no rock exists left of x=1450: dark wave troughs are water
        keep[lab == i] = 1
    elif x0 + w0 < 1690 and y0 < HORIZON + 30 and y0 > HORIZON:  # amber lamp reflections under the breakwater
        keep[lab == i] = 1
water = keep.astype(bool)
# distance to the nearest non-water pixel -> motion weight that is exactly 0 at and near every rock edge
dist = cv2.distanceTransform(water.astype(np.uint8), cv2.DIST_L2, 5)
dist = np.minimum(dist, np.maximum(yy - HORIZON, 0) * 4.0 + 0.0)
EDGE0, EDGE1 = 5.0, 30.0                      # no displacement within 5 px of rock, full after 30 px
t = np.clip((dist - EDGE0) / (EDGE1 - EDGE0), 0, 1)
wmove = (t * t * (3 - 2 * t)).astype(np.float32)   # displacement weight
t2 = np.clip((dist - 1.0) / 7.0, 0, 1)
wshade = (t2 * t2 * (3 - 2 * t2)).astype(np.float32)   # luminance modulation weight (may go closer to rocks)

# ---------------------------------------------------------------- cyan glow excess
# excess of cyan light over the dark water body: source minus a heavy, water-normalised blur
wf = water.astype(np.float32)
def masked_blur(img, m, s):
    num = cv2.GaussianBlur(img * m[..., None] if img.ndim == 3 else img * m, (0, 0), s)
    den = cv2.GaussianBlur(m, (0, 0), s)
    den = np.maximum(den, 1e-4)
    return num / (den[..., None] if img.ndim == 3 else den)
cy = np.minimum(G, B) - R                     # cyan-ness
cy_bg = masked_blur(np.minimum(cy, 0.16), wf, 60)
gl = np.clip(cy - cy_bg - 0.035, 0, 1)        # excess cyan
gl = gl / (gl + 0.10)                          # soft knee 0..1
t3 = np.clip((dist - 1.5) / 2.5, 0, 1)
glow_w = (gl * wf * t3).astype(np.float32)   # exactly 0 within 1.5 px of rock, so bilinear taps never touch rock          # per-pixel share of the pixel that is "glow light"
# local "wash" field: where the glow is dense (foam on the rocks) vs. lone sparkles on open sea
dense = cv2.GaussianBlur(glow_w, (0, 0), 14)
dense = np.clip(dense / 0.22, 0, 1).astype(np.float32)
# distance from shore used as phase of the wash (waves arrive from open sea, i.e. from the left/below)
shore_d = cv2.distanceTransform((~((~water) & (yy > HORIZON) & (xx > 1300))).astype(np.uint8), cv2.DIST_L2, 5)
shore_d = cv2.GaussianBlur(shore_d, (0, 0), 6).astype(np.float32)

# ---------------------------------------------------------------- beam (multiplicative weight, smooth, sky only)
warm = R - B
row_bg = ndi.gaussian_filter1d(np.median(warm[:, :600], axis=1), 12)
wex = cv2.GaussianBlur(warm - row_bg[:, None], (0, 0), 5)
LAMP_X, LAMP_Y = 2206.0, 988.0
yc = 990.0 + 0.052 * (2150.0 - xx)                     # measured beam axis (drifts down to the left)
hw = np.maximum(30.0 + 0.12 * (LAMP_X - xx), 10.0)                       # generous half-width of the cone
win = np.clip(1.0 - np.abs(yy - yc) / hw, 0, 1)
win = win * win * (3 - 2 * win)
win = np.clip(win * 2.2, 0, 1)                         # flat core, soft shoulders
xr = np.clip((2160.0 - xx) / 50.0, 0, 1); xr = xr * xr * (3 - 2 * xr)   # nothing at the lantern / gallery rail
xl = np.clip((xx - 500.0) / 400.0, 0, 1)               # fades out where the painted beam has dissolved
ws = np.clip((wex - 0.006) / 0.05, 0, 1); ws = ws * ws * (3 - 2 * ws)
beam_w = (win * xr * xl * ws).astype(np.float32)
beam_w = cv2.GaussianBlur(beam_w, (0, 0), 3)
beam_w[yy > 1090] = 0
beam_u = ((LAMP_X - xx) / 1024.0).astype(np.float32)   # along-beam coordinate
beam_v = ((yy - yc) / hw).astype(np.float32)           # across-beam coordinate, -1..1

# ---------------------------------------------------------------- stars (top-hat in the open sky)
gray = (lum * 255).astype(np.float32)
med = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), 9).astype(np.float32)
th = gray - med
skyzone = (yy >= 70) & (yy < 1130) & ~((xx > 1820) & (yy > 820)) & (beam_w < 0.01)
skyzone &= cv2.GaussianBlur(np.maximum(wex, 0), (0, 0), 20) < 0.02
pk = (th == ndi.maximum_filter(th, size=9)) & (th > 7) & skyzone
ys, xs = np.nonzero(pk)
order = np.argsort(-th[ys, xs])[:14]
stars = [(int(xs[i]), int(ys[i]), float(th[ys[i], xs[i]])) for i in order]
star_ex = np.zeros((H, W, 3), np.float32)              # light of the star above its local sky
star_par = np.zeros((H, W, 2), np.float32)             # phase (0..1), cycles per loop
med3 = np.dstack([cv2.medianBlur(bgr[..., c], 9) for c in (2, 1, 0)]).astype(np.float32) / 255.0
for (sx, sy, sv) in stars:
    y0, y1, x0, x1 = sy - 5, sy + 6, sx - 5, sx + 6
    gy, gx = np.mgrid[y0:y1, x0:x1]
    wgt = np.exp(-((gx - sx) ** 2 + (gy - sy) ** 2) / (2 * 1.8 ** 2))
    wgt = np.clip((wgt - 0.02) / 0.98, 0, 1)
    star_ex[y0:y1, x0:x1] = np.maximum(rgb[y0:y1, x0:x1] - med3[y0:y1, x0:x1], 0) * wgt[..., None]
    star_par[y0:y1, x0:x1, 0] = rng.random()
    star_par[y0:y1, x0:x1, 1] = rng.integers(2, 6)
print('stars', stars)

# ---------------------------------------------------------------- harbour lamps (above the waterline) + their reflections
hz = (yy > 1120) & (yy < HORIZON + 1) & (xx > 1080) & (xx < 1830)
hb = np.clip((warm - 0.18) / 0.30, 0, 1) * hz
harb_w = cv2.GaussianBlur(hb.astype(np.float32), (0, 0), 1.2)
harb_w[~hz] = 0
rf = np.clip((R - 0.055) / 0.16, 0, 1) * np.clip((R - 0.45 * B) / 0.08, 0, 1) * wf
refl_w = (rf * t3 * np.clip((xx - 1050) / 60.0, 0, 1) * np.clip((1880 - xx) / 60.0, 0, 1)).astype(np.float32)

# ---------------------------------------------------------------- tileable noise (FFT filtered, periodic by construction)
def tile_noise(h, w, beta, seed):
    r = np.random.default_rng(seed)
    f = np.fft.fft2(r.standard_normal((h, w)))
    fy = np.fft.fftfreq(h)[:, None] * h; fx = np.fft.fftfreq(w)[None, :] * w
    k = np.sqrt(fx ** 2 + fy ** 2); k[0, 0] = 1
    amp = k ** (-beta); amp[0, 0] = 0; amp[k > min(h, w) / 6] = 0
    n = np.real(np.fft.ifft2(f * amp)); n = (n - n.mean()) / n.std()
    return n.astype(np.float32)
noise = np.dstack([tile_noise(256, 256, 1.6, 11 + i) for i in range(4)])
# smooth per-pocket phase field for the wash + per-sparkle random phase
pocket = cv2.resize(tile_noise(64, 64, 1.8, 77), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
cell = rng.random((H // 4, W // 4, 2)).astype(np.float32)
cell = cv2.resize(cell, (W, H), interpolation=cv2.INTER_NEAREST)

# masked bloom of the dense glow, never on rock
glum = glow_w * lum
bloom = cv2.GaussianBlur(glum, (0, 0), 9) * wshade
bloom = (bloom * dense).astype(np.float32)

np.savez(f'{HERE}/work/layers.npz',
         A=np.dstack([wmove, wshade, glow_w, dense]).astype(np.float16),
         Bm=np.dstack([shore_d / 512.0, beam_w, refl_w, harb_w]).astype(np.float16),
         C=np.dstack([star_ex, bloom]).astype(np.float16),
         D=np.dstack([star_par, pocket[..., 0], cell[..., 0]]).astype(np.float16),
         E=np.dstack([beam_u, beam_v, cell[..., 1], water.astype(np.float32)]).astype(np.float16),
         noise=noise, static=(np.max(np.dstack([wshade, glow_w, cv2.dilate(wf, np.ones((3, 3))), beam_w, refl_w, harb_w, cv2.dilate((star_ex.sum(2) > 0).astype(np.float32), np.ones((3, 3))), bloom > 0]), axis=2) == 0))

# ---------------------------------------------------------------- previews
cv2.imwrite(f'{HERE}/work/m_water.png', (water * 255).astype(np.uint8))
ov = bgr.copy().astype(np.float32)
ov[..., 2] += 120 * wmove; ov[..., 1] += 100 * (wshade - wmove)
cv2.imwrite(f'{HERE}/work/ov_water.jpg', np.clip(ov, 0, 255).astype(np.uint8)[1150:1600], [cv2.IMWRITE_JPEG_QUALITY, 88])
cv2.imwrite(f'{HERE}/work/ov_glow.jpg', np.clip(np.dstack([dense, glow_w, bloom * 8]) * 255, 0, 255).astype(np.uint8)[1150:1600])
ov = bgr.copy().astype(np.float32) * 2
ov[..., 1] += 110 * beam_w; ov[..., 0] += 255 * harb_w; ov[..., 1] += 255 * refl_w
for (sx, sy, sv) in stars: cv2.circle(ov, (sx, sy), 14, (0, 255, 0), 1)
cv2.imwrite(f'{HERE}/work/ov_sky.jpg', np.clip(ov, 0, 255).astype(np.uint8)[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 85])
cv2.imwrite(f'{HERE}/work/ov_beam.jpg', np.clip(ov, 0, 255).astype(np.uint8)[880:1320, 1100:2400], [cv2.IMWRITE_JPEG_QUALITY, 88])
print('static fraction', float((np.load(f'{HERE}/work/layers.npz')['static']).mean()))
