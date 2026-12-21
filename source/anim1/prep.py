#!/usr/bin/env python
"""Build every mask the animation needs from source.png itself. Deterministic."""
import numpy as np, cv2, os
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2560, 1600

def build(debug=False):
    bgr = cv2.imread(os.path.join(HERE, 'source.png'), cv2.IMREAD_COLOR)
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # ---- waterline per column: the lowest bright cyan crest in rows 470..600
    band = lum[470:600]
    base = cv2.GaussianBlur(lum, (0, 0), 25)[470:600]
    crest = np.clip(band - base, 0, None) * (b[470:600] > r[470:600])
    rows = np.arange(470, 600, dtype=np.float32)[:, None]
    strong = crest > 0.06
    low = np.where(strong.any(0), (strong * rows).max(0), np.nan)
    # fill gaps, robust smooth
    idx = np.arange(W)
    ok = ~np.isnan(low)
    low = np.interp(idx, idx[ok], low[ok])
    low = cv2.blur(np.sort(np.lib.stride_tricks.sliding_window_view(
        np.pad(low, 60, mode='edge'), 121), axis=1)[:, 90:115].mean(1)[None, :].astype(np.float32), (161, 1))[0]
    surf = low  # y of the underside of the surface line, per column

    # ---- amber lights (lamps and their reflections): warm and bright
    warm = np.clip((r - b) * 2.2 - 0.12, 0, 1) * np.clip((r - 0.25) * 3, 0, 1)
    warm[700:] = 0
    lights = cv2.GaussianBlur(np.clip(warm * 2.0, 0, 1), (0, 0), 1.2)
    lights = np.clip(np.maximum(lights, warm), 0, 1)

    # ---- cyan crests in the surface band
    cy = np.clip((lum - cv2.GaussianBlur(lum, (0, 0), 12)) * 6, 0, 1) * (b > r * 1.3)
    cy[:470] = 0; cy[620:] = 0
    cy = cv2.GaussianBlur(cy.astype(np.float32), (0, 0), 1.0)

    # ---- whale: local contrast inside its bounding box, then grabCut
    x0, x1, y0, y1 = 1440, 2500, 980, 1360
    sub = bgr[y0:y1, x0:x1]
    sl = lum[y0:y1, x0:x1]
    THR_DET = 0.0045
    bg = cv2.GaussianBlur(sl, (0, 0), 60)
    # texture energy (the whale is the only textured object in open water) + rim light
    det = cv2.GaussianBlur(np.abs(sl - cv2.GaussianBlur(sl, (0, 0), 3)), (0, 0), 7)
    dark = cv2.GaussianBlur(np.clip(bg - sl, 0, 1), (0, 0), 6)
    wm = ((det > THR_DET) | (sl - bg > 0.03) | (dark > 0.012)).astype(np.uint8)
    wm[:20] = 0; wm[-20:] = 0; wm[:, :30] = 0; wm[:, -30:] = 0
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wm)
    if n > 1:
        wm = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    whale = np.zeros((H, W), np.float32); whale[y0:y1, x0:x1] = wm
    env = cv2.dilate(whale, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (161, 161)))
    env = cv2.GaussianBlur(env, (0, 0), 45)
    env = cv2.GaussianBlur(env, (0, 0), 20)
    env = np.clip(env - 0.03, 0, None) / 0.97    # exact zero away from the whale: nothing is resampled there
    whale_soft = cv2.GaussianBlur(whale, (0, 0), 2.0)
    # highlights on the whale's back (rim light), for a faint caustic shimmer
    hi = np.clip((lum - cv2.GaussianBlur(lum, (0, 0), 10)) * 10, 0, 1) * whale_soft
    hi = cv2.GaussianBlur(hi, (0, 0), 1.0)

    # ---- light shafts: the smooth teal light the painting has under water
    under = np.clip((yy - (surf[None, :] + 4)) / 30.0, 0, 1)
    sm = cv2.GaussianBlur(rgb, (0, 0), 14)
    floor = np.array([0.012, 0.075, 0.105], np.float32)       # abyssal base of the picture
    shaft = np.clip(sm - floor, 0, 1) * under[..., None]
    shaft = cv2.GaussianBlur(shaft, (0, 0), 6)
    # keep the modulation to the genuinely lit water: in the dark water it would be a change of a
    # fraction of a code value, which a video codec only catches up with at keyframes (a visible pulse)
    sl_ = shaft @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    shaft *= np.clip((sl_ - 0.025) / 0.06, 0, 1)[..., None] ** 2 * (3 - 2 * np.clip((sl_ - 0.025) / 0.06, 0, 1)[..., None])
    # existing plankton specks of the painting (for a slow twinkle)
    speck = np.clip((lum - cv2.GaussianBlur(lum, (0, 0), 4)) * 9 - 0.25, 0, 1)
    speck *= np.clip((yy - (surf[None, :] + 40)) / 40.0, 0, 1)
    speck *= 1 - np.clip(cv2.dilate(whale, np.ones((15, 15), np.uint8)), 0, 1)
    speck = cv2.GaussianBlur(speck.astype(np.float32), (0, 0), 1.0)
    out = dict(speck=speck, surf=surf.astype(np.float32), lights=lights.astype(np.float32), cyan=cy,
               whale=whale_soft, env=env, hi=hi, shaft=shaft.astype(np.float32),
               under=under.astype(np.float32))
    if debug:
        d = os.path.join(HERE, 'work')
        ov = bgr.astype(np.float32) * 2.5
        ov[..., 2] += whale * 90; ov[..., 1] += env * 60
        cv2.imwrite(d + '/m_whale.png', np.clip(ov, 0, 255)[900:1420, 1300:2560].astype(np.uint8))
        ov = bgr.astype(np.float32) * 1.5
        ov[..., 1] += lights * 255; ov[..., 0] += cy * 255
        for x in range(W):
            ov[int(surf[x]), x] = (0, 0, 255)
        cv2.imwrite(d + '/m_band.png', np.clip(ov, 0, 255)[380:640, 0:1280].astype(np.uint8))
        cv2.imwrite(d + '/m_band2.png', np.clip(ov, 0, 255)[200:640, 1280:2560].astype(np.uint8))
        cv2.imwrite(d + '/m_shaft.png', cv2.resize(np.clip(shaft[..., ::-1] * 4 * 255, 0, 255).astype(np.uint8), (1280, 800)))
        print('surf', surf.min(), surf.max(), 'whale px', whale.sum(), 'lights px', (lights > .3).sum())
    return out

if __name__ == '__main__':
    build(debug=True)
