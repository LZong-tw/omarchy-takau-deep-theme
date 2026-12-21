#!/usr/bin/env python
"""Pre-encode loop analysis: stillness of static areas, per-step change, seam, slit-scans."""
import numpy as np, cv2, os, sys
from render import Renderer, N, H, W, HERE
R = Renderer()
src = cv2.imread(f'{HERE}/source.png')[..., ::-1].astype(np.float32) / 255
mn = np.full((H, W, 3), 9, np.float32); mx = np.full((H, W, 3), -9, np.float32)
steps = []; pmax = []
slitA = []; slitB = []; slitC = []
prev = first = None
for f in range(N):
    fr = R.render(f).copy()
    np.minimum(mn, fr, out=mn); np.maximum(mx, fr, out=mx)
    if prev is not None:
        dd = np.abs(fr - prev); steps.append(dd.mean() * 255); pmax.append(dd.max() * 255)
    else: first = fr
    slitA.append(fr[1230:1600, 900]); slitB.append(fr[1230:1600, 1800]); slitC.append(fr[1010, 1100:2200])
    prev = fr
dd = np.abs(first - prev); seam = dd.mean() * 255; seam_max = dd.max() * 255
rng = (mx - mn).max(2) * 255
st = R.static
print('static mask fraction %.3f; max range inside static mask: %.5f; rows 0-63 max range: %.5f' % (st.mean(), rng[st].max(), rng[:64].max()))
print('max |frame-src| in static mask', float((np.abs(mx - src).max(2) * 255)[st].max()))
print('step mean: min %.4f mean %.4f max %.4f | seam (last->first) %.4f' % (min(steps), np.mean(steps), max(steps), seam))
print('step max-pixel: min %.2f mean %.2f max %.2f | seam %.2f' % (min(pmax), np.mean(pmax), max(pmax), seam_max))
print('pixels changing more than 1/255 over loop: %.3f' % (rng > 1).mean())
cv2.imwrite(f'{HERE}/work/range.jpg', np.clip(rng * 3, 0, 255).astype(np.uint8)[::2, ::2])
for n, s in (('A', slitA), ('B', slitB)):
    s = np.stack(s, 1)      # y, t, 3
    cv2.imwrite(f'{HERE}/work/slit{n}.png', np.clip(np.hstack([s, s[:, :96]])[..., ::-1] * 255 * 1.5, 0, 255).astype(np.uint8))
s = np.stack(slitC, 0)
cv2.imwrite(f'{HERE}/work/slitC.png', np.clip(np.vstack([s, s[:96]])[..., ::-1] * 255 * 2, 0, 255).astype(np.uint8))
