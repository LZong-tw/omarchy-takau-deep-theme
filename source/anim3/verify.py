#!/usr/bin/env python
"""Checks on the encoded video: ffprobe facts, loop seam vs. neighbouring steps (decoded 10-bit luma),
stillness of the static areas after compression, and enhanced crops for banding / blocking."""
import subprocess, sys, json, numpy as np, cv2, os
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2560, 1600
vid = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'v'
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
    'stream=codec_name,profile,codec_tag_string,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,color_range,color_space,color_transfer,color_primaries,bit_rate:format=duration,size,format_name',
    '-of', 'json', vid], capture_output=True, text=True)
print(pr.stdout)
na = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', vid], capture_output=True, text=True).stdout.split()
print('streams:', na)
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', vid, '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-'], stdout=subprocess.PIPE)
fs = W * H * 2 + 2 * (W // 2) * (H // 2) * 2
static = np.load(f'{HERE}/work/layers.npz')['static']
steps = []; smax = []; lsteps = []; msteps = []; first = prev = None; n = 0
moving = ~static
def low(a): return a.reshape(H // 8, 8, W // 8, 8).mean(axis=(1, 3))
mn = np.full((H, W), 65535, np.uint16); mx = np.zeros((H, W), np.uint16)
keep = {}
while True:
    b = p.stdout.read(fs)
    if len(b) < fs: break
    y = np.frombuffer(b, '<u2', W * H).reshape(H, W)
    np.minimum(mn, y, out=mn); np.maximum(mx, y, out=mx)
    yf = y.astype(np.float32)
    if prev is not None:
        d = np.abs(yf - prev); steps.append(float(d.mean())); smax.append(float(d.max()))
        lsteps.append(float(np.abs(low(yf) - low(prev)).mean())); msteps.append(float(d[moving].mean()))
    else: first = yf
    if n in (0, 95, 191, 287, 383): keep[n] = b
    prev = yf; n += 1
p.wait()
d = np.abs(first - prev); seam, seam_max = float(d.mean()), float(d.max())
steps = np.array(steps)
lseam = float(np.abs(low(first) - low(prev)).mean()); mseam = float(d[moving].mean())
print('decoded frames:', n)
print('luma step between neighbours (10-bit codes): min %.4f median %.4f mean %.4f max %.4f' % (steps.min(), np.median(steps), steps.mean(), steps.max()))
print('largest 5 steps at frames', np.argsort(-steps)[:5] + 1, np.sort(steps)[-5:][::-1].round(4))
print('seam last->first: mean %.4f (ratio to median step %.2f, to max step %.2f); max pixel %.0f vs neighbour max-pixel median %.0f, max %.0f'
      % (seam, seam / np.median(steps), seam / steps.max(), seam_max, np.median(smax), max(smax)))
print('same, only in the areas that are animated: median step %.4f, max %.4f, seam %.4f' % (np.median(msteps), max(msteps), mseam))
print('same on 8x8-averaged luma (what the eye can follow; coding noise averages out): median step %.4f, max %.4f, seam %.4f (ratio to median %.2f)' % (np.median(lsteps), max(lsteps), lseam, lseam / np.median(lsteps)))
print('steps around the loop point: last five', np.round(steps[-5:], 4), 'seam %.4f' % seam, 'first five', np.round(steps[:5], 4))
rng = (mx.astype(np.int32) - mn)
print('static areas after compression: luma range over the loop: mean %.3f, 99.9th pct %.0f, max %d codes (10-bit); rows 0-63: max %d'
      % (rng[static].mean(), np.percentile(rng[static], 99.9), rng[static].max(), rng[:64].max()))
def rgb(b):
    y = np.frombuffer(b, '<u2', W * H).reshape(H, W).astype(np.float32)
    u = np.frombuffer(b, '<u2', W * H // 4, W * H * 2).reshape(H // 2, W // 2).astype(np.float32)
    v = np.frombuffer(b, '<u2', W * H // 4, W * H * 2 + W * H // 2).reshape(H // 2, W // 2).astype(np.float32)
    u = cv2.resize(u, (W, H), interpolation=cv2.INTER_LINEAR); v = cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)
    Y = (y - 64) / 876; Cb = (u - 512) / 896; Cr = (v - 512) / 896
    return np.dstack([Y + 1.5748 * Cr, Y - 0.1873 * Cb - 0.4681 * Cr, Y + 1.8556 * Cb])
src = cv2.imread(f'{HERE}/source.png')[..., ::-1].astype(np.float32) / 255
for k, b in keep.items():
    im = rgb(b)
    if k == 0:
        e = np.abs(im - src)[static]
        print('frame 0 vs source in static areas: mean abs err %.3f /255, PSNR %.2f dB' % (e.mean() * 255, -10 * np.log10((e ** 2).mean())))
    cv2.imwrite(f'{HERE}/work/{tag}_f{k:03d}.png', np.clip(im[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8))
    if k in (0, 191):
        for nm, (x, yy, w, h, g) in dict(sky=(200, 200, 1000, 500, 10), beam=(1100, 880, 1100, 300, 4), top=(0, 0, 1280, 160, 10), seafar=(0, 1220, 1200, 380, 3)).items():
            c = im[yy:yy + h, x:x + w]; c = (c - c.mean((0, 1))) * g + 0.5
            cv2.imwrite(f'{HERE}/work/{tag}_enh_{nm}_{k:03d}.png', np.clip(c[..., ::-1] * 255, 0, 255).astype(np.uint8))
