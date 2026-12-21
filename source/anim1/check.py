#!/usr/bin/env python
"""Decode frames of a video, compare with the float render, write amplified crops."""
import sys, subprocess, numpy as np, cv2, render
W, H = 2560, 1600
def decode(path, frames):
    sel = '+'.join('eq(n,%d)' % f for f in frames)
    raw = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', path, '-vf',
        "select='%s',scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int" % sel,
        '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint16).reshape(-1, H, W, 3).astype(np.float32) / 257
if __name__ == '__main__':
    path = sys.argv[1]; frames = [int(x) for x in sys.argv[2:]]
    r = render.Renderer(); dec = decode(path, frames)
    for d, i in zip(dec, frames):
        a = r.frame(i).astype(np.float32) / 257; e = d - a
        print('frame %d: mean err rgb %s  rms %.3f  max %.1f  PSNR %.2f dB' % (i, e.mean((0, 1)).round(3), np.sqrt((e**2).mean()), np.abs(e).max(), 20*np.log10(255/np.sqrt((e**2).mean()))))
        for name, (x0, y0, w, h), g in (('sky', (600, 0, 1100, 380), 5), ('deep', (100, 700, 1100, 600), 6), ('whale', (1400, 960, 1160, 420), 2.2), ('water', (60, 400, 1200, 220), 1.0)):
            cv2.imwrite('work/dec_%s_%d.png' % (name, i), np.clip(d[y0:y0+h, x0:x0+w]*g, 0, 255).astype(np.uint8)[..., ::-1])
            cv2.imwrite('work/ref_%s_%d.png' % (name, i), np.clip(a[y0:y0+h, x0:x0+w]*g, 0, 255).astype(np.uint8)[..., ::-1])
