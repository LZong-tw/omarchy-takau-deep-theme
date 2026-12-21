#!/usr/bin/env python
"""Loop check on the decoded video: mean absolute change between neighbouring
frames (10-bit luma and chroma code values), and the same for last -> first.
  verify.py VIDEO"""
import sys, subprocess, json, numpy as np
vid = sys.argv[1]
info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height', '-of', 'json', vid]))['streams'][0]
w, h = info['width'], info['height']
n = w * h * 3            # yuv420p10le: 1.5 samples x 2 bytes
p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', vid, '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-'],
                     stdout=subprocess.PIPE)
prev = first = None; steps = []; csteps = []
ysz = w * h * 2
while True:
    b = p.stdout.read(n)
    if len(b) < n: break
    f = np.frombuffer(b, '<u2').astype(np.int32)
    if prev is None: first = f
    else:
        d = np.abs(f - prev); steps.append(d[:w * h].mean()); csteps.append(d[w * h:].mean())
    prev = f
d = np.abs(first - prev); wrap = d[:w * h].mean(); cwrap = d[w * h:].mean()
s = np.array(steps); c = np.array(csteps)
print('frames decoded: %d' % (len(s) + 1))
print('luma step, 10-bit code values: min %.3f median %.3f mean %.3f max %.3f' % (s.min(), np.median(s), s.mean(), s.max()))
print('luma step last->first: %.3f  (%.2f x median, %.2f x max)' % (wrap, wrap / np.median(s), wrap / s.max()))
print('chroma step: median %.3f max %.3f, last->first %.3f' % (np.median(c), c.max(), cwrap))
print('luma step 99th percentile %.3f; largest ordinary step is %d->%d; steps larger than last->first: %d' % (np.percentile(s, 99), int(s.argmax()), int(s.argmax()) + 1, int((s > wrap).sum())))
print('five largest ordinary steps (from frame): ' + ', '.join('%d: %.3f' % (i, s[i]) for i in np.argsort(s)[::-1][:5]))
