#!/usr/bin/env python
"""Numbers for the finished video: ffprobe facts and the loop seam measured on decoded frames."""
import sys, subprocess, numpy as np
path = sys.argv[1]; W, H = 2560, 1600
SEAM = int(sys.argv[2]) if len(sys.argv) > 2 else None   # test clips: index of the frame after the seam
print(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
    'stream=codec_name,codec_tag_string,profile,pix_fmt,width,height,r_frame_rate,nb_read_frames,color_range,color_space,color_transfer,color_primaries:format=duration,size,bit_rate',
    '-of', 'default=nw=1', path], capture_output=True, text=True).stdout)
print('audio streams:', repr(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()))
W, H = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(','))
p = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray16le', '-'], stdout=subprocess.PIPE)
first = prev = None; steps = []; mx = []; n = 0
while True:
    b = p.stdout.read(W*H*2)
    if len(b) < W*H*2: break
    a = np.frombuffer(b, np.uint16).astype(np.float32) / 257.0   # luma, 8-bit units
    if first is None: first = a
    if prev is not None:
        d = np.abs(a - prev); steps.append(float(d.mean())); mx.append(float(d.max()))
    prev = a; n += 1
d = np.abs(first - prev); wrap, wrapmx = float(d.mean()), float(d.max())
if SEAM: wrap, wrapmx = steps.pop(SEAM-1), mx.pop(SEAM-1)
s = np.array(steps)
print('decoded frames: %d' % n)
print('neighbour step, mean abs luma (8-bit units): min %.4f median %.4f p95 %.4f max %.4f' % (s.min(), np.median(s), np.percentile(s, 95), s.max()))
print('wrap step last->first: %.4f  (%.2fx median, %s the largest normal step)' % (wrap, wrap/np.median(s), 'below' if wrap <= s.max() else 'ABOVE'))
top = np.argsort(s)[::-1][:6]
print('largest normal steps (frame n-1 -> n): ' + ', '.join('n=%d: %.4f' % (k+1, s[k]) for k in top))
print('largest single-pixel change: normal median %.1f max %.1f, wrap %.1f' % (np.median(mx), max(mx), wrapmx))
