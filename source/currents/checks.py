#!/usr/bin/env python3
"""Numeric checks for the finished loop: stream facts, seam step vs. normal steps, top band, colour match.

  python checks.py harbour-currents.mp4 [harbour-currents.png] [--sheet out.png]
"""
import json, subprocess, sys
import numpy as np
import cv2

def main():
    vid = sys.argv[1]
    png = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
    sheet = sys.argv[sys.argv.index("--sheet") + 1] if "--sheet" in sys.argv else None
    pr = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,profile,codec_tag_string,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,"
         "color_range,color_space,color_transfer,color_primaries:format=duration,size,bit_rate",
         "-of", "json", vid]))
    st, fm = pr["streams"][0], pr["format"]
    print("ffprobe:", {**st, **fm})
    w, h = st["width"], st["height"]
    naud = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                    "stream=index", "-of", "csv=p=0", vid]).decode().strip()
    print("audio streams:", "none" if not naud else naud)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", vid, "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"],
                         stdout=subprocess.PIPE)
    first = prev = None
    diffs, top_max, top_sd, means = [], [], [], []
    thumbs = []
    n = 0
    total = int(st["nb_read_frames"])
    pick = set(int(round(i * total / 8)) for i in range(8))
    while True:
        b = p.stdout.read(w * h * 3)                       # Y plane + two quarter-size chroma planes, 16 bit
        if len(b) < w * h * 3:
            break
        f = np.frombuffer(b, np.uint16, w * h).reshape(h, w).astype(np.float32)
        if first is None:
            first = f
        else:
            diffs.append(float(np.abs(f - prev).mean()))
        tb = f[: int(round(h * 0.04))]
        top_max.append(float(tb.max())); top_sd.append(float(tb.std())); means.append(float(f.mean()))
        if n in pick:
            thumbs.append(cv2.resize(((f - 64) / 876 * 255).clip(0, 255).astype(np.uint8), (640, 400),
                                     interpolation=cv2.INTER_AREA))
        prev = f; n += 1
    p.wait()
    seam = float(np.abs(first - prev).mean())
    d = np.array(diffs)
    print(f"frames decoded: {n}")
    print(f"neighbour step, mean abs luma diff in 10-bit codes: min {d.min():.4f}  median {np.median(d):.4f}  "
          f"mean {d.mean():.4f}  max {d.max():.4f}")
    print(f"seam step (last -> first): {seam:.4f}   ratio to median {seam / np.median(d):.3f}   "
          f"ratio to max {seam / d.max():.3f}")
    print(f"top 4% band: luma code max over all frames {max(top_max):.0f}, min-of-max {min(top_max):.0f}, "
          f"mean std {np.mean(top_sd):.3f}  (abyss #06141c is code ~{64 + 876 * (0.2126 * 6 + 0.7152 * 20 + 0.0722 * 28) / 255:.0f})")
    print(f"mean luma code per frame: min {min(means):.2f} max {max(means):.2f}  "
          f"(= {100 * (np.mean(means) - 64) / 876:.1f}% of full scale)")
    if png:
        # colour match: decode the frame the still was taken from and compare it with the PNG
        k = int(sys.argv[sys.argv.index("--frame") + 1]) if "--frame" in sys.argv else 0
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", vid, "-vf", f"select=eq(n\\,{k})",
                                       "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"])
        dec = np.frombuffer(raw, np.uint16).reshape(h, w, 3).astype(np.float32) / 257.0
        ref = cv2.imread(png)[..., ::-1].astype(np.float32)
        e = np.abs(dec - ref)
        print(f"png: {ref.shape[1]}x{ref.shape[0]}; video frame {k} vs png, 8-bit units: mean abs diff {e.mean():.3f}, "
              f"99.9th pct {np.percentile(e, 99.9):.1f}; mean RGB video {dec.reshape(-1, 3).mean(0).round(2)} "
              f"png {ref.reshape(-1, 3).mean(0).round(2)}")
    if sheet and thumbs:
        rows = [np.hstack(thumbs[i:i + 4]) for i in range(0, 8, 4)]
        cv2.imwrite(sheet, np.vstack(rows))
        print("contact sheet:", sheet)

if __name__ == "__main__":
    main()
