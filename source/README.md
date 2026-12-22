# Rendering the wallpapers

Each folder makes one video. Create a Python virtual environment with `numpy scipy numba opencv-python-headless Pillow moderngl`, install `ffmpeg` (with libx265), and set `PYTHON` to that environment's `python` for the shell scripts.

| Wallpaper | Folder | Command, run inside the folder |
|---|---|---|
| 01 Harbour whale | `anim1` | `python prep.py`, then `python render.py video harbour-whale.mp4` |
| 02 Harbour currents | `currents` | `python harbour_currents.py video --out harbour-currents.mp4` |
| 03 Cijin lighthouse | `anim3` | `python masks.py`, then `./run_video.sh cijin-lighthouse.mp4 --crf 8 --ramp 1,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13` |
| 04 Kaohsiung waterline | `harbour` | `python kaohsiung_waterline.py video kaohsiung-waterline.mp4` |
| 05 Coral and jellyfish | `anim2` | `./encode.sh coral-jellyfish.mp4` |
| 06 Whale fall | `whale` | `python whale_fall.py video whale-fall.mp4` |
| 07 Shoushan lookout | `shoushan` | `python render.py video 7-shoushan-lookout.mp4` |
| 08 Kaixuan overpass | `kaixuan` | `python render.py video 8-kaixuan-overpass.mp4` |

`anim1`, `anim2` and `anim3` animate the AI-generated painting in their `source.png`. The other five draw everything in code. The landmarks (85 Sky Tower, the Pop Music Center, Dagang Bridge) are drawn from their real proportions, not traced from photos.

Rendering is slow and keeps the CPU busy. On a laptop, render one video at a time and consider limiting it to a few cores, for example `taskset -c 0,1 python ...`, so it doesn't overheat.
