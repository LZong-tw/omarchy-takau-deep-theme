#!/bin/bash
# Encode the loop to HEVC Main10 from render.py's raw frames.
#   encode.sh OUT.mp4 [render.py args, e.g. --crop X Y W H or --scale S]
# Environment: QP (base quantiser, default 12), QEND (quantiser at both loop ends,
# default 0), RAMP (frames of ramp before the end, default 24), PRESET (medium).
#
# Coding noise never repeats, so with a flat quantiser the jump from the last
# frame back to the single keyframe is larger than any other step.  The quantiser
# therefore ramps down over the last second and the keyframe uses the same low
# value: both ends are then nearly exact copies of the (perfectly periodic) render.
set -e
OUT=$1; shift
QP=${QP:-12}; QEND=${QEND:-0}; RAMP=${RAMP:-24}; PRESET=${PRESET:-medium}
D="$(cd "$(dirname "$0")" && pwd)"; PY="${PYTHON:-python3}"
N=384
SIZE=$($PY "$D/render.py" size "$@")
IPR=$(awk "BEGIN{printf \"%.4f\", 2^(($QP-$QEND)/6)}")   # keyframe quantiser = QEND
Z=""
for ((k=1;k<=RAMP;k++)); do
  f=$((N-RAMP+k-1)); q=$(( (QP*(RAMP-k) + QEND*k + RAMP/2) / RAMP ))
  Z="$Z${Z:+/}$f,$f,q=$q"
done
$PY "$D/render.py" frames "$@" | \
ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgb48le -s $SIZE -r 24 -i - \
 -vf "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p10le" \
 -c:v libx265 -preset $PRESET -pix_fmt yuv420p10le \
 -x265-params "qp=$QP:ipratio=$IPR:pbratio=1.0:cutree=0:aq-mode=0:keyint=$N:min-keyint=$N:scenecut=0:open-gop=0:rc-lookahead=10:frame-threads=1:pools=4:zones=$Z:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:log-level=warning" \
 -tag:v hvc1 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
 -movflags +faststart -an "$OUT"
