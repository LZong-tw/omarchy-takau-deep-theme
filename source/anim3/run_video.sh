#!/bin/bash
# Runs the full-size render+encode at low priority and logs the peak memory of the python + ffmpeg pair.
# usage: flock /tmp/takau-render.lock nice -n 10 ./run_video.sh out.mp4 [render.py options]
cd "$(dirname "$0")"
"${PYTHON:-python3}" render.py video "$@" &
PID=$!
PEAK=0
while kill -0 $PID 2>/dev/null; do
  R=$(ps -o rss= -p $PID --ppid $PID 2>/dev/null | awk '{s+=$1} END {print s+0}')
  if [ "$R" -gt "$PEAK" ]; then PEAK=$R; DETAIL=$(ps -o rss=,comm= -p $PID --ppid $PID | tr '\n' ' '); fi
  sleep 1
done
wait $PID
echo "exit $? peak_rss_MB $((PEAK/1024)) ($DETAIL)"
