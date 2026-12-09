#!/bin/bash
# Example submission (the 'still photo' lower bound): for every clip, the input photo held still for 250 frames at 25 fps,
# with the clip's audio. Usage: run.sh <input folder> <output folder>
#   <input folder>/<clip>/source.png, <input folder>/<clip>/audio.wav  ->  <output folder>/<clip>.mp4
# It runs with no network access, like every submission.
set -e
IN=$1; OUT=$2; mkdir -p "$OUT"
for d in "$IN"/*/; do
  c=$(basename "$d")
  ffmpeg -loglevel error -nostdin -y -loop 1 -framerate 25 -i "$d/source.png" -i "$d/audio.wav" -frames:v 250 \
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$OUT/$c.mp4"
done
echo "made $(ls "$OUT" | wc -l) videos"
