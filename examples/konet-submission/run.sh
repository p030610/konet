#!/bin/bash
# Example submission (the organizer's model). Usage: run.sh <input folder> <output folder>
#   <input folder>/<clip>/source.png, <input folder>/<clip>/audio.wav (16 kHz mono)  ->  <output folder>/<clip>.mp4 (25 fps)
# No network is used. Settings are the leaderboard ones: audio loudness levelled before the model (scoring uses the
# original audio), lip movement x0.5, guidance 2, 50 sampling steps, head held at the photo's pose.
set -euo pipefail
IN=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2")
cd "$(dirname "$0")"; HERE=$(pwd); ROOT=$(cd ../.. && pwd)
WORK=$HERE/work; rm -rf "$WORK"; mkdir -p "$WORK/input"
for d in "$IN"/*/; do
  c=$(basename "$d"); mkdir -p "$WORK/input/$c"; cp "$d/source.png" "$WORK/input/$c/source.png"
  ffmpeg -loglevel error -nostdin -y -i "$d/audio.wav" -af dynaudnorm=f=150:g=15:p=0.9:m=20 -ar 16000 -ac 1 -c:a pcm_s16le "$WORK/input/$c/audio.wav"
done
# clip list in the form render_ko.py reads; the audio is cut to whole frames (640 samples each)
.venv/bin/python - "$WORK" <<'PY'
import json, sys
from pathlib import Path
import soundfile as sf
work = Path(sys.argv[1]); cases = []
for folder in sorted((work / "input").iterdir()):
    audio, rate = sf.read(folder / "audio.wav", dtype="int16")
    frames = len(audio) // 640
    sf.write(folder / "audio.wav", audio[:frames * 640], 16000, subtype="PCM_16")
    cases.append({"slug": folder.name, "frames": frames})
(work / "cases.json").write_text(json.dumps(cases))
print(len(cases), "clips")
PY
export DITTO_ROOT=$HERE/ditto FOLLOW_VIDEO=0 GUIDANCE=2 EXP_POINTS=lip6 LIP_GAIN=0.5 REPLAY=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
# render_ko.py skips clips that are already finished, so a failed attempt (exit code 3: a worker of the official pipeline
# raised) is simply run again for the remaining clips
for attempt in 1 2 3; do
  .venv/bin/python "$ROOT/motiondit/render_ko.py" weights/motiondit-konet.pt "$WORK" "$WORK/out" > "$WORK/render-$attempt.log" 2>&1 && break
  echo "attempt $attempt stopped: $(grep -m1 WORKER_FAILED "$WORK/render-$attempt.log" || tail -n 1 "$WORK/render-$attempt.log")"
done
for d in "$WORK"/out/*/; do c=$(basename "$d"); [ -f "$d/video.mp4" ] && cp "$d/video.mp4" "$OUT/$c.mp4"; done
echo "made $(ls "$OUT" | wc -l) videos"
