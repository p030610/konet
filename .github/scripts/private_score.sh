#!/bin/bash
# Scores the hidden-test videos made for one submission with the same public scripts as the public boards.
# The hidden test (cases and inputs) and the judges live only on the grader: /srv/private/data, /opt/konet-judge.
set -euo pipefail
OUT=/srv/grader/out/$ISSUE; RES=/srv/grader/results; mkdir -p $RES evaluation/judge
ln -sf /opt/konet-judge/syncnet_v2.model evaluation/judge/syncnet_v2.model
export PYTHONPATH=/opt/konet-judge/psf
n=$(ls $OUT/*.mp4 2>/dev/null | wc -l); echo "videos made: $n of 60"
/opt/konet-score/bin/python evaluation/score_submission.py $OUT --set private --data /srv/private/data --name "$NAME" --out $RES/$ISSUE.json > $RES/$ISSUE.log 2>&1 || true
/opt/konet-score/bin/python evaluation/score_stablesyncnet.py $OUT --set private --data /srv/private/data --latentsync /opt/konet-judge/LatentSync \
  --weights /opt/konet-judge/stable_syncnet.pt --out $RES/$ISSUE.ss.json > $RES/$ISSUE.ss.log 2>&1 || true
grep '^==' $RES/$ISSUE.log | sed 's#/srv/[^ ]*##g' || echo "scoring problem (see the grader log)"
