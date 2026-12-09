#!/bin/bash
# Example submission: the organizer's model (official Ditto with a MotionDiT trained with the KoNet loss), packed in the
# challenge's submission convention. The Colab notebook (notebooks/konet_colab.ipynb) runs these same two scripts.
# setup.sh is the only step with network access: Python packages, the official Ditto code and models, our MotionDiT weights.
#   KONET_SEED=1701|1702|1703 picks the training seed of the MotionDiT weights (default 1701).
#   KONET_TORCH_CUDA=cu130|cu126 picks the CUDA build of PyTorch 2.14.1 (default cu130; use cu126 with an older NVIDIA driver).
set -euo pipefail
cd "$(dirname "$0")"
RELEASE=https://github.com/p030610/konet/releases/download/weights-20261209
HF=https://huggingface.co/digital-avatar/ditto-talkinghead/resolve/e4a2f60328ee7c32af585ac4b3cce299e4c8e254
DITTO_COMMIT=e9191cf6cf8cb41d296239889662c27bc592c9ee  # "release pytorch model" (2025-07-11)
SEED=${KONET_SEED:-1701}

command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv
[ -x .venv/bin/python ] || uv venv -q -p 3.10 .venv
uv pip install -q -p .venv/bin/python -r requirements.txt --extra-index-url "https://download.pytorch.org/whl/${KONET_TORCH_CUDA:-cu130}" --index-strategy unsafe-best-match
uv pip install -q -p .venv/bin/python --no-deps mediapipe==0.10.21

[ -d ditto/upstream_infer/.git ] || git clone -q https://github.com/antgroup/ditto-talkinghead ditto/upstream_infer
git -C ditto/upstream_infer -c advice.detachedHead=false checkout -q "$DITTO_COMMIT"

fetch() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || curl -fsSL --retry 3 -o "$2" "$1"; }
fetch "$HF/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl" ditto/models/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl
for f in aux_models/2d106det.onnx aux_models/det_10g.onnx aux_models/face_landmarker.task aux_models/hubert_streaming_fix_kv.onnx \
         aux_models/landmark203.onnx models/appearance_extractor.pth models/decoder.pth models/lmdm_v0.4_hubert.pth \
         models/motion_extractor.pth models/stitch_network.pth models/warp_network.pth; do
  fetch "$HF/ditto_pytorch/$f" "ditto/models/ditto_pytorch/$f"
done
fetch "$RELEASE/motiondit-konet-s$SEED.pt" "weights/motiondit-konet-s$SEED.pt"
ln -sfn "motiondit-konet-s$SEED.pt" weights/motiondit-konet.pt
.venv/bin/python -c "import torch, onnxruntime, mediapipe, cv2, librosa; print('setup ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
