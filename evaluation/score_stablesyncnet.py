"""Auxiliary judge: StableSyncNet, the pixel-space sync model released with LatentSync 1.5 (stable_syncnet.pt).

Every clip is prepared the way LatentSync prepares StableSyncNet's training data: each frame is aligned with LatentSync's
own face alignment (latentsync.utils.image_processor.ImageProcessor, 256 x 256), scaled to [-1, 1]; 16 frames are stacked
along the channel axis and only the lower half (the mouth) is kept; the audio window is the matching 52 steps of
LatentSync's mel spectrogram. The score of a window is the cosine similarity of the two embeddings (LatentSync's sync
loss treats it as the probability that video and audio are in sync).

Per clip:
  ss0      mean cosine similarity at the true timing (higher = better)
  ss_acc   share of windows whose similarity at the true timing is above 0.5 (LatentSync's accuracy threshold)
  ss_curve mean similarity with the audio shifted by -15..+15 frames; ss_offset = the shift where it peaks
Same conventions as score_submission.py: the first 250 frames, the clip's audio.wav (the video's own audio is ignored).

Note: LatentSync 1.5 was trained with this model as a loss, and MuseTalk 1.5 with an earlier LatentSync SyncNet, so this
judge can favour them. It is shown on the leaderboard as an auxiliary measure only.

Usage (in an environment with the LatentSync 1.5 code and its requirements, on a GPU):
  python score_stablesyncnet.py <video folder> --latentsync <LatentSync repo> --weights stable_syncnet.pt --out result.json
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

FRAMES, WINDOW, SHIFT, STRIDE = 250, 16, 15, 2
DATA = Path(__file__).resolve().parent.parent / "dataset" / "korean60"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", type=Path)
    parser.add_argument("--latentsync", type=Path, required=True, help="LatentSync 1.5 repository (code and configs)")
    parser.add_argument("--weights", type=Path, required=True, help="stable_syncnet.pt")
    parser.add_argument("--out", type=Path, default=Path("stablesyncnet.json"))
    parser.add_argument("--set", default="korean60", choices=["korean60", "hdtf75", "hdtf18", "private"])
    parser.add_argument("--data", type=Path, default=None, help="dataset folder when it is not under dataset/<set> (hidden private test)")
    args = parser.parse_args()
    data = (args.data or DATA.parent / args.set).resolve()  # before the chdir below
    videos, weights, out = args.videos.resolve(), args.weights.resolve(), args.out.resolve()
    os.chdir(args.latentsync)  # LatentSync reads configs/audio.yaml and its face models by relative path
    sys.path.insert(0, str(args.latentsync.resolve()))
    import cv2
    import librosa
    from omegaconf import OmegaConf
    from latentsync.models.stable_syncnet import StableSyncNet
    from latentsync.utils.affine_transform import AlignRestore
    from latentsync.utils.audio import melspectrogram
    from latentsync.utils.image_processor import ImageProcessor

    device = "cuda"
    config = OmegaConf.load("configs/syncnet/syncnet_16_pixel_attn.yaml")
    assert config.data.num_frames == WINDOW and config.data.lower_half and config.data.resolution == 256
    net = StableSyncNet(OmegaConf.to_container(config.model)).to(device)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("state_dict", state))
    net.eval()
    processor = ImageProcessor(resolution=256, device=device)
    mel_window = math.ceil(WINDOW / 5 * 16)

    cases = json.loads((data / "cases.json").read_text("utf-8"))
    slugs = [c["slug"] if isinstance(c, dict) else c for c in (cases["cases"] if isinstance(cases, dict) else cases)]
    clips, problems = {}, []
    for number, slug in enumerate(slugs, 1):
        started = time.time()
        path = videos / f"{slug}.mp4"
        if not path.is_file():
            problems.append(f"{slug}: missing video")
            continue
        capture, frames = cv2.VideoCapture(str(path)), []
        while len(frames) < FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()
        if len(frames) < FRAMES:
            problems.append(f"{slug}: {len(frames)} frames, need {FRAMES}")
            continue
        processor.restorer = AlignRestore(resolution=256, device=device)  # fresh landmark smoothing for every clip
        faces, missed, last = [], 0, None
        for frame in frames:
            try:
                face = processor.affine_transform(frame)[0]
                last = face
            except RuntimeError:  # no face in this frame: keep the previous aligned face
                missed += 1
                face = last
            faces.append(face)
        if last is None:
            problems.append(f"{slug}: no face found")
            continue
        first = next(f for f in faces if f is not None)
        faces = [first if f is None else f for f in faces]
        pixels = processor.process_images(torch.stack(faces)).to(device)  # [250, 3, 256, 256], -1..1
        wave, _ = librosa.load(str(data / "inputs" / slug / "audio.wav"), sr=16000)
        mel = torch.from_numpy(melspectrogram(wave)).float()  # [80, steps]
        starts = list(range(0, FRAMES - WINDOW + 1, STRIDE))
        audio_starts = [f for f in range(0, FRAMES - WINDOW + 1) if int(80.0 * f / 25) + mel_window <= mel.shape[1]]
        with torch.no_grad():
            vision = []
            for i in range(0, len(starts), 16):
                batch = torch.stack([pixels[s:s + WINDOW].reshape(WINDOW * 3, 256, 256) for s in starts[i:i + 16]])
                vision.append(net.visual_encoder(batch[:, :, 128:, :]).flatten(1))
            vision = torch.nn.functional.normalize(torch.cat(vision), dim=1)
            audio = []
            for i in range(0, len(audio_starts), 64):
                batch = torch.stack([mel[:, int(80.0 * f / 25):int(80.0 * f / 25) + mel_window] for f in audio_starts[i:i + 64]])
                audio.append(net.audio_encoder(batch.unsqueeze(1).to(device)).flatten(1))
            audio = torch.nn.functional.normalize(torch.cat(audio), dim=1)
        index = {f: i for i, f in enumerate(audio_starts)}
        table = np.full((len(starts), 2 * SHIFT + 1), np.nan)
        for row, s in enumerate(starts):
            for col, k in enumerate(range(-SHIFT, SHIFT + 1)):
                if s + k in index:
                    table[row, col] = float(vision[row] @ audio[index[s + k]])
        at0 = table[:, SHIFT]
        at0 = at0[np.isfinite(at0)]
        curve = np.nanmean(table, axis=0)
        clips[slug] = {"ss0": float(at0.mean()), "ss_acc": float((at0 > 0.5).mean()), "ss_curve": [round(float(v), 4) for v in curve],
                       "ss_offset": int(np.nanargmax(curve)) - SHIFT, "ss_missed_frames": missed}
        print(f"{number:2d}/{len(slugs)} {slug} ss0 {clips[slug]['ss0']:.3f} acc {clips[slug]['ss_acc']:.2f} "
              f"offset {clips[slug]['ss_offset']:+d} missed {missed} {time.time() - started:.1f}s", flush=True)
    result = {"judge": "stable_syncnet.pt (LatentSync 1.5)", "set": args.set, "complete": not problems and len(clips) == len(slugs),
              "problems": problems, "clips": clips}
    out.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    values = [c["ss0"] for c in clips.values()]
    print("== mean ss0 %.4f over %d clips, problems %d" % (float(np.mean(values)) if values else float("nan"), len(clips), len(problems)))


if __name__ == "__main__":
    main()
